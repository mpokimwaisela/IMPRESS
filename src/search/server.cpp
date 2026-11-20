#include "protocol.h"

#include "pim_accelerator.h"
#include "slsn_mvp.h"
#include "utils.h"
#include "mvp/matrix.h"
#include "mvp/mvp.h"

#include "net_utils.h"
#include "wire_codec.h"
#include "cli_utils.h"
#include "timing_utils.h"

#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <deque>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>


namespace {

using IMPRESS::ConfigureOpenMpThreads;

enum class AnswerBackend {
  kCpu,
  kPim,
};

struct ServerOptions {
  std::string ip = "0.0.0.0";
  int port = 9091;
  int threads = 0;
  AnswerBackend backend = AnswerBackend::kCpu;
  uint32_t pim_dpus = 0;
  std::string pim_binary;
  std::string pim_skip_dpus;  // logical DPU indices given no rows (faulty devices)
  int exit_after_searches = 0;
  // --concurrent: one thread per client connection, queries answered one at
  // a time (in arrival order) by a single Answer worker (throughput runs).
  bool concurrent = false;
};

const char* AnswerBackendName(AnswerBackend backend) {
  switch (backend) {
    case AnswerBackend::kCpu:
      return "cpu";
    case AnswerBackend::kPim:
      return "pim";
  }
  return "unknown";
}

AnswerBackend ParseAnswerBackend(const std::string& value) {
  if (value == "cpu") {
    return AnswerBackend::kCpu;
  }
  if (value == "pim") {
    return AnswerBackend::kPim;
  }
  throw std::invalid_argument("Unknown answer backend: " + value);
}

std::string ResolveDefaultPimBinary(const std::string& argv0) {
  const auto exe_path = std::filesystem::absolute(argv0);
  const auto build_dir = exe_path.parent_path().parent_path();
  // uint16-matrix Fermat kernel: half the MRAM of dpu_gemv_fermat, ~20% faster.
  return (build_dir / "dpu_gemv_fermat16.bin").string();
}

struct ServerState {
  AnswerBackend backend = AnswerBackend::kCpu;
  IMPRESS::Meta meta{};
  emvp::SlsnParams params{3};  // dummy prime, overwritten on upload
  std::unique_ptr<emvp::SlsnMVP> mvp;
  std::unique_ptr<emvp::PimContext> pim;
  emvp::Matrix matrix_payload;
  // fflas builds, CPU backend: the payload as double, converted once on
  // upload (matrix_payload is then released).
  std::unique_ptr<double[]> matrix_f64;
  std::vector<uint32_t> query_buffer;
  std::vector<uint32_t> response_buffer;
  bool initialized = false;
};

bool ValidateMeta(const IMPRESS::Meta& meta) {
  return meta.m > 0 && meta.n > 0 && meta.s > 0 && meta.b > 0 &&
         meta.p > 1 && meta.K > 0 && meta.D > 0 && meta.l > 0 &&
         meta.n == meta.l + meta.k_crypto && meta.n == meta.s * meta.b;
}

bool InitStateFromMeta(const IMPRESS::Meta& meta,
                       AnswerBackend backend,
                       ServerState* state) {
  if (!ValidateMeta(meta)) {
    std::cerr << "Invalid Meta payload\n";
    return false;
  }

  state->backend = backend;
  state->meta = meta;

  emvp::SlsnParams params(meta.p);
  params.m = meta.m;
  params.n = meta.n;
  params.s = meta.s;
  params.b = meta.b;
  params.l = meta.l;
  params.k = meta.k_crypto;
  state->params = params;

  state->mvp = std::make_unique<emvp::SlsnMVP>(state->params);
  state->pim.reset();
  state->initialized = false;

  return true;
}

// Reads the payload file the client wrote at build time (uint32 rows, uint32
// cols, then rows x cols uint32 field elements): the encoded database only,
// never the client's state, which holds its key. Parallel preads; the file's
// page cache is dropped afterwards (read once; left-over cache on one NUMA node
// pushes the CPU server's interleaved matrix onto the other).
bool ReadPayloadFile(const std::string& path, uint32_t rows, uint32_t cols,
                     uint32_t* out) {
  const int fd = open(path.c_str(), O_RDONLY);
  if (fd < 0) {
    std::cerr << "Cannot open payload file " << path << "\n";
    return false;
  }
  uint32_t header[2] = {0, 0};
  if (pread(fd, header, sizeof(header), 0) != static_cast<ssize_t>(sizeof(header)) ||
      header[0] != rows || header[1] != cols) {
    std::cerr << "Payload file " << path << " is " << header[0] << " x " << header[1]
              << ", metadata says " << rows << " x " << cols << "\n";
    close(fd);
    return false;
  }
  const size_t bytes = static_cast<size_t>(rows) * cols * sizeof(uint32_t);
  constexpr size_t kChunk = size_t{64} << 20;
  const long n_chunks = static_cast<long>((bytes + kChunk - 1) / kChunk);
  char* dst = reinterpret_cast<char*>(out);
  bool ok = true;
#pragma omp parallel for schedule(dynamic, 1) reduction(&& : ok)
  for (long c = 0; c < n_chunks; ++c) {
    size_t off = static_cast<size_t>(c) * kChunk;
    size_t left = std::min(kChunk, bytes - off);
    while (left > 0) {
      const ssize_t r = pread(fd, dst + off, left, sizeof(header) + off);
      if (r <= 0) {
        ok = false;
        break;
      }
      off += static_cast<size_t>(r);
      left -= static_cast<size_t>(r);
    }
  }
  posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
  close(fd);
  if (!ok) std::cerr << "Short read of payload file " << path << "\n";
  return ok;
}

// Upload: the payload arrives over the socket. Load (from_file): only the
// metadata and the payload file's path arrive, and the server reads the file.
bool HandleUpload(int fd, const ServerOptions& options, ServerState* state,
                  bool from_file) {
  IMPRESS::Meta meta;
  if (!IMPRESS::RecvU32Struct(fd, &meta)) return false;
  std::string payload_path;
  if (from_file) {
    uint32_t len = 0;
    if (!IMPRESS::RecvU32(fd, &len) || len == 0 || len > 4096) return false;
    payload_path.resize(len);
    if (!IMPRESS::RecvAll(fd, payload_path.data(), len)) return false;
  }

  // Free the previous payload before allocating the next one, so the server
  // never holds two datasets at once (CPU at 100M: 50M doubles + 100M u32 +
  // 100M doubles ~ 200 GB). The DPU context is kept and moved below.
  state->matrix_f64.reset();
  state->matrix_payload = emvp::Matrix{};
  state->initialized = false;

  ServerState next_state;
  if (!InitStateFromMeta(meta, options.backend, &next_state)) return false;

  const size_t total = static_cast<size_t>(next_state.meta.m) * next_state.meta.n;
  // A loaded payload only feeds the DPU packing or the fflas conversion: read
  // it into uninitialised memory (an emvp::Matrix zero-fills its vector first,
  // ~3 s at DEEP1B-10M, only for the read to overwrite it). Uploads and the
  // CPU backend without fflas (whose Answer reads the Matrix) keep the Matrix.
  const bool raw = from_file && (options.backend == AnswerBackend::kPim ||
                                 FflasMatVecAvailable(next_state.meta.p));
  std::unique_ptr<uint32_t[]> raw_payload;
  uint32_t* payload = nullptr;
  if (raw) {
    raw_payload.reset(new uint32_t[total]);
    payload = raw_payload.get();
  } else {
    next_state.matrix_payload = emvp::Matrix(next_state.meta.m, next_state.meta.n);
    payload = next_state.matrix_payload.data.data();
  }

  std::cout << (from_file ? "Reading" : "Receiving") << " payload matrix: "
            << next_state.meta.m << " x " << next_state.meta.n << " ("
            << (total * 4.0) / (1024.0 * 1024.0) << " MiB)"
            << (from_file ? " from " + payload_path : std::string()) << "...\n";

  if (from_file) {
    Timer read_timer;
    if (!ReadPayloadFile(payload_path, next_state.meta.m, next_state.meta.n, payload)) {
      return false;
    }
    std::cout << "payload file read (" << read_timer.ElapsedMs() << " ms)\n";
  } else if (!IMPRESS::RecvFieldBuffer(fd, payload, total, next_state.meta.p)) {
    std::cerr << "Failed to receive payload matrix data\n";
    return false;
  }

  double preload_ms = 0.0;
  if (options.backend == AnswerBackend::kPim) {
    try {
      Timer preload_timer;
      // Reuse the already-allocated DPU set across datasets; only the loaded
      // matrix changes between uploads. Allocating a second PimContext while
      // the previous one still owns the DPUs fails with a DPU allocation
      // error, so move the existing context forward and just reload.
      if (state->pim) {
        next_state.pim = std::move(state->pim);
      } else {
        const char* binary_path =
            options.pim_binary.empty() ? nullptr : options.pim_binary.c_str();
        next_state.pim =
            std::make_unique<emvp::PimContext>(options.pim_dpus, binary_path);
      }
      next_state.pim->LoadMatrix(payload, next_state.meta.m, next_state.meta.n,
                                 next_state.meta.s, next_state.meta.p);
      preload_ms = preload_timer.ElapsedMs();
      // The matrix is now resident on the DPUs; release the host allocation.
      raw_payload.reset();
      next_state.matrix_payload = emvp::Matrix{};
    } catch (const std::exception& ex) {
      std::cerr << "PIM preload failed: " << ex.what() << "\n";
      return false;
    }
  } else if (FflasMatVecAvailable(next_state.meta.p)) {
    Timer convert_timer;
    // new[] leaves the pages untouched; the conversion first-touches them.
    next_state.matrix_f64.reset(new double[total]);
    ConvertBlockMatrixToF64(payload, next_state.matrix_f64.get(), next_state.meta.m,
                            next_state.meta.n, next_state.meta.s);
    raw_payload.reset();
    next_state.matrix_payload = emvp::Matrix{};
    preload_ms = convert_timer.ElapsedMs();
    std::cout << "fflas: payload converted to double once (" << preload_ms
              << " ms)\n";
  }

  next_state.initialized = true;
  *state = std::move(next_state);
  std::cout << "Payload matrix received successfully."
            << " backend=" << AnswerBackendName(state->backend);
  if (state->backend == AnswerBackend::kPim && state->pim) {
    std::cout << " preload=" << preload_ms << " ms"
              << " nr_dpus=" << state->pim->NumDpus();
  }
  std::cout << "\n";
  if (!IMPRESS::SendU32(fd, static_cast<uint32_t>(IMPRESS::MsgType::UploadAck))) {
    std::cerr << "Failed to send UploadAck\n";
    return false;
  }
  return true;
}

bool HandleSearch(int fd, ServerState* state) {
  if (!state->initialized) {
    std::cerr << "Search before matrix upload\n";
    return false;
  }

  Timer total_timer;

  int32_t n_probe = 0;
  if (!IMPRESS::RecvI32(fd, &n_probe)) return false;
  if (n_probe < 0) {
    std::cerr << "Invalid Search probe count: " << n_probe << "\n";
    return false;
  }

  size_t query_len = state->meta.n;
  size_t resp_len = static_cast<size_t>(state->meta.s) * state->meta.m;
  const size_t total_query_len =
      static_cast<size_t>(n_probe) * query_len;
  const size_t total_resp_len =
      static_cast<size_t>(n_probe) * resp_len;
  double recv_ms = 0.0;
  double answer_ms = 0.0;
  double send_ms = 0.0;

  state->query_buffer.resize(total_query_len);
  state->response_buffer.resize(total_resp_len);
  const uint32_t* send_data = state->response_buffer.data();  // or the PIM view

  Timer phase_timer;
  if (total_query_len > 0 &&
      !IMPRESS::RecvFieldBuffer(fd, state->query_buffer.data(), total_query_len,
                                state->meta.p)) {
    std::cerr << "Failed to receive queries\n";
    return false;
  }
  recv_ms = phase_timer.ElapsedMs();

  if (state->backend == AnswerBackend::kPim) {
    if (!state->pim || !state->pim->IsLoaded()) {
      std::cerr << "PIM backend selected but matrix is not loaded\n";
      return false;
    }
    phase_timer.Reset();
    try {
      for (int p = 0; p < n_probe; ++p) {
        const uint32_t* qp_data =
            state->query_buffer.data() + static_cast<size_t>(p) * query_len;
        const auto& response = state->pim->AnswerView(qp_data);
        if (n_probe == 1) {
          // One probe (every IVF search): send straight from the PIM result
          // buffer, which stays valid until the next Answer, instead of
          // copying tens of MB into response_buffer first.
          send_data = response.data();
          break;
        }
        std::copy(response.begin(), response.end(),
                  state->response_buffer.begin() +
                      static_cast<size_t>(p) * resp_len);
      }
    } catch (const std::exception& ex) {
      std::cerr << "PIM Answer failed: " << ex.what() << "\n";
      return false;
    }
    answer_ms = phase_timer.ElapsedMs();
    // Where the PIM Answer goes (last probe; a search sends one).
    const emvp::PimAnswerTiming t = state->pim->LastAnswerTiming();
    auto ms = [](uint64_t ns) { return static_cast<double>(ns) / 1e6; };
    std::cout << "PIM timing:"
              << " pack_query=" << ms(t.pack_query_ns) << " ms"
              << " h2d_query=" << ms(t.h2d_query_ns) << " ms"
              << " kernel=" << ms(t.kernel_ns) << " ms"
              << " d2h_prepare=" << ms(t.d2h_prepare_ns) << " ms"
              << " d2h_result=" << ms(t.d2h_result_ns) << " ms"
              << " reconstruct=" << ms(t.result_reconstruct_ns) << " ms"
              << " unpack=" << ms(t.unpack_result_ns) << " ms"
              << " pim_total=" << ms(t.total_ns) << " ms\n";
  } else {
    phase_timer.Reset();
    try {
      for (int p = 0; p < n_probe; ++p) {
        const uint32_t* qp_data =
            state->query_buffer.data() + static_cast<size_t>(p) * query_len;
        if (state->matrix_f64) {
          BlockMatVecProductF64(state->matrix_f64.get(), qp_data,
                                state->response_buffer.data() +
                                    static_cast<size_t>(p) * resp_len,
                                state->meta.m, state->meta.n, state->meta.s,
                                state->meta.p);
          continue;
        }
        emvp::SlsnQuery query;
        query.vec.assign(qp_data, qp_data + query_len);
        std::vector<uint32_t> response =
            state->mvp->Answer(state->matrix_payload, query);
        std::copy(response.begin(), response.end(),
                  state->response_buffer.begin() +
                      static_cast<size_t>(p) * resp_len);
      }
    } catch (const std::exception& ex) {
      std::cerr << "CPU Answer failed: " << ex.what() << "\n";
      return false;
    }
    answer_ms = phase_timer.ElapsedMs();
  }

  phase_timer.Reset();
  if (!IMPRESS::SendU32(fd, static_cast<uint32_t>(IMPRESS::MsgType::Result)))
    return false;
  if (!IMPRESS::SendI32(fd, n_probe))
    return false;
  if (total_resp_len > 0 &&
      !IMPRESS::SendFieldBuffer(fd, send_data, total_resp_len, state->meta.p)) {
    return false;
  }
  send_ms = phase_timer.ElapsedMs();

  std::cout << "Search timing:"
            << " backend=" << AnswerBackendName(state->backend)
            << " n_probe=" << n_probe
            << " recv=" << recv_ms << " ms"
            << " answer=" << answer_ms << " ms"
            << " send=" << send_ms << " ms"
            << " total=" << total_timer.ElapsedMs() << " ms\n";

  return true;
}

// ---------------------------------------------------------------------------
// Concurrent serving (--concurrent). Each connection runs in its own thread:
// it receives and decodes its query, queues it, waits, and encodes and sends
// the response. One Answer worker takes the queued queries in arrival order:
// a query already uses every DPU (PIM) or every core and the full memory
// bandwidth (CPU), so answering two at once would only split them. Receiving
// and sending of other connections overlap with the Answer. An upload / load
// waits until no search is in flight (shared_mutex).

// dst = src (n words), with the OpenMP threads (responses are tens of MB).
void ParallelCopy(const uint32_t* src, size_t n, uint32_t* dst) {
  const long chunks = static_cast<long>((n + (1u << 20) - 1) >> 20);
#if defined(_OPENMP)
#pragma omp parallel for schedule(static)
#endif
  for (long c = 0; c < chunks; ++c) {
    const size_t b = static_cast<size_t>(c) << 20;
    std::memcpy(dst + b, src + b,
                std::min<size_t>(size_t{1} << 20, n - b) * sizeof(uint32_t));
  }
}

// Answers n_probe queries (query_len words each) into out (resp_len words
// each): the computation of HandleSearch, minus the socket.
bool AnswerInto(ServerState* state, const uint32_t* queries, int n_probe,
                uint32_t* out) {
  const size_t query_len = state->meta.n;
  const size_t resp_len = static_cast<size_t>(state->meta.s) * state->meta.m;
  try {
    for (int p = 0; p < n_probe; ++p) {
      const uint32_t* q = queries + static_cast<size_t>(p) * query_len;
      uint32_t* r = out + static_cast<size_t>(p) * resp_len;
      if (state->backend == AnswerBackend::kPim) {
        // The view is overwritten by the next Answer while this response may
        // still be sending: copy it out.
        const auto& response = state->pim->AnswerView(q);
        ParallelCopy(response.data(), resp_len, r);
      } else if (state->matrix_f64) {
        BlockMatVecProductF64(state->matrix_f64.get(), q, r, state->meta.m,
                              state->meta.n, state->meta.s, state->meta.p);
      } else {
        emvp::SlsnQuery query;
        query.vec.assign(q, q + query_len);
        const std::vector<uint32_t> response =
            state->mvp->Answer(state->matrix_payload, query);
        std::copy(response.begin(), response.end(), r);
      }
    }
  } catch (const std::exception& ex) {
    std::cerr << "Answer failed: " << ex.what() << "\n";
    return false;
  }
  return true;
}

struct AnswerJob {
  const uint32_t* queries = nullptr;
  int n_probe = 0;
  uint32_t* response = nullptr;
  Timer queued;              // restarted at submission
  double wait_ms = 0.0;      // time in the queue
  double answer_ms = 0.0;
  bool ok = false;
  bool done = false;
};

class AnswerWorker {
 public:
  AnswerWorker(ServerState* state, int threads)
      : state_(state), threads_(threads), thread_([this] { Run(); }) {}

  // Queues the job and blocks until it is answered.
  void Answer(AnswerJob* job) {
    std::unique_lock<std::mutex> lock(mutex_);
    job->queued.Reset();
    queue_.push_back(job);
    ready_.notify_one();
    done_.wait(lock, [job] { return job->done; });
  }

 private:
  void Run() {
    // omp_set_num_threads in main does not reach threads started later.
    ConfigureOpenMpThreads(threads_);
    for (;;) {
      AnswerJob* job = nullptr;
      {
        std::unique_lock<std::mutex> lock(mutex_);
        ready_.wait(lock, [this] { return !queue_.empty(); });
        job = queue_.front();
        queue_.pop_front();
      }
      job->wait_ms = job->queued.ElapsedMs();
      Timer t;
      job->ok = AnswerInto(state_, job->queries, job->n_probe, job->response);
      job->answer_ms = t.ElapsedMs();
      {
        std::lock_guard<std::mutex> lock(mutex_);
        job->done = true;
      }
      done_.notify_all();
    }
  }

  ServerState* state_;
  int threads_;
  std::mutex mutex_;
  std::condition_variable ready_, done_;
  std::deque<AnswerJob*> queue_;
  std::thread thread_;   // last: starts after the members above exist
};

std::mutex log_mutex;

bool HandleSearchConcurrent(int fd, ServerState* state, AnswerWorker* worker,
                            std::shared_mutex* state_mutex,
                            std::vector<uint32_t>* query_buffer,
                            std::vector<uint32_t>* response_buffer) {
  std::shared_lock<std::shared_mutex> lock(*state_mutex);
  if (!state->initialized) {
    std::cerr << "Search before matrix upload\n";
    return false;
  }
  Timer total_timer;
  int32_t n_probe = 0;
  if (!IMPRESS::RecvI32(fd, &n_probe) || n_probe < 0) return false;
  const size_t query_len = static_cast<size_t>(n_probe) * state->meta.n;
  const size_t resp_len =
      static_cast<size_t>(n_probe) * state->meta.s * state->meta.m;
  query_buffer->resize(query_len);      // reused across this connection's queries
  response_buffer->resize(resp_len);

  Timer phase;
  if (query_len > 0 &&
      !IMPRESS::RecvFieldBuffer(fd, query_buffer->data(), query_len, state->meta.p)) {
    std::cerr << "Failed to receive queries\n";
    return false;
  }
  const double recv_ms = phase.ElapsedMs();

  AnswerJob job;
  job.queries = query_buffer->data();
  job.n_probe = n_probe;
  job.response = response_buffer->data();
  worker->Answer(&job);
  if (!job.ok) return false;

  phase.Reset();
  if (!IMPRESS::SendU32(fd, static_cast<uint32_t>(IMPRESS::MsgType::Result)) ||
      !IMPRESS::SendI32(fd, n_probe) ||
      (resp_len > 0 &&
       !IMPRESS::SendFieldBuffer(fd, response_buffer->data(), resp_len, state->meta.p))) {
    return false;
  }
  const double send_ms = phase.ElapsedMs();

  std::ostringstream line;
  line << "Concurrent timing: backend=" << AnswerBackendName(state->backend)
       << " n_probe=" << n_probe << " recv=" << recv_ms << " ms"
       << " wait=" << job.wait_ms << " ms answer=" << job.answer_ms << " ms"
       << " send=" << send_ms << " ms total=" << total_timer.ElapsedMs() << " ms\n";
  std::lock_guard<std::mutex> log_lock(log_mutex);
  std::cout << line.str() << std::flush;
  return true;
}

void ServeConnection(int fd, const ServerOptions& options, ServerState* state,
                     AnswerWorker* worker, std::shared_mutex* state_mutex) {
  ConfigureOpenMpThreads(options.threads);   // wire coding on this connection
  std::vector<uint32_t> query_buffer, response_buffer;
  bool ok = true;
  while (ok) {
    uint32_t raw_type = 0;
    if (!IMPRESS::RecvU32(fd, &raw_type)) break;
    const auto type = static_cast<IMPRESS::MsgType>(raw_type);
    if (type == IMPRESS::MsgType::Upload || type == IMPRESS::MsgType::Load) {
      std::unique_lock<std::shared_mutex> lock(*state_mutex);
      ok = HandleUpload(fd, options, state, type == IMPRESS::MsgType::Load);
    } else if (type == IMPRESS::MsgType::Search) {
      ok = HandleSearchConcurrent(fd, state, worker, state_mutex, &query_buffer,
                                  &response_buffer);
    } else {
      std::cerr << "Unknown message type: " << raw_type << "\n";
      ok = false;
    }
  }
  close(fd);
}

}  // namespace

int main(int argc, char** argv) {
  ServerOptions options;
  try {
    for (int i = 1; i < argc; ++i) {
      const std::string arg = argv[i];
      if ((arg == "--ip" || arg == "--IP") && i + 1 < argc) {
        options.ip = argv[++i];
      } else if (arg.rfind("--ip=", 0) == 0 || arg.rfind("--IP=", 0) == 0) {
        options.ip = arg.substr(arg.find('=') + 1);
      } else if (arg == "--port" && i + 1 < argc) {
        options.port = std::stoi(argv[++i]);
      } else if (arg.rfind("--port=", 0) == 0) {
        options.port = std::stoi(arg.substr(std::string("--port=").size()));
      } else if (arg == "--threads" && i + 1 < argc) {
        options.threads = std::stoi(argv[++i]);
      } else if (arg.rfind("--threads=", 0) == 0) {
        options.threads = std::stoi(arg.substr(std::string("--threads=").size()));
      } else if (arg == "--answer-backend" && i + 1 < argc) {
        options.backend = ParseAnswerBackend(argv[++i]);
      } else if (arg.rfind("--answer-backend=", 0) == 0) {
        options.backend = ParseAnswerBackend(
            arg.substr(std::string("--answer-backend=").size()));
      } else if (arg == "--concurrent") {
        options.concurrent = true;
      } else if (arg == "--pim-dpus" && i + 1 < argc) {
        options.pim_dpus = static_cast<uint32_t>(std::stoul(argv[++i]));
      } else if (arg.rfind("--pim-dpus=", 0) == 0) {
        options.pim_dpus =
            static_cast<uint32_t>(std::stoul(arg.substr(std::string("--pim-dpus=").size())));
      } else if (arg == "--pim-skip-dpus" && i + 1 < argc) {
        options.pim_skip_dpus = argv[++i];
      } else if (arg == "--pim-binary" && i + 1 < argc) {
        options.pim_binary = argv[++i];
      } else if (arg.rfind("--pim-binary=", 0) == 0) {
        options.pim_binary = arg.substr(std::string("--pim-binary=").size());
      } else if (arg == "--exit-after-searches" && i + 1 < argc) {
        options.exit_after_searches = std::stoi(argv[++i]);
      } else if (arg.rfind("--exit-after-searches=", 0) == 0) {
        options.exit_after_searches =
            std::stoi(arg.substr(std::string("--exit-after-searches=").size()));
      }
    }
  } catch (const std::exception& ex) {
    std::cerr << "Invalid arguments: " << ex.what() << "\n";
    return 1;
  }

  if (options.backend == AnswerBackend::kPim && options.pim_binary.empty()) {
    options.pim_binary = ResolveDefaultPimBinary(argv[0]);
  }
  if (!options.pim_skip_dpus.empty()) {
    // Read by PimContext::LoadMatrix (rows are spread over the other DPUs).
    setenv("EMVP_PIM_SKIP_DPUS", options.pim_skip_dpus.c_str(), 1);
    std::cout << "PIM: skipping DPUs " << options.pim_skip_dpus << "\n";
  }

  ConfigureOpenMpThreads(options.threads);

  int listen_fd = IMPRESS::CreateListenSocket(options.ip, options.port);
  if (listen_fd < 0) {
    std::cerr << "Failed to create listen socket on " << options.ip
              << ":" << options.port << "\n";
    return 1;
  }
  std::cout << "IMPRESS server listening on " << options.ip
            << ":" << options.port
            << " backend=" << AnswerBackendName(options.backend);
  if (options.threads > 0) {
    std::cout << " threads=" << options.threads;
  }
  if (options.backend == AnswerBackend::kPim) {
    std::cout << " pim_dpus="
              << (options.pim_dpus == 0 ? std::string("all")
                                        : std::to_string(options.pim_dpus))
              << " pim_binary=" << options.pim_binary;
  }
  std::cout << "\n";

  // State persists across connections so the payload matrix survives
  // between build (upload) and search connections.
  ServerState state;
  int completed_searches = 0;

  if (options.concurrent) {
    std::cout << "Concurrent mode: one thread per connection, one Answer worker"
              << std::endl;
    AnswerWorker worker(&state, options.threads);
    std::shared_mutex state_mutex;
    while (true) {
      int client_fd = accept(listen_fd, nullptr, nullptr);
      if (client_fd < 0) {
        std::cerr << "accept() failed\n";
        continue;
      }
      IMPRESS::SetTcpNoDelay(client_fd);
      std::thread(ServeConnection, client_fd, std::cref(options), &state, &worker,
                  &state_mutex).detach();
    }
  }

  while (true) {
    struct sockaddr_in client_addr{};
    socklen_t addr_len = sizeof(client_addr);
    int client_fd = accept(listen_fd,
                           reinterpret_cast<struct sockaddr*>(&client_addr),
                           &addr_len);
    if (client_fd < 0) {
      std::cerr << "accept() failed\n";
      continue;
    }
    IMPRESS::SetTcpNoDelay(client_fd);
    std::cout << "Client connected.\n";

    bool ok = true;

    while (ok) {
      uint32_t raw_type = 0;
      if (!IMPRESS::RecvU32(client_fd, &raw_type)) break;

      auto msg_type = static_cast<IMPRESS::MsgType>(raw_type);
      switch (msg_type) {
        case IMPRESS::MsgType::Init:
          std::cerr << "Init is deprecated; send metadata with Upload instead.\n";
          ok = false;
          break;
        case IMPRESS::MsgType::Upload:
          ok = HandleUpload(client_fd, options, &state, /*from_file=*/false);
          break;
        case IMPRESS::MsgType::Load:
          ok = HandleUpload(client_fd, options, &state, /*from_file=*/true);
          break;
        case IMPRESS::MsgType::Search:
          ok = HandleSearch(client_fd, &state);
          if (ok) {
            ++completed_searches;
          }
          break;
        default:
          std::cerr << "Unknown message type: " << raw_type << "\n";
          ok = false;
          break;
      }
    }

    close(client_fd);
    std::cout << "Client disconnected.\n";
    if (options.exit_after_searches > 0 &&
        completed_searches >= options.exit_after_searches) {
      std::cout << "Exiting after " << completed_searches
                << " completed search request(s).\n";
      break;
    }
  }

  close(listen_fd);
  return 0;
}
