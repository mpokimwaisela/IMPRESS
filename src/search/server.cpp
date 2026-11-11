#include "protocol.h"

#include "pim_accelerator.h"
#include "slsn_mvp.h"
#include "utils.h"
#include "mvp/matrix.h"

#include "net_utils.h"
#include "wire_codec.h"
#include "cli_utils.h"
#include "timing_utils.h"

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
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

bool HandleUpload(int fd, const ServerOptions& options, ServerState* state) {
  IMPRESS::Meta meta;
  if (!IMPRESS::RecvU32Struct(fd, &meta)) return false;

  ServerState next_state;
  if (!InitStateFromMeta(meta, options.backend, &next_state)) return false;

  const size_t total = static_cast<size_t>(next_state.meta.m) * next_state.meta.n;
  next_state.matrix_payload = emvp::Matrix(next_state.meta.m, next_state.meta.n);

  std::cout << "Receiving payload matrix: " << next_state.meta.m << " x "
            << next_state.meta.n << " (" << (total * 4.0) / (1024.0 * 1024.0)
            << " MiB)...\n";

  if (!IMPRESS::RecvFieldBuffer(fd, next_state.matrix_payload.data.data(), total,
                                next_state.meta.p)) {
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
      next_state.pim->LoadMatrix(next_state.matrix_payload,
                                 next_state.meta.s,
                                 next_state.meta.p);
      preload_ms = preload_timer.ElapsedMs();
      // The matrix is now resident on the DPUs; release the host allocation.
      next_state.matrix_payload = emvp::Matrix{};
    } catch (const std::exception& ex) {
      std::cerr << "PIM preload failed: " << ex.what() << "\n";
      return false;
    }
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
        std::copy(response.begin(), response.end(),
                  state->response_buffer.begin() +
                      static_cast<size_t>(p) * resp_len);
      }
    } catch (const std::exception& ex) {
      std::cerr << "PIM Answer failed: " << ex.what() << "\n";
      return false;
    }
    answer_ms = phase_timer.ElapsedMs();
  } else {
    phase_timer.Reset();
    try {
      for (int p = 0; p < n_probe; ++p) {
        const uint32_t* qp_data =
            state->query_buffer.data() + static_cast<size_t>(p) * query_len;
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
      !IMPRESS::SendFieldBuffer(fd, state->response_buffer.data(), total_resp_len,
                                state->meta.p)) {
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
          ok = HandleUpload(client_fd, options, &state);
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
