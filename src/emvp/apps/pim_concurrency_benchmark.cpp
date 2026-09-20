// Standalone experiment for queued and pipelined PIM EMVP execution.
//
// This target intentionally uses only the public PimContext API. It does not
// alter the search server, wire protocol, or existing benchmark families.

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <exception>
#include <fstream>
#include <future>
#include <iomanip>
#include <iostream>
#include <memory>
#include <mutex>
#include <numeric>
#include <queue>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

#include "pim_accelerator.h"
#include "slsn_mvp.h"
#include "utils.h"

#ifndef DPU_BINARY_DIR
#define DPU_BINARY_DIR "."
#endif

namespace {

using Clock = std::chrono::steady_clock;

constexpr double kSecurityBits = 128.0;
constexpr double kExpansionFactor = 1.25;
constexpr uint32_t kPrime = 65537;
constexpr int64_t kSeed = 1;
constexpr uint32_t kQueryPoolSize = 64;

struct Options {
  std::string mode = "both";
  std::vector<int> concurrency{1, 2, 4, 8, 16, 32, 64};
  uint32_t db_gib = 1;
  uint32_t l_cols = 1u << 14;
  uint32_t nr_dpus = 0;
  int requests = 128;
  int repetitions = 3;
  std::string dpu_binary =
      std::string(DPU_BINARY_DIR) + "/dpu_gemv_fermat.bin";
  std::string output;
};

std::vector<int> ParsePositiveCsv(const std::string& value) {
  std::vector<int> result;
  std::stringstream stream(value);
  std::string token;
  while (std::getline(stream, token, ',')) {
    const int parsed = std::stoi(token);
    if (parsed <= 0 || parsed > static_cast<int>(kQueryPoolSize)) {
      throw std::invalid_argument(
          "concurrency values must be between 1 and 64");
    }
    result.push_back(parsed);
  }
  std::sort(result.begin(), result.end());
  result.erase(std::unique(result.begin(), result.end()), result.end());
  if (result.empty()) {
    throw std::invalid_argument("concurrency list must not be empty");
  }
  return result;
}

void PrintUsage(const char* argv0) {
  std::cout
      << "Usage: " << argv0 << " [options]\n"
      << "  --mode serialized|pipeline|both\n"
      << "  --concurrency 1,2,4,8,16,32,64\n"
      << "  --requests N          Total measured queries per point\n"
      << "  --repetitions N\n"
      << "  --db-gib N            Logical database size\n"
      << "  --l-cols N\n"
      << "  --dpus N              0 means all available DPUs\n"
      << "  --dpu-binary PATH\n"
      << "  --out PATH            CSV output; default is stdout\n";
}

Options ParseOptions(int argc, char** argv) {
  Options options;
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    auto require_value = [&]() -> std::string {
      if (i + 1 >= argc) {
        throw std::invalid_argument(arg + " requires a value");
      }
      return argv[++i];
    };
    if (arg == "--mode") {
      options.mode = require_value();
    } else if (arg == "--concurrency") {
      options.concurrency = ParsePositiveCsv(require_value());
    } else if (arg == "--requests") {
      options.requests = std::stoi(require_value());
    } else if (arg == "--repetitions") {
      options.repetitions = std::stoi(require_value());
    } else if (arg == "--db-gib") {
      options.db_gib = static_cast<uint32_t>(std::stoul(require_value()));
    } else if (arg == "--l-cols") {
      options.l_cols = static_cast<uint32_t>(std::stoul(require_value()));
    } else if (arg == "--dpus") {
      options.nr_dpus = static_cast<uint32_t>(std::stoul(require_value()));
    } else if (arg == "--dpu-binary") {
      options.dpu_binary = require_value();
    } else if (arg == "--out") {
      options.output = require_value();
    } else if (arg == "--help" || arg == "-h") {
      PrintUsage(argv[0]);
      std::exit(0);
    } else {
      throw std::invalid_argument("unknown argument: " + arg);
    }
  }

  if (options.mode != "serialized" && options.mode != "pipeline" &&
      options.mode != "both") {
    throw std::invalid_argument("--mode must be serialized, pipeline, or both");
  }
  if (options.requests <= 0 || options.repetitions <= 0 ||
      options.db_gib == 0 || options.l_cols == 0) {
    throw std::invalid_argument(
        "requests, repetitions, db-gib, and l-cols must be positive");
  }
  return options;
}

template <typename T>
class BlockingQueue {
 public:
  void Push(T value) {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      if (closed_) {
        throw std::runtime_error("push to closed queue");
      }
      queue_.push(std::move(value));
    }
    ready_.notify_one();
  }

  bool Pop(T* value) {
    std::unique_lock<std::mutex> lock(mutex_);
    ready_.wait(lock, [&] { return closed_ || !queue_.empty(); });
    if (queue_.empty()) {
      return false;
    }
    *value = std::move(queue_.front());
    queue_.pop();
    return true;
  }

  void Close() {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      closed_ = true;
    }
    ready_.notify_all();
  }

 private:
  std::mutex mutex_;
  std::condition_variable ready_;
  std::queue<T> queue_;
  bool closed_ = false;
};

class StartGate {
 public:
  explicit StartGate(int participants) : participants_(participants) {}

  void ArriveAndWait() {
    std::unique_lock<std::mutex> lock(mutex_);
    ++arrived_;
    ready_.notify_one();
    go_.wait(lock, [&] { return open_; });
  }

  void WaitUntilReady() {
    std::unique_lock<std::mutex> lock(mutex_);
    ready_.wait(lock, [&] { return arrived_ == participants_; });
  }

  void Open() {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      open_ = true;
    }
    go_.notify_all();
  }

 private:
  const int participants_;
  int arrived_ = 0;
  bool open_ = false;
  std::mutex mutex_;
  std::condition_variable ready_;
  std::condition_variable go_;
};

struct StageSums {
  uint64_t pack_ns = 0;
  uint64_t h2d_ns = 0;
  uint64_t kernel_ns = 0;
  uint64_t d2h_ns = 0;
  uint64_t reconstruct_ns = 0;
  uint64_t pim_unpack_ns = 0;
  uint64_t pipeline_unpack_ns = 0;
  uint64_t samples = 0;

  void Add(const emvp::PimAnswerTiming& timing) {
    pack_ns += timing.pack_query_ns;
    h2d_ns += timing.h2d_query_ns;
    kernel_ns += timing.kernel_ns;
    d2h_ns += timing.d2h_prepare_ns + timing.d2h_result_ns;
    reconstruct_ns += timing.result_reconstruct_ns;
    pim_unpack_ns += timing.unpack_result_ns;
    ++samples;
  }
};

struct Completion {
  Clock::time_point finished;
  uint64_t checksum = 0;
};

struct Job {
  const uint32_t* query = nullptr;
  Clock::time_point submitted;
  std::promise<Completion> completion;
  std::vector<uint32_t> packed_result;
};

uint64_t ResultChecksum(const std::vector<uint32_t>& result) {
  if (result.empty()) return 0;
  uint64_t checksum = result.front();
  checksum = checksum * 1315423911u + result[result.size() / 2];
  checksum = checksum * 1315423911u + result.back();
  return checksum;
}

class Executor {
 public:
  virtual ~Executor() = default;
  virtual double Submit(const uint32_t* query) = 0;
  virtual void Stop() = 0;
  virtual const StageSums& Sums() const = 0;
};

class SerializedExecutor final : public Executor {
 public:
  explicit SerializedExecutor(emvp::PimContext* pim) : pim_(pim) {
    worker_ = std::thread([this] { Run(); });
  }

  ~SerializedExecutor() override { Stop(); }

  double Submit(const uint32_t* query) override {
    auto job = std::make_shared<Job>();
    job->query = query;
    auto future = job->completion.get_future();
    job->submitted = Clock::now();
    input_.Push(job);
    const Completion completion = future.get();
    checksum_.fetch_xor(completion.checksum, std::memory_order_relaxed);
    return std::chrono::duration<double, std::milli>(completion.finished -
                                                     job->submitted)
        .count();
  }

  void Stop() override {
    if (stopped_.exchange(true)) return;
    input_.Close();
    if (worker_.joinable()) worker_.join();
  }

  const StageSums& Sums() const override { return sums_; }

 private:
  void Run() {
    std::shared_ptr<Job> job;
    while (input_.Pop(&job)) {
      auto result = pim_->Answer(job->query);
      sums_.Add(pim_->LastAnswerTiming());
      job->completion.set_value(Completion{Clock::now(),
                                           ResultChecksum(result)});
    }
  }

  emvp::PimContext* pim_;
  BlockingQueue<std::shared_ptr<Job>> input_;
  std::thread worker_;
  StageSums sums_;
  std::atomic<bool> stopped_{false};
  std::atomic<uint64_t> checksum_{0};
};

class PackedResultUnpacker {
 public:
  PackedResultUnpacker(uint32_t m, uint32_t s, uint32_t nr_dpus,
                       bool rns_layout)
      : m_(m), s_(s), nr_dpus_(nr_dpus) {
    const uint32_t row_alignment = rns_layout ? 8u : 2u;
    rows_per_dpu_ = (m_ + nr_dpus_ - 1u) / nr_dpus_;
    max_rows_ = std::max(
        row_alignment,
        ((rows_per_dpu_ + row_alignment - 1u) / row_alignment) *
            row_alignment);
    elems_c_per_dpu_ = static_cast<size_t>(s_) * max_rows_;
  }

  std::vector<uint32_t> Unpack(const std::vector<uint32_t>& packed) const {
    if (packed.size() < static_cast<size_t>(nr_dpus_) * elems_c_per_dpu_) {
      throw std::runtime_error("packed PIM result is shorter than expected");
    }
    std::vector<uint32_t> result(static_cast<size_t>(s_) * m_);
    for (uint32_t block = 0; block < s_; ++block) {
      uint32_t* destination = result.data() + static_cast<size_t>(block) * m_;
      for (uint32_t dpu = 0; dpu < nr_dpus_; ++dpu) {
        const uint32_t row_start = dpu * rows_per_dpu_;
        if (row_start >= m_) break;
        const uint32_t local_rows = std::min(rows_per_dpu_, m_ - row_start);
        const uint32_t* source =
            packed.data() + static_cast<size_t>(dpu) * elems_c_per_dpu_ +
            static_cast<size_t>(block) * max_rows_;
        std::memcpy(destination + row_start, source,
                    static_cast<size_t>(local_rows) * sizeof(uint32_t));
      }
    }
    return result;
  }

 private:
  uint32_t m_;
  uint32_t s_;
  uint32_t nr_dpus_;
  uint32_t rows_per_dpu_;
  uint32_t max_rows_;
  size_t elems_c_per_dpu_;
};

class PipelineExecutor final : public Executor {
 public:
  PipelineExecutor(emvp::PimContext* pim, PackedResultUnpacker unpacker)
      : pim_(pim), unpacker_(std::move(unpacker)) {
    device_worker_ = std::thread([this] { RunDevice(); });
    unpack_worker_ = std::thread([this] { RunUnpack(); });
  }

  ~PipelineExecutor() override { Stop(); }

  double Submit(const uint32_t* query) override {
    auto job = std::make_shared<Job>();
    job->query = query;
    auto future = job->completion.get_future();
    job->submitted = Clock::now();
    input_.Push(job);
    const Completion completion = future.get();
    checksum_.fetch_xor(completion.checksum, std::memory_order_relaxed);
    return std::chrono::duration<double, std::milli>(completion.finished -
                                                     job->submitted)
        .count();
  }

  void Stop() override {
    if (stopped_.exchange(true)) return;
    input_.Close();
    if (device_worker_.joinable()) device_worker_.join();
    packed_.Close();
    if (unpack_worker_.joinable()) unpack_worker_.join();
  }

  const StageSums& Sums() const override { return sums_; }

 private:
  void RunDevice() {
    std::shared_ptr<Job> job;
    while (input_.Pop(&job)) {
      job->packed_result = pim_->AnswerPacked(job->query);
      sums_.Add(pim_->LastAnswerTiming());
      packed_.Push(job);
    }
  }

  void RunUnpack() {
    std::shared_ptr<Job> job;
    while (packed_.Pop(&job)) {
      const auto start = Clock::now();
      auto result = unpacker_.Unpack(job->packed_result);
      sums_.pipeline_unpack_ns += static_cast<uint64_t>(
          std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() -
                                                               start)
              .count());
      job->completion.set_value(Completion{Clock::now(),
                                           ResultChecksum(result)});
    }
  }

  emvp::PimContext* pim_;
  PackedResultUnpacker unpacker_;
  BlockingQueue<std::shared_ptr<Job>> input_;
  BlockingQueue<std::shared_ptr<Job>> packed_;
  std::thread device_worker_;
  std::thread unpack_worker_;
  StageSums sums_;
  std::atomic<bool> stopped_{false};
  std::atomic<uint64_t> checksum_{0};
};

double Percentile(std::vector<double> values, double percentile) {
  if (values.empty()) return 0.0;
  std::sort(values.begin(), values.end());
  const double rank = percentile / 100.0 * (values.size() - 1u);
  const size_t lower = static_cast<size_t>(rank);
  const size_t upper = std::min(lower + 1u, values.size() - 1u);
  const double fraction = rank - lower;
  return values[lower] + fraction * (values[upper] - values[lower]);
}

struct RunResult {
  double wall_seconds = 0.0;
  double qps = 0.0;
  double mean_ms = 0.0;
  double p50_ms = 0.0;
  double p95_ms = 0.0;
  double p99_ms = 0.0;
  StageSums stages;
};

RunResult RunLoad(Executor* executor,
                  const std::vector<emvp::SlsnQuery>& queries,
                  int concurrency, int total_requests) {
  total_requests = std::max(total_requests, concurrency);
  StartGate gate(concurrency);
  std::vector<std::vector<double>> worker_latencies(
      static_cast<size_t>(concurrency));
  std::vector<std::thread> clients;
  clients.reserve(static_cast<size_t>(concurrency));

  const int base = total_requests / concurrency;
  const int remainder = total_requests % concurrency;
  for (int worker = 0; worker < concurrency; ++worker) {
    clients.emplace_back([&, worker] {
      const int count = base + (worker < remainder ? 1 : 0);
      auto& latencies = worker_latencies[static_cast<size_t>(worker)];
      latencies.reserve(static_cast<size_t>(count));
      gate.ArriveAndWait();
      for (int request = 0; request < count; ++request) {
        const size_t query_index =
            (static_cast<size_t>(request) * concurrency + worker) %
            queries.size();
        latencies.push_back(
            executor->Submit(queries[query_index].vec.data()));
      }
    });
  }

  gate.WaitUntilReady();
  const auto wall_start = Clock::now();
  gate.Open();
  for (auto& client : clients) client.join();
  const auto wall_end = Clock::now();
  executor->Stop();

  std::vector<double> latencies;
  latencies.reserve(static_cast<size_t>(total_requests));
  for (auto& local : worker_latencies) {
    latencies.insert(latencies.end(), local.begin(), local.end());
  }

  RunResult result;
  result.wall_seconds =
      std::chrono::duration<double>(wall_end - wall_start).count();
  result.qps = latencies.size() / result.wall_seconds;
  result.mean_ms =
      std::accumulate(latencies.begin(), latencies.end(), 0.0) /
      latencies.size();
  result.p50_ms = Percentile(latencies, 50.0);
  result.p95_ms = Percentile(latencies, 95.0);
  result.p99_ms = Percentile(latencies, 99.0);
  result.stages = executor->Sums();
  return result;
}

double AverageMs(uint64_t nanoseconds, uint64_t samples) {
  return samples == 0 ? 0.0
                      : static_cast<double>(nanoseconds) /
                            (1.0e6 * static_cast<double>(samples));
}

bool IsRnsBinary(const std::string& path) {
  return path.find("dpu_gemv_rns") != std::string::npos;
}

void WriteResult(std::ostream& out, const std::string& mode,
                 int concurrency, int repetition, int requests,
                 uint32_t nr_dpus, const RunResult& result) {
  const auto& stages = result.stages;
  out << mode << ',' << concurrency << ',' << repetition << ',' << requests
      << ',' << nr_dpus << ',' << std::setprecision(10) << result.wall_seconds
      << ',' << result.qps << ',' << result.mean_ms << ',' << result.p50_ms
      << ',' << result.p95_ms << ',' << result.p99_ms << ','
      << AverageMs(stages.pack_ns, stages.samples) << ','
      << AverageMs(stages.h2d_ns, stages.samples) << ','
      << AverageMs(stages.kernel_ns, stages.samples) << ','
      << AverageMs(stages.d2h_ns, stages.samples) << ','
      << AverageMs(stages.reconstruct_ns, stages.samples) << ','
      << AverageMs(stages.pim_unpack_ns, stages.samples) << ','
      << AverageMs(stages.pipeline_unpack_ns, stages.samples) << '\n';
}

}  // namespace

int main(int argc, char** argv) {
  try {
    const Options options = ParseOptions(argc, argv);

#ifdef _OPENMP
    omp_set_dynamic(0);
    omp_set_num_threads(1);
#endif

    const uint64_t db_bytes = static_cast<uint64_t>(options.db_gib) << 30;
    const uint64_t row_bytes =
        static_cast<uint64_t>(options.l_cols) * sizeof(uint32_t);
    const uint32_t m_rows =
        static_cast<uint32_t>((db_bytes + row_bytes - 1u) / row_bytes);
    const auto derived = emvp::GetSlsnParams(
        kSecurityBits, kExpansionFactor, options.l_cols, m_rows);

    std::cerr << "Generating encoded matrix " << derived.m << " x "
              << derived.n << "...\n";
    auto encoded_matrix = emvp::GeneratePrimeFieldMatrix(
        derived.m, derived.n, kPrime, kSeed);
    std::vector<emvp::SlsnQuery> queries;
    queries.reserve(kQueryPoolSize);
    for (uint32_t i = 0; i < kQueryPoolSize; ++i) {
      queries.push_back(
          emvp::SlsnQuery{emvp::RandomPrimeFieldVector(derived.n, kPrime)});
    }

    emvp::PimContext pim(options.nr_dpus, options.dpu_binary.c_str());
    pim.LoadMatrix(encoded_matrix, derived.s, kPrime);
    const uint32_t actual_dpus = pim.NumDpus();
    PackedResultUnpacker unpacker(derived.m, derived.s, actual_dpus,
                                  IsRnsBinary(options.dpu_binary));

    // Validate the experimental unpacker before collecting measurements.
    const auto expected = pim.Answer(queries.front().vec.data());
    const auto packed = pim.AnswerPacked(queries.front().vec.data());
    const auto unpacked = unpacker.Unpack(packed);
    if (expected != unpacked) {
      throw std::runtime_error(
          "experimental packed-result unpacker failed validation");
    }

    std::ofstream file;
    std::ostream* output = &std::cout;
    if (!options.output.empty()) {
      file.open(options.output);
      if (!file) {
        throw std::runtime_error("cannot open output: " + options.output);
      }
      output = &file;
    }
    *output << "mode,concurrency,repetition,requests,nr_dpus,wall_seconds,qps,"
               "mean_ms,p50_ms,p95_ms,p99_ms,pack_ms,h2d_ms,kernel_ms,d2h_ms,"
               "reconstruct_ms,pim_unpack_ms,pipeline_unpack_ms\n";

    const std::vector<std::string> modes =
        options.mode == "both"
            ? std::vector<std::string>{"serialized", "pipeline"}
            : std::vector<std::string>{options.mode};
    for (const std::string& mode : modes) {
      for (const int concurrency : options.concurrency) {
        for (int repetition = 1; repetition <= options.repetitions;
             ++repetition) {
          // Keep setup and a fresh unmeasured warmup outside the timed region.
          (void)pim.Answer(queries.front().vec.data());

          std::unique_ptr<Executor> executor;
          if (mode == "serialized") {
            executor = std::make_unique<SerializedExecutor>(&pim);
          } else {
            executor = std::make_unique<PipelineExecutor>(&pim, unpacker);
          }
          const RunResult result = RunLoad(
              executor.get(), queries, concurrency, options.requests);
          WriteResult(*output, mode, concurrency, repetition,
                      std::max(options.requests, concurrency), actual_dpus,
                      result);
          output->flush();
          std::cerr << mode << " concurrency=" << concurrency
                    << " repetition=" << repetition << " qps=" << result.qps
                    << " mean_ms=" << result.mean_ms << '\n';
        }
      }
    }
  } catch (const std::exception& exception) {
    std::cerr << "Error: " << exception.what() << '\n';
    return 1;
  }
  return 0;
}
