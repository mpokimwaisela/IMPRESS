// Per-routine benchmarks for the SLSN MVP pipeline.
//
// Benchmarks for the PIM evaluation figures:
//   pim_evaluation:     BM_PimTaskletScale* and BM_PimAnswerDpusScale*
//   pim_prime_sweep:    BM_PimPrimeSweep*
//
// Build:
//   cmake -S src -B build -DENABLE_PIM=ON && cmake --build build -j --target slsn_mvp_bench
//
// Run all benchmarks:
//   ./build/emvp/slsn_mvp_bench
//
// JSON output:
//   ./build/emvp/slsn_mvp_bench --benchmark_format=json --benchmark_out=results.json

#include <algorithm>
#include <array>
#include <cctype>
#include <cstdint>
#include <cstdlib>
#include <chrono>
#include <exception>
#include <map>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include <benchmark/benchmark.h>

#include "field.h"
#include "slsn_mvp.h"
#include "utils.h"
#include "mvp/mvp.h"

#ifdef _OPENMP
#include <omp.h>
#endif

#ifdef ENABLE_PIM
#include "pim_accelerator.h"
#endif

namespace {

//
// Parameters
// 
constexpr double   kSecurityBits    = 128.0;
constexpr double   kExpansionFactor = 1.25;
constexpr uint32_t kPrime           = 65537;
constexpr int64_t  kSeed            = 1;
constexpr uint32_t kDefaultDbL      = 1u << 14;
constexpr std::array<uint32_t, 6> kDefaultDbGiBs{{1, 5, 10, 15, 20, 25}};
constexpr std::array<int, 5> kDefaultDpuCounts{{32, 64, 128, 256, 509}};
constexpr std::array<int, 7> kDefaultConcurrentQueries{{1, 2, 4, 8, 16, 32, 64}};
constexpr size_t kConcurrentQueryPoolSize = 64;

struct DbSizePreset {
  uint32_t db_gib = 0;
  uint32_t m_rows = 0;
  uint32_t l_cols = 0;
};

std::string TrimAsciiWhitespace(std::string token) {
  token.erase(
      std::remove_if(token.begin(), token.end(),
                     [](unsigned char c) { return std::isspace(c) != 0; }),
      token.end());
  return token;
}

std::vector<int64_t> ParsePositiveCsvEnv(
    const char* env_name, const std::vector<int64_t>& defaults) {
  const char* raw = std::getenv(env_name);
  if (raw == nullptr || *raw == '\0') {
    return defaults;
  }

  std::vector<int64_t> values;
  std::stringstream stream(raw);
  std::string token;
  while (std::getline(stream, token, ',')) {
    token = TrimAsciiWhitespace(std::move(token));
    if (token.empty()) {
      continue;
    }
    try {
      const int64_t value = std::stoll(token);
      if (value > 0) {
        values.push_back(value);
      }
    } catch (const std::exception&) {
    }
  }

  if (values.empty()) {
    return defaults;
  }

  std::sort(values.begin(), values.end());
  values.erase(std::unique(values.begin(), values.end()), values.end());
  return values;
}

uint32_t ParseUintEnv(const char* env_name, uint32_t default_value) {
  const char* raw = std::getenv(env_name);
  if (raw == nullptr || *raw == '\0') {
    return default_value;
  }

  try {
    const auto parsed = std::stoll(TrimAsciiWhitespace(raw));
    if (parsed >= 0) {
      return static_cast<uint32_t>(parsed);
    }
  } catch (const std::exception&) {
  }

  return default_value;
}

std::vector<int64_t> DefaultDbGiBs() {
  return std::vector<int64_t>(kDefaultDbGiBs.begin(), kDefaultDbGiBs.end());
}

std::vector<int64_t> DefaultDpuCounts() {
  return std::vector<int64_t>(kDefaultDpuCounts.begin(),
                              kDefaultDpuCounts.end());
}

std::vector<int64_t> DefaultConcurrentQueries() {
  return std::vector<int64_t>(kDefaultConcurrentQueries.begin(),
                              kDefaultConcurrentQueries.end());
}

DbSizePreset MakeDbSizePreset(uint32_t db_gib, uint32_t l_cols) {
  const uint64_t db_bytes = static_cast<uint64_t>(db_gib) << 30;
  const uint64_t row_bytes = static_cast<uint64_t>(l_cols) * sizeof(uint32_t);
  const uint64_t m_rows = (db_bytes + row_bytes - 1u) / row_bytes;
  return DbSizePreset{
      db_gib,
      static_cast<uint32_t>(m_rows),
      l_cols,
  };
}

std::vector<DbSizePreset> GetDbSizePresets() {
  const uint32_t l_cols = ParseUintEnv("EMVP_BENCH_DB_L", kDefaultDbL);
  const auto db_gibs =
      ParsePositiveCsvEnv("EMVP_BENCH_DB_GIBS", DefaultDbGiBs());

  std::vector<DbSizePreset> presets;
  presets.reserve(db_gibs.size());
  for (const int64_t db_gib : db_gibs) {
    presets.push_back(MakeDbSizePreset(static_cast<uint32_t>(db_gib), l_cols));
  }
  return presets;
}

DbSizePreset GetScalingDbPreset() {
  const uint32_t scale_db_gib = ParseUintEnv("EMVP_BENCH_SCALE_DB_GIB", 2);
  const uint32_t l_cols = ParseUintEnv("EMVP_BENCH_DB_L", kDefaultDbL);
  return MakeDbSizePreset(scale_db_gib, l_cols);
}

emvp::SlsnDerivedParams GetBenchParamsForDims(uint32_t m_rows,
                                                uint32_t l_cols) {
  return emvp::GetSlsnParams(kSecurityBits, kExpansionFactor, l_cols, m_rows);
}

emvp::SlsnParams MakeSlsnParams(const emvp::SlsnDerivedParams& d) {
  emvp::SlsnParams params(kPrime);
  params.s = d.s;
  params.b = d.b;
  params.k = d.k;
  params.l = d.l;
  params.n = d.n;
  params.m = d.m;
  return params;
}

void ReportSizeCounters(benchmark::State& state,
                        const emvp::SlsnDerivedParams& d) {
  const double mib = 1024.0 * 1024.0;
  const double gib = 1024.0 * 1024.0 * 1024.0;
  const double kib = 1024.0;
  state.counters["m_rows"] = static_cast<double>(d.m);
  state.counters["l_cols"] = static_cast<double>(d.l);
  state.counters["n_cols"] = static_cast<double>(d.n);
  state.counters["s_blocks"] = static_cast<double>(d.s);
  state.counters["db_mb"] =
      static_cast<double>(d.m) * d.l * sizeof(uint32_t) / mib;
  state.counters["db_gib"] =
      static_cast<double>(d.m) * d.l * sizeof(uint32_t) / gib;
  state.counters["encoded_mb"] =
      static_cast<double>(d.m) * d.n * sizeof(uint32_t) / mib;
  state.counters["encoded_gib"] =
      static_cast<double>(d.m) * d.n * sizeof(uint32_t) / gib;
  state.counters["query_kib"] =
      static_cast<double>(d.n) * sizeof(uint32_t) / kib;
  state.counters["response_mb"] =
      static_cast<double>(d.s) * d.m * sizeof(uint32_t) / mib;
}

void ApplyDbSizePresetArgs(benchmark::internal::Benchmark* benchmark_def) {
  benchmark_def->ArgNames({"m_rows", "l_cols"});
  for (const auto& preset : GetDbSizePresets()) {
    benchmark_def->Args({static_cast<int64_t>(preset.m_rows),
                         static_cast<int64_t>(preset.l_cols)});
  }
}

void ApplyDpuScaleArgs(benchmark::internal::Benchmark* benchmark_def) {
  const auto preset = GetScalingDbPreset();
  benchmark_def->ArgNames({"nr_dpus", "m_rows", "l_cols"});
  for (const int64_t nr_dpus :
       ParsePositiveCsvEnv("EMVP_BENCH_DPU_COUNTS", DefaultDpuCounts())) {
    benchmark_def->Args({nr_dpus,
                         static_cast<int64_t>(preset.m_rows),
                         static_cast<int64_t>(preset.l_cols)});
  }
}

// Register one fixed database with several numbers of simultaneous Answer
// calls. Google Benchmark owns the outer worker threads; each worker configures
// its own OpenMP team for the parallel regions inside SlsnMVP::Answer.
void ApplyConcurrentAnswerArgs(
    benchmark::internal::Benchmark* benchmark_def) {
  const auto preset = GetScalingDbPreset();
  const int64_t threads_per_query = static_cast<int64_t>(
      ParseUintEnv("EMVP_BENCH_THREADS_PER_QUERY", 1));
  benchmark_def->ArgNames({"m_rows", "l_cols", "threads_per_query"});
  benchmark_def->Args({static_cast<int64_t>(preset.m_rows),
                       static_cast<int64_t>(preset.l_cols),
                       std::max<int64_t>(1, threads_per_query)});
  for (const int64_t concurrency : ParsePositiveCsvEnv(
           "EMVP_BENCH_CONCURRENCY", DefaultConcurrentQueries())) {
    if (concurrency > static_cast<int64_t>(kConcurrentQueryPoolSize)) {
      continue;
    }
    benchmark_def->Threads(static_cast<int>(concurrency));
  }
}

struct SharedCpuAnswerInput {
  explicit SharedCpuAnswerInput(const emvp::SlsnDerivedParams& derived)
      : d(derived),
        slsn(MakeSlsnParams(d)),
        encoded_matrix(
            emvp::GeneratePrimeFieldMatrix(d.m, d.n, kPrime, kSeed)) {
    client_queries.reserve(kConcurrentQueryPoolSize);
    for (size_t i = 0; i < kConcurrentQueryPoolSize; ++i) {
      client_queries.push_back(
          emvp::SlsnQuery{emvp::RandomPrimeFieldVector(d.n, kPrime)});
    }
  }

  emvp::SlsnDerivedParams d;
  emvp::SlsnMVP slsn;
  emvp::Matrix encoded_matrix;
  std::vector<emvp::SlsnQuery> client_queries;
};

// Retain one input per size for the process lifetime. In particular, do not
// allocate a copy of the encoded database for every concurrent query.
std::shared_ptr<const SharedCpuAnswerInput> GetSharedCpuAnswerInput(
    uint32_t m_rows, uint32_t l_cols) {
  using Key = std::pair<uint32_t, uint32_t>;
  static std::mutex mutex;
  static std::map<Key, std::shared_ptr<const SharedCpuAnswerInput>> inputs;

  std::lock_guard<std::mutex> lock(mutex);
  const Key key{m_rows, l_cols};
  auto it = inputs.find(key);
  if (it == inputs.end()) {
    auto input = std::make_shared<const SharedCpuAnswerInput>(
        GetBenchParamsForDims(m_rows, l_cols));
    it = inputs.emplace(key, std::move(input)).first;
  }
  return it->second;
}

}  // namespace

// ---------------------------------------------------------------------------
// BM_AnswerDbPreset – CPU Answer at explicit DB sizes (CPU baseline).
// ---------------------------------------------------------------------------
static void BM_AnswerDbPreset(benchmark::State& state) {
  const auto d = GetBenchParamsForDims(static_cast<uint32_t>(state.range(0)),
                                       static_cast<uint32_t>(state.range(1)));
  emvp::SlsnMVP slsn(MakeSlsnParams(d));
  auto encoded_matrix =
      emvp::GeneratePrimeFieldMatrix(d.m, d.n, kPrime, kSeed);
  auto query_vec = emvp::RandomPrimeFieldVector(d.n, kPrime);
  emvp::SlsnQuery client_query{query_vec};

  for (auto _ : state) {
    auto response = slsn.Answer(encoded_matrix, client_query);
    benchmark::DoNotOptimize(response.data());
  }

  ReportSizeCounters(state, d);
}
BENCHMARK(BM_AnswerDbPreset)->Apply(ApplyDbSizePresetArgs);

// ---------------------------------------------------------------------------
// BM_ConcurrentAnswer – concurrent in-process CPU Answer calls.
//
// The encoded matrix and query are shared and read-only. Each benchmark worker
// issues one Answer at a time, so the Google Benchmark thread count is exactly
// the number of outstanding EMVP queries. Answer itself continues to use its
// normal OpenMP parallel region with threads_per_query workers.
// ---------------------------------------------------------------------------
static void BM_ConcurrentAnswer(benchmark::State& state) {
  const uint32_t m_rows = static_cast<uint32_t>(state.range(0));
  const uint32_t l_cols = static_cast<uint32_t>(state.range(1));
  const int threads_per_query = static_cast<int>(state.range(2));

#ifdef _OPENMP
  omp_set_dynamic(0);
  omp_set_num_threads(threads_per_query);
#else
  if (threads_per_query > 1) {
    state.SkipWithError(
        "threads_per_query > 1 requires a build with OpenMP enabled");
    return;
  }
#endif

  const auto input = GetSharedCpuAnswerInput(m_rows, l_cols);
  const auto& client_query = input->client_queries.at(
      static_cast<size_t>(state.thread_index()));

  // Initialize the calling thread's OpenMP team before measurement.
  {
    auto response = input->slsn.Answer(input->encoded_matrix, client_query);
    benchmark::DoNotOptimize(response.data());
  }

  double total_query_seconds = 0.0;
  for (auto _ : state) {
    const auto start = std::chrono::steady_clock::now();
    auto response = input->slsn.Answer(input->encoded_matrix, client_query);
    total_query_seconds +=
        std::chrono::duration<double>(std::chrono::steady_clock::now() - start)
            .count();
    benchmark::DoNotOptimize(response.data());
  }

  const double mean_query_ms = state.iterations() > 0
      ? total_query_seconds * 1000.0 /
            static_cast<double>(state.iterations())
      : 0.0;
  state.counters["concurrency"] = benchmark::Counter(
      static_cast<double>(state.threads()), benchmark::Counter::kAvgThreads);
  state.counters["threads_per_query"] = benchmark::Counter(
      static_cast<double>(threads_per_query), benchmark::Counter::kAvgThreads);
  state.counters["mean_query_ms"] = benchmark::Counter(
      mean_query_ms, benchmark::Counter::kAvgThreads);
  state.SetItemsProcessed(state.iterations());
}
BENCHMARK(BM_ConcurrentAnswer)
    ->Apply(ApplyConcurrentAnswerArgs)
    ->UseRealTime();

// ---------------------------------------------------------------------------
// PIM benchmarks – only compiled when ENABLE_PIM=ON.
// ---------------------------------------------------------------------------
#ifdef ENABLE_PIM

#ifndef DPU_BINARY_DIR
#define DPU_BINARY_DIR "."
#endif

static const std::string kDpuBinaryFixed =
    std::string(DPU_BINARY_DIR) + "/dpu_gemv_fermat.bin";
static const std::string kDpuBinaryNormal =
    std::string(DPU_BINARY_DIR) + "/dpu_gemv.bin";
static const std::string kDpuBinaryRns =
    std::string(DPU_BINARY_DIR) + "/dpu_gemv_rns.bin";

constexpr std::array<int, 6> kDefaultTaskletCounts{{1, 2, 4, 8, 12, 16}};

std::vector<int64_t> DefaultTaskletCounts() {
  return std::vector<int64_t>(kDefaultTaskletCounts.begin(),
                              kDefaultTaskletCounts.end());
}

std::string TaskletBinary(const char* base_name, int tasklets) {
  std::string path = std::string(DPU_BINARY_DIR) + "/" + base_name;
  if (tasklets != 16) {
    path += "_t" + std::to_string(tasklets);
  }
  path += ".bin";
  return path;
}

void ApplyTaskletScaleArgs(benchmark::internal::Benchmark* benchmark_def) {
  const auto preset = GetScalingDbPreset();
  benchmark_def->ArgNames({"tasklets", "m_rows", "l_cols"});
  for (const int64_t tasklets :
       ParsePositiveCsvEnv("EMVP_BENCH_TASKLET_COUNTS",
                           DefaultTaskletCounts())) {
    benchmark_def->Args({tasklets,
                         static_cast<int64_t>(preset.m_rows),
                         static_cast<int64_t>(preset.l_cols)});
  }
}

void ReportPimAnswerCounters(benchmark::State& state,
                             uint64_t total_pack_ns,
                             uint64_t total_h2d_ns,
                             uint64_t total_kernel_ns,
                             uint64_t total_d2h_ns,
                             uint64_t total_result_reconstruct_ns,
                             uint64_t total_unpack_ns,
                             int64_t iterations,
                             uint32_t nr_dpus) {
  if (iterations > 0) {
    const double pack_ms =
        static_cast<double>(total_pack_ns) / (1e6 * iterations);
    const double h2d_ms =
        static_cast<double>(total_h2d_ns) / (1e6 * iterations);
    const double kernel_ms =
        static_cast<double>(total_kernel_ns) / (1e6 * iterations);
    const double d2h_ms =
        static_cast<double>(total_d2h_ns) / (1e6 * iterations);
    const double result_reconstruct_ms =
        static_cast<double>(total_result_reconstruct_ns) / (1e6 * iterations);
    const double unpack_ms =
        static_cast<double>(total_unpack_ns) / (1e6 * iterations);
    state.counters["pack_query_ms"] = pack_ms;
    state.counters["h2d_query_ms"] = h2d_ms;
    state.counters["kernel_ms"] = kernel_ms;
    state.counters["d2h_result_ms"] = d2h_ms;
    state.counters["result_reconstruct_ms"] = result_reconstruct_ms;
    state.counters["unpack_ms"] = unpack_ms;
    state.counters["transfer_ms"] = pack_ms + h2d_ms + d2h_ms + unpack_ms;
  }
  state.counters["nr_dpus"] = static_cast<double>(nr_dpus);
}

void RunPimAnswerBenchmark(benchmark::State& state,
                           const emvp::SlsnDerivedParams& d,
                           uint32_t requested_dpus,
                           const char* dpu_binary,
                           uint32_t prime = kPrime) {
  try {
    auto encoded_matrix =
        emvp::GeneratePrimeFieldMatrix(d.m, d.n, prime, kSeed);
    auto query_vec = emvp::RandomPrimeFieldVector(d.n, prime);

    emvp::PimContext pim(requested_dpus, dpu_binary);
    pim.LoadMatrix(encoded_matrix, d.s, prime);

    uint64_t total_pack_ns = 0;
    uint64_t total_h2d_ns = 0;
    uint64_t total_kernel_ns = 0;
    uint64_t total_d2h_ns = 0;
    uint64_t total_result_reconstruct_ns = 0;
    uint64_t total_unpack_ns = 0;
    int64_t iterations = 0;

    for (auto _ : state) {
      const auto& response = pim.AnswerView(query_vec.data());
      benchmark::DoNotOptimize(response.data());
      benchmark::DoNotOptimize(response.size());

      const auto t = pim.LastAnswerTiming();
      total_pack_ns += t.pack_query_ns;
      total_h2d_ns += t.h2d_query_ns;
      total_kernel_ns += t.kernel_ns;
      total_d2h_ns += t.d2h_result_ns;
      total_result_reconstruct_ns += t.result_reconstruct_ns;
      total_unpack_ns += t.unpack_result_ns;
      ++iterations;
    }

    ReportPimAnswerCounters(state, total_pack_ns, total_h2d_ns,
                            total_kernel_ns, total_d2h_ns,
                            total_result_reconstruct_ns, total_unpack_ns,
                            iterations, pim.NumDpus());
    ReportSizeCounters(state, d);
  } catch (const std::exception& e) {
    state.SkipWithError(e.what());
  }
}

// ---------------------------------------------------------------------------
// BM_PimAnswerDbPreset – PIM Answer (Fermat) across explicit DB sizes.
// ---------------------------------------------------------------------------
static void BM_PimAnswerDbPreset(benchmark::State& state) {
  const auto d = GetBenchParamsForDims(static_cast<uint32_t>(state.range(0)),
                                       static_cast<uint32_t>(state.range(1)));
  RunPimAnswerBenchmark(state, d, ParseUintEnv("EMVP_BENCH_SIZE_DPUS", 0),
                        kDpuBinaryFixed.c_str());
}
BENCHMARK(BM_PimAnswerDbPreset)->Apply(ApplyDbSizePresetArgs);

// ---------------------------------------------------------------------------
// BM_PimAnswerDbPresetNormal – PIM Answer (Naive) across explicit DB sizes.
// ---------------------------------------------------------------------------
static void BM_PimAnswerDbPresetNormal(benchmark::State& state) {
  const auto d = GetBenchParamsForDims(static_cast<uint32_t>(state.range(0)),
                                       static_cast<uint32_t>(state.range(1)));
  RunPimAnswerBenchmark(state, d, ParseUintEnv("EMVP_BENCH_SIZE_DPUS", 0),
                        kDpuBinaryNormal.c_str());
}
BENCHMARK(BM_PimAnswerDbPresetNormal)->Apply(ApplyDbSizePresetArgs);

// ---------------------------------------------------------------------------
// BM_PimAnswerDbPresetRns – PIM Answer (RNS) across explicit DB sizes.
// ---------------------------------------------------------------------------
static void BM_PimAnswerDbPresetRns(benchmark::State& state) {
  const auto d = GetBenchParamsForDims(static_cast<uint32_t>(state.range(0)),
                                       static_cast<uint32_t>(state.range(1)));
  RunPimAnswerBenchmark(state, d, ParseUintEnv("EMVP_BENCH_SIZE_DPUS", 0),
                        kDpuBinaryRns.c_str());
}
BENCHMARK(BM_PimAnswerDbPresetRns)->Apply(ApplyDbSizePresetArgs);

// ---------------------------------------------------------------------------
// BM_PimAnswerDpusScale – PIM Answer (Fermat) DPU scaling.
// ---------------------------------------------------------------------------
static void BM_PimAnswerDpusScale(benchmark::State& state) {
  const uint32_t nr_dpus = static_cast<uint32_t>(state.range(0));
  const auto d = GetBenchParamsForDims(static_cast<uint32_t>(state.range(1)),
                                       static_cast<uint32_t>(state.range(2)));
  RunPimAnswerBenchmark(state, d, nr_dpus, kDpuBinaryFixed.c_str());
}
BENCHMARK(BM_PimAnswerDpusScale)->Apply(ApplyDpuScaleArgs);

// ---------------------------------------------------------------------------
// BM_PimAnswerDpusScaleRns – PIM Answer (RNS) DPU scaling.
// ---------------------------------------------------------------------------
static void BM_PimAnswerDpusScaleRns(benchmark::State& state) {
  const uint32_t nr_dpus = static_cast<uint32_t>(state.range(0));
  const auto d = GetBenchParamsForDims(static_cast<uint32_t>(state.range(1)),
                                       static_cast<uint32_t>(state.range(2)));
  RunPimAnswerBenchmark(state, d, nr_dpus, kDpuBinaryRns.c_str());
}
BENCHMARK(BM_PimAnswerDpusScaleRns)->Apply(ApplyDpuScaleArgs);

// ---------------------------------------------------------------------------
// BM_PimAnswerDpusScaleNormal – PIM Answer (Naive) DPU scaling.
// ---------------------------------------------------------------------------
static void BM_PimAnswerDpusScaleNormal(benchmark::State& state) {
  const uint32_t nr_dpus = static_cast<uint32_t>(state.range(0));
  const auto d = GetBenchParamsForDims(static_cast<uint32_t>(state.range(1)),
                                       static_cast<uint32_t>(state.range(2)));
  RunPimAnswerBenchmark(state, d, nr_dpus, kDpuBinaryNormal.c_str());
}
BENCHMARK(BM_PimAnswerDpusScaleNormal)->Apply(ApplyDpuScaleArgs);

// ---------------------------------------------------------------------------
// Prime-modulus sweep: vary the prime field over a fixed (DB, DPU) point.
// Only Naive and RNS sweep — Fermat is locked to p = 65537.
// ---------------------------------------------------------------------------
constexpr std::array<int64_t, 5> kDefaultPrimes{{
    65537, 786433, 7340033, 469762049, 998244353,
}};

std::vector<int64_t> DefaultPrimes() {
  return std::vector<int64_t>(kDefaultPrimes.begin(), kDefaultPrimes.end());
}

void ApplyPrimeSweepArgs(benchmark::internal::Benchmark* benchmark_def) {
  const auto preset = GetScalingDbPreset();
  benchmark_def->ArgNames({"prime", "m_rows", "l_cols"});
  for (const int64_t prime :
       ParsePositiveCsvEnv("EMVP_BENCH_PRIMES", DefaultPrimes())) {
    benchmark_def->Args({prime,
                         static_cast<int64_t>(preset.m_rows),
                         static_cast<int64_t>(preset.l_cols)});
  }
}

static void BM_PimPrimeSweepNormal(benchmark::State& state) {
  const uint32_t prime = static_cast<uint32_t>(state.range(0));
  const auto d = GetBenchParamsForDims(static_cast<uint32_t>(state.range(1)),
                                       static_cast<uint32_t>(state.range(2)));
  RunPimAnswerBenchmark(state, d, ParseUintEnv("EMVP_BENCH_SIZE_DPUS", 0),
                        kDpuBinaryNormal.c_str(), prime);
  state.counters["prime"] = static_cast<double>(prime);
}
BENCHMARK(BM_PimPrimeSweepNormal)->Apply(ApplyPrimeSweepArgs);

static void BM_PimPrimeSweepRns(benchmark::State& state) {
  const uint32_t prime = static_cast<uint32_t>(state.range(0));
  const auto d = GetBenchParamsForDims(static_cast<uint32_t>(state.range(1)),
                                       static_cast<uint32_t>(state.range(2)));
  RunPimAnswerBenchmark(state, d, ParseUintEnv("EMVP_BENCH_SIZE_DPUS", 0),
                        kDpuBinaryRns.c_str(), prime);
  state.counters["prime"] = static_cast<double>(prime);
}
BENCHMARK(BM_PimPrimeSweepRns)->Apply(ApplyPrimeSweepArgs);

// ---------------------------------------------------------------------------
// Tasklet scaling benchmarks – vary NR_TASKLETS at a fixed DB size.
// ---------------------------------------------------------------------------
static void BM_PimTaskletScaleFermat(benchmark::State& state) {
  const int tasklets = static_cast<int>(state.range(0));
  const auto d = GetBenchParamsForDims(static_cast<uint32_t>(state.range(1)),
                                       static_cast<uint32_t>(state.range(2)));
  const auto bin = TaskletBinary("dpu_gemv_fermat", tasklets);
  RunPimAnswerBenchmark(state, d, ParseUintEnv("EMVP_BENCH_SIZE_DPUS", 0),
                        bin.c_str());
  state.counters["tasklets"] = static_cast<double>(tasklets);
}
BENCHMARK(BM_PimTaskletScaleFermat)->Apply(ApplyTaskletScaleArgs);

static void BM_PimTaskletScaleNormal(benchmark::State& state) {
  const int tasklets = static_cast<int>(state.range(0));
  const auto d = GetBenchParamsForDims(static_cast<uint32_t>(state.range(1)),
                                       static_cast<uint32_t>(state.range(2)));
  const auto bin = TaskletBinary("dpu_gemv", tasklets);
  RunPimAnswerBenchmark(state, d, ParseUintEnv("EMVP_BENCH_SIZE_DPUS", 0),
                        bin.c_str());
  state.counters["tasklets"] = static_cast<double>(tasklets);
}
BENCHMARK(BM_PimTaskletScaleNormal)->Apply(ApplyTaskletScaleArgs);

static void BM_PimTaskletScaleRns(benchmark::State& state) {
  const int tasklets = static_cast<int>(state.range(0));
  const auto d = GetBenchParamsForDims(static_cast<uint32_t>(state.range(1)),
                                       static_cast<uint32_t>(state.range(2)));
  const auto bin = TaskletBinary("dpu_gemv_rns", tasklets);
  RunPimAnswerBenchmark(state, d, ParseUintEnv("EMVP_BENCH_SIZE_DPUS", 0),
                        bin.c_str());
  state.counters["tasklets"] = static_cast<double>(tasklets);
}
BENCHMARK(BM_PimTaskletScaleRns)->Apply(ApplyTaskletScaleArgs);

#endif  // ENABLE_PIM
