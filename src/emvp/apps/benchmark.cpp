// Per-routine benchmarks for the SLSN MVP pipeline.
//
// Benchmarks for the PIM evaluation figure:
//   (a) Tasklet scaling:  BM_PimTaskletScale{Fermat,Normal,Rns}
//   (b) Kernel efficiency: BM_PimAnswerDbPreset{,Normal,Rns} + BM_AnswerDbPreset
//   (c) DPU scaling:      BM_PimAnswerDpusScale, BM_PimAnswerDpusScaleRns
//   (d) DB size:          BM_AnswerDbPreset (CPU) + BM_PimAnswerDbPreset{,Rns}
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
#include <exception>
#include <sstream>
#include <string>
#include <vector>

#include <benchmark/benchmark.h>

#include "field.h"
#include "slsn_mvp.h"
#include "utils.h"
#include "mvp/mvp.h"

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

static const std::string kDpuBinaryFermatPerf =
    std::string(DPU_BINARY_DIR) + "/dpu_gemv_fermat_perf.bin";
static const std::string kDpuBinaryNormalPerf =
    std::string(DPU_BINARY_DIR) + "/dpu_gemv_perf.bin";
static const std::string kDpuBinaryRnsPerf =
    std::string(DPU_BINARY_DIR) + "/dpu_gemv_rns_perf.bin";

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

// ---------------------------------------------------------------------------
// BM_PimKernelProfile{Normal,Fermat,Rns} – read PROF_* counters from the
// perf-instrumented DPU kernels. One point at EMVP_BENCH_PROFILE_DB_GIB
// (default 2 GiB) using all DPUs. Emits cycles/MAC and MRAM byte counters
// so the host doesn't have to guess them from wall-clock time.
// ---------------------------------------------------------------------------
void RunPimProfileBenchmark(benchmark::State& state,
                            const emvp::SlsnDerivedParams& d,
                            const char* dpu_binary,
                            int tasklets) {
  try {
    auto encoded_matrix =
        emvp::GeneratePrimeFieldMatrix(d.m, d.n, kPrime, kSeed);
    auto query_vec = emvp::RandomPrimeFieldVector(d.n, kPrime);

    emvp::PimContext pim(ParseUintEnv("EMVP_BENCH_SIZE_DPUS", 0), dpu_binary);
    pim.LoadMatrix(encoded_matrix, d.s, kPrime);

    uint64_t total_kernel_ns = 0;
    int64_t iterations = 0;
    for (auto _ : state) {
      const auto& response = pim.AnswerView(query_vec.data());
      benchmark::DoNotOptimize(response.data());
      benchmark::DoNotOptimize(response.size());
      total_kernel_ns += pim.LastAnswerTiming().kernel_ns;
      ++iterations;
    }

    const auto counters = pim.ReadProfileCounters(tasklets);
    state.counters["cycles_dpu"] = static_cast<double>(counters.cycles);
    state.counters["mram_read_bytes"] =
        static_cast<double>(counters.mram_read_bytes);
    state.counters["mram_write_bytes"] =
        static_cast<double>(counters.mram_write_bytes);
    state.counters["mac_count"] = static_cast<double>(counters.mac_count);
    if (iterations > 0) {
      state.counters["kernel_ms"] =
          static_cast<double>(total_kernel_ns) / (1e6 * iterations);
    }
    state.counters["nr_dpus"] = static_cast<double>(pim.NumDpus());
    ReportSizeCounters(state, d);
  } catch (const std::exception& e) {
    state.SkipWithError(e.what());
  }
}

void ApplyProfileDbArgs(benchmark::internal::Benchmark* benchmark_def) {
  const uint32_t db_gib = ParseUintEnv("EMVP_BENCH_PROFILE_DB_GIB", 2);
  const uint32_t l_cols = ParseUintEnv("EMVP_BENCH_DB_L", kDefaultDbL);
  const auto preset = MakeDbSizePreset(db_gib, l_cols);
  benchmark_def->ArgNames({"m_rows", "l_cols"});
  benchmark_def->Args({static_cast<int64_t>(preset.m_rows),
                       static_cast<int64_t>(preset.l_cols)});
}

// Tasklet counts must match NR_TASKLETS used to build each *_perf.bin
// (see src/emvp/CMakeLists.txt). Fermat is built with 12 because of its
// WRAM footprint; the others use 16.
static void BM_PimKernelProfileNormal(benchmark::State& state) {
  const auto d = GetBenchParamsForDims(static_cast<uint32_t>(state.range(0)),
                                       static_cast<uint32_t>(state.range(1)));
  RunPimProfileBenchmark(state, d, kDpuBinaryNormalPerf.c_str(), 16);
}
BENCHMARK(BM_PimKernelProfileNormal)->Apply(ApplyProfileDbArgs);

static void BM_PimKernelProfileFermat(benchmark::State& state) {
  const auto d = GetBenchParamsForDims(static_cast<uint32_t>(state.range(0)),
                                       static_cast<uint32_t>(state.range(1)));
  RunPimProfileBenchmark(state, d, kDpuBinaryFermatPerf.c_str(), 12);
}
BENCHMARK(BM_PimKernelProfileFermat)->Apply(ApplyProfileDbArgs);

static void BM_PimKernelProfileRns(benchmark::State& state) {
  const auto d = GetBenchParamsForDims(static_cast<uint32_t>(state.range(0)),
                                       static_cast<uint32_t>(state.range(1)));
  RunPimProfileBenchmark(state, d, kDpuBinaryRnsPerf.c_str(), 16);
}
BENCHMARK(BM_PimKernelProfileRns)->Apply(ApplyProfileDbArgs);

#endif  // ENABLE_PIM
