// Per-routine benchmarks for the SLSN MVP pipeline.
//
// Each benchmark generates bogus data for its inputs so it can run in
// isolation (no full-pipeline dependency).  The pattern mirrors the Go
// benchmarks in EMVP/mvp/mvp_test.go.
//
// Build:
//   cmake -S src -B build && cmake --build build -j --target slsn_mvp_bench
//
// Run all benchmarks:
//   ./build/slsn_mvp_bench
//
// Run a single benchmark:
//   ./build/slsn_mvp_bench --benchmark_filter=BM_Answer
//
// JSON output:
//   ./build/slsn_mvp_bench --benchmark_format=json --benchmark_out=results.json

#include <algorithm>
#include <array>
#include <cctype>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <sstream>
#include <string>
#include <vector>

#if defined(_OPENMP)
#include <omp.h>
#endif

#include <benchmark/benchmark.h>

#include "emvp/field.h"
#include "emvp/slsn_mvp.h"
#include "emvp/utils.h"
#include "mvp.h"  // native MatVecProduct for cleartext baseline

#ifdef ENABLE_PIM
#include "emvp/pim_accelerator.h"
#endif

namespace {

// ---------------------------------------------------------------------------
// Parameters – match the Go test defaults (l = 2^13, m = 2^13).
// The publication-style size sweep uses fixed l=2^14 and scales m to hit
// database sizes from 1 GiB upward.
// ---------------------------------------------------------------------------
constexpr double   kSecurityBits    = 128.0;
constexpr double   kExpansionFactor = 1.25;
constexpr uint32_t kPrime           = 65537;
constexpr int64_t  kSeed            = 1;
constexpr uint32_t kLogL            = 13;
constexpr uint32_t kLogM            = 13;
constexpr uint32_t kDefaultDbL      = 1u << 14;
constexpr std::array<uint32_t, 6> kDefaultDbGiBs{{1, 5, 10, 15, 20, 25}};
constexpr std::array<int, 7> kDefaultThreadCounts{{1, 2, 4, 8, 16, 32, 64}};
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

std::vector<int64_t> DefaultThreadCounts() {
  return std::vector<int64_t>(kDefaultThreadCounts.begin(),
                              kDefaultThreadCounts.end());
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
  const uint32_t scale_db_gib = ParseUintEnv("EMVP_BENCH_SCALE_DB_GIB", 1);
  const uint32_t l_cols = ParseUintEnv("EMVP_BENCH_DB_L", kDefaultDbL);
  return MakeDbSizePreset(scale_db_gib, l_cols);
}

emvp::SlsnDerivedParams GetBenchParams() {
  return emvp::GetSlsnParams(kSecurityBits, kExpansionFactor,
                               1u << kLogL, 1u << kLogM);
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

// Parameterized helper: derive params from (logM, logL) benchmark args.
emvp::SlsnDerivedParams GetBenchParamsForLogSize(int logM, int logL) {
  return emvp::GetSlsnParams(kSecurityBits, kExpansionFactor,
                               1u << logL, 1u << logM);
}

// Parameterized helper: derive params from explicit matrix dimensions.
emvp::SlsnDerivedParams GetBenchParamsForDims(uint32_t m_rows,
                                                uint32_t l_cols) {
  return emvp::GetSlsnParams(kSecurityBits, kExpansionFactor, l_cols, m_rows);
}

// Report DB and encoded-matrix sizes as custom counters.
void ReportSizeCounters(benchmark::State& state,
                        const emvp::SlsnDerivedParams& d) {
  const double kib = 1024.0;
  const double mib = 1024.0 * 1024.0;
  const double gib = 1024.0 * 1024.0 * 1024.0;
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

void ApplyThreadScaleArgs(benchmark::internal::Benchmark* benchmark_def) {
  const auto preset = GetScalingDbPreset();
  benchmark_def->ArgNames({"threads", "m_rows", "l_cols"});
  for (const int64_t threads :
       ParsePositiveCsvEnv("EMVP_BENCH_THREAD_COUNTS",
                           DefaultThreadCounts())) {
    benchmark_def->Args({threads,
                         static_cast<int64_t>(preset.m_rows),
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

// ===== Sweep dimension grid for parameterized online benchmarks =============
// logM ∈ {10, 12, 14, 16},  logL ∈ {10, 12, 14, 16}
// Largest point: m=64K, n≈80K → ~20 GB encoded matrix.
// Run only sweeps:  --benchmark_filter=Sweep
// =============================================================================

#define SWEEP_ARGS \
  ->ArgsProduct({{10, 12, 14, 16}, {10, 12, 14, 16}}) \
  ->ArgNames({"logM", "logL"})

#define THREAD_ARGS \
  ->Arg(1)->Arg(2)->Arg(4)->Arg(8)->Arg(16)->Arg(32)->Arg(64) \
  ->ArgName("threads")

// ---------------------------------------------------------------------------
// BM_CleartextMVP – baseline: plain matrix-vector product (no SLSN overhead).
// Mirrors Go BenchmarkCleartextServerExecution.
// ---------------------------------------------------------------------------
static void BM_CleartextMVP(benchmark::State& state) {
  const auto d = GetBenchParams();
  auto matrix = emvp::GeneratePrimeFieldMatrix(d.m, d.l, kPrime, kSeed);
  auto query  = emvp::RandomPrimeFieldVector(d.l, kPrime);
  std::vector<uint32_t> result(d.m, 0);

  for (auto _ : state) {
    MatVecProduct(matrix.data.data(), query.data(), result.data(),
                  d.m, d.l, kPrime);
    benchmark::DoNotOptimize(result.data());
  }
}
BENCHMARK(BM_CleartextMVP);

// ---------------------------------------------------------------------------
// BM_CleartextMVPThreads – cleartext MVP varying OpenMP thread count.
// ---------------------------------------------------------------------------
static void BM_CleartextMVPThreads(benchmark::State& state) {
  const int nthreads = static_cast<int>(state.range(0));
#if defined(_OPENMP)
  const int saved = omp_get_max_threads();
  omp_set_num_threads(nthreads);
#endif

  const auto d = GetBenchParams();
  auto matrix = emvp::GeneratePrimeFieldMatrix(d.m, d.l, kPrime, kSeed);
  auto query  = emvp::RandomPrimeFieldVector(d.l, kPrime);
  std::vector<uint32_t> result(d.m, 0);

  for (auto _ : state) {
    MatVecProduct(matrix.data.data(), query.data(), result.data(),
                  d.m, d.l, kPrime);
    benchmark::DoNotOptimize(result.data());
  }

  state.counters["threads"] = nthreads;
#if defined(_OPENMP)
  omp_set_num_threads(saved);
#endif
}
BENCHMARK(BM_CleartextMVPThreads) THREAD_ARGS;

// ---------------------------------------------------------------------------
// BM_KeyGen – secret key generation (dual matrix + TDM init).
// ---------------------------------------------------------------------------
static void BM_KeyGen(benchmark::State& state) {
  const auto d = GetBenchParams();
  emvp::SlsnMVP slsn(MakeSlsnParams(d));
  int64_t i = 0;

  for (auto _ : state) {
    auto sk = slsn.KeyGen(kSeed + i++);
    benchmark::DoNotOptimize(sk);
  }
}
BENCHMARK(BM_KeyGen);

// ---------------------------------------------------------------------------
// BM_GenerateTDM – trapdoored matrix generation (NTT-based).
// Mirrors Go BenchmarkSLSNGenerateTDM.
// ---------------------------------------------------------------------------
static void BM_GenerateTDM(benchmark::State& state) {
  const auto d = GetBenchParams();
  emvp::SlsnMVP slsn(MakeSlsnParams(d));
  auto sk = slsn.KeyGen(kSeed);

  for (auto _ : state) {
    auto tdm = slsn.GenerateTDM(sk);
    benchmark::DoNotOptimize(tdm.data());
  }
}
BENCHMARK(BM_GenerateTDM);

// ---------------------------------------------------------------------------
// BM_Encode – offline encoding (identity copy + MatMul + mask + transform).
// Uses a random mask of size m*n instead of a real TDM.
// Mirrors Go BenchmarkSLSNEncoding.
// ---------------------------------------------------------------------------
static void BM_Encode(benchmark::State& state) {
  const auto d = GetBenchParams();
  emvp::SlsnMVP slsn(MakeSlsnParams(d));
  auto sk     = slsn.KeyGen(kSeed);
  auto matrix = emvp::GeneratePrimeFieldMatrix(d.m, d.l, kPrime, kSeed);
  // Bogus mask of the correct size (m * n).
  auto mask   = emvp::RandomPrimeFieldVector(d.m * d.n, kPrime);

  for (auto _ : state) {
    auto encoded = slsn.Encode(sk, matrix, mask);
    benchmark::DoNotOptimize(encoded.data.data());
  }
}
BENCHMARK(BM_Encode);

// ---------------------------------------------------------------------------
// BM_Query – query generation (nullspace, dual matvec, TDM eval, scaling).
// Reports mask-calculation time as a custom counter.
// Mirrors Go BenchmarkSLSNQuery.
// ---------------------------------------------------------------------------
static void BM_Query(benchmark::State& state) {
  const auto d = GetBenchParams();
  emvp::SlsnMVP slsn(MakeSlsnParams(d));
  auto sk    = slsn.KeyGen(kSeed);
  auto query = emvp::RandomPrimeFieldVector(d.l, kPrime);

  uint64_t total_mask_ns = 0;
  int64_t  iterations    = 0;

  for (auto _ : state) {
    auto [client_query, aux] = slsn.Query(sk, query);
    benchmark::DoNotOptimize(client_query.vec.data());
    total_mask_ns += static_cast<uint64_t>(aux.dur.count());
    ++iterations;
  }

  if (iterations > 0) {
    state.counters["mask_time_ms"] =
        static_cast<double>(total_mask_ns) / (1e6 * iterations);
  }
}
BENCHMARK(BM_Query);

// ---------------------------------------------------------------------------
// BM_Answer – server-side block matrix-vector product.
// Uses a random m × n matrix and random n-vector (bogus data).
// Mirrors Go BenchmarkSLSNAnswer.
// ---------------------------------------------------------------------------
static void BM_Answer(benchmark::State& state) {
  const auto d = GetBenchParams();
  emvp::SlsnMVP slsn(MakeSlsnParams(d));
  // Bogus encoded matrix – just random data of the right shape.
  auto encoded_matrix = emvp::GeneratePrimeFieldMatrix(d.m, d.n, kPrime, kSeed);
  auto query_vec      = emvp::RandomPrimeFieldVector(d.n, kPrime);
  emvp::SlsnQuery client_query{query_vec};

  for (auto _ : state) {
    auto response = slsn.Answer(encoded_matrix, client_query);
    benchmark::DoNotOptimize(response.data());
  }
}
BENCHMARK(BM_Answer);

// ---------------------------------------------------------------------------
// BM_AnswerThreads – server-side block GEMV varying OpenMP thread count.
// Args: (threads, logM, logL).
// ---------------------------------------------------------------------------
static void BM_AnswerThreads(benchmark::State& state) {
  const int nthreads = static_cast<int>(state.range(0));
#if defined(_OPENMP)
  const int saved = omp_get_max_threads();
  omp_set_num_threads(nthreads);
#endif

  const auto d = GetBenchParamsForLogSize(state.range(1), state.range(2));
  emvp::SlsnMVP slsn(MakeSlsnParams(d));
  auto encoded_matrix = emvp::GeneratePrimeFieldMatrix(d.m, d.n, kPrime, kSeed);
  auto query_vec      = emvp::RandomPrimeFieldVector(d.n, kPrime);
  emvp::SlsnQuery client_query{query_vec};

  for (auto _ : state) {
    auto response = slsn.Answer(encoded_matrix, client_query);
    benchmark::DoNotOptimize(response.data());
  }

  state.counters["threads"] = nthreads;
  ReportSizeCounters(state, d);
#if defined(_OPENMP)
  omp_set_num_threads(saved);
#endif
}
BENCHMARK(BM_AnswerThreads)
  ->ArgsProduct({{1, 2, 4, 8, 16, 32, 64}, {13, 14, 16}, {13, 14, 16}})
  ->ArgNames({"threads", "logM", "logL"});

// ---------------------------------------------------------------------------
// BM_Decode – client-side decoding (invert coeffs, block vec-mat, subtract).
// All inputs are bogus random vectors of the correct sizes.
// Mirrors Go BenchmarkSLSNDecode.
// ---------------------------------------------------------------------------
static void BM_Decode(benchmark::State& state) {
  const auto d = GetBenchParams();
  emvp::SlsnMVP slsn(MakeSlsnParams(d));
  auto sk = slsn.KeyGen(kSeed);

  // Bogus response, coefficients, and masks.
  auto response = emvp::RandomPrimeFieldVector(d.m * d.s, kPrime);
  emvp::PrimeField field(kPrime);
  auto coeff = field.SampleInvertibleVec(d.s);
  auto masks = emvp::RandomPrimeFieldVector(d.m, kPrime);
  emvp::SlsnAux aux{coeff, masks, std::chrono::nanoseconds{0}, {}};

  for (auto _ : state) {
    auto decoded = slsn.Decode(sk, response, aux);
    benchmark::DoNotOptimize(decoded.data());
  }
}
BENCHMARK(BM_Decode);

// ---------------------------------------------------------------------------
// BM_CompletePipeline – full end-to-end:
//   KeyGen → GenerateTDM → Encode → Query → Answer → Decode
// Database matrix is generated once; everything else runs each iteration.
// Mirrors Go BenchmarkSLSNCompletePipeline.
// ---------------------------------------------------------------------------
static void BM_CompletePipeline(benchmark::State& state) {
  const auto d = GetBenchParams();
  emvp::SlsnMVP slsn(MakeSlsnParams(d));
  auto matrix = emvp::GeneratePrimeFieldMatrix(d.m, d.l, kPrime, kSeed);

  int64_t  i = 0;
  uint64_t sink = 0;

  for (auto _ : state) {
    auto sk  = slsn.KeyGen(kSeed + i++);
    auto tdm = slsn.GenerateTDM(sk);
    auto encoded = slsn.Encode(sk, matrix, tdm);

    auto query = emvp::RandomPrimeFieldVector(d.l, kPrime);
    auto [client_query, aux] = slsn.Query(sk, query);
    auto response = slsn.Answer(encoded, client_query);
    auto decoded  = slsn.Decode(sk, response, aux);

    if (!decoded.empty()) sink ^= decoded[0];
  }

  benchmark::DoNotOptimize(sink);
}
BENCHMARK(BM_CompletePipeline);

// ===== Parameterized online-phase sweeps ====================================

// ---------------------------------------------------------------------------
// BM_CleartextMVPSweep – baseline plain MVP across DB sizes.
// ---------------------------------------------------------------------------
static void BM_CleartextMVPSweep(benchmark::State& state) {
  const auto d = GetBenchParamsForLogSize(state.range(0), state.range(1));
  auto matrix = emvp::GeneratePrimeFieldMatrix(d.m, d.l, kPrime, kSeed);
  auto query  = emvp::RandomPrimeFieldVector(d.l, kPrime);
  std::vector<uint32_t> result(d.m, 0);

  for (auto _ : state) {
    MatVecProduct(matrix.data.data(), query.data(), result.data(),
                  d.m, d.l, kPrime);
    benchmark::DoNotOptimize(result.data());
  }

  ReportSizeCounters(state, d);
}
BENCHMARK(BM_CleartextMVPSweep) SWEEP_ARGS;

// ---------------------------------------------------------------------------
// BM_QuerySweep – client query generation across DB sizes.
// ---------------------------------------------------------------------------
static void BM_QuerySweep(benchmark::State& state) {
  const auto d = GetBenchParamsForLogSize(state.range(0), state.range(1));
  emvp::SlsnMVP slsn(MakeSlsnParams(d));
  auto sk    = slsn.KeyGen(kSeed);
  auto query = emvp::RandomPrimeFieldVector(d.l, kPrime);

  uint64_t total_mask_ns = 0;
  int64_t  iterations    = 0;

  for (auto _ : state) {
    auto [client_query, aux] = slsn.Query(sk, query);
    benchmark::DoNotOptimize(client_query.vec.data());
    total_mask_ns += static_cast<uint64_t>(aux.dur.count());
    ++iterations;
  }

  if (iterations > 0) {
    state.counters["mask_time_ms"] =
        static_cast<double>(total_mask_ns) / (1e6 * iterations);
  }
  ReportSizeCounters(state, d);
}
BENCHMARK(BM_QuerySweep) SWEEP_ARGS;

// ---------------------------------------------------------------------------
// BM_AnswerSweep – server-side block GEMV (CPU) across DB sizes.
// ---------------------------------------------------------------------------
static void BM_AnswerSweep(benchmark::State& state) {
  const auto d = GetBenchParamsForLogSize(state.range(0), state.range(1));
  emvp::SlsnMVP slsn(MakeSlsnParams(d));
  auto encoded_matrix = emvp::GeneratePrimeFieldMatrix(d.m, d.n, kPrime, kSeed);
  auto query_vec      = emvp::RandomPrimeFieldVector(d.n, kPrime);
  emvp::SlsnQuery client_query{query_vec};

  for (auto _ : state) {
    auto response = slsn.Answer(encoded_matrix, client_query);
    benchmark::DoNotOptimize(response.data());
  }

  ReportSizeCounters(state, d);
}
BENCHMARK(BM_AnswerSweep) SWEEP_ARGS;

// ---------------------------------------------------------------------------
// BM_DecodeSweep – client decode across DB sizes.
// ---------------------------------------------------------------------------
static void BM_DecodeSweep(benchmark::State& state) {
  const auto d = GetBenchParamsForLogSize(state.range(0), state.range(1));
  emvp::SlsnMVP slsn(MakeSlsnParams(d));
  auto sk = slsn.KeyGen(kSeed);

  auto response = emvp::RandomPrimeFieldVector(d.m * d.s, kPrime);
  emvp::PrimeField field(kPrime);
  auto coeff = field.SampleInvertibleVec(d.s);
  auto masks = emvp::RandomPrimeFieldVector(d.m, kPrime);
  emvp::SlsnAux aux{coeff, masks, std::chrono::nanoseconds{0}, {}};

  for (auto _ : state) {
    auto decoded = slsn.Decode(sk, response, aux);
    benchmark::DoNotOptimize(decoded.data());
  }

  ReportSizeCounters(state, d);
}
BENCHMARK(BM_DecodeSweep) SWEEP_ARGS;

// ===== Publication-style presets for the comparison plots ===================

// ---------------------------------------------------------------------------
// BM_QueryDbPreset – online query generation at explicit DB sizes.
// Args: (m_rows, l_cols), typically 1/5/10/15/20/25 GiB with l = 2^14.
// ---------------------------------------------------------------------------
static void BM_QueryDbPreset(benchmark::State& state) {
  const auto d = GetBenchParamsForDims(static_cast<uint32_t>(state.range(0)),
                                       static_cast<uint32_t>(state.range(1)));
  emvp::SlsnMVP slsn(MakeSlsnParams(d));
  auto sk = slsn.KeyGen(kSeed);
  auto query = emvp::RandomPrimeFieldVector(d.l, kPrime);

  uint64_t total_mask_ns = 0;
  int64_t iterations = 0;

  for (auto _ : state) {
    auto [client_query, aux] = slsn.Query(sk, query);
    benchmark::DoNotOptimize(client_query.vec.data());
    total_mask_ns += static_cast<uint64_t>(aux.dur.count());
    ++iterations;
  }

  if (iterations > 0) {
    state.counters["mask_time_ms"] =
        static_cast<double>(total_mask_ns) / (1e6 * iterations);
  }
  ReportSizeCounters(state, d);
}
BENCHMARK(BM_QueryDbPreset)->Apply(ApplyDbSizePresetArgs);

// ---------------------------------------------------------------------------
// BM_AnswerDbPreset – CPU Answer at explicit DB sizes for CPU vs PIM bars.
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
// BM_DecodeDbPreset – online decode at explicit DB sizes.
// ---------------------------------------------------------------------------
static void BM_DecodeDbPreset(benchmark::State& state) {
  const auto d = GetBenchParamsForDims(static_cast<uint32_t>(state.range(0)),
                                       static_cast<uint32_t>(state.range(1)));
  emvp::SlsnMVP slsn(MakeSlsnParams(d));
  auto sk = slsn.KeyGen(kSeed);

  auto response = emvp::RandomPrimeFieldVector(d.m * d.s, kPrime);
  emvp::PrimeField field(kPrime);
  auto coeff = field.SampleInvertibleVec(d.s);
  auto masks = emvp::RandomPrimeFieldVector(d.m, kPrime);
  emvp::SlsnAux aux{coeff, masks, std::chrono::nanoseconds{0}, {}};

  for (auto _ : state) {
    auto decoded = slsn.Decode(sk, response, aux);
    benchmark::DoNotOptimize(decoded.data());
  }

  ReportSizeCounters(state, d);
}
BENCHMARK(BM_DecodeDbPreset)->Apply(ApplyDbSizePresetArgs);

// ---------------------------------------------------------------------------
// BM_AnswerThreadsScale – CPU Answer scaling at one explicit DB size.
// Args: (threads, m_rows, l_cols).
// ---------------------------------------------------------------------------
static void BM_AnswerThreadsScale(benchmark::State& state) {
  const int nthreads = static_cast<int>(state.range(0));
#if defined(_OPENMP)
  const int saved = omp_get_max_threads();
  omp_set_num_threads(nthreads);
#endif

  const auto d = GetBenchParamsForDims(static_cast<uint32_t>(state.range(1)),
                                       static_cast<uint32_t>(state.range(2)));
  emvp::SlsnMVP slsn(MakeSlsnParams(d));
  auto encoded_matrix =
      emvp::GeneratePrimeFieldMatrix(d.m, d.n, kPrime, kSeed);
  auto query_vec = emvp::RandomPrimeFieldVector(d.n, kPrime);
  emvp::SlsnQuery client_query{query_vec};

  for (auto _ : state) {
    auto response = slsn.Answer(encoded_matrix, client_query);
    benchmark::DoNotOptimize(response.data());
  }

  state.counters["threads"] = nthreads;
  ReportSizeCounters(state, d);
#if defined(_OPENMP)
  omp_set_num_threads(saved);
#endif
}
BENCHMARK(BM_AnswerThreadsScale)->Apply(ApplyThreadScaleArgs);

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
    std::string(DPU_BINARY_DIR) + "/dpu_gemv_rns_pack8_seqread.bin";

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
                           const char* dpu_binary) {
  try {
    auto encoded_matrix =
        emvp::GeneratePrimeFieldMatrix(d.m, d.n, kPrime, kSeed);
    auto query_vec = emvp::RandomPrimeFieldVector(d.n, kPrime);

    emvp::PimContext pim(requested_dpus, dpu_binary);
    pim.LoadMatrix(encoded_matrix, d.s, kPrime);

    uint64_t total_pack_ns = 0;
    uint64_t total_h2d_ns = 0;
    uint64_t total_kernel_ns = 0;
    uint64_t total_d2h_ns = 0;
    uint64_t total_result_reconstruct_ns = 0;
    uint64_t total_unpack_ns = 0;
    int64_t iterations = 0;

    for (auto _ : state) {
      auto response = pim.Answer(query_vec.data());
      benchmark::DoNotOptimize(response.data());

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
// BM_PimSetup – one-time LoadMatrix cost (host-to-device matrix transfer).
// Uses a bogus encoded matrix of the right shape.
// ---------------------------------------------------------------------------
static void BM_PimSetup(benchmark::State& state) {
  const auto d = GetBenchParams();
  auto encoded_matrix = emvp::GeneratePrimeFieldMatrix(d.m, d.n, kPrime, kSeed);

  for (auto _ : state) {
    try {
      emvp::PimContext pim(0, kDpuBinaryFixed.c_str());
      pim.LoadMatrix(encoded_matrix, d.s, kPrime);
      benchmark::DoNotOptimize(pim.NumDpus());
    } catch (const std::exception& e) {
      state.SkipWithError(e.what());
      return;
    }
  }
}
BENCHMARK(BM_PimSetup);

// ---------------------------------------------------------------------------
// BM_PimAnswer – online PIM answer cost (query transfer + kernel + result).
// LoadMatrix is done once in setup; only the Answer call is measured.
// Reports sub-phase timings as custom counters.
// ---------------------------------------------------------------------------
static void BM_PimAnswer(benchmark::State& state) {
  const auto d = GetBenchParams();
  RunPimAnswerBenchmark(state, d, ParseUintEnv("EMVP_BENCH_SIZE_DPUS", 0),
                        kDpuBinaryFixed.c_str());
}
BENCHMARK(BM_PimAnswer);

// ---------------------------------------------------------------------------
// BM_PimAnswerSweep – PIM answer across DB sizes.
// LoadMatrix is done once per size in setup; only Answer is measured.
// ---------------------------------------------------------------------------
static void BM_PimAnswerSweep(benchmark::State& state) {
  const auto d = GetBenchParamsForLogSize(state.range(0), state.range(1));
  RunPimAnswerBenchmark(state, d, ParseUintEnv("EMVP_BENCH_SIZE_DPUS", 0),
                        kDpuBinaryFixed.c_str());
}
BENCHMARK(BM_PimAnswerSweep) SWEEP_ARGS;

// ---------------------------------------------------------------------------
// BM_PimAnswerDbPreset – PIM Answer across explicit DB sizes.
// Uses all available DPUs by default unless EMVP_BENCH_SIZE_DPUS is set.
// ---------------------------------------------------------------------------
static void BM_PimAnswerDbPreset(benchmark::State& state) {
  const auto d = GetBenchParamsForDims(static_cast<uint32_t>(state.range(0)),
                                       static_cast<uint32_t>(state.range(1)));
  RunPimAnswerBenchmark(state, d, ParseUintEnv("EMVP_BENCH_SIZE_DPUS", 0),
                        kDpuBinaryFixed.c_str());
}
BENCHMARK(BM_PimAnswerDbPreset)->Apply(ApplyDbSizePresetArgs);

// ---------------------------------------------------------------------------
// BM_PimAnswerDbPresetNormal – PIM Answer across explicit DB sizes using the
// generic kernel.
// ---------------------------------------------------------------------------
static void BM_PimAnswerDbPresetNormal(benchmark::State& state) {
  const auto d = GetBenchParamsForDims(static_cast<uint32_t>(state.range(0)),
                                       static_cast<uint32_t>(state.range(1)));
  RunPimAnswerBenchmark(state, d, ParseUintEnv("EMVP_BENCH_SIZE_DPUS", 0),
                        kDpuBinaryNormal.c_str());
}
BENCHMARK(BM_PimAnswerDbPresetNormal)->Apply(ApplyDbSizePresetArgs);

// ---------------------------------------------------------------------------
// BM_PimAnswerDbPresetRns – PIM Answer across explicit DB sizes using the
// seqread RNS kernel.
// ---------------------------------------------------------------------------
static void BM_PimAnswerDbPresetRns(benchmark::State& state) {
  const auto d = GetBenchParamsForDims(static_cast<uint32_t>(state.range(0)),
                                       static_cast<uint32_t>(state.range(1)));
  RunPimAnswerBenchmark(state, d, ParseUintEnv("EMVP_BENCH_SIZE_DPUS", 0),
                        kDpuBinaryRns.c_str());
}
BENCHMARK(BM_PimAnswerDbPresetRns)->Apply(ApplyDbSizePresetArgs);

// ---------------------------------------------------------------------------
// BM_PimAnswerDpus – PIM answer varying number of DPUs at 1 GiB DB
// (logM=14, logL=14).  Args: (nr_dpus).
// ---------------------------------------------------------------------------
static void BM_PimAnswerDpus(benchmark::State& state) {
  const uint32_t nr_dpus = static_cast<uint32_t>(state.range(0));
  const auto d = GetBenchParamsForLogSize(14, 14);
  RunPimAnswerBenchmark(state, d, nr_dpus, kDpuBinaryFixed.c_str());
}
BENCHMARK(BM_PimAnswerDpus)
  ->Arg(32)->Arg(64)->Arg(128)->Arg(256)->Arg(509)
  ->ArgName("dpus");

// ---------------------------------------------------------------------------
// BM_PimAnswerDpusScale – PIM Answer scaling at one explicit DB size.
// Args: (nr_dpus, m_rows, l_cols).
// ---------------------------------------------------------------------------
static void BM_PimAnswerDpusScale(benchmark::State& state) {
  const uint32_t nr_dpus = static_cast<uint32_t>(state.range(0));
  const auto d = GetBenchParamsForDims(static_cast<uint32_t>(state.range(1)),
                                       static_cast<uint32_t>(state.range(2)));
  RunPimAnswerBenchmark(state, d, nr_dpus, kDpuBinaryFixed.c_str());
}
BENCHMARK(BM_PimAnswerDpusScale)->Apply(ApplyDpuScaleArgs);

#endif  // ENABLE_PIM
