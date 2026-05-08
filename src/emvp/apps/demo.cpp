#include <cstdlib>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

#include "profiler.h"
#include "ring_slsn_mvp.h"
#include "slsn_mvp.h"
#include "utils.h"

#ifdef ENABLE_PIM
#include "pim_accelerator.h"
#ifndef DPU_BINARY_DIR
#define DPU_BINARY_DIR "."
#endif
#endif

namespace {

constexpr double kDemoSecurityBits = 128.0;
constexpr double kDemoExpansionFactor = 1.25;
constexpr uint32_t kDemoPlainCols = 12288;
constexpr uint32_t kDemoRows = 97657;

enum MainProfileStage {
  kMainTotalStage = 0,
  kMainKeyGenStage = 1,
  kMainGenerateTdmStage = 2,
  kMainEncodeStage = 3,
  kMainQueryStage = 4,
  kMainAnswerStage = 5,
  kMainDecodeStage = 6,
  kMainPimSetupStage = 7,
  kMainPimAnswerStage = 8,
  kMainProfileStageCount = 9,
};

enum MainPimDetailStage {
  kMainPimPackStage = 0,
  kMainPimH2DStage = 1,
  kMainPimKernelStage = 2,
  kMainPimD2HStage = 3,
  kMainPimResultReconstructStage = 4,
  kMainPimUnpackStage = 5,
  kMainPimDetailStageCount = 6,
};

struct DemoOptions {
  int iterations = 10;
  uint32_t nr_dpus = 0u;
  bool use_all_dpus = true;
};

void PrintUsage(const char* program) {
  std::cout << "Usage: " << program
            << " [iterations] [dpus]\n"
               "       "
            << program
            << " [--iterations N] [--dpus N | --all-dpus]\n";
}

bool ParsePositiveInt(const char* arg, int* value) {
  const long parsed = std::strtol(arg, nullptr, 10);
  if (parsed <= 0 || parsed > std::numeric_limits<int>::max()) {
    return false;
  }
  *value = static_cast<int>(parsed);
  return true;
}

bool ParsePositiveU32(const char* arg, uint32_t* value) {
  const unsigned long parsed = std::strtoul(arg, nullptr, 10);
  if (parsed == 0ul || parsed > std::numeric_limits<uint32_t>::max()) {
    return false;
  }
  *value = static_cast<uint32_t>(parsed);
  return true;
}

bool ParseOptions(int argc, char** argv, DemoOptions* options) {
  int positional_index = 0;

  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];

    if (arg == "--help" || arg == "-h") {
      PrintUsage(argv[0]);
      return false;
    }

    if (arg == "--iterations") {
      if (i + 1 >= argc || !ParsePositiveInt(argv[i + 1], &options->iterations)) {
        std::cerr << "Invalid value for --iterations\n";
        return false;
      }
      ++i;
      continue;
    }

    if (arg == "--dpus") {
      if (i + 1 >= argc || !ParsePositiveU32(argv[i + 1], &options->nr_dpus)) {
        std::cerr << "Invalid value for --dpus\n";
        return false;
      }
      options->use_all_dpus = false;
      ++i;
      continue;
    }

    if (arg == "--all-dpus") {
      options->nr_dpus = 0u;
      options->use_all_dpus = true;
      continue;
    }

    if (!arg.empty() && arg[0] == '-') {
      std::cerr << "Unknown option: " << arg << '\n';
      PrintUsage(argv[0]);
      return false;
    }

    if (positional_index == 0) {
      if (!ParsePositiveInt(arg.c_str(), &options->iterations)) {
        std::cerr << "Invalid iterations value: " << arg << '\n';
        return false;
      }
    } else if (positional_index == 1) {
      if (!ParsePositiveU32(arg.c_str(), &options->nr_dpus)) {
        std::cerr << "Invalid DPU count: " << arg << '\n';
        return false;
      }
      options->use_all_dpus = false;
    } else {
      std::cerr << "Too many positional arguments\n";
      PrintUsage(argv[0]);
      return false;
    }

    ++positional_index;
  }

  return true;
}

}  // namespace

int main(int argc, char** argv) {
  DemoOptions options;
  if (!ParseOptions(argc, argv, &options)) {
    return 1;
  }

  const int iterations = options.iterations;
  const emvp::SlsnDerivedParams derived =
      emvp::GetSlsnParams(kDemoSecurityBits, kDemoExpansionFactor,
                          kDemoPlainCols, kDemoRows);

  // Fields that could be used for sweeping: 
  // 65537, 786433, 7340033, 469762049, 998244353

  const uint32_t m = derived.m;
  const uint32_t l = derived.l;
  const uint32_t k = derived.k;
  const uint32_t s = derived.s;
  const uint32_t n = derived.n;
  const uint32_t b = derived.b;
  const uint32_t p = 65537;
  const int64_t seed = 1;

  emvp::SlsnParams params(p);
  params.s = s;
  params.b = b;
  params.k = k;
  params.l = l;
  params.n = n;
  params.m = m;

  emvp::RingSlsnMVP slsn(params);

  const emvp::Matrix matrix = emvp::GeneratePrimeFieldMatrix(m, l, p, seed);
  emvp::Profiler profiler(kMainProfileStageCount);
  uint64_t sink = 0;

#ifdef ENABLE_PIM
  emvp::Profiler pim_detail_profiler(kMainPimDetailStageCount);
  const char* pim_binary_env = std::getenv("SLSN_PIM_BINARY");
  if (pim_binary_env == nullptr || pim_binary_env[0] == '\0') {
    pim_binary_env = std::getenv("PIM_BINARY");
  }
  const std::string pim_binary =
      (pim_binary_env != nullptr && pim_binary_env[0] != '\0')
          ? std::string(pim_binary_env)
          : std::string(DPU_BINARY_DIR) + "/dpu_gemv_fermat.bin";
  emvp::PimContext pim_ctx(options.use_all_dpus ? 0u : options.nr_dpus,
                           pim_binary.c_str());
  std::cout << "PIM: loaded binary " << pim_binary << '\n';
  if (options.use_all_dpus) {
    std::cout << "PIM: allocated " << pim_ctx.NumDpus()
              << " DPUs (all available)\n";
  } else {
    std::cout << "PIM: requested " << options.nr_dpus << " DPUs, allocated "
              << pim_ctx.NumDpus() << " DPUs\n";
  }
#endif

  emvp::SecretKey sk;
  std::vector<uint32_t> tdm;
  emvp::Matrix encoded;

  {
    emvp::Profiler::ScopedTimer timer(profiler, kMainKeyGenStage);
    sk = slsn.KeyGen(seed);
  }

  {
    emvp::Profiler::ScopedTimer timer(profiler, kMainGenerateTdmStage);
    tdm = slsn.GenerateTDM(sk);
  }

  {
    emvp::Profiler::ScopedTimer timer(profiler, kMainEncodeStage);
    encoded = slsn.Encode(sk, matrix, tdm);
  }

#ifdef ENABLE_PIM
  {
    emvp::Profiler::ScopedTimer timer(profiler, kMainPimSetupStage);
    pim_ctx.LoadMatrix(encoded, s, p);
  }
#endif

  for (int i = 0; i < iterations; ++i) {
    emvp::SlsnQuery client_query;
    emvp::SlsnAux aux;
    std::vector<uint32_t> response;
    std::vector<uint32_t> decoded;
    {
      emvp::Profiler::ScopedTimer total_timer(profiler, kMainTotalStage);

      const std::vector<uint32_t> query = emvp::RandomPrimeFieldVector(l, p);

      {
        emvp::Profiler::ScopedTimer timer(profiler, kMainQueryStage);
        auto query_pair = slsn.Query(sk, query);
        client_query = std::move(query_pair.first);
        aux = std::move(query_pair.second);
      }

      {
        emvp::Profiler::ScopedTimer timer(profiler, kMainAnswerStage);
        response = slsn.Answer(encoded, client_query);
      }

#ifdef ENABLE_PIM
      {
        const std::vector<uint32_t>* pim_response = nullptr;
        {
          emvp::Profiler::ScopedTimer timer(profiler, kMainPimAnswerStage);
          pim_response = &pim_ctx.AnswerView(client_query.vec.data());
        }

        const emvp::PimAnswerTiming pim_timing = pim_ctx.LastAnswerTiming();
        pim_detail_profiler.Add(kMainPimPackStage, pim_timing.pack_query_ns);
        pim_detail_profiler.Add(kMainPimH2DStage, pim_timing.h2d_query_ns);
        pim_detail_profiler.Add(kMainPimKernelStage, pim_timing.kernel_ns);
        pim_detail_profiler.Add(kMainPimD2HStage, pim_timing.d2h_result_ns);
        pim_detail_profiler.Add(kMainPimResultReconstructStage,
                                pim_timing.result_reconstruct_ns);
        pim_detail_profiler.Add(kMainPimUnpackStage, pim_timing.unpack_result_ns);

        // Verify PIM result matches CPU result.
        if (pim_response->size() != response.size()) {
          std::cerr << "PIM ERROR: size mismatch " << pim_response->size()
                    << " vs " << response.size() << '\n';
        } else {
          bool match = true;
          for (size_t idx = 0; idx < response.size(); ++idx) {
            if ((*pim_response)[idx] != response[idx]) {
              std::cerr << "PIM ERROR: mismatch at [" << idx << "] pim="
                        << (*pim_response)[idx] << " cpu=" << response[idx] << '\n';
              match = false;
              break;
            }
          }
          if (match && i == 0) {
            std::cout << "PIM: result matches CPU (verified)\n";
          }
        }
      }
#endif

      {
        emvp::Profiler::ScopedTimer timer(profiler, kMainDecodeStage);
        decoded = slsn.Decode(sk, response, aux);
      }

      if (!decoded.empty()) {
        sink ^= decoded[0];
      }
    }
  }

  const uint64_t avg_answer_ns = profiler.Get(kMainAnswerStage) / static_cast<uint64_t>(iterations);

  std::cout << std::fixed << std::setprecision(3);
  std::cout << "Benchmark SLSN Complete\n";
  std::cout << "Online iterations: " << iterations << '\n';
  std::cout << "Params: m=" << m << ", l=" << l << ", k=" << k
            << ", n=" << n << ", s=" << s << ", b=" << b << '\n';
  std::cout << "Encoded matrix size: "
            << (static_cast<double>(m) * n * sizeof(uint32_t)) / (1024.0 * 1024.0 * 1024.0)
            << " GiB\n";
  profiler.PrintLinesMs(std::cout, static_cast<uint64_t>(iterations),
                        {
                            emvp::Profiler::Line::Stage("Average total pipeline time",
                                                          kMainTotalStage),
                            emvp::Profiler::Line::Stage("Average Query time",
                                                          kMainQueryStage),
                            emvp::Profiler::Line::Stage("Average Answer time",
                                                          kMainAnswerStage),
                            emvp::Profiler::Line::Stage("Average Decode time",
                                                          kMainDecodeStage),
                        });
  profiler.PrintLinesMs(std::cout, 1,
                        {
                            emvp::Profiler::Line::Stage("Offline KeyGen time",
                                                          kMainKeyGenStage),
                            emvp::Profiler::Line::Stage("Offline GenerateTDM time",
                                                          kMainGenerateTdmStage),
                            emvp::Profiler::Line::Stage("Offline Encode time",
                                                          kMainEncodeStage),
                        });
  std::cout << "Checksum sink: " << sink << '\n';

#ifdef ENABLE_PIM
  {
    const uint64_t pim_setup_ns = profiler.Get(kMainPimSetupStage);
    const uint64_t avg_pim_answer_ns =
        profiler.Get(kMainPimAnswerStage) / static_cast<uint64_t>(iterations);
    std::cout << "\n--- PIM Results ---\n";
    pim_detail_profiler.PrintLinesMs(std::cout, static_cast<uint64_t>(iterations),
                                     {
                                         emvp::Profiler::Line::Value("PIM Setup (LoadMatrix)",
                                                                       pim_setup_ns),
                                         emvp::Profiler::Line::Value("PIM Average Answer time",
                                                                       avg_pim_answer_ns),
                                         emvp::Profiler::Line::Stage("PIM Average Prepare Query(B, incl. conversion)",
                                                                       kMainPimPackStage),
                                         emvp::Profiler::Line::Stage("PIM Average H2D Query(B) transfer",
                                                                       kMainPimH2DStage),
                                         emvp::Profiler::Line::Stage("PIM Average DPU kernel launch",
                                                                       kMainPimKernelStage),
                                         emvp::Profiler::Line::Stage("PIM Average D2H Result(C) transfer",
                                                                       kMainPimD2HStage),
                                         emvp::Profiler::Line::Stage("PIM Average Result Reconstruction(C)",
                                                                       kMainPimResultReconstructStage),
                                         emvp::Profiler::Line::Stage("PIM Average Unpack Result(C, Answer path)",
                                                                       kMainPimUnpackStage),
                                     });
    std::cout << "CPU vs PIM Answer speedup: " << std::setprecision(2)
              << (avg_pim_answer_ns > 0
                      ? static_cast<double>(avg_answer_ns) / static_cast<double>(avg_pim_answer_ns)
                      : 0.0)
              << "x\n";
  }
#endif

  return 0;
}
