#include <cstdlib>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

#include "emvp/profiler.h"
#include "emvp/slsn_mvp.h"
#include "emvp/utils.h"

#ifdef ENABLE_PIM
#include "emvp/pim_accelerator.h"
#endif

namespace {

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

enum MainQueryDetailStage {
  kMainQueryDualPrepStage = 0,
  kMainQuerySampleNullspaceStage = 1,
  kMainQueryDualMatVecStage = 2,
  kMainQueryEmbedCoeffStage = 3,
  kMainQueryAddPlainStage = 4,
  kMainQueryEvalMaskStage = 5,
  kMainQuerySampleScaleCoeffStage = 6,
  kMainQueryScaleBlocksStage = 7,
  kMainQueryTotalStage = 8,
  kMainQueryDetailStageCount = 9,
};

enum MainEncodeDetailStage {
  kMainEncodeRlcPrepStage = 0,
  kMainEncodeIdentityCopyStage = 1,
  kMainEncodeMatMulStage = 2,
  kMainEncodeMaskAddStage = 3,
  kMainEncodeTransformStage = 4,
  kMainEncodeTotalStage = 5,
  kMainEncodeDetailStageCount = 6,
};

struct DemoOptions {
  int iterations = 1;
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
      emvp::GetSlsnParams(128.0, 1.25, 1u << 14, 1u << 14);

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

  emvp::SlsnMVP slsn(params);

  const emvp::Matrix matrix = emvp::GeneratePrimeFieldMatrix(m, l, p, seed);
  emvp::Profiler profiler(kMainProfileStageCount);
  emvp::Profiler encode_detail_profiler(kMainEncodeDetailStageCount);
  emvp::Profiler query_detail_profiler(kMainQueryDetailStageCount);
  uint64_t mask_only_ns = 0;
  uint64_t sink = 0;

#ifdef ENABLE_PIM
  emvp::Profiler pim_detail_profiler(kMainPimDetailStageCount);
  emvp::PimContext pim_ctx(options.use_all_dpus ? 0u : options.nr_dpus);
  if (options.use_all_dpus) {
    std::cout << "PIM: allocated " << pim_ctx.NumDpus()
              << " DPUs (all available)\n";
  } else {
    std::cout << "PIM: requested " << options.nr_dpus << " DPUs, allocated "
              << pim_ctx.NumDpus() << " DPUs\n";
  }
  bool pim_setup_done = false;
#endif

  for (int i = 0; i < iterations; ++i) {
    emvp::SecretKey sk;
    std::vector<uint32_t> tdm;
    emvp::Matrix encoded;
    emvp::SlsnQuery client_query;
    emvp::SlsnAux aux;
    std::vector<uint32_t> response;
    std::vector<uint32_t> decoded;
    {
      emvp::Profiler::ScopedTimer total_timer(profiler, kMainTotalStage);

      {
        emvp::Profiler::ScopedTimer timer(profiler, kMainKeyGenStage);
        sk = slsn.KeyGen(seed + i);
      }

      {
        emvp::Profiler::ScopedTimer timer(profiler, kMainGenerateTdmStage);
        tdm = slsn.GenerateTDM(sk);
      }

      {
        emvp::Profiler::ScopedTimer timer(profiler, kMainEncodeStage);
        encoded = slsn.Encode(sk, matrix, tdm);
      }
      const emvp::EncodeTiming encode_timing = slsn.LastEncodeTiming();
      encode_detail_profiler.Add(kMainEncodeRlcPrepStage, encode_timing.rlc_prep_ns);
      encode_detail_profiler.Add(kMainEncodeIdentityCopyStage, encode_timing.identity_copy_ns);
      encode_detail_profiler.Add(kMainEncodeMatMulStage, encode_timing.matmul_ns);
      encode_detail_profiler.Add(kMainEncodeMaskAddStage, encode_timing.add_mask_ns);
      encode_detail_profiler.Add(kMainEncodeTransformStage, encode_timing.transform_layout_ns);
      encode_detail_profiler.Add(kMainEncodeTotalStage, encode_timing.total_ns);

#ifdef ENABLE_PIM
      if (!pim_setup_done) {
        emvp::Profiler::ScopedTimer timer(profiler, kMainPimSetupStage);
        pim_ctx.LoadMatrix(encoded, s, p);
        pim_setup_done = true;
      }
#endif

      const std::vector<uint32_t> query = emvp::RandomPrimeFieldVector(l, p);

      {
        emvp::Profiler::ScopedTimer timer(profiler, kMainQueryStage);
        auto query_pair = slsn.Query(sk, query);
        client_query = std::move(query_pair.first);
        aux = std::move(query_pair.second);
      }
      query_detail_profiler.Add(kMainQueryDualPrepStage, aux.timing.dual_prep_ns);
      query_detail_profiler.Add(kMainQuerySampleNullspaceStage, aux.timing.sample_nullspace_ns);
      query_detail_profiler.Add(kMainQueryDualMatVecStage, aux.timing.dual_matvec_ns);
      query_detail_profiler.Add(kMainQueryEmbedCoeffStage, aux.timing.embed_coeff_ns);
      query_detail_profiler.Add(kMainQueryAddPlainStage, aux.timing.add_plain_query_ns);
      query_detail_profiler.Add(kMainQueryEvalMaskStage, aux.timing.eval_mask_ns);
      query_detail_profiler.Add(kMainQuerySampleScaleCoeffStage, aux.timing.sample_scale_coeff_ns);
      query_detail_profiler.Add(kMainQueryScaleBlocksStage, aux.timing.scale_blocks_ns);
      query_detail_profiler.Add(kMainQueryTotalStage, aux.timing.total_ns);
      mask_only_ns += static_cast<uint64_t>(aux.dur.count());

      {
        emvp::Profiler::ScopedTimer timer(profiler, kMainAnswerStage);
        response = slsn.Answer(encoded, client_query);
      }

#ifdef ENABLE_PIM
      {
        std::vector<uint32_t> pim_response;
        {
          emvp::Profiler::ScopedTimer timer(profiler, kMainPimAnswerStage);
          pim_response = pim_ctx.Answer(client_query.vec.data());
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
        if (pim_response.size() != response.size()) {
          std::cerr << "PIM ERROR: size mismatch " << pim_response.size()
                    << " vs " << response.size() << '\n';
        } else {
          bool match = true;
          for (size_t idx = 0; idx < response.size(); ++idx) {
            if (pim_response[idx] != response[idx]) {
              std::cerr << "PIM ERROR: mismatch at [" << idx << "] pim="
                        << pim_response[idx] << " cpu=" << response[idx] << '\n';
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

  const uint64_t avg_mask_ns = mask_only_ns / static_cast<uint64_t>(iterations);
  const uint64_t avg_answer_ns = profiler.Get(kMainAnswerStage) / static_cast<uint64_t>(iterations);
  const uint64_t pure_query_ns = (profiler.Get(kMainQueryStage) > mask_only_ns)
                                     ? ((profiler.Get(kMainQueryStage) - mask_only_ns) /
                                        static_cast<uint64_t>(iterations))
                                     : 0;

  std::cout << std::fixed << std::setprecision(3);
  std::cout << "Benchmark SLSN Complete\n";
  std::cout << "Iterations: " << iterations << '\n';
  std::cout << "Params: m=" << m << ", l=" << l << ", k=" << k
            << ", n=" << n << ", s=" << s << ", b=" << b << '\n';
  std::cout << "Encoded matrix size: "
            << (static_cast<double>(m) * n * sizeof(uint32_t)) / (1024.0 * 1024.0 * 1024.0)
            << " GiB\n";
  profiler.PrintLinesMs(std::cout, static_cast<uint64_t>(iterations),
                        {
                            emvp::Profiler::Line::Stage("Average total pipeline time",
                                                          kMainTotalStage),
                            emvp::Profiler::Line::Stage("Average KeyGen time",
                                                          kMainKeyGenStage),
                            emvp::Profiler::Line::Stage("Average GenerateTDM time",
                                                          kMainGenerateTdmStage),
                            emvp::Profiler::Line::Stage("Average Encode time",
                                                          kMainEncodeStage),
                            emvp::Profiler::Line::Stage("Average Query time",
                                                          kMainQueryStage),
                            emvp::Profiler::Line::Value("Average Calculate Mask time",
                                                          avg_mask_ns),
                            emvp::Profiler::Line::Value("Pure Query Generation Time",
                                                          pure_query_ns),
                            emvp::Profiler::Line::Stage("Average Answer time",
                                                          kMainAnswerStage),
                            emvp::Profiler::Line::Stage("Average Decode time",
                                                          kMainDecodeStage),
                        });
  std::cout << "\n--- Encode Breakdown ---\n";
  encode_detail_profiler.PrintLinesMs(std::cout, static_cast<uint64_t>(iterations),
                                      {
                                          emvp::Profiler::Line::Stage("Encode RLC prep",
                                                                        kMainEncodeRlcPrepStage),
                                          emvp::Profiler::Line::Stage("Encode identity copy",
                                                                        kMainEncodeIdentityCopyStage),
                                          emvp::Profiler::Line::Stage("Encode coded MatMul",
                                                                        kMainEncodeMatMulStage),
                                          emvp::Profiler::Line::Stage("Encode add mask",
                                                                        kMainEncodeMaskAddStage),
                                          emvp::Profiler::Line::Stage("Encode layout transform",
                                                                        kMainEncodeTransformStage),
                                          emvp::Profiler::Line::Stage("Encode total (internal)",
                                                                        kMainEncodeTotalStage),
                                      });
  std::cout << "\n--- Query Breakdown ---\n";
  query_detail_profiler.PrintLinesMs(std::cout, static_cast<uint64_t>(iterations),
                                     {
                                         emvp::Profiler::Line::Stage("Query Dual prep",
                                                                       kMainQueryDualPrepStage),
                                         emvp::Profiler::Line::Stage("Query Sample nullspace",
                                                                       kMainQuerySampleNullspaceStage),
                                         emvp::Profiler::Line::Stage("Query Dual MatVec",
                                                                       kMainQueryDualMatVecStage),
                                         emvp::Profiler::Line::Stage("Query Embed coeff",
                                                                       kMainQueryEmbedCoeffStage),
                                         emvp::Profiler::Line::Stage("Query Add plain vector",
                                                                       kMainQueryAddPlainStage),
                                         emvp::Profiler::Line::Stage("Query Eval mask",
                                                                       kMainQueryEvalMaskStage),
                                         emvp::Profiler::Line::Stage("Query Sample scale coeff",
                                                                       kMainQuerySampleScaleCoeffStage),
                                         emvp::Profiler::Line::Stage("Query Scale blocks",
                                                                       kMainQueryScaleBlocksStage),
                                         emvp::Profiler::Line::Stage("Query Total (internal)",
                                                                       kMainQueryTotalStage),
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
