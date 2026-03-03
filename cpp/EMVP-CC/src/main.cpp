#include <cstdlib>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

#include "emvp_cc/profiler.h"
#include "emvp_cc/slsn_mvp.h"
#include "emvp_cc/utils.h"

#ifdef ENABLE_PIM
#include "emvp_cc/pim_accelerator.h"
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
  kMainPimUnpackStage = 4,
  kMainPimDetailStageCount = 5,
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

int ParseIterations(int argc, char** argv) {
  if (argc < 2) {
    return 1;
  }
  const int iters = std::atoi(argv[1]);
  return iters > 0 ? iters : 1;
}

}  // namespace

int main(int argc, char** argv) {
  const int iterations = ParseIterations(argc, argv);
  const emvpcc::SlsnDerivedParams derived =
      emvpcc::GetSlsnParams(128.0, 1.25, 1u << 14, 1u << 14);

  const uint32_t m = derived.m;
  const uint32_t l = derived.l;
  const uint32_t k = derived.k;
  const uint32_t s = derived.s;
  const uint32_t n = derived.n;
  const uint32_t b = derived.b;
  const uint32_t p = 65537;
  const int64_t seed = 1;

  emvpcc::SlsnParams params(p);
  params.s = s;
  params.b = b;
  params.k = k;
  params.l = l;
  params.n = n;
  params.m = m;

  emvpcc::SlsnMVP slsn(params);

  const emvpcc::Matrix matrix = emvpcc::GeneratePrimeFieldMatrix(m, l, p, seed);
  emvpcc::Profiler profiler(kMainProfileStageCount);
  emvpcc::Profiler encode_detail_profiler(kMainEncodeDetailStageCount);
  emvpcc::Profiler query_detail_profiler(kMainQueryDetailStageCount);
  uint64_t mask_only_ns = 0;
  uint64_t sink = 0;

#ifdef ENABLE_PIM
  emvpcc::Profiler pim_detail_profiler(kMainPimDetailStageCount);
  emvpcc::PimContext pim_ctx(0);  // allocate all available DPUs
  std::cout << "PIM: allocated " << pim_ctx.NumDpus() << " DPUs\n";
  bool pim_setup_done = false;
#endif

  for (int i = 0; i < iterations; ++i) {
    emvpcc::SecretKey sk;
    std::vector<uint32_t> tdm;
    emvpcc::Matrix encoded;
    emvpcc::SlsnQuery client_query;
    emvpcc::SlsnAux aux;
    std::vector<uint32_t> response;
    std::vector<uint32_t> decoded;
    {
      emvpcc::Profiler::ScopedTimer total_timer(profiler, kMainTotalStage);

      {
        emvpcc::Profiler::ScopedTimer timer(profiler, kMainKeyGenStage);
        sk = slsn.KeyGen(seed + i);
      }

      {
        emvpcc::Profiler::ScopedTimer timer(profiler, kMainGenerateTdmStage);
        tdm = slsn.GenerateTDM(sk);
      }

      {
        emvpcc::Profiler::ScopedTimer timer(profiler, kMainEncodeStage);
        encoded = slsn.Encode(sk, matrix, tdm);
      }
      const emvpcc::EncodeTiming encode_timing = slsn.LastEncodeTiming();
      encode_detail_profiler.Add(kMainEncodeRlcPrepStage, encode_timing.rlc_prep_ns);
      encode_detail_profiler.Add(kMainEncodeIdentityCopyStage, encode_timing.identity_copy_ns);
      encode_detail_profiler.Add(kMainEncodeMatMulStage, encode_timing.matmul_ns);
      encode_detail_profiler.Add(kMainEncodeMaskAddStage, encode_timing.add_mask_ns);
      encode_detail_profiler.Add(kMainEncodeTransformStage, encode_timing.transform_layout_ns);
      encode_detail_profiler.Add(kMainEncodeTotalStage, encode_timing.total_ns);

#ifdef ENABLE_PIM
      if (!pim_setup_done) {
        emvpcc::Profiler::ScopedTimer timer(profiler, kMainPimSetupStage);
        pim_ctx.LoadMatrix(encoded, s, p);
        pim_setup_done = true;
      }
#endif

      const std::vector<uint32_t> query = emvpcc::RandomPrimeFieldVector(l, p);

      {
        emvpcc::Profiler::ScopedTimer timer(profiler, kMainQueryStage);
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
        emvpcc::Profiler::ScopedTimer timer(profiler, kMainAnswerStage);
        response = slsn.Answer(encoded, client_query);
      }

#ifdef ENABLE_PIM
      {
        std::vector<uint32_t> pim_response;
        {
          emvpcc::Profiler::ScopedTimer timer(profiler, kMainPimAnswerStage);
          pim_response = pim_ctx.Answer(client_query.vec.data());
        }

        const emvpcc::PimAnswerTiming pim_timing = pim_ctx.LastAnswerTiming();
        pim_detail_profiler.Add(kMainPimPackStage, pim_timing.pack_query_ns);
        pim_detail_profiler.Add(kMainPimH2DStage, pim_timing.h2d_query_ns);
        pim_detail_profiler.Add(kMainPimKernelStage, pim_timing.kernel_ns);
        pim_detail_profiler.Add(kMainPimD2HStage, pim_timing.d2h_result_ns);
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
        emvpcc::Profiler::ScopedTimer timer(profiler, kMainDecodeStage);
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
                            emvpcc::Profiler::Line::Stage("Average total pipeline time",
                                                          kMainTotalStage),
                            emvpcc::Profiler::Line::Stage("Average KeyGen time",
                                                          kMainKeyGenStage),
                            emvpcc::Profiler::Line::Stage("Average GenerateTDM time",
                                                          kMainGenerateTdmStage),
                            emvpcc::Profiler::Line::Stage("Average Encode time",
                                                          kMainEncodeStage),
                            emvpcc::Profiler::Line::Stage("Average Query time",
                                                          kMainQueryStage),
                            emvpcc::Profiler::Line::Value("Average Calculate Mask time",
                                                          avg_mask_ns),
                            emvpcc::Profiler::Line::Value("Pure Query Generation Time",
                                                          pure_query_ns),
                            emvpcc::Profiler::Line::Stage("Average Answer time",
                                                          kMainAnswerStage),
                            emvpcc::Profiler::Line::Stage("Average Decode time",
                                                          kMainDecodeStage),
                        });
  std::cout << "\n--- Encode Breakdown ---\n";
  encode_detail_profiler.PrintLinesMs(std::cout, static_cast<uint64_t>(iterations),
                                      {
                                          emvpcc::Profiler::Line::Stage("Encode RLC prep",
                                                                        kMainEncodeRlcPrepStage),
                                          emvpcc::Profiler::Line::Stage("Encode identity copy",
                                                                        kMainEncodeIdentityCopyStage),
                                          emvpcc::Profiler::Line::Stage("Encode coded MatMul",
                                                                        kMainEncodeMatMulStage),
                                          emvpcc::Profiler::Line::Stage("Encode add mask",
                                                                        kMainEncodeMaskAddStage),
                                          emvpcc::Profiler::Line::Stage("Encode layout transform",
                                                                        kMainEncodeTransformStage),
                                          emvpcc::Profiler::Line::Stage("Encode total (internal)",
                                                                        kMainEncodeTotalStage),
                                      });
  std::cout << "\n--- Query Breakdown ---\n";
  query_detail_profiler.PrintLinesMs(std::cout, static_cast<uint64_t>(iterations),
                                     {
                                         emvpcc::Profiler::Line::Stage("Query Dual prep",
                                                                       kMainQueryDualPrepStage),
                                         emvpcc::Profiler::Line::Stage("Query Sample nullspace",
                                                                       kMainQuerySampleNullspaceStage),
                                         emvpcc::Profiler::Line::Stage("Query Dual MatVec",
                                                                       kMainQueryDualMatVecStage),
                                         emvpcc::Profiler::Line::Stage("Query Embed coeff",
                                                                       kMainQueryEmbedCoeffStage),
                                         emvpcc::Profiler::Line::Stage("Query Add plain vector",
                                                                       kMainQueryAddPlainStage),
                                         emvpcc::Profiler::Line::Stage("Query Eval mask",
                                                                       kMainQueryEvalMaskStage),
                                         emvpcc::Profiler::Line::Stage("Query Sample scale coeff",
                                                                       kMainQuerySampleScaleCoeffStage),
                                         emvpcc::Profiler::Line::Stage("Query Scale blocks",
                                                                       kMainQueryScaleBlocksStage),
                                         emvpcc::Profiler::Line::Stage("Query Total (internal)",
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
                                         emvpcc::Profiler::Line::Value("PIM Setup (LoadMatrix)",
                                                                       pim_setup_ns),
                                         emvpcc::Profiler::Line::Value("PIM Average Answer time",
                                                                       avg_pim_answer_ns),
                                         emvpcc::Profiler::Line::Stage("PIM Average Pack Query(B)",
                                                                       kMainPimPackStage),
                                         emvpcc::Profiler::Line::Stage("PIM Average H2D Query(B) transfer",
                                                                       kMainPimH2DStage),
                                         emvpcc::Profiler::Line::Stage("PIM Average DPU kernel launch",
                                                                       kMainPimKernelStage),
                                         emvpcc::Profiler::Line::Stage("PIM Average D2H Result(C) transfer",
                                                                       kMainPimD2HStage),
                                         emvpcc::Profiler::Line::Stage("PIM Average Unpack Result(C, Answer path)",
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
