#include <cstdlib>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

#include "profiler.h"
#include "ring_slsn_mvp.h"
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
constexpr int kDemoIterations = 10;
constexpr double kGiB = 1024.0 * 1024.0 * 1024.0;

bool ExpectEqual(const std::vector<uint32_t>& got,
                 const std::vector<uint32_t>& expected,
                 const char* label) {
  if (got.size() != expected.size()) {
    std::cerr << label << " size mismatch: got=" << got.size()
              << " expected=" << expected.size() << '\n';
    return false;
  }
  for (size_t i = 0; i < got.size(); ++i) {
    if (got[i] != expected[i]) {
      std::cerr << label << " mismatch at " << i << ": got=" << got[i]
                << " expected=" << expected[i] << '\n';
      return false;
    }
  }
  return true;
}

double Ms(uint64_t ns) { return static_cast<double>(ns) / 1e6; }

}  // namespace

int main() {
  const int iterations = kDemoIterations;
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
  uint64_t sink = 0;
  uint64_t offline_ns = 0;
  uint64_t online_ns = 0;
  uint64_t encrypt_ns = 0;
  uint64_t cpu_answer_ns = 0;
  uint64_t decrypt_ns = 0;
  uint64_t pim_setup_ns = 0;
  uint64_t pim_answer_ns = 0;

#ifdef ENABLE_PIM
  const char* pim_binary_env = std::getenv("SLSN_PIM_BINARY");
  if (pim_binary_env == nullptr || pim_binary_env[0] == '\0') {
    pim_binary_env = std::getenv("PIM_BINARY");
  }
  const std::string pim_binary =
      (pim_binary_env != nullptr && pim_binary_env[0] != '\0')
          ? std::string(pim_binary_env)
          : std::string(DPU_BINARY_DIR) + "/dpu_gemv_fermat.bin";
  emvp::PimContext pim_ctx(0u, pim_binary.c_str());
  std::cout << "PIM: loaded binary " << pim_binary << '\n';
  std::cout << "PIM: allocated " << pim_ctx.NumDpus()
            << " DPUs (all available)\n";
#endif

  emvp::SecretKey sk;
  emvp::Matrix Encrypted(m, n);

  {
    emvp::Timer offline_timer;
    sk = slsn.KeyGen(emvp::Key128FromSeed(static_cast<uint64_t>(seed)));
    slsn.EncodeWithTdmSliceInto(sk, matrix, /*slice_num=*/0,
                                Encrypted.data.data());
    offline_ns = offline_timer.ElapsedNs();
  }

#ifdef ENABLE_PIM
  {
    emvp::Timer setup_timer;
    pim_ctx.LoadMatrix(Encrypted, s, p);
    pim_setup_ns = setup_timer.ElapsedNs();
  }
#endif

  for (int i = 0; i < iterations; ++i) {
    emvp::SlsnQuery client_query;
    emvp::SlsnAux aux;
    std::vector<uint32_t> response;
    std::vector<uint32_t> decoded;
    {
      emvp::Timer online_timer;

      const std::vector<uint32_t> query = emvp::RandomPrimeFieldVector(l, p);
      {
        emvp::Timer encrypt_timer;
        auto query_pair = slsn.Query(sk, query);
        client_query = std::move(query_pair.first);
        aux = std::move(query_pair.second);
        encrypt_ns += encrypt_timer.ElapsedNs();
      }

      {
        emvp::Timer answer_timer;
        response = slsn.Answer(Encrypted, client_query);
        cpu_answer_ns += answer_timer.ElapsedNs();
      }

#ifdef ENABLE_PIM
      {
        const std::vector<uint32_t>* pim_response = nullptr;
        {
          emvp::Timer pim_answer_timer;
          pim_response = &pim_ctx.AnswerView(client_query.vec.data());
          pim_answer_ns += pim_answer_timer.ElapsedNs();
        }

        if (!ExpectEqual(*pim_response, response, "PIM Answer")) {
          return 1;
        }
        if (i == 0) {
          std::cout << "PIM: result matches CPU (verified)\n";
        }
      }
#endif

      {
        emvp::Timer decrypt_timer;
        decoded = slsn.Decode(sk, response, aux);
        decrypt_ns += decrypt_timer.ElapsedNs();
      }
      online_ns += online_timer.ElapsedNs();

      if (!decoded.empty()) {
        sink ^= decoded[0];
      }
    }
  }

  const uint64_t denom = static_cast<uint64_t>(iterations);
  const uint64_t avg_online_ns = online_ns / denom;
  const uint64_t avg_encrypt_ns = encrypt_ns / denom;
  const uint64_t avg_answer_ns = cpu_answer_ns / denom;
  const uint64_t avg_decrypt_ns = decrypt_ns / denom;

  std::cout << std::fixed << std::setprecision(3);
  std::cout << "Benchmark SLSN Complete\n";
  std::cout << "Online iterations: " << iterations << '\n';
  std::cout << "Params: m=" << m << ", l=" << l << ", k=" << k << ", n=" << n << ", s=" << s << ", b=" << b << '\n';
  std::cout << "Encrypted matrix size: "<< (static_cast<double>(m) * n * sizeof(uint32_t)) / (kGiB)<< " GiB\n";
  std::cout << "Offline setup time: " << Ms(offline_ns) << " ms\n";
  std::cout << "Average CPU online time: " << Ms(avg_online_ns) << " ms\n";
  std::cout << "Average Encrypt time: " << Ms(avg_encrypt_ns) << " ms\n";
  std::cout << "Average CPU EMVP time: " << Ms(avg_answer_ns) << " ms\n";
  std::cout << "Average Decrypt time: " << Ms(avg_decrypt_ns) << " ms\n";
  // std::cout << "Checksum sink: " << sink << '\n';

#ifdef ENABLE_PIM
  {
    const uint64_t avg_pim_answer_ns = pim_answer_ns / denom;
    std::cout << "\n--- PIM Results ---\n";
    std::cout << "PIM Setup (LoadMatrix): " << Ms(pim_setup_ns) << " ms\n";
    std::cout << "PIM Average EMVP time: " << Ms(avg_pim_answer_ns) << " ms\n";
    std::cout << "CPU vs PIM EMVP speedup: " << std::setprecision(2) << (avg_pim_answer_ns > 0 ? static_cast<double>(avg_answer_ns) / static_cast<double>(avg_pim_answer_ns) : 0.0) << "x\n";
  }
#endif

  return 0;
}
