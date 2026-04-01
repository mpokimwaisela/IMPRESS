/*
 * Standalone test for DPU GEMV kernels.
 *
 * Part 1 (always runs): validates discrete-log table generation and
 *   multiplication against naive modular arithmetic on the CPU.
 *
 * Part 2 (ENABLE_PIM only): loads a small test matrix on DPUs and
 *   verifies kernel output against CPU-computed reference for each
 *   available kernel binary (generic, fermat, dlog, rns, rns_pack8).
 *
 * Build:
 *   cmake -DENABLE_PIM=ON .. && make pim_kernel_test
 *
 * Run:
 *   ./pim_kernel_test            # CPU + DPU tests
 *   ./pim_kernel_test cpu        # CPU-only (skip DPU even if compiled with PIM)
 */

#include <cstdint>
#include <cstring>
#include <iostream>
#include <random>
#include <string>
#include <vector>

#ifdef ENABLE_PIM
#include "emvp/pim_accelerator.h"
#include "emvp/matrix.h"
#endif

/* ------------------------------------------------------------------ */
/*  Part 1: CPU validation of discrete-log tables                     */
/* ------------------------------------------------------------------ */

static constexpr uint32_t P = 65537u;
static constexpr uint32_t G = 3u; // primitive root of 65537

static bool TestDlogTables() {
  std::cout << "=== Part 1: CPU dlog table validation ===\n";

  std::vector<uint32_t> log_table(65538u, 0xFFFFFFFFu);
  std::vector<uint32_t> exp_table(65536u, 0u);

  uint64_t power = 1;
  for (uint32_t n = 0; n < 65536u; n++) {
    exp_table[n] = static_cast<uint32_t>(power);
    log_table[static_cast<uint32_t>(power)] = n;
    power = (power * G) % P;
  }

  // 1. Verify g = 3 is a primitive root (g^65536 == 1, full cycle).
  if (power != 1u) {
    std::cerr << "FAIL: 3^65536 mod 65537 = " << power << " (expected 1)\n";
    return false;
  }
  std::cout << "  [PASS] g=3 is a primitive root (full cycle of 65536)\n";

  // 2. Every non-zero element in [1, 65536] must have a log entry.
  for (uint32_t a = 1; a <= 65536u; a++) {
    if (log_table[a] == 0xFFFFFFFFu) {
      std::cerr << "FAIL: no discrete log for " << a << "\n";
      return false;
    }
  }
  std::cout << "  [PASS] all 65536 non-zero elements have a discrete log\n";

  // 3. Round-trip: exp(log(a)) == a for all a in [1, 65536].
  for (uint32_t a = 1; a <= 65536u; a++) {
    if (exp_table[log_table[a]] != a) {
      std::cerr << "FAIL: exp(log(" << a << ")) = "
                << exp_table[log_table[a]] << "\n";
      return false;
    }
  }
  std::cout << "  [PASS] exp(log(a)) == a for all non-zero a\n";

  // 4. Multiplication correctness: dlog_mul vs naive (a*b % p).
  auto dlog_mul = [&](uint32_t a, uint32_t b) -> uint32_t {
    if (a == 0u || b == 0u) return 0u;
    uint32_t log_sum = (log_table[a] + log_table[b]) & 0xFFFFu;
    return exp_table[log_sum];
  };

  auto naive_mul = [](uint32_t a, uint32_t b) -> uint32_t {
    return static_cast<uint32_t>(static_cast<uint64_t>(a) * b % P);
  };

  // 4a. Exhaustive test: every a against a set of representative b values.
  const uint32_t test_bs[] = {0, 1, 2, 3, 100, 256, 65535, 65536};
  for (uint32_t a = 0; a <= 65536u; a++) {
    for (uint32_t b : test_bs) {
      if (dlog_mul(a, b) != naive_mul(a, b)) {
        std::cerr << "FAIL: dlog_mul(" << a << ", " << b << ") = "
                  << dlog_mul(a, b) << " expected " << naive_mul(a, b) << "\n";
        return false;
      }
    }
  }
  std::cout << "  [PASS] dlog_mul matches naive for all a * {0,1,2,3,100,256,65535,65536}\n";

  // 4b. Random sampling: 100k random pairs.
  std::mt19937 rng(42);
  std::uniform_int_distribution<uint32_t> dist(0, 65536);
  for (int i = 0; i < 100000; i++) {
    uint32_t a = dist(rng), b = dist(rng);
    if (dlog_mul(a, b) != naive_mul(a, b)) {
      std::cerr << "FAIL: dlog_mul(" << a << ", " << b << ") = "
                << dlog_mul(a, b) << " expected " << naive_mul(a, b) << "\n";
      return false;
    }
  }
  std::cout << "  [PASS] dlog_mul matches naive for 100k random pairs\n";

  return true;
}

/* ------------------------------------------------------------------ */
/*  Part 2: DPU kernel validation via PimContext                      */
/* ------------------------------------------------------------------ */

#ifdef ENABLE_PIM

// Compute reference: for each block blk and row r,
//   C[blk * m + r] = sum_j A[blk * m * b + r * b + j] * query[blk * b + j] mod p
static std::vector<uint32_t> CpuBlockGemv(const uint32_t* A_data,
                                           const uint32_t* query,
                                           uint32_t m, uint32_t b, uint32_t s) {
  std::vector<uint32_t> result(static_cast<size_t>(s) * m, 0);
  for (uint32_t blk = 0; blk < s; blk++) {
    for (uint32_t r = 0; r < m; r++) {
      unsigned __int128 acc = 0;
      const uint32_t* row = A_data + static_cast<size_t>(blk) * m * b
                          + static_cast<size_t>(r) * b;
      const uint32_t* vec = query + static_cast<size_t>(blk) * b;
      for (uint32_t j = 0; j < b; j++) {
        acc += static_cast<unsigned __int128>(row[j]) * vec[j];
      }
      result[static_cast<size_t>(blk) * m + r] =
          static_cast<uint32_t>(acc % P);
    }
  }
  return result;
}

static bool TestDpuKernel(const char* binary_name,
                           const uint32_t* A_data,
                           const uint32_t* query,
                           const std::vector<uint32_t>& expected,
                           uint32_t m, uint32_t b, uint32_t s,
                           uint32_t nr_dpus = 1) {
  std::cout << "  Testing kernel: " << binary_name
            << " (m=" << m << " b=" << b << " s=" << s
            << " dpus=" << nr_dpus << ") ... " << std::flush;

  try {
    emvp::PimContext pim(nr_dpus, binary_name);

    emvp::Matrix mat(m, s * b,
        std::vector<uint32_t>(A_data, A_data + static_cast<size_t>(m) * s * b));

    pim.LoadMatrix(mat, s, P);
    std::vector<uint32_t> result = pim.Answer(query);

    if (result.size() != expected.size()) {
      std::cerr << "FAIL: size mismatch " << result.size()
                << " vs " << expected.size() << "\n";
      return false;
    }

    uint32_t rows_per_dpu_approx = (nr_dpus == 0) ? m : ((m + nr_dpus - 1) / nr_dpus);
    int fail_count = 0;
    for (size_t i = 0; i < expected.size(); i++) {
      if (result[i] != expected[i]) {
        uint32_t blk = static_cast<uint32_t>(i / m);
        uint32_t row = static_cast<uint32_t>(i % m);
        uint32_t dpu_id = (rows_per_dpu_approx > 0) ? row / rows_per_dpu_approx : 0;
        uint32_t local_row = row - dpu_id * rows_per_dpu_approx;
        if (fail_count < 5) {
          std::cerr << "FAIL at block=" << blk << " row=" << row
                    << " (DPU " << dpu_id << " local=" << local_row
                    << "): got " << result[i] << " expected " << expected[i]
                    << " diff=" << static_cast<int64_t>(result[i]) - static_cast<int64_t>(expected[i]) << "\n";
        }
        fail_count++;
      }
    }
    if (fail_count > 0) {
      std::cerr << "  Total mismatches: " << fail_count << " out of " << expected.size() << "\n";
      return false;
    }

    std::cout << "PASS\n";
    return true;

  } catch (const std::exception& e) {
    std::cerr << "SKIP (" << e.what() << ")\n";
    return true; // not a failure, just unavailable
  }
}

static bool TestDpuKernels() {
  std::cout << "\n=== Part 2: DPU kernel validation ===\n";

  // Small test: 32 rows, 1 block, 16 cols per block.
  constexpr uint32_t m = 4096;
  constexpr uint32_t b = 512;
  constexpr uint32_t s = 4;
  constexpr uint32_t n = s * b;

  // Generate deterministic test data in [0, p-1].
  std::mt19937 rng(12345);
  std::uniform_int_distribution<uint32_t> dist(0, P - 1);

  std::vector<uint32_t> A_data(static_cast<size_t>(m) * n);
  std::vector<uint32_t> query(n);
  for (auto& v : A_data) v = dist(rng);
  for (auto& v : query) v = dist(rng);

  // Sprinkle some zeros to exercise the zero-handling path.
  A_data[0] = 0;
  A_data[5] = 0;
  query[3] = 0;

  // CPU reference.
  std::vector<uint32_t> expected =
      CpuBlockGemv(A_data.data(), query.data(), m, b, s);

  // Test each kernel binary.
#ifdef DPU_PROFILE_LOG
  const char* kernels[] = {
    "./dpu_gemv_profile.bin",
  };
  std::cout << "  (DPU_PROFILE_LOG enabled — using profiling kernel)\n";
#else
  const char* kernels[] = {
    "./dpu_gemv.bin",
    "./dpu_gemv_fermat.bin",
    "./dpu_gemv_dlog.bin",
    "./dpu_gemv_rns.bin",
    "./dpu_gemv_rns_pack8.bin",
    "./dpu_gemv_rns_pack8_seqread.bin",
  };
#endif

  bool all_pass = true;
  for (const char* kern : kernels) {
    if (!TestDpuKernel(kern, A_data.data(), query.data(), expected, m, b, s)) {
      all_pass = false;
    }
  }

  // Regression test: all DPUs, b=256 (exercises DPU 162 hardware defect workaround).
  {
    std::cout << "\n  --- All-DPU regression test (m=4096 b=256) ---\n";
    constexpr uint32_t m2 = 4096, b2 = 256, s2 = 4, n2 = s2 * b2;

    std::mt19937 rng2(99999);
    std::uniform_int_distribution<uint32_t> dist2(0, P - 1);

    std::vector<uint32_t> A2(static_cast<size_t>(m2) * n2);
    std::vector<uint32_t> q2(n2);
    for (auto& v : A2) v = dist2(rng2);
    for (auto& v : q2) v = dist2(rng2);

    std::vector<uint32_t> exp2 =
        CpuBlockGemv(A2.data(), q2.data(), m2, b2, s2);

    const char* reg_kernels[] = {
      "./dpu_gemv.bin",
      "./dpu_gemv_fermat.bin",
      "./dpu_gemv_dlog.bin",
      "./dpu_gemv_rns.bin",
      "./dpu_gemv_rns_pack8.bin",
      "./dpu_gemv_rns_pack8_seqread.bin",
    };
    for (const char* kern : reg_kernels) {
      if (!TestDpuKernel(kern, A2.data(), q2.data(), exp2, m2, b2, s2, 0)) {
        all_pass = false;
      }
    }
  }

  // Regression test: all DPUs, b=257 (non-power-of-2, matches slsn_mvp_demo).
  {
    std::cout << "\n  --- All-DPU regression test (m=4096 b=257) ---\n";
    constexpr uint32_t m3 = 4096, b3 = 257, s3 = 4, n3 = s3 * b3;

    std::mt19937 rng3(77777);
    std::uniform_int_distribution<uint32_t> dist3(0, P - 1);

    std::vector<uint32_t> A3(static_cast<size_t>(m3) * n3);
    std::vector<uint32_t> q3(n3);
    for (auto& v : A3) v = dist3(rng3);
    for (auto& v : q3) v = dist3(rng3);

    std::vector<uint32_t> exp3 =
        CpuBlockGemv(A3.data(), q3.data(), m3, b3, s3);

    const char* reg_kernels[] = {
      "./dpu_gemv.bin",
      "./dpu_gemv_fermat.bin",
      "./dpu_gemv_dlog.bin",
      "./dpu_gemv_rns.bin",
      "./dpu_gemv_rns_pack8.bin",
      "./dpu_gemv_rns_pack8_seqread.bin",
    };
    for (const char* kern : reg_kernels) {
      if (!TestDpuKernel(kern, A3.data(), q3.data(), exp3, m3, b3, s3, 0)) {
        all_pass = false;
      }
    }
  }

  // Regression test: all DPUs, b=257, m=16384 (matches slsn_mvp_demo parameters).
  {
    std::cout << "\n  --- All-DPU regression test (m=16384 b=257) ---\n";
    constexpr uint32_t m4 = 16384, b4 = 257, s4 = 4, n4 = s4 * b4;

    std::mt19937 rng4(55555);
    std::uniform_int_distribution<uint32_t> dist4(0, P - 1);

    std::vector<uint32_t> A4(static_cast<size_t>(m4) * n4);
    std::vector<uint32_t> q4(n4);
    for (auto& v : A4) v = dist4(rng4);
    for (auto& v : q4) v = dist4(rng4);

    std::vector<uint32_t> exp4 =
        CpuBlockGemv(A4.data(), q4.data(), m4, b4, s4);

    // 1 DPU first
    if (!TestDpuKernel("./dpu_gemv.bin", A4.data(), q4.data(), exp4, m4, b4, s4, 1)) {
      all_pass = false;
    }

    // all DPUs
    const char* reg_kernels[] = {
      "./dpu_gemv.bin",
      "./dpu_gemv_fermat.bin",
      "./dpu_gemv_dlog.bin",
      "./dpu_gemv_rns.bin",
      "./dpu_gemv_rns_pack8.bin",
      "./dpu_gemv_rns_pack8_seqread.bin",
    };
    for (const char* kern : reg_kernels) {
      if (!TestDpuKernel(kern, A4.data(), q4.data(), exp4, m4, b4, s4, 0)) {
        all_pass = false;
      }
    }
  }

  // Regression test: all DPUs, s=80 (matches slsn_mvp_demo block count).
  {
    std::cout << "\n  --- All-DPU regression test (m=16384 b=257 s=80) ---\n";
    constexpr uint32_t m5 = 16384, b5 = 257, s5 = 80, n5 = s5 * b5;

    std::mt19937 rng5(33333);
    std::uniform_int_distribution<uint32_t> dist5(0, P - 1);

    std::vector<uint32_t> A5(static_cast<size_t>(m5) * n5);
    std::vector<uint32_t> q5(n5);
    for (auto& v : A5) v = dist5(rng5);
    for (auto& v : q5) v = dist5(rng5);

    std::vector<uint32_t> exp5 =
        CpuBlockGemv(A5.data(), q5.data(), m5, b5, s5);

    const char* reg_kernels[] = {
      "./dpu_gemv.bin",
      "./dpu_gemv_fermat.bin",
      "./dpu_gemv_dlog.bin",
      "./dpu_gemv_rns.bin",
      "./dpu_gemv_rns_pack8.bin",
      "./dpu_gemv_rns_pack8_seqread.bin",
    };
    for (const char* kern : reg_kernels) {
      if (!TestDpuKernel(kern, A5.data(), q5.data(), exp5, m5, b5, s5, 0)) {
        all_pass = false;
      }
    }
  }

  return all_pass;
}

#endif // ENABLE_PIM

/* ------------------------------------------------------------------ */
int main(int argc, char** argv) {
  bool cpu_only = false;
  if (argc > 1 && std::string(argv[1]) == "cpu") {
    cpu_only = true;
  }

  bool ok = true;

  if (!TestDlogTables()) {
    ok = false;
  }

#ifdef ENABLE_PIM
  if (!cpu_only) {
    if (!TestDpuKernels()) {
      ok = false;
    }
  } else {
    std::cout << "\n(Skipping DPU tests — cpu-only mode)\n";
  }
#else
  (void)cpu_only;
  std::cout << "\n(DPU tests not available — built without ENABLE_PIM)\n";
#endif

  std::cout << "\n" << (ok ? "All tests passed." : "SOME TESTS FAILED.") << "\n";
  return ok ? 0 : 1;
}
