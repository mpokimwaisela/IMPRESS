// Roofline inputs for EMVP on the CPU, measured under one configuration (the
// OpenMP threads and binding of the calling environment):
//
//   emvp_roofline bandwidth [--mib N] [--cache-mib C] [--reps R]
//       DRAM bandwidth: a read-only uint32 stream (what Answer does with the
//       encoded matrix) over N MiB and the STREAM triad a = b + q*c on doubles
//       (STREAM's byte counting: 24 B per element). Cache bandwidth: the same
//       read stream over C MiB (the in-cache control's footprint), re-read many
//       times by the same threads so it stays in their caches. Arrays are
//       first-touched by the threads that use them. Prints the best of R
//       repetitions.
//   emvp_roofline peak [--seconds S]
//       Peak arithmetic throughput of Answer's AVX2 inner loop (mvp.cpp:
//       _mm256_mul_epu32 on even and odd 32-bit lanes, _mm256_add_epi64 into
//       64-bit accumulators) from registers, counting 2 operations (multiply,
//       add) per 32-bit element as the roofline does.
//   emvp_roofline emvp (--gib G | --cols L) [--rows M] [--queries Q] [--seed S]
//       One EMVP query, split into query encryption (RingSlsnMVP::Query), CPU
//       evaluation (Answer) and decryption (Decode), averaged over Q queries,
//       for a random M x l matrix of G GiB (l = G GiB / (4 M)), or with l = L
//       columns; p = 65537, 128-bit security, expansion 1.25, as the demo.
//       Prints m, l, n, s, b and the encoded-matrix rate of Answer (GB/s,
//       GOPS). With few rows the encoded matrix stays in the last-level cache
//       across queries: the in-cache control of the roofline.
//
// Every mode prints one "key=value" line.

#include <immintrin.h>
#include <omp.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "ring_slsn_mvp.h"
#include "utils.h"

namespace {

double Now() {
  return std::chrono::duration<double>(
             std::chrono::steady_clock::now().time_since_epoch())
      .count();
}

std::string Arg(int argc, char** argv, const std::string& key, const std::string& def) {
  for (int i = 2; i + 1 < argc; ++i) {
    if (argv[i] == key) return argv[i + 1];
  }
  return def;
}

// Best read rate (GB/s) of `passes` back-to-back read-only passes over a
// MiB-sized uint32 array, over `reps` repetitions. The static schedule gives
// every thread the same chunk in each pass, so a small array stays in the
// threads' caches.
double ReadRate(size_t mib, int passes, int reps, uint64_t* sink) {
  const size_t n32 = mib * (1u << 20) / sizeof(uint32_t);
  uint32_t* a = static_cast<uint32_t*>(std::aligned_alloc(64, n32 * sizeof(uint32_t)));
#pragma omp parallel for schedule(static)
  for (size_t i = 0; i < n32; i += 32) {
    for (size_t j = i; j < i + 32; ++j) a[j] = static_cast<uint32_t>(j);
  }
  double best = 0.0;
  for (int r = 0; r <= reps; ++r) {  // repetition 0 warms the caches, not timed
    const double t0 = Now();
    uint64_t total = 0;
#pragma omp parallel reduction(+ : total)
    {
      // Four independent sums, two cache lines per step, so each core keeps
      // many loads in flight (as Answer's unrolled loop does).
      __m256i acc0 = _mm256_setzero_si256(), acc1 = acc0, acc2 = acc0, acc3 = acc0;
      for (int pass = 0; pass < passes; ++pass) {
#pragma omp for schedule(static)
        for (size_t i = 0; i < n32; i += 32) {
          const __m256i* v = reinterpret_cast<const __m256i*>(a + i);
          acc0 = _mm256_add_epi32(acc0, _mm256_load_si256(v));
          acc1 = _mm256_add_epi32(acc1, _mm256_load_si256(v + 1));
          acc2 = _mm256_add_epi32(acc2, _mm256_load_si256(v + 2));
          acc3 = _mm256_add_epi32(acc3, _mm256_load_si256(v + 3));
        }
      }
      alignas(32) uint32_t lanes[8];
      _mm256_store_si256(reinterpret_cast<__m256i*>(lanes),
                         _mm256_add_epi32(_mm256_add_epi32(acc0, acc1),
                                          _mm256_add_epi32(acc2, acc3)));
      for (uint32_t v : lanes) total += v;
    }
    const double dt = Now() - t0;
    *sink += total;
    if (r > 0) best = std::max(best, passes * n32 * sizeof(uint32_t) / dt / 1e9);
  }
  std::free(a);
  return best;
}

int Bandwidth(size_t mib, size_t cache_mib, int reps) {
  const int threads = omp_get_max_threads();
  uint64_t sink = 0;
  const double best_read = ReadRate(mib, 1, reps, &sink);
  const double best_cache = ReadRate(cache_mib, 200, reps, &sink);

  // STREAM triad on three double arrays of mib/3 MiB each.
  const size_t nd = mib * (1u << 20) / 3 / sizeof(double);
  double* x = static_cast<double*>(std::aligned_alloc(64, nd * sizeof(double)));
  double* y = static_cast<double*>(std::aligned_alloc(64, nd * sizeof(double)));
  double* z = static_cast<double*>(std::aligned_alloc(64, nd * sizeof(double)));
#pragma omp parallel for schedule(static)
  for (size_t i = 0; i < nd; ++i) {
    x[i] = 1.0;
    y[i] = 2.0;
    z[i] = 0.0;
  }
  double best_triad = 0.0;
  const double q = 3.0;
  for (int r = 0; r < reps; ++r) {
    const double t0 = Now();
#pragma omp parallel for schedule(static)
    for (size_t i = 0; i < nd; ++i) z[i] = x[i] + q * y[i];
    const double dt = Now() - t0;
    best_triad = std::max(best_triad, 3.0 * nd * sizeof(double) / dt / 1e9);
  }
  sink += static_cast<uint64_t>(z[nd / 2]);
  std::free(x);
  std::free(y);
  std::free(z);
  std::cout << "bandwidth threads=" << threads << " mib=" << mib << " reps=" << reps
            << " read_gbs=" << best_read << " triad_gbs=" << best_triad
            << " cache_mib=" << cache_mib << " cache_gbs=" << best_cache
            << " sink=" << (sink & 1) << "\n";
  return 0;
}

int Peak(double seconds) {
  const int threads = omp_get_max_threads();
  constexpr int kUnroll = 8;         // independent accumulator pairs
  constexpr uint64_t kInner = 1u << 16;
  double total_ops = 0.0, elapsed = 0.0;
  uint64_t sink = 0;
  const double t0 = Now();
#pragma omp parallel reduction(+ : total_ops) reduction(^ : sink)
  {
    __m256i a[kUnroll], acc_e[kUnroll], acc_o[kUnroll];
    __m256i x = _mm256_set1_epi32(65521 + omp_get_thread_num());
    for (int u = 0; u < kUnroll; ++u) {
      a[u] = _mm256_set1_epi32(12345 + u);
      acc_e[u] = acc_o[u] = _mm256_setzero_si256();
    }
    uint64_t iters = 0;
    while (Now() - t0 < seconds) {
      for (uint64_t it = 0; it < kInner; ++it) {
        for (int u = 0; u < kUnroll; ++u) {
          // The compiler may not hoist the products: the operands are opaque.
          __asm__ volatile("" : "+x"(a[u]));
          const __m256i a_odd = _mm256_srli_epi64(a[u], 32);
          const __m256i x_odd = _mm256_srli_epi64(x, 32);
          acc_e[u] = _mm256_add_epi64(acc_e[u], _mm256_mul_epu32(a[u], x));
          acc_o[u] = _mm256_add_epi64(acc_o[u], _mm256_mul_epu32(a_odd, x_odd));
        }
      }
      iters += kInner;
    }
    total_ops += static_cast<double>(iters) * kUnroll * 8 * 2;  // 8 lanes x (mul + add)
    for (int u = 0; u < kUnroll; ++u) {
      alignas(32) uint64_t lanes[4];
      _mm256_store_si256(reinterpret_cast<__m256i*>(lanes),
                         _mm256_xor_si256(acc_e[u], acc_o[u]));
      for (uint64_t v : lanes) sink ^= v;
    }
  }
  elapsed = Now() - t0;
  std::cout << "peak threads=" << threads << " seconds=" << elapsed
            << " gops=" << total_ops / elapsed / 1e9 << " sink=" << (sink & 1) << "\n";
  return 0;
}

int Emvp(double gib, uint32_t cols, uint32_t rows, int queries, int64_t seed) {
  const uint32_t p = 65537;
  const uint32_t l_cols =
      cols ? cols : static_cast<uint32_t>(gib * (1ull << 30) / (4.0 * rows));
  const emvp::SlsnDerivedParams d = emvp::GetSlsnParams(128.0, 1.25, l_cols, rows);
  emvp::SlsnParams params(p);
  params.s = d.s;
  params.b = d.b;
  params.k = d.k;
  params.l = d.l;
  params.n = d.n;
  params.m = d.m;
  emvp::RingSlsnMVP slsn(params);
  const emvp::Matrix matrix = emvp::GeneratePrimeFieldMatrix(d.m, d.l, p, seed);
  emvp::Matrix encoded(d.m, d.n);
  emvp::SecretKey sk = slsn.KeyGen(emvp::Key128FromSeed(static_cast<uint64_t>(seed)));
  slsn.EncodeWithTdmSliceInto(sk, matrix, /*slice_num=*/0, encoded.data.data());

  double encrypt = 0.0, answer = 0.0, decrypt = 0.0;
  uint64_t sink = 0;
  for (int i = 0; i <= queries; ++i) {  // query 0 warms caches and is not timed
    const std::vector<uint32_t> q = emvp::RandomPrimeFieldVector(d.l, p);
    double t = Now();
    auto [query, aux] = slsn.Query(sk, q);
    const double te = Now() - t;
    t = Now();
    const std::vector<uint32_t> response = slsn.Answer(encoded, query);
    const double ta = Now() - t;
    t = Now();
    const std::vector<uint32_t> out = slsn.Decode(sk, response, aux);
    const double td = Now() - t;
    sink += out.empty() ? 0 : out[0];
    if (i > 0) {
      encrypt += te;
      answer += ta;
      decrypt += td;
    }
  }
  const double per_answer = answer / queries;
  const double enc_bytes = 4.0 * d.m * d.n;
  std::cout << "emvp threads=" << omp_get_max_threads() << " gib=" << gib
            << " m=" << d.m << " l=" << d.l << " n=" << d.n << " s=" << d.s
            << " b=" << d.b << " queries=" << queries
            << " encoded_mib=" << enc_bytes / (1 << 20)
            << " encrypt_ms=" << 1e3 * encrypt / queries
            << " answer_ms=" << 1e3 * per_answer
            << " decrypt_ms=" << 1e3 * decrypt / queries
            << " answer_gbs=" << enc_bytes / per_answer / 1e9
            << " answer_gops=" << 2.0 * d.m * d.n / per_answer / 1e9
            << " sink=" << (sink & 1) << "\n";
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    const std::string mode = argc > 1 ? argv[1] : "";
    if (mode == "bandwidth") {
      return Bandwidth(std::stoul(Arg(argc, argv, "--mib", "6144")),
                       std::stoul(Arg(argc, argv, "--cache-mib", "16")),
                       std::stoi(Arg(argc, argv, "--reps", "10")));
    }
    if (mode == "peak") return Peak(std::stod(Arg(argc, argv, "--seconds", "2")));
    if (mode == "emvp") {
      return Emvp(std::stod(Arg(argc, argv, "--gib", "1")),
                  static_cast<uint32_t>(std::stoul(Arg(argc, argv, "--cols", "0"))),
                  static_cast<uint32_t>(std::stoul(Arg(argc, argv, "--rows", "97657"))),
                  std::stoi(Arg(argc, argv, "--queries", "10")),
                  std::stoll(Arg(argc, argv, "--seed", "1")));
    }
    std::cerr << "usage: emvp_roofline bandwidth|peak|emvp [options]\n";
    return 2;
  } catch (const std::exception& e) {
    std::cerr << "error: " << e.what() << "\n";
    return 1;
  }
}
