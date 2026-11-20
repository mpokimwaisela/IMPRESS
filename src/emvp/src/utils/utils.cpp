#include "utils.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <random>

#include "rnd_api.h"

namespace emvp {

int FindK(double sec, int b) {
  const int sec_int = static_cast<int>(sec);
  for (int k = 2; k < sec_int; ++k) {
    if (static_cast<double>(k) * std::log2(static_cast<double>(k)) >=
        sec * static_cast<double>(b - 1)) {
      return k;
    }
  }
  return sec_int;
}



Matrix GeneratePrimeFieldMatrix(uint32_t rows, uint32_t cols, uint32_t p, int64_t seed) {
  Matrix matrix(rows, cols);
  if (!matrix.data.empty()) {
    randomize_vector_with_modulus_and_seed(
        matrix.data.data(),
        static_cast<uint32_t>(matrix.data.size()),
        p,
        seed);
  }
  return matrix;
}

std::array<uint8_t, 16> RandomKey128() {
  std::array<uint8_t, 16> key{};
  os_random_bytes(key.data(), static_cast<uint32_t>(key.size()));
  return key;
}

std::array<uint8_t, 16> Key128FromSeed(uint64_t seed) {
  std::array<uint8_t, 16> key{};
  for (int i = 0; i < 8; ++i) key[i] = static_cast<uint8_t>(seed >> (8 * i));
  return key;
}

std::vector<uint32_t> RandomPrimeFieldVector(uint32_t n, uint32_t p) {
  std::vector<uint32_t> vector(n);
  if (!vector.empty()) {
    randomize_vector_with_modulus(
        vector.data(),
        static_cast<uint32_t>(vector.size()),
        p);
  }
  return vector;
}

namespace {

int RoundUpInt(int x, int b) { return (x + b - 1) / b * b; }

// eprint 2025/858 §7.4 conditions for 1D-Split-LSN with fixed blocks of size b
// (as in the paper's Appendix E search script).
bool FixedBlockSecure(double sec, int k, int n, int b) {
  if (b < 2 || k < 1) return false;
  const int d = (k + b - 2) / (b - 1);  // ceil(k / (b - 1)), attack degree
  const double attack_bits =
      (d - 1) * std::log2(static_cast<double>(b)) +
      std::log2(static_cast<double>(std::min(b, d)));
  const double inclusion_exclusion =
      (static_cast<double>(n) / b + 1.0) * k - n;
  return attack_bits >= sec && inclusion_exclusion > sec;
}

}  // namespace

std::tuple<uint32_t, uint32_t, uint32_t, uint32_t> Prms(double sec, double f, uint32_t ll) {
  if (sec <= 0.0 || f <= 1.0 || ll == 0) {
    throw std::invalid_argument("Prms expects sec>0, f>1, ll>0");
  }

  // Hand-picked 128-bit tuple for the widest chunk: extra redundancy
  // (k = 13312 > l/4) buys b = 1024 and s = 61, better than the search below
  // (b = 946, s = 65). It satisfies the same §7.4 conditions (134 bits).
  // Return order is (l, k, s, b), with n = l + k = s * b.
  if (std::abs(sec - 128.0) < 1e-9 && std::abs(f - 1.25) < 1e-9 &&
      ll == 49152u) {
    return {49152u, 13312u, 61u, 1024u};
  }

  // Fixed (contiguous) blocks, as IMPRESS lays out the payload. Security per
  // Benhamouda et al., "EMVP from Secret Dual Codes" (eprint 2025/858) §7.4:
  // the split-LSN algebraic attack costs b^(d-1) * min(b, d) with
  // d = ceil(k / (b - 1)), and we need (n/b + 1) * k >= n + sec. (The larger
  // blocks b = 1 + k log2(k) / sec of §7.4.1 need a fresh random block
  // partition per query, which IMPRESS does not do.)
  const int ll_in = static_cast<int>(ll);
  int b = static_cast<int>(std::floor(f)) + 1;
  int k = static_cast<int>(std::ceil(sec * (b - 1) / std::log2(static_cast<double>(b))));
  int ll_local = static_cast<int>(std::floor(static_cast<double>(k) / (f - 1.0)));

  if (ll_local < ll_in) {
    // Paper's find_largest_b: n = floor(f * l), k = n - l, then the largest
    // block size meeting the conditions. Rounding n up to a multiple of b
    // afterwards only adds redundancy (larger k), which only adds security.
    ll_local = ll_in;
    const int n0 = static_cast<int>(std::floor(f * ll_local));
    k = n0 - ll_local;
    for (int cand = b; cand <= k; ++cand) {
      if (FixedBlockSecure(sec, k, n0, cand)) b = cand;
    }
  }

  int n = RoundUpInt(k + ll_local, b);
  k = n - ll_local;
  if (!FixedBlockSecure(sec, k, n, b)) {
    throw std::logic_error("Prms: no secure fixed-block parameters");
  }
  const double s = static_cast<double>(n) / static_cast<double>(b);

  return {
      static_cast<uint32_t>(ll_local),
      static_cast<uint32_t>(k),
      static_cast<uint32_t>(s),
      static_cast<uint32_t>(b),
  };
}

SlsnDerivedParams GetSlsnParams(double sec, double f, uint32_t ll, uint32_t m) {
  const auto [derived_l, k, s, b] = Prms(sec, f, ll);
  SlsnDerivedParams params;
  params.n = derived_l + k;
  params.m = m;
  params.l = derived_l;
  params.k = k;
  params.s = s;
  params.b = b;
  return params;
}

uint32_t RoundUp(uint32_t x, uint32_t b) {
  if (b == 0 || x % b == 0) {
    return x;
  }
  return ((x / b) + 1) * b;
}

}  // namespace emvp
