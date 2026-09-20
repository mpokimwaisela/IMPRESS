#include "utils.h"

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

std::tuple<uint32_t, uint32_t, uint32_t, uint32_t> Prms(double sec, double f, uint32_t ll) {
  if (sec <= 0.0 || f <= 1.0 || ll == 0) {
    throw std::invalid_argument("Prms expects sec>0, f>1, ll>0");
  }

  // Temporary IMPRESS fixed-block 128-bit tuples for evaluation chunk sizes.
  // Return order is (l, k, s, b), with n = l + k = s * b.
  if (std::abs(sec - 128.0) < 1e-9 &&
      std::abs(f - 1.25) < 1e-9) {
    if (ll == 6144u) {
      return {6144u, 1536u, 120u, 64u};
    }
    if (ll == 24576u) {
      return {24576u, 6144u, 80u, 384u};
    }
    if (ll == 49152u) {
      return {49152u, 13312u, 61u, 1024u};
    }
  }

  int b = static_cast<int>(std::floor(f)) + 1;
  int k = FindK(sec, b);
  int l2 = static_cast<int>(std::floor(static_cast<double>(k) / (f - 1.0)));
  int ll_local = static_cast<int>(ll);

  if (l2 < ll_local) {
    k = static_cast<int>(std::ceil(static_cast<double>(ll_local) * (f - 1.0)));
    b = 1 + static_cast<int>(std::floor(
                 static_cast<double>(k) *
                 std::log2(static_cast<double>(k)) / sec));
  } else {
    ll_local = l2;
  }

  int n = k + ll_local;
  n = static_cast<int>(std::ceil(static_cast<double>(n) / static_cast<double>(b))) * b;
  k = n - ll_local;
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
