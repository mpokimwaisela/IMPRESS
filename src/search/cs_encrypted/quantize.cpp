#include "quantize.h"

#include <cmath>
#include <stdexcept>

namespace enc_ivf {

int32_t ComputeSafeScale(uint32_t p, int dim) {
  // We need: S^2 + S*sqrt(D) + D/4 < p/2
  // Solve quadratic: S^2 + sqrt(D)*S + (D/4 - p/2) < 0
  // S < (-sqrt(D) + sqrt(D + 4*(p/2 - D/4))) / 2
  double half_p = static_cast<double>(p) / 2.0;
  double sqrt_d = std::sqrt(static_cast<double>(dim));
  double discriminant = sqrt_d * sqrt_d + 4.0 * (half_p - static_cast<double>(dim) / 4.0);
  if (discriminant <= 0.0) {
    return 1;
  }
  double s_max = (-sqrt_d + std::sqrt(discriminant)) / 2.0;
  int32_t s = static_cast<int32_t>(std::floor(s_max));
  if (s < 1) s = 1;
  return s;
}

QuantParams DefaultQuantParams(int dim) {
  // p = 998244353 = 119 * 2^23 + 1. Supports NTT up to n = 2^23, which is
  // required for the ring-SLSN variant at full-corpus scale (n = next_pow2(L)
  // can reach 2^20 on MSMARCO). The previous Fermat prime 65537 capped n at
  // 2^16.
  constexpr uint32_t kP = 786433; 
  return {kP, ComputeSafeScale(kP, dim)};
}

void L2Normalize(float* vec, int dim) {
  float norm_sq = 0.0f;
  for (int i = 0; i < dim; ++i) norm_sq += vec[i] * vec[i];
  if (norm_sq < 1e-24f) return;
  float inv = 1.0f / std::sqrt(norm_sq);
  for (int i = 0; i < dim; ++i) vec[i] *= inv;
}

std::vector<uint32_t> QuantizeVec(const float* vec, int dim,
                                  const QuantParams& qp) {
  std::vector<uint32_t> out(static_cast<size_t>(dim));
  for (int i = 0; i < dim; ++i) {
    int32_t scaled = static_cast<int32_t>(std::round(vec[i] * qp.scale));
    out[i] = (scaled >= 0) ? static_cast<uint32_t>(scaled)
                           : static_cast<uint32_t>(static_cast<int64_t>(qp.p) + scaled);
  }
  return out;
}

std::vector<uint32_t> QuantizeBatch(const float* data, int n_vectors, int dim,
                                    const QuantParams& qp) {
  std::vector<uint32_t> out(static_cast<size_t>(n_vectors) * dim);
#if defined(_OPENMP)
#pragma omp parallel for schedule(static)
#endif
  for (int i = 0; i < n_vectors; ++i) {
    const float* v = data + static_cast<size_t>(i) * dim;
    uint32_t* o = out.data() + static_cast<size_t>(i) * dim;
    for (int j = 0; j < dim; ++j) {
      int32_t scaled = static_cast<int32_t>(std::round(v[j] * qp.scale));
      o[j] = (scaled >= 0) ? static_cast<uint32_t>(scaled)
                           : static_cast<uint32_t>(static_cast<int64_t>(qp.p) + scaled);
    }
  }
  return out;
}

int32_t FpToSignedScore(uint32_t fp_val, uint32_t p) {
  uint32_t half = (p - 1) / 2;
  if (fp_val <= half) return static_cast<int32_t>(fp_val);
  return static_cast<int32_t>(fp_val) - static_cast<int32_t>(p);
}

}  // namespace enc_ivf
