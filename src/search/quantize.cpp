#include "quantize.h"

#include <cmath>
#include <stdexcept>

namespace IMPRESS {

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

uint32_t QuantizeScalar(float value, const QuantParams& qp) {
  const int32_t scaled = static_cast<int32_t>(std::round(value * qp.scale));
  return (scaled >= 0)
             ? static_cast<uint32_t>(scaled)
             : static_cast<uint32_t>(static_cast<int64_t>(qp.p) + scaled);
}

std::vector<uint32_t> QuantizeVec(const float* vec, int dim,
                                  const QuantParams& qp) {
  std::vector<uint32_t> out(static_cast<size_t>(dim));
  for (int i = 0; i < dim; ++i) {
    out[i] = QuantizeScalar(vec[i], qp);
  }
  return out;
}

int32_t FpToSignedScore(uint32_t fp_val, uint32_t p) {
  uint32_t half = (p - 1) / 2;
  if (fp_val <= half) return static_cast<int32_t>(fp_val);
  return static_cast<int32_t>(fp_val) - static_cast<int32_t>(p);
}

}  // namespace IMPRESS
