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

int32_t ComputeQueryScale(uint32_t p, int dim) {
  // Largest S with (S + sqrt(D)/2) * (S + sqrt(D)) <= (p-1)/2: the database
  // scale at radius 1, so both sides get the same precision.
  const double half_p = static_cast<double>((p - 1) / 2);
  const double rq = std::sqrt(static_cast<double>(dim)) / 2.0;
  const double rx = 2.0 * rq;
  const double b = (rq + rx) / 2.0;
  const double disc = b * b - rq * rx + half_p;
  const int32_t s = disc > 0.0 ? static_cast<int32_t>(std::floor(-b + std::sqrt(disc))) : 1;
  return s < 1 ? 1 : s;
}

int32_t ComputeDatabaseScale(uint32_t p, int dim, int32_t query_scale,
                             double radius) {
  const double half_p = static_cast<double>((p - 1) / 2);
  const double rq = std::sqrt(static_cast<double>(dim)) / 2.0;
  const double rx = 2.0 * rq;
  if (radius <= 0.0) throw std::invalid_argument("database radius must be > 0");
  const double s = (half_p / (query_scale + rq) - rx) / radius;
  const int32_t out = static_cast<int32_t>(std::floor(s));
  return out < 1 ? 1 : out;
}

void QuantizeDatabaseVec(const float* vec, int dim, const DatabaseQuant& dq,
                         uint32_t* out) {
  constexpr double kT = 0.9;
  constexpr int kMaxFlips = 8;
  const double eta = (dim - 1) * kT * kT / (1.0 - kT * kT);
  double norm = 0.0;
  for (int i = 0; i < dim; ++i) norm += static_cast<double>(vec[i]) * vec[i];
  norm = std::sqrt(norm);
  const double inv = norm > 0.0 ? 1.0 / norm : 0.0;

  double e[1024], u[1024], q[1024];
  if (dim > 1024) throw std::invalid_argument("QuantizeDatabaseVec: dim > 1024");
  double par = 0.0;
  for (int i = 0; i < dim; ++i) {
    const double c = dq.center ? static_cast<double>(dq.center[i]) : 0.0;
    const double y = (static_cast<double>(vec[i]) - c) * dq.scale;
    q[i] = std::nearbyint(y);  // round half to even, as numpy
    e[i] = q[i] - y;
    u[i] = static_cast<double>(vec[i]) * inv;
    par += e[i] * u[i];
  }
  for (int it = 0; it < kMaxFlips; ++it) {
    int best_i = -1;
    double best = 0.0;
    for (int i = 0; i < dim; ++i) {
      const double de = e[i] >= 0.0 ? -1.0 : 1.0;
      const double np = par + de * u[i];
      const double cost = eta * (np * np - par * par) + ((e[i] + de) * (e[i] + de) - e[i] * e[i]);
      if (cost < best) {  // strict: first index wins ties
        best = cost;
        best_i = i;
      }
    }
    if (best_i < 0) break;
    const double de = e[best_i] >= 0.0 ? -1.0 : 1.0;
    e[best_i] += de;
    q[best_i] += de;
    par += de * u[best_i];
  }
  for (int i = 0; i < dim; ++i) {
    const int64_t v = static_cast<int64_t>(q[i]);
    out[i] = v >= 0 ? static_cast<uint32_t>(v)
                    : static_cast<uint32_t>(static_cast<int64_t>(dq.p) + v);
  }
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
