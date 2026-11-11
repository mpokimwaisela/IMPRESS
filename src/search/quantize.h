#pragma once

#include <cstdint>
#include <vector>

namespace IMPRESS {

struct QuantParams {
  uint32_t p;
  int32_t  scale;  // S
};

// Compute the largest safe scale S such that the quantized inner product
// of two L2-normalized D-dimensional vectors does not overflow mod p.
// Constraint: S^2 + S*sqrt(D) + D/4 < p/2. (Both sides rounded to nearest.)
int32_t ComputeSafeScale(uint32_t p, int dim);

// Scales of the search path (script/impress/ivf_index.py mirrors them).
// Queries round to nearest (error <= sqrt(D)/2); database vectors are rounded
// score-aware (each coordinate within 1 of S*(x - c), error <= sqrt(D)) after
// subtracting a centre c with max |x - c| <= radius. Scores then stay within
// (p-1)/2: (S_q + sqrt(D)/2) * (S_x * radius + sqrt(D)) <= (p-1)/2.
int32_t ComputeQueryScale(uint32_t p, int dim);
int32_t ComputeDatabaseScale(uint32_t p, int dim, int32_t query_scale,
                             double radius = 1.0);

// Database quantization: centre (optional, D floats) and scale.
struct DatabaseQuant {
  uint32_t p = 0;
  int32_t scale = 0;
  const float* center = nullptr;
};

// Score-aware rounding of S * (vec - center) (ScaNN's anisotropic loss on the
// integer grid): start from nearest rounding, then flip the rounding of single
// coordinates while that lowers  eta * (e . u)^2 + |e|^2,  e the rounding
// error and u = vec / |vec|. The error along vec reaches the scores of its near
// neighbours almost fully; eta = (D-1) T^2 / (1 - T^2) with T = 0.9.
void QuantizeDatabaseVec(const float* vec, int dim, const DatabaseQuant& dq,
                         uint32_t* out);

// Quantize one scalar to Fp. Negative scaled integers map to p + value.
uint32_t QuantizeScalar(float value, const QuantParams& qp);

// Quantize a single L2-normalized float vector to Fp elements.
// Negative scaled integers map to p + value.
std::vector<uint32_t> QuantizeVec(const float* vec, int dim,
                                  const QuantParams& qp);

// Interpret a decoded Fp score as a signed integer.
// Values in [0, (p-1)/2] are positive; [(p+1)/2, p-1] are negative.
int32_t FpToSignedScore(uint32_t fp_val, uint32_t p);

}  // namespace IMPRESS
