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
// Constraint: S^2 + S*sqrt(D) + D/4 < p/2.
int32_t ComputeSafeScale(uint32_t p, int dim);

// Return default QuantParams for p=65537, with S computed for the given dim.
QuantParams DefaultQuantParams(int dim);

// L2-normalize a float vector in-place.
void L2Normalize(float* vec, int dim);

// Quantize one scalar to Fp. Negative scaled integers map to p + value.
uint32_t QuantizeScalar(float value, const QuantParams& qp);

// Quantize a single L2-normalized float vector to Fp elements.
// Negative scaled integers map to p + value.
std::vector<uint32_t> QuantizeVec(const float* vec, int dim,
                                  const QuantParams& qp);

// Batch-quantize n_vectors (each of length dim). Input must be L2-normalized.
std::vector<uint32_t> QuantizeBatch(const float* data, int n_vectors, int dim,
                                    const QuantParams& qp);

// Interpret a decoded Fp score as a signed integer.
// Values in [0, (p-1)/2] are positive; [(p+1)/2, p-1] are negative.
int32_t FpToSignedScore(uint32_t fp_val, uint32_t p);

}  // namespace IMPRESS
