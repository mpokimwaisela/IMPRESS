#pragma once

#include <cstdint>
#include <vector>

namespace IMPRESS {

struct QuantParams {
  uint32_t p;
  int32_t scale;
};

int32_t ComputeSafeScale(uint32_t p, int dim);

int32_t ComputeQueryScale(uint32_t p, int dim);
int32_t ComputeDatabaseScale(uint32_t p, int dim, int32_t query_scale,
                             double radius = 1.0);

struct DatabaseQuant {
  uint32_t p = 0;
  int32_t scale = 0;
  const float *center = nullptr;
};

void QuantizeDatabaseVec(const float *vec, int dim, const DatabaseQuant &dq,
                         uint32_t *out);

uint32_t QuantizeScalar(float value, const QuantParams &qp);

std::vector<uint32_t> QuantizeVec(const float *vec, int dim,
                                  const QuantParams &qp);

int32_t FpToSignedScore(uint32_t fp_val, uint32_t p);

} // namespace IMPRESS
