#ifndef EMVP_CC_UTILS_H_
#define EMVP_CC_UTILS_H_

#include <cstdint>
#include <tuple>
#include <vector>

#include "emvp_cc/matrix.h"

namespace emvpcc {

struct SlsnDerivedParams {
  uint32_t n = 0;
  uint32_t m = 0;
  uint32_t l = 0;
  uint32_t k = 0;
  uint32_t s = 0;
  uint32_t b = 0;
};

Matrix GeneratePrimeFieldMatrix(uint32_t rows, uint32_t cols, uint32_t p, int64_t seed);

std::vector<uint32_t> RandomPrimeFieldVector(uint32_t n, uint32_t p);

std::tuple<uint32_t, uint32_t, uint32_t, uint32_t> Prms(double sec, double f, uint32_t ll);

SlsnDerivedParams GetSlsnParams(double sec, double f, uint32_t ll, uint32_t m);

uint32_t RoundUp(uint32_t x, uint32_t b);

}  // namespace emvpcc

#endif  // EMVP_CC_UTILS_H_
