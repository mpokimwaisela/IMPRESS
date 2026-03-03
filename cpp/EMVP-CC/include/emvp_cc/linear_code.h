#ifndef EMVP_CC_LINEAR_CODE_H_
#define EMVP_CC_LINEAR_CODE_H_

#include <cstdint>
#include <vector>

#include "emvp_cc/field.h"

namespace emvpcc {
namespace linear_code {

std::vector<uint32_t> Generate1DDualMatrix(uint32_t l, uint32_t k,
                                           const PrimeField& field,
                                           int64_t seed);

std::vector<uint32_t> Generate1DRLCMatrix(uint32_t l, uint32_t k,
                                          const PrimeField& field,
                                          int64_t seed);

std::vector<uint32_t> Generate1DRLCMatrixFromDual(uint32_t l, uint32_t k,
                                                  const PrimeField& field,
                                                  const std::vector<uint32_t>& dual_matrix);

}  // namespace linear_code
}  // namespace emvpcc

#endif  // EMVP_CC_LINEAR_CODE_H_
