#ifndef EMVP_CC_MATRIX_H_
#define EMVP_CC_MATRIX_H_

#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

namespace emvpcc {

struct Matrix {
  uint32_t rows = 0;
  uint32_t cols = 0;
  std::vector<uint32_t> data;

  Matrix() = default;

  Matrix(uint32_t r, uint32_t c)
      : rows(r), cols(c), data(static_cast<size_t>(r) * c, 0) {}

  Matrix(uint32_t r, uint32_t c, std::vector<uint32_t> d)
      : rows(r), cols(c), data(std::move(d)) {}
};

}  // namespace emvpcc

#endif  // EMVP_CC_MATRIX_H_
