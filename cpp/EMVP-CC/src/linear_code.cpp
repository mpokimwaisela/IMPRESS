#include "emvp_cc/linear_code.h"

#include <limits>
#include <stdexcept>

#include "rnd_api.h"

namespace emvpcc {
namespace linear_code {
namespace {

std::vector<uint32_t> GenerateP(uint32_t l, uint32_t k,
                                const PrimeField& field,
                                int64_t seed) {
  const size_t total = static_cast<size_t>(l) * k;
  std::vector<uint32_t> p_matrix(total, 0);
  if (total == 0) {
    return p_matrix;
  }

  // When one row is 16-byte aligned (k % 4 == 0), bulk generation consumes
  // the same RNG stream as row-by-row and removes per-row call overhead.
  const bool can_bulk_generate =
      ((k & 0x3u) == 0) &&
      (total <= static_cast<size_t>(std::numeric_limits<uint32_t>::max()));
  if (can_bulk_generate) {
    randomize_vector_with_modulus_and_seed(
        p_matrix.data(), static_cast<uint32_t>(total), field.Mod(), seed);
    return p_matrix;
  }

  // Fallback for non-16B row widths to preserve row-boundary RNG behavior.
  randomize_vector_with_seed(nullptr, 0, seed);
  for (uint32_t i = 0; i < l; ++i) {
    randomize_vector_with_modulus(
        p_matrix.data() + static_cast<size_t>(i) * k, k, field.Mod());
  }

  return p_matrix;
}

}  // namespace

std::vector<uint32_t> Generate1DDualMatrix(uint32_t l, uint32_t k,
                                           const PrimeField& field,
                                           int64_t seed) {
  std::vector<uint32_t> vmatrix = GenerateP(l, k, field, seed);
  field.NegVector(vmatrix, 0, vmatrix.size());
  return vmatrix;
}

std::vector<uint32_t> Generate1DRLCMatrix(uint32_t l, uint32_t k,
                                          const PrimeField& field,
                                          int64_t seed) {
  const std::vector<uint32_t> p_matrix = GenerateP(l, k, field, seed);
  std::vector<uint32_t> vmatrix(static_cast<size_t>(l) * k, 0);

  // Transpose l x k (row-major) into k x l (row-major).
#if defined(_OPENMP)
#pragma omp parallel for schedule(static)
#endif
  for (uint32_t j = 0; j < k; ++j) {
    uint32_t* dst = vmatrix.data() + static_cast<size_t>(j) * l;
    for (uint32_t i = 0; i < l; ++i) {
      dst[i] = p_matrix[static_cast<size_t>(i) * k + j];
    }
  }

  return vmatrix;
}

std::vector<uint32_t> Generate1DRLCMatrixFromDual(uint32_t l, uint32_t k,
                                                  const PrimeField& field,
                                                  const std::vector<uint32_t>& dual_matrix) {
  const size_t total = static_cast<size_t>(l) * k;
  if (dual_matrix.size() != total) {
    throw std::invalid_argument("dual_matrix size must be l*k");
  }

  std::vector<uint32_t> vmatrix(total, 0);
  const uint32_t p = field.Mod();

#if defined(_OPENMP)
#pragma omp parallel for schedule(static)
#endif
  for (uint32_t j = 0; j < k; ++j) {
    uint32_t* dst = vmatrix.data() + static_cast<size_t>(j) * l;
    for (uint32_t i = 0; i < l; ++i) {
      const uint32_t dual = dual_matrix[static_cast<size_t>(i) * k + j];
      dst[i] = (dual == 0) ? 0u : (p - dual);
    }
  }

  return vmatrix;
}

}  // namespace linear_code
}  // namespace emvpcc
