#if defined(_OPENMP) && !defined(__FFLASFFPACK_USE_OPENMP)
#define __FFLASFFPACK_USE_OPENMP
#endif
#include <givaro/modular.h>
#include <fflas-ffpack/fflas/fflas.h>

#include <cstdint>
#include <mutex>
#include <vector>

extern "C" void openblas_set_num_threads(int) __attribute__((weak));

bool FflasSupportsPrime(uint32_t p) {
  return p > 2 && p <= Givaro::Modular<double>::maxCardinality();
}

void FflasSingleThreadedBlas() {
  static std::once_flag once;
  std::call_once(once, [] {
    if (openblas_set_num_threads) openblas_set_num_threads(1);
  });
}

void MatVecFFlasF64(const double* mat, const uint32_t* vec, uint32_t* result,
                    uint32_t rows, uint32_t cols, uint32_t p) {
  using Field = Givaro::Modular<double>;
  const Field F(p);
  thread_local std::vector<double> x, y;
  x.assign(vec, vec + cols);
  y.resize(rows);
  FFLAS::fgemv(F, FFLAS::FflasNoTrans, rows, cols, F.one, mat, cols,
               x.data(), 1, F.zero, y.data(), 1);
  for (uint32_t i = 0; i < rows; ++i) {
    result[i] = static_cast<uint32_t>(y[i]);
  }
}

bool FflasSupportsPrimeI64(uint32_t p) {
  return p > 2 && p <= Givaro::Modular<int64_t>::maxCardinality();
}

void MatVecFFlasI64(const int64_t* mat, const uint32_t* vec, uint32_t* result,
                    uint32_t rows, uint32_t cols, uint32_t p) {
  using Field = Givaro::Modular<int64_t>;
  const Field F(p);
  thread_local std::vector<int64_t> x, y;
  x.assign(vec, vec + cols);
  y.resize(rows);
  FFLAS::fgemv(F, FFLAS::FflasNoTrans, rows, cols, F.one, mat, cols,
               x.data(), 1, F.zero, y.data(), 1);
  for (uint32_t i = 0; i < rows; ++i) {
    result[i] = static_cast<uint32_t>(y[i]);
  }
}
