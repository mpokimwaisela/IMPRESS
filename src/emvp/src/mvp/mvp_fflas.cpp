// Optional fflas-ffpack MatVec backend (configure with -DENABLE_FFLAS=ON).
//
// CPU baseline. The server converts the payload once to double, the element
// type of Givaro::Modular<double>, and fgemv then calls cblas_dgemv on it
// directly with delayed reduction. Valid for
// p <= Modular<double>::maxCardinality(). The caller parallelises over
// blocks, so BLAS runs single-threaded.

// Match the OpenMP setting the Debian package's autoconf would have set;
// avoids a noisy #warning when we compile with -fopenmp.
#if defined(_OPENMP) && !defined(__FFLASFFPACK_USE_OPENMP)
#define __FFLASFFPACK_USE_OPENMP
#endif
#include <givaro/modular.h>
#include <fflas-ffpack/fflas/fflas.h>

#include <cstdint>
#include <mutex>
#include <vector>

// OpenBLAS (pthreads) would otherwise start its own threads inside each of
// the caller's OpenMP threads. Weak: absent with other BLAS libraries.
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

// result = mat * vec mod p; mat is rows x cols of field elements as double.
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

// Primes above Modular<double>'s range (p > 2^26.5): FFLAS's own field for
// them, Givaro::Modular<int64_t>. Its fgemv stays over int64 (FFLAS's integer
// gemm with delayed reductions); mat is stored as int64, 8 bytes per element.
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

// Batched baseline: result = mat * x mod p for nrhs right-hand sides at once
// (one fgemm: the matrix is read once for all of them). mat is rows x cols,
// x cols x nrhs and result rows x nrhs, row-major. mat and x hold the
// balanced representation (-(p-1)/2 .. (p-1)/2): fgemm over Modular<double>
// converts both to Givaro::ModularBalanced<double> on every call (a fresh
// copy of the whole matrix, reduced mod p), so the matrix is stored balanced
// once and fgemm runs over ModularBalanced<double> directly.
void MatMatFFlasF64(const double* mat, const double* x, uint32_t* result,
                    uint32_t rows, uint32_t cols, uint32_t nrhs, uint32_t p) {
  using Field = Givaro::ModularBalanced<double>;
  const Field F(p);
  thread_local std::vector<double> y;
  y.resize(static_cast<size_t>(rows) * nrhs);
  FFLAS::fgemm(F, FFLAS::FflasNoTrans, FFLAS::FflasNoTrans, rows, nrhs, cols,
               F.one, mat, cols, x, nrhs, F.zero, y.data(), nrhs);
  for (size_t i = 0; i < y.size(); ++i) {
    const double v = y[i] < 0 ? y[i] + p : y[i];   // back to 0 .. p-1
    result[i] = static_cast<uint32_t>(v);
  }
}

bool FflasSupportsPrimeBalanced(uint32_t p) {
  return p > 2 && p <= Givaro::ModularBalanced<double>::maxCardinality();
}
