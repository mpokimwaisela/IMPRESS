// Optional fflas-ffpack MatVec backend (configure with -DENABLE_FFLAS=ON).
//
// Kept as a baseline: on our machines it is ~10x slower than the in-tree AVX2
// kernel in mvp.cpp and ~23x slower than PIM. fflas converts to double and
// calls cblas_dgemv, so it is only valid while
//   16 * p < ModularBalanced<double>::maxCardinality() (= 189812531)
// (fflas_fgemv.inl:101); MatVecFFlas returns false outside that range and the
// caller falls back to the in-tree kernel.

// Match the OpenMP setting the Debian package's autoconf would have set;
// avoids a noisy #warning when we compile with -fopenmp.
#if defined(_OPENMP) && !defined(__FFLASFFPACK_USE_OPENMP)
#define __FFLASFFPACK_USE_OPENMP
#endif
#include <givaro/modular.h>
#include <fflas-ffpack/fflas/fflas.h>

#include <cstdint>

bool MatVecFFlas(const uint32_t* mat, const uint32_t* vec, uint32_t* result,
                 uint32_t rows, uint32_t cols, uint32_t p) {
  if (p <= 2 || uint64_t(p) * 16 >= 189812531ULL) {
    return false;
  }
  using Field = Givaro::Modular<uint32_t, uint64_t>;
  Field F(p);
  FFLAS::fgemv(F, FFLAS::FflasNoTrans, rows, cols,
               F.one,
               const_cast<uint32_t*>(mat), cols,
               const_cast<uint32_t*>(vec), 1,
               F.zero,
               result, 1);
  return true;
}
