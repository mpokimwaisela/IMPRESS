#ifndef MVP_H
#define MVP_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

void BlockMatVecProduct(const uint32_t* mat, const uint32_t* vec,
                           uint32_t* result, uint32_t n, uint32_t m,
                           uint32_t s, uint32_t p);

void MatVecProduct(const uint32_t* mat, const uint32_t* vec, uint32_t* result,
                   uint32_t n, uint32_t m, uint32_t p);

// fflas-ffpack baseline (ENABLE_FFLAS builds). The payload is converted once
// to double (the element type of Givaro::Modular<double>), and each Answer
// calls fflas fgemv on that copy: same layout and result as
// BlockMatVecProduct, no per-query conversion.
// 1 if this build has fflas and supports p, else 0.
int FflasMatVecAvailable(uint32_t p);
// out (n * m doubles, block-row-major like mat) = mat; parallel first touch.
void ConvertBlockMatrixToF64(const uint32_t* mat, double* out, uint32_t n,
                             uint32_t m, uint32_t s);
// Aborts unless FflasMatVecAvailable(p).
void BlockMatVecProductF64(const double* mat, const uint32_t* vec,
                           uint32_t* result, uint32_t n, uint32_t m,
                           uint32_t s, uint32_t p);
// Batched: nrhs queries at once (one fflas fgemm per block over
// ModularBalanced<double>; the matrix is read once for all of them). mat is
// the payload converted once by ConvertBlockMatrixToF64Balanced. vecs: nrhs x m
// (query q at vecs + q * m); results: nrhs x (s * n), query q's response at
// results + q * s * n in the layout of BlockMatVecProduct (0 .. p-1).
void ConvertBlockMatrixToF64Balanced(const uint32_t* mat, double* out, uint32_t n,
                                     uint32_t m, uint32_t s, uint32_t p);
void BlockMatMatProductF64(const double* mat, const uint32_t* vecs,
                           uint32_t* results, uint32_t n, uint32_t m,
                           uint32_t s, uint32_t p, uint32_t nrhs);
// The same for primes above Modular<double>'s range (p > 2^26.5), over
// FFLAS's 64-bit integer field Modular<int64_t>; the payload is stored as
// int64 once. Used by the prime micro-benchmark (cpu_fflas).
int FflasMatVecAvailableI64(uint32_t p);
void ConvertBlockMatrixToI64(const uint32_t* mat, int64_t* out, uint32_t n,
                             uint32_t m, uint32_t s);
// Aborts unless FflasMatVecAvailableI64(p).
void BlockMatVecProductI64(const int64_t* mat, const uint32_t* vec,
                           uint32_t* result, uint32_t n, uint32_t m,
                           uint32_t s, uint32_t p);

void BlockVecMatProduct(const uint32_t* mat, const uint32_t* vec,
                        uint32_t* result, uint32_t n, uint32_t m, uint32_t s,
                        uint32_t p);

void MaterializeBlockRowMajorNoMask(const uint32_t* input,
                                    const uint32_t* coded, uint32_t m,
                                    uint32_t l, uint32_t k, uint32_t s,
                                    uint32_t* out);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // MVP_H
