#ifndef MVP_H
#define MVP_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

void BlockMatVecProduct(const uint32_t* mat, const uint32_t* vec, uint32_t* result, uint32_t n, uint32_t m, uint32_t s, uint32_t p);

void BlockMatVecProductOmp(const uint32_t* mat, const uint32_t* vec, uint32_t* result, uint32_t n, uint32_t m, uint32_t s, uint32_t p);

void MatVecProduct(const uint32_t* mat, const uint32_t* vec, uint32_t* result, uint32_t n, uint32_t m, uint32_t p);

void BlockVecMatProduct(const uint32_t* mat, const uint32_t* vec, uint32_t* result, uint32_t n, uint32_t m, uint32_t s, uint32_t p);

// Tiled matrix-matrix product: C[i][j] = sum_c A[i][c] * B[j][c] (mod p)
// A: m x l (contiguous, row stride = l)
// B: k x l (contiguous, row stride = l)
// C: m x k (row stride = c_stride, for writing into a submatrix)
void MatMatProduct(const uint32_t* A, const uint32_t* B, uint32_t* C,
                   uint32_t m, uint32_t k, uint32_t l,
                   uint32_t c_stride, uint32_t p);

// Tiled matrix-matrix product for dual layout:
// dual: l x k (row-major), C[i][j] = -sum_c A[i][c] * dual[c][j] (mod p)
void MatMatProductFromDual(const uint32_t* A, const uint32_t* dual, uint32_t* C,
                           uint32_t m, uint32_t k, uint32_t l,
                           uint32_t c_stride, uint32_t p);

#ifdef __cplusplus
}
#endif

#endif
