#ifndef MVP_H
#define MVP_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

void BlockMatVecProductOmp(const uint32_t* mat, const uint32_t* vec,
                           uint32_t* result, uint32_t n, uint32_t m,
                           uint32_t s, uint32_t p);

void MatVecProduct(const uint32_t* mat, const uint32_t* vec, uint32_t* result,
                   uint32_t n, uint32_t m, uint32_t p);

void BlockVecMatProduct(const uint32_t* mat, const uint32_t* vec,
                        uint32_t* result, uint32_t n, uint32_t m, uint32_t s,
                        uint32_t p);

// Tiled matrix-matrix product: C[i][j] = sum_c A[i][c] * B[j][c] (mod p)
// A: m x l (contiguous, row stride = l)
// B: k x l (contiguous, row stride = l)
// C: m x k (row stride = c_stride, for writing into a submatrix)
void MatMatProduct(const uint32_t* A, const uint32_t* B, uint32_t* C,
                   uint32_t m, uint32_t k, uint32_t l, uint32_t c_stride,
                   uint32_t p);

void MaterializeBlockRowMajorWithMask(const uint32_t* input,
                                      const uint32_t* coded,
                                      const uint32_t* mask, uint32_t m,
                                      uint32_t l, uint32_t k, uint32_t s,
                                      uint32_t p, uint32_t* out);

void MaterializeBlockRowMajorNoMask(const uint32_t* input,
                                    const uint32_t* coded, uint32_t m,
                                    uint32_t l, uint32_t k, uint32_t s,
                                    uint32_t* out);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // MVP_H
