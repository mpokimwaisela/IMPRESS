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

int FflasMatVecAvailable(uint32_t p);
void ConvertBlockMatrixToF64(const uint32_t* mat, double* out, uint32_t n,
                             uint32_t m, uint32_t s);
void BlockMatVecProductF64(const double* mat, const uint32_t* vec,
                           uint32_t* result, uint32_t n, uint32_t m,
                           uint32_t s, uint32_t p);
int FflasMatVecAvailableI64(uint32_t p);
void ConvertBlockMatrixToI64(const uint32_t* mat, int64_t* out, uint32_t n,
                             uint32_t m, uint32_t s);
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
}
#endif

#endif
