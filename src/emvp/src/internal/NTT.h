#ifndef WRAPPER_H
#define WRAPPER_H

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef uint32_t u32;
typedef uint64_t u64;

void ntt(u32* a, size_t n, u32 root, u32 mod);

void ntt_convolution(const u32* a, const u32* b, u32* result, size_t n, u32 root, u32 mod);

void ntt_convolution_precomputed(const u32* ntt_a, const u32* b, u32* result, size_t n, u32 root, u32 mod);

uint32_t NthRootOfUnity(u32 M, u32 N);

#ifdef __cplusplus
}
#endif

#endif
