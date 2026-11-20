#ifndef _UTIL_RND_API_H
#define _UTIL_RND_API_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// Fresh randomness (query coefficients and other one-time values): AES-CTR,
// seeded once per thread from the operating system's entropy.
void randomize_vector(uint32_t* data, uint32_t length);
void randomize_vector_with_modulus(uint32_t* data, uint32_t length, uint32_t modulus);

// `length` bytes from the operating system's entropy (getrandom, else /dev/urandom).
void os_random_bytes(uint8_t* out, uint32_t length);

// Secret, reproducible streams: AES-CTR under the subkey AES_key(tweak), where
// key is the client's 128-bit master key and tweak names the stream.
void randomize_vector_with_modulus_and_key(uint32_t* data, uint32_t length,
                                           uint32_t modulus, const uint8_t key[16],
                                           uint64_t tweak);
void randomize_permutation_with_key(uint32_t* perm, uint32_t n,
                                    const uint8_t key[16], uint64_t tweak);

// Public, reproducible test data from a 64-bit seed (never for key material).
void randomize_vector_with_seed(uint32_t* data, uint32_t length, int64_t seed);
void randomize_vector_with_modulus_and_seed(uint32_t* data, uint32_t length, uint32_t modulus, int64_t seed);
void randomize_permutation_with_seed(uint32_t* perm, uint32_t n, int64_t seed);

#ifdef __cplusplus
}
#endif

#endif /* _UTIL_RND_API_H */
