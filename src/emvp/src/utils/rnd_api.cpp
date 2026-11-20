#include "rnd_api.h"
#include "aes_rnd.h"
#include "mod_simd.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#if defined(__linux__)
#include <errno.h>
#include <sys/random.h>
#endif

// Two generators per thread, never shared: `fresh` is seeded once from the OS
// and only ever advanced, so key-derived reseeding cannot make query
// randomness repeat; `keyed` is reseeded for every secret or test stream.
static thread_local AES_Random fresh;
static thread_local bool fresh_seeded = false;
static thread_local AES_Random keyed;

void os_random_bytes(uint8_t* out, uint32_t length) {
    uint32_t done = 0;
#if defined(__linux__)
    while (done < length) {
        const ssize_t r = getrandom(out + done, length - done, 0);
        if (r < 0) {
            if (errno == EINTR) continue;
            break;
        }
        done += (uint32_t)r;
    }
#endif
    if (done < length) {
        FILE* f = fopen("/dev/urandom", "rb");
        if (!f || fread(out + done, 1, length - done, f) != length - done) {
            fprintf(stderr, "os_random_bytes: no OS entropy available\n");
            abort();
        }
        fclose(f);
    }
}

static AES_Random& fresh_generator() {
    if (!fresh_seeded) {
        uint8_t seed[16];
        os_random_bytes(seed, sizeof(seed));
        fresh.reseed(seed);
        fresh_seeded = true;
    }
    return fresh;
}

static void fill(AES_Random& gen, uint32_t* data, uint32_t length) {
    if (!data) return;

    uint32_t bytelength = length * sizeof(uint32_t);
    uint8_t* bytedata = (uint8_t*)data;
    uint32_t i = 0;

    for (; i + 16 <= bytelength; i += 16, bytedata += 16) {
        gen.random_bytes(bytedata);
    }

    if (i < bytelength) {
        uint8_t bytes[16];
        gen.random_bytes(bytes);
        memcpy(bytedata, bytes, bytelength - i);
    }
}

// keyed <- AES-CTR under the subkey AES_key(tweak || "EMVPTDM\0").
static void reseed_keyed(const uint8_t key[16], uint64_t tweak) {
    AES_Random prf;
    prf.reseed(key);
    uint8_t in[16] = {0};
    memcpy(in, &tweak, sizeof(tweak));
    memcpy(in + 8, "EMVPTDM", 8);
    uint8_t subkey[16];
    prf.encrypt_block(in, subkey);
    keyed.reseed(subkey);
}

void randomize_vector(uint32_t* data, uint32_t length) {
    fill(fresh_generator(), data, length);
}

void randomize_vector_with_modulus(uint32_t* data, uint32_t length, uint32_t modulus) {
    randomize_vector(data, length);
    vector_mod_op(data, data, modulus, length);
}

void randomize_vector_with_modulus_and_key(uint32_t* data, uint32_t length,
                                           uint32_t modulus, const uint8_t key[16],
                                           uint64_t tweak) {
    reseed_keyed(key, tweak);
    fill(keyed, data, length);
    vector_mod_op(data, data, modulus, length);
}

static void shuffle_with(uint32_t* perm, uint32_t n, const uint32_t* rands) {
    for (uint32_t i = n - 1; i > 0; i--) {
        uint32_t j = rands[n - 1 - i] % (i + 1);
        uint32_t tmp = perm[i];
        perm[i] = perm[j];
        perm[j] = tmp;
    }
}

void randomize_permutation_with_key(uint32_t* perm, uint32_t n,
                                    const uint8_t key[16], uint64_t tweak) {
    uint32_t i;
    for (i = 0; i < n; i++) perm[i] = i;
    if (n <= 1) return;

    uint32_t* rands = (uint32_t*)malloc((n - 1) * sizeof(uint32_t));
    reseed_keyed(key, tweak);
    fill(keyed, rands, n - 1);
    shuffle_with(perm, n, rands);
    free(rands);
}

void randomize_vector_with_seed(uint32_t* data, uint32_t length, int64_t seed) {
    uint8_t seed8_16[16];
    int64_t* seed2_64 = (int64_t*)seed8_16;
    seed2_64[0] = seed2_64[1] = seed;
    keyed.reseed(seed8_16);
    fill(keyed, data, length);
}

void randomize_vector_with_modulus_and_seed(uint32_t* data, uint32_t length, uint32_t modulus, int64_t seed) {
    randomize_vector_with_seed(data, length, seed);
    vector_mod_op(data, data, modulus, length);
}

void randomize_permutation_with_seed(uint32_t* perm, uint32_t n, int64_t seed) {
    uint32_t i;
    for (i = 0; i < n; i++) perm[i] = i;
    if (n <= 1) return;

    uint32_t* rands = (uint32_t*)malloc((n - 1) * sizeof(uint32_t));
    randomize_vector_with_seed(rands, n - 1, seed);
    shuffle_with(perm, n, rands);
    free(rands);
}
