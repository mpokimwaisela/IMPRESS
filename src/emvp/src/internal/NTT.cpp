#include "NTT.h"
#include <atomic>
#include <cstdint>
#include <cstdlib>  // for rand()
#include <cassert>
#include <string.h>
#include <mutex>

#include "fields.h"

// BIT REVERSAL PERMUTATION

static void _faster_bit_reversal_permutation(u32* perm, size_t n) {
    perm[0] = 0;
    for (size_t j = 1; j < n; j <<= 1) {
        size_t i = 1;
        for (; i < j; i++) {
            perm[i] <<= 1;
        }
        for (; i < (j << 1); i++) {
            perm[i] = perm[i - j] + 1;
        }
    }
}

u32* get_bit_reversal_permutation(size_t n) {
    static std::atomic<u32*> cache[32] = {};
    static std::mutex cache_mutex;

    if (n && ((n & (n - 1)) != 0)) return nullptr;
    uint32_t index = 0;
    if (0xFFFF0000U & n) index += 16;
    if (0xFF00FF00U & n) index += 8;
    if (0xF0F0F0F0U & n) index += 4;
    if (0xCCCCCCCCU & n) index += 2;
    if (0xAAAAAAAAU & n) index += 1;

    u32* p = cache[index].load(std::memory_order_acquire);
    if (p != nullptr) return p;

    std::lock_guard<std::mutex> lock(cache_mutex);
    p = cache[index].load(std::memory_order_relaxed);
    if (p == nullptr) {
        p = (u32*)malloc(n * sizeof(u32));
        _faster_bit_reversal_permutation(p, n);
        cache[index].store(p, std::memory_order_release);
    }
    return p;
}

void apply_bit_reversal_permutation(u32* a, size_t n) {
    u32* perm = get_bit_reversal_permutation(n);
    u32 a0[n];
    memcpy(a0, a, n * sizeof(u32));
    for (size_t i = 0; i < n; ++i) {
        a[i] = a0[perm[i]];
    }
}

inline u32 _mod_op(u32 n, u32 mod) {
    return n % mod;
}

inline u32 _mod_op(u64 n, u32 mod) {
    return (u32)(n % mod);
}

inline u32 mod_pow(u32 base, u32 exp, u32 mod) {
    u64 result = 1;
    u64 b = base;
    while (exp > 0) {
        if (exp & 1) result = _mod_op(result * b, mod);
        b = _mod_op(b * b, mod);
        exp >>= 1;
    }
    return (u32)result;
}

inline u32 mod_inv(u32 a, u32 mod) {
    return mod_pow(a, mod - 2, mod); // Fermat's little theorem, assuming mod is prime
}

// Modular exponentiation: (base^exp) % mod
inline uint32_t modExponent(uint32_t base, uint32_t exp, uint32_t mod) {
    uint64_t result = 1;
    uint64_t b = _mod_op(base, mod);
    while (exp > 0) {
        if (exp & 1)
            result = _mod_op(result * b, mod);
        b = _mod_op(b * b, mod);
        exp >>= 1;
    }
    return (uint32_t)result;
}

// Check if beta^k == 1 mod M for some 2 ≤ k < N
inline bool existSmallN(uint32_t beta, uint32_t M, uint32_t N) {
    uint64_t b = beta;
    for (uint32_t k = 2; k < N; ++k) {
        b = _mod_op(b * beta, M);  // b is now beta^k
        if (b == 1)
            return true;
    }
    return false;
}

// Return a primitive N-th root of unity modulo M
uint32_t NthRootOfUnity(uint32_t M, uint32_t N) {
    assert(M > 1);
    assert(_mod_op(M - 1, N) == 0);  // Ensure N divides M-1
    uint32_t phi = M - 1;

    while (true) {
        uint32_t alpha = 1 + _mod_op((u32)rand(), M - 1); // pick alpha ∈ [1, M-1]
        uint32_t beta = modExponent(alpha, phi / N, M);
        if (!existSmallN(beta, M, N)) {
            return beta;
        }
    }
}

void faster_ntt(u32* a, size_t n, u32 root, u32 mod) {
    apply_bit_reversal_permutation(a, n);

    size_t k = 0;
    for (size_t len = 2; len <= n; len <<= 1, k++);
    u32 wlens[k];
    if (k > 0) {
        wlens[--k] = root;
        while (--k != -1) {
            wlens[k] = _mod_op((u64)wlens[k + 1] * (u64)wlens[k + 1], mod);
        }
        ++k;
    }

    for (size_t len = 2; len <= n; len <<= 1, k++) {
        size_t half_len = len >> 1;
        u32 wlen = wlens[k];
        u32 ws[half_len];
        ws[0] = 1;
        for (size_t j = 1; j < half_len; ++j) {
            ws[j] = _mod_op((u64)ws[j - 1] * wlen, mod);
        }

        for (size_t i = 0; i < n; i += len) {
            for (size_t j = 0; j < half_len; ++j) {
                u32 w = ws[j];
                u32 u = a[i + j];
                u32 v = _mod_op((u64)a[i + j + half_len] * w, mod);
                u32 sum = u + v;
                a[i + j] = sum < mod ? sum : sum - mod;
                u32 sub = mod + u - v;
                a[i + j + half_len] = sub < mod ? sub : sub - mod;
            }
        }
    }
}

void faster_intt(u32* a, size_t n, u32 root, u32 mod) {
    u32 inv_root = mod_inv(root, mod);

    faster_ntt(a, n, inv_root, mod);

    u32 inv_n = mod_inv(n, mod);
    FieldMulVector(a, 0, a, 0, inv_n, n, mod);
}

void ntt(u32* a, size_t n, u32 root, u32 mod) {
    faster_ntt(a, n, root, mod);
}

void intt(u32* a, size_t n, u32 root, u32 mod) {
    faster_intt(a, n, root, mod);
}

// Convolution using NTT
void ntt_convolution(const u32* a, const u32* b, u32* result, size_t n, u32 root, u32 mod) {
    u32 fa[n];
    u32 fb[n];

    memcpy(fa, a, n * sizeof(u32));
    memcpy(fb, b, n * sizeof(u32));

    ntt(fa, n, root, mod);
    ntt(fb, n, root, mod);

    FieldMulVectors(result, 0, fa, 0, fb, 0, n, mod);

    intt(result, n, root, mod);
}

void ntt_convolution_precomputed(const u32* ntt_a, const u32* b, u32* result, size_t n, u32 root, u32 mod) {
    u32 fb[n];
    memcpy(fb, b, n * sizeof(u32));

    ntt(fb, n, root, mod);

    FieldMulVectors(result, 0, ntt_a, 0, fb, 0, n, mod);

    intt(result, n, root, mod);
}
