#include "NTT.h"
#include <atomic>
#include <cstdint>
#include <cstdlib>  // for rand()
#include <cassert>
#include <string.h>
#include <map>
#include <memory>
#include <mutex>
#include <tuple>
#include <vector>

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

namespace {

// Twiddle factors of one (n, root, mod): the stage of half length h keeps
// w^0 .. w^(h-1) of its root at [h-1, 2h-1), with Shoup's quotients
// floor(w * 2^32 / mod), so x * w mod p needs two multiplications and no
// division. Same values (and NTT outputs) as the reference loop below.
struct TwiddleTable {
    std::vector<u32> w, wq;
};

std::shared_ptr<const TwiddleTable> BuildTwiddles(size_t n, u32 root, u32 mod) {
    auto t = std::make_shared<TwiddleTable>();
    t->w.resize(n > 1 ? n - 1 : 0);
    t->wq.resize(t->w.size());
    size_t stages = 0;
    for (size_t len = 2; len <= n; len <<= 1) ++stages;
    std::vector<u32> wlens(stages);
    if (stages) {   // the stage of length len uses root^(n / len)
        wlens[stages - 1] = root;
        for (size_t k = stages - 1; k-- > 0;) {
            wlens[k] = _mod_op((u64)wlens[k + 1] * (u64)wlens[k + 1], mod);
        }
    }
    size_t k = 0;
    for (size_t len = 2; len <= n; len <<= 1, ++k) {
        const size_t h = len >> 1;
        u32* w = t->w.data() + (h - 1);
        u32* wq = t->wq.data() + (h - 1);
        w[0] = 1;
        for (size_t j = 1; j < h; ++j) w[j] = _mod_op((u64)w[j - 1] * wlens[k], mod);
        for (size_t j = 0; j < h; ++j) wq[j] = (u32)(((u64)w[j] << 32) / mod);
    }
    return t;
}

// Tables live for the process; each thread keeps its own lookup so hits take
// no lock (an NTT runs thousands of times per query from many threads).
const TwiddleTable* GetTwiddles(size_t n, u32 root, u32 mod) {
    using Key = std::tuple<size_t, u32, u32>;
    thread_local std::map<Key, const TwiddleTable*> local;
    const Key key{n, root, mod};
    auto it = local.find(key);
    if (it != local.end()) return it->second;
    static std::mutex mu;
    static std::map<Key, std::shared_ptr<const TwiddleTable>> global;
    std::lock_guard<std::mutex> lock(mu);
    auto& slot = global[key];
    if (!slot) slot = BuildTwiddles(n, root, mod);
    local[key] = slot.get();
    return slot.get();
}

// x * w mod p for x < 2^32, w < p < 2^31: the Shoup estimate is off by at most
// one p, so one conditional subtraction gives the exact residue.
inline u32 MulShoup(u32 x, u32 w, u32 wq, u32 mod) {
    const u32 q = (u32)(((u64)x * wq) >> 32);
    const u32 r = x * w - q * mod;
    return r >= mod ? r - mod : r;
}

}  // namespace

void faster_ntt(u32* a, size_t n, u32 root, u32 mod) {
    if (mod < (1u << 31)) {
        apply_bit_reversal_permutation(a, n);
        const TwiddleTable* tab = GetTwiddles(n, root, mod);
        for (size_t h = 1; 2 * h <= n; h <<= 1) {
            const u32* W = tab->w.data() + (h - 1);
            const u32* WQ = tab->wq.data() + (h - 1);
            for (size_t i = 0; i < n; i += 2 * h) {
                u32* lo = a + i;
                u32* hi = a + i + h;
                for (size_t j = 0; j < h; ++j) {
                    const u32 v = MulShoup(hi[j], W[j], WQ[j], mod);
                    const u32 u = lo[j];
                    const u32 sum = u + v;
                    lo[j] = sum < mod ? sum : sum - mod;
                    const u32 sub = mod + u - v;
                    hi[j] = sub < mod ? sub : sub - mod;
                }
            }
        }
        return;
    }
    // Reference loop (p >= 2^31): 64-bit remainders, twiddles per call.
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
