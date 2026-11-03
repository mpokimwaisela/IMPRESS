#include <cstdint>
#include <vector>
#include <algorithm>
#include <cstring>
#include "mvp.h"
#include <cassert>
#include <limits>
#include <array>
#if defined(__AVX2__)
#include <immintrin.h>
#endif

#ifdef HAVE_FFLAS
// Match the OpenMP setting the Debian package's autoconf would have set;
// avoids a noisy #warning when we compile with -fopenmp.
#if defined(_OPENMP) && !defined(__FFLASFFPACK_USE_OPENMP)
#define __FFLASFFPACK_USE_OPENMP
#endif
#include <givaro/modular.h>
#include <fflas-ffpack/fflas/fflas.h>
#endif

namespace {

#ifdef HAVE_FFLAS
// fflas-ffpack with Modular<uint32_t,uint64_t>: pointers go in as-is, fflas
// internally converts to double, calls cblas_dgemv, writes back as uint32.
// Only usable when p stays inside fflas's auto-conversion bound — see
// fflas_fgemv.inl:101: 16*p < ModularBalanced<double>::maxCardinality()
// (= 189812531). Caller must check via MatVecFFlasSupports().
// Apparently using fflas is very slow 23.4x slower that PIM implementation, 
// while using our own implementation is just 3.84 slower than PIM
inline bool MatVecFFlasSupports(uint32_t p) {
    return p > 2 && uint64_t(p) * 16 < 189812531ULL;
}

void MatVecFFlas(const uint32_t* mat, const uint32_t* vec, uint32_t* result,
                 uint32_t n, uint32_t m, uint32_t p) {
    using Field = Givaro::Modular<uint32_t, uint64_t>;
    Field F(p);
    FFLAS::fgemv(F, FFLAS::FflasNoTrans, n, m,
                 F.one,
                 const_cast<uint32_t*>(mat), m,
                 const_cast<uint32_t*>(vec), 1,
                 F.zero,
                 result, 1);
}
#endif

}  // namespace

void MaterializeBlockRowMajorNoMask(const uint32_t* input,
                                    const uint32_t* coded,
                                    uint32_t m,
                                    uint32_t l,
                                    uint32_t k,
                                    uint32_t s,
                                    uint32_t* out) {
    const uint32_t n = l + k;
    const uint32_t b = n / s;

#if defined(_OPENMP)
#pragma omp parallel for schedule(static)
#endif
    for (uint32_t row = 0; row < m; ++row) {
        const uint32_t* input_row = input + static_cast<size_t>(row) * l;
        const uint32_t* coded_row = coded + static_cast<size_t>(row) * k;

        for (uint32_t blk = 0; blk < s; ++blk) {
            const uint32_t block_start = blk * b;
            const uint32_t block_end = block_start + b;
            uint32_t* dst = out + (static_cast<size_t>(blk) * m + row) * b;

            const uint32_t identity_len =
                (block_start < l) ? std::min<uint32_t>(b, l - block_start) : 0;
            if (identity_len > 0) {
                std::memcpy(dst, input_row + block_start,
                            static_cast<size_t>(identity_len) *
                                sizeof(uint32_t));
            }

            if (block_end > l) {
                const uint32_t coded_start = std::max(block_start, l);
                const uint32_t coded_len = block_end - coded_start;
                const uint32_t coded_row_offset = coded_start - l;
                const uint32_t dst_offset = coded_start - block_start;
                if (coded_len > 0) {
                    std::memcpy(dst + dst_offset,
                                coded_row + coded_row_offset,
                                static_cast<size_t>(coded_len) *
                                    sizeof(uint32_t));
                }
            }
        }
    }
}

extern "C" {

void BlockMatVecProduct(
    const uint32_t* __restrict__ mat,    // block-row-major: s blocks, each n × b
    const uint32_t* __restrict__ vec,    // length m  (m = s * b)
    uint32_t*       __restrict__ result, // output: s × n, row-major blocks
    uint32_t n, uint32_t m,
    uint32_t s, uint32_t p
) {
    if (p == 0) {
        std::memset(result, 0, sizeof(uint32_t) * size_t(s) * n);
        return;
    }

    assert(m % s == 0);
    const uint32_t b = m / s;

#if defined(_OPENMP)
#pragma omp parallel for schedule(static)
#endif
    for (uint32_t blk = 0; blk < s; ++blk) {
        MatVecProduct(mat    + size_t(blk) * n * b,
                      vec    + size_t(blk) * b,
                      result + size_t(blk) * n,
                      n, b, p);
    }
}

static inline uint64_t safe_block_terms(uint32_t p)
{
    if (p <= 1) return 1;

    const unsigned __int128 max_prod =
        static_cast<unsigned __int128>(p - 1) *
        static_cast<unsigned __int128>(p - 1);

    unsigned __int128 safe =
        static_cast<unsigned __int128>(std::numeric_limits<uint64_t>::max()) /
        max_prod;

    if (safe == 0) return 1;

    // Conservative cap for a general baseline.
    // 4096 keeps p=65537 reasonably fast, but avoids a special full-row path.
    if (safe > 4096) return 4096;

    return static_cast<uint64_t>(safe);
}

#if defined(__AVX2__)
static inline uint64_t avx2_block_sum_u64(
    const uint32_t* a,
    const uint32_t* x,
    uint32_t begin,
    uint32_t end)
{
    __m256i acc_even = _mm256_setzero_si256();
    __m256i acc_odd  = _mm256_setzero_si256();

    uint32_t j = begin;

    for (; j + 8 <= end; j += 8) {
        const __m256i av =
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + j));
        const __m256i xv =
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x + j));

        // Multiplies uint32 lanes 0,2,4,6 into uint64 results.
        acc_even = _mm256_add_epi64(acc_even, _mm256_mul_epu32(av, xv));

        // Move uint32 lanes 1,3,5,7 into even positions, then multiply.
        const __m256i av_odd = _mm256_srli_epi64(av, 32);
        const __m256i xv_odd = _mm256_srli_epi64(xv, 32);

        acc_odd = _mm256_add_epi64(acc_odd, _mm256_mul_epu32(av_odd, xv_odd));
    }

    alignas(32) uint64_t even[4];
    alignas(32) uint64_t odd[4];

    _mm256_store_si256(reinterpret_cast<__m256i*>(even), acc_even);
    _mm256_store_si256(reinterpret_cast<__m256i*>(odd), acc_odd);

    uint64_t acc =
        even[0] + even[1] + even[2] + even[3] +
        odd[0]  + odd[1]  + odd[2]  + odd[3];

    for (; j < end; ++j) {
        acc += static_cast<uint64_t>(a[j]) *
               static_cast<uint64_t>(x[j]);
    }

    return acc;
}
#endif

static inline uint64_t scalar_block_sum_u64(
    const uint32_t* a,
    const uint32_t* x,
    uint32_t begin,
    uint32_t end)
{
    uint64_t acc = 0;

    for (uint32_t j = begin; j < end; ++j) {
        acc += static_cast<uint64_t>(a[j]) *
               static_cast<uint64_t>(x[j]);
    }

    return acc;
}

static inline uint32_t dot_u32_blocked_baseline(
    const uint32_t* a,
    const uint32_t* x,
    uint32_t cols,
    uint32_t p)
{
    if (p <= 1) return 0;

    const uint64_t block_terms = safe_block_terms(p);

    uint64_t acc_mod = 0;
    uint32_t j = 0;

    while (j < cols) {
        const uint32_t end =
            static_cast<uint32_t>(
                std::min<uint64_t>(
                    static_cast<uint64_t>(cols),
                    static_cast<uint64_t>(j) + block_terms));

#if defined(__AVX2__)
        const uint64_t block_acc = avx2_block_sum_u64(a, x, j, end);
#else
        const uint64_t block_acc = scalar_block_sum_u64(a, x, j, end);
#endif

        acc_mod += block_acc % p;
        acc_mod %= p;

        j = end;
    }

    return static_cast<uint32_t>(acc_mod);
}

void MatVecProduct(
    const uint32_t* mat,
    const uint32_t* vec,
    uint32_t* result,
    uint32_t rows,
    uint32_t cols,
    uint32_t p)
{
    if (p <= 1) {
        std::memset(result, 0, sizeof(uint32_t) * static_cast<size_t>(rows));
        return;
    }

// Apparently using fflas is very slow 10x slower than our custom implementation.
#ifdef HAVE_FFLAS
    if (MatVecFFlasSupports(p)) {
        MatVecFFlas(mat, vec, result, rows, cols, p);
        return;
    }
#endif

// #if defined(_OPENMP) threading on the outer loop.
// #pragma omp parallel for schedule(static)
// #endif
    for (uint32_t row = 0; row < rows; ++row) {
        const uint32_t* row_ptr =
            mat + static_cast<size_t>(row) * static_cast<size_t>(cols);

        result[row] = dot_u32_blocked_baseline(row_ptr, vec, cols, p);
    }
}

void BlockVecMatProduct(const uint32_t* mat, const uint32_t* vec, uint32_t* result, uint32_t n, uint32_t m, uint32_t s, uint32_t p)
{
    int b = n / s;
    std::memset(result, 0, sizeof(uint32_t) * size_t(s) * m);

    const unsigned __int128 max_elem =
        static_cast<unsigned __int128>(p - 1) * static_cast<unsigned __int128>(p - 1);
    const unsigned __int128 max_block_sum =
        static_cast<unsigned __int128>(b) * max_elem;
    const bool can_use_u64_acc =
        max_block_sum <= static_cast<unsigned __int128>(std::numeric_limits<uint64_t>::max());

    if (can_use_u64_acc) {
        std::vector<uint64_t> acc(m);
        for (uint32_t blk = 0; blk < s; ++blk) {
            uint32_t row_start = blk * b;
            uint32_t* res_ptr  = result + blk * size_t(m);
            std::fill(acc.begin(), acc.end(), 0);
            for (uint32_t i = 0; i < b; ++i) {
                uint32_t row = row_start + i;
                uint32_t v   = vec[row];
                const uint32_t* row_ptr = mat + size_t(row) * m;
                for (uint32_t col = 0; col < m; ++col) {
                    acc[col] += uint64_t(row_ptr[col]) * v;
                }
            }
            for (uint32_t col = 0; col < m; ++col) {
                res_ptr[col] = uint32_t(acc[col] % p);
            }
        }
    } else {
        std::vector<unsigned __int128> acc(m);
        for (uint32_t blk = 0; blk < s; ++blk) {
            uint32_t row_start = blk * b;
            uint32_t* res_ptr  = result + blk * size_t(m);
            std::fill(acc.begin(), acc.end(), static_cast<unsigned __int128>(0));
            for (uint32_t i = 0; i < b; ++i) {
                uint32_t row = row_start + i;
                uint32_t v   = vec[row];
                const uint32_t* row_ptr = mat + size_t(row) * m;
                for (uint32_t col = 0; col < m; ++col) {
                    acc[col] += static_cast<unsigned __int128>(row_ptr[col]) * v;
                }
            }
            for (uint32_t col = 0; col < m; ++col) {
                res_ptr[col] = static_cast<uint32_t>(acc[col] % p);
            }
        }
    }
}

}  // extern "C"
