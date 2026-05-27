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

inline uint32_t AddModP(uint32_t a, uint32_t b, uint32_t p) {
    const uint64_t sum = static_cast<uint64_t>(a) + b;
    return static_cast<uint32_t>((sum >= p) ? (sum - p) : sum);
}

void AddContiguousModP(const uint32_t* a,
                       const uint32_t* b,
                       uint32_t* dst,
                       uint32_t length,
                       uint32_t p) {
#if defined(__AVX2__)
    uint32_t i = 0;
    if (p <= 0x80000000u) {
        const __m256i vp = _mm256_set1_epi32(static_cast<int>(p));
        const __m256i sign = _mm256_set1_epi32(static_cast<int>(0x80000000u));
        const __m256i threshold =
            _mm256_xor_si256(_mm256_set1_epi32(static_cast<int>(p - 1)), sign);

        for (; i + 8 <= length; i += 8) {
            const __m256i av =
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + i));
            const __m256i bv =
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + i));
            const __m256i sum = _mm256_add_epi32(av, bv);
            const __m256i sum_unsigned = _mm256_xor_si256(sum, sign);
            const __m256i ge = _mm256_cmpgt_epi32(sum_unsigned, threshold);
            const __m256i sub = _mm256_and_si256(ge, vp);
            const __m256i res = _mm256_sub_epi32(sum, sub);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i), res);
        }
    }

    for (; i < length; ++i) {
        dst[i] = AddModP(a[i], b[i], p);
    }
#else
    for (uint32_t i = 0; i < length; ++i) {
        dst[i] = AddModP(a[i], b[i], p);
    }
#endif
}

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

void MaterializeBlockRowMajorWithMask(const uint32_t* input,
                                      const uint32_t* coded,
                                      const uint32_t* mask,
                                      uint32_t m,
                                      uint32_t l,
                                      uint32_t k,
                                      uint32_t s,
                                      uint32_t p,
                                      uint32_t* out) {
    const uint32_t n = l + k;
    const uint32_t b = n / s;

#if defined(_OPENMP)
#pragma omp parallel for schedule(static)
#endif
    for (uint32_t row = 0; row < m; ++row) {
        const uint32_t* input_row = input + static_cast<size_t>(row) * l;
        const uint32_t* coded_row = coded + static_cast<size_t>(row) * k;
        const uint32_t* mask_row = mask + static_cast<size_t>(row) * n;

        for (uint32_t blk = 0; blk < s; ++blk) {
            const uint32_t block_start = blk * b;
            const uint32_t block_end = block_start + b;
            uint32_t* dst = out + (static_cast<size_t>(blk) * m + row) * b;

            const uint32_t identity_len =
                (block_start < l) ? std::min<uint32_t>(b, l - block_start) : 0;
            if (identity_len > 0) {
                AddContiguousModP(input_row + block_start, mask_row + block_start, dst,
                                  identity_len, p);
            }

            if (block_end > l) {
                const uint32_t coded_start = std::max(block_start, l);
                const uint32_t coded_len = block_end - coded_start;
                const uint32_t coded_row_offset = coded_start - l;
                const uint32_t dst_offset = coded_start - block_start;
                if (coded_len > 0) {
                    AddContiguousModP(coded_row + coded_row_offset, mask_row + coded_start,
                                      dst + dst_offset, coded_len, p);
                }
            }
        }
    }
}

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

// static inline bool row_sum_fits_u64(uint32_t cols, uint32_t p)
// {
//     if (p <= 1) return true;

//     const unsigned __int128 max_prod =
//         static_cast<unsigned __int128>(p - 1) *
//         static_cast<unsigned __int128>(p - 1);

//     const unsigned __int128 max_row_sum =
//         static_cast<unsigned __int128>(cols) * max_prod;

//     return max_row_sum <=
//            static_cast<unsigned __int128>(std::numeric_limits<uint64_t>::max());
// }

// static inline uint64_t safe_block_terms(uint32_t p)
// {
//     if (p <= 1) return 1;

//     const unsigned __int128 max_prod =
//         static_cast<unsigned __int128>(p - 1) *
//         static_cast<unsigned __int128>(p - 1);

//     if (max_prod == 0) return 1;

//     unsigned __int128 safe =
//         static_cast<unsigned __int128>(std::numeric_limits<uint64_t>::max()) /
//         max_prod;

//     if (safe == 0) return 1;

//     // Cap for predictable behavior. This keeps the baseline simple and avoids
//     // very large unreduced blocks for small moduli.
//     if (safe > 4096) return 4096;

//     return static_cast<uint64_t>(safe);
// }

// static inline uint32_t dot_scalar_blocked_u32(
//     const uint32_t* a,
//     const uint32_t* x,
//     uint32_t n,
//     uint32_t p)
// {
//     if (p <= 1) return 0;

//     const uint64_t block_terms = safe_block_terms(p);

//     uint64_t acc_mod = 0;
//     uint32_t j = 0;

//     while (j < n) {
//         const uint32_t end =
//             static_cast<uint32_t>(std::min<uint64_t>(
//                 static_cast<uint64_t>(n),
//                 static_cast<uint64_t>(j) + block_terms));

//         uint64_t block_acc = 0;

//         for (; j < end; ++j) {
//             block_acc += static_cast<uint64_t>(a[j]) *
//                          static_cast<uint64_t>(x[j]);
//         }

//         acc_mod += block_acc % p;
//         acc_mod %= p;
//     }

//     return static_cast<uint32_t>(acc_mod);
// }

// #if defined(__AVX2__)
// static inline uint32_t dot_avx2_fullrow_u64(
//     const uint32_t* a,
//     const uint32_t* x,
//     uint32_t n,
//     uint32_t p)
// {
//     __m256i acc_even = _mm256_setzero_si256();
//     __m256i acc_odd  = _mm256_setzero_si256();

//     uint32_t j = 0;

//     for (; j + 8 <= n; j += 8) {
//         const __m256i av =
//             _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + j));
//         const __m256i xv =
//             _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x + j));

//         // _mm256_mul_epu32 multiplies uint32 lanes 0,2,4,6.
//         acc_even = _mm256_add_epi64(acc_even, _mm256_mul_epu32(av, xv));

//         // Shift odd uint32 lanes into even positions.
//         const __m256i av_odd = _mm256_srli_epi64(av, 32);
//         const __m256i xv_odd = _mm256_srli_epi64(xv, 32);

//         acc_odd = _mm256_add_epi64(acc_odd, _mm256_mul_epu32(av_odd, xv_odd));
//     }

//     alignas(32) uint64_t even[4];
//     alignas(32) uint64_t odd[4];

//     _mm256_store_si256(reinterpret_cast<__m256i*>(even), acc_even);
//     _mm256_store_si256(reinterpret_cast<__m256i*>(odd), acc_odd);

//     uint64_t acc =
//         even[0] + even[1] + even[2] + even[3] +
//         odd[0]  + odd[1]  + odd[2]  + odd[3];

//     for (; j < n; ++j) {
//         acc += static_cast<uint64_t>(a[j]) *
//                static_cast<uint64_t>(x[j]);
//     }

//     return static_cast<uint32_t>(acc % p);
// }
// #endif

// void MatVecProduct(
//     const uint32_t* mat,
//     const uint32_t* vec,
//     uint32_t* result,
//     uint32_t rows,
//     uint32_t cols,
//     uint32_t p)
// {
//     if (p <= 1) {
//         std::memset(result, 0, sizeof(uint32_t) * static_cast<size_t>(rows));
//         return;
//     }

// #ifdef HAVE_FFLAS
//     if (MatVecFFlasSupports(p)) {
//         MatVecFFlas(mat, vec, result, rows, cols, p);
//         return;
//     }
// #endif

//     const bool full_row_safe = row_sum_fits_u64(cols, p);

// #if defined(_OPENMP)
// #pragma omp parallel for schedule(static)
// #endif
//     for (uint32_t row = 0; row < rows; ++row) {
//         const uint32_t* row_ptr =
//             mat + static_cast<size_t>(row) * static_cast<size_t>(cols);

// #if defined(__AVX2__)
//         if (full_row_safe) {
//             result[row] = dot_avx2_fullrow_u64(row_ptr, vec, cols, p);
//         } else
// #endif
//         {
//             result[row] = dot_scalar_blocked_u32(row_ptr, vec, cols, p);
//         }
//     }
// }


// M x v
// void MatVecProduct(const uint32_t* mat, const uint32_t* vec, uint32_t* result, uint32_t n, uint32_t m, uint32_t p)
// {
//     if (p == 0) {
//         std::memset(result, 0, sizeof(uint32_t) * size_t(n));
//         return;
//     }

// #ifdef HAVE_FFLAS
//     if (MatVecFFlasSupports(p)) {
//         MatVecFFlas(mat, vec, result, n, m, p);
//         return;
//     }
// #endif

//     const unsigned __int128 max_elem =
//         static_cast<unsigned __int128>(p - 1) * static_cast<unsigned __int128>(p - 1);
//     const unsigned __int128 max_row_sum = static_cast<unsigned __int128>(m) * max_elem;
//     const bool can_use_u64_acc =
//         max_row_sum <= static_cast<unsigned __int128>(std::numeric_limits<uint64_t>::max());

//     const uint64_t reduceEvery = 4096;

// #if defined(_OPENMP)
// #pragma omp parallel for schedule(static)
// #endif
//     for (uint32_t row = 0; row < n; ++row) {
//         const uint32_t* row_ptr = mat + size_t(row) * m;

// #if defined(__AVX2__)
//         if (can_use_u64_acc) {
//             __m256i acc_even = _mm256_setzero_si256();
//             __m256i acc_odd = _mm256_setzero_si256();
//             uint32_t j = 0;
//             for (; j + 8 <= m; j += 8) {
//                 __m256i m256 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(row_ptr + j));
//                 __m256i v256 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(vec + j));
//                 acc_even = _mm256_add_epi64(acc_even, _mm256_mul_epu32(m256, v256));

//                 __m256i m_odd = _mm256_srli_epi64(m256, 32);
//                 __m256i v_odd = _mm256_srli_epi64(v256, 32);
//                 acc_odd = _mm256_add_epi64(acc_odd, _mm256_mul_epu32(m_odd, v_odd));
//             }

//             uint64_t sums_even[4];
//             uint64_t sums_odd[4];
//             _mm256_storeu_si256(reinterpret_cast<__m256i*>(sums_even), acc_even);
//             _mm256_storeu_si256(reinterpret_cast<__m256i*>(sums_odd), acc_odd);
//             uint64_t total_acc = sums_even[0] + sums_even[1] + sums_even[2] + sums_even[3] +
//                                  sums_odd[0] + sums_odd[1] + sums_odd[2] + sums_odd[3];

//             for (; j < m; ++j) {
//                 total_acc += static_cast<uint64_t>(row_ptr[j]) * vec[j];
//             }

//             result[row] = static_cast<uint32_t>(total_acc % p);
//         } else {
//             __m256i acc_vec = _mm256_setzero_si256();
//             unsigned __int128 total_acc = 0;
//             unsigned __int128 laneBudget =
//                 static_cast<unsigned __int128>(std::numeric_limits<uint64_t>::max()) / 4;
//             uint64_t flushEvery = 1;
//             if (max_elem > 0) {
//                 unsigned __int128 safe = laneBudget / max_elem;
//                 if (safe > 4096) safe = 4096;
//                 flushEvery = (safe == 0) ? 1 : static_cast<uint64_t>(safe);
//             }

//             uint32_t j = 0;
//             uint64_t vecIters = 0;
//             for (; j + 4 <= m; j += 4) {
//                 __m128i m_low = _mm_loadu_si128(reinterpret_cast<const __m128i*>(row_ptr + j));
//                 __m128i v_low = _mm_loadu_si128(reinterpret_cast<const __m128i*>(vec + j));
//                 __m256i m256 = _mm256_cvtepu32_epi64(m_low);
//                 __m256i v256 = _mm256_cvtepu32_epi64(v_low);
//                 __m256i prod = _mm256_mul_epu32(m256, v256);
//                 acc_vec = _mm256_add_epi64(acc_vec, prod);
//                 vecIters++;

//                 if (vecIters == flushEvery) {
//                     uint64_t sums[4];
//                     _mm256_storeu_si256(reinterpret_cast<__m256i*>(sums), acc_vec);
//                     total_acc += static_cast<unsigned __int128>(sums[0]) + sums[1] + sums[2] + sums[3];
//                     acc_vec = _mm256_setzero_si256();
//                     vecIters = 0;
//                     if ((j / 4) % reduceEvery == 0) {
//                         total_acc %= p;
//                     }
//                 }
//             }

//             if (vecIters != 0) {
//                 uint64_t sums[4];
//                 _mm256_storeu_si256(reinterpret_cast<__m256i*>(sums), acc_vec);
//                 total_acc += static_cast<unsigned __int128>(sums[0]) + sums[1] + sums[2] + sums[3];
//             }

//             uint64_t tailCount = 0;
//             for (; j < m; ++j) {
//                 total_acc += static_cast<unsigned __int128>(row_ptr[j]) * vec[j];
//                 tailCount++;
//                 if (tailCount == reduceEvery) {
//                     total_acc %= p;
//                     tailCount = 0;
//                 }
//             }

//             result[row] = static_cast<uint32_t>(total_acc % p);
//         }
// #else
//         if (can_use_u64_acc) {
//             uint64_t acc = 0;
//             for (uint32_t col = 0; col < m; ++col) {
//                 acc += static_cast<uint64_t>(row_ptr[col]) * vec[col];
//             }
//             result[row] = static_cast<uint32_t>(acc % p);
//         } else {
//             unsigned __int128 acc = 0;
//             uint64_t reduceCounter = 0;
//             for (uint32_t col = 0; col < m; ++col) {
//                 acc += static_cast<unsigned __int128>(row_ptr[col]) * vec[col];
//                 reduceCounter++;
//                 if (reduceCounter == reduceEvery) {
//                     acc %= p;
//                     reduceCounter = 0;
//                 }
//             }

//             result[row] = static_cast<uint32_t>(acc % p);
//         }
// #endif
//     }
// }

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

#ifdef HAVE_FFLAS
    if (MatVecFFlasSupports(p)) {
        MatVecFFlas(mat, vec, result, rows, cols, p);
        return;
    }
#endif

#if defined(_OPENMP)
#pragma omp parallel for schedule(static)
#endif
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

// Tiled matrix-matrix product: C[i][j] = sum_c A[i][c] * B[j][c]  (mod p)
// Tiles over B's rows so each tile stays in L3 cache while all m rows of A
// stream through, reducing DRAM traffic from O(m * k * l) to O(k*l + m*l*k/TILE).
void MatMatProduct(const uint32_t* __restrict__ A,
                   const uint32_t* __restrict__ B,
                   uint32_t*       __restrict__ C,
                   uint32_t m, uint32_t k, uint32_t l,
                   uint32_t c_stride, uint32_t p)
{
    if (p == 0 || k == 0 || l == 0) return;

    // TILE_J rows of B kept in L3: 256 * l * 4 bytes.
    // With l=16384: 16 MB, fits comfortably in ~22 MB shared L3.
    const uint32_t TILE_J = 256;

    const unsigned __int128 max_elem =
        static_cast<unsigned __int128>(p - 1) * static_cast<unsigned __int128>(p - 1);
    const unsigned __int128 max_row_sum =
        static_cast<unsigned __int128>(l) * max_elem;
    const bool can_use_u64_acc =
        max_row_sum <= static_cast<unsigned __int128>(std::numeric_limits<uint64_t>::max());

    // u64 lane budget for partial sums inside the AVX2 loop when the full sum
    // overflows u64: flush to a __int128 total every `flush_every` 8-element
    // tiles so each lane stays below 2^64.
    uint32_t flush_every = 0;
    if (!can_use_u64_acc && max_elem > 0) {
        const unsigned __int128 lane_budget =
            static_cast<unsigned __int128>(std::numeric_limits<uint64_t>::max());
        // Each flush unit adds up to 4*max_elem per lane (4 mul-adds per lane).
        unsigned __int128 safe = lane_budget / (static_cast<unsigned __int128>(4) * max_elem);
        if (safe == 0) safe = 1;
        if (safe > 4096) safe = 4096;
        flush_every = static_cast<uint32_t>(safe);
    }

    for (uint32_t jj = 0; jj < k; jj += TILE_J) {
        const uint32_t jend = std::min(jj + TILE_J, k);

#if defined(_OPENMP)
#pragma omp parallel for schedule(static)
#endif
        for (uint32_t i = 0; i < m; ++i) {
            const uint32_t* a_row = A + static_cast<size_t>(i) * l;
            uint32_t* c_row = C + static_cast<size_t>(i) * c_stride;

            for (uint32_t j = jj; j < jend; ++j) {
                const uint32_t* b_row = B + static_cast<size_t>(j) * l;

#if defined(__AVX2__)
                if (can_use_u64_acc) {
                    __m256i acc_even = _mm256_setzero_si256();
                    __m256i acc_odd  = _mm256_setzero_si256();
                    uint32_t c = 0;
                    for (; c + 8 <= l; c += 8) {
                        __m256i av = _mm256_loadu_si256(
                            reinterpret_cast<const __m256i*>(a_row + c));
                        __m256i bv = _mm256_loadu_si256(
                            reinterpret_cast<const __m256i*>(b_row + c));
                        acc_even = _mm256_add_epi64(acc_even,
                                                   _mm256_mul_epu32(av, bv));
                        acc_odd  = _mm256_add_epi64(acc_odd,
                            _mm256_mul_epu32(_mm256_srli_epi64(av, 32),
                                             _mm256_srli_epi64(bv, 32)));
                    }
                    __m256i acc_vec = _mm256_add_epi64(acc_even, acc_odd);
                    uint64_t sums[4];
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(sums), acc_vec);
                    uint64_t total = sums[0] + sums[1] + sums[2] + sums[3];
                    for (; c < l; ++c) {
                        total += static_cast<uint64_t>(a_row[c]) * b_row[c];
                    }
                    c_row[j] = static_cast<uint32_t>(total % p);
                } else {
                    unsigned __int128 total = 0;
                    __m256i acc_even = _mm256_setzero_si256();
                    __m256i acc_odd  = _mm256_setzero_si256();
                    uint32_t c = 0;
                    uint32_t tiles = 0;
                    for (; c + 8 <= l; c += 8) {
                        __m256i av = _mm256_loadu_si256(
                            reinterpret_cast<const __m256i*>(a_row + c));
                        __m256i bv = _mm256_loadu_si256(
                            reinterpret_cast<const __m256i*>(b_row + c));
                        acc_even = _mm256_add_epi64(acc_even,
                                                   _mm256_mul_epu32(av, bv));
                        acc_odd  = _mm256_add_epi64(acc_odd,
                            _mm256_mul_epu32(_mm256_srli_epi64(av, 32),
                                             _mm256_srli_epi64(bv, 32)));
                        if (++tiles == flush_every) {
                            __m256i acc_vec = _mm256_add_epi64(acc_even, acc_odd);
                            uint64_t sums[4];
                            _mm256_storeu_si256(reinterpret_cast<__m256i*>(sums), acc_vec);
                            total += static_cast<unsigned __int128>(sums[0]) + sums[1] + sums[2] + sums[3];
                            acc_even = _mm256_setzero_si256();
                            acc_odd  = _mm256_setzero_si256();
                            tiles = 0;
                        }
                    }
                    if (tiles != 0) {
                        __m256i acc_vec = _mm256_add_epi64(acc_even, acc_odd);
                        uint64_t sums[4];
                        _mm256_storeu_si256(reinterpret_cast<__m256i*>(sums), acc_vec);
                        total += static_cast<unsigned __int128>(sums[0]) + sums[1] + sums[2] + sums[3];
                    }
                    for (; c < l; ++c) {
                        total += static_cast<unsigned __int128>(a_row[c]) * b_row[c];
                    }
                    c_row[j] = static_cast<uint32_t>(total % p);
                }
#else
                if (can_use_u64_acc) {
                    uint64_t acc = 0;
                    for (uint32_t c = 0; c < l; ++c) {
                        acc += static_cast<uint64_t>(a_row[c]) * b_row[c];
                    }
                    c_row[j] = static_cast<uint32_t>(acc % p);
                } else {
                    unsigned __int128 acc = 0;
                    for (uint32_t c = 0; c < l; ++c) {
                        acc += static_cast<unsigned __int128>(a_row[c]) * b_row[c];
                    }
                    c_row[j] = static_cast<uint32_t>(acc % p);
                }
#endif
            }
        }
    }
}

}
