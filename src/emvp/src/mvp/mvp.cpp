#include <cstdint>
#include <vector>
#include <algorithm>
#include <cstring>
#include "mvp.h"
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <limits>
#if defined(__AVX2__)
#include <immintrin.h>
#endif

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

#ifdef HAVE_FFLAS
bool FflasSupportsPrime(uint32_t p);
void FflasSingleThreadedBlas();
void MatVecFFlasF64(const double* mat, const uint32_t* vec, uint32_t* result,
                    uint32_t rows, uint32_t cols, uint32_t p);
bool FflasSupportsPrimeI64(uint32_t p);
void MatVecFFlasI64(const int64_t* mat, const uint32_t* vec, uint32_t* result,
                    uint32_t rows, uint32_t cols, uint32_t p);
#endif

namespace {

template <typename Acc>
void BlockVecMatProductAcc(const uint32_t* mat, const uint32_t* vec,
                           uint32_t* result, uint32_t b, uint32_t m,
                           uint32_t s, uint32_t p) {
    std::vector<Acc> acc(m);
    for (uint32_t blk = 0; blk < s; ++blk) {
        std::fill(acc.begin(), acc.end(), Acc(0));
        for (uint32_t i = 0; i < b; ++i) {
            const uint32_t row = blk * b + i;
            const Acc v = vec[row];
            const uint32_t* row_ptr = mat + size_t(row) * m;
            for (uint32_t col = 0; col < m; ++col) {
                acc[col] += row_ptr[col] * v;
            }
        }
        uint32_t* res_ptr = result + blk * size_t(m);
        for (uint32_t col = 0; col < m; ++col) {
            res_ptr[col] = static_cast<uint32_t>(acc[col] % p);
        }
    }
}

}

extern "C" {

void BlockMatVecProduct(
    const uint32_t* __restrict__ mat,
    const uint32_t* __restrict__ vec,
    uint32_t*       __restrict__ result,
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

int FflasMatVecAvailable(uint32_t p) {
#ifdef HAVE_FFLAS
    return FflasSupportsPrime(p) ? 1 : 0;
#else
    (void)p;
    return 0;
#endif
}

void ConvertBlockMatrixToF64(const uint32_t* __restrict__ mat,
                             double* __restrict__ out,
                             uint32_t n, uint32_t m, uint32_t s) {
    const uint32_t b = m / s;
    const size_t blk_elems = size_t(n) * b;
#if defined(_OPENMP)
#pragma omp parallel for schedule(static)
#endif
    for (uint32_t blk = 0; blk < s; ++blk) {
        const uint32_t* src = mat + size_t(blk) * blk_elems;
        double* dst = out + size_t(blk) * blk_elems;
        for (size_t i = 0; i < blk_elems; ++i) dst[i] = double(src[i]);
    }
}

void BlockMatVecProductF64(const double* __restrict__ mat,
                           const uint32_t* __restrict__ vec,
                           uint32_t* __restrict__ result,
                           uint32_t n, uint32_t m, uint32_t s, uint32_t p) {
#ifdef HAVE_FFLAS
    if (!FflasSupportsPrime(p)) {
        std::fprintf(stderr, "BlockMatVecProductF64: p = %u unsupported\n", p);
        std::abort();
    }
    FflasSingleThreadedBlas();
    const uint32_t b = m / s;
#if defined(_OPENMP)
#pragma omp parallel for schedule(static)
#endif
    for (uint32_t blk = 0; blk < s; ++blk) {
        MatVecFFlasF64(mat + size_t(blk) * n * b, vec + size_t(blk) * b,
                       result + size_t(blk) * n, n, b, p);
    }
#else
    (void)mat; (void)vec; (void)result; (void)n; (void)m; (void)s; (void)p;
    std::fprintf(stderr, "BlockMatVecProductF64: built without fflas-ffpack\n");
    std::abort();
#endif
}

int FflasMatVecAvailableI64(uint32_t p) {
#ifdef HAVE_FFLAS
    return FflasSupportsPrimeI64(p) ? 1 : 0;
#else
    (void)p;
    return 0;
#endif
}

void ConvertBlockMatrixToI64(const uint32_t* __restrict__ mat,
                             int64_t* __restrict__ out,
                             uint32_t n, uint32_t m, uint32_t s) {
    const uint32_t b = m / s;
    const size_t blk_elems = size_t(n) * b;
#if defined(_OPENMP)
#pragma omp parallel for schedule(static)
#endif
    for (uint32_t blk = 0; blk < s; ++blk) {
        const uint32_t* src = mat + size_t(blk) * blk_elems;
        int64_t* dst = out + size_t(blk) * blk_elems;
        for (size_t i = 0; i < blk_elems; ++i) dst[i] = int64_t(src[i]);
    }
}

void BlockMatVecProductI64(const int64_t* __restrict__ mat,
                           const uint32_t* __restrict__ vec,
                           uint32_t* __restrict__ result,
                           uint32_t n, uint32_t m, uint32_t s, uint32_t p) {
#ifdef HAVE_FFLAS
    if (!FflasSupportsPrimeI64(p)) {
        std::fprintf(stderr, "BlockMatVecProductI64: p = %u unsupported\n", p);
        std::abort();
    }
    FflasSingleThreadedBlas();
    const uint32_t b = m / s;
#if defined(_OPENMP)
#pragma omp parallel for schedule(static)
#endif
    for (uint32_t blk = 0; blk < s; ++blk) {
        MatVecFFlasI64(mat + size_t(blk) * n * b, vec + size_t(blk) * b,
                       result + size_t(blk) * n, n, b, p);
    }
#else
    (void)mat; (void)vec; (void)result; (void)n; (void)m; (void)s; (void)p;
    std::fprintf(stderr, "BlockMatVecProductI64: built without fflas-ffpack\n");
    std::abort();
#endif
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

        acc_even = _mm256_add_epi64(acc_even, _mm256_mul_epu32(av, xv));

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

    for (uint32_t row = 0; row < rows; ++row) {
        const uint32_t* row_ptr =
            mat + static_cast<size_t>(row) * static_cast<size_t>(cols);

        result[row] = dot_u32_blocked_baseline(row_ptr, vec, cols, p);
    }
}

void BlockVecMatProduct(const uint32_t* mat, const uint32_t* vec, uint32_t* result, uint32_t n, uint32_t m, uint32_t s, uint32_t p)
{
    const uint32_t b = n / s;
    const unsigned __int128 max_block_sum =
        static_cast<unsigned __int128>(b) * (p - 1) * (p - 1);
    if (max_block_sum <= std::numeric_limits<uint64_t>::max()) {
        BlockVecMatProductAcc<uint64_t>(mat, vec, result, b, m, s, p);
    } else {
        BlockVecMatProductAcc<unsigned __int128>(mat, vec, result, b, m, s, p);
    }
}

}
