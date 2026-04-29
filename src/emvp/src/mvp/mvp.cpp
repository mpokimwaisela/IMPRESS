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

// Optimized block matrix-vector product: single OpenMP region + AVX2.
// Same signature and semantics as BlockMatVecProduct but avoids s separate
// fork/join barriers by collapsing (blk, row) into one parallel region.
void BlockMatVecProductOmp(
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

    const unsigned __int128 max_elem =
        static_cast<unsigned __int128>(p - 1) * static_cast<unsigned __int128>(p - 1);
    const unsigned __int128 max_row_sum = static_cast<unsigned __int128>(b) * max_elem;
    const bool can_use_u64_acc =
        max_row_sum <= static_cast<unsigned __int128>(std::numeric_limits<uint64_t>::max());

#if defined(_OPENMP)
#pragma omp parallel for collapse(2) schedule(static)
#endif
    for (uint32_t blk = 0; blk < s; ++blk) {
        for (uint32_t row = 0; row < n; ++row) {
            const uint32_t* row_ptr = mat + size_t(blk) * n * b + size_t(row) * b;
            const uint32_t* vec_blk = vec + size_t(blk) * b;

#if defined(__AVX2__)
            if (can_use_u64_acc) {
                __m256i acc_even = _mm256_setzero_si256();
                __m256i acc_odd  = _mm256_setzero_si256();
                uint32_t j = 0;
                for (; j + 8 <= b; j += 8) {
                    __m256i mv = _mm256_loadu_si256(
                        reinterpret_cast<const __m256i*>(row_ptr + j));
                    __m256i vv = _mm256_loadu_si256(
                        reinterpret_cast<const __m256i*>(vec_blk + j));
                    acc_even = _mm256_add_epi64(acc_even,
                                                _mm256_mul_epu32(mv, vv));
                    acc_odd  = _mm256_add_epi64(acc_odd,
                        _mm256_mul_epu32(_mm256_srli_epi64(mv, 32),
                                         _mm256_srli_epi64(vv, 32)));
                }
                __m256i acc_vec = _mm256_add_epi64(acc_even, acc_odd);
                uint64_t sums[4];
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(sums), acc_vec);
                uint64_t total = sums[0] + sums[1] + sums[2] + sums[3];
                for (; j < b; ++j) {
                    total += static_cast<uint64_t>(row_ptr[j]) * vec_blk[j];
                }
                result[size_t(blk) * n + row] = static_cast<uint32_t>(total % p);
            } else {
                unsigned __int128 acc = 0;
                for (uint32_t j = 0; j < b; ++j) {
                    acc += static_cast<unsigned __int128>(row_ptr[j]) * vec_blk[j];
                }
                result[size_t(blk) * n + row] = static_cast<uint32_t>(acc % p);
            }
#else
            if (can_use_u64_acc) {
                uint64_t acc = 0;
                for (uint32_t j = 0; j < b; ++j) {
                    acc += static_cast<uint64_t>(row_ptr[j]) * vec_blk[j];
                }
                result[size_t(blk) * n + row] = static_cast<uint32_t>(acc % p);
            } else {
                unsigned __int128 acc = 0;
                for (uint32_t j = 0; j < b; ++j) {
                    acc += static_cast<unsigned __int128>(row_ptr[j]) * vec_blk[j];
                }
                result[size_t(blk) * n + row] = static_cast<uint32_t>(acc % p);
            }
#endif
        }
    }
}


// M x v
void MatVecProduct(const uint32_t* mat, const uint32_t* vec, uint32_t* result, uint32_t n, uint32_t m, uint32_t p)
{
    if (p == 0) {
        std::memset(result, 0, sizeof(uint32_t) * size_t(n));
        return;
    }

    const unsigned __int128 max_elem =
        static_cast<unsigned __int128>(p - 1) * static_cast<unsigned __int128>(p - 1);
    const unsigned __int128 max_row_sum = static_cast<unsigned __int128>(m) * max_elem;
    const bool can_use_u64_acc =
        max_row_sum <= static_cast<unsigned __int128>(std::numeric_limits<uint64_t>::max());

    const uint64_t reduceEvery = 4096;

#if defined(_OPENMP)
#pragma omp parallel for schedule(static)
#endif
    for (uint32_t row = 0; row < n; ++row) {
        const uint32_t* row_ptr = mat + size_t(row) * m;

#if defined(__AVX2__)
        if (can_use_u64_acc) {
            __m256i acc_even = _mm256_setzero_si256();
            __m256i acc_odd = _mm256_setzero_si256();
            uint32_t j = 0;
            for (; j + 8 <= m; j += 8) {
                __m256i m256 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(row_ptr + j));
                __m256i v256 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(vec + j));
                acc_even = _mm256_add_epi64(acc_even, _mm256_mul_epu32(m256, v256));

                __m256i m_odd = _mm256_srli_epi64(m256, 32);
                __m256i v_odd = _mm256_srli_epi64(v256, 32);
                acc_odd = _mm256_add_epi64(acc_odd, _mm256_mul_epu32(m_odd, v_odd));
            }

            uint64_t sums_even[4];
            uint64_t sums_odd[4];
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(sums_even), acc_even);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(sums_odd), acc_odd);
            uint64_t total_acc = sums_even[0] + sums_even[1] + sums_even[2] + sums_even[3] +
                                 sums_odd[0] + sums_odd[1] + sums_odd[2] + sums_odd[3];

            for (; j < m; ++j) {
                total_acc += static_cast<uint64_t>(row_ptr[j]) * vec[j];
            }

            result[row] = static_cast<uint32_t>(total_acc % p);
        } else {
            __m256i acc_vec = _mm256_setzero_si256();
            unsigned __int128 total_acc = 0;
            unsigned __int128 laneBudget =
                static_cast<unsigned __int128>(std::numeric_limits<uint64_t>::max()) / 4;
            uint64_t flushEvery = 1;
            if (max_elem > 0) {
                unsigned __int128 safe = laneBudget / max_elem;
                if (safe > 4096) safe = 4096;
                flushEvery = (safe == 0) ? 1 : static_cast<uint64_t>(safe);
            }

            uint32_t j = 0;
            uint64_t vecIters = 0;
            for (; j + 4 <= m; j += 4) {
                __m128i m_low = _mm_loadu_si128(reinterpret_cast<const __m128i*>(row_ptr + j));
                __m128i v_low = _mm_loadu_si128(reinterpret_cast<const __m128i*>(vec + j));
                __m256i m256 = _mm256_cvtepu32_epi64(m_low);
                __m256i v256 = _mm256_cvtepu32_epi64(v_low);
                __m256i prod = _mm256_mul_epu32(m256, v256);
                acc_vec = _mm256_add_epi64(acc_vec, prod);
                vecIters++;

                if (vecIters == flushEvery) {
                    uint64_t sums[4];
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(sums), acc_vec);
                    total_acc += static_cast<unsigned __int128>(sums[0]) + sums[1] + sums[2] + sums[3];
                    acc_vec = _mm256_setzero_si256();
                    vecIters = 0;
                    if ((j / 4) % reduceEvery == 0) {
                        total_acc %= p;
                    }
                }
            }

            if (vecIters != 0) {
                uint64_t sums[4];
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(sums), acc_vec);
                total_acc += static_cast<unsigned __int128>(sums[0]) + sums[1] + sums[2] + sums[3];
            }

            uint64_t tailCount = 0;
            for (; j < m; ++j) {
                total_acc += static_cast<unsigned __int128>(row_ptr[j]) * vec[j];
                tailCount++;
                if (tailCount == reduceEvery) {
                    total_acc %= p;
                    tailCount = 0;
                }
            }

            result[row] = static_cast<uint32_t>(total_acc % p);
        }
#else
        if (can_use_u64_acc) {
            uint64_t acc = 0;
            for (uint32_t col = 0; col < m; ++col) {
                acc += static_cast<uint64_t>(row_ptr[col]) * vec[col];
            }
            result[row] = static_cast<uint32_t>(acc % p);
        } else {
            unsigned __int128 acc = 0;
            uint64_t reduceCounter = 0;
            for (uint32_t col = 0; col < m; ++col) {
                acc += static_cast<unsigned __int128>(row_ptr[col]) * vec[col];
                reduceCounter++;
                if (reduceCounter == reduceEvery) {
                    acc %= p;
                    reduceCounter = 0;
                }
            }

            result[row] = static_cast<uint32_t>(acc % p);
        }
#endif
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
