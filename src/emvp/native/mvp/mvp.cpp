#include <iostream>
#include <cstdint>
#include <vector>
#include <algorithm>
#include <cstring>
#include "mvp.h"
//#include <mach/mach_time.h>
#include <cassert>
#include <mutex>
#include <chrono>
#include <cstdlib>
#include <cstdio>
#include <limits>
#include <array>
#if defined(__AVX2__)
#include <immintrin.h>
#endif

// -----------------------------------------------------------------------------
// Core templated implementation (no C linkage)
// -----------------------------------------------------------------------------
// K       = number of blocks grouped per row pass
// U       = inner unroll factor (columns per iteration)
// PF_DIST = prefetch distance in cache lines

template <int K, int U, int PF_DIST>
static void BlockMatVecProduct_Impl(
    const uint32_t* __restrict__ mat,    // row-major n×m
    const uint32_t* __restrict__ vec,    // length-m
    uint32_t*       __restrict__ result, // length-(s×n), row-major blocks
    uint32_t n, uint32_t m,
    uint32_t s, uint32_t p
) {
    assert(m % s == 0);
    const uint32_t b = m / s;

    // zero out result
    std::memset(result, 0, size_t(s) * n * sizeof(uint32_t));

    // process K blocks at a time
    for (uint32_t bigBlk = 0; bigBlk < s; bigBlk += K) {
        int Ki = std::min<int>(K, int(s - bigBlk));
        for (uint32_t row = 0; row < n; ++row) {
            const uint32_t* row_ptr = mat + size_t(row) * m;
            uint64_t acc[K][U] = {};

            // inner unrolled loop
            uint32_t j = 0;
            for (; j + U <= b; j += U) {
                for (int k = 0; k < Ki; ++k) {
                    size_t base = size_t(bigBlk + k) * b + j;
                    __builtin_prefetch(row_ptr + base + PF_DIST, 0, 3);
                    for (int u = 0; u < U; ++u) {
                        acc[k][u] += uint64_t(row_ptr[base + u]) * vec[base + u];
                    }
                }
            }
            // remainder columns
            for (; j < b; ++j) {
                for (int k = 0; k < Ki; ++k) {
                    size_t col = size_t(bigBlk + k) * b + j;
                    acc[k][0] += uint64_t(row_ptr[col]) * vec[col];
                }
            }
            // finalize and store
            for (int k = 0; k < Ki; ++k) {
                uint64_t sum = 0;
                for (int u = 0; u < U; ++u) sum += acc[k][u];
                result[size_t(bigBlk + k) * n + row] = uint32_t(sum % p);
            }
        }
    }
}

// Not used for now, need to implement the way of tuning the parameters.
// -----------------------------------------------------------------------------
// Non-template wrapper specifying default tuning knobs K=8,U=8,PF_DIST=16
// -----------------------------------------------------------------------------
static inline void BlockMatVecProduct_Default(
    const uint32_t* mat,
    const uint32_t* vec,
    uint32_t*       result,
    uint32_t        n,
    uint32_t        m,
    uint32_t        s,
    uint32_t        p
) {
    BlockMatVecProduct_Impl<8, 8, 16>(mat, vec, result, n, m, s, p);
}

extern "C" {

void BlockMatVecProduct_UnrolledPreload(
    const uint32_t* mat,
    const uint32_t* vec,
    uint32_t*       result,
    uint32_t        n,
    uint32_t        m,
    uint32_t        s,
    uint32_t        p
) {
    BlockMatVecProduct_Default(mat, vec, result, n, m, s, p);
}

// The most straight forward way of processing Mat Vec Product in blocks, works for flexible blocksize.
void BlockMatVecProduct_StraightForward(
    const uint32_t* __restrict__ mat,    // matrix: size n × m, row-major
    const uint32_t* __restrict__ vec,    // vector: length m
    uint32_t*       __restrict__ result, // output: size s × n, row-major blocks
    uint32_t n, uint32_t m,
    uint32_t s, uint32_t p
) {
    assert(m % s == 0);         // each block has b = m / s columns
    const uint32_t b = m / s;

    // Zero out the result buffer
    std::memset(result, 0, size_t(n) * s * sizeof(uint32_t));

    for (uint32_t row = 0; row < n; ++row) {
        const uint32_t* row_ptr = mat + size_t(row) * m;

        for (uint32_t blk = 0; blk < s; ++blk) {
            uint64_t acc = 0;
            uint32_t col_start = blk * b;

            for (uint32_t j = 0; j < b; ++j) {
                uint32_t col = col_start + j;
                acc += uint64_t(row_ptr[col]) * vec[col];
            }

            // Store result at [blk][row] in block-row-major layout
            result[size_t(blk) * n + row] = uint32_t(acc % p);
        }
    }
}

// If the matrix are already stored by blocks.
void BlockMatVecProduct(const uint32_t* __restrict__ mat,    // matrix: size n × m, block-wise, row-major
    const uint32_t* __restrict__ vec,    // vector: length m
    uint32_t*       __restrict__ result, // output: size s × n, row-major blocks
    uint32_t n, uint32_t m,
    uint32_t s, uint32_t p
) {
    // std::cout << "BlockMatVecProduct in cpp: n=" << n << ", m=" << m << ", s=" << s << ", p=" << p << std::endl;
    assert(m % s == 0);
    uint32_t b = m / s;  // columns per block

    for (uint32_t blk = 0; blk < s; ++blk) {
        const uint32_t* mat_blk = mat + blk * n * b;
        const uint32_t* vec_blk = vec + blk * b;
        uint32_t* result_blk = result + blk * n;

        // mat_blk is n × b (row-major)
        MatVecProduct(mat_blk, vec_blk, result_blk, n, b, p);
    }
}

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

/*
// Previous scalar baseline MatVecProduct (kept for reference)
void MatVecProduct(const uint32_t* mat, const uint32_t* vec, uint32_t* result, uint32_t n, uint32_t m, uint32_t p)
{
    for (int row = 0; row < n; ++row) {
        const uint32_t* row_ptr = mat + row * m;

        uint64_t acc = 0;
        for (int col = 0; col < m; ++col) {
            acc = (acc + ((uint64_t)row_ptr[col] * vec[col]));
        }

        result[row] = acc % p;
    }
}
*/

void BlockVecMatProduct(const uint32_t* mat, const uint32_t* vec, uint32_t* result, uint32_t n, uint32_t m, uint32_t s, uint32_t p)
{
    int b = n / s;
    // 1) zero out the final 32-bit result buffer
    std::memset(result, 0, sizeof(uint32_t) * size_t(s) * m);

    // 2) temp 64-bit accumulators: one per column in a block
    std::vector<uint64_t> acc(m);

    for (uint32_t blk = 0; blk < s; ++blk) {
        uint32_t row_start = blk * b;
        uint32_t* res_ptr  = result + blk * size_t(m);

        // reset accumulators to zero
        std::fill(acc.begin(), acc.end(), 0);

        // accumulate products for all b rows in this block
        for (uint32_t i = 0; i < b; ++i) {
            uint32_t row = row_start + i;
            uint32_t v   = vec[row];
            const uint32_t* row_ptr = mat + size_t(row) * m;

            for (uint32_t col = 0; col < m; ++col) {
                acc[col] += uint64_t(row_ptr[col]) * v;
            }
        }

        // reduce each accumulator exactly once
        for (uint32_t col = 0; col < m; ++col) {
            res_ptr[col] = uint32_t(acc[col] % p);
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
                // Process 8 elements per iteration using even/odd lane trick:
                // _mm256_mul_epu32 multiplies the low 32 bits of each 64-bit lane,
                // so we handle even indices directly and odd indices via srli_epi64.
                // This avoids the port-5 bottleneck of cvtepu32_epi64.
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
#else
                uint64_t acc = 0;
                for (uint32_t c = 0; c < l; ++c) {
                    acc += static_cast<uint64_t>(a_row[c]) * b_row[c];
                }
                c_row[j] = static_cast<uint32_t>(acc % p);
#endif
            }
        }
    }
}

void MatMatProductFromDual(const uint32_t* __restrict__ A,
                           const uint32_t* __restrict__ dual,
                           uint32_t*       __restrict__ C,
                           uint32_t m, uint32_t k, uint32_t l,
                           uint32_t c_stride, uint32_t p) {
    if (p == 0 || k == 0 || l == 0) return;

    const unsigned __int128 max_elem =
        static_cast<unsigned __int128>(p - 1) * static_cast<unsigned __int128>(p - 1);
    const unsigned __int128 max_dot = static_cast<unsigned __int128>(l) * max_elem;
    const bool can_use_u64 =
        max_dot <= static_cast<unsigned __int128>(std::numeric_limits<uint64_t>::max());

    if (!can_use_u64) {
#if defined(_OPENMP)
#pragma omp parallel for schedule(static)
#endif
        for (uint32_t i = 0; i < m; ++i) {
            const uint32_t* a_row = A + static_cast<size_t>(i) * l;
            uint32_t* c_row = C + static_cast<size_t>(i) * c_stride;
            for (uint32_t j = 0; j < k; ++j) {
                unsigned __int128 acc = 0;
                for (uint32_t c = 0; c < l; ++c) {
                    acc += static_cast<unsigned __int128>(a_row[c]) *
                           dual[static_cast<size_t>(c) * k + j];
                }
                const uint32_t sum_mod = static_cast<uint32_t>(acc % p);
                c_row[j] = (sum_mod == 0) ? 0u : (p - sum_mod);
            }
        }
        return;
    }

    constexpr uint32_t TILE_J = 128;
    constexpr uint32_t kVecWidth = 8;
    constexpr uint32_t kMaxVecBlocks = TILE_J / kVecWidth;

#if defined(_OPENMP)
#pragma omp parallel for schedule(static)
#endif
    for (uint32_t i = 0; i < m; ++i) {
        const uint32_t* a_row = A + static_cast<size_t>(i) * l;
        uint32_t* c_row = C + static_cast<size_t>(i) * c_stride;

        for (uint32_t jj = 0; jj < k; jj += TILE_J) {
            const uint32_t cols = std::min(TILE_J, k - jj);

#if defined(__AVX2__)
            const uint32_t vec_cols = cols & ~(kVecWidth - 1u);
            const uint32_t vec_blocks = vec_cols / kVecWidth;
            alignas(32) __m256i acc_even[kMaxVecBlocks];
            alignas(32) __m256i acc_odd[kMaxVecBlocks];
            for (uint32_t t = 0; t < vec_blocks; ++t) {
                acc_even[t] = _mm256_setzero_si256();
                acc_odd[t] = _mm256_setzero_si256();
            }
            uint64_t tail_acc[kVecWidth - 1] = {0, 0, 0, 0, 0, 0, 0};

            for (uint32_t c = 0; c < l; ++c) {
                const uint64_t a_val = a_row[c];
                const __m256i a64 = _mm256_set1_epi64x(static_cast<long long>(a_val));
                const uint32_t* dual_row = dual + static_cast<size_t>(c) * k + jj;

                for (uint32_t t = 0; t < vec_blocks; ++t) {
                    const __m256i dv = _mm256_loadu_si256(
                        reinterpret_cast<const __m256i*>(dual_row + t * kVecWidth));
                    acc_even[t] = _mm256_add_epi64(acc_even[t], _mm256_mul_epu32(dv, a64));
                    const __m256i d_odd = _mm256_srli_epi64(dv, 32);
                    acc_odd[t] = _mm256_add_epi64(acc_odd[t], _mm256_mul_epu32(d_odd, a64));
                }

                for (uint32_t t = vec_cols; t < cols; ++t) {
                    tail_acc[t - vec_cols] += a_val * dual_row[t];
                }
            }

            for (uint32_t t = 0; t < vec_blocks; ++t) {
                uint64_t even_lanes[4];
                uint64_t odd_lanes[4];
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(even_lanes), acc_even[t]);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(odd_lanes), acc_odd[t]);

                const uint64_t sums[kVecWidth] = {
                    even_lanes[0], odd_lanes[0],
                    even_lanes[1], odd_lanes[1],
                    even_lanes[2], odd_lanes[2],
                    even_lanes[3], odd_lanes[3]
                };

                const uint32_t base = jj + t * kVecWidth;
                for (uint32_t lane = 0; lane < kVecWidth; ++lane) {
                    const uint32_t sum_mod = static_cast<uint32_t>(sums[lane] % p);
                    c_row[base + lane] = (sum_mod == 0) ? 0u : (p - sum_mod);
                }
            }

            for (uint32_t t = vec_cols; t < cols; ++t) {
                const uint32_t sum_mod = static_cast<uint32_t>(tail_acc[t - vec_cols] % p);
                c_row[jj + t] = (sum_mod == 0) ? 0u : (p - sum_mod);
            }
#else
            std::vector<uint64_t> acc(cols, 0);
            for (uint32_t c = 0; c < l; ++c) {
                const uint64_t a_val = a_row[c];
                const uint32_t* dual_row = dual + static_cast<size_t>(c) * k + jj;
                for (uint32_t t = 0; t < cols; ++t) {
                    acc[t] += a_val * dual_row[t];
                }
            }
            for (uint32_t t = 0; t < cols; ++t) {
                const uint32_t sum_mod = static_cast<uint32_t>(acc[t] % p);
                c_row[jj + t] = (sum_mod == 0) ? 0u : (p - sum_mod);
            }
#endif
        }
    }
}

}
