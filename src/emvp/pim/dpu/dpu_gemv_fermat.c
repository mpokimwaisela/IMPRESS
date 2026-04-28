#include <stdint.h>

#include <alloc.h>
#include <barrier.h>
#include <defs.h>
#include <mram.h>
#include <built_ins.h>
#include "common.h"

__host dpu_arguments_t DPU_INPUT_ARGUMENTS;

BARRIER_INIT(global_barrier, NR_TASKLETS);

#ifndef PACKETS_PER_TILE
#define PACKETS_PER_TILE 16u
#endif

/* sizeof(T) == 4 bytes == 1 << 2; use shifts instead of multiply/divide */
#define T_BYTES_LOG2 2u

#define FERMAT_P  65537u
#define FERMAT_3P 196611u

/* Compile-time log2 for power-of-2 NR_TASKLETS (avoids a 32-bit division) */
#if NR_TASKLETS == 1
  #define NR_TASKLETS_LOG2 0u
#elif NR_TASKLETS == 2
  #define NR_TASKLETS_LOG2 1u
#elif NR_TASKLETS == 4
  #define NR_TASKLETS_LOG2 2u
#elif NR_TASKLETS == 8
  #define NR_TASKLETS_LOG2 3u
#elif NR_TASKLETS == 16
  #define NR_TASKLETS_LOG2 4u
#endif

static inline uint32_t div_ceil_u32(uint32_t num, uint32_t den) {
    return (num + den - 1u) / den;
}

/* 16×16 → 32-bit multiply using DPU byte-lane multiply instructions.
 * Four 8×8 partial products avoid the __mulsi3 software multiply.
 *
 * MUST be noinline: DPU clang miscompiles byte-select builtins when
 * inlined into loop bodies (produces wrong results on some DPUs).
 * Verified on 509-DPU allocation. */
static __attribute__((noinline)) uint32_t dpu_mul_u16_u16(uint32_t a16, uint32_t b16) {
    uint32_t p00, p01, p10, p11;
    __builtin_mul_ul_ul_rrr(p00, a16, b16);   /* a[7:0]  * b[7:0]  */
    __builtin_mul_ul_uh_rrr(p01, a16, b16);   /* a[7:0]  * b[15:8] */
    __builtin_mul_uh_ul_rrr(p10, a16, b16);   /* a[15:8] * b[7:0]  */
    __builtin_mul_uh_uh_rrr(p11, a16, b16);   /* a[15:8] * b[15:8] */

    return p00 + ((p01 + p10) << 8) + (p11 << 16);
}

/* Fermat reduction: x mod 65537 using 2^16 ≡ −1 (mod p).
 * x = hi·65536 + lo  →  lo − hi (mod p).  One correction suffices. */
static inline uint32_t fermat_reduce(uint32_t x) {
    uint32_t lo = x & 0xFFFFu;
    uint32_t hi = x >> 16;
    uint32_t r = lo - hi;
    r += (-(uint32_t)(lo < hi)) & FERMAT_P;
    return r;
}

/* Multiply a × b mod 65537 using a single 16×16 native multiply
 * and a SINGLE fermat_reduce (instead of two).
 *
 * Decompose a = a_hi·2^16 + a_lo, b = b_hi·2^16 + b_lo  (a_hi, b_hi ∈ {0,1}).
 * Using 2^16 ≡ −1 (mod p):
 *   a·b ≡ a_lo·b_lo + a_hi·b_hi − a_hi·b_lo − b_hi·a_lo  (mod p)
 *
 * Let prod = a_lo·b_lo = prod_hi·2^16 + prod_lo.
 * Then a_lo·b_lo mod p ≡ prod_lo − prod_hi (mod p).
 * Full result: (prod_lo − prod_hi − cross + diag) mod p.
 * Add bias 3p = 196611 to guarantee non-negative before the single reduce.
 * Range: val ∈ [6, 262147] — fits 32-bit, one fermat_reduce suffices. */
static inline uint32_t fermat_mul(uint32_t a, uint32_t b) {
    uint32_t a_lo = a & 0xFFFFu;
    uint32_t a_hi = a >> 16;
    uint32_t b_lo = b & 0xFFFFu;
    uint32_t b_hi = b >> 16;

    uint32_t prod = dpu_mul_u16_u16(a_lo, b_lo);
    uint32_t prod_lo = prod & 0xFFFFu;
    uint32_t prod_hi = prod >> 16;

    uint32_t cross = ((-a_hi) & b_lo) + ((-b_hi) & a_lo);
    uint32_t diag = a_hi & b_hi;

    uint32_t val = prod_lo + FERMAT_3P + diag - prod_hi - cross;
    return fermat_reduce(val);
}

int main(void) {
    const uint32_t tasklet_id = me();

    if (tasklet_id == 0) {
        mem_reset();
    }
    barrier_wait(&global_barrier);

    const uint32_t n_size = DPU_INPUT_ARGUMENTS.n_size;
    const uint32_t n_size_pad = DPU_INPUT_ARGUMENTS.n_size_pad;
    const uint32_t nr_rows = DPU_INPUT_ARGUMENTS.nr_rows;
    const uint32_t max_rows = DPU_INPUT_ARGUMENTS.max_rows;
    const uint32_t nr_blocks = DPU_INPUT_ARGUMENTS.nr_blocks;
    const uint32_t modulus = DPU_INPUT_ARGUMENTS.modulus;

    if (nr_blocks == 0u || n_size == 0u || n_size_pad < n_size) {
        return 0;
    }

    if (modulus != FERMAT_P) {
        return 0;
    }

    const uint32_t elems_per_cache = BLOCK_SIZE >> T_BYTES_LOG2;
    const uint32_t out_elems_per_write = 8u >> T_BYTES_LOG2;
    const uint32_t rows_per_tile_max = PACKETS_PER_TILE * out_elems_per_write;
    const uint32_t row_stride = n_size_pad << T_BYTES_LOG2;

    // MRAM layout:
    // A: [nr_blocks][max_rows][n_size_pad]
    // B: [nr_blocks][n_size_pad]
    // C: [nr_blocks][max_rows]
    const uint32_t matrix_block_bytes = max_rows * row_stride;
    const uint32_t matrix_bytes = nr_blocks * matrix_block_bytes;
    const uint32_t vector_block_bytes = n_size_pad << T_BYTES_LOG2;
    const uint32_t vector_bytes = nr_blocks * vector_block_bytes;
    const uint32_t output_block_bytes = max_rows << T_BYTES_LOG2;

    const uint32_t mram_base_addr_A = (uint32_t)DPU_MRAM_HEAP_POINTER;
    const uint32_t mram_base_addr_B = mram_base_addr_A + matrix_bytes;
    const uint32_t mram_base_addr_C = mram_base_addr_B + vector_bytes;

    T *cache_A = (T *)mem_alloc(BLOCK_SIZE);
    T *cache_B = (T *)mem_alloc(BLOCK_SIZE);
    T *cache_C = (T *)mem_alloc(PACKETS_PER_TILE * 8u);
    uint32_t *acc32 = (uint32_t *)mem_alloc(rows_per_tile_max * sizeof(uint32_t));
    if (cache_A == NULL || cache_B == NULL || cache_C == NULL || acc32 == NULL) {
        return 0;
    }

    const uint32_t total_output_packets = div_ceil_u32(nr_rows, out_elems_per_write);
    if (total_output_packets == 0u) {
        return 0;
    }

    const uint32_t total_work_packets = nr_blocks * total_output_packets;

#ifdef NR_TASKLETS_LOG2
    const uint32_t work_packets_per_tasklet =
        (total_work_packets + NR_TASKLETS - 1u) >> NR_TASKLETS_LOG2;
#else
    const uint32_t work_packets_per_tasklet = div_ceil_u32(total_work_packets, NR_TASKLETS);
#endif
    const uint32_t work_start = tasklet_id * work_packets_per_tasklet;
    const uint32_t work_end =
        (work_start + work_packets_per_tasklet > total_work_packets)
            ? total_work_packets
            : (work_start + work_packets_per_tasklet);

    if (work_start >= work_end) {
        return 0;
    }

    uint32_t cur_blk = work_start / total_output_packets;
    uint32_t cur_pkt = work_start - cur_blk * total_output_packets;
    uint32_t work_remaining = work_end - work_start;

    uint32_t block_A_base = mram_base_addr_A + cur_blk * matrix_block_bytes;
    uint32_t block_B_base = mram_base_addr_B + cur_blk * vector_block_bytes;
    uint32_t block_C_base = mram_base_addr_C + cur_blk * output_block_bytes;

    /* ================================================================
     * Fermat-specialized GEMV kernel (p = 65537)
     *
     * - Split accumulation: two 32-bit accumulators (sum_lo, sum_hi)
     *   track the low and high 16-bit halves of raw products separately.
     *   Using 2^16 ≡ -1 (mod p): sum ≡ sum_lo - sum_hi (mod p).
     * - fermat_mul for rare 65536 operands (~0.003%)
     * - Byte-select multiply builtins (4× 8×8 partial products)
     *
     * Reduce strategy: accumulate (sum_lo - sum_hi) directly into
     * acc32[r] WITHOUT per-chunk fermat_reduce or bias constant.
     * 2^32 ≡ 1 (mod p), so unsigned wrapping is algebraically correct.
     * One final fermat_reduce per row before writing output.
     * No overflow constraint on n_size.
     * ================================================================ */
    while (work_remaining > 0u) {
            uint32_t tile_packets = PACKETS_PER_TILE;
            const uint32_t remain_block = total_output_packets - cur_pkt;
            if (tile_packets > remain_block) {
                tile_packets = remain_block;
            }
            if (tile_packets > work_remaining) {
                tile_packets = work_remaining;
            }

            {
                const uint32_t base_row = cur_pkt * out_elems_per_write;
                const uint32_t tile_rows = tile_packets * out_elems_per_write;

                for (uint32_t r = 0; r < tile_rows; r++) {
                    acc32[r] = 0u;
                }

                const uint32_t base_row_addr = block_A_base + base_row * row_stride;

                for (uint32_t col = 0; col < n_size; col += elems_per_cache) {
                    const uint32_t remain = n_size - col;
                    const uint32_t chunk_elems = (remain > elems_per_cache) ? elems_per_cache : remain;

                    uint32_t read_col = col;
                    uint32_t cache_offset = 0;

                    if (n_size_pad >= elems_per_cache) {
                        if (col + elems_per_cache > n_size_pad) {
                            read_col = n_size_pad - elems_per_cache;
                            cache_offset = col - read_col;
                        }
                    } else {
                        read_col = 0u;
                        cache_offset = col;
                    }

                    const uint32_t read_col_bytes = read_col << T_BYTES_LOG2;

                    mram_read((__mram_ptr void const *)(block_B_base + read_col_bytes), cache_B, BLOCK_SIZE);

                    uint32_t cur_row_addr = base_row_addr + read_col_bytes;

                    for (uint32_t r = 0; r < tile_rows; r++) {
                        if (base_row + r >= nr_rows) {
                            break;
                        }

                        mram_read((__mram_ptr void const *)cur_row_addr, cache_A, BLOCK_SIZE);
                        cur_row_addr += row_stride;

                        const T *ap = cache_A + cache_offset;
                        const T *bp = cache_B + cache_offset;
                        uint32_t sum_lo = 0, sum_hi = 0;

                        /* 1× loop with noinline byte-select multiply
                         * and split accumulation. */
                        for (uint32_t k = 0; k < chunk_elems; k++) {
                            uint32_t a0 = ap[k], b0 = bp[k];
                            if (__builtin_expect((a0 | b0) >> 16, 0)) {
                                sum_lo += fermat_mul(a0, b0);
                            } else {
                                uint32_t prod = dpu_mul_u16_u16(a0, b0);
                                sum_lo += prod & 0xFFFFu;
                                sum_hi += prod >> 16;
                            }
                        }

                        /* Accumulate unreduced: skip per-chunk reduce.
                         * 2^32 ≡ 1 (mod p), so uint32_t wrapping is safe.
                         * Final fermat_reduce happens once per row. */
                        acc32[r] += sum_lo - sum_hi;
                    }
                }

                for (uint32_t r = 0; r < tile_rows; r++) {
                    const uint32_t row = base_row + r;
                    cache_C[r] = (row < nr_rows) ? (T)fermat_reduce(acc32[r]) : 0;
                }

                mram_write(cache_C, (__mram_ptr void *)(block_C_base + (base_row << T_BYTES_LOG2)), tile_packets * 8u);
            }

            cur_pkt += tile_packets;
            work_remaining -= tile_packets;
            if (cur_pkt >= total_output_packets) {
                cur_pkt = 0u;
                cur_blk++;
                block_A_base += matrix_block_bytes;
                block_B_base += vector_block_bytes;
                block_C_base += output_block_bytes;
            }
        }

    return 0;
}