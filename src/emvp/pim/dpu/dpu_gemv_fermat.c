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
#define PACKETS_PER_TILE 128u
#endif

/* sizeof(T) == 4 bytes == 1 << 2; use shifts instead of multiply/divide */
#define T_BYTES_LOG2 2u

#define FERMAT_P 65537u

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

static inline uint32_t div_ceil_u32(uint32_t num, uint32_t den)
{
    return (num + den - 1u) / den;
}

/* 16×16 byte-lane partial-product accumulation.
 *
 * The header macros __builtin_mul_*_*_rrr declare outputs as "=r" (no
 * early-clobber), so when inlined into a hot loop the register allocator
 * can place the destination on the same register as one of the sources,
 * corrupting subsequent multiplies. We bypass those macros and emit the
 * asm directly with "=&r" so the destination is guaranteed distinct from
 * the inputs. With early-clobber, this is safe to inline.
 *
 * Product = p00 + (p01 + p10) * 2^8 + p11 * 2^16.
 * Because 2^16 == -1 (mod 65537), defer only:
 *   lo += p00 + low8(mid) * 2^8
 *   hi += p11 + high(mid)
 * instead of materializing a 32-bit product for every MAC. */

/* Fermat reduction: x mod 65537 using 2^16 ≡ −1 (mod p).
 * x = hi·65536 + lo  →  lo − hi (mod p).  One correction suffices. */
static inline uint32_t fermat_reduce(uint32_t x)
{
    uint32_t lo = x & 0xFFFFu;
    uint32_t hi = x >> 16;
    uint32_t r = lo - hi;
    r += (-(uint32_t)(lo < hi)) & FERMAT_P;
    return r;
}

static inline uint32_t fermat_reduce_diff(uint32_t sum_lo, uint32_t sum_hi)
{
    if (sum_lo >= sum_hi)
    {
        return fermat_reduce(sum_lo - sum_hi);
    }

    const uint32_t neg = fermat_reduce(sum_hi - sum_lo);
    return neg == 0u ? 0u : FERMAT_P - neg;
}

static inline uint32_t fermat_add(uint32_t a, uint32_t b)
{
    uint32_t r = a + b;
    if (r >= FERMAT_P)
    {
        r -= FERMAT_P;
    }
    return r;
}

/* Inputs are reduced modulo 65537, so the only value with bit 16 set is
 * 65536 == -1 (mod p). This handles the rare high-bit multiply without
 * paying for another byte-lane multiply. The return value may be 65537,
 * which is congruent to zero and is reduced by the final fermat_reduce. */
static inline uint32_t fermat_mul_highbit(uint32_t a, uint32_t b)
{
    return (a >> 16) ? (FERMAT_P - b) : (FERMAT_P - a);
}

#define ACCUM_FERMAT_PRODUCT(sum_lo, sum_mid, sum_hi, aval, bval)     \
    do                                                                \
    {                                                                 \
        const uint32_t a_ = (aval);                                   \
        const uint32_t b_ = (bval);                                   \
        if (__builtin_expect((a_ | b_) >> 16, 0))                     \
        {                                                             \
            (sum_lo) += fermat_mul_highbit(a_, b_);                   \
        }                                                             \
        else                                                          \
        {                                                             \
            uint32_t p00_, p01_, p10_, p11_;                          \
            __asm__("mul_ul_ul %0, %1, %2" : "=&r"(p00_) : "r"(a_), "r"(b_)); \
            __asm__("mul_ul_uh %0, %1, %2" : "=&r"(p01_) : "r"(a_), "r"(b_)); \
            __asm__("mul_uh_ul %0, %1, %2" : "=&r"(p10_) : "r"(a_), "r"(b_)); \
            __asm__("mul_uh_uh %0, %1, %2" : "=&r"(p11_) : "r"(a_), "r"(b_)); \
            (sum_lo) += p00_;                                        \
            (sum_mid) += p01_ + p10_;                                \
            (sum_hi) += p11_;                                        \
        }                                                             \
    } while (0)

/* Unguarded variant: requires both operands to fit in 16 bits. The caller
 * must have already ruled out the bit-16 case via a chunk-level prescan.
 *
 * Trailing asm barrier forces sum_lo / sum_mid / sum_hi to be re-materialized
 * in registers before the next ACCUM. Without it, the compiler reorders the
 * 8-element unrolled body to defer all mid-lane (p01 + p10) folds to the end,
 * which exceeds the register file and spills 4 values to the stack. */
#define ACCUM_FERMAT_PRODUCT_FAST(sum_lo, sum_mid, sum_hi, aval, bval) \
    do                                                                \
    {                                                                 \
        const uint32_t a_ = (aval);                                   \
        const uint32_t b_ = (bval);                                   \
        uint32_t p00_, p01_, p10_, p11_;                              \
        __asm__("mul_ul_ul %0, %1, %2" : "=&r"(p00_) : "r"(a_), "r"(b_)); \
        __asm__("mul_ul_uh %0, %1, %2" : "=&r"(p01_) : "r"(a_), "r"(b_)); \
        __asm__("mul_uh_ul %0, %1, %2" : "=&r"(p10_) : "r"(a_), "r"(b_)); \
        __asm__("mul_uh_uh %0, %1, %2" : "=&r"(p11_) : "r"(a_), "r"(b_)); \
        (sum_lo) += p00_;                                             \
        (sum_mid) += p01_ + p10_;                                     \
        (sum_hi) += p11_;                                             \
        __asm__ volatile("" : "+r"(sum_lo), "+r"(sum_mid), "+r"(sum_hi)); \
    } while (0)

/* OR-reduce 8 consecutive elements (32 bytes) using 64-bit WRAM loads.
 * The DPU `ld` instruction loads 8 bytes in one cycle into a register pair,
 * halving the load count vs. four scalar lw's. cache_A and cache_B come
 * from mem_alloc and are 8-byte aligned, so the punned uint64_t access is
 * legal. */
#define PRESCAN_OR8(acc_lo, acc_hi, ptr)                              \
    do                                                                \
    {                                                                 \
        const uint64_t *q_ = (const uint64_t *)(ptr);                 \
        const uint64_t v0_ = q_[0];                                   \
        const uint64_t v1_ = q_[1];                                   \
        const uint64_t v2_ = q_[2];                                   \
        const uint64_t v3_ = q_[3];                                   \
        (acc_lo) |= (uint32_t)v0_ | (uint32_t)v1_                     \
                 |  (uint32_t)v2_ | (uint32_t)v3_;                    \
        (acc_hi) |= (uint32_t)(v0_ >> 32) | (uint32_t)(v1_ >> 32)     \
                 |  (uint32_t)(v2_ >> 32) | (uint32_t)(v3_ >> 32);    \
    } while (0)

int main(void)
{
    const uint32_t tasklet_id = me();

    if (tasklet_id == 0)
    {
        mem_reset();
    }
    barrier_wait(&global_barrier);

    const uint32_t n_size = DPU_INPUT_ARGUMENTS.n_size;
    const uint32_t n_size_pad = DPU_INPUT_ARGUMENTS.n_size_pad;
    const uint32_t nr_rows = DPU_INPUT_ARGUMENTS.nr_rows;
    const uint32_t max_rows = DPU_INPUT_ARGUMENTS.max_rows;
    const uint32_t nr_blocks = DPU_INPUT_ARGUMENTS.nr_blocks;
    const uint32_t modulus = DPU_INPUT_ARGUMENTS.modulus;

    if (nr_blocks == 0u || n_size == 0u || n_size_pad < n_size)
    {
        return 0;
    }

    if (modulus != FERMAT_P)
    {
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
    uint32_t *acc32 = (uint32_t *)mem_alloc(rows_per_tile_max * sizeof(uint32_t));
    if (cache_A == NULL || cache_B == NULL || acc32 == NULL)
    {
        return 0;
    }

    const uint32_t total_output_packets = div_ceil_u32(nr_rows, out_elems_per_write);
    if (total_output_packets == 0u)
    {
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

    if (work_start >= work_end)
    {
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
     * - Split accumulation: three 32-bit accumulators track byte-lane
     *   partial products. Using 2^16 ≡ -1 (mod p), the deferred chunk
     *   reduction converts them to sum_lo - sum_hi modulo p.
     * - fast high-bit path for rare 65536 operands (~0.003%)
     * - Byte-select multiply builtins (4× 8×8 partial products)
     *
     * Reduce strategy: reduce each chunk's signed (sum_lo - sum_hi)
     * before adding it into acc32[r]. Unsigned underflow is not a valid
     * representation modulo 65537 because 2^32 ≡ 1, so wrapping would
     * shift the residue by one for each underflow.
     * ================================================================ */
    while (work_remaining > 0u)
    {
        uint32_t tile_packets = PACKETS_PER_TILE;
        const uint32_t remain_block = total_output_packets - cur_pkt;
        if (tile_packets > remain_block)
        {
            tile_packets = remain_block;
        }
        if (tile_packets > work_remaining)
        {
            tile_packets = work_remaining;
        }

        {
            const uint32_t base_row = cur_pkt * out_elems_per_write;
            const uint32_t tile_rows = tile_packets * out_elems_per_write;

            const uint32_t base_row_addr = block_A_base + base_row * row_stride;
            const uint32_t valid_tile_rows =
                (base_row + tile_rows > nr_rows) ? (nr_rows - base_row) : tile_rows;

            for (uint32_t r = 0; r < tile_rows; r++)
            {
                acc32[r] = 0u;
            }

            for (uint32_t col = 0; col < n_size; col += elems_per_cache)
            {
                const uint32_t remain = n_size - col;
                const uint32_t chunk_elems = (remain > elems_per_cache) ? elems_per_cache : remain;
                const uint32_t read_elems = (chunk_elems + 1u) & ~1u;
                const uint32_t read_col_bytes = col << T_BYTES_LOG2;
                const uint32_t read_bytes = read_elems << T_BYTES_LOG2;

                mram_read((__mram_ptr void const *)(block_B_base + read_col_bytes), cache_B, read_bytes);

                /* Chunk-level prescan: OR every consumed value of cache_B and
                 * test bit 16 once. If no element of B's chunk equals 65536,
                 * b_chunk_high_pair has bit 16 clear in BOTH halves and the
                 * per-element guard inside the inner MAC loop can be skipped.
                 * We carry separate lo/hi accumulators so the compiler can use
                 * 64-bit `ld` loads (1 instr per 2 elements). */
                uint32_t b_acc_lo = 0u, b_acc_hi = 0u;
                {
                    const uint32_t scan_groups = chunk_elems >> 3;
                    const T *bsp = cache_B;
                    for (uint32_t i = 0; i < scan_groups; i++)
                    {
                        PRESCAN_OR8(b_acc_lo, b_acc_hi, bsp);
                        bsp += 8;
                    }
                    for (uint32_t i = scan_groups << 3; i < chunk_elems; i++)
                    {
                        b_acc_lo |= cache_B[i];
                    }
                }
                const uint32_t b_chunk_high = (b_acc_lo | b_acc_hi) & 0xFFFF0000u;

                uint32_t cur_row_addr = base_row_addr + read_col_bytes;

                for (uint32_t r = 0; r < valid_tile_rows; r++)
                {
                    mram_read((__mram_ptr void const *)cur_row_addr, cache_A, read_bytes);
                    cur_row_addr += row_stride;

                    /* Same prescan for cache_A using 64-bit loads. Combined
                     * with b_chunk_high this picks the unguarded fast inner
                     * loop ~99.6% of the time at chunk_elems = 256. */
                    uint32_t a_acc_lo = 0u, a_acc_hi = 0u;
                    {
                        const uint32_t scan_groups = chunk_elems >> 3;
                        const T *asp = cache_A;
                        for (uint32_t i = 0; i < scan_groups; i++)
                        {
                            PRESCAN_OR8(a_acc_lo, a_acc_hi, asp);
                            asp += 8;
                        }
                        for (uint32_t i = scan_groups << 3; i < chunk_elems; i++)
                        {
                            a_acc_lo |= cache_A[i];
                        }
                    }
                    const uint32_t use_slow_path =
                        ((a_acc_lo | a_acc_hi) & 0xFFFF0000u) | b_chunk_high;

                    const T *ap = cache_A;
                    const T *bp = cache_B;
                    uint32_t sum_lo = 0, sum_mid = 0, sum_hi = 0;

                    if (__builtin_expect(use_slow_path != 0u, 0))
                    {
                        uint32_t groups8 = chunk_elems >> 3;
                        while (groups8 != 0u)
                        {
                            ACCUM_FERMAT_PRODUCT(sum_lo, sum_mid, sum_hi, ap[0], bp[0]);
                            ACCUM_FERMAT_PRODUCT(sum_lo, sum_mid, sum_hi, ap[1], bp[1]);
                            ACCUM_FERMAT_PRODUCT(sum_lo, sum_mid, sum_hi, ap[2], bp[2]);
                            ACCUM_FERMAT_PRODUCT(sum_lo, sum_mid, sum_hi, ap[3], bp[3]);
                            ACCUM_FERMAT_PRODUCT(sum_lo, sum_mid, sum_hi, ap[4], bp[4]);
                            ACCUM_FERMAT_PRODUCT(sum_lo, sum_mid, sum_hi, ap[5], bp[5]);
                            ACCUM_FERMAT_PRODUCT(sum_lo, sum_mid, sum_hi, ap[6], bp[6]);
                            ACCUM_FERMAT_PRODUCT(sum_lo, sum_mid, sum_hi, ap[7], bp[7]);
                            ap += 8;
                            bp += 8;
                            --groups8;
                        }

                        for (uint32_t tail = chunk_elems & 7u; tail != 0u; --tail)
                        {
                            ACCUM_FERMAT_PRODUCT(sum_lo, sum_mid, sum_hi, *ap, *bp);
                            ++ap;
                            ++bp;
                        }
                    }
                    else
                    {
                        uint32_t groups8 = chunk_elems >> 3;
                        while (groups8 != 0u)
                        {
                            ACCUM_FERMAT_PRODUCT_FAST(sum_lo, sum_mid, sum_hi, ap[0], bp[0]);
                            ACCUM_FERMAT_PRODUCT_FAST(sum_lo, sum_mid, sum_hi, ap[1], bp[1]);
                            ACCUM_FERMAT_PRODUCT_FAST(sum_lo, sum_mid, sum_hi, ap[2], bp[2]);
                            ACCUM_FERMAT_PRODUCT_FAST(sum_lo, sum_mid, sum_hi, ap[3], bp[3]);
                            ACCUM_FERMAT_PRODUCT_FAST(sum_lo, sum_mid, sum_hi, ap[4], bp[4]);
                            ACCUM_FERMAT_PRODUCT_FAST(sum_lo, sum_mid, sum_hi, ap[5], bp[5]);
                            ACCUM_FERMAT_PRODUCT_FAST(sum_lo, sum_mid, sum_hi, ap[6], bp[6]);
                            ACCUM_FERMAT_PRODUCT_FAST(sum_lo, sum_mid, sum_hi, ap[7], bp[7]);
                            ap += 8;
                            bp += 8;
                            --groups8;
                        }

                        for (uint32_t tail = chunk_elems & 7u; tail != 0u; --tail)
                        {
                            ACCUM_FERMAT_PRODUCT_FAST(sum_lo, sum_mid, sum_hi, *ap, *bp);
                            ++ap;
                            ++bp;
                        }
                    }

                    sum_lo += (sum_mid & 0xFFu) << 8;
                    sum_hi += sum_mid >> 8;
                    acc32[r] = fermat_add(acc32[r],
                                          fermat_reduce_diff(sum_lo, sum_hi));
                }
            }

            mram_write(acc32, (__mram_ptr void *)(block_C_base + (base_row << T_BYTES_LOG2)), tile_packets * 8u);
        }

        cur_pkt += tile_packets;
        work_remaining -= tile_packets;
        if (cur_pkt >= total_output_packets)
        {
            cur_pkt = 0u;
            cur_blk++;
            block_A_base += matrix_block_bytes;
            block_B_base += vector_block_bytes;
            block_C_base += output_block_bytes;
        }
    }

    return 0;
}
