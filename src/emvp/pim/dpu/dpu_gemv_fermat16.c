/*
 * Fermat GEMV (p = 65537) with the matrix stored as uint16 in MRAM.
 *
 * Same computation and output as dpu_gemv_fermat.c, but every matrix value is
 * stored in 16 bits. The host stores the rare value 65536 (~1 in 65537) as 0
 * and corrects those entries after the kernel (65536 = -1 mod p, so the
 * missing contribution is -q[col]; see pim_accelerator.cpp). Hence:
 *   - half the MRAM footprint and half the MRAM->WRAM bytes for the matrix;
 *   - 64-bit loads bring 4 matrix values; the byte-select multiplies only
 *     read bits 0..15, so the upper value of each 32-bit half needs one shift;
 *   - no per-row high-bit prescan of the matrix (it cannot hold 65536).
 * The query (B) and results (C) stay uint32: B may contain 65536.
 *
 * MRAM layout:
 *   A: [nr_blocks][max_rows][n_size_pad] uint16   (n_size_pad % 4 == 0)
 *   B: [nr_blocks][n_size_pad]           uint32
 *   C: [nr_blocks][max_rows]             uint32
 */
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

#define FERMAT_P 65537u


static inline uint32_t div_ceil_u32(uint32_t num, uint32_t den)
{
    return (num + den - 1u) / den;
}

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

/* a < 65536 always; b may be 65536 (= -1 mod p), then a*b = -a. */
#define ACCUM_GUARDED(sum_lo, sum_mid, sum_hi, aval, bval)            \
    do                                                                \
    {                                                                 \
        const uint32_t a_ = (aval) & 0xFFFFu;                         \
        const uint32_t b_ = (bval);                                   \
        if (__builtin_expect(b_ >> 16, 0))                            \
        {                                                             \
            (sum_lo) += FERMAT_P - a_;                                \
        }                                                             \
        else                                                          \
        {                                                             \
            uint32_t p00_, p01_, p10_, p11_;                          \
            __asm__("mul_ul_ul %0, %1, %2" : "=&r"(p00_) : "r"(a_), "r"(b_)); \
            __asm__("mul_ul_uh %0, %1, %2" : "=&r"(p01_) : "r"(a_), "r"(b_)); \
            __asm__("mul_uh_ul %0, %1, %2" : "=&r"(p10_) : "r"(a_), "r"(b_)); \
            __asm__("mul_uh_uh %0, %1, %2" : "=&r"(p11_) : "r"(a_), "r"(b_)); \
            (sum_lo) += p00_;                                         \
            (sum_mid) += p01_ + p10_;                                 \
            (sum_hi) += p11_;                                         \
        }                                                             \
    } while (0)

/* Byte-select multiplies read only bits 0..15 of `aval`, so a register that
 * holds two packed uint16 values can be passed as is for the low one. */
#define ACCUM_FAST(sum_lo, sum_mid, sum_hi, aval, bval)               \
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

    if (nr_blocks == 0u || n_size == 0u || n_size_pad < n_size ||
        (n_size_pad & 3u) != 0u || modulus != FERMAT_P)
    {
        return 0;
    }

    /* Same column chunk as the uint32 kernel (BLOCK_SIZE bytes of B), so the
     * comparison isolates the storage width. */
    const uint32_t elems_per_cache = BLOCK_SIZE >> 2;
    const uint32_t out_elems_per_write = 2u;            /* 8-byte C packets */
    const uint32_t rows_per_tile_max = PACKETS_PER_TILE * out_elems_per_write;
    const uint32_t row_stride_A = n_size_pad << 1;      /* bytes */

    const uint32_t matrix_block_bytes = max_rows * row_stride_A;
    const uint32_t matrix_bytes = nr_blocks * matrix_block_bytes;
    const uint32_t vector_block_bytes = n_size_pad << 2;
    const uint32_t vector_bytes = nr_blocks * vector_block_bytes;
    const uint32_t output_block_bytes = max_rows << 2;

    const uint32_t mram_base_addr_A = (uint32_t)DPU_MRAM_HEAP_POINTER;
    const uint32_t mram_base_addr_B = mram_base_addr_A + matrix_bytes;
    const uint32_t mram_base_addr_C = mram_base_addr_B + vector_bytes;

    /* Room for two row chunks: rows are processed in pairs (see below). */
    uint16_t *cache_A = (uint16_t *)mem_alloc(BLOCK_SIZE);
    uint32_t *cache_B = (uint32_t *)mem_alloc(BLOCK_SIZE);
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
    const uint32_t work_packets_per_tasklet = div_ceil_u32(total_work_packets, NR_TASKLETS);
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
            const uint32_t base_row_addr = block_A_base + base_row * row_stride_A;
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
                /* Multiple of 4 values: 8-byte aligned reads for A and B. The
                 * padded columns exist because n_size_pad % 4 == 0. */
                const uint32_t read_elems = (chunk_elems + 3u) & ~3u;
                const uint32_t read_bytes_A = read_elems << 1;
                const uint32_t read_bytes_B = read_elems << 2;

                mram_read((__mram_ptr void const *)(block_B_base + (col << 2)), cache_B, read_bytes_B);

                /* B may contain 65536: one prescan per chunk picks the guarded
                 * path only when needed (rare). */
                uint32_t b_acc_lo = 0u, b_acc_hi = 0u;
                {
                    const uint32_t scan_groups = chunk_elems >> 3;
                    const uint32_t *bsp = cache_B;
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
                const uint32_t b_has_high = (b_acc_lo | b_acc_hi) & 0xFFFF0000u;

                uint32_t cur_row_addr = base_row_addr + (col << 1);
                uint32_t r = 0;

                /* Two rows at a time: each query value is loaded once and used
                 * for both rows (6 accumulators). When the chunk covers whole
                 * rows, the two rows are adjacent in MRAM: one DMA. */
                if (__builtin_expect(b_has_high == 0u, 1))
                {
                    uint16_t *cache_A1 = cache_A + read_elems;
                    const int whole_rows = (read_elems == n_size_pad);
                    for (; r + 1u < valid_tile_rows; r += 2u)
                    {
                        if (whole_rows)
                        {
                            mram_read((__mram_ptr void const *)cur_row_addr, cache_A, read_bytes_A << 1);
                        }
                        else
                        {
                            mram_read((__mram_ptr void const *)cur_row_addr, cache_A, read_bytes_A);
                            mram_read((__mram_ptr void const *)(cur_row_addr + row_stride_A), cache_A1, read_bytes_A);
                        }
                        cur_row_addr += row_stride_A << 1;

                        const uint64_t *a0p = (const uint64_t *)cache_A;
                        const uint64_t *a1p = (const uint64_t *)cache_A1;
                        const uint32_t *bp = cache_B;
                        uint32_t lo0 = 0, mid0 = 0, hi0 = 0;
                        uint32_t lo1 = 0, mid1 = 0, hi1 = 0;
                        uint32_t groups4 = chunk_elems >> 2;
                        while (groups4 != 0u)
                        {
                            const uint64_t v0 = *a0p++;
                            const uint64_t v1 = *a1p++;
                            const uint32_t x0 = (uint32_t)v0, y0 = (uint32_t)(v0 >> 32);
                            const uint32_t x1 = (uint32_t)v1, y1 = (uint32_t)(v1 >> 32);
                            uint32_t q = bp[0];
                            ACCUM_FAST(lo0, mid0, hi0, x0, q);
                            ACCUM_FAST(lo1, mid1, hi1, x1, q);
                            q = bp[1];
                            ACCUM_FAST(lo0, mid0, hi0, x0 >> 16, q);
                            ACCUM_FAST(lo1, mid1, hi1, x1 >> 16, q);
                            q = bp[2];
                            ACCUM_FAST(lo0, mid0, hi0, y0, q);
                            ACCUM_FAST(lo1, mid1, hi1, y1, q);
                            q = bp[3];
                            ACCUM_FAST(lo0, mid0, hi0, y0 >> 16, q);
                            ACCUM_FAST(lo1, mid1, hi1, y1 >> 16, q);
                            bp += 4;
                            --groups4;
                        }
                        for (uint32_t i = chunk_elems & ~3u; i < chunk_elems; i++)
                        {
                            const uint32_t q = cache_B[i];
                            ACCUM_FAST(lo0, mid0, hi0, cache_A[i], q);
                            ACCUM_FAST(lo1, mid1, hi1, cache_A1[i], q);
                        }
                        lo0 += (mid0 & 0xFFu) << 8;
                        hi0 += mid0 >> 8;
                        lo1 += (mid1 & 0xFFu) << 8;
                        hi1 += mid1 >> 8;
                        acc32[r] = fermat_add(acc32[r], fermat_reduce_diff(lo0, hi0));
                        acc32[r + 1u] = fermat_add(acc32[r + 1u], fermat_reduce_diff(lo1, hi1));
                    }
                }

                /* Remaining rows one at a time (odd count, or a query chunk
                 * containing 65536, which needs the guarded multiply). */
                for (; r < valid_tile_rows; r++)
                {
                    mram_read((__mram_ptr void const *)cur_row_addr, cache_A, read_bytes_A);
                    cur_row_addr += row_stride_A;

                    const uint64_t *ap = (const uint64_t *)cache_A;
                    const uint32_t *bp = cache_B;
                    uint32_t sum_lo = 0, sum_mid = 0, sum_hi = 0;
                    uint32_t groups4 = chunk_elems >> 2;

                    if (__builtin_expect(b_has_high != 0u, 0))
                    {
                        while (groups4 != 0u)
                        {
                            const uint64_t v = *ap++;
                            const uint32_t lo = (uint32_t)v;
                            const uint32_t hi = (uint32_t)(v >> 32);
                            ACCUM_GUARDED(sum_lo, sum_mid, sum_hi, lo, bp[0]);
                            ACCUM_GUARDED(sum_lo, sum_mid, sum_hi, lo >> 16, bp[1]);
                            ACCUM_GUARDED(sum_lo, sum_mid, sum_hi, hi, bp[2]);
                            ACCUM_GUARDED(sum_lo, sum_mid, sum_hi, hi >> 16, bp[3]);
                            bp += 4;
                            --groups4;
                        }
                        for (uint32_t i = chunk_elems & ~3u; i < chunk_elems; i++)
                        {
                            ACCUM_GUARDED(sum_lo, sum_mid, sum_hi, cache_A[i], cache_B[i]);
                        }
                    }
                    else
                    {
                        /* Two 64-bit loads = 8 values per iteration. */
                        uint32_t groups8 = groups4 >> 1;
                        while (groups8 != 0u)
                        {
                            const uint64_t v0 = ap[0];
                            const uint64_t v1 = ap[1];
                            const uint32_t l0 = (uint32_t)v0, h0 = (uint32_t)(v0 >> 32);
                            const uint32_t l1 = (uint32_t)v1, h1 = (uint32_t)(v1 >> 32);
                            ACCUM_FAST(sum_lo, sum_mid, sum_hi, l0, bp[0]);
                            ACCUM_FAST(sum_lo, sum_mid, sum_hi, l0 >> 16, bp[1]);
                            ACCUM_FAST(sum_lo, sum_mid, sum_hi, h0, bp[2]);
                            ACCUM_FAST(sum_lo, sum_mid, sum_hi, h0 >> 16, bp[3]);
                            ACCUM_FAST(sum_lo, sum_mid, sum_hi, l1, bp[4]);
                            ACCUM_FAST(sum_lo, sum_mid, sum_hi, l1 >> 16, bp[5]);
                            ACCUM_FAST(sum_lo, sum_mid, sum_hi, h1, bp[6]);
                            ACCUM_FAST(sum_lo, sum_mid, sum_hi, h1 >> 16, bp[7]);
                            ap += 2;
                            bp += 8;
                            --groups8;
                        }
                        for (uint32_t i = (chunk_elems >> 3) << 3; i < chunk_elems; i++)
                        {
                            ACCUM_FAST(sum_lo, sum_mid, sum_hi, cache_A[i], cache_B[i]);
                        }
                    }

                    sum_lo += (sum_mid & 0xFFu) << 8;
                    sum_hi += sum_mid >> 8;
                    acc32[r] = fermat_add(acc32[r], fermat_reduce_diff(sum_lo, sum_hi));
                }
            }

            mram_write(acc32, (__mram_ptr void *)(block_C_base + (base_row << 2)), tile_packets * 8u);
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
