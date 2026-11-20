/*
 * Batched Fermat GEMV (p = 65537), matrix stored as uint16 (as
 * dpu_gemv_fermat16.c): BATCH_SIZE queries per launch, each answered exactly
 * as by the single-query kernel.
 *
 * Batching only pays where a value already in a register can be reused: the
 * inner loop computes a 1-row x 2-query tile, so each matrix value (and its
 * shift) serves two queries. Queries are stored in interleaved pairs, so one
 * 64-bit load brings both queries' values of a column. Per 8 columns: 2
 * matrix loads, 4 shifts, 8 query-pair loads for 16 multiply-adds; the 4
 * byte-multiplies and 4 adds per multiply-add stay. (A 2-row x 2-query tile
 * needs more registers than a DPU tasklet has and spills: slower.)
 * Odd batches use a single-query path for the final query, skipping the
 * padded partner while preserving the interleaved MRAM layout.
 *
 * Two accumulators per (row, query): with a = al + 256 ah, b = bl + 256 bh and
 * 65536 = -1 mod p, a*b = al*bl - ah*bh + 256 (al*bh + ah*bl) mod p, so
 *   base += al*bl - ah*bh   (signed)      mid += al*bh + ah*bl
 * and the chunk total is base + 256 (mid & 0xFF) - (mid >> 8) (mod p). Per
 * column |base| grows by at most 65535 (a guarded 65536 query value adds -a)
 * and mid by at most 2 * 255^2, so over a chunk of at most 256 columns
 * |base| <= 16776960 and mid < 2^25: 32-bit sums cannot overflow, and the
 * chunk total stays above -256 p (add_chunk adds 256 p before reducing).
 *
 * Query values may be 65536 (the matrix cannot: see dpu_gemv_fermat16.c): a
 * query pair whose chunk contains one takes a guarded per-row, per-query path.
 *
 * MRAM layout (per DPU), nq = BATCH_SIZE, pairs = ceil(nq / 2):
 *   A: [nr_blocks][max_rows][n_size_pad]     uint16  (n_size_pad % 4 == 0)
 *   B: [pairs][nr_blocks][n_size_pad][2]     uint32  (odd nq: zero last query)
 *   C: [nq][nr_blocks][max_rows]             uint32
 */
#include <stdint.h>

#include <alloc.h>
#include <barrier.h>
#include <defs.h>
#include <mram.h>
#include <built_ins.h>
#include "common.h"

__host dpu_arguments_t DPU_INPUT_ARGUMENTS;
__host uint32_t BATCH_SIZE;

BARRIER_INIT(global_barrier, NR_TASKLETS);

#ifndef MAX_BATCH
#define MAX_BATCH 8u
#endif
/* Per-tasklet WRAM budgets (bytes): query chunk and output accumulators. */
#define B_CACHE_BYTES 2048u
#define ACC_BYTES 1024u

#define FERMAT_P 65537u

static inline uint32_t div_ceil_u32(uint32_t num, uint32_t den)
{
    return (num + den - 1u) / den;
}

static inline uint32_t fermat_reduce(uint32_t x)
{
    const uint32_t lo = x & 0xFFFFu;
    const uint32_t hi = x >> 16;
    uint32_t r = lo - hi;
    r += (-(uint32_t)(lo < hi)) & FERMAT_P;
    return r;
}

/* Add the previous residue before folding, avoiding a second modular
 * correction after the chunk reduction. For acc < p and chunk <= 256,
 * t > -256 p and 0 <= t + 256 p + acc < 2^26, so the 32-bit fold is safe. */
static inline uint32_t add_chunk(uint32_t acc, int32_t base, uint32_t mid)
{
    const int32_t t = base + (int32_t)((mid & 0xFFu) << 8) - (int32_t)(mid >> 8);
    return fermat_reduce((uint32_t)(t + (int32_t)(256u * FERMAT_P)) + acc);
}

/* base += al*bl - ah*bh; mid += al*bh + ah*bl (byte-select multiplies read
 * bits 0..15 only, so a register holding two packed uint16 values is passed
 * as is for the low one). */
#define MAC2(base, mid, aval, bval)                                      \
    do                                                                   \
    {                                                                    \
        const uint32_t a_ = (aval);                                      \
        const uint32_t b_ = (bval);                                      \
        uint32_t p00_, p01_, p10_, p11_;                                 \
        __asm__("mul_ul_ul %0, %1, %2" : "=&r"(p00_) : "r"(a_), "r"(b_)); \
        __asm__("mul_ul_uh %0, %1, %2" : "=&r"(p01_) : "r"(a_), "r"(b_)); \
        __asm__("mul_uh_ul %0, %1, %2" : "=&r"(p10_) : "r"(a_), "r"(b_)); \
        __asm__("mul_uh_uh %0, %1, %2" : "=&r"(p11_) : "r"(a_), "r"(b_)); \
        (base) += (int32_t)p00_;                                         \
        (base) -= (int32_t)p11_;                                         \
        (mid) += p01_;                                                   \
        (mid) += p10_;                                                   \
        /* keep the sums in registers, in order (as dpu_gemv_fermat16.c) */ \
        __asm__ volatile("" : "+r"(base), "+r"(mid));                    \
    } while (0)

/* As MAC2, for a query value that may be 65536 (= -1 mod p: a*b = -a). */
#define MAC2_GUARDED(base, mid, aval, bval)                              \
    do                                                                   \
    {                                                                    \
        const uint32_t ag_ = (aval) & 0xFFFFu;                           \
        const uint32_t bg_ = (bval);                                     \
        if (__builtin_expect(bg_ >> 16, 0))                              \
        {                                                                \
            (base) -= (int32_t)ag_;                                      \
        }                                                                \
        else                                                             \
        {                                                                \
            MAC2(base, mid, ag_, bg_);                                   \
        }                                                                \
    } while (0)

/* The final query of an odd batch occupies only the low word of each
 * interleaved pair. Keep that layout, but skip all work for the padded query,
 * including the guarded path and the column tail. */
static inline uint32_t add_single_query_chunk(uint32_t acc, const uint16_t *a,
                                             const uint64_t *q, uint32_t chunk,
                                             uint32_t high)
{
    int32_t base = 0;
    uint32_t mid = 0;
    if (__builtin_expect(high == 0u, 1))
    {
        if (chunk >> 3)
        {
            /* 8 columns / 8 MACs: 81 instructions, no register-bank replays.
             * r0/r2: base/mid; r4/r5: matrix/query pointers; r6: groups left;
             * d12: matrix columns 0/1 in r13, columns 2/3 in r12.
             * Load each query into the bank opposite its matrix word (r8 for
             * r13, r9 for r12). Products in r11 bypass into the even sums.
             * Query words are 8 bytes apart; the padded word is never loaded. */
            register int32_t sum_base __asm__("r0") = base;
            register uint32_t sum_mid __asm__("r2") = mid;
            register const uint16_t *ap __asm__("r4") = a;
            register const uint64_t *qp __asm__("r5") = q;
            register uint32_t groups8 __asm__("r6") = chunk >> 3;
            __asm__ volatile(
                ".Lbatch_single_mac_%=:\n\t"
                "ld d12, r4, 0\n\t"
                "lw r8, r5, 0\n\t"
                "mul_ul_ul r11, r13, r8\n\t"
                "add r0, r0, r11\n\t"
                "mul_ul_uh r11, r13, r8\n\t"
                "add r2, r2, r11\n\t"
                "mul_uh_ul r11, r13, r8\n\t"
                "add r2, r2, r11\n\t"
                "mul_uh_uh r11, r13, r8\n\t"
                "sub r0, r0, r11\n\t"

                "lsr r13, r13, 16\n\t"
                "lw r8, r5, 8\n\t"
                "mul_ul_ul r11, r13, r8\n\t"
                "add r0, r0, r11\n\t"
                "mul_ul_uh r11, r13, r8\n\t"
                "add r2, r2, r11\n\t"
                "mul_uh_ul r11, r13, r8\n\t"
                "add r2, r2, r11\n\t"
                "mul_uh_uh r11, r13, r8\n\t"
                "sub r0, r0, r11\n\t"

                "lw r9, r5, 16\n\t"
                "mul_ul_ul r11, r12, r9\n\t"
                "add r0, r0, r11\n\t"
                "mul_ul_uh r11, r12, r9\n\t"
                "add r2, r2, r11\n\t"
                "mul_uh_ul r11, r12, r9\n\t"
                "add r2, r2, r11\n\t"
                "mul_uh_uh r11, r12, r9\n\t"
                "sub r0, r0, r11\n\t"

                "lsr r12, r12, 16\n\t"
                "lw r9, r5, 24\n\t"
                "mul_ul_ul r11, r12, r9\n\t"
                "add r0, r0, r11\n\t"
                "mul_ul_uh r11, r12, r9\n\t"
                "add r2, r2, r11\n\t"
                "mul_uh_ul r11, r12, r9\n\t"
                "add r2, r2, r11\n\t"
                "mul_uh_uh r11, r12, r9\n\t"
                "sub r0, r0, r11\n\t"

                "ld d12, r4, 8\n\t"
                "lw r8, r5, 32\n\t"
                "mul_ul_ul r11, r13, r8\n\t"
                "add r0, r0, r11\n\t"
                "mul_ul_uh r11, r13, r8\n\t"
                "add r2, r2, r11\n\t"
                "mul_uh_ul r11, r13, r8\n\t"
                "add r2, r2, r11\n\t"
                "mul_uh_uh r11, r13, r8\n\t"
                "sub r0, r0, r11\n\t"

                "lsr r13, r13, 16\n\t"
                "lw r8, r5, 40\n\t"
                "mul_ul_ul r11, r13, r8\n\t"
                "add r0, r0, r11\n\t"
                "mul_ul_uh r11, r13, r8\n\t"
                "add r2, r2, r11\n\t"
                "mul_uh_ul r11, r13, r8\n\t"
                "add r2, r2, r11\n\t"
                "mul_uh_uh r11, r13, r8\n\t"
                "sub r0, r0, r11\n\t"

                "lw r9, r5, 48\n\t"
                "mul_ul_ul r11, r12, r9\n\t"
                "add r0, r0, r11\n\t"
                "mul_ul_uh r11, r12, r9\n\t"
                "add r2, r2, r11\n\t"
                "mul_uh_ul r11, r12, r9\n\t"
                "add r2, r2, r11\n\t"
                "mul_uh_uh r11, r12, r9\n\t"
                "sub r0, r0, r11\n\t"

                "lsr r12, r12, 16\n\t"
                "lw r9, r5, 56\n\t"
                "mul_ul_ul r11, r12, r9\n\t"
                "add r0, r0, r11\n\t"
                "mul_ul_uh r11, r12, r9\n\t"
                "add r2, r2, r11\n\t"
                "mul_uh_ul r11, r12, r9\n\t"
                "add r2, r2, r11\n\t"
                "mul_uh_uh r11, r12, r9\n\t"
                "sub r0, r0, r11\n\t"
                "add r4, r4, 16\n\t"
                "add r5, r5, 64\n\t"
                "add r6, r6, -1, nz, .Lbatch_single_mac_%=\n\t"
                : "+&r"(sum_base), "+&r"(sum_mid), "+&r"(ap), "+&r"(qp),
                  "+&r"(groups8)
                :
                : "r8", "r9", "r11", "r12", "r13", "memory");
            base = sum_base;
            mid = sum_mid;
        }
        for (uint32_t i = chunk & ~7u; i < chunk; i++)
        {
            MAC2(base, mid, a[i], (uint32_t)q[i]);
        }
    }
    else
    {
        for (uint32_t i = 0; i < chunk; i++)
        {
            MAC2_GUARDED(base, mid, a[i], (uint32_t)q[i]);
        }
    }
    return add_chunk(acc, base, mid);
}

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
    const uint32_t nq = BATCH_SIZE;

    if (nr_blocks == 0u || n_size == 0u || n_size_pad < n_size ||
        (n_size_pad & 3u) != 0u || modulus != FERMAT_P || nq == 0u ||
        nq > MAX_BATCH)
    {
        return 0;
    }
    const uint32_t pairs = (nq + 1u) >> 1;

    /* Column chunk: the query chunks of every pair must fit B_CACHE_BYTES
     * (8 bytes per pair and column); multiple of 4, at most 256 (overflow
     * bound above). Rows per tile: the nq accumulators fit ACC_BYTES. */
    uint32_t chunk_max = B_CACHE_BYTES / (8u * pairs);
    if (chunk_max > 256u)
    {
        chunk_max = 256u;
    }
    chunk_max &= ~3u;
    uint32_t tile_rows_max = (ACC_BYTES / (4u * nq)) & ~1u;
    if (tile_rows_max < 2u)
    {
        tile_rows_max = 2u;
    }

    const uint32_t row_stride_A = n_size_pad << 1; /* bytes */
    const uint32_t matrix_block_bytes = max_rows * row_stride_A;
    const uint32_t matrix_bytes = nr_blocks * matrix_block_bytes;
    const uint32_t pair_block_bytes = n_size_pad << 3; /* one block of a pair */
    const uint32_t pair_bytes = nr_blocks * pair_block_bytes;
    const uint32_t output_block_bytes = max_rows << 2;
    const uint32_t output_query_bytes = nr_blocks * output_block_bytes;

    const uint32_t mram_A = (uint32_t)DPU_MRAM_HEAP_POINTER;
    const uint32_t mram_B = mram_A + matrix_bytes;
    const uint32_t mram_C = mram_B + pairs * pair_bytes;

    uint16_t *cache_A = (uint16_t *)mem_alloc(256u * sizeof(uint16_t));
    uint64_t *cache_B = (uint64_t *)mem_alloc(B_CACHE_BYTES);
    uint32_t *acc = (uint32_t *)mem_alloc(ACC_BYTES);
    if (cache_A == NULL || cache_B == NULL || acc == NULL)
    {
        return 0;
    }

    /* Work items: (block, 2-row packet), split evenly over the tasklets. */
    const uint32_t packets_per_block = div_ceil_u32(nr_rows, 2u);
    if (packets_per_block == 0u)
    {
        return 0;
    }
    const uint32_t total_packets = nr_blocks * packets_per_block;
    const uint32_t per_tasklet = div_ceil_u32(total_packets, NR_TASKLETS);
    const uint32_t work_start = tasklet_id * per_tasklet;
    const uint32_t work_end =
        (work_start + per_tasklet > total_packets) ? total_packets : work_start + per_tasklet;
    if (work_start >= work_end)
    {
        return 0;
    }

    uint32_t cur_blk = work_start / packets_per_block;
    uint32_t cur_pkt = work_start - cur_blk * packets_per_block;
    uint32_t remaining = work_end - work_start;
    const uint32_t tile_packets_max = tile_rows_max >> 1;

    while (remaining > 0u)
    {
        uint32_t tile_packets = tile_packets_max;
        if (tile_packets > packets_per_block - cur_pkt)
        {
            tile_packets = packets_per_block - cur_pkt;
        }
        if (tile_packets > remaining)
        {
            tile_packets = remaining;
        }
        const uint32_t base_row = cur_pkt << 1;
        const uint32_t tile_rows = tile_packets << 1;
        const uint32_t valid_rows =
            (base_row + tile_rows > nr_rows) ? (nr_rows - base_row) : tile_rows;
        const uint32_t block_A = mram_A + cur_blk * matrix_block_bytes;

        /* acc[q * tile_rows + r] */
        for (uint32_t i = 0; i < nq * tile_rows; i++)
        {
            acc[i] = 0u;
        }

        for (uint32_t col = 0; col < n_size; col += chunk_max)
        {
            const uint32_t chunk = (n_size - col > chunk_max) ? chunk_max : n_size - col;
            const uint32_t read_elems = (chunk + 3u) & ~3u; /* padded columns are zero */

            /* The pairs' query chunks: pair k at cache_B + k * read_elems. */
            uint32_t pair_high = 0u; /* bit k: pair k's chunk holds a 65536 */
            for (uint32_t k = 0; k < pairs; k++)
            {
                uint64_t *dst = cache_B + k * read_elems;
                mram_read((__mram_ptr void const *)(mram_B + k * pair_bytes +
                                                    cur_blk * pair_block_bytes + (col << 3)),
                          dst, read_elems << 3);
                uint32_t any = 0u;
                const uint32_t *w = (const uint32_t *)dst;
                for (uint32_t i = 0; i < (chunk << 1); i++)
                {
                    any |= w[i];
                }
                if (any & 0xFFFF0000u)
                {
                    pair_high |= 1u << k;
                }
            }

            uint32_t row_addr = block_A + base_row * row_stride_A + (col << 1);
            for (uint32_t r = 0; r < valid_rows; r++)
            {
                mram_read((__mram_ptr void const *)row_addr, cache_A, read_elems << 1);
                row_addr += row_stride_A;

                /* Running pointers: a multiply is a library call on a DPU. */
                const uint64_t *qbase = cache_B;
                uint32_t *a0 = acc + r;
                for (uint32_t k = 0; k < pairs; k++, qbase += read_elems, a0 += tile_rows << 1)
                {
                    const uint32_t q0 = k << 1;
                    if (q0 + 1u == nq)
                    {
                        *a0 = add_single_query_chunk(
                            *a0, cache_A, qbase, chunk, (pair_high >> k) & 1u);
                        continue;
                    }
                    int32_t b0 = 0, b1 = 0; /* query q0, q0 + 1 */
                    uint32_t m0 = 0, m1 = 0;
                    const uint64_t *qp = qbase;

                    if (__builtin_expect(((pair_high >> k) & 1u) == 0u, 1))
                    {
                        /* 8 columns / 16 MACs: 145 instructions, no register-bank
                         * replays. Keep q0 sums odd and q1 sums even; each
                         * product uses the opposite bank from its sum. Start
                         * each column with the query opposite to the matrix
                         * register's bank, then alternate queries so a same-bank
                         * multiply follows an opposite-bank accumulator write.
                         * The add/sub immediately after a multiply bypasses its
                         * product. Loads, shifts and the loop edge also stay
                         * within two accesses per bank.
                         *
                         * r1/r3: b0/m0, r0/r2: b1/m1; r4/r5: matrix/query
                         * pointers; r6: groups left; d8: q0 in r9, q1 in r8;
                         * r11/r10: q1/q0 products; d12: columns 0/1 in r13,
                         * columns 2/3 in r12 (ld puts the low word in the odd
                         * register, the high word in the even register).
                         * The two-sum arithmetic and overflow bounds above are
                         * unchanged. The zero-group case goes straight to C's tail. */
                        if (chunk >> 3)
                        {
                            register int32_t base0 __asm__("r1") = b0;
                            register int32_t base1 __asm__("r0") = b1;
                            register uint32_t mid0 __asm__("r3") = m0;
                            register uint32_t mid1 __asm__("r2") = m1;
                            register const uint64_t *ap __asm__("r4") =
                                (const uint64_t *)cache_A;
                            register const uint64_t *pairp __asm__("r5") = qp;
                            register uint32_t groups8 __asm__("r6") = chunk >> 3;
                            __asm__ volatile(
                                ".Lbatch_mac_%=:\n\t"
                                "ld d12, r4, 0\n\t"
                                "ld d8, r5, 0\n\t"
                                "mul_ul_ul r11, r13, r8\n\t"
                                "add r0, r0, r11\n\t"
                                "mul_ul_ul r10, r13, r9\n\t"
                                "add r1, r1, r10\n\t"
                                "mul_ul_uh r11, r13, r8\n\t"
                                "add r2, r2, r11\n\t"
                                "mul_ul_uh r10, r13, r9\n\t"
                                "add r3, r3, r10\n\t"
                                "mul_uh_ul r11, r13, r8\n\t"
                                "add r2, r2, r11\n\t"
                                "mul_uh_ul r10, r13, r9\n\t"
                                "add r3, r3, r10\n\t"
                                "mul_uh_uh r11, r13, r8\n\t"
                                "sub r0, r0, r11\n\t"
                                "mul_uh_uh r10, r13, r9\n\t"
                                "sub r1, r1, r10\n\t"

                                "lsr r13, r13, 16\n\t"
                                "ld d8, r5, 8\n\t"
                                "mul_ul_ul r11, r13, r8\n\t"
                                "add r0, r0, r11\n\t"
                                "mul_ul_ul r10, r13, r9\n\t"
                                "add r1, r1, r10\n\t"
                                "mul_ul_uh r11, r13, r8\n\t"
                                "add r2, r2, r11\n\t"
                                "mul_ul_uh r10, r13, r9\n\t"
                                "add r3, r3, r10\n\t"
                                "mul_uh_ul r11, r13, r8\n\t"
                                "add r2, r2, r11\n\t"
                                "mul_uh_ul r10, r13, r9\n\t"
                                "add r3, r3, r10\n\t"
                                "mul_uh_uh r11, r13, r8\n\t"
                                "sub r0, r0, r11\n\t"
                                "mul_uh_uh r10, r13, r9\n\t"
                                "sub r1, r1, r10\n\t"

                                "ld d8, r5, 16\n\t"
                                "mul_ul_ul r10, r12, r9\n\t"
                                "add r1, r1, r10\n\t"
                                "mul_ul_ul r11, r12, r8\n\t"
                                "add r0, r0, r11\n\t"
                                "mul_ul_uh r10, r12, r9\n\t"
                                "add r3, r3, r10\n\t"
                                "mul_ul_uh r11, r12, r8\n\t"
                                "add r2, r2, r11\n\t"
                                "mul_uh_ul r10, r12, r9\n\t"
                                "add r3, r3, r10\n\t"
                                "mul_uh_ul r11, r12, r8\n\t"
                                "add r2, r2, r11\n\t"
                                "mul_uh_uh r10, r12, r9\n\t"
                                "sub r1, r1, r10\n\t"
                                "mul_uh_uh r11, r12, r8\n\t"
                                "sub r0, r0, r11\n\t"

                                "lsr r12, r12, 16\n\t"
                                "ld d8, r5, 24\n\t"
                                "mul_ul_ul r10, r12, r9\n\t"
                                "add r1, r1, r10\n\t"
                                "mul_ul_ul r11, r12, r8\n\t"
                                "add r0, r0, r11\n\t"
                                "mul_ul_uh r10, r12, r9\n\t"
                                "add r3, r3, r10\n\t"
                                "mul_ul_uh r11, r12, r8\n\t"
                                "add r2, r2, r11\n\t"
                                "mul_uh_ul r10, r12, r9\n\t"
                                "add r3, r3, r10\n\t"
                                "mul_uh_ul r11, r12, r8\n\t"
                                "add r2, r2, r11\n\t"
                                "mul_uh_uh r10, r12, r9\n\t"
                                "sub r1, r1, r10\n\t"
                                "mul_uh_uh r11, r12, r8\n\t"
                                "sub r0, r0, r11\n\t"

                                "ld d12, r4, 8\n\t"
                                "ld d8, r5, 32\n\t"
                                "mul_ul_ul r11, r13, r8\n\t"
                                "add r0, r0, r11\n\t"
                                "mul_ul_ul r10, r13, r9\n\t"
                                "add r1, r1, r10\n\t"
                                "mul_ul_uh r11, r13, r8\n\t"
                                "add r2, r2, r11\n\t"
                                "mul_ul_uh r10, r13, r9\n\t"
                                "add r3, r3, r10\n\t"
                                "mul_uh_ul r11, r13, r8\n\t"
                                "add r2, r2, r11\n\t"
                                "mul_uh_ul r10, r13, r9\n\t"
                                "add r3, r3, r10\n\t"
                                "mul_uh_uh r11, r13, r8\n\t"
                                "sub r0, r0, r11\n\t"
                                "mul_uh_uh r10, r13, r9\n\t"
                                "sub r1, r1, r10\n\t"

                                "lsr r13, r13, 16\n\t"
                                "ld d8, r5, 40\n\t"
                                "mul_ul_ul r11, r13, r8\n\t"
                                "add r0, r0, r11\n\t"
                                "mul_ul_ul r10, r13, r9\n\t"
                                "add r1, r1, r10\n\t"
                                "mul_ul_uh r11, r13, r8\n\t"
                                "add r2, r2, r11\n\t"
                                "mul_ul_uh r10, r13, r9\n\t"
                                "add r3, r3, r10\n\t"
                                "mul_uh_ul r11, r13, r8\n\t"
                                "add r2, r2, r11\n\t"
                                "mul_uh_ul r10, r13, r9\n\t"
                                "add r3, r3, r10\n\t"
                                "mul_uh_uh r11, r13, r8\n\t"
                                "sub r0, r0, r11\n\t"
                                "mul_uh_uh r10, r13, r9\n\t"
                                "sub r1, r1, r10\n\t"

                                "ld d8, r5, 48\n\t"
                                "mul_ul_ul r10, r12, r9\n\t"
                                "add r1, r1, r10\n\t"
                                "mul_ul_ul r11, r12, r8\n\t"
                                "add r0, r0, r11\n\t"
                                "mul_ul_uh r10, r12, r9\n\t"
                                "add r3, r3, r10\n\t"
                                "mul_ul_uh r11, r12, r8\n\t"
                                "add r2, r2, r11\n\t"
                                "mul_uh_ul r10, r12, r9\n\t"
                                "add r3, r3, r10\n\t"
                                "mul_uh_ul r11, r12, r8\n\t"
                                "add r2, r2, r11\n\t"
                                "mul_uh_uh r10, r12, r9\n\t"
                                "sub r1, r1, r10\n\t"
                                "mul_uh_uh r11, r12, r8\n\t"
                                "sub r0, r0, r11\n\t"

                                "lsr r12, r12, 16\n\t"
                                "ld d8, r5, 56\n\t"
                                "mul_ul_ul r10, r12, r9\n\t"
                                "add r1, r1, r10\n\t"
                                "mul_ul_ul r11, r12, r8\n\t"
                                "add r0, r0, r11\n\t"
                                "mul_ul_uh r10, r12, r9\n\t"
                                "add r3, r3, r10\n\t"
                                "mul_ul_uh r11, r12, r8\n\t"
                                "add r2, r2, r11\n\t"
                                "mul_uh_ul r10, r12, r9\n\t"
                                "add r3, r3, r10\n\t"
                                "mul_uh_ul r11, r12, r8\n\t"
                                "add r2, r2, r11\n\t"
                                "mul_uh_uh r10, r12, r9\n\t"
                                "sub r1, r1, r10\n\t"
                                "mul_uh_uh r11, r12, r8\n\t"
                                "sub r0, r0, r11\n\t"
                                "add r4, r4, 16\n\t"
                                "add r5, r5, 64\n\t"
                                "add r6, r6, -1, nz, .Lbatch_mac_%=\n\t"
                                : "+&r"(base0), "+&r"(base1), "+&r"(mid0),
                                  "+&r"(mid1), "+&r"(ap), "+&r"(pairp), "+&r"(groups8)
                                :
                                : "r9", "r8", "r11", "r10", "r13", "r12", "memory");
                            b0 = base0;
                            b1 = base1;
                            m0 = mid0;
                            m1 = mid1;
                        }
                        for (uint32_t i = chunk & ~7u; i < chunk; i++)
                        {
                            const uint64_t qq = qbase[i];
                            MAC2(b0, m0, cache_A[i], (uint32_t)qq);
                            MAC2(b1, m1, cache_A[i], (uint32_t)(qq >> 32));
                        }
                    }
                    else
                    {
                        for (uint32_t i = 0; i < chunk; i++)
                        {
                            const uint64_t qq = qp[i];
                            MAC2_GUARDED(b0, m0, cache_A[i], (uint32_t)qq);
                            MAC2_GUARDED(b1, m1, cache_A[i], (uint32_t)(qq >> 32));
                        }
                    }
                    *a0 = add_chunk(*a0, b0, m0);
                    if (q0 + 1u < nq)
                    {
                        a0[tile_rows] = add_chunk(a0[tile_rows], b1, m1);
                    }
                }
            }
        }

        /* Rows beyond nr_rows stay 0 (written as padding). */
        for (uint32_t q = 0; q < nq; q++)
        {
            mram_write(acc + q * tile_rows,
                       (__mram_ptr void *)(mram_C + q * output_query_bytes +
                                           cur_blk * output_block_bytes + (base_row << 2)),
                       tile_rows << 2);
        }

        cur_pkt += tile_packets;
        remaining -= tile_packets;
        if (cur_pkt >= packets_per_block)
        {
            cur_pkt = 0u;
            cur_blk++;
        }
    }

    return 0;
}
