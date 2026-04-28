#include <stdint.h>

#include <alloc.h>
#include <barrier.h>
#include <built_ins.h>
#include <defs.h>
#include <mram.h>

#include "common.h"

__host dpu_arguments_t DPU_INPUT_ARGUMENTS;
__host uint32_t DPU_BATCH_SIZE;

BARRIER_INIT(global_barrier, NR_TASKLETS);

#ifndef PACKETS_PER_TILE
#define PACKETS_PER_TILE 16u
#endif

/* Number of queries processed per matrix-row MRAM read.
 * Each sub-batch caches QQ B-vectors in WRAM so that a single A-row read
 * is reused across QQ dot products, cutting A-reads by ~QQ×.
 *
 * WRAM budget per tasklet with QQ=2, BLOCK_SIZE=1024, PACKETS_PER_TILE=16:
 *   cache_A: 1024  +  cache_B[2]: 2048  +  cache_C: 128  +  acc32: 256
 *   = 3456 bytes × 16 tasklets = 55296 bytes  (fits in 64 KB WRAM)
 */
#ifndef QQ
#define QQ 2u
#endif

#define T_BYTES_LOG2 2u

#define FERMAT_P 65537u
#define FERMAT_2P 131074u

static inline uint32_t div_ceil_u32(uint32_t num, uint32_t den) {
    return (num + den - 1u) / den;
}

/* 16×16 → 32-bit multiply using DPU byte-lane multiply instructions.
 * Keep this out of line: the DPU clang toolchain can miscompile the
 * byte-select builtins when this helper is inlined into the hot loop. */
static __attribute__((noinline)) uint32_t dpu_mul_u16_u16(uint32_t a16,
                                                          uint32_t b16) {
    uint32_t p00, p01, p10, p11;
    __builtin_mul_ul_ul_rrr(p00, a16, b16);
    __builtin_mul_ul_uh_rrr(p01, a16, b16);
    __builtin_mul_uh_ul_rrr(p10, a16, b16);
    __builtin_mul_uh_uh_rrr(p11, a16, b16);
    return p00 + ((p01 + p10) << 8) + (p11 << 16);
}

static inline uint32_t fermat_reduce(uint32_t x) {
    uint32_t lo = x & 0xFFFFu;
    uint32_t hi = x >> 16;
    uint32_t r = lo - hi;
    r += (-(uint32_t)(lo < hi)) & FERMAT_P;
    return r;
}

static inline uint32_t fermat_reduce64(uint32_t lo32, uint32_t hi32) {
    const uint32_t s0 = lo32 & 0xFFFFu;
    const uint32_t s1 = lo32 >> 16;
    const uint32_t s2 = hi32 & 0xFFFFu;
    const uint32_t s3 = hi32 >> 16;
    return fermat_reduce(s0 + s2 + FERMAT_2P - s1 - s3);
}

static inline uint32_t fermat_mul_highbit(uint32_t a, uint32_t b) {
    /* Inputs are reduced mod 65537, so the only value with bit 16 set is
     * 65536 == -1 mod p. */
    return (a >> 16) ? (FERMAT_P - b) : (FERMAT_P - a);
}

#define DPU_LOAD4_ADVANCE(ap, bp, a0, a1, a2, a3, b0, b1, b2, b3)           \
    __asm__ volatile(                                                        \
        "lw %2, %0, 0\n\t"                                                   \
        "lw %3, %0, 4\n\t"                                                   \
        "lw %4, %0, 8\n\t"                                                   \
        "lw %5, %0, 12\n\t"                                                  \
        "lw %6, %1, 0\n\t"                                                   \
        "lw %7, %1, 4\n\t"                                                   \
        "lw %8, %1, 8\n\t"                                                   \
        "lw %9, %1, 12\n\t"                                                  \
        "add %0, %0, 16\n\t"                                                 \
        "add %1, %1, 16"                                                     \
        : "+r"(ap), "+r"(bp),                                                \
          "=&r"(a0), "=&r"(a1), "=&r"(a2), "=&r"(a3),                        \
          "=&r"(b0), "=&r"(b1), "=&r"(b2), "=&r"(b3))

#define ACC64_ADD(lo, hi, val)                                               \
    __asm__ volatile("add %0, %0, %2\n\taddc %1, %1, 0"                      \
                     : "+r"(lo), "+r"(hi) : "r"(val))

#define ACCUM_DPU_MUL_U16_U16_64(acc_lo, acc_hi, a, b)                       \
    do {                                                                     \
        const uint32_t prod_ = dpu_mul_u16_u16((a), (b));                    \
        ACC64_ADD(acc_lo, acc_hi, prod_);                                    \
    } while (0)

#define ACCUM_FERMAT_PAIR64(acc_lo, acc_hi, av, bv)                          \
    do {                                                                     \
        const uint32_t a_ = (av);                                            \
        const uint32_t b_ = (bv);                                            \
        if (__builtin_expect((a_ | b_) >> 16, 0)) {                          \
            const uint32_t v_ = fermat_mul_highbit(a_, b_);                  \
            ACC64_ADD(acc_lo, acc_hi, v_);                                   \
        } else {                                                             \
            ACCUM_DPU_MUL_U16_U16_64(acc_lo, acc_hi, a_, b_);                \
        }                                                                    \
    } while (0)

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
    const uint32_t batch_size = DPU_BATCH_SIZE;

    if (batch_size == 0u || nr_blocks == 0u || n_size == 0u ||
        n_size_pad < n_size) {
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
    // B_batch: [batch_size][nr_blocks][n_size_pad]
    // C_batch: [batch_size][nr_blocks][max_rows]
    const uint32_t matrix_block_bytes = max_rows * row_stride;
    const uint32_t matrix_bytes = nr_blocks * matrix_block_bytes;
    const uint32_t vector_block_bytes = n_size_pad << T_BYTES_LOG2;
    const uint32_t vector_bytes_per_query = nr_blocks * vector_block_bytes;
    const uint32_t output_block_bytes = max_rows << T_BYTES_LOG2;
    const uint32_t output_bytes_per_query = nr_blocks * output_block_bytes;

    const uint32_t mram_base_addr_A = (uint32_t)DPU_MRAM_HEAP_POINTER;
    const uint32_t mram_base_addr_B = mram_base_addr_A + matrix_bytes;
    const uint32_t mram_base_addr_C = mram_base_addr_B + batch_size * vector_bytes_per_query;

    T *cache_A = (T *)mem_alloc(BLOCK_SIZE); // The database matrix is read in BLOCK_SIZE chunks of rows into this cache.
    T *cache_B[QQ]; // We read QQ query vectors into these caches, one per query, each in BLOCK_SIZE chunks of columns.
    uint32_t q;
    for (q = 0; q < QQ; ++q) {
        cache_B[q] = (T *)mem_alloc(BLOCK_SIZE);
    }
    T *cache_C = (T *)mem_alloc(PACKETS_PER_TILE * 8u); // 
    uint32_t *acc32 = (uint32_t *)mem_alloc(QQ * rows_per_tile_max * sizeof(uint32_t)); //

    const uint32_t total_output_packets = div_ceil_u32(nr_rows, out_elems_per_write);
    if (total_output_packets == 0u) {
        return 0;
    }

    const uint32_t total_work_packets = nr_blocks * total_output_packets;
    const uint32_t work_packets_per_tasklet = div_ceil_u32(total_work_packets, NR_TASKLETS);
    const uint32_t work_start = tasklet_id * work_packets_per_tasklet;
    const uint32_t work_end = (work_start + work_packets_per_tasklet > total_work_packets)
            ? total_work_packets
            : (work_start + work_packets_per_tasklet);

    if (work_start >= work_end) {
        return 0;
    }

    /* Pre-compute invariant starting state (same for every sub-batch). */
    const uint32_t init_cur_blk = work_start / total_output_packets;
    const uint32_t init_cur_pkt = work_start - init_cur_blk * total_output_packets;
    const uint32_t init_block_A_base = mram_base_addr_A + init_cur_blk * matrix_block_bytes;

    /* Process queries in sub-batches of QQ.
     * For each tile of rows × each column chunk:
     *   1. Read QQ B-vectors into cache_B[0..qq-1]  (one MRAM read each)
     *   2. For each row in the tile, read A ONCE into cache_A,
     *      then compute dot products against all QQ cached B-vectors.
     * This cuts A-reads by ~QQ× compared to the naive per-query loop. */
    for (uint32_t query_base = 0u; query_base < batch_size; query_base += QQ) {
        uint32_t qq = QQ;
        if (query_base + qq > batch_size) {
            qq = batch_size - query_base;
        }

        uint32_t cur_blk = init_cur_blk;
        uint32_t cur_pkt = init_cur_pkt;
        uint32_t work_remaining = work_end - work_start;

        uint32_t block_A_base = init_block_A_base;
        uint32_t block_B_base[QQ];
        uint32_t block_C_base[QQ];
        for (q = 0; q < qq; ++q) {
            block_B_base[q] = mram_base_addr_B + (query_base + q) * vector_bytes_per_query + cur_blk * vector_block_bytes;
            block_C_base[q] = mram_base_addr_C + (query_base + q) * output_bytes_per_query + cur_blk * output_block_bytes;
        }

        while (work_remaining > 0u) {
        uint32_t tile_packets = PACKETS_PER_TILE;
        const uint32_t remain_block = total_output_packets - cur_pkt;
        if (tile_packets > remain_block) {
            tile_packets = remain_block;
        }
        if (tile_packets > work_remaining) {
            tile_packets = work_remaining;
        }

        const uint32_t base_row = cur_pkt * out_elems_per_write;
        const uint32_t tile_rows = tile_packets * out_elems_per_write;

        /* Zero accumulators for all QQ queries.
         * Layout: acc32[q * rows_per_tile_max + r]. */
        for (q = 0; q < qq; ++q) {
            for (uint32_t r = 0; r < tile_rows; ++r) {
                acc32[q * rows_per_tile_max + r] = 0u;
            }
        }

        const uint32_t base_row_addr = block_A_base + base_row * row_stride;

        for (uint32_t col = 0; col < n_size; col += elems_per_cache) {
            const uint32_t remain = n_size - col;
            const uint32_t chunk_elems = (remain > elems_per_cache) ? elems_per_cache : remain;
            const uint32_t read_col = col;
            const uint32_t cache_offset = 0u;
            const uint32_t read_elems = (chunk_elems + 1u) & ~1u;
            const uint32_t read_col_bytes = read_col << T_BYTES_LOG2;
            const uint32_t read_bytes = read_elems << T_BYTES_LOG2;

            /* Read B-vectors for all queries in this sub-batch. */
            for (q = 0; q < qq; ++q) {
                mram_read((__mram_ptr void const *)(block_B_base[q] + read_col_bytes), cache_B[q], read_bytes);
            }

            uint32_t cur_row_addr = base_row_addr + read_col_bytes;
            for (uint32_t r = 0; r < tile_rows; ++r) {
                if (base_row + r >= nr_rows) {
                    break;
                }

                /* Read matrix row A ONCE — shared across all QQ queries. */
                mram_read((__mram_ptr void const *)cur_row_addr, cache_A, read_bytes);
                cur_row_addr += row_stride;

                const T *ap = cache_A + cache_offset;

                /* Compute dot product against each cached B-vector. */
                for (q = 0; q < qq; ++q) {
                    const T *ap_ptr = ap;
                    const T *bp_ptr = cache_B[q] + cache_offset;
                    uint32_t sum64_lo = 0u;
                    uint32_t sum64_hi = 0u;

                    uint32_t n4 = chunk_elems >> 2;
                    for (; n4 > 0u; --n4) {
                        uint32_t a0, a1, a2, a3, b0, b1, b2, b3;
                        DPU_LOAD4_ADVANCE(ap_ptr, bp_ptr, a0, a1, a2, a3,
                                          b0, b1, b2, b3);

                        ACCUM_FERMAT_PAIR64(sum64_lo, sum64_hi, a0, b0);
                        ACCUM_FERMAT_PAIR64(sum64_lo, sum64_hi, a1, b1);
                        ACCUM_FERMAT_PAIR64(sum64_lo, sum64_hi, a2, b2);
                        ACCUM_FERMAT_PAIR64(sum64_lo, sum64_hi, a3, b3);
                    }

                    for (uint32_t rem = chunk_elems & 3u; rem > 0u; --rem) {
                        const uint32_t a0 = *ap_ptr++;
                        const uint32_t b0 = *bp_ptr++;
                        ACCUM_FERMAT_PAIR64(sum64_lo, sum64_hi, a0, b0);
                    }

                    acc32[q * rows_per_tile_max + r] +=
                        fermat_reduce64(sum64_lo, sum64_hi);
                }
            }
        }

        /* Write results for each query in the sub-batch. */
        for (q = 0; q < qq; ++q) {
            for (uint32_t r = 0; r < tile_rows; ++r) {
                const uint32_t row = base_row + r;
                cache_C[r] = (row < nr_rows) ? (T)fermat_reduce(acc32[q * rows_per_tile_max + r]) : 0u;
            }
            mram_write(cache_C,
                       (__mram_ptr void *)(block_C_base[q] + (base_row << T_BYTES_LOG2)),
                       tile_packets * 8u);
        }

        cur_pkt += tile_packets;
        work_remaining -= tile_packets;
        if (cur_pkt >= total_output_packets) {
            cur_pkt = 0u;
            cur_blk++;
            block_A_base += matrix_block_bytes;
            for (q = 0; q < qq; ++q) {
                block_B_base[q] += vector_block_bytes;
                block_C_base[q] += output_block_bytes;
            }
        }
        }
    } /* for query_base */

    return 0;
}
