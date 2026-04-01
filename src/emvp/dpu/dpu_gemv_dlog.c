/*
 * Discrete-logarithm GEMV kernel for p = 65537 = 2^16 + 1.
 *
 * Replaces modular multiplication a * b mod p with table lookups:
 *
 *   a * b mod p = exp_table[(log_table[a] + log_table[b]) & 0xFFFF]
 *
 * The multiplicative group (Z/65537Z)* has order 65536 = 2^16,
 * so exponent addition wraps with a single AND mask (no division).
 *
 * Primitive root: g = 3.
 *
 * Tables (precomputed by the host, placed in MRAM after C):
 *
 *   log_table[DLOG_LOG_TABLE_ENTRIES]:
 *       log_table[0] = 0xFFFFFFFF  (sentinel — zero has no discrete log)
 *       log_table[a] = n  where  3^n ≡ a (mod 65537),  a ∈ [1, 65536]
 *       Padded to DLOG_LOG_TABLE_ENTRIES for 8-byte MRAM alignment.
 *
 *   exp_table[DLOG_EXP_TABLE_ENTRIES]:
 *       exp_table[n] = 3^n mod 65537,  n ∈ [0, 65535]
 *
 * MRAM layout (extends the standard A | B | C layout):
 *
 *   A:         [nr_blocks][max_rows][n_size_pad]   (matrix, T elements)
 *   B:         [nr_blocks][n_size_pad]              (vector, T elements)
 *   C:         [nr_blocks][max_rows]                (output, T elements)
 *   log_table: [DLOG_LOG_TABLE_ENTRIES]             (T elements, 8-byte aligned)
 *   exp_table: [DLOG_EXP_TABLE_ENTRIES]             (T elements)
 *
 * The host must compute the table base addresses using the same formula
 * as this kernel (see mram_log_table / mram_exp_table below).
 *
 * Trade-offs vs. Fermat kernel:
 *   + Eliminates the hardware multiply entirely — only table lookups + add.
 *   + Same 32-bit accumulator with periodic Fermat reduction.
 *   + Beneficial when multiplies are expensive relative to memory access
 *     (e.g. future PIM architectures with larger / faster local memory).
 *   − Requires per-element MRAM reads for table lookups (WRAM is too small
 *     for the full tables at ~512 KB).  Each non-zero multiply costs 2 MRAM
 *     reads (log_a + exp); log_b is amortised by pre-converting the B cache.
 *   − Additional ~512 KB MRAM per DPU for the two tables.
 */

#include <stdint.h>

#include <alloc.h>
#include <barrier.h>
#include <defs.h>
#include <mram.h>
#include "common.h"

__host dpu_arguments_t DPU_INPUT_ARGUMENTS;

BARRIER_INIT(global_barrier, NR_TASKLETS);

#ifndef PACKETS_PER_TILE
#define PACKETS_PER_TILE 16u
#endif

#define FERMAT_P        65537u
#define DLOG_ORDER_MASK 0xFFFFu         /* (p − 1) − 1, for mod 2^16          */
#define DLOG_ZERO_LOG   0xFFFFFFFFu     /* sentinel: log(0) is undefined       */

/* 65537 real entries (indices 0 … 65536) + 1 padding → 65538, so that
 * the byte size (65538 × sizeof(T)) is a multiple of 8.               */
#define DLOG_LOG_TABLE_ENTRIES 65538u
#define DLOG_EXP_TABLE_ENTRIES 65536u

#define EXP_CACHE_LINE_ELEMS 8u
#define EXP_CACHE_LINE_BYTES (EXP_CACHE_LINE_ELEMS * sizeof(T))
#define EXP_CACHE_LINES 16u
#define EXP_CACHE_INVALID_TAG 0xFFFFFFFFu

typedef struct __attribute__((aligned(8))) {
    T data[EXP_CACHE_LINE_ELEMS];
    uint32_t tag;
} exp_cache_line_t;

/* ------------------------------------------------------------------ */
static inline uint32_t div_ceil_u32(uint32_t num, uint32_t den) {
    return (num + den - 1u) / den;
}

/* Fermat reduction: x mod 65537 using 2^16 ≡ −1 (mod p).
 * Valid for any x representable in uint32_t. */
static inline uint32_t fermat_reduce(uint32_t x) {
    uint32_t lo = x & 0xFFFFu;
    uint32_t hi = x >> 16;
    uint32_t r  = lo - hi;
    r += (-(uint32_t)(lo < hi)) & FERMAT_P;
    return r;
}

/* Direct-mapped exp-table cache in WRAM (per-tasklet). */
static inline T exp_lookup_cached(uint32_t exp_base,
                                  uint32_t idx,
                                  exp_cache_line_t *cache) {
    const uint32_t line_idx = idx / EXP_CACHE_LINE_ELEMS;
    const uint32_t set = line_idx & (EXP_CACHE_LINES - 1u);
    const uint32_t off = idx & (EXP_CACHE_LINE_ELEMS - 1u);

    if (cache[set].tag != line_idx) {
        const uint32_t byte_off = line_idx * EXP_CACHE_LINE_BYTES;
        mram_read((__mram_ptr void const *)(exp_base + byte_off),
                  cache[set].data,
                  EXP_CACHE_LINE_BYTES);
        cache[set].tag = line_idx;
    }
    return cache[set].data[off];
}

/* ================================================================== */
int main(void) {
    const uint32_t tasklet_id = me();

    if (tasklet_id == 0) {
        mem_reset();
    }
    barrier_wait(&global_barrier);

    const uint32_t n_size     = DPU_INPUT_ARGUMENTS.n_size;
    const uint32_t n_size_pad = DPU_INPUT_ARGUMENTS.n_size_pad;
    const uint32_t nr_rows    = DPU_INPUT_ARGUMENTS.nr_rows;
    const uint32_t max_rows   = DPU_INPUT_ARGUMENTS.max_rows;
    const uint32_t nr_blocks  = DPU_INPUT_ARGUMENTS.nr_blocks;
    /* modulus field is ignored — this kernel is hard-wired for p = 65537. */

    if (nr_blocks == 0u || n_size == 0u || n_size_pad < n_size) {
        return 0;
    }

    const uint32_t elems_per_cache    = BLOCK_SIZE / sizeof(T);
    const uint32_t out_elems_per_write = 8u / sizeof(T);
    const uint32_t rows_per_tile_max  = PACKETS_PER_TILE * out_elems_per_write;

    /* ----- MRAM address computation -------------------------------- */

    const uint32_t matrix_block_bytes = max_rows * n_size_pad * sizeof(T);
    const uint32_t matrix_bytes       = nr_blocks * matrix_block_bytes;
    const uint32_t vector_block_bytes = n_size_pad * sizeof(T);
    const uint32_t vector_bytes       = nr_blocks * vector_block_bytes;
    const uint32_t output_block_bytes = max_rows * sizeof(T);
    const uint32_t output_bytes       = nr_blocks * output_block_bytes;
    const uint32_t row_stride_bytes   = n_size_pad * sizeof(T);

    const uint32_t mram_base_addr_A = (uint32_t)DPU_MRAM_HEAP_POINTER;
    const uint32_t mram_base_addr_B = mram_base_addr_A + matrix_bytes;
    const uint32_t mram_base_addr_C = mram_base_addr_B + vector_bytes;

    /* Tables are placed right after C, 8-byte aligned. */
    uint32_t mram_log_table = (mram_base_addr_C + output_bytes + 7u) & ~7u;
    uint32_t mram_exp_table = mram_log_table
                            + DLOG_LOG_TABLE_ENTRIES * sizeof(T);

    /* ----- WRAM allocations ---------------------------------------- */

    T        *cache_A  = (T *)mem_alloc(BLOCK_SIZE);
    T        *cache_B  = (T *)mem_alloc(BLOCK_SIZE);
    T        *cache_C  = (T *)mem_alloc(PACKETS_PER_TILE * 8u);
    uint32_t *acc_tile = (uint32_t *)mem_alloc(rows_per_tile_max
                                               * sizeof(uint32_t));
    exp_cache_line_t *exp_cache =
        (exp_cache_line_t *)mem_alloc(EXP_CACHE_LINES * sizeof(exp_cache_line_t));

    if (cache_A == NULL || cache_B == NULL || cache_C == NULL ||
        acc_tile == NULL || exp_cache == NULL) {
        return 0;
    }

    for (uint32_t i = 0; i < EXP_CACHE_LINES; ++i) {
        exp_cache[i].tag = EXP_CACHE_INVALID_TAG;
    }

    const uint32_t total_output_packets = div_ceil_u32(nr_rows,
                                                       out_elems_per_write);
    if (total_output_packets == 0u) {
        return 0;
    }

    /* ----- work distribution (identical to other kernels) ---------- */

    const uint32_t total_work_packets      = nr_blocks * total_output_packets;
    const uint32_t work_packets_per_tasklet = div_ceil_u32(total_work_packets,
                                                           NR_TASKLETS);
    const uint32_t work_start = tasklet_id * work_packets_per_tasklet;
    const uint32_t work_end   =
        (work_start + work_packets_per_tasklet > total_work_packets)
            ? total_work_packets
            : (work_start + work_packets_per_tasklet);

    /* ----- main work loop ------------------------------------------ */

    for (uint32_t work = work_start; work < work_end;) {
        const uint32_t blk    = work / total_output_packets;
        const uint32_t packet = work - blk * total_output_packets;
        const uint32_t block_A_base = mram_base_addr_A + blk * matrix_block_bytes;
        const uint32_t block_B_base = mram_base_addr_B + blk * vector_block_bytes;
        const uint32_t block_C_base = mram_base_addr_C + blk * output_block_bytes;

        uint32_t tile_packets = PACKETS_PER_TILE;
        const uint32_t remain_block = total_output_packets - packet;
        if (tile_packets > remain_block) {
            tile_packets = remain_block;
        }
        const uint32_t remain_tasklet = work_end - work;
        if (tile_packets > remain_tasklet) {
            tile_packets = remain_tasklet;
        }

        {
            const uint32_t base_row  = packet * out_elems_per_write;
            const uint32_t tile_rows = tile_packets * out_elems_per_write;

            for (uint32_t r = 0; r < tile_rows; r++) {
                acc_tile[r] = 0u;
            }

            for (uint32_t col = 0; col < n_size; col += elems_per_cache) {
                const uint32_t remain      = n_size - col;
                const uint32_t chunk_elems =
                    (remain > elems_per_cache) ? elems_per_cache : remain;

                uint32_t read_col     = col;
                uint32_t cache_offset = 0;

                if (n_size_pad >= elems_per_cache) {
                    if (col + elems_per_cache > n_size_pad) {
                        read_col     = n_size_pad - elems_per_cache;
                        cache_offset = col - read_col;
                    }
                } else {
                    read_col     = 0u;
                    cache_offset = col;
                }

                const uint32_t read_col_bytes = read_col * sizeof(T);
                mram_read((__mram_ptr void const *)(block_B_base + read_col_bytes),
                          cache_B, BLOCK_SIZE);

                /* B is pre-converted by host into log-domain form.
                 * cache_B already contains either log(b) or DLOG_ZERO_LOG. */

                /* --- Row loop -------------------------------------- */
                uint32_t row_addr = block_A_base + base_row * row_stride_bytes;
                for (uint32_t r = 0; r < tile_rows; r++) {
                    const uint32_t row = base_row + r;
                    if (row >= nr_rows) {
                        row_addr += row_stride_bytes;
                        continue;
                    }

                    mram_read((__mram_ptr void const *)(row_addr + read_col_bytes), cache_A, BLOCK_SIZE);

                    uint32_t acc = acc_tile[r];
                    for (uint32_t k = 0; k < chunk_elems; k++) {
                        const uint32_t idx = cache_offset + k;
                        uint32_t log_a = cache_A[idx];
                        uint32_t log_b = cache_B[idx]; /* already in log-domain */

                        if (log_a != DLOG_ZERO_LOG && log_b != DLOG_ZERO_LOG) {
                            uint32_t log_sum = (log_a + log_b) & DLOG_ORDER_MASK;
                            acc += exp_lookup_cached(mram_exp_table, log_sum, exp_cache);
                        }
                    }
                    acc_tile[r] = acc;
                    row_addr += row_stride_bytes;
                }

                /* Periodic Fermat reduction to keep accumulators in
                 * check.  Each exp_table value ≤ 65536; after 256 adds
                 * the max is ~16.8 M, well within uint32_t.  Reducing
                 * here prevents overflow across multiple cache blocks. */
                // for (uint32_t r = 0; r < tile_rows; r++) {
                //     acc_tile[r] = fermat_reduce(acc_tile[r]);
                // }
            }

            /* --- Final reduction and output write ------------------- */
            for (uint32_t r = 0; r < tile_rows; r++) {
                const uint32_t row = base_row + r;
                if (row < nr_rows) {
                    cache_C[r] = (T)fermat_reduce(acc_tile[r]);
                } else {
                    cache_C[r] = 0;
                }
            }

            mram_write(cache_C,
                       (__mram_ptr void *)(block_C_base + base_row * sizeof(T)),
                       tile_packets * 8u);
        }

        work += tile_packets;
    }

    return 0;
}
