/*
 * Profiling-instrumented BlockedGEMV kernel.
 *
 * Identical to dpu_gemv.c but with per-tasklet cycle counters and
 * operation counts.  Results are printed via DPU printf at the end;
 * the host reads them with dpu_log_read(dpu, stdout).
 *
 * Build:
 *   dpu-upmem-dpurte-clang -DNR_TASKLETS=16 -DBL=10 -O2 \
 *       -I<dpu_dir> dpu_gemv_profile.c -o dpu_gemv_profile
 *
 * What it measures per tasklet:
 *   - total_cycles:  wall-clock cycles from first work to last write
 *   - mram_rd_a_cy:  cycles spent in mram_read for matrix A rows
 *   - mram_rd_b_cy:  cycles spent in mram_read for vector B chunks
 *   - compute_cy:    cycles spent in the MAC inner loop
 *   - mram_wr_cy:    cycles spent in mram_write for output C
 *   - mram_rd_a_n:   number of mram_read calls for A
 *   - mram_rd_b_n:   number of mram_read calls for B
 *   - mram_bytes_rd: total bytes read from MRAM
 *   - mram_bytes_wr: total bytes written to MRAM
 *   - mac_count:     total multiply-accumulate operations
 *   - num_tiles:     number of tiles processed
 *   - work_packets:  number of output packets assigned
 *
 * Host-side analysis (printed at end by tasklet 0):
 *   - Tasklet load balance (max/min cycle ratio)
 *   - Effective MRAM bandwidth vs peak
 *   - Compute vs memory time split
 */

#include <stdint.h>
#include <stdio.h>

#include <alloc.h>
#include <barrier.h>
#include <defs.h>
#include <mram.h>
#include <perfcounter.h>
#include <built_ins.h>
#include "common.h"

__host dpu_arguments_t DPU_INPUT_ARGUMENTS;

BARRIER_INIT(global_barrier, NR_TASKLETS);

#ifndef PACKETS_PER_TILE
#define PACKETS_PER_TILE 16u
#endif

#define T_BYTES_LOG2 2u

#define FERMAT_P  65537u
#define FERMAT_3P 196611u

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

/* ---- Profiling counters (per-tasklet, kept in WRAM) ---- */
typedef struct {
    uint32_t total_cycles;
    uint32_t mram_rd_a_cy;
    uint32_t mram_rd_b_cy;
    uint32_t compute_cy;
    uint32_t mul16_cy;          /* cycles in dpu_mul_u16_u16 pass */
    uint32_t cross_reduce_cy;   /* cycles in cross/diag/reduce/accum pass */
    uint32_t mram_wr_cy;
    uint32_t mram_rd_a_n;
    uint32_t mram_rd_b_n;
    uint32_t mram_bytes_rd;
    uint32_t mram_bytes_wr;
    uint32_t mac_count;
    uint32_t num_tiles;
    uint32_t work_packets;
} profile_counters_t;

/* Shared array so tasklet 0 can print the summary table. */
__dma_aligned profile_counters_t prof[NR_TASKLETS];

/* ---- Arithmetic helpers (same as dpu_gemv.c) ---- */

static inline uint32_t div_ceil_u32(uint32_t num, uint32_t den) {
    return (num + den - 1u) / den;
}

/* 16×16 → 32-bit multiply.
 * Plain C multiply — the compiler emits __mulsi3 (a 32-bit software
 * multiply routine).  Byte-select multiply builtins were faster but
 * trigger a hardware defect on certain physical DPUs (observed on
 * DPU 162 in our 509-DPU allocation). */
static inline uint32_t dpu_mul_u16_u16(uint32_t a16, uint32_t b16) {
    return a16 * b16;
}

static inline uint32_t fermat_reduce(uint32_t x) {
    uint32_t lo = x & 0xFFFFu;
    uint32_t hi = x >> 16;
    uint32_t r = lo - hi;
    r += (-(uint32_t)(lo < hi)) & FERMAT_P;
    return r;
}

static inline uint32_t fermat_mul(uint32_t a, uint32_t b) {
    uint32_t a_lo = a & 0xFFFFu, a_hi = a >> 16;
    uint32_t b_lo = b & 0xFFFFu, b_hi = b >> 16;
    uint32_t prod = dpu_mul_u16_u16(a_lo, b_lo);
    uint32_t prod_lo = prod & 0xFFFFu;
    uint32_t prod_hi = prod >> 16;
    uint32_t cross = ((-a_hi) & b_lo) + ((-b_hi) & a_lo);
    uint32_t diag = a_hi & b_hi;
    uint32_t val = prod_lo + FERMAT_3P + diag - prod_hi - cross;
    return fermat_reduce(val);
}

static inline uint32_t fermat_mul_lazy(uint32_t a, uint32_t b) {
    if (__builtin_expect((a | b) >> 16, 0)) {
        return fermat_mul(a, b);
    }
    return fermat_reduce(a * b);
}

/* ================================================================ */
int main(void) {
    const uint32_t tasklet_id = me();

    if (tasklet_id == 0) {
        mem_reset();
        perfcounter_config(COUNT_CYCLES, true);
    }
    barrier_wait(&global_barrier);

    /* Zero profiling counters */
    profile_counters_t *p = &prof[tasklet_id];
    p->total_cycles = 0;
    p->mram_rd_a_cy = 0;
    p->mram_rd_b_cy = 0;
    p->compute_cy = 0;
    p->mul16_cy = 0;
    p->cross_reduce_cy = 0;
    p->mram_wr_cy = 0;
    p->mram_rd_a_n = 0;
    p->mram_rd_b_n = 0;
    p->mram_bytes_rd = 0;
    p->mram_bytes_wr = 0;
    p->mac_count = 0;
    p->num_tiles = 0;
    p->work_packets = 0;

    const uint32_t n_size = DPU_INPUT_ARGUMENTS.n_size;
    const uint32_t n_size_pad = DPU_INPUT_ARGUMENTS.n_size_pad;
    const uint32_t nr_rows = DPU_INPUT_ARGUMENTS.nr_rows;
    const uint32_t max_rows = DPU_INPUT_ARGUMENTS.max_rows;
    const uint32_t nr_blocks = DPU_INPUT_ARGUMENTS.nr_blocks;
    const uint32_t modulus = DPU_INPUT_ARGUMENTS.modulus;

    if (nr_blocks == 0u || n_size == 0u || n_size_pad < n_size) {
        goto done;
    }

    {
        const uint32_t elems_per_cache = BLOCK_SIZE >> T_BYTES_LOG2;
        const uint32_t out_elems_per_write = 8u >> T_BYTES_LOG2;
        const uint32_t rows_per_tile_max = PACKETS_PER_TILE * out_elems_per_write;
        const uint32_t row_stride = n_size_pad << T_BYTES_LOG2;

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
        uint64_t *acc_tile = (uint64_t *)mem_alloc(rows_per_tile_max * sizeof(uint64_t));
        if (cache_A == NULL || cache_B == NULL || cache_C == NULL
            || acc_tile == NULL) {
            goto done;
        }

        const uint32_t total_output_packets = div_ceil_u32(nr_rows, out_elems_per_write);
        if (total_output_packets == 0u) {
            goto done;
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
            goto done;
        }

        p->work_packets = work_end - work_start;

        uint32_t cur_blk = work_start / total_output_packets;
        uint32_t cur_pkt = work_start - cur_blk * total_output_packets;
        uint32_t work_remaining = work_end - work_start;

        uint32_t block_A_base = mram_base_addr_A + cur_blk * matrix_block_bytes;
        uint32_t block_B_base = mram_base_addr_B + cur_blk * vector_block_bytes;
        uint32_t block_C_base = mram_base_addr_C + cur_blk * output_block_bytes;

        const uint32_t t_start = perfcounter_get();

        /* ---- FERMAT PATH ---- */
        if (modulus == FERMAT_P) {
            uint32_t *acc32 = (uint32_t *)acc_tile;

            while (work_remaining > 0u) {
                uint32_t tile_packets = PACKETS_PER_TILE;
                const uint32_t remain_block = total_output_packets - cur_pkt;
                if (tile_packets > remain_block) tile_packets = remain_block;
                if (tile_packets > work_remaining) tile_packets = work_remaining;

                {
                    const uint32_t base_row = cur_pkt * out_elems_per_write;
                    const uint32_t tile_rows = tile_packets * out_elems_per_write;

                    for (uint32_t r = 0; r < tile_rows; r++) acc32[r] = 0u;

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

                        /* --- Profile: B read --- */
                        uint32_t t0 = perfcounter_get();
                        mram_read((__mram_ptr void const *)(block_B_base + read_col_bytes), cache_B, BLOCK_SIZE);
                        p->mram_rd_b_cy += perfcounter_get() - t0;
                        p->mram_rd_b_n++;
                        p->mram_bytes_rd += BLOCK_SIZE;

                        uint32_t cur_row_addr = base_row_addr + read_col_bytes;

                        for (uint32_t r = 0; r < tile_rows; r++) {
                            if (base_row + r >= nr_rows) break;

                            /* --- Profile: A read --- */
                            t0 = perfcounter_get();
                            mram_read((__mram_ptr void const *)cur_row_addr, cache_A, BLOCK_SIZE);
                            p->mram_rd_a_cy += perfcounter_get() - t0;
                            p->mram_rd_a_n++;
                            p->mram_bytes_rd += BLOCK_SIZE;
                            cur_row_addr += row_stride;

                            /* --- Profile: compute --- */
                            t0 = perfcounter_get();
                            const T *ap = cache_A + cache_offset;
                            const T *bp = cache_B + cache_offset;
                            uint32_t acc = acc32[r];

                            /* 4× unrolled MAC with batch check */
                            uint32_t k = 0;
                            for (; k + 3 < chunk_elems; k += 4) {
                                uint32_t a0 = ap[k], a1 = ap[k+1], a2 = ap[k+2], a3 = ap[k+3];
                                uint32_t b0 = bp[k], b1 = bp[k+1], b2 = bp[k+2], b3 = bp[k+3];

                                if (__builtin_expect((a0|a1|a2|a3|b0|b1|b2|b3) >> 16, 0)) {
                                    acc += fermat_mul(a0, b0);
                                    acc += fermat_mul(a1, b1);
                                    acc += fermat_mul(a2, b2);
                                    acc += fermat_mul(a3, b3);
                                } else {
                                    acc += fermat_reduce(a0 * b0);
                                    acc += fermat_reduce(a1 * b1);
                                    acc += fermat_reduce(a2 * b2);
                                    acc += fermat_reduce(a3 * b3);
                                }
                            }
                            for (; k < chunk_elems; k++) {
                                acc += fermat_mul_lazy(ap[k], bp[k]);
                            }

                            acc32[r] = fermat_reduce(acc);
                            p->compute_cy += perfcounter_get() - t0;
                            p->mac_count += chunk_elems;
                        }
                    }

                    for (uint32_t r = 0; r < tile_rows; r++) {
                        const uint32_t row = base_row + r;
                        cache_C[r] = (row < nr_rows) ? (T)fermat_reduce(acc32[r]) : 0;
                    }

                    /* --- Profile: C write --- */
                    uint32_t t0 = perfcounter_get();
                    mram_write(cache_C, (__mram_ptr void *)(block_C_base + (base_row << T_BYTES_LOG2)), tile_packets * 8u);
                    p->mram_wr_cy += perfcounter_get() - t0;
                    p->mram_bytes_wr += tile_packets * 8u;
                }

                p->num_tiles++;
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
        }
        /* ---- GENERIC PATH ---- */
        else {
            while (work_remaining > 0u) {
                uint32_t tile_packets = PACKETS_PER_TILE;
                const uint32_t remain_block = total_output_packets - cur_pkt;
                if (tile_packets > remain_block) tile_packets = remain_block;
                if (tile_packets > work_remaining) tile_packets = work_remaining;

                {
                    const uint32_t base_row = cur_pkt * out_elems_per_write;
                    const uint32_t tile_rows = tile_packets * out_elems_per_write;

                    for (uint32_t r = 0; r < tile_rows; r++) acc_tile[r] = 0ULL;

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

                        uint32_t t0 = perfcounter_get();
                        mram_read((__mram_ptr void const *)(block_B_base + read_col_bytes), cache_B, BLOCK_SIZE);
                        p->mram_rd_b_cy += perfcounter_get() - t0;
                        p->mram_rd_b_n++;
                        p->mram_bytes_rd += BLOCK_SIZE;

                        uint32_t cur_row_addr = base_row_addr + read_col_bytes;

                        for (uint32_t r = 0; r < tile_rows; r++) {
                            if (base_row + r >= nr_rows) break;

                            t0 = perfcounter_get();
                            mram_read((__mram_ptr void const *)cur_row_addr, cache_A, BLOCK_SIZE);
                            p->mram_rd_a_cy += perfcounter_get() - t0;
                            p->mram_rd_a_n++;
                            p->mram_bytes_rd += BLOCK_SIZE;
                            cur_row_addr += row_stride;

                            t0 = perfcounter_get();
                            uint64_t acc = acc_tile[r];
                            const T *a_ptr = cache_A + cache_offset;
                            const T *b_ptr = cache_B + cache_offset;
                            for (uint32_t k = 0; k < chunk_elems; k++) {
                                acc += (uint64_t)a_ptr[k] * b_ptr[k];
                            }
                            acc_tile[r] = acc;
                            p->compute_cy += perfcounter_get() - t0;
                            p->mac_count += chunk_elems;
                        }
                    }

                    for (uint32_t r = 0; r < tile_rows; r++) {
                        const uint32_t row = base_row + r;
                        if (row < nr_rows) {
                            const uint64_t acc = acc_tile[r];
                            cache_C[r] = (modulus == 0u) ? (T)(uint32_t)acc : (T)(uint32_t)(acc % modulus);
                        } else {
                            cache_C[r] = 0;
                        }
                    }

                    uint32_t t0 = perfcounter_get();
                    mram_write(cache_C, (__mram_ptr void *)(block_C_base + (base_row << T_BYTES_LOG2)), tile_packets * 8u);
                    p->mram_wr_cy += perfcounter_get() - t0;
                    p->mram_bytes_wr += tile_packets * 8u;
                }

                p->num_tiles++;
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
        }

        p->total_cycles = perfcounter_get() - t_start;
    }

done:
    barrier_wait(&global_barrier);

    /* ---- Print per-tasklet stats ---- */
    printf("T%02u | work_pkts=%u tiles=%u macs=%u\n",
           tasklet_id, p->work_packets, p->num_tiles, p->mac_count);
    printf("T%02u | total_cy=%u compute_cy=%u (%.1f%%)\n",
           tasklet_id, p->total_cycles, p->compute_cy,
           p->total_cycles > 0 ? (float)p->compute_cy * 100.0f / (float)p->total_cycles : 0.0f);
    printf("T%02u | mram_rd_a_cy=%u (%u calls) mram_rd_b_cy=%u (%u calls) mram_wr_cy=%u\n",
           tasklet_id, p->mram_rd_a_cy, p->mram_rd_a_n,
           p->mram_rd_b_cy, p->mram_rd_b_n, p->mram_wr_cy);
    printf("T%02u | mram_rd=%u bytes  mram_wr=%u bytes\n",
           tasklet_id, p->mram_bytes_rd, p->mram_bytes_wr);

    if (p->mac_count > 0) {
        float mul_frac = (float)p->mul16_cy * 100.0f / (float)p->compute_cy;
        float cr_frac  = (float)p->cross_reduce_cy * 100.0f / (float)p->compute_cy;
        printf("T%02u | cycles/MAC=%.1f  mul16=%.1f%% cross_reduce=%.1f%%\n",
               tasklet_id,
               (float)p->compute_cy / (float)p->mac_count,
               mul_frac, cr_frac);
        printf("T%02u | mul16_cy/MAC=%.1f  cross_reduce_cy/MAC=%.1f\n",
               tasklet_id,
               (float)p->mul16_cy / (float)p->mac_count,
               (float)p->cross_reduce_cy / (float)p->mac_count);
    }

    barrier_wait(&global_barrier);

    /* ---- Summary (tasklet 0 only) ---- */
    if (tasklet_id == 0) {
        uint32_t max_cy = 0, min_cy = 0xFFFFFFFF;
        uint32_t total_mram_rd = 0, total_mram_wr = 0;
        uint32_t total_macs = 0;
        uint32_t total_compute_cy = 0;
        uint32_t total_mul16_cy = 0;
        uint32_t total_cross_reduce_cy = 0;
        uint32_t total_mram_rd_cy = 0;
        uint32_t active_tasklets = 0;

        for (uint32_t t = 0; t < NR_TASKLETS; t++) {
            if (prof[t].work_packets == 0) continue;
            active_tasklets++;
            if (prof[t].total_cycles > max_cy) max_cy = prof[t].total_cycles;
            if (prof[t].total_cycles < min_cy) min_cy = prof[t].total_cycles;
            total_mram_rd += prof[t].mram_bytes_rd;
            total_mram_wr += prof[t].mram_bytes_wr;
            total_macs += prof[t].mac_count;
            total_compute_cy += prof[t].compute_cy;
            total_mul16_cy += prof[t].mul16_cy;
            total_cross_reduce_cy += prof[t].cross_reduce_cy;
            total_mram_rd_cy += prof[t].mram_rd_a_cy + prof[t].mram_rd_b_cy;
        }

        printf("\n==== SUMMARY ====\n");
        printf("Active tasklets: %u / %u\n", active_tasklets, NR_TASKLETS);
        printf("Kernel wall-clock: %u cycles (longest tasklet)\n", max_cy);

        if (max_cy > 0 && min_cy < 0xFFFFFFFF) {
            float imbalance = 1.0f - (float)min_cy / (float)max_cy;
            printf("Load balance: min=%u max=%u  imbalance=%.1f%%\n",
                   min_cy, max_cy, imbalance * 100.0f);
        }

        printf("Total MRAM read:  %u bytes (%u KB)\n", total_mram_rd, total_mram_rd >> 10);
        printf("Total MRAM write: %u bytes (%u KB)\n", total_mram_wr, total_mram_wr >> 10);
        printf("Total MACs: %u\n", total_macs);

        /* Effective bandwidth (assuming ~400 MHz DPU clock).
         * User should adjust DPU_CLOCK_MHZ if their hardware differs. */
        if (max_cy > 0) {
            float bytes_per_cycle = (float)total_mram_rd / (float)max_cy;
            float bw_mbps = bytes_per_cycle * 400.0f; /* MB/s at 400 MHz */
            printf("Effective MRAM read BW: %.1f bytes/cycle = ~%.0f MB/s (peak ~800 MB/s)\n",
                   bytes_per_cycle, bw_mbps);

            float macs_per_cycle = (float)total_macs / (float)max_cy;
            printf("Aggregate MAC throughput: %.2f MACs/cycle across all tasklets\n",
                   macs_per_cycle);
        }

        /* Time split */
        if (total_compute_cy + total_mram_rd_cy > 0) {
            float compute_frac = (float)total_compute_cy / (float)(total_compute_cy + total_mram_rd_cy);
            printf("Time split: compute=%.1f%% mram_read=%.1f%% => %s\n",
                   compute_frac * 100.0f,
                   (1.0f - compute_frac) * 100.0f,
                   compute_frac > 0.6f ? "COMPUTE-BOUND" : (compute_frac < 0.4f ? "MEMORY-BOUND" : "BALANCED"));
        }

        /* Fermat sub-phase breakdown */
        if (total_compute_cy > 0 && total_macs > 0) {
            float mul_pct = (float)total_mul16_cy * 100.0f / (float)total_compute_cy;
            float cr_pct  = (float)total_cross_reduce_cy * 100.0f / (float)total_compute_cy;
            float overhead_pct = 100.0f - mul_pct - cr_pct;
            printf("Compute breakdown: mul16=%.1f%%  cross_reduce=%.1f%%  overhead=%.1f%%\n",
                   mul_pct, cr_pct, overhead_pct);
            printf("Per-MAC cycles:  mul16=%.1f  cross_reduce=%.1f  total=%.1f\n",
                   (float)total_mul16_cy / (float)total_macs,
                   (float)total_cross_reduce_cy / (float)total_macs,
                   (float)total_compute_cy / (float)total_macs);
        }

        printf("==== END ====\n");
    }

    return 0;
}
