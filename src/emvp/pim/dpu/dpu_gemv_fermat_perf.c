// Profile-instrumented copy of dpu_gemv_fermat.c.
// See dpu_gemv_perf.c for rationale. Efficiency characterization only.
#include <stdint.h>

#include <alloc.h>
#include <barrier.h>
#include <defs.h>
#include <mram.h>
#include <built_ins.h>
#include "common.h"
#include "dpu_perf_common.h"

__host dpu_arguments_t DPU_INPUT_ARGUMENTS;

__host uint64_t PROF_cycles[NR_TASKLETS];
__host uint64_t PROF_mram_read_bytes[NR_TASKLETS];
__host uint64_t PROF_mram_write_bytes[NR_TASKLETS];
__host uint64_t PROF_mac_count[NR_TASKLETS];

BARRIER_INIT(global_barrier, NR_TASKLETS);

#ifndef PACKETS_PER_TILE
#define PACKETS_PER_TILE 128u
#endif

#define T_BYTES_LOG2 2u

#define FERMAT_P  65537u

static inline uint32_t div_ceil_u32(uint32_t num, uint32_t den) {
    return (num + den - 1u) / den;
}

/* Mirrors dpu_gemv_fermat.c: bypass header macros (which use "=r" without
 * early-clobber) and accumulate byte-lane partial products directly. */

static inline uint32_t fermat_reduce(uint32_t x) {
    uint32_t lo = x & 0xFFFFu;
    uint32_t hi = x >> 16;
    uint32_t r = lo - hi;
    r += (-(uint32_t)(lo < hi)) & FERMAT_P;
    return r;
}

static inline uint32_t fermat_reduce_diff(uint32_t sum_lo, uint32_t sum_hi) {
    if (sum_lo >= sum_hi) {
        return fermat_reduce(sum_lo - sum_hi);
    }

    const uint32_t neg = fermat_reduce(sum_hi - sum_lo);
    return neg == 0u ? 0u : FERMAT_P - neg;
}

static inline uint32_t fermat_add(uint32_t a, uint32_t b) {
    uint32_t r = a + b;
    if (r >= FERMAT_P) {
        r -= FERMAT_P;
    }
    return r;
}

static inline uint32_t fermat_mul_highbit(uint32_t a, uint32_t b) {
    return (a >> 16) ? (FERMAT_P - b) : (FERMAT_P - a);
}

#define ACCUM_FERMAT_PRODUCT(sum_lo, sum_mid, sum_hi, aval, bval)            \
    do {                                                                     \
        const uint32_t a_ = (aval);                                          \
        const uint32_t b_ = (bval);                                          \
        if (__builtin_expect((a_ | b_) >> 16, 0)) {                          \
            (sum_lo) += fermat_mul_highbit(a_, b_);                          \
        } else {                                                             \
            uint32_t p00_, p01_, p10_, p11_;                                 \
            __asm__("mul_ul_ul %0, %1, %2" : "=&r"(p00_) : "r"(a_), "r"(b_)); \
            __asm__("mul_ul_uh %0, %1, %2" : "=&r"(p01_) : "r"(a_), "r"(b_)); \
            __asm__("mul_uh_ul %0, %1, %2" : "=&r"(p10_) : "r"(a_), "r"(b_)); \
            __asm__("mul_uh_uh %0, %1, %2" : "=&r"(p11_) : "r"(a_), "r"(b_)); \
            (sum_lo) += p00_;                                               \
            (sum_mid) += p01_ + p10_;                                       \
            (sum_hi) += p11_;                                               \
        }                                                                    \
    } while (0)

int main(void) {
    const uint32_t tasklet_id = me();

    if (tasklet_id == 0) {
        mem_reset();
        perfcounter_config(COUNT_CYCLES, true);
    }
    barrier_wait(&global_barrier);

    PROF_mram_read_bytes[tasklet_id] = 0;
    PROF_mram_write_bytes[tasklet_id] = 0;
    PROF_mac_count[tasklet_id] = 0;

    const uint32_t n_size = DPU_INPUT_ARGUMENTS.n_size;
    const uint32_t n_size_pad = DPU_INPUT_ARGUMENTS.n_size_pad;
    const uint32_t nr_rows = DPU_INPUT_ARGUMENTS.nr_rows;
    const uint32_t max_rows = DPU_INPUT_ARGUMENTS.max_rows;
    const uint32_t nr_blocks = DPU_INPUT_ARGUMENTS.nr_blocks;
    const uint32_t modulus = DPU_INPUT_ARGUMENTS.modulus;

    if (nr_blocks == 0u || n_size == 0u || n_size_pad < n_size) {
        PROF_RECORD_CYCLES();
        return 0;
    }

    if (modulus != FERMAT_P) {
        PROF_RECORD_CYCLES();
        return 0;
    }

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
    uint32_t *acc32 = (uint32_t *)mem_alloc(rows_per_tile_max * sizeof(uint32_t));
    if (cache_A == NULL || cache_B == NULL || acc32 == NULL) {
        PROF_RECORD_CYCLES();
        return 0;
    }

    const uint32_t total_output_packets = div_ceil_u32(nr_rows, out_elems_per_write);
    if (total_output_packets == 0u) {
        PROF_RECORD_CYCLES();
        return 0;
    }

    const uint32_t total_work_packets = nr_blocks * total_output_packets;
    const uint32_t work_packets_per_tasklet = div_ceil_u32(total_work_packets, NR_TASKLETS);
    const uint32_t work_start = tasklet_id * work_packets_per_tasklet;
    const uint32_t work_end =
        (work_start + work_packets_per_tasklet > total_work_packets)
            ? total_work_packets
            : (work_start + work_packets_per_tasklet);

    if (work_start >= work_end) {
        PROF_RECORD_CYCLES();
        return 0;
    }

    uint32_t cur_blk = work_start / total_output_packets;
    uint32_t cur_pkt = work_start - cur_blk * total_output_packets;
    uint32_t work_remaining = work_end - work_start;

    uint32_t block_A_base = mram_base_addr_A + cur_blk * matrix_block_bytes;
    uint32_t block_B_base = mram_base_addr_B + cur_blk * vector_block_bytes;
    uint32_t block_C_base = mram_base_addr_C + cur_blk * output_block_bytes;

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

            const uint32_t base_row_addr = block_A_base + base_row * row_stride;
            const uint32_t valid_tile_rows =
                (base_row + tile_rows > nr_rows) ? (nr_rows - base_row) : tile_rows;

            for (uint32_t r = 0; r < tile_rows; r++) {
                acc32[r] = 0u;
            }

            for (uint32_t col = 0; col < n_size; col += elems_per_cache) {
                const uint32_t remain = n_size - col;
                const uint32_t chunk_elems = (remain > elems_per_cache) ? elems_per_cache : remain;
                const uint32_t read_elems = (chunk_elems + 1u) & ~1u;
                const uint32_t read_col_bytes = col << T_BYTES_LOG2;
                const uint32_t read_bytes = read_elems << T_BYTES_LOG2;

                PROF_READ_MRAM((__mram_ptr void const *)(block_B_base + read_col_bytes), cache_B, read_bytes);

                uint32_t cur_row_addr = base_row_addr + read_col_bytes;

                for (uint32_t r = 0; r < valid_tile_rows; r++) {
                    PROF_READ_MRAM((__mram_ptr void const *)cur_row_addr, cache_A, read_bytes);
                    cur_row_addr += row_stride;

                    const T *ap = cache_A;
                    const T *bp = cache_B;
                    uint32_t sum_lo = 0, sum_mid = 0, sum_hi = 0;

                    uint32_t groups8 = chunk_elems >> 3;
                    while (groups8 != 0u) {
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

                    for (uint32_t tail = chunk_elems & 7u; tail != 0u; --tail) {
                        ACCUM_FERMAT_PRODUCT(sum_lo, sum_mid, sum_hi, *ap, *bp);
                        ++ap;
                        ++bp;
                    }
                    PROF_ADD_MACS(chunk_elems);

                    sum_lo += (sum_mid & 0xFFu) << 8;
                    sum_hi += sum_mid >> 8;
                    acc32[r] = fermat_add(acc32[r],
                                          fermat_reduce_diff(sum_lo, sum_hi));
                }
            }

            PROF_WRITE_MRAM(acc32, (__mram_ptr void *)(block_C_base + (base_row << T_BYTES_LOG2)), tile_packets * 8u);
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

    PROF_RECORD_CYCLES();
    return 0;
}
