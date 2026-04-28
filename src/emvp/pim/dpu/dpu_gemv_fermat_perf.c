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
#define PACKETS_PER_TILE 16u
#endif

#define T_BYTES_LOG2 2u

#define FERMAT_P  65537u
#define FERMAT_3P 196611u

static inline uint32_t div_ceil_u32(uint32_t num, uint32_t den) {
    return (num + den - 1u) / den;
}

static __attribute__((noinline)) uint32_t dpu_mul_u16_u16(uint32_t a16, uint32_t b16) {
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
    T *cache_C = (T *)mem_alloc(PACKETS_PER_TILE * 8u);
    uint32_t *acc32 = (uint32_t *)mem_alloc(rows_per_tile_max * sizeof(uint32_t));
    if (cache_A == NULL || cache_B == NULL || cache_C == NULL || acc32 == NULL) {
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

                PROF_READ_MRAM((__mram_ptr void const *)(block_B_base + read_col_bytes), cache_B, BLOCK_SIZE);

                uint32_t cur_row_addr = base_row_addr + read_col_bytes;

                for (uint32_t r = 0; r < tile_rows; r++) {
                    if (base_row + r >= nr_rows) {
                        break;
                    }

                    PROF_READ_MRAM((__mram_ptr void const *)cur_row_addr, cache_A, BLOCK_SIZE);
                    cur_row_addr += row_stride;

                    const T *ap = cache_A + cache_offset;
                    const T *bp = cache_B + cache_offset;
                    uint32_t sum_lo = 0, sum_hi = 0;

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
                    PROF_ADD_MACS(chunk_elems);

                    acc32[r] += sum_lo - sum_hi;
                }
            }

            for (uint32_t r = 0; r < tile_rows; r++) {
                const uint32_t row = base_row + r;
                cache_C[r] = (row < nr_rows) ? (T)fermat_reduce(acc32[r]) : 0;
            }

            PROF_WRITE_MRAM(cache_C, (__mram_ptr void *)(block_C_base + (base_row << T_BYTES_LOG2)), tile_packets * 8u);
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
