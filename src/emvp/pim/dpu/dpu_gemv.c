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

static inline uint32_t div_ceil_u32(uint32_t num, uint32_t den) {
    return (num + den - 1u) / den;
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

    const uint32_t elems_per_cache = BLOCK_SIZE / sizeof(T);
    const uint32_t out_elems_per_write = 8u / sizeof(T);
    const uint32_t rows_per_tile_max = PACKETS_PER_TILE * out_elems_per_write;

    // MRAM layout:
    // A: [nr_blocks][max_rows][n_size_pad]
    // B: [nr_blocks][n_size_pad]
    // C: [nr_blocks][max_rows]
    const uint32_t matrix_block_bytes = max_rows * n_size_pad * sizeof(T);
    const uint32_t matrix_bytes = nr_blocks * matrix_block_bytes;
    const uint32_t vector_block_bytes = n_size_pad * sizeof(T);
    const uint32_t vector_bytes = nr_blocks * vector_block_bytes;
    const uint32_t output_block_bytes = max_rows * sizeof(T);

    const uint32_t mram_base_addr_A = (uint32_t)DPU_MRAM_HEAP_POINTER;
    const uint32_t mram_base_addr_B = mram_base_addr_A + matrix_bytes;
    const uint32_t mram_base_addr_C = mram_base_addr_B + vector_bytes;

    T *cache_A = (T *)mem_alloc(BLOCK_SIZE);
    T *cache_B = (T *)mem_alloc(BLOCK_SIZE);
    T *cache_C = (T *)mem_alloc(PACKETS_PER_TILE * 8u);
    uint64_t *acc_tile = (uint64_t *)mem_alloc(rows_per_tile_max * sizeof(uint64_t));
    if (cache_A == NULL || cache_B == NULL || cache_C == NULL || acc_tile == NULL) {
        return 0;
    }

    // For general-field p the per-muladd product is up to (p-1)^2, which for
    // p ~ 2^30 already takes ~60 bits. So a u64 accumulator overflows after
    // ~16 products. Compute how many products we can safely accumulate before
    // reducing. For modulus==0 (no modulus) we never reduce.
    // For modulus==1 reduce_every would be UINT32_MAX; inputs must already be
    // zero, so correctness is trivial.
    uint32_t reduce_every = 0xFFFFFFFFu;
    if (modulus > 1u) {
        const uint64_t max_prod =
            (uint64_t)(modulus - 1u) * (uint64_t)(modulus - 1u);
        if (max_prod != 0u) {
            uint64_t ke = (uint64_t)0xFFFFFFFFFFFFFFFFull / max_prod;
            if (ke > 1u) ke -= 1u;
            if (ke == 0u) ke = 1u;
            reduce_every = (ke > 0xFFFFFFFFu) ? 0xFFFFFFFFu : (uint32_t)ke;
        }
    }

    const uint32_t total_output_packets = div_ceil_u32(nr_rows, out_elems_per_write);
    if (total_output_packets == 0u) {
        return 0;
    }

    const uint32_t total_work_packets = nr_blocks * total_output_packets;
    const uint32_t work_packets_per_tasklet = div_ceil_u32(total_work_packets, NR_TASKLETS);
    const uint32_t work_start = tasklet_id * work_packets_per_tasklet;
    const uint32_t work_end =
        (work_start + work_packets_per_tasklet > total_work_packets)
            ? total_work_packets
            : (work_start + work_packets_per_tasklet);

    for (uint32_t work = work_start; work < work_end;) {
        const uint32_t blk = work / total_output_packets;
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
            const uint32_t base_row = packet * out_elems_per_write;
            const uint32_t tile_rows = tile_packets * out_elems_per_write;

            for (uint32_t r = 0; r < tile_rows; r++) {
                acc_tile[r] = 0ULL;
            }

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

                mram_read((__mram_ptr void const *)(block_B_base + read_col * sizeof(T)), cache_B, BLOCK_SIZE);

                for (uint32_t r = 0; r < tile_rows; r++) {
                    const uint32_t row = base_row + r;
                    if (row >= nr_rows) {
                        continue;
                    }

                    const uint32_t row_addr = block_A_base + row * n_size_pad * sizeof(T);
                    mram_read((__mram_ptr void const *)(row_addr + read_col * sizeof(T)), cache_A, BLOCK_SIZE);

                    uint64_t acc = acc_tile[r];
                    uint32_t run = 0u;
                    for (uint32_t k = 0; k < chunk_elems; k++) {
                        const uint32_t idx = cache_offset + k;
                        acc += (uint64_t)cache_A[idx] * (uint64_t)cache_B[idx];
                        if (++run >= reduce_every) {
                            acc = acc % modulus;
                            run = 0u;
                        }
                    }
                    // Ensure acc stays small enough to admit the next chunk's
                    // reduce_every products without overflow.
                    if (modulus != 0u) {
                        acc = acc % modulus;
                    }
                    acc_tile[r] = acc;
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

            mram_write(cache_C, (__mram_ptr void *)(block_C_base + base_row * sizeof(T)), tile_packets * 8u);
        }

        work += tile_packets;
    }

    return 0;
}