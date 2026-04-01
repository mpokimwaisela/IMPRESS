#include <stdint.h>

#include <alloc.h>
#include <barrier.h>
#include <built_ins.h>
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

/* Must stay noinline: DPU clang has been unreliable with byte-select
 * multiply builtins when they are inlined into hot loops. */
static __attribute__((noinline)) uint32_t dpu_mul_u8_u8(uint32_t a8, uint32_t b8) {
    uint32_t prod;
    __builtin_mul_ul_ul_rrr(prod, a8, b8);
    return prod;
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
    const uint32_t nr_residues = DPU_INPUT_ARGUMENTS.aux_data_0;

    if (nr_blocks == 0u || n_size == 0u || n_size_pad < n_size || nr_residues == 0u) {
        return 0;
    }

    const uint32_t elems_per_cache = BLOCK_SIZE;
    const uint32_t out_elems_per_write = 8u;
    const uint32_t rows_per_tile_max = PACKETS_PER_TILE * out_elems_per_write;

    /* MRAM layout:
     * A: [nr_residues][nr_blocks][max_rows][n_size_pad] (uint8_t)
     * B: [nr_residues][nr_blocks][n_size_pad]           (uint8_t)
     * C: [nr_residues][nr_blocks][max_rows]             (uint8_t)
     * meta: [nr_residues] rns_modulus_info_t, 8-byte aligned
     */
    const uint32_t matrix_block_bytes = max_rows * n_size_pad;
    const uint32_t matrix_plane_bytes = nr_blocks * matrix_block_bytes;
    const uint32_t matrix_bytes = nr_residues * matrix_plane_bytes;
    const uint32_t vector_block_bytes = n_size_pad;
    const uint32_t vector_plane_bytes = nr_blocks * vector_block_bytes;
    const uint32_t vector_bytes = nr_residues * vector_plane_bytes;
    const uint32_t output_block_bytes = max_rows;
    const uint32_t output_plane_bytes = nr_blocks * output_block_bytes;
    const uint32_t output_bytes = nr_residues * output_plane_bytes;

    const uint32_t mram_base_addr_A = (uint32_t)DPU_MRAM_HEAP_POINTER;
    const uint32_t mram_base_addr_B = mram_base_addr_A + matrix_bytes;
    const uint32_t mram_base_addr_C = mram_base_addr_B + vector_bytes;
    const uint32_t mram_rns_meta =
        (mram_base_addr_C + output_bytes + 7u) & ~7u;

    uint8_t *cache_A = (uint8_t *)mem_alloc(BLOCK_SIZE);
    uint8_t *cache_B = (uint8_t *)mem_alloc(BLOCK_SIZE);
    uint8_t *cache_C = (uint8_t *)mem_alloc(PACKETS_PER_TILE * 8u);
    uint32_t *acc_tile = (uint32_t *)mem_alloc(rows_per_tile_max * sizeof(uint32_t));
    const uint32_t meta_bytes = ((nr_residues * (uint32_t)sizeof(rns_modulus_info_t)) + 7u) & ~7u;
    rns_modulus_info_t *moduli = (rns_modulus_info_t *)mem_alloc(meta_bytes);
    if (cache_A == NULL || cache_B == NULL || cache_C == NULL ||
        acc_tile == NULL || moduli == NULL) {
        return 0;
    }

    mram_read((__mram_ptr void const *)mram_rns_meta, moduli, meta_bytes);

    const uint32_t total_output_packets = div_ceil_u32(nr_rows, out_elems_per_write);
    if (total_output_packets == 0u) {
        return 0;
    }

    const uint32_t total_work_packets = nr_residues * nr_blocks * total_output_packets;
    const uint32_t work_packets_per_tasklet = div_ceil_u32(total_work_packets, NR_TASKLETS);
    const uint32_t work_start = tasklet_id * work_packets_per_tasklet;
    const uint32_t work_end =
        (work_start + work_packets_per_tasklet > total_work_packets)
            ? total_work_packets
            : (work_start + work_packets_per_tasklet);

    for (uint32_t work = work_start; work < work_end;) {
        const uint32_t plane_block = work / total_output_packets;
        const uint32_t packet = work - plane_block * total_output_packets;
        const uint32_t plane = plane_block / nr_blocks;
        const uint32_t blk = plane_block - plane * nr_blocks;

        const uint32_t plane_A_base = mram_base_addr_A + plane * matrix_plane_bytes;
        const uint32_t plane_B_base = mram_base_addr_B + plane * vector_plane_bytes;
        const uint32_t plane_C_base = mram_base_addr_C + plane * output_plane_bytes;
        const uint32_t block_A_base = plane_A_base + blk * matrix_block_bytes;
        const uint32_t block_B_base = plane_B_base + blk * vector_block_bytes;
        const uint32_t block_C_base = plane_C_base + blk * output_block_bytes;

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
            const uint8_t modulus = moduli[plane].modulus;

            for (uint32_t r = 0; r < tile_rows; ++r) {
                acc_tile[r] = 0u;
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

                mram_read((__mram_ptr void const *)(block_B_base + read_col),
                          cache_B, BLOCK_SIZE);

                uint32_t row_addr = block_A_base + base_row * n_size_pad;
                for (uint32_t r = 0; r < tile_rows; ++r) {
                    const uint32_t row = base_row + r;
                    if (row >= nr_rows) {
                        row_addr += n_size_pad;
                        continue;
                    }

                    mram_read((__mram_ptr void const *)(row_addr + read_col),
                              cache_A, BLOCK_SIZE);

                    uint32_t acc = acc_tile[r];
                    for (uint32_t k = 0; k < chunk_elems; ++k) {
                        const uint32_t idx = cache_offset + k;
                        acc += dpu_mul_u8_u8(cache_A[idx], cache_B[idx]);
                    }
                    acc_tile[r] = acc;
                    row_addr += n_size_pad;
                }
            }

            for (uint32_t r = 0; r < tile_rows; ++r) {
                const uint32_t row = base_row + r;
                cache_C[r] = (row < nr_rows) ? (uint8_t)(acc_tile[r] % modulus) : 0u;
            }

            mram_write(cache_C,
                       (__mram_ptr void *)(block_C_base + base_row),
                       tile_packets * 8u);
        }

        work += tile_packets;
    }

    return 0;
}
