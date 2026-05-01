#include <stdint.h>

#include <alloc.h>
#include <barrier.h>
#include <defs.h>
#include <mram.h>
#include <built_ins.h>
#include "common.h"

__host dpu_arguments_t DPU_INPUT_ARGUMENTS;

BARRIER_INIT(global_barrier, NR_TASKLETS);

#define FERMAT_P 65537u
#define T_BYTES_LOG2 2u
#define FERMAT_PACK_ROWS 8u
#define FERMAT_PACK_ROWS_LOG2 3u

#ifndef GROUPS_PER_TILE
#define GROUPS_PER_TILE 16u
#endif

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

#define ACCUM_FERMAT_PRODUCT_WITH_B(sum_lo, sum_hi, aval, b_)               \
    do {                                                                    \
        const uint32_t a_ = (aval);                                         \
        if (__builtin_expect((a_ | (b_)) >> 16, 0)) {                       \
            (sum_lo) += fermat_mul_highbit(a_, (b_));                       \
        } else {                                                            \
            const uint32_t prod_ = dpu_mul_u16_u16(a_, (b_));               \
            (sum_lo) += prod_ & 0xFFFFu;                                    \
            (sum_hi) += prod_ >> 16;                                        \
        }                                                                   \
    } while (0)

static inline void accumulate_pack4(uint32_t *acc,
                                    const T *cache_A,
                                    const T *cache_B,
                                    uint32_t chunk_elems,
                                    uint32_t lane_base) {
    uint32_t sum_lo0 = 0u, sum_hi0 = 0u;
    uint32_t sum_lo1 = 0u, sum_hi1 = 0u;
    uint32_t sum_lo2 = 0u, sum_hi2 = 0u;
    uint32_t sum_lo3 = 0u, sum_hi3 = 0u;
    const T *ap = cache_A + lane_base;
    const T *bp = cache_B;

    for (uint32_t k = 0; k < chunk_elems; ++k) {
        const uint32_t b = *bp++;
        ACCUM_FERMAT_PRODUCT_WITH_B(sum_lo0, sum_hi0, ap[0], b);
        ACCUM_FERMAT_PRODUCT_WITH_B(sum_lo1, sum_hi1, ap[1], b);
        ACCUM_FERMAT_PRODUCT_WITH_B(sum_lo2, sum_hi2, ap[2], b);
        ACCUM_FERMAT_PRODUCT_WITH_B(sum_lo3, sum_hi3, ap[3], b);
        ap += FERMAT_PACK_ROWS;
    }

    acc[lane_base + 0u] =
        fermat_add(acc[lane_base + 0u], fermat_reduce_diff(sum_lo0, sum_hi0));
    acc[lane_base + 1u] =
        fermat_add(acc[lane_base + 1u], fermat_reduce_diff(sum_lo1, sum_hi1));
    acc[lane_base + 2u] =
        fermat_add(acc[lane_base + 2u], fermat_reduce_diff(sum_lo2, sum_hi2));
    acc[lane_base + 3u] =
        fermat_add(acc[lane_base + 3u], fermat_reduce_diff(sum_lo3, sum_hi3));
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

    if (nr_blocks == 0u || n_size == 0u || nr_rows == 0u ||
        n_size_pad < n_size || modulus != FERMAT_P ||
        (max_rows & (FERMAT_PACK_ROWS - 1u)) != 0u) {
        return 0;
    }

    const uint32_t elems_per_cache =
        BLOCK_SIZE >> (T_BYTES_LOG2 + FERMAT_PACK_ROWS_LOG2);
    const uint32_t row_groups_per_block = max_rows >> FERMAT_PACK_ROWS_LOG2;
    const uint32_t total_output_groups = div_ceil_u32(nr_rows, FERMAT_PACK_ROWS);
    const uint32_t row_group_stride = n_size_pad << (T_BYTES_LOG2 + FERMAT_PACK_ROWS_LOG2);

    const uint32_t matrix_block_bytes = row_groups_per_block * row_group_stride;
    const uint32_t matrix_bytes = nr_blocks * matrix_block_bytes;
    const uint32_t vector_block_bytes = n_size_pad << T_BYTES_LOG2;
    const uint32_t vector_bytes = nr_blocks * vector_block_bytes;
    const uint32_t output_block_bytes = max_rows << T_BYTES_LOG2;

    const uint32_t mram_base_addr_A = (uint32_t)DPU_MRAM_HEAP_POINTER;
    const uint32_t mram_base_addr_B = mram_base_addr_A + matrix_bytes;
    const uint32_t mram_base_addr_C = mram_base_addr_B + vector_bytes;

    T *cache_A = (T *)mem_alloc(BLOCK_SIZE);
    T *cache_B = (T *)mem_alloc(BLOCK_SIZE >> FERMAT_PACK_ROWS_LOG2);
    T *cache_C = (T *)mem_alloc(FERMAT_PACK_ROWS * sizeof(T));
    uint32_t *acc32 =
        (uint32_t *)mem_alloc(GROUPS_PER_TILE * FERMAT_PACK_ROWS * sizeof(uint32_t));
    if (cache_A == NULL || cache_B == NULL || cache_C == NULL || acc32 == NULL) {
        return 0;
    }

    const uint32_t total_work_groups = nr_blocks * total_output_groups;
#ifdef NR_TASKLETS_LOG2
    const uint32_t work_groups_per_tasklet =
        (total_work_groups + NR_TASKLETS - 1u) >> NR_TASKLETS_LOG2;
#else
    const uint32_t work_groups_per_tasklet =
        div_ceil_u32(total_work_groups, NR_TASKLETS);
#endif
    const uint32_t work_start = tasklet_id * work_groups_per_tasklet;
    const uint32_t work_end =
        (work_start + work_groups_per_tasklet > total_work_groups)
            ? total_work_groups
            : (work_start + work_groups_per_tasklet);

    if (work_start >= work_end) {
        return 0;
    }

    uint32_t cur_blk = work_start / total_output_groups;
    uint32_t cur_group = work_start - cur_blk * total_output_groups;
    uint32_t work_remaining = work_end - work_start;

    uint32_t block_A_base = mram_base_addr_A + cur_blk * matrix_block_bytes;
    uint32_t block_B_base = mram_base_addr_B + cur_blk * vector_block_bytes;
    uint32_t block_C_base = mram_base_addr_C + cur_blk * output_block_bytes;

    while (work_remaining > 0u) {
        uint32_t tile_groups = GROUPS_PER_TILE;
        const uint32_t remain_block = total_output_groups - cur_group;
        if (tile_groups > remain_block) {
            tile_groups = remain_block;
        }
        if (tile_groups > work_remaining) {
            tile_groups = work_remaining;
        }

        const uint32_t tile_rows = tile_groups << FERMAT_PACK_ROWS_LOG2;
        const uint32_t base_row = cur_group << FERMAT_PACK_ROWS_LOG2;

        for (uint32_t r = 0; r < tile_rows; ++r) {
            acc32[r] = 0u;
        }

        for (uint32_t col = 0; col < n_size; col += elems_per_cache) {
            const uint32_t remain = n_size - col;
            const uint32_t chunk_elems =
                (remain > elems_per_cache) ? elems_per_cache : remain;
            const uint32_t read_elems = (chunk_elems + 1u) & ~1u;
            const uint32_t read_B_bytes = read_elems << T_BYTES_LOG2;
            const uint32_t read_A_bytes =
                read_elems << (T_BYTES_LOG2 + FERMAT_PACK_ROWS_LOG2);

            mram_read((__mram_ptr void const *)(block_B_base + (col << T_BYTES_LOG2)),
                      cache_B, read_B_bytes);

            uint32_t group_addr =
                block_A_base +
                (cur_group * row_group_stride) +
                (col << (T_BYTES_LOG2 + FERMAT_PACK_ROWS_LOG2));
            for (uint32_t g = 0; g < tile_groups; ++g) {
                mram_read((__mram_ptr void const *)group_addr,
                          cache_A, read_A_bytes);

                uint32_t *acc = acc32 + (g << FERMAT_PACK_ROWS_LOG2);
                accumulate_pack4(acc, cache_A, cache_B, chunk_elems, 0u);
                accumulate_pack4(acc, cache_A, cache_B, chunk_elems, 4u);

                group_addr += row_group_stride;
            }
        }

        uint32_t out_addr =
            block_C_base + (base_row << T_BYTES_LOG2);
        for (uint32_t g = 0; g < tile_groups; ++g) {
            const uint32_t row = base_row + (g << FERMAT_PACK_ROWS_LOG2);
            uint32_t *acc = acc32 + (g << FERMAT_PACK_ROWS_LOG2);
            for (uint32_t lane = 0; lane < FERMAT_PACK_ROWS; ++lane) {
                cache_C[lane] = (row + lane < nr_rows) ? (T)acc[lane] : 0u;
            }
            mram_write(cache_C, (__mram_ptr void *)out_addr,
                       FERMAT_PACK_ROWS * sizeof(T));
            out_addr += FERMAT_PACK_ROWS * sizeof(T);
        }

        cur_group += tile_groups;
        work_remaining -= tile_groups;
        if (cur_group >= total_output_groups) {
            cur_group = 0u;
            ++cur_blk;
            block_A_base += matrix_block_bytes;
            block_B_base += vector_block_bytes;
            block_C_base += output_block_bytes;
        }
    }

    return 0;
}
