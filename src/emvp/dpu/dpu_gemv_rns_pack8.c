#include <stdint.h>

#include "common.h"
#include <alloc.h>
#include <barrier.h>
#include <built_ins.h>
#include <defs.h>
#include <mram.h>

__host dpu_arguments_t DPU_INPUT_ARGUMENTS;

BARRIER_INIT(global_barrier, NR_TASKLETS);

#define RNS_PACK8_ROWS 8u
#define RNS_PACK8_ROWS_LOG2 3u
#define RNS_PACK8_COLS_PER_CHUNK (BLOCK_SIZE / RNS_PACK8_ROWS)
#define RNS_PACK8_BATCH_COLS 4u
#define RNS_PACK8_BATCH_A_STRIDE (RNS_PACK8_BATCH_COLS << RNS_PACK8_ROWS_LOG2)

static inline uint32_t div_ceil_u32(uint32_t num, uint32_t den) {
  return (num + den - 1u) / den;
}

#define DPU_MUL_U16_U16_INTO(dst, a16, b16)                                     \
  do {                                                                          \
    uint32_t mul_p00_, mul_p01_, mul_p10_, mul_p11_;                           \
    __builtin_mul_ul_ul_rrr(mul_p00_, a16, b16);                               \
    __builtin_mul_ul_uh_rrr(mul_p01_, a16, b16);                               \
    __builtin_mul_uh_ul_rrr(mul_p10_, a16, b16);                               \
    __builtin_mul_uh_uh_rrr(mul_p11_, a16, b16);                               \
    (dst) = mul_p00_ + ((mul_p01_ + mul_p10_) << 8) + (mul_p11_ << 16);        \
  } while (0)

#define DPU_ACCUMULATE_U8X8_SUMS(sum0, sum1, sum2, sum3, sum4, sum5, sum6,     \
                                 sum7, vals, scalar)                            \
  do {                                                                          \
    const uint64_t packed = *((const uint64_t *)(const void *)(vals));          \
    uint32_t lo = (uint32_t)packed;                                             \
    uint32_t hi = (uint32_t)(packed >> 32);                                     \
    uint32_t prod;                                                              \
                                                                                \
    __builtin_mul_ul_ul_rrr(prod, lo, scalar);                                  \
    (sum0) += prod;                                                             \
    __builtin_mul_uh_ul_rrr(prod, lo, scalar);                                  \
    (sum1) += prod;                                                             \
                                                                                \
    lo >>= 16;                                                                  \
    __builtin_mul_ul_ul_rrr(prod, lo, scalar);                                  \
    (sum2) += prod;                                                             \
    __builtin_mul_uh_ul_rrr(prod, lo, scalar);                                  \
    (sum3) += prod;                                                             \
                                                                                \
    __builtin_mul_ul_ul_rrr(prod, hi, scalar);                                  \
    (sum4) += prod;                                                             \
    __builtin_mul_uh_ul_rrr(prod, hi, scalar);                                  \
    (sum5) += prod;                                                             \
                                                                                \
    hi >>= 16;                                                                  \
    __builtin_mul_ul_ul_rrr(prod, hi, scalar);                                  \
    (sum6) += prod;                                                             \
    __builtin_mul_uh_ul_rrr(prod, hi, scalar);                                  \
    (sum7) += prod;                                                             \
  } while (0)

static __attribute__((noinline)) void
dpu_accumulate_u8x8_batch4(uint32_t *acc, const uint8_t *vals, uint32_t scalar0,
                           uint32_t scalar1, uint32_t scalar2,
                           uint32_t scalar3) {
  uint32_t sum0 = 0u, sum1 = 0u, sum2 = 0u, sum3 = 0u;
  uint32_t sum4 = 0u, sum5 = 0u, sum6 = 0u, sum7 = 0u;
  const uint8_t *vals1 = vals + RNS_PACK8_ROWS;
  const uint8_t *vals2 = vals1 + RNS_PACK8_ROWS;
  const uint8_t *vals3 = vals2 + RNS_PACK8_ROWS;

  DPU_ACCUMULATE_U8X8_SUMS(sum0, sum1, sum2, sum3, sum4, sum5, sum6, sum7, vals,
                           scalar0);
  DPU_ACCUMULATE_U8X8_SUMS(sum0, sum1, sum2, sum3, sum4, sum5, sum6, sum7, vals1,
                           scalar1);
  DPU_ACCUMULATE_U8X8_SUMS(sum0, sum1, sum2, sum3, sum4, sum5, sum6, sum7, vals2,
                           scalar2);
  DPU_ACCUMULATE_U8X8_SUMS(sum0, sum1, sum2, sum3, sum4, sum5, sum6, sum7, vals3,
                           scalar3);

  acc[0] += sum0;
  acc[1] += sum1;
  acc[2] += sum2;
  acc[3] += sum3;
  acc[4] += sum4;
  acc[5] += sum5;
  acc[6] += sum6;
  acc[7] += sum7;
}

#undef DPU_ACCUMULATE_U8X8_SUMS

static inline uint32_t barrett_reduce_u16(uint32_t value, uint32_t modulus,
                                          uint32_t barrett_mu) {
  uint32_t q;
  uint32_t r;

  DPU_MUL_U16_U16_INTO(q, value, barrett_mu);
  q >>= 16;
  DPU_MUL_U16_U16_INTO(r, q, modulus);
  r = value - r;
  if (r >= modulus) {
    r -= modulus;
  }
  return r;
}

static inline uint8_t reduce_u32_mod_small(uint32_t value, uint32_t modulus,
                                           uint32_t barrett_mu) {
  uint32_t r = value >> 24;
  r = barrett_reduce_u16((r << 8) | ((value >> 16) & 0xFFu), modulus,
                         barrett_mu);
  r = barrett_reduce_u16((r << 8) | ((value >> 8) & 0xFFu), modulus,
                         barrett_mu);
  r = barrett_reduce_u16((r << 8) | (value & 0xFFu), modulus, barrett_mu);
  return (uint8_t)r;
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

  if (nr_blocks == 0u || n_size == 0u || n_size_pad < n_size ||
      nr_rows == 0u || nr_residues == 0u ||
      (max_rows & (RNS_PACK8_ROWS - 1u)) != 0u ||
      (n_size_pad & (RNS_PACK8_COLS_PER_CHUNK - 1u)) != 0u) {
    return 0;
  }

  const uint32_t row_groups_per_block = max_rows >> RNS_PACK8_ROWS_LOG2;
  const uint32_t group_stride_bytes = n_size_pad << RNS_PACK8_ROWS_LOG2;

  /* MRAM layout:
   * A: [nr_residues][nr_blocks][row_group][n_size_pad][8] (uint8_t)
   * B: [nr_residues][nr_blocks][n_size_pad]               (uint8_t)
   * C: [nr_residues][nr_blocks][max_rows]                 (uint8_t)
   * meta: [nr_residues] rns_modulus_info_t, 8-byte aligned
   *
   * Tasklet WRAM allocations stay under the 2048-byte budget:
   *   cache_A = BLOCK_SIZE (256 B with BL=8)
   *   cache_B = n_size_pad
   *   moduli  = nr_residues * sizeof(rns_modulus_info_t), padded to 8 bytes
   * Accumulators and the 8-byte output packet stay on the stack.
   */
  const uint32_t matrix_block_bytes = row_groups_per_block * group_stride_bytes;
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
  const uint32_t mram_rns_meta = (mram_base_addr_C + output_bytes + 7u) & ~7u;

  uint8_t *cache_A = (uint8_t *)mem_alloc(BLOCK_SIZE);
  uint8_t *cache_B = (uint8_t *)mem_alloc(n_size_pad);
  const uint32_t meta_bytes = ((nr_residues * (uint32_t)sizeof(rns_modulus_info_t)) + 7u) & ~7u;
  rns_modulus_info_t *moduli = (rns_modulus_info_t *)mem_alloc(meta_bytes);

  if (cache_A == NULL || cache_B == NULL || moduli == NULL) {
    return 0;
  }

  mram_read((__mram_ptr void const *)mram_rns_meta, moduli, meta_bytes);

  const uint32_t total_work_packets =
      nr_residues * nr_blocks * row_groups_per_block;
  const uint32_t work_packets_per_tasklet =
      div_ceil_u32(total_work_packets, NR_TASKLETS);
  const uint32_t work_start = tasklet_id * work_packets_per_tasklet;
  const uint32_t work_end =
      (work_start + work_packets_per_tasklet > total_work_packets)
          ? total_work_packets
          : (work_start + work_packets_per_tasklet);

  uint32_t work = work_start;
  if (work < work_end) {
    const uint32_t plane_block = work / row_groups_per_block;
    uint32_t packet = work - plane_block * row_groups_per_block;
    const uint32_t plane = plane_block / nr_blocks;
    uint32_t blocks_left_in_plane =
        nr_blocks - (plane_block - plane * nr_blocks);

    uint32_t block_A_base = mram_base_addr_A + plane_block * matrix_block_bytes;
    uint32_t block_B_base = mram_base_addr_B + plane_block * vector_block_bytes;
    uint32_t block_C_base = mram_base_addr_C + plane_block * output_block_bytes;
    uint32_t group_addr = block_A_base + packet * group_stride_bytes;
    uint32_t out_addr = block_C_base + (packet << RNS_PACK8_ROWS_LOG2);
    const rns_modulus_info_t *modulus_info = &moduli[plane];
    uint32_t modulus = modulus_info->modulus;
    uint32_t barrett_mu = modulus_info->barrett_mu;

    mram_read((__mram_ptr void const *)block_B_base, cache_B, n_size_pad);

    while (work < work_end) {
      uint32_t acc[8] = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
      __dma_aligned uint8_t cache_C[8];
      uint32_t a_chunk_addr = group_addr;
      const uint8_t *b_ptr = cache_B;

      for (uint32_t col = 0; col < n_size_pad; col += RNS_PACK8_COLS_PER_CHUNK) {
        mram_read((__mram_ptr void const *)a_chunk_addr, cache_A, BLOCK_SIZE);
        a_chunk_addr += BLOCK_SIZE;

        const uint8_t *a_ptr = cache_A;
        uint32_t k = 0u;
        for (; k + RNS_PACK8_BATCH_COLS <= RNS_PACK8_COLS_PER_CHUNK;
             k += RNS_PACK8_BATCH_COLS) {
          dpu_accumulate_u8x8_batch4(acc, a_ptr, b_ptr[0], b_ptr[1], b_ptr[2],
                                     b_ptr[3]);
          a_ptr += RNS_PACK8_BATCH_A_STRIDE;
          b_ptr += RNS_PACK8_BATCH_COLS;
        }
      }

      for (uint32_t lane = 0; lane < RNS_PACK8_ROWS; ++lane) {
        cache_C[lane] = reduce_u32_mod_small(acc[lane], modulus, barrett_mu);
      }

      mram_write(cache_C, (__mram_ptr void *)out_addr, RNS_PACK8_ROWS);

      ++work;
      ++packet;
      if (work >= work_end) {
        break;
      }

      if (packet == row_groups_per_block) {
        packet = 0u;
        block_A_base += matrix_block_bytes;
        block_B_base += vector_block_bytes;
        block_C_base += output_block_bytes;

        --blocks_left_in_plane;
        if (blocks_left_in_plane == 0u) {
          blocks_left_in_plane = nr_blocks;
          ++modulus_info;
          modulus = modulus_info->modulus;
          barrett_mu = modulus_info->barrett_mu;
        }

        mram_read((__mram_ptr void const *)block_B_base, cache_B, n_size_pad);
        group_addr = block_A_base;
        out_addr = block_C_base;
      } else {
        group_addr += group_stride_bytes;
        out_addr += RNS_PACK8_ROWS;
      }
    }
  }

  return 0;
}
