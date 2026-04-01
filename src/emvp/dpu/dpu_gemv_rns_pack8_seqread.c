#include <stdint.h>

#include "common.h"
#include <alloc.h>
#include <barrier.h>
#include <built_ins.h>
#include <defs.h>
#include <mram.h>
#define SEQREAD_CACHE_SIZE 1024
#include <seqread.h>

__host dpu_arguments_t DPU_INPUT_ARGUMENTS;

BARRIER_INIT(global_barrier, NR_TASKLETS);

#define RNS_SEQREAD_ROWS 8u
#define RNS_SEQREAD_ROWS_LOG2 3u
#define RNS_SEQREAD_BATCH_COLS 4u
#define RNS_SEQREAD_BATCH_BYTES (RNS_SEQREAD_ROWS * RNS_SEQREAD_BATCH_COLS)
#define RNS_SEQREAD_CACHE_COLS (SEQREAD_CACHE_SIZE / RNS_SEQREAD_ROWS)
#define RNS_SEQREAD_CACHE_BATCHES (RNS_SEQREAD_CACHE_COLS / RNS_SEQREAD_BATCH_COLS)
#define RNS_U24_REDUCTION_MAX_COLS 268u

_Static_assert((SEQREAD_CACHE_SIZE % RNS_SEQREAD_BATCH_BYTES) == 0u,
               "seqread cache size must be divisible by the 4-column batch size");

static inline uint32_t div_ceil_u32(uint32_t num, uint32_t den)
{
  return (num + den - 1u) / den;
}

#define DPU_MUL_U16_U16_INTO(dst, a16, b16)                             \
  do                                                                    \
  {                                                                     \
    uint32_t mul_p00_, mul_p01_, mul_p10_, mul_p11_;                    \
    __builtin_mul_ul_ul_rrr(mul_p00_, a16, b16);                        \
    __builtin_mul_ul_uh_rrr(mul_p01_, a16, b16);                        \
    __builtin_mul_uh_ul_rrr(mul_p10_, a16, b16);                        \
    __builtin_mul_uh_uh_rrr(mul_p11_, a16, b16);                        \
    (dst) = mul_p00_ + ((mul_p01_ + mul_p10_) << 8) + (mul_p11_ << 16); \
  } while (0)

#define DPU_ACCUMULATE_U8X8_SEQREAD_SUMS(sum0, sum1, sum2, sum3, sum4, sum5, \
                                         sum6, sum7, vals, scalar)           \
  do                                                                         \
  {                                                                          \
    const uint64_t packed_ = *((const uint64_t *)(const void *)(vals));      \
    uint32_t lo_ = (uint32_t)packed_;                                        \
    uint32_t hi_ = (uint32_t)(packed_ >> 32);                                \
    uint32_t prod_;                                                          \
                                                                             \
    __builtin_mul_ul_ul_rrr(prod_, lo_, scalar);                             \
    (sum0) += prod_;                                                         \
    __builtin_mul_uh_ul_rrr(prod_, lo_, scalar);                             \
    (sum1) += prod_;                                                         \
                                                                             \
    lo_ >>= 16;                                                              \
    __builtin_mul_ul_ul_rrr(prod_, lo_, scalar);                             \
    (sum2) += prod_;                                                         \
    __builtin_mul_uh_ul_rrr(prod_, lo_, scalar);                             \
    (sum3) += prod_;                                                         \
                                                                             \
    __builtin_mul_ul_ul_rrr(prod_, hi_, scalar);                             \
    (sum4) += prod_;                                                         \
    __builtin_mul_uh_ul_rrr(prod_, hi_, scalar);                             \
    (sum5) += prod_;                                                         \
                                                                             \
    hi_ >>= 16;                                                              \
    __builtin_mul_ul_ul_rrr(prod_, hi_, scalar);                             \
    (sum6) += prod_;                                                         \
    __builtin_mul_uh_ul_rrr(prod_, hi_, scalar);                             \
    (sum7) += prod_;                                                         \
  } while (0)

#define DPU_ACCUMULATE_U8X8_BATCH4_SEQREAD_SUMS(                               \
    sum0, sum1, sum2, sum3, sum4, sum5, sum6, sum7, vals, scalar0, scalar1,    \
    scalar2, scalar3)                                                          \
  do                                                                           \
  {                                                                            \
    const uint8_t *vals1_ = (vals) + RNS_SEQREAD_ROWS;                         \
    const uint8_t *vals2_ = vals1_ + RNS_SEQREAD_ROWS;                         \
    const uint8_t *vals3_ = vals2_ + RNS_SEQREAD_ROWS;                         \
                                                                               \
    DPU_ACCUMULATE_U8X8_SEQREAD_SUMS(sum0, sum1, sum2, sum3, sum4, sum5, sum6, \
                                     sum7, (vals), (scalar0));                 \
    DPU_ACCUMULATE_U8X8_SEQREAD_SUMS(sum0, sum1, sum2, sum3, sum4, sum5, sum6, \
                                     sum7, vals1_, (scalar1));                 \
    DPU_ACCUMULATE_U8X8_SEQREAD_SUMS(sum0, sum1, sum2, sum3, sum4, sum5, sum6, \
                                     sum7, vals2_, (scalar2));                 \
    DPU_ACCUMULATE_U8X8_SEQREAD_SUMS(sum0, sum1, sum2, sum3, sum4, sum5, sum6, \
                                     sum7, vals3_, (scalar3));                 \
  } while (0)

static inline uint32_t barrett_reduce_u16(uint32_t value, uint32_t modulus,
                                          uint32_t barrett_mu)
{
  uint32_t q;
  uint32_t r;

  DPU_MUL_U16_U16_INTO(q, value, barrett_mu);
  q >>= 16;
  DPU_MUL_U16_U16_INTO(r, q, modulus);
  r = value - r;
  if (r >= modulus)
  {
    r -= modulus;
  }
  return r;
}

static inline uint8_t reduce_u32_mod_small(uint32_t value, uint32_t modulus,
                                           uint32_t barrett_mu)
{
  uint32_t r = value >> 24;
  r = barrett_reduce_u16((r << 8) | ((value >> 16) & 0xFFu), modulus,
                         barrett_mu);
  r = barrett_reduce_u16((r << 8) | ((value >> 8) & 0xFFu), modulus,
                         barrett_mu);
  r = barrett_reduce_u16((r << 8) | (value & 0xFFu), modulus, barrett_mu);
  return (uint8_t)r;
}

static inline uint8_t reduce_u24_mod_small(uint32_t value, uint32_t modulus,
                                           uint32_t barrett_mu)
{
  uint32_t r = barrett_reduce_u16(value >> 8, modulus, barrett_mu);
  r = barrett_reduce_u16((r << 8) | (value & 0xFFu), modulus, barrett_mu);
  return (uint8_t)r;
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
  const uint32_t nr_residues = DPU_INPUT_ARGUMENTS.aux_data_0;
  const uint32_t use_u24_reduction = (n_size <= RNS_U24_REDUCTION_MAX_COLS);

  if (nr_blocks == 0u || n_size == 0u || n_size_pad < n_size ||
      nr_rows == 0u || nr_residues == 0u ||
      (max_rows & (RNS_SEQREAD_ROWS - 1u)) != 0u)
  {
    return 0;
  }

  const uint32_t row_groups_per_block = max_rows >> RNS_SEQREAD_ROWS_LOG2;
  const uint32_t row_group_stride_bytes = n_size_pad << RNS_SEQREAD_ROWS_LOG2;

  /* MRAM layout:
   * A: [nr_residues][nr_blocks][row_group][n_size_pad][8] (uint8_t)
   * B: [nr_residues][nr_blocks][n_size_pad]               (uint8_t)
   * C: [nr_residues][nr_blocks][max_rows]                 (uint8_t)
   * meta: [nr_residues] rns_modulus_info_t, 8-byte aligned
   *
   * The hot loop walks A through a 1024-byte seqread cache in 32-byte
   * [4 columns][8 rows] batches. It stops at n_size, so any host padding is
   * present only to satisfy MRAM/seqread alignment, not to add arithmetic.
   */
  const uint32_t matrix_block_bytes =
      row_groups_per_block * row_group_stride_bytes;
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

  seqreader_buffer_t cache_A = seqread_alloc();
  uint8_t *cache_B = (uint8_t *)mem_alloc(n_size_pad);
  const uint32_t meta_bytes =
      ((nr_residues * (uint32_t)sizeof(rns_modulus_info_t)) + 7u) & ~7u;
  rns_modulus_info_t *moduli = (rns_modulus_info_t *)mem_alloc(meta_bytes);

  if (cache_A == 0u || cache_B == NULL || moduli == NULL)
  {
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
  if (work < work_end)
  {
    const uint32_t plane_block = work / row_groups_per_block;
    uint32_t packet = work - plane_block * row_groups_per_block;
    const uint32_t plane = plane_block / nr_blocks;
    uint32_t blocks_left_in_plane =
        nr_blocks - (plane_block - plane * nr_blocks);

    uint32_t block_A_base = mram_base_addr_A + plane_block * matrix_block_bytes;
    uint32_t block_B_base = mram_base_addr_B + plane_block * vector_block_bytes;
    uint32_t block_C_base = mram_base_addr_C + plane_block * output_block_bytes;
    uint32_t group_addr = block_A_base + packet * row_group_stride_bytes;
    uint32_t out_addr = block_C_base + (packet << RNS_SEQREAD_ROWS_LOG2);
    const rns_modulus_info_t *modulus_info = &moduli[plane];
    uint32_t modulus = modulus_info->modulus;
    uint32_t barrett_mu = modulus_info->barrett_mu;

    mram_read((__mram_ptr void const *)block_B_base, cache_B, n_size_pad);

    while (work < work_end)
    {
      __dma_aligned uint8_t cache_C[8];
      const uint8_t *b_ptr = cache_B;
      seqreader_t reader_A;
      uint8_t *a_ptr =
          (uint8_t *)seqread_init(cache_A, (__mram_ptr void *)group_addr,
                                  &reader_A);
      const uint8_t *cache_A_limit =
          (const uint8_t *)((uintptr_t)cache_A + SEQREAD_CACHE_SIZE);
      uint32_t full_batches_left = n_size >> 2;
      uint32_t tail_cols_left = n_size & (RNS_SEQREAD_BATCH_COLS - 1u);
      uint32_t available_batches = 0u;
      uint32_t batches_this_slice = 0u;
      uint32_t sum0 = 0u, sum1 = 0u, sum2 = 0u, sum3 = 0u;
      uint32_t sum4 = 0u, sum5 = 0u, sum6 = 0u, sum7 = 0u;

      while (full_batches_left != 0u)
      {
        available_batches = (uint32_t)(cache_A_limit - a_ptr) >> 5;
        batches_this_slice = available_batches;
        if (batches_this_slice > full_batches_left)
        {
          batches_this_slice = full_batches_left;
        }

        for (uint32_t batch = 0u; batch != batches_this_slice; ++batch)
        {
          const uint32_t packed_b = *((const uint32_t *)(const void *)b_ptr);
          DPU_ACCUMULATE_U8X8_BATCH4_SEQREAD_SUMS(
              sum0, sum1, sum2, sum3, sum4, sum5, sum6, sum7, a_ptr,
              packed_b & 0xFFu, (packed_b >> 8) & 0xFFu,
              (packed_b >> 16) & 0xFFu, packed_b >> 24);
          b_ptr += RNS_SEQREAD_BATCH_COLS;
          if ((batch + 1u) != batches_this_slice)
          {
            a_ptr += RNS_SEQREAD_BATCH_BYTES;
          }
        }

        full_batches_left -= batches_this_slice;
        if (full_batches_left != 0u)
        {
          a_ptr = (uint8_t *)seqread_get(a_ptr, RNS_SEQREAD_BATCH_BYTES,
                                         &reader_A);
        }
      }

      if (tail_cols_left != 0u && batches_this_slice != 0u)
      {
        if (available_batches > batches_this_slice)
        {
          a_ptr += RNS_SEQREAD_BATCH_BYTES;
        }
        else
        {
          a_ptr = (uint8_t *)seqread_get(a_ptr, RNS_SEQREAD_BATCH_BYTES,
                                         &reader_A);
        }
      }

      if (tail_cols_left == 1u)
      {
        DPU_ACCUMULATE_U8X8_SEQREAD_SUMS(sum0, sum1, sum2, sum3, sum4, sum5,
                                         sum6, sum7, a_ptr, *b_ptr);
      }
      else
      {
        while (tail_cols_left != 0u)
        {
          DPU_ACCUMULATE_U8X8_SEQREAD_SUMS(sum0, sum1, sum2, sum3, sum4, sum5,
                                           sum6, sum7, a_ptr, *b_ptr);
          ++b_ptr;
          --tail_cols_left;
          if (tail_cols_left != 0u)
          {
            a_ptr += RNS_SEQREAD_ROWS;
          }
        }
      }

      if (use_u24_reduction != 0u)
      {
        cache_C[0] = reduce_u24_mod_small(sum0, modulus, barrett_mu);
        cache_C[1] = reduce_u24_mod_small(sum1, modulus, barrett_mu);
        cache_C[2] = reduce_u24_mod_small(sum2, modulus, barrett_mu);
        cache_C[3] = reduce_u24_mod_small(sum3, modulus, barrett_mu);
        cache_C[4] = reduce_u24_mod_small(sum4, modulus, barrett_mu);
        cache_C[5] = reduce_u24_mod_small(sum5, modulus, barrett_mu);
        cache_C[6] = reduce_u24_mod_small(sum6, modulus, barrett_mu);
        cache_C[7] = reduce_u24_mod_small(sum7, modulus, barrett_mu);
      }
      else
      {
        cache_C[0] = reduce_u32_mod_small(sum0, modulus, barrett_mu);
        cache_C[1] = reduce_u32_mod_small(sum1, modulus, barrett_mu);
        cache_C[2] = reduce_u32_mod_small(sum2, modulus, barrett_mu);
        cache_C[3] = reduce_u32_mod_small(sum3, modulus, barrett_mu);
        cache_C[4] = reduce_u32_mod_small(sum4, modulus, barrett_mu);
        cache_C[5] = reduce_u32_mod_small(sum5, modulus, barrett_mu);
        cache_C[6] = reduce_u32_mod_small(sum6, modulus, barrett_mu);
        cache_C[7] = reduce_u32_mod_small(sum7, modulus, barrett_mu);
      }

      mram_write(cache_C, (__mram_ptr void *)out_addr, RNS_SEQREAD_ROWS);

      ++work;
      ++packet;
      if (work >= work_end)
      {
        break;
      }

      if (packet == row_groups_per_block)
      {
        packet = 0u;
        block_A_base += matrix_block_bytes;
        block_B_base += vector_block_bytes;
        block_C_base += output_block_bytes;

        --blocks_left_in_plane;
        if (blocks_left_in_plane == 0u)
        {
          blocks_left_in_plane = nr_blocks;
          ++modulus_info;
          modulus = modulus_info->modulus;
          barrett_mu = modulus_info->barrett_mu;
        }

        mram_read((__mram_ptr void const *)block_B_base, cache_B, n_size_pad);
        group_addr = block_A_base;
        out_addr = block_C_base;
      }
      else
      {
        group_addr += row_group_stride_bytes;
        out_addr += RNS_SEQREAD_ROWS;
      }
    }
  }

  return 0;
}