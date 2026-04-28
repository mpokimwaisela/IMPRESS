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
#define RNS_U16_REDUCTION_MAX_COLS 262u
#define RNS_U24_REDUCTION_MAX_COLS 268u

#define DLOG_ZERO_LOG 0xFFu
#define DLOG_U8_LOG_TABLE_BYTES 256u
#define DLOG_U8_EXP_TABLE_BYTES 512u
#define DLOG_U8_TABLE_BYTES (DLOG_U8_LOG_TABLE_BYTES + DLOG_U8_EXP_TABLE_BYTES)
#define RNS_DLOG_MAX_RESIDUES 8u

static uint8_t *shared_exp_tables[RNS_DLOG_MAX_RESIDUES];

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

static inline const uint8_t *dlog_exp_table_for_plane(uint32_t plane)
{
  return shared_exp_tables[plane];
}

#define DPU_ACCUMULATE_U8X8_DLOG_SUMS(sum0, sum1, sum2, sum3, sum4, sum5,     \
                                      sum6, sum7, vals, exp_off)              \
  do                                                                          \
  {                                                                           \
    if ((exp_off) != NULL)                                                    \
    {                                                                         \
      const uint8_t *vals_ = (vals);                                          \
      const uint8_t a0_ = vals_[0];                                           \
      const uint8_t a1_ = vals_[1];                                           \
      const uint8_t a2_ = vals_[2];                                           \
      const uint8_t a3_ = vals_[3];                                           \
      const uint8_t a4_ = vals_[4];                                           \
      const uint8_t a5_ = vals_[5];                                           \
      const uint8_t a6_ = vals_[6];                                           \
      const uint8_t a7_ = vals_[7];                                           \
      if (a0_ != DLOG_ZERO_LOG)                                               \
        (sum0) += (exp_off)[a0_];                                             \
      if (a1_ != DLOG_ZERO_LOG)                                               \
        (sum1) += (exp_off)[a1_];                                             \
      if (a2_ != DLOG_ZERO_LOG)                                               \
        (sum2) += (exp_off)[a2_];                                             \
      if (a3_ != DLOG_ZERO_LOG)                                               \
        (sum3) += (exp_off)[a3_];                                             \
      if (a4_ != DLOG_ZERO_LOG)                                               \
        (sum4) += (exp_off)[a4_];                                             \
      if (a5_ != DLOG_ZERO_LOG)                                               \
        (sum5) += (exp_off)[a5_];                                             \
      if (a6_ != DLOG_ZERO_LOG)                                               \
        (sum6) += (exp_off)[a6_];                                             \
      if (a7_ != DLOG_ZERO_LOG)                                               \
        (sum7) += (exp_off)[a7_];                                             \
    }                                                                         \
  } while (0)

#define DPU_ACCUMULATE_U8X8_BATCH4_DLOG_SUMS(                                  \
    sum0, sum1, sum2, sum3, sum4, sum5, sum6, sum7, vals, exp_off0,           \
    exp_off1, exp_off2, exp_off3)                                             \
  do                                                                          \
  {                                                                           \
    const uint8_t *vals1_ = (vals) + RNS_SEQREAD_ROWS;                        \
    const uint8_t *vals2_ = vals1_ + RNS_SEQREAD_ROWS;                        \
    const uint8_t *vals3_ = vals2_ + RNS_SEQREAD_ROWS;                        \
    DPU_ACCUMULATE_U8X8_DLOG_SUMS(sum0, sum1, sum2, sum3, sum4, sum5, sum6,   \
                                  sum7, (vals), (exp_off0));                  \
    DPU_ACCUMULATE_U8X8_DLOG_SUMS(sum0, sum1, sum2, sum3, sum4, sum5, sum6,   \
                                  sum7, vals1_, (exp_off1));                  \
    DPU_ACCUMULATE_U8X8_DLOG_SUMS(sum0, sum1, sum2, sum3, sum4, sum5, sum6,   \
                                  sum7, vals2_, (exp_off2));                  \
    DPU_ACCUMULATE_U8X8_DLOG_SUMS(sum0, sum1, sum2, sum3, sum4, sum5, sum6,   \
                                  sum7, vals3_, (exp_off3));                  \
  } while (0)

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
  const uint32_t use_u16_reduction = (n_size <= RNS_U16_REDUCTION_MAX_COLS);
  const uint32_t use_u24_reduction = (n_size <= RNS_U24_REDUCTION_MAX_COLS);

  if (nr_blocks == 0u || n_size == 0u || n_size_pad < n_size ||
      nr_rows == 0u || nr_residues == 0u ||
      nr_residues > RNS_DLOG_MAX_RESIDUES ||
      (max_rows & (RNS_SEQREAD_ROWS - 1u)) != 0u)
  {
    return 0;
  }

  const uint32_t row_groups_per_block = max_rows >> RNS_SEQREAD_ROWS_LOG2;
  const uint32_t row_group_stride_bytes = n_size_pad << RNS_SEQREAD_ROWS_LOG2;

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
  const uint32_t meta_bytes =
      ((nr_residues * (uint32_t)sizeof(rns_modulus_info_t)) + 7u) & ~7u;
  const uint32_t mram_rns_meta = (mram_base_addr_C + output_bytes + 7u) & ~7u;
  const uint32_t mram_dlog_tables = mram_rns_meta + meta_bytes;
  if (tasklet_id == 0)
  {
    for (uint32_t plane = 0u; plane < RNS_DLOG_MAX_RESIDUES; ++plane)
    {
      shared_exp_tables[plane] = NULL;
    }
    for (uint32_t plane = 0u; plane < nr_residues; ++plane)
    {
      shared_exp_tables[plane] = (uint8_t *)mem_alloc(DLOG_U8_EXP_TABLE_BYTES);
    }
  }
  barrier_wait(&global_barrier);

  seqreader_buffer_t cache_A = seqread_alloc();
  const uint32_t cache_B_bytes = (n_size_pad + 7u) & ~7u;
  uint8_t *cache_B = (uint8_t *)mem_alloc(cache_B_bytes);
  rns_modulus_info_t *moduli = (rns_modulus_info_t *)mem_alloc(meta_bytes);

  if (cache_A == 0u || cache_B == NULL || moduli == NULL)
  {
    return 0;
  }
  for (uint32_t plane = 0u; plane < nr_residues; ++plane)
  {
    if (shared_exp_tables[plane] == NULL)
    {
      return 0;
    }
  }

  mram_read((__mram_ptr void const *)mram_rns_meta, moduli, meta_bytes);

  if (tasklet_id == 0)
  {
    for (uint32_t plane = 0u; plane < nr_residues; ++plane)
    {
      const uint32_t plane_exp_addr =
          mram_dlog_tables + plane * DLOG_U8_TABLE_BYTES + DLOG_U8_LOG_TABLE_BYTES;
      mram_read((__mram_ptr void const *)plane_exp_addr,
                shared_exp_tables[plane], DLOG_U8_EXP_TABLE_BYTES);
    }
  }
  barrier_wait(&global_barrier);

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
    const uint8_t *exp_table = dlog_exp_table_for_plane(plane);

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
          const uint8_t b0 = b_ptr[0];
          const uint8_t b1 = b_ptr[1];
          const uint8_t b2 = b_ptr[2];
          const uint8_t b3 = b_ptr[3];
          const uint8_t *exp_off0 =
              (b0 == DLOG_ZERO_LOG) ? NULL : (exp_table + b0);
          const uint8_t *exp_off1 =
              (b1 == DLOG_ZERO_LOG) ? NULL : (exp_table + b1);
          const uint8_t *exp_off2 =
              (b2 == DLOG_ZERO_LOG) ? NULL : (exp_table + b2);
          const uint8_t *exp_off3 =
              (b3 == DLOG_ZERO_LOG) ? NULL : (exp_table + b3);
          DPU_ACCUMULATE_U8X8_BATCH4_DLOG_SUMS(
              sum0, sum1, sum2, sum3, sum4, sum5, sum6, sum7, a_ptr,
              exp_off0, exp_off1, exp_off2, exp_off3);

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

      while (tail_cols_left != 0u)
      {
        const uint8_t b = *b_ptr;
        const uint8_t *exp_off =
            (b == DLOG_ZERO_LOG) ? NULL : (exp_table + b);
        DPU_ACCUMULATE_U8X8_DLOG_SUMS(sum0, sum1, sum2, sum3, sum4, sum5,
                                      sum6, sum7, a_ptr, exp_off);
        ++b_ptr;
        --tail_cols_left;
        if (tail_cols_left != 0u)
        {
          a_ptr += RNS_SEQREAD_ROWS;
        }
      }

      if (use_u16_reduction != 0u)
      {
        cache_C[0] = (uint8_t)barrett_reduce_u16(sum0, modulus, barrett_mu);
        cache_C[1] = (uint8_t)barrett_reduce_u16(sum1, modulus, barrett_mu);
        cache_C[2] = (uint8_t)barrett_reduce_u16(sum2, modulus, barrett_mu);
        cache_C[3] = (uint8_t)barrett_reduce_u16(sum3, modulus, barrett_mu);
        cache_C[4] = (uint8_t)barrett_reduce_u16(sum4, modulus, barrett_mu);
        cache_C[5] = (uint8_t)barrett_reduce_u16(sum5, modulus, barrett_mu);
        cache_C[6] = (uint8_t)barrett_reduce_u16(sum6, modulus, barrett_mu);
        cache_C[7] = (uint8_t)barrett_reduce_u16(sum7, modulus, barrett_mu);
      }
      else if (use_u24_reduction != 0u)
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
          exp_table = dlog_exp_table_for_plane(
              (uint32_t)(modulus_info - moduli));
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
