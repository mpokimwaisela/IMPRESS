/*
 * RNS GEMV with the CRT reconstruction on the DPU (variant of dpu_gemv_rns.c).
 *
 * Inputs are the same centered residues as dpu_gemv_rns (A, B per residue
 * plane). Each tasklet takes a (block, group of 8 rows) and computes all
 * residue planes for it, then per row: adds the centered offset, runs Garner
 * (small mod-m_i steps with 8x8 multiplies), forms sum_i v_i * (m_0..m_{i-1}
 * mod p) with byte products, reduces mod p once and removes the offset. The
 * output is one uint32 per row (like the Fermat kernels), so the host does no
 * reconstruction and reads 4 bytes per output instead of nr_residues.
 *
 * MRAM layout:
 *   A: [nr_residues][nr_blocks][row_group][n_size_pad][8] uint8
 *   B: [nr_residues][nr_blocks][n_size_pad]               uint8
 *   C: [nr_blocks][max_rows]                              uint32
 *   meta: rns_crt_meta_t (8-byte aligned, after C)
 */
#include <stdint.h>

#include "common.h"
#include <alloc.h>
#include <barrier.h>
#include <built_ins.h>
#include <defs.h>
#include <mram.h>
#define SEQREAD_CACHE_SIZE 2048u

__host dpu_arguments_t DPU_INPUT_ARGUMENTS;

BARRIER_INIT(global_barrier, NR_TASKLETS);

#define RNS_SEQREAD_ROWS 8u
#define RNS_SEQREAD_ROWS_LOG2 3u
#define RNS_SEQREAD_BATCH_COLS 4u
#define RNS_SEQREAD_BATCH_BYTES (RNS_SEQREAD_ROWS * RNS_SEQREAD_BATCH_COLS)
#define RNS_SEQREAD_CACHE_COLS (SEQREAD_CACHE_SIZE / RNS_SEQREAD_ROWS)
#define RNS_SEQREAD_CACHE_BATCHES (RNS_SEQREAD_CACHE_COLS / RNS_SEQREAD_BATCH_COLS)
/* Moduli fit in uint8_t, so residues can reach 254 (modulo 255).
 * The u24 reducer requires the entire dot product to fit in 24 bits:
 * floor((2^24 - 1) / 254^2) = 260 columns. The old 268-column cutoff
 * only covered residues up to 250, as used by the prime-only basis.
 */
#define RNS_MAX_RESIDUE (UINT8_MAX - 1u)
#define RNS_U24_REDUCTION_MAX_COLS \
  (0xFFFFFFu / (RNS_MAX_RESIDUE * RNS_MAX_RESIDUE))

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

#define DPU_MUL_U16_U8_INTO(dst, a16, b8)        \
  do                                             \
  {                                              \
    uint32_t mul_p0_, mul_p1_;                   \
    __builtin_mul_ul_ul_rrr(mul_p0_, a16, b8);   \
    __builtin_mul_uh_ul_rrr(mul_p1_, a16, b8);   \
    (dst) = mul_p0_ + (mul_p1_ << 8);            \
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
  DPU_MUL_U16_U8_INTO(r, q, modulus);
  r = value - r;
  if (r >= modulus)
  {
    r -= modulus;
  }
  return r;
}

static __attribute__((noinline)) uint8_t
reduce_u32_mod_small(uint32_t value, uint32_t modulus, uint32_t barrett_mu)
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
      nr_rows == 0u || nr_residues == 0u || nr_residues > RNS_CRT_MAX_RESIDUES ||
      (max_rows & (RNS_SEQREAD_ROWS - 1u)) != 0u)
  {
    return 0;
  }

  const uint32_t row_groups_per_block = max_rows >> RNS_SEQREAD_ROWS_LOG2;
  const uint32_t row_group_stride_bytes = n_size_pad << RNS_SEQREAD_ROWS_LOG2;
  const uint32_t matrix_block_bytes = row_groups_per_block * row_group_stride_bytes;
  const uint32_t matrix_bytes = nr_residues * nr_blocks * matrix_block_bytes;
  const uint32_t vector_block_bytes = n_size_pad;
  const uint32_t vector_bytes = nr_residues * nr_blocks * vector_block_bytes;
  const uint32_t output_block_bytes = max_rows << 2;
  const uint32_t output_bytes = nr_blocks * output_block_bytes;

  const uint32_t mram_base_addr_A = (uint32_t)DPU_MRAM_HEAP_POINTER;
  const uint32_t mram_base_addr_B = mram_base_addr_A + matrix_bytes;
  const uint32_t mram_base_addr_C = mram_base_addr_B + vector_bytes;
  const uint32_t mram_meta = (mram_base_addr_C + output_bytes + 7u) & ~7u;

  uint8_t *cache_A = (uint8_t *)mem_alloc(SEQREAD_CACHE_SIZE);
  uint8_t *cache_B = (uint8_t *)mem_alloc(RNS_SEQREAD_CACHE_COLS);
  const uint32_t meta_bytes = (sizeof(rns_crt_meta_t) + 7u) & ~7u;
  rns_crt_meta_t *meta = (rns_crt_meta_t *)mem_alloc(meta_bytes);
  if (cache_A == NULL || cache_B == NULL || meta == NULL)
  {
    return 0;
  }
  mram_read((__mram_ptr void const *)mram_meta, meta, meta_bytes);
  const uint32_t p = meta->p;

  const uint32_t matrix_plane_bytes = nr_blocks * matrix_block_bytes;
  const uint32_t vector_plane_bytes = nr_blocks * vector_block_bytes;
  const uint32_t p_small = (p < (1u << 24));
  const uint32_t total_work = nr_blocks * row_groups_per_block;
  const uint32_t work_per_tasklet = div_ceil_u32(total_work, NR_TASKLETS);
  const uint32_t work_start = tasklet_id * work_per_tasklet;
  const uint32_t work_end =
      (work_start + work_per_tasklet > total_work) ? total_work
                                                   : (work_start + work_per_tasklet);

  /* Addresses advance by additions (32-bit multiplies are software calls). */
  uint32_t blk = work_start / row_groups_per_block;
  uint32_t group = work_start - blk * row_groups_per_block;
  uint32_t group_A0 = mram_base_addr_A + blk * matrix_block_bytes + group * row_group_stride_bytes;
  uint32_t block_B0 = mram_base_addr_B + blk * vector_block_bytes;
  uint32_t out_addr = mram_base_addr_C + blk * output_block_bytes +
                      (group << (RNS_SEQREAD_ROWS_LOG2 + 2u));

  for (uint32_t work = work_start; work < work_end; ++work)
  {
    uint8_t res[RNS_CRT_MAX_RESIDUES][RNS_SEQREAD_ROWS];
    uint32_t group_addr = group_A0;
    uint32_t block_B_base = block_B0;

    /* 1. All residue planes of this (block, row group). */
    for (uint32_t plane = 0u; plane < nr_residues; ++plane)
    {
      const uint32_t modulus = meta->modulus[plane];
      const uint32_t barrett_mu = meta->barrett_mu[plane];
      uint32_t sum0 = 0u, sum1 = 0u, sum2 = 0u, sum3 = 0u;
      uint32_t sum4 = 0u, sum5 = 0u, sum6 = 0u, sum7 = 0u;

      for (uint32_t col = 0u; col < n_size; col += RNS_SEQREAD_CACHE_COLS)
      {
        const uint32_t chunk_cols =
            (n_size - col > RNS_SEQREAD_CACHE_COLS) ? RNS_SEQREAD_CACHE_COLS : (n_size - col);
        const uint32_t chunk_bytes_A = chunk_cols << RNS_SEQREAD_ROWS_LOG2;
        const uint32_t chunk_bytes_B = (chunk_cols + 7u) & ~7u;

        mram_read((__mram_ptr void const *)(group_addr + (col << RNS_SEQREAD_ROWS_LOG2)),
                  cache_A, chunk_bytes_A);
        mram_read((__mram_ptr void const *)(block_B_base + col), cache_B, chunk_bytes_B);

        const uint8_t *a_ptr = cache_A;
        const uint8_t *b_ptr = cache_B;
        uint32_t full_batches = chunk_cols >> 2;
        uint32_t tail_cols = chunk_cols & (RNS_SEQREAD_BATCH_COLS - 1u);
        for (uint32_t batch = 0u; batch < full_batches; ++batch)
        {
          const uint32_t packed_b = *((const uint32_t *)(const void *)b_ptr);
          DPU_ACCUMULATE_U8X8_BATCH4_SEQREAD_SUMS(
              sum0, sum1, sum2, sum3, sum4, sum5, sum6, sum7, a_ptr,
              packed_b, packed_b >> 8, packed_b >> 16, packed_b >> 24);
          b_ptr += RNS_SEQREAD_BATCH_COLS;
          a_ptr += RNS_SEQREAD_BATCH_BYTES;
        }
        while (tail_cols != 0u)
        {
          DPU_ACCUMULATE_U8X8_SEQREAD_SUMS(sum0, sum1, sum2, sum3, sum4, sum5,
                                           sum6, sum7, a_ptr, *b_ptr);
          ++b_ptr;
          --tail_cols;
          a_ptr += RNS_SEQREAD_ROWS;
        }
      }

      uint8_t *r = res[plane];
      if (use_u24_reduction != 0u)
      {
        r[0] = reduce_u24_mod_small(sum0, modulus, barrett_mu);
        r[1] = reduce_u24_mod_small(sum1, modulus, barrett_mu);
        r[2] = reduce_u24_mod_small(sum2, modulus, barrett_mu);
        r[3] = reduce_u24_mod_small(sum3, modulus, barrett_mu);
        r[4] = reduce_u24_mod_small(sum4, modulus, barrett_mu);
        r[5] = reduce_u24_mod_small(sum5, modulus, barrett_mu);
        r[6] = reduce_u24_mod_small(sum6, modulus, barrett_mu);
        r[7] = reduce_u24_mod_small(sum7, modulus, barrett_mu);
      }
      else
      {
        r[0] = reduce_u32_mod_small(sum0, modulus, barrett_mu);
        r[1] = reduce_u32_mod_small(sum1, modulus, barrett_mu);
        r[2] = reduce_u32_mod_small(sum2, modulus, barrett_mu);
        r[3] = reduce_u32_mod_small(sum3, modulus, barrett_mu);
        r[4] = reduce_u32_mod_small(sum4, modulus, barrett_mu);
        r[5] = reduce_u32_mod_small(sum5, modulus, barrett_mu);
        r[6] = reduce_u32_mod_small(sum6, modulus, barrett_mu);
        r[7] = reduce_u32_mod_small(sum7, modulus, barrett_mu);
      }
      group_addr += matrix_plane_bytes;
      block_B_base += vector_plane_bytes;
    }

    /* 2. Per row: centered offset, Garner, sum v_i * P_i mod p. */
    __dma_aligned uint32_t out[RNS_SEQREAD_ROWS];
    for (uint32_t row = 0u; row < RNS_SEQREAD_ROWS; ++row)
    {
      uint32_t v[RNS_CRT_MAX_RESIDUES];
      uint32_t s0 = 0u, s1 = 0u, s2 = 0u, s3 = 0u;
      for (uint32_t i = 0u; i < nr_residues; ++i)
      {
        const uint32_t mi = meta->modulus[i];
        const uint32_t mu = meta->barrett_mu[i];
        uint32_t t = (uint32_t)res[i][row] + meta->centered_offset[i];
        if (t >= mi)
        {
          t -= mi;
        }
        if (i != 0u)
        {
          /* s = sum_j v_j * W[i][j]: plain 8x8 multiply-adds, < 2^20 */
          const uint8_t *w = meta->garner_w[i];
          uint32_t s = 0u;
          for (uint32_t j = 0u; j < i; ++j)
          {
            uint32_t prod;
            __builtin_mul_ul_ul_rrr(prod, v[j], (uint32_t)w[j]);
            s += prod;
          }
          s = reduce_u24_mod_small(s, mi, mu);
          t = (t >= s) ? t - s : t + mi - s;
          uint32_t prod;
          __builtin_mul_ul_ul_rrr(prod, t, (uint32_t)meta->garner_inv[i]);
          t = barrett_reduce_u16(prod, mi, mu);
        }
        v[i] = t;
        uint32_t q;
        __builtin_mul_ul_ul_rrr(q, t, (uint32_t)meta->prefix_bytes[i][0]);
        s0 += q;
        __builtin_mul_ul_ul_rrr(q, t, (uint32_t)meta->prefix_bytes[i][1]);
        s1 += q;
        __builtin_mul_ul_ul_rrr(q, t, (uint32_t)meta->prefix_bytes[i][2]);
        s2 += q;
        __builtin_mul_ul_ul_rrr(q, t, (uint32_t)meta->prefix_bytes[i][3]);
        s3 += q;
      }
      const uint64_t total = (uint64_t)s0 + ((uint64_t)s1 << 8) +
                             ((uint64_t)s2 << 16) + ((uint64_t)s3 << 24);
      uint32_t x;
      if (p_small)
      {
        /* p < 2^24: total < 2^37, so total = hi*2^32 + lo with hi < 2^5 and
         * total = hi*(2^32 mod p) + lo (mod p): two 32-bit reductions. */
        const uint32_t hi = (uint32_t)(total >> 32);
        const uint32_t c = meta->pow32_mod_p;
        uint32_t hc, prod;
        __builtin_mul_ul_ul_rrr(hc, hi, c);
        __builtin_mul_ul_uh_rrr(prod, hi, c);
        hc += prod << 8;
        __builtin_mul_ul_ul_rrr(prod, hi, c >> 16);
        hc += prod << 16;
        x = (uint32_t)total % p;
        x = (hc + x) % p;
      }
      else
      {
        x = (uint32_t)(total % p);
      }
      x = x >= meta->offset_mod_p ? x - meta->offset_mod_p : x + p - meta->offset_mod_p;
      out[row] = x;
    }
    mram_write(out, (__mram_ptr void *)out_addr, sizeof(out));

    /* Next (block, row group). Row groups tile a block exactly, so A and C
     * continue into the next block; only B jumps to the next block. */
    group_A0 += row_group_stride_bytes;
    out_addr += RNS_SEQREAD_ROWS * sizeof(uint32_t);
    if (++group == row_groups_per_block)
    {
      group = 0u;
      ++blk;
      block_B0 += vector_block_bytes;
    }
  }

  return 0;
}
