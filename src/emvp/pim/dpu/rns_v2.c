#include <stdint.h>

#include "common.h"
#include <alloc.h>
#include <barrier.h>
#include <built_ins.h>
#include <defs.h>
#include <mram.h>

__host dpu_arguments_t DPU_INPUT_ARGUMENTS;
__host uint32_t DPU_BATCH_SIZE;

BARRIER_INIT(global_barrier, NR_TASKLETS);

#define RNS_ROWS 8u
#define RNS_ROWS_LOG2 3u
#define RNS_BATCH_COLS 4u
#define RNS_BATCH_BYTES (RNS_ROWS * RNS_BATCH_COLS)
#define CACHE_A_BYTES 1024u
#define CACHE_COLS (CACHE_A_BYTES / RNS_ROWS)
#define RNS_U24_REDUCTION_MAX_COLS 268u

#ifndef QQ
#define QQ 2u
#endif

#ifndef P_TILE
#define P_TILE 16u
#endif

_Static_assert((CACHE_A_BYTES % RNS_BATCH_BYTES) == 0u,
               "cache_A size must be divisible by 4-column batch size");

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

#define DPU_ACCUMULATE_U8X8_SUMS(sum0, sum1, sum2, sum3, sum4, sum5,    \
                                 sum6, sum7, vals, scalar)              \
  do                                                                    \
  {                                                                     \
    const uint64_t packed_ = *((const uint64_t *)(const void *)(vals)); \
    uint32_t lo_ = (uint32_t)packed_;                                   \
    uint32_t hi_ = (uint32_t)(packed_ >> 32);                           \
    uint32_t prod_;                                                     \
                                                                        \
    __builtin_mul_ul_ul_rrr(prod_, lo_, scalar);                        \
    (sum0) += prod_;                                                    \
    __builtin_mul_uh_ul_rrr(prod_, lo_, scalar);                        \
    (sum1) += prod_;                                                    \
                                                                        \
    lo_ >>= 16;                                                         \
    __builtin_mul_ul_ul_rrr(prod_, lo_, scalar);                        \
    (sum2) += prod_;                                                    \
    __builtin_mul_uh_ul_rrr(prod_, lo_, scalar);                        \
    (sum3) += prod_;                                                    \
                                                                        \
    __builtin_mul_ul_ul_rrr(prod_, hi_, scalar);                        \
    (sum4) += prod_;                                                    \
    __builtin_mul_uh_ul_rrr(prod_, hi_, scalar);                        \
    (sum5) += prod_;                                                    \
                                                                        \
    hi_ >>= 16;                                                         \
    __builtin_mul_ul_ul_rrr(prod_, hi_, scalar);                        \
    (sum6) += prod_;                                                    \
    __builtin_mul_uh_ul_rrr(prod_, hi_, scalar);                        \
    (sum7) += prod_;                                                    \
  } while (0)

#define DPU_ACCUMULATE_U8X8_BATCH4_SUMS(                                  \
    sum0, sum1, sum2, sum3, sum4, sum5, sum6, sum7, vals, scalar0,        \
    scalar1, scalar2, scalar3)                                            \
  do                                                                      \
  {                                                                       \
    const uint8_t *vals1_ = (vals) + RNS_ROWS;                            \
    const uint8_t *vals2_ = vals1_ + RNS_ROWS;                            \
    const uint8_t *vals3_ = vals2_ + RNS_ROWS;                            \
                                                                          \
    DPU_ACCUMULATE_U8X8_SUMS(sum0, sum1, sum2, sum3, sum4, sum5, sum6,    \
                             sum7, (vals), (scalar0));                    \
    DPU_ACCUMULATE_U8X8_SUMS(sum0, sum1, sum2, sum3, sum4, sum5, sum6,    \
                             sum7, vals1_, (scalar1));                    \
    DPU_ACCUMULATE_U8X8_SUMS(sum0, sum1, sum2, sum3, sum4, sum5, sum6,    \
                             sum7, vals2_, (scalar2));                    \
    DPU_ACCUMULATE_U8X8_SUMS(sum0, sum1, sum2, sum3, sum4, sum5, sum6,    \
                             sum7, vals3_, (scalar3));                    \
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
  r = barrett_reduce_u16((r << 8) | ((value >> 8) & 0xFFu), modulus, barrett_mu);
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
    mem_reset();

  barrier_wait(&global_barrier);

  const uint32_t n_size = DPU_INPUT_ARGUMENTS.n_size;
  const uint32_t n_size_pad = DPU_INPUT_ARGUMENTS.n_size_pad;
  const uint32_t nr_rows = DPU_INPUT_ARGUMENTS.nr_rows;
  const uint32_t max_rows = DPU_INPUT_ARGUMENTS.max_rows;
  const uint32_t nr_blocks = DPU_INPUT_ARGUMENTS.nr_blocks;
  const uint32_t nr_residues = DPU_INPUT_ARGUMENTS.aux_data_0;
  const uint32_t batch_size = DPU_BATCH_SIZE;
  const uint32_t use_u24_reduction = (n_size <= RNS_U24_REDUCTION_MAX_COLS);

  if (batch_size == 0u || nr_blocks == 0u || n_size == 0u ||
      n_size_pad < n_size || nr_rows == 0u || nr_residues == 0u ||
      (max_rows & (RNS_ROWS - 1u)) != 0u)
    return 0;

  const uint32_t row_groups_per_block = max_rows >> RNS_ROWS_LOG2;
  const uint32_t row_group_stride_bytes = n_size_pad << RNS_ROWS_LOG2;

  /* MRAM layout:
   * A: [nr_residues][nr_blocks][row_groups][n_size_pad][8]  (uint8_t)
   * meta: [nr_residues] rns_modulus_info_t, 8-byte aligned
   * B_batch: [batch_size][nr_residues][nr_blocks][n_size_pad] (uint8_t)
   * C_batch: [batch_size][nr_residues][nr_blocks][max_rows]   (uint8_t)
   */
  const uint32_t matrix_block_bytes =
      row_groups_per_block * row_group_stride_bytes;
  const uint32_t matrix_plane_bytes = nr_blocks * matrix_block_bytes;
  const uint32_t matrix_bytes = nr_residues * matrix_plane_bytes;
  const uint32_t vector_block_bytes = n_size_pad;
  const uint32_t vector_bytes_per_query =
      nr_residues * nr_blocks * vector_block_bytes;
  const uint32_t output_block_bytes = max_rows;
  const uint32_t output_bytes_per_query =
      nr_residues * nr_blocks * output_block_bytes;
  const uint32_t meta_bytes =
      ((nr_residues * (uint32_t)sizeof(rns_modulus_info_t)) + 7u) & ~7u;

  const uint32_t mram_base_addr_A = (uint32_t)DPU_MRAM_HEAP_POINTER;
  const uint32_t mram_rns_meta = mram_base_addr_A + matrix_bytes;
  const uint32_t mram_base_addr_B = mram_rns_meta + meta_bytes;
  const uint32_t mram_base_addr_C =
      mram_base_addr_B + batch_size * vector_bytes_per_query;

  /* --- WRAM allocation --- */
  uint8_t *cache_A = (uint8_t *)mem_alloc(CACHE_A_BYTES);
  uint8_t *cache_B[QQ];
  for (uint32_t q = 0; q < QQ; ++q)
    cache_B[q] = (uint8_t *)mem_alloc(CACHE_COLS);
  rns_modulus_info_t *moduli =
      (rns_modulus_info_t *)mem_alloc(meta_bytes);
  /* Accumulator array: sums[(p * QQ + q) * 8 + r] for uint32_t. */
  uint32_t *sums =
      (uint32_t *)mem_alloc(P_TILE * QQ * RNS_ROWS * sizeof(uint32_t));

  mram_read((__mram_ptr void const *)mram_rns_meta, moduli, meta_bytes);

  /* --- Work decomposition --- */
  const uint32_t total_work_packets =
      nr_residues * nr_blocks * row_groups_per_block;
  const uint32_t work_packets_per_tasklet =
      div_ceil_u32(total_work_packets, NR_TASKLETS);
  const uint32_t work_start = tasklet_id * work_packets_per_tasklet;
  const uint32_t work_end =
      (work_start + work_packets_per_tasklet > total_work_packets)
          ? total_work_packets
          : (work_start + work_packets_per_tasklet);

  if (work_start >= work_end)
    return 0;

  /* Pre-compute starting position. */
  const uint32_t init_plane_block = work_start / row_groups_per_block;
  const uint32_t init_packet =
      work_start - init_plane_block * row_groups_per_block;
  const uint32_t init_plane = init_plane_block / nr_blocks;
  const uint32_t init_blk = init_plane_block - init_plane * nr_blocks;
  const uint32_t init_block_A_base =
      mram_base_addr_A + init_plane_block * matrix_block_bytes;

  /* ===================================================================
   * Outer loop: process queries in sub-batches of QQ.
   * Each A-read is reused across QQ dot products (A-reuse).
   * =================================================================== */
  for (uint32_t query_base = 0u; query_base < batch_size; query_base += QQ)
  {
    uint32_t qq = QQ;
    if (query_base + qq > batch_size)
      qq = batch_size - query_base;

    /* Reset position to start of this tasklet's work range. */
    uint32_t plane = init_plane;
    uint32_t cur_blk = init_blk;
    uint32_t cur_packet = init_packet;
    uint32_t work_remaining = work_end - work_start;
    uint32_t blocks_left_in_plane = nr_blocks - cur_blk;

    uint32_t block_A_base = init_block_A_base;
    uint32_t block_B_base[QQ];
    uint32_t block_C_base[QQ];
    for (uint32_t q = 0; q < qq; ++q)
    {
      block_B_base[q] =
          mram_base_addr_B +
          (query_base + q) * vector_bytes_per_query +
          init_plane_block * vector_block_bytes;
      block_C_base[q] =
          mram_base_addr_C +
          (query_base + q) * output_bytes_per_query +
          init_plane_block * output_block_bytes;
    }

    const rns_modulus_info_t *modulus_info = &moduli[plane];
    uint32_t modulus = modulus_info->modulus;
    uint32_t barrett_mu = modulus_info->barrett_mu;

    /* =================================================================
     * Tile loop: process P_TILE consecutive row-groups per tile.
     * B is loaded once per (col_chunk, tile) and reused across all
     * packets in the tile (B-reuse).
     * ================================================================= */
    while (work_remaining > 0u)
    {
      /* Clamp tile to block boundary and remaining work. */
      uint32_t tile_size = P_TILE;
      const uint32_t packets_left_in_block =
          row_groups_per_block - cur_packet;
      if (tile_size > packets_left_in_block)
        tile_size = packets_left_in_block;
      if (tile_size > work_remaining)
        tile_size = work_remaining;

      /* Zero accumulators for this tile: sums[tile_size][qq][8]. */
      {
        const uint32_t n_sums = tile_size * qq * RNS_ROWS;
        for (uint32_t i = 0; i < n_sums; ++i)
          sums[i] = 0u;
      }

      /* ---------------------------------------------------------------
       * Column loop: iterate over column chunks of A and B.
       * For each chunk:
       *   1. Load B for all QQ queries (QQ reads, shared across tile)
       *   2. For each packet in tile, load A once, accumulate vs all QQ
       * --------------------------------------------------------------- */
      for (uint32_t col = 0u; col < n_size; col += CACHE_COLS)
      {
        const uint32_t chunk_cols =
            (n_size - col > CACHE_COLS) ? CACHE_COLS : (n_size - col);
        const uint32_t chunk_bytes_A = chunk_cols << RNS_ROWS_LOG2;
        const uint32_t chunk_cols_aligned = (chunk_cols + 7u) & ~7u;

        /* Load B chunks for QQ queries — once per tile per col chunk. */
        for (uint32_t q = 0; q < qq; ++q)
        {
          mram_read(
              (__mram_ptr void const *)(block_B_base[q] + col),
              cache_B[q], chunk_cols_aligned);
        }

        /* For each packet in tile, load A and accumulate. */
        const uint32_t col_shifted = col << RNS_ROWS_LOG2;
        for (uint32_t p = 0; p < tile_size; ++p)
        {
          const uint32_t a_addr =
              block_A_base +
              (cur_packet + p) * row_group_stride_bytes +
              col_shifted;
          mram_read((__mram_ptr void const *)a_addr,
                    cache_A, chunk_bytes_A);

          /* Accumulate A × B[q] for each query in the sub-batch. */
          for (uint32_t q = 0; q < qq; ++q)
          {
            uint32_t *s = &sums[(p * qq + q) * RNS_ROWS];
            const uint8_t *a_ptr = cache_A;
            const uint8_t *b_ptr = cache_B[q];
            uint32_t full_batches = chunk_cols >> 2;
            uint32_t tail_cols = chunk_cols & (RNS_BATCH_COLS - 1u);

            for (uint32_t batch = 0u; batch < full_batches; ++batch)
            {
              const uint32_t packed_b =
                  *((const uint32_t *)(const void *)b_ptr);
              DPU_ACCUMULATE_U8X8_BATCH4_SUMS(
                  s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7],
                  a_ptr,
                  packed_b & 0xFFu, (packed_b >> 8) & 0xFFu,
                  (packed_b >> 16) & 0xFFu, packed_b >> 24);
              b_ptr += RNS_BATCH_COLS;
              a_ptr += RNS_BATCH_BYTES;
            }

            for (; tail_cols > 0u; --tail_cols)
            {
              DPU_ACCUMULATE_U8X8_SUMS(
                  s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7],
                  a_ptr, *b_ptr);
              ++b_ptr;
              a_ptr += RNS_ROWS;
            }
          }
        }
      } /* end column loop */

      /* --- Write-back: reduce and store results for this tile --- */
      for (uint32_t p = 0; p < tile_size; ++p)
      {
        const uint32_t base_row =
            (cur_packet + p) << RNS_ROWS_LOG2;
        for (uint32_t q = 0; q < qq; ++q)
        {
          const uint32_t *s = &sums[(p * qq + q) * RNS_ROWS];
          __dma_aligned uint8_t cache_C[8];

          if (use_u24_reduction != 0u)
          {
            cache_C[0] = reduce_u24_mod_small(s[0], modulus, barrett_mu);
            cache_C[1] = reduce_u24_mod_small(s[1], modulus, barrett_mu);
            cache_C[2] = reduce_u24_mod_small(s[2], modulus, barrett_mu);
            cache_C[3] = reduce_u24_mod_small(s[3], modulus, barrett_mu);
            cache_C[4] = reduce_u24_mod_small(s[4], modulus, barrett_mu);
            cache_C[5] = reduce_u24_mod_small(s[5], modulus, barrett_mu);
            cache_C[6] = reduce_u24_mod_small(s[6], modulus, barrett_mu);
            cache_C[7] = reduce_u24_mod_small(s[7], modulus, barrett_mu);
          }
          else
          {
            cache_C[0] = reduce_u32_mod_small(s[0], modulus, barrett_mu);
            cache_C[1] = reduce_u32_mod_small(s[1], modulus, barrett_mu);
            cache_C[2] = reduce_u32_mod_small(s[2], modulus, barrett_mu);
            cache_C[3] = reduce_u32_mod_small(s[3], modulus, barrett_mu);
            cache_C[4] = reduce_u32_mod_small(s[4], modulus, barrett_mu);
            cache_C[5] = reduce_u32_mod_small(s[5], modulus, barrett_mu);
            cache_C[6] = reduce_u32_mod_small(s[6], modulus, barrett_mu);
            cache_C[7] = reduce_u32_mod_small(s[7], modulus, barrett_mu);
          }

          mram_write(cache_C,
                     (__mram_ptr void *)(block_C_base[q] + base_row),
                     RNS_ROWS);
        }
      }

      /* --- Advance tile position --- */
      cur_packet += tile_size;
      work_remaining -= tile_size;

      if (cur_packet >= row_groups_per_block)
      {
        cur_packet = 0u;
        block_A_base += matrix_block_bytes;
        for (uint32_t q = 0; q < qq; ++q)
        {
          block_B_base[q] += vector_block_bytes;
          block_C_base[q] += output_block_bytes;
        }

        --blocks_left_in_plane;
        ++cur_blk;
        if (blocks_left_in_plane == 0u)
        {
          blocks_left_in_plane = nr_blocks;
          cur_blk = 0u;
          ++plane;
          ++modulus_info;
          modulus = modulus_info->modulus;
          barrett_mu = modulus_info->barrett_mu;
        }
      }
    } /* end tile loop */
  } /* end query_base loop */

  return 0;
}
