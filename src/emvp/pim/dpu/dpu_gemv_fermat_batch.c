#include <stdint.h>

#include <alloc.h>
#include <barrier.h>
#include <built_ins.h>
#include <defs.h>
#include <mram.h>

#include "common.h"

/*
 * Experimental multi-right-hand-side Fermat GEMV kernel.
 *
 * This is intentionally separate from dpu_gemv_fermat.c.  It preserves the
 * existing p=65537 byte-select multiply and split-reduction sequence, but
 * evaluates queries in two-query micro-tiles so each matrix tile is reused
 * twice.  Larger runtime batches are processed as consecutive query pairs.
 *
 * MRAM layout:
 *   A: [block][max_rows][n_size_pad]
 *   B: [query][block][n_size_pad]
 *   C: [query][block][max_rows]
 *
 * DPU_INPUT_ARGUMENTS.aux_data_0 is the runtime batch size.
 */

__host dpu_arguments_t DPU_INPUT_ARGUMENTS;

BARRIER_INIT(global_barrier, NR_TASKLETS);

#ifndef MAX_BATCH_SIZE
#define MAX_BATCH_SIZE 16u
#endif

#define T_BYTES_LOG2 2u
#define FERMAT_P 65537u


static inline uint32_t div_ceil_u32(uint32_t num, uint32_t den)
{
    return (num + den - 1u) / den;
}


/* Keep these helpers and MAC macros identical to the optimized single-query
 * Fermat kernel. */
static inline uint32_t fermat_reduce(uint32_t x)
{
    uint32_t lo = x & 0xFFFFu;
    uint32_t hi = x >> 16;
    uint32_t r = lo - hi;
    r += (-(uint32_t)(lo < hi)) & FERMAT_P;
    return r;
}

static inline uint32_t fermat_reduce_diff(uint32_t sum_lo, uint32_t sum_hi)
{
    if (sum_lo >= sum_hi)
    {
        return fermat_reduce(sum_lo - sum_hi);
    }

    const uint32_t neg = fermat_reduce(sum_hi - sum_lo);
    return neg == 0u ? 0u : FERMAT_P - neg;
}

static inline uint32_t fermat_add(uint32_t a, uint32_t b)
{
    uint32_t r = a + b;
    if (r >= FERMAT_P)
    {
        r -= FERMAT_P;
    }
    return r;
}

static inline uint32_t fermat_mul_highbit(uint32_t a, uint32_t b)
{
    return (a >> 16) ? (FERMAT_P - b) : (FERMAT_P - a);
}

#define ACCUM_FERMAT_PRODUCT(sum_lo, sum_mid, sum_hi, aval, bval)     \
    do                                                                \
    {                                                                 \
        const uint32_t a_ = (aval);                                   \
        const uint32_t b_ = (bval);                                   \
        if (__builtin_expect((a_ | b_) >> 16, 0))                     \
        {                                                             \
            (sum_lo) += fermat_mul_highbit(a_, b_);                   \
        }                                                             \
        else                                                          \
        {                                                             \
            uint32_t p00_, p01_, p10_, p11_;                          \
            __asm__("mul_ul_ul %0, %1, %2" : "=&r"(p00_) : "r"(a_), "r"(b_)); \
            __asm__("mul_ul_uh %0, %1, %2" : "=&r"(p01_) : "r"(a_), "r"(b_)); \
            __asm__("mul_uh_ul %0, %1, %2" : "=&r"(p10_) : "r"(a_), "r"(b_)); \
            __asm__("mul_uh_uh %0, %1, %2" : "=&r"(p11_) : "r"(a_), "r"(b_)); \
            (sum_lo) += p00_;                                        \
            (sum_mid) += p01_ + p10_;                                \
            (sum_hi) += p11_;                                        \
        }                                                             \
    } while (0)

#define ACCUM_FERMAT_PRODUCT_FAST(sum_lo, sum_mid, sum_hi, aval, bval) \
    do                                                                 \
    {                                                                  \
        const uint32_t a_ = (aval);                                    \
        const uint32_t b_ = (bval);                                    \
        uint32_t p00_, p01_, p10_, p11_;                               \
        __asm__("mul_ul_ul %0, %1, %2" : "=&r"(p00_) : "r"(a_), "r"(b_)); \
        __asm__("mul_ul_uh %0, %1, %2" : "=&r"(p01_) : "r"(a_), "r"(b_)); \
        __asm__("mul_uh_ul %0, %1, %2" : "=&r"(p10_) : "r"(a_), "r"(b_)); \
        __asm__("mul_uh_uh %0, %1, %2" : "=&r"(p11_) : "r"(a_), "r"(b_)); \
        (sum_lo) += p00_;                                              \
        (sum_mid) += p01_ + p10_;                                     \
        (sum_hi) += p11_;                                              \
        __asm__ volatile("" : "+r"(sum_lo), "+r"(sum_mid), "+r"(sum_hi)); \
    } while (0)

static inline uint32_t chunk_high(const T *values, uint32_t count)
{
    /* DMA buffers are 8-byte aligned. may_alias makes the packed loads
     * explicit without relying on uint32/uint64 strict-aliasing violations. */
    typedef uint64_t __attribute__((may_alias)) packed_t;
    const packed_t *packed = (const packed_t *)values;
    uint32_t lo = 0, hi = 0;
    uint32_t i = 0;
    for (; i + 8 <= count; i += 8, packed += 4) {
        const uint64_t v0 = packed[0], v1 = packed[1];
        const uint64_t v2 = packed[2], v3 = packed[3];
        lo |= (uint32_t)v0 | (uint32_t)v1 | (uint32_t)v2 | (uint32_t)v3;
        hi |= (uint32_t)(v0 >> 32) | (uint32_t)(v1 >> 32) |
              (uint32_t)(v2 >> 32) | (uint32_t)(v3 >> 32);
    }
    for (; i < count; ++i) lo |= values[i];
    return (lo | hi) >> 16;
}


#define ACCUMULATE_FERMAT_CHUNK(accumulator, a_input, b_input, count, slow) \
    do                                                                      \
    {                                                                       \
        const T *ap_ = (a_input);                                           \
        const T *bp_ = (b_input);                                           \
        uint32_t sum_lo_ = 0u, sum_mid_ = 0u, sum_hi_ = 0u;                \
        if (__builtin_expect((slow) != 0u, 0))                              \
        {                                                                   \
            uint32_t groups8_ = (count) >> 3;                               \
            while (groups8_ != 0u)                                         \
            {                                                               \
                ACCUM_FERMAT_PRODUCT(sum_lo_, sum_mid_, sum_hi_, ap_[0], bp_[0]); \
                ACCUM_FERMAT_PRODUCT(sum_lo_, sum_mid_, sum_hi_, ap_[1], bp_[1]); \
                ACCUM_FERMAT_PRODUCT(sum_lo_, sum_mid_, sum_hi_, ap_[2], bp_[2]); \
                ACCUM_FERMAT_PRODUCT(sum_lo_, sum_mid_, sum_hi_, ap_[3], bp_[3]); \
                ACCUM_FERMAT_PRODUCT(sum_lo_, sum_mid_, sum_hi_, ap_[4], bp_[4]); \
                ACCUM_FERMAT_PRODUCT(sum_lo_, sum_mid_, sum_hi_, ap_[5], bp_[5]); \
                ACCUM_FERMAT_PRODUCT(sum_lo_, sum_mid_, sum_hi_, ap_[6], bp_[6]); \
                ACCUM_FERMAT_PRODUCT(sum_lo_, sum_mid_, sum_hi_, ap_[7], bp_[7]); \
                ap_ += 8;                                                   \
                bp_ += 8;                                                   \
                --groups8_;                                                 \
            }                                                               \
            for (uint32_t tail_ = (count) & 7u; tail_ != 0u; --tail_)      \
            {                                                               \
                ACCUM_FERMAT_PRODUCT(sum_lo_, sum_mid_, sum_hi_, *ap_, *bp_); \
                ++ap_;                                                      \
                ++bp_;                                                      \
            }                                                               \
        }                                                                   \
        else                                                                \
        {                                                                   \
            uint32_t groups8_ = (count) >> 3;                               \
            while (groups8_ != 0u)                                         \
            {                                                               \
                ACCUM_FERMAT_PRODUCT_FAST(sum_lo_, sum_mid_, sum_hi_, ap_[0], bp_[0]); \
                ACCUM_FERMAT_PRODUCT_FAST(sum_lo_, sum_mid_, sum_hi_, ap_[1], bp_[1]); \
                ACCUM_FERMAT_PRODUCT_FAST(sum_lo_, sum_mid_, sum_hi_, ap_[2], bp_[2]); \
                ACCUM_FERMAT_PRODUCT_FAST(sum_lo_, sum_mid_, sum_hi_, ap_[3], bp_[3]); \
                ACCUM_FERMAT_PRODUCT_FAST(sum_lo_, sum_mid_, sum_hi_, ap_[4], bp_[4]); \
                ACCUM_FERMAT_PRODUCT_FAST(sum_lo_, sum_mid_, sum_hi_, ap_[5], bp_[5]); \
                ACCUM_FERMAT_PRODUCT_FAST(sum_lo_, sum_mid_, sum_hi_, ap_[6], bp_[6]); \
                ACCUM_FERMAT_PRODUCT_FAST(sum_lo_, sum_mid_, sum_hi_, ap_[7], bp_[7]); \
                ap_ += 8;                                                   \
                bp_ += 8;                                                   \
                --groups8_;                                                 \
            }                                                               \
            for (uint32_t tail_ = (count) & 7u; tail_ != 0u; --tail_)      \
            {                                                               \
                ACCUM_FERMAT_PRODUCT_FAST(sum_lo_, sum_mid_, sum_hi_, *ap_, *bp_); \
                ++ap_;                                                      \
                ++bp_;                                                      \
            }                                                               \
        }                                                                   \
        sum_lo_ += (sum_mid_ & 0xFFu) << 8;                                \
        sum_hi_ += sum_mid_ >> 8;                                           \
        (accumulator) =                                                     \
            fermat_add((accumulator), fermat_reduce_diff(sum_lo_, sum_hi_)); \
    } while (0)



/* Keep the six accumulators inside a small function so address calculations
 * from the outer MRAM loops cannot spill them. A is loaded once per two MACs. */
static __attribute__((noinline)) uint64_t dot_pair_fast(
    const T *a, const T *b0, const T *b1, uint32_t count)
{
    uint32_t l0 = 0u, m0 = 0u, h0 = 0u;
    uint32_t l1 = 0u, m1 = 0u, h1 = 0u;
#define PAIR_STEP(i) do { \
    const uint32_t av = a[i]; \
    ACCUM_FERMAT_PRODUCT_FAST(l0, m0, h0, av, b0[i]); \
    ACCUM_FERMAT_PRODUCT_FAST(l1, m1, h1, av, b1[i]); \
} while (0)
    uint32_t groups = count >> 3;
    while (groups--) {
        PAIR_STEP(0);
        PAIR_STEP(1);
        PAIR_STEP(2);
        PAIR_STEP(3);
        PAIR_STEP(4);
        PAIR_STEP(5);
        PAIR_STEP(6);
        PAIR_STEP(7);
        a += 8; b0 += 8; b1 += 8;
    }
    for (uint32_t i = 0; i < (count & 7u); ++i) { PAIR_STEP(i); }
#undef PAIR_STEP
    l0 += (m0 & 255u) << 8; h0 += m0 >> 8;
    l1 += (m1 & 255u) << 8; h1 += m1 >> 8;
    const uint32_t c0 = fermat_reduce_diff(l0, h0);
    const uint32_t c1 = fermat_reduce_diff(l1, h1);
    return (uint64_t)c0 | ((uint64_t)c1 << 32);
}

static __attribute__((noinline)) uint32_t dot_single(
    const T *a, const T *b, uint32_t count, uint32_t high)
{
    uint32_t result = 0;
    ACCUMULATE_FERMAT_CHUNK(result, a, b, count, high);
    return result;
}

/* Independent tasklets share each MRAM matrix chunk across two queries. */
#define BATCH_QUERY_TILE 2u
#ifndef BATCH_PACKETS_PER_TILE
#define BATCH_PACKETS_PER_TILE 64u
#endif

/* Deterministic tasklet-local scratch; the linker checks total WRAM usage. */
static __dma_aligned T scratch_A[NR_TASKLETS][BLOCK_SIZE / sizeof(T)];
static __dma_aligned T scratch_B[NR_TASKLETS][BATCH_QUERY_TILE * BLOCK_SIZE / sizeof(T)];
static __dma_aligned uint32_t scratch_C[NR_TASKLETS][BATCH_QUERY_TILE * BATCH_PACKETS_PER_TILE * 2];
__host uint32_t BATCH_MEMORY_ERRORS[NR_TASKLETS][4];

static void check_scratch(volatile uint32_t *buffer, uint32_t count, uint32_t id)
{
    const uint32_t patterns[] = {0u, 0xffffffffu, 0xaaaaaaaau, 0x55555555u};
    for (uint32_t pass = 0; pass < 4; ++pass) {
        for (uint32_t i = 0; i < count; ++i) buffer[i] = patterns[pass] ^ i;
        for (uint32_t i = 0; i < count; ++i) {
            const uint32_t expected = patterns[pass] ^ i;
            const uint32_t actual = buffer[i];
            if (actual != expected) {
                if (!BATCH_MEMORY_ERRORS[id][0]) {
                    BATCH_MEMORY_ERRORS[id][1] = (uint32_t)(buffer + i);
                    BATCH_MEMORY_ERRORS[id][2] = expected;
                    BATCH_MEMORY_ERRORS[id][3] = actual;
                }
                BATCH_MEMORY_ERRORS[id][0]++;
            }
        }
    }
}

int main(void)
{
    const uint32_t tasklet_id = me();

    if (tasklet_id == 0u)
    {
        mem_reset();
    }
    barrier_wait(&global_barrier);

    if (DPU_INPUT_ARGUMENTS.aux_data_0 & 0x80000000u) {
        BATCH_MEMORY_ERRORS[tasklet_id][0] = 0;
        check_scratch(scratch_A[tasklet_id], BLOCK_SIZE / sizeof(T), tasklet_id);
        check_scratch(scratch_B[tasklet_id], 2 * BLOCK_SIZE / sizeof(T), tasklet_id);
        check_scratch(scratch_C[tasklet_id], 4 * BATCH_PACKETS_PER_TILE, tasklet_id);
        return 0;
    }

    const uint32_t n_size = DPU_INPUT_ARGUMENTS.n_size;
    const uint32_t n_size_pad = DPU_INPUT_ARGUMENTS.n_size_pad;
    const uint32_t nr_rows = DPU_INPUT_ARGUMENTS.nr_rows;
    const uint32_t max_rows = DPU_INPUT_ARGUMENTS.max_rows;
    const uint32_t nr_blocks = DPU_INPUT_ARGUMENTS.nr_blocks;
    const uint32_t modulus = DPU_INPUT_ARGUMENTS.modulus;
    const uint32_t batch_size = DPU_INPUT_ARGUMENTS.aux_data_0;

    if (nr_blocks == 0u || n_size == 0u || n_size_pad < n_size ||
        modulus != FERMAT_P || batch_size == 0u ||
        batch_size > MAX_BATCH_SIZE)
    {
        return 0;
    }

    const uint32_t elems_per_cache = BLOCK_SIZE >> T_BYTES_LOG2;
    const uint32_t out_elems_per_write = 8u >> T_BYTES_LOG2;
    const uint32_t rows_per_tile_max =
        BATCH_PACKETS_PER_TILE * out_elems_per_write;
    const uint32_t row_stride = n_size_pad << T_BYTES_LOG2;

    const uint32_t matrix_block_bytes = max_rows * row_stride;
    const uint32_t matrix_bytes = nr_blocks * matrix_block_bytes;
    const uint32_t vector_block_bytes = n_size_pad << T_BYTES_LOG2;
    const uint32_t vector_bytes = nr_blocks * vector_block_bytes;
    const uint32_t output_block_bytes = max_rows << T_BYTES_LOG2;
    const uint32_t output_bytes = nr_blocks * output_block_bytes;

    const uint32_t mram_base_addr_A = (uint32_t)DPU_MRAM_HEAP_POINTER;
    const uint32_t mram_base_addr_B = mram_base_addr_A + matrix_bytes;
    const uint32_t mram_base_addr_C =
        mram_base_addr_B + batch_size * vector_bytes;

    T *cache_A = scratch_A[tasklet_id];
    T *cache_B = scratch_B[tasklet_id];
    uint32_t *acc32 = scratch_C[tasklet_id];

    const uint32_t total_output_packets =
        div_ceil_u32(nr_rows, out_elems_per_write);
    if (total_output_packets == 0u)
    {
        return 0;
    }
    const uint32_t total_work_packets = nr_blocks * total_output_packets;
    const uint32_t work_packets_per_tasklet =
        div_ceil_u32(total_work_packets, NR_TASKLETS);
    const uint32_t work_start = tasklet_id * work_packets_per_tasklet;
    const uint32_t work_end =
        (work_start + work_packets_per_tasklet > total_work_packets)
            ? total_work_packets
            : (work_start + work_packets_per_tasklet);
    if (work_start >= work_end)
    {
        return 0;
    }

    for (uint32_t query_base = 0u; query_base < batch_size;
         query_base += BATCH_QUERY_TILE)
    {
        const uint32_t query_count =
            (batch_size - query_base > BATCH_QUERY_TILE)
                ? BATCH_QUERY_TILE
                : (batch_size - query_base);

        uint32_t cur_blk = work_start / total_output_packets;
        uint32_t cur_pkt = work_start - cur_blk * total_output_packets;
        uint32_t work_remaining = work_end - work_start;
        uint32_t block_A_base =
            mram_base_addr_A + cur_blk * matrix_block_bytes;

        while (work_remaining > 0u)
        {
            uint32_t tile_packets = BATCH_PACKETS_PER_TILE;
            const uint32_t remain_block = total_output_packets - cur_pkt;
            if (tile_packets > remain_block)
            {
                tile_packets = remain_block;
            }
            if (tile_packets > work_remaining)
            {
                tile_packets = work_remaining;
            }

            const uint32_t base_row = cur_pkt * out_elems_per_write;
            const uint32_t tile_rows = tile_packets * out_elems_per_write;
            const uint32_t valid_tile_rows =
                (base_row + tile_rows > nr_rows)
                    ? (nr_rows - base_row)
                    : tile_rows;
            const uint32_t base_row_addr =
                block_A_base + base_row * row_stride;

            for (uint32_t q = 0u; q < query_count; ++q)
            {
                uint32_t *query_acc = acc32 + q * rows_per_tile_max;
                for (uint32_t r = 0u; r < tile_rows; ++r)
                {
                    query_acc[r] = 0u;
                }
            }

            for (uint32_t col = 0u; col < n_size;
                 col += elems_per_cache)
            {
                const uint32_t remain = n_size - col;
                const uint32_t chunk_elems =
                    remain > elems_per_cache ? elems_per_cache : remain;
                const uint32_t read_elems = (chunk_elems + 1u) & ~1u;
                const uint32_t read_col_bytes = col << T_BYTES_LOG2;
                const uint32_t read_bytes = read_elems << T_BYTES_LOG2;
                uint32_t b_high[BATCH_QUERY_TILE];
                for (uint32_t q = 0u; q < query_count; ++q)
                {
                    T *query_cache = cache_B + q * elems_per_cache;
                    const uint32_t block_B_base =
                        mram_base_addr_B +
                        (query_base + q) * vector_bytes +
                        cur_blk * vector_block_bytes;
                    mram_read((__mram_ptr void const *)(block_B_base +
                                                        read_col_bytes),
                              query_cache, read_bytes);
                    b_high[q] = chunk_high(query_cache, chunk_elems);
                }

                uint32_t cur_row_addr = base_row_addr + read_col_bytes;
                for (uint32_t r = 0u; r < valid_tile_rows; ++r)
                {
                    mram_read((__mram_ptr void const *)cur_row_addr, cache_A,
                              read_bytes);
                    cur_row_addr += row_stride;

                    const uint32_t a_high = chunk_high(cache_A, chunk_elems);
                    if (query_count == 2u && !(a_high | b_high[0] | b_high[1])) {
                        const uint64_t sums = dot_pair_fast(
                            cache_A, cache_B, cache_B + elems_per_cache, chunk_elems);
                        acc32[r] = fermat_add(acc32[r], (uint32_t)sums);
                        acc32[rows_per_tile_max + r] = fermat_add(
                            acc32[rows_per_tile_max + r], (uint32_t)(sums >> 32));
                    } else {
                        for (uint32_t q = 0; q < query_count; ++q) {
                            const uint32_t value = dot_single(cache_A,
                                cache_B + q * elems_per_cache, chunk_elems,
                                a_high | b_high[q]);
                            uint32_t *out = acc32 + q * rows_per_tile_max + r;
                            *out = fermat_add(*out, value);
                        }
                    }
                }
            }

            for (uint32_t q = 0u; q < query_count; ++q)
            {
                const uint32_t block_C_base =
                    mram_base_addr_C +
                    (query_base + q) * output_bytes +
                    cur_blk * output_block_bytes;
                mram_write(acc32 + q * rows_per_tile_max,
                           (__mram_ptr void *)(block_C_base +
                                               (base_row << T_BYTES_LOG2)),
                           tile_packets * 8u);
            }

            cur_pkt += tile_packets;
            work_remaining -= tile_packets;
            if (cur_pkt >= total_output_packets)
            {
                cur_pkt = 0u;
                ++cur_blk;
                block_A_base += matrix_block_bytes;
            }
        }
    }

    return 0;
}
