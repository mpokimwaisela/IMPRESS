#include <stdint.h>

#include <alloc.h>
#include <barrier.h>
#include <built_ins.h>
#include <defs.h>
#include <mram.h>

/* This kernel has independent tuning defaults; leave common.h unchanged. */
#ifndef NR_TASKLETS
#define NR_TASKLETS 12
#endif
#ifndef BL
#define BL 9
#endif
#include "common.h"

/*
 * Throughput-oriented batch Fermat GEMV. ABI and MRAM layout match the original
 * experimental batch kernel:
 *   A: [block][max_rows][n_size_pad]
 *   B: [query][block][n_size_pad]
 *   C: [query][block][max_rows]
 * aux_data_0 is the runtime query count (or bit 31 for scratch diagnostics).
 *
 * A four-query tile reuses every matrix DMA and WRAM element load four times.
 * Two accumulators suffice because 2^16 == -1 mod 65537:
 *   base += a_low*b_low - a_high*b_high;
 *   mid  += a_low*b_high + a_high*b_low.
 * Each chunk is reduced before the next chunk to keep signed sums bounded.
 * For the maximum supported 2 KiB DMA, |base| <= 512*65537 and mid <=
 * 512*2*65025, so signed 32-bit accumulation/reduction cannot overflow.
 *
 * Every MAC explicitly clobbers r4, including the scalar remainder, so the
 * compiler cannot place live inputs/accumulators in the register implicated
 * in the rank2/tasklet0 fault. Padding is used only for the packed prescan;
 * dot products process the actual column count to avoid extra multiplies.
 * This is a software workaround, not a diagnosis or repair of that device.
 */

__host dpu_arguments_t DPU_INPUT_ARGUMENTS;
BARRIER_INIT(global_barrier, NR_TASKLETS);

#ifndef MAX_BATCH_SIZE
#define MAX_BATCH_SIZE 16u
#endif
#define BATCH_QUERY_TILE 4u
#ifndef BATCH_PACKETS_PER_TILE
#define BATCH_PACKETS_PER_TILE 32u
#endif
#define T_BYTES_LOG2 2u
#define FERMAT_P 65537u
#define CACHE_ELEMS (BLOCK_SIZE / sizeof(T))

#if BL < 5 || BL > 11
#error "The QPS kernel requires DMA chunks between 32 and 2048 bytes"
#endif
#if BATCH_PACKETS_PER_TILE < 1 || BATCH_PACKETS_PER_TILE > 256
#error "Output DMA writes must be between 8 and 2048 bytes"
#endif

static inline uint32_t div_ceil_u32(uint32_t num, uint32_t den)
{
    return (num + den - 1u) / den;
}

static inline uint32_t fermat_add(uint32_t a, uint32_t b)
{
    uint32_t r = a + b;
    if (r >= FERMAT_P) r -= FERMAT_P;
    return r;
}

static inline uint32_t fermat_reduce_signed(int32_t base, uint32_t mid)
{
    const int32_t value = base + (int32_t)((mid & 255u) << 8) -
                         (int32_t)(mid >> 8);
    /* DPU clang implements signed right shift as an arithmetic shift. */
    int32_t result = (int32_t)((uint32_t)value & 65535u) - (value >> 16);
    if (result < 0) result += (int32_t)FERMAT_P;
    if (result >= (int32_t)FERMAT_P) result -= (int32_t)FERMAT_P;
    return (uint32_t)result;
}

/* One scratch register and two accumulators per query. The explicit r4
 * clobber is deliberate: changing the code must preserve that exclusion. */
#define MAC_FAST(base, mid, av, bv)                                        \
    do {                                                                 \
        uint32_t product_;                                               \
        __asm__ volatile(                                                \
            "mul_ul_ul %[p], %[a], %[b]\n\t"                             \
            "add %[lo], %[lo], %[p]\n\t"                               \
            "mul_uh_uh %[p], %[a], %[b]\n\t"                             \
            "sub %[lo], %[lo], %[p]\n\t"                               \
            "mul_ul_uh %[p], %[a], %[b]\n\t"                             \
            "add %[mi], %[mi], %[p]\n\t"                               \
            "mul_uh_ul %[p], %[a], %[b]\n\t"                             \
            "add %[mi], %[mi], %[p]"                                    \
            : [lo] "+&r"(base), [mi] "+&r"(mid), [p] "=&r"(product_) \
            : [a] "r"((uint32_t)(av)), [b] "r"((uint32_t)(bv))          \
            : "r4");                                                   \
    } while (0)

#define MAC_GUARDED(base, mid, av, bv)                                    \
    do {                                                                 \
        const uint32_t a_ = (av), b_ = (bv);                              \
        if (__builtin_expect((a_ | b_) >> 16, 0)) {                       \
            /* A 17th bit can only represent -1 for canonical inputs.    \
             * Returning p for a zero product is harmless before reduce. */ \
            (base) += (int32_t)((a_ >> 16) ? FERMAT_P - b_ : FERMAT_P - a_); \
        } else {                                                         \
            MAC_FAST(base, mid, a_, b_);                                 \
        }                                                                \
    } while (0)

/* Each logical chunk is padded in WRAM, never by reading beyond its MRAM
 * row. This also discards an arbitrary host padding word on odd widths. */
static inline uint32_t pad_and_high(T *values, uint32_t count, uint32_t padded)
{
    for (uint32_t i = count; i < padded; ++i) values[i] = 0;
    typedef uint64_t __attribute__((may_alias)) packed_t;
    const packed_t *packed = (const packed_t *)values;
    uint32_t lo = 0, hi = 0;
    for (uint32_t i = 0; i < padded; i += 8, packed += 4) {
        const uint64_t v0 = packed[0], v1 = packed[1];
        const uint64_t v2 = packed[2], v3 = packed[3];
        lo |= (uint32_t)v0 | (uint32_t)v1 | (uint32_t)v2 | (uint32_t)v3;
        hi |= (uint32_t)(v0 >> 32) | (uint32_t)(v1 >> 32) |
              (uint32_t)(v2 >> 32) | (uint32_t)(v3 >> 32);
    }
    return (lo | hi) >> 16;
}

static __attribute__((noinline)) void dot_four_fast(
    const T *a, const T *b, uint32_t count, uint32_t result[4])
{
    int32_t l0 = 0, l1 = 0, l2 = 0, l3 = 0;
    uint32_t m0 = 0, m1 = 0, m2 = 0, m3 = 0;
#define STEP(i) do {                                                     \
    const uint32_t av = a[i];                                            \
    MAC_FAST(l0, m0, av, b[i]);                                          \
    MAC_FAST(l1, m1, av, b[CACHE_ELEMS + (i)]);                          \
    MAC_FAST(l2, m2, av, b[2 * CACHE_ELEMS + (i)]);                      \
    MAC_FAST(l3, m3, av, b[3 * CACHE_ELEMS + (i)]);                      \
} while (0)
    for (uint32_t groups = count >> 3; groups; --groups) {
        STEP(0); STEP(1); STEP(2); STEP(3);
        STEP(4); STEP(5); STEP(6); STEP(7);
        a += 8;
        b += 8;
    }
    for (uint32_t i = 0; i < (count & 7u); ++i) { STEP(i); }
#undef STEP
    result[0] = fermat_reduce_signed(l0, m0);
    result[1] = fermat_reduce_signed(l1, m1);
    result[2] = fermat_reduce_signed(l2, m2);
    result[3] = fermat_reduce_signed(l3, m3);
}

/* Fuse the two-query remainder as well; an odd last query uses dot_single. */
static __attribute__((noinline)) uint64_t dot_pair_fast(
    const T *a, const T *b, uint32_t count)
{
    int32_t l0 = 0, l1 = 0;
    uint32_t m0 = 0, m1 = 0;
#define PAIR_STEP(i) do {                                                 \
    const uint32_t av = a[i];                                            \
    MAC_FAST(l0, m0, av, b[i]);                                          \
    MAC_FAST(l1, m1, av, b[CACHE_ELEMS + (i)]);                          \
} while (0)
    for (uint32_t groups = count >> 3; groups; --groups) {
        PAIR_STEP(0); PAIR_STEP(1); PAIR_STEP(2); PAIR_STEP(3);
        PAIR_STEP(4); PAIR_STEP(5); PAIR_STEP(6); PAIR_STEP(7);
        a += 8;
        b += 8;
    }
    for (uint32_t i = 0; i < (count & 7u); ++i) { PAIR_STEP(i); }
#undef PAIR_STEP
    return (uint64_t)fermat_reduce_signed(l0, m0) |
           ((uint64_t)fermat_reduce_signed(l1, m1) << 32);
}

static __attribute__((noinline)) uint32_t dot_single(
    const T *a, const T *b, uint32_t count, uint32_t high)
{
    int32_t base = 0;
    uint32_t mid = 0;
    if (__builtin_expect(high != 0u, 0)) {
        for (uint32_t groups = count >> 3; groups; --groups) {
            MAC_GUARDED(base, mid, a[0], b[0]);
            MAC_GUARDED(base, mid, a[1], b[1]);
            MAC_GUARDED(base, mid, a[2], b[2]);
            MAC_GUARDED(base, mid, a[3], b[3]);
            MAC_GUARDED(base, mid, a[4], b[4]);
            MAC_GUARDED(base, mid, a[5], b[5]);
            MAC_GUARDED(base, mid, a[6], b[6]);
            MAC_GUARDED(base, mid, a[7], b[7]);
            a += 8;
            b += 8;
        }
        for (uint32_t i = 0; i < (count & 7u); ++i) {
            MAC_GUARDED(base, mid, a[i], b[i]);
        }
    } else {
        for (uint32_t groups = count >> 3; groups; --groups) {
            MAC_FAST(base, mid, a[0], b[0]);
            MAC_FAST(base, mid, a[1], b[1]);
            MAC_FAST(base, mid, a[2], b[2]);
            MAC_FAST(base, mid, a[3], b[3]);
            MAC_FAST(base, mid, a[4], b[4]);
            MAC_FAST(base, mid, a[5], b[5]);
            MAC_FAST(base, mid, a[6], b[6]);
            MAC_FAST(base, mid, a[7], b[7]);
            a += 8;
            b += 8;
        }
        for (uint32_t i = 0; i < (count & 7u); ++i) {
            MAC_FAST(base, mid, a[i], b[i]);
        }
    }
    return fermat_reduce_signed(base, mid);
}

/* Default scratch: A=512 + B=2048 + C=1024 bytes per tasklet, or 42 KiB
 * for 12 tasklets. The linker enforces WRAM capacity for other tuning values. */
static __dma_aligned T scratch_A[NR_TASKLETS][CACHE_ELEMS];
static __dma_aligned T scratch_B[NR_TASKLETS][BATCH_QUERY_TILE * CACHE_ELEMS];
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
        check_scratch(scratch_B[tasklet_id], BATCH_QUERY_TILE * BLOCK_SIZE / sizeof(T), tasklet_id);
        check_scratch(scratch_C[tasklet_id], BATCH_QUERY_TILE * 2 * BATCH_PACKETS_PER_TILE, tasklet_id);
        return 0;
    }

    const uint32_t n_size = DPU_INPUT_ARGUMENTS.n_size;
    const uint32_t n_size_pad = DPU_INPUT_ARGUMENTS.n_size_pad;
    const uint32_t nr_rows = DPU_INPUT_ARGUMENTS.nr_rows;
    const uint32_t max_rows = DPU_INPUT_ARGUMENTS.max_rows;
    const uint32_t nr_blocks = DPU_INPUT_ARGUMENTS.nr_blocks;
    const uint32_t modulus = DPU_INPUT_ARGUMENTS.modulus;
    const uint32_t batch_size = DPU_INPUT_ARGUMENTS.aux_data_0;

    if (nr_blocks == 0u || n_size == 0u || n_size_pad < n_size || (n_size_pad & 1u) ||
        max_rows < nr_rows || (max_rows & 1u) ||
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
                const uint32_t scan_elems = (chunk_elems + 7u) & ~7u;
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
                    b_high[q] = pad_and_high(query_cache, chunk_elems, scan_elems);
                }

                uint32_t cur_row_addr = base_row_addr + read_col_bytes;
                for (uint32_t r = 0u; r < valid_tile_rows; ++r)
                {
                    mram_read((__mram_ptr void const *)cur_row_addr, cache_A,
                              read_bytes);
                    cur_row_addr += row_stride;

                    const uint32_t a_high = pad_and_high(cache_A, chunk_elems, scan_elems);
                    if (query_count == 4u &&
                        !(a_high | b_high[0] | b_high[1] | b_high[2] | b_high[3]))
                    {
                        uint32_t sums[4];
                        dot_four_fast(cache_A, cache_B, chunk_elems, sums);
                        for (uint32_t q = 0; q < 4u; ++q) {
                            uint32_t *out = acc32 + q * rows_per_tile_max + r;
                            *out = fermat_add(*out, sums[q]);
                        }
                    }
                    else
                    {
                        uint32_t q = 0;
                        while (q < query_count) {
                            uint32_t *out = acc32 + q * rows_per_tile_max + r;
                            if (q + 1u < query_count &&
                                !(a_high | b_high[q] | b_high[q + 1u])) {
                                const uint64_t sums = dot_pair_fast(cache_A,
                                    cache_B + q * elems_per_cache, chunk_elems);
                                *out = fermat_add(*out, (uint32_t)sums);
                                out += rows_per_tile_max;
                                *out = fermat_add(*out, (uint32_t)(sums >> 32));
                                q += 2u;
                            } else {
                                const uint32_t value = dot_single(cache_A,
                                    cache_B + q * elems_per_cache, chunk_elems,
                                    a_high | b_high[q]);
                                *out = fermat_add(*out, value);
                                ++q;
                            }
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
