#include <stdint.h>

#include <alloc.h>
#include <barrier.h>
#include <defs.h>
#include <mram.h>
#include <built_ins.h>
#include "common.h"

__host dpu_arguments_t DPU_INPUT_ARGUMENTS;

BARRIER_INIT(global_barrier, NR_TASKLETS);

#ifndef PACKETS_PER_TILE
#define PACKETS_PER_TILE 64u
#endif

static inline uint32_t div_ceil_u32(uint32_t num, uint32_t den)
{
    return (num + den - 1u) / den;
}

#define MUL_ADD(acc, op, a, b)                                        \
    do                                                                \
    {                                                                 \
        uint32_t p_;                                                  \
        __asm__(op " %0, %1, %2" : "=&r"(p_) : "r"(a), "r"(b));       \
        (acc) += p_;                                                  \
    } while (0)

#define ACCUM24(s0, s1, s2, s3, s4, a, ah, b, bh)                     \
    do                                                                \
    {                                                                 \
        MUL_ADD(s0, "mul_ul_ul", a, b);                    \
        MUL_ADD(s1, "mul_ul_uh", a, b);                    \
        MUL_ADD(s1, "mul_uh_ul", a, b);                    \
        MUL_ADD(s2, "mul_uh_uh", a, b);                    \
        MUL_ADD(s2, "mul_ul_ul", a, bh);                   \
        MUL_ADD(s2, "mul_ul_ul", ah, b);                   \
        MUL_ADD(s3, "mul_uh_ul", a, bh);                   \
        MUL_ADD(s3, "mul_ul_uh", ah, b);                   \
        MUL_ADD(s4, "mul_ul_ul", ah, bh);                  \
    } while (0)

static inline uint32_t mod_p_8(uint32_t x, uint32_t p)
{
    uint64_t d = x;
    __asm__("div_step %[d], %[p], %[d], 7\n\t"
            "div_step %[d], %[p], %[d], 6\n\t"
            "div_step %[d], %[p], %[d], 5\n\t"
            "div_step %[d], %[p], %[d], 4\n\t"
            "div_step %[d], %[p], %[d], 3\n\t"
            "div_step %[d], %[p], %[d], 2\n\t"
            "div_step %[d], %[p], %[d], 1\n\t"
            "div_step %[d], %[p], %[d], 0"
            : [d] "+r"(d)
            : [p] "r"(p));
    return (uint32_t)d;
}

static inline uint32_t add_row_sum(uint32_t acc, uint32_t s0, uint32_t s1,
                                   uint32_t s2, uint32_t s3, uint32_t s4,
                                   uint32_t p)
{
    const uint64_t t = (uint64_t)s0 + ((uint64_t)s1 << 8) +
                       ((uint64_t)s2 << 16) + ((uint64_t)s3 << 24) +
                       ((uint64_t)s4 << 32);
    const uint32_t lo = (uint32_t)t;
    uint32_t red = (uint32_t)(t >> 32) % p;
    red = mod_p_8((red << 8) | (lo >> 24), p);
    red = mod_p_8((red << 8) | ((lo >> 16) & 0xFFu), p);
    red = mod_p_8((red << 8) | ((lo >> 8) & 0xFFu), p);
    red = mod_p_8((red << 8) | (lo & 0xFFu), p);
    uint32_t r = acc + red;
    if (r >= p)
    {
        r -= p;
    }
    return r;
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
    const uint32_t p = DPU_INPUT_ARGUMENTS.modulus;

    if (nr_blocks == 0u || n_size == 0u || n_size_pad < n_size ||
        (n_size_pad & 1u) != 0u || p < 2u || p > (1u << 24))
    {
        return 0;
    }

    const uint32_t elems_per_cache = BLOCK_SIZE >> 2;
    const uint32_t out_elems_per_write = 2u;
    const uint32_t rows_per_tile_max = PACKETS_PER_TILE * out_elems_per_write;
    const uint32_t row_stride = n_size_pad << 2;

    const uint32_t matrix_block_bytes = max_rows * row_stride;
    const uint32_t matrix_bytes = nr_blocks * matrix_block_bytes;
    const uint32_t vector_block_bytes = n_size_pad << 2;
    const uint32_t vector_bytes = nr_blocks * vector_block_bytes;
    const uint32_t output_block_bytes = max_rows << 2;

    const uint32_t mram_base_addr_A = (uint32_t)DPU_MRAM_HEAP_POINTER;
    const uint32_t mram_base_addr_B = mram_base_addr_A + matrix_bytes;
    const uint32_t mram_base_addr_C = mram_base_addr_B + vector_bytes;

#define SLOT (BLOCK_SIZE >> 2)
    uint32_t *buf = (uint32_t *)mem_alloc(3u * BLOCK_SIZE);
    uint32_t *acc32 = (uint32_t *)mem_alloc(rows_per_tile_max * sizeof(uint32_t));
    if (buf == NULL || acc32 == NULL)
    {
        return 0;
    }

    const uint32_t total_output_packets = div_ceil_u32(nr_rows, out_elems_per_write);
    if (total_output_packets == 0u)
    {
        return 0;
    }

    const uint32_t total_work_packets = nr_blocks * total_output_packets;
    const uint32_t work_packets_per_tasklet = div_ceil_u32(total_work_packets, NR_TASKLETS);
    const uint32_t work_start = tasklet_id * work_packets_per_tasklet;
    const uint32_t work_end =
        (work_start + work_packets_per_tasklet > total_work_packets)
            ? total_work_packets
            : (work_start + work_packets_per_tasklet);

    if (work_start >= work_end)
    {
        return 0;
    }

    uint32_t cur_blk = work_start / total_output_packets;
    uint32_t cur_pkt = work_start - cur_blk * total_output_packets;
    uint32_t work_remaining = work_end - work_start;

    uint32_t block_A_base = mram_base_addr_A + cur_blk * matrix_block_bytes;
    uint32_t block_B_base = mram_base_addr_B + cur_blk * vector_block_bytes;
    uint32_t block_C_base = mram_base_addr_C + cur_blk * output_block_bytes;

    while (work_remaining > 0u)
    {
        uint32_t tile_packets = PACKETS_PER_TILE;
        const uint32_t remain_block = total_output_packets - cur_pkt;
        if (tile_packets > remain_block)
        {
            tile_packets = remain_block;
        }
        if (tile_packets > work_remaining)
        {
            tile_packets = work_remaining;
        }

        {
            const uint32_t base_row = cur_pkt * out_elems_per_write;
            const uint32_t tile_rows = tile_packets * out_elems_per_write;
            const uint32_t base_row_addr = block_A_base + base_row * row_stride;
            const uint32_t valid_tile_rows =
                (base_row + tile_rows > nr_rows) ? (nr_rows - base_row) : tile_rows;

            for (uint32_t r = 0; r < tile_rows; r++)
            {
                acc32[r] = 0u;
            }

            for (uint32_t col = 0; col < n_size; col += elems_per_cache)
            {
                const uint32_t remain = n_size - col;
                const uint32_t chunk_elems = (remain > elems_per_cache) ? elems_per_cache : remain;
                const uint32_t read_elems = (chunk_elems + 1u) & ~1u;
                const uint32_t read_bytes = read_elems << 2;
                const uint32_t col_bytes = col << 2;

                mram_read((__mram_ptr void const *)(block_B_base + col_bytes), buf, read_bytes);

                uint32_t cur_row_addr = base_row_addr + col_bytes;
                const int one_dma = (read_elems == n_size_pad) && (read_elems == SLOT);
                uint32_t r = 0;

                for (; r + 1u < valid_tile_rows; r += 2u)
                {
                    if (one_dma)
                    {
                        mram_read((__mram_ptr void const *)cur_row_addr, buf + SLOT, read_bytes << 1);
                    }
                    else
                    {
                        mram_read((__mram_ptr void const *)cur_row_addr, buf + SLOT, read_bytes);
                        mram_read((__mram_ptr void const *)(cur_row_addr + row_stride), buf + 2u * SLOT, read_bytes);
                    }
                    cur_row_addr += row_stride << 1;

                    uint32_t x0 = 0, x1 = 0, x2 = 0, x3 = 0, x4 = 0;
                    uint32_t y0 = 0, y1 = 0, y2 = 0, y3 = 0, y4 = 0;
                    const uint32_t *q = buf;
                    uint32_t pairs = chunk_elems >> 1;
                    while (pairs != 0u)
                    {
                        uint32_t b = q[0], bh = b >> 16;
                        uint32_t a = q[SLOT], ah = a >> 16;
                        ACCUM24(x0, x1, x2, x3, x4, a, ah, b, bh);
                        a = q[2u * SLOT]; ah = a >> 16;
                        ACCUM24(y0, y1, y2, y3, y4, a, ah, b, bh);
                        b = q[1]; bh = b >> 16;
                        a = q[SLOT + 1u]; ah = a >> 16;
                        ACCUM24(x0, x1, x2, x3, x4, a, ah, b, bh);
                        a = q[2u * SLOT + 1u]; ah = a >> 16;
                        ACCUM24(y0, y1, y2, y3, y4, a, ah, b, bh);
                        q += 2;
                        --pairs;
                    }
                    if (chunk_elems & 1u)
                    {
                        const uint32_t b = q[0], bh = b >> 16;
                        uint32_t a = q[SLOT], ah = a >> 16;
                        ACCUM24(x0, x1, x2, x3, x4, a, ah, b, bh);
                        a = q[2u * SLOT]; ah = a >> 16;
                        ACCUM24(y0, y1, y2, y3, y4, a, ah, b, bh);
                    }
                    acc32[r] = add_row_sum(acc32[r], x0, x1, x2, x3, x4, p);
                    acc32[r + 1u] = add_row_sum(acc32[r + 1u], y0, y1, y2, y3, y4, p);
                }

                for (; r < valid_tile_rows; r++)
                {
                    mram_read((__mram_ptr void const *)cur_row_addr, buf + SLOT, read_bytes);
                    cur_row_addr += row_stride;
                    uint32_t x0 = 0, x1 = 0, x2 = 0, x3 = 0, x4 = 0;
                    for (uint32_t i = 0; i < chunk_elems; i++)
                    {
                        const uint32_t b = buf[i], bh = b >> 16;
                        const uint32_t a = buf[SLOT + i], ah = a >> 16;
                        ACCUM24(x0, x1, x2, x3, x4, a, ah, b, bh);
                    }
                    acc32[r] = add_row_sum(acc32[r], x0, x1, x2, x3, x4, p);
                }
            }

            mram_write(acc32, (__mram_ptr void *)(block_C_base + (base_row << 2)), tile_packets * 8u);
        }

        cur_pkt += tile_packets;
        work_remaining -= tile_packets;
        if (cur_pkt >= total_output_packets)
        {
            cur_pkt = 0u;
            cur_blk++;
            block_A_base += matrix_block_bytes;
            block_B_base += vector_block_bytes;
            block_C_base += output_block_bytes;
        }
    }

    return 0;
}
