#include <stdint.h>
#include <defs.h>
#include <mram.h>

#include "alu_probe_common.h"

__host struct probe_config probe_config;
__host struct probe_summary probe_summaries[NR_TASKLETS];
__mram_noinit struct probe_observation
    probe_observations[NR_TASKLETS][PROBE_MAX_CASES];

/* Explicit clobbers keep operands and the output pointer outside every
 * hard-coded register. The memory clobber covers the six assembly stores. */
static __attribute__((noinline)) void tail_registers(
    uint32_t a, uint32_t b, struct probe_result *out)
{
    __asm__ volatile(
        "move r4, %[a]\n\t"
        "move r11, %[b]\n\t"
        "mul_ul_ul r12, r4, r11\n\t"
        "mul_ul_uh r13, r4, r11\n\t"
        "mul_uh_ul r14, r4, r11\n\t"
        "mul_uh_uh r15, r4, r11\n\t"
        "sw %[out], 0, r4\n\t"
        "sw %[out], 4, r11\n\t"
        "sw %[out], 8, r12\n\t"
        "sw %[out], 12, r13\n\t"
        "sw %[out], 16, r14\n\t"
        "sw %[out], 20, r15\n\t"
        :
        : [a] "r"(a), [b] "r"(b), [out] "r"(out)
        : "r4", "r11", "r12", "r13", "r14", "r15", "memory");
}

static __attribute__((noinline)) void unrolled_registers(
    uint32_t a, uint32_t b, struct probe_result *out)
{
    __asm__ volatile(
        "move r11, %[a]\n\t"
        "move r12, %[b]\n\t"
        "mul_ul_ul r13, r11, r12\n\t"
        "mul_ul_uh r14, r11, r12\n\t"
        "mul_uh_ul r15, r11, r12\n\t"
        "mul_uh_uh r16, r11, r12\n\t"
        "sw %[out], 0, r11\n\t"
        "sw %[out], 4, r12\n\t"
        "sw %[out], 8, r13\n\t"
        "sw %[out], 12, r14\n\t"
        "sw %[out], 16, r15\n\t"
        "sw %[out], 20, r16\n\t"
        :
        : [a] "r"(a), [b] "r"(b), [out] "r"(out)
        : "r11", "r12", "r13", "r14", "r15", "r16", "memory");
}

/* Reference arithmetic on the DPU deliberately avoids byte-multiply
 * instructions. The host also checks every raw observation independently. */
static uint32_t multiply_by_addition(uint32_t a, uint32_t b)
{
    uint32_t product = 0;
    for (uint32_t bit = 0; bit < 8; ++bit) {
        if (b & 1u)
            product += a;
        a <<= 1;
        b >>= 1;
    }
    return product;
}

int main(void)
{
    const uint32_t tasklet = me();
    struct probe_summary *summary = &probe_summaries[tasklet];
    *summary = (struct probe_summary){0};
    summary->tasklet = tasklet;
    if (probe_config.first_case > PROBE_MAX_CASES ||
        probe_config.case_count > PROBE_MAX_CASES - probe_config.first_case)
        return 1;

    for (uint32_t i = 0; i < probe_config.case_count; ++i) {
        const uint32_t index = probe_config.first_case + i;
        uint32_t a, b;
        uint32_t expected[PROBE_FIELDS];
        __dma_aligned struct probe_observation observation;
        probe_operands(index, tasklet, &a, &b);
        expected[0] = a;
        expected[1] = b;
        expected[2] = multiply_by_addition(a & 255u, b & 255u);
        expected[3] = multiply_by_addition(a & 255u, (b >> 8) & 255u);
        expected[4] = multiply_by_addition((a >> 8) & 255u, b & 255u);
        expected[5] = multiply_by_addition((a >> 8) & 255u, (b >> 8) & 255u);
        tail_registers(a, b, &observation.mode[0]);
        unrolled_registers(a, b, &observation.mode[1]);
        for (uint32_t mode = 0; mode < PROBE_MODES; ++mode) {
            const struct probe_result *result = &observation.mode[mode];
            for (uint32_t field = 0; field < PROBE_FIELDS; ++field) {
                const uint32_t actual = field == 0 ? result->a :
                    field == 1 ? result->b : result->product[field - 2];
                struct probe_error *error = &summary->field[mode][field];
                if (actual != expected[field]) {
                    if (error->count == 0) {
                        error->first_case = index;
                        error->expected = expected[field];
                        error->actual = actual;
                    }
                    ++error->count;
                }
            }
        }
        mram_write(&observation, &probe_observations[tasklet][i],
                   sizeof(observation));
        ++summary->completed_cases;
    }
    return 0;
}
