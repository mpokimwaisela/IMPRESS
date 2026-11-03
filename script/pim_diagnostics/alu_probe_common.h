#ifndef PIM_ALU_PROBE_COMMON_H
#define PIM_ALU_PROBE_COMMON_H

#include <stdint.h>

#ifndef NR_TASKLETS
#define NR_TASKLETS 12
#endif

#define PROBE_BYTE_CASES 65536u
#define PROBE_PATTERN_CASES 256u
#define PROBE_MAX_CASES (PROBE_BYTE_CASES + PROBE_PATTERN_CASES)
#define PROBE_MODES 2u
#define PROBE_FIELDS 6u

struct probe_config {
    uint32_t first_case;
    uint32_t case_count;
};

/* a, b are explicit reads of the source registers after the multiplies. */
struct probe_result {
    uint32_t a;
    uint32_t b;
    uint32_t product[4];
};

struct probe_observation {
    struct probe_result mode[PROBE_MODES];
};

struct probe_error {
    uint32_t count;
    uint32_t first_case;
    uint32_t expected;
    uint32_t actual;
};

struct probe_summary {
    uint32_t completed_cases;
    uint32_t tasklet;
    struct probe_error field[PROBE_MODES][PROBE_FIELDS];
};

/* The first 65,536 cases cover every 8-bit operand pair in all four
 * byte-select instructions. Further cases distinguish low/high bytes and
 * check that the upper 16 bits are ignored. No multiply is used here. */
static inline void probe_operands(uint32_t index, uint32_t tasklet,
                                  uint32_t *a, uint32_t *b)
{
    if (index < PROBE_BYTE_CASES) {
        const uint32_t x = index >> 8;
        const uint32_t y = index & 255u;
        *a = x | (x << 8);
        *b = y | (y << 8);
    } else {
        const uint32_t pattern = index - PROBE_BYTE_CASES;
        uint32_t x = 0x9e3779b9u ^ pattern ^ (tasklet << 20);
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        *a = x;
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        *b = x;
        if (pattern < 32u) {
            *a = 1u << pattern;
            *b = ~*a;
        } else if (pattern < 64u) {
            *b = 1u << (pattern - 32u);
            *a = ~*b;
        }
    }
}

#endif
