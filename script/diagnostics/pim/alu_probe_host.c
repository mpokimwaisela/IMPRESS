#include <errno.h>
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <dpu.h>
#include <dpu_management.h>

#include "alu_probe_common.h"

static const char *const modes[PROBE_MODES] = {"tail_r4_r11", "unroll_r11_r12"};
static const char *const fields[PROBE_FIELDS] = {
    "input_a", "input_b", "mul_ul_ul", "mul_ul_uh", "mul_uh_ul", "mul_uh_uh"
};

static void usage(const char *program)
{
    fprintf(stderr, "Usage: %s DPU_BINARY [--dpus N] [--cases N] [--first-case N]\n"
        "Defaults: 4 DPUs, 256 cases per tasklet, first case 32768.\n"
        "UPMEM_PROFILE selects the SDK backend/rank; all outputs are CPU checked.\n",
        program);
}

static uint32_t number(const char *value, const char *option)
{
    char *end;
    errno = 0;
    const unsigned long parsed = strtoul(value, &end, 0);
    if (errno || !*value || *end || value[0] == '-' || parsed > UINT32_MAX) {
        fprintf(stderr, "Invalid %s value: %s\n", option, value);
        exit(2);
    }
    return (uint32_t)parsed;
}

int main(int argc, char **argv)
{
    setvbuf(stdout, NULL, _IOLBF, 0);
    if (argc < 2 || strcmp(argv[1], "--help") == 0) {
        usage(argv[0]);
        return argc < 2 ? 2 : 0;
    }
    uint32_t nr_dpus = 4;
    struct probe_config config = {32768, 256};
    for (int arg = 2; arg < argc; arg += 2) {
        if (arg + 1 >= argc) {
            usage(argv[0]);
            return 2;
        }
        if (strcmp(argv[arg], "--dpus") == 0)
            nr_dpus = number(argv[arg + 1], argv[arg]);
        else if (strcmp(argv[arg], "--cases") == 0)
            config.case_count = number(argv[arg + 1], argv[arg]);
        else if (strcmp(argv[arg], "--first-case") == 0)
            config.first_case = number(argv[arg + 1], argv[arg]);
        else {
            usage(argv[0]);
            return 2;
        }
    }
    if (!nr_dpus || !config.case_count || config.first_case > PROBE_MAX_CASES ||
        config.case_count > PROBE_MAX_CASES - config.first_case) {
        fprintf(stderr, "DPUs/cases must be positive and case range must fit [0, %u).\n",
                PROBE_MAX_CASES);
        return 2;
    }
    struct probe_observation *observations =
        malloc((size_t)config.case_count * sizeof(*observations));
    if (!observations) {
        perror("malloc observations");
        return 2;
    }
    struct dpu_set_t set, dpu;
    const char *profile = getenv("UPMEM_PROFILE");
    printf("probe tasklets=%u first_case=%u cases=%u profile=%s\n",
           NR_TASKLETS, config.first_case, config.case_count, profile ? profile : "default");
    DPU_ASSERT(dpu_alloc(nr_dpus, profile, &set));
    DPU_ASSERT(dpu_load(set, argv[1], NULL));
    DPU_ASSERT(dpu_broadcast_to(set, "probe_config", 0, &config,
                              sizeof(config), DPU_XFER_DEFAULT));
    DPU_ASSERT(dpu_launch(set, DPU_SYNCHRONOUS));

    uint64_t total_errors = 0;
    uint32_t summary_errors = 0;
    uint32_t index;
    DPU_FOREACH(set, dpu, index) {
        struct dpu_t *handle = dpu_from_set(dpu);
        const uint32_t rank = dpu_get_rank_id(dpu_get_rank(handle));
        const uint32_t slice = dpu_get_slice_id(handle);
        const uint32_t member = dpu_get_member_id(handle);
        struct probe_summary summaries[NR_TASKLETS];
        DPU_ASSERT(dpu_copy_from(dpu, "probe_summaries", 0, summaries, sizeof(summaries)));
        for (uint32_t tasklet = 0; tasklet < NR_TASKLETS; ++tasklet) {
            struct probe_summary expected_summary = {0};
            expected_summary.tasklet = tasklet;
            expected_summary.completed_cases = config.case_count;
            const uint32_t offset = tasklet * PROBE_MAX_CASES * sizeof(*observations);
            DPU_ASSERT(dpu_copy_from(dpu, "probe_observations", offset, observations,
                                    (size_t)config.case_count * sizeof(*observations)));
            for (uint32_t i = 0; i < config.case_count; ++i) {
                const uint32_t case_index = config.first_case + i;
                uint32_t a, b;
                probe_operands(case_index, tasklet, &a, &b);
                const uint32_t expected[PROBE_FIELDS] = {
                    a, b, (a & 255u) * (b & 255u),
                    (a & 255u) * ((b >> 8) & 255u),
                    ((a >> 8) & 255u) * (b & 255u),
                    ((a >> 8) & 255u) * ((b >> 8) & 255u)
                };
                for (uint32_t mode = 0; mode < PROBE_MODES; ++mode) {
                    const struct probe_result *result = &observations[i].mode[mode];
                    for (uint32_t field = 0; field < PROBE_FIELDS; ++field) {
                        const uint32_t actual = field == 0 ? result->a :
                            field == 1 ? result->b : result->product[field - 2];
                        struct probe_error *error = &expected_summary.field[mode][field];
                        if (actual != expected[field]) {
                            if (!error->count) {
                                error->first_case = case_index;
                                error->expected = expected[field];
                                error->actual = actual;
                                printf("FIRST_ERROR dpu=%u rank=%u slice=%u member=%u "
                                       "tasklet=%u mode=%s opcode=%s case=%u "
                                       "a=0x%08x b=0x%08x expected=0x%08x actual=0x%08x\n",
                                       index, rank, slice, member, tasklet, modes[mode],
                                       fields[field], case_index, a, b, expected[field], actual);
                            }
                            ++error->count;
                            ++total_errors;
                        }
                    }
                }
            }
            for (uint32_t mode = 0; mode < PROBE_MODES; ++mode) {
                printf("RESULT dpu=%u rank=%u slice=%u member=%u tasklet=%u mode=%s cases=%u",
                       index, rank, slice, member, tasklet, modes[mode], config.case_count);
                for (uint32_t field = 0; field < PROBE_FIELDS; ++field)
                    printf(" %s=%u", fields[field], expected_summary.field[mode][field].count);
                putchar('\n');
            }
            if (memcmp(&summaries[tasklet], &expected_summary, sizeof(expected_summary))) {
                ++summary_errors;
                printf("SUMMARY_MISMATCH dpu=%u rank=%u slice=%u member=%u tasklet=%u "
                       "completed=%u expected=%u recorded_tasklet=%u\n",
                       index, rank, slice, member, tasklet, summaries[tasklet].completed_cases,
                       config.case_count, summaries[tasklet].tasklet);
                for (uint32_t mode = 0; mode < PROBE_MODES; ++mode)
                    for (uint32_t field = 0; field < PROBE_FIELDS; ++field) {
                        const struct probe_error *got = &summaries[tasklet].field[mode][field];
                        const struct probe_error *exp = &expected_summary.field[mode][field];
                        if (memcmp(got, exp, sizeof(*got)))
                            printf("SUMMARY_FIELD mode=%s opcode=%s dpu_count=%u host_count=%u "
                                   "dpu_first=%u host_first=%u dpu_expected=0x%08x "
                                   "host_expected=0x%08x dpu_actual=0x%08x host_actual=0x%08x\n",
                                   modes[mode], fields[field], got->count, exp->count,
                                   got->first_case, exp->first_case, got->expected, exp->expected,
                                   got->actual, exp->actual);
                    }
            }
        }
    }
    DPU_ASSERT(dpu_free(set));
    free(observations);
    printf("%s total_field_errors=%" PRIu64 " summary_mismatches=%u\n",
           total_errors || summary_errors ? "FAIL" : "PASS", total_errors, summary_errors);
    return total_errors || summary_errors ? 1 : 0;
}
