// Shared helpers for profile (perfcounter-instrumented) DPU kernels.
// Each _perf.c kernel declares its own __host counter arrays; this header
// only provides the accumulator macros that operate on those arrays.
//
// Usage inside a _perf kernel:
//   __host uint64_t PROF_cycles[NR_TASKLETS];
//   __host uint64_t PROF_mram_read_bytes[NR_TASKLETS];
//   __host uint64_t PROF_mram_write_bytes[NR_TASKLETS];
//   __host uint64_t PROF_mac_count[NR_TASKLETS];
//
// Tasklet 0 must call perfcounter_config(COUNT_CYCLES, true) once after the
// global barrier; every tasklet records perfcounter_get() into
// PROF_cycles[me()] just before returning.
#ifndef DPU_PERF_COMMON_H
#define DPU_PERF_COMMON_H

#include <perfcounter.h>
#include <mram.h>

#define PROF_READ_MRAM(src, dst, size) do {                 \
    PROF_mram_read_bytes[tasklet_id] += (uint64_t)(size);   \
    mram_read((src), (dst), (size));                        \
  } while (0)

#define PROF_WRITE_MRAM(src, dst, size) do {                \
    PROF_mram_write_bytes[tasklet_id] += (uint64_t)(size);  \
    mram_write((src), (dst), (size));                       \
  } while (0)

#define PROF_ADD_MACS(n) do {                               \
    PROF_mac_count[tasklet_id] += (uint64_t)(n);            \
  } while (0)

#define PROF_RECORD_CYCLES() do {                           \
    PROF_cycles[tasklet_id] = (uint64_t)perfcounter_get();  \
  } while (0)

#endif /* DPU_PERF_COMMON_H */
