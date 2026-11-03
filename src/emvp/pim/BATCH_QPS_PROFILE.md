# Batch Fermat QPS profile — 2026-09-27

The current four-query kernel spends about 90% of sampled tasklet elapsed time
in dot-product helpers, 6% scanning for the exceptional value 65536, and less
than 1% inside MRAM DMA calls. Static instruction counts support arithmetic
instruction throughput as the principal constraint. Reusing the matrix scan
results is the most direct next experiment, with roughly 3–4% additional
resident-matrix QPS headroom at batch 16 before cache lookup costs.
**That improvement is an estimate; no optimized candidate was implemented here.**

## Isolation and controls

All builds and measurements used generated diagnostic copies under
`benchmarks/results/diagnostics/pim_batch/qps_profile_20260927/`. The working kernels, CMake rules,
normal host benchmark and normal `build/` binaries were neither edited nor
rebuilt. SHA-256 comparisons before and after the experiment confirm all 31
protected source, build-configuration, script and binary files are unchanged.
The pre-existing working-tree changes were retained.

`script/diagnostics/pim/build_batch_profile.py` generates two copies:

- **NONE:** exact working QPS source and compiler flags. All allocated ELF
  sections match the working binary, including their addresses and contents.
  The complete ELF hash differs because debug/source paths differ.
- **COARSE:** elapsed-cycle probes around DMA, high-bit scans, dot helpers and
  the query-tile loop for one selected tasklet. Normalized assembly for
  `dot_four_fast`, `dot_pair_fast` and `dot_single` is identical to NONE.
  All 288 byte-multiply instructions still exclude `r4`.

The coarse probe adds an 88-byte host-visible statistics record and increases
`main`'s stack frame from 272 to 280 bytes; the reserved stack pool is unchanged.
The profiling host is also generated from a copy. It reads statistics only
after strict output validation, outside the benchmark's timed region.

Working QPS binary SHA-256:
`c28bca5bc8ee142dee6989f6c7c9554fb1d112f21b2230ff1092ee20c5b9a50f`.

## Measurement scope

UPMEM SDK 2025.1, hardware backend, 400 MHz, 12 tasklets, 512-byte DMA chunks.
The representative matrix has 16,384 rows and 54 blocks of 385 columns
(20,790 columns total). Batches 4 and 16 use three measured repetitions on
128 DPUs and on all 509 available DPUs. Separate all-device batch-16 runs
sample tasklets 5 and 11 for two repetitions each. DPU jobs run serially.

The global cycle counter is initialized once before the existing tasklet
barrier. The native `time` instruction exposes 16-cycle ticks; differences
are converted to cycles, matching the local SDK's conversion. Accumulated
32-bit cycle counts must remain below 2^32 cycles (about 10.74 seconds at
400 MHz). The diagnostic host rejects launches at or above that duration.

These are **elapsed spans seen by one tasklet per DPU**, including scheduling
alongside other tasklets, rather than exclusive execution-cycle attribution.
Percentages are the sum of each stage's cycles divided by the sum of active
sampled tasklets' whole-work cycles. Do not sum profiles across tasklets as
wall-clock stages. The whole-work span covers the query-tile loop, excluding
initial setup. Dot helpers include WRAM loads, arithmetic, reduction and
function overhead. DMA spans include call setup and observed waiting; other
tasklets can hide memory latency. Small DMA spans alone do not establish
unused MRAM bandwidth.

## Results

Batch 16, weighted shares of sampled elapsed time:

| Allocated DPUs | Sampled tasklet | Dot helpers | High-bit scans | MRAM DMA calls | Other |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 128 | 0 | 90.89% | 5.95% | 0.79% | 2.37% |
| 509 | 0 | 90.35% | 6.32% | 0.85% | 2.48% |
| 509 | 5 | 90.13% | 6.45% | 0.87% | 2.55% |
| 509 | 11 | 90.24% | 6.38% | 0.85% | 2.53% |

For 509 DPUs/tasklet 0, matrix scans account for 5.56% and query scans for
0.76%. Matrix reads account for 0.74%, query reads for 0.10%, and output writes
for 0.01%. Four-query helpers account for 90.14% and guarded single-query
helpers for 0.21%. The residual includes caller work and probe bookkeeping.

At this shape the host assigns 33 rows per DPU: 497 devices receive rows and
12 are idle. Inactive records are retained in the raw CSV and excluded from
stage percentages. The last active device has a partial shard. Tasklet 11
finishes earlier because it receives fewer output packets. The previously
affected rank 12290 (rank2), slice 4, member 2 is present and passes validation;
its three tasklet-0 batch-16 records show approximately 90.09% in the
four-query helper and 289.2 ms of work.

Observed change in mean synchronous kernel-launch time versus the NONE control:

| DPUs | Batch | Tasklet | Control (ms) | Profile (ms) | Change |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 128 | 4 | 0 | 281.707 | 281.280 | -0.15% |
| 128 | 16 | 0 | 1111.911 | 1113.518 | +0.14% |
| 509 | 4 | 0 | 73.464 | 74.898 | +1.95% |
| 509 | 16 | 0 | 289.683 | 289.959 | +0.10% |
| 509 | 16 | 5 | 289.683 | 289.030 | -0.23% |
| 509 | 16 | 11 | 289.683 | 289.224 | -0.16% |

The batch-16 perturbation is small and stage shares agree across tasklets.
The batch-4 all-device run has a larger difference. These short runs do not
separate probe overhead, code-layout effects and timing noise, and negative
changes are not evidence of a speedup. They are sufficient to identify the
large cost categories, not to certify a sub-percent optimization.

The all-device batch-16 NONE control took 326.264 ms total: 289.683 ms in
kernel launch, 27.154 ms H2D, 8.798 ms D2H and 0.628 ms packing. This is about
49.04 resident-matrix GEMV queries/s. Total time excludes matrix preload,
configuration, validation, caller copies/unpacking, encryption, networking
and ranking. DPU-side DMA spans above are distinct from these host transfers.

## Static instruction cross-check

The compiled four-query loop issues 299 instructions per eight columns,
producing 32 scalar products:

| Work | Instructions |
| --- | ---: |
| Byte-select multiplies | 128 |
| Accumulator additions/subtractions | 128 |
| WRAM loads | 40 |
| Pointer updates and loop control | 3 |

Arithmetic accounts for 85.6% of the main loop's issued instructions. There
are no MAC-loop stack spills. Extra unrolling can remove little loop-control
work. A three-multiply identity is not automatically cheaper: a direct
Karatsuba-style rewrite needs extra additions, operand preparation and sign
handling, which can consume the saved multiply instructions.

For a full 33-row shard at batch 16, the main loop plus one-column tails
accounts for approximately 102.6 million instructions. At one instruction
per cycle and 400 MHz that corresponds to 256.5 ms, about 88.5% of measured
kernel time. This estimate excludes helper/caller overhead, scans, reduction
and guarded-path differences; it is a consistency check, not a measured
exclusive compute time or a rigorous lower bound for every input.

## Next isolated experiment

Cache each matrix chunk's high-bit flag during the first four-query tile and
reuse it for subsequent query tiles in the same launch. The matrix does not
change during a launch, so batch 16 could avoid three of four matrix scans
while preserving the normal host interface. Recompute on every launch to
avoid stale flags when a matrix is replaced.

At the all-device shape, each block-row has four chunks. Packing those flags
into one byte per block-row uses about 1.8 KiB per full DPU shard. Other shapes
need a capacity check and a fallback. Measure the added lookup/store cost and
retain correct handling of 65536, padded tails, partial query tiles and idle
DPUs in any candidate.

As an optimistic estimate, removing 75% of the observed matrix-scan span
removes 4.17% of kernel time. Using the control's 289.683 ms kernel and
326.264 ms total gives approximately **3.84% additional total QPS** with zero
cache overhead. Eliminating all scans would give about 5.94%; eliminating all
observed DPU DMA spans would give about 0.76%. These estimates assume elapsed
stage shares translate proportionally into kernel-time savings, which must
be tested. Larger gains require a cheaper exact dot-product instruction
sequence, or improvements outside the kernel such as host-transfer overlap.

## Validation and reproduction

Random and edge-heavy CPU-reference checks on rank2 cover batches 1, 2, 4, 7
and 16, two repetitions, 2,112 rows, one 385-column block and replicated row
zero. All 253,440 measured output instances pass, including scratch checks.
The full-size profiled runs validate 162,791,424 measured output instances
against the optimized sequential baseline; NONE controls validate another
106,168,320. Counts include repeated outputs. The full-size checks are
baseline comparisons, not independent CPU calculations.

Reproduce from the repository root after the normal SDK-enabled build exists:

```bash
PIM_PROFILE_OUTPUT="$PWD/benchmarks/results/diagnostics/pim_batch/qps_profile_reproduce" \
PIM_PROFILE_DPUS=0 PIM_PROFILE_TASKLET=0 \
  ./script/diagnostics/pim/run_batch_profile.sh
```

The runner builds only diagnostic copies, then validates and times NONE and
COARSE serially. It does not invoke CMake or rebuild the normal benchmark.
Use tasklet 5 or 11 in a separate output directory for independent samples.
`PIM_PROFILE_BATCHES`, `PIM_PROFILE_REPETITIONS`, `PIM_PROFILE_BUILD_DIR` and
`PIM_PROFILE_TIMEOUT` override defaults; trailing arguments set benchmark
shape or validation options. `UPMEM_PROFILE` is inherited; leave it unset
for the default hardware allocation. The DPU builder requires an output
subdirectory of `benchmarks/results/diagnostics/pim_batch` and rejects a mismatching NONE control.
Builders and the runner reject linked output destinations. The summarizer
checks matching allocation, matrix shape and data flags before comparing
timings, and checks that each profiled launch contains every allocated DPU.

The ignored artifact directory `benchmarks/results/diagnostics/pim_batch/qps_profile_20260927/`
contains exact commands (`commands.json`), generated sources, assembly,
binaries and build manifests; `control_128`/`control_all` timing CSVs and
logs; `profile_128_t0`/`profile_all_t0`/`profile_all_t5`/`profile_all_t11` raw
CSV records, timing CSVs and JSON summaries; CPU smoke-test results;
`static_instruction_mix.json`; and `protected_before.json` /
`protected_after.json`. `summarize_batch_profile.py` regenerates stage
percentages and timing comparisons from those CSVs.
