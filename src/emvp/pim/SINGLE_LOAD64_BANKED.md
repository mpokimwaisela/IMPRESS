# Single-query Fermat: 64-bit loads with register-bank placement

The new isolated kernel fixes the paired-load kernel regression on the measured
workload. Relative to fresh runs of the working scalar kernel, kernel launch
time falls **2.34% on 509 DPUs** and **2.59% on 128 DPUs**. Relative to the previous
64-bit variant, it falls **7.66%** and **7.40%**, respectively.

Total QPS improves **2.98% on 128 DPUs**, but decreases **0.94% on 509 DPUs** in this
comparison. The 509-DPU transfer timings vary enough to obscure the kernel gain;
these results establish a kernel improvement, not a consistent total-QPS gain
at both allocations. Working kernels and all earlier measurements are preserved.

## Measurements

Measured on 2026-09-27 using 16,384 rows, 54 blocks and 385 columns per block,
modulus 65537, seed 1. The 509-DPU allocation has 497 active matrix shards.
Each allocation runs scalar, previous 64-bit, new variant, new variant,
previous 64-bit, scalar, serially. Each process warms eight deterministic
queries and measures five repetitions: 80 queries per kernel and allocation.
All matrix/query fingerprints match, including the CPU-checked full workloads.

| DPUs | Variant | Kernel ms/query | Total stage ms/query | Total QPS |
| ---: | --- | ---: | ---: | ---: |
| 509 | Working scalar | 22.215 | 25.579 | 39.094 |
| 509 | Previous 64-bit | 23.495 | 27.335 | 36.584 |
| 509 | 64-bit with bank placement | 21.696 | 25.823 | 38.725 |
| 128 | Working scalar | 84.426 | 89.301 | 11.198 |
| 128 | Previous 64-bit | 88.812 | 93.459 | 10.700 |
| 128 | 64-bit with bank placement | 82.243 | 86.714 | 11.532 |

Total QPS is `1000 / mean(total_ms)`. Relative to the previous 64-bit variant,
total QPS improves 5.85% on 509 DPUs and 7.78% on 128 DPUs. All comparisons above
use fresh runs in this experiment, not timings from the earlier report.

The two process means show a consistent kernel improvement:

| DPUs | Variant | Kernel means, ms | Total means, ms |
| ---: | --- | --- | --- |
| 509 | Working scalar | 22.214 / 22.216 | 25.740 / 25.418 |
| 509 | Previous 64-bit | 23.541 / 23.449 | 27.452 / 27.217 |
| 509 | 64-bit with bank placement | 21.651 / 21.740 | 24.839 / 26.808 |
| 128 | Working scalar | 84.419 / 84.433 | 89.720 / 88.882 |
| 128 | Previous 64-bit | 88.820 / 88.804 | 93.623 / 93.295 |
| 128 | 64-bit with bank placement | 82.231 / 82.255 | 86.730 / 86.699 |

These are observed process means, not confidence intervals. On 509 DPUs, the
new variant's H2D means are 2.401 and 4.011 ms; scalar H2D means are 2.740 and
2.371 ms. Averaged across both processes, the new variant saves 0.520 ms in the
kernel but adds 0.650 ms H2D and 0.122 ms D2H. The total-QPS result should be
read with this transfer variation in mind; no outliers were removed.

## What changed

The earlier paired-load loop places both multiply operands in registers of the
same parity. The DPU register file has separate even and odd banks, with
structural hazards when a thread accesses multiple registers in one bank in the
same cycle. See [Hyun et al., section II-A](https://arxiv.org/html/2308.00846v3#S2.SS1).

The new variant inserts one native `swapd` after each of four paired B loads,
then exchanges the B source register names in the corresponding multiplies.
`swapd` exchanges complete 32-bit halves of a 64-bit register pair; values and
product pairing remain the same. Every multiply now reads opposite register
banks. For example:

```asm
ld d6, r20, 0
ld d10, r19, 0
swapd d10, d10
mul_ul_ul r18, r7, r10  // was r7, r11 before the swap
```

| Per eight fast-path products | Working scalar | Previous 64-bit | New variant |
| --- | ---: | ---: | ---: |
| Instructions | 83 | 75 | 79 |
| Scalar WRAM loads (`lw`) | 16 | 0 | 0 |
| Paired WRAM loads (`ld`) | 0 | 8 | 8 |
| Native half swaps (`swapd`) | 0 | 0 | 4 |
| Byte multiplies | 32 | 32 | 32 |
| Multiplies with same-parity sources | 0 | 32 | 0 |
| Adds with distinct same-parity sources | 16 | 4 | 4 |
| Stack accesses inside loop | 0 | 0 | 0 |

Four swaps add instructions relative to the previous 64-bit loop, yet improve
its hardware timing. This supports the register-placement explanation of the
regression. We did not measure hardware conflict counters, and this comparison
does not assign an exact cycle cost to each conflict.

The candidate derives from the preserved load64 assembly. Its only assembly
edits are four swaps and 32 multiply B-source substitutions. The unedited
assembly control reproduces the previous 64-bit binary's loaded ELF sections.
Candidate non-text sections are identical, and text grows by exactly 32 bytes.
The main stack remains 152 bytes; scratch, tasklets, DMA, scans, slow path,
scalar tails and arithmetic are unchanged. Only the dead temporary r14 can
differ at fast-loop exit; register liveness is checked through successor paths.

This is an assembly experiment, not a new production C implementation. The
copied `single_load64_input.c` records the common input and does not contain the
bank-placement edits. Use the generator to reproduce the candidate.

## Correctness and timing boundaries

All 26 validation processes pass: 224 measured queries and 14,440,240
CPU-checked output instances. Cases cover random and edge values including
canonical 65536, odd shapes, unroll and DMA boundaries, multiple row tiles,
zero-work DPUs, widths through 65,536, and the full workload on 509 and 128 DPUs.
The 12 performance processes check another 480 queries and 424,673,280 output
instances against the working kernel. Counts include repeated observations;
warmup checks are additional.

The build also checks 5,512 instruction-simulation cases spanning 12,409
eight-product iterations, including 512 independent modular dot products.
An independent review checked the actual assembly transformation and liveness.

The unchanged host calls the original `PimContext::AnswerPacked` and links the
unchanged host library. `kernel_ms` times synchronous launch; `total_ms` sums
packing, H2D, launch and D2H preparation/transfer. Setup/preload, warmup,
correctness checks and returned vector copies are excluded. These are timings
with the matrix already resident, not full retrieval latency.

## Artifacts and reproduction

- [Summary JSON](../../../benchmarks/results/diagnostics/pim_single/load64_banked_20260927/summary.json)
  and [summary CSV](../../../benchmarks/results/diagnostics/pim_single/load64_banked_20260927/summary.csv).
- [Build and assembly audit](../../../benchmarks/results/diagnostics/pim_single/load64_banked_20260927/kernel/single_load64_banked_build.json).
- [Validation manifest](../../../benchmarks/results/diagnostics/pim_single/load64_banked_20260927/runs/validation_manifest.json),
  [509-DPU manifest](../../../benchmarks/results/diagnostics/pim_single/load64_banked_20260927/runs/performance_d0_manifest.json),
  [128-DPU manifest](../../../benchmarks/results/diagnostics/pim_single/load64_banked_20260927/runs/performance_d128_manifest.json).

Candidate: `benchmarks/results/diagnostics/pim_single/load64_banked_20260927/kernel/single_load64_banked.bin`.
SHA-256: `31f4f8c275e70ca36559570bd44286a42f3912d104915958a28934e89a1b424f`.

From the repository root, repeat with the existing isolated binaries and a new
output directory. Hardware commands must run serially:

```bash
python3 script/diagnostics/pim/run_single_load64_banked.py \
  --phase validation --output-dir benchmarks/results/diagnostics/pim_single/load64_banked_repeat
python3 script/diagnostics/pim/run_single_load64_banked.py \
  --phase performance --dpus 0 \
  --output-dir benchmarks/results/diagnostics/pim_single/load64_banked_repeat
python3 script/diagnostics/pim/run_single_load64_banked.py \
  --phase performance --dpus 128 \
  --output-dir benchmarks/results/diagnostics/pim_single/load64_banked_repeat
```

The runner refuses to overwrite results. `build_single_load64_banked.py`
rebuilds from the preserved load64 assembly and accepts `--output-dir` for a
new build destination. Its default already exists. The runner intentionally
selects the recorded binaries in the original experiment directories.
`summarize_single_load64_banked.py` verifies and summarizes the recorded
experiment's default location, including hashes and CPU workload fingerprints.

Before/after SHA-256 checks cover 217 pre-existing files, including working
kernels, host library, earlier experiments, scripts and reports. The new kernel
is isolated and is not selected by the production build or server.
