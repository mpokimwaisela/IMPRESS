# Single-query Fermat: remaining accumulator register conflicts

The instruction audit found and removed four remaining same-bank accumulator
additions. This isolated refinement lowers kernel time **0.80% on 509 DPUs** and
**0.99% on 128 DPUs** relative to fresh runs of the previous banked variant.
The hot loop still has **79 instructions per eight products**.

Compared with fresh runs of the original working scalar kernel, kernel time
falls **3.15%** and **3.58%**, respectively. All correctness checks pass. Working
kernels and the earlier experiment are unchanged.

## Measurements

Measured on 2026-09-27 with 16,384 rows, 54 blocks, 385 columns per block,
modulus 65537 and seed 1. The 509-DPU allocation has 497 active matrix shards.
All references below are freshly measured in this experiment.

| DPUs | Variant | Kernel ms/query | Total stage ms/query | Total QPS |
| ---: | --- | ---: | ---: | ---: |
| 509 | Working scalar | 22.226 | 26.211 | 38.152 |
| 509 | Previous banked | 21.698 | 25.937 | 38.555 |
| 509 | Refined | 21.525 | 25.248 | 39.607 |
| 128 | Working scalar | 84.434 | 89.387 | 11.187 |
| 128 | Previous banked | 82.229 | 87.182 | 11.470 |
| 128 | Refined | 81.415 | 86.720 | 11.531 |

Relative to the previous banked variant, measured total QPS improves **2.73% on
509 DPUs** and **0.53% on 128 DPUs**. Relative to the working scalar kernel, those
improvements are **3.81%** and **3.08%**. Total QPS also includes transfer time;
its change should not be attributed solely to the instruction refinement.

The individual process means are:

| DPUs | Variant | Kernel means, ms | Total means, ms |
| ---: | --- | --- | --- |
| 509 | Working scalar | 22.209 / 22.242 | 26.255 / 26.167 |
| 509 | Previous banked | 21.738 / 21.657 | 25.996 / 25.878 |
| 509 | Refined | 21.448 / 21.602 | 24.983 / 25.514 |
| 128 | Working scalar | 84.437 / 84.431 | 89.527 / 89.247 |
| 128 | Previous banked | 82.222 / 82.237 | 86.627 / 87.737 |
| 128 | Refined | 81.416 / 81.413 | 86.475 / 86.965 |

Both refined kernel process means are lower than both previous banked means at
each allocation. This is a small observed improvement on this workload, not a
universal speedup claim or a statistical confidence interval.


## Instruction audit and exact change

The previous banked loop has 79 instructions per eight products:
32 byte multiplies, 32 accumulator additions, eight paired loads,
four half swaps, two pointer increments and one decrement/branch.
All multiplies already use opposite register banks, but four additions in the
first pair read distinct registers from the same bank.

The new isolated variant changes seven instructions' register operands. It
uses r14 temporarily for the first pair's high accumulator and exchanges two
product temporaries. The next paired load overwrites that temporary, so all
24 registers agree at every completed loop iteration. No instruction is added,
removed or reordered.

| Old instruction | New instruction |
| --- | --- |
| `mul_uh_uh r17, r7, r10` | `mul_uh_uh r14, r7, r10` |
| `add r9, r17, r13` | `add r14, r14, r13` |
| `mul_ul_ul r13, r6, r11` | `mul_ul_ul r18, r6, r11` |
| `mul_uh_ul r18, r6, r11` | `mul_uh_ul r13, r6, r11` |
| `add r6, r15, r13` | `add r6, r15, r18` |
| `add r0, r0, r18` | `add r0, r0, r13` |
| `add r7, r21, r9` | `add r7, r21, r14` |

| Per eight fast-path products | Previous banked | Refined |
| --- | ---: | ---: |
| Instructions | 79 | 79 |
| Paired WRAM loads | 8 | 8 |
| Half swaps | 4 | 4 |
| Byte multiplies | 32 | 32 |
| Accumulator additions | 32 | 32 |
| Multiplies with same-parity source registers | 0 | 0 |
| Adds with distinct same-parity source registers | 4 | 0 |
| Stack accesses in loop | 0 | 0 |

The build reproduces the previous banked binary as its unedited control.
Exactly seven machine instructions differ in the candidate, with unchanged
6,512-byte text size and identical non-text sections. The main stack remains
152 bytes. Prescans, slow path, tails, modular arithmetic, DMA, memory layout,
tasklets and host code remain unchanged. This is an assembly-derived experiment;
recompiling the unchanged production C source does not select it.

## Validation and timing method

The build checks 5,512 instruction-simulation cases spanning 12,507 loop
iterations, including exact equality of all 24 registers, independent byte
partial sums, and 512 independent full modular dot products.

The hardware suite has 26 processes covering random and edge-heavy values
including canonical 65536, odd shapes, unroll/DMA boundaries, multiple tiles,
zero-work DPUs, widths through 65,536, and the full workload at both allocations.
All **26 validation processes pass**: **224 measured queries**
and **14,440,240 CPU-checked output instances**. The 12 performance
processes verify another **480 queries** and **424,673,280 output instances**
against the working kernel. These counts include repeated observations;
warmup checks are additional.

Each performance allocation runs scalar, banked, refined, refined, banked,
scalar, serially. Each process warms eight deterministic queries, then measures
five repetitions. Each variant therefore has 80 measured queries per allocation.
All input fingerprints match the CPU-validated full workloads.

The unchanged host calls the original `PimContext::AnswerPacked`. `kernel_ms`
times synchronous launch. `total_ms` sums packing, H2D, launch and D2H preparation
and transfer. Matrix setup/preload, warmup, validation and returned vector
copies are excluded. Total QPS is `1000 / mean(total_ms)`; process ranges are
observed means, not confidence intervals.

## Other instruction opportunities

The installed SDK ISA definitions were checked in
`/usr/local/lib/python3.10/dist-packages/dpu/isa.py`. There is no direct fused
multiply-accumulate or native 16-by-16 multiply replacing this byte decomposition.
Four byte products and four accumulator additions per input product remain a
reasonable implementation; this is not a proof of a global instruction minimum.

An endian-selectable paired load cannot directly replace `swapd`: big-endian
loading reverses bytes within each 32-bit operand too, shifting the relevant
16-bit values out of the byte positions used by these multiplies. Restoring the
values would cost more instructions than the current one swap per pair.

Two concrete next candidates are **not hardware-tested here**:

- Regroup the high-bit prescans' OR operations to read opposite register banks.
  The matrix prescan has six same-bank ORs per eight values; direct accumulation
  can remove them without increasing its 14-instruction loop. The B prescan has
  seven same-bank ORs; regrouping can reduce that to one with the same 15
  instructions. Scratch-register liveness must be preserved as well as the OR
  accumulators. Initial instruction simulations passed; a complete liveness
  proof across runtime calls and return paths remains. This retains the scans
  and does not cache their results.
- Unroll more products to amortize loop control. Ideal bodies are 155 instructions
  per 16 products versus 158 today, or 307 per 32 versus 316. That is 1.90% or
  2.85% fewer loop instructions before remainder/setup overhead, not a predicted
  kernel or total-QPS gain. Generic remainder handling and larger code need tests.

## Artifacts and commands

- [Summary JSON](../../../benchmarks/results/diagnostics/pim_single/load64_refined_20260927/summary.json)
  and [summary CSV](../../../benchmarks/results/diagnostics/pim_single/load64_refined_20260927/summary.csv).
- [Build and assembly audit](../../../benchmarks/results/diagnostics/pim_single/load64_refined_20260927/kernel/single_load64_refined_build.json).
- [Validation manifest](../../../benchmarks/results/diagnostics/pim_single/load64_refined_20260927/runs/validation_manifest.json),
  [509-DPU manifest](../../../benchmarks/results/diagnostics/pim_single/load64_refined_20260927/runs/performance_d0_manifest.json),
  [128-DPU manifest](../../../benchmarks/results/diagnostics/pim_single/load64_refined_20260927/runs/performance_d128_manifest.json).

Candidate: `benchmarks/results/diagnostics/pim_single/load64_refined_20260927/kernel/single_load64_refined.bin`.
SHA-256: `6e24f55bc2bf9c5ac64c4e31d30f9a83eedfb17b16f8ed4c7aad9542a50afd33`.

From the repository root, use a new results directory and run serially:

```bash
python3 script/diagnostics/pim/run_single_load64_refined.py \
  --phase validation --output-dir benchmarks/results/diagnostics/pim_single/load64_refined_repeat
python3 script/diagnostics/pim/run_single_load64_refined.py \
  --phase performance --dpus 0 \
  --output-dir benchmarks/results/diagnostics/pim_single/load64_refined_repeat
python3 script/diagnostics/pim/run_single_load64_refined.py \
  --phase performance --dpus 128 \
  --output-dir benchmarks/results/diagnostics/pim_single/load64_refined_repeat
```

The runner selects the saved isolated binaries and refuses to overwrite results.
`build_single_load64_refined.py` rebuilds from the preserved banked assembly and
accepts `--output-dir` for a new build destination. Its default already exists.
`summarize_single_load64_refined.py` verifies and summarizes the recorded default
experiment, including hashes, workload fingerprints and exact edit guards.

Before/after SHA-256 checks cover 312 pre-existing files. Working kernels and
all previous artifacts remain unchanged. No production build or server selects
this new kernel automatically.
