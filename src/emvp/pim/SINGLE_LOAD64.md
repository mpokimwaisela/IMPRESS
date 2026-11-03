# Single-query Fermat: paired 64-bit loads

The isolated paired-load kernel passes correctness checks but is slower than
fresh runs of the working single-query kernel. Kernel launch time increases
**5.03% on 509 DPUs** and **5.18% on 128 DPUs**. Keep the current working kernel.

## Measured comparison

Hardware measurements on 2026-09-27 use the same 1 GiB logical workload:
16,384 rows, 54 blocks, 385 columns per block, modulus 65537, matrix seed 1.
The 509-DPU allocation has 497 active matrix shards and 12 idle DPUs.

| DPUs | Control kernel ms/query | Paired-load kernel ms/query | Kernel time change | Control QPS | Paired-load QPS | QPS change |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 509 | 22.233 | 23.351 | +5.03% | 37.530 | 36.154 | -3.66% |
| 128 | 84.429 | 88.801 | +5.18% | 11.214 | 10.690 | -4.67% |

Mean total stage time rises from 26.645 to 27.659 ms/query on 509 DPUs and
89.175 to 93.543 ms/query on 128 DPUs. QPS is `1000 / mean(total_ms)`.

Each allocation runs control, candidate, candidate, control, serially.
Each process measures eight deterministic queries for five repetitions after
warming all eight queries: 80 measured queries per kernel and allocation.
The matrix and query fingerprints match across all comparisons. Speedups use
fresh control runs from this experiment.

The kernel regression repeats across processes. On 509 DPUs, control kernel
means are 22.209/22.256 ms and candidate means are 23.336/23.365 ms. On
128 DPUs they are 84.430/84.429 ms and 88.806/88.796 ms. These are observed
process means, not confidence intervals.

## Exact change

Only the eight-product fast loop's operand loading changes. Four paired-load
macro calls replace eight scalar MAC calls. Each pair loads two adjacent
32-bit A values and two adjacent B values with aligned `uint64_t` WRAM reads,
then passes their low/high halves to the original arithmetic macro. Volatile
reads preserve the requested load width in the generated code.

| Compiled fast loop, per eight products | Control | Paired loads |
| --- | ---: | ---: |
| Instructions | 83 | 75 |
| Scalar WRAM loads (`lw`) | 16 | 0 |
| Paired WRAM loads (`ld`) | 0 | 8 |
| Byte-multiply instructions | 32 | 32 |
| Stack accesses inside loop | 0 | 0 |
| Main stack frame, bytes | 152 | 152 |

The arithmetic macros, guarded slow path, scalar tails, high-bit scans,
modular reduction, DMA sizes, tasklet count and MRAM layout are unchanged.
Both builds use 12 tasklets, 1 KiB chunks and `-O2`. Cache alignment and pair
offsets satisfy the eight-byte load alignment; scalar tails do not perform
paired reads. The exact-source control's loaded ELF sections match the
working binary.

The 9.64% reduction in fast-loop instruction count does not produce a timing
improvement. This experiment establishes the regression, but does not isolate
its cause: changing the load width also changes generated register allocation
and instruction scheduling.

## Validation and timing boundaries

All **26 validation processes** pass, including random and edge-heavy values
with canonical 65536, odd rows/columns, unroll and DMA boundaries, multiple row
tiles, zero-work DPUs, widths through 65,536, and the full workload on both
allocations. The baseline results are checked with independent uint64 CPU
arithmetic; every candidate output is checked against those references.

Validation checks **224 measured queries and 14,440,240 output instances**.
The eight performance processes check another **320 measured queries and
283,115,520 output instances** against the working kernel. Counts include
repeated observations, not distinct input vectors. Warmup checks are additional.

The isolated host links the unchanged `libemvp_core.a` and calls the original
`PimContext::AnswerPacked`. `total_ms` sums query packing, H2D, synchronous
kernel launch, and D2H preparation/transfer. Matrix setup/preload, returned
vector copies and correctness checks are outside these measured stages.
`api_total_ms` records the original API body's internal timer, which also stops
before copying its returned vector. These are resident-matrix throughput
measurements, not full retrieval latency.

## Artifacts and reproduction

- [Summary JSON](../../../benchmarks/results/diagnostics/pim_single/load64_20260927/summary.json)
  and [summary CSV](../../../benchmarks/results/diagnostics/pim_single/load64_20260927/summary.csv).
- [Build and assembly audit](../../../benchmarks/results/diagnostics/pim_single/load64_20260927/kernel/single_load64_build.json).
- [Validation manifest](../../../benchmarks/results/diagnostics/pim_single/load64_20260927/runs/validation_manifest.json),
  [509-DPU manifest](../../../benchmarks/results/diagnostics/pim_single/load64_20260927/runs/performance_d0_manifest.json),
  [128-DPU manifest](../../../benchmarks/results/diagnostics/pim_single/load64_20260927/runs/performance_d128_manifest.json).

Candidate: `benchmarks/results/diagnostics/pim_single/load64_20260927/kernel/single_load64.bin`.
Its SHA-256 is
`bd48bf7ead1c7672e7860520f03eeae747f10f249ad5a2b9ee04d4a282206a8f`.

From the repository root, repeat the comparison using the existing isolated
builds and a new output directory:

```bash
python3 script/diagnostics/pim/run_single_load64.py \
  --phase performance --dpus 0 \
  --output-dir benchmarks/results/diagnostics/pim_single/load64_repeat
python3 script/diagnostics/pim/run_single_load64.py \
  --phase performance --dpus 128 \
  --output-dir benchmarks/results/diagnostics/pim_single/load64_repeat
```

Use `--phase validation` for the CPU-checked suite. Runners refuse to overwrite
existing results. `build_single_load64.py` and `build_single_load64_host.py`
create the isolated kernel and host artifacts; their default destinations
already exist after this experiment. `summarize_single_load64.py` verifies and
summarizes the recorded experiment.

No working source, kernel binary, host library or earlier measurement was
changed. Before/after SHA-256 checks cover 123 pre-existing files. The paired
load variant remains an experimental artifact and is not selected by the
production build or search server.
