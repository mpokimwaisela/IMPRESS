# Logical batches 1–128 versus single-query execution

**Completed all sizes 1–128 for the three validated main kernels, with two
sweeps per kernel.** At batch 128, fused-eight/capacity-64 leads with
51.08 QPS and 1.317× sequential single-query throughput.
All validation passes; working kernels remain unchanged.

This experiment compares the three validated main batch versions at every
logical batch size from 1 through 128:

| Label | Arithmetic tile | Queries per launch | Existing binary |
| --- | ---: | ---: | --- |
| `qps4` | 4 | 16 | `build/dpu_gemv_fermat_batch_qps.bin` |
| `fused8_cap16` | 8 | 16 | `benchmarks/results/diagnostics/pim_batch/qps_eight_20260927/batch_eight_fused.bin` |
| `fused8_cap64` | 8 | 64 | `benchmarks/results/diagnostics/pim_batch/qps_batch64_20260927/batch_eight_cap64.bin` |

The original batch kernel and grouped-eight variant have known correctness
failures. The two older, correct but slower two-row experiments remain
available through the runner's `--include-diagnostics` option; they are outside
the default three-version comparison.

## Logical batches and timing

No kernel is rebuilt or modified. A separate generated host splits a logical
batch into consecutive launches within the selected kernel's existing limit.
For 128 queries, the capacity-16 versions launch eight times; the capacity-64
version launches twice. The matrix stays resident between these launches.
Every chunk is checked against its corresponding global query indices before
the shared output buffer is reused.

The reference is the optimized **single-query Fermat kernel**,
`build/dpu_gemv_fermat.bin`, called sequentially for the same queries. For each
process/repetition, the host measures queries 0–127 once and stores cumulative
stage timings. Reference timing for logical batch B is the measured prefix
of B single-query calls. Prefix samples across batch sizes share observations.

`batch_total_ms` sums packing, H2D, synchronous launches and D2H across all
chunks, plus `config_ms` for required physical-batch-size reconfiguration.
Configuration is cached across calls; it is sent again when the chunk size
changes. One maximum-sized physical launch warms up each kernel, then the
configuration cache is invalidated before the first measured logical batch.

Timing excludes matrix preload, validation between chunks, outer host output
copies, queueing, encryption, networking and ranking. The reported logical
completion time is the sum of these timed operations, not wall time including
the intervening validation. Dividing it by B gives amortized cost per query,
not individual request latency.

- QPS: `1000 * B / mean(batch_total_ms)`.
- Total speedup: `mean(seq_total_ms) / mean(batch_total_ms)`.
- Kernel-only speedup: `mean(seq_kernel_ms) / mean(batch_kernel_ms)`.
- Launch count: `ceil(B / launch_capacity)`.

Hardware performance uses all 509 DPUs and the same resident matrix as the
preceding experiments: 16,384 rows, 54 blocks, 385 columns per block
(20,790 total columns), seed 1. At this shape 497 DPUs have matrix rows and
12 are idle. Each kernel has two full measured sweeps: ascending and descending
batch size. Kernel order is reversed in the second sweep. Each plotted mean
therefore uses two samples; ranges show those samples, not confidence bounds.

## Correctness

All 12 CPU-reference validation processes pass: **900 measured logical batches
and 363,682,764 output instances**. Counts include repeated outputs. Each of the
three versions covers all logical sizes 1–128 on rank2 with random values in
ascending order and canonical edge values in descending order. Additional
checks cover split boundaries on all 509 DPUs, odd rows and columns, multiple
blocks, idle DPUs, and scratch memory. The kernels themselves are unchanged.

## Results

All six full-size sweeps pass: **768 measured logical batches and
43,826,282,496 output instances** checked against the optimized single-query
baseline. Counts include repeated outputs and exclude warmups/reference setup.
The pooled single-query throughput across the six 128-query reference prefixes
is **38.77 QPS**. Each speedup below uses the corresponding kernel's
measured baseline prefix for that batch size.

Each cell is **QPS (total speedup over B sequential single queries)**:

| Logical batch | Four-query / cap 16 | Fused-eight / cap 16 | Fused-eight / cap 64 |
| ---: | ---: | ---: | ---: |
| 1† | 35.89 (1.091×) | 34.34 (1.034×) | 34.27 (0.873×) |
| 2 | 41.81 (1.183×) | 40.61 (1.144×) | 40.53 (1.047×) |
| 4 | 45.75 (1.237×) | 44.50 (1.202×) | 44.48 (1.149×) |
| 8 | 47.67 (1.260×) | 46.64 (1.233×) | 47.34 (1.223×) |
| 16 | 48.75 (1.267×) | 49.88 (1.297×) | 49.71 (1.285×) |
| 32 | 49.19 (1.271×) | 49.75 (1.289×) | 50.65 (1.310×) |
| 64 | 48.89 (1.261×) | 49.81 (1.290×) | 51.64 (1.336×) |
| 128 | 48.61 (1.254×) | 48.64 (1.255×) | 51.08 (1.317×) |

† The primary batch-1 speedups for `qps4` and `fused8_cap16` are distorted by
slow first calls in their descending-run sequential baselines: 35.326 and
34.754 ms, versus about 25.48 ms in the other processes. Because reference
timings are cumulative prefixes, these calls also influence later small-batch
speedups, with decreasing relative impact as B grows. Raw primary measurements
are retained. These averages do not establish a batching advantage for one query.

![Throughput, speedup and timed completion across all 128 sizes](../../../benchmarks/results/diagnostics/pim_batch/qps_sweep128_20260927/batch_sweep_509.png)

The full numeric table is in
[summary.csv](../../../benchmarks/results/diagnostics/pim_batch/qps_sweep128_20260927/summary.csv).
The plot is also available as a
[PDF](../../../benchmarks/results/diagnostics/pim_batch/qps_sweep128_20260927/batch_sweep_509.pdf).
The gray QPS reference is pooled full-prefix throughput; per-size speedups
use their actual per-process sequential prefix timings.

**All three versions beat sequential execution at every size 2–128 in both sweeps.**

A targeted follow-up repeats batches 1, 2, 4 and 8 ten times per kernel, using
the same shape, binaries and host. Configuration remains cached across repeats
of a fixed size, so configuration is charged only when needed. These results
are **separate from the two-sweep table and plots** above. All 120 follow-up
cases pass, checking another 398,131,200 output instances.

| Follow-up batch | Four-query / cap 16 | Fused-eight / cap 16 | Fused-eight / cap 64 |
| ---: | ---: | ---: | ---: |
| 1 | 36.99 (0.945×) | 34.90 (0.895×) | 34.15 (0.871×) |
| 2 | 42.98 (1.115×) | 40.06 (1.041×) | 39.94 (1.036×) |
| 4 | 46.12 (1.202×) | 44.67 (1.161×) | 44.17 (1.146×) |
| 8 | 47.49 (1.234×) | 48.53 (1.259×) | 46.90 (1.213×) |

The follow-up supports using the single-query kernel for **batch 1**: all
three batch versions are slower on average. At batches 2, 4 and 8 their mean
throughput exceeds sequential execution. The numeric follow-up table is
[followup_summary.csv](../../../benchmarks/results/diagnostics/pim_batch/qps_sweep128_20260927/followup_summary.csv).

At logical batch 128, the capacity-64 version has the highest measured QPS:
**51.08**, **1.317× sequential**,
5.07% above the four-query kernel and
5.02% above fused-eight/capacity-16.
It uses two launches; the capacity-16 versions use eight.

The capacity-16 curves largely flatten once launches are full. Capacity 64
amortizes setup/transfers over larger launches, with smaller dips for partial
last tiles and extra launches. Going from logical batch 64 to 128 does not
double throughput: it repeats the capacity-64 work twice. Query tiles remain
four or eight throughout; this experiment does not fuse 128 queries at once.

For the capacity-64 version, the timed work for 128 queries averages
**2506.1 ms**, versus
**3300.2 ms** sequentially. Its two observed QPS
samples range from 50.51 to
51.65. Transfer variation affects total QPS.
These are two-sweep observations on one matrix shape, not a confidence interval
or proof of a universally optimal batch size.

All **104 protected files** match their pre-experiment hashes. The
normal kernels, host benchmark, CMake files and prior reports were preserved.
The artifact directory contains the copied host source/executable, build
manifest and patch, exact commands and binary hashes, raw CSVs/logs,
`summary.json`, plots, and before/after hashes.

## Reproduce

The current isolated host is
`benchmarks/results/diagnostics/pim_batch/qps_sweep128_20260927/pim_batch_sweep_bench`.
From the repository root, a single sweep of the capacity-64 version is:

```bash
env -u UPMEM_PROFILE \
  benchmarks/results/diagnostics/pim_batch/qps_sweep128_20260927/pim_batch_sweep_bench \
  --batch-binary benchmarks/results/diagnostics/pim_batch/qps_batch64_20260927/batch_eight_cap64.bin \
  --launch-capacity 64 --batch-sizes all --order ascending \
  --dpus 0 --repetitions 1 \
  --out benchmarks/results/diagnostics/pim_batch/qps_sweep128_20260927/manual_cap64.csv
```

For the other two versions, use their table paths and `--launch-capacity 16`.
`--batch-sizes 1,2,4,8,16,32,64,128` selects only those eight sizes; `all`
selects every integer from 1 through 128. Use separate output paths and run
device jobs serially.

To repeat validation, both performance sweeps, and the small-batch follow-up in a fresh folder:

```bash
python3 script/diagnostics/pim/build_batch_sweep_host.py \
  --output-dir benchmarks/results/diagnostics/pim_batch/qps_sweep128_manual
python3 script/diagnostics/pim/run_batch_sweep.py validation \
  --output-dir benchmarks/results/diagnostics/pim_batch/qps_sweep128_manual
python3 script/diagnostics/pim/run_batch_sweep.py performance \
  --output-dir benchmarks/results/diagnostics/pim_batch/qps_sweep128_manual
python3 script/diagnostics/pim/run_batch_sweep.py followup \
  --output-dir benchmarks/results/diagnostics/pim_batch/qps_sweep128_manual
python3 script/diagnostics/pim/summarize_batch_sweep.py \
  --artifact-dir benchmarks/results/diagnostics/pim_batch/qps_sweep128_manual
```

The builder copies the existing benchmark into the fresh artifact folder and
compiles only that host, using the existing build's flags and library. It
creates the protected-file snapshot, preserves the source and working build,
and refuses existing generated targets. Add `--include-diagnostics` to the
runner commands to include the two correct two-row variants.

The runner `script/diagnostics/pim/run_batch_sweep.py` runs `validation`,
`performance`, or `followup`; it requires a protected-file snapshot in the artifact folder.
It refuses existing run files unless `--resume` can skip a recorded successful
run. The summarizer `script/diagnostics/pim/summarize_batch_sweep.py` produces
validated tables and standalone plots from the completed records.
