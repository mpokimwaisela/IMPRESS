# Throughput batch Fermat kernel

`dpu/dpu_gemv_fermat_batch_qps.c` is a separate resident-matrix batch kernel.
It avoids the known failing register sequence and passes validation on all
509 available DPUs, including rank2/slice4/member2. It is selected explicitly
with `pim_batch_bench --kernel qps`; the existing kernel remains the default.
The production `PimContext` and search server are unchanged.

## Implementation

The kernel reuses each matrix DMA chunk across four queries and each matrix
WRAM load across four fast dot products. Larger batches repeat the four-query
tile; two-query and single-query helpers handle remainders and guarded inputs.
Two accumulators per query hold the low-byte product minus high-byte product,
and the two cross-byte products. Reduction uses 2^16 = -1 modulo 65537.
This reduces register pressure enough for the fused four-query loop.

Every byte-select MAC explicitly excludes `r4` through an inline-assembly
clobber, including scalar remainders. The prescan zero-pads WRAM to eight
entries for aligned packed loads; arithmetic uses the actual column count,
avoiding extra multiplies for short tails. MRAM reads retain the existing
8-byte padding contract. Canonical values 0 through 65536 are supported,
including products involving 65536 and zero.

Defaults: 12 tasklets, 512-byte DMA chunks, 32 output packets per tile
(64 rows), and batch sizes 1 through 16. Scratch occupies 43,008 bytes (42 KiB).
The linker checks WRAM capacity. The built binary's 288 byte-multiply
instructions all exclude `r4`; fused MAC loops have no stack spills.
The four-query helper saves 16 bytes at function entry.

This avoids the observed trigger in software. It does not repair the physical
DPU; deeper device diagnosis remains separate from this kernel.

## Run

From the repository root with an SDK-enabled build:

```bash
# CPU-reference suite on the rank containing the affected device.
UPMEM_PROFILE=rankPath=/dev/dpu_rank2 ./script/test_pim_batch_qps.sh

# Five measured repetitions on every available DPU; CSV includes QPS.
./script/run_pim_batch_qps_bench.sh

# Limit the allocation or select batch sizes.
PIM_BATCH_DPUS=128 PIM_BATCH_SIZES=4,8,16 \
  PIM_BATCH_OUTPUT=benchmarks/pim_batch/qps/custom_128.csv \
  ./script/run_pim_batch_qps_bench.sh

# Direct selection, including the original failing shape.
build/emvp/pim_batch_bench --kernel qps \
  --dpus 64 --rows 2112 --blocks 1 --block-cols 385 \
  --replicate-row 0 --cpu-check --batch-sizes 1,2,3,4,8,16 --repetitions 2
```

For the direct reproduction, set `UPMEM_PROFILE=rankPath=/dev/dpu_rank2`
to target that rank. Run DPU jobs serially. The benchmark runner also accepts
`PIM_BATCH_REPETITIONS`, `PIM_BATCH_DB_GIB`, `PIM_BATCH_L_COLS`, and
`PIM_BATCH_BUILD_DIR`; trailing arguments go to the benchmark.
The correctness runner accepts a positive `PIM_BATCH_DPUS` (default 64),
`PIM_BATCH_TEST_OUTPUT`, and `PIM_BATCH_TEST_TIMEOUT` (default 120s per case).
Explicit `--batch-binary PATH` overrides `--kernel` in either argument order.

## Measured throughput: 2026-09-27

UPMEM SDK 2025.1, hardware backend. Same seeded representative matrix as the
original experiment: 16,384 rows, 54 blocks, 385 columns per block (20,790 total).
Each table uses five repetitions per batch size. QPS is
`1000 * batch_size / mean(batch_total_ms)`, rather than the mean of per-run QPS.
Total time includes query packing, H2D, synchronous launch and D2H. It excludes
matrix preload, batch configuration, validation, caller copies/unpacking,
encryption, networking and ranking. These are resident-matrix GEMV throughput
measurements, not full retrieval QPS or per-request search latency.

Same 128-DPU allocation, old versus new kernel:

| Batch | Original QPS | New QPS | Change |
| ---: | ---: | ---: | ---: |
| 1 | 10.75 | 10.47 | -2.6% |
| 2 | 12.42 | 12.25 | -1.4% |
| 4 | 12.44 | 13.37 | +7.5% |
| 8 | 12.55 | 13.54 | +7.9% |
| 16 | 12.72 | 13.72 | +7.9% |

All 509 DPUs, new kernel versus sequential execution:

| Batch | Sequential QPS | New QPS | Batch total (ms) | QPS gain |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 39.38 | 36.90 | 27.10 | -6.3% |
| 2 | 38.83 | 42.21 | 47.38 | +8.7% |
| 4 | 38.72 | 47.01 | 85.09 | +21.4% |
| 8 | 38.75 | 47.94 | 166.87 | +23.7% |
| 16 | 38.98 | 48.99 | 326.59 | +25.7% |

Use batches of at least four for the throughput gain over the old batch kernel.
Batch 16 produced the highest QPS in this sweep. Batch 1 still has overhead,
and batch 2 was slightly slower than the old batch kernel on 128 DPUs.
The old batch kernel has no valid 509-DPU timing for comparison because it
fails validation. The 509-DPU speedup above is against the optimized
single-query baseline. Five repetitions are preliminary measurements,
not confidence intervals.

## Validation and artifacts

- Rank2 correctness suite: 34 scenarios, 608 measured cases, and 31,851,678
  output-instance comparisons against CPU-validated references. Covers random
  and edge-heavy values, scalar/unroll/DMA boundaries, all batch sizes, multiple
  row tiles, odd dimensions, idle DPUs and the original replicated-row failure.
- All-device CPU checks: 32 random measured cases and 16 edge-heavy cases on
  509 DPUs, with 19,357,056 output-instance comparisons. Random tests cover
  every batch size from 1 through 16; scratch checks pass on every DPU.
- v1B simulator: eight edge-heavy measured cases, 7,392 CPU-validated outputs.
- Large performance runs: all 137,134,080 measured output instances matched
  the optimized baseline in each of the new 128-DPU and 509-DPU runs. Baseline
  repetitions are checked for consistency. Counts include repetitions, not
  distinct inputs. Any mismatch exits nonzero and is rejected as a timing result.

Raw results are in `benchmarks/pim_batch/qps/`: `qps_128dpu.csv`,
`original_128dpu.csv`, `qps_all_dpus.csv`, `all_device_cpu.csv`,
`all_device_edges.csv`, `simulator.csv`, and `validation/`. Logs accompany each
run. `summary.json` contains aggregate timings/QPS; `binary_sha256.txt` records
binaries. These local benchmark artifacts are ignored by git.

Padded pairs, eight-query fusion and alternate tasklet/tile settings were
compared during tuning; the selected four-query kernel with actual-count tails
had the best measured throughput. Development artifacts are under
`benchmarks/pim_batch/qps_development/`.

New kernel SHA-256:
`c28bca5bc8ee142dee6989f6c7c9554fb1d112f21b2230ff1092ee20c5b9a50f`.
The baseline and old batch binary hashes are unchanged from
[BATCH_EXPERIMENT.md](BATCH_EXPERIMENT.md).
