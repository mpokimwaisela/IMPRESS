# Batch-64 fused-eight experiment — 2026-09-27

**Batch 64 passes and gives a modest QPS gain:** +5.74% over batch 16 with
509 DPUs, and +1.45% with 128 DPUs. The comparison uses the same capacity-64
host and fused-eight kernel at each batch size. Existing working files remain
unchanged.

This experiment raises the maximum **batch size to 64**, while keeping the
validated eight-query arithmetic tile. A batch of 64 runs eight tiles in one
DPU launch. It does not fuse 64 queries into registers at once.

## Isolated implementation

The working sources, host executable, kernels, CMake configuration and prior
experiments are unchanged. New builders create separate artifacts under
`benchmarks/results/diagnostics/pim_batch/qps_batch64_20260927/`:

- `script/diagnostics/pim/build_batch64_host.py` copies the benchmark, raises
  its maximum batch size to 64, updates help/defaults and requires an explicit
  `--batch-binary`. Its timed operations and validation are unchanged.
- `script/diagnostics/pim/build_batch64_kernel.py` reproduces the validated
  fused-eight source and compiles capacity-16 and capacity-64 controls.

The capacity-16 control has exactly the same loaded ELF sections as the prior
validated fused-eight binary. Capacity 64 changes one byte in one instruction:
its runtime upper-bound check. All arithmetic helpers and other loaded
sections remain identical. Eight-query tiles, 12 tasklets, 256-byte chunks,
32 output rows per tile, modulo-65537 handling and MAC `r4` exclusions remain
unchanged.

Scratch stays at 39,936 bytes; total loaded WRAM stays at 52,808 bytes. Main
plus the largest helper still uses 400 bytes of stack. Host buffers reserve capacity
for 64 queries; MRAM placement uses the actual runtime batch size. Fixed WRAM
scratch is reused. At the default matrix shape, batch-64 MRAM usage is
16.95 MiB per DPU with 128 DPUs and 8.24 MiB per DPU with 509 DPUs, below the
existing 62 MiB layout guard. Other shapes still need to fit that guard.

## Correctness

The capacity-64 binary passes **996 measured CPU-validated cases across 26
processes**, checking 351,906,804 output instances. Counts include repetitions.
Coverage includes every batch size 1–64 on the previously affected rank,
random and edge-heavy canonical values including 65536, widths
1/7/8/9/63/64/65/129/385, odd rows, multiple output tiles, idle DPUs, and
CPU-reference checks across all 509 DPUs. Scratch-memory checks pass.

The original replicated-row failure shape passes at batches through 64. An
additional capacity-16 control passes four measured cases and 101,376 output
instances. These passes validate this candidate under the tested conditions;
they do not diagnose the previously observed device fault.

## Performance

Hardware setup: UPMEM SDK 2025.1, 400 MHz; matrix 16,384 rows × 54 blocks ×
385 columns (20,790 columns total), fixed seed 1. Each allocation has two
independent process runs with five measured repetitions per batch size:
ten samples per table entry. Each batch has an unmeasured warmup. Device jobs
run serially; the host processes batch sizes in ascending order. With 509
allocated DPUs, 497 contain matrix rows and 12 are idle at this shape.

| DPUs | Batch | Total QPS | Kernel time (ms) | Batch completion (ms) |
| ---: | ---: | ---: | ---: | ---: |
| 509 | 8 | 46.675 | 143.344 | 171.398 |
| 509 | 16 | 48.661 | 284.289 | 328.808 |
| 509 | 32 | 50.457 | 567.564 | 634.198 |
| 509 | 64 | 51.452 | 1135.565 | 1243.870 |
| 128 | 8 | 13.810 | 547.060 | 579.296 |
| 128 | 16 | 13.973 | 1090.201 | 1145.043 |
| 128 | 32 | 14.126 | 2176.548 | 2265.350 |
| 128 | 64 | 14.176 | 4353.909 | 4514.812 |

On 509 DPUs, batch 64 adds 1.97% QPS over batch 32. The two process runs each
show a gain over batch 16 (+5.62% and +5.85%) and over batch 32 (+2.50% and
+1.45%). Kernel cost per query changes only from 17.768 ms at batch 16 to
17.743 ms at batch 64. Time outside the kernel falls from 2.782 to 1.692 ms
per query, consistent with amortized transfer/setup overhead. Matrix work
and arithmetic per query still repeat for each eight-query tile.

With 128 DPUs, batch 64 adds just 0.35% QPS over batch 32. Both allocations
show diminishing returns. Transfer timings vary and only two processes were
measured per allocation; small differences should be interpreted accordingly.
The batch-8 509-DPU measurements also include a kernel-time outlier, so the
batch-16 comparison is the clearer reference for the capacity increase.

Batch completion rises from about 329 ms to 1,244 ms at 509 DPUs, and from
1,145 ms to 4,515 ms at 128 DPUs, when increasing from 16 to 64. Dividing by
batch size gives amortized processing cost; each query still waits for the
synchronous batch to complete. Queueing and batch-fill delays are unmeasured.

QPS is `1000 * batch_size / mean(batch_total_ms)`. Total includes packing,
H2D, synchronous kernel launch and D2H. It excludes matrix preload,
configuration, validation, caller copies/unpacking, encryption, networking
and ranking. These are resident-matrix GEMV measurements. The CSV
`total_speedup` and `kernel_speedup` columns compare against optimized
single-query execution repeated for the same number of queries; the gains
reported above compare batch sizes using the same capacity-64 binary.

All four full-size performance processes pass baseline validation:
80 measured cases and 2,123,366,400 output instances. Those full-size checks
compare against the optimized sequential baseline; independent CPU checks
use the smaller shapes described above. All 51 protected files match their
pre-experiment SHA-256 hashes.

## Run and reproduce

From the repository root, run the built candidate with the separate host:

```bash
env -u UPMEM_PROFILE \
  benchmarks/results/diagnostics/pim_batch/qps_batch64_20260927/pim_batch64_bench \
  --batch-binary benchmarks/results/diagnostics/pim_batch/qps_batch64_20260927/batch_eight_cap64.bin \
  --dpus 0 --batch-sizes 8,16,32,64 --repetitions 5 \
  --out benchmarks/results/diagnostics/pim_batch/qps_batch64_20260927/manual.csv
```

Use `--dpus 128` for the smaller allocation. The ordinary
`build/emvp/pim_batch_bench` still accepts at most 16 queries; use the isolated
host above for larger batches.

To compile fresh copies, with the existing SDK-enabled build and validated
fused-eight artifacts present:

```bash
python3 script/diagnostics/pim/build_batch64_kernel.py \
  --output-dir benchmarks/results/diagnostics/pim_batch/qps_batch64_reproduce
python3 script/diagnostics/pim/build_batch64_host.py \
  --output-dir benchmarks/results/diagnostics/pim_batch/qps_batch64_reproduce
```

Both builders refuse existing generated targets. No CMake rebuild is invoked.
For a CPU-reference smoke check, use the new executable/binary paths and add
`--rows 2115 --blocks 3 --block-cols 65 --cpu-check --memory-check --edge-values`.
Run DPU jobs serially and use a separate CSV path per invocation.

The artifact directory retains generated source, assembly, disassembly,
binaries, build manifests, the exact host source patch, command/exit/hash
records, CSVs, logs, and protected-file hashes. The experiment runner and
summarizer are stored there too.

Capacity-64 kernel SHA-256:
`5c3c06d1466327be320c8e3ff38e60ff27dfb96bdeffe485bb74f87bcd6678b0`.
