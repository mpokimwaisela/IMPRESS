# Revised eight-query Fermat experiment — 2026-09-27

**Fusing eight queries gives a small, repeatable kernel-time improvement at
batches 8 and 16, and regresses at batches 1–4.** Kernel time falls by roughly
2% on both 128 and 509 DPUs. Total QPS improves by the measured amounts below;
on 509 DPUs the sub-percent mean gain is less conclusive because host-transfer
variation exceeds it. The candidate remains isolated; working kernels and
binaries are unchanged.

A second variant, caching eight queries but computing four at a time, fails
correctness on the previously affected physical DPU. It is rejected and has
no valid throughput result. This experiment does not diagnose or repair that
device.

## Isolated implementation

`script/diagnostics/pim/build_batch_eight.py` reads the working QPS source and
creates three independent binaries under
`benchmarks/results/diagnostics/pim_batch/qps_eight_20260927/`:

- `batch_eight_none.bin`: exact-source copy of the working four-query kernel,
  with matching loaded ELF sections, addresses and contents. Complete ELF
  hashes differ because debug/source paths differ.
- `batch_eight_fused.bin`: an eight-query memory tile and eight-query arithmetic
  helper, with scalar tails that multiply only the actual remaining columns.
- `batch_eight_grouped.bin`: the same eight-query memory tile using four-query
  helpers. This binary is retained only for diagnosing its validation failure.

Both candidates use 12 tasklets, 256-byte DMA chunks and 32 output rows per
tile. The working control uses 512-byte chunks and 64 output rows. The fused
helper retains two accumulators per query, exact modulo-65537 arithmetic,
canonical 65536 handling and the explicit `r4` exclusion from every MAC,
including scalar tails. Short or guarded groups use four/pair/single helpers.
The host interface, maximum batch size of 16, MRAM layout and work-packet
partitioning are preserved.

The older eight-query development prototype multiplied padded tail elements.
The revised version zero-pads only for the high-bit scan and passes
`chunk_elems` to arithmetic. This removes unnecessary products for short tails
such as the final column of a 385-column block.

| Static property | Working four-query control | Revised fused-eight |
| --- | ---: | ---: |
| Scratch | 42 KiB | 39 KiB |
| Loaded WRAM including reserved stacks | 55,880 bytes | 52,808 bytes |
| Text | 14,056 bytes | 21,864 bytes |
| Main stack frame | 272 bytes | 352 bytes |
| Largest dot-helper stack usage | 16 bytes | 48 bytes |
| Accumulators in registers | 8 | 16 |
| Hot-loop instructions per 64 scalar products | 598 across two iterations | 589 |
| Operand loads per 64 products | 80 | 72 |
| Hot-loop stack operations | 0 | 1 counter store + 1 counter reload |

All sixteen fused accumulators remain in registers; the loop counter spills
once per eight-column group. The scalar tail also preserves `r4` exclusion.
The 589-instruction count includes the counter spill/reload. Main plus the
largest dot helper uses 400 bytes, within the reserved 1 KiB stack per tasklet.
The eight-query variants have 12,728 bytes of WRAM space remaining.

## Measured performance

UPMEM SDK 2025.1, hardware backend, 400 MHz. Matrix: 16,384 rows, 54 blocks,
385 columns per block (20,790 total columns), fixed seed 1. Allocations are
128 DPUs and all 509 available DPUs. At this shape, 497 of the 509 DPUs have
matrix rows and 12 are idle.

For each allocation the sequence is control, fused, fused, control, with five
measured repetitions of batches 1, 2, 4, 8 and 16 per process. Each entry thus
uses ten repetitions across two processes per binary. Each batch has an
unmeasured warmup, every measured output is validated, and DPU jobs run
serially. The comparison is against the **current working QPS kernel**, not
the older failing batch kernel or sequential single-query execution.

| DPUs | Batch | Working QPS | Fused-eight QPS | QPS change | Kernel time change |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 128 | 1 | 10.466 | 10.029 | -4.18% | +4.78% |
| 128 | 2 | 12.223 | 11.831 | -3.20% | +3.60% |
| 128 | 4 | 13.391 | 12.975 | -3.10% | +3.25% |
| 128 | 8 | 13.531 | 13.825 | +2.17% | -2.09% |
| 128 | 16 | 13.716 | 13.989 | +1.99% | -1.96% |
| 509 | 1 | 37.054 | 34.287 | -7.47% | +5.15% |
| 509 | 2 | 43.204 | 40.006 | -7.40% | +3.77% |
| 509 | 4 | 46.597 | 44.135 | -5.28% | +3.38% |
| 509 | 8 | 47.574 | 47.947 | +0.78% | -1.94% |
| 509 | 16 | 48.945 | 49.318 | +0.76% | -1.86% |

Batch-16 timings:

| DPUs | Control kernel (ms) | Fused kernel (ms) | Control total (ms) | Fused total (ms) |
| ---: | ---: | ---: | ---: | ---: |
| 128 | 1111.940 | 1090.142 | 1166.562 | 1143.780 |
| 509 | 289.673 | 284.285 | 326.897 | 324.427 |

QPS is `1000 * batch_size / mean(batch_total_ms)`. Total includes packing,
H2D, synchronous kernel launch and D2H. It excludes matrix preload,
configuration, validation, caller copies/unpacking, encryption, networking
and ranking. These are resident-matrix GEMV measurements, not full retrieval
throughput.

The all-device batch-16 kernel means across the four processes are about
289.676, 284.265, 284.306 and 289.669 ms. This makes the kernel improvement
clear in this experiment. The corresponding total means are about 328.432,
320.218, 328.636 and 325.362 ms: host-transfer variation is much larger than
the sub-percent aggregate QPS gain. These short runs do not establish a
confidence interval or a general service-throughput improvement.

Both eight-query candidates change DMA chunk and output-tile sizes as well
as query reuse. The measured improvement cannot be attributed solely to
the 1.5% reduction in hot-loop instruction count. The failed grouped variant
cannot be used to separate those effects empirically.

The result supports keeping fused-eight as an optional candidate for batches
8 and 16. A future adoption should preserve the current kernel for smaller
batches and measure the actual workload again. No automatic dispatch or
production integration was added here.

## Correctness and rejected grouped variant

Final fused-eight binary: 876 measured CPU-validated cases over 42 runs,
56,883,648 output instances. Coverage includes:

- Random and edge-heavy canonical values, with scratch checks.
- Every batch size 1–16, including crossing the eight-query tile boundary.
- Column widths 1–9, 63, 64, 65, 127, 128, 129, 385 and 513.
- Odd rows, multiple blocks and output tiles, and idle DPUs.
- The original replicated-row failure shape on rank2.
- All-device CPU checks on all 509 DPUs and an additional failure-shape recheck.

A separate working-control CPU run validates another 295,680 output instances.
The eight full-size performance processes validate 1,097,072,640 output
instances against the optimized sequential baseline. These full-size checks
are baseline comparisons, not independent CPU calculations. Counts include
repeated outputs.

The final grouped variant fails twice on rank 12290 (rank2), slice 4, member
2, logical DPU 34, with batch 4, query 2, local rows 0–3: expected 9268,
returned 9270. Scratch checks pass; argument, loaded IRAM and input MRAM
readbacks match expected data. Working-control and fused-eight runs pass the
same reproduction shape. No performance numbers from either failed process
are accepted, including their earlier passing rows.

The grouped dot helpers exclude `r4` from all multiplies. A caller-code review
finds that the query-2 modular accumulation uses `r4`, while an earlier caller
layout did not. The helpers themselves have unchanged instructions. This is
a lead for further investigation, not proof of the fault mechanism. Reserving
`r4` in a MAC does not reserve it throughout the caller.

An initial implementation was archived in `initial_pre_review/` after review
found that a fallback loop formed an out-of-range pointer after its final
store. The corrected implementation uses bounded per-result indexing; final
fused validation was rerun completely. Archived initial passes are excluded
from all counts above. The grouped failure occurred in the corrected binary.

## Reproduce and artifacts

Build isolated copies from the repository root with the SDK-enabled normal
build already present:

```bash
python3 script/diagnostics/pim/build_batch_eight.py \
  --output-dir benchmarks/results/diagnostics/pim_batch/qps_eight_reproduce

# Revised fused-eight candidate; use batch_eight_none.bin for the control.
build/emvp/pim_batch_bench \
  --batch-binary benchmarks/results/diagnostics/pim_batch/qps_eight_reproduce/batch_eight_fused.bin \
  --dpus 0 --batch-sizes 1,2,4,8,16 --repetitions 5 \
  --out benchmarks/results/diagnostics/pim_batch/qps_eight_reproduce/fused.csv
```

Use explicit shape plus `--cpu-check --memory-check` for CPU-reference tests;
add `--edge-values` for guarded inputs. Run device jobs serially and use
separate output paths for controls and repetitions. Leave `UPMEM_PROFILE`
unset for all available hardware DPUs. The grouped binary is a rejected
correctness diagnostic, not a throughput option.

The builder rejects production output directories and linked generated
files before writing. No CMake rebuild is invoked. SHA-256 checks confirm
all 43 protected working sources, binaries, build configuration, scripts and
existing reports are unchanged.

The ignored artifact directory contains generated C, assembly, disassembly
and binaries; `batch_eight_build.json`; exact commands, exit codes and binary
hashes in `commands.jsonl`; per-process CSVs/logs; `summary.json` including
rejected runs; the serial runner and summarizer; and protected-file hash
manifests. Final binary SHA-256 values:

- Working QPS: `c28bca5bc8ee142dee6989f6c7c9554fb1d112f21b2230ff1092ee20c5b9a50f`.
- Fused-eight: `ff850ebfaec4b6a9c95247d8d106ed621086df365d294694f4d31727520e1a0f`.
- Rejected grouped: `de157d73b7cd750394fae3e8108bf0ad8d2610518e94d0e367b0f19ff2ab90d7`.
