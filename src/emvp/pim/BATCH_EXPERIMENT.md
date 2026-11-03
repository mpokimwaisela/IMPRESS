# Experimental batched Fermat kernel

For the separate throughput kernel validated on all 509 DPUs, see
[BATCH_QPS.md](BATCH_QPS.md). This document records the original batch kernel
and its device-specific failure investigation.

This experiment computes several products with the **same resident matrix**.
It is separate from the production kernels, `PimContext`, and the search server.
Neither the original arithmetic kernels nor `common.h` are changed.

## Implementation

`dpu/dpu_gemv_fermat_batch.c` processes queries in pairs. Each matrix chunk is
read from MRAM once per pair. The fast dot-product loop also loads each matrix
element from WRAM once for both queries. Larger batches repeat this two-query
tile; an odd final query uses the single-query path.

The four byte-select multiplies per product and split Fermat reduction are
retained. A packed prescan checks for the seventeenth bit. Chunks containing
65536 use the guarded arithmetic, including cases involving zero. No assumption
that field values fit in 16 bits is made.

The default build has 12 tasklets, 1 KiB DMA chunks and 64 output packets per
tile (128 rows). Static, aligned tasklet-local scratch uses 48 KiB. The linker
checks WRAM capacity. Inspection with `llvm-objdump` confirms eight byte-select
multiplies and three input loads per two products, with no stack spills inside
the fused MAC loop. Its function-entry register saves use 16 bytes; the reported
stack frames are 240 bytes for `main` and 40 bytes for the single-dot helper.

## Reproduce

From the repository root, using an existing SDK-enabled CMake build:

```bash
# Small CPU-reference tests, including every batch size from 1 through 16.
./script/test_pim_batch.sh

# Synthetic performance benchmark on 128 DPUs, three measured repetitions.
PIM_BATCH_DPUS=128 \
PIM_BATCH_OUTPUT=benchmarks/pim_batch/fused_128dpu.csv \
  ./script/run_pim_batch_bench.sh
```

The runner otherwise defaults to all available DPUs. `PIM_BATCH_SIZES`,
`PIM_BATCH_REPETITIONS`, `PIM_BATCH_DB_GIB`, `PIM_BATCH_L_COLS`, and
`PIM_BATCH_BUILD_DIR` override its defaults. Extra arguments are passed to the
benchmark; use `build/emvp/pim_batch_bench --help` for shape and diagnostic flags.
Run DPU benchmarks serially to avoid allocation conflicts and contention.

The correctness suite covers random and edge-heavy inputs, odd dimensions,
unroll and DMA boundaries, multiple row tiles, odd batches, and idle DPUs.
The optimized baseline is checked against independent uint64 CPU arithmetic;
every measured batched output is then checked against that baseline. Measured
baseline calls are also checked for repeatability. A mismatch terminates the
benchmark with a nonzero exit code; it is not accepted as a timing result.
`--memory-check` additionally tests scratch WRAM before measurement.

## Measured result: 2026-09-20

UPMEM SDK 2025.1, hardware backend, 128 DPUs. Encoded matrix: 16,384 rows,
54 blocks, 385 columns per block (20,790 total columns), modulus 65,537.
The matrix and query stream use the existing seeded generator (seed 1).
CSV: `benchmarks/pim_batch/fused_128dpu.csv`.

| Batch | Sequential total (ms) | Batched total (ms) | Total speedup | Kernel speedup |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 89.054 | 93.203 | 0.956x | 0.951x |
| 2 | 180.923 | 161.381 | 1.121x | 1.126x |
| 4 | 361.838 | 329.855 | 1.097x | 1.126x |
| 8 | 724.156 | 637.511 | 1.136x | 1.135x |
| 16 | 1441.183 | 1268.563 | 1.136x | 1.132x |

Times are arithmetic means of three repetitions; speedups are ratios of the
mean times. Total includes host query packing, H2D, synchronous kernel launch,
and D2H. It excludes matrix preload, batch configuration, validation, result
unpacking/caller copies, encryption, networking, and ranking. Baseline and batch
contexts are allocated sequentially. Batch-4 transfer timings were less stable
than kernel timings; three repetitions are preliminary performance evidence,
not confidence intervals.

All 82,280,448 measured output instances matched the optimized baseline. The
separate correctness suite passed 248 measured cases and 610,776 output-instance
comparisons against CPU-validated references. These counts include repetitions,
not distinct inputs. Single-query batching has an overhead; it should not
replace the existing single-query kernel. These are matrix-reuse measurements,
**not full MS MARCO retrieval latency**. Products involving different matrices
do not gain this same matrix reuse automatically.

Batch binary SHA-256:
`b5d2985615625a820616e1d5ec25f98db190d6e55f685cecc5e165cccf73fa9f`.
Baseline binary SHA-256:
`c95a8b4e032c3b890e4657f16eeec67fa50803e74cd4a0162b12c29392e06cf6`.

## Outstanding all-device failure

The 509-DPU run is **not validated**. A mismatch follows physical rank 12290
(`0x3002`, `/dev/dpu_rank2`), slice 4, member 2: logical DPU 162 in the
multi-rank allocation, or DPU 34 when allocating just that rank. Replicating
identical input rows on every DPU still triggers the failure on that device.
Direct MRAM readback confirms the incorrect result, while its input row and
query match the host. Instruction memory matches the passing device in the
isolated-rank reproduction. Scratch WRAM pattern checks pass, so they are not
sufficient to clear the device.

The corresponding replicated-input tests pass on each of the other seven
ranks, and a small CPU-checked test passes under the v1B simulator. This strongly
suggests a device-specific hardware/runtime issue, but its precise cause is
unresolved. It is not evidence of a general compiler bug. No device was disabled,
no firmware/VPD was changed, and validation was not bypassed.

Minimal local reproduction (expected to fail on the affected hardware):

```bash
UPMEM_PROFILE=rankPath=/dev/dpu_rank2 \
  build/emvp/pim_batch_bench \
  --dpus 64 --rows 2112 --blocks 1 --block-cols 385 \
  --replicate-row 0 --cpu-check --batch-sizes 2 --repetitions 1
```

Simulator correctness check (its timings are not hardware performance):

```bash
UPMEM_PROFILE=backend=simulator,chipId=0x42 \
  build/emvp/pim_batch_bench \
  --dpus 4 --rows 132 --blocks 1 --block-cols 385 \
  --replicate-row 0 --cpu-check --batch-sizes 1,2,3 --repetitions 1
```

Do not use the failed all-device run as a performance result or integrate the
batch kernel into full retrieval until this issue is resolved or the benchmark
is explicitly limited to a verified device allocation.


## Follow-up investigation: 2026-09-27

**The original kernel still fails.** Its binary hash is unchanged from the
measurement above. A standalone instruction probe now isolates register
corruption on rank 12290, slice 4, member 2, tasklet 0. An equivalent kernel
variant using another register passes the small reproduction; this is
diagnostic evidence, not an all-device fix or validation.

The original 2,112-row reproduction returns 40353 instead of 64664 for query 0.
Detailed reporting finds eight incorrect outputs: local rows 0 through 3 in
each query, all assigned to tasklet 0. Input arguments, MRAM inputs and the
cross-device instruction-memory comparison match. Scratch checks still pass.
One-tasklet builds also fail, ruling out a requirement for concurrent tasklets.
The original case passes on rank0 and under the v1B simulator.

The fused tail loads its matrix operand into `r4`; the unrolled loop uses
`r11`. These equivalent assembly variants were CPU checked on rank2 with the
same input and batch size 2. Passing variants completed two measured
repetitions; failing runs stop at the first failed repetition.

| Tail variant | Result |
| --- | --- |
| Original/control | Fails, 40353 instead of 64664 |
| Commute multiply operands and adjust byte selectors | Same failure |
| Add a NOP after loading `r4` | Same failure |
| Load into `r16`, then copy back to `r4` | Same failure |
| Load operand into `r16` or `r17` and multiply from it | Passes |
| Load into `r4`, copy to `r16`, and multiply from it | Passes |
| Use the single-dot helper for both queries | Passes |

The standalone probe removes matrix indexing, input DMA and Fermat reduction.
For 256 cases with A=`0x8080` and B in repeated-byte steps (`0x0000`, `0x0101`,
..., `0xffff`), only the affected device's tasklet 0 fails the tail sequence:

- All 256 source-register readbacks return A=`0x0080`: bit 15 is cleared.
- For B=`0x0101`, both high-A-byte products return 0 instead of 128.
- There are 766 incorrect fields: 256 A readbacks and 255 errors in each
  high-byte product. The other multiply fields and the unrolled register
  sequence pass. DPU error summaries agree with independent host checks.
- The same short probe passes on all 64 DPUs of rank0 and one v1B simulator DPU.

This strongly supports a device/tasklet-specific register execution fault.
The exact physical cause and instruction that clears the bit are not
established; cross-register write coupling remains a hypothesis. An exhaustive
65,792-case probe did not complete before interruption and has **no valid
result**. Use bounded short probes while investigating the faulty device.

Reproduce the independent fault (expected exit status 1 on this rank):

```bash
UPMEM_PROFILE=rankPath=/dev/dpu_rank2 \
  bash script/pim_diagnostics/run_alu_probe.sh \
  --dpus 64 --first-case 32768 --cases 256
```

Build equivalent kernel variants without changing the original binary:

```bash
python3 script/pim_diagnostics/build_kernel_variants.py
```

Use the earlier minimal benchmark command with `--batch-binary` pointing to
`benchmarks/pim_batch/investigation_20260927/kernel_variant_a_r16_load.bin`
to reproduce the passing diagnostic variant. The builder verifies the control's
loaded sections against the original binary and checks targeted instruction
changes. It intentionally rejects unexpected compiler output.

Logs, assembly, checksums and diagnostic binaries are saved locally under
`benchmarks/pim_batch/investigation_20260927/` (ignored by git). Reusable probe
sources and instructions are in `script/pim_diagnostics/`. The benchmark now
reports mismatch counts per physical DPU/query, argument readback and sample
operands only after validation fails. Original kernels, device configuration
and validation requirements remain unchanged. All-device correctness and
performance remain unvalidated.
