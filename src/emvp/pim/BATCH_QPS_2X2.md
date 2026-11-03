# Two-row/two-query Fermat experiment — 2026-09-27

**The two-row/two-query variant passes validation but reduces throughput.**
The generated hot loop has 2.68% fewer instructions, yet batch-16 kernel time
increases by 6.45% on 509 DPUs and 6.78% on 128 DPUs. A separate variant that
spreads operand loads between MACs recovers some performance, but remains
4.18% slower than a fresh working-kernel control on 509 DPUs.

Keep both as diagnostic candidates. The working QPS kernel remains the better
choice for the measured throughput workloads. This experiment does not
establish a lower bound on exact-arithmetic instruction cost.

## Isolation

Neither working kernel, existing documentation, CMake configuration, normal
host benchmark nor normal build binary was edited or rebuilt. Before/after
SHA-256 checks cover 36 protected existing files. All generated code, binaries,
logs and CSVs are under `benchmarks/results/diagnostics/pim_batch/qps_2x2_20260927/`.

New diagnostic generators:

- `script/diagnostics/pim/build_batch_2x2.py` creates an exact-source QPS
  control and the two-row/two-query candidate. The control's allocated ELF
  sections, addresses and contents match the working QPS binary exactly.
- `script/diagnostics/pim/build_batch_2x2_staggered.py` derives the separate
  load-order variant from those generated artifacts.

The existing host benchmark is used read-only with `--batch-binary`; there
are no changes to kernel selection, the production context or search server.
Generators require an isolated output subdirectory under `benchmarks/results/diagnostics/pim_batch`
and reject linked output files before writing.

## Change and static checks

The existing four-query outer tile and host/MRAM layout are retained. Within
that tile, the candidate loads two matrix rows and computes two queries
against both rows. Four results still use eight accumulators. A second
matrix buffer costs 512 bytes per tasklet, or 6 KiB across 12 tasklets.

Odd final rows use the existing four-query/pair/single helpers. Guarded chunks
and odd query counts retain exact arithmetic, including canonical 65536.
Scratch diagnostics cover both matrix buffers. No scan caching or arithmetic
rewrite was included, so this tests the proposed change in operand reuse.

| Static property | Working control | Two-row candidate | Spread-load candidate |
| --- | ---: | ---: | ---: |
| Main-loop instructions per 32 products | 299 | 291 | 291 |
| WRAM operand loads per 32 products | 40 | 32 | 32 |
| Byte multiplies per 32 products | 128 | 128 | 128 |
| Scratch storage | 42 KiB | 48 KiB | 48 KiB |
| Main stack frame | 272 bytes | 312 bytes | 312 bytes |
| Hot helper register-save space | 16 bytes | 24 bytes | 16 bytes |
| Hot-loop spills | 0 | 0 | 0 |
| Text size | 14,056 bytes | 19,760 bytes | 19,744 bytes |

The two-row binaries occupy 62,024 bytes of loaded WRAM, leaving 3,512 bytes
below 64 KiB, including the reserved stack pool. Register-save space at helper
entry/exit is distinct from spills in the inner loop. All byte-multiply
instructions in both candidates retain the explicit `r4` exclusion.

## Primary timing comparison

UPMEM SDK 2025.1, hardware backend, 12 tasklets, 512-byte DMA chunks, and the
same seeded representative matrix: 16,384 rows, 54 blocks, 385 columns/block
(20,790 total columns). Allocations are 128 DPUs and all 509 available DPUs.
All-device allocation has 497 active shards and 12 idle DPUs at this shape.

Each allocation runs control, candidate, candidate, control in that order.
Each process measures five repetitions of batches 1, 2, 4, 8 and 16 after an
unmeasured warmup. Thus each table entry aggregates ten repetitions across
two processes per binary. Jobs run serially. Every measured output is checked
against the optimized sequential baseline outside the timed region.

**Control means the current working four-query QPS kernel**, through an
identical executable-section copy. These percentages are not speedups against
the older failing batch kernel or against sequential single-query execution.

| DPUs | Batch | Control QPS | Two-row QPS | QPS change | Kernel time change |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 128 | 1 | 10.479 | 10.593 | +1.09% | -1.18% |
| 128 | 2 | 12.246 | 11.995 | -2.05% | +2.09% |
| 128 | 4 | 13.374 | 12.661 | -5.33% | +6.10% |
| 128 | 8 | 13.554 | 12.753 | -5.91% | +6.55% |
| 128 | 16 | 13.721 | 12.893 | -6.04% | +6.78% |
| 509 | 1 | 35.794 | 36.652 | +2.40% | -1.34% |
| 509 | 2 | 41.511 | 42.386 | +2.11% | +1.93% |
| 509 | 4 | 46.008 | 44.766 | -2.70% | +5.13% |
| 509 | 8 | 47.791 | 45.242 | -5.33% | +6.24% |
| 509 | 16 | 48.519 | 45.954 | -5.29% | +6.45% |

Batch-16 kernel launch time is 1,111.947 -> 1,187.285 ms on 128 DPUs and
289.688 -> 308.367 ms on 509 DPUs. This regression repeats across processes:
509-DPU control means are 289.682/289.694 ms and candidate means are
308.386/308.348 ms. The slowdown is much larger than observed kernel timing
variation. Host-transfer variation makes total QPS less stable: the two
509-DPU control processes average 325.835 and 333.697 ms total despite almost
identical kernel times. In particular, batch-2 total QPS rises on 509 DPUs
while its kernel becomes slower; that is not evidence of an arithmetic gain.

QPS is `1000 * batch_size / mean(batch_total_ms)`. Total includes packing,
H2D, synchronous kernel launch and D2H; excludes matrix preload, configuration,
validation, caller copies/unpacking, encryption, networking and ranking.
These are resident-matrix GEMV measurements, not full retrieval throughput.
The short repeated runs are experimental comparisons, not confidence intervals.

## Load-order control

The first candidate begins each column with four WRAM loads, then executes
four MACs. The control spreads query loads between MACs. A separate candidate
uses zero-opcode compiler memory barriers to spread the new helper's loads
as two initial loads, one after the first MAC and one after the second MAC.

Its hot-loop instruction count remains 291. Normalized assembly for the
caller and other helpers is unchanged from the first candidate. The hot
helper's register allocation and fixed register-save area also change, so
this experiment cannot isolate load order from those effects.

On 509 DPUs at batch 16, the order is spread-load candidate, fresh QPS control,
spread-load candidate, five measured repetitions per process:

| Binary | Mean kernel (ms) | Mean total (ms) | QPS |
| --- | ---: | ---: | ---: |
| Fresh working control | 289.700 | 337.042 | 47.472 |
| Spread-load candidate | 301.822 | 345.344 | 46.331 |

The spread-load candidate remains **4.18% slower in the kernel and 2.40% lower
in QPS** against that fresh control. Its two process kernel means are
301.828/301.816 ms. This improves on the first candidate's ~308.4 ms, but
provides no overall throughput win.

The measurements show that instruction count alone does not predict the
performance of these variants. Changed load scheduling/register allocation
has a measurable effect. The exact source of the remaining slowdown is not
established; tasklet readiness around paired DMA/scan/compute phases and
caller work remain hypotheses. No issue-utilization counter was measured in
this experiment. Guard-heavy performance also needs separate measurement:
the paired-row fallback consumes fixed adjacent query pairs, whereas the
working fallback can pair subsequent unguarded queries differently.

## Validation

All checks pass, including the previously affected rank2 DPU:

- First candidate: 456 measured CPU-validated cases and 36,775,476 output
  instances over 23 runs. Covers random and edge-heavy values, all batches
  1..16, odd rows and queries, widths 1, 3, 8, 9, 127, 128, 129, 257, 385 and
  1025, multiple output tiles, block boundaries, idle DPUs, scratch memory,
  and the replicated-row original failure shape. All-device CPU checks cover
  every batch size on all 509 DPUs.
- Spread-load variant: another 36 CPU-validated cases and 4,098,468 output
  instances on all 509 DPUs, random and edge-heavy values, batches
  1, 2, 3, 4, 5, 7, 8, 15 and 16.
- Full-size primary comparisons: 1,097,072,640 measured output instances
  match the sequential baseline, counting both candidates and controls.
  The load-order comparison adds 212,336,640 baseline comparisons. These
  full-size checks are not independent CPU calculations.

Counts include repeated output instances. A timeout or validation failure
rejects the run. None occurred. All 36 protected working files retain their
original hashes after the experiment.

## Reproduce

From the repository root with the existing SDK-enabled build available:

```bash
python3 script/diagnostics/pim/build_batch_2x2.py \
  --output-dir benchmarks/results/diagnostics/pim_batch/qps_2x2_reproduce
python3 script/diagnostics/pim/build_batch_2x2_staggered.py \
  --output-dir benchmarks/results/diagnostics/pim_batch/qps_2x2_reproduce

# Run one candidate. Use batch_2x2_none.bin for the working control,
# and batch_2x2_staggered.bin for the load-order control.
build/emvp/pim_batch_bench \
  --batch-binary benchmarks/results/diagnostics/pim_batch/qps_2x2_reproduce/batch_2x2.bin \
  --dpus 0 --batch-sizes 1,2,4,8,16 --repetitions 5 \
  --out benchmarks/results/diagnostics/pim_batch/qps_2x2_reproduce/candidate.csv
```

For correctness checks add explicit shape, `--cpu-check`, `--memory-check`
and optionally `--edge-values`. Use separate CSV paths and run all DPU jobs
serially. Leave `UPMEM_PROFILE` unset for all-device hardware allocation.
No CMake rebuild is needed.

The ignored original artifact directory contains generated source/assembly/
binaries, build manifests, per-process logs and CSVs, exact commands and
binary hashes in `commands.jsonl`, aggregate results in `summary.json`,
`run_experiment.py` and `summarize_experiment.py`, and before/after protected
hash manifests. The spread-load transformation is also saved in that directory.

Binary SHA-256 values:

- Working QPS: `c28bca5bc8ee142dee6989f6c7c9554fb1d112f21b2230ff1092ee20c5b9a50f`.
- Two-row candidate: `233ad48172612890ab7cd4f9c5568698473cb29608f82539e266315e745a5d66`.
- Spread-load candidate: `3b61264ee021ed70c614c7e131554dfae8678dee6a07ae8557025c773b12e606`.
