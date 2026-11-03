# CPU scaling versus batched PIM throughput

The combined plot shows the existing CPU concurrency measurements and all
three validated main PIM batch variants on one throughput axis. The arithmetic
workload matches: 1 GiB logical database, 16,384 rows, 54 blocks × 385 encoded
columns (20,790 total columns), modulus 65537, matrix seed 1.

![CPU concurrency and all three PIM batch variants](../../../benchmarks/plots/pim_batch_cpu/batch_variants_vs_cpu.png)

[PDF version](../../../benchmarks/plots/pim_batch_cpu/batch_variants_vs_cpu.pdf) ·
[Plot data](../../../benchmarks/plots/pim_batch_cpu/batch_variants_vs_cpu.csv) ·
[Source metadata](../../../benchmarks/plots/pim_batch_cpu/batch_variants_vs_cpu.json)

## Reading the comparison

The shared x-axis has two explicit meanings: **PIM logical batch size / CPU
concurrent queries**. CPU uses one thread per query, increasing from 1 to 64
concurrent workers. Each PIM curve uses all 509 DPUs and varies the number of
queries in a logical batch, splitting requests at its native launch limit.

CPU was measured only at 1, 2, 4, 8, 16, 32 and 64 concurrent queries. Its
curve stops at 64; there is no CPU measurement or extrapolation at 128.
PIM has measured every integer batch size from 1 through 128.

| Queries: CPU concurrency / PIM batch | CPU QPS | Four-query / cap 16 | Fused-eight / cap 16 | Fused-eight / cap 64 |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 3.65 | 35.89 | 34.34 | 34.27 |
| 2 | 7.58 | 41.81 | 40.61 | 40.53 |
| 4 | 14.30 | 45.75 | 44.50 | 44.48 |
| 8 | 25.13 | 47.67 | 46.64 | 47.34 |
| 16 | 46.69 | 48.75 | 49.88 | 49.71 |
| 32 | 89.74 | 49.19 | 49.75 | 50.65 |
| 64 | 163.55 | 48.89 | 49.81 | 51.64 |
| 128 | Not measured | 48.61 | 48.64 | 51.08 |

At the measured comparison points, the PIM batch versions have higher
throughput through 16 queries. CPU concurrency has higher throughput at 32
and 64 queries. This compares different ways of handling multiple queries;
it does not imply that a CPU batch operation was measured.

## Sources and timing

CPU data comes from
[db_1_gib.json](../../../benchmarks/emvp_db_scaling/cpu/db_1_gib.json), using
`BM_ConcurrentAnswer` aggregate mean `items_per_second` directly. This is
already aggregate QPS; it is not multiplied by thread count again. Error bars
show the recorded standard deviation across three repetitions. The
[scaling configuration](../../../benchmarks/emvp_db_scaling/config.txt) records
one thread per query, NUMA interleave across nodes, and measurements on
2026-09-15. The JSON records 64 logical CPUs. CPU query latency, if needed, is
`mean_query_ms`; Google Benchmark's normalized `real_time` is not concurrent
per-request latency.

The shared CPU parameter derivation uses
`GetSlsnParams(128, 1.25, 16384, 16384)`, matching the PIM sweep's encoded
shape. Matrix generation uses the same seed and prime; the experiments do not
establish byte-identical query vectors. The encoded CPU dimensions are inferred
from the repository benchmark sources; the historical CPU JSON does not record
encoded dimensions or its executable hash.

PIM data comes from the completed
[batch sweep summary](../../../benchmarks/results/diagnostics/pim_batch/qps_sweep128_20260927/summary.json)
and is described in [BATCH_SWEEP_128.md](BATCH_SWEEP_128.md). Its QPS is
`1000 * logical_batch_size / mean(batch_total_ms)` from two opposite-order
sweeps on 2026-09-27. Shading is the observed two-sweep range, not a confidence
interval. The dotted PIM single-query reference is the pooled
38.77 QPS from those sweeps; it is separate from the CPU curve.

Timing boundaries differ: CPU measures `SlsnMVP::Answer`, including result
allocation and zeroing. PIM measures packing, H2D, synchronous kernel launch,
D2H and required batch configuration, excluding outer output copies/unpacking
and validation. Both exclude matrix generation/preload from the timed work.
This is a comparison of the existing benchmark throughputs, not a matched
end-to-end retrieval or latency comparison.

## Reproduce

From the repository root:

```bash
python3 script/plot_pim_batch_cpu.py
```

The script reads the existing measurements and writes the combined PNG/PDF,
exported plot data and source metadata under `benchmarks/plots/pim_batch_cpu/`.
It does not run benchmarks or rebuild kernels. Existing measurement files,
kernels and earlier plots are preserved.
