# EMVP

Pure C++ implementation of the `SlsnMVP` pipeline from `EMVP`.

## What's Included

- Full end-to-end SLSN flow in C++:
  - `KeyGen`
  - `GenerateTDM`
  - `Encode`
  - `Query`
  - `Answer`
  - `Decode`
- Native kernels copied from `EMVP`:
  - field SIMD ops (`native/dataobjects`)
  - NTT/convolution (`native/tdm`)
  - matrix/vector products and block transform (`native/mvp`)
- A runnable demo with correctness verification against cleartext matrix-vector multiplication.

## Parameter Helper (`getParams` equivalent)

`EMVP` now includes the same parameter derivation logic as Go `utils.Prms`:

- `Prms(sec, f, ll)` in [utils.h](/home/ubuntu/mpoki/IMPRESS/src/emvp/include/emvp/utils.h)
- `GetSlsnParams(sec, f, ll, m)` returning `{n,m,l,k,s,b}`

`main.cpp` uses `GetSlsnParams(...)` instead of hardcoded `(n,m,l,k,s,b)`.

## Build

```bash
cd /home/ubuntu/mpoki/IMPRESS
cmake -S src -B build
cmake --build build -j --target slsn_mvp_demo
```

## Run

```bash
./build/emvp/slsn_mvp_demo
```

The demo exits with code `0` only when decoded output matches direct cleartext MVP.

## Test

```bash
./build/emvp/emvp_test
```

When PIM is enabled, the test also compares the PIM answer path.

## Benchmarks and Plots

The benchmark binary includes publication-oriented families for:

- CPU vs PIM `Answer` across DB sizes
- online `Query` / `Answer` / `Decode` breakdown
- CPU-thread and DPU-count scaling

Run the full flow with:

```bash
./script/run_benchmarks.sh
```

Artifacts are written to the repo-root `benchmark_results/latest/`:

- JSON: `benchmark_results/latest/json/`
- plots and tables: `benchmark_results/latest/plots/`

Useful overrides:

```bash
EMVP_BENCH_DB_GIBS=1,5,10,15,20,25 \
EMVP_BENCH_SIZE_DPUS=0 \
EMVP_BENCH_SCALE_DB_GIB=1 \
EMVP_BENCH_THREAD_COUNTS=1,2,4,8,16,32,64 \
EMVP_BENCH_DPU_COUNTS=32,64,128,256,509 \
./script/run_benchmarks.sh
```

Notes:

- `EMVP_BENCH_SIZE_DPUS=0` means "use all available DPUs".
- Large DB points can be skipped on PIM if the encoded matrix does not fit in MRAM for the requested DPU count.

### Concurrent in-process CPU `Answer`

This benchmark excludes networking, query construction, and decoding. It
shares one encoded matrix and runs simultaneous `SlsnMVP::Answer` calls, with a
distinct query vector and an independent OpenMP team for each call:

```bash
EMVP_BENCH_THREADS_PER_QUERY=1 \
./script/run_emvp_concurrency_bench.sh
```

The default concurrency sweep is `1,2,4,8,16,32,64`. To evaluate every integer
from 1 through 64:

```bash
EMVP_BENCH_CONCURRENCY="$(seq -s, 1 64)" \
EMVP_BENCH_THREADS_PER_QUERY=1 \
./script/run_emvp_concurrency_bench.sh
```

The result is written to `benchmarks/emvp/concurrency.json`. The
`items_per_second` field is aggregate throughput; `mean_query_ms` is the mean
latency of an individual concurrent `Answer` call.

### Standalone PIM serialization and pipeline experiment

The PIM concurrency harness is a separate, opt-in executable. It does not
change the search server, protocol, `PimContext`, or existing benchmark
families:

```bash
./script/run_pim_concurrency_bench.sh
```

It compares two modes over concurrency `1,2,4,8,16,32,64`:

- `serialized`: concurrent callers queue behind one complete `PimContext::Answer`.
- `pipeline`: one device worker runs `AnswerPacked` while a separate host worker
  unpacks the preceding result.

Both modes use one host OpenMP thread and one shared DPU set. Matrix loading,
warmup, thread creation, and packed-layout validation are outside the measured
region. Raw measurements are written to
`benchmarks/pim_concurrency/results.csv`.
