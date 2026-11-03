# EMVP

Pure C++ implementation of the SLSN MVP pipeline from `EMVP`.

## What's Included

- Full end-to-end SLSN flow in C++:
  - `RingSlsnMVP` (client side, NTT evaluation code): `KeyGen`,
    `EncodeWithTdmSliceInto`, `Query`, `Decode`
  - `SlsnMVP` (server side): blocked mod-p `Answer` and `Decode`
- Native kernels adapted from `EMVP`:
  - field SIMD ops (`src/internal/fields.*`)
  - NTT/convolution (`src/internal/NTT.*`)
  - blocked matrix/vector products (`src/mvp/mvp.*`)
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

`BUILD_BENCHMARKS` and `BUILD_EXPERIMENTS` default to `OFF`. The default
configuration builds the library, search tools, demo, correctness tests, and
default DPU kernels when PIM is enabled. Enable `BUILD_BENCHMARKS` to fetch
Google Benchmark and build the benchmark executable and tasklet-sweep kernels:

```bash
cmake -S src -B build -DBUILD_BENCHMARKS=ON
cmake --build build -j --target slsn_mvp_bench
```

`-DBUILD_EXPERIMENTS=ON` exposes the standalone concurrency and batch experiment
targets, which are built explicitly. The benchmark and experiment scripts
enable their required options automatically. CMake remembers these options in
an existing build directory; set them to `OFF` again to restore the default
target set.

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

With the UPMEM SDK and four available DPUs, run the RNS regression test:

```bash
cmake --build build -j --target rns_correctness_test
./build/emvp/rns_correctness_test
```

It compares RNS output against an independent scalar reference at block widths
260 through 269 and 1024, including all-254 inputs that exercise the 24-bit
reduction boundary. An optional positional argument selects a different
`dpu_gemv_rns` binary.

## Benchmarks and Plots

The benchmark binary includes publication-oriented families for:

- CPU vs PIM `Answer` across DB sizes
- online `Query` / `Answer` / `Decode` breakdown
- CPU-thread and DPU-count scaling

Run the PIM scaling, tasklet, and prime sweeps with:

```bash
script/impress.py run pim-eval
script/impress.py plot pim-eval
```

Results go to `benchmarks/results/pim-eval/<run>/` and figures to
`benchmarks/plots/pim/` (see `script/README.md`).

For a custom database-size sweep, run the benchmark binary directly after
building it (`script/impress.py build bench`):

```bash
OMP_NUM_THREADS=32 \
EMVP_BENCH_DB_GIBS=1,5,10,15,20,25 \
EMVP_BENCH_SIZE_DPUS=0 \
./build/bench/emvp/slsn_mvp_bench \
  --benchmark_filter='^BM_(AnswerDbPreset|PimAnswerDbPreset(Rns)?)/'
```

Notes:

- `EMVP_BENCH_SIZE_DPUS=0` means "use all available DPUs".
- Large DB points can be skipped on PIM if the encoded matrix does not fit in MRAM for the requested DPU count.

### Concurrent in-process CPU `Answer`

This benchmark excludes networking, query construction, and decoding. It
shares one encoded matrix and runs simultaneous `SlsnMVP::Answer` calls, with a
distinct query vector and an independent OpenMP team for each call:

```bash
script/impress.py run concurrency --components cpu --db-gibs 1
```

The default concurrency sweep is `1,2,4,8,16,32,64`. To evaluate every integer
from 1 through 64, pass `--concurrency "$(seq -s, 1 64)"`.

The result is written to `benchmarks/results/concurrency/<run>/cpu/db_1_gib.json`. The
`items_per_second` field is aggregate throughput; `mean_query_ms` is the mean
latency of an individual concurrent `Answer` call.

### Standalone PIM serialization and pipeline experiment

The PIM concurrency harness is a separate, opt-in executable. It does not
change the search server, protocol, `PimContext`, or existing benchmark
families:

```bash
script/impress.py run concurrency --components pim --db-gibs 1 --pim-requests 128
```

It compares two modes over concurrency `1,2,4,8,16,32,64`:

- `serialized`: concurrent callers queue behind one complete `PimContext::Answer`.
- `pipeline`: one device worker runs `AnswerPacked` while a separate host worker
  unpacks the preceding result.

Both modes use one host OpenMP thread and one shared DPU set. Matrix loading,
warmup, thread creation, and packed-layout validation are outside the measured
region. Raw measurements are written to
`benchmarks/results/concurrency/<run>/pim/db_1_gib.csv`.
