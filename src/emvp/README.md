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
cd /home/ubuntu/mpoki/IMPRESS
ctest --test-dir build --output-on-failure
```

Manual correctness binary:

```bash
./build/emvp/slsn_mvp_correctness
```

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
