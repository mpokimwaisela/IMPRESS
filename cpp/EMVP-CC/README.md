# EMVP-CC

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

`EMVP-CC` now includes the same parameter derivation logic as Go `utils.Prms`:

- `Prms(sec, f, ll)` in [utils.h](/home/ubuntu/mpoki/EMVP-CC/include/emvp_cc/utils.h)
- `GetSlsnParams(sec, f, ll, m)` returning `{n,m,l,k,s,b}`

`main.cpp` uses `GetSlsnParams(...)` instead of hardcoded `(n,m,l,k,s,b)`.

## Build

```bash
cd EMVP-CC
cmake -S . -B build
cmake --build build -j
```

## Run

```bash
./build/slsn_mvp_demo
```

The demo exits with code `0` only when decoded output matches direct cleartext MVP.

## Test

```bash
cd EMVP-CC/build
ctest --output-on-failure
```

Manual correctness binary:

```bash
./slsn_mvp_correctness
```
