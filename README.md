# IMPRESS

## Build

```sh
git clone --recursive <repo>     # or, in an existing clone: make submodules
make                             # client/server/tools -> build/
make fflas                       # same, with the fflas-ffpack MatVec baseline -> build/fflas
make bench                       # benchmarks + PIM experiments -> build/bench
```

Experiments, figures and tests run through `script/impress.py`; see
[script/README.md](script/README.md).

- `make fflas` needs the system `fflas-ffpack` and `givaro` packages
  (`apt install fflas-ffpack libgivaro-dev`).
- `make compass` builds the Compass and HE-cluster baselines from the
  `third_party/compass/upstream` submodule plus `third_party/compass/patches`.

## Evaluation Parameters

The IMPRESS evaluation uses the chunked EMVP construction at 128-bit security
with expansion factor `f = 1.25` and prime `p = 65537`.  For each dataset, the
chunk-local EMVP parameters are derived as
`GetSlsnParams(128, 1.25, B * D, M_max)`.  The selected chunk size `B` makes
`B * D = 49152`, so all three datasets use the same chunk-local EMVP tuple:

| EMVP parameter | Value |
| --- | ---: |
| `l` | 49152 |
| crypto `k` | 13312 |
| `n = l + k` | 62464 |
| `s` | 61 |
| `b` | 1024 |

The index is IVF: K ≈ √N balanced k-means clusters, placed into chunks of `B`
clusters, with a sub-centroid router on the client (`script/impress/ivf_index.py`,
`script/impress.py prepare ivf`). The per-dataset index and EMVP parameters are
generated from the prepared indexes by `script/impress.py plot params-table`
(`benchmarks/plots/params_*.tex`).
