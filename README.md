# IMPRESS

## Build

```sh
git clone --recursive <repo>     # or, in an existing clone: make submodules
make                             # client/server/tools -> build/
make fflas                       # same, with the fflas-ffpack MatVec baseline -> build/fflas
make gp-ann                      # BuildGPIndex (L2 + MIPS) -> build/gp-ann/{l2,mips}
make bench                       # benchmarks + PIM experiments -> build/bench
```

Experiments, figures and tests run through `script/impress.py`; see
[script/README.md](script/README.md).

- `make fflas` needs the system `fflas-ffpack` and `givaro` packages
  (`apt install fflas-ffpack libgivaro-dev`).
- `third_party/gp-ann/` holds IMPRESS's index builder (`build_gp_index.cpp`
  + `CMakeLists.txt`); `third_party/gp-ann/upstream` is the unmodified
  [gp-ann](https://github.com/larsgottesbueren/gp-ann) submodule it compiles
  against.
  `script/impress.py prepare indexes` builds it automatically if it is missing.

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

The partitioning parameters below report the GP-ANN/OGP requested partition
count, the actual number of OGP partitions stored in the `.clusters` artifact,
and the number of partition representatives, i.e. HNSW routing points,
extracted for shard routing.

| Dataset | Documents | Dimension `D` | OGP requested `k` | OGP partitions | Partition representatives | `M_max` | EMVP chunk `B` | Chunks | Server payload `m x n` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| DEEP1B-10M | 10000000 | 96 | 488 | 512 | 51307 | 21516 | 512 | 1 | 21516 x 62464 |
| MS MARCO | 8841823 | 384 | 122 | 128 | 52808 | 76097 | 128 | 1 | 76097 x 62464 |
| TripClick | 1523871 | 768 | 61 | 64 | 50781 | 26230 | 64 | 1 | 26230 x 62464 |
