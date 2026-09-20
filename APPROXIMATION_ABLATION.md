# Retrieval approximation ablation

This evaluation separates the retrieval effects of cluster pruning, HNSW
routing, finite-field quantization, and RNS execution. By default, the runner
evaluates 1,000 DEEP1B queries and every MS MARCO and TripClick query. It uses
identical queries at every stage and applies 1,000 paired bootstrap repetitions
for the plotted 95% confidence intervals.

The evaluated index configurations match the paper configuration: 512 shards
for DEEP1B-10M, 128 shards for MS MARCO, and 64 shards for TripClick. The
routing sweep uses `n_probe = 1, 2, 4, 8, 16`; the decomposition below reports
the deployed `n_probe = 1` point.

| Dataset | Stage | Candidates | Recall@10 | MRR@10 | Top-10 agreement with routed FP32 |
| --- | --- | ---: | ---: | ---: | ---: |
| DEEP1B-10M | Exhaustive FP32 | 10,000,000 | 0.9990 | 0.9990 | — |
|  | Exact routing + FP32 | 21,472 | 0.9744 | 0.9980 | — |
|  | HNSW routing + FP32 | 21,472 | 0.9744 | 0.9980 | 1.0000 routing agreement |
|  | HNSW + safe quantization (`S=176`) | 21,472 | 0.9724 | 0.9970 | 0.9381 |
| MS MARCO | Exhaustive FP32 | 8,841,823 | 0.6610 | 0.3850 | — |
|  | Exact routing + FP32 | 75,824 | 0.4540 | 0.2741 | — |
|  | HNSW routing + FP32 | 75,827 | 0.4540 | 0.2744 | 0.9820 routing agreement |
|  | HNSW + safe quantization (`S=171`) | 75,827 | 0.4540 | 0.2758 | 0.9544 |
| TripClick | Exhaustive FP32 | 1,523,871 | 0.1863 | 0.3170 | — |
|  | Exact routing + FP32 | 26,218 | 0.1814 | 0.3115 | — |
|  | HNSW routing + FP32 | 26,218 | 0.1806 | 0.3105 | 0.9990 routing agreement |
|  | HNSW + safe quantization (`S=167`) | 26,218 | 0.1819 | 0.3140 | 0.9286 |

These results show that candidate pruning is the dominant accuracy/cost
trade-off, particularly on MS MARCO. HNSW closely follows exhaustive search of
all routing representatives: its mean shard-set agreement at `n_probe = 1` is
100.0%, 98.2%, and 99.9% on the three datasets. At the safe quantization scale,
the absolute aggregate change relative to routed FP32 is at most 0.0036 in
Recall@10 or MRR@10.

RNS is validated separately against the native Fermat-field PIM kernel using
the paper's `p=65537`, `b=1024`, and 62,464-column configuration. Across
624,640 returned field values, it produces zero mismatches, zero maximum
absolute difference, and identical top-10 results for all ten test queries.

## Reproduction

```bash
cmake -S src -B build -DENABLE_PIM=ON
cmake --build build --target eval_approximations rns_equivalence -j16
./script/run_approximation_ablation.sh
```

Set `MAX_QUERIES=N` to override all three query limits, or set
`DEEP1B_QUERIES`, `MS_MARCO_QUERIES`, and `TRIPCLICK_QUERIES` independently.
A value of zero selects every available query. Raw per-query CSV files are
written under `benchmarks/approximation/`.
Publication-ready PDF and PNG figures, aggregate confidence-interval data, and
the RNS equivalence result are written under
`benchmarks/plots/approximations/`.
