# Paper data

Measurements behind the paper figures (`script/impress.py plot ...`).

| File | Figure |
|---|---|
| `roofline.csv` | `roofline` |
| `mrr_vs_latency.csv` | `mrr-vs-latency` |

`latency_vs_docs_client.csv`, `latency_vs_docs_server.csv` (DEEP1B speedup
breakdown, OGP index) and `emvp_comp.csv` back the previous paper version's
figures. Their figures were replaced by `end-to-end` and `kernel-speedup`,
which read new IVF runs (see script/README.md); the files are kept as the
record of those numbers. `latency_vs_docs_*` was recorded on 2026-06-09 with
the client on a different machine from the PIM server, over the network.
