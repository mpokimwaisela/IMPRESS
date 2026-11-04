# Paper data

Measurements behind the paper figures (`script/impress.py plot ...`).

| File | Figure |
|---|---|
| `roofline.csv` | `roofline` |
| `latency_vs_docs_client.csv`, `latency_vs_docs_server.csv` | `speedup-breakdown` |
| `emvp_comp.csv` | `emvp-comp` |
| `mrr_vs_latency.csv` | `mrr-vs-latency` |

## DEEP1B speedup breakdown (`latency_vs_docs_*.csv`)

Recorded on 2026-06-09 with the client on a different machine (different
CPU) from the PIM server, connected over the network. These are the numbers
the paper reports.

A re-run on 2026-11-04 with client and server both on the PIM server
(muveran, Xeon Silver 4216) is kept for comparison in
`benchmarks/results/search/20261104T034051Z-deep1b-breakdown/` (not tracked).
There, query preparation (encrypted query construction) is slower
(~22 ms at 1M vs 8 ms here) and communication is near zero, because the
client runs on the server's CPU; EMVP Answer times and MRR@10 agree.
Plot it with:

    script/impress.py plot speedup-breakdown -- --run benchmarks/results/search/20261104T034051Z-deep1b-breakdown

which writes `benchmarks/plots/deep1b_speedup_breakdown_<run>.{pdf,png}`
next to the paper figure.
