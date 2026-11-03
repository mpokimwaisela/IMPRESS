# Scripts

```
script/
├── impress.py     build, prepare datasets, run search, plot, test
├── impress/       its implementation
└── plots/         the four paper figures
```

## Commands

```sh
script/impress.py build [default|bench|fflas|gp-ann]   # CMake variants under build/
script/impress.py prepare indexes|states|all [--datasets tripclick,ms_marco] [--force]
script/impress.py run search [--backend cpu|pim|both] [--datasets ...] [--queries N]
                             [--n-probe 1,2,4,8,16] [--repeats N]
script/impress.py serve --backend cpu|pim          # server for a remote `run search --host <ip>`
script/impress.py plot roofline|speedup-breakdown|emvp-comp|mrr-vs-latency|all
script/impress.py test                              # C++ correctness tests
script/impress.py results [experiment]
```

Every command takes `--help`; arguments after a bare `--` go to the figure
script.

**Search across two machines.** On the server machine run
`script/impress.py serve --backend pim --datasets tripclick`, then on the
client machine `script/impress.py run search --host <server-ip> --datasets tripclick`.
Without `--host`, `run search` starts and stops a local server itself.

## Where things go

- **Search and test results:** `benchmarks/results/<experiment>/<run-id>/`
  with `client.csv`/`server.csv`, logs, and a `manifest.json` (git commit,
  arguments, environment, binary sha256, status); `latest` points at the
  newest successful run. Not tracked by git.
- **Paper data:** `benchmarks/results/old_data/*.csv` (tracked).
- **Paper figures:** `benchmarks/plots/` (tracked):

| Figure | Script | Output |
|---|---|---|
| `roofline` | `plots/roofline.py` | `combined_execution_roofline.{pdf,png}` |
| `speedup-breakdown` | `plots/speedup_breakdown.py` | `deep1b_speedup_breakdown.{pdf,png}` |
| `emvp-comp` | `plots/emvp_comp.py` | `emvp_comp.{pdf,png}` |
| `mrr-vs-latency` | `plots/mrr_vs_latency.py` | `mrr_vs_latency.{pdf,png}` |
