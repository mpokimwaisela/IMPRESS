# Scripts

```
script/
├── impress.py     build, prepare datasets, run search, plot, test
├── impress/       its implementation
└── plots/         the paper figures
```

## Commands

```sh
script/impress.py build [default|bench|fflas|gp-ann]   # CMake variants under build/
script/impress.py prepare indexes|states|all [--datasets tripclick,ms_marco] [--force]
script/impress.py run search [--backend cpu|pim|both] [--datasets ...] [--queries N]
                             [--n-probe 1,2,4,8,16] [--repeats N]
script/impress.py run pim-eval [--dpu-counts 64,128,256,509] [--tasklets 1,2,4,8,12,16]
script/impress.py run cpu-threads [--db-gibs 1,5,10] [--threads 1,2,4,8,16,32,64]
script/impress.py serve --backend cpu|pim          # server for a remote `run search --host <ip>`
script/impress.py plot roofline|speedup-breakdown|emvp-comp|mrr-vs-latency|dpu-tasklet-scaling|cpu-threads-vs-pim|all
script/impress.py test                              # C++ correctness tests
script/impress.py results [experiment]
```

Every command takes `--help`; arguments after a bare `--` go to the figure
script. All figures are written to `benchmarks/plots/` and nowhere else.

**Search across two machines.** On the server machine run
`script/impress.py serve --backend pim --datasets tripclick`, then on the
client machine `script/impress.py run search --host <server-ip> --datasets tripclick`.
Without `--host`, `run search` starts and stops a local server itself.

## Where things go

- **PIM scaling data:** `run pim-eval` writes `scaling.json` and
  `tasklet.json` to `benchmarks/results/pim-eval/<run-id>/` (tracked);
  `plot dpu-tasklet-scaling` reads `benchmarks/results/pim-eval/latest`.
- **CPU thread scaling vs PIM:** `run cpu-threads` writes `cpu_t<N>.json` and
  `pim.json` to `benchmarks/results/cpu-threads/<run-id>/` (tracked);
  `plot cpu-threads-vs-pim` reads its `latest`.
- **Search and test results:** `benchmarks/results/<experiment>/<run-id>/`
  with `client.csv`/`server.csv`, logs, and a `manifest.json` (git commit,
  arguments, environment, binary sha256, status); `latest` points at the
  newest successful run. Not tracked by git.
- **Paper data:** `benchmarks/results/old_data/*.csv` (tracked) for the first four figures.
- **Paper figures:** `benchmarks/plots/` (tracked):

| Figure | Script | Output |
|---|---|---|
| `roofline` | `plots/roofline.py` | `combined_execution_roofline.{pdf,png}` |
| `speedup-breakdown` | `plots/speedup_breakdown.py` | `deep1b_speedup_breakdown.{pdf,png}` |
| `emvp-comp` | `plots/emvp_comp.py` | `emvp_comp.{pdf,png}` |
| `mrr-vs-latency` | `plots/mrr_vs_latency.py` | `mrr_vs_latency.{pdf,png}` |
| `dpu-tasklet-scaling` | `plots/pim_evaluation.py` | `pim_evaluation.{pdf,png}` |
| `cpu-threads-vs-pim` | `plots/cpu_threads_vs_pim.py` | `cpu_threads_vs_pim.{pdf,png}` |
