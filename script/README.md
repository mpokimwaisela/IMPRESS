# Scripts

```
script/
├── impress.py     build, prepare datasets, run search, plot, test
├── impress/       its implementation
└── plots/         the paper figures
```

## Commands

```sh
script/impress.py build [default|bench|fflas]          # CMake variants under build/
script/impress.py prepare ivf|states|compass|all [--datasets tripclick,ms_marco] [--force]
script/impress.py run search [--backend cpu|pim|both] [--datasets ...] [--queries N]
                             [--prime 65537] [--chunks C] [--repeats N]
                             [--pim-kernel dpu_gemv_fermat16,dpu_gemv_p24,...] [--build fflas]
script/impress.py run pim-kernels [--primes ...] [--dpus 128,256,0] [--kernels ...] [--label L]
script/impress.py serve --backend cpu|pim          # server for a remote `run search --host <ip>`
script/impress.py plot <figure>|all                # paper plots, tables and diagrams (below)
script/impress.py test                              # C++ correctness tests
script/impress.py results [experiment]
```

Every command takes `--help`; arguments after a bare `--` go to the figure
script. Plots and tables are written to `benchmarks/plots/`, concept diagrams
to `benchmarks/figures/`.

**Search across two machines.** On the server machine run
`script/impress.py serve --backend pim --datasets tripclick`, then on the
client machine `script/impress.py run search --host <server-ip> --datasets tripclick`.
Without `--host`, `run search` starts and stops a local server itself.

## Paper runs

The experiments behind the paper figures, as `script/impress.py run ...`
commands in three scripts (`script/paper/`). Each runs for hours and uses
netem on loopback and/or the DPUs, so run one at a time, alone on the machine,
detached so it survives the terminal:
`setsid -f nohup script/paper/<name>.sh > benchmarks/results/<name>.log 2>&1 < /dev/null`.

| Script | Runs | Figures and tables |
|---|---|---|
| `impress.sh` | PIM kernel micro-benchmarks, every IMPRESS search (PIM and CPU_FFLAS): kernel comparison, end-to-end, CPU threads, quality-latency sweep | kernel-speedup, end-to-end, dpu-tasklet-scaling, cpu-thread-scaling, quality-latency, summary-table |
| `baselines.sh` | Compass ef sweeps (incl. the retuned operating points) and HE-cluster | quality-latency, summary-table |
| `extras.sh` | one-time setup cost (3 datasets + DEEP1B-100M), throughput on DEEP1B-10M | setup-table, throughput |

Then `script/impress.py plot all`, and commit the new result CSVs.

## Where things go

- **PIM kernel data:** `run pim-kernels` writes `kernels.csv` to
  `benchmarks/results/pim-kernels/<run-id>/`: Answer time per prime x DPU
  count x kernel build on one fixed IVF matrix shape. `kernel-speedup` (b) reads
  the newest run labelled `primes` (with `--cpu`), `dpu-tasklet-scaling` those labelled
  `dpus` and `tasklets`.
- **Server CPU threads:** `run search` uses 16 OpenMP threads unless
  `--server-threads` says otherwise; `cpu-thread-scaling` reads search runs
  labelled `cputhreads-t<N>`.
- **Experiment results:** `benchmarks/results/<experiment>/<run-id>/`
  with `client.csv`/`server.csv`, logs, and a `manifest.json` (git commit,
  arguments, environment, binary sha256, status); `latest` points at the
  newest successful run. Git tracks only the CSVs (not logs or manifests),
  plus `benchmarks/results/datasets.json` (encrypted state sizes, Compass /
  HE-cluster settings and state sizes; the plots refresh it from `datasets/`
  when present), so a fresh clone can redraw every figure. Keep only the runs
  the figures use: delete test and superseded runs before committing.
- **Paper figures:** `benchmarks/plots/` (tracked):

| Figure | Script | Output | Data |
|---|---|---|---|
| `kernel-speedup` | `plots/kernel_speedup.py` | `kernel_speedup.{pdf,png}` | `run search` (emvp-comp-q10*, e2e-p65537-*) + `run pim-kernels --label primes --cpu` |
| `end-to-end` | `plots/end_to_end.py` | `end_to_end.{pdf,png}` | `run search` (e2e-p<prime>*) |
| `dpu-tasklet-scaling` | `plots/dpu_tasklet_scaling.py` | `dpu_tasklet_scaling.{pdf,png}` | `run pim-kernels --label dpus/tasklets` |
| `cpu-thread-scaling` | `plots/cpu_thread_scaling.py` | `cpu_thread_scaling.{pdf,png}` | `run search` (cputhreads-t<N>) |
| `throughput` | `plots/throughput.py` | `throughput.{pdf,png}` | `run throughput` (DEEP1B-10M) |
| `setup-table` | `plots/setup_table.py` | `setup_table.{csv,tex}` | `run setup` |
| `quality-latency` | `plots/quality_latency.py` | `quality_latency.{pdf,png}` | `run quality --label paper`, `run search` (qsweep-*), `run baselines` |
| `recall-breakdown` | `plots/recall_breakdown.py` | `recall_breakdown.{pdf,png}` | `run quality --label paper` |
| `summary-table` | `plots/summary_table.py` | `summary_table.{csv,tex}` | `run quality --label paper`, `run search` (qsweep-*, cpu-*), `run baselines`, `datasets.json` |
| `roofline` | `plots/roofline.py` | `execution_roofline.{pdf,png}` | `run roofline --label paper` |

- **Concept diagrams:** `script/figures/` -> `benchmarks/figures/` (tracked; no
  data): `ann-overview`, `pim-architecture`, `bin-layout`, `encrypted-bin-layout`,
  `impress-workflow`, `pim-scoring` (`plot <name>`). They share `script/plots/style.py`.

Editable copies of the concept diagrams:
`python script/figures/to_drawio.py [names]` writes `benchmarks/figures/<name>.drawio`
with native draw.io shapes, connectors, hatch fills and HTML labels (1 unit = 1 pt).
Edits made in draw.io are not read back; re-running overwrites the `.drawio` files.
