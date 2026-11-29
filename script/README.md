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
script/impress.py plot <figure>|all                # paper plots and tables (below)
script/impress.py test                              # C++ correctness tests
script/impress.py results [experiment]
```

Every command takes `--help`; arguments after a bare `--` go to the figure
script. Plots and tables are written to `results/plots/`.

`run search` starts and stops the server on this machine itself; the server
reads the encrypted database file directly.

## Paper runs

The experiments behind the paper figures, as `script/impress.py run ...`
commands in three scripts (`script/paper/`). Each runs for hours and uses
netem on loopback and/or the DPUs, so run one at a time, alone on the machine,
detached so it survives the terminal:
`setsid -f nohup script/paper/<name>.sh > results/data/<name>.log 2>&1 < /dev/null`.

| Script | Runs | Figures and tables |
|---|---|---|
| `impress.sh` | PIM kernel micro-benchmarks, every IMPRESS search (PIM and CPU_FFLAS): kernel comparison, end-to-end, CPU threads, quality-latency sweep | figure7, figure8, figure9, figure10, figure12, summary-table |
| `baselines.sh` | Compass ef sweeps (incl. the retuned operating points) and HE-cluster | figure12, summary-table |
| `extras.sh` | one-time setup cost (3 datasets + DEEP1B-100M) | setup-table |

Then `script/impress.py plot all`, and commit the new figures.

## Where things go

- **PIM kernel data:** `run pim-kernels` writes `kernels.csv` to
  `results/data/pim-kernels/<run-id>/`: Answer time per prime x DPU
  count x kernel build on one fixed IVF matrix shape. `figure9` (b) reads
  the newest run labelled `primes` (with `--cpu`), `figure10` those labelled
  `dpus` and `tasklets`.
- **Server CPU threads:** `run search` uses 32 OpenMP threads unless
  `--server-threads` says otherwise; `figure8` reads search runs
  labelled `cputhreads-t<N>`.
- **Experiment results:** `results/data/<experiment>/<run-id>/`
  with `client.csv`/`server.csv`, logs, and a `manifest.json` (git commit,
  arguments, environment, binary sha256, status); `latest` points at the
  newest successful run. `results/data/datasets.json` holds encrypted
  state sizes and Compass / HE-cluster settings, refreshed by the plots from
  `datasets/`. The folder is not in git. Keep only the runs the figures use:
  the plots take the newest run per label.
- **Paper figures:** `results/plots/` (tracked):

| Figure | Script | Output | Data |
|---|---|---|---|
| `figure2` | `plots/figure2.py` | `figure2.pdf` | `run roofline --label paper` |
| `figure7` | `plots/figure7.py` | `figure7.pdf` | `run search` (e2e-p<prime>*) |
| `figure8` | `plots/figure8.py` | `figure8.pdf` | `run search` (cputhreads-t<N>) |
| `figure9` | `plots/figure9.py` | `figure9.pdf` | `run search` (emvp-comp-q10*, e2e-p65537-*) + `run pim-kernels --label primes --cpu` |
| `figure10` | `plots/figure10.py` | `figure10.pdf` | `run pim-kernels --label dpus/tasklets` |
| `figure11` | `plots/figure11.py` | `figure11.pdf` | `run quality --label paper` |
| `figure12` | `plots/figure12.py` | `figure12.pdf` | `run quality --label paper`, `run search` (qsweep-*), `run baselines` |
| `summary-table` | `plots/summary_table.py` | `summary_table.csv` | `run quality --label paper`, `run search` (qsweep-*, cpu-*), `run baselines`, `datasets.json` |
| `setup-table` | `plots/setup_table.py` | `setup_table.csv` | `run setup` |

- **Concept diagrams** (no data) are not in this repository: they live in the
  sibling `IMPRESS_figures` folder (`IMPRESS_figures/plot.py all`), which
  imports `script/plots/style.py` from here.
