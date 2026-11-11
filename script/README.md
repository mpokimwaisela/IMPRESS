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
                             [--n-probe 1,2,4,8,16] [--repeats N] [--index ogp|ivf]
                             [--pim-kernel dpu_gemv_fermat16,dpu_gemv_p24,...] [--build fflas]
script/impress.py run pim-kernels [--primes ...] [--dpus 128,256,0] [--kernels ...] [--label L]
script/impress.py serve --backend cpu|pim          # server for a remote `run search --host <ip>`
script/impress.py plot kernel-speedup|prime-tradeoff|end-to-end|dpu-tasklet-scaling|cpu-thread-scaling|roofline|mrr-vs-latency|all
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

- **PIM kernel data:** `run pim-kernels` writes `kernels.csv` to
  `benchmarks/results/pim-kernels/<run-id>/`: Answer time per prime x DPU
  count x kernel build on one fixed IVF matrix shape. `prime-tradeoff` reads
  the newest run labelled `primes`, `dpu-tasklet-scaling` those labelled
  `dpus` and `tasklets`.
- **Server CPU threads:** `run search` uses 16 OpenMP threads unless
  `--server-threads` says otherwise; `cpu-thread-scaling` reads search runs
  labelled `cputhreads-t<N>`.
- **Search and test results:** `benchmarks/results/<experiment>/<run-id>/`
  with `client.csv`/`server.csv`, logs, and a `manifest.json` (git commit,
  arguments, environment, binary sha256, status); `latest` points at the
  newest successful run. Not tracked by git.
- **Paper data:** `benchmarks/results/old_data/*.csv` (tracked) for the first four figures.
- **Paper figures:** `benchmarks/plots/` (tracked):

| Figure | Script | Output | Data |
|---|---|---|---|
| `kernel-speedup` | `plots/kernel_speedup.py` | `kernel_speedup.{pdf,png}` | `run search` (emvp-comp-q10*) |
| `prime-tradeoff` | `plots/prime_tradeoff.py` | `prime_tradeoff.{pdf,png}` | `run pim-kernels --label primes` |
| `end-to-end` | `plots/end_to_end.py` | `end_to_end.{pdf,png}` | `run search` (e2e-p<prime>*) |
| `dpu-tasklet-scaling` | `plots/dpu_tasklet_scaling.py` | `dpu_tasklet_scaling.{pdf,png}` | `run pim-kernels --label dpus/tasklets` |
| `cpu-thread-scaling` | `plots/cpu_thread_scaling.py` | `cpu_thread_scaling.{pdf,png}` | `run search` (cputhreads-t<N>) |
| `roofline` | `plots/roofline.py` | `execution_roofline.{pdf,png}` | `old_data/roofline.csv` |
| `mrr-vs-latency` | `plots/mrr_vs_latency.py` | `mrr_vs_latency.{pdf,png}` | `old_data/mrr_vs_latency.csv` |
| `params-table` | `plots/params_table.py` | `params_{table,emvp,system,full}.{csv,tex}` | index `meta.json`, Compass / HE-cluster configs |

Editable copies of the concept diagrams (`impress_workflow`, `pim_scoring`,
`pim_architecture`, `bin_layout`, `encrypted_bin_layout`, `ann_overview`):
`python script/plots/to_drawio.py [names]` writes `benchmarks/plots/<name>.drawio`
with native draw.io shapes, connectors, hatch fills and HTML labels (1 unit = 1 pt).
Edits made in draw.io are not read back; re-running overwrites the `.drawio` files.
