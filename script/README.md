# Scripts

Everything runs through one command, `script/impress.py` (Python 3, stdlib
only; figures need matplotlib/numpy/pandas).

```
script/
├── impress.py            entry point
├── impress/              build variants, run records, experiments
├── plots/                one script per figure (read results, write figures)
└── diagnostics/pim/      one-off PIM kernel investigations (see its README)
```

## Commands

```sh
script/impress.py build [default|bench|fflas|gp-ann]   # CMake variants under build/
script/impress.py prepare indexes|states|all [--datasets tripclick,ms_marco] [--force]

script/impress.py run search        [--backend cpu|pim|both] [--datasets ...] [--queries N]
                                    [--n-probe 1,2,4,8,16] [--repeats N]
script/impress.py run pim-eval      [--groups scaling,tasklet,prime] [--dpu-counts ...]
script/impress.py run concurrency   [--components cpu,pim] [--db-gibs 1,5,10,15,20]
script/impress.py run approximation [--datasets ...] [--queries N] [--probes ...]
script/impress.py run pim-batch     [--kernel batch|qps] [--batch-sizes ...] [-- extra args]

script/impress.py plot <figure>... [--run latest|<run-id>|<dir>] [-- extra args]
script/impress.py plot all
script/impress.py test [core] [pim-batch] [pim-batch-qps]
script/impress.py results [experiment]
```

Every command takes `--help`. Arguments after a bare `--` go to the
underlying figure script or benchmark binary.

**Search across two machines.** On the server machine run
`script/impress.py serve --backend pim --datasets tripclick`, then on the
client machine `script/impress.py run search --host <server-ip> --datasets tripclick`.
Without `--host`, `run search` starts and stops a local server itself.

## Where things go

- **Results:** `benchmarks/results/<experiment>/<run-id>/`, with a
  `manifest.json` recording the git commit and dirty state, command line,
  parameters, host, relevant environment variables, the sha256 of every binary
  used, and the run status. `benchmarks/results/<experiment>/latest` points at
  the newest successful run. `legacy*` runs hold data from the earlier shell
  runners; `old_data/` holds the hand-collected paper data.
- **Figures:** `benchmarks/plots/`. `plot` reads the `latest` run unless
  `--run` names another.
- **Builds:** `build/` (client/server), `build/bench` (benchmarks and PIM
  experiments), `build/fflas`, and `build/gp-ann/{l2,mips}`. Benchmarks never
  reconfigure the production `build/`.

## Figures

| Figure | Reads |
|---|---|
| `pim-eval` | `run pim-eval` |
| `db-scaling`, `concurrency`, `pim-batch-cpu` | `run concurrency` |
| `approximation` | `run approximation` |
| `ms-marco-mrr-latency` | `run approximation` + `run search` (ms_marco, several `--n-probe`) |
| `comp-gpu`, `emvp-comp`, `latency-vs-docs`, `mrr-vs-latency`, `roofline` | `benchmarks/results/old_data/` |
