# IMPreSS: In-Memory Private Nearest Neighbor Search

IMPreSS is a system that performs approximate nearest-neighbor (ANN) search with an encrypted
matrix-vector product (EMVP) and runs it on UPMEM processing-in-memory (PIM).

## Layout

- `src/emvp/`: EMVP core and CPU baseline; `src/emvp/pim/`: PIM host code and DPU kernels.
- `src/search/`: search client and server.
- `scripts/driver.py`: builds, prepares datasets, runs the experiments and draws the figures.
- `scripts/figures/`: figure and table scripts; `scripts/datasets/`: dataset scripts.
- `results/data/`: experiment runs (not in git); `results/figures/`: figures and tables.
- `third_party/compass/`: Compass and HE-cluster baselines (submodule + patches).

## For Artifact Reviewers

We provide a server with UPMEM PIM, with everything built and the datasets
prepared. Email your SSH public key to **mpoki.mwaisela@unine.ch** with the
subject **"IMPRESS Artifact Evaluation - SSH Key"**. The machine is shared, so please coordinate time slots among reviewers. Once logged in,
go to [Running the Experiments](#running-the-experiments).

## Setup

Requirements: Ubuntu 22.04 (GCC 11.4, CMake 3.22), UPMEM DPU SDK 2025.1.0, and
passwordless `sudo` (for `tc netem` and dropping the page cache).

### 1. Install prerequisites

Install the system compilers and libraries, including FFLAS-FFPACK and its
Givaro dependency:

```sh
sudo apt update
sudo apt install build-essential cmake git python3 python3-pip python3-venv \
     numactl rsync patch libopenblas-dev libblas-dev liblapack-dev libssl-dev \
     fflas-ffpack libgivaro-dev
```

For PIM builds, install the UPMEM DPU SDK 2025.1.0 and ensure that
`pkg-config dpu` and `dpu-upmem-dpurte-clang` are available on `PATH`:

```sh
pkg-config --modversion dpu
dpu-upmem-dpurte-clang --version
```

Both checks must succeed before configuring the PIM build. Without the SDK,
CMake builds the CPU and host code but disables PIM.

### 2. Create the Python environment and install tools

Clone the repository, create a virtual environment, and install the Python
packages used for datasets, preparation, plotting, and baselines:

```sh
git clone https://github.com/mpokimwaisela/IMPRESS.git
cd IMPRESS
python3 -m venv .venv
. .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install numpy scipy pandas matplotlib faiss-cpu scikit-learn \
                     tqdm requests torch sentence-transformers transformers \
                     datasets ir_datasets
```

Keep this environment activated for the remaining setup commands.

### 3. Fetch the submodules

IMPRESS uses Compass as a submodule; the recursive update also fetches Compass
dependencies including SEAL and FAISS:

```sh
make submodules
git submodule status
```

### 4. Compile IMPRESS

```sh
make           # everything into build/: client, server, CPU baseline, tests,
               # and the DPU kernels with their tasklet-sweep builds
make compass   # Compass and HE-cluster baselines into build/compass/
```

CMake detects the UPMEM SDK automatically; without it, PIM is disabled.

### 5. Prepare datasets

Datasets are written to `datasets/`. TripClick also requires the benchmark TSV
files supplied by the TripClick authors in
`datasets/tripclick/benchmark_tsv/`.

```sh
python scripts/datasets/deep1b.py all --subsets 1M,10M,20M,50M,100M
python scripts/datasets/msmarco.py all && python scripts/datasets/msmarco.py tune --out-dir datasets/ms_marco
python scripts/datasets/tripclick.py all && python scripts/datasets/tripclick.py tune
scripts/driver.py paper indexes    # the paper's IVF indexes, encrypted states, Compass inputs
scripts/driver.py test             # correctness tests; each prints [pass]
```

## Running the Experiments

All experiments run through `scripts/driver.py paper <group>`, which runs the
paper's experiments in order with the paper's parameters. Each group takes
hours and uses the DPUs and/or the network emulation on loopback, so run one
group at a time on an otherwise idle machine.

| Group | What it runs | Results used by |
|---|---|---|
| `indexes` | IVF indexes, encrypted states, Compass inputs (part of the setup above) | all runs below |
| `impress` | CPU roofline, PIM kernel micro-benchmarks, every IMPreSS search on PIM and CPU | Figures 2, 7–10, 12, summary table |
| `baselines` | Compass and HE-cluster | Figure 12, summary table |
| `setup` | one-time setup cost per dataset (about 2 hours, mostly k-means at 100M) | setup table |
| `all` | `impress`, `baselines`, then `setup` | |

**1. Run** the groups one after another:

```sh
scripts/driver.py paper impress
scripts/driver.py paper baselines
scripts/driver.py paper setup
```

**2. Draw** the figures and tables into `results/figures/`:

```sh
scripts/driver.py plot all        # or one of: figure2, figure7 … figure12, tables
```

Each run is written to `results/data/<experiment>/<UTC time>-<label>/`, and
the plots use the newest run of each label, so rerunning a single step (each
group's commands are listed in `scripts/lib/paper.py`) replaces it in the figures.

## Output

Written to `results/figures/` by `scripts/figures/fig<N>_<name>.py` and `tables.py`:

| Output | Content | Runs |
|---|---|---|
| `figure2.pdf` | EMVP on the CPU: time breakdown and roofline | `run roofline` |
| `figure7.pdf` | End-to-end latency, PIM vs CPU, DEEP1B 1M–100M | `run search` (e2e) |
| `figure8.pdf` | CPU server time vs threads | `run search` (cputhreads) |
| `figure9.pdf` | EMVP speedup of PIM over CPU, by database size and prime | `run search`, `run pim-kernels` (primes) |
| `figure10.pdf` | Kernel time vs DPUs and tasklets | `run pim-kernels` (dpus, tasklets) |
| `figure11.pdf` | Recall loss from routing, placement and quantization | `run quality` |
| `figure12.pdf` | Recall vs latency, IMPreSS and Compass, fast and slow networks | `run quality`, `run search` (qsweep), `run baselines` |
| `summary_table.csv` | One operating point per system and dataset | as figure 12, plus `run search` (cpu) |
| `setup_table.csv` | One-time setup cost per dataset | `run setup` |

## Note

Our server has two Xeon Silver 4216 CPUs and 512 DPUs, of which 509 are used
(DPU 2.4.2 is faulty and skipped).
