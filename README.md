# IMPRESS: Private Approximate Nearest-Neighbour Search with Processing-in-Memory

## About

This repository contains the artifact for the VLDB paper *IMPRESS*. IMPRESS
answers approximate nearest-neighbour (ANN) queries without revealing the query
to the server. The client encrypts its query, and the server scores it against
an IVF index with an encrypted matrix-vector product (EMVP). That product is a
full scan of the database matrix modulo a prime. IMPRESS runs it on UPMEM
processing-in-memory (PIM) DIMMs, where each DPU scans the part of the database
held in its own memory bank. The client decrypts the scores and fetches the top
results.

The repository is organized as follows:

- **`src/`**: the C++ code.
  - `src/emvp/`: the EMVP core (fields, NTT, the CPU mat-vec including the
    FFLAS baseline).
  - `src/emvp/pim/`: the PIM host code and DPU kernels.
  - `src/search/`: the search client and server.
- **`script/`**: the Python tooling.
  - `impress.py`: the runner that builds, prepares datasets, runs experiments,
    plots and tests.
  - `paper/`: the scripts that run every experiment in the paper.
  - `plots/`: the figure and table scripts.
  - `download/`: the dataset scripts.
  - See [script/README.md](script/README.md) for all commands.
- **`benchmarks/`**:
  - `results/`: the raw result CSVs behind every figure.
  - `plots/`: the paper figures and tables.
  - `figures/`: the concept diagrams.
- **`third_party/compass/`**: the Compass and HE-cluster baselines, as a
  submodule plus patches.

## For Artifact Reviewers

We provide a pre-configured server with UPMEM PIM DIMMs. Everything is already
installed and built on it, and the datasets are prepared. To get access:

1. Email your SSH public key to **mpoki.mwaisela@unine.ch** with the subject
   line **"IMPRESS Artifact Evaluation - SSH Key"**.
2. You will receive a confirmation email with connection instructions.
3. The PIM DIMMs and the network emulation on loopback are shared, so only one
   reviewer can run experiments at a time. Please coordinate time slots with us
   by email.

Once you are logged in, skip to [Running the Benchmarks](#running-the-benchmarks).

## Setup

This section is for running IMPRESS on your own UPMEM machine.

### Prerequisites

- Ubuntu 22.04 (tested with GCC 11.4 and CMake 3.22).
- UPMEM DPU SDK 2025.1.0. Install it as in the
  [UPMEM SDK documentation](https://sdk.upmem.com/), then check it with
  `dpu-upmem-dpurte-clang --version`.
- Passwordless `sudo`. The experiments use it for `tc netem` (network
  emulation on loopback) and to drop the page cache before CPU runs.

Install the system packages:

```sh
sudo apt update
sudo apt install build-essential cmake git python3 python3-venv numactl \
     libopenblas-dev fflas-ffpack libgivaro-dev
```

Create the Python environment:

```sh
python3 -m venv .venv && . .venv/bin/activate
pip install numpy scipy pandas matplotlib faiss-cpu scikit-learn tqdm requests \
            torch sentence-transformers transformers datasets ir_datasets
```

The embedding models (torch, sentence-transformers) are only needed to build
the MS MARCO and TripClick datasets.

### Build

```sh
git clone --recursive https://github.com/mpokimwaisela/IMPRESS.git
cd IMPRESS                       # in an existing clone: make submodules
make                             # client, server and tools -> build/
make fflas                       # the same, with the FFLAS-FFPACK CPU baseline -> build/fflas
make bench                       # benchmarks and PIM experiments -> build/bench
make compass                     # Compass and HE-cluster baselines (third_party/compass)
```

### Datasets

The download scripts write to `datasets/`:

```sh
python script/download/deep1B.py all --subsets 1M,10M,20M,50M,100M   # DEEP1B prefixes, exact ground truth
python script/download/msmarco.py all                                # BGE embeddings of MS MARCO passages
python script/download/msmarco.py tune --out-dir datasets/ms_marco
python script/download/tripclick.py all                              # MedCPT embeddings of TripClick
python script/download/tripclick.py tune
```

TripClick needs the TripClick benchmark TSV files, which you request from the
TripClick authors, under `datasets/tripclick/benchmark_tsv/`.

Then build the IVF indexes, the encrypted database states and the Compass
indexes:

```sh
script/impress.py prepare all
```

### Verify

```sh
script/impress.py test
```

This runs the C++ correctness tests (EMVP, the chunked search, the wire
encoding, and the RNS kernel on the DPUs when PIM is available). Each test
prints `[pass]`.

## Running the Benchmarks

The experiments are grouped in three scripts. Each one runs for hours and
uses the DPUs and/or netem on loopback. Run them one at a time with nothing else
on the machine. Start each one detached so that it survives the end of your
SSH session:

```sh
setsid -f nohup script/paper/impress.sh   > benchmarks/results/impress.log   2>&1 < /dev/null
setsid -f nohup script/paper/baselines.sh > benchmarks/results/baselines.log 2>&1 < /dev/null
setsid -f nohup script/paper/extras.sh    > benchmarks/results/extras.log    2>&1 < /dev/null
```

The scripts `cd` into `/home/ubuntu/mpoki/IMPRESS` and use the Python at
`/home/ubuntu/mpoki/.venv`. On your own machine, edit those two paths at the
top of each script.

| Script | What it runs |
|---|---|
| `impress.sh` | The PIM kernel micro-benchmarks and every IMPRESS search, on PIM and on CPU (FFLAS) |
| `baselines.sh` | The Compass and HE-cluster baselines |
| `extras.sh` | The one-time setup cost and the throughput experiment |

Follow progress with `tail -f benchmarks/results/<name>.log`. When the runs
finish, redraw every figure and table:

```sh
script/impress.py plot all
```

### Output

- **Raw data:** `benchmarks/results/<experiment>/<run>/` (`client.csv`,
  `server.csv`, `kernels.csv`, ...). The CSVs from our runs are in the
  repository. `script/impress.py plot all` redraws the paper figures from them
  without running anything.
- **Figures and tables:** `benchmarks/plots/` (PDF and PNG, tables as CSV and
  LaTeX).

### Figures

All CPU numbers use the FFLAS-FFPACK baseline (`CPU_FFLAS`) with 32 threads and
`numactl --interleave=all`. The default prime is p = 65537 with the 16-bit
Fermat DPU kernel (`PIM_Fermat`). The fast and slow networks are emulated with
`tc netem` on loopback.

- **`kernel_speedup`**: the speedup of the EMVP server computation on PIM over
  CPU_FFLAS. Panel (a) varies the DEEP1B size and panel (b) the modulus
  (Fermat, Limb, RNS and generic kernels). PIM is about 3.3× faster than the
  CPU from 10M vectors up; at 1M, it is 2.1× faster.
- **`end_to_end`**: the end-to-end query latency (client encryption, upload,
  server answer, download, decryption) on the fast network, PIM vs CPU, for
  DEEP1B from 1M to 100M vectors. PIM is 1.4–2.6× faster.
- **`dpu_tasklet_scaling`**: the kernel time as the number of DPUs and the
  number of tasklets per DPU grow.
- **`cpu_thread_scaling`**: the CPU_FFLAS server time from 1 to 64 threads, at
  10M and 50M vectors.
- **`throughput`**: queries/s and median latency on DEEP1B-10M under 1–16
  concurrent clients. PIM saturates at about 11 queries/s and the CPU at about
  3.5.
- **`quality_latency`**: Recall@10 against latency per query for IMPRESS (PIM)
  and Compass, on DEEP1B-10M, MS MARCO and TripClick, on the fast and slow
  networks. HE-cluster takes minutes per query and appears only in the
  summary table.
- **`recall_breakdown`**: where recall is lost in the index (routing,
  placement into bins, quantization), against the number of bins, on
  DEEP1B-10M and MS MARCO.
- **`summary_table`**: one operating point per system (IMPRESS on PIM and on
  CPU, Compass, HE-cluster) and dataset: Recall@10, MRR@10, latency on the fast
  and slow networks, data per query, round trips, and client and server state.
- **`setup_table`**: the one-time setup cost per dataset (clustering, router,
  placement, encryption, loading the DPUs), including DEEP1B-100M.
- **`execution_roofline`**: the EMVP kernel against the memory-bandwidth and
  compute roofs of the CPU.

## Evaluation Parameters

IMPRESS uses the chunked EMVP construction at 128-bit security, with expansion
factor `f = 1.25` and prime `p = 65537`. For each dataset, the chunk-local EMVP
parameters are `GetSlsnParams(128, 1.25, B * D, M_max)`. The chunk size `B` is
chosen so that `B * D = 49152`, so all three datasets use the same chunk-local
EMVP parameters:

| EMVP parameter | Value |
| --- | ---: |
| `l` | 49152 |
| crypto `k` | 13312 |
| `n = l + k` | 62464 |
| `s` | 61 |
| `b` | 1024 |

The index is IVF: K ≈ √N balanced k-means clusters, placed into chunks of `B`
clusters, with a sub-centroid router on the client
(`script/impress/ivf_index.py`, `script/impress.py prepare ivf`).

## Note

Our server has two Intel Xeon Silver 4216 CPUs and four DDR4 and four UPMEM
DIMMs, with two DDR4 and two UPMEM DIMMs on each socket. The UPMEM DIMMs hold
512 DPUs (8 ranks), of which 509 are used. Two DPUs are disabled by the SDK.
One more (DPU 2.4.2) computes wrong results and is skipped by default
(`--pim-skip-dpus`). A machine with a different number of DPUs, or a different
CPU or memory configuration, will give different absolute times. On our server,
repeated runs agree within about 7%.
