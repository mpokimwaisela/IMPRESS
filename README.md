# IMPreSS: In-Memory Private Nearest Neighbor Search

IMPreSS performs approximate nearest-neighbor (ANN) search with an encrypted
matrix-vector product (EMVP) and runs it on UPMEM processing-in-memory (PIM).

## Layout

- `src/emvp/`: EMVP core and CPU baseline (FFLAS); `src/emvp/pim/`: PIM host code and DPU kernels.
- `src/search/`: search client and server.
- `script/impress.py`: build, prepare datasets, run experiments, plot, test ([script/README.md](script/README.md)).
- `script/paper/`: scripts that run the paper's experiments.
- `script/plots/`: figure and table scripts; `script/download/`: dataset scripts.
- `results/data/`: experiment runs (not in git); `results/plots/`: figures and tables.
- `third_party/compass/`: Compass and HE-cluster baselines (submodule + patches).

## For Artifact Reviewers

We provide a server with UPMEM PIM, with everything built and the datasets
prepared. Email your SSH public key to **mpoki.mwaisela@unine.ch** with the
subject **"IMPRESS Artifact Evaluation - SSH Key"**. We advise the reviewer to coordinate the tme for a shared machine between themselves. Once logged in,
go to [Running the Experiments](#running-the-experiments).

## Setup

Requirements: Ubuntu 22.04 (GCC 11.4, CMake 3.22), UPMEM DPU SDK 2025.1.0, and
passwordless `sudo` (for `tc netem` and dropping the page cache).

```sh
sudo apt install build-essential cmake git python3 python3-venv numactl \
     libopenblas-dev fflas-ffpack libgivaro-dev
python3 -m venv .venv && . .venv/bin/activate
pip install numpy scipy pandas matplotlib faiss-cpu scikit-learn tqdm requests \
            torch sentence-transformers transformers datasets ir_datasets

git clone --recursive https://github.com/mpokimwaisela/IMPRESS.git && cd IMPRESS
make && make fflas && make bench && make compass
```

Datasets (written to `datasets/`; TripClick needs its benchmark TSV files from
the TripClick authors in `datasets/tripclick/benchmark_tsv/`):

```sh
python script/download/deep1B.py all --subsets 1M,10M,20M,50M,100M
python script/download/msmarco.py all && python script/download/msmarco.py tune --out-dir datasets/ms_marco
python script/download/tripclick.py all && python script/download/tripclick.py tune
script/impress.py prepare all      # IVF indexes, encrypted states, Compass indexes
script/impress.py test             # correctness tests; each prints [pass]
```

## Running the Experiments

Run the scripts one at a time on an otherwise idle machine; each takes hours:

```sh
setsid -f nohup script/paper/impress.sh   > results/data/impress.log   2>&1 < /dev/null  # IMPreSS on PIM and CPU
setsid -f nohup script/paper/baselines.sh > results/data/baselines.log 2>&1 < /dev/null  # Compass, HE-cluster
setsid -f nohup script/paper/extras.sh    > results/data/extras.log    2>&1 < /dev/null  # setup cost
script/impress.py plot all
```

The scripts assume the repository at `/home/ubuntu/mpoki/IMPRESS` and Python at
`/home/ubuntu/mpoki/.venv`; edit the paths at the top of each script otherwise.

## Output

`results/plots/` holds `figure2.pdf`, `figure7.pdf` – `figure12.pdf`,
`summary_table.csv` and `setup_table.csv`:

| Output | Content |
|---|---|
| Figure 2 | EMVP on the CPU: time breakdown and roofline |
| Figure 7 | End-to-end latency, PIM vs CPU, DEEP1B 1M–100M |
| Figure 8 | CPU server time vs threads |
| Figure 9 | EMVP speedup of PIM over CPU, by database size and prime |
| Figure 10 | Kernel time vs DPUs and tasklets |
| Figure 11 | Recall loss from routing, placement and quantization |
| Figure 12 | Recall vs latency, IMPreSS and Compass, fast and slow networks |
| `summary_table.csv` | One operating point per system and dataset |
| `setup_table.csv` | One-time setup cost per dataset |

## Note

Our server has two Xeon Silver 4216 CPUs and 512 DPUs, of which 509 are used
(DPU 2.4.2 is faulty and skipped).
