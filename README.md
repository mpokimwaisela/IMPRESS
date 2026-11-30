# IMPreSS: In-Memory Private Nearest Neighbor Search

IMPreSS is a system that performs approximate nearest-neighbor (ANN) search with an encrypted
matrix-vector product (EMVP) and runs it on UPMEM processing-in-memory (PIM).

## Layout

- `src/`: EMVP, the PIM kernels, and the search client and server.
- `scripts/`: builds, datasets, experiments and figures (`scripts/driver.py`).
- `results/`: the paper's figures and tables.
- `third_party/compass/`: Compass and HE-cluster baselines.

## For Artifact Reviewers

We provide a server with UPMEM PIM, with everything built and the datasets
prepared. Email your SSH public key to **mpoki.mwaisela@unine.ch** with the
subject **"IMPRESS Artifact Evaluation - SSH Key"**. The machine is shared, so
please coordinate time slots among reviewers. Once logged in, go to
[Running the Experiments](#running-the-experiments).

## Setup

Requirements: Ubuntu 22.04 (GCC 11.4, CMake 3.22) and UPMEM DPU SDK 2025.1.0.

### 1. Install prerequisites

```sh
sudo apt update
sudo apt install build-essential cmake git python3 python3-pip python3-venv \
     numactl rsync patch libopenblas-dev libblas-dev liblapack-dev libssl-dev \
     fflas-ffpack libgivaro-dev
```

Install the UPMEM DPU SDK 2025.1.0 and check it with
`dpu-upmem-dpurte-clang --version`.

### 2. Create the Python environment

```sh
git clone https://github.com/mpokimwaisela/IMPRESS.git
cd IMPRESS
python3 -m venv .venv
. .venv/bin/activate
pip install numpy scipy pandas matplotlib faiss-cpu scikit-learn tqdm requests \
            torch sentence-transformers transformers datasets ir_datasets
```

### 3. Build

```sh
make submodules
make
make compass
```

### 4. Prepare datasets

TripClick requires the benchmark TSV files from the TripClick authors in
`datasets/tripclick/benchmark_tsv/`.

```sh
python scripts/datasets/deep1b.py all --subsets 1M,10M,20M,50M,100M
python scripts/datasets/msmarco.py all && python scripts/datasets/msmarco.py tune --out-dir datasets/ms_marco
python scripts/datasets/tripclick.py all && python scripts/datasets/tripclick.py tune
scripts/driver.py paper indexes
scripts/driver.py test
```

## Running the Experiments

Run the groups one at a time on an otherwise idle machine; each takes hours:

```sh
scripts/driver.py paper impress     # IMPreSS on PIM and CPU
scripts/driver.py paper baselines   # Compass and HE-cluster
scripts/driver.py paper setup       # setup cost
scripts/driver.py plot all          # figures and tables into results/
```

## Output

| Output | Content |
|---|---|
| `figure2.pdf` | EMVP on the CPU: time breakdown and roofline |
| `figure7.pdf` | End-to-end latency, PIM vs CPU, DEEP1B 1M–100M |
| `figure8.pdf` | CPU server time vs threads |
| `figure9.pdf` | EMVP speedup of PIM over CPU, by database size and prime |
| `figure10.pdf` | Kernel time vs DPUs and tasklets |
| `figure11.pdf` | Recall loss from routing, placement and quantization |
| `figure12.pdf` | Recall vs latency, IMPreSS and Compass, fast and slow networks |
| `summary_table.csv` | One operating point per system and dataset |
| `setup_table.csv` | One-time setup cost per dataset |

## Note

Our server has two Xeon Silver 4216 CPUs and 512 DPUs.
