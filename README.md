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

Requirements: Ubuntu 22.04 and the UPMEM DPU SDK 2025.1.0.

### 1. Install prerequisites

```sh
sudo apt update
sudo apt install build-essential cmake pkg-config git python3-venv numactl rsync patch \
     libopenblas-dev libblas-dev liblapack-dev libssl-dev fflas-ffpack
```

### 2. Clone and set up Python

```sh
git clone https://github.com/mpokimwaisela/IMPRESS.git
cd IMPRESS
python3 -m venv .venv
. .venv/bin/activate
pip install numpy matplotlib faiss-cpu tqdm
```

### 3. Build

```sh
make
make compass
scripts/driver.py test
```

### 4. Prepare datasets

The datasets come from [Zenodo](https://zenodo.org/records/24716537), DEEP1B from Yandex.

```sh
python scripts/datasets/msmarco.py fetch
python scripts/datasets/tripclick.py fetch
python scripts/datasets/deep1b.py fetch
scripts/driver.py paper indexes
```

## Running the Experiments

Run the groups one at a time on an otherwise idle machine; each takes hours:

```sh
scripts/driver.py paper impress     # IMPreSS on PIM and CPU
scripts/driver.py paper baselines   # Compass and HE-cluster
scripts/driver.py paper setup       # setup cost
scripts/driver.py plot all          # figures and tables into results/figures/
```

## Output

In `results/figures/`:

| File | Content |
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

We ran our experiments on the server which has two Xeon Silver 4216 CPUs and 512 DPUs and used only 508 which were operational.
