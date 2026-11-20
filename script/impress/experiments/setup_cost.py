"""One-time setup cost of IMPRESS per dataset, stage by stage (seconds).

Data owner, plaintext (index build, recomputed in memory with the parameters in
the paper index's meta.json: seed, balance, refine, k-factor, router size and
the chosen chunk count; nothing is saved, the paper index is not touched):
  clustering   balanced k-means + filling every cluster's rows
               (ivf_index.train_balanced, fill_rows, top_up)
  router       R sub-centroids per cluster (ivf_index.sub_centroids)
  placement    clusters into the chosen C chunks (ivf_index.place_clusters);
               choosing C itself (the recall sweep) is parameter tuning and
               not included
Data owner, encryption:
  encryption   `client --mode build`: quantize the database into the EMVP
               matrix and encode it (BuildMatrix + payload generation), into a
               scratch state that is deleted afterwards
Server, once per database (the paper's encrypted state, read only):
  load_pim     PIM server: pack the encrypted matrix as uint16 per DPU and
               transfer it into DPU memory (skipping the faulty DPU 2.4.2); the
               file read before it (page cache dropped first) is in the detail,
               not in the seconds

Runs alone on the machine (no netem, DPUs and memory to itself).
Writes setup.csv (dataset, stage, seconds, detail) and logs/.
"""
import csv
import json
import re
import shutil
import sys
import time

import numpy as np

from .. import build, runs
from ..datasets import Dataset, default_query_cap, distance
from ..proc import run
from .search import (CPU_SERVER_THREADS, PIM_SERVER_THREADS, PORT, LocalServer,
                     _drop_page_cache, _server_cmd, _upload)

DEFAULT_DATASETS = "deep1b-10M,ms_marco,tripclick"
FIELDS = ["dataset", "stage", "seconds", "detail"]


def add_arguments(p):
    p.add_argument("--datasets", default=DEFAULT_DATASETS)
    p.add_argument("--prime", type=int, default=65537)
    p.add_argument("--stages", default="clustering,router,placement,encryption,load",
                   help="comma list of clustering, router, placement, encryption, load")
    p.add_argument("--port", type=int, default=PORT)
    p.add_argument("--label")


def _paper_index(ds, prime):
    folder = ds.single_ivf(prime, None)
    meta = json.loads((folder / "meta.json").read_text())
    return folder, meta


def _index_stages(name, meta, stages, record):
    """Clustering, router and placement, recomputed in memory and timed."""
    import faiss
    from .. import ivf_index

    ds = Dataset(name)
    xb = ivf_index.read_bin(ds.corpus, np.float32)
    metric = faiss.METRIC_L2 if meta["metric"] == "l2" else faiss.METRIC_INNER_PRODUCT
    N, D = xb.shape
    K = ivf_index.num_clusters(N, meta["k_factor"])
    if K != meta["clusters"]:
        raise SystemExit(f"{name}: K={K}, but the paper index has {meta['clusters']} clusters")
    log = lambda msg: print(f"[setup] {name}: {msg}", file=sys.stderr, flush=True)

    t = time.time()
    centroids, assign, cand, cost, M, _ = ivf_index.train_balanced(
        xb, K, metric, meta["balance"], meta["refine"], 20, meta["seed"], 128, log)
    rows, _, _ = ivf_index.fill_rows(assign, cand, cost, K, M)
    del assign, cand, cost
    ivf_index.top_up(rows, centroids, xb, metric)
    if "clustering" in stages:
        record(name, "clustering", time.time() - t, f"K={K} x {M} rows")

    if "router" in stages and meta.get("router_reps"):
        t = time.time()
        ivf_index.sub_centroids(xb, rows, meta["router_reps"], meta["seed"])
        record(name, "router", time.time() - t, f"R={meta['router_reps']}")

    if "placement" in stages:
        quantizer = faiss.IndexFlat(D, metric)
        quantizer.add(np.ascontiguousarray(centroids, dtype=np.float32))
        t = time.time()
        ivf_index.place_clusters(quantizer, xb, meta["chunks"], meta["seed"])
        record(name, "placement", time.time() - t, f"C={meta['chunks']}")


def _encryption(client, name, folder, scratch, log_path, record):
    ds = Dataset(name)
    state = scratch / name / "impress_state.bin"
    state.parent.mkdir(parents=True, exist_ok=True)
    t = time.time()
    run([client, "--mode", "build", "--build-only", "--corpus", ds.corpus, "--state", state,
         "--ivf-index", folder, "--prime", "65537", "--threads", "0"], log=log_path, quiet=True)
    wall = time.time() - t
    text = log_path.read_text()
    build_ms = float(re.search(r"BuildMatrix: ([0-9.e+]+) ms", text).group(1))
    encode_ms = float(re.search(r"Chunked EMVP payload generation: ([0-9.e+]+) ms", text).group(1))
    record(name, "encryption", (build_ms + encode_ms) / 1e3,
           f"quantize {build_ms / 1e3:.1f} s + encode {encode_ms / 1e3:.1f} s; "
           f"process {wall:.1f} s incl. reading the database")
    shutil.rmtree(state.parent)   # payload is up to ~19 GB (MS MARCO)


def _load(build_dir, client, backend, name, state, port, log_dir, record):
    threads = CPU_SERVER_THREADS if backend == "cpu" else PIM_SERVER_THREADS
    log_dir.mkdir(parents=True, exist_ok=True)
    server = LocalServer(_server_cmd(build_dir, backend, port, "127.0.0.1", threads, 0,
                                     pim_kernel="dpu_gemv_fermat16", pim_skip_dpus="2.4.2",
                                     numa="interleave"),
                         log_dir / f"server_{backend}_{name}.log")
    try:
        _drop_page_cache()
        load_log = log_dir / f"load_{backend}_{name}.log"
        _upload(client, state, "127.0.0.1", port, 32, load_log, server, mode="load")
        total_ms = float(re.search(r"Server load of .*: ([0-9.]+) ms", load_log.read_text()).group(1))
        text = "\n".join(server.new_lines())
        read_ms = float(re.search(r"payload file read \(([0-9.]+) ms\)", text).group(1))
        step = (re.search(r"preload=([0-9.]+) ms", text) if backend == "pim"
                else re.search(r"converted to double once \(([0-9.]+) ms\)", text))
        what = "packing + DPU transfer" if backend == "pim" else "conversion to double"
        record(name, f"load_{backend}", float(step.group(1)) / 1e3,
               f"{what}; file read {read_ms / 1e3:.1f} s before it; "
               f"whole load {total_ms / 1e3:.1f} s")
    finally:
        server.stop()


def run_setup(args):
    import os
    os.environ["EMVP_PIM_SPLIT"] = "blocks"
    stages = {s for s in args.stages.split(",") if s}
    names = [d for d in args.datasets.split(",") if d]
    params = {k: v for k, v in vars(args).items() if k != "func"}
    build_dir = build.ensure("fflas", ["client", "server"])   # the fflas build has PIM too
    client = build_dir / "search/client"
    with runs.start("setup", params, args.label) as rec:
        rows = []

        def record(name, stage, seconds, detail):
            rows.append({"dataset": name, "stage": stage, "seconds": round(seconds, 2),
                         "detail": detail})
            print(f"[setup] {name} {stage}: {seconds:.1f} s ({detail})", file=sys.stderr, flush=True)
            with open(rec.path("setup.csv"), "w", newline="") as f:
                w = csv.DictWriter(f, FIELDS)
                w.writeheader()
                w.writerows(rows)

        scratch = rec.path("scratch")
        for name in names:
            ds = Dataset(name)
            folder, meta = _paper_index(ds, args.prime)
            state, payload = Dataset.ivf_state(folder)
            ds.require(ds.corpus, state, payload)
            if stages & {"clustering", "router", "placement"}:
                _index_stages(name, meta, stages, record)
            if "encryption" in stages:
                _encryption(client, name, folder, scratch, rec.path("logs", f"encrypt_{name}.log"),
                            record)
            if "load" in stages:
                _load(build_dir, client, "pim", name, state, args.port, rec.path("logs"),
                      record)
        shutil.rmtree(scratch, ignore_errors=True)
