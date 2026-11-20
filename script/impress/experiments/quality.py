"""Plaintext quality of the saved IVF indexes (the clusters the encrypted runs
use) on the evaluation queries, per chunk count and stage: exhaustive, top-C
(IVF routing only), placed (1-copy placement into C chunks, the index's router),
placed centroid (routed by centroids alone), oracle (each chunk's cluster chosen
from the exhaustive top-10: the routing ceiling), random (random placement) and
quantized for each --primes value (equal to what the encrypted search returns;
see ivf_index.quality_sweep). Chunk counts: the divisors of K between the
narrowest allowed chunk count and --max-factor x the index's chosen count.
Writes quality.csv and indexes.csv (chosen chunk count and recall of every
saved index); plot with `impress.py plot quality-loss` / `chunks-vs-prime`.
"""
import csv
import math
import sys

import numpy as np

from .. import ivf_index, runs
from ..datasets import Dataset, default_query_cap, ivf_meta

FIELDS = ["dataset", "C", "stage", "recall_exact", "mrr_at10"]
INDEX_FIELDS = ["dataset", "prime", "chunks", "chunks_fixed", "clusters", "query_recall",
                "query_recall_float", "qrels_mrr", "points"]


def add_arguments(p):
    # The paper's quality figures (recall breakdown, quality-latency, summary
    # table) use these three; other datasets are opt-in.
    p.add_argument("--datasets", default="deep1b-10M,ms_marco,tripclick")
    p.add_argument("--primes", default="7340033,65537")
    p.add_argument("--max-factor", type=float, default=3.0,
                   help="largest chunk count = factor x the chosen one")
    p.add_argument("--label")


def chunk_counts(K, D, chosen, max_factor):
    """Chunk counts from chosen/4 to max_factor x chosen, about 19% apart (any
    count that tiles K; chunks at most MAX_WIDTH columns wide)."""
    out = set()
    for k in range(-8, int(4 * math.log2(max_factor)) + 1):
        B, C = ivf_index.chunk_layout(K, max(1, round(chosen * 2 ** (k / 4))))
        if B * D <= ivf_index.MAX_WIDTH:
            out.add(C)
    return sorted(out)


def run_experiment(args):
    params = {k: v for k, v in vars(args).items() if k != "func"}
    primes = [int(p) for p in args.primes.split(",") if p]
    rows, indexes = [], []
    with runs.start("quality", params, args.label) as rec:
        for name in [d for d in args.datasets.split(",") if d]:
            ds = Dataset(name)
            for folder in ds.ivf_indexes():
                m = ivf_meta(folder)
                indexes.append({k: m.get(k, "") for k in INDEX_FIELDS} | {"dataset": name})
            folder = ds.single_ivf()   # the p = 65537 index with its chosen C
            meta = ivf_meta(folder)
            xb = ivf_index.read_bin(ds.corpus, np.float32)
            xq = np.ascontiguousarray(ivf_index.read_bin(ds.queries, np.float32,
                                                         default_query_cap(name) or None))
            truth = np.asarray(ivf_index.read_bin(ds.truth, np.int32, len(xq)))
            qrels = np.asarray(ivf_index.read_bin(ds.qrels, np.int32, len(xq)))
            counts = chunk_counts(meta["clusters"], meta["dim"], meta["chunks"], args.max_factor)
            print(f"[quality] {name}: K={meta['clusters']} C in {counts}", file=sys.stderr)
            log = lambda msg, n=name: print(f"[quality] {n}: {msg}", file=sys.stderr, flush=True)
            for r in ivf_index.quality_sweep(folder, xb, xq, truth, qrels, counts, primes, log):
                rows.append({"dataset": name, **r})
            for path, fields, data in ((rec.path("quality.csv"), FIELDS, rows),
                                       (rec.path("indexes.csv"), INDEX_FIELDS, indexes)):
                with open(path, "w", newline="") as f:
                    w = csv.DictWriter(f, fieldnames=fields)
                    w.writeheader()
                    for r in data:
                        w.writerow({k: (f"{v:.5g}" if isinstance(v, float) else v)
                                    for k, v in r.items()})
