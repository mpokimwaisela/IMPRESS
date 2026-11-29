import shutil
import sys

import numpy as np

from .. import build, paths
from ..datasets import (DEFAULT_SEARCH, Dataset, default_k_factor, default_query_cap, distance,
                        ivf_prime)
from ..proc import run


def add_arguments(p):
    p.add_argument("what", choices=["ivf", "states", "compass", "all"])
    p.add_argument("--datasets", default="", help="comma-separated (default: all known)")
    p.add_argument("--force", action="store_true", help="rebuild existing artifacts")
    p.add_argument("--seed", type=int, default=42, help="IVF clustering seed (not the EMVP key)")
    g = p.add_argument_group("ivf")
    g.add_argument("--target-recall", type=float, default=0.9,
                   help="pick the fewest chunks whose recall reaches this")
    g.add_argument("--replace", action="store_true",
                   help="re-choose chunks and placement of existing IVF indexes "
                        "(no re-clustering)")
    g.add_argument("--chunks", type=int, default=None,
                   help="use this many chunks instead of choosing; with an existing "
                        "index: add a sweep-point index with this many chunks")
    g.add_argument("--balance", type=float, default=1.1,
                   help="clusters hold at most this x N/K points")
    g.add_argument("--refine", type=int, default=3)
    g.add_argument("--k-factor", type=float, default=None,
                   help="K ~ factor x sqrt(N) (default: datasets.default_k_factor, "
                        "2 for DEEP1B, 1 for the text datasets)")
    g.add_argument("--router-reps", type=int, default=None,
                   help="sub-centroids per cluster for the client's router "
                        "(default: ivf_index.ROUTER_REPS; 0 = route by centroids)")
    g = p.add_argument_group("states")
    g.add_argument("--threads", type=int, default=0, help="client threads (0 = all)")
    g.add_argument("--prime", type=int, default=None,
                   help="field prime the IVF index is tuned for (ivf), or the only "
                        "prime whose states are built (states)")


def _selected(args, known):
    wanted = [d for d in args.datasets.split(",") if d]
    return [k for k in known if not wanted or k in wanted]


def build_ivf(args):
    from .. import ivf_index

    for name in [d for d in args.datasets.split(",") if d] or DEFAULT_SEARCH:
        ds = Dataset(name)
        ds.require(ds.corpus, ds.queries, ds.qrels)
        xb = ivf_index.read_bin(ds.corpus, np.float32)
        cap = default_query_cap(name) or None
        xq = np.ascontiguousarray(ivf_index.read_bin(ds.queries, np.float32, cap))
        metric = "l2" if distance(name) == "l2" else "ip"
        truth = ivf_index.query_truth(
            ds.truth, xq, xb, faiss_metric(metric))
        tune = None
        if ds.tune_queries.is_file():
            xt = np.ascontiguousarray(ivf_index.read_bin(ds.tune_queries, np.float32))
            tune = (xt, ivf_index.query_truth(ds.tune_truth, xt, xb, faiss_metric(metric)))
        qrels = np.asarray(ivf_index.read_bin(ds.qrels, np.int32, len(xq)))
        prime = args.prime or ivf_index.DEFAULT_PRIME
        mine = ds.ivf_indexes(prime)
        reps = ivf_index.ROUTER_REPS if args.router_reps is None else args.router_reps
        place = dict(target=args.target_recall, chunks=args.chunks, truth=truth,
                     prime=prime, tune=tune, router_reps=reps)
        if args.chunks and mine and not args.force:
            if ds.ivf_indexes(prime, args.chunks):
                print(f"[skip] {name}: p={prime} index with C={args.chunks} exists",
                      file=sys.stderr)
            else:
                ivf_index.replace(mine[0], xb, xq, qrels, keep_source=True, **place)
            continue
        if args.replace and not args.force:
            for folder in mine:
                ivf_index.replace(folder, xb, xq, qrels, **place)
            continue
        if mine and not args.force:
            for folder in mine:
                filled = ivf_index.top_up_index(folder, xb)
                if filled:
                    print(f"[top-up] {name}: filled {filled:,} empty rows in {folder}; "
                          f"its encrypted state must be rebuilt", file=sys.stderr)
            print(f"[skip] {name}: IVF index for p={prime} exists at {mine[0]}",
                  file=sys.stderr)
            continue
        others = ds.ivf_indexes()
        if others and not args.force:
            print(f"[ivf] {name}: p={prime} index from the clusters of {others[0]}",
                  file=sys.stderr)
            ivf_index.replace(others[0], xb, xq, qrels, **place)
            continue
        for old in mine:
            shutil.rmtree(old)
        ivf_index.build(name, xb, xq, qrels, metric, ds.ivf_dir,
                        target=args.target_recall, chunks=args.chunks,
                        balance=args.balance, refine=args.refine,
                        k_factor=args.k_factor or default_k_factor(name), seed=args.seed,
                        truth=truth,
                        prime=prime, tune=tune, router_reps=reps)


def faiss_metric(name):
    import faiss

    return faiss.METRIC_L2 if name == "l2" else faiss.METRIC_INNER_PRODUCT


def _keyed_state(state):
    try:
        with open(state, "rb") as f:
            return f.read(4) == b"KEY3"
    except OSError:
        return False


def build_states(args):
    client = build.ensure("default", ["client"]) / "search/client"
    names = _selected(args, sorted(p.name for p in paths.DATASETS.iterdir() if p.is_dir()))
    common = ["--threads", args.threads]
    for name in names:
        ds = Dataset(name)
        if not ds.corpus.is_file():
            continue
        jobs = []
        for folder in ds.ivf_indexes(args.prime, args.chunks):
            state, payload = Dataset.ivf_state(folder)
            jobs.append((state, payload, ["--ivf-index", folder, "--prime", ivf_prime(folder)]))
        if not jobs:
            print(f"[skip] {name}: no IVF index", file=sys.stderr)
        for state, payload, extra in jobs:
            if not args.force and payload.is_file() and _keyed_state(state):
                print(f"[skip] {name}: state exists {state}", file=sys.stderr)
                continue
            run([client, "--mode", "build", "--corpus", ds.corpus,
                 "--state", state, *extra, *common])


def build_compass(args):
    from .. import compass
    names = [d for d in args.datasets.split(",") if d] or ["deep1b-10M", "ms_marco", "tripclick"]
    for name in names:
        ds = Dataset(name)
        ds.require(ds.corpus, ds.queries, ds.qrels)
        compass.prepare(name, force=args.force)


def run_prepare(args):
    if args.what in ("ivf", "all"):
        build_ivf(args)
    if args.what == "compass":
        build_compass(args)
    if args.what in ("states", "all"):
        build_states(args)
