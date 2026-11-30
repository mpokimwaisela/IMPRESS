"""Builds IVF indexes, encrypted states and Compass inputs; measures index quality and setup cost."""

import json
import math
import re
import shutil
import sys
import time

import numpy as np

from . import core
from . import ivf
from .core import DEFAULT_SEARCH, Dataset, default_query_cap, distance, ivf_meta, ivf_prime, run
from .search import CPU_SERVER_THREADS, PIM_SERVER_THREADS, LocalServer, _drop_page_cache, _load, _server_cmd


def add_arguments(p):
    p.add_argument("what", choices=["ivf", "states", "compass", "all"])
    p.add_argument("--datasets", default="", help="comma-separated (default: all known)")
    p.add_argument("--force", action="store_true", help="rebuild existing artifacts")
    g = p.add_argument_group("ivf")
    g.add_argument(
        "--target-recall", type=float, default=0.9, help="pick the fewest chunks whose recall reaches this"
    )
    g.add_argument(
        "--chunks",
        type=int,
        default=None,
        help="use this many chunks instead of choosing; with an existing "
        "index: add a sweep-point index with this many chunks",
    )
    g = p.add_argument_group("states")
    g.add_argument(
        "--prime",
        type=int,
        default=None,
        help="field prime the IVF index is tuned for (ivf), or the only "
        "prime whose states are built (states)",
    )


def _selected(args, known):
    wanted = [d for d in args.datasets.split(",") if d]
    return [k for k in known if not wanted or k in wanted]


def build_ivf(args):
    from . import ivf

    for name in [d for d in args.datasets.split(",") if d] or DEFAULT_SEARCH:
        ds = Dataset(name)
        ds.require(ds.corpus, ds.queries, ds.qrels)
        xb = ivf.read_bin(ds.corpus, np.float32)
        cap = default_query_cap(name) or None
        xq = np.ascontiguousarray(ivf.read_bin(ds.queries, np.float32, cap))
        metric = "l2" if distance(name) == "l2" else "ip"
        truth = ivf.query_truth(ds.truth, xq, xb, faiss_metric(metric))
        tune = None
        if ds.tune_queries.is_file():
            xt = np.ascontiguousarray(ivf.read_bin(ds.tune_queries, np.float32))
            tune = (xt, ivf.query_truth(ds.tune_truth, xt, xb, faiss_metric(metric)))
        qrels = np.asarray(ivf.read_bin(ds.qrels, np.int32, len(xq)))
        prime = args.prime or ivf.DEFAULT_PRIME
        mine = ds.ivf_indexes(prime)
        place = dict(target=args.target_recall, chunks=args.chunks, truth=truth, prime=prime, tune=tune)
        if args.chunks and mine and not args.force:
            if ds.ivf_indexes(prime, args.chunks):
                print(f"[skip] {name}: p={prime} index with C={args.chunks} exists", file=sys.stderr)
            else:
                ivf.replace(mine[0], xb, xq, qrels, keep_source=True, **place)
            continue
        if mine and not args.force:
            print(f"[skip] {name}: IVF index for p={prime} exists at {mine[0]}", file=sys.stderr)
            continue
        others = ds.ivf_indexes()
        if others and not args.force:
            print(f"[ivf] {name}: p={prime} index from the clusters of {others[0]}", file=sys.stderr)
            ivf.replace(others[0], xb, xq, qrels, **place)
            continue
        for old in mine:
            shutil.rmtree(old)
        ivf.build(name, xb, xq, qrels, metric, ds.ivf_dir, **place)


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
    client = core.ensure(["client"]) / "search/client"
    names = _selected(args, sorted(p.name for p in core.DATASETS.iterdir() if p.is_dir()))
    common = ["--threads", 0]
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
            run([client, "--mode", "build", "--corpus", ds.corpus, "--state", state, *extra, *common])


def build_compass(args):
    from . import baselines as compass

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


FIELDS = ["dataset", "C", "stage", "recall_exact", "mrr_at10"]
INDEX_FIELDS = [
    "dataset",
    "prime",
    "chunks",
    "chunks_fixed",
    "clusters",
    "query_recall",
    "query_recall_float",
    "qrels_mrr",
    "points",
]


def add_quality_arguments(p):
    p.add_argument("--datasets", default="deep1b-10M,ms_marco,tripclick")
    p.add_argument("--primes", default="7340033,65537")
    p.add_argument("--label")


def chunk_counts(K, D, chosen, max_factor):
    out = set()
    for k in range(-8, int(4 * math.log2(max_factor)) + 1):
        B, C = ivf.chunk_layout(K, max(1, round(chosen * 2 ** (k / 4))))
        if B * D <= ivf.MAX_WIDTH:
            out.add(C)
    return sorted(out)


def run_quality(args):
    params = {k: v for k, v in vars(args).items() if k != "func"}
    primes = [int(p) for p in args.primes.split(",") if p]
    rows, indexes = [], []
    with core.start("quality", params, args.label) as rec:
        for name in [d for d in args.datasets.split(",") if d]:
            ds = Dataset(name)
            for folder in ds.ivf_indexes():
                m = ivf_meta(folder)
                indexes.append({k: m.get(k, "") for k in INDEX_FIELDS} | {"dataset": name})
            folder = ds.single_ivf()
            meta = ivf_meta(folder)
            xb = ivf.read_bin(ds.corpus, np.float32)
            xq = np.ascontiguousarray(ivf.read_bin(ds.queries, np.float32, default_query_cap(name) or None))
            truth = np.asarray(ivf.read_bin(ds.truth, np.int32, len(xq)))
            qrels = np.asarray(ivf.read_bin(ds.qrels, np.int32, len(xq)))
            counts = chunk_counts(meta["clusters"], meta["dim"], meta["chunks"], 3.0)
            print(f"[quality] {name}: K={meta['clusters']} C in {counts}", file=sys.stderr)
            log = lambda msg, n=name: print(f"[quality] {n}: {msg}", file=sys.stderr, flush=True)
            for r in ivf.quality_sweep(folder, xb, xq, truth, qrels, counts, primes, log):
                rows.append({"dataset": name, **r})
            for path, fields, data in (
                (rec.path("quality.csv"), FIELDS, rows),
                (rec.path("indexes.csv"), INDEX_FIELDS, indexes),
            ):
                core.write_csv(path, data, fields, 5)


DEFAULT_DATASETS = "deep1b-10M,ms_marco,tripclick"
SETUP_FIELDS = ["dataset", "stage", "seconds", "detail"]


def add_setup_arguments(p):
    p.add_argument("--datasets", default=DEFAULT_DATASETS)
    p.add_argument("--label")


def _paper_index(ds, prime):
    folder = ds.single_ivf(prime, None)
    meta = json.loads((folder / "meta.json").read_text())
    return folder, meta


def _index_stages(name, meta, record):
    import faiss
    from . import ivf

    ds = Dataset(name)
    xb = ivf.read_bin(ds.corpus, np.float32)
    metric = faiss.METRIC_L2 if meta["metric"] == "l2" else faiss.METRIC_INNER_PRODUCT
    N, D = xb.shape
    K = ivf.num_clusters(N, meta["k_factor"])
    if K != meta["clusters"]:
        raise SystemExit(f"{name}: K={K}, but the paper index has {meta['clusters']} clusters")
    log = lambda msg: print(f"[setup] {name}: {msg}", file=sys.stderr, flush=True)

    t = time.time()
    centroids, assign, cand, cost, M, _ = ivf.train_balanced(
        xb, K, metric, meta["balance"], meta["refine"], 20, meta["seed"], 128, log
    )
    rows, _, _ = ivf.fill_rows(assign, cand, cost, K, M)
    del assign, cand, cost
    ivf.top_up(rows, centroids, xb, metric)
    record(name, "clustering", time.time() - t, f"K={K} x {M} rows")

    if meta.get("router_reps"):
        t = time.time()
        ivf.sub_centroids(xb, rows, meta["router_reps"], meta["seed"])
        record(name, "router", time.time() - t, f"R={meta['router_reps']}")

    quantizer = faiss.IndexFlat(D, metric)
    quantizer.add(np.ascontiguousarray(centroids, dtype=np.float32))
    t = time.time()
    ivf.place_clusters(quantizer, xb, meta["chunks"], meta["seed"])
    record(name, "placement", time.time() - t, f"C={meta['chunks']}")


def _encryption(client, name, folder, scratch, log_path, record):
    ds = Dataset(name)
    state = scratch / name / "impress_state.bin"
    state.parent.mkdir(parents=True, exist_ok=True)
    t = time.time()
    run(
        [
            client,
            "--mode",
            "build",
            "--corpus",
            ds.corpus,
            "--state",
            state,
            "--ivf-index",
            folder,
            "--prime",
            "65537",
            "--threads",
            "0",
        ],
        log=log_path,
        quiet=True,
    )
    wall = time.time() - t
    text = log_path.read_text()
    build_ms = float(re.search(r"BuildMatrix: ([0-9.e+]+) ms", text).group(1))
    encode_ms = float(re.search(r"Chunked EMVP payload generation: ([0-9.e+]+) ms", text).group(1))
    record(
        name,
        "encryption",
        (build_ms + encode_ms) / 1e3,
        f"quantize {build_ms / 1e3:.1f} s + encode {encode_ms / 1e3:.1f} s; "
        f"process {wall:.1f} s incl. reading the database",
    )
    shutil.rmtree(state.parent)


def _setup_load(build_dir, client, backend, name, state, log_dir, record):
    threads = CPU_SERVER_THREADS if backend == "cpu" else PIM_SERVER_THREADS
    log_dir.mkdir(parents=True, exist_ok=True)
    server = LocalServer(_server_cmd(build_dir, backend, threads), log_dir / f"server_{backend}_{name}.log")
    try:
        _drop_page_cache()
        load_log = log_dir / f"load_{backend}_{name}.log"
        _load(client, state, load_log, server)
        total_ms = float(re.search(r"Server load of .*: ([0-9.]+) ms", load_log.read_text()).group(1))
        text = "\n".join(server.new_lines())
        read_ms = float(re.search(r"payload file read \(([0-9.]+) ms\)", text).group(1))
        step = (
            re.search(r"preload=([0-9.]+) ms", text)
            if backend == "pim"
            else re.search(r"converted to double once \(([0-9.]+) ms\)", text)
        )
        what = "packing + DPU transfer" if backend == "pim" else "conversion to double"
        record(
            name,
            f"load_{backend}",
            float(step.group(1)) / 1e3,
            f"{what}; file read {read_ms / 1e3:.1f} s before it; " f"whole load {total_ms / 1e3:.1f} s",
        )
    finally:
        server.stop()


def run_setup(args):
    import os

    os.environ["EMVP_PIM_SPLIT"] = "blocks"
    names = [d for d in args.datasets.split(",") if d]
    params = {k: v for k, v in vars(args).items() if k != "func"}
    build_dir = core.ensure(["client", "server"])
    client = build_dir / "search/client"
    with core.start("setup", params, args.label) as rec:
        rows = []

        def record(name, stage, seconds, detail):
            rows.append({"dataset": name, "stage": stage, "seconds": round(seconds, 2), "detail": detail})
            print(f"[setup] {name} {stage}: {seconds:.1f} s ({detail})", file=sys.stderr, flush=True)
            core.write_csv(rec.path("setup.csv"), rows, SETUP_FIELDS)

        scratch = rec.path("scratch")
        for name in names:
            ds = Dataset(name)
            folder, meta = _paper_index(ds, 65537)
            state, payload = Dataset.ivf_state(folder)
            ds.require(ds.corpus, state, payload)
            _index_stages(name, meta, record)
            _encryption(client, name, folder, scratch, rec.path("logs", f"encrypt_{name}.log"), record)
            _setup_load(build_dir, client, "pim", name, state, rec.path("logs"), record)
        shutil.rmtree(scratch, ignore_errors=True)
