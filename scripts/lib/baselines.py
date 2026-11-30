"""Compass and HE-cluster baselines: prepares their inputs, runs them, records quality and latency."""

from pathlib import Path
import json
import math
import os
import struct
import subprocess
import sys
import time

import numpy as np

from . import core
from .core import Dataset, default_query_cap, is_deep1b
from .ivf import qrels_metrics, read_bin, recall_exact
from .search import network

BIN = core.BUILD / "compass" / "build"
PRESETS = {
    "msmarco": dict(
        M=128, ef_construction=200, ef_spec=8, ef_neighbor=24, ef_search=48, oram_cached_levels=6, pq_m=32
    ),
    "trip": dict(
        M=128, ef_construction=160, ef_spec=6, ef_neighbor=24, ef_search=36, oram_cached_levels=6, pq_m=32
    ),
    "sift": dict(
        M=64, ef_construction=80, ef_spec=4, ef_neighbor=12, ef_search=20, oram_cached_levels=4, pq_m=8
    ),
}
OPERATING = {
    "deep1b-10M": dict(ef_search=40, ef_spec=8, ef_neighbor=24, pq_m=16),
    "tripclick": dict(ef_search=12, ef_spec=4, ef_neighbor=28),
    "ms_marco": dict(ef_search=36),
}
ORAM = dict(
    integrity=False,
    dummy_size=64,
    real_bucket_size=32,
    evict_rate=36,
    ef_lowest_cached_layer=2,
    ef_upper_steps=1,
)
TRIP_CLUSTERS = (1500, 2000)


def preset_name(name):
    if name == "ms_marco":
        return "msmarco"
    if name.startswith("tripclick"):
        return "trip"
    if is_deep1b(name):
        return "sift"
    raise SystemExit(f"no Compass preset for {name}")


def settings(name):
    return {**PRESETS[preset_name(name)], **OPERATING.get(name, {})}


def cluster_sizes(name, n):
    if name.startswith("tripclick"):
        return TRIP_CLUSTERS
    nc = round(math.sqrt(2 * n))
    return nc, round(4 * nc / 3)


def out_dir(name):
    return Dataset(name).dir / "compass"


def key(name):
    return "impress_" + name.replace("-", "_")


def read_vecs(path, dtype):
    raw = np.fromfile(path, dtype=np.int32)
    d = int(raw[0])
    return raw.reshape(-1, d + 1)[:, 1:].copy().view(dtype)


def _write_vecs(path, array, dtype, chunk=1 << 18):
    n, d = array.shape
    tmp = Path(str(path) + ".tmp")
    with open(tmp, "wb") as f:
        for s in range(0, n, chunk):
            block = np.asarray(array[s : s + chunk], dtype=dtype)
            out = np.empty((len(block), d + 1), dtype=np.int32)
            out[:, 0] = d
            out[:, 1:] = block.view(np.int32)
            out.tofile(f)
    tmp.replace(path)


def test_queries(ds):
    cap = default_query_cap(ds.name) or None
    xq = read_bin(ds.queries, np.float32, cap)
    gt = read_bin(ds.truth if is_deep1b(ds.name) else ds.qrels, np.int32, len(xq))
    if len(gt) < len(xq):
        raise SystemExit(f"{ds.name}: truth has {len(gt)} rows for {len(xq)} queries")
    return xq, gt


def convert(ds, out):
    out.mkdir(parents=True, exist_ok=True)
    xb = read_bin(ds.corpus, np.float32)
    if not (out / "base.fvecs").is_file():
        print(f"[compass] {ds.name}: base.fvecs ({len(xb):,} x {xb.shape[1]})", flush=True)
        _write_vecs(out / "base.fvecs", xb, np.float32)
    xq, gt = test_queries(ds)
    _write_vecs(out / "queries.fvecs", xq, np.float32)
    _write_vecs(out / "gt.ivecs", gt, np.int32)
    return len(xb), xb.shape[1], len(xq)


def build_indexes(name, out, p):
    import faiss

    xb = read_bin(Dataset(name).corpus, np.float32)
    n, dim = xb.shape
    if not (out / "hnsw.index").is_file():
        print(f"[compass] {name}: HNSW M={p['M']} efConstruction={p['ef_construction']}", flush=True)
        hnsw = faiss.IndexHNSWFlat(dim, p["M"], faiss.METRIC_INNER_PRODUCT)
        hnsw.hnsw.efConstruction = p["ef_construction"]
        for s in range(0, n, 1 << 20):
            hnsw.add(np.ascontiguousarray(xb[s : s + (1 << 20)]))
            print(f"[compass] {name}: HNSW {min(n, s + (1 << 20)):,}/{n:,}", flush=True)
        faiss.write_index(hnsw, str(out / "hnsw.index.tmp"))
        os.replace(out / "hnsw.index.tmp", out / "hnsw.index")
        del hnsw
    pq_path = out / "pq.index"
    if pq_path.is_file() and faiss.read_index(str(pq_path)).pq.M != p["pq_m"]:
        pq_path.unlink()
    if not pq_path.is_file():
        print(f"[compass] {name}: PQ m={p['pq_m']}", flush=True)
        pq = faiss.IndexPQ(dim, p["pq_m"], 8, faiss.METRIC_INNER_PRODUCT)
        rng = np.random.default_rng(0)
        sample = np.sort(rng.choice(n, min(n, 262144), replace=False))
        pq.train(np.ascontiguousarray(xb[sample]))
        for s in range(0, n, 1 << 20):
            pq.add(np.ascontiguousarray(xb[s : s + (1 << 20)]))
        faiss.write_index(pq, str(out / "pq.index.tmp"))
        os.replace(out / "pq.index.tmp", out / "pq.index")


def _assignment_shape(path):
    with open(path, "rb") as f:
        (count,) = struct.unpack("<i", f.read(4))
        largest = 0
        for _ in range(count):
            _, size = struct.unpack("<ii", f.read(8))
            largest = max(largest, size)
            f.seek(4 * size, os.SEEK_CUR)
    return count, largest


def write_configs(name, out, n, dim, p):
    k = key(name)
    levels = max(1, math.ceil(math.log2(max(1, math.ceil(n / ORAM["real_bucket_size"])))))
    snap = out / "snap"
    ring = {
        k: {
            **ORAM,
            "base_size": n,
            "num_levels": levels,
            "oram_cached_levels": p["oram_cached_levels"],
            "block_size": 2 + dim + 2 * p["M"],
            "dim": dim,
            "ef_spec": p["ef_spec"],
            "ef_neighbor": p["ef_neighbor"],
            "ef_search": p["ef_search"],
            "M": p["M"],
            "index_path": str(out / "hnsw.index"),
            "pq_path": str(out / "pq.index"),
            "base_path": str(out / "base.fvecs"),
            "query_path": str(out / "queries.fvecs"),
            "gt_path": str(out / "gt.ivecs"),
            "buckets_path": str(snap / "server" / "buckets.bin"),
            "graph_cache_path": str(snap / "client" / "graph_cache.bin"),
            "hash_path": str(snap / "client" / "hash.bin"),
            "metadata_path": str(snap / "client" / "metadata.bin"),
            "pos_map_path": str(snap / "client" / "position_map.bin"),
            "block_map_path": str(snap / "client" / "block_mapping.bin"),
        }
    }
    (out / "config_ring.json").write_text(json.dumps(ring, indent=2) + "\n")
    cluster = out / "cluster"
    target_nc, max_nodes = cluster_sizes(name, n)
    nc, per_cluster = target_nc, max_nodes
    if (cluster / "assignment.bin").is_file():
        nc, per_cluster = _assignment_shape(cluster / "assignment.bin")
    cfg = {
        k: {
            "base_path": str(out / "base.fvecs"),
            "query_path": str(out / "queries.fvecs"),
            "gt_path": str(out / "gt.ivecs"),
            "dim": dim,
            "config_n_centroids": target_nc,
            "config_max_nodes_per_centroids": max_nodes,
            "nc": nc,
            "node_per_cluster": per_cluster,
            "centroid_path": str(cluster / "centroids.index"),
            "result_path": str(cluster / "top10.ivecs"),
            "assignment_path": str(cluster / "assignment.bin"),
        }
    }
    (out / "cluster_config.json").write_text(json.dumps(cfg, indent=2) + "\n")


def compass_env(name):
    out = out_dir(name)
    return {
        **os.environ,
        "COMPASS_CONFIG": str(out / "config_ring.json"),
        "COMPASS_CLUSTER_CONFIG": str(out / "cluster_config.json"),
    }


def tool(binary):
    path = BIN / binary
    if not path.is_file():
        raise SystemExit(f"missing {path}: run `make compass`")
    return path


def _run(cmd, name, log):
    print("$ " + " ".join(map(str, cmd)), flush=True)
    with open(log, "a") as f:
        subprocess.run(
            [str(c) for c in cmd],
            cwd=BIN,
            env=compass_env(name),
            stdout=f,
            stderr=subprocess.STDOUT,
            check=True,
        )


def prepare(name, force=False):
    ds = Dataset(name)
    out = out_dir(name)
    if force and out.exists():
        import shutil

        shutil.rmtree(out)
    p = settings(name)
    log = out / "prepare.log"
    n, dim, nq = convert(ds, out)
    print(f"[compass] {name}: preset {preset_name(name)}, {nq} test queries", flush=True)
    write_configs(name, out, n, dim, p)
    (out / "cluster").mkdir(exist_ok=True)
    if not (out / "cluster" / "top10.ivecs").is_file():
        print(f"[compass] {name}: HE-cluster clustering", flush=True)
        _run([tool("kmeans_cluster"), f"d={key(name)}"], name, log)
        write_configs(name, out, n, dim, p)
    build_indexes(name, out, p)
    if not (out / "snap" / "server" / "buckets.bin").is_file():
        for side in ("server", "client"):
            (out / "snap" / side).mkdir(parents=True, exist_ok=True)
        print(f"[compass] {name}: compass_init (ORAM states)", flush=True)
        _run([tool("compass_init"), f"d={key(name)}"], name, log)
    return out


if __name__ == "__main__":
    for arg in sys.argv[1:]:
        prepare(arg)


FIELDS = [
    "system",
    "dataset",
    "network",
    "queries",
    "recall_exact",
    "mrr_at10",
    "latency_ms",
    "full_latency_ms",
    "bytes",
    "rounds",
    "estimated",
    "clusters",
    "ef_search",
    "ef_spec",
    "ef_neighbor",
    "pq_m",
]
NET_MODEL = {"fast": (1.0, 3e9), "slow": (80.0, 400e6), "none": (0.0, None)}
PORT = 8123


def add_arguments(p):
    p.add_argument("--system", default="compass,he-cluster")
    p.add_argument("--datasets", default="deep1b-10M,ms_marco,tripclick")
    p.add_argument("--networks", default="fast,slow", help="fast, slow and/or none")
    p.add_argument("--latency-queries", type=int, default=20)
    p.add_argument(
        "--compass-ef",
        default="",
        help="comma-separated ef_search values for Compass (default: the "
        "operating point in config_ring.json; ef_spec / ef_neighbor / "
        "PQ always from there, see baselines.OPERATING)",
    )
    p.add_argument("--he-subsets", default="32,64,128", help="cluster counts measured for the HE-cluster fit")
    p.add_argument(
        "--he-full", action="store_true", help="run HE-cluster on all clusters instead of extrapolating"
    )
    p.add_argument("--label")


def _pair(binary, name, args, log, env=None):
    env = env or compass_env(name)
    with open(log, "a") as f:
        cmd = [str(tool(binary)), f"d={key(name)}", f"p={PORT}", *args]
        f.write("$ " + " ".join(cmd) + "\n")
        f.flush()
        server = subprocess.Popen(cmd + ["r=1"], cwd=BIN, env=env, stdout=f, stderr=subprocess.STDOUT)
        time.sleep(2)
        client = subprocess.Popen(cmd + ["r=2"], cwd=BIN, env=env, stdout=f, stderr=subprocess.STDOUT)
        while client.poll() is None:
            if server.poll() not in (None, 0):
                client.kill()
                client.wait()
                break
            time.sleep(5)
        server.wait(timeout=3600)
    if client.returncode or server.returncode:
        raise RuntimeError(f"{binary} failed for {name}; see {log}")


def _quality(name, ids):
    ds = Dataset(name)
    truth = np.asarray(read_bin(ds.truth, np.int32, len(ids)))
    rec = recall_exact(ids[: len(truth)], truth)
    mrr = "" if is_deep1b(name) else qrels_metrics(ids, np.asarray(read_bin(ds.qrels, np.int32, len(ids))))[1]
    return rec, mrr


def _comm(path, queries):
    total, switches = open(path).read().split()
    return int(total) / queries, int(switches) / 2 / queries


def run_compass(name, nets, args, rec, rows):
    out = out_dir(name)
    nq = len(read_vecs(out / "queries.fvecs", np.float32))
    cfg = json.loads((out / "config_ring.json").read_text())
    k = key(name)
    efs = [int(e) for e in args.compass_ef.split(",") if e] or [cfg[k]["ef_search"]]
    for ef in efs:
        tag = f"{name}_ef{ef}" if args.compass_ef else name
        cfg_path = rec.path(f"compass_{tag}_config.json")
        cfg_path.write_text(json.dumps({k: {**cfg[k], "ef_search": ef}}, indent=2))
        env = {**compass_env(name), "COMPASS_CONFIG": str(cfg_path)}
        acc = rec.path(f"compass_{tag}_ids.ivecs")
        _pair(
            "test_compass_accuracy",
            name,
            [f"n={nq}", f"f_accuracy={acc}"],
            rec.path("logs", f"compass_{tag}_accuracy.log"),
            env,
        )
        recall, mrr = _quality(name, read_vecs(acc, np.int32))
        base = {
            "system": "compass",
            "dataset": name,
            "recall_exact": recall,
            "mrr_at10": mrr,
            "estimated": 0,
            "clusters": "",
            "ef_search": ef,
            "ef_spec": cfg[k]["ef_spec"],
            "ef_neighbor": cfg[k]["ef_neighbor"],
            "pq_m": settings(name)["pq_m"],
        }
        print(f"[compass] {name} ef_search={ef}: recall {recall:.3f}", file=sys.stderr, flush=True)
        n = args.latency_queries
        for net in nets:
            lat = rec.path(f"compass_{tag}_{net}_lat.fvecs")
            com = rec.path(f"compass_{tag}_{net}.comm")
            with network(net):
                _pair(
                    "test_compass_ring",
                    name,
                    [f"n={n}", f"f_latency={lat}", f"f_comm={com}"],
                    rec.path("logs", f"compass_{tag}_{net}.log"),
                    env,
                )
            v = read_vecs(lat, np.float32).ravel()
            b, r = _comm(com, n)
            rows.append(
                {
                    **base,
                    "network": net,
                    "queries": n,
                    "latency_ms": float(v[:n].mean()) * 1e3,
                    "full_latency_ms": float(v[n:].mean()) * 1e3,
                    "bytes": b,
                    "rounds": r,
                }
            )


def run_he_cluster(name, nets, args, rec, rows):
    out = out_dir(name)
    cfg_path = out / "cluster_config.json"
    cfg = json.loads(cfg_path.read_text())
    k = key(name)
    total_nc = cfg[k]["nc"]
    ids = read_vecs(out / "cluster" / "top10.ivecs", np.int32)
    recall, mrr = _quality(name, ids)
    base = {
        "system": "he-cluster",
        "dataset": name,
        "recall_exact": recall,
        "mrr_at10": mrr,
        "clusters": total_nc,
    }
    n = args.latency_queries
    net0 = "fast"  # HE-cluster is measured on the fast network; the others are computed
    subsets = [total_nc] if args.he_full else [int(s) for s in args.he_subsets.split(",")]
    points = []
    for nc in subsets:
        sub = {k: {**cfg[k], "nc": min(nc, total_nc)}}
        sub_path = rec.path(f"he_{name}_nc{nc}.json")
        sub_path.write_text(json.dumps(sub))
        env = {**compass_env(name), "COMPASS_CLUSTER_CONFIG": str(sub_path)}
        lat, com = rec.path(f"he_{name}_{net0}_nc{nc}.fvecs"), rec.path(f"he_{name}_{net0}_nc{nc}.comm")
        with network(net0):
            _pair(
                "test_cluster_search",
                name,
                [f"n={n}", f"f_latency={lat}", f"f_comm={com}"],
                rec.path("logs", f"he_{name}_{net0}_nc{nc}.log"),
                env,
            )
        b, r = _comm(com, n)
        ms = float(read_vecs(lat, np.float32).sum()) * 1e3 / n
        points.append((min(nc, total_nc), ms, b, r))
    rec.path(f"he_{name}_{net0}_points.json").write_text(json.dumps(points))
    if args.he_full:
        _, ms, b, r = points[0]
    else:
        xs = np.array([p[0] for p in points], dtype=float)
        ms = float(np.polyval(np.polyfit(xs, [p[1] for p in points], 1), total_nc))
        b = float(np.polyval(np.polyfit(xs, [p[2] for p in points], 1), total_nc))
        r = points[-1][3]
    compute = ms - _network_ms(net0, b, r)
    for net in nets:
        est = (0 if args.he_full else 1) if net == net0 else 2
        rows.append(
            {
                **base,
                "network": net,
                "queries": n,
                "latency_ms": compute + _network_ms(net, b, r),
                "bytes": b,
                "rounds": r,
                "estimated": est,
            }
        )


def _network_ms(net, b, r):
    rtt, bw = NET_MODEL[net]
    return r * rtt + (b * 8 / bw * 1e3 if bw else 0.0)


def run_experiment(args):
    systems = [s for s in args.system.split(",") if s]
    nets = [n for n in args.networks.split(",") if n]
    params = {k: v for k, v in vars(args).items() if k != "func"}
    rows = []
    with core.start("baselines", params, args.label) as rec:
        for b in ("compass_init", "test_compass_ring", "test_cluster_search"):
            rec.record_binary(tool(b))
        for name in [d for d in args.datasets.split(",") if d]:
            for system in systems:
                print(f"[{system}] {name}", file=sys.stderr, flush=True)
                (run_compass if system == "compass" else run_he_cluster)(name, nets, args, rec, rows)
                core.write_csv(rec.path("results.csv"), rows, FIELDS, 6)
