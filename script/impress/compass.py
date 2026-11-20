"""Compass (OSDI'25, third_party/compass) and its HE-cluster baseline on the
IMPRESS datasets, prepared from scratch (`impress.py prepare compass`).

Everything is derived from datasets/<name>/ into datasets/<name>/compass/:
  base.fvecs, queries.fvecs, gt.ivecs   corpus, test queries, their truth
                                        (qrels for text, exhaustive top-10 for DEEP1B)
  hnsw.index, pq.index                  faiss HNSW and PQ indexes (inner product;
                                        all three datasets are unit-norm)
  config_ring.json, cluster_config.json configs for the Compass binaries
                                        (COMPASS_CONFIG / COMPASS_CLUSTER_CONFIG)
  snap/                                 ORAM client/server states (compass_init)
  cluster/                              HE-cluster centroids, assignment (each vector
                                        in its 2 nearest clusters) and plaintext
                                        top-10 (kmeans_cluster; HE is exact)
Compass's own parameters are used for the closest of its datasets (PRESETS).
"""
import json
import math
import os
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np

from . import paths
from .datasets import Dataset, default_query_cap, is_deep1b

BIN = paths.BUILD / "compass" / "build"
# Compass's config_ring.json / cluster config for its closest dataset: MS MARCO
# -> msmarco, TripClick -> trip, DEEP1B -> sift (HNSW M / efConstruction, search
# ef's, cached ORAM levels, PQ sub-quantizers).
PRESETS = {
    "msmarco": dict(M=128, ef_construction=200, ef_spec=8, ef_neighbor=24, ef_search=48,
                    oram_cached_levels=6, pq_m=32),
    "trip": dict(M=128, ef_construction=160, ef_spec=6, ef_neighbor=24, ef_search=36,
                 oram_cached_levels=6, pq_m=32),
    "sift": dict(M=64, ef_construction=80, ef_spec=4, ef_neighbor=12, ef_search=20,
                 oram_cached_levels=4, pq_m=8),
}
# The paper's Compass operating points (search settings and PQ size on top of
# the preset; graph and ORAM state unchanged), chosen 2026-11-19 with
# test_compass_accuracy near IMPRESS's recall (about 0.91):
#   DEEP1B-10M  the SIFT preset keeps 12 of up to 128 neighbours per step with
#               8-byte PQ codes for 96 dims: 0.91 recall only at ef 128
#               (~44 round trips); 24 neighbours, 16-byte codes: 0.919 at ef 40.
#   TripClick   preset recall jumps 0.80 -> 0.94 between ef steps (ef_spec 6);
#               ef_spec 4, 28 neighbours: 0.910 at ef 12.
#   MS MARCO    Compass's own preset; ef 36 (0.922).
OPERATING = {
    "deep1b-10M": dict(ef_search=40, ef_spec=8, ef_neighbor=24, pq_m=16),
    "tripclick": dict(ef_search=12, ef_spec=4, ef_neighbor=28),
    "ms_marco": dict(ef_search=36),
}
ORAM = dict(integrity=False, dummy_size=64, real_bucket_size=32, evict_rate=36,
            ef_lowest_cached_layer=2, ef_upper_steps=1)
# HE-cluster: Compass's TripClick setting (1500 centroids of at most 2000
# vectors); other datasets scale it as sqrt(2N) centroids, at most 4/3 of that each.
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
    """Preset of Compass's closest dataset with the paper's operating point."""
    return {**PRESETS[preset_name(name)], **OPERATING.get(name, {})}


def cluster_sizes(name, n):
    if name.startswith("tripclick"):
        return TRIP_CLUSTERS
    nc = round(math.sqrt(2 * n))
    return nc, round(4 * nc / 3)


def out_dir(name):
    return Dataset(name).dir / "compass"


def key(name):
    """Dataset key inside the generated configs."""
    return "impress_" + name.replace("-", "_")


# ----------------------------------------------------------------- conversion


def _read_bin(path, dtype, rows=None):
    n, d = (int(v) for v in np.fromfile(path, dtype=np.int32, count=2))
    rows = n if rows is None else min(rows, n)
    return np.memmap(path, dtype=dtype, mode="r", offset=8, shape=(n, d))[:rows]


def _write_vecs(path, array, dtype, chunk=1 << 18):
    """fvecs/ivecs: every row prefixed with its dimension (int32)."""
    n, d = array.shape
    tmp = Path(str(path) + ".tmp")
    with open(tmp, "wb") as f:
        for s in range(0, n, chunk):
            block = np.asarray(array[s:s + chunk], dtype=dtype)
            out = np.empty((len(block), d + 1), dtype=np.int32)
            out[:, 0] = d
            out[:, 1:] = block.view(np.int32)
            out.tofile(f)
    tmp.replace(path)


def test_queries(ds):
    """Evaluation queries (as in `run search`) and their truth for Compass."""
    cap = default_query_cap(ds.name) or None
    xq = _read_bin(ds.queries, np.float32, cap)
    # DEEP1B: exhaustive top-10 (written by `prepare ivf`); text: qrels.
    gt = _read_bin(ds.truth if is_deep1b(ds.name) else ds.qrels, np.int32, len(xq))
    if len(gt) < len(xq):
        raise SystemExit(f"{ds.name}: truth has {len(gt)} rows for {len(xq)} queries")
    return xq, gt


def convert(ds, out):
    out.mkdir(parents=True, exist_ok=True)
    xb = _read_bin(ds.corpus, np.float32)
    if not (out / "base.fvecs").is_file():
        print(f"[compass] {ds.name}: base.fvecs ({len(xb):,} x {xb.shape[1]})", flush=True)
        _write_vecs(out / "base.fvecs", xb, np.float32)
    xq, gt = test_queries(ds)
    _write_vecs(out / "queries.fvecs", xq, np.float32)
    _write_vecs(out / "gt.ivecs", gt, np.int32)
    return len(xb), xb.shape[1], len(xq)


def build_indexes(name, out, p):
    import faiss

    xb = _read_bin(Dataset(name).corpus, np.float32)
    n, dim = xb.shape
    if not (out / "hnsw.index").is_file():
        print(f"[compass] {name}: HNSW M={p['M']} efConstruction={p['ef_construction']}",
              flush=True)
        hnsw = faiss.IndexHNSWFlat(dim, p["M"], faiss.METRIC_INNER_PRODUCT)
        hnsw.hnsw.efConstruction = p["ef_construction"]
        for s in range(0, n, 1 << 20):
            hnsw.add(np.ascontiguousarray(xb[s:s + (1 << 20)]))
            print(f"[compass] {name}: HNSW {min(n, s + (1 << 20)):,}/{n:,}", flush=True)
        faiss.write_index(hnsw, str(out / "hnsw.index.tmp"))
        os.replace(out / "hnsw.index.tmp", out / "hnsw.index")
        del hnsw
    pq_path = out / "pq.index"
    if pq_path.is_file() and faiss.read_index(str(pq_path)).pq.M != p["pq_m"]:
        pq_path.unlink()   # built for another PQ size (operating point changed)
    if not pq_path.is_file():
        print(f"[compass] {name}: PQ m={p['pq_m']}", flush=True)
        pq = faiss.IndexPQ(dim, p["pq_m"], 8, faiss.METRIC_INNER_PRODUCT)
        rng = np.random.default_rng(0)
        sample = np.sort(rng.choice(n, min(n, 262144), replace=False))
        pq.train(np.ascontiguousarray(xb[sample]))
        for s in range(0, n, 1 << 20):
            pq.add(np.ascontiguousarray(xb[s:s + (1 << 20)]))
        faiss.write_index(pq, str(out / "pq.index.tmp"))
        os.replace(out / "pq.index.tmp", out / "pq.index")


def _assignment_shape(path):
    """(clusters, largest cluster) of a kmeans_cluster assignment file."""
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
    ring = {k: {**ORAM, "base_size": n, "num_levels": levels,
                "oram_cached_levels": p["oram_cached_levels"],
                "block_size": 2 + dim + 2 * p["M"], "dim": dim,
                "ef_spec": p["ef_spec"], "ef_neighbor": p["ef_neighbor"],
                "ef_search": p["ef_search"], "M": p["M"],
                "index_path": str(out / "hnsw.index"), "pq_path": str(out / "pq.index"),
                "base_path": str(out / "base.fvecs"), "query_path": str(out / "queries.fvecs"),
                "gt_path": str(out / "gt.ivecs"),
                "buckets_path": str(snap / "server" / "buckets.bin"),
                "graph_cache_path": str(snap / "client" / "graph_cache.bin"),
                "hash_path": str(snap / "client" / "hash.bin"),
                "metadata_path": str(snap / "client" / "metadata.bin"),
                "pos_map_path": str(snap / "client" / "position_map.bin"),
                "block_map_path": str(snap / "client" / "block_mapping.bin")}}
    (out / "config_ring.json").write_text(json.dumps(ring, indent=2) + "\n")
    cluster = out / "cluster"
    target_nc, max_nodes = cluster_sizes(name, n)
    nc, per_cluster = target_nc, max_nodes
    if (cluster / "assignment.bin").is_file():
        nc, per_cluster = _assignment_shape(cluster / "assignment.bin")
    cfg = {k: {"base_path": str(out / "base.fvecs"), "query_path": str(out / "queries.fvecs"),
               "gt_path": str(out / "gt.ivecs"), "dim": dim,
               "config_n_centroids": target_nc, "config_max_nodes_per_centroids": max_nodes,
               "nc": nc, "node_per_cluster": per_cluster,
               "centroid_path": str(cluster / "centroids.index"),
               "result_path": str(cluster / "top10.ivecs"),
               "assignment_path": str(cluster / "assignment.bin")}}
    (out / "cluster_config.json").write_text(json.dumps(cfg, indent=2) + "\n")


def env(name):
    out = out_dir(name)
    return {**os.environ, "COMPASS_CONFIG": str(out / "config_ring.json"),
            "COMPASS_CLUSTER_CONFIG": str(out / "cluster_config.json")}


def tool(binary):
    path = BIN / binary
    if not path.is_file():
        raise SystemExit(f"missing {path}: run `make compass`")
    return path


def _run(cmd, name, log):
    print("$ " + " ".join(map(str, cmd)), flush=True)
    with open(log, "a") as f:
        subprocess.run([str(c) for c in cmd], cwd=BIN, env=env(name), stdout=f,
                       stderr=subprocess.STDOUT, check=True)


def prepare(name, force=False, he_only=False):
    """Convert, index, initialise Compass and cluster for HE-cluster (skips
    finished steps unless force). he_only: HE-cluster files only (large DEEP1B
    sizes, where only its cost is estimated)."""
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
        write_configs(name, out, n, dim, p)   # real cluster count and size
    if he_only:
        return out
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
