#!/usr/bin/env python3
"""Vanilla plaintext HNSW search baseline.

For each configured dataset, builds (or loads cached) a FAISS HNSW index
over corpus.fbin, runs index.search(queries, k), computes MRR@k against
qrels.ibin, and reports per-query latency (with an optional simulated
client-server RTT constant added).

Caches the built HNSW index next to corpus.fbin so re-runs are fast.
"""
from __future__ import annotations

import argparse
import struct
import time
from pathlib import Path

import numpy as np
import faiss

HEADER = 8


def read_fbin(path: Path) -> np.ndarray:
    with path.open("rb") as f:
        rows, dim = struct.unpack("<II", f.read(HEADER))
        data = np.fromfile(f, dtype="<f4", count=rows * dim)
    return data.reshape(rows, dim)


def memmap_fbin(path: Path) -> np.ndarray:
    with path.open("rb") as f:
        rows, dim = struct.unpack("<II", f.read(HEADER))
    return np.memmap(path, dtype="<f4", mode="r", offset=HEADER, shape=(rows, dim))


def read_ibin(path: Path) -> np.ndarray:
    with path.open("rb") as f:
        rows, dim = struct.unpack("<II", f.read(HEADER))
        data = np.fromfile(f, dtype="<i4", count=rows * dim)
    return data.reshape(rows, dim)


def build_or_load_hnsw(corpus: Path, m: int, ef_c: int,
                       external_index: Path | None = None,
                       rebuild: bool = False,
                       chunk: int = 50_000) -> faiss.Index:
    if not rebuild and external_index is not None and external_index.exists():
        print(f"  loading pre-built HNSW: {external_index}")
        return faiss.read_index(str(external_index))
    cache = corpus.with_name(corpus.stem + f".hnsw_M{m}_ip.index")
    if not rebuild and cache.exists():
        print(f"  loading cached HNSW: {cache}")
        return faiss.read_index(str(cache))

    base = memmap_fbin(corpus)
    rows, dim = base.shape
    print(f"  building HNSW (rows={rows}, dim={dim}, M={m}, efC={ef_c}) — this can take a while")
    index = faiss.IndexHNSWFlat(dim, m, faiss.METRIC_INNER_PRODUCT)
    index.hnsw.efConstruction = ef_c
    for start in range(0, rows, chunk):
        end = min(rows, start + chunk)
        index.add(np.ascontiguousarray(base[start:end], dtype=np.float32))
        print(f"    added {end}/{rows}", flush=True)
    faiss.write_index(index, str(cache))
    print(f"  saved cache: {cache}")
    return index


def compute_mrr(retrieved: np.ndarray, qrels: np.ndarray, k: int) -> float:
    rrs = []
    for q in range(retrieved.shape[0]):
        rel = {int(p) for p in qrels[q] if int(p) >= 0}
        if not rel:
            continue
        rr = 0.0
        for i, pid in enumerate(retrieved[q][:k]):
            if int(pid) in rel:
                rr = 1.0 / (i + 1)
                break
        rrs.append(rr)
    return float(np.mean(rrs)) if rrs else 0.0


ROOT = Path(__file__).resolve().parents[1] / "datasets"
COMPASS = Path("/home/ubuntu/mpoki/compass/data/dataset")

# `external_index`: optional path to a pre-built FAISS HNSW index. If set and
# present on disk, it's loaded directly — avoids the multi-hour build. Compass's
# datasets share passage order with IMPRESS's, so retrieved offsets line up with
# IMPRESS's qrels.ibin.
DATASETS = {
    "TripClick":  {"dir": ROOT / "tripclick",  "m": 128, "ef_search": 36,
                   "external_index": COMPASS / "trip_distilbert/hnsw_128_160_2_ip.index"},
    "MS MARCO":   {"dir": ROOT / "ms_marco",   "m": 128, "ef_search": 48,
                   "external_index": COMPASS / "msmarco_impress/hnsw_128_ip.index"},
    "DEEP1B-10M": {"dir": ROOT / "deep1b-10M", "m": 64,  "ef_search": 48,
                   "external_index": COMPASS / "deep1b_10m/hnsw_64_ip.index"},
}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="*", default=list(DATASETS.keys()))
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--rtt-ms", type=float, default=0.12,
                    help="Simulated client-server round-trip time added to per-query latency.")
    ap.add_argument("--ef-construction", type=int, default=200)
    ap.add_argument("--ef-search", type=int, default=None,
                    help="Override per-dataset efSearch.")
    ap.add_argument("--max-queries", type=int, default=None)
    ap.add_argument("--rebuild", action="store_true",
                    help="Ignore external_index and any cache; rebuild HNSW from corpus.fbin.")
    args = ap.parse_args()

    print(f"args: k={args.k}  rtt={args.rtt_ms} ms  ef_construction={args.ef_construction}")

    rows = []
    for name in args.datasets:
        if name not in DATASETS:
            print(f"unknown dataset: {name}; available: {list(DATASETS)}")
            continue
        cfg = DATASETS[name]
        d = cfg["dir"]
        ef_search = args.ef_search if args.ef_search is not None else cfg["ef_search"]
        print(f"\n=== {name} ({d}) ===")

        index = build_or_load_hnsw(
            d / "corpus.fbin", cfg["m"], args.ef_construction,
            external_index=None if args.rebuild else cfg.get("external_index"),
            rebuild=args.rebuild,
        )
        index.hnsw.efSearch = ef_search

        queries = read_fbin(d / "queries.fbin")
        qrels = read_ibin(d / "qrels.ibin")
        if args.max_queries is not None:
            queries = queries[: args.max_queries]
            qrels = qrels[: args.max_queries]
        print(f"  queries: {queries.shape}  qrels: {qrels.shape}  efSearch={ef_search}")

        q = np.ascontiguousarray(queries, dtype=np.float32)
        # warm-up
        index.search(q[: min(10, q.shape[0])], args.k)
        # serial per-query timing — closer to client→server reality
        nq = q.shape[0]
        t0 = time.perf_counter()
        I = np.empty((nq, args.k), dtype=np.int64)
        for i in range(nq):
            _, hits = index.search(q[i:i+1], args.k)
            I[i] = hits[0]
        elapsed = time.perf_counter() - t0
        compute_per_query = elapsed / nq
        total_per_query = compute_per_query + args.rtt_ms * 1e-3

        mrr = compute_mrr(I, qrels, args.k)
        print(f"  MRR@{args.k}        = {mrr:.4f}")
        print(f"  compute latency  = {compute_per_query*1000:.3f} ms/query")
        print(f"  total latency    = {total_per_query*1000:.3f} ms/query "
              f"({total_per_query:.4f} s, +{args.rtt_ms} ms RTT)")
        rows.append((name, total_per_query, mrr))

    print("\n=== summary (paste into plot RESULTS dict) ===")
    for name, lat, mrr in rows:
        print(f'    {name!r}: Plaintext = ({lat:.4f}, {mrr:.4f})')
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
