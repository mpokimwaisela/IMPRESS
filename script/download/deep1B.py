#!/usr/bin/env python3
"""
Build and evaluate DEEP1B-50M in the same simple binary layout used by the MS MARCO script.

Outputs under OUT_DIR:
  corpus.fbin   uint32[N], uint32[D], then N*D float32 vectors
  queries.fbin  uint32[Q], uint32[D], then Q*D float32 vectors
  qrels.ibin    uint32[Q], uint32[K], then Q*K int32 corpus indices
  ivf_index.faiss

For DEEP1B-50M:
  N = 50,000,000
  D = 96
  Q = 10,000
  K = 100 by default

The script downloads only the first 50M database vectors from base.1B.fbin using
HTTP Range requests when supported by the server. It does not download the full 1B file.

qrels.ibin stores exact top-k nearest neighbors over the first 50M vectors using L2 distance.
Do not filter the official 1B ground truth for a 50M subset; that is not exact.
"""

from __future__ import annotations

import argparse
import struct
import time
from pathlib import Path
from typing import Optional
from urllib.request import Request, urlopen
from zipfile import ZipFile

import faiss
import numpy as np
from tqdm.auto import tqdm


# -----------------------------
# Configuration
# -----------------------------

DATA_ROOT = Path("datasets")
DEFAULT_SUBSETS = "1M,5M,10M,20M,50M"

BASE_URL = "https://storage.yandexcloud.net/yandex-research/ann-datasets/DEEP/base.1B.fbin"
QUERY_URL = "https://storage.yandexcloud.net/yandex-research/ann-datasets/DEEP/query.public.10K.fbin"

DIM = 96
NQ_EXPECTED = 10_000
TOPK = 100


def subset_label(n: int) -> str:
    if n % 1_000_000 == 0:
        return f"{n // 1_000_000}M"
    if n % 1_000 == 0:
        return f"{n // 1_000}K"
    return str(n)


def subset_dir(n: int) -> Path:
    return DATA_ROOT / f"deep1b-{subset_label(n)}"


def parse_subsets(s: str) -> list[int]:
    out: list[int] = []
    for tok in s.split(","):
        tok = tok.strip().upper()
        if not tok:
            continue
        if tok.endswith("M"):
            out.append(int(tok[:-1]) * 1_000_000)
        elif tok.endswith("K"):
            out.append(int(tok[:-1]) * 1_000)
        else:
            out.append(int(tok))
    return out

NLIST = 4096
NPROBE_VALUES = [1, 16, 32, 64, 128, 256, 512, 1024]
SEED = 12345

DOWNLOAD_CHUNK_BYTES = 256 * 1024 * 1024
INDEX_BATCH_SIZE = 50_000
TRAINING_MULTIPLIER = 256

# Exact qrels computation. Tune these for your machine.
BASE_BLOCK = 1_000_000
QUERY_BLOCK = 256


# -----------------------------
# GPU detection
# -----------------------------

def _detect_gpu() -> bool:
    try:
        return faiss.get_num_gpus() > 0 and hasattr(faiss, "StandardGpuResources")
    except Exception:
        return False


HAS_GPU = _detect_gpu()
_GPU_RES: Optional["faiss.StandardGpuResources"] = None


def gpu_res() -> Optional["faiss.StandardGpuResources"]:
    global _GPU_RES
    if not HAS_GPU:
        return None
    if _GPU_RES is None:
        _GPU_RES = faiss.StandardGpuResources()
    return _GPU_RES


# -----------------------------
# Binary I/O
# -----------------------------

def read_fbin(path: Path) -> tuple[np.memmap, int, int]:
    with path.open("rb") as f:
        header = f.read(8)
        if len(header) != 8:
            raise ValueError(f"Invalid fbin header: {path}")
        n, d = struct.unpack("<II", header)

    expected_size = 8 + n * d * 4
    actual_size = path.stat().st_size
    if actual_size != expected_size:
        raise ValueError(
            f"Invalid fbin size for {path}: expected {expected_size}, got {actual_size}"
        )

    x = np.memmap(path, dtype=np.float32, mode="r", offset=8, shape=(n, d))
    return x, n, d


def write_ibin(path: Path, arr: np.ndarray) -> None:
    if arr.dtype != np.int32:
        arr = arr.astype(np.int32)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D int array, got {arr.shape}")

    n, k = arr.shape
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as f:
        f.write(struct.pack("<II", n, k))
        f.write(arr.tobytes(order="C"))


def read_ibin(path: Path) -> np.ndarray:
    with path.open("rb") as f:
        header = f.read(8)
        if len(header) != 8:
            raise ValueError(f"Invalid ibin header: {path}")
        n, k = struct.unpack("<II", header)
        data = np.frombuffer(f.read(), dtype=np.int32)

    if data.size != n * k:
        raise ValueError(
            f"Invalid ibin size for {path}: expected {n * k} ints, got {data.size}"
        )

    return data.reshape(n, k)


def fbin_ready(path: Path, expected_n: Optional[int] = None, expected_d: Optional[int] = None) -> bool:
    if not path.exists() or path.stat().st_size < 8:
        return False
    try:
        _, n, d = read_fbin(path)
    except Exception:
        return False
    if expected_n is not None and n != expected_n:
        return False
    if expected_d is not None and d != expected_d:
        return False
    return True


def ibin_ready(path: Path, expected_n: int, expected_k: int) -> bool:
    if not path.exists() or path.stat().st_size < 8:
        return False
    try:
        with path.open("rb") as f:
            n, k = struct.unpack("<II", f.read(8))
        return n == expected_n and k == expected_k and path.stat().st_size == 8 + n * k * 4
    except Exception:
        return False


# -----------------------------
# HTTP helpers
# -----------------------------

def http_get_range(url: str, start: int, end_inclusive: int) -> bytes:
    """Fetch byte range [start, end_inclusive]. Requires server Range support."""
    req = Request(url, headers={"Range": f"bytes={start}-{end_inclusive}"})
    with urlopen(req) as resp:
        status = getattr(resp, "status", None)
        if status != 206:
            raise RuntimeError(
                f"Server did not honor Range request for {url}; HTTP status={status}. "
                "Refusing to download the full 1B file."
            )
        return resp.read()


def get_remote_header(url: str) -> tuple[int, int]:
    header = http_get_range(url, 0, 7)
    if len(header) != 8:
        raise RuntimeError(f"Could not read 8-byte header from {url}")
    return struct.unpack("<II", header)


def download_file(url: str, out_path: Path, force: bool = False) -> None:
    """Download a full small file, used for queries.fbin."""
    if out_path.exists() and not force:
        print(f"Cached: {out_path}")
        return

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")

    print(f"Downloading {url} -> {out_path}")
    with urlopen(url) as resp, tmp_path.open("wb") as f:
        total = int(resp.headers.get("Content-Length", "0") or 0)
        progress = tqdm(total=total if total > 0 else None, unit="B", unit_scale=True, desc=out_path.name)
        while True:
            chunk = resp.read(DOWNLOAD_CHUNK_BYTES)
            if not chunk:
                break
            f.write(chunk)
            progress.update(len(chunk))
        progress.close()

    tmp_path.replace(out_path)


def download_first_n_from_fbin(url: str, out_path: Path, n: int, d: int, force: bool = False) -> None:
    """Create an fbin containing the first n vectors from a remote fbin."""
    if fbin_ready(out_path, expected_n=n, expected_d=d) and not force:
        print(f"Cached: {out_path}")
        return

    remote_n, remote_d = get_remote_header(url)
    if remote_d != d:
        raise ValueError(f"Remote dimension mismatch: expected {d}, got {remote_d}")
    if remote_n < n:
        raise ValueError(f"Remote file has only {remote_n} vectors, requested {n}")

    bytes_needed = n * d * 4
    remote_data_start = 8
    remote_data_end_exclusive = remote_data_start + bytes_needed

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")

    print(f"Creating {out_path} from first {n:,} vectors of remote DEEP1B base")
    print(f"Expected payload: {bytes_needed / 1e9:.2f} GB")

    with tmp_path.open("wb") as f:
        f.write(struct.pack("<II", n, d))

        progress = tqdm(total=bytes_needed, unit="B", unit_scale=True, desc=out_path.name)
        pos = remote_data_start
        while pos < remote_data_end_exclusive:
            end = min(pos + DOWNLOAD_CHUNK_BYTES, remote_data_end_exclusive) - 1
            chunk = http_get_range(url, pos, end)
            f.write(chunk)
            progress.update(len(chunk))
            pos += len(chunk)
        progress.close()

    if tmp_path.stat().st_size != 8 + bytes_needed:
        raise RuntimeError(
            f"Incomplete output: got {tmp_path.stat().st_size}, expected {8 + bytes_needed}"
        )

    tmp_path.replace(out_path)
    print(f"Wrote {out_path}")


# -----------------------------
# Ground truth / qrels
# -----------------------------

def exact_qrels_l2(
    corpus_fbin: Path,
    queries_fbin: Path,
    out_ibin: Path,
    k: int,
    base_block: int,
    query_block: int,
    expected_n: int,
    force: bool = False,
) -> None:
    if ibin_ready(out_ibin, expected_n=NQ_EXPECTED, expected_k=k) and not force:
        print(f"Cached: {out_ibin}")
        return

    base, nb, d = read_fbin(corpus_fbin)
    queries, nq, qd = read_fbin(queries_fbin)

    if d != qd:
        raise ValueError(f"Dimension mismatch: base d={d}, query d={qd}")
    if d != DIM:
        raise ValueError(f"Expected dimension {DIM}, got {d}")
    if nb != expected_n:
        raise ValueError(f"Expected {expected_n} base vectors, got {nb}")
    if nq != NQ_EXPECTED:
        print(f"WARNING: expected {NQ_EXPECTED} queries, got {nq}")

    gt = np.empty((nq, k), dtype=np.int32)

    print(
        f"Computing exact L2 qrels over {nb:,} vectors for {nq:,} queries; "
        f"k={k}, base_block={base_block:,}, query_block={query_block} "
        f"[{'GPU' if HAS_GPU else 'CPU'}]"
    )

    if HAS_GPU:
        flat = faiss.GpuIndexFlatL2(gpu_res(), d)
    else:
        flat = faiss.IndexFlatL2(d)

    total_start = time.perf_counter()

    for qs in range(0, nq, query_block):
        qe = min(qs + query_block, nq)
        q = np.asarray(queries[qs:qe], dtype=np.float32)
        bq = qe - qs

        best_D = np.full((bq, k), np.inf, dtype=np.float32)
        best_I = np.full((bq, k), -1, dtype=np.int32)

        pbar = tqdm(total=nb, desc=f"queries {qs}:{qe}", unit="vec")
        for bs in range(0, nb, base_block):
            be = min(bs + base_block, nb)
            xb = np.asarray(base[bs:be], dtype=np.float32)

            flat.reset()
            flat.add(xb)
            D, I = flat.search(q, k)
            I = I.astype(np.int32, copy=False) + bs

            D_cat = np.concatenate([best_D, D], axis=1)
            I_cat = np.concatenate([best_I, I], axis=1)

            part = np.argpartition(D_cat, kth=k - 1, axis=1)[:, :k]
            row = np.arange(bq)[:, None]
            best_D = D_cat[row, part]
            best_I = I_cat[row, part]

            order = np.argsort(best_D, axis=1)
            best_D = best_D[row, order]
            best_I = best_I[row, order]

            pbar.update(be - bs)
        pbar.close()

        gt[qs:qe] = best_I

        elapsed = time.perf_counter() - total_start
        print(f"Finished {qe}/{nq} queries in {elapsed / 60:.1f} min")

    write_ibin(out_ibin, gt)
    print(f"Wrote {out_ibin}")


# -----------------------------
# Metrics
# -----------------------------

def calc_gt_recall_at_k(results: np.ndarray, gt: np.ndarray, k: int) -> float:
    """Recall@k against exact top-k ground truth, using the first k qrel entries."""
    total = 0.0
    for i in range(results.shape[0]):
        truth = set(map(int, gt[i, :k]))
        pred = set(map(int, results[i, :k]))
        total += len(pred & truth) / k
    return total / results.shape[0] if results.shape[0] else 0.0


def calc_mrr_at_k(results: np.ndarray, gt: np.ndarray, k: int) -> float:
    """MRR@k where any of the exact top-k qrels counts as relevant."""
    total = 0.0
    for i in range(results.shape[0]):
        truth = set(map(int, gt[i, :k]))
        for rank, idx in enumerate(results[i, :k], 1):
            if int(idx) in truth:
                total += 1.0 / rank
                break
    return total / results.shape[0] if results.shape[0] else 0.0


# -----------------------------
# IVF evaluation
# -----------------------------

def build_or_load_ivf(
    corpus_fbin: Path,
    index_path: Path,
    nlist: int,
    force_rebuild: bool = False,
    metric: str = "L2",
) -> faiss.Index:
    base, nb, d = read_fbin(corpus_fbin)

    faiss_metric = faiss.METRIC_L2 if metric == "L2" else faiss.METRIC_INNER_PRODUCT

    if index_path.exists() and not force_rebuild:
        print(f"Loading IVF index: {index_path} [{'GPU' if HAS_GPU else 'CPU'}]")
        cpu_index = faiss.read_index(str(index_path))
        if cpu_index.ntotal != nb:
            raise ValueError(
                f"Index ntotal mismatch: index={cpu_index.ntotal}, corpus={nb}. "
                "Use --force-index to rebuild."
            )
        return faiss.index_cpu_to_gpu(gpu_res(), 0, cpu_index) if HAS_GPU else cpu_index

    print(f"Building IVF index: IVF{nlist},Flat with METRIC_{metric} [{'GPU' if HAS_GPU else 'CPU'}]")
    cpu_index = faiss.index_factory(d, f"IVF{nlist},Flat", faiss_metric)
    index = faiss.index_cpu_to_gpu(gpu_res(), 0, cpu_index) if HAS_GPU else cpu_index

    sample_n = min(TRAINING_MULTIPLIER * nlist, nb)
    rng = np.random.default_rng(SEED)
    if sample_n < nb:
        train_ids = rng.choice(nb, size=sample_n, replace=False)
        train_ids.sort()
        train_x = np.asarray(base[train_ids], dtype=np.float32)
    else:
        train_x = np.asarray(base[:sample_n], dtype=np.float32)

    print(f"Training IVF on {sample_n:,} samples...")
    index.train(train_x)

    print("Adding corpus to index...")
    for start in tqdm(range(0, nb, INDEX_BATCH_SIZE), desc="Indexing", unit="vec"):
        end = min(start + INDEX_BATCH_SIZE, nb)
        index.add(np.asarray(base[start:end], dtype=np.float32))

    to_save = faiss.index_gpu_to_cpu(index) if HAS_GPU else index
    faiss.write_index(to_save, str(index_path))
    print(f"Saved IVF index: {index_path}")
    return index


def eval_ivf(
    corpus_fbin: Path,
    queries_fbin: Path,
    qrels_ibin: Path,
    index_path: Path,
    nlist: int,
    nprobe_values: list[int],
    force_index: bool = False,
    metric: str = "L2",
) -> None:
    _, nb, d = read_fbin(corpus_fbin)
    queries, nq, qd = read_fbin(queries_fbin)
    qrels = read_ibin(qrels_ibin)

    if d != qd:
        raise ValueError(f"Dimension mismatch: corpus d={d}, query d={qd}")
    if qrels.shape[0] != nq:
        raise ValueError(f"qrels/query count mismatch: qrels={qrels.shape[0]}, queries={nq}")
    if qrels.shape[1] < TOPK:
        raise ValueError(f"qrels must contain at least {TOPK} neighbors, got {qrels.shape[1]}")

    eval_queries = np.asarray(queries, dtype=np.float32)
    exact_I = qrels[:, :TOPK]

    index = build_or_load_ivf(corpus_fbin, index_path, nlist=nlist, force_rebuild=force_index, metric=metric)
    print(f"Index: {index.ntotal:,} vectors")

    print("\nFor DEEP1B-50M, qrels are exact L2 nearest-neighbor IDs, not human relevance labels.")
    print("GT metrics and ANN metrics are therefore nearest-neighbor recall against exact qrels.")
    print(
        f"{'method':>8} {'nprobe':>8} {'GT-R@10':>10} {'GT-MRR@100':>13} "
        f"{'ANN-R@10':>10} {'ANN-R@100':>10} {'QPS':>10}"
    )
    print("-" * 86)

    # The exact row uses qrels as the exact result set.
    print(
        f"{'exact':>8} {'-':>8} "
        f"{1.0:>10.4f} {1.0:>13.4f} "
        f"{1.0:>10.4f} {1.0:>10.4f} "
        f"{'cached':>10}"
    )

    for nprobe in nprobe_values:
        if nprobe > nlist:
            continue
        index.nprobe = nprobe

        t0 = time.perf_counter()
        _, I = index.search(eval_queries, TOPK)
        elapsed = time.perf_counter() - t0
        qps = nq / elapsed if elapsed > 0 else float("inf")

        gt_r10 = calc_gt_recall_at_k(I, exact_I, 10)
        gt_mrr100 = calc_mrr_at_k(I, exact_I, 100)
        ann_r10 = gt_r10
        ann_r100 = calc_gt_recall_at_k(I, exact_I, 100)

        print(
            f"{'ivf':>8} {nprobe:>8} "
            f"{gt_r10:>10.4f} {gt_mrr100:>13.4f} "
            f"{ann_r10:>10.4f} {ann_r100:>10.4f} "
            f"{qps:>10.1f}"
        )

    print("=" * 86)


def eval_ivf_ip(
    corpus_fbin: Path,
    queries_fbin: Path,
    qrels_ibin: Path,
    out_dir: Path,
    nlist: int,
    nprobe_values: list[int],
    force_index: bool = False,
) -> None:
    """Evaluate IP-based index against L2 ground truth qrels."""
    index_path = out_dir / "ivf_index_ip.faiss"
    print("\n" + "=" * 86)
    print("Evaluating with INNER PRODUCT metric (against L2 ground truth qrels)")
    print("=" * 86)
    eval_ivf(
        corpus_fbin,
        queries_fbin,
        qrels_ibin,
        index_path,
        nlist=nlist,
        nprobe_values=nprobe_values,
        force_index=force_index,
        metric="IP",
    )


# -----------------------------
# Info & Analysis
# -----------------------------

def print_info(out_dir: Path) -> None:
    for name in ["corpus.fbin", "queries.fbin"]:
        path = out_dir / name
        if path.exists():
            _, n, d = read_fbin(path)
            size_gb = path.stat().st_size / 1e9
            print(f"{name}: n={n:,}, d={d}, size={size_gb:.2f} GB")
        else:
            print(f"{name}: missing")

    qrels_path = out_dir / "qrels.ibin"
    if qrels_path.exists():
        with qrels_path.open("rb") as f:
            n, k = struct.unpack("<II", f.read(8))
        size_mb = qrels_path.stat().st_size / 1e6
        print(f"qrels.ibin: n={n:,}, k={k}, size={size_mb:.2f} MB")
    else:
        print("qrels.ibin: missing")

    index_path = out_dir / "ivf_index.faiss"
    if index_path.exists():
        size_gb = index_path.stat().st_size / 1e9
        print(f"ivf_index.faiss: size={size_gb:.2f} GB")
    else:
        print("ivf_index.faiss: missing")


def analyze_vectors(out_dir: Path, sample_size: int = 100_000) -> None:
    """Analyze and print statistics about vector ranges."""
    corpus_fbin = out_dir / "corpus.fbin"
    queries_fbin = out_dir / "queries.fbin"
    
    print("\n" + "=" * 86)
    print("Vector Range Analysis")
    print("=" * 86)
    
    # Analyze corpus
    if corpus_fbin.exists():
        base, nb, d = read_fbin(corpus_fbin)
        print(f"\nCorpus vectors ({nb:,} vectors, dim={d}):")
        
        # Sample vectors to avoid loading all into memory
        n_samples = min(sample_size, nb)
        sample_indices = np.linspace(0, nb - 1, n_samples, dtype=int)
        sample = np.asarray(base[sample_indices], dtype=np.float32)
        
        corpus_min = sample.min()
        corpus_max = sample.max()
        corpus_mean = sample.mean()
        corpus_std = sample.std()
        
        print(f"  Min value:  {corpus_min:.6f}")
        print(f"  Max value:  {corpus_max:.6f}")
        print(f"  Mean value: {corpus_mean:.6f}")
        print(f"  Std dev:    {corpus_std:.6f}")
        print(f"  Range:      [{corpus_min:.6f}, {corpus_max:.6f}]")
        print(f"  (sampled from {n_samples:,} vectors)")
    else:
        print(f"\nCorpus vectors: missing")
    
    # Analyze queries
    if queries_fbin.exists():
        queries, nq, qd = read_fbin(queries_fbin)
        print(f"\nQuery vectors ({nq:,} vectors, dim={qd}):")
        
        # Sample queries
        n_samples = min(sample_size, nq)
        sample_indices = np.linspace(0, nq - 1, n_samples, dtype=int)
        sample = np.asarray(queries[sample_indices], dtype=np.float32)
        
        query_min = sample.min()
        query_max = sample.max()
        query_mean = sample.mean()
        query_std = sample.std()
        
        print(f"  Min value:  {query_min:.6f}")
        print(f"  Max value:  {query_max:.6f}")
        print(f"  Mean value: {query_mean:.6f}")
        print(f"  Std dev:    {query_std:.6f}")
        print(f"  Range:      [{query_min:.6f}, {query_max:.6f}]")
        print(f"  (sampled from {n_samples:,} vectors)")
    else:
        print(f"\nQuery vectors: missing")
    
    print("=" * 86)


# -----------------------------
# CLI
# -----------------------------

def run_subset(n_subset: int, args: argparse.Namespace) -> None:
    out_dir = subset_dir(n_subset)
    corpus_fbin = out_dir / "corpus.fbin"
    queries_fbin = out_dir / "queries.fbin"
    qrels_ibin = out_dir / "qrels.ibin"
    index_path = out_dir / "ivf_index.faiss"

    print("\n" + "=" * 86)
    print(f"Subset: {subset_label(n_subset)} ({n_subset:,} vectors)  ->  {out_dir}")
    print("=" * 86)

    if args.mode in {"download", "all"}:
        download_first_n_from_fbin(
            BASE_URL,
            corpus_fbin,
            n=n_subset,
            d=DIM,
            force=args.force_download,
        )
        download_file(QUERY_URL, queries_fbin, force=args.force_download)

        _, nq, qd = read_fbin(queries_fbin)
        if qd != DIM:
            raise ValueError(f"Query dimension mismatch: expected {DIM}, got {qd}")
        if nq != NQ_EXPECTED:
            print(f"WARNING: expected {NQ_EXPECTED} queries, got {nq}")

    if args.mode in {"qrels", "all"}:
        if not corpus_fbin.exists() or not queries_fbin.exists():
            raise FileNotFoundError("Missing corpus.fbin or queries.fbin; run `download` first")
        exact_qrels_l2(
            corpus_fbin,
            queries_fbin,
            qrels_ibin,
            k=args.topk,
            base_block=args.base_block,
            query_block=args.query_block,
            expected_n=n_subset,
            force=args.force_qrels,
        )

    if args.mode in {"eval", "all"}:
        for path in (corpus_fbin, queries_fbin, qrels_ibin):
            if not path.exists():
                raise FileNotFoundError(f"Missing {path}; run `download` and `qrels` first")
        eval_ivf(
            corpus_fbin,
            queries_fbin,
            qrels_ibin,
            index_path,
            nlist=args.nlist,
            nprobe_values=NPROBE_VALUES,
            force_index=args.force_index,
            metric="L2",
        )

    if args.mode in {"eval_ip", "all_ip"}:
        for path in (corpus_fbin, queries_fbin, qrels_ibin):
            if not path.exists():
                raise FileNotFoundError(f"Missing {path}; run `download` and `qrels` first")
        eval_ivf_ip(
            corpus_fbin,
            queries_fbin,
            qrels_ibin,
            out_dir,
            nlist=args.nlist,
            nprobe_values=NPROBE_VALUES,
            force_index=args.force_index,
        )

    if args.mode == "analyze":
        if not corpus_fbin.exists() or not queries_fbin.exists():
            raise FileNotFoundError(f"Missing corpus.fbin or queries.fbin; run `download` first")
        analyze_vectors(out_dir, sample_size=args.sample_size)

    print_info(out_dir)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "mode",
        nargs="?",
        choices=["download", "qrels", "eval", "eval_ip", "analyze", "all", "all_ip", "info"],
        default="all",
        help="download = create corpus/query files; qrels = compute exact qrels; eval = IVF eval; all = download+qrels+eval; info = print file info",
    )
    parser.add_argument(
        "--subsets",
        type=str,
        default=DEFAULT_SUBSETS,
        help=f"Comma-separated subset sizes (e.g. '1M,5M,10M,20M,50M'). Default: {DEFAULT_SUBSETS}",
    )
    parser.add_argument("--force-download", action="store_true")
    parser.add_argument("--force-qrels", action="store_true")
    parser.add_argument("--force-index", action="store_true")
    parser.add_argument("--base-block", type=int, default=BASE_BLOCK)
    parser.add_argument("--query-block", type=int, default=QUERY_BLOCK)
    parser.add_argument("--topk", type=int, default=TOPK)
    parser.add_argument("--nlist", type=int, default=NLIST)
    parser.add_argument("--sample-size", type=int, default=100_000, help="Number of vectors to sample for analysis (default: 100,000)")
    args = parser.parse_args()

    if HAS_GPU:
        print(f"FAISS GPU detected: {faiss.get_num_gpus()} device(s)")
    else:
        print("FAISS GPU not available; running on CPU")

    subsets = parse_subsets(args.subsets)
    if not subsets:
        raise ValueError(f"No subsets parsed from --subsets={args.subsets!r}")

    print(f"Subsets: {', '.join(subset_label(n) for n in subsets)}")

    for n_subset in subsets:
        run_subset(n_subset, args)


if __name__ == "__main__":
    main()
