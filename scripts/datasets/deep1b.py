#!/usr/bin/env python3
"""Downloads DEEP1B prefixes and computes their exact nearest neighbors."""

from __future__ import annotations

import argparse
import struct
import sys
import time
from pathlib import Path
from typing import Optional
from urllib.request import Request, urlopen

import faiss
import numpy as np
from tqdm.auto import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lib.ivf import bin_ready, read_bin, write_bin  # noqa: E402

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


DOWNLOAD_CHUNK_BYTES = 256 * 1024 * 1024

BASE_BLOCK = 1_000_000
QUERY_BLOCK = 256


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


def http_get_range(url: str, start: int, end_inclusive: int) -> bytes:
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
    if bin_ready(out_path, n, d) and not force:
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
        raise RuntimeError(f"Incomplete output: got {tmp_path.stat().st_size}, expected {8 + bytes_needed}")

    tmp_path.replace(out_path)
    print(f"Wrote {out_path}")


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
    if bin_ready(out_ibin, NQ_EXPECTED, k) and not force:
        print(f"Cached: {out_ibin}")
        return

    base = read_bin(corpus_fbin, np.float32)
    queries = read_bin(queries_fbin, np.float32)
    (nb, d), (nq, qd) = base.shape, queries.shape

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

    write_bin(out_ibin, gt)
    print(f"Wrote {out_ibin}")


def run_subset(n_subset: int, args: argparse.Namespace) -> None:
    out_dir = subset_dir(n_subset)
    corpus_fbin = out_dir / "corpus.fbin"
    queries_fbin = out_dir / "queries.fbin"
    qrels_ibin = out_dir / "qrels.ibin"

    print("\n" + "=" * 86)
    print(f"Subset: {subset_label(n_subset)} ({n_subset:,} vectors)  ->  {out_dir}")
    print("=" * 86)

    if args.mode in {"download", "all"}:
        download_first_n_from_fbin(BASE_URL, corpus_fbin, n=n_subset, d=DIM, force=args.force_download)
        download_file(QUERY_URL, queries_fbin, force=args.force_download)

        nq, qd = read_bin(queries_fbin, np.float32).shape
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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "mode",
        nargs="?",
        choices=["download", "qrels", "all"],
        default="all",
        help="download: corpus/query files; qrels: exact top-k neighbors; all: both",
    )
    parser.add_argument(
        "--subsets",
        type=str,
        default=DEFAULT_SUBSETS,
        help=f"Comma-separated subset sizes (e.g. '1M,5M,10M,20M,50M'). Default: {DEFAULT_SUBSETS}",
    )
    parser.add_argument("--force-download", action="store_true")
    parser.add_argument("--force-qrels", action="store_true")
    parser.add_argument("--base-block", type=int, default=BASE_BLOCK)
    parser.add_argument("--query-block", type=int, default=QUERY_BLOCK)
    parser.add_argument("--topk", type=int, default=TOPK)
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
