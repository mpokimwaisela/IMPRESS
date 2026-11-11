#!/usr/bin/env python3
"""
Build and evaluate a dense BEIR/MS MARCO passage-ranking workload using BGE embeddings.

Outputs under OUT_DIR:
  corpus.fbin          uint32[N], uint32[D], then N*D float32 vectors
  queries.fbin         uint32[Q], uint32[D], then Q*D float32 vectors
  qrels.ibin           uint32[Q], uint32[K], then Q*K int32 corpus indices; -1 = missing
  ivf_index.faiss      FAISS IVF,Flat index using inner product

The .fbin/.ibin layout:
  .fbin: [N, D] uint32 header, followed by row-major float32 vectors
  .ibin: [N, K] uint32 header, followed by row-major int32 values
"""

from __future__ import annotations

import argparse
import random
import struct
import time
from pathlib import Path
from typing import Optional

import faiss
import numpy as np
import torch
from FlagEmbedding import FlagModel
from tqdm.auto import tqdm


# -----------------------------
# Configuration
# -----------------------------

MODEL = "BAAI/bge-small-en-v1.5"
QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages:"

OUT_DIR = Path("datasets/msmarco")

BEIR_DATASET = "msmarco"
BEIR_SPLIT = "dev"
BEIR_DATA_DIR = Path("datasets") / BEIR_DATASET
BEIR_DOWNLOAD_URL = (
    "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/msmarco.zip"
)
EXPECTED_MSMARCO_PASSAGES = 8_841_823

NUM_EVAL_QUERIES = 6980
NLIST = 1500
TOPK = 10
INDEX_BATCH_SIZE = 50_000
SEED = 12345

NPROBE_VALUES = [1, 8 ,16, 32, 64, 128, 256, 512, 1024]

SEARCH_QUERY_BATCH = 512

NORMALIZE_EMBEDDINGS = True
MAX_POSITIVES_PER_QUERY = 1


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

    if n <= 0 or d <= 0:
        raise ValueError(f"Invalid fbin shape in {path}: ({n}, {d})")

    expected_size = 8 + n * d * 4
    actual_size = path.stat().st_size
    if actual_size != expected_size:
        raise ValueError(
            f"Invalid fbin size for {path}: expected {expected_size}, got {actual_size}"
        )

    x = np.memmap(path, dtype=np.float32, mode="r", offset=8, shape=(n, d))
    return x, n, d


def fbin_ready(path: Path, expected_dim: Optional[int] = None) -> bool:
    if not path.exists() or path.stat().st_size < 8:
        return False

    try:
        _, n, d = read_fbin(path)
    except Exception:
        return False

    if expected_dim is not None and d != expected_dim:
        return False

    return n > 0 and d > 0


def write_ibin(path: Path, arr: np.ndarray) -> None:
    if arr.dtype != np.int32:
        arr = arr.astype(np.int32)

    if arr.ndim != 2:
        raise ValueError(f"ibin expects 2D array, got shape {arr.shape}")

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


# -----------------------------
# BEIR loading and qrels
# -----------------------------

def ensure_beir_dataset() -> Path:
    """Download and unpack BEIR/MS MARCO if needed."""
    from beir import util

    if BEIR_DATA_DIR.exists():
        return BEIR_DATA_DIR

    BEIR_DATA_DIR.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading BEIR/MS MARCO to {BEIR_DATA_DIR.parent}...")
    downloaded = util.download_and_unzip(BEIR_DOWNLOAD_URL, str(BEIR_DATA_DIR.parent))
    return Path(downloaded)


def load_beir_msmarco():
    """
    BEIR GenericDataLoader returns:
      corpus:  dict[corpus_id] -> {"title": str, "text": str}
      queries: dict[query_id] -> query text
      qrels:   dict[query_id] -> dict[corpus_id] -> relevance score
    """
    from beir.datasets.data_loader import GenericDataLoader

    data_path = ensure_beir_dataset()
    corpus, queries, qrels = GenericDataLoader(data_folder=str(data_path)).load(
        split=BEIR_SPLIT
    )

    print(
        f"Loaded BEIR/{BEIR_DATASET} split={BEIR_SPLIT}: "
        f"corpus={len(corpus)} queries={len(queries)} qrels={len(qrels)}"
    )

    if len(corpus) != EXPECTED_MSMARCO_PASSAGES:
        print(
            f"WARNING: expected {EXPECTED_MSMARCO_PASSAGES} MS MARCO passages, "
            f"but loaded {len(corpus)}."
        )

    return corpus, queries, qrels


def make_passage_text(doc: dict) -> str:
    """For MS MARCO passage ranking, encode passage text only."""
    return str(doc.get("text", "")).strip()


def build_beir_arrays(
    corpus: dict,
    queries: dict,
    qrels: dict,
) -> tuple[list[str], list[str], np.ndarray]:
    """
    Convert BEIR dictionaries to ordered arrays.

    qrels.ibin stores corpus row indices, not external BEIR document IDs.
    """
    corpus_ids = list(corpus.keys())
    query_ids = list(queries.keys())

    corpus_id_to_idx = {cid: i for i, cid in enumerate(corpus_ids)}

    corpus_texts = [make_passage_text(corpus[cid]) for cid in corpus_ids]
    query_texts = [str(queries[qid]) for qid in query_ids]

    gt = np.full((len(query_ids), MAX_POSITIVES_PER_QUERY), -1, dtype=np.int32)

    matched_queries = 0
    matched_pairs = 0
    missing_qrel_docids = 0

    for qi, qid in enumerate(query_ids):
        rels = qrels.get(qid, {})
        positives = [docid for docid, score in rels.items() if int(score) > 0]

        hits: list[int] = []
        seen: set[int] = set()

        for docid in positives:
            corpus_idx = corpus_id_to_idx.get(docid)

            if corpus_idx is None:
                missing_qrel_docids += 1
                continue

            if corpus_idx not in seen:
                hits.append(corpus_idx)
                seen.add(corpus_idx)

            if len(hits) >= MAX_POSITIVES_PER_QUERY:
                break

        if hits:
            matched_queries += 1
            matched_pairs += len(hits)
            gt[qi, : len(hits)] = np.asarray(hits, dtype=np.int32)

    print(
        f"Built ID qrels: {matched_queries}/{len(query_ids)} queries matched; "
        f"{matched_pairs} positives stored; missing_qrel_docids={missing_qrel_docids}"
    )

    return corpus_texts, query_texts, gt


# -----------------------------
# Encoding
# -----------------------------

def load_flag_model(device: str) -> FlagModel:
    return FlagModel(
        MODEL,
        query_instruction_for_retrieval=QUERY_INSTRUCTION,
        use_fp16=(device == "cuda"),
        devices=[device],
    )


def encode_to_fbin(
    model: FlagModel,
    texts: list[str],
    out_fbin: Path,
    batch_size: int,
    label: str,
    *,
    is_query: bool = False,
) -> tuple[int, int]:
    out_fbin.parent.mkdir(parents=True, exist_ok=True)

    count = 0
    dim: Optional[int] = None

    with out_fbin.open("wb") as f:
        f.write(struct.pack("<II", 0, 0))

        progress = tqdm(total=len(texts), desc=f"Encoding {label}", unit="vec")

        for start in range(0, len(texts), batch_size):
            batch = texts[start : start + batch_size]

            if is_query:
                vecs = model.encode_queries(batch)
            else:
                vecs = model.encode(batch)

            vecs = np.asarray(vecs, dtype=np.float32)

            if vecs.ndim != 2:
                raise ValueError(f"Expected 2D embeddings for {label}, got {vecs.shape}")

            if NORMALIZE_EMBEDDINGS:
                faiss.normalize_L2(vecs)

            if dim is None:
                dim = int(vecs.shape[1])
            elif dim != int(vecs.shape[1]):
                raise ValueError(f"Embedding dimension changed: {dim} -> {vecs.shape[1]}")

            f.write(vecs.tobytes(order="C"))
            count += vecs.shape[0]
            progress.update(vecs.shape[0])

        if dim is None:
            raise ValueError(f"No texts encoded for {label}")

        f.seek(0)
        f.write(struct.pack("<II", count, dim))
        progress.close()

    print(f"{label}: {count} vectors x {dim} dims -> {out_fbin}")
    return count, dim


def embed(force: bool = False) -> None:
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    batch_size = 512 if device == "cuda" else 64
    print(f"Device: {device} | batch_size: {batch_size}")

    corpus_fbin = OUT_DIR / "corpus.fbin"
    queries_fbin = OUT_DIR / "queries.fbin"
    qrels_ibin = OUT_DIR / "qrels.ibin"

    print("Loading BEIR/MS MARCO...")
    corpus, queries, qrels = load_beir_msmarco()
    corpus_texts, query_texts, gt = build_beir_arrays(corpus, queries, qrels)

    print(f"Corpus: {len(corpus_texts)} | Queries: {len(query_texts)}")

    if force or not qrels_ibin.exists():
        write_ibin(qrels_ibin, gt)
        matched_queries = int(np.sum(np.any(gt >= 0, axis=1)))
        print(f"Wrote qrels: {matched_queries}/{gt.shape[0]} matched -> {qrels_ibin}")
    else:
        cached_gt = read_ibin(qrels_ibin)
        if cached_gt.shape != gt.shape:
            raise ValueError(
                f"Cached qrels shape mismatch: {cached_gt.shape}, expected {gt.shape}. "
                "Use --force-embed to rebuild."
            )
        matched_queries = int(np.sum(np.any(cached_gt >= 0, axis=1)))
        print(
            f"Qrels cached: {qrels_ibin} | "
            f"matched_queries={matched_queries}/{cached_gt.shape[0]}"
        )

    corpus_ok = (not force) and fbin_ready(corpus_fbin)
    queries_ok = (not force) and fbin_ready(queries_fbin)

    corpus_count: Optional[int] = None
    query_count: Optional[int] = None
    dim: Optional[int] = None

    if corpus_ok:
        _, corpus_count, dim = read_fbin(corpus_fbin)
        if corpus_count != len(corpus_texts):
            raise ValueError(
                f"Cached corpus size mismatch: corpus.fbin has {corpus_count}, "
                f"BEIR corpus has {len(corpus_texts)}. Use --force-embed to rebuild."
            )
        print(f"Corpus embeddings cached: {corpus_fbin}")

    if queries_ok:
        _, query_count, qdim = read_fbin(queries_fbin)
        if query_count != len(query_texts):
            raise ValueError(
                f"Cached query size mismatch: queries.fbin has {query_count}, "
                f"BEIR queries has {len(query_texts)}. Use --force-embed to rebuild."
            )
        dim = dim or qdim
        if dim != qdim:
            raise ValueError(f"Corpus/query dim mismatch: {dim} vs {qdim}")
        print(f"Query embeddings cached: {queries_fbin}")

    if not (corpus_ok and queries_ok):
        model = load_flag_model(device)
        try:
            if not corpus_ok:
                corpus_count, dim = encode_to_fbin(
                    model, corpus_texts, corpus_fbin, batch_size, "corpus"
                )

            if not queries_ok:
                query_count, qdim = encode_to_fbin(
                    model,
                    query_texts,
                    queries_fbin,
                    batch_size,
                    "queries",
                    is_query=True,
                )
                if dim is not None and dim != qdim:
                    raise ValueError(f"Corpus/query dim mismatch: {dim} vs {qdim}")
                dim = qdim
        finally:
            del model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    if corpus_count is None or query_count is None or dim is None:
        _, corpus_count, dim = read_fbin(corpus_fbin)
        _, query_count, qdim = read_fbin(queries_fbin)
        if dim != qdim:
            raise ValueError(f"Corpus/query dim mismatch: {dim} vs {qdim}")


# -----------------------------
# Tuning queries (MS MARCO train, disjoint from dev)
# -----------------------------

TUNE_QUERIES = 5000


def msmarco_v21_queries(split: str) -> tuple[list[str], list[str]]:
    """(query_ids, texts) of an MS MARCO v2.1 split from the Hugging Face hub
    (cached locally after the first download)."""
    import pyarrow.parquet as pq
    from huggingface_hub import snapshot_download

    root = Path(snapshot_download("ms_marco", repo_type="dataset",
                                  allow_patterns=[f"v2.1/{split}-*"]))
    files = sorted(root.glob(f"v2.1/{split}-*.parquet"))
    table = pq.ParquetDataset(files).read(columns=["query_id", "query"])
    return ([str(q) for q in table.column("query_id").to_pylist()],
            table.column("query").to_pylist())


def embed_tune_queries(out_dir: Path, n: int = TUNE_QUERIES) -> None:
    """Embed n random training queries exactly like the evaluation queries
    (same model, instruction and normalization). IMPRESS chooses its chunk
    count on them, so the dev queries are used for reporting only.

    Writes out_dir/tune_queries.fbin and out_dir/tune_query_ids.txt."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    batch_size = 512 if device == "cuda" else 64
    model = load_flag_model(device)

    # Encoder check: dev-small queries are a subset of the v2.1 validation
    # split, so re-encoding validation queries must reproduce some vectors of
    # queries.fbin almost exactly (cosine ~1).
    eval_q, _, _ = read_fbin(out_dir / "queries.fbin")
    val_ids, val_texts = msmarco_v21_queries("validation")
    pick = np.random.default_rng(SEED).choice(len(val_texts), 2000, replace=False)
    vecs = np.asarray(model.encode_queries([val_texts[i] for i in pick]), dtype=np.float32)
    faiss.normalize_L2(vecs)
    best = (vecs @ np.asarray(eval_q).T).max(axis=1)
    matches = int((best > 0.999).sum())
    expected = 2000 * eval_q.shape[0] / len(val_texts)
    print(f"Encoder check: {matches} of 2000 validation queries match an evaluation "
          f"vector (expected ~{expected:.0f} if the encoding is identical)")
    if matches < 0.5 * expected:
        raise SystemExit("Encoder check failed: embeddings differ from queries.fbin")

    ids, texts = msmarco_v21_queries("train")
    pick = np.sort(np.random.default_rng(SEED).choice(len(texts), n, replace=False))
    encode_to_fbin(model, [texts[i] for i in pick], out_dir / "tune_queries.fbin",
                   batch_size, "tune queries", is_query=True)
    (out_dir / "tune_query_ids.txt").write_text("".join(f"{ids[i]}\n" for i in pick))


# -----------------------------
# Metrics
# -----------------------------

def valid_truth(row: np.ndarray) -> set[int]:
    return set(int(x) for x in row if x >= 0)


def calc_recall_at_k(results: np.ndarray, gt: np.ndarray, k: int) -> float:
    total = 0.0
    denom = 0

    for i in range(len(gt)):
        truth = valid_truth(gt[i])
        if not truth:
            continue

        total += len(set(map(int, results[i, :k])) & truth) / len(truth)
        denom += 1

    return total / denom if denom else 0.0


def calc_mrr_at_k(results: np.ndarray, gt: np.ndarray, k: int) -> float:
    total = 0.0
    denom = 0

    for i in range(len(gt)):
        truth = valid_truth(gt[i])
        if not truth:
            continue

        denom += 1
        for rank, idx in enumerate(results[i, :k], 1):
            if int(idx) in truth:
                total += 1.0 / rank
                break

    return total / denom if denom else 0.0


# -----------------------------
# Search
# -----------------------------

def choose_eval_indices(
    qrels: np.ndarray,
    query_count: int,
    num_eval_queries: int,
) -> np.ndarray:
    valid = np.flatnonzero(np.any(qrels[:query_count] >= 0, axis=1))

    if valid.size == 0:
        raise ValueError("No evaluation queries with valid qrels")

    return valid[: min(num_eval_queries, valid.size)].astype(np.int64)


def build_or_load_ivf(
    corpus_fbin: Path,
    index_path: Path,
    dim: int,
    corpus_count: int,
    force_rebuild: bool,
) -> faiss.Index:
    corpus_mm, _, _ = read_fbin(corpus_fbin)

    if index_path.exists() and not force_rebuild:
        print(f"Loading IVF index: {index_path} [{'GPU' if HAS_GPU else 'CPU'}]")
        cpu_ivf = faiss.read_index(str(index_path))

        if cpu_ivf.ntotal != corpus_count:
            raise ValueError(
                f"Index ntotal mismatch: index={cpu_ivf.ntotal}, corpus={corpus_count}. "
                "Rebuild with --force-index."
            )

        cached_nlist = getattr(cpu_ivf, "nlist", None)
        if cached_nlist is not None and cached_nlist != NLIST:
            raise ValueError(
                f"Index nlist mismatch: index nlist={cached_nlist}, requested NLIST={NLIST}. "
                "Rebuild with --force-index."
            )

        return cpu_ivf

    print(
        f"Building IVF index: IVF{NLIST},Flat with METRIC_INNER_PRODUCT "
        f"[{'GPU' if HAS_GPU else 'CPU'}]"
    )

    cpu_ivf = faiss.index_factory(dim, f"IVF{NLIST},Flat", faiss.METRIC_INNER_PRODUCT)
    ivf = faiss.index_cpu_to_gpu(gpu_res(), 0, cpu_ivf) if HAS_GPU else cpu_ivf

    sample_n = min(256 * NLIST, corpus_count)
    rng = np.random.default_rng(SEED)

    if sample_n < corpus_count:
        train_ids = rng.choice(corpus_count, size=sample_n, replace=False)
        train_ids.sort()
        train_x = np.asarray(corpus_mm[train_ids], dtype=np.float32)
    else:
        train_x = np.asarray(corpus_mm[:sample_n], dtype=np.float32)

    print(f"Training IVF on {sample_n} samples...")
    ivf.train(train_x)

    print("Adding corpus to index...")

    for start in tqdm(
        range(0, corpus_count, INDEX_BATCH_SIZE),
        desc="Indexing",
        unit="vec",
    ):
        end = min(start + INDEX_BATCH_SIZE, corpus_count)
        ivf.add(np.asarray(corpus_mm[start:end], dtype=np.float32))

    to_save = faiss.index_gpu_to_cpu(ivf) if HAS_GPU else ivf
    faiss.write_index(to_save, str(index_path))
    print(f"Saved IVF index: {index_path}")

    return to_save


def search(
    force_rebuild_index: bool = False,
) -> None:
    corpus_fbin = OUT_DIR / "corpus.fbin"
    queries_fbin = OUT_DIR / "queries.fbin"
    qrels_ibin = OUT_DIR / "qrels.ibin"
    index_path = OUT_DIR / "ivf_index.faiss"

    for path in (corpus_fbin, queries_fbin, qrels_ibin):
        if not path.exists():
            raise FileNotFoundError(f"Missing {path}. Run with `embed` first.")

    _, corpus_count, dim = read_fbin(corpus_fbin)
    queries_mm, query_count, qdim = read_fbin(queries_fbin)

    if dim != qdim:
        raise ValueError(f"Corpus/query dim mismatch: {dim} vs {qdim}")

    full_gt = read_ibin(qrels_ibin)

    eval_indices = choose_eval_indices(
        full_gt,
        query_count,
        NUM_EVAL_QUERIES,
    )

    eval_gt = full_gt[eval_indices]
    eval_queries = np.asarray(queries_mm[eval_indices], dtype=np.float32)

    del queries_mm

    print(f"FAISS backend: {'GPU' if HAS_GPU else 'CPU'}")
    print(f"Evaluating on {len(eval_indices)} queries with valid qrels")

    ivf = build_or_load_ivf(
        corpus_fbin,
        index_path,
        dim,
        corpus_count,
        force_rebuild_index,
    )

    print(f"Index: {ivf.ntotal} vectors")

    print("\nMetrics computed against original BEIR qrels.")
    print(
        f"{'method':>8} "
        f"{'nprobe':>8} "
        f"{f'R@{TOPK}':>10} "
        f"{f'MRR@{TOPK}':>10} "
        f"{'QPS':>10} "
        f"{'ms/q':>10}"
    )
    print("-" * 63)

    nq = len(eval_queries)
    I = np.empty((nq, TOPK), dtype=np.int64)

    for nprobe in NPROBE_VALUES:
        if nprobe > NLIST:
            continue

        ivf.nprobe = nprobe

        t0 = time.perf_counter()
        for qs in range(0, nq, SEARCH_QUERY_BATCH):
            qe = min(qs + SEARCH_QUERY_BATCH, nq)
            _, I_batch = ivf.search(eval_queries[qs:qe], TOPK)
            I[qs:qe] = I_batch
        elapsed = time.perf_counter() - t0

        qps = nq / elapsed if elapsed > 0 else float("inf")
        ms_per_query = (elapsed / nq) * 1000.0 if nq else 0.0

        qrel_recall = calc_recall_at_k(I, eval_gt, TOPK)
        qrel_mrr = calc_mrr_at_k(I, eval_gt, TOPK)

        print(
            f"{'ivf':>8} "
            f"{nprobe:>8} "
            f"{qrel_recall:>10.4f} "
            f"{qrel_mrr:>10.4f} "
            f"{qps:>10.1f} "
            f"{ms_per_query:>10.3f}"
        )

    print("=" * 52)


# -----------------------------
# CLI
# -----------------------------

def data_ready() -> bool:
    return (
        fbin_ready(OUT_DIR / "corpus.fbin")
        and fbin_ready(OUT_DIR / "queries.fbin")
        and (OUT_DIR / "qrels.ibin").exists()
    )


def main() -> None:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "mode",
        nargs="?",
        choices=["embed", "search", "all", "tune"],
        default=None,
        help=(
            "embed = encode & save; search = FAISS eval; all = embed then search; "
            "tune = embed training queries for IMPRESS chunk selection. "
            "Default: search if data exists, else all."
        ),
    )

    parser.add_argument(
        "--out-dir",
        type=Path,
        default=OUT_DIR,
        help="dataset folder (tune mode), e.g. datasets/ms_marco",
    )

    parser.add_argument(
        "--tune-queries",
        type=int,
        default=TUNE_QUERIES,
        help="training queries to embed in tune mode",
    )

    parser.add_argument(
        "--force-embed",
        action="store_true",
        help="Recompute qrels and embeddings.",
    )

    parser.add_argument(
        "--force-index",
        action="store_true",
        help="Rebuild FAISS IVF index.",
    )

    args = parser.parse_args()

    if args.mode == "tune":
        embed_tune_queries(args.out_dir, args.tune_queries)
        return

    if args.mode is None:
        args.mode = "search" if data_ready() else "all"

    if args.mode in {"embed", "all"}:
        embed(force=args.force_embed)

    if args.mode in {"search", "all"}:
        search(force_rebuild_index=args.force_index)


if __name__ == "__main__":
    main()