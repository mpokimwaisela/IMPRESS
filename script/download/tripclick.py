#!/usr/bin/env python3
"""
Build and evaluate TripClick using normalized MedCPT embeddings.

Models (asymmetric):
  ncbi/MedCPT-Article-Encoder  -> documents
  ncbi/MedCPT-Query-Encoder    -> queries

Expected input (--tsv-root, default <out-dir>/benchmark_tsv):
  documents/docs.tsv
  topics/topics.head.test.tsv, qrels/qrels.dctr.head.test.tsv   (evaluation)
  topics/topics.head.val.tsv                                     (tuning)

Outputs (--out-dir, default datasets/tripclick):
  corpus.fbin, corpus_ids.txt              documents (MedCPT article encoder)
  queries.fbin, query_ids.txt, qrels.ibin  head.test queries and DCTR qrels
  tune_queries.fbin, tune_query_ids.txt    head.val queries (`tune` mode), which
                                           choose the IVF chunk count in
                                           `impress.py prepare ivf`
  ivf_index.faiss                          (`search` mode only)
Embeds on the GPU when there is one, else on the CPU (fine for queries).
"""

from __future__ import annotations

import argparse
import random
import struct
import time
from pathlib import Path
from typing import Iterator, Optional

import faiss
import numpy as np
import torch
from tqdm.auto import tqdm
from transformers import AutoModel, AutoTokenizer

# -----------------------------
# Configuration
# -----------------------------

DOC_MODEL = "ncbi/MedCPT-Article-Encoder"
QUERY_MODEL = "ncbi/MedCPT-Query-Encoder"

OUT_DIR = Path("datasets/tripclick")

TRIPCLICK_ROOT = OUT_DIR / "benchmark_tsv"
DOCS_TSV = TRIPCLICK_ROOT / "documents" / "docs.tsv"
# Evaluation split (head test, DCTR qrels) and tuning split (head val).
TOPICS_TSV = TRIPCLICK_ROOT / "topics" / "topics.head.test.tsv"
QRELS_TSV = TRIPCLICK_ROOT / "qrels" / "qrels.dctr.head.test.tsv"
TUNE_TOPICS_TSV = TRIPCLICK_ROOT / "topics" / "topics.head.val.tsv"


def configure(out_dir: Path, tsv_root: Optional[Path]) -> None:
    """Point the module paths at --out-dir / --tsv-root."""
    global OUT_DIR, TRIPCLICK_ROOT, DOCS_TSV, TOPICS_TSV, QRELS_TSV, TUNE_TOPICS_TSV
    OUT_DIR = out_dir
    TRIPCLICK_ROOT = tsv_root or out_dir / "benchmark_tsv"
    DOCS_TSV = TRIPCLICK_ROOT / "documents" / "docs.tsv"
    TOPICS_TSV = TRIPCLICK_ROOT / "topics" / "topics.head.test.tsv"
    QRELS_TSV = TRIPCLICK_ROOT / "qrels" / "qrels.dctr.head.test.tsv"
    TUNE_TOPICS_TSV = TRIPCLICK_ROOT / "topics" / "topics.head.val.tsv"

NORMALIZE_EMBEDDINGS = True
DOC_MAX_SEQ_LENGTH = 512
QUERY_MAX_SEQ_LENGTH = 64

DOC_ENCODE_BATCH_SIZE = 128
QUERY_ENCODE_BATCH_SIZE = 256
TEXT_READ_CHUNK_SIZE = 4096

NUM_EVAL_QUERIES = 10_000
NLIST = 4096
TOPK = 10
INDEX_BATCH_SIZE = 50_000
SEED = 12345

NPROBE_VALUES = [1, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096]
SEARCH_QUERY_BATCH = 512


# -----------------------------
# Torch device (for embedding only; FAISS runs on CPU)
# -----------------------------


def require_torch_gpu() -> str:
    """CUDA when available; the CPU is fine for queries (the corpus is slow)."""
    if not torch.cuda.is_available():
        print("CUDA not available: embedding on the CPU")
        return "cpu"
    return "cuda"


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


def fbin_ready(path: Path) -> bool:
    if not path.exists() or path.stat().st_size < 8:
        return False
    try:
        _, n, d = read_fbin(path)
    except Exception:
        return False
    return n > 0 and d > 0


def write_ibin(path: Path, arr: np.ndarray) -> None:
    if arr.dtype != np.int32:
        arr = arr.astype(np.int32)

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


class StreamingFbinWriter:
    def __init__(self, path: Path):
        self.path = path
        self.count = 0
        self.dim: Optional[int] = None

        path.parent.mkdir(parents=True, exist_ok=True)
        self.f = path.open("wb")
        self.f.write(struct.pack("<II", 0, 0))

    def write(self, vecs: np.ndarray) -> None:
        vecs = np.asarray(vecs, dtype=np.float32)

        if vecs.ndim != 2:
            raise ValueError(f"Expected 2D vectors, got shape {vecs.shape}")

        if self.dim is None:
            self.dim = int(vecs.shape[1])
        elif self.dim != int(vecs.shape[1]):
            raise ValueError(f"Embedding dim changed: {self.dim} -> {vecs.shape[1]}")

        self.f.write(vecs.tobytes(order="C"))
        self.count += int(vecs.shape[0])

    def close(self) -> tuple[int, int]:
        if self.dim is None or self.count <= 0:
            self.f.close()
            raise ValueError(f"No vectors written to {self.path}")

        self.f.seek(0)
        self.f.write(struct.pack("<II", self.count, self.dim))
        self.f.close()

        return self.count, self.dim


# -----------------------------
# TripClick TSV loading
# -----------------------------


def count_lines(path: Path) -> int:
    n = 0
    with path.open("rb") as f:
        for _ in f:
            n += 1
    return n


def parse_id_text_line(line: str) -> tuple[str, str]:
    line = line.rstrip("\n")

    if "\t" in line:
        left, right = line.split("\t", 1)
    else:
        left, right = line.split(maxsplit=1)

    return left.strip(), right.strip()


def parse_doc_text(text: str) -> tuple[str, str]:
    """Split a TripClick doc line into (title, abstract) using the <eot> marker."""
    if "<eot>" in text:
        title, abstract = text.split("<eot>", 1)
        return title.strip(), abstract.strip()
    return text.strip(), ""


def iter_id_text_batches(
    path: Path,
    chunk_size: int,
    *,
    is_doc: bool,
) -> Iterator[tuple[list[str], list]]:
    """Yield (ids, items) batches.

    For docs (is_doc=True), each item is a [title, abstract] list (BERT pair input).
    For queries, each item is a single query string.
    """
    ids: list[str] = []
    items: list = []

    with path.open("r", encoding="utf-8", errors="replace") as f:
        for line in f:
            if not line.strip():
                continue

            try:
                item_id, text = parse_id_text_line(line)
            except ValueError:
                continue

            if item_id.lower() in {"doc_id", "docid", "query_id", "qid"}:
                continue

            if not item_id:
                continue

            if is_doc:
                title, abstract = parse_doc_text(text)
                if not title and not abstract:
                    continue
                items.append([title, abstract])
            else:
                text = text.strip()
                if not text:
                    continue
                items.append(text)

            ids.append(item_id)

            if len(ids) >= chunk_size:
                yield ids, items
                ids, items = [], []

    if ids:
        yield ids, items


def read_ids(path: Path) -> list[str]:
    with path.open("r", encoding="utf-8") as f:
        return [line.rstrip("\n") for line in f if line.strip()]


def parse_qrel_line(line: str) -> Optional[tuple[str, str, int]]:
    line = line.strip()

    if not line:
        return None

    parts = line.split("\t")
    if len(parts) < 3:
        parts = line.split()

    if len(parts) >= 4:
        qid = parts[0]
        docid = parts[2]
        rel_raw = parts[3]
    elif len(parts) == 3:
        qid = parts[0]
        docid = parts[1]
        rel_raw = parts[2]
    else:
        return None

    if qid.lower() in {"qid", "query_id"}:
        return None

    try:
        rel = int(float(rel_raw))
    except ValueError:
        return None

    return qid, docid, rel


def build_tripclick_qrels(
    qrels_tsv: Path,
    corpus_ids_path: Path,
    query_ids_path: Path,
    out_ibin: Path,
    force: bool = False,
) -> None:
    corpus_ids = read_ids(corpus_ids_path)
    query_ids = read_ids(query_ids_path)

    if out_ibin.exists() and not force:
        cached = read_ibin(out_ibin)
        if cached.shape[0] == len(query_ids):
            matched = int(np.sum(np.any(cached >= 0, axis=1)))
            print(
                f"Qrels cached: {out_ibin} | "
                f"matched_queries={matched}/{cached.shape[0]} | "
                f"max_positives={cached.shape[1]}"
            )
            return

    corpus_id_to_idx = {doc_id: i for i, doc_id in enumerate(corpus_ids)}
    query_id_to_idx = {qid: i for i, qid in enumerate(query_ids)}

    # Keep every relevant doc per query (no cap); dedup via per-query sets.
    positives: list[set[int]] = [set() for _ in range(len(query_ids))]

    matched_pairs = 0
    skipped_unknown_queries = 0
    skipped_unknown_docs = 0

    total_lines = count_lines(qrels_tsv)

    with qrels_tsv.open("r", encoding="utf-8", errors="replace") as f:
        for line in tqdm(f, total=total_lines, desc="Building qrels", unit="line"):
            parsed = parse_qrel_line(line)

            if parsed is None:
                continue

            qid, docid, rel = parsed

            if rel <= 0:
                continue

            qi = query_id_to_idx.get(qid)
            if qi is None:
                skipped_unknown_queries += 1
                continue

            di = corpus_id_to_idx.get(docid)
            if di is None:
                skipped_unknown_docs += 1
                continue

            if di not in positives[qi]:
                positives[qi].add(di)
                matched_pairs += 1

    # Row width = the most positives any single query has, so nothing is dropped.
    max_positives = max((len(docs) for docs in positives), default=0)
    width = max(max_positives, 1)

    gt = np.full((len(query_ids), width), -1, dtype=np.int32)

    for qi, docs in enumerate(positives):
        if docs:
            row = sorted(docs)
            gt[qi, : len(row)] = row

    write_ibin(out_ibin, gt)

    matched_queries = int(np.sum(np.any(gt >= 0, axis=1)))

    print(
        f"Wrote qrels: {out_ibin}\n"
        f"  matched_queries={matched_queries}/{len(query_ids)}\n"
        f"  matched_pairs={matched_pairs}\n"
        f"  max_positives_per_query={max_positives}\n"
        f"  skipped_unknown_queries={skipped_unknown_queries}\n"
        f"  skipped_unknown_docs={skipped_unknown_docs}"
    )


# -----------------------------
# Encoding
# -----------------------------


def load_encoder(model_name: str, device: str) -> tuple[AutoTokenizer, AutoModel]:
    print(f"Loading encoder: {model_name}")
    print(f"Embedding device: {device}")

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name).to(device).eval()

    return tokenizer, model


@torch.no_grad()
def encode_batch_cls(
    tokenizer: AutoTokenizer,
    model: AutoModel,
    items: list,
    *,
    max_length: int,
    device: str,
    normalize: bool,
) -> np.ndarray:
    """Encode a single batch with CLS pooling.

    `items` is either a list of strings (queries) or a list of [title, abstract] lists
    (articles) — the BERT tokenizer handles both via its pair-input mode.
    """
    enc = tokenizer(
        items,
        truncation=True,
        padding=True,
        max_length=max_length,
        return_tensors="pt",
    ).to(device)

    emb = model(**enc).last_hidden_state[:, 0]

    if normalize:
        emb = torch.nn.functional.normalize(emb, dim=1)

    return emb.float().cpu().numpy()


def encode_tsv_to_fbin(
    tokenizer: AutoTokenizer,
    model: AutoModel,
    tsv_path: Path,
    out_fbin: Path,
    out_ids: Path,
    *,
    batch_size: int,
    max_length: int,
    label: str,
    is_doc: bool,
    device: str,
    force: bool = False,
) -> tuple[int, int]:
    if fbin_ready(out_fbin) and out_ids.exists() and not force:
        _, n, d = read_fbin(out_fbin)
        print(f"{label} embeddings cached: {out_fbin} | n={n:,}, d={d}")
        return n, d

    total_lines = count_lines(tsv_path)
    writer = StreamingFbinWriter(out_fbin)

    out_ids.parent.mkdir(parents=True, exist_ok=True)

    with out_ids.open("w", encoding="utf-8") as id_out:
        progress = tqdm(total=total_lines, desc=f"Encoding {label}", unit="line")

        for ids, items in iter_id_text_batches(
            tsv_path,
            TEXT_READ_CHUNK_SIZE,
            is_doc=is_doc,
        ):
            for s in range(0, len(items), batch_size):
                batch = items[s : s + batch_size]
                vecs = encode_batch_cls(
                    tokenizer,
                    model,
                    batch,
                    max_length=max_length,
                    device=device,
                    normalize=NORMALIZE_EMBEDDINGS,
                )

                vecs = np.ascontiguousarray(vecs, dtype=np.float32)

                # Extra safety: ensure unit-length vectors.
                if NORMALIZE_EMBEDDINGS:
                    faiss.normalize_L2(vecs)

                writer.write(vecs)

            for item_id in ids:
                id_out.write(f"{item_id}\n")

            progress.update(len(ids))

        progress.close()

    n, d = writer.close()

    print(f"{label}: {n:,} vectors x {d} dims -> {out_fbin}")
    print(f"{label} ids -> {out_ids}")

    return n, d


def embed(force: bool = False) -> None:
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    torch.backends.cuda.matmul.allow_tf32 = True

    device = require_torch_gpu()

    for path in [TOPICS_TSV, QRELS_TSV]:
        if not path.exists():
            raise FileNotFoundError(f"Missing required file: {path}")

    corpus_fbin = OUT_DIR / "corpus.fbin"
    queries_fbin = OUT_DIR / "queries.fbin"
    qrels_ibin = OUT_DIR / "qrels.ibin"
    corpus_ids = OUT_DIR / "corpus_ids.txt"
    query_ids = OUT_DIR / "query_ids.txt"

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    corpus_ok = fbin_ready(corpus_fbin) and corpus_ids.exists() and not force
    queries_ok = fbin_ready(queries_fbin) and query_ids.exists() and not force

    dim: Optional[int] = None
    qdim: Optional[int] = None

    try:
        if corpus_ok:
            _, corpus_count, dim = read_fbin(corpus_fbin)
            print(f"Corpus embeddings cached: n={corpus_count:,}, d={dim}")
        else:
            doc_tok, doc_model = load_encoder(DOC_MODEL, device)
            try:
                corpus_count, dim = encode_tsv_to_fbin(
                    tokenizer=doc_tok,
                    model=doc_model,
                    tsv_path=DOCS_TSV,
                    out_fbin=corpus_fbin,
                    out_ids=corpus_ids,
                    batch_size=DOC_ENCODE_BATCH_SIZE,
                    max_length=DOC_MAX_SEQ_LENGTH,
                    label="corpus",
                    is_doc=True,
                    device=device,
                    force=force,
                )
            finally:
                del doc_tok, doc_model
                torch.cuda.empty_cache()

        if queries_ok:
            _, query_count, qdim = read_fbin(queries_fbin)
            print(f"Query embeddings cached: n={query_count:,}, d={qdim}")
        else:
            q_tok, q_model = load_encoder(QUERY_MODEL, device)
            try:
                query_count, qdim = encode_tsv_to_fbin(
                    tokenizer=q_tok,
                    model=q_model,
                    tsv_path=TOPICS_TSV,
                    out_fbin=queries_fbin,
                    out_ids=query_ids,
                    batch_size=QUERY_ENCODE_BATCH_SIZE,
                    max_length=QUERY_MAX_SEQ_LENGTH,
                    label="queries",
                    is_doc=False,
                    device=device,
                    force=force,
                )
            finally:
                del q_tok, q_model
                torch.cuda.empty_cache()

        if dim != qdim:
            raise ValueError(f"Corpus/query dim mismatch: {dim} vs {qdim}")

    finally:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    build_tripclick_qrels(
        qrels_tsv=QRELS_TSV,
        corpus_ids_path=corpus_ids,
        query_ids_path=query_ids,
        out_ibin=qrels_ibin,
        force=force,
    )

    print("Embedding stage complete.")
    print_info()


# -----------------------------
# Metrics
# -----------------------------


def embed_tune_queries(force: bool = False) -> None:
    """Embed the head.val topics (tuning queries; no qrels needed: `prepare ivf`
    scores them against the exhaustive top-10)."""
    device = require_torch_gpu()
    if not TUNE_TOPICS_TSV.exists():
        raise FileNotFoundError(f"Missing required file: {TUNE_TOPICS_TSV}")
    q_tok, q_model = load_encoder(QUERY_MODEL, device)
    n, d = encode_tsv_to_fbin(
        tokenizer=q_tok, model=q_model, tsv_path=TUNE_TOPICS_TSV,
        out_fbin=OUT_DIR / "tune_queries.fbin", out_ids=OUT_DIR / "tune_query_ids.txt",
        batch_size=QUERY_ENCODE_BATCH_SIZE, max_length=QUERY_MAX_SEQ_LENGTH,
        label="tune queries", is_doc=False, device=device, force=force)
    print(f"Tuning queries: n={n:,}, d={d} -> {OUT_DIR / 'tune_queries.fbin'}")


def valid_truth(row: np.ndarray) -> set[int]:
    return set(int(x) for x in row if int(x) >= 0)


def calc_recall_at_k(results: np.ndarray, gt: np.ndarray, k: int) -> float:
    total = 0.0
    denom = 0

    for i in range(len(gt)):
        truth = valid_truth(gt[i])

        if not truth:
            continue

        pred = set(map(int, results[i, :k]))
        total += len(pred & truth) / len(truth)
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
        print(f"Loading IVF index: {index_path}")
        ivf = faiss.read_index(str(index_path))

        if ivf.ntotal != corpus_count:
            raise ValueError(
                f"Index ntotal mismatch: index={ivf.ntotal}, corpus={corpus_count}. "
                "Rebuild with --force-index."
            )

        return ivf

    print(f"Building IVF index: IVF{NLIST},Flat with METRIC_INNER_PRODUCT")

    ivf = faiss.index_factory(dim, f"IVF{NLIST},Flat", faiss.METRIC_INNER_PRODUCT)

    sample_n = min(256 * NLIST, corpus_count)
    rng = np.random.default_rng(SEED)

    if sample_n < corpus_count:
        train_ids = rng.choice(corpus_count, size=sample_n, replace=False)
        train_ids.sort()
        train_x = np.asarray(corpus_mm[train_ids], dtype=np.float32)
    else:
        train_x = np.asarray(corpus_mm[:sample_n], dtype=np.float32)

    print(f"Training IVF on {sample_n:,} samples...")
    ivf.train(train_x)

    print("Adding corpus to index...")

    for start in tqdm(
        range(0, corpus_count, INDEX_BATCH_SIZE),
        desc="Indexing",
        unit="vec",
    ):
        end = min(start + INDEX_BATCH_SIZE, corpus_count)
        ivf.add(np.asarray(corpus_mm[start:end], dtype=np.float32))

    faiss.write_index(ivf, str(index_path))

    print(f"Saved IVF index: {index_path}")

    return ivf


def search(force_rebuild_index: bool = False) -> None:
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

    print(f"Doc encoder:   {DOC_MODEL}")
    print(f"Query encoder: {QUERY_MODEL}")
    print(f"Normalized embeddings: {NORMALIZE_EMBEDDINGS}")
    print(f"FAISS backend: CPU")
    print(f"Evaluating on {len(eval_indices):,} queries with valid TripClick qrels")

    ivf = build_or_load_ivf(
        corpus_fbin,
        index_path,
        dim,
        corpus_count,
        force_rebuild_index,
    )

    print(f"Index: {ivf.ntotal:,} vectors")

    print("\nMetrics computed against TripClick qrels.")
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

    print("=" * 63)


# -----------------------------
# Info and CLI
# -----------------------------


def print_info() -> None:
    print("\n" + "=" * 70)
    print(f"Output directory: {OUT_DIR}")
    print("=" * 70)

    for name in ["corpus.fbin", "queries.fbin"]:
        path = OUT_DIR / name

        if path.exists():
            _, n, d = read_fbin(path)
            size_gb = path.stat().st_size / 1e9
            print(f"{name}: n={n:,}, d={d}, size={size_gb:.2f} GB")
        else:
            print(f"{name}: missing")

    qrels_path = OUT_DIR / "qrels.ibin"

    if qrels_path.exists():
        qrels = read_ibin(qrels_path)
        size_mb = qrels_path.stat().st_size / 1e6
        matched = int(np.sum(np.any(qrels >= 0, axis=1)))
        print(
            f"qrels.ibin: n={qrels.shape[0]:,}, k={qrels.shape[1]}, "
            f"matched_queries={matched:,}, size={size_mb:.2f} MB"
        )
    else:
        print("qrels.ibin: missing")

    index_path = OUT_DIR / "ivf_index.faiss"

    if index_path.exists():
        size_gb = index_path.stat().st_size / 1e9
        print(f"ivf_index.faiss: size={size_gb:.2f} GB")
    else:
        print("ivf_index.faiss: missing")

    for name in ["corpus_ids.txt", "query_ids.txt"]:
        path = OUT_DIR / name
        print(f"{name}: {'exists' if path.exists() else 'missing'}")


def data_ready() -> bool:
    return (
        fbin_ready(OUT_DIR / "corpus.fbin")
        and fbin_ready(OUT_DIR / "queries.fbin")
        and (OUT_DIR / "qrels.ibin").exists()
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="TripClick normalized PubMedBERT embedding + FAISS IVF evaluation"
    )

    parser.add_argument(
        "mode",
        nargs="?",
        choices=["embed", "tune", "search", "all", "info"],
        default=None,
        help="embed = encode corpus + head.test queries/qrels; tune = encode head.val "
             "queries; search = evaluate; all = embed then search; info = file info",
    )
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--tsv-root", type=Path, default=None,
                        help="benchmark_tsv folder (default: <out-dir>/benchmark_tsv)")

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
    configure(args.out_dir, args.tsv_root)

    if args.mode is None:
        args.mode = "search" if data_ready() else "all"

    print(f"PyTorch CUDA available: {torch.cuda.is_available()}")

    if args.mode in {"embed", "all"}:
        embed(force=args.force_embed)

    if args.mode == "tune":
        embed_tune_queries(force=args.force_embed)

    if args.mode in {"search", "all"}:
        search(force_rebuild_index=args.force_index)

    if args.mode == "info":
        print_info()


if __name__ == "__main__":
    main()
