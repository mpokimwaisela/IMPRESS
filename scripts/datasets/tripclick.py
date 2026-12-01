#!/usr/bin/env python3
"""Embeds TripClick documents, queries and tuning queries with MedCPT, and writes qrels."""

from __future__ import annotations

import argparse
import random
import struct
import sys
from pathlib import Path
from typing import Iterator, Optional

import faiss
import numpy as np
from tqdm.auto import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lib.core import fetch_zenodo  # noqa: E402
from lib.ivf import bin_ready, read_bin, write_bin  # noqa: E402

DOC_MODEL = "ncbi/MedCPT-Article-Encoder"
QUERY_MODEL = "ncbi/MedCPT-Query-Encoder"

OUT_DIR = Path("datasets/tripclick")

TRIPCLICK_ROOT = OUT_DIR / "benchmark_tsv"
DOCS_TSV = TRIPCLICK_ROOT / "documents" / "docs.tsv"
TOPICS_TSV = TRIPCLICK_ROOT / "topics" / "topics.head.test.tsv"
QRELS_TSV = TRIPCLICK_ROOT / "qrels" / "qrels.dctr.head.test.tsv"
TUNE_TOPICS_TSV = TRIPCLICK_ROOT / "topics" / "topics.head.val.tsv"


def configure(out_dir: Path, tsv_root: Optional[Path]) -> None:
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

SEED = 12345


def require_torch_gpu() -> str:
    import torch

    if not torch.cuda.is_available():
        print("CUDA not available: embedding on the CPU")
        return "cpu"
    return "cuda"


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
    if "<eot>" in text:
        title, abstract = text.split("<eot>", 1)
        return title.strip(), abstract.strip()
    return text.strip(), ""


def iter_id_text_batches(path: Path, chunk_size: int, *, is_doc: bool) -> Iterator[tuple[list[str], list]]:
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
    qrels_tsv: Path, corpus_ids_path: Path, query_ids_path: Path, out_ibin: Path, force: bool = False
) -> None:
    corpus_ids = read_ids(corpus_ids_path)
    query_ids = read_ids(query_ids_path)

    if out_ibin.exists() and not force:
        cached = np.asarray(read_bin(out_ibin, np.int32))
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

    max_positives = max((len(docs) for docs in positives), default=0)
    width = max(max_positives, 1)

    gt = np.full((len(query_ids), width), -1, dtype=np.int32)

    for qi, docs in enumerate(positives):
        if docs:
            row = sorted(docs)
            gt[qi, : len(row)] = row

    write_bin(out_ibin, gt)

    matched_queries = int(np.sum(np.any(gt >= 0, axis=1)))

    print(
        f"Wrote qrels: {out_ibin}\n"
        f"  matched_queries={matched_queries}/{len(query_ids)}\n"
        f"  matched_pairs={matched_pairs}\n"
        f"  max_positives_per_query={max_positives}\n"
        f"  skipped_unknown_queries={skipped_unknown_queries}\n"
        f"  skipped_unknown_docs={skipped_unknown_docs}"
    )


def load_encoder(model_name: str, device: str) -> tuple[AutoTokenizer, AutoModel]:
    from transformers import AutoModel, AutoTokenizer

    print(f"Loading encoder: {model_name}")
    print(f"Embedding device: {device}")

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name).to(device).eval()

    return tokenizer, model


def encode_batch_cls(
    tokenizer: AutoTokenizer, model: AutoModel, items: list, *, max_length: int, device: str, normalize: bool
) -> np.ndarray:
    import torch

    enc = tokenizer(items, truncation=True, padding=True, max_length=max_length, return_tensors="pt").to(
        device
    )
    with torch.no_grad():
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
    if bin_ready(out_fbin) and out_ids.exists() and not force:
        n, d = read_bin(out_fbin, np.float32).shape
        print(f"{label} embeddings cached: {out_fbin} | n={n:,}, d={d}")
        return n, d

    total_lines = count_lines(tsv_path)
    writer = StreamingFbinWriter(out_fbin)

    out_ids.parent.mkdir(parents=True, exist_ok=True)

    with out_ids.open("w", encoding="utf-8") as id_out:
        progress = tqdm(total=total_lines, desc=f"Encoding {label}", unit="line")

        for ids, items in iter_id_text_batches(tsv_path, TEXT_READ_CHUNK_SIZE, is_doc=is_doc):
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
    import torch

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

    corpus_ok = bin_ready(corpus_fbin) and corpus_ids.exists() and not force
    queries_ok = bin_ready(queries_fbin) and query_ids.exists() and not force

    dim: Optional[int] = None
    qdim: Optional[int] = None

    try:
        if corpus_ok:
            corpus_count, dim = read_bin(corpus_fbin, np.float32).shape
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
            query_count, qdim = read_bin(queries_fbin, np.float32).shape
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


def embed_tune_queries(force: bool = False) -> None:
    device = require_torch_gpu()
    if not TUNE_TOPICS_TSV.exists():
        raise FileNotFoundError(f"Missing required file: {TUNE_TOPICS_TSV}")
    q_tok, q_model = load_encoder(QUERY_MODEL, device)
    n, d = encode_tsv_to_fbin(
        tokenizer=q_tok,
        model=q_model,
        tsv_path=TUNE_TOPICS_TSV,
        out_fbin=OUT_DIR / "tune_queries.fbin",
        out_ids=OUT_DIR / "tune_query_ids.txt",
        batch_size=QUERY_ENCODE_BATCH_SIZE,
        max_length=QUERY_MAX_SEQ_LENGTH,
        label="tune queries",
        is_doc=False,
        device=device,
        force=force,
    )
    print(f"Tuning queries: n={n:,}, d={d} -> {OUT_DIR / 'tune_queries.fbin'}")


def main() -> None:
    parser = argparse.ArgumentParser(description="TripClick MedCPT embeddings")

    parser.add_argument(
        "mode",
        nargs="?",
        choices=["fetch", "embed", "all", "tune"],
        default="all",
        help="fetch: the prepared embeddings from Zenodo; embed (= all): corpus + head.test queries/qrels; "
        "tune: head.val queries",
    )
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    parser.add_argument(
        "--tsv-root", type=Path, default=None, help="benchmark_tsv folder (default: <out-dir>/benchmark_tsv)"
    )

    parser.add_argument("--force-embed", action="store_true", help="Recompute qrels and embeddings.")

    args = parser.parse_args()
    configure(args.out_dir, args.tsv_root)

    if args.mode == "fetch":
        fetch_zenodo("impress-tripclick.tar")
    elif args.mode == "tune":
        embed_tune_queries(force=args.force_embed)
    else:
        embed(force=args.force_embed)


if __name__ == "__main__":
    main()
