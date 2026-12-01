#!/usr/bin/env python3
"""Embeds MS MARCO passages, queries and tuning queries with BGE, and writes qrels."""

from __future__ import annotations

import argparse
import random
import struct
import sys
from pathlib import Path
from typing import Optional

import faiss
import numpy as np
from tqdm.auto import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lib.core import fetch_zenodo  # noqa: E402
from lib.ivf import bin_ready, read_bin, write_bin  # noqa: E402

MODEL = "BAAI/bge-small-en-v1.5"
QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages:"

OUT_DIR = Path("datasets/msmarco")

BEIR_DATASET = "msmarco"
BEIR_SPLIT = "dev"
BEIR_DATA_DIR = Path("datasets") / BEIR_DATASET
BEIR_DOWNLOAD_URL = "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/msmarco.zip"
EXPECTED_MSMARCO_PASSAGES = 8_841_823

SEED = 12345
NORMALIZE_EMBEDDINGS = True
MAX_POSITIVES_PER_QUERY = 1


def ensure_beir_dataset() -> Path:
    from beir import util

    if BEIR_DATA_DIR.exists():
        return BEIR_DATA_DIR

    BEIR_DATA_DIR.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading BEIR/MS MARCO to {BEIR_DATA_DIR.parent}...")
    downloaded = util.download_and_unzip(BEIR_DOWNLOAD_URL, str(BEIR_DATA_DIR.parent))
    return Path(downloaded)


def load_beir_msmarco():
    from beir.datasets.data_loader import GenericDataLoader

    data_path = ensure_beir_dataset()
    corpus, queries, qrels = GenericDataLoader(data_folder=str(data_path)).load(split=BEIR_SPLIT)

    print(
        f"Loaded BEIR/{BEIR_DATASET} split={BEIR_SPLIT}: "
        f"corpus={len(corpus)} queries={len(queries)} qrels={len(qrels)}"
    )

    if len(corpus) != EXPECTED_MSMARCO_PASSAGES:
        print(
            f"WARNING: expected {EXPECTED_MSMARCO_PASSAGES} MS MARCO passages, " f"but loaded {len(corpus)}."
        )

    return corpus, queries, qrels


def make_passage_text(doc: dict) -> str:
    return str(doc.get("text", "")).strip()


def build_beir_arrays(corpus: dict, queries: dict, qrels: dict) -> tuple[list[str], list[str], np.ndarray]:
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


def load_flag_model(device: str) -> FlagModel:
    from FlagEmbedding import FlagModel

    return FlagModel(
        MODEL,
        query_instruction_for_retrieval=QUERY_INSTRUCTION,
        use_fp16=(device == "cuda"),
        devices=[device],
    )


def encode_to_fbin(
    model: FlagModel, texts: list[str], out_fbin: Path, batch_size: int, label: str, *, is_query: bool = False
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
    import torch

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
        write_bin(qrels_ibin, gt)
        matched_queries = int(np.sum(np.any(gt >= 0, axis=1)))
        print(f"Wrote qrels: {matched_queries}/{gt.shape[0]} matched -> {qrels_ibin}")
    else:
        cached_gt = np.asarray(read_bin(qrels_ibin, np.int32))
        if cached_gt.shape != gt.shape:
            raise ValueError(
                f"Cached qrels shape mismatch: {cached_gt.shape}, expected {gt.shape}. "
                "Use --force-embed to rebuild."
            )
        matched_queries = int(np.sum(np.any(cached_gt >= 0, axis=1)))
        print(f"Qrels cached: {qrels_ibin} | " f"matched_queries={matched_queries}/{cached_gt.shape[0]}")

    corpus_ok = (not force) and bin_ready(corpus_fbin)
    queries_ok = (not force) and bin_ready(queries_fbin)

    corpus_count: Optional[int] = None
    query_count: Optional[int] = None
    dim: Optional[int] = None

    if corpus_ok:
        corpus_count, dim = read_bin(corpus_fbin, np.float32).shape
        if corpus_count != len(corpus_texts):
            raise ValueError(
                f"Cached corpus size mismatch: corpus.fbin has {corpus_count}, "
                f"BEIR corpus has {len(corpus_texts)}. Use --force-embed to rebuild."
            )
        print(f"Corpus embeddings cached: {corpus_fbin}")

    if queries_ok:
        query_count, qdim = read_bin(queries_fbin, np.float32).shape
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
                corpus_count, dim = encode_to_fbin(model, corpus_texts, corpus_fbin, batch_size, "corpus")

            if not queries_ok:
                query_count, qdim = encode_to_fbin(
                    model, query_texts, queries_fbin, batch_size, "queries", is_query=True
                )
                if dim is not None and dim != qdim:
                    raise ValueError(f"Corpus/query dim mismatch: {dim} vs {qdim}")
                dim = qdim
        finally:
            del model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()


TUNE_QUERIES = 5000


def msmarco_v21_queries(split: str) -> tuple[list[str], list[str]]:
    import pyarrow.parquet as pq
    from huggingface_hub import snapshot_download

    root = Path(snapshot_download("ms_marco", repo_type="dataset", allow_patterns=[f"v2.1/{split}-*"]))
    files = sorted(root.glob(f"v2.1/{split}-*.parquet"))
    table = pq.ParquetDataset(files).read(columns=["query_id", "query"])
    return ([str(q) for q in table.column("query_id").to_pylist()], table.column("query").to_pylist())


def embed_tune_queries(out_dir: Path, n: int = TUNE_QUERIES) -> None:
    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    batch_size = 512 if device == "cuda" else 64
    model = load_flag_model(device)

    eval_q = read_bin(out_dir / "queries.fbin", np.float32)
    val_ids, val_texts = msmarco_v21_queries("validation")
    pick = np.random.default_rng(SEED).choice(len(val_texts), 2000, replace=False)
    vecs = np.asarray(model.encode_queries([val_texts[i] for i in pick]), dtype=np.float32)
    faiss.normalize_L2(vecs)
    best = (vecs @ np.asarray(eval_q).T).max(axis=1)
    matches = int((best > 0.999).sum())
    expected = 2000 * eval_q.shape[0] / len(val_texts)
    print(
        f"Encoder check: {matches} of 2000 validation queries match an evaluation "
        f"vector (expected ~{expected:.0f} if the encoding is identical)"
    )
    if matches < 0.5 * expected:
        raise SystemExit("Encoder check failed: embeddings differ from queries.fbin")

    ids, texts = msmarco_v21_queries("train")
    pick = np.sort(np.random.default_rng(SEED).choice(len(texts), n, replace=False))
    encode_to_fbin(
        model,
        [texts[i] for i in pick],
        out_dir / "tune_queries.fbin",
        batch_size,
        "tune queries",
        is_query=True,
    )
    (out_dir / "tune_query_ids.txt").write_text("".join(f"{ids[i]}\n" for i in pick))


def main() -> None:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "mode",
        nargs="?",
        choices=["fetch", "embed", "all", "tune"],
        default="all",
        help="fetch: the prepared embeddings from Zenodo; embed (= all): encode corpus, queries and qrels; "
        "tune: embed training queries",
    )

    parser.add_argument(
        "--out-dir", type=Path, default=OUT_DIR, help="dataset folder (tune mode), e.g. datasets/ms_marco"
    )

    parser.add_argument(
        "--tune-queries", type=int, default=TUNE_QUERIES, help="training queries to embed in tune mode"
    )

    parser.add_argument("--force-embed", action="store_true", help="Recompute qrels and embeddings.")

    args = parser.parse_args()

    if args.mode == "fetch":
        fetch_zenodo("impress-msmarco.tar")
        return
    if args.mode == "tune":
        embed_tune_queries(args.out_dir, args.tune_queries)
        return

    embed(force=args.force_embed)


if __name__ == "__main__":
    main()
