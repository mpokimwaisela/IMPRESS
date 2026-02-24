import argparse
import os
import struct
from typing import Dict, Iterable, Optional, Tuple

import numpy as np


def _extract_dense(embeddings):
    if isinstance(embeddings, dict):
        for key in ("dense_vecs", "dense", "embeddings", "sentence_embedding"):
            if key in embeddings:
                return embeddings[key]
        raise ValueError("Unable to find dense embeddings in BGEM3 output dict")
    return embeddings


def write_f32_embeddings(
    entries: Iterable[Tuple[str, str]],
    model,
    out_f32: str,
    out_ids: str,
    batch_size: int,
    normalize: bool,
    max_length: int,
) -> Dict[str, int]:
    id_to_index: Dict[str, int] = {}
    count = 0
    dim = None

    os.makedirs(os.path.dirname(out_f32), exist_ok=True)

    with open(out_f32, "wb") as f_bin, open(out_ids, "w", encoding="utf-8") as f_ids:
        # Placeholder header (rows, dim)
        f_bin.write(struct.pack("<ii", 0, 0))

        batch_ids = []
        batch_texts = []
        for doc_id, text in entries:
            batch_ids.append(doc_id)
            batch_texts.append(text)
            if len(batch_texts) >= batch_size:
                embeddings = model.encode(batch_texts, batch_size=batch_size, max_length=max_length)
                dense = _extract_dense(embeddings)
                dense = np.asarray(dense, dtype=np.float32)
                if normalize:
                    norms = np.linalg.norm(dense, axis=1, keepdims=True)
                    norms[norms == 0.0] = 1.0
                    dense = dense / norms

                if dim is None:
                    dim = dense.shape[1]
                for doc_id in batch_ids:
                    id_to_index[doc_id] = count
                    f_ids.write(f"{doc_id}\n")
                    count += 1
                f_bin.write(dense.tobytes())

                batch_ids = []
                batch_texts = []

        if batch_texts:
            embeddings = model.encode(batch_texts, batch_size=batch_size, max_length=max_length)
            dense = _extract_dense(embeddings)
            dense = np.asarray(dense, dtype=np.float32)
            if normalize:
                norms = np.linalg.norm(dense, axis=1, keepdims=True)
                norms[norms == 0.0] = 1.0
                dense = dense / norms

            if dim is None:
                dim = dense.shape[1]
            for doc_id in batch_ids:
                id_to_index[doc_id] = count
                f_ids.write(f"{doc_id}\n")
                count += 1
            f_bin.write(dense.tobytes())

        if dim is None:
            raise ValueError("No embeddings produced")

        # Fix header
        f_bin.seek(0)
        f_bin.write(struct.pack("<ii", count, dim))

    return id_to_index


def write_qrels_int(qrels_path: str, out_path: str, qid_map: Dict[str, int], docid_map: Dict[str, int]) -> None:
    with open(qrels_path, "r", encoding="utf-8") as f_in, open(out_path, "w", encoding="utf-8") as f_out:
        for line in f_in:
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            if len(parts) >= 4:
                qid, _, docid, rel = parts[0], parts[1], parts[2], parts[3]
            elif len(parts) >= 3:
                qid, docid, rel = parts[0], parts[1], parts[2]
            else:
                continue
            if qid not in qid_map or docid not in docid_map:
                continue
            try:
                rel_val = int(rel)
            except ValueError:
                continue
            if rel_val <= 0:
                continue
            f_out.write(f"{qid_map[qid]}\t{docid_map[docid]}\t{rel_val}\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="MS MARCO embeddings with BGEM3FlagModel")
    parser.add_argument("--hf-name", default="BeIR/msmarco",
                        help="HuggingFace dataset name for BEIR MSMARCO")
    parser.add_argument("--ir-name", default="beir/msmarco",
                        help="ir_datasets dataset name (default: beir/msmarco)")
    parser.add_argument("--source", choices=["auto", "hf", "ir"], default="auto",
                        help="Dataset source: auto tries HF then ir_datasets")
    parser.add_argument("--out-dir", default="data/", help="Output directory")
    parser.add_argument("--model", default="BAAI/bge-m3", help="Model name for BGEM3FlagModel")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--max-corpus", type=int, default=None)
    parser.add_argument("--max-queries", type=int, default=None)
    parser.add_argument("--streaming", action="store_true",
                        help="Use HF streaming mode (lower memory, may be slower).")
    parser.add_argument("--normalize", action="store_true",
                        help="L2-normalize embeddings (recommended for IP)")
    args = parser.parse_args()

    corpus_ds = None
    queries_ds = None
    qrels_ds = None
    use_ir = False

    if args.source in ("auto", "hf"):
        try:
            from datasets import load_dataset
            print(f"Loading HuggingFace dataset: {args.hf_name} (streaming={args.streaming})")
            corpus_ds = load_dataset(args.hf_name, "corpus", split="train", streaming=args.streaming)
            queries_ds = load_dataset(args.hf_name, "queries", split="train", streaming=args.streaming)
        except RuntimeError as exc:
            if args.source == "hf":
                raise
            msg = str(exc)
            if "Dataset scripts are no longer supported" in msg:
                print("HF datasets v3+ does not support dataset scripts; falling back to ir_datasets")
                use_ir = True
            else:
                raise

    if args.source == "ir" or use_ir:
        import ir_datasets
        print(f"Loading ir_datasets: {args.ir_name}")
        ir_ds = ir_datasets.load(args.ir_name)
        corpus_ds = ir_ds.docs_iter()
        queries_ds = ir_ds.queries_iter()
        qrels_ds = ir_ds.qrels_iter() if hasattr(ir_ds, "qrels_iter") else None

    from FlagEmbedding import BGEM3FlagModel

    os.makedirs(args.out_dir, exist_ok=True)
    corpus_out = os.path.join(args.out_dir, "corpus.f32")
    corpus_ids_out = os.path.join(args.out_dir, "corpus_ids.txt")
    queries_out = os.path.join(args.out_dir, "queries.f32")
    query_ids_out = os.path.join(args.out_dir, "query_ids.txt")
    qrels_int_out = os.path.join(args.out_dir, "qrels.int.tsv")

    print(f"Loading model: {args.model}")
    model = BGEM3FlagModel(args.model, use_fp16=True)

    def corpus_iter() -> Iterable[Tuple[str, str]]:
        for i, row in enumerate(corpus_ds):
            if args.max_corpus is not None and i >= args.max_corpus:
                break
            if use_ir or args.source == "ir":
                doc_id = str(getattr(row, "doc_id", ""))
                title = getattr(row, "title", "") or ""
                text = getattr(row, "text", "") or ""
            else:
                doc_id = str(row.get("_id"))
                title = row.get("title", "") or ""
                text = row.get("text", "") or ""
            content = (title + " " + text).strip()
            yield doc_id, content

    def queries_iter() -> Iterable[Tuple[str, str]]:
        for i, row in enumerate(queries_ds):
            if args.max_queries is not None and i >= args.max_queries:
                break
            if use_ir or args.source == "ir":
                qid = str(getattr(row, "query_id", ""))
                text = getattr(row, "text", "") or ""
            else:
                qid = str(row.get("_id"))
                text = row.get("text", "") or ""
            yield qid, text.strip()

    print("Encoding corpus...")
    docid_map = write_f32_embeddings(
        corpus_iter(), model, corpus_out, corpus_ids_out, args.batch_size, args.normalize, args.max_length
    )
    print(f"Wrote {len(docid_map)} corpus embeddings to {corpus_out}")

    print("Encoding queries...")
    qid_map = write_f32_embeddings(
        queries_iter(), model, queries_out, query_ids_out, args.batch_size, args.normalize, args.max_length
    )
    print(f"Wrote {len(qid_map)} query embeddings to {queries_out}")

    # Load qrels after embedding to avoid holding large structures in memory.
    # We write a simple 3-column TSV: query_index \t doc_index \t relevance
    print("Converting qrels")
    if use_ir or args.source == "ir":
        if qrels_ds is None:
            print("ir_datasets qrels not available; skipping qrels output")
        else:
            with open(qrels_int_out, "w", encoding="utf-8") as f_out:
                for row in qrels_ds:
                    qid = str(getattr(row, "query_id", ""))
                    docid = str(getattr(row, "doc_id", ""))
                    rel = getattr(row, "relevance", 0)
                    if qid in qid_map and docid in docid_map and rel and rel > 0:
                        f_out.write(f"{qid_map[qid]}\t{docid_map[docid]}\t{int(rel)}\n")
            print(f"Wrote qrels int file to {qrels_int_out}")
    else:
        from datasets import load_dataset
        qrels_ds = load_dataset(args.hf_name, "qrels", split="test", streaming=args.streaming)
        with open(qrels_int_out, "w", encoding="utf-8") as f_out:
            for row in qrels_ds:
                qid = str(row.get("query-id"))
                docid = str(row.get("corpus-id"))
                rel = row.get("score", 0)
                if qid in qid_map and docid in docid_map and rel and rel > 0:
                    f_out.write(f"{qid_map[qid]}\t{docid_map[docid]}\t{int(rel)}\n")
        print(f"Wrote qrels int file to {qrels_int_out}")


    print("Done.")


if __name__ == "__main__":
    main()
