import argparse
import json
import os
import struct
from typing import Dict, Iterable, Optional, Tuple

import numpy as np
from sentence_transformers import SentenceTransformer


def iter_corpus_jsonl(path: str, max_items: Optional[int]) -> Iterable[Tuple[str, str]]:
    with open(path, "r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if max_items is not None and i >= max_items:
                break
            obj = json.loads(line)
            doc_id = str(obj.get("_id"))
            title = obj.get("title", "") or ""
            text = obj.get("text", "") or ""
            content = (title + " " + text).strip()
            yield doc_id, content


def iter_queries_jsonl(path: str, max_items: Optional[int]) -> Iterable[Tuple[str, str]]:
    with open(path, "r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if max_items is not None and i >= max_items:
                break
            obj = json.loads(line)
            qid = str(obj.get("_id"))
            text = obj.get("text", "") or ""
            yield qid, text.strip()


def write_f32_embeddings(
    entries: Iterable[Tuple[str, str]],
    model: SentenceTransformer,
    out_f32: str,
    out_ids: str,
    batch_size: int,
    normalize: bool,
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
                embeddings = model.encode(
                    batch_texts, batch_size=batch_size, convert_to_numpy=True
                ).astype(np.float32)
                if normalize:
                    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
                    norms[norms == 0.0] = 1.0
                    embeddings = embeddings / norms

                if dim is None:
                    dim = embeddings.shape[1]
                for idx, doc_id in enumerate(batch_ids):
                    id_to_index[doc_id] = count
                    f_ids.write(f"{doc_id}\n")
                    count += 1
                f_bin.write(embeddings.tobytes())

                batch_ids = []
                batch_texts = []

        if batch_texts:
            embeddings = model.encode(
                batch_texts, batch_size=batch_size, convert_to_numpy=True
            ).astype(np.float32)
            if normalize:
                norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
                norms[norms == 0.0] = 1.0
                embeddings = embeddings / norms

            if dim is None:
                dim = embeddings.shape[1]
            for idx, doc_id in enumerate(batch_ids):
                id_to_index[doc_id] = count
                f_ids.write(f"{doc_id}\n")
                count += 1
            f_bin.write(embeddings.tobytes())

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
    parser = argparse.ArgumentParser(description="Prepare MS MARCO embeddings for IVF index")
    parser.add_argument("--beir-dir", default=None,
                        help="Path to BEIR MSMARCO directory containing corpus.jsonl, queries.jsonl, qrels")
    parser.add_argument("--corpus", default=None, help="Path to corpus.jsonl")
    parser.add_argument("--queries", default=None, help="Path to queries.jsonl")
    parser.add_argument("--qrels", default=None, help="Path to qrels TSV (optional)")
    parser.add_argument("--out-dir", default="data/", help="Output directory")
    parser.add_argument("--model", default="sentence-transformers/msmarco-MiniLM-L6-cos-v5",
                        help="SentenceTransformer model name")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--max-corpus", type=int, default=None)
    parser.add_argument("--max-queries", type=int, default=None)
    parser.add_argument("--normalize", action="store_true",
                        help="L2-normalize embeddings (recommended for IP)")
    args = parser.parse_args()

    corpus_path = args.corpus
    queries_path = args.queries
    qrels_path = args.qrels

    if args.beir_dir:
        if corpus_path is None:
            corpus_path = os.path.join(args.beir_dir, "corpus.jsonl")
        if queries_path is None:
            queries_path = os.path.join(args.beir_dir, "queries.jsonl")
        if qrels_path is None:
            qrels_path = os.path.join(args.beir_dir, "qrels", "test.tsv")
            if not os.path.exists(qrels_path):
                qrels_path = os.path.join(args.beir_dir, "qrels", "dev.tsv")

    if corpus_path is None or queries_path is None:
        raise SystemExit("Provide --corpus and --queries (or --beir-dir)")

    os.makedirs(args.out_dir, exist_ok=True)
    corpus_out = os.path.join(args.out_dir, "corpus.f32")
    corpus_ids_out = os.path.join(args.out_dir, "corpus_ids.txt")
    queries_out = os.path.join(args.out_dir, "queries.f32")
    query_ids_out = os.path.join(args.out_dir, "query_ids.txt")
    qrels_int_out = os.path.join(args.out_dir, "qrels.int.tsv")

    print(f"Loading model: {args.model}")
    model = SentenceTransformer(args.model)

    print("Encoding corpus...")
    corpus_iter = iter_corpus_jsonl(corpus_path, args.max_corpus)
    docid_map = write_f32_embeddings(
        corpus_iter, model, corpus_out, corpus_ids_out, args.batch_size, args.normalize
    )
    print(f"Wrote {len(docid_map)} corpus embeddings to {corpus_out}")

    print("Encoding queries...")
    query_iter = iter_queries_jsonl(queries_path, args.max_queries)
    qid_map = write_f32_embeddings(
        query_iter, model, queries_out, query_ids_out, args.batch_size, args.normalize
    )
    print(f"Wrote {len(qid_map)} query embeddings to {queries_out}")

    if qrels_path and os.path.exists(qrels_path):
        print(f"Converting qrels: {qrels_path}")
        write_qrels_int(qrels_path, qrels_int_out, qid_map, docid_map)
        print(f"Wrote qrels int file to {qrels_int_out}")
    else:
        print("No qrels file provided; skipping qrels conversion")

    print("Done.")


if __name__ == "__main__":
    main()
