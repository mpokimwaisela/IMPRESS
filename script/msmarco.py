import argparse
import os
import struct

import ir_datasets
import numpy as np
from sentence_transformers import SentenceTransformer
from tqdm.auto import tqdm

DATASET = "BeIR/msmarco"
MODEL = "BAAI/bge-small-en-v1.5"


def _encode_with_fallback(model, texts, batch_size):
    cur_batch = batch_size
    while True:
        try:
            vecs = model.encode(
                texts,
                batch_size=cur_batch,
                convert_to_numpy=True,
                normalize_embeddings=True,
                show_progress_bar=False,
            ).astype(np.float32)
            return vecs, cur_batch
        except (RuntimeError, MemoryError) as exc:
            msg = str(exc).lower()
            oom = isinstance(exc, MemoryError) or "out of memory" in msg or "cannot allocate memory" in msg
            if not oom or cur_batch <= 8:
                raise
            next_batch = max(8, cur_batch // 2)
            print(f"\nOOM at batch_size={cur_batch}; retrying with {next_batch}")
            cur_batch = next_batch


def write_embeddings(entries, model, out_fbin, out_ids, batch_size, label, map_only_ids=None, total=None):
    os.makedirs(os.path.dirname(out_fbin), exist_ok=True)
    count = 0
    dim = None
    id_to_index = {}

    with open(out_fbin, "wb") as f_bin, open(out_ids, "w", encoding="utf-8") as f_ids:
        f_bin.write(struct.pack("<II", 0, 0))
        batch_ids, batch_texts = [], []
        progress = tqdm(total=total, desc=label, unit="vec")

        for item_id, text in entries:
            batch_ids.append(item_id)
            batch_texts.append(text)
            if len(batch_texts) < batch_size:
                continue

            vecs, batch_size = _encode_with_fallback(model, batch_texts, batch_size)

            if dim is None:
                dim = vecs.shape[1]

            for item in batch_ids:
                if map_only_ids is None or item in map_only_ids:
                    id_to_index[item] = count
                f_ids.write(f"{item}\n")
                count += 1

            f_bin.write(vecs.tobytes())
            progress.update(len(batch_ids))
            batch_ids, batch_texts = [], []

        if batch_texts:
            vecs, batch_size = _encode_with_fallback(model, batch_texts, batch_size)

            if dim is None:
                dim = vecs.shape[1]

            for item in batch_ids:
                if map_only_ids is None or item in map_only_ids:
                    id_to_index[item] = count
                f_ids.write(f"{item}\n")
                count += 1

            f_bin.write(vecs.tobytes())
            progress.update(len(batch_ids))

        if dim is None:
            progress.close()
            raise ValueError("No embeddings produced")

        f_bin.seek(0)
        f_bin.write(struct.pack("<II", count, dim))
        progress.close()

    print(f"{label}: embedded {count} items")
    return count, id_to_index


def write_groundtruth_ibin(positive_qrels, qid_map, docid_map, out_ibin):
    num_queries = len(qid_map)
    qrel_lists = [[] for _ in range(num_queries)]

    for qid, docid, rel in positive_qrels:
        if qid not in qid_map or docid not in docid_map:
            continue
        qrel_lists[qid_map[qid]].append(docid_map[docid])

    k = max((len(docids) for docids in qrel_lists), default=0)
    gt = np.full((num_queries, k), -1, dtype=np.int32)

    for qidx, docids in enumerate(qrel_lists):
        if not docids:
            continue
        gt[qidx, : len(docids)] = np.asarray(docids, dtype=np.int32)

    with open(out_ibin, "wb") as f:
        f.write(struct.pack("<II", num_queries, k))
        if k > 0:
            f.write(gt.tobytes())


def main():
    parser = argparse.ArgumentParser(description="Embed MS MARCO using bge-small-en-v1.5")
    parser.add_argument("--out-dir", default="data/msmarco_bge-small-en-v1.5")
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()

    print(f"Loading model: {MODEL}")
    model = SentenceTransformer(MODEL)
    model.max_seq_length = 512

    print("Loading dataset: beir/msmarco")
    ir_ds = ir_datasets.load("beir/msmarco")
    corpus_ds = ir_ds.docs_iter()
    queries_ds = ir_ds.queries_iter()
    corpus_total = ir_ds.docs_count()
    qrels_ds = (
        row
        for split in ("train", "dev", "test")
        for row in ir_datasets.load(f"beir/msmarco/{split}").qrels_iter()
    )

    positive_qrels = []
    needed_qids = set()
    needed_docids = set()
    for row in qrels_ds:
        rel = getattr(row, "relevance", 0)
        qid = str(getattr(row, "query_id", ""))
        docid = str(getattr(row, "doc_id", ""))
        if not (rel and rel > 0):
            continue
        positive_qrels.append((qid, docid, rel))
        needed_qids.add(qid)
        needed_docids.add(docid)
    print(f"Loaded {len(positive_qrels)} positive qrels")
    query_total = len(needed_qids)

    corpus_out = os.path.join(args.out_dir, "corpus.fbin")
    corpus_ids_out = os.path.join(args.out_dir, "corpus_ids.txt")
    queries_out = os.path.join(args.out_dir, "queries.fbin")
    query_ids_out = os.path.join(args.out_dir, "query_ids.txt")
    qrels_out = os.path.join(args.out_dir, "qrels.ibin")

    print(f"Output directory: {args.out_dir}")

    def corpus_iter():
        for row in corpus_ds:
            docid = str(getattr(row, "doc_id", ""))
            title = getattr(row, "title", "") or ""
            text = getattr(row, "text", "") or ""
            yield docid, f"{title} {text}".strip()

    def queries_iter():
        for row in queries_ds:
            qid = str(getattr(row, "query_id", ""))
            text = getattr(row, "text", "") or ""
            if qid not in needed_qids:
                continue
            yield qid, text.strip()

    print("Encoding corpus...")
    corpus_count, docid_map = write_embeddings(
        corpus_iter(),
        model,
        corpus_out,
        corpus_ids_out,
        args.batch_size,
        "corpus",
        map_only_ids=needed_docids,
        total=corpus_total,
    )
    print(f"Wrote {corpus_count} corpus embeddings to {corpus_out} (kept {len(docid_map)} qrel-linked doc IDs in memory)")

    print("Encoding queries...")
    query_count, qid_map = write_embeddings(
        queries_iter(),
        model,
        queries_out,
        query_ids_out,
        args.batch_size,
        "queries",
        total=query_total,
    )
    print(f"Wrote {query_count} query embeddings to {queries_out}")

    print("Converting qrels...")
    write_groundtruth_ibin(positive_qrels, qid_map, docid_map, qrels_out)
    print(f"Wrote qrels ibin file to {qrels_out}")
    print("Done.")


if __name__ == "__main__":
    main()
