# Output files (data/bge-small-en-v1.5/)
# =======================================
# corpus.fbin  — 8-byte header [N, D] as uint32, then N*D float32 values.
#                Each row is a 384-dim embedding of a corpus passage (8.8M rows).
# queries.fbin — Same format. Each row is a 384-dim query embedding (6980 rows).
# qrels.ibin   — 8-byte header [Q, K] as uint32, then Q*K int32 values.
#                Row i holds the corpus indices relevant to query i. K=1 for MSMARCO
#                (one positive per query). -1 means no relevant passage.
# ivf_index.faiss — FAISS IVF index built from corpus.fbin.

import os
import struct
import time

import faiss
import numpy as np
import torch
from datasets import load_dataset
from FlagEmbedding import FlagModel
from tqdm.auto import tqdm


MODEL = "BAAI/bge-small-en-v1.5"
QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages:"
OUT_DIR = "data/bge-small-en-v1.5"
NUM_EVAL_QUERIES = 1000
NLIST = 4096


# I/O utilities
def read_fbin(path):
    with open(path, "rb") as f:
        n, d = struct.unpack("<II", f.read(8))
    return np.memmap(path, dtype=np.float32, mode="r", offset=8, shape=(n, d)), n, d


def fbin_ready(path):
    """Check that an fbin file exists and has a valid (non-zero) header."""
    if not os.path.exists(path):
        return False
    with open(path, "rb") as f:
        header = f.read(8)
        if len(header) < 8:
            return False
        n, d = struct.unpack("<II", header)
        return n > 0 and d > 0


def write_ibin(path, gt):
    n, k = gt.shape
    with open(path, "wb") as f:
        f.write(struct.pack("<II", n, k))
        f.write(gt.astype(np.int32).tobytes())


def read_ibin(path):
    with open(path, "rb") as f:
        n, k = struct.unpack("<II", f.read(8))
        return np.frombuffer(f.read(), dtype=np.int32).reshape(n, k)


# Encoding 
def encode_to_fbin(model, texts, out_fbin, batch_size, label, is_query=False):
    """Encode texts with FlagModel, write to fbin. Returns (count, dim)."""
    os.makedirs(os.path.dirname(out_fbin), exist_ok=True)
    count, dim = 0, None

    import tqdm as _tqdm_mod
    _orig_init = _tqdm_mod.tqdm.__init__

    def _silent_init(self, *args, **kwargs):
        kwargs["disable"] = True
        _orig_init(self, *args, **kwargs)

    with open(out_fbin, "wb") as f:
        f.write(struct.pack("<II", 0, 0))  # placeholder header
        progress = tqdm(total=len(texts), desc=label, unit="vec")

        _tqdm_mod.tqdm.__init__ = _silent_init
        for start in range(0, len(texts), batch_size):
            batch = texts[start : start + batch_size]
            if is_query:
                vecs = model.encode_queries(batch)
            else:
                vecs = model.encode(batch)
            vecs = np.asarray(vecs, dtype=np.float32)
            if dim is None:
                dim = vecs.shape[1]
            f.write(vecs.tobytes())
            count += len(batch)
            progress.update(len(batch))

        _tqdm_mod.tqdm.__init__ = _orig_init
        f.seek(0)
        f.write(struct.pack("<II", count, dim))
        progress.close()

    print(f"{label}: {count} vectors x {dim} dims -> {out_fbin}")
    return count, dim


# Evaluation metrics recall and MRR
def calc_recall_at_k(results, gt, k):
    hits = 0
    for i in range(len(gt)):
        truth = set(gt[i][gt[i] >= 0])
        if truth:
            hits += len(set(results[i, :k]) & truth) / len(truth)
    return hits / len(gt)


def calc_mrr_at_k(results, gt, k):
    mrr = 0.0
    for i in range(len(gt)):
        truth = set(gt[i][gt[i] >= 0])
        if not truth:
            continue
        for rank, idx in enumerate(results[i, :k], 1):
            if idx in truth:
                mrr += 1.0 / rank
                break
    return mrr / len(gt)


def embed():
    """Encode corpus + queries and write ground truth to disk."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    batch_size = 512 if device == "cuda" else 64
    print(f"Device: {device}  |  batch_size: {batch_size}")

    corpus_fbin = os.path.join(OUT_DIR, "corpus.fbin")
    queries_fbin = os.path.join(OUT_DIR, "queries.fbin")
    qrels_ibin = os.path.join(OUT_DIR, "qrels.ibin")

    print("Loading datasets...")
    corpus_ds = load_dataset("namespace-PT/msmarco-corpus", split="train")
    dev_ds = load_dataset("namespace-PT/msmarco", split="dev")

    corpus_texts = [str(x).strip() for x in corpus_ds["content"]]
    query_texts = [str(x) for x in dev_ds["query"]]
    print(f"Corpus: {len(corpus_texts)}  |  Queries: {len(query_texts)}")
    os.makedirs(OUT_DIR, exist_ok=True)

    # Build ground truth (positive text -> corpus index)
    if not os.path.exists(qrels_ibin):
        print("Building corpus text -> index lookup...")
        text_to_idx = {t: i for i, t in enumerate(corpus_texts)}

        gt = np.full((len(query_texts), 1), -1, dtype=np.int32)
        matched = 0
        for qi, example in enumerate(dev_ds):
            for p in example.get("positive", []):
                txt = str(p).strip()
                if txt in text_to_idx:
                    gt[qi, 0] = text_to_idx[txt]
                    matched += 1
                    break
        del text_to_idx
        write_ibin(qrels_ibin, gt)
        print(f"Wrote qrels: {matched}/{len(query_texts)} matched -> {qrels_ibin}")
    else:
        print(f"Qrels cached: {qrels_ibin}")

    # Encode
    corpus_ok = fbin_ready(corpus_fbin)
    queries_ok = fbin_ready(queries_fbin)

    if corpus_ok and queries_ok:
        print(f"Embeddings cached: {corpus_fbin}, {queries_fbin}")
        return

    model = FlagModel(
        MODEL,
        query_instruction_for_retrieval=QUERY_INSTRUCTION,
        use_fp16=(device == "cuda"),
        devices=[device],
    )

    if not corpus_ok:
        encode_to_fbin(model, corpus_texts, corpus_fbin, batch_size, "corpus")
    if not queries_ok:
        encode_to_fbin(model, query_texts, queries_fbin, batch_size, "queries", is_query=True)
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def search():
    """Build/load FAISS index and run nprobe sweep with Recall@10 + MRR@100."""
    corpus_fbin = os.path.join(OUT_DIR, "corpus.fbin")
    queries_fbin = os.path.join(OUT_DIR, "queries.fbin")
    qrels_ibin = os.path.join(OUT_DIR, "qrels.ibin")
    index_path = os.path.join(OUT_DIR, "ivf_index.faiss")

    for path in (corpus_fbin, queries_fbin, qrels_ibin):
        if not os.path.exists(path):
            print(f"Missing {path}. Run with --embed first.")
            return

    corpus_mm, corpus_count, dim = read_fbin(corpus_fbin)
    queries_mm, query_count, _ = read_fbin(queries_fbin)

    # Select eval queries (first N with valid ground truth)
    full_gt = read_ibin(qrels_ibin)
    valid_indices = [i for i in range(query_count) if full_gt[i, 0] >= 0]
    eval_indices = valid_indices[:NUM_EVAL_QUERIES]
    eval_gt = full_gt[eval_indices]
    eval_queries = np.asarray(queries_mm[eval_indices], dtype=np.float32)
    del queries_mm
    print(f"Evaluating on {len(eval_indices)} queries")

    # Build or load IVF index
    if os.path.exists(index_path):
        print(f"Loading IVF index: {index_path}")
        ivf = faiss.read_index(index_path)
    else:
        ivf = faiss.index_factory(dim, f"IVF{NLIST},Flat", faiss.METRIC_INNER_PRODUCT)
        sample_n = min(256 * NLIST, corpus_count)
        print(f"Training IVF on {sample_n} samples...")
        ivf.train(np.asarray(corpus_mm[:sample_n], dtype=np.float32))

        print("Adding corpus to index...")
        for start in tqdm(range(0, corpus_count, 50_000), desc="Indexing"):
            end = min(start + 50_000, corpus_count)
            ivf.add(np.asarray(corpus_mm[start:end], dtype=np.float32))
        faiss.write_index(ivf, index_path)
        print(f"Saved IVF index: {index_path}")

    del corpus_mm
    print(f"Index: {ivf.ntotal} vectors")

    # nprobe sweep
    k = 100
    print(f"\n{'nprobe':>8}  {'Recall@10':>10}  {'MRR@100':>8}  {'QPS':>8}")
    print("-" * 44)

    for nprobe in [16, 32, 64, 128, 256, 512, 1024]:
        ivf.nprobe = nprobe
        t0 = time.time()
        _, I = ivf.search(eval_queries, k)
        qps = len(eval_queries) / (time.time() - t0)

        recall10 = calc_recall_at_k(I, eval_gt, 10)
        mrr100 = calc_mrr_at_k(I, eval_gt, 100)
        print(f"{nprobe:>8}  {recall10:>10.4f}  {mrr100:>8.4f}  {qps:>8.1f}")

    # Exact search (recall ceiling)
    print("-" * 44)
    flat = faiss.IndexFlatIP(dim)
    corpus_mm, _, _ = read_fbin(corpus_fbin)
    for start in tqdm(range(0, corpus_count, 50_000), desc="FlatIP"):
        end = min(start + 50_000, corpus_count)
        flat.add(np.asarray(corpus_mm[start:end], dtype=np.float32))
    del corpus_mm

    t0 = time.time()
    _, I = flat.search(eval_queries, k)
    qps = len(eval_queries) / (time.time() - t0)
    recall10 = calc_recall_at_k(I, eval_gt, 10)
    mrr100 = calc_mrr_at_k(I, eval_gt, 100)
    print(f"{'exact':>8}  {recall10:>10.4f}  {mrr100:>8.4f}  {qps:>8.1f}")
    print("=" * 44)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", nargs="?", choices=["embed", "search"],
                        help="embed = encode & save; search = FAISS eval. "
                             "Default: search if data exists, else embed first.")
    args = parser.parse_args()

    if args.mode == "embed":
        embed()
    elif args.mode == "search":
        search()
    else:
        # Auto: embed if data missing, then search
        data_ready = all(
            fbin_ready(os.path.join(OUT_DIR, f))
            for f in ("corpus.fbin", "queries.fbin")
        ) and os.path.exists(os.path.join(OUT_DIR, "qrels.ibin"))

        if not data_ready:
            embed()
        search()