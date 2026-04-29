# Output files (data/bge-small-en-v1.5/)
# =======================================
# corpus.fbin  — 8-byte header [N, D] as uint32, then N*D float32 values.
#                Each row is a 384-dim embedding of a corpus passage (8.8M rows).
# queries.fbin — Same format. Each row is a 384-dim query embedding (6980 rows).
# qrels.ibin   — 8-byte header [Q, K] as uint32, then Q*K int32 values.
#                Row i holds the corpus indices relevant to query i. K=1 for MSMARCO
#                (one positive per query). -1 means no relevant passage.

import os
import struct

import numpy as np
import torch
from datasets import load_dataset
from FlagEmbedding import FlagModel
from tqdm.auto import tqdm


MODEL = "BAAI/bge-small-en-v1.5"
QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages:"
OUT_DIR = "data/bge-small-en-v1.5"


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


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", nargs="?", choices=["embed"],
                        help="embed = encode corpus, queries, and qrels. "
                             "Default: embed.")
    parser.parse_args()
    embed()
