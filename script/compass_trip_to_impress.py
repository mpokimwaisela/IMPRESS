#!/usr/bin/env python3
"""Convert Compass TripClick files into the IMPRESS dataset format.

Inputs are Compass/Faiss .fvecs/.ivecs files plus TripClick TSV metadata.
Outputs are IMPRESS .fbin/.ibin files under IMPRESS/datasets/tripclick by
default:

  corpus.fbin       [rows, dim] uint32 header + row-major float32 vectors
  queries.fbin      [rows, dim] uint32 header + row-major float32 vectors
  qrels.ibin        [queries, max_rels] uint32 header + int32 doc offsets
  exact_top10.ibin  converted Compass gt_10.ivecs, useful for ANN recall checks
  corpus_ids.txt    original TripClick pid for each emitted corpus row
  query_ids.txt     original TripClick qid for each emitted query row
"""

from __future__ import annotations

import argparse
import math
import struct
from pathlib import Path

import numpy as np


F32_SIZE = 4
I32_SIZE = 4


def fvecs_shape(path: Path) -> tuple[int, int]:
    with path.open("rb") as f:
        raw = f.read(I32_SIZE)
    if len(raw) != I32_SIZE:
        raise ValueError(f"{path} is too small to contain an fvecs row")
    (dim,) = struct.unpack("<i", raw)
    if dim <= 0:
        raise ValueError(f"{path} has invalid fvecs dim={dim}")
    row_bytes = (dim + 1) * F32_SIZE
    size = path.stat().st_size
    if size % row_bytes:
        raise ValueError(f"{path} size is not divisible by fvecs row size")
    return size // row_bytes, dim


def ivecs_shape(path: Path) -> tuple[int, int]:
    return fvecs_shape(path)


def convert_fvecs_to_fbin(src: Path, dst: Path, chunk_rows: int, normalize: bool) -> tuple[int, int]:
    rows, dim = fvecs_shape(src)
    row_values = dim + 1
    row_bytes = row_values * F32_SIZE

    dst.parent.mkdir(parents=True, exist_ok=True)
    with src.open("rb") as fin, dst.open("wb") as fout:
        fout.write(struct.pack("<II", rows, dim))
        remaining = rows
        while remaining:
            n = min(remaining, chunk_rows)
            data = fin.read(n * row_bytes)
            if len(data) != n * row_bytes:
                raise RuntimeError(f"Unexpected EOF while reading {src}")
            chunk = np.frombuffer(data, dtype="<f4").reshape(n, row_values)[:, 1:].copy()
            if normalize:
                norms = np.linalg.norm(chunk, axis=1, keepdims=True)
                np.divide(chunk, norms, out=chunk, where=norms > 1e-24)
            fout.write(chunk.astype("<f4", copy=False).tobytes())
            remaining -= n
    return rows, dim


def convert_ivecs_to_ibin(src: Path, dst: Path, chunk_rows: int) -> tuple[int, int]:
    rows, dim = ivecs_shape(src)
    row_values = dim + 1
    row_bytes = row_values * I32_SIZE

    dst.parent.mkdir(parents=True, exist_ok=True)
    with src.open("rb") as fin, dst.open("wb") as fout:
        fout.write(struct.pack("<II", rows, dim))
        remaining = rows
        while remaining:
            n = min(remaining, chunk_rows)
            data = fin.read(n * row_bytes)
            if len(data) != n * row_bytes:
                raise RuntimeError(f"Unexpected EOF while reading {src}")
            chunk = np.frombuffer(data, dtype="<i4").reshape(n, row_values)[:, 1:].copy()
            fout.write(chunk.astype("<i4", copy=False).tobytes())
            remaining -= n
    return rows, dim


def write_first_column_ids(tsv_path: Path, dst: Path, limit: int) -> dict[int, int]:
    """Write first-column IDs and return original-id -> row-offset for emitted rows.

    Compass evaluates TripClick through pandas.read_csv(..., sep="\t").  The
    docs TSV has a few physical-line irregularities, so raw line iteration drifts
    from the embedding row order.  Use the same parser here to keep qrels in the
    same offset space as Compass and the vector files.
    """
    try:
        import pandas as pd
    except ImportError as exc:
        raise RuntimeError("TripClick docs.tsv parsing requires pandas to match Compass row offsets") from exc

    id_to_offset: dict[int, int] = {}
    dst.parent.mkdir(parents=True, exist_ok=True)
    with dst.open("w", encoding="utf-8") as fout:
        offset = 0
        chunks = pd.read_csv(
            tsv_path,
            sep="\t",
            header=None,
            usecols=[0],
            chunksize=100_000,
        )
        for chunk in chunks:
            for item_id in chunk.iloc[:, 0].astype("int64").tolist():
                if offset >= limit:
                    break
                item_id = int(item_id)
                id_to_offset[item_id] = offset
                fout.write(f"{item_id}\n")
                offset += 1
            if offset >= limit:
                break
    if len(id_to_offset) != limit:
        raise ValueError(f"{tsv_path} has {len(id_to_offset)} ids, expected at least {limit}")
    return id_to_offset


def load_query_ids(topics_path: Path, rows: int) -> list[int]:
    qids: list[int] = []
    with topics_path.open("r", encoding="utf-8") as f:
        for line in f:
            if len(qids) >= rows:
                break
            qids.append(int(line.split("\t", 1)[0]))
    if len(qids) != rows:
        raise ValueError(f"{topics_path} has {len(qids)} query ids, expected {rows}")
    return qids


def write_query_ids(qids: list[int], dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    with dst.open("w", encoding="utf-8") as f:
        for qid in qids:
            f.write(f"{qid}\n")


def build_relevance_qrels(
    qrels_tsv: Path,
    qids: list[int],
    pid_to_offset: dict[int, int],
    dst: Path,
) -> tuple[int, int, int, int]:
    qid_to_offset = {qid: offset for offset, qid in enumerate(qids)}
    rels: list[list[int]] = [[] for _ in qids]
    seen: list[set[int]] = [set() for _ in qids]
    kept = 0
    skipped_qid = 0
    skipped_pid = 0

    with qrels_tsv.open("r", encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 4:
                continue
            qid = int(parts[0])
            pid = int(parts[2])
            score = float(parts[3])
            if score <= 0:
                continue
            qoff = qid_to_offset.get(qid)
            if qoff is None:
                skipped_qid += 1
                continue
            poff = pid_to_offset.get(pid)
            if poff is None:
                skipped_pid += 1
                continue
            if poff in seen[qoff]:
                continue
            seen[qoff].add(poff)
            rels[qoff].append(poff)
            kept += 1

    width = max((len(row) for row in rels), default=0)
    dst.parent.mkdir(parents=True, exist_ok=True)
    with dst.open("wb") as f:
        f.write(struct.pack("<II", len(rels), width))
        pad = struct.pack("<i", -1)
        for row in rels:
            for value in row:
                f.write(struct.pack("<i", value))
            for _ in range(width - len(row)):
                f.write(pad)
    return kept, width, skipped_qid, skipped_pid


def sample_norms(fbin_path: Path, sample_rows: int) -> tuple[float, float, float]:
    with fbin_path.open("rb") as f:
        raw = f.read(8)
        rows, dim = struct.unpack("<II", raw)
        n = min(rows, sample_rows)
        row_bytes = dim * F32_SIZE
        norms: list[float] = []
        for _ in range(n):
            data = f.read(row_bytes)
            if len(data) != row_bytes:
                break
            vals = struct.unpack(f"<{dim}f", data)
            norms.append(math.sqrt(sum(v * v for v in vals)))
    if not norms:
        return 0.0, 0.0, 0.0
    return min(norms), sum(norms) / len(norms), max(norms)


def parse_args() -> argparse.Namespace:
    repo = Path(__file__).resolve().parents[1]
    workspace = repo.parent
    compass_trip = workspace / "compass/data/dataset/trip_distilbert"

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compass-trip-dir", type=Path, default=compass_trip)
    parser.add_argument("--out-dir", type=Path, default=repo / "datasets/tripclick")
    parser.add_argument("--docs-tsv", type=Path)
    parser.add_argument("--topics-tsv", type=Path)
    parser.add_argument("--qrels-tsv", type=Path)
    parser.add_argument("--chunk-rows", type=int, default=8192)
    parser.add_argument(
        "--no-normalize",
        action="store_true",
        help="Keep Compass vector magnitudes. Default normalizes for IMPRESS inner-product quantization.",
    )
    parser.add_argument("--skip-vectors", action="store_true")
    parser.add_argument("--skip-qrels", action="store_true")
    parser.add_argument("--norm-sample-rows", type=int, default=1000)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    trip_dir = args.compass_trip_dir.resolve()
    out_dir = args.out_dir.resolve()

    passages = trip_dir / "passages.fvecs"
    queries = trip_dir / "queries.fvecs"
    gt = trip_dir / "gt_10.ivecs"
    docs_tsv = args.docs_tsv or trip_dir / "benchmark_tsv/documents/docs.tsv"
    topics_tsv = args.topics_tsv or trip_dir / "benchmark_tsv/topics/topics.head.val.tsv"
    qrels_tsv = args.qrels_tsv or trip_dir / "benchmark_tsv/qrels/qrels.dctr.head.val.tsv"

    for path in (passages, queries, gt, docs_tsv, topics_tsv, qrels_tsv):
        if not path.exists():
            raise FileNotFoundError(path)

    corpus_rows, corpus_dim = fvecs_shape(passages)
    query_rows, query_dim = fvecs_shape(queries)
    gt_rows, gt_dim = ivecs_shape(gt)
    if query_dim != corpus_dim:
        raise ValueError(f"Dimension mismatch: corpus={corpus_dim} queries={query_dim}")
    if gt_rows != query_rows:
        raise ValueError(f"GT rows {gt_rows} do not match query rows {query_rows}")

    print(f"Compass TripClick corpus:  {corpus_rows} x {corpus_dim}")
    print(f"Compass TripClick queries: {query_rows} x {query_dim}")
    print(f"Compass TripClick GT:      {gt_rows} x {gt_dim}")
    print(f"Output dir:                {out_dir}")

    if not args.skip_vectors:
        normalize = not args.no_normalize
        convert_fvecs_to_fbin(passages, out_dir / "corpus.fbin", args.chunk_rows, normalize)
        convert_fvecs_to_fbin(queries, out_dir / "queries.fbin", args.chunk_rows, normalize)
        convert_ivecs_to_ibin(gt, out_dir / "exact_top10.ibin", args.chunk_rows)

    if not args.skip_qrels:
        pid_to_offset = write_first_column_ids(docs_tsv, out_dir / "corpus_ids.txt", corpus_rows)
        qids = load_query_ids(topics_tsv, query_rows)
        write_query_ids(qids, out_dir / "query_ids.txt")
        kept, width, skipped_qid, skipped_pid = build_relevance_qrels(
            qrels_tsv, qids, pid_to_offset, out_dir / "qrels.ibin"
        )
        print(f"Relevance qrels: kept={kept} width={width} skipped_qid={skipped_qid} skipped_pid={skipped_pid}")

    if args.norm_sample_rows > 0:
        for name in ("corpus.fbin", "queries.fbin"):
            path = out_dir / name
            if path.exists():
                mn, avg, mx = sample_norms(path, args.norm_sample_rows)
                print(f"{name} L2 norm sample: min={mn:.6f} avg={avg:.6f} max={mx:.6f}")

    print("Done.")
    print("Run IMPRESS with:")
    print(f"  --corpus {out_dir / 'corpus.fbin'}")
    print(f"  --queries {out_dir / 'queries.fbin'}")
    print(f"  --qrels {out_dir / 'qrels.ibin'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
