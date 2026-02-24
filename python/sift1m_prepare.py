import argparse
import shutil
import struct
import tarfile
import tempfile
import urllib.request
from pathlib import Path

import numpy as np

SIFT1M_URL = "http://corpus-texmex.irisa.fr/sift.tar.gz"


def read_fvecs(path: Path) -> np.ndarray:
    raw = np.fromfile(path, dtype=np.int32)
    if raw.size == 0:
        raise ValueError(f"Empty fvecs file: {path}")

    dim = int(raw[0])
    if dim <= 0:
        raise ValueError(f"Invalid vector dimension in {path}: {dim}")

    row_width = dim + 1
    if raw.size % row_width != 0:
        raise ValueError(f"Invalid fvecs shape in {path}")

    mat = raw.reshape(-1, row_width)
    if not np.all(mat[:, 0] == dim):
        raise ValueError(f"Inconsistent per-row dimensions in {path}")

    return mat[:, 1:].view(np.float32)


def read_ivecs(path: Path) -> np.ndarray:
    raw = np.fromfile(path, dtype=np.int32)
    if raw.size == 0:
        raise ValueError(f"Empty ivecs file: {path}")

    width = int(raw[0])
    if width <= 0:
        raise ValueError(f"Invalid ground-truth width in {path}: {width}")

    row_width = width + 1
    if raw.size % row_width != 0:
        raise ValueError(f"Invalid ivecs shape in {path}")

    mat = raw.reshape(-1, row_width)
    if not np.all(mat[:, 0] == width):
        raise ValueError(f"Inconsistent per-row widths in {path}")

    return np.asarray(mat[:, 1:], dtype=np.int32)


def write_f32_matrix(path: Path, matrix: np.ndarray) -> None:
    rows, dim = matrix.shape
    matrix = np.ascontiguousarray(matrix, dtype=np.float32)
    with open(path, "wb") as out:
        out.write(struct.pack("<ii", rows, dim))
        out.write(matrix.tobytes())


def write_qrels(path: Path, gt: np.ndarray, topk: int) -> None:
    topk = min(topk, gt.shape[1])
    with open(path, "w", encoding="utf-8") as out:
        for qid in range(gt.shape[0]):
            for rank in range(topk):
                docid = int(gt[qid, rank])
                out.write(f"{qid}\t{docid}\t1\n")


def download_file(url: str, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(url) as resp, open(out_path, "wb") as out:
        shutil.copyfileobj(resp, out)


def find_required_files(root: Path) -> dict[str, Path]:
    required = {
        "base": "sift_base.fvecs",
        "query": "sift_query.fvecs",
        "gt": "sift_groundtruth.ivecs",
    }

    found: dict[str, Path] = {}
    for key, name in required.items():
        matches = list(root.rglob(name))
        if not matches:
            raise FileNotFoundError(f"Missing {name} in extracted archive")
        found[key] = matches[0]
    return found


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download and prepare SIFT1M for vector eval")
    parser.add_argument("--url", default=SIFT1M_URL, help="SIFT1M tarball URL")
    parser.add_argument(
        "--out-dir",
        default="vector/data/sift1m",
        help="Output directory for converted files",
    )
    parser.add_argument(
        "--topk",
        type=int,
        default=100,
        help="How many ground-truth neighbors per query to write into qrels.int.tsv",
    )
    parser.add_argument(
        "--max-base",
        type=int,
        default=None,
        help="Optional cap on corpus vectors for quick experiments",
    )
    parser.add_argument(
        "--max-queries",
        type=int,
        default=None,
        help="Optional cap on query vectors for quick experiments",
    )
    parser.add_argument(
        "--archive-path",
        default=None,
        help="Optional local tar.gz path to reuse instead of downloading",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="sift1m_") as tmp:
        tmp_dir = Path(tmp)
        archive_path = Path(args.archive_path) if args.archive_path else tmp_dir / "sift.tar.gz"

        if args.archive_path is None:
            print(f"Downloading SIFT1M from {args.url}")
            download_file(args.url, archive_path)
        else:
            if not archive_path.exists():
                raise FileNotFoundError(f"archive not found: {archive_path}")
            print(f"Using local archive: {archive_path}")

        print(f"Extracting {archive_path}")
        extract_dir = tmp_dir / "extract"
        extract_dir.mkdir(parents=True, exist_ok=True)
        with tarfile.open(archive_path, "r:gz") as tar:
            tar.extractall(path=extract_dir)

        files = find_required_files(extract_dir)

        print("Reading base vectors")
        base = read_fvecs(files["base"])
        print("Reading query vectors")
        queries = read_fvecs(files["query"])
        print("Reading ground truth")
        gt = read_ivecs(files["gt"])

        if args.max_base is not None:
            base = base[: args.max_base]
            gt = np.clip(gt, 0, max(0, base.shape[0] - 1))
        if args.max_queries is not None:
            queries = queries[: args.max_queries]
            gt = gt[: args.max_queries]

        if queries.shape[0] != gt.shape[0]:
            raise ValueError("Query and ground-truth row counts do not match")

        corpus_out = out_dir / "corpus.f32"
        queries_out = out_dir / "queries.f32"
        qrels_out = out_dir / "qrels.int.tsv"

        print(f"Writing {corpus_out}")
        write_f32_matrix(corpus_out, base)
        print(f"Writing {queries_out}")
        write_f32_matrix(queries_out, queries)
        print(f"Writing {qrels_out}")
        write_qrels(qrels_out, gt, topk=args.topk)

    print("Prepared SIFT1M dataset")
    print(f"Corpus vectors: {base.shape[0]}  dim: {base.shape[1]}")
    print(f"Queries: {queries.shape[0]}  qrels/query: {min(args.topk, gt.shape[1])}")


if __name__ == "__main__":
    main()
