import struct
from pathlib import Path

from . import paths

DEFAULT_SEARCH = [
    "deep1b-1M",
    "deep1b-5M",
    "deep1b-10M",
    "deep1b-20M",
    "deep1b-50M",
    "ms_marco",
    "tripclick",
]

DEEP1B_DEFAULT_QUERIES = 1000


def is_deep1b(name):
    return name.startswith("deep1b-")


def distance(name):
    return "l2" if is_deep1b(name) else "mips"


def default_k_factor(name):
    return 1.0


def default_query_cap(name):
    return DEEP1B_DEFAULT_QUERIES if is_deep1b(name) else 0


def ivf_meta(folder):
    import json

    meta = Path(folder) / "meta.json"
    return json.loads(meta.read_text()) if meta.is_file() else {}


def ivf_prime(folder):
    return int(ivf_meta(folder).get("prime", 65537))


class Dataset:
    def __init__(self, name):
        self.name = name
        self.dir = paths.DATASETS / name
        self.corpus = self.dir / "corpus.fbin"
        self.queries = self.dir / "queries.fbin"
        self.qrels = self.dir / "qrels.ibin"
        self.ivf_dir = self.dir / "ivf"
        self.truth = self.dir / "truth_top10.ibin"
        self.tune_queries = self.dir / "tune_queries.fbin"
        self.tune_truth = self.dir / "tune_truth_top10.ibin"

    def require(self, *files):
        for f in files:
            if not Path(f).is_file():
                raise SystemExit(f"Missing file for {self.name}: {f}")

    def ivf_indexes(self, prime=None, chunks=None):
        found = sorted(p.parent for p in self.ivf_dir.glob("*/index.txt"))
        if prime is not None:
            found = [f for f in found if ivf_prime(f) == prime]
        if chunks is not None:
            found = [f for f in found if ivf_meta(f).get("chunks") == chunks]
        return found

    def single_ivf(self, prime=65537, chunks=None):
        found = self.ivf_indexes(prime, chunks)
        if chunks is None:
            found = [f for f in found if not ivf_meta(f).get("chunks_fixed")]
        if len(found) != 1:
            listing = "\n  ".join(map(str, found)) or "(none)"
            raise SystemExit(
                f"Expected exactly one IVF index for p={prime}"
                f"{f', C={chunks}' if chunks else ''} in {self.ivf_dir}, "
                f"found:\n  {listing}"
            )
        return found[0]

    @staticmethod
    def ivf_state(folder):
        state = Path(folder) / "impress_state.bin"
        return state, Path(str(state) + ".payload.bin")

    def query_count(self):
        if not self.queries.is_file():
            return None
        with open(self.queries, "rb") as f:
            return struct.unpack("<i", f.read(4))[0]
