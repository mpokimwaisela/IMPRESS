"""Dataset files and per-dataset defaults."""
import struct
from pathlib import Path

from . import paths

# Datasets evaluated when none are given ("test all").
DEFAULT_SEARCH = ["deep1b-1M", "deep1b-5M", "deep1b-10M", "deep1b-20M",
                  "deep1b-50M", "ms_marco", "tripclick"]

# DEEP1B uses the standard 1,000-query subset; text datasets use all queries.
DEEP1B_DEFAULT_QUERIES = 1000

# (dataset, gp index prefix, requested k, max corpus, expected actual shards)
OGP_INDEXES = [
    ("deep1b-1M", "deep", 61, 1000000, 64),
    ("deep1b-5M", "deep", 244, 5000000, 256),
    ("deep1b-10M", "deep", 488, 10000000, 512),
    ("deep1b-20M", "deep", 977, 20000000, 1024),
    ("deep1b-50M", "deep", 1954, 50000000, 2048),
    ("ms_marco", "msmarco", 122, 8841823, 128),
    ("tripclick", "tripclick", 61, 1523871, 64),
]


def is_deep1b(name):
    return name.startswith("deep1b-")


def distance(name):
    """Distance the GP index is built with: L2 for deep1b, MIPS otherwise."""
    return "l2" if is_deep1b(name) else "mips"


def default_query_cap(name):
    return DEEP1B_DEFAULT_QUERIES if is_deep1b(name) else 0


class Dataset:
    def __init__(self, name):
        self.name = name
        self.dir = paths.DATASETS / name
        self.corpus = self.dir / "corpus.fbin"
        self.queries = self.dir / "queries.fbin"
        self.qrels = self.dir / "qrels.ibin"
        self.ogp_dir = self.dir / "gp_index_ogp"

    def require(self, *files):
        for f in files:
            if not Path(f).is_file():
                raise SystemExit(f"Missing file for {self.name}: {f}")

    def clusters_files(self):
        return sorted(self.ogp_dir.glob("*.OGP*.clusters"))

    def single_clusters(self):
        found = self.clusters_files()
        if len(found) != 1:
            listing = "\n  ".join(map(str, found)) or "(none)"
            raise SystemExit(f"Expected exactly one OGP clusters file in {self.ogp_dir}, "
                             f"found:\n  {listing}")
        return found[0]

    @staticmethod
    def state_for(clusters):
        state = Path(str(clusters)[: -len(".clusters")] + ".impress_state.bin")
        return state, Path(str(state) + ".payload.bin")

    @staticmethod
    def clusters_header(clusters):
        """(actual_shards, n_docs) from the first line of a .clusters file."""
        with open(clusters) as f:
            shards, n_docs = f.readline().split()[:2]
        return int(shards), int(n_docs)

    def query_count(self):
        if not self.queries.is_file():
            return None
        with open(self.queries, "rb") as f:
            return struct.unpack("<i", f.read(4))[0]
