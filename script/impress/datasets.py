"""Dataset files and per-dataset defaults."""
import struct
from pathlib import Path

from . import paths

# Datasets evaluated when none are given ("test all").
DEFAULT_SEARCH = ["deep1b-1M", "deep1b-5M", "deep1b-10M", "deep1b-20M",
                  "deep1b-50M", "ms_marco", "tripclick"]

# DEEP1B uses the standard 1,000-query subset; text datasets use all queries.
DEEP1B_DEFAULT_QUERIES = 1000

def is_deep1b(name):
    return name.startswith("deep1b-")


def distance(name):
    """Similarity of a dataset: L2 for deep1b, inner product (MIPS) otherwise."""
    return "l2" if is_deep1b(name) else "mips"


def default_k_factor(name):
    """K ~ factor x sqrt(N); sqrt(N) for every dataset (2026-11-12). The traffic
    model favours about 2 sqrt(N) for DEEP1B (D = 96), but a wider matrix gives
    each DPU fewer rows and a larger 32-bit query copy: DPU scaling and RNS row
    padding suffer, and at 100M the per-DPU data exceeds the 62 MiB limit."""
    return 1.0


def default_query_cap(name):
    return DEEP1B_DEFAULT_QUERIES if is_deep1b(name) else 0


def ivf_meta(folder):
    import json

    meta = Path(folder) / "meta.json"
    return json.loads(meta.read_text()) if meta.is_file() else {}


def ivf_prime(folder):
    """Field prime an IVF index was tuned for (65537 for older indexes)."""
    return int(ivf_meta(folder).get("prime", 65537))


class Dataset:
    def __init__(self, name):
        self.name = name
        self.dir = paths.DATASETS / name
        self.corpus = self.dir / "corpus.fbin"
        self.queries = self.dir / "queries.fbin"
        self.qrels = self.dir / "qrels.ibin"
        self.ivf_dir = self.dir / "ivf"
        # Exhaustive top-10 of the evaluation queries (written by `prepare ivf`).
        self.truth = self.dir / "truth_top10.ibin"
        # Optional tuning queries (not evaluated) that choose the IVF chunk count.
        self.tune_queries = self.dir / "tune_queries.fbin"
        self.tune_truth = self.dir / "tune_truth_top10.ibin"

    def require(self, *files):
        for f in files:
            if not Path(f).is_file():
                raise SystemExit(f"Missing file for {self.name}: {f}")

    def ivf_indexes(self, prime=None, chunks=None):
        """IVF index folders written by `prepare ivf`, optionally only those for
        `prime` and with `chunks` chunks (both recorded in meta.json)."""
        found = sorted(p.parent for p in self.ivf_dir.glob("*/index.txt"))
        if prime is not None:
            found = [f for f in found if ivf_prime(f) == prime]
        if chunks is not None:
            found = [f for f in found if ivf_meta(f).get("chunks") == chunks]
        return found

    def single_ivf(self, prime=65537, chunks=None):
        """The index for `prime`: with `chunks`, the one with that chunk count;
        otherwise the one whose chunk count was chosen for the target recall
        (not a `prepare ivf --chunks` sweep point)."""
        found = self.ivf_indexes(prime, chunks)
        if chunks is None:
            found = [f for f in found if not ivf_meta(f).get("chunks_fixed")]
        if len(found) != 1:
            listing = "\n  ".join(map(str, found)) or "(none)"
            raise SystemExit(f"Expected exactly one IVF index for p={prime}"
                             f"{f', C={chunks}' if chunks else ''} in {self.ivf_dir}, "
                             f"found:\n  {listing}")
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
