"""Repository locations used by every command."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
BUILD = ROOT / "build"
DATASETS = Path(os.environ.get("IMPRESS_DATASETS", ROOT / "datasets"))
BENCHMARKS = ROOT / "benchmarks"
RESULTS = BENCHMARKS / "results"
PLOTS = BENCHMARKS / "plots"
OLD_DATA = RESULTS / "old_data"
