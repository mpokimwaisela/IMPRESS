import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
BUILD = ROOT / "build"
DATASETS = Path(os.environ.get("IMPRESS_DATASETS", ROOT / "datasets"))
RESULTS = ROOT / "results"
DATA = RESULTS / "data"
PLOTS = RESULTS / "plots"
