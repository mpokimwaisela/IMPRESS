"""Shared locations for the figure scripts in this folder.

Results live in benchmarks/results/<experiment>/<run>/ (see script/impress.py);
`latest(...)` is the newest successful run of an experiment. Figures are
written under benchmarks/plots/.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "benchmarks" / "results"
PLOTS = ROOT / "benchmarks" / "plots"
OLD_DATA = RESULTS / "old_data"
DIAGNOSTICS = RESULTS / "diagnostics"


def latest(experiment):
    return RESULTS / experiment / "latest"
