"""Shared locations for the paper figure scripts in this folder."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PLOTS = ROOT / "benchmarks" / "plots"
OLD_DATA = ROOT / "benchmarks" / "results" / "old_data"


def latest(experiment):
    """Newest successful run of an impress.py experiment."""
    return ROOT / "benchmarks" / "results" / experiment / "latest"
