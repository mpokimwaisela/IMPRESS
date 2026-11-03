#!/usr/bin/env python3
"""Figure: PIM kernel time vs DPU tasklets (a) and vs number of DPUs (b),
from `impress.py run pim-eval` (tasklet.json, scaling.json)."""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter, LogLocator

import style
from common import PLOTS, latest


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
TIME_UNIT_TO_MS = {"ns": 1e-6, "us": 1e-3, "ms": 1.0, "s": 1000.0}

FAMILY_TASKLET_FERMAT = "BM_PimTaskletScaleFermat"
FAMILY_TASKLET_NORMAL = "BM_PimTaskletScaleNormal"
FAMILY_TASKLET_RNS = "BM_PimTaskletScaleRns"

FAMILY_DPU_SCALE = "BM_PimAnswerDpusScale"
FAMILY_DPU_SCALE_NORMAL = "BM_PimAnswerDpusScaleNormal"
FAMILY_DPU_SCALE_RNS = "BM_PimAnswerDpusScaleRns"

# (tasklet family, DPU-scaling family, label, colour, marker) per kernel.
KERNELS = [
    (FAMILY_TASKLET_NORMAL, FAMILY_DPU_SCALE_NORMAL, style.LABEL["PIM_NAIVE"],
     style.PIM_NAIVE, style.MARKER["PIM_NAIVE"]),
    (FAMILY_TASKLET_FERMAT, FAMILY_DPU_SCALE, style.LABEL["PIM_FERMAT"],
     style.PIM, style.MARKER["PIM_FERMAT"]),
    (FAMILY_TASKLET_RNS, FAMILY_DPU_SCALE_RNS, style.LABEL["PIM_RNS"],
     style.PIM_RNS, style.MARKER["PIM_RNS"]),
]


# ---------------------------------------------------------------------------
# Data helpers
# ---------------------------------------------------------------------------
@dataclass
class Record:
    family: str
    time_ms: float
    metrics: dict[str, float] = field(default_factory=dict)

    def m(self, key: str, default: float = math.nan) -> float:
        v = self.metrics.get(key, default)
        try:
            return float(v)
        except (TypeError, ValueError):
            return default


def number(value: Any, default: float = math.nan) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def load_records(path: Path) -> list[Record]:
    data = json.loads(path.read_text())
    rows = data["benchmarks"] if isinstance(data, dict) else data

    # Prefer aggregate means when available
    chosen: dict[str, dict] = {}
    for row in rows:
        name = str(row.get("run_name") or row.get("name") or "")
        if not name:
            continue
        if row.get("aggregate_name") == "mean":
            chosen[name] = row
        elif name not in chosen:
            chosen[name] = row

    records = []
    for row in chosen.values():
        if row.get("error_occurred"):
            continue
        name = str(row.get("run_name") or row.get("name") or "")
        time_ms = number(row.get("time_ms"))
        if not math.isfinite(time_ms):
            real_time = number(row.get("real_time"))
            if math.isfinite(real_time):
                unit = str(row.get("time_unit", "ns")).strip()
                factor = TIME_UNIT_TO_MS.get(unit)
                time_ms = real_time * factor if factor is not None else math.nan
        metrics = {k: v for k, raw in row.items() if math.isfinite(v := number(raw))}
        family = str(row.get("family") or name.split("/")[0])
        records.append(Record(family=family, time_ms=time_ms, metrics=metrics))
    return records


def by_family(records: list[Record]) -> dict[str, list[Record]]:
    fam: dict[str, list[Record]] = {}
    for r in records:
        fam.setdefault(r.family, []).append(r)
    return fam


def indexed(records: list[Record], key: str) -> dict[float, Record]:
    out: dict[float, Record] = {}
    for r in records:
        v = r.m(key)
        if math.isfinite(v):
            out[round(v, 4)] = r
    return out


def load_families(results_dir: Path, names: tuple[str, ...]) -> dict[str, list[Record]]:
    families: dict[str, list[Record]] = {}
    for name in names:
        path = results_dir / name
        if path.exists():
            for fam, recs in by_family(load_records(path)).items():
                families.setdefault(fam, []).extend(recs)
    return families


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------
def plot_scaling(ax: plt.Axes, families: dict[str, list[Record]], family_index: int,
                 key: str, allowed: set[int] | None = None) -> None:
    """Kernel time per kernel against `key` (tasklets or nr_dpus)."""
    xs: set[int] = set()
    for kernel in KERNELS:
        for r in families.get(kernel[family_index], []):
            v = r.m(key)
            if math.isfinite(v) and (allowed is None or int(v) in allowed):
                xs.add(int(v))
    values = sorted(xs)
    if not values:
        ax.text(0.5, 0.5, f"No {key} data", transform=ax.transAxes, ha="center")
        return
    x = np.arange(len(values), dtype=float)
    for kernel in KERNELS:
        family, label, color, marker = kernel[family_index], kernel[2], kernel[3], kernel[4]
        by_x = indexed(families.get(family, []), key)
        kernel_ms = [by_x[float(v)].m("kernel_ms") if float(v) in by_x else math.nan
                     for v in values]
        if any(math.isfinite(v) for v in kernel_ms):
            ax.plot(x, kernel_ms, label=label, **style.line_kwargs(color, marker))
    ax.set_xticks(x)
    ax.set_xticklabels([str(v) for v in values])
    ax.set_yscale("log", base=2)
    ax.yaxis.set_major_locator(LogLocator(base=2, numticks=12))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.margins(x=0.06)
    style.categorical_x(ax)


def save_figure(fig: plt.Figure, output_dir: Path, stem: str) -> None:
    style.save(fig, output_dir, stem)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    repo_root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description="PIM evaluation figures")
    parser.add_argument("--results-dir", type=Path,
                        default=latest("pim-eval"))
    parser.add_argument("--output-dir", type=Path,
                        default=PLOTS)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    style.apply()
    families = load_families(args.results_dir, ("tasklet.json", "scaling.json"))
    if not families:
        raise SystemExit(f"No benchmark data found in {args.results_dir}")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(style.DOUBLE, 2.3), sharey=True)
    plot_scaling(ax1, families, 0, "tasklets", allowed={1, 2, 4, 8, 16})
    ax1.set_xlabel("Tasklets per DPU")
    ax1.set_ylabel("Kernel time (ms)")
    ax1.set_title("(a) Tasklet scaling")
    plot_scaling(ax2, families, 1, "nr_dpus")
    ax2.set_xlabel("DPUs")
    ax2.set_title("(b) DPU scaling")
    ax2.tick_params(axis="y", labelleft=True)

    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.88),
               ncol=len(labels), handlelength=2.0)
    plt.tight_layout(rect=[0, 0, 1, 0.89])
    fig.subplots_adjust(wspace=0.18)
    save_figure(fig, args.output_dir, "pim_evaluation")


if __name__ == "__main__":
    main()
