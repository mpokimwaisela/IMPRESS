#!/usr/bin/env python3
"""Plot EMVP wall-clock time across document counts for several variants.

Grouped bars: one group per #docs, one bar per variant. Missing measurements
(e.g. PIMrns @ 50M) are drawn as a small "x" marker on the baseline.
"""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_FILE = REPO_ROOT / "benchmarks" / "data" / "emvp_comp.csv"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "benchmarks" / "plots"

# Shared kernel colors — sequential blue/purple ramp.
COLOR_FERMAT = "#045a8d"    # also used by CPU_OPT (solid)
COLOR_RNS = "#74a9cf"
COLOR_NAIVE = "#bdc9e1"
COLOR_CPU_FFLAS = "#f1eef6"

# (key, display label, color, hatch); order defines bar order within each group.
# CPU_OPT shares the FERMAT color but is drawn solid; PIM_FERMAT is hatched.
VARIANTS = [
    ("PIMrns",     r"PIM$_{\mathrm{RNS}}$",    COLOR_RNS,       None),
    ("PIMfermat",  r"PIM$_{\mathrm{FERMAT}}$", COLOR_FERMAT,    "////"),
    ("CPUopt",     r"CPU$_{\mathrm{OPT}}$",    COLOR_FERMAT,    None),
    ("PIMnaive",   r"PIM$_{\mathrm{NAIVE}}$",  COLOR_NAIVE,     None),
    ("CPUfflas",   r"CPU$_{\mathrm{FFLAS}}$",  COLOR_CPU_FFLAS, None),
]

BAR_EDGE_LINEWIDTH = 1
BAR_EDGE_COLOR = "black"


def configure_matplotlib() -> None:
    plt.rcParams["font.family"] = "serif"
    plt.rcParams["font.serif"] = ["Liberation Serif", "EB Garamond", "DejaVu Serif"]
    plt.rcParams["mathtext.fontset"] = "cm"
    plt.rcParams.update({
        "font.size":         12,
        "axes.titlesize":    12,
        "axes.titleweight":  "bold",
        "axes.labelsize":    12,
        "xtick.labelsize":   11,
        "ytick.labelsize":   11,
        "legend.fontsize":   9,
        "axes.linewidth":    1.5,
        "xtick.major.size":  6,
        "xtick.minor.size":  0,
        "ytick.major.size":  6,
        "ytick.minor.size":  0,
        "xtick.major.width": 2.0,
        "ytick.major.width": 2.0,
        "xtick.direction":   "in",
        "ytick.direction":   "in",
        "xtick.top":         False,
        "ytick.right":       False,
        "pdf.fonttype":      42,
        "ps.fonttype":       42,
        "hatch.color":       "white",
        "hatch.linewidth":   1.0,
    })


def load_data(csv_path: Path) -> tuple[list[str], dict[str, dict[str, float]]]:
    variant_keys = {key for key, _, _, _ in VARIANTS}
    docs: dict[int, str] = {}
    data: dict[str, dict[str, float]] = {}

    with csv_path.open(newline="") as data_file:
        reader = csv.DictReader(data_file)
        for row in reader:
            doc_label = row["doc_label"]
            n_docs = int(row["n_docs"])
            variant = row["variant"]
            if variant not in variant_keys:
                raise ValueError(f"Unknown variant {variant!r} in {csv_path}")

            time_text = row["time_ms"].strip()
            time_ms = float(time_text) if time_text else math.nan

            docs[n_docs] = doc_label
            data.setdefault(doc_label, {})[variant] = time_ms

    doc_labels = [label for _, label in sorted(docs.items())]
    return doc_labels, data


def plot_emvp_comp(ax: plt.Axes, doc_labels: list[str],
                   data: dict[str, dict[str, float]]) -> None:
    n_groups = len(doc_labels)
    n_variants = len(VARIANTS)
    slot_width = 0.27  # center-to-center spacing within a group
    bar_gap = 0.03     # gap between adjacent bars
    bar_width = slot_width - bar_gap
    group_pitch = n_variants * slot_width + 0.5  # spacing so groups don't overlap
    x = np.arange(n_groups, dtype=float) * group_pitch

    y_floor = 10.0  # log-scale baseline; bars/labels start here
    missing: list[tuple[float, str]] = []
    for vi, (key, label, color, hatch) in enumerate(VARIANTS):
        heights = [data[doc].get(key, math.nan) for doc in doc_labels]
        offset = (vi - (n_variants - 1) / 2.0) * slot_width
        finite = [h - y_floor if math.isfinite(h) else math.nan for h in heights]
        if hatch is not None:
            # Two-layer technique (see plot_latency_vs_docs.py): fill + white
            # hatch with no outline, then a transparent layer with black edge.
            ax.bar(x + offset, finite, bar_width, bottom=y_floor, color=color,
                   hatch=hatch, edgecolor="white", linewidth=0)
            ax.bar(x + offset, finite, bar_width, bottom=y_floor, color="none",
                   edgecolor=BAR_EDGE_COLOR, linewidth=BAR_EDGE_LINEWIDTH)
        else:
            ax.bar(x + offset, finite, bar_width, bottom=y_floor, color=color,
                   edgecolor=BAR_EDGE_COLOR, linewidth=BAR_EDGE_LINEWIDTH)
        for i, h in enumerate(heights):
            if not math.isfinite(h):
                missing.append((x[i] + offset, color))

    ax.set_xticks(x)
    ax.set_xticklabels(doc_labels)
    ax.set_xlabel("#docs")
    ax.set_ylabel("Time (ms)")
    ax.set_yscale("log")
    ax.set_ylim(bottom=y_floor)
    # Mark missing data with an "x" just above the baseline.
    for xpos, color in missing:
        ax.text(xpos, y_floor * 1.25, "x", ha="center", va="bottom",
                fontsize=10, fontweight="bold", color=color)
    ax.grid(True, which="major", linestyle="--", alpha=0.5)
    ax.set_axisbelow(True)

    legend_handles = []
    for _, label, color, hatch in VARIANTS:
        h = Patch(facecolor=color, edgecolor=BAR_EDGE_COLOR,
                  linewidth=BAR_EDGE_LINEWIDTH,
                  hatch=hatch if hatch else None, label=label)
        if hatch:
            # matplotlib ties the hatch color to edgecolor by default; override
            # so the swatch shows white hatches matching the bars.
            h._hatch_color = mcolors.to_rgba("white")
        legend_handles.append(h)
    ax.legend(handles=legend_handles,
              loc="lower center", bbox_to_anchor=(0.5, 1.02),
              frameon=False, ncol=n_variants,
              handlelength=1.4, handletextpad=0.5, columnspacing=1.0,
              borderaxespad=0.0)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="EMVP variant comparison figure")
    parser.add_argument("--data-file", type=Path, default=DEFAULT_DATA_FILE)
    parser.add_argument("--output-dir", type=Path,
                        default=DEFAULT_OUTPUT_DIR)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    configure_matplotlib()
    doc_labels, data = load_data(args.data_file)

    args.output_dir.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(1, 1, figsize=(6, 2.5))
    plot_emvp_comp(ax, doc_labels, data)

    plt.tight_layout()
    for ext in ("pdf", "png"):
        out_path = args.output_dir / f"emvp_comp.{ext}"
        fig.savefig(out_path, dpi=360, bbox_inches="tight")
        print(f"Saved: {out_path}")
    plt.close(fig)


if __name__ == "__main__":
    main()
