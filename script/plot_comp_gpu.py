#!/usr/bin/env python3
"""Plot CPU vs PIM vs GPU wall-clock time across document counts.

Grouped bars: one group per #docs, one bar per backend (up to 20M).
"""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_FILE = REPO_ROOT / "benchmarks" / "data" / "comp_gpu.csv"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "benchmarks" / "plots"

# (key, display label, color); order defines bar/legend order.
VARIANTS = [
    ("CPU", "CPU", "#2a9d8f"),
    ("PIM", "PIM", "#d1495b"),
    ("GPU", "GPU", "#264653"),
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
    })


def load_data(csv_path: Path) -> tuple[list[str], dict[str, dict[str, float]]]:
    variant_keys = {key for key, _, _ in VARIANTS}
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

            docs[n_docs] = doc_label
            data.setdefault(doc_label, {})[variant] = float(row["time_ms"])

    doc_labels = [label for _, label in sorted(docs.items())]
    return doc_labels, data


def plot_comp_gpu(ax: plt.Axes, doc_labels: list[str],
                  data: dict[str, dict[str, float]]) -> None:
    n_variants = len(VARIANTS)
    slot_width = 0.25  # center-to-center spacing within a group
    bar_gap = 0.02    # small gap between adjacent bars
    bar_width = slot_width - bar_gap
    group_pitch = n_variants * slot_width + 0.5
    x = np.arange(len(doc_labels), dtype=float) * group_pitch

    y_floor = 5.0  # log-scale baseline; bars start here
    for vi, (key, label, color) in enumerate(VARIANTS):
        heights = [data[doc].get(key, math.nan) for doc in doc_labels]
        offset = (vi - (n_variants - 1) / 2.0) * slot_width
        finite = [h - y_floor if math.isfinite(h) else math.nan for h in heights]
        ax.bar(x + offset, finite, bar_width, bottom=y_floor, color=color,
               edgecolor=BAR_EDGE_COLOR, linewidth=BAR_EDGE_LINEWIDTH, label=label)

    ax.set_xticks(x)
    ax.set_xticklabels(doc_labels)
    ax.set_xlabel("#docs")
    ax.set_ylabel("Time (ms)")
    ax.set_yscale("log")
    ax.set_ylim(bottom=y_floor)

    ax.grid(True, which="major", linestyle="--", alpha=0.5)
    ax.set_axisbelow(True)
    ax.legend(loc="upper left", frameon=False, ncol=n_variants,
              handlelength=1.4, handletextpad=0.5, columnspacing=1.2,
              borderaxespad=0.4)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="CPU/PIM/GPU comparison figure")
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
    plot_comp_gpu(ax, doc_labels, data)

    plt.tight_layout()
    for ext in ("pdf", "png"):
        out_path = args.output_dir / f"comp_gpu.{ext}"
        fig.savefig(out_path, dpi=360, bbox_inches="tight")
        print(f"Saved: {out_path}")
    plt.close(fig)


if __name__ == "__main__":
    main()
