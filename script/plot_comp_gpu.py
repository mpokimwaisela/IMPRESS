#!/usr/bin/env python3
"""Plot CPU vs PIM vs GPU wall-clock time across document counts.

Grouped bars: one group per #docs, one bar per backend (up to 20M).
Output: comp_gpu.pdf / .png.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


# (key, display label, color); order defines bar/legend order.
VARIANTS = [
    ("CPU", "CPU", "#2a9d8f"),
    ("PIM", "PIM", "#d1495b"),
    ("GPU", "GPU", "#264653"),
]

# #docs label -> {backend: time_ms}.
DOC_LABELS = ["1M", "10M", "20M"]
DATA: dict[str, dict[str, float]] = {
    "1M":  {"CPU": 20.5569,  "PIM": 20.44377, "GPU": 7.735},
    "10M": {"CPU": 170.0238, "PIM": 113.5368, "GPU": 15.976},
    "20M": {"CPU": 342.0659, "PIM": 210.3808, "GPU": 32.178},
}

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


def plot_comp_gpu(ax: plt.Axes) -> None:
    n_variants = len(VARIANTS)
    slot_width = 0.25  # center-to-center spacing within a group
    bar_gap = 0.02    # small gap between adjacent bars
    bar_width = slot_width - bar_gap
    group_pitch = n_variants * slot_width + 0.5
    x = np.arange(len(DOC_LABELS), dtype=float) * group_pitch

    y_floor = 5.0  # log-scale baseline; bars start here
    for vi, (key, label, color) in enumerate(VARIANTS):
        heights = [DATA[doc].get(key, math.nan) for doc in DOC_LABELS]
        offset = (vi - (n_variants - 1) / 2.0) * slot_width
        finite = [h - y_floor if math.isfinite(h) else math.nan for h in heights]
        ax.bar(x + offset, finite, bar_width, bottom=y_floor, color=color,
               edgecolor=BAR_EDGE_COLOR, linewidth=BAR_EDGE_LINEWIDTH, label=label)

    ax.set_xticks(x)
    ax.set_xticklabels(DOC_LABELS)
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
    repo_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description="CPU/PIM/GPU comparison figure")
    parser.add_argument("--output-dir", type=Path,
                        default=repo_root / "benchmarks" / "pim" / "plots")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    configure_matplotlib()

    args.output_dir.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(1, 1, figsize=(6, 2.5))
    plot_comp_gpu(ax)

    plt.tight_layout()
    for ext in ("pdf", "png"):
        out_path = args.output_dir / f"comp_gpu.{ext}"
        fig.savefig(out_path, dpi=360, bbox_inches="tight")
        print(f"Saved: {out_path}")
    plt.close(fig)


if __name__ == "__main__":
    main()
