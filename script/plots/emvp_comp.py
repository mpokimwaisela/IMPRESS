#!/usr/bin/env python3
"""Figure: EMVP time per variant across document counts (log scale).

Grouped bars: one group per document count, one bar per variant. A missing
measurement (PIM_RNS at 50M does not fit in MRAM) is marked "n/a".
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
from matplotlib.patches import Patch

import style
from common import PLOTS, OLD_DATA

DEFAULT_DATA_FILE = OLD_DATA / "emvp_comp.csv"
DEFAULT_OUTPUT_DIR = PLOTS

# (csv key, label, colour). The order is part of the colour-blind check:
# every side-by-side pair in this order passes the palette validator.
VARIANTS = [
    ("PIMrns", style.LABEL["PIM_RNS"], style.PIM_RNS),
    ("PIMfermat", style.LABEL["PIM_FERMAT"], style.PIM),
    ("CPUopt", style.LABEL["CPU_OPT"], style.CPU),
    ("CPUfflas", style.LABEL["CPU_FFLAS"], style.CPU_FFLAS),
    ("PIMnaive", style.LABEL["PIM_NAIVE"], style.PIM_NAIVE),
]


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
    slot = 0.16                          # centre-to-centre spacing in a group
    group_pitch = n_variants * slot + 0.35
    x = np.arange(n_groups, dtype=float) * group_pitch
    y_floor = 10.0                       # log-scale baseline

    for vi, (key, _, color) in enumerate(VARIANTS):
        offset = (vi - (n_variants - 1) / 2.0) * slot
        for i, doc in enumerate(doc_labels):
            h = data[doc].get(key, math.nan)
            if math.isfinite(h):
                ax.bar(x[i] + offset, h - y_floor, slot, bottom=y_floor,
                       **style.bar_kwargs(color))
            else:
                ax.text(x[i] + offset, y_floor * 1.08, "n/a", rotation=90,
                        ha="center", va="bottom", fontsize=6.5, color=style.MUTED)

    ax.set_xticks(x)
    ax.set_xticklabels(doc_labels)
    style.categorical_x(ax)
    ax.set_xlabel("Documents")
    ax.set_ylabel("EMVP time (ms)")
    ax.set_yscale("log")
    ax.set_ylim(bottom=y_floor)
    ax.legend(handles=[Patch(facecolor=c, edgecolor="black", linewidth=0.5, label=l) for _, l, c in VARIANTS],
              loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="EMVP variant comparison figure")
    parser.add_argument("--data-file", type=Path, default=DEFAULT_DATA_FILE)
    parser.add_argument("--output-dir", type=Path,
                        default=DEFAULT_OUTPUT_DIR)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    style.apply()
    doc_labels, data = load_data(args.data_file)
    fig, ax = plt.subplots(1, 1, figsize=(style.COLUMN, 2.2))
    plot_emvp_comp(ax, doc_labels, data)
    plt.tight_layout()
    style.save(fig, args.output_dir, "emvp_comp")


if __name__ == "__main__":
    main()
