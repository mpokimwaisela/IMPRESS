#!/usr/bin/env python3
"""Figure: bins needed for 0.9 Recall@10 versus DEEP1B size (1M-100M), per
quantization (newest `impress.py run quality --label paper`, all evaluation
queries). The bin count reaching the target is interpolated in log B between
the measured counts. Unquantized binning is the floor that quantization adds
to; anisotropic rounding closes most of the gap at p = 65537. One column,
axes as tall as the other section 7 panels. Writes bins_vs_size.{pdf,png}.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, NullFormatter

import style
from common import bins_for, quality_curves

SIZES = [("deep1b-1M", 1), ("deep1b-10M", 10), ("deep1b-20M", 20), ("deep1b-50M", 50),
         ("deep1b-100M", 100)]
NEAREST = "#CC6677"   # as recall_breakdown.py
STAGES = [  # (stage in quality.csv, label, line kwargs)
    ("placed", "Unquantized",
     {"color": style.MUTED, "linestyle": (0, (4, 1.5)), "linewidth": 1.0, "marker": "o",
      "markersize": 3.5, "markerfacecolor": "white",
      "markeredgecolor": style.MUTED, "markeredgewidth": 0.6}),
    ("p=7340033", r"$p = 7340033$, anisotropic", {**style.kernel_line("limb"), "markersize": 3.5}),
    ("p=65537", r"$p = 65537$, anisotropic", {**style.kernel_line("fermat"), "markersize": 3.5}),
    ("p=65537 nearest", r"$p = 65537$, nearest",
     {**style.line_kwargs(NEAREST, "v"), "linestyle": (0, (1.5, 1)), "markersize": 3.5}),
]
TARGET = 0.9
FIG_HEIGHT = 1.169  # inches; gives the 0.687 in axes of the other section 7 panels


def main():
    style.apply()
    curves, _ = quality_curves()
    fig, ax = plt.subplots(figsize=(style.COLUMN, FIG_HEIGHT))
    handles = []
    for stage, label, kw in STAGES:
        xs, ys = [], []
        for key, n in SIZES:
            pts = curves.get((key, stage))
            b = bins_for(pts, TARGET) if pts else None
            if b is not None:
                xs.append(n)
                ys.append(b)
        handles += ax.plot(xs, ys, label=label, **kw)
    ax.set_xscale("log")
    ax.xaxis.set_major_locator(FixedLocator([n for _, n in SIZES]))
    ax.xaxis.set_major_formatter(lambda x, _: f"{x:g}M")
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.tick_params(axis="x", which="minor", bottom=False, top=False)
    ax.set_xlabel("DEEP1B size (vectors)")
    ax.set_ylabel("Bins for\n0.9 Recall@10", linespacing=1.2)
    ax.set_ylim(0, 110)
    ax.set_yticks([0, 50, 100])
    style.y_grid(ax)
    ax.tick_params(axis="both", which="both", pad=1.5)   # labels close to the axes
    ax.xaxis.labelpad = 1.5
    ax.yaxis.labelpad = 2
    fig.tight_layout()
    top = ax.get_position().y1                          # legend just above the plot
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, top + 0.01), ncol=2,
               frameon=False, fontsize=6.5, handlelength=2.2, columnspacing=1.0,
               borderaxespad=0.1)
    style.save(fig, "bins_vs_size")


if __name__ == "__main__":
    main()
