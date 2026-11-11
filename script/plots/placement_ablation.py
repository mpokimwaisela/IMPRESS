#!/usr/bin/env python3
"""Figure: placement ablation. Recall@10 (against the exhaustive top-10) versus
the number of bins B on DEEP1B-10M, MS MARCO and TripClick, unquantized, for
  top-B          the B nearest clusters with no bin constraint (upper bound)
  co-occurrence  IMPRESS's placement (capacitated colouring of the cluster
                 co-occurrence graph), one cluster per bin
  random         the same bins filled with a random permutation of the clusters
from the newest `impress.py run quality --label placement` (all evaluation
queries). The arrow in each panel starts at IMPRESS's chosen bin count (fewest
bins for 0.9 recall at p = 65537) and ends where random placement reaches the
same recall (log-interpolated): the extra bins, i.e. download, random placement
costs. Writes placement_ablation.{pdf,png}.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, NullFormatter, ScalarFormatter

import style
from common import bins_for, interp_log, quality_curves
from summary_table import chosen_bins

DATASETS = [("deep1b-10M", "DEEP1B-10M"), ("ms_marco", "MS MARCO"), ("tripclick", "TripClick")]
RANDOM = "#CC6677"   # Tol rose
STAGES = [  # (stage in quality.csv, label, line kwargs)
    ("top-C", "Top-$B$ clusters, no bins (upper bound)",
     {"color": "black", "linestyle": (0, (1, 1)), "linewidth": 1.0}),
    ("placed", "Co-occurrence placement (IMPRESS)", style.line_kwargs(style.PIM, "o")),
    ("random", "Random placement",
     {**style.line_kwargs(RANDOM, "v"), "linestyle": (0, (3, 1.5))}),
]
TARGET = 0.9   # reference line


def main():
    style.apply()
    curves, _ = quality_curves(label="placement")
    chosen = chosen_bins()
    fig, axes = plt.subplots(1, 3, figsize=(style.DOUBLE, 1.95))
    for ax, (key, title) in zip(axes, DATASETS):
        ax.set_title(title)
        if (key, "random") not in curves:
            continue
        for stage, _, kw in STAGES:
            pts = curves[(key, stage)]
            xs = sorted(pts)
            ax.plot(xs, [pts[x][0] for x in xs], **kw)
        ax.axhline(TARGET, color="#999999", linewidth=0.6, linestyle=(0, (2, 2)), zorder=0)
        b0 = chosen[key]
        level = interp_log(curves[(key, "placed")], b0)[0]
        b1 = bins_for(curves[(key, "random")], level)
        if b1:
            ax.annotate("", xy=(b1, level), xytext=(b0, level), zorder=1,
                        arrowprops={"arrowstyle": "-|>", "color": style.MUTED,
                                    "linewidth": 0.8, "shrinkA": 3, "shrinkB": 3})
            ax.text(0.97, 0.05, f"Recall of $B$ = {b0}: random\nneeds $B$ = {b1:.0f} "
                    f"({b1 / b0:.1f}$\\times$ bins)", transform=ax.transAxes, ha="right",
                    va="bottom", fontsize=7, color=style.MUTED, linespacing=1.3)
        xs = sorted(curves[(key, "placed")])
        ticks = [t for t in (8, 10, 15, 20, 30, 40, 60, 80, 100, 150) if xs[0] <= t <= xs[-1]]
        ax.set_xscale("log")
        ax.xaxis.set_major_locator(FixedLocator(ticks))
        ax.xaxis.set_major_formatter(ScalarFormatter())
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.set_xlabel("Bins $B$")
        ax.set_ylim(0.75, 1.0)
    axes[0].set_ylabel("Recall@10")
    handles = [Line2D([], [], label=label, **kw) for _, label, kw in STAGES]
    style.top_legend(fig, handles, ncol=3)
    fig.tight_layout(w_pad=1.0)
    style.save(fig, "placement_ablation")


if __name__ == "__main__":
    main()
