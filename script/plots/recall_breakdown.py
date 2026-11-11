#!/usr/bin/env python3
"""Figure: where recall goes on DEEP1B-10M and MS MARCO (DATASETS; one panel
each).
Recall@10 against the exhaustive top-10 versus the number of bins B, for each
stage of the IMPRESS pipeline, on all evaluation queries:
  top-B            the B nearest clusters, no bin constraint (routing alone)
  co-occurrence    one cluster per bin after IMPRESS's placement, unquantized
  random           one cluster per bin after random placement, unquantized
                   (the placement ablation)
  p = 7340033      co-occurrence bins, anisotropic rounding at p = 7340033
  p = 65537        co-occurrence bins, anisotropic rounding at p = 65537
  nearest          co-occurrence bins, round-to-nearest at p = 65537
From the newest `impress.py run quality --label paper` (all stages but random)
and `--label placement` (random; its co-occurrence curve is identical). One
column; one panel per dataset sharing the Recall@10 axis, each as tall as the
other section 7 panels. The dotted line marks the 0.9 recall target.
Writes recall_breakdown.{pdf,png}.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, NullFormatter, ScalarFormatter

import style
from common import quality_curves

DATASETS = [("deep1b-10M", "DEEP1B-10M"), ("ms_marco", "MS MARCO")]
NEAREST = "#CC6677"   # Tol rose: plain rounding (not a system colour elsewhere)
RANDOM = "#AA3377"    # Tol purple: random placement
SMALL = {"markersize": 2.5, "markeredgewidth": 0.4, "linewidth": 0.8}   # thin lines
STAGES = [  # (run label, stage in quality.csv, legend label, line kwargs)
    ("paper", "top-C", "Top-$B$ clusters, no bins",
     {"color": "black", "linestyle": (0, (1, 1)), "linewidth": 0.8}),
    ("paper", "placed", "Co-occurrence placement",
     {"color": style.MUTED, "linestyle": (0, (4, 1.5)), "linewidth": 0.8}),
    ("placement", "random", "Random placement",
     {"color": RANDOM, "linestyle": (0, (3, 1, 1, 1)), "linewidth": 0.8}),
    ("paper", "p=7340033", r"$p = 7340033$, anisotropic", {**style.kernel_line("limb"), **SMALL}),
    ("paper", "p=65537", r"$p = 65537$, anisotropic", {**style.kernel_line("fermat"), **SMALL}),
    ("paper", "p=65537 nearest", r"$p = 65537$, nearest",
     {**style.line_kwargs(NEAREST, "v"), "linestyle": (0, (1.5, 1)), **SMALL}),
]
TARGET = 0.9
FIG_HEIGHT = 1.34   # inches; gives the 0.687 in axes of the other section 7 panels
TICKS = (8, 10, 15, 20, 30, 40, 60, 80, 100, 150)


def main():
    style.apply()
    curves = {label: quality_curves(label)[0] for label in {s[0] for s in STAGES}}
    fig, axes = plt.subplots(1, len(DATASETS), figsize=(style.COLUMN, FIG_HEIGHT),
                             sharey=True, squeeze=False)
    axes = axes[0]
    for ax, (key, title), panel in zip(axes, DATASETS, "ab"):
        for label, stage, _, kw in STAGES:
            pts = curves[label].get((key, stage))
            if pts:
                xs = sorted(pts)
                ax.plot(xs, [pts[x][0] for x in xs], **kw)
        ax.axhline(TARGET, color="#999999", linewidth=0.6, linestyle=(0, (2, 2)), zorder=0)
        ax.set_xscale("log")
        xs = sorted(curves["paper"][(key, "p=65537")])
        ticks = [t for t in TICKS if xs[0] <= t <= xs[-1]]
        ticks = ticks[::2] if len(DATASETS) > 1 and len(ticks) > 6 else ticks
        ax.xaxis.set_major_locator(FixedLocator(ticks))
        ax.xaxis.set_major_formatter(ScalarFormatter())
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.set_xlabel(f"Bins $B$ ({title})" if len(DATASETS) == 1
                      else f"Bins $B$\n({panel}) {title}", linespacing=1.35)
        ax.set_ylim(0.75, 1.0)
        ax.set_yticks([0.8, 0.9, 1.0])
        ax.tick_params(axis="both", which="both", pad=1.5)   # labels close to the axes
        ax.xaxis.labelpad = 1.5
    axes[0].set_ylabel("Recall@10")
    axes[0].yaxis.labelpad = 2
    fig.tight_layout(w_pad=0.4)
    top = max(ax.get_position().y1 for ax in fig.axes)   # legend just above the plots
    handles = [Line2D([], [], label=name, **kw) for _, _, name, kw in STAGES]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, top + 0.01), ncol=2,
               frameon=False, fontsize=6.5, handlelength=2.2, columnspacing=1.0,
               borderaxespad=0.1)
    style.save(fig, "recall_breakdown")


if __name__ == "__main__":
    main()
