#!/usr/bin/env python3
"""Figure: where recall goes, on DEEP1B-10M (top row) and MS MARCO (bottom row).
Recall@10 against the exhaustive top-10 versus the number of bins B, on all
evaluation queries, from the newest `impress.py run quality --label paper`:

  (a) routing and placement, unquantized
    oracle            each bin's cluster chosen from the exhaustive top-10: the
                      ceiling of any router on IMPRESS's placement
    standard IVF      the router's top-B clusters, no bins (what one cluster
                      per bin costs at the same number of fetched clusters)
    sub-centroid      IMPRESS's router (16 int8 sub-centroids per cluster)
    centroid          the same bins routed by the centroids alone
    random placement  IMPRESS's router on bins filled at random
  (b) quantization, IMPRESS's placement and router
    float             as in (a)
    p = 7340033       score-aware ("anisotropic") rounding
    p = 65537         score-aware rounding (the encrypted search returns this)
    p = 65537 nearest round-to-nearest at one scale

One column, panels of equal height, one legend on top (left legend column for
(a), right for (b), the shared router line heading the right); the dashed line marks the 0.9 recall target. Writes
recall_breakdown.{pdf,png}.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, NullFormatter, ScalarFormatter

import style
from common import quality_curves

DATASETS = [("deep1b-10M", "DEEP1B-10M"), ("ms_marco", "MS MARCO")]
NEAREST = "#CC6677"    # Tol rose: plain rounding
RANDOM = "#AA3377"     # Tol purple: random placement
CENTROID = "#44AA99"   # Tol teal: routing by the centroids alone
SMALL = {"markersize": 2.5, "markeredgewidth": 0.4, "linewidth": 0.8}   # thin lines
FLOAT = ("placed", "Sub-centroid router",
         {"color": style.MUTED, "linestyle": (0, (4, 1.5)), "linewidth": 0.8,
          "zorder": 3})   # on top: on DEEP1B it coincides with the centroid router
COLUMNS = [  # (title, [(stage in quality.csv, legend label, line kwargs)])
    ("(a) Routing and placement", [
        ("oracle", "Oracle (one cluster per bin)",
         {"color": "black", "linestyle": (0, (1, 1)), "linewidth": 0.8}),
        ("top-C", "Standard IVF (no bins)", {"color": "black", "linewidth": 0.6}),
        FLOAT,
        ("placed centroid", "Centroid router",
         {**style.line_kwargs(CENTROID, "^"), "linestyle": (0, (3, 1, 1, 1)), **SMALL}),
        ("random", "Random placement",
         {"color": RANDOM, "linestyle": (0, (1.5, 1)), "linewidth": 0.8}),
    ]),
    ("(b) Quantization", [
        FLOAT,
        ("p=7340033", r"$p = 7340033$", {**style.kernel_line("limb"), **SMALL}),
        ("p=65537", r"$p = 65537$", {**style.kernel_line("fermat"), **SMALL}),
        ("p=65537 nearest", r"$p = 65537$, nearest rounding",
         {**style.line_kwargs(NEAREST, "v"), "linestyle": (0, (1.5, 1)), **SMALL}),
    ]),
]
TARGET = 0.9
YLIM = (0.75, 1.0)
PANEL_HEIGHT = 0.687   # inches: the axes height of the other section 7 panels
TICKS = (8, 10, 15, 20, 30, 40, 60, 80, 100, 150, 200)


def main():
    style.apply()
    curves, _ = quality_curves("paper")
    fig, axes = plt.subplots(len(DATASETS), len(COLUMNS), sharex="row", sharey=True,
                             figsize=(style.COLUMN, 0.6 + len(DATASETS) * (PANEL_HEIGHT + 0.35)))
    for i, (key, name) in enumerate(DATASETS):
        for j, (title, stages) in enumerate(COLUMNS):
            ax = axes[i, j]
            for stage, _, kw in stages:
                pts = curves.get((key, stage))
                if pts:
                    xs = sorted(pts)
                    ax.plot(xs, [pts[x][0] for x in xs], **kw)
            ax.axhline(TARGET, color="#999999", linewidth=0.6, linestyle=(0, (2, 2)), zorder=0)
            ax.set_xscale("log")
            xs = sorted(curves.get((key, "placed"), TICKS))   # TICKS: no data yet
            ticks = [t for t in TICKS if xs[0] <= t <= xs[-1]]
            ax.xaxis.set_major_locator(FixedLocator(ticks[::2] if len(ticks) > 5 else ticks))
            ax.xaxis.set_major_formatter(ScalarFormatter())
            ax.xaxis.set_minor_formatter(NullFormatter())
            ax.set_ylim(*YLIM)
            ax.set_yticks([0.8, 0.9, 1.0])
            ax.tick_params(axis="both", which="both", pad=1.5)   # labels close to the axes
            ax.xaxis.labelpad = 1.5
            if i == 0:
                ax.set_title(title, pad=3)
            if i == len(DATASETS) - 1:
                ax.set_xlabel("Bins $B$")
            if j == 0:
                ax.set_ylabel("Recall@10")
                ax.yaxis.labelpad = 2
            if j == len(COLUMNS) - 1:   # row label: the dataset
                ax.text(1.04, 0.5, name, transform=ax.transAxes, rotation=270,
                        ha="left", va="center", fontsize=7, color=style.MUTED)
    # Resize until every panel is PANEL_HEIGHT tall after tight_layout (as the
    # other section 7 panels).
    for _ in range(4):
        fig.tight_layout(h_pad=0.5, w_pad=0.6)
        w, h = fig.get_size_inches()
        err = PANEL_HEIGHT - axes[0, 0].get_position().height * h
        if abs(err) < 0.002:
            break
        fig.set_size_inches(w, h + len(DATASETS) * err)
    fig.canvas.draw()   # final title positions
    renderer = fig.canvas.get_renderer()
    to_fig = fig.transFigure.inverted()
    top = max(to_fig.transform(ax.title.get_window_extent(renderer))[1, 1] for ax in axes[0])
    # Legend columns follow the panel columns: (a) on the left, (b) on the right;
    # the shared float line (in both panels) heads the right column, 4 + 4.
    left = [(label, kw) for stage, label, kw in COLUMNS[0][1] if stage != FLOAT[0]]
    right = [(label, kw) for _, label, kw in COLUMNS[1][1]]
    n = max(len(left), len(right))
    left += [(None, None)] * (n - len(left))
    right += [(None, None)] * (n - len(right))
    handles = [Line2D([], [], label=label, **kw) if label else
               Line2D([], [], linestyle="none", label=" ") for label, kw in left + right]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, top + 0.005), ncol=2,
               frameon=False, fontsize=6.5, handlelength=2.2, columnspacing=1.0,
               borderaxespad=0.1)
    style.save(fig, "recall_breakdown")


if __name__ == "__main__":
    main()
