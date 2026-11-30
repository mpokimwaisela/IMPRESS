#!/usr/bin/env python3
"""Figure 11: recall lost to routing, bin placement and quantization."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, NullFormatter, ScalarFormatter

import common
from common import quality_curves

DATASETS = [
    ("deep1b-10M", "DEEP1B-10M", (8, 15, 30, 60)),
    ("ms_marco", "MS MARCO", (30, 60, 100, 200)),
    ("tripclick", "TripClick", (20, 40, 80)),
]


def _line(color, marker, hollow=False, zorder=2):
    return {
        "color": color,
        "linewidth": 0.5,
        "marker": marker,
        "markersize": 1.5,
        "markeredgewidth": 0.3,
        "markeredgecolor": color,
        "markerfacecolor": "white" if hollow else color,
        "zorder": zorder,
    }


ROLE = {
    "ours": _line("#004488", "o", zorder=3),
    "limb": _line("#6699CC", "^"),
    "bound": _line("black", "s"),
    "alt": _line("#888888", "D", hollow=True),
}
ROWS = [
    (
        "Placement",
        [("placed", "CAP", "ours"), ("top-C", "IVF (no bins)", "bound"), ("random", "Random", "alt")],
    ),
    (
        "Routing",
        [
            ("placed", "Sub-centroids", "ours"),
            ("placed centroid", "Centroid only", "alt"),
            ("oracle", "Oracle", "bound"),
        ],
    ),
    (
        "Quantization",
        [
            ("placed", "Unquantized", "bound"),
            ("p=7340033", "Limb (SAR)", "limb"),
            ("p=65537", "Fermat (SAR)", "ours"),
            ("p=65537 nearest", "Fermat (nearest)", "alt"),
        ],
    ),
]
TARGET = 0.9
YLIM = (0.72, 1.0)
PANEL_HEIGHT = 0.687


def main():
    common.apply()
    curves, _ = quality_curves("paper")
    fig, axes = plt.subplots(
        len(ROWS),
        len(DATASETS),
        sharex="col",
        sharey=True,
        figsize=(common.COLUMN, 0.6 + len(ROWS) * (PANEL_HEIGHT + 0.2)),
    )
    for j, (key, name, ticks) in enumerate(DATASETS):
        for i, (row_label, stages) in enumerate(ROWS):
            ax = axes[i, j]
            for stage, _, role in stages:
                kw = ROLE[role]
                pts = curves.get((key, stage))
                if pts:
                    xs = sorted(pts)
                    ax.plot(xs, [pts[x][0] for x in xs], **kw)
            ax.axhline(TARGET, color="#999999", linewidth=0.6, linestyle=(0, (2, 2)), zorder=0)
            ax.set_xscale("log")
            ax.xaxis.set_major_locator(FixedLocator(ticks))
            ax.xaxis.set_major_formatter(ScalarFormatter())
            ax.xaxis.set_minor_formatter(NullFormatter())
            ax.set_ylim(*YLIM)
            ax.set_yticks([0.8, 0.9, 1.0])
            ax.tick_params(axis="both", which="both", pad=1.5)
            if i == 0:
                ax.set_title(name, pad=3)
            if j == 0:
                ax.set_ylabel("Recall@10")
                ax.yaxis.labelpad = 2
            if j == len(DATASETS) - 1:
                ax.text(
                    1.04,
                    0.5,
                    row_label,
                    transform=ax.transAxes,
                    rotation=270,
                    ha="left",
                    va="center",
                    fontsize=7,
                    color=common.MUTED,
                )
    for _ in range(5):
        fig.tight_layout(h_pad=0.4, w_pad=0.35, rect=(0, 0.04, 1, 1))
        w, h = fig.get_size_inches()
        err = PANEL_HEIGHT - axes[0, 0].get_position().height * h
        if abs(err) < 0.002:
            break
        fig.set_size_inches(w, h + len(ROWS) * err)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    to_fig = fig.transFigure.inverted()
    bottom = min(to_fig.transform(ax.get_tightbbox(renderer))[0, 1] for ax in axes[-1])
    centre = (axes[-1, 0].get_position().x0 + axes[-1, -1].get_position().x1) / 2
    fig.text(centre, bottom - 0.005, "Bins $B$", ha="center", va="top")
    for i, (_, stages) in enumerate(ROWS):
        for ax in axes[i, -1:]:
            handles = [Line2D([], [], label=label, **ROLE[role]) for _, label, role in stages]
            ax.legend(
                handles=handles,
                loc="lower right",
                fontsize=5,
                frameon=False,
                handlelength=1.2,
                handletextpad=0.25,
                labelspacing=0.05,
                borderpad=0.1,
                borderaxespad=0.45,
            )
    common.save(fig, "figure11")


if __name__ == "__main__":
    main()
