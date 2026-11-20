#!/usr/bin/env python3
"""Concept figure: the binned database layout (plaintext view; "bins" are the
EMVP chunks of the code). One database matrix whose clusters sit side by side
in B bins of C clusters (paper notation; the constants below use C = bins,
B = clusters per bin); one query with one segment per bin, q at the offset of
the cluster it selects in that bin and zeros elsewhere (drawn above the columns
it multiplies). Each bin returns the m scores of exactly one cluster. Here
C = 2 bins of B = 2 clusters, D = 2, m = 5; each bin has its own colour (light
tint for the bin, stronger tint and frame for its selected cluster, query
values and scores). Writes bin_layout.{pdf,png}.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

import sys  # noqa: E402
from pathlib import Path  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "plots"))  # style.py
import style  # noqa: E402

M, D, B, C = 5, 2, 2, 2
LETTERS = "abcd"
PICK = {0: 0, 1: 1}          # bin -> selected cluster within it (cluster 1, cluster 4)
# bin -> (frame/label colour, selected fill, bin tint): Tol blue and Tol muted rose
BIN_COLOURS = [(style.PIM, "#DDE6F6", "#F5F8FC"), ("#CC6677", "#F6DDE2", "#FCF4F6")]
GRID, INK = "#777777", "#333333"
CELL_FS, LABEL_FS = 11, 10.5
RES_W = 3.6                  # width of a score column


def cell(ax, x, y, text, face, w=1.0, color=INK, **kw):
    ax.add_patch(Rectangle((x, y - 1), w, 1, facecolor=face, edgecolor=GRID, linewidth=0.5))
    ax.text(x + w / 2, y - 0.5, text, ha="center", va="center", fontsize=CELL_FS, color=color,
            **kw)


def outline(ax, x, y, w, h, color, lw=1.4):
    ax.add_patch(Rectangle((x, y - h), w, h, facecolor="none", edgecolor=color,
                           linewidth=lw, zorder=3))


def bracket(ax, x0, x1, y, text, color):
    ax.plot([x0 + 0.05, x0 + 0.05, x1 - 0.05, x1 - 0.05], [y - 0.18, y, y, y - 0.18],
            color=color, linewidth=1.0)
    ax.text((x0 + x1) / 2, y + 0.1, text, ha="center", va="bottom", fontsize=LABEL_FS + 0.5,
            color=color, fontweight="bold")


def main():
    style.apply()
    style.concept_fonts()
    fig, ax = plt.subplots(figsize=(style.DOUBLE, 2.85))
    width = B * D                       # columns per bin
    q_top = 2.1                         # query row: y in [q_top - 1, q_top]

    for k in range(C):
        edge, strong, tint = BIN_COLOURS[k]
        x0 = k * width
        bracket(ax, x0, x0 + width, q_top + 0.45, f"Bin {k + 1}", edge)
        # Query segment k: q under the selected cluster's columns.
        for i in range(width):
            if i // D == PICK[k]:
                cell(ax, x0 + i, q_top, f"$\\mathrm{{q}}_{{{i % D + 1}}}$", strong)
            else:   # lining zero: Garamond's old-style 0 reads as "o"
                cell(ax, x0 + i, q_top, "0", tint, color=style.MUTED,
                     family="Times New Roman")
        outline(ax, x0 + PICK[k] * D, q_top, D, 1, edge)
        # Database columns of bin k.
        for c in range(B):
            cluster = k * B + c
            selected = c == PICK[k]
            for r in range(M):
                for j in range(D):
                    cell(ax, x0 + c * D + j, -r,
                         f"$\\mathrm{{{LETTERS[cluster]}}}_{{{r + 1}{j + 1}}}$",
                         strong if selected else tint)
            ax.text(x0 + c * D + D / 2, 0.12, f"cluster {cluster + 1}", ha="center",
                    va="bottom", fontsize=CELL_FS,
                    color=edge if selected else style.MUTED)
            if selected:
                outline(ax, x0 + c * D, 0, D, M, edge)
    # Bin boundary through the query and the database.
    ax.plot([width, width], [q_top + 0.25, -M - 0.15], color=INK, linewidth=1.6)
    ax.text(-0.25, q_top - 0.5, "Query", ha="right", va="center", fontsize=LABEL_FS,
            color=INK)
    ax.annotate("", xy=(-0.55, -M), xytext=(-0.55, 0),
                arrowprops={"arrowstyle": "<->", "linewidth": 0.8, "color": INK})
    ax.text(-0.8, -M / 2, "$m$", ha="right", va="center", fontsize=13.5, color=INK)
    ax.text(C * width / 2, -M - 0.3,
            f"Database: one matrix, $B$ = {C} bins of $C$ = {B} clusters",
            ha="center", va="top", fontsize=LABEL_FS, color=INK)

    # Per bin: rows of the bin times its query segment = scores of one cluster.
    xr = C * width + 1.9
    ax.annotate("", xy=(xr - 0.25, -M / 2), xytext=(C * width + 0.25, -M / 2),
                arrowprops={"arrowstyle": "-|>", "linewidth": 1.0, "color": INK})
    ax.text(C * width + 0.95, -M / 2 + 0.2, "per bin", ha="center", va="bottom",
            fontsize=LABEL_FS - 1, color=style.MUTED)
    for k in range(C):
        edge, strong, _ = BIN_COLOURS[k]
        x = xr + k * (RES_W + 0.4)
        cluster = k * B + PICK[k]
        letter = LETTERS[cluster]
        for r in range(M):
            cell(ax, x, -r, f"$\\mathrm{{{letter}}}_{{{r + 1}1}}\\,\\mathrm{{q}}_1 + \\mathrm{{{letter}}}_{{{r + 1}2}}\\,\\mathrm{{q}}_2$",
                 strong, w=RES_W)
        outline(ax, x, 0, RES_W, M, edge)
        ax.text(x + RES_W / 2, 0.12, f"bin {k + 1}", ha="center", va="bottom",
                fontsize=LABEL_FS, fontweight="bold", color=edge)
        ax.text(x + RES_W / 2, -M - 0.3, f"Scores of\ncluster {cluster + 1}", ha="center",
                va="top", fontsize=LABEL_FS, color=INK)
    end = xr + C * RES_W + (C - 1) * 0.4

    ax.set_xlim(-1.4, end + 0.1)
    ax.set_ylim(-M - 1.35, q_top + 1.25)
    ax.set_aspect("equal")
    ax.axis("off")
    fig.tight_layout(pad=0.1)
    style.save(fig, "bin_layout", style.FIGURES)


if __name__ == "__main__":
    main()
