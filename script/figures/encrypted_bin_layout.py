#!/usr/bin/env python3
"""Concept figure: the encrypted layout with bins. Each bin's plaintext width
l_bin = C*D (paper notation: B bins of C clusters) is encrypted separately to n_bin = l_bin + k_bin = s_bin * b
columns, so no block of width b crosses a bin. The query is the concatenation
of C independently encrypted segments (fresh randomness per bin; which cluster
a segment selects is hidden). One scan computes every block's partial sums,
an s x m encrypted result with s = B * s_bin; the client decodes each bin's
s_bin block rows with that bin's secrets into the m scores of the cluster it
selected. Here C = 2, b = 2, n_bin = 6 (s_bin = 3), m = 5. Bin colours as
bin_layout.py (Tol blue, Tol muted rose); encrypted cells are grey, hatched in
their bin's colour as in impress_workflow.py (alternate blocks in a lighter
shade). Writes encrypted_bin_layout.{pdf,png}.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import to_rgb
from matplotlib.patches import Rectangle

import sys  # noqa: E402
from pathlib import Path  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "plots"))  # style.py
import style  # noqa: E402

M, C, BW, S_BIN = 5, 2, 2, 3          # rows, bins, block width b, blocks per bin
N_BIN = BW * S_BIN
PICKED = (1, 4)                       # cluster each bin's segment selects
# bin -> (frame/label colour, hatch of even blocks, hatch of odd blocks)
BIN_COLOURS = [(style.PIM, style.PIM, "#88AADD"), ("#CC6677", "#CC6677", "#E0A0AC")]
GRID, INK = "#777777", "#333333"
CELL_FS, LABEL_FS = 11, 10.5


def tint(colour, f):
    return tuple(np.array(to_rgb(colour)) * (1 - f) + f)


def cell(ax, x, y, hatch=None, text="", w=1.0, h=1.0, face=None, color=INK, fs=CELL_FS):
    """Cell; with hatch, an encrypted cell (grey, hatched in that colour)."""
    xy = (x, y - h)
    if hatch is not None:
        ax.add_patch(Rectangle(xy, w, h, facecolor=style.ENC, edgecolor=tint(hatch, 0.2),
                               linewidth=0, hatch=style.ENC_HATCH))
    ax.add_patch(Rectangle(xy, w, h, facecolor=face or "none", edgecolor=GRID,
                           linewidth=0.5))
    if text:
        ax.text(x + w / 2, y - h / 2, text, ha="center", va="center", fontsize=fs, color=color,
                bbox={"boxstyle": "round,pad=0.12", "facecolor": style.ENC,
                      "edgecolor": "none"})


def frame(ax, x, y, w, h, color=INK, lw=1.3):
    ax.add_patch(Rectangle((x, y - h), w, h, facecolor="none", edgecolor=color,
                           linewidth=lw, zorder=3))


def dimension(ax, x0, x1, y, text, va="top"):
    ax.annotate("", xy=(x0, y), xytext=(x1, y),
                arrowprops={"arrowstyle": "<->", "linewidth": 0.7, "color": INK})
    ax.text((x0 + x1) / 2, y - 0.12 if va == "top" else y + 0.12, text, ha="center",
            va=va, fontsize=LABEL_FS, color=INK)


def main():
    style.apply()
    style.concept_fonts()
    fig, ax = plt.subplots(figsize=(style.DOUBLE, 3.3))
    q_top = 1.75
    for c in range(C):
        x0 = c * N_BIN
        # Bin title: which cluster the segment selects is hidden by the encryption.
        edge, hatch_a, hatch_b = BIN_COLOURS[c]
        ax.plot([x0 + 0.05, x0 + 0.05, x0 + N_BIN - 0.05, x0 + N_BIN - 0.05],
                [q_top + 0.27, q_top + 0.45, q_top + 0.45, q_top + 0.27], color=edge,
                linewidth=1.0)
        ax.text(x0 + N_BIN / 2, q_top + 1.05, f"Bin {c + 1}", ha="center", va="bottom",
                fontsize=LABEL_FS + 0.5, fontweight="bold", color=edge)
        ax.text(x0 + N_BIN / 2, q_top + 0.55, f"Enc$_{c + 1}$(q at cluster {PICKED[c]}, hidden)",
                ha="center", va="bottom", fontsize=LABEL_FS - 0.5, color=style.MUTED)
        for j in range(N_BIN):
            hatch = hatch_a if (j // BW) % 2 == 0 else hatch_b
            cell(ax, x0 + j, q_top, hatch, r"$\tilde{\mathrm{q}}$")
            for r in range(M):
                cell(ax, x0 + j, -r, hatch)
        for blk in range(S_BIN):
            xb = x0 + blk * BW
            ax.text(xb + BW / 2, 0.08, f"{c * S_BIN + blk + 1}", ha="center", va="bottom",
                    fontsize=CELL_FS, color=style.MUTED)
        frame(ax, x0, q_top, N_BIN, 1, edge)
        frame(ax, x0, 0, N_BIN, M, edge)
    ax.text(-0.25, q_top - 0.5, "Encrypted\nquery", ha="right", va="center",
            fontsize=LABEL_FS, color=INK, linespacing=0.95)
    ax.text(-0.25, 0.25, "block", ha="right", va="center", fontsize=CELL_FS,
            color=style.MUTED)
    ax.annotate("", xy=(-0.55, -M), xytext=(-0.55, 0),
                arrowprops={"arrowstyle": "<->", "linewidth": 0.8, "color": INK})
    ax.text(-0.8, -M / 2, "$m$", ha="right", va="center", fontsize=13.5, color=INK)
    dimension(ax, 0, BW, -M - 0.25, "$b$")
    dimension(ax, 0, N_BIN, -M - 1.0,
              r"$n_\mathrm{bin} = \ell_\mathrm{bin} + k_\mathrm{bin} = s_\mathrm{bin}\, b$")
    dimension(ax, 0, C * N_BIN, -M - 1.85, r"$n = B \cdot n_\mathrm{bin}$")
    ax.text(C * N_BIN / 2, -M - 2.55, "Encrypted database (one matrix, one scan)",
            ha="center", va="top", fontsize=LABEL_FS, color=INK)

    # One scan: block sums r[blk][i] for every block and row -> s x m.
    x_out = C * N_BIN + 2.0
    ax.annotate("", xy=(x_out - 0.3, -M / 2), xytext=(C * N_BIN + 0.3, -M / 2),
                arrowprops={"arrowstyle": "-|>", "linewidth": 1.0, "color": INK})
    ax.text(C * N_BIN + 0.85, -M / 2 + 0.2, "block\nsums", ha="center", va="bottom",
            fontsize=LABEL_FS - 1, color=style.MUTED, linespacing=0.9)
    h = M / (C * S_BIN)                       # output rows fit the database height
    for c in range(C):
        edge, hatch_a, hatch_b = BIN_COLOURS[c]
        for blk in range(S_BIN):
            y = -(c * S_BIN + blk) * h
            for i in range(M):
                cell(ax, x_out + i, y, hatch_a if blk % 2 == 0 else hatch_b, h=h)
            ax.text(x_out - 0.15, y - h / 2, f"{c * S_BIN + blk + 1}", ha="right",
                    va="center", fontsize=CELL_FS, color=style.MUTED)
        y0 = -c * S_BIN * h
        frame(ax, x_out, y0, M, S_BIN * h, edge)
        # Client decode per bin.
        ax.plot([x_out + M + 0.2, x_out + M + 0.38, x_out + M + 0.38, x_out + M + 0.2],
                [y0 - 0.05, y0 - 0.05, y0 - S_BIN * h + 0.05, y0 - S_BIN * h + 0.05],
                color=edge, linewidth=1.0)
        ax.text(x_out + M + 0.55, y0 - S_BIN * h / 2,
                f"decode\n" + rf"$\to$ cluster {PICKED[c]}",
                ha="left", va="center", fontsize=LABEL_FS - 0.5, color=edge, linespacing=1.1)
    ax.text(x_out + M / 2, 0.08, "$m$", ha="center", va="bottom", fontsize=LABEL_FS + 1,
            color=INK)
    ax.text(x_out + M / 2, -M - 0.3, "Encrypted scores\n"
            r"($s \times m$, $s = B \cdot s_\mathrm{bin}$)", ha="center", va="top",
            fontsize=LABEL_FS, color=INK)
    end = x_out + M + 2.9

    ax.set_xlim(-1.6, end)
    ax.set_ylim(-M - 3.15, q_top + 1.75)
    ax.set_aspect(1.06)   # slightly tall cells: same height as bin_layout at equal width
    ax.axis("off")
    fig.tight_layout(pad=0.1)
    style.save(fig, "encrypted_bin_layout", style.FIGURES)


if __name__ == "__main__":
    main()
