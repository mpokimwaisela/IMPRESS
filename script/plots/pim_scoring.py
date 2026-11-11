#!/usr/bin/env python3
"""Concept figure for the PIM scoring section, one ACM column (3.34 in), two
stacked panels.
(a) Work distribution: the encrypted matrix (s blocks, bins in blue and rose as
    encrypted_bin_layout.py) is split into contiguous row ranges, one per DPU;
    each DPU stores its rows block by block in MRAM, and its tasklets take
    contiguous runs of rows; a tasklet sweeps one tile column chunk by column
    chunk, loading the query chunk once for all rows of the tile, streaming
    row chunks, accumulating per row and writing the tile's results once.
(b) What runs inside the per-element loop: the generic kernel (emulated
    32x32->64 multiply and periodic mod p, in red) vs. the Fermat kernel (four
    native 8x8 byte products accumulated by weight, no reduction), and what
    runs once per chunk after it (mod p, or one fold with 2^16 = -1).
Both panels share one length unit (XW units = style.COLUMN) so text and lines match.
Text in EB Garamond; digits in maths are set in Times (lining figures), since
Garamond's old-style 1 reads as "i". Writes pim_scoring.{pdf,png}.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import to_rgb
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle

import style

XW = 65.6                                      # panel width in drawing units (= style.COLUMN)
YA = (-2.0, 31.9)                              # panel (a) vertical extent
YB = (-1.4, 30.0)                              # panel (b) vertical extent
Y0 = YA[0] + 1.1                               # panel (a) caption line
INK, GRID = "#333333", "#777777"
FS, FS_S = 8, 7                                # single column: 8 pt labels, 7 pt notes
S_BLOCKS = 6                                   # blocks drawn (two bins of 3)
BIN_HATCH = [(style.PIM, "#88AADD"), ("#CC6677", "#E0A0AC")]   # as encrypted_bin_layout
DPUS = 4
GAP = 0.35                                     # text to its object
ACCENT = style.CPU                             # the DPU / tasklet / rows followed
WARN = "#CC3311"                               # Tol vibrant red: the generic path


def tint(colour, f):
    return tuple(np.array(to_rgb(colour)) * (1 - f) + f)


PIM_FILL = tint(style.CPU, 0.6)
PIM_PALE = tint(style.CPU, 0.85)
ZOOM_FILL = tint(style.CPU, 0.72)        # zoom wedge, as pim_architecture.py
ZOOM_EDGE = tint(style.CPU, 0.25)        # dashed zoom frame


def block_hatch(t):
    return BIN_HATCH[t // 3][t % 2]


def enc(ax, x, y, w, h, hatch_colour, z=3, lw=0.4, edge=GRID):
    """Encrypted cell: grey, hatched in its bin colour (as the other figures)."""
    ax.add_patch(Rectangle((x, y), w, h, facecolor=style.ENC,
                           edgecolor=tint(hatch_colour, 0.2), linewidth=0,
                           hatch=style.ENC_HATCH, zorder=z))
    ax.add_patch(Rectangle((x, y), w, h, facecolor="none", edgecolor=edge,
                           linewidth=lw, zorder=z + 0.1))


def frame(ax, x0, y0, x1, y1, color=INK, lw=0.9, z=4):
    ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, facecolor="none", edgecolor=color,
                           linewidth=lw, zorder=z))


def box(ax, x0, y0, x1, y1, face, lw=0.9, z=1, r=0.6, edge=INK, ls="-"):
    ax.add_patch(FancyBboxPatch((x0, y0), x1 - x0, y1 - y0,
                                boxstyle=f"round,pad=0,rounding_size={r}",
                                facecolor=face, edgecolor=edge, linewidth=lw, zorder=z,
                                linestyle=ls))


def wedge(ax, src, dst):
    """Zoom wedge from a source edge (top, bottom) to a target edge (top, bottom)."""
    (sx, st, sb), (dx, dt, db) = src, dst
    ax.add_patch(Polygon([(sx, st), (dx, dt), (dx, db), (sx, sb)], closed=True,
                         facecolor=ZOOM_FILL, edgecolor="none", alpha=0.85, zorder=0.5))


def text(ax, x, y, s, fs=FS, color=INK, **kw):
    kw.setdefault("ha", "center")
    kw.setdefault("va", "center")
    return ax.text(x, y, s, fontsize=fs, color=color, zorder=8, **kw)


def caption(ax, xc, ybot, title, sub):
    """Title and subtitle hanging a small gap below a component's bottom edge."""
    text(ax, xc, ybot - GAP, title, fs=FS, va="top")
    text(ax, xc, ybot - GAP - 2.0, sub, fs=FS_S, va="top", color=style.MUTED)


def arrow(ax, a, b, lw=0.9, ms=7, color=INK, rad=0.0):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=ms, color=color,
                                 linewidth=lw, shrinkA=0, shrinkB=0, zorder=7,
                                 connectionstyle=f"arc3,rad={rad}"))


def panel_a(ax):
    # --- 1. encrypted matrix: s blocks x m rows, one row range per DPU ---
    bw, x0, y0, mh = 3.2, 5.0, 9.1, 16.0
    stripe = mh / DPUS
    for t in range(S_BLOCKS):
        enc(ax, x0 + t * bw, y0, bw, mh, block_hatch(t))
    for d in range(1, DPUS):
        ax.plot([x0, x0 + S_BLOCKS * bw], [y0 + d * stripe] * 2, color=INK, lw=0.6, zorder=5)
    ax.plot([x0 + 3 * bw] * 2, [y0 - 0.2, y0 + mh + 0.2], color=INK, lw=1.3, zorder=5)
    frame(ax, x0, y0, x0 + S_BLOCKS * bw, y0 + mh)
    hl = 2                                         # the DPU followed (from the top)
    ys = y0 + mh - (hl + 1) * stripe
    frame(ax, x0 - 0.15, ys, x0 + S_BLOCKS * bw + 0.15, ys + stripe, color=ACCENT, lw=1.4, z=6)
    for d, lab in enumerate(["DPU $1$", "DPU $2$", "DPU $d$", "DPU $n$"]):
        text(ax, x0 - 0.5, y0 + mh - (d + 0.5) * stripe, lab, fs=FS_S, ha="right",
             color=INK if d == hl else style.MUTED)
    text(ax, x0 + S_BLOCKS * bw / 2, y0 + mh + GAP, r"blocks $1 \ldots s$", fs=FS_S,
         va="bottom")
    caption(ax, x0 + S_BLOCKS * bw / 2, y0, "Encrypted matrix", "rows split over DPUs")

    # --- 2. MRAM of DPU d: its rows, block by block; contiguous tasklet runs ---
    mx0, mx1, my0, my1 = 26.4, 39.4, 4.8, 29.4
    box(ax, mx0, my0, mx1, my1, PIM_FILL)
    sx0, sw = mx0 + 1.0, 7.4
    slab = (my1 - my0 - 2.2) / S_BLOCKS
    for t in range(S_BLOCKS):
        yt = my1 - 1.1 - t * slab
        enc(ax, sx0, yt - slab + 0.25, sw, slab - 0.25, block_hatch(t), z=3)
        lab = r"block $s$" if t == S_BLOCKS - 1 else f"block ${t + 1}$"
        text(ax, sx0 + sw / 2, yt - (slab - 0.25) / 2, lab, fs=FS_S - 0.5,
             bbox={"boxstyle": "round,pad=0.12", "facecolor": style.ENC, "edgecolor": "none"})
    ytop, ybot = my1 - 1.1, my1 - 1.1 - S_BLOCKS * slab + 0.25
    # Contiguous runs of nearly equal length whose boundaries miss the block labels.
    runs = np.r_[ytop - np.array([0.0, 1.82, 3.1, 4.8]) * slab, ybot]
    bx = sx0 + sw + 0.6
    for k, lab in enumerate(["$1$", "$t$", r"$\vdots$", r"$n_\mathrm{tsk}$"]):
        a, b = runs[k] - 0.15, runs[k + 1] + 0.15
        col, lw = (ACCENT, 1.8) if k == 1 else (INK, 0.9)
        ax.plot([bx, bx + 0.45, bx + 0.45, bx], [a, a, b, b], color=col, lw=lw, zorder=6)
        text(ax, bx + 1.0, (a + b) / 2, lab, fs=FS_S, ha="left",
             color=INK if k == 1 else style.MUTED)
    text(ax, bx + 0.9, my1 + GAP, "tasklets", fs=FS_S, color=style.MUTED, va="bottom")
    caption(ax, (mx0 + mx1) / 2, my0, r"MRAM of DPU $d$", "stored block by block")
    wedge(ax, (x0 + S_BLOCKS * bw + 0.15, ys + stripe, ys), (mx0, my1, my0))   # DPU d -> MRAM

    # --- 3. one tile of tasklet t in WRAM ---
    wx0, wx1, wy0, wy1 = 41.4, 65.2, 4.8, 29.4
    box(ax, wx0, wy0, wx1, wy1, "white", lw=1.1, edge=ZOOM_EDGE, ls=(0, (4, 2.5)), r=1.0)
    frame(ax, sx0 - 0.15, runs[2] + 0.1, sx0 + sw + 0.15, runs[1] - 0.1, color=ACCENT,
          lw=1.3, z=9)                                 # tasklet t's rows
    wedge(ax, (mx1, runs[1] - 0.1, runs[2] + 0.1), (wx0, wy1, wy0))   # tasklet t -> tile
    cw, ch, gx0 = 1.5, 1.45, 48.5
    ncol, nrow = 6, 8
    qy = wy1 - 4.3                                  # query chunk: loaded once
    for j in range(ncol):
        enc(ax, gx0 + j * cw, qy, cw, ch, BIN_HATCH[0][0])
    frame(ax, gx0, qy, gx0 + ncol * cw, qy + ch, lw=1.0)
    text(ax, gx0 - 0.5, qy + ch / 2, r"$\hat{\mathbf{q}}_J$", ha="right")
    text(ax, gx0 + ncol * cw / 2, qy + ch + GAP, "query chunk, loaded once", fs=FS_S, va="bottom",
         color=style.MUTED)
    gy1 = qy - 1.5                                  # R rows of the tile: streamed
    for r in range(nrow):
        for j in range(ncol):
            enc(ax, gx0 + j * cw, gy1 - (r + 1) * ch, cw, ch, BIN_HATCH[0][0])
    frame(ax, gx0, gy1 - nrow * ch, gx0 + ncol * cw, gy1, lw=1.0)
    pr = 2                                          # the row pair followed
    frame(ax, gx0 - 0.12, gy1 - (pr + 2) * ch, gx0 + ncol * cw + 0.12, gy1 - pr * ch,
          color=ACCENT, lw=1.3, z=6)
    text(ax, gx0 - 0.5, gy1 - nrow * ch + 0.7, r"$R$ rows", fs=FS_S, ha="right",
         color=style.MUTED)
    text(ax, gx0 - 0.5, gy1 - (pr + 1) * ch, "row pair", fs=FS_S, ha="right")
    ax0 = gx0 + ncol * cw + 3.0                     # per-row accumulators
    for r in range(nrow):
        face = PIM_PALE if pr <= r < pr + 2 else "white"
        ax.add_patch(Rectangle((ax0, gy1 - (r + 1) * ch), 1.6, ch, facecolor=face,
                               edgecolor=GRID, linewidth=0.4, zorder=3))
    frame(ax, ax0, gy1 - nrow * ch, ax0 + 1.6, gy1, lw=1.0)
    text(ax, ax0 + 2.0, gy1 - 0.7, "acc", fs=FS_S, ha="left")
    for r in (pr, pr + 1):
        arrow(ax, (gx0 + ncol * cw + 0.3, gy1 - (r + 0.5) * ch),
              (ax0 - 0.15, gy1 - (r + 0.5) * ch), lw=0.7, ms=5)
    sy = gy1 - nrow * ch - 1.0                      # chunk sweep
    arrow(ax, (gx0, sy), (gx0 + ncol * cw + 1.6, sy), lw=0.7, ms=5)
    text(ax, gx0 + ncol * cw / 2, sy - GAP, r"next chunk $J$", fs=FS_S, color=style.MUTED,
         va="top")
    ry0, ry1 = wy0 + 0.7, wy0 + 3.0                 # results -> Y in MRAM, one DMA
    ax.add_patch(FancyBboxPatch((wx0 + 1.2, ry0), wx1 - wx0 - 2.4, ry1 - ry0,
                                boxstyle="round,pad=0,rounding_size=0.3",
                                facecolor=PIM_FILL, edgecolor=INK, linewidth=0.8, zorder=3))
    text(ax, (wx0 + wx1) / 2, (ry0 + ry1) / 2, r"write the tile to $Y$ once",
         fs=FS_S - 0.5)
    arrow(ax, (ax0 + 0.8, gy1 - nrow * ch - 0.2), (ax0 + 0.8, ry1 + 0.05), lw=0.8, ms=6)
    caption(ax, (wx0 + wx1) / 2, wy0, r"Tasklet $t$: one tile in WRAM",
            "rows streamed, query chunk reused")
    text(ax, XW / 2, Y0, "(a) Work distribution across DPUs and tasklets", fs=FS)


def loop_box(ax, x0, y0, x1, y1, label):
    ax.add_patch(FancyBboxPatch((x0, y0), x1 - x0, y1 - y0,
                                boxstyle="round,pad=0,rounding_size=0.8", facecolor="none",
                                edgecolor=GRID, linewidth=0.8, linestyle=(0, (3, 2)), zorder=2))
    text(ax, x0 + 0.6, y1 - GAP, label, fs=FS_S, ha="left", va="top", color=style.MUTED)


def op(ax, x0, y0, x1, y1, label, emulated=False, fs=FS, face=None):
    face = face or (tint(WARN, 0.82) if emulated else "white")
    ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, facecolor=face,
                           edgecolor=WARN if emulated else INK, linewidth=0.7, zorder=3))
    text(ax, (x0 + x1) / 2, (y0 + y1) / 2, label, fs=fs)


def panel_b(ax):
    """Two rows, each the per-element loop (dashed) then the once-per-chunk step."""
    lx0, lx1 = 3.6, 45.2                              # loop boxes
    cx0, cx1 = 48.6, XW - 0.4                         # once-per-chunk column
    ccx = (cx0 + cx1) / 2
    gy0, gy1, gyc = 18.6, 27.4, 23.2                  # generic row
    fy0, fy1 = 1.4, 17.2                              # Fermat row
    text(ax, 1.4, (gy0 + gy1) / 2, "Generic", fs=FS, rotation=90)
    text(ax, 1.4, (fy0 + fy1) / 2, r"Fermat ($p = 2^{16}+1$)", fs=FS, rotation=90)

    # --- generic: emulated wide multiply and remainder inside the loop ---
    loop_box(ax, lx0, gy0, lx1, gy1, r"each $j \in J$")
    bh = 2.6
    op(ax, 6.2, gyc - bh / 2, 15.2, gyc + bh / 2, r"$a \cdot b$", emulated=True)
    text(ax, 10.7, gyc - bh / 2 - GAP, r"$32{\times}32{\to}64$", fs=FS_S - 0.5, color=WARN,
         va="top")
    arrow(ax, (15.3, gyc), (18.4, gyc), lw=0.7, ms=5)
    op(ax, 18.5, gyc - bh / 2, 27.0, gyc + bh / 2, r"$acc_{64}$")
    arrow(ax, (27.1, gyc), (30.2, gyc), lw=0.7, ms=5)
    op(ax, 30.3, gyc - bh / 2, 39.3, gyc + bh / 2, r"$\mathrm{mod}\ p$", emulated=True)
    text(ax, 34.8, gyc - bh / 2 - GAP, r"every $R_p$ terms", fs=FS_S - 0.5, color=WARN,
         va="top")
    arrow(ax, (lx1 + 0.1, gyc), (cx0 - 0.1, gyc), lw=0.7, ms=5)
    op(ax, cx0, gyc - bh / 2, cx1, gyc + bh / 2, r"$\mathrm{mod}\ p$", emulated=True)
    text(ax, ccx, gyc - bh / 2 - GAP, "once per chunk", fs=FS_S - 0.5, color=style.MUTED,
         va="top")

    # --- Fermat: byte products by weight inside the loop, one fold after ---
    loop_box(ax, lx0, fy0, lx1, fy1, r"each $j \in J$")
    bw_, bh_ = 3.5, 2.3                               # operand bytes (high | low)
    xb, yrows = 7.4, (9.0, 6.5)
    for name, y in zip("ab", yrows):
        text(ax, xb - GAP, y + bh_ / 2, f"${name}$", ha="right")
        for k, part in enumerate("hl"):
            ax.add_patch(Rectangle((xb + k * bw_, y), bw_, bh_,
                                   facecolor=PIM_PALE if part == "h" else "white",
                                   edgecolor=INK, linewidth=0.7, zorder=3))
            text(ax, xb + (k + 0.5) * bw_, y + bh_ / 2 + 0.1, f"${name}_{part}$")
        ax.plot([xb + bw_] * 2, [y, y + bh_], color=INK, lw=0.8, zorder=4)
    text(ax, xb + bw_, yrows[1] - GAP, "$16$ bits $= 2$ bytes", fs=FS_S - 1,
         color=style.MUTED, va="top")
    arrow(ax, (xb + 2 * bw_ + 0.2, 8.85), (18.0, 8.85), lw=0.7, ms=5)
    px0, px1, ph, pg = 18.2, 26.4, 2.2, 0.45          # the four byte products
    prods = [r"$a_h b_h$", r"$a_l b_h$", r"$a_h b_l$", r"$a_l b_l$"]
    pyc = [13.0 - i * (ph + pg) for i in range(4)]
    for yc, pr in zip(pyc, prods):
        op(ax, px0, yc - ph / 2, px1, yc + ph / 2, pr, fs=FS - 0.5)
    text(ax, (px0 + px1) / 2, pyc[0] + ph / 2 + GAP, r"$4$ native $8{\times}8$", fs=FS_S - 1,
         color=style.MUTED, va="bottom")
    ax0_, ax1_, ah = 30.6, 36.0, 2.4                  # H, M, L accumulators
    acc = {"H": pyc[0], "M": (pyc[1] + pyc[2]) / 2, "L": pyc[3]}
    weights = {"H": r"$\times 2^{16}$", "M": r"$\times 2^{8}$", "L": r"$\times 1$"}
    for c, yc in acc.items():
        ax.add_patch(Rectangle((ax0_, yc - ah / 2), ax1_ - ax0_, ah, facecolor=PIM_FILL,
                               edgecolor=INK, linewidth=0.8, zorder=3))
        # Capitals have no descender: centre the cap height, not the text box.
        text(ax, (ax0_ + ax1_) / 2, yc - 0.33 * FS / 72 / (style.COLUMN / XW), f"${c}$", va="baseline")
        text(ax, ax1_ + GAP, yc, weights[c], fs=FS_S - 0.5, color=style.MUTED, ha="left")
    for yc, c in zip(pyc, "HMML"):
        arrow(ax, (px1 + 0.1, yc), (ax0_ - 0.1, acc[c]), lw=0.6, ms=4.5)
    text(ax, (ax0_ + ax1_) / 2, pyc[0] + ah / 2 + GAP, "no reduction", fs=FS_S - 1,
         color=style.MUTED, va="bottom")
    fyc = acc["M"]
    arrow(ax, (lx1 + 0.1, fyc), (cx0 - 0.1, fyc), lw=0.7, ms=5)
    op(ax, cx0, fyc - bh / 2, cx1, fyc + bh / 2, r"$(lo - hi)\ \mathrm{mod}\ p$")
    text(ax, ccx, fyc - bh / 2 - GAP, "fold once per chunk,\n" r"since $2^{16} \equiv -1$",
         fs=FS_S - 0.5, color=style.MUTED, va="top", linespacing=1.0)
    text(ax, XW / 2, YB[0] + 0.9, "(b) Inner loop: generic vs. Fermat kernel", fs=FS)


def main():
    style.apply()
    style.concept_fonts()
    matplotlib.rcParams["mathtext.rm"] = "Times New Roman"   # lining digits in maths
    unit = style.COLUMN / XW                          # inches per drawing unit
    ha, hb = (YA[1] - YA[0]) * unit, (YB[1] - YB[0]) * unit
    fig = plt.figure(figsize=(style.COLUMN, ha + hb))
    for ylim, bottom, h, draw in ((YA, hb, ha, panel_a), (YB, 0.0, hb, panel_b)):
        ax = fig.add_axes((0, bottom / (ha + hb), 1, h / (ha + hb)))
        ax.set_xlim(0, XW)
        ax.set_ylim(*ylim)
        ax.set_aspect("equal")
        ax.axis("off")
        draw(ax)
    style.save(fig, "pim_scoring")


if __name__ == "__main__":
    main()
