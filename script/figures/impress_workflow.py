#!/usr/bin/env python3
"""Concept figure: IMPRESS end to end, for the full ACM text width. Client (trusted, holds the secret
key sk) on the left, untrusted server (host CPU + UPMEM PIM DIMM) on the right.
Offline (dashed, once): (1) embed and cluster the documents, (2) pack the
clusters into B bins, (3) encrypt the database, (4) upload Enc(D) to
DPU MRAM. Online (solid, per query): (1) embed the query, (2) route to the
nearest cluster in each bin, (3) encrypt per bin, (4) the host splits
Enc(q) into one slice per DPU column (block group), (5) one EMVP scan of all of
Enc(D) over every DPU, each with only its slice, (6) the host gathers the DPUs'
result slices into r, (7) decrypt each bin's scores with sk, (8) rank. The DIMM's 2 x 4 DPUs are
block groups (columns, here one per cluster) x row parts, as pim_scoring.py.
Encrypted data is grey, hatched in the colour of the cluster (matrix, query
columns) or bin result (scores) it holds, with a small padlock. Clusters keep
their ann_overview.py colours; bin 1 = clusters 1 and 3, bin 2 = clusters 2 and
4; the query picks clusters 1 and 4. PIM chips in ochre as pim_architecture.py.
Columns in each client row are spread with equal gaps from the measured label
widths. Writes impress_workflow.{pdf,png}.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import to_rgb
from matplotlib.font_manager import FontProperties
from matplotlib.textpath import TextPath
from matplotlib.transforms import offset_copy
from matplotlib.patches import Arc, Circle, FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle

import sys  # noqa: E402
from pathlib import Path  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "plots"))  # style.py
import style  # noqa: E402

FIG_W = 6.4                                # inches: a little under the text width (7.01)
ASPECT = 4.0                               # width / height (6.4 x 1.6 in)
TOP = 1.0                                  # panel tops sit TOP below the figure top
W, H = 100.0, 100.0 / ASPECT
INK, GRID = "#333333", "#777777"
FS = 9                                     # labels
FS_TITLE = 10
FS_NOTE = 8.5                              # arrow labels, DIMM name
CLUSTER = style.CLUSTER                    # clusters 1-4
BINS = [(0, 2), (1, 3)]                    # bin -> clusters (indices)
PICK = (0, 3)                              # cluster the query picks in each bin
ENC = style.ENC                            # encrypted cells: grey, hatched in the
HATCH = style.ENC_HATCH                    # colour of the cluster or bin they hold
LINING = "Times New Roman"                 # digits: Garamond's old-style 0/1 read as o/ı
Y_OFF, Y_TOP, Y_BOT = H - 4.1, H - 12.6, H - 19.0       # row centres
Y_LAB_OFF, Y_LAB_TOP, Y_LAB_BOT = H - 7.75, H - 15.6, H - 22.15
Y_SEP = H - 9.9                            # offline / online divider
CLIENT = (3.0, 57.0)                       # panel x ranges: the client's three rows need
SERVER = (59.0, 99.4)                      # more room than the server's two boxes
BADGE_R = 0.78                             # badge radius, data units
BADGE_GAP = 1.25                            # badge centre to text start


def tint(colour, f):
    return tuple(np.array(to_rgb(colour)) * (1 - f) + f)


PIM_FILL = tint(style.CPU, 0.6)
OFFLINE = "#008A0E"                        # offline step badges: xcolor {RGB}{0,138,14}


def text(ax, x, y, s, fs=FS, color=INK, **kw):
    kw.setdefault("ha", "center")
    kw.setdefault("va", "center")
    kw.setdefault("linespacing", 1.05)
    return ax.text(x, y, s, fontsize=fs, color=color, zorder=8, **kw)


def badge(ax, x, y, n, offline=False):
    """Step number: white on black online, white on green offline. The digit's
    ink box (not its line box, which includes the descender) sits on the
    circle's centre."""
    face = OFFLINE if offline else "black"
    ax.scatter(x, y, s=64, color=face, edgecolor=face, linewidth=0.4, zorder=9)
    prop = FontProperties(family=LINING, weight="bold", size=6.5)
    (x0, y0), (x1, y1) = TextPath((0, 0), str(n), prop=prop).get_extents().get_points()
    shift = offset_copy(ax.transData, ax.figure, x=-(x0 + x1) / 2, y=-(y0 + y1) / 2,
                        units="points")                  # TextPath units are points
    ax.text(x, y, str(n), color="white", fontproperties=prop, ha="left", va="baseline",
            transform=shift, zorder=10)


def index_label(ax, x, y, var, n, fs, color, ha="center"):
    """`var = n` with the digit in lining figures (Garamond's old-style 1 reads as ı)."""
    lhs = f"${var}{{=}}$"
    wl = width(ax, lhs, fs)
    wd = width(ax, str(n), fs)
    x0 = x - (wl + wd) / 2 if ha == "center" else x
    text(ax, x0, y, lhs, fs=fs, color=color, ha="left")
    text(ax, x0 + wl, y, str(n), fs=fs, color=color, ha="left", family=LINING)


def width(ax, s, fs=FS):
    """Rendered width of a label in data units."""
    t = ax.text(0, 0, s, fontsize=fs, linespacing=1.05)
    px = t.get_window_extent(ax.figure.canvas.get_renderer()).width
    t.remove()
    return px / (ax.transData.transform((1, 0))[0] - ax.transData.transform((0, 0))[0])


def step(ax, x, y, n, s, offline=False, fs=FS):
    """Label centred at x; with a step number n, badge and text are centred as one."""
    if n is None:
        text(ax, x, y, s, fs=fs)
        return
    left = x - (BADGE_GAP + BADGE_R + width(ax, s, fs)) / 2
    badge(ax, left + BADGE_R, y, n, offline)
    text(ax, left + BADGE_R + BADGE_GAP, y, s, fs=fs, ha="left", multialignment="left")


def step_width(ax, n, s, fs=FS):
    return width(ax, s, fs) + (BADGE_GAP + BADGE_R if n is not None else 0)


def spread(ax, items, x0, x1):
    """Columns with equal gaps between their extents (the wider of glyph and
    label), first flush with x0 and last with x1. Returns the column centres."""
    widths = [max(w, step_width(ax, n, s)) for w, (n, s) in items]
    gap = (x1 - x0 - sum(widths)) / (len(items) - 1)
    centres, x = [], x0
    for w in widths:
        centres.append(x + w / 2)
        x += w + gap
    return centres


def arrow(ax, a, b, offline=False, label=None, label_dy=1.3, lw=1.0):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=8, color=INK,
                                 linewidth=lw, linestyle=(0, (3, 2)) if offline else "-",
                                 shrinkA=0, shrinkB=0, zorder=6))
    if label:
        text(ax, (a[0] + b[0]) / 2, (a[1] + b[1]) / 2 + label_dy, label, fs=FS_NOTE)


def padlock(ax, x, y, s=0.95, color=INK):
    """Small padlock centred on its body at (x, y)."""
    ax.add_patch(Arc((x, y + 0.42 * s), 0.62 * s, 0.95 * s, theta1=0, theta2=180,
                     color=color, linewidth=1.5 * s, zorder=7))
    ax.add_patch(FancyBboxPatch((x - 0.5 * s, y - 0.4 * s), 1.0 * s, 0.82 * s,
                                boxstyle=f"round,pad=0,rounding_size={0.12 * s}",
                                facecolor=color, edgecolor="none", zorder=7))
    ax.add_patch(Circle((x, y + 0.05 * s), 0.11 * s, color="white", zorder=8))


def cells(ax, x0, y_top, colours, w, h, rows=1, edge=GRID, lw=0.5, z=4, hatch=None):
    """Rows of cells; colours[i] is column i's face. With hatch (one colour per
    column), the cells are encrypted: grey, hatched in the colour of what they hold."""
    for r in range(rows):
        for i, c in enumerate(colours):
            xy = (x0 + i * w, y_top - (r + 1) * h)
            if hatch:
                # The hatch takes the patch's edge colour: hatch first, grid line on top.
                ax.add_patch(Rectangle(xy, w, h, facecolor=c, edgecolor=tint(hatch[i], 0.2),
                                       linewidth=0, hatch=HATCH, zorder=z))
                c = "none"
            ax.add_patch(Rectangle(xy, w, h, facecolor=c, edgecolor=edge, linewidth=lw,
                                   zorder=z))


def frame(ax, x0, y0, x1, y1, color=INK, lw=1.0, face="none", z=5):
    ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, facecolor=face, edgecolor=color,
                           linewidth=lw, zorder=z))


def divider(ax, x, y0, y1):
    ax.plot([x, x], [y0 - 0.2, y1 + 0.2], color=INK, linewidth=1.4, zorder=6)


def blob(centre, radius, sx, sy, rot, rng, n=120):
    t = np.linspace(0, 2 * np.pi, n)
    r = radius * (1 + 0.06 * np.sin(2 * t + rng.uniform(0, 6))
                  + 0.04 * np.cos(3 * t + rng.uniform(0, 6)))
    x, y = sx * r * np.cos(t), sy * r * np.sin(t)
    c, s = np.cos(rot), np.sin(rot)
    return np.c_[centre[0] + c * x - s * y, centre[1] + s * x + c * y]


GRID_2X2 = [(-1.25, 0.95), (1.25, 0.95), (-1.25, -0.95), (1.25, -0.95)]   # clusters 1-4
# Routing glyph: bin 1 (left) and bin 2 (right) at different heights, so the
# query in the middle is nearest to cluster 1 in bin 1 and cluster 4 in bin 2.
ROUTE_2X2 = [(-1.45, 0.85), (1.45, 1.3), (-1.4, -1.05), (1.35, -0.6)]


def clusters(ax, cx, cy, scale, rng, points=4, centroids=False, offsets=GRID_2X2):
    """2 x 2 clusters (as ann_overview); returns the centres."""
    centres = []
    for (ox, oy), colour in zip(offsets, CLUSTER):
        c = np.array([cx + ox * scale, cy + oy * scale])
        outline = blob(c, 0.82 * scale, 1.18, 0.88, rng.uniform(-0.3, 0.3), rng)
        ax.add_patch(Polygon(outline, closed=True, facecolor=tint(colour, 0.9),
                             edgecolor=tint(colour, 0.15), linewidth=0.9, zorder=4))
        ang = rng.uniform(0, 2 * np.pi) + np.arange(points) * 2 * np.pi / points
        pts = c + 0.48 * scale * np.c_[1.15 * np.cos(ang), 0.75 * np.sin(ang)]
        ax.scatter(pts[:, 0], pts[:, 1], s=6 * scale ** 2, color=tint(colour, 0.3),
                   edgecolor=INK, linewidth=0.3, zorder=5)
        if centroids:
            ax.scatter(*c, marker="+", s=14 * scale, color=INK, linewidth=0.8, zorder=5)
        centres.append(c)
    return centres


def bin_matrix(ax, x0, y_mid, w, h, rows, encrypted=False):
    """Database matrix: clusters side by side, two columns each, in two bins."""
    cols = [CLUSTER[c] for b in BINS for c in b for _ in range(2)]
    faces = [ENC] * len(cols) if encrypted else [tint(c, 0.7) for c in cols]
    y_top = y_mid + rows * h / 2
    cells(ax, x0, y_top, faces, w, h, rows=rows, hatch=cols if encrypted else None)
    divider(ax, x0 + 4 * w, y_top - rows * h, y_top)
    frame(ax, x0, y_top - rows * h, x0 + 8 * w, y_top)
    return x0 + 8 * w


def pages(ax, x, y, k=1.25):
    """Three stacked pages; (x, y) is the centre of the stack."""
    for i in range(2, -1, -1):
        x0, y0 = x - 1.6 * k + 0.5 * k * i, y - 1.0 * k - 0.4 * k * i
        ax.add_patch(Rectangle((x0, y0), 2.2 * k, 2.8 * k, facecolor="white", edgecolor=INK,
                               linewidth=0.8, zorder=4 + (2 - i) * 0.1))
        if i == 0:
            for j in range(4):
                ax.plot([x0 + 0.4 * k, x0 + (1.8 if j < 3 else 1.2) * k],
                        [y0 + (2.2 - j * 0.5) * k] * 2, color="#AAAAAA", linewidth=0.6,
                        zorder=4.5)


def main():
    style.apply()
    style.concept_fonts()
    rng = np.random.default_rng(5)
    fig, ax = plt.subplots(figsize=(FIG_W, FIG_W / ASPECT))
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.set_aspect("equal")
    ax.axis("off")
    fig.subplots_adjust(0, 0, 1, 1)
    ax.apply_aspect()                        # final transforms, for label widths

    # Panels: trusted client, untrusted server (grey).
    for (x0, x1), face, title in (
            (CLIENT, "white", r"$\mathbf{Client}$ (trusted; holds $sk$)"),
            (SERVER, "#F2F2F2", r"$\mathbf{Server}$ (untrusted)")):
        ax.add_patch(FancyBboxPatch((x0, 0.4), x1 - x0, H - TOP - 0.4,
                                    boxstyle="round,pad=0,rounding_size=0.7", facecolor=face,
                                    edgecolor="#888888", linewidth=0.8, zorder=0))
        # Title as a tab on the panel's top border.
        tw = width(ax, title, FS_TITLE)
        for y, f in ((H - TOP, "white"), (H - TOP - 0.25, face)):   # break the border
            ax.add_patch(Rectangle((x0 + 1.0, y), tw + 0.7, 0.25, facecolor=f,
                                   edgecolor="none", zorder=0.2))
        text(ax, x0 + 1.35, H - TOP, title, fs=FS_TITLE, ha="left")
    text(ax, 1.3, (Y_OFF + Y_LAB_OFF) / 2, "Offline", fs=FS - 0.5, color=style.MUTED,
         rotation=90)
    text(ax, 1.3, (Y_TOP + 1.5 + Y_LAB_BOT) / 2, "Online (per query)", fs=FS - 0.5,
         color=style.MUTED, rotation=90)
    ax.plot([CLIENT[0] + 0.7, CLIENT[1] - 0.7], [Y_SEP, Y_SEP], color="#BBBBBB",
            linewidth=0.6, linestyle=(0, (4, 3)), zorder=0.5)
    left = CLIENT[0] + 1.2                                 # content margins in the client
    x_out = SERVER[0] - 4.2                                # right end of the client rows

    # ---- Server: host CPU (split, gather) and one PIM DIMM of 2 x 4 DPUs ----
    # DIMM columns are block groups g (here one per cluster), rows are row parts r:
    # the host cuts Enc(q) into one slice per column, each column's DPUs get only
    # that slice (the slice row above the columns), and the host gathers the
    # result slices from every column into r.
    qcols = [CLUSTER[c] for b in BINS for c in b]          # one hatch per cluster column
    rcols = [CLUSTER[PICK[0]], CLUSTER[PICK[1]]]          # result halves per bin
    host_labels = ("Split into\nslices", r"Gather $\mathbf{r}$")
    hx0 = SERVER[0] + 1.2
    host_w = 1.0 + max(step_width(ax, 4, t, FS_NOTE - 0.5) for t in host_labels)
    hx1, dx0, dx1 = hx0 + host_w, hx0 + host_w + 2.2, SERVER[1] - 1.1
    dy0, dy1 = 0.95, Y_TOP + 2.6
    hy0, hy1 = dy0, dy1                                   # host and DIMM equally tall
    y_sl0, y_sl1 = dy1 - 2.55, dy1 - 1.75                 # slice row (and the host's Enc(q))
    frame(ax, hx0, hy0, hx1, hy1, face="white", lw=1.0, z=3)
    hxc = (hx0 + hx1) / 2
    text(ax, hxc, hy1 + 0.75, r"$\mathbf{Host\ CPU}$", fs=FS_NOTE - 0.5)   # header, centred
    # Split: Enc(q), one cell per column, at the slice row's height.
    sw_ = 1.15
    sx = hxc - 2 * sw_
    cells(ax, sx, y_sl1, [ENC] * 4, sw_, y_sl1 - y_sl0, lw=0.35, z=5, hatch=qcols)
    frame(ax, sx, y_sl0, sx + 4 * sw_, y_sl1, lw=0.7, z=6)
    step(ax, hxc, y_sl0 - 2.0, 4, host_labels[0], fs=FS_NOTE - 0.5)
    # Gather: r, assembled from every column's result slice.
    y_g = dy0 + 2.65                                      # gather line
    rw, rh_ = 0.62, 0.6
    rx = hxc - 2 * rw
    cells(ax, rx, y_g + 1.5 * rh_, [ENC] * 4, rw, rh_, rows=3, lw=0.35, z=5,
          hatch=[rcols[0]] * 2 + [rcols[1]] * 2)
    frame(ax, rx, y_g - 1.5 * rh_, rx + 4 * rw, y_g + 1.5 * rh_, lw=0.6, z=6)
    step(ax, hxc, y_g + 1.5 * rh_ + 0.95, 6, host_labels[1], fs=FS_NOTE - 0.5)

    # DIMM: column labels g, the slice row, 2 x 4 DPUs (rows labelled r).
    frame(ax, dx0, dy0, dx1, dy1, face="white", lw=1.0, z=3)
    gx = 0.7
    x_start, x_end = dx0 + 3.5, dx1 - 0.6
    cw = (x_end - x_start - 3 * gx) / 4
    chips_top, chips_bot, gy = y_sl0 - 0.55, y_g + 0.7, 0.45
    ch = (chips_top - chips_bot - gy) / 2
    col_x = [x_start + c * (cw + gx) for c in range(4)]
    for c, x0 in enumerate(col_x):
        xc = x0 + cw / 2
        index_label(ax, xc, (y_sl1 + dy1) / 2 + 0.05, "g", c + 1, FS_NOTE - 1.5, style.MUTED)
        cells(ax, xc - 0.9, y_sl1, [ENC] * 2, 0.9, y_sl1 - y_sl0, lw=0.35, z=5,
              hatch=[qcols[c]] * 2)                       # column c's query slice
        frame(ax, xc - 0.9, y_sl0, xc + 0.9, y_sl1, lw=0.6, z=6)
        ax.add_patch(FancyArrowPatch((xc, y_sl0 - 0.05), (xc, chips_top + 0.05),
                                     arrowstyle="-|>", mutation_scale=5, color=INK,
                                     linewidth=0.7, shrinkA=0, shrinkB=0, zorder=6))
        for r in range(2):
            y1 = chips_top - r * (ch + gy)
            frame(ax, x0, y1 - ch, x0 + cw, y1, face=PIM_FILL, lw=0.8, z=4)
            cwid, rh = (cw - 1.0) / 2, (ch - 0.8) / 3     # its column's blocks, its rows
            cells(ax, x0 + 0.5, y1 - 0.4, [ENC] * 2, cwid, rh, rows=3, lw=0.35, z=5,
                  hatch=[qcols[c]] * 2)
        ax.plot([xc, xc], [chips_bot, y_g], color=INK, lw=0.8, zorder=6)   # gather stub
    ax.plot([col_x[-1] + cw / 2, dx0], [y_g, y_g], color=INK, lw=0.8, zorder=6)
    for r in range(2):
        y1 = chips_top - r * (ch + gy)
        index_label(ax, dx0 + 0.4, y1 - ch / 2, "r", r + 1, FS_NOTE - 1.5, style.MUTED,
                    ha="left")
    text(ax, (dx0 + dx1) / 2, dy1 + 0.75, "UPMEM PIM DIMM", fs=FS_NOTE - 0.5,
         color=style.MUTED)                                # header, centred
    step(ax, (dx0 + dx1) / 2, dy0 + 1.15, 5, r"EMVP over all of $\mathrm{Enc}(\mathbf{D})$",
         fs=FS)
    arrow(ax, (hx1, (y_sl0 + y_sl1) / 2), (dx0, (y_sl0 + y_sl1) / 2))   # Enc(q) -> slices
    arrow(ax, (dx0, y_g), (hx1, y_g))                                   # results -> r

    # ---- Offline (dashed): equal gaps across the client ----
    mw, mh = 0.95, 0.85                                    # matrix cells
    labels = [(None, "Documents"), (1, "Embed,\ncluster"), (2, "Pack into\n$B$ bins"),
              (3, "Encrypt\ndatabase")]
    glyph_w = [3.0, 4.6, 8 * mw, 8 * mw]
    cx = spread(ax, list(zip(glyph_w, labels)), left, x_out)
    pages(ax, cx[0], Y_OFF, k=0.85)
    clusters(ax, cx[1], Y_OFF, 0.92, rng, points=3)
    bin_matrix(ax, cx[2] - 4 * mw, Y_OFF, mw, mh, rows=3)
    bin_matrix(ax, cx[3] - 4 * mw, Y_OFF, mw, mh, rows=3, encrypted=True)
    padlock(ax, cx[3] + 4 * mw - 0.55, Y_OFF + 1.5 * mh + 0.75, s=0.75)
    for c, (n, t) in zip(cx, labels):
        step(ax, c, Y_LAB_OFF, n, t, offline=True)
    for a, b, wa, wb in zip(cx, cx[1:], glyph_w, glyph_w[1:]):
        arrow(ax, (a + wa / 2 + 0.9, Y_OFF), (b - wb / 2 - 0.9, Y_OFF), offline=True)
    x_drop = dx0 + 0.84 * (dx1 - dx0)
    ax.plot([cx[3] + 4 * mw + 0.9, x_drop], [Y_OFF, Y_OFF], color=INK, linewidth=1.0,
            linestyle=(0, (3, 2)), zorder=6)
    arrow(ax, (x_drop, Y_OFF), (x_drop, dy1), offline=True)
    step(ax, (SERVER[0] + x_drop) / 2, Y_OFF - 1.35, 4, r"Upload $\mathrm{Enc}(\mathbf{D})$ once",
         offline=True)

    # ---- Online, top row: client -> server ----
    w, h = 1.3, 1.65                                       # query cells
    enc_gap = 4.0                                          # plain -> encrypted query
    labels = [(1, r"Embed $\mathbf{q}$"), (2, "Route per bin"),
              (3, "Encrypt per bin")]
    glyph_w = [1.8, 6.0, 16 * w + enc_gap]
    cx = spread(ax, list(zip(glyph_w, labels)), left, x_out)
    ax.scatter(cx[0], Y_TOP, marker="*", s=110, color=INK, edgecolor="white", linewidth=0.6,
               zorder=7)
    gx_, gy_ = cx[1], Y_TOP
    centres = clusters(ax, gx_, gy_, 1.0, rng, points=4, centroids=True, offsets=ROUTE_2X2)
    q = np.array([gx_, gy_ + 0.35])
    d = [np.linalg.norm(c - q) for c in centres]
    assert d[0] < d[2] and d[3] < d[1], d          # picks clusters 1 and 4
    for i, c in enumerate(centres):
        picked = i in PICK
        ax.plot([q[0], c[0]], [q[1], c[1]], zorder=6, solid_capstyle="round",
                color=INK if picked else "#A8A8A8", linewidth=0.9 if picked else 0.55,
                linestyle="-" if picked else (0, (1.5, 1.5)))
    ax.scatter(*q, marker="*", s=55, color=INK, edgecolor="white", linewidth=0.5, zorder=7)
    ax.plot([gx_, gx_], [gy_ - 2.0, gy_ + 2.05], color=GRID, linewidth=0.55,
            linestyle=(0, (2, 1.5)), zorder=3.5)

    # Query: q at the picked cluster of each bin, zeros elsewhere; then Enc(q).
    picked = [cl == PICK[b] for b in range(2) for cl in BINS[b] for _ in range(2)]
    seg = [tint(CLUSTER[cl], 0.5 if cl == PICK[b] else 0.8)
           for b in range(2) for cl in BINS[b] for _ in range(2)]
    x0 = cx[2] - glyph_w[2] / 2
    cells(ax, x0, Y_TOP + h / 2, seg, w, h)
    for i, sel in enumerate(picked):
        if sel:
            text(ax, x0 + (i + 0.5) * w, Y_TOP + 0.12, "$q$", fs=FS - 1)
        else:
            text(ax, x0 + (i + 0.5) * w, Y_TOP, "0", fs=FS - 2, color=style.MUTED,
                 family=LINING)
    divider(ax, x0 + 4 * w, Y_TOP - h / 2, Y_TOP + h / 2)
    frame(ax, x0, Y_TOP - h / 2, x0 + 8 * w, Y_TOP + h / 2)
    x1 = x0 + 8 * w + enc_gap
    arrow(ax, (x0 + 8 * w + 0.5, Y_TOP), (x1 - 0.5, Y_TOP), label=r"$\mathrm{Enc}_{sk}$",
          label_dy=1.65)
    cells(ax, x1, Y_TOP + h / 2, [ENC] * 8, w, h,
          hatch=[CLUSTER[c] for b in BINS for c in b for _ in range(2)])
    divider(ax, x1 + 4 * w, Y_TOP - h / 2, Y_TOP + h / 2)
    frame(ax, x1, Y_TOP - h / 2, x1 + 8 * w, Y_TOP + h / 2)
    padlock(ax, x1 + 8 * w - 0.55, Y_TOP + h / 2 + 0.75, s=0.75)
    for c, (n, t) in zip(cx, labels):
        step(ax, c, Y_LAB_TOP, n, t)
    for a, b, wa, wb in zip(cx[:2], cx[1:], glyph_w[:2], glyph_w[1:]):
        arrow(ax, (a + wa / 2 + 0.9, Y_TOP), (b - wb / 2 - 0.9, Y_TOP))
    arrow(ax, (x1 + 8 * w + 0.5, Y_TOP), (hx0, Y_TOP))

    # ---- Online, bottom row: server -> client (right to left) ----
    labels = [(8, r"Rank: top-$k$"), (7, "Decrypt per bin"),
              (None, r"Encrypted scores $\mathbf{r}$")]
    sc, sr = 0.95, 0.78                                    # score cells
    bar_w, dec_w = 6.0, 3.6
    glyph_w = [bar_w, dec_w, 4 * sc]
    cx = spread(ax, list(zip(glyph_w, labels)), left, x_out)
    xs = cx[2] - 2 * sc
    cells(ax, xs, Y_BOT + 2 * sr, [ENC] * 4, sc, sr, rows=4,      # one block per bin
          hatch=[CLUSTER[PICK[b]] for b in range(2) for _ in range(2)])
    divider(ax, xs + 2 * sc, Y_BOT - 2 * sr, Y_BOT + 2 * sr)
    frame(ax, xs, Y_BOT - 2 * sr, xs + 4 * sc, Y_BOT + 2 * sr)
    padlock(ax, xs + 4 * sc + 0.75, Y_BOT + 2 * sr - 0.45, s=0.75)
    xd = cx[1] - dec_w / 2
    for b in range(2):
        col = CLUSTER[PICK[b]]
        cells(ax, xd + b * 2.05, Y_BOT + 2 * sr, [tint(col, 0.55)], 1.55, sr, rows=4,
              edge=tint(col, 0.1))
        frame(ax, xd + b * 2.05, Y_BOT - 2 * sr, xd + b * 2.05 + 1.55, Y_BOT + 2 * sr,
              color=tint(col, 0.1), lw=1.0)
    xt = cx[0] - bar_w / 2 + 0.9                           # bars right of the rank digits
    lengths = [5.1, 4.3, 3.5, 2.7]
    owners = [PICK[0], PICK[1], PICK[1], PICK[0]]
    for r, (ln, o) in enumerate(zip(lengths, owners)):
        y = Y_BOT + 1.5 * sr - r * sr
        ax.add_patch(Rectangle((xt, y - 0.3), ln, 0.6, facecolor=tint(CLUSTER[o], 0.3),
                               edgecolor=INK, linewidth=0.5, zorder=5))
        text(ax, xt - 0.7, y, f"{r + 1}", fs=FS - 3, color=style.MUTED, family=LINING)
    for c, (n, t) in zip(cx, labels):
        step(ax, c, Y_LAB_BOT, n, t)
    arrow(ax, (hx0, Y_BOT + 0.3), (xs + 4 * sc + 1.5, Y_BOT + 0.3),
          label=r"$\mathbf{r}$, $s \times m$", label_dy=1.25)
    arrow(ax, (xs - 0.5, Y_BOT), (xd + dec_w + 0.5, Y_BOT), label=r"$\mathrm{Dec}_{sk}$",
          label_dy=1.35)
    arrow(ax, (xd - 0.9, Y_BOT), (cx[0] + bar_w / 2 + 0.9, Y_BOT))

    style.save(fig, "impress_workflow", style.FIGURES)


if __name__ == "__main__":
    main()
