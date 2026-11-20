#!/usr/bin/env python3
"""Concept figure: the UPMEM PIM system, after the paper's reference drawing.
Left: host CPU, the PIM-enabled DRAM (PIM chips) and the main DRAM. Right
(zoom): one DPU (8 per chip): register file, pipelined scalar PU, 24-KB IRAM,
64-KB WRAM, DMA engine, 64-MB MRAM bank, control/status and DDR4 interfaces.
Theme: PIM parts in pale PIM blue (the reference used yellow), the zoom in PIM
blue, memories and interfaces in light grey; Arial, centred labels as in the
reference. Coordinates follow the reference (x right, y up, 100 x 33 units).
Writes pim_architecture.{pdf,png}.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import to_rgb
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle

import sys  # noqa: E402
from pathlib import Path  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "plots"))  # style.py
import style  # noqa: E402

INK = "#222222"
FS = 13.5                                   # box labels (Garamond runs small)


def tint(colour, f):
    return tuple(np.array(to_rgb(colour)) * (1 - f) + f)


PIM_FILL = tint(style.CPU, 0.6)             # PIM chips and scalar PU: ochre (the reference's yellow)
PU_FILL = PIM_FILL
GREY = "#ECECEC"                            # memories, interfaces (light)
CHIP = "#D4D4D4"                            # main-DRAM chips
ZOOM_EDGE = tint(style.CPU, 0.25)           # dashed zoom frame
ZOOM_FILL = tint(style.CPU, 0.72)           # zoom wedge


def box(ax, x0, y0, x1, y1, face="white", text=None, fs=FS, rot=0, lw=1.3, z=2):
    ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, facecolor=face, edgecolor=INK,
                           linewidth=lw, zorder=z))
    if text:
        ax.text((x0 + x1) / 2, (y0 + y1) / 2, text, ha="center", va="center", fontsize=fs,
                rotation=rot, color=INK, zorder=z + 1, linespacing=1.0)


def stack(ax, x0, y0, x1, y1, n=3, dx=0.9, dy=0.75):
    for k in range(n - 1, -1, -1):
        box(ax, x0 + k * dx, y0 + k * dy, x1 + k * dx, y1 + k * dy, z=1 if k else 2)


def label(ax, x, y, text, fs=FS):
    """Centred label; $\\mathbf{...}$ parts are set in Arial Bold (custom mathtext)."""
    ax.text(x, y, text, fontsize=fs, color=INK, ha="center", va="center", zorder=6)


def arrow(ax, a, b, both=True, color=INK, ls="-", rad=0.0, lw=1.4, ms=9):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="<|-|>" if both else "-|>",
                                 mutation_scale=ms, color=color, linewidth=lw, linestyle=ls,
                                 shrinkA=0, shrinkB=0, zorder=5,
                                 connectionstyle=f"arc3,rad={rad}"))


def main():
    style.apply()
    style.concept_fonts()
    fig, ax = plt.subplots(figsize=(style.DOUBLE, style.DOUBLE * 33.15 / 100))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 33.15)
    ax.set_aspect("equal")
    ax.axis("off")

    # Zoom wedge and frame (behind everything).
    # Zoomed chip: the top-right PIM chip; the wedge runs from its right edge.
    zx0, zx1, zy0, zy1 = 26.9, 38.75, 26.15, 29.05
    ax.add_patch(Polygon([(zx1, zy1), (43.0, 32.25), (43.0, 1.15), (zx1, zy0)], closed=True,
                         facecolor=ZOOM_FILL, edgecolor="none", alpha=0.85, zorder=3))
    ax.add_patch(FancyBboxPatch((42.9, 1.15), 56.35, 31.1, boxstyle="round,pad=0,rounding_size=1.2",
                                facecolor="none", edgecolor=ZOOM_EDGE, linewidth=1.6,
                                linestyle=(0, (4, 2.5)), zorder=0))

    # Host CPU.
    box(ax, 0.75, 1.4, 9.0, 31.15)
    ax.text(4.9, 17.4, "Host", ha="center", va="center", fontsize=FS + 1, color=INK)
    ax.text(4.9, 14.4, "CPU", ha="center", va="center", fontsize=FS + 1, color=INK,
            fontweight="bold")

    # PIM-enabled DRAM: 8 PIM chips.
    stack(ax, 13.4, 11.1, 39.5, 29.9)
    for col_x in ((14.15, 26.05), (26.9, 38.75)):
        for top in (29.05, 25.25, 21.45, 17.65):
            box(ax, col_x[0], top - 2.9, col_x[1], top, face=PIM_FILL, text="PIM Chip", z=4)
    label(ax, 26.45, 12.75, r"PIM-enabled $\mathbf{DRAM}$")

    # Main DRAM: 8 chips.
    stack(ax, 13.6, 1.4, 39.1, 8.3)
    for i in range(8):
        x = 14.4 + i * 3.1
        box(ax, x, 5.1, x + 2.25, 7.7, face=CHIP, lw=1.1)
    label(ax, 26.35, 3.15, r"Main $\mathbf{DRAM}$")

    # Host links and the PIM <-> main DRAM transfer through the host.
    arrow(ax, (9.0, 20.15), (13.4, 20.15))
    arrow(ax, (9.0, 4.65), (13.6, 4.65))
    arrow(ax, (13.3, 18.9), (13.5, 5.5), color="#CC6677", ls=(0, (3, 2)), rad=0.75,   # Tol rose; dips into the host
          lw=1.8, ms=11)

    # DPU (zoom): interfaces on top, 3 stacked DPU boards.
    box(ax, 46.1, 27.5, 73.5, 31.25, face=GREY, text="Control/Status Interface")
    box(ax, 77.3, 27.5, 95.5, 31.25, face=GREY, text="DDR4 Interface")
    arrow(ax, (73.5, 29.4), (77.3, 29.4))
    stack(ax, 43.9, 2.25, 96.65, 24.9, dx=0.75, dy=0.75)
    ax.text(97.15, 27.1, "8", ha="center", va="center", fontsize=FS - 1, color="#777777")
    ax.plot([96.4, 97.8], [25.3, 26.3], color="#999999", linewidth=1.0, linestyle=(0, (2, 1.5)),
            zorder=3)

    box(ax, 45.15, 6.9, 62.9, 23.9)                               # core
    box(ax, 46.0, 18.9, 61.9, 22.9, face=GREY, text="Register")
    box(ax, 46.0, 7.75, 61.9, 17.9, face=PU_FILL, text="Pipelined\nScalar PU")
    box(ax, 65.4, 17.15, 74.5, 23.65, face=GREY, text="24-KB\nIRAM")
    box(ax, 65.4, 7.15, 74.5, 14.9, face=GREY, text="64-KB\nWRAM")
    box(ax, 77.0, 7.15, 81.4, 23.65, face=GREY, text="DMA Engine", rot=90)
    box(ax, 83.75, 7.4, 95.9, 23.65, face=GREY, text="64-MB\nDRAM\nBank\n(MRAM)")

    arrow(ax, (62.9, 20.25), (65.4, 20.25))                        # register <-> IRAM
    arrow(ax, (77.0, 20.4), (74.5, 20.4), both=False)              # DMA -> IRAM
    arrow(ax, (62.9, 16.15), (77.0, 16.15), both=False)            # PU -> DMA
    arrow(ax, (62.9, 10.75), (65.4, 10.75))                        # PU <-> WRAM
    arrow(ax, (74.5, 10.75), (77.0, 10.75))                        # WRAM <-> DMA
    arrow(ax, (81.4, 14.95), (83.75, 14.95))                       # DMA <-> MRAM
    arrow(ax, (54.75, 27.5), (54.75, 23.9))                        # control <-> core
    arrow(ax, (90.0, 27.5), (90.0, 23.65))                         # DDR4 <-> MRAM
    label(ax, 70.25, 4.4, r"$\mathbf{DPU}$: In-order 32-bit RISC core", fs=FS + 0.5)

    fig.subplots_adjust(0, 0, 1, 1)
    style.save(fig, "pim_architecture", style.FIGURES)


if __name__ == "__main__":
    main()
