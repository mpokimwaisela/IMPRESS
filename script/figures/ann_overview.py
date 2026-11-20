#!/usr/bin/env python3
"""Concept figure: cluster-based ANN search in two dimensions. Four clusters
of document embeddings with their centroids; the query (1) is compared with
the centroids (dashed; the nearest solid), the cluster with the nearest
centroid (2) is searched, and its nearest neighbour (3) is the result. A key on
the right explains the symbols and the numbered badges. Synthetic points
(fixed seed). Writes ann_overview.{pdf,png}.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import to_rgb
from matplotlib.patches import Ellipse, Polygon
from matplotlib.path import Path as MplPath

import sys  # noqa: E402
from pathlib import Path  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "plots"))  # style.py
import style  # noqa: E402

# (centre, radius, stretch x, stretch y, rotation, colour): a 2 x 2 grid
CLUSTERS = [
    ((1.15, 2.45), 0.52, 1.15, 0.9, 0.3, style.PIM),
    ((2.8, 2.5), 0.52, 1.05, 0.95, -0.25, "#CC6677"),
    ((1.15, 0.95), 0.52, 1.1, 0.88, -0.1, "#44AA99"),
    ((2.8, 0.95), 0.52, 1.15, 0.9, 0.2, "#DDAA33"),
]
QUERY = np.array([2.08, 1.58])
POINTS = 6
INK, GREY, ACCENT = "#333333", style.MUTED, style.PIM   # as bin_layout.py
HALO = "#BBCCEE"            # Tol pale blue: the searched cluster
LABEL_FS = 9                # as bin_layout.py


def blob(centre, radius, sx, sy, rot, rng, n=240):
    """Closed, slightly irregular outline (ellipse with low harmonics)."""
    t = np.linspace(0, 2 * np.pi, n)
    r = radius * (1 + 0.06 * np.sin(2 * t + rng.uniform(0, 6))
                  + 0.04 * np.cos(3 * t + rng.uniform(0, 6)))
    x, y = sx * r * np.cos(t), sy * r * np.sin(t)
    c, s = np.cos(rot), np.sin(rot)
    return np.c_[centre[0] + c * x - s * y, centre[1] + s * x + c * y]


def tint(colour, f):
    """Mix a colour with white (f = 0: colour, f = 1: white)."""
    return tuple(np.array(to_rgb(colour)) * (1 - f) + f)


def badge(ax, xy, number):
    """Numbered badge: white digit on a black disc."""
    ax.scatter(*xy, s=62, color="black", edgecolor="white", linewidth=0.5, zorder=9)
    ax.text(*xy, str(number), color="white", fontsize=6.3, fontweight="bold",
            family="Times New Roman",   # lining digits: Garamond's old-style 1 reads as "ı"
            ha="center", va="center", zorder=10)


def main():
    style.apply()
    style.concept_fonts()
    rng = np.random.default_rng(11)
    fig, ax = plt.subplots(figsize=(style.COLUMN, style.COLUMN / 1.95))   # as bin_layout
    clusters = []
    for centre, radius, sx, sy, rot, colour in CLUSTERS:
        outline = blob(centre, radius, sx, sy, rot, rng)
        pts = []
        while len(pts) < POINTS:
            p = np.array(centre) + rng.uniform(-1, 1, 2) * radius * np.array([sx, sy]) * 0.85
            inside = (MplPath(outline).contains_point(p)
                      and np.linalg.norm(outline - p, axis=1).min() > 0.13)
            if (inside and np.linalg.norm(p - np.array(centre)) > 0.2
                    and all(np.linalg.norm(p - q) > 0.24 for q in pts)):
                pts.append(p)
        clusters.append((outline, np.array(pts), np.array(centre), colour))
    dist = [np.linalg.norm(c - QUERY) for _, _, c, _ in clusters]
    best = int(np.argmin(dist))

    for i, (outline, pts, cent, colour) in enumerate(clusters):
        if i == best:
            ax.add_patch(Polygon(outline, closed=True, facecolor="none", edgecolor=HALO,
                                 linewidth=6, joinstyle="round", zorder=1))
        ax.add_patch(Polygon(outline, closed=True, facecolor=tint(colour, 0.93),
                             edgecolor=tint(colour, 0.15), linewidth=0.9, zorder=2))
        shades = np.linspace(0.0, 0.65, len(pts))
        rng.shuffle(shades)
        ax.scatter(pts[:, 0], pts[:, 1], s=18, c=[tint(colour, f) for f in shades],
                   edgecolor=INK, linewidth=0.35, zorder=4)
        ax.scatter(*cent, marker="+", s=20, color=INK, linewidth=0.8, zorder=4)
        nearest = i == best
        ax.plot([QUERY[0], cent[0]], [QUERY[1], cent[1]], zorder=3,
                color=ACCENT if nearest else "#B0B0B0", linewidth=0.9 if nearest else 0.6,
                linestyle="-" if nearest else (0, (1.5, 1.5)), solid_capstyle="round")

    _, pts_b, cent_b, _ = clusters[best]
    nn = pts_b[np.argmin(np.linalg.norm(pts_b - QUERY, axis=1))]
    ax.scatter(*nn, s=60, facecolor="none", edgecolor=ACCENT, linewidth=1.0, zorder=5)
    ax.scatter(*QUERY, marker="*", s=75, color=INK, edgecolor="white", linewidth=0.5, zorder=6)

    # Badges next to the elements they number.
    badge(ax, QUERY + np.array([-0.25, 0.2]), 1)
    outline_b = clusters[best][0]
    rim = outline_b[np.argmax(outline_b[:, 0] + outline_b[:, 1])]
    badge(ax, rim + np.array([0.17, 0.1]), 2)
    # Badge 3 in the freest spot around the neighbour: away from points and the line.
    others = np.vstack([q for _, pts, _, _ in clusters for q in pts] + [cent_b, QUERY])

    def clearance(xy):
        seg = cent_b - QUERY
        t = np.clip(np.dot(xy - QUERY, seg) / np.dot(seg, seg), 0, 1)
        to_line = np.linalg.norm(xy - (QUERY + t * seg))
        to_pts = np.min([np.linalg.norm(xy - o) for o in others if np.linalg.norm(o - nn) > 1e-9])
        return min(to_line, to_pts)

    spots = [nn + 0.27 * np.array([np.cos(a), np.sin(a)]) for a in np.linspace(0, 2 * np.pi, 24, endpoint=False)]
    badge(ax, max(spots, key=clearance), 3)

    # Key on the right: symbols for the structure, badges for the search.
    kx, tx = 4.25, 4.5
    rows = [3.05, 2.65, 2.25]
    ax.scatter(kx, rows[0], s=22, color=tint(GREY, 0.45), edgecolor=INK, linewidth=0.35)
    ax.add_patch(Ellipse((kx, rows[1]), 0.34, 0.24, facecolor=tint(GREY, 0.9),
                         edgecolor=tint(GREY, 0.15), linewidth=0.9))
    ax.scatter(kx, rows[2], marker="+", s=20, color=INK, linewidth=0.8)
    for y, text in zip(rows, ["Document embedding", "Cluster of documents", "Cluster centroid"]):
        ax.text(tx, y, text, fontsize=LABEL_FS, color=GREY, ha="left", va="center")
    ax.plot([kx - 0.15, 7.0], [1.92, 1.92], color="#DDDDDD", linewidth=0.6)
    for n, (y, text) in enumerate(zip([1.6, 1.2, 0.8], ["Query embedding", "Cluster to search",
                                                          "Nearest neighbour"]), start=1):
        badge(ax, (kx, y), n)
        ax.text(tx, y, text, fontsize=LABEL_FS, color=INK, ha="left", va="center")

    ax.set_xlim(0.4, 7.05)
    ax.set_ylim(0.07, 3.48)
    ax.set_aspect("equal")
    ax.axis("off")
    fig.tight_layout(pad=0.05)
    style.save(fig, "ann_overview", style.FIGURES)


if __name__ == "__main__":
    main()
