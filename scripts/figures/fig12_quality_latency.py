#!/usr/bin/env python3
"""Figure 12: Recall@10 against latency for IMPreSS and Compass on both networks."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter

import common
from common import SEARCH, baseline_rows, impress_latency_ms, impress_run, interp_log, quality_curves

DATASETS = [("deep1b-10M", "DEEP1B-10M"), ("ms_marco", "MS MARCO"), ("tripclick", "TripClick")]
PRIMES = [(65537, "fermat", "IMPRESS, Fermat"), (7340033, "limb", "IMPRESS, Limb")]
NETS = [("fast", "Fast network"), ("slow", "Slow network")]
RECALL_FLOOR = 0.8
TARGET = 0.9
FERMAT, LIMB = "#004488", "#6699CC"


def _line(color, marker):
    return {
        "color": color,
        "linewidth": 0.5,
        "marker": marker,
        "markersize": 1.5,
        "markeredgewidth": 0.4,
        "markeredgecolor": color,
        "markerfacecolor": color,
    }


SERIES = {"fermat": _line(FERMAT, "o"), "limb": _line(LIMB, "^")}
FIG_WIDTH = common.COLUMN
FIG_HEIGHT = 2.0
PANEL_HEIGHT = 0.687
COMPASS = _line("black", "s")


def pareto(pts):
    front, best = [], -1.0
    for lat, rec in sorted(p for p in pts if p[1] >= RECALL_FLOOR):
        if rec > best:
            front.append((lat, rec))
            best = rec
    return front


def impress_points(curves, ds, prime, net):
    pts = []
    bins = sorted({int(r.name.split("-C")[-1]) for r in SEARCH.glob(f"*-qsweep-{ds}-p{prime}-C*")})
    for b in bins:
        row, quality = impress_run(ds, prime, b, net), interp_log(curves[(ds, f"p={prime}")], b)
        if row and quality:
            pts.append((impress_latency_ms(row, net), quality[0]))
    return pts


def main():
    common.apply()
    curves, _ = quality_curves()
    base = baseline_rows()
    fig, axes = plt.subplots(2, 3, figsize=(FIG_WIDTH, FIG_HEIGHT), sharey=True)
    for i, (net, net_label) in enumerate(NETS):
        for j, (ds, title) in enumerate(DATASETS):
            ax = axes[i, j]
            for prime, key, _ in PRIMES:
                pts = pareto(impress_points(curves, ds, prime, net))
                ax.plot([p[0] / 1e3 for p in pts], [p[1] for p in pts], zorder=3, **SERIES[key])
            comp = pareto(
                [
                    (float(r["full_latency_ms"]), float(r["recall_exact"]))
                    for r in base
                    if r["system"] == "compass" and r["dataset"] == ds and r["network"] == net
                ]
            )
            ax.plot([p[0] / 1e3 for p in comp], [p[1] for p in comp], zorder=2, **COMPASS)
            ax.axhline(TARGET, color="#999999", linewidth=0.6, linestyle=(0, (2, 2)), zorder=0)
            ax.set_xscale("log")
            ax.xaxis.set_major_locator(LogLocator(base=10, subs=(1, 2, 5)))
            ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}"))
            ax.xaxis.set_minor_formatter(NullFormatter())
            ax.set_ylim(RECALL_FLOOR - 0.01, 1.0)
            ax.set_yticks([0.8, 0.9, 1.0])
            ax.tick_params(axis="both", which="both", pad=1.5)
            common.tight_labels(ax)
            if i == 0:
                ax.set_title(title, pad=3)
            if j == 0:
                ax.set_ylabel("Recall@10")
            if j == len(DATASETS) - 1:
                ax.text(
                    1.04,
                    0.5,
                    net_label,
                    transform=ax.transAxes,
                    rotation=270,
                    ha="left",
                    va="center",
                    fontsize=7,
                    color=common.MUTED,
                )
    handles = [Line2D([], [], label=label, **SERIES[key]) for _, key, label in PRIMES]
    handles.append(Line2D([], [], label="Compass", **COMPASS))
    for ax in axes[:, -1]:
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
    for _ in range(5):
        fig.tight_layout(h_pad=0.4, w_pad=0.35, rect=(0, 0.075, 1, 1))
        w, h = fig.get_size_inches()
        err = PANEL_HEIGHT - axes[0, 0].get_position().height * h
        if abs(err) < 0.002:
            break
        fig.set_size_inches(w, h + 2 * err)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    to_fig = fig.transFigure.inverted()
    bottom = min(to_fig.transform(ax.get_tightbbox(renderer))[0, 1] for ax in axes[1])
    centre = (axes[1, 0].get_position().x0 + axes[1, -1].get_position().x1) / 2
    fig.text(centre, bottom - 0.01, "Latency per query (s)", ha="center", va="top")
    common.save(fig, "figure12")


if __name__ == "__main__":
    main()
