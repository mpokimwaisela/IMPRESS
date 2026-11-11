#!/usr/bin/env python3
"""Figure: Recall@10 versus per-query latency for IMPRESS and Compass on
DEEP1B-10M, MS MARCO and TripClick, on Compass's fast (top row) and slow
(bottom row) networks; HE-cluster (minutes per query) is left to the text.

  IMPRESS     one point per bin count of the encrypted sweep (runs labelled
              qsweep-<dataset>-p<prime>-C<B>, PIM Fermat at p = 65537 and PIM
              Limb at p = 7340033). Latency = measured local time (client
              total) + 1 round trip + bytes on the wire at the network's rate.
              Recall from `run quality --label paper` on all evaluation
              queries (identical to the encrypted search), log-interpolated
              in B where the sweep's bin counts differ.
  Compass     `run baselines` labelled paper*, measured under netem, one point
              per ef_search with Recall@10 >= RECALL_FLOOR (0.75; the smallest
              ef values, 0.24-0.60, would squash the axes); latency per query
              including its ORAM eviction.
Recall@10 is against the exhaustive top-10. Writes quality_latency.{pdf,png}.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, LogLocator, MaxNLocator, NullFormatter

import style
from common import (SEARCH, baseline_rows, impress_latency_ms, impress_run, interp_log,
                    quality_curves)

DATASETS = [("deep1b-10M", "DEEP1B-10M"), ("ms_marco", "MS MARCO"), ("tripclick", "TripClick")]
PRIMES = [(65537, "fermat", r"IMPRESS, $p = 65537$"),
          (7340033, "limb", r"IMPRESS, $p = 7340033$")]
NETS = [("fast", "Fast network"), ("slow", "Slow network")]
RECALL_FLOOR = 0.75  # Compass points below (small ef_search) left out
FIG_WIDTH = 6.3     # inches; a bit narrower than the full text width (style.DOUBLE)
FIG_HEIGHT = 2.144  # inches; gives the 0.687 in axes of the other section 7 panels
COMPASS = {**style.line_kwargs(style.COMPASS, style.MARKER["Compass"]), "linestyle": "-"}


def impress_points(curves, ds, prime, net):
    """[(latency ms, Recall@10)] over the sweep's bin counts."""
    pts = []
    bins = sorted({int(r.name.split("-C")[-1]) for r in SEARCH.glob(f"*-qsweep-{ds}-p{prime}-C*")})
    for b in bins:
        row, quality = impress_run(ds, prime, b), interp_log(curves[(ds, f"p={prime}")], b)
        if row and quality:
            pts.append((impress_latency_ms(row, net), quality[0]))
    return pts


def main():
    style.apply()
    curves, _ = quality_curves()
    base = baseline_rows()
    # Two columns wide; every panel as tall as the other section 7 panels.
    fig, axes = plt.subplots(2, 3, figsize=(FIG_WIDTH, FIG_HEIGHT), sharey="col")
    small = {"markersize": 3.5}
    for i, (net, net_label) in enumerate(NETS):
        for j, (ds, title) in enumerate(DATASETS):
            ax = axes[i, j]
            for prime, key, _ in PRIMES:
                pts = impress_points(curves, ds, prime, net)
                ax.plot([p[0] for p in pts], [p[1] for p in pts],
                        **{**style.kernel_line(key), **small})
            comp = {}
            for r in sorted((r for r in base if r["system"] == "compass" and r["dataset"] == ds
                             and r["network"] == net
                             and float(r["recall_exact"]) >= RECALL_FLOOR),
                            key=lambda r: int(r["ef_search"] or 0)):
                # ef_search moves in steps of the preset's ef_spec: values in one
                # step give the same search (same recall); keep the smallest ef.
                comp.setdefault(round(float(r["recall_exact"]), 3), r)
            comp = sorted(comp.values(), key=lambda r: float(r["recall_exact"]))
            ax.plot([float(r["full_latency_ms"]) for r in comp],
                    [float(r["recall_exact"]) for r in comp], **{**COMPASS, **small})
            ax.set_xscale("log")
            ax.xaxis.set_major_locator(LogLocator(base=10, subs=(1, 2, 5)))
            ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}"))
            ax.xaxis.set_minor_formatter(NullFormatter())
            ax.set_ylim(RECALL_FLOOR - 0.01, 1.0)
            ax.set_yticks([0.8, 0.9, 1.0])
            ax.tick_params(axis="both", which="both", pad=1.5)   # labels close to the axes
            ax.xaxis.labelpad = 1.5
            ax.yaxis.labelpad = 2
            if i == 0:
                ax.set_title(title, pad=3)
            else:
                ax.set_xlabel("Latency per query (ms)")
            if j == 0:
                ax.set_ylabel("Recall@10")
            if j == len(DATASETS) - 1:   # row label: the network
                ax.text(1.03, 0.5, net_label, transform=ax.transAxes, rotation=270,
                        ha="left", va="center", fontsize=7, color=style.MUTED)
    fig.tight_layout(h_pad=0.4, w_pad=0.8)
    # Legend just above the column titles.
    fig.canvas.draw()                                     # final label positions
    renderer = fig.canvas.get_renderer()
    to_fig = fig.transFigure.inverted()
    top = max(to_fig.transform(ax.title.get_window_extent(renderer))[1, 1] for ax in axes[0])
    handles = [Line2D([], [], label=label, **{**style.kernel_line(key), **small})
               for _, key, label in PRIMES]
    handles.append(Line2D([], [], label="Compass", **{**COMPASS, **small}))
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, top + 0.005),
               ncol=len(handles), frameon=False, borderaxespad=0.1)
    style.save(fig, "quality_latency")


if __name__ == "__main__":
    main()
