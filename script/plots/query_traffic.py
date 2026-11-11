#!/usr/bin/env python3
"""Figure: per-query upload (a) and download (b) on DEEP1B for the two
configurations of end_to_end.py: p = 65537 (16-bit wire format, used by
PIM_Fermat) and p = 7340033 (32-bit values, used by PIM_Limb), each with its
own IVF index (chunk count chosen for 0.9 recall at that prime).

Reads upload_bytes_avg / download_bytes_avg from the client.csv of search runs
labelled e2e-p<prime>* (identical for the CPU and PIM backends). Writes
query_traffic.{pdf,png}.
"""
import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import style
from common import ROOT

SEARCH = ROOT / "benchmarks" / "results" / "search"
CONFIGS = [(65537, "fermat", "p = 65537 (16-bit wire)"),
           (7340033, "limb", "p = 7340033 (32-bit wire)")]


def load(prime):
    """{dataset: (upload MiB, download MiB)}; later runs override earlier."""
    out = {}
    for run in sorted(SEARCH.glob(f"*-e2e-p{prime}*")):
        path = run / "client.csv"
        if not path.is_file():
            continue
        with open(path, newline="") as f:
            for r in csv.DictReader(f):
                if r.get("download_bytes_avg"):
                    out[r["dataset"]] = (float(r["upload_bytes_avg"]) / 2**20,
                                         float(r["download_bytes_avg"]) / 2**20)
    return out


def main():
    style.apply()
    data = {prime: load(prime) for prime, _, _ in CONFIGS}
    datasets = sorted({d for v in data.values() for d in v},
                      key=lambda d: float(d.split("-")[-1].rstrip("M")))
    x, offsets, pitch = style.grouped_x(len(datasets), len(CONFIGS), slot=0.3)
    fig, axes = plt.subplots(1, 2, figsize=(style.DOUBLE, 2.2))
    for idx, (ax, ylabel, panel) in enumerate(zip(
            axes, ["Upload per query (MiB)", "Download per query (MiB)"], ["(a)", "(b)"])):
        top = 0.0
        for (prime, key, _), off in zip(CONFIGS, offsets):
            for i, ds in enumerate(datasets):
                if ds in data[prime]:
                    h = data[prime][ds][idx]
                    top = max(top, h)
                    ax.bar(x[i] + off, h, 0.3, **style.kernel_bar(key))
                    style.value_label(ax, x[i] + off, h, f"{h:.1f}" if h < 10 else f"{h:.0f}",
                                      fontsize=6)
        style.y_grid(ax)
        ax.set_xticks(x)
        ax.set_xticklabels([d.split("-")[-1] for d in datasets])
        style.categorical_x(ax)
        ax.set_ylim(0, top * 1.15)
        ax.set_ylabel(ylabel)
        style.subcaption(ax, "Documents", panel)
    from matplotlib.patches import Patch
    handles = [Patch(label=label, facecolor=style.KERNEL[key][1], hatch=style.KERNEL[key][2],
                     edgecolor=style.EDGE, linewidth=style.EDGE_WIDTH)
               for _, key, label in CONFIGS]
    style.top_legend(fig, handles)
    fig.tight_layout()
    style.save(fig, "query_traffic")


if __name__ == "__main__":
    main()
