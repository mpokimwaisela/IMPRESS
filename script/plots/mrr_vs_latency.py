#!/usr/bin/env python3
"""Figure: MRR@10 against per-query latency on TripClick and MS MARCO, one
point per system at its defined operating point, on Compass's fast network.

  IMPRESS     the chosen index (fewest bins for 0.9 recall, p = 65537): MRR from
              `run quality --label paper` on all queries, latency from its
              encrypted sweep run (measured local time + 1 round trip + bytes
              on the wire).
  Compass     its preset ef_search; latency per query including ORAM eviction.
  HE-cluster  `run baselines` (fitted to all clusters).
Lines: exhaustive search over the same embeddings (dotted), and BM25 / TF-IDF
from the previous paper's data (benchmarks/results/old_data). Writes
mrr_vs_latency.{pdf,png}.
"""
import csv
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, LogLocator, MultipleLocator

import style
from common import (OLD_DATA, ROOT, baseline_rows, impress_latency_ms, impress_run,
                    latest_labelled, quality_curves)

DATASETS = [("tripclick", "TripClick"), ("ms_marco", "MS MARCO")]
NETWORK = "fast"
PRIME = 65537
Y_AXIS = {"tripclick": (0.22, 0.32, 0.02), "ms_marco": (0.10, 0.35, 0.05)}   # min, max, step
SYSTEMS = {   # colour + shape identify each one; IMPRESS is drawn on top
    "IMPRESS": {"color": style.PIM, "marker": style.MARKER["IMPRESS"], "z": 6},
    "Compass": {"color": style.COMPASS, "marker": style.MARKER["Compass"], "z": 5},
    "HE-cluster": {"color": style.HE_CLUSTER, "marker": style.MARKER["HE-cluster"], "z": 5},
}


def chosen_bins():
    """{dataset: bins} of the chosen p = 65537 index (quality run's indexes.csv)."""
    with open(latest_labelled("quality", "paper") / "indexes.csv", newline="") as f:
        return {r["dataset"]: int(r["chunks"]) for r in csv.DictReader(f)
                if int(r["prime"]) == PRIME and r["chunks_fixed"] == "False"}


def old_lines():
    """{title: {"BM25": mrr, "TF-IDF": mrr}} from the previous paper's data."""
    out = {}
    with open(OLD_DATA / "mrr_vs_latency.csv", newline="") as f:
        for r in csv.DictReader(f):
            if r["kind"] == "line" and r["technique"] in ("BM25", "TF-IDF"):
                out.setdefault(r["dataset"], {})[r["technique"]] = float(r["mrr_at10"])
    return out


def points(curves, base):
    """{dataset: {system: (latency s, MRR@10)}}."""
    bins = chosen_bins()
    out = {}
    for ds, _ in DATASETS:
        pts = out.setdefault(ds, {})
        row = impress_run(ds, PRIME, bins[ds])
        if row:
            pts["IMPRESS"] = (impress_latency_ms(row, NETWORK) / 1e3,
                              curves[(ds, f"p={PRIME}")][bins[ds]][1])
        cfg = json.loads((ROOT / "datasets" / ds / "compass" / "config_ring.json").read_text())
        preset = str(next(iter(cfg.values()))["ef_search"])
        for r in base:
            if r["dataset"] != ds or r["network"] != NETWORK:
                continue
            if r["system"] == "compass" and r.get("ef_search", "") in (preset, ""):
                pts["Compass"] = (float(r["full_latency_ms"]) / 1e3, float(r["mrr_at10"]))
            elif r["system"] == "he-cluster":
                pts["HE-cluster"] = (float(r["latency_ms"]) / 1e3, float(r["mrr_at10"]))
    return out


def main():
    style.apply()
    curves, ceiling = quality_curves()
    pts = points(curves, baseline_rows())
    lines = old_lines()
    fig, axes = plt.subplots(1, len(DATASETS), figsize=(style.COLUMN, 1.55))
    for ax, (ds, title) in zip(axes, DATASETS):
        refs = {"Bruteforce": ceiling[ds], **lines.get(title, {})}
        for tech, mrr in refs.items():
            ref = style.REFERENCE[tech]
            ax.axhline(mrr, color=ref["color"], linestyle=ref["linestyle"], linewidth=0.9,
                       zorder=2)
        for tech, (lat, mrr) in pts[ds].items():
            sty = SYSTEMS[tech]
            ax.plot(lat, mrr, linestyle="none", marker=sty["marker"], markersize=5,
                    color=sty["color"], markeredgecolor=style.EDGE, markeredgewidth=0.5,
                    zorder=sty["z"], clip_on=False)
        ax.set_xscale("log")
        ax.set_xlim(5e-2, 1e4)   # same latency range in both panels
        ax.xaxis.set_major_locator(LogLocator(base=10, numticks=12))
        ax.set_xlabel("Latency (s)")
        ax.set_title(title)
        lo, hi, step = Y_AXIS[ds]
        ax.set_ylim(lo, hi)
        ax.yaxis.set_major_locator(MultipleLocator(step))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{y:.2f}"))
    axes[0].set_ylabel("MRR@10")
    handles = [Line2D([], [], linestyle="none", marker=v["marker"], markersize=5,
                      color=v["color"], markeredgecolor=style.EDGE, markeredgewidth=0.5,
                      label=k) for k, v in SYSTEMS.items()]
    handles += [Line2D([], [], color=v["color"], linestyle=v["linestyle"], linewidth=0.9,
                       label="Exhaustive" if k == "Bruteforce" else k)
                for k, v in style.REFERENCE.items()]
    style.top_legend(fig, handles, ncol=3)
    fig.tight_layout(w_pad=0.8)
    style.save(fig, "mrr_vs_latency")


if __name__ == "__main__":
    main()
