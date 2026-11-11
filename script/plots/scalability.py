#!/usr/bin/env python3
"""Figure: latency per query versus DEEP1B size (1M-100M) on Compass's fast (a)
and slow (b) networks.

  IMPRESS     end-to-end at ~0.9 Recall@10 with its chosen index per size
              (runs labelled e2e-p<prime>*, as end_to_end.py): PIM Fermat and
              CPU AVX2 at p = 65537, PIM Limb at p = 7340033 (up to 50M).
  Compass     DEEP1B-10M only, at the ef_search whose Recall@10 is nearest
              0.9, latency including ORAM eviction; its server state (47 GB at
              10M, state_sizes.py) grows linearly and does not fit in the
              machine's memory beyond.
  HE-cluster  `run baselines` at 10M and 50M (Recall@10 ~0.43).
Writes scalability.{pdf,png}.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, NullFormatter

import style
from common import baseline_rows
from end_to_end import load

SIZES = {"deep1b-1M": 1, "deep1b-10M": 10, "deep1b-20M": 20, "deep1b-50M": 50, "deep1b-100M": 100}
SERIES = [  # (prime, PIM kernel binary, backend, line style, label)
    (65537, "dpu_gemv_fermat16", "pim", style.kernel_line("fermat"),
     r"IMPRESS, PIM$_\mathrm{Fermat}$"),
    (7340033, "dpu_gemv_p24", "pim", style.kernel_line("limb"), r"IMPRESS, PIM$_\mathrm{Limb}$"),
    (65537, "dpu_gemv_fermat16", "cpu", style.kernel_line("avx2"),
     r"IMPRESS, CPU$_\mathrm{AVX2}$"),
]
COMPASS = {**style.line_kwargs(style.COMPASS, style.MARKER["Compass"]), "linestyle": "none",
           "markersize": 5.5}
HE = {**style.line_kwargs(style.HE_CLUSTER, "^"), "linestyle": (0, (2, 1.5)), "markersize": 5}
TARGET = 0.9


def main():
    style.apply()
    base = baseline_rows()
    fig, axes = plt.subplots(1, 2, figsize=(style.COLUMN, 1.9), sharey=True)
    for ax, (net, panel) in zip(axes, (("fast", "(a) Fast network"), ("slow", "(b) Slow network"))):
        for prime, kernel, backend, kw, _ in SERIES:
            data = load(prime, kernel, net)
            pts = sorted((SIZES[d], sum(b[backend].values()) / 1e3)
                         for d, b in data.items() if d in SIZES and backend in b)
            ax.plot([p[0] for p in pts], [p[1] for p in pts], **kw)
        comp = [r for r in base if r["system"] == "compass" and r["network"] == net
                and r["dataset"] in SIZES]
        comp = sorted(comp, key=lambda r: abs(float(r["recall_exact"]) - TARGET))   # nearest 0.9
        for r in comp[:1]:
            ax.plot(SIZES[r["dataset"]], float(r["full_latency_ms"]) / 1e3, **COMPASS)
        he = sorted((SIZES[r["dataset"]], float(r["latency_ms"]) / 1e3) for r in base
                    if r["system"] == "he-cluster" and r["network"] == net
                    and r["dataset"] in SIZES)
        ax.plot([p[0] for p in he], [p[1] for p in he], **HE)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.xaxis.set_major_locator(FixedLocator(list(SIZES.values())))
        ax.xaxis.set_major_formatter(lambda x, _: f"{x:g}")
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.tick_params(axis="x", which="minor", bottom=False, top=False)
        ax.set_xlabel("DEEP1B size (M vectors)")
        ax.set_title(panel)
    axes[0].set_ylabel("Latency per query (s)")
    handles = [Line2D([], [], label=label, **kw) for *_, kw, label in SERIES]
    handles += [Line2D([], [], label="Compass", **COMPASS),
                Line2D([], [], label="HE-cluster", **HE)]
    style.top_legend(fig, handles, ncol=3)
    fig.tight_layout(w_pad=0.6)
    style.save(fig, "scalability")


if __name__ == "__main__":
    main()
