#!/usr/bin/env python3
"""Figure: speedup of the EMVP Answer per kernel on DEEP1B (IVF states,
p = 65537 for every kernel, server-side Answer, mean of LATENCY_QUERIES = 10 queries):
  (a) over CPU_AVX2, for the PIM kernels and CPU_FFLAS;
  (b) over PIM_Generic, for the optimised PIM kernels.
One column: (a) above (b) on a shared DEEP1B-size axis, equal panel heights
(as end_to_end); a kernel whose matrix does not fit in DPU memory is marked x.

Reads server.csv of the newest search run with each label in RUN_LABELS (later
labels override earlier ones, so the CPU baseline runs replace the CPU rows of
the PIM runs), or --runs <folders>. Writes kernel_speedup.{pdf,png}.
Run variants: CPU backend, default build (AVX2) or --build fflas; PIM kernels
dpu_gemv (Generic), dpu_gemv_fermat16 (Fermat), dpu_gemv_p24 (Limb),
dpu_gemv_rns (RNS). The uint32 Fermat and on-DPU-CRT RNS runs are not drawn.
"""
import argparse
import csv
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

import style
from common import LATENCY_QUERIES, ROOT, run_queries

SEARCH = ROOT / "benchmarks" / "results" / "search"
RUN_LABELS = [
    "emvp-comp-q10",              # PIM Generic, Fermat, Limb (1M-50M)
    "emvp-comp-q10-rns",          # PIM RNS (1M-20M; 50M exceeds MRAM)
    "emvp-comp-q10-100M",         # CPU + PIM Fermat at 100M
    "emvp-comp-q10-cpu",          # CPU AVX2 baseline (1M-50M)
    "emvp-comp-q10-cpu-fflas",    # CPU FFLAS (1M-50M)
    "emvp-comp-q10-100M-fflas",   # CPU FFLAS at 100M
]
# server.csv (backend, build, kernel) -> style.KERNEL key
KERNEL_OF = {
    ("cpu", "default", ""): "avx2",
    ("cpu", "fflas", ""): "fflas",
    ("pim", "default", "dpu_gemv"): "generic",
    ("pim", "default", "dpu_gemv_fermat16"): "fermat",
    ("pim", "default", "dpu_gemv_p24"): "limb",
    ("pim", "default", "dpu_gemv_rns"): "rns",
}
PANEL_A = ("avx2", ["fermat", "limb", "rns", "generic", "fflas"])
PANEL_B = ("generic", ["fermat", "limb", "rns"])
LABELLED = "fermat"   # the main kernel: its bars carry their speedup value


def newest(label):
    runs = [r for r in sorted(SEARCH.glob(f"*Z-{label}")) if run_queries(r) == LATENCY_QUERIES]
    return runs[-1] if runs else None


def load(run_dirs):
    """({doc label: {kernel: mean Answer ms}}, doc labels sorted by size)."""
    docs, data = {}, {}
    for run in run_dirs:
        with open(run / "server.csv", newline="") as f:
            for row in csv.DictReader(f):
                key = KERNEL_OF.get((row["backend"], row.get("build") or "default",
                                     row.get("kernel") or ""))
                if key is None:
                    continue
                doc = row["dataset"].rsplit("-", 1)[-1]
                docs[float(doc.rstrip("M"))] = doc
                data.setdefault(doc, {})[key] = float(row["avg_answer_ms"])
    return data, [d for _, d in sorted(docs.items())]


def panel(ax, docs, data, base, keys, present):
    """Grouped speedup bars over `base`, one group per size at x = 0, 1, ...;
    a kernel whose matrix exceeds MRAM gets a small x at its slot."""
    keys = [k for k in keys if k in present]
    # y range from the data (largest bar + room for its label)
    top = max((data[d][base] / data[d][k] for d in docs if base in data[d]
               for k in keys if math.isfinite(data[d].get(k, math.nan))), default=1.0)
    ylim = top * 1.2
    slot = 0.16
    offsets = [(i - (len(keys) - 1) / 2.0) * slot for i in range(len(keys))]
    for key, off in zip(keys, offsets):
        for i, doc in enumerate(docs):
            if base not in data[doc]:
                continue
            t = data[doc].get(key, math.nan)
            if not math.isfinite(t):
                ax.text(i + off, 0.02 * ylim, r"$\times$", ha="center", va="bottom",
                        fontsize=6, color=style.MUTED)
                continue
            h = data[doc][base] / t
            ax.bar(i + off, h, slot * 0.92, **style.kernel_bar(key))
            if key == LABELLED:
                ax.annotate(f"{h:.1f}" + r"$\times$", (i + off, h), xytext=(0, 1),
                            textcoords="offset points", ha="center", va="bottom",
                            fontsize=5, zorder=5,
                            bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.2})
    style.reference_line(ax)
    style.y_grid(ax)
    ax.set_ylim(0, ylim)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=3, integer=True))
    ax.set_ylabel("Speedup")
    ax.tick_params(axis="both", which="both", pad=1.5)   # labels close to the axes
    ax.xaxis.labelpad = 1.5
    ax.yaxis.labelpad = 2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, nargs="+",
                        help="search run folders (later ones override earlier)")
    args = parser.parse_args()
    style.apply()
    runs = args.runs or [r for r in map(newest, RUN_LABELS) if r]
    data, docs = load(runs)
    present = {k for v in data.values() for k in v}

    # One column, two equal panels on a shared size axis (as end_to_end).
    fig, (ax_a, ax_b) = plt.subplots(2, 1, figsize=(style.COLUMN, 2.152), sharex=True,
                                     gridspec_kw={"height_ratios": [1, 1]})
    panel(ax_a, docs, data, *PANEL_A, present)
    ax_a.set_xlabel(f"(a) EMVP speedup over {style.LABEL['CPU_OPT']}", labelpad=1.5)
    style.categorical_x(ax_a)
    ax_a.tick_params(axis="x", labelbottom=False)
    # (b) only where its baseline (PIM_Generic) fits in DPU memory.
    panel(ax_b, docs, data, *PANEL_B, present)
    for i, doc in enumerate(docs):
        if PANEL_B[0] not in data[doc]:
            ax_b.text(i, ax_b.get_ylim()[1] / 2, f"{style.LABEL['PIM_NAIVE']}\nexceeds MRAM", ha="center",
                      va="center", fontsize=5, color=style.MUTED, linespacing=1.1)
    ax_b.set_xticks(range(len(docs)))
    ax_b.set_xticklabels(docs)
    ax_b.set_xlim(-0.5, len(docs) - 0.5)
    style.categorical_x(ax_b)
    ax_b.set_xlabel(f"DEEP1B size (vectors)\n(b) EMVP speedup over {style.LABEL['PIM_NAIVE']}",
                    linespacing=1.35)
    fig.align_ylabels([ax_a, ax_b])
    fig.tight_layout(h_pad=0.3)
    top = max(ax.get_position().y1 for ax in fig.axes)   # legend just above the plots
    fig.legend(handles=style.kernel_patches([k for k in PANEL_A[1] if k in present],
                                            primes=True),
               loc="lower center", bbox_to_anchor=(0.5, top + 0.005), ncol=3,
               frameon=False, fontsize=6.5, handlelength=1.4, columnspacing=1.0,
               borderaxespad=0.1)
    style.save(fig, "kernel_speedup")


if __name__ == "__main__":
    main()
