#!/usr/bin/env python3
"""Figure: speedup of the PIM EMVP kernels over CPU_FFLAS (the dashed 1x line),
mean Answer time per query:
  (a) by DEEP1B size: IVF states at p = 65537, server-side Answer of the search
      runs; a kernel whose matrix does not fit in DPU memory is marked x;
  (b) by prime modulus, on the DEEP1B-10M matrix shape (`run pim-kernels
      --label primes --cpu`: random field elements, every result checked);
      a kernel appears only at the primes it supports (Fermat: 65537; Limb:
      < 2^24; RNS, Generic: any). CPU_FFLAS uses Modular<double> for
      p <= 2^26.5 and FFLAS's Modular<int64_t> above.
One column, two equal panels, one legend on top.

(a) reads server.csv of the newest search run with each label in RUN_LABELS (later
labels override earlier ones), or --runs <folders>. CPU_FFLAS and PIM_Fermat come
from the end-to-end runs (e2e-p65537-cpu/-pim), so this figure and end_to_end
share their EMVP times; a run's rows for its networks (fast, slow) are
averaged (the server Answer does not depend on the network). CPU rows come from
CPU_QUERIES-query runs only, PIM rows from LATENCY_QUERIES-query runs.
(b) reads kernels.csv of the newest pim-kernels run labelled primes, or
--primes-run <folder>. Writes kernel_speedup.{pdf,png}.
Run variants: CPU backend in the fflas build (the server converts the payload
to double once; each Answer is fflas fgemv; 32 threads, numactl --interleave=all,
the `run search` defaults); CPU rows from other builds are ignored. PIM kernels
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
from matplotlib.lines import Line2D

from common import CPU_QUERIES, LATENCY_QUERIES, ROOT, latest_labelled, run_queries, timed_row

SEARCH = ROOT / "benchmarks" / "results" / "search"
RUN_LABELS = [
    "emvp-comp-q10",              # PIM Generic, Limb (1M-50M)
    "emvp-comp-q10-rns",          # PIM RNS (1M-20M; 50M exceeds MRAM)
    "e2e-p65537-pim",             # PIM Fermat (1M-100M), as in end_to_end
    "e2e-p65537-cpu",             # CPU FFLAS (1M-100M), as in end_to_end
]
# server.csv (backend, kernel) -> style.KERNEL key; CPU rows only from CPU_BUILD.
KERNEL_OF = {
    ("cpu", ""): "fflas",
    ("pim", "dpu_gemv"): "generic",
    ("pim", "dpu_gemv_fermat16"): "fermat",
    ("pim", "dpu_gemv_p24"): "limb",
    ("pim", "dpu_gemv_rns"): "rns",
}
CPU_BUILD = "fflas"
BASE = "fflas"
KERNELS = ["fermat", "limb", "rns", "generic"]
LABELLED = {"fermat", "limb", "rns"}   # bars that carry their speedup value
SLOT = 0.16                            # bar slot width (groups at x = 0, 1, ...)
# pim-kernels kernels.csv kernel -> style.KERNEL key, for (b)
PRIME_KERNEL_OF = {"dpu_gemv_fermat16": "fermat", "dpu_gemv_p24": "limb",
                   "dpu_gemv_rns": "rns", "dpu_gemv": "generic", "cpu_fflas": "fflas"}
# For the text: documents a kernel can hold at a prime = DPUs x usable MRAM /
# (bytes per element x encoded elements per DEEP1B document: 96 dims x 1.1 row
# padding x 1.25 EMVP expansion), see capacity_m().
ELEMS_PER_DOC = 132.0
USABLE_MIB = 60.0   # of 64 MiB MRAM per DPU; the rest holds the query and output


def newest(label):
    runs = [r for r in sorted(SEARCH.glob(f"*Z-{label}"))
            if run_queries(r) in (LATENCY_QUERIES, CPU_QUERIES)]
    return runs[-1] if runs else None


def load(run_dirs):
    """({doc label: {kernel: mean Answer ms}}, doc labels sorted by size).
    Within a run, the rows of one (dataset, kernel) are averaged (one per network)."""
    docs, data = {}, {}
    for run in run_dirs:
        times = {}
        with open(run / "server.csv", newline="") as f:
            for row in csv.DictReader(f):
                key = KERNEL_OF.get((row["backend"], row.get("kernel") or ""))
                if row["backend"] == "cpu" and (row.get("build") or "default") != CPU_BUILD:
                    continue
                if key is None or not timed_row(run, row["backend"]):
                    continue
                doc = row["dataset"].rsplit("-", 1)[-1]
                docs[float(doc.rstrip("M"))] = doc
                times.setdefault((doc, key), []).append(float(row["avg_answer_ms"]))
        for (doc, key), ms in times.items():
            data.setdefault(doc, {})[key] = sum(ms) / len(ms)
    return data, [d for _, d in sorted(docs.items())]


def load_primes(path):
    """({prime: {kernel: mean Answer ms}}, primes sorted) from a pim-kernels kernels.csv."""
    data = {}
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            key = PRIME_KERNEL_OF.get(row["kernel"])
            if key:
                data.setdefault(int(row["prime"]), {})[key] = float(row["answer_ms_mean"])
    return data, sorted(data)


def prime_label(p):
    return f"{p}\n" + (r"$2^{16}{+}1$" if p == 65537 else rf"$\approx 2^{{{math.log2(p):.0f}}}$")


def capacity_m(dpus, bytes_per_elem):
    """Millions of DEEP1B documents that fit in `dpus` DPUs' MRAM (for the text)."""
    return dpus * USABLE_MIB * 2**20 / (bytes_per_elem * ELEMS_PER_DOC) / 1e6


def bar(ax, x, h, key):
    ax.bar(x, h, SLOT * 0.92, **style.kernel_bar(key))
    if key in LABELLED:
        # No "x" suffix (the axis is the speedup): narrow enough that
        # neighbouring bars' labels do not touch.
        ax.annotate(f"{h:.1f}", (x, h), xytext=(0, 1),
                    textcoords="offset points", ha="center", va="bottom",
                    fontsize=4.8, zorder=5,
                    bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.1})


def panel_sizes(ax, docs, data, present):
    """(a) Grouped speedup bars over CPU_FFLAS, one group per DEEP1B size at
    x = 0, 1, ...; a kernel whose matrix exceeds MRAM gets a small x at its slot."""
    keys = [k for k in KERNELS if k in present]
    top = max((data[d][BASE] / data[d][k] for d in docs if BASE in data[d]
               for k in keys if math.isfinite(data[d].get(k, math.nan))), default=1.0)
    ylim = top * 1.2   # room for the labels
    offsets = [(i - (len(keys) - 1) / 2.0) * SLOT for i in range(len(keys))]
    for key, off in zip(keys, offsets):
        for i, doc in enumerate(docs):
            if BASE not in data[doc]:
                continue
            t = data[doc].get(key, math.nan)
            if not math.isfinite(t):
                ax.text(i + off, 0.02 * ylim, r"$\times$", ha="center", va="bottom",
                        fontsize=6, color=style.MUTED)
                continue
            bar(ax, i + off, data[doc][BASE] / t, key)
    ax.set_xticks(range(len(docs)))
    ax.set_xticklabels(docs)
    ax.set_xlim(-0.5, len(docs) - 0.5)
    finish(ax, ylim)


def panel_primes(ax, primes, data):
    """(b) Speedup bars over CPU_FFLAS per prime; compact groups (only the
    kernels that support the prime), same bar width as (a)."""
    primes = [p for p in primes if BASE in data[p]]
    top = 1.0
    for i, p in enumerate(primes):
        keys = [k for k in KERNELS if k in data[p]]
        for j, key in enumerate(keys):
            h = data[p][BASE] / data[p][key]
            top = max(top, h)
            bar(ax, i + (j - (len(keys) - 1) / 2.0) * SLOT, h, key)
    ax.set_xticks(range(len(primes)))
    ax.set_xticklabels([prime_label(p) for p in primes], linespacing=1.1)
    ax.set_xlim(-0.5, len(primes) - 0.5)
    finish(ax, top * 1.2)


def finish(ax, ylim):
    style.categorical_x(ax)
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
                        help="(a): search run folders (later ones override earlier)")
    parser.add_argument("--primes-run", type=Path, help="(b): pim-kernels run folder")
    args = parser.parse_args()
    style.apply()
    runs = args.runs or [r for r in map(newest, RUN_LABELS) if r]
    data, docs = load(runs)
    prime_run = args.primes_run or latest_labelled("pim-kernels", "primes",
                                                   queries=LATENCY_QUERIES)
    pdata, primes = load_primes(prime_run / "kernels.csv")
    if not any(BASE in pdata[p] for p in primes):
        raise SystemExit(f"{prime_run}: no CPU_FFLAS rows; run `pim-kernels --label primes --cpu`")
    present = {k for v in list(data.values()) + list(pdata.values()) for k in v}

    # One column, two equal panels (as end_to_end), each with its own x axis.
    fig, (ax_a, ax_b) = plt.subplots(2, 1, figsize=(style.COLUMN, 2.6),
                                     gridspec_kw={"height_ratios": [1, 1]})
    panel_sizes(ax_a, docs, data, present)
    ax_a.set_xlabel("DEEP1B size (vectors)\n(a) EMVP speedup by DEEP1B size",
                    linespacing=1.35)
    panel_primes(ax_b, primes, pdata)
    ax_b.set_xlabel("Modulus $p$\n(b) EMVP speedup by modulus",
                    linespacing=1.35)
    fig.align_ylabels([ax_a, ax_b])
    fig.tight_layout(h_pad=0.4)
    top = max(ax.get_position().y1 for ax in fig.axes)   # legend just above the plots
    pos = ax_a.get_position()                            # one row, centred over the axes
    handles = style.kernel_patches([k for k in KERNELS if k in present])
    handles.append(Line2D([], [], color="black", linewidth=0.8, linestyle=(0, (4, 2)),
                          label=style.kernel_label(BASE) + r" = 1$\times$"))
    fig.legend(handles=handles, loc="lower center",
               bbox_to_anchor=((pos.x0 + pos.x1) / 2, top + 0.005), ncol=len(handles),
               frameon=False, fontsize=6.5, handlelength=1.2, handletextpad=0.4,
               columnspacing=0.8, borderaxespad=0.1)
    style.save(fig, "kernel_speedup")


if __name__ == "__main__":
    main()
