#!/usr/bin/env python3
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

from common import CPU_QUERIES, LATENCY_QUERIES, DATA, ROOT, latest_labelled, run_queries, timed_row

SEARCH = DATA / "search"
RUN_LABELS = [
    "emvp-comp-q10",
    "emvp-comp-q10-rns",
    "e2e-p65537-pim",
    "e2e-p65537-cpu",
]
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
LABELLED = {"fermat", "limb", "rns"}
SLOT = 0.16
PRIME_KERNEL_OF = {"dpu_gemv_fermat16": "fermat", "dpu_gemv_p24": "limb",
                   "dpu_gemv_rns": "rns", "dpu_gemv": "generic", "cpu_fflas": "fflas"}
ELEMS_PER_DOC = 132.0
USABLE_MIB = 60.0


def newest(label):
    runs = [r for r in sorted(SEARCH.glob(f"*Z-{label}"))
            if run_queries(r) in (LATENCY_QUERIES, CPU_QUERIES)]
    return runs[-1] if runs else None


def load(run_dirs):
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
    return dpus * USABLE_MIB * 2**20 / (bytes_per_elem * ELEMS_PER_DOC) / 1e6


def bar(ax, x, h, key):
    ax.bar(x, h, SLOT * 0.92, **style.kernel_bar(key))
    if key in LABELLED:
        ax.annotate(f"{h:.1f}", (x, h), xytext=(0, 1),
                    textcoords="offset points", ha="center", va="bottom",
                    fontsize=4.8, zorder=5,
                    bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.1})


def panel_sizes(ax, docs, data, present):
    keys = [k for k in KERNELS if k in present]
    top = max((data[d][BASE] / data[d][k] for d in docs if BASE in data[d]
               for k in keys if math.isfinite(data[d].get(k, math.nan))), default=1.0)
    ylim = top * 1.2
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
    ax.tick_params(axis="both", which="both", pad=1.5)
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

    fig, (ax_a, ax_b) = plt.subplots(2, 1, figsize=(style.COLUMN, 2.6),
                                     gridspec_kw={"height_ratios": [1, 1]})
    panel_sizes(ax_a, docs, data, present)
    ax_a.set_xlabel("Dataset size\n(a) Speedup vs dataset size",
                    linespacing=1.35)
    panel_primes(ax_b, primes, pdata)
    ax_b.set_xlabel("Modulus $p$\n(b) Speedup vs modulus",
                    linespacing=1.35)
    fig.align_ylabels([ax_a, ax_b])
    fig.tight_layout(h_pad=0.4)
    top = max(ax.get_position().y1 for ax in fig.axes)
    pos = ax_a.get_position()
    handles = style.kernel_patches([k for k in KERNELS if k in present])
    handles.append(Line2D([], [], color="black", linewidth=0.8, linestyle=(0, (4, 2)),
                          label=style.kernel_label(BASE) + r" = 1$\times$"))
    fig.legend(handles=handles, loc="lower center",
               bbox_to_anchor=((pos.x0 + pos.x1) / 2, top + 0.005), ncol=len(handles),
               frameon=False, fontsize=6.5, handlelength=1.2, handletextpad=0.4,
               columnspacing=0.8, borderaxespad=0.1)
    style.save(fig, "figure9")


if __name__ == "__main__":
    main()
