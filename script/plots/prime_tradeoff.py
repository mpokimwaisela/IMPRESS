#!/usr/bin/env python3
"""Figure: PIM EMVP kernels across field primes.

(a) mean Answer time per kernel at each prime on one fixed matrix shape (the
    DEEP1B-10M IVF state by default), each optimised kernel labelled with its
    speedup over PIM_Generic; a kernel appears only at the primes it supports
    (Fermat: 65537; Limb: < 2^24; RNS and Generic: any).
One column, (a) only; the capacity per kernel and prime (DPUs x usable MRAM /
(bytes per element x elements per document)) is capacity_m(), quoted in the
text rather than drawn.

Reads the newest `impress.py run pim-kernels --label primes` (kernels.csv)
or --run <folder>; writes prime_tradeoff.{pdf,png}.
"""
import argparse
import csv
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import style
from common import LATENCY_QUERIES, latest_labelled

KERNEL_OF = {"dpu_gemv_fermat16": "fermat", "dpu_gemv_p24": "limb",
             "dpu_gemv_rns": "rns", "dpu_gemv": "generic"}
ORDER = ["fermat", "limb", "rns", "generic"]
BASE = "generic"
# DEEP1B IVF: encoded elements per document (DEEP1B-50M state: 6.6e9 elements
# for 5e7 documents = 96 dims x 1.1 row padding x 1.25 EMVP expansion).
ELEMS_PER_DOC = 132.0
USABLE_MIB = 60.0   # of 64 MiB MRAM per DPU; the rest holds the query and output
FIG_HEIGHT = 1.329  # inches; gives the 0.687 in axes of the other section 7 panels


def load(path):
    data, primes = {}, []
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            p = int(row["prime"])
            if p not in primes:
                primes.append(p)
            data.setdefault(p, {})[KERNEL_OF[row["kernel"]]] = row
    return sorted(primes), data


def prime_label(p):
    return f"{p}\n" + (r"$2^{16}{+}1$" if p == 65537 else rf"$\approx 2^{{{math.log2(p):.0f}}}$")


def capacity_m(row):
    usable = int(row["dpus"]) * USABLE_MIB * 2**20
    return usable / (float(row["bytes_per_elem"]) * ELEMS_PER_DOC) / 1e6


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, help="pim-kernels run folder")
    args = parser.parse_args()
    style.apply()
    run = args.run or latest_labelled("pim-kernels", "primes", queries=LATENCY_QUERIES)
    primes, data = load(run / "kernels.csv")

    # One column, one panel; axes as tall as the other section 7 panels.
    fig, ax = plt.subplots(figsize=(style.COLUMN, FIG_HEIGHT))
    groups = [[k for k in ORDER if k in data[p]] for p in primes]
    width = 0.16
    pitch = max(len(g) for g in groups) * width + 0.3
    answer = lambda r: float(r["answer_ms_mean"])
    top = 0.0
    for gi, (p, keys) in enumerate(zip(primes, groups)):
        for ki, key in enumerate(keys):   # compact groups: only supported kernels
            x = gi * pitch + (ki - (len(keys) - 1) / 2.0) * width
            h = answer(data[p][key])
            top = max(top, h)
            ax.bar(x, h, width * 0.92, **style.kernel_bar(key))
            if key != BASE and BASE in data[p]:   # speedup over PIM_Generic
                # vertical: neighbouring bars are narrower than the label
                ax.annotate(f"{answer(data[p][BASE]) / h:.1f}" + r"$\times$", (x, h),
                            xytext=(0, 1.5), textcoords="offset points", ha="center",
                            va="bottom", rotation=90, fontsize=5, zorder=5)
    ax.set_xticks([gi * pitch for gi in range(len(primes))])
    ax.set_xticklabels([prime_label(p) for p in primes], linespacing=1.1)
    ax.set_xlim(-pitch / 2, (len(primes) - 0.5) * pitch)
    style.categorical_x(ax)
    style.y_grid(ax)
    ax.set_ylim(0, top * 1.12)
    ax.set_ylabel("EMVP (ms)")
    ax.set_xlabel(r"Prime modulus $p$")
    ax.tick_params(axis="both", which="both", pad=1.5)   # labels close to the axes
    ax.xaxis.labelpad = 1.5
    ax.yaxis.labelpad = 2
    fig.tight_layout()
    top_y = ax.get_position().y1                         # legend just above the plot
    present = {k for d in data.values() for k in d}
    fig.legend(handles=style.kernel_patches([k for k in ORDER if k in present], primes=True),
               loc="lower center", bbox_to_anchor=(0.5, top_y + 0.01), ncol=2,
               frameon=False, fontsize=6.5, handlelength=1.4, columnspacing=1.0,
               borderaxespad=0.1)
    style.save(fig, "prime_tradeoff")


if __name__ == "__main__":
    main()
