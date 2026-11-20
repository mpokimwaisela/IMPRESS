#!/usr/bin/env python3
"""Figure: throughput under concurrent queries on DEEP1B-10M, IMPRESS on PIM
(PIM_Fermat) and on CPU (CPU_FFLAS), against the number of concurrent clients N
(closed loop, no network emulation, no batching):
  (a) queries per second, completions in the measured window / its length;
  (b) median latency per query (send to response, queueing included).

Reads throughput.csv of every `impress.py run throughput` run (later runs
override earlier ones per backend, dataset and N), or --runs <folders>.
One column, two panels side by side (as cpu_thread_scaling). Writes
throughput.{pdf,png}.
"""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter

import style
from common import RESULTS as ALL_RESULTS, ROOT

RESULTS = ALL_RESULTS / "throughput"
DATASET = "deep1b-10M"
SERIES = [("pim", "fermat"), ("cpu", "fflas")]   # backend -> style.KERNEL key


def load(runs):
    """{backend: {N: row}}; later runs override earlier ones."""
    data = {}
    for run in runs:
        path = run / "throughput.csv"
        if not path.is_file():
            continue
        with open(path, newline="") as f:
            for r in csv.DictReader(f):
                if r["dataset"] == DATASET and int(r["mismatches"]) == 0:
                    data.setdefault(r["backend"], {})[int(r["concurrency"])] = r
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, nargs="+", help="throughput run folders")
    args = parser.parse_args()
    style.apply()
    data = load(args.runs or sorted(RESULTS.glob("*Z-*")))
    series = [(b, k) for b, k in SERIES if b in data]
    if not series:
        raise SystemExit(f"no throughput runs for {DATASET} in {RESULTS}")
    levels = sorted({n for b, _ in series for n in data[b]})

    fig, (ax_q, ax_l) = plt.subplots(1, 2, figsize=(style.COLUMN, 1.303))
    for backend, key in series:
        ns = sorted(data[backend])
        qps = [float(data[backend][n]["qps"]) for n in ns]
        ax_q.plot(ns, qps, zorder=3, **style.kernel_line(key))
        ax_l.plot(ns, [float(data[backend][n]["latency_p50_ms"]) / 1e3 for n in ns],
                  zorder=3, **style.kernel_line(key))

    for ax, panel, label in ((ax_q, "a", "Queries/s"), (ax_l, "b", "Latency (s)")):
        ax.set_xscale("log", base=2)
        ax.set_xticks(levels)
        ax.set_xticklabels([str(n) for n in levels])
        ax.xaxis.set_minor_locator(plt.NullLocator())
        style.y_grid(ax)
        ax.set_ylabel(label)
        title = "Throughput" if panel == "a" else "Median latency"
        ax.set_xlabel(f"Concurrent clients\n({panel}) {title}", linespacing=1.35)
        ax.tick_params(axis="both", which="both", pad=1.5)   # labels close to the axes
        ax.xaxis.labelpad = 1.5
        ax.yaxis.labelpad = 2
    ax_q.set_ylim(0, max(float(r["qps"]) for b, _ in series for r in data[b].values()) * 1.25)
    ax_l.set_yscale("log")
    ax_l.set_ylim(0.1, 6)
    ax_l.yaxis.set_major_locator(LogLocator(base=10, subs=(1, 2, 5)))
    ax_l.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax_l.yaxis.set_minor_formatter(NullFormatter())

    fig.tight_layout()
    top = max(ax.get_position().y1 for ax in fig.axes)   # legend just above the plots
    handles = style.kernel_lines([k for _, k in series])
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, top + 0.01),
               ncol=len(handles), frameon=False, borderaxespad=0.1)
    style.save(fig, "throughput")


if __name__ == "__main__":
    main()
