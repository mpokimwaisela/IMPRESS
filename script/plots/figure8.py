#!/usr/bin/env python3
import argparse
import csv
import json
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter

import style
from common import CPU_QUERIES, LATENCY_QUERIES, DATA, ROOT, latest_labelled, run_queries

SEARCH = DATA / "search"
DATASETS = ["deep1b-10M", "deep1b-50M"]
THREADS = [1, 4, 16, 64]
CPU_BUILD, CPU_STYLE = "fflas", "fflas"


def server_rows(run):
    with open(run / "server.csv", newline="") as f:
        return list(csv.DictReader(f))


def cpu_points():
    newest = {}
    for run in sorted(SEARCH.glob("*-cputhreads-t*")):
        threads = int(run.name.rsplit("-t", 1)[1])
        if (run / "server.csv").is_file() and run_queries(run) == CPU_QUERIES and any(
                r["backend"] == "cpu" and r["build"] == CPU_BUILD for r in server_rows(run)):
            newest[threads] = run
    out = {}
    for threads, run in newest.items():
        for row in server_rows(run):
            if row["backend"] == "cpu" and row["build"] == CPU_BUILD:
                out.setdefault(row["dataset"], {})[threads] = float(row["avg_answer_ms"])
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pim-run", type=Path)
    args = parser.parse_args()
    style.apply()
    cpu = cpu_points()
    pim = {r["dataset"]: float(r["avg_answer_ms"])
           for r in server_rows(args.pim_run or latest_labelled("search", "emvp-comp-q10", queries=LATENCY_QUERIES))
           if r["backend"] == "pim" and r.get("kernel") == "dpu_gemv_fermat16"}

    datasets = [d for d in DATASETS if d in cpu]
    fig, axes = plt.subplots(1, len(datasets), figsize=(style.COLUMN, 1.303), squeeze=False)
    for ax, ds, panel in zip(axes[0], datasets, "abcd"):
        threads = [t for t in THREADS if t in cpu[ds]]
        ax.plot(threads, [cpu[ds][t] / 1e3 for t in threads], zorder=3,
                **style.kernel_line(CPU_STYLE))
        if ds in pim:
            ax.axhline(pim[ds] / 1e3, color=style.PIM, linewidth=1.0, linestyle=(0, (4, 2)), zorder=2)
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.yaxis.set_major_locator(LogLocator(base=10, subs=(1, 2, 5)))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        ax.yaxis.set_minor_formatter(NullFormatter())
        ax.set_xticks(threads)
        ax.set_xticklabels([str(t) for t in threads])
        ax.xaxis.set_minor_locator(plt.NullLocator())
        style.y_grid(ax)
        ax.set_ylabel("Latency (s)")
        ax.set_xlabel(f"CPU threads\n({panel}) DEEP1B-{ds.split('-')[1]}", linespacing=1.35)
        ax.tick_params(axis="both", which="both", pad=1.5)
        ax.xaxis.labelpad = 1.5
        ax.yaxis.labelpad = 2
    handles = style.kernel_lines([CPU_STYLE]) + [
        Line2D([], [], color=style.PIM, linewidth=1.0, linestyle=(0, (4, 2)),
               label=style.LABEL['PIM_FERMAT16'])]
    fig.tight_layout()
    top = max(ax.get_position().y1 for ax in fig.axes)
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, top + 0.01),
               ncol=len(handles), frameon=False, borderaxespad=0.1)
    style.save(fig, "figure8")


if __name__ == "__main__":
    main()
