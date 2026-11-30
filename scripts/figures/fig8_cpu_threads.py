#!/usr/bin/env python3
"""Figure 8: CPU server time against threads, with PIM as reference."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter

import common
from common import CPU_QUERIES, LATENCY_QUERIES, DATA, latest_labelled, read_csv, run_queries

SEARCH = DATA / "search"
DATASETS = ["deep1b-10M", "deep1b-50M"]
THREADS = [1, 4, 16, 64]
CPU_BUILD, CPU_STYLE = "fflas", "fflas"


def cpu_points():
    newest = {}
    for run in sorted(SEARCH.glob("*-cputhreads-t*")):
        threads = int(run.name.rsplit("-t", 1)[1])
        if (
            (run / "server.csv").is_file()
            and run_queries(run) == CPU_QUERIES
            and any(r["backend"] == "cpu" and r["build"] == CPU_BUILD for r in read_csv(run / "server.csv"))
        ):
            newest[threads] = run
    out = {}
    for threads, run in newest.items():
        for row in read_csv(run / "server.csv"):
            if row["backend"] == "cpu" and row["build"] == CPU_BUILD:
                out.setdefault(row["dataset"], {})[threads] = float(row["avg_answer_ms"])
    return out


def main():
    common.apply()
    cpu = cpu_points()
    pim = {
        r["dataset"]: float(r["avg_answer_ms"])
        for r in read_csv(latest_labelled("search", "emvp-comp-q10", queries=LATENCY_QUERIES) / "server.csv")
        if r["backend"] == "pim" and r.get("kernel") == "dpu_gemv_fermat16"
    }

    datasets = [d for d in DATASETS if d in cpu]
    fig, axes = plt.subplots(1, len(datasets), figsize=(common.COLUMN, 1.303), squeeze=False)
    for ax, ds, panel in zip(axes[0], datasets, "abcd"):
        threads = [t for t in THREADS if t in cpu[ds]]
        ax.plot(threads, [cpu[ds][t] / 1e3 for t in threads], zorder=3, **common.kernel_line(CPU_STYLE))
        if ds in pim:
            ax.axhline(pim[ds] / 1e3, color=common.PIM, linewidth=1.0, linestyle=(0, (4, 2)), zorder=2)
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.yaxis.set_major_locator(LogLocator(base=10, subs=(1, 2, 5)))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        ax.yaxis.set_minor_formatter(NullFormatter())
        ax.set_xticks(threads)
        ax.set_xticklabels([str(t) for t in threads])
        ax.xaxis.set_minor_locator(plt.NullLocator())
        common.y_grid(ax)
        ax.set_ylabel("Latency (s)")
        ax.set_xlabel(f"CPU threads\n({panel}) DEEP1B-{ds.split('-')[1]}", linespacing=1.35)
        ax.tick_params(axis="both", which="both", pad=1.5)
        common.tight_labels(ax)
    handles = common.kernel_lines([CPU_STYLE]) + [
        Line2D(
            [], [], color=common.PIM, linewidth=1.0, linestyle=(0, (4, 2)), label=common.LABEL["PIM_FERMAT16"]
        )
    ]
    fig.tight_layout()
    common.legend_above(fig, handles)
    common.save(fig, "figure8")


if __name__ == "__main__":
    main()
