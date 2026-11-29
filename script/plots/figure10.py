#!/usr/bin/env python3

import argparse
import csv
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import style
from common import LATENCY_QUERIES, latest_labelled

KERNEL_OF = {
    "dpu_gemv_fermat16": "fermat",
    "dpu_gemv_p24": "limb",
    "dpu_gemv_rns": "rns",
    "dpu_gemv": "generic",
}
DEFAULT_TASKLETS = {"fermat": 12, "limb": 12, "rns": 16, "generic": 16}
ORDER = ["fermat", "limb", "rns", "generic"]
SKIPPED_DPU = 162
FIG_HEIGHT = 1.303
NAME = re.compile(r"^(dpu_gemv(?:_fermat16|_p24|_rns)?)(?:_t(\d+))?$")


def load(run):
    out = {}
    with open(run / "kernels.csv", newline="") as f:
        for row in csv.DictReader(f):
            match = NAME.match(row["kernel"])
            if not match or match.group(1) not in KERNEL_OF or row["correct"] != "yes":
                continue
            key = KERNEL_OF[match.group(1)]
            tasklets = int(match.group(2) or DEFAULT_TASKLETS[key])
            allocated = int(row["dpus"])
            used = allocated - (1 if allocated > SKIPPED_DPU else 0)
            out.setdefault(key, []).append(
                (
                    used,
                    tasklets,
                    float(row["answer_ms_mean"]),
                    float(row["kernel_ms_mean"]),
                )
            )
    return out


def scaling_panel(ax, series, xlabel, panel, xticks):
    lo, hi = min(xticks), max(xticks)
    ax.plot(
        [lo, hi],
        [1.0, hi / lo],
        color="black",
        linewidth=0.8,
        linestyle=(0, (4, 2)),
        zorder=1,
        label="_linear",
    )
    for key in ORDER:
        if key in series:
            xs, ys = zip(*sorted(series[key]))
            ax.plot(xs, ys, zorder=3, **{**style.kernel_line(key), "markersize": 3.5})
    ax.set_xscale("log", base=2)
    ax.set_yscale("log", base=2)
    ax.set_xticks(xticks)
    ax.set_xticklabels([str(t) for t in xticks])
    ys = [2**e for e in range(0, 5) if 2**e <= hi / lo * 1.01]
    ax.set_yticks(ys)
    ax.set_yticklabels([str(y) for y in ys])
    ax.minorticks_off()
    style.y_grid(ax)
    ax.set_ylabel("Speedup")
    ax.set_xlabel(f"{xlabel}\n{panel}", linespacing=1.35)
    ax.tick_params(axis="both", which="both", pad=1.5)
    ax.xaxis.labelpad = 1.5
    ax.yaxis.labelpad = 2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dpus-run", type=Path)
    parser.add_argument("--tasklets-run", type=Path)
    args = parser.parse_args()
    style.apply()
    by_dpus = load(
        args.dpus_run or latest_labelled("pim-kernels", "dpus", queries=LATENCY_QUERIES)
    )
    by_tasklets = load(
        args.tasklets_run
        or latest_labelled("pim-kernels", "tasklets", queries=LATENCY_QUERIES)
    )

    dpu_series, dpu_counts = {}, set()
    for key, rows in by_dpus.items():
        rows = [r for r in rows if r[1] == DEFAULT_TASKLETS[key]]
        base = min(rows)
        dpu_series[key] = [(d, base[2] / a) for d, _, a, _ in rows]
        dpu_counts.update(d for d, *_ in rows)
    tasklet_series, tasklet_counts = {}, set()
    for key, rows in by_tasklets.items():
        full = max(r[0] for r in rows)
        rows = [r for r in rows if r[0] == full]
        one = next((r for r in rows if r[1] == 1), None)
        if one is None:
            continue
        tasklet_series[key] = [(t, one[3] / k) for _, t, _, k in rows]
        tasklet_counts.update(t for _, t, _, _ in rows)

    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(style.COLUMN, FIG_HEIGHT))
    scaling_panel(ax_a, dpu_series, "DPUs", "(a) Inter-DPU scaling", sorted(dpu_counts))
    rows_run = latest_labelled("pim-kernels", "dpus-rows", queries=LATENCY_QUERIES)
    rows = (
        [
            r
            for r in load(rows_run).get("fermat", [])
            if r[1] == DEFAULT_TASKLETS["fermat"]
        ]
        if rows_run
        else []
    )
    if rows:
        base = min(rows)
        xs, ys = zip(*sorted((d, base[2] / a) for d, _, a, _ in rows))
        ax_a.plot(
            xs,
            ys,
            zorder=2,
            **{
                **style.kernel_line("fermat"),
                "markersize": 3.5,
                "markerfacecolor": "white",
                "linestyle": (0, (1, 1)),
            },
        )
        tip = ((xs[-2] * xs[-1]) ** 0.5, (ys[-2] * ys[-1]) ** 0.5)
        ax_a.annotate(
            "Row split",
            tip,
            xytext=(xs[-1] * 0.97, ys[-1] / 1.6),
            ha="right",
            va="top",
            fontsize=5.5,
            color=style.PIM,
            arrowprops={
                "arrowstyle": "-|>",
                "color": style.PIM,
                "linewidth": 0.5,
                "mutation_scale": 4,
                "shrinkA": 1,
                "shrinkB": 1.5,
            },
        )
    scaling_panel(
        ax_b,
        tasklet_series,
        "Tasklets per DPU",
        "(b) Intra-DPU scaling",
        sorted(tasklet_counts),
    )
    keys = [k for k in ORDER if k in dpu_series or k in tasklet_series]
    from matplotlib.lines import Line2D

    handles = style.kernel_lines(keys)
    for h in handles:
        h.set_markersize(3.5)
    handles.append(
        Line2D(
            [], [], color="black", linewidth=0.8, linestyle=(0, (4, 2)), label="Linear"
        )
    )
    fig.tight_layout(w_pad=0.8)
    top = max(ax.get_position().y1 for ax in fig.axes)
    fig.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(0.5, top + 0.01),
        ncol=len(handles),
        frameon=False,
        fontsize=6,
        handlelength=1.8,
        columnspacing=0.7,
        handletextpad=0.4,
        borderaxespad=0.1,
    )
    style.save(fig, "figure10")


if __name__ == "__main__":
    main()
