#!/usr/bin/env python3
"""Plot QPS over CPU/PIM concurrency and logical database size."""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import statistics
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm, TwoSlopeNorm


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = REPO_ROOT / "benchmarks" / "emvp_db_scaling"
DEFAULT_OUTPUT = REPO_ROOT / "benchmarks" / "plots" / "emvp_db_scaling"
DB_FILE_RE = re.compile(r"db_(\d+)_gib\.(?:json|csv)$")

SERIES = {
    "cpu": {"label": "CPU", "color": "#2166ac", "marker": "o", "ls": "-"},
    "serialized": {
        "label": "PIM serialized",
        "color": "#d95f02",
        "marker": "s",
        "ls": "--",
    },
    "pipeline": {
        "label": "PIM pipelined",
        "color": "#1b9e77",
        "marker": "D",
        "ls": "-.",
    },
}


def configure_matplotlib() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Liberation Serif", "DejaVu Serif"],
            "mathtext.fontset": "cm",
            "font.size": 10.5,
            "axes.titlesize": 11.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 11,
            "legend.fontsize": 9.5,
            "axes.linewidth": 1.1,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def db_size_from_path(path: Path) -> int:
    match = DB_FILE_RE.search(path.name)
    if not match:
        raise ValueError(f"Cannot infer DB size from {path}")
    return int(match.group(1))


def load_cpu_file(path: Path) -> dict[int, tuple[float, float]]:
    rows = json.loads(path.read_text())["benchmarks"]
    means = {
        int(row["threads"]): float(row["items_per_second"])
        for row in rows
        if row.get("aggregate_name") == "mean"
    }
    stddevs = {
        int(row["threads"]): float(row["items_per_second"])
        for row in rows
        if row.get("aggregate_name") == "stddev"
    }
    if not means:
        raise ValueError(f"No aggregate means in {path}")
    return {c: (qps, stddevs.get(c, 0.0)) for c, qps in means.items()}


def load_pim_file(path: Path) -> dict[str, dict[int, tuple[float, float]]]:
    grouped: dict[tuple[str, int], list[float]] = defaultdict(list)
    with path.open(newline="") as input_file:
        for row in csv.DictReader(input_file):
            grouped[(row["mode"], int(row["concurrency"]))].append(
                float(row["qps"])
            )
    result: dict[str, dict[int, tuple[float, float]]] = defaultdict(dict)
    for (mode, concurrency), values in grouped.items():
        stddev = statistics.stdev(values) if len(values) > 1 else 0.0
        result[mode][concurrency] = (statistics.mean(values), stddev)
    return dict(result)


def load_results(input_dir: Path):
    cpu = {
        db_size_from_path(path): load_cpu_file(path)
        for path in sorted((input_dir / "cpu").glob("db_*_gib.json"))
    }
    pim = {
        db_size_from_path(path): load_pim_file(path)
        for path in sorted((input_dir / "pim").glob("db_*_gib.csv"))
    }
    db_sizes = sorted(set(cpu) & set(pim))
    if not db_sizes:
        raise ValueError(f"No matching CPU and PIM result files under {input_dir}")
    for db_size in db_sizes:
        expected = set(cpu[db_size])
        for mode in ("serialized", "pipeline"):
            if mode not in pim[db_size] or set(pim[db_size][mode]) != expected:
                raise ValueError(
                    f"DB {db_size} GiB has mismatched CPU/{mode} concurrency points"
                )
    return db_sizes, cpu, pim


def save_figure(fig: plt.Figure, output_dir: Path, stem: str) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    for extension in ("png", "pdf"):
        path = output_dir / f"{stem}.{extension}"
        fig.savefig(path, dpi=360, bbox_inches="tight")
        print(f"Saved: {path}")
    plt.close(fig)


def plot_facets(db_sizes, cpu, pim, output_dir: Path) -> None:
    columns = min(3, len(db_sizes))
    rows = math.ceil(len(db_sizes) / columns)
    fig, axes = plt.subplots(
        rows, columns, figsize=(4.0 * columns, 3.15 * rows), squeeze=False,
        sharex=True, sharey=True
    )
    flat_axes = axes.ravel()
    all_qps = []
    for db_size in db_sizes:
        all_qps.extend(v[0] for v in cpu[db_size].values())
        for mode in ("serialized", "pipeline"):
            all_qps.extend(v[0] for v in pim[db_size][mode].values())

    for ax, db_size in zip(flat_axes, db_sizes):
        datasets = {
            "cpu": cpu[db_size],
            "serialized": pim[db_size]["serialized"],
            "pipeline": pim[db_size]["pipeline"],
        }
        for name, values in datasets.items():
            concurrency = np.array(sorted(values))
            mean = np.array([values[int(c)][0] for c in concurrency])
            stddev = np.array([values[int(c)][1] for c in concurrency])
            style = SERIES[name]
            lower = np.maximum(mean - stddev, np.finfo(float).tiny)
            ax.fill_between(
                concurrency, lower, mean + stddev,
                color=style["color"], alpha=0.12, linewidth=0
            )
            ax.plot(
                concurrency, mean, label=style["label"],
                color=style["color"], marker=style["marker"],
                linestyle=style["ls"], linewidth=2, markersize=4.5,
                markeredgecolor="white", markeredgewidth=0.5
            )
        ax.set_title(f"{db_size} GiB logical DB")
        ax.grid(True, which="both", linestyle="--", alpha=0.3)
        ax.set_axisbelow(True)
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")

    for ax in flat_axes[len(db_sizes):]:
        ax.set_visible(False)
    concurrency = sorted(cpu[db_sizes[0]])
    for row_axes in axes:
        row_axes[0].set_ylabel("Aggregate QPS (log scale)")
    for ax in flat_axes[max(0, (rows - 1) * columns):]:
        if ax.get_visible():
            ax.set_xlabel("Concurrent queries")
    for ax in flat_axes[:len(db_sizes)]:
        ax.set_xticks(concurrency)
        ax.set_xticklabels([str(c) for c in concurrency])
    handles, labels = flat_axes[0].get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.01),
        frameon=False, ncol=3
    )
    fig.suptitle("EMVP throughput across concurrency and database size", y=1.055)
    fig.tight_layout(rect=(0, 0, 1, 0.98))
    save_figure(fig, output_dir, "qps_vs_concurrency_by_db")


def qps_matrix(db_sizes, concurrency, cpu, pim, mode):
    matrix = np.empty((len(db_sizes), len(concurrency)), dtype=float)
    for row, db_size in enumerate(db_sizes):
        values = cpu[db_size] if mode == "cpu" else pim[db_size][mode]
        matrix[row] = [values[c][0] for c in concurrency]
    return matrix


def heatmap_ticks(ax, db_sizes, concurrency) -> None:
    ax.set_xticks(np.arange(len(concurrency)))
    ax.set_xticklabels(concurrency)
    ax.set_yticks(np.arange(len(db_sizes)))
    ax.set_yticklabels(db_sizes)
    ax.set_xlabel("Concurrent queries")


def annotate_heatmap(ax, matrix, fmt) -> None:
    threshold = (np.nanmin(matrix) + np.nanmax(matrix)) / 2
    for row in range(matrix.shape[0]):
        for column in range(matrix.shape[1]):
            value = matrix[row, column]
            ax.text(
                column, row, fmt(value), ha="center", va="center",
                fontsize=7.2, color="white" if value < threshold else "black"
            )


def plot_qps_heatmaps(db_sizes, cpu, pim, output_dir: Path) -> None:
    concurrency = sorted(cpu[db_sizes[0]])
    matrices = [
        qps_matrix(db_sizes, concurrency, cpu, pim, mode)
        for mode in ("cpu", "serialized", "pipeline")
    ]
    positive = np.concatenate([matrix.ravel() for matrix in matrices])
    norm = LogNorm(vmin=positive.min(), vmax=positive.max())
    fig = plt.figure(figsize=(12.8, 3.6))
    grid = fig.add_gridspec(
        1, 4, width_ratios=(1, 1, 1, 0.055),
        left=0.07, right=0.94, bottom=0.17, top=0.82, wspace=0.14
    )
    axes = [fig.add_subplot(grid[0, index]) for index in range(3)]
    colorbar_axis = fig.add_subplot(grid[0, 3])
    image = None
    for ax, matrix, mode in zip(axes, matrices, ("cpu", "serialized", "pipeline")):
        image = ax.imshow(matrix, aspect="auto", cmap="viridis", norm=norm)
        ax.set_title(SERIES[mode]["label"])
        heatmap_ticks(ax, db_sizes, concurrency)
        annotate_heatmap(ax, matrix, lambda value: f"{value:.1f}")
    axes[0].set_ylabel("Logical DB size (GiB)")
    colorbar = fig.colorbar(image, cax=colorbar_axis)
    colorbar.set_label("Aggregate QPS (shared log color scale)")
    fig.suptitle("EMVP throughput surface", y=0.97, fontweight="bold")
    save_figure(fig, output_dir, "qps_heatmaps")


def plot_speedup_heatmaps(db_sizes, cpu, pim, output_dir: Path) -> None:
    concurrency = sorted(cpu[db_sizes[0]])
    cpu_matrix = qps_matrix(db_sizes, concurrency, cpu, pim, "cpu")
    ratios = [
        qps_matrix(db_sizes, concurrency, cpu, pim, mode) / cpu_matrix
        for mode in ("serialized", "pipeline")
    ]
    log_ratios = [np.log2(ratio) for ratio in ratios]
    bound = max(abs(matrix).max() for matrix in log_ratios)
    norm = TwoSlopeNorm(vmin=-bound, vcenter=0.0, vmax=bound)
    fig = plt.figure(figsize=(9.7, 3.65))
    grid = fig.add_gridspec(
        1, 3, width_ratios=(1, 1, 0.055),
        left=0.095, right=0.92, bottom=0.17, top=0.82, wspace=0.14
    )
    axes = [fig.add_subplot(grid[0, index]) for index in range(2)]
    colorbar_axis = fig.add_subplot(grid[0, 2])
    image = None
    for ax, ratio, log_ratio, mode in zip(
        axes, ratios, log_ratios, ("serialized", "pipeline")
    ):
        image = ax.imshow(log_ratio, aspect="auto", cmap="RdBu_r", norm=norm)
        ax.set_title(f"{SERIES[mode]['label']} / CPU")
        heatmap_ticks(ax, db_sizes, concurrency)
        for row in range(ratio.shape[0]):
            for column in range(ratio.shape[1]):
                value = ratio[row, column]
                ax.text(
                    column, row, f"{value:.2f}×", ha="center", va="center",
                    fontsize=7.5,
                    color="white" if abs(log_ratio[row, column]) > bound * 0.55 else "black"
                )
    axes[0].set_ylabel("Logical DB size (GiB)")
    colorbar = fig.colorbar(image, cax=colorbar_axis)
    ticks = np.linspace(-bound, bound, 5)
    colorbar.set_ticks(ticks)
    colorbar.set_ticklabels([f"{2 ** tick:.2f}×" for tick in ticks])
    colorbar.set_label("PIM/CPU QPS; 1× is the crossover")
    fig.suptitle("PIM throughput advantage over CPU", y=0.97, fontweight="bold")
    save_figure(fig, output_dir, "pim_over_cpu_qps")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    configure_matplotlib()
    db_sizes, cpu, pim = load_results(args.input_dir)
    plot_facets(db_sizes, cpu, pim, args.output_dir)
    plot_qps_heatmaps(db_sizes, cpu, pim, args.output_dir)
    plot_speedup_heatmaps(db_sizes, cpu, pim, args.output_dir)


if __name__ == "__main__":
    main()
