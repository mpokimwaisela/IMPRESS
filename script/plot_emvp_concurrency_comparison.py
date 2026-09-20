#!/usr/bin/env python3
"""Plot CPU, serialized-PIM, and pipelined-PIM concurrency results."""

from __future__ import annotations

import argparse
import csv
import json
import statistics
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CPU = REPO_ROOT / "benchmarks" / "emvp" / "concurrency.json"
DEFAULT_PIM = REPO_ROOT / "benchmarks" / "pim_concurrency" / "results.csv"
DEFAULT_OUTPUT = REPO_ROOT / "benchmarks" / "plots"

SERIES = {
    "cpu": {
        "label": "CPU",
        "color": "#2166ac",
        "marker": "o",
        "linestyle": "-",
    },
    "serialized": {
        "label": "PIM serialized",
        "color": "#d95f02",
        "marker": "s",
        "linestyle": "--",
    },
    "pipeline": {
        "label": "PIM pipelined",
        "color": "#1b9e77",
        "marker": "D",
        "linestyle": "-.",
    },
}


def configure_matplotlib() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Liberation Serif", "DejaVu Serif"],
            "mathtext.fontset": "cm",
            "font.size": 11,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "axes.labelsize": 11,
            "legend.fontsize": 10,
            "axes.linewidth": 1.2,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def load_cpu(path: Path) -> dict[int, dict[str, float]]:
    rows = json.loads(path.read_text())["benchmarks"]
    means = {
        int(row["threads"]): row
        for row in rows
        if row.get("aggregate_name") == "mean"
    }
    stddevs = {
        int(row["threads"]): row
        for row in rows
        if row.get("aggregate_name") == "stddev"
    }
    return {
        concurrency: {
            "qps": float(row["items_per_second"]),
            "qps_std": float(stddevs[concurrency]["items_per_second"]),
            "latency": float(row["mean_query_ms"]),
            "latency_std": float(stddevs[concurrency]["mean_query_ms"]),
        }
        for concurrency, row in means.items()
    }


def load_pim(path: Path) -> dict[str, dict[int, dict[str, float]]]:
    grouped: dict[tuple[str, int], list[dict[str, str]]] = defaultdict(list)
    with path.open(newline="") as input_file:
        for row in csv.DictReader(input_file):
            grouped[(row["mode"], int(row["concurrency"]))].append(row)

    result: dict[str, dict[int, dict[str, float]]] = defaultdict(dict)
    for (mode, concurrency), rows in grouped.items():
        qps = [float(row["qps"]) for row in rows]
        latency = [float(row["mean_ms"]) for row in rows]
        result[mode][concurrency] = {
            "qps": statistics.mean(qps),
            "qps_std": statistics.stdev(qps) if len(qps) > 1 else 0.0,
            "latency": statistics.mean(latency),
            "latency_std": (
                statistics.stdev(latency) if len(latency) > 1 else 0.0
            ),
        }
    return dict(result)


def arrays(data: dict[int, dict[str, float]], key: str) -> tuple[np.ndarray, ...]:
    concurrency = np.array(sorted(data), dtype=float)
    mean = np.array([data[int(c)][key] for c in concurrency], dtype=float)
    stddev = np.array(
        [data[int(c)][f"{key}_std"] for c in concurrency], dtype=float
    )
    return concurrency, mean, stddev


def draw_series(ax: plt.Axes, name: str, data: dict[int, dict[str, float]],
                key: str) -> None:
    style = SERIES[name]
    x, mean, stddev = arrays(data, key)
    ax.fill_between(x, mean - stddev, mean + stddev,
                    color=style["color"], alpha=0.12, linewidth=0)
    ax.plot(
        x,
        mean,
        label=style["label"],
        color=style["color"],
        marker=style["marker"],
        linestyle=style["linestyle"],
        linewidth=2.2,
        markersize=4.5,
        markevery=4,
        markeredgecolor="white",
        markeredgewidth=0.6,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpu", type=Path, default=DEFAULT_CPU)
    parser.add_argument("--pim", type=Path, default=DEFAULT_PIM)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    configure_matplotlib()
    cpu = load_cpu(args.cpu)
    pim = load_pim(args.pim)

    expected = set(range(1, 65))
    if set(cpu) != expected:
        raise ValueError("CPU input must contain aggregate means for concurrency 1-64")
    for mode in ("serialized", "pipeline"):
        if set(pim.get(mode, {})) != expected:
            raise ValueError(f"PIM input must contain {mode} results for 1-64")

    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.65), sharex=True)
    for name, data in (
        ("cpu", cpu),
        ("serialized", pim["serialized"]),
        ("pipeline", pim["pipeline"]),
    ):
        draw_series(axes[0], name, data, "qps")
        draw_series(axes[1], name, data, "latency")

    axes[0].set_title("(a) Aggregate throughput")
    axes[0].set_ylabel("Queries per second")
    axes[0].axvspan(12, 13, color="#777777", alpha=0.08, linewidth=0)
    axes[0].annotate(
        "CPU crossover\n12–13 queries",
        xy=(12.5, 37),
        xytext=(19, 17),
        arrowprops={"arrowstyle": "->", "color": "#555555", "lw": 0.9},
        fontsize=9,
        color="#444444",
        ha="center",
    )

    axes[1].set_title("(b) Mean end-to-end latency")
    axes[1].set_ylabel("Latency (ms)")

    ticks = [1, 8, 16, 24, 32, 40, 48, 56, 64]
    for ax in axes:
        ax.set_xlim(1, 64)
        ax.set_xticks(ticks)
        ax.set_xlabel("Concurrent queries (1 host thread/query)")
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.set_axisbelow(True)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.04),
        frameon=False,
        ncol=3,
        columnspacing=1.8,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.93), w_pad=2.2)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    for extension in ("png", "pdf"):
        output = args.output_dir / f"emvp_concurrency_cpu_vs_pim.{extension}"
        fig.savefig(output, dpi=360, bbox_inches="tight")
        print(f"Saved: {output}")
    plt.close(fig)


if __name__ == "__main__":
    main()
