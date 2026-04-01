#!/usr/bin/env python3
"""Plot recall vs latency from an existing CSV file."""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

from plot_bench import BasePlot, PlotStyle, Series, configure_matplotlib


def parse_args() -> argparse.Namespace:
    repo_root = Path(__file__).resolve().parents[1]
    default_csv = repo_root / "benchmark_results" / "search" / "latest" / "recall_latency.csv"
    default_png = repo_root / "benchmark_results" / "search" / "latest" / "recall_latency.png"

    parser = argparse.ArgumentParser(
        description="Plot recall vs latency from an existing CSV file."
    )
    parser.add_argument(
        "--csv-in",
        required=True,
        help=(
            "Input CSV with columns backend,n_probe,avg_total_ms,recall "
            f"or n_probe,avg_total_ms,recall. Example: {default_csv}"
        ),
    )
    parser.add_argument("--png-out", default=str(default_png))
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--title", default="Recall vs Latency")
    return parser.parse_args()


def read_csv(csv_path: Path) -> list[dict[str, float | str]]:
    rows: list[dict[str, float | str]] = []
    with csv_path.open("r", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        required_fields = {"n_probe", "avg_total_ms", "recall"}
        if not reader.fieldnames or not required_fields.issubset(reader.fieldnames):
            raise ValueError(
                f"CSV must contain columns {sorted(required_fields)}: {csv_path}"
            )
        has_backend = "backend" in reader.fieldnames
        for row in reader:
            rows.append(
                {
                    "backend": (row["backend"].strip().lower() if has_backend else "search"),
                    "n_probe": float(row["n_probe"]),
                    "avg_total_ms": float(row["avg_total_ms"]),
                    "recall": float(row["recall"]),
                }
            )
    if not rows:
        raise ValueError(f"CSV is empty: {csv_path}")
    return rows


def probe_label(value: float) -> str:
    if math.isfinite(value) and value.is_integer():
        return f"{int(value)}"
    return f"{value:g}"


def backend_label(backend: str) -> str:
    if backend == "cpu":
        return "CPU"
    if backend == "pim":
        return "PIM"
    return backend


def backend_style(backend: str) -> Series:
    if backend == "cpu":
        return Series(
            label="CPU",
            values=[],
            color="#D77447",
            marker="o",
            linestyle="-",
            linewidth=1.8,
            markersize=4,
        )
    if backend == "pim":
        return Series(
            label="PIM",
            values=[],
            color="#4C78A8",
            marker="s",
            linestyle="-",
            linewidth=1.8,
            markersize=4,
        )
    return Series(
        label=backend_label(backend),
        values=[],
        color="#2B2B2B",
        marker="o",
        linestyle="-",
        linewidth=1.8,
        markersize=4,
    )


def write_plot(rows: list[dict[str, float | str]], png_path: Path, title: str, k: int) -> bool:
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        return False

    configure_matplotlib()
    png_path.parent.mkdir(parents=True, exist_ok=True)

    grouped: dict[str, list[dict[str, float | str]]] = {}
    for row in rows:
        backend = str(row["backend"])
        grouped.setdefault(backend, []).append(row)

    ordered_backends = sorted(
        grouped.keys(),
        key=lambda backend: (
            0 if backend == "cpu" else 1 if backend == "pim" else 2,
            backend,
        ),
    )

    style = PlotStyle(
        figsize=(10, 4.5),
        grid_axis="both",
        legend_ncol=max(1, len(ordered_backends)),
    )
    base_plot = BasePlot(
        title=title,
        xlabel=f"Recall@{k}",
        ylabel="Latency Avg (ms)",
        style=style,
    )
    fig, ax = base_plot.new_figure()

    multi_backend = len(ordered_backends) > 1
    for backend in ordered_backends:
        ordered_rows = sorted(
            grouped[backend],
            key=lambda row: (float(row["recall"]), float(row["avg_total_ms"])),
        )
        recalls = [float(row["recall"]) for row in ordered_rows]
        latencies = [float(row["avg_total_ms"]) for row in ordered_rows]
        probes = [float(row["n_probe"]) for row in ordered_rows]
        series = backend_style(backend)

        ax.plot(
            recalls,
            latencies,
            marker=series.marker,
            linestyle=series.linestyle,
            linewidth=series.linewidth or style.linewidth,
            color=series.color,
            label=series.label if multi_backend else "",
            markersize=series.markersize or style.markersize,
        )

        for recall, latency, probe in zip(recalls, latencies, probes):
            label = probe_label(probe)
            if multi_backend:
                label = f"{backend}:{label}"
            ax.annotate(
                label,
                (recall, latency),
                textcoords="offset points",
                xytext=(6, 6),
                fontsize=9,
            )

    base_plot.finish_axis(ax, grid_axis="both", legend=multi_backend)
    base_plot.save(fig, png_path)
    return True


def main() -> int:
    args = parse_args()
    csv_path = Path(args.csv_in)
    if not csv_path.exists():
        raise FileNotFoundError(f"CSV input not found: {csv_path}")

    rows = read_csv(csv_path)
    png_path = Path(args.png_out)

    if write_plot(rows, png_path, args.title, args.k):
        print(f"Wrote plot: {png_path}")
    else:
        print("matplotlib not installed; skipped PNG generation.")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
