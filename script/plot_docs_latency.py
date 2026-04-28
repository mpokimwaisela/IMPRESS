#!/usr/bin/env python3
"""Plot latency sweep results for CPU and PIM backends."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

from plot_bench import LinePlot, PlotStyle, Series, configure_matplotlib


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Plot documents vs latency from a CSV produced by the synthetic sweep."
    )
    parser.add_argument("--csv-in", required=True)
    parser.add_argument("--png-out", required=True)
    parser.add_argument(
        "--F",
        default="End-to-End latency (DEEP1B Image dataset 50M samples) nprobe=1",
    )
    return parser.parse_args()


def read_rows(csv_path: Path) -> list[dict[str, float | str]]:
    rows: list[dict[str, float | str]] = []
    with csv_path.open("r", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        required = {"documents", "backend", "avg_total_ms", "p95_ms"}
        if not reader.fieldnames or not required.issubset(reader.fieldnames):
            raise ValueError(f"CSV must contain columns {sorted(required)}")
        for row in reader:
            rows.append(
                {
                    "documents": float(row["documents"]),
                    "backend": row["backend"].strip().lower(),
                    "avg_total_ms": float(row["avg_total_ms"]),
                    "p95_ms": float(row["p95_ms"]),
                }
            )
    if not rows:
        raise ValueError(f"CSV is empty: {csv_path}")
    return rows


def label_documents(documents: float) -> str:
    value = int(round(documents))
    if value % 1_000_000 == 0:
        return f"{value // 1_000_000}M"
    if value % 1_000 == 0:
        return f"{value // 1_000}K"
    return str(value)


def main() -> int:
    args = parse_args()
    rows = read_rows(Path(args.csv_in))

    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise RuntimeError("matplotlib is required for plotting") from exc

    configure_matplotlib()

    grouped: dict[str, list[dict[str, float | str]]] = {}
    for row in rows:
        grouped.setdefault(str(row["backend"]), []).append(row)

    colors = {"cpu": "#356D9A", "pim": "#D77447"}
    markers = {"cpu": "o", "pim": "^"}
    labels = {"cpu": "CPU", "pim": "PIM"}

    style = PlotStyle(figsize=(12, 5.5), legend_ncol=2, grid_axis="both")
    fig, axes = plt.subplots(1, 2, figsize=style.figsize, sharex=True)
    metrics = [
        ("avg_total_ms", "Latency Avg (ms)", "(a) Average Latency vs #Documents"),
        ("p95_ms", "p95 Latency (ms)", "(b) Tail Latency vs #Documents"),
    ]
    documents = sorted({float(row["documents"]) for row in rows})
    positions = np.arange(len(documents), dtype=float) + 0.5
    tick_labels = [label_documents(doc) for doc in documents]

    ordered_backends = sorted(
        grouped.keys(),
        key=lambda backend: (0 if backend == "cpu" else 1 if backend == "pim" else 2, backend),
    )

    for index, (ax, (metric_key, ylabel, subplot_title)) in enumerate(zip(axes, metrics)):
        series_for_axis: list[Series] = []
        for backend in ordered_backends:
            rows_by_documents = {
                float(row["documents"]): row
                for row in sorted(grouped[backend], key=lambda row: float(row["documents"]))
            }
            series_for_axis.append(
                Series(
                    label=labels.get(backend, backend.upper()),
                    values=[float(rows_by_documents[doc][metric_key]) for doc in documents],
                    color=colors.get(backend, "#2B2B2B"),
                    marker=markers.get(backend, "o"),
                    linewidth=3,
                    markersize=5.5,
                )
            )
        LinePlot(
            "",
            "#Documents",
            ylabel,
            positions,
            series_for_axis,
            style,
            xticks=positions,
            xticklabels=tick_labels,
        ).draw(ax)
        ax.set_xlim(0, positions[-1] + 0.5)
        ax.spines["bottom"].set_bounds(*ax.get_xlim())
        if index > 0:
            legend = ax.get_legend()
            if legend is not None:
                legend.remove()
        ax.set_title(subplot_title)
        ax.set_xlabel("#Documents")
        ax.tick_params(axis="x", labelrotation=0)

    # fig.suptitle(args.title, y=0.99)

    out_path = Path(args.png_out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.94))
    fig.savefig(out_path, dpi=style.dpi, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote plot: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
