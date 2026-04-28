#!/usr/bin/env python3
"""Plot Recall@K vs latency from existing search benchmark CSV files."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

from plot_bench import BasePlot, PlotStyle, Series, configure_matplotlib


def parse_args() -> argparse.Namespace:
    repo_root = Path(__file__).resolve().parents[1]
    default_search_csv = repo_root / "benchmarks" / "search" / "latest" / "recall_latency.csv"
    default_search_png = repo_root / "benchmarks" / "search" / "latest" / "recall_latency.pdf"
    default_compare_png = (
        repo_root / "benchmarks" / "search_compare" / "latest" / "recall_latency.pdf"
    )
    default_msmarco_csv = (
        repo_root / "benchmarks" / "search_msmarco" / "latest" / "recall_latency.csv"
    )

    parser = argparse.ArgumentParser(
        description="Plot recall vs latency from existing benchmark CSV files."
    )
    parser.add_argument(
        "--csv-in",
        help=(
            "Single-dataset CSV with columns backend,n_probe,avg_total_ms,recall. "
            f"Example: {default_search_csv}"
        ),
    )
    parser.add_argument(
        "--deep-csv",
        default=str(default_search_csv),
        help="DEEP1B 10M recall/latency CSV for compare mode.",
    )
    parser.add_argument(
        "--msmarco-csv",
        default=str(default_msmarco_csv),
        help="MS MARCO recall/latency CSV for compare mode.",
    )
    parser.add_argument(
        "--png-out",
        default=str(default_compare_png),
        help=(
            "Output PDF path. Defaults to the compare-plot location; "
            f"single-dataset example output is {default_search_png}"
        ),
    )
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--title", default="Recall@10 vs Latency")
    parser.add_argument("--deep-title", default="(a) DEEP1B 10M")
    parser.add_argument("--msmarco-title", default="(b) MS MARCO")
    parser.add_argument(
        "--mode",
        choices=("auto", "single", "compare"),
        default="auto",
        help="`single` plots one CSV, `compare` plots DEEP1B and MS MARCO side by side.",
    )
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


def backend_label(backend: str) -> str:
    if backend == "cpu":
        return "CPU"
    if backend == "pim":
        return "PIM"
    return backend.upper()


def backend_style(backend: str) -> Series:
    if backend == "cpu":
        return Series(
            label="CPU",
            values=[],
            color="#356D9A",
            marker="o",
            linestyle="-",
            linewidth=3,
            markersize=5,
        )
    if backend == "pim":
        return Series(
            label="PIM",
            values=[],
            color="#D77447",
            marker="^",
            linestyle="-",
            linewidth=3,
            markersize=5,
        )
    return Series(
        label=backend_label(backend),
        values=[],
        color="#2B2B2B",
        marker="o",
        linestyle="-",
        linewidth=3,
        markersize=5,
    )


def ordered_backend_names(grouped: dict[str, list[dict[str, float | str]]]) -> list[str]:
    return sorted(
        grouped.keys(),
        key=lambda backend: (
            0 if backend == "cpu" else 1 if backend == "pim" else 2,
            backend,
        ),
    )


def recall_ylim(rows: list[dict[str, float | str]]) -> tuple[float, float]:
    recalls = [float(row["recall"]) for row in rows]
    lo = min(recalls)
    hi = max(recalls)
    span = hi - lo
    margin = 0.02 if span > 0 else 0.05
    margin = max(margin, span * 0.1)
    return max(0.0, lo - margin), min(1.0, hi + margin)


def draw_dataset_panel(
    ax,
    rows: list[dict[str, float | str]],
    *,
    dataset_title: str,
    k: int,
    style: PlotStyle,
    show_legend: bool,
) -> None:
    grouped: dict[str, list[dict[str, float | str]]] = {}
    for row in rows:
        backend = str(row["backend"])
        grouped.setdefault(backend, []).append(row)

    ordered_backends = ordered_backend_names(grouped)

    for backend in ordered_backends:
        ordered_rows = sorted(
            grouped[backend],
            key=lambda row: (float(row["recall"]), float(row["avg_total_ms"])),
        )
        latencies = [float(row["avg_total_ms"]) for row in ordered_rows]
        recalls = [float(row["recall"]) for row in ordered_rows]
        series = backend_style(backend)

        ax.plot(
            latencies,
            recalls,
            marker=series.marker,
            linestyle=series.linestyle,
            linewidth=series.linewidth or style.linewidth,
            color=series.color,
            label=series.label,
            markersize=series.markersize or style.markersize,
        )

    panel_plot = BasePlot(
        title=dataset_title,
        xlabel="Latency Avg (ms)",
        ylabel=f"Recall@{k}",
        style=style,
    )
    panel_plot.finish_axis(ax, title=dataset_title, grid_axis="both", legend=show_legend)
    ylo, yhi = recall_ylim(rows)
    ax.set_ylim(ylo, yhi)


def write_single_plot(
    rows: list[dict[str, float | str]],
    png_path: Path,
    *,
    title: str,
    k: int,
) -> bool:
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        return False

    configure_matplotlib()
    png_path.parent.mkdir(parents=True, exist_ok=True)

    style = PlotStyle(figsize=(10, 4.5), grid_axis="both", legend_ncol=2)
    fig, ax = plt.subplots(1, 1, figsize=style.figsize)
    draw_dataset_panel(ax, rows, dataset_title=title, k=k, style=style, show_legend=True)
    fig.tight_layout()
    fig.savefig(png_path, dpi=style.dpi, bbox_inches="tight")
    plt.close(fig)
    return True


def write_compare_plot(
    deep_rows: list[dict[str, float | str]],
    msmarco_rows: list[dict[str, float | str]],
    png_path: Path,
    *,
    title: str,
    deep_title: str,
    msmarco_title: str,
    k: int,
) -> bool:
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        return False

    configure_matplotlib()
    png_path.parent.mkdir(parents=True, exist_ok=True)

    style = PlotStyle(figsize=(12, 5.5), grid_axis="both", legend_ncol=2)
    fig, axes = plt.subplots(1, 2, figsize=style.figsize)

    draw_dataset_panel(
        axes[0],
        deep_rows,
        dataset_title=deep_title,
        k=k,
        style=style,
        show_legend=True,
    )
    draw_dataset_panel(
        axes[1],
        msmarco_rows,
        dataset_title=msmarco_title,
        k=k,
        style=style,
        show_legend=False,
    )

    # fig.suptitle(title, y=0.99)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.94))
    fig.savefig(png_path, dpi=style.dpi, bbox_inches="tight")
    plt.close(fig)
    return True


def resolve_mode(args: argparse.Namespace) -> str:
    if args.mode != "auto":
        return args.mode
    if args.csv_in:
        return "single"
    return "compare"


def main() -> int:
    args = parse_args()
    mode = resolve_mode(args)
    png_path = Path(args.png_out)

    if mode == "single":
        if not args.csv_in:
            raise ValueError("--csv-in is required in single mode")
        csv_path = Path(args.csv_in)
        if not csv_path.exists():
            raise FileNotFoundError(f"CSV input not found: {csv_path}")
        rows = read_csv(csv_path)
        if write_single_plot(rows, png_path, title=args.title, k=args.k):
            print(f"Wrote plot: {png_path}")
        else:
            print("matplotlib not installed; skipped PNG generation.")
        return 0

    deep_csv = Path(args.deep_csv)
    msmarco_csv = Path(args.msmarco_csv)
    if not deep_csv.exists():
        raise FileNotFoundError(f"DEEP1B CSV input not found: {deep_csv}")
    if not msmarco_csv.exists():
        raise FileNotFoundError(f"MS MARCO CSV input not found: {msmarco_csv}")

    deep_rows = read_csv(deep_csv)
    msmarco_rows = read_csv(msmarco_csv)
    if write_compare_plot(
        deep_rows,
        msmarco_rows,
        png_path,
        title=args.title,
        deep_title=args.deep_title,
        msmarco_title=args.msmarco_title,
        k=args.k,
    ):
        print(f"Wrote plot: {png_path}")
    else:
        print("matplotlib not installed; skipped PNG generation.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
