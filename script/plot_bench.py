#!/usr/bin/env python3
"""Generate EMVP benchmark figures and summary tables.

Supports Google Benchmark JSON and simple CSV tables with compatible columns.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


TIME_UNIT_TO_MS = {"ns": 1e-6, "us": 1e-3, "ms": 1.0, "s": 1000.0}

FAMILY_QUERY_DB = "BM_QueryDbPreset"
FAMILY_ANSWER_CPU_DB = "BM_AnswerDbPreset"
FAMILY_DECODE_DB = "BM_DecodeDbPreset"
FAMILY_ANSWER_PIM_DB = "BM_PimAnswerDbPreset"
FAMILY_ANSWER_PIM_DB_NORMAL = "BM_PimAnswerDbPresetNormal"
FAMILY_ANSWER_PIM_DB_RNS = "BM_PimAnswerDbPresetRns"
FAMILY_ANSWER_THREADS = "BM_AnswerThreadsScale"
FAMILY_ANSWER_DPUS = "BM_PimAnswerDpusScale"


@dataclass
class BenchRecord:
    family: str
    run_name: str
    time_ms: float
    metrics: dict[str, float]

    def metric(self, key: str, default: float = math.nan) -> float:
        value = self.metrics.get(key, default)
        try:
            return float(value)
        except (TypeError, ValueError):
            return default


@dataclass
class PlotStyle:
    figsize: tuple[float, float] = (10.0, 5.0)
    dpi: int = 600
    grid_axis: str = "both"
    grid_alpha: float = 0.25
    grid_color: str = "black"
    grid_linestyle: str = "dotted"
    x_margin: float = 0.0
    bar_width: float = 0.24
    bar_edgecolor: str = "black"
    bar_linewidth: float = 1.25
    axis_linewidth: float = 1
    annotate: bool = False
    marker: str = "o"
    linewidth: float = 2
    legend_ncol: int = 1
    major_tick_length: float = 4.0
    major_tick_width: float = 1
    markersize: float = 4


@dataclass
class Series:
    label: str
    values: Sequence[float]
    color: str
    marker: str = "o"
    linestyle: str = "-"
    linewidth: float | None = None
    markersize: float | None = None


@dataclass
class StackedBar:
    label: str
    segments: Sequence[Series]
    offset: float = 0.0


class BasePlot:
    def __init__(self, title: str, xlabel: str, ylabel: str, style: PlotStyle | None = None):
        self.title = title
        self.xlabel = xlabel
        self.ylabel = ylabel
        self.style = style or PlotStyle()

    def new_figure(self, **kwargs: Any):
        kwargs.setdefault("figsize", self.style.figsize)
        return plt.subplots(**kwargs)

    def finish_axis(
        self,
        ax: plt.Axes,
        *,
        xticks: Sequence[float] | np.ndarray | None = None,
        xticklabels: Sequence[str] | None = None,
        legend: bool = True,
        xscale: str | None = None,
        title: str | None = None,
        xlabel: str | None = None,
        ylabel: str | None = None,
        grid_axis: str | None = None,
    ) -> None:
        ax.set_title(title or self.title)
        ax.set_xlabel(xlabel or self.xlabel)
        ax.set_ylabel(ylabel or self.ylabel)
        if xscale:
            ax.set_xscale(xscale, base=2)
        if xticks is not None:
            ax.set_xticks(xticks)
        if xticklabels is not None:
            ax.set_xticklabels(xticklabels)
        if xscale is None:
            ax.set_xlim(left=0)
        ax.margins(x=self.style.x_margin)
        ax.spines["left"].set_linewidth(self.style.axis_linewidth)
        ax.spines["bottom"].set_linewidth(self.style.axis_linewidth)
        ax.spines["top"].set_visible(True)
        ax.spines["right"].set_visible(True)
        ax.spines["top"].set_linewidth(self.style.axis_linewidth)
        ax.spines["right"].set_linewidth(self.style.axis_linewidth)
        ax.tick_params(
            axis="x",
            which="major",
            bottom=True,
            top=False,
            labelbottom=True,
            direction="in",
            length=self.style.major_tick_length,
            width=self.style.major_tick_width,
            colors="black",
        )
        ax.tick_params(
            axis="y",
            which="major",
            left=True,
            right=False,
            labelleft=True,
            direction="in",
            length=self.style.major_tick_length,
            width=self.style.major_tick_width,
            colors="black",
        )
        ax.tick_params(axis="x", which="minor", bottom=False, top=False)
        ax.tick_params(axis="y", which="minor", left=False, right=False)
        ax.grid(
            True,
            axis=grid_axis or self.style.grid_axis,
            alpha=self.style.grid_alpha,
            color=self.style.grid_color,
            linestyle=self.style.grid_linestyle,
        )
        ax.set_ylim(bottom=0)
        ydata_max = ax.dataLim.ymax if math.isfinite(ax.dataLim.ymax) else 0.0
        locator = ax.yaxis.get_major_locator()
        if hasattr(locator, "tick_values"):
            ytick_values = [
                tick
                for tick in locator.tick_values(0, ydata_max if ydata_max > 0 else 1.0)
                if math.isfinite(tick)
            ]
        else:
            ytick_values = [tick for tick in ax.get_yticks() if math.isfinite(tick)]
        upper_ticks = [tick for tick in ytick_values if tick >= ydata_max]
        if upper_ticks:
            ax.set_ylim(0, upper_ticks[0] if upper_ticks[0] > 0 else 1.0)
        xmin, xmax = ax.get_xlim()
        ax.spines["bottom"].set_bounds(xmin, xmax)
        if legend:
            ax.legend(ncol=self.style.legend_ncol)

    def save(self, fig: plt.Figure, output_path: Path) -> None:
        fig.tight_layout()
        fig.savefig(output_path, dpi=self.style.dpi, bbox_inches="tight")
        plt.close(fig)


class GroupedBarPlot(BasePlot):
    def __init__(
        self,
        title: str,
        xlabel: str,
        ylabel: str,
        x_labels: Sequence[str],
        series: Sequence[Series],
        style: PlotStyle | None = None,
    ):
        super().__init__(title, xlabel, ylabel, style)
        self.x_labels = list(x_labels)
        self.series = list(series)

    def draw(self, ax: plt.Axes):
        width = self.style.bar_width
        x = np.arange(len(self.x_labels), dtype=float) + 0.5
        bars = []
        right_edge = 0.0
        for index, series in enumerate(self.series):
            offset = (index - (len(self.series) - 1) / 2.0) * width
            container = ax.bar(
                x + offset,
                series.values,
                width,
                color=series.color,
                edgecolor=self.style.bar_edgecolor,
                linewidth=self.style.bar_linewidth,
                label=series.label,
            )
            if self.style.annotate:
                annotate_bars(ax, container)
            bars.append(container)
            right_edge = max(right_edge, x[-1] + offset + width / 2.0)
        ax.set_xlim(0, right_edge + 0.002)
        self.finish_axis(ax, xticks=x, xticklabels=self.x_labels)
        return x, bars

    def render(self, output_path: Path) -> None:
        fig, ax = self.new_figure()
        self.draw(ax)
        self.save(fig, output_path)


class BarPlot(GroupedBarPlot):
    def __init__(
        self,
        title: str,
        xlabel: str,
        ylabel: str,
        x_labels: Sequence[str],
        series: Series,
        style: PlotStyle | None = None,
    ):
        super().__init__(title, xlabel, ylabel, x_labels, [series], style)


class StackedBarPlot(BasePlot):
    def __init__(
        self,
        title: str,
        xlabel: str,
        ylabel: str,
        x_labels: Sequence[str],
        bars: Sequence[StackedBar],
        style: PlotStyle | None = None,
    ):
        super().__init__(title, xlabel, ylabel, style)
        self.x_labels = list(x_labels)
        self.bars = list(bars)

    def draw(self, ax: plt.Axes):
        x = np.arange(len(self.x_labels), dtype=float) + 0.5
        seen_labels: set[str] = set()
        right_edge = 0.0
        for bar in self.bars:
            bottom = np.zeros(len(x), dtype=float)
            for segment in bar.segments:
                label = segment.label if segment.label not in seen_labels else "_nolegend_"
                seen_labels.add(segment.label)
                values = np.asarray(segment.values, dtype=float)
                ax.bar(
                    x + bar.offset,
                    values,
                    self.style.bar_width,
                    bottom=bottom,
                    color=segment.color,
                    edgecolor=self.style.bar_edgecolor,
                    linewidth=self.style.bar_linewidth,
                    label=label,
                )
                bottom = bottom + np.nan_to_num(values, nan=0.0)
                right_edge = max(right_edge, x[-1] + bar.offset + self.style.bar_width / 2.0)
        ax.set_xlim(0, right_edge + 0.002)
        self.finish_axis(ax, xticks=x, xticklabels=self.x_labels)
        return x

    def render(self, output_path: Path) -> None:
        fig, ax = self.new_figure()
        self.draw(ax)
        self.save(fig, output_path)


class LinePlot(BasePlot):
    def __init__(
        self,
        title: str,
        xlabel: str,
        ylabel: str,
        x_values: Sequence[float],
        series: Sequence[Series],
        style: PlotStyle | None = None,
        xticks: Sequence[float] | None = None,
        xticklabels: Sequence[str] | None = None,
        xscale: str | None = None,
    ):
        super().__init__(title, xlabel, ylabel, style)
        self.x_values = list(x_values)
        self.series = list(series)
        self.xticks = list(xticks) if xticks is not None else None
        self.xticklabels = list(xticklabels) if xticklabels is not None else None
        self.xscale = xscale

    def draw(self, ax: plt.Axes) -> None:
        for series in self.series:
            ax.plot(
                self.x_values,
                series.values,
                marker=series.marker or self.style.marker,
                linestyle=series.linestyle,
                linewidth=series.linewidth or self.style.linewidth,
                color=series.color,
                label=series.label,
                markersize=series.markersize or self.style.markersize,
            )
        self.finish_axis(
            ax,
            xticks=self.xticks or self.x_values,
            xticklabels=self.xticklabels,
            xscale=self.xscale,
            grid_axis="both",
            legend=bool(self.series[0].label),
        )

    def render(self, output_path: Path) -> None:
        fig, ax = self.new_figure()
        self.draw(ax)
        self.save(fig, output_path)


def parse_args() -> argparse.Namespace:
    repo_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=repo_root / "benchmarks" / "latest",
        help="Directory containing db_size/scaling data directly or under json/",
    )
    parser.add_argument(
        "--db-size-json",
        type=Path,
        help="Override path to the DB-size benchmark JSON/CSV",
    )
    parser.add_argument(
        "--scaling-json",
        type=Path,
        help="Override path to the scaling benchmark JSON/CSV",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=repo_root / "benchmarks" / "latest" / "plots",
        help="Directory for plots and summary files",
    )
    return parser.parse_args()


def configure_matplotlib() -> None:
    try:
        plt.style.use("seaborn-v0_8-whitegrid")
    except OSError:
        pass
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["EB Garamond", "Garamond", "DejaVu Serif"],
            "font.size": 16,
            "text.color": "black",
            "axes.labelcolor": "black",
            "axes.edgecolor": "black",
            "axes.titlecolor": "black",
            "xtick.color": "black",
            "ytick.color": "black",
            "axes.titlesize": 16,
            "axes.labelsize": 16,
            "legend.fontsize": 16,
        }
    )


def read_rows(path: Path) -> list[dict[str, Any]]:
    if path.suffix.lower() == ".json":
        data = json.loads(path.read_text())
        if isinstance(data, dict) and isinstance(data.get("benchmarks"), list):
            return list(data["benchmarks"])
        if isinstance(data, list):
            return list(data)
        raise ValueError(f"Unsupported JSON structure in {path}")
    if path.suffix.lower() == ".csv":
        with path.open(newline="") as handle:
            return list(csv.DictReader(handle))
    raise ValueError(f"Unsupported input format: {path}")


def number(value: Any, default: float = math.nan) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def is_truthy(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"1", "true", "yes", "y"}


def select_preferred_entries(rows: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    chosen: dict[str, dict[str, Any]] = {}
    for row in rows:
        run_name = str(row.get("run_name") or row.get("name") or "")
        if not run_name:
            continue
        current = chosen.get(run_name)
        if row.get("aggregate_name") == "mean":
            chosen[run_name] = row
        elif current is None:
            chosen[run_name] = row
    return list(chosen.values())


def row_to_record(row: dict[str, Any]) -> BenchRecord | None:
    if is_truthy(row.get("error_occurred")):
        return None

    run_name = str(row.get("run_name") or row.get("name") or "")
    if not run_name:
        return None

    time_ms = number(row.get("time_ms"))
    if not math.isfinite(time_ms):
        real_time = number(row.get("real_time"))
        if not math.isfinite(real_time):
            return None
        time_unit = str(row.get("time_unit", "ns")).strip()
        factor = TIME_UNIT_TO_MS.get(time_unit)
        if factor is None:
            raise ValueError(f"Unsupported time unit in benchmark data: {time_unit}")
        time_ms = real_time * factor

    metrics = {
        key: value
        for key, raw in row.items()
        if math.isfinite(value := number(raw))
    }
    family = str(row.get("family") or run_name.split("/")[0])
    return BenchRecord(family=family, run_name=run_name, time_ms=time_ms, metrics=metrics)


def load_records(path: Path) -> list[BenchRecord]:
    return [
        record
        for row in select_preferred_entries(read_rows(path))
        if (record := row_to_record(row)) is not None
    ]


def records_by_family(records: Iterable[BenchRecord]) -> dict[str, list[BenchRecord]]:
    families: dict[str, list[BenchRecord]] = {}
    for record in records:
        families.setdefault(record.family, []).append(record)
    return families


def resolve_input_path(results_dir: Path, explicit: Path | None, filename: str) -> Path:
    if explicit is not None:
        return explicit
    for path in (results_dir / filename, results_dir / "json" / filename):
        if path.exists():
            return path
    return results_dir / filename


def db_key(value: float) -> float:
    return round(value, 4)


def indexed_by_metric(records: Sequence[BenchRecord], key: str) -> dict[float, BenchRecord]:
    return {
        db_key(value): record
        for record in records
        if math.isfinite(value := record.metric(key))
    }


def label_db_size(db_gib: float) -> str:
    return f"{int(round(db_gib))}" if abs(db_gib - round(db_gib)) < 1e-6 else f"{db_gib:.1f}"


def format_db_tick_label(plain_gib: float) -> str:
    return label_db_size(plain_gib)


def collect_db_axis(*record_groups: Sequence[BenchRecord]) -> tuple[list[float], list[str]]:
    labels_by_db: dict[float, str] = {}
    for records in record_groups:
        for record in records:
            db_gib = record.metric("db_gib")
            if not math.isfinite(db_gib):
                continue
            labels_by_db.setdefault(db_key(db_gib), format_db_tick_label(db_gib))

    db_sizes = sorted(labels_by_db)
    return db_sizes, [labels_by_db[size] for size in db_sizes]


def annotate_bars(ax: plt.Axes, bars, suffix: str = "") -> None:
    for bar in bars:
        height = bar.get_height()
        if math.isfinite(height) and height > 0:
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                height,
                f"{height:.0f}{suffix}",
                ha="center",
                va="bottom",
                fontsize=7,
            )


def safe_div(num: float, den: float) -> float:
    return num / den if math.isfinite(num) and math.isfinite(den) and den else math.nan


def power_law_projection(x_values: Sequence[float], y_values: Sequence[float], target_x: float) -> float:
    pairs = [
        (float(x), float(y))
        for x, y in zip(x_values, y_values)
        if x > 0 and y > 0 and math.isfinite(x) and math.isfinite(y)
    ]
    if len(pairs) < 2 or target_x <= 0:
        return math.nan
    xs = np.array([pair[0] for pair in pairs], dtype=float)
    ys = np.array([pair[1] for pair in pairs], dtype=float)
    slope, intercept = np.polyfit(np.log2(xs), np.log2(ys), 1)
    return float(2 ** intercept * (target_x ** slope))


def format_range(values: Iterable[float], precision: int = 2) -> str:
    cleaned = [value for value in values if math.isfinite(value)]
    return "n/a" if not cleaned else f"{min(cleaned):.{precision}f}-{max(cleaned):.{precision}f}"


def plot_answer_size_comparison(
    output_path: Path,
    cpu_records: Sequence[BenchRecord],
    pim_normal_records: Sequence[BenchRecord],
    pim_fixed_records: Sequence[BenchRecord],
    pim_rns_records: Sequence[BenchRecord],
) -> list[float]:
    cpu_by_db = indexed_by_metric(cpu_records, "db_gib")
    normal_by_db = indexed_by_metric(pim_normal_records, "db_gib")
    fixed_by_db = indexed_by_metric(pim_fixed_records, "db_gib")
    rns_by_db = indexed_by_metric(pim_rns_records, "db_gib")
    db_sizes = sorted(set(cpu_by_db) & set(normal_by_db) & set(fixed_by_db) & set(rns_by_db))
    tick_labels = [
        format_db_tick_label(cpu_by_db[size].metric("db_gib"))
        for size in db_sizes
    ]

    dpu_counts = sorted(
        {
            int(round(record.metric("nr_dpus")))
            for record in [*pim_normal_records, *pim_fixed_records, *pim_rns_records]
            if math.isfinite(record.metric("nr_dpus"))
        }
    )
    dpu_label = f"{dpu_counts[0]} DPUs" if len(dpu_counts) == 1 else "all available DPUs"

    plot = GroupedBarPlot(
        title=f"Encrypted Matrix Vector Product ({dpu_label})",
        xlabel="DB Size",
        ylabel="Time (ms)",
        x_labels=tick_labels,
        series=[
            Series("CPU", [cpu_by_db[size].time_ms for size in db_sizes], "#356D9A"),
            Series("DPU Naive", [normal_by_db[size].time_ms for size in db_sizes], "#9FBE71"),
            Series(
                "DPU Fixed 17-bit modulus (65537)",
                [fixed_by_db[size].time_ms for size in db_sizes],
                "#D77447",
            ),
            Series("DPU RNS", [rns_by_db[size].time_ms for size in db_sizes], "#7A2F15"),
        ],
        style=PlotStyle(figsize=(10, 4.5), bar_width=0.13, annotate=True),
    )
    plot.render(output_path)
    return db_sizes


def plot_online_breakdown(
    output_path: Path,
    query_records: Sequence[BenchRecord],
    cpu_records: Sequence[BenchRecord],
    decode_records: Sequence[BenchRecord],
    pim_records: Sequence[BenchRecord],
) -> None:
    query_by_db = indexed_by_metric(query_records, "db_gib")
    cpu_by_db = indexed_by_metric(cpu_records, "db_gib")
    decode_by_db = indexed_by_metric(decode_records, "db_gib")
    pim_by_db = indexed_by_metric(pim_records, "db_gib")
    db_sizes = sorted(set(query_by_db) & set(cpu_by_db) & set(decode_by_db) & set(pim_by_db))
    tick_labels = [
        format_db_tick_label(cpu_by_db[size].metric("db_gib"))
        for size in db_sizes
    ]

    query_ms = np.array([query_by_db[size].time_ms for size in db_sizes])
    cpu_answer_ms = np.array([cpu_by_db[size].time_ms for size in db_sizes])
    decode_ms = np.array([decode_by_db[size].time_ms for size in db_sizes])
    pim_answer_ms = np.array([pim_by_db[size].time_ms for size in db_sizes])

    plot = StackedBarPlot(
        title="Online Breakdown: Query + Answer + Decode",
        xlabel="DB Size",
        ylabel="Time (ms)",
        x_labels=tick_labels,
        bars=[
            StackedBar(
                "CPU",
                [
                    Series("Query", query_ms, "#AEB8C2"),
                    Series("CPU Answer", cpu_answer_ms, "#356D9A"),
                    Series("Decode", decode_ms, "#D7B26D"),
                ],
                offset=-0.075,
            ),
            StackedBar(
                "PIM",
                [
                    Series("Query", query_ms, "#AEB8C2"),
                    Series("PIM Answer", pim_answer_ms, "#D77447"),
                    Series("Decode", decode_ms, "#D7B26D"),
                ],
                offset=0.075,
            ),
        ],
        style=PlotStyle(figsize=(10, 4.5), bar_width=0.15, legend_ncol=2),
    )
    fig, ax = plot.new_figure()
    x = plot.draw(ax)
    for index in range(len(db_sizes)):
        cpu_total = query_ms[index] + cpu_answer_ms[index] + decode_ms[index]
        pim_total = query_ms[index] + pim_answer_ms[index] + decode_ms[index]
        y = max(cpu_total, pim_total)
        ax.text(
            x[index],
            y + 0.015 * max(y, 1.0),
            f"{safe_div(cpu_total, pim_total):.2f}x",
            ha="center",
            va="bottom",
            fontsize=6,
        )
    plot.save(fig, output_path)


def plot_answer_scaling(
    output_path: Path,
    cpu_records: Sequence[BenchRecord],
    pim_normal_records: Sequence[BenchRecord],
    pim_fixed_records: Sequence[BenchRecord],
    pim_rns_records: Sequence[BenchRecord],
    pim_scale_records: Sequence[BenchRecord],
) -> None:
    db_sizes, tick_labels = collect_db_axis(
        cpu_records,
        pim_normal_records,
        pim_fixed_records,
        pim_rns_records,
    )
    pim_sorted = sorted(pim_scale_records, key=lambda record: record.metric("nr_dpus"))
    if not db_sizes or not pim_sorted:
        raise ValueError("Answer scaling plot requires DB-size families and PIM-DPU scaling data.")

    cpu_by_db = indexed_by_metric(cpu_records, "db_gib")
    normal_by_db = indexed_by_metric(pim_normal_records, "db_gib")
    fixed_by_db = indexed_by_metric(pim_fixed_records, "db_gib")
    rns_by_db = indexed_by_metric(pim_rns_records, "db_gib")
    db_positions = np.arange(len(db_sizes), dtype=float) + 0.5

    pim_dpus = [int(round(record.metric("nr_dpus"))) for record in pim_sorted]
    pim_times = [record.time_ms for record in pim_sorted]
    pim_kernel = [record.metric("kernel_ms") for record in pim_sorted]
    pim_positions = np.arange(len(pim_dpus) + 1, dtype=float) + 0.5
    projected_position = float(pim_positions[-1])
    projected_dpus = 2560
    projected_total = power_law_projection(pim_dpus, pim_times, projected_dpus)
    projected_kernel = power_law_projection(pim_dpus, pim_kernel, projected_dpus)

    style = PlotStyle(figsize=(12, 5.5), grid_axis="both")
    fig, axes = plt.subplots(1, 2, figsize=style.figsize)
    ax_db, ax_pim = axes

    LinePlot(
        "(a) Latency vs DB Size",
        "DB Size",
        "Time (ms)",
        db_positions,
        [
            Series(
                "CPU",
                [cpu_by_db[size].time_ms if size in cpu_by_db else math.nan for size in db_sizes],
                "#356D9A",
                marker="o",
                markersize=5,
                linewidth=3,
            ),
            Series(
                "DPU Naive",
                [normal_by_db[size].time_ms if size in normal_by_db else math.nan for size in db_sizes],
                "#9FBE71",
                marker="s",
                markersize=5,
                linewidth=3,
            ),
            Series(
                "DPU Opt 17-bit",
                [fixed_by_db[size].time_ms if size in fixed_by_db else math.nan for size in db_sizes],
                "#D77447",
                marker="^",
                markersize=5,
                linewidth=3,
            ),
            Series(
                "DPU RNS",
                [rns_by_db[size].time_ms if size in rns_by_db else math.nan for size in db_sizes],
                "#7A2F15",
                marker="D",
                markersize=5,
                linewidth=3,
            ),
        ],
        style,
        xticks=db_positions,
        xticklabels=tick_labels,
    ).draw(ax_db)
    ax_db.set_xlim(0, db_positions[-1] + 0.5)
    ax_db.spines["bottom"].set_bounds(*ax_db.get_xlim())

    LinePlot(
        # f"DPU Scaling at {label_db_size(pim_sorted[0].metric('db_gib'))} GiB DB",
        f"(b) Latency vs DPU Count",
        "DPUs",
        "Time (ms)",
        pim_positions[:-1],
        [
            Series("Total", pim_times, "#D77447", marker="o",markersize=5, linewidth=3),
            Series("Kernel only", pim_kernel, "#7A2F15", marker="^",markersize=5, linestyle="--", linewidth=3),
        ],
        style,
        xticks=pim_positions,
        xticklabels=[*[str(value) for value in pim_dpus], str(projected_dpus)],
    ).draw(ax_pim)
    ax_pim.plot(
        [pim_positions[len(pim_dpus) - 1], projected_position],
        [pim_times[-1], projected_total],
        color="#D77447",
        linestyle=":",
        linewidth=3,
    )
    ax_pim.text(
        pim_positions[len(pim_dpus) - 1],
        pim_times[-1],
        f"  {pim_times[-1]:.1f}",
        ha="left",
        va="center",
        fontsize=10,
        color="black",
    )
    ax_pim.plot(
        [projected_position],
        [projected_total],
        marker="o",
        markersize=5,
        color="#D77447",
    )
    ax_pim.plot(
        [pim_positions[len(pim_dpus) - 1], projected_position],
        [pim_kernel[-1], projected_kernel],
        color="#7A2F15",
        linestyle=":",
        linewidth=3,
    )
    ax_pim.plot(
        [projected_position],
        [projected_kernel],
        marker="^",
        markersize=5,
        color="#7A2F15",
    )
    ax_pim.text(
        projected_position,
        projected_total,
        f"  {projected_total:.1f}",
        ha="left",
        va="center",
        fontsize=10,
        color="black",
    )
    ax_pim.set_xlim(0, projected_position + 0.5)
    ax_pim.spines["bottom"].set_bounds(*ax_pim.get_xlim())

    # fig.suptitle("Answer Scaling")
    fig.tight_layout()
    fig.savefig(output_path, dpi=style.dpi, bbox_inches="tight")
    plt.close(fig)


def write_summary(
    output_dir: Path,
    query_records: Sequence[BenchRecord],
    cpu_records: Sequence[BenchRecord],
    decode_records: Sequence[BenchRecord],
    pim_records: Sequence[BenchRecord],
    cpu_scale_records: Sequence[BenchRecord],
    pim_scale_records: Sequence[BenchRecord],
) -> None:
    query_by_db = indexed_by_metric(query_records, "db_gib")
    cpu_by_db = indexed_by_metric(cpu_records, "db_gib")
    decode_by_db = indexed_by_metric(decode_records, "db_gib")
    pim_by_db = indexed_by_metric(pim_records, "db_gib")
    rows = []

    for size in sorted(set(query_by_db) & set(cpu_by_db) & set(decode_by_db)):
        query = query_by_db[size]
        cpu = cpu_by_db[size]
        decode = decode_by_db[size]
        pim = pim_by_db.get(size)
        cpu_online_ms = query.time_ms + cpu.time_ms + decode.time_ms
        pim_online_ms = query.time_ms + pim.time_ms + decode.time_ms if pim is not None else math.nan
        encoded_gib = cpu.metric("encoded_gib")
        rows.append(
            {
                "db_gib": cpu.metric("db_gib"),
                "encoded_gib": encoded_gib,
                "query_ms": query.time_ms,
                "decode_ms": decode.time_ms,
                "cpu_answer_ms": cpu.time_ms,
                "pim_answer_ms": pim.time_ms if pim is not None else math.nan,
                "cpu_online_ms": cpu_online_ms,
                "pim_online_ms": pim_online_ms,
                "online_speedup_pim_vs_cpu": safe_div(cpu_online_ms, pim_online_ms),
                "cpu_answer_share_pct": 100.0 * safe_div(cpu.time_ms, cpu_online_ms),
                "pim_answer_share_pct": 100.0 * safe_div(
                    pim.time_ms if pim is not None else math.nan,
                    pim_online_ms,
                ),
                "cpu_bw_gib_s": safe_div(encoded_gib, cpu.time_ms / 1000.0),
                "pim_total_bw_gib_s": safe_div(
                    encoded_gib,
                    (pim.time_ms / 1000.0) if pim is not None else math.nan,
                ),
                "pim_kernel_bw_gib_s": safe_div(
                    encoded_gib,
                    (pim.metric("kernel_ms") / 1000.0) if pim is not None else math.nan,
                ),
                "pim_kernel_share_pct": 100.0
                * safe_div(
                    pim.metric("kernel_ms") if pim is not None else math.nan,
                    pim.time_ms if pim is not None else math.nan,
                ),
                "nr_dpus": pim.metric("nr_dpus") if pim is not None else math.nan,
            }
        )

    csv_path = output_dir / "online_summary.csv"
    with csv_path.open("w", newline="") as handle:
        if rows:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

    cpu_scale_sorted = sorted(cpu_scale_records, key=lambda record: record.metric("threads"))
    pim_scale_sorted = sorted(pim_scale_records, key=lambda record: record.metric("nr_dpus"))
    cpu_speedup = safe_div(
        cpu_scale_sorted[0].time_ms if cpu_scale_sorted else math.nan,
        cpu_scale_sorted[-1].time_ms if cpu_scale_sorted else math.nan,
    )
    pim_speedup = safe_div(
        pim_scale_sorted[0].time_ms if pim_scale_sorted else math.nan,
        pim_scale_sorted[-1].time_ms if pim_scale_sorted else math.nan,
    )

    md_lines = ["# EMVP Benchmark Summary", ""]
    if rows:
        cpu_shares = [row["cpu_answer_share_pct"] for row in rows]
        pim_shares = [row["pim_answer_share_pct"] for row in rows]
        cpu_bw = [row["cpu_bw_gib_s"] for row in rows]
        pim_total_bw = [row["pim_total_bw_gib_s"] for row in rows]
        pim_kernel_bw = [row["pim_kernel_bw_gib_s"] for row in rows]
        online_speedups = [row["online_speedup_pim_vs_cpu"] for row in rows]
        missing_pim = [
            label_db_size(row["db_gib"])
            for row in rows
            if not math.isfinite(row["pim_answer_ms"])
        ]

        md_lines.extend(
            [
                "## Headline Numbers",
                "",
                f"- CPU Answer share of online latency: {format_range(cpu_shares, 1)}%",
                f"- PIM Answer share of online latency: {format_range(pim_shares, 1)}%",
                f"- CPU achieved Answer bandwidth: {format_range(cpu_bw, 2)} GiB/s",
                f"- PIM achieved total Answer bandwidth: {format_range(pim_total_bw, 2)} GiB/s",
                f"- PIM achieved kernel-only bandwidth: {format_range(pim_kernel_bw, 2)} GiB/s",
                f"- Online speedup with PIM Answer (vs CPU Answer): {format_range(online_speedups, 2)}x",
            ]
        )
        if math.isfinite(cpu_speedup):
            md_lines.append(f"- CPU scaling speedup: {cpu_speedup:.2f}x")
        if math.isfinite(pim_speedup):
            md_lines.append(f"- PIM scaling speedup: {pim_speedup:.2f}x")
        if missing_pim:
            md_lines.append(
                "- Missing PIM DB points: "
                + ", ".join(missing_pim)
                + " GiB. These typically exceed MRAM capacity for the requested DPU count."
            )

        md_lines.extend(
            [
                "",
                "## Per-Size Table",
                "",
                "| DB GiB | CPU Answer ms | PIM Answer ms | Online Speedup x | CPU Answer Share % | PIM Answer Share % | CPU BW GiB/s | PIM Total BW GiB/s | PIM Kernel BW GiB/s |",
                "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for row in rows:
            md_lines.append(
                "| "
                + " | ".join(
                    [
                        f"{row['db_gib']:.0f}",
                        f"{row['cpu_answer_ms']:.2f}",
                        f"{row['pim_answer_ms']:.2f}" if math.isfinite(row["pim_answer_ms"]) else "n/a",
                        f"{row['online_speedup_pim_vs_cpu']:.2f}" if math.isfinite(row["online_speedup_pim_vs_cpu"]) else "n/a",
                        f"{row['cpu_answer_share_pct']:.1f}",
                        f"{row['pim_answer_share_pct']:.1f}" if math.isfinite(row["pim_answer_share_pct"]) else "n/a",
                        f"{row['cpu_bw_gib_s']:.2f}",
                        f"{row['pim_total_bw_gib_s']:.2f}" if math.isfinite(row["pim_total_bw_gib_s"]) else "n/a",
                        f"{row['pim_kernel_bw_gib_s']:.2f}" if math.isfinite(row["pim_kernel_bw_gib_s"]) else "n/a",
                    ]
                )
                + " |"
            )

    (output_dir / "benchmark_summary.md").write_text("\n".join(md_lines) + "\n")


def require_families(
    db_families: dict[str, list[BenchRecord]],
    scaling_families: dict[str, list[BenchRecord]],
) -> None:
    required_db = [
        FAMILY_QUERY_DB,
        FAMILY_ANSWER_CPU_DB,
        FAMILY_DECODE_DB,
        FAMILY_ANSWER_PIM_DB,
        FAMILY_ANSWER_PIM_DB_NORMAL,
        FAMILY_ANSWER_PIM_DB_RNS,
    ]
    required_scaling = [FAMILY_ANSWER_DPUS]
    missing = [
        family
        for family in [*required_db, *required_scaling]
        if family not in db_families and family not in scaling_families
    ]
    if missing:
        raise SystemExit(f"Missing benchmark families in input data: {', '.join(sorted(missing))}")


def main() -> None:
    args = parse_args()
    configure_matplotlib()

    db_size_path = resolve_input_path(args.results_dir, args.db_size_json, "db_size.json")
    scaling_path = resolve_input_path(args.results_dir, args.scaling_json, "scaling.json")
    if not db_size_path.exists():
        raise SystemExit(f"Missing DB-size benchmark input: {db_size_path}")
    if not scaling_path.exists():
        raise SystemExit(f"Missing scaling benchmark input: {scaling_path}")

    args.output_dir.mkdir(parents=True, exist_ok=True)

    db_families = records_by_family(load_records(db_size_path))
    scaling_families = records_by_family(load_records(scaling_path))
    require_families(db_families, scaling_families)

    plot_answer_size_comparison(
        args.output_dir / "answer_cpu_vs_pim_db_size.png",
        db_families[FAMILY_ANSWER_CPU_DB],
        db_families[FAMILY_ANSWER_PIM_DB_NORMAL],
        db_families[FAMILY_ANSWER_PIM_DB],
        db_families[FAMILY_ANSWER_PIM_DB_RNS],
    )
    plot_online_breakdown(
        args.output_dir / "online_breakdown_cpu_vs_pim.png",
        db_families[FAMILY_QUERY_DB],
        db_families[FAMILY_ANSWER_CPU_DB],
        db_families[FAMILY_DECODE_DB],
        db_families[FAMILY_ANSWER_PIM_DB],
    )
    plot_answer_scaling(
        args.output_dir / "answer_scaling.pdf",
        db_families[FAMILY_ANSWER_CPU_DB],
        db_families[FAMILY_ANSWER_PIM_DB_NORMAL],
        db_families[FAMILY_ANSWER_PIM_DB],
        db_families[FAMILY_ANSWER_PIM_DB_RNS],
        scaling_families[FAMILY_ANSWER_DPUS],
    )
    write_summary(
        args.output_dir,
        db_families[FAMILY_QUERY_DB],
        db_families[FAMILY_ANSWER_CPU_DB],
        db_families[FAMILY_DECODE_DB],
        db_families[FAMILY_ANSWER_PIM_DB],
        scaling_families.get(FAMILY_ANSWER_THREADS, []),
        scaling_families[FAMILY_ANSWER_DPUS],
    )

    print(f"Saved plots and summary to: {args.output_dir}")


if __name__ == "__main__":
    main()
