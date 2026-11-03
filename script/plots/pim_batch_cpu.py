#!/usr/bin/env python3
"""Compare existing PIM batch sweeps with the CPU EMVP scaling experiment.

No hardware runs are performed. The supported comparison is the 1 GiB logical
workload (16,384 rows, 54 encoded blocks, 385 columns/block) on 509 DPUs.
CPU x coordinates are concurrent queries, while PIM x coordinates are logical
batch sizes. Only CPU concurrency points actually recorded are plotted.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
import statistics
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import ScalarFormatter
from common import DIAGNOSTICS, latest

ROOT = Path(__file__).resolve().parents[2]
PLOT_ROOT = ROOT / "benchmarks/plots"
DEFAULT_PIM = DIAGNOSTICS / "pim_batch/qps_sweep128_20260927/summary.json"
DEFAULT_CPU = latest("concurrency") / "cpu" / "db_1_gib.json"
STEM = "batch_variants_vs_cpu"
CPU_X = (1, 2, 4, 8, 16, 32, 64)
TICKS = (*CPU_X, 128)
LAYOUT = {"nr_dpus": 509, "rows": 16384, "blocks": 54, "block_cols": 385}
SERIES = {
    "qps4": (16, "PIM four-query tile · capacity 16", "#2166ac", "-"),
    "fused8_cap16": (16, "PIM fused-eight tile · capacity 16", "#16856b", "--"),
    "fused8_cap64": (64, "PIM fused-eight tile · capacity 64", "#16856b", "-"),
}
CPU_NAME = re.compile(
    r"BM_ConcurrentAnswer/m_rows:(\d+)/l_cols:(\d+)/"
    r"threads_per_query:(\d+)/real_time/threads:(\d+)"
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def finite(value, label, *, zero=False):
    number = float(value)
    require(math.isfinite(number) and (number >= 0 if zero else number > 0),
            f"Invalid {label}: {value}")
    return number


def near(actual, expected, label):
    require(math.isclose(actual, expected, rel_tol=3e-8, abs_tol=1e-7),
            f"Inconsistent {label}: {actual} != {expected}")


def read_json(path):
    require(path.is_file() and not path.is_symlink(), f"Expected regular input: {path}")
    return json.loads(path.read_text())


def provenance(path):
    return {
        "path": str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path),
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "file_modified_utc": datetime.fromtimestamp(path.stat().st_mtime, timezone.utc).isoformat(),
    }


def load_cpu(path):
    data = read_json(path)
    require(data["context"]["num_cpus"] == 64, "Expected the recorded 64-CPU scaling host")
    aggregates = {}
    for row in data["benchmarks"]:
        match = CPU_NAME.fullmatch(row.get("run_name", ""))
        require(match is not None, "Unsupported CPU benchmark name")
        rows, cols, workers, concurrency = map(int, match.groups())
        require((rows, cols, workers) == (16384, 16384, 1),
                "CPU logical dimensions or threads/query do not match the supported experiment")
        require(concurrency in CPU_X and row["threads"] == concurrency,
                "Unexpected CPU concurrency/thread count")
        require(row.get("run_type") == "aggregate" and row.get("repetitions") == 3,
                "Expected CPU aggregates over three repetitions")
        require(not row.get("error_occurred", False), "CPU benchmark reported an error")
        aggregate = row.get("aggregate_name")
        require(aggregate in ("mean", "median", "stddev", "cv"), "Unknown CPU aggregate")
        require(row["name"] == row["run_name"] + "_" + aggregate, "CPU aggregate name mismatch")
        if aggregate not in ("mean", "stddev"):
            continue
        key = concurrency, aggregate
        require(key not in aggregates, "Duplicate CPU mean/stddev aggregate")
        # Google Benchmark applies stddev to constant counters too: those are zero.
        near(float(row["concurrency"]), concurrency if aggregate == "mean" else 0,
             "CPU concurrency counter")
        near(float(row["threads_per_query"]), 1 if aggregate == "mean" else 0,
             "CPU threads/query counter")
        aggregates[key] = finite(row["items_per_second"], "CPU QPS", zero=aggregate == "stddev")
    require(set(aggregates) == {(x, stat) for x in CPU_X for stat in ("mean", "stddev")},
            "CPU mean/stddev points must be exactly 1,2,4,8,16,32,64")
    points = [{"x": x, "qps": aggregates[x, "mean"], "stddev_qps": aggregates[x, "stddev"],
               "samples": 3, "concurrency": x, "threads_per_query": 1} for x in CPU_X]
    return data["context"], points


def load_pim(path):
    data = read_json(path)
    require(data.get("status") == "COMPLETE", "PIM sweep summary is not COMPLETE")
    require(not data.get("failed_runs") and not data.get("pending_artifacts"),
            "PIM summary has failed or pending runs")
    require(set(data["required_kernels"]) == set(SERIES), "Unexpected required PIM kernels")
    require(data["qps_formula"] == "1000 * logical_batch / mean(batch_total_ms)",
            "Unsupported PIM QPS formula")
    kernels = data["performance"]["509"]
    require(set(kernels) == set(SERIES), "Expected all three validated main PIM kernels")
    runs = {run["name"]: run for run in data["successful_runs"]}
    require(len(runs) == len(data["successful_runs"]), "Duplicate PIM run name")
    points, totals, baseline_qps = {}, [], []
    for label, (capacity, _, _, _) in SERIES.items():
        kernel = kernels[label]
        names = kernel["process_names"]
        require(kernel["complete_two_sweeps"] and len(set(names)) == 2,
                f"Incomplete PIM sweeps: {label}")
        require(kernel["sweep_directions"] == {"ascending": 1, "descending": 1},
                "Expected opposite-order PIM sweeps")
        for name in names:
            run = runs[name]
            require(run["phase"] == "performance" and run["kernel_label"] == label and
                    run["layout"] == LAYOUT and run["capacity"] == capacity and
                    run["repetitions"] == 1 and run["measured_cases"] == 128 and
                    sorted(run["batch_sizes"]) == list(range(1, 129)) and not run["cpu_checked"],
                    f"Unexpected PIM performance configuration: {name}")
        require(set(kernel["batches"]) == {str(x) for x in range(1, 129)},
                "PIM batch points must be exactly 1..128")
        points[label] = []
        for x in range(1, 129):
            row = kernel["batches"][str(x)]
            require(row["batch_size"] == x and row["samples"] == 2 and
                    row["launch_capacity"] == capacity and
                    row["launch_count"] == math.ceil(x / capacity) and
                    sorted(row["run_names"]) == sorted(names), "PIM batch metadata mismatch")
            qps = finite(row["qps"], "PIM QPS")
            total = finite(row["batch_total_ms"]["mean"], "PIM total time")
            near(qps, 1000 * x / total, "PIM QPS formula")
            low, high = [finite(v, "PIM QPS range") for v in row["batch_qps_sample_range"]]
            require(low <= qps + 1e-7 and qps <= high + 1e-7, "PIM mean outside sample range")
            near(low, 1000 * x / finite(row["batch_total_ms"]["max"], "PIM max time"), "PIM lower range")
            near(high, 1000 * x / finite(row["batch_total_ms"]["min"], "PIM min time"), "PIM upper range")
            points[label].append({"x": x, "qps": qps, "sample_min_qps": low,
                                  "sample_max_qps": high, "samples": 2,
                                  "launch_capacity": capacity, "launch_count": row["launch_count"],
                                  "mean_batch_total_ms": total})
        process_totals = [finite(t, "PIM baseline time") for t in kernel["baseline_process_total_ms"]]
        process_qps = [finite(q, "PIM baseline QPS") for q in kernel["baseline_process_qps"]]
        require(len(process_totals) == len(process_qps) == 2, "Expected two baseline totals per kernel")
        for time, qps in zip(process_totals, process_qps):
            near(qps, 128000 / time, "PIM baseline QPS")
        near(statistics.mean(process_totals), kernel["batches"]["128"]["seq_total_ms"]["mean"],
             "PIM baseline mean time")
        totals.extend(process_totals)
        baseline_qps.extend(process_qps)
    baseline = {"qps": 128000 / statistics.mean(totals), "sample_min_qps": min(baseline_qps),
                "sample_max_qps": max(baseline_qps), "samples": 6,
                "formula": "128000 / mean(sequential 128-query total_ms across six processes)",
                "process_total_ms": totals}
    return data, points, baseline


def outputs(directory, inputs):
    directory = directory.absolute()
    require(directory.resolve().is_relative_to(PLOT_ROOT.resolve()) and directory.resolve() != PLOT_ROOT.resolve(),
            "Output directory must be a subdirectory of benchmarks/plots")
    require(not any(parent.is_symlink() for parent in (directory, *directory.parents)),
            "Output directory cannot contain symlinks")
    directory.mkdir(parents=True, exist_ok=True)
    paths = {ext: directory / f"{STEM}.{ext}" for ext in ("png", "pdf", "csv", "json")}
    for path in paths.values():
        require(path.resolve() not in {p.resolve() for p in inputs}, "Output collides with input")
        require(not path.is_symlink() and (not path.exists() or (path.is_file() and path.stat().st_nlink == 1)),
                f"Refusing linked or nonregular output: {path}")
    return paths


def plot(pim, cpu, baseline, paths):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11,
                         "axes.titlesize": 14, "axes.labelsize": 12,
                         "pdf.fonttype": 42, "ps.fonttype": 42})
    fig, ax = plt.subplots(figsize=(12.0, 7.6))
    fig.subplots_adjust(left=0.085, right=0.97, bottom=0.24, top=0.86)
    handles = []
    for label, (_, display, color, style) in SERIES.items():
        values = pim[label]
        xs = [v["x"] for v in values]
        ax.fill_between(xs, [v["sample_min_qps"] for v in values],
                        [v["sample_max_qps"] for v in values], color=color, alpha=0.13, linewidth=0)
        line, = ax.plot(xs, [v["qps"] for v in values], color=color, linestyle=style,
                        linewidth=2.0, label=display)
        handles.append(line)
    cpu_handle = ax.errorbar([v["x"] for v in cpu], [v["qps"] for v in cpu],
                            yerr=[v["stddev_qps"] for v in cpu], color="#d5791b", marker="o",
                            linewidth=2.2, markersize=6, capsize=4, elinewidth=1.5,
                            label="CPU concurrent queries · 1 thread/query", zorder=5)
    baseline_line = ax.axhline(baseline["qps"], color="#777777", linestyle=":", linewidth=1.7,
                              label=f"PIM single-query baseline · {baseline['qps']:.2f} QPS")
    ax.set_xscale("log", base=2)
    ax.set_xticks(TICKS)
    ax.xaxis.set_major_formatter(ScalarFormatter())
    ax.set_xlim(0.94, 141)
    ax.set_ylim(0, 180)
    ax.set_yticks(range(0, 181, 20))
    ax.set_xlabel("PIM logical batch size / CPU concurrent queries", labelpad=9)
    ax.set_ylabel("Throughput (queries/s)")
    ax.grid(axis="y", color="#dddddd", linewidth=0.7)
    ax.grid(axis="x", color="#e9e9e9", linewidth=0.6)
    ax.set_axisbelow(True)
    for edge in ("top", "right"):
        ax.spines[edge].set_visible(False)
    ax.legend(handles=[cpu_handle, *handles, baseline_line], loc="upper left",
              frameon=True, facecolor="white", edgecolor="#dddddd", fontsize=10,
              borderpad=0.8, labelspacing=0.65)
    fig.suptitle("CPU and three PIM batch variants", y=0.965, fontsize=16, weight="bold")
    fig.text(0.5, 0.915, "1 GiB logical database · 509 DPUs · encoded shape 16,384 × 54 × 385",
             ha="center", fontsize=11.5, color="#444444")
    ax.annotate(f"CPU: {cpu[-1]['qps']:.2f} QPS at 64\nNo CPU measurement at 128",
                xy=(64, cpu[-1]["qps"]), xytext=(17, 127), fontsize=10, color="#a95508",
                arrowprops={"arrowstyle": "-", "color": "#a95508", "lw": 0.9})
    ax.annotate(f"Batch 128: {pim['fused8_cap64'][-1]['qps']:.2f} QPS",
                xy=(128, pim["fused8_cap64"][-1]["qps"]), xytext=(38, 68),
                fontsize=10, color="#126b56",
                arrowprops={"arrowstyle": "-", "color": "#126b56", "lw": 0.9})
    caption = (
        "CPU: simultaneous independent queries, one thread each (3 repetitions, ±1 SD). "
        "PIM: logical batches 1–128 (2 sweeps, shaded min–max).\n"
        "Batches above a kernel’s capacity use multiple launches. CPU stops at concurrency 64; "
        "connecting lines do not add measurements.\n"
        "Timing differs: CPU includes Answer result allocation; PIM includes pack, transfers, launches "
        "and configuration, excluding outer copies/validation.\n"
        "Both exclude matrix setup and preload. Sources: CPU scaling 2026-09-15; PIM batch sweep 2026-09-27."
    )
    fig.text(0.085, 0.025, caption, ha="left", va="bottom", fontsize=8.7,
             color="#444444", linespacing=1.65)
    for extension in ("png", "pdf"):
        fig.savefig(paths[extension], dpi=220, facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pim-summary", type=Path, default=DEFAULT_PIM)
    parser.add_argument("--cpu-json", type=Path, default=DEFAULT_CPU)
    parser.add_argument("--output-dir", type=Path, default=PLOT_ROOT / "pim_batch_cpu")
    args = parser.parse_args()
    pim_path, cpu_path = args.pim_summary.absolute(), args.cpu_json.absolute()
    cpu_context, cpu = load_cpu(cpu_path)
    report, pim, baseline = load_pim(pim_path)
    # GetSlsnParams(128, 1.25, 16384, 16384), utils.cpp generic branch:
    initial_k = math.ceil(16384 * (1.25 - 1))
    block_cols = 1 + math.floor(initial_k * math.log2(initial_k) / 128)
    blocks = math.ceil((16384 + initial_k) / block_cols)
    require((blocks, block_cols) == (LAYOUT["blocks"], LAYOUT["block_cols"]),
            "Unsupported encoded workload dimensions")
    source_paths = [ROOT / "src/emvp/apps/benchmark.cpp", ROOT / "src/emvp/src/utils/utils.cpp",
                    ROOT / "src/emvp/src/slsn_mvp.cpp", ROOT / "script/impress/experiments/concurrency.py"]
    paths = outputs(args.output_dir, [pim_path, cpu_path, *source_paths])
    metadata = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "plot_script": provenance(Path(__file__).resolve()),
        "inputs": {"pim_summary": provenance(pim_path), "cpu_scaling": provenance(cpu_path)},
        "shape_source_files": [provenance(path) for path in source_paths],
        "workload": {"logical_db_gib": 1, "logical_rows": 16384, "logical_cols": 16384,
                     "encoded_rows": 16384, "encoded_blocks": blocks, "encoded_block_cols": block_cols,
                     "encoded_cols": blocks * block_cols, "modulus": 65537, "pim_dpus": 509,
                     "match_basis": "CPU run_name provides m_rows=l_cols=16384. benchmark.cpp uses security=128, expansion=1.25, p=65537 and GetSlsnParams; utils.cpp derives k0=4096, b=385, s=54, n=20790. These match all six PIM performance run layouts. Shape equivalence does not assert identical input bytes.",
                     "historical_cpu_build_note": "Encoding parameters are inferred from the repository benchmark sources; the historical CPU JSON does not record encoded dimensions or its executable hash."},
        "cpu_context": cpu_context,
        "pim_experiment_date": "2026-09-27 (recorded experiment directory; summary has no run timestamps)",
        "x_axis": "PIM logical batch size / CPU concurrent queries",
        "x_scale": "log2", "x_ticks": list(TICKS), "y_axis": "queries/s", "axes_count": 1,
        "pim_qps_formula": report["qps_formula"],
        "cpu_qps_formula": "Recorded Google Benchmark mean items_per_second, used directly without multiplication by concurrency",
        "uncertainty": {"cpu": "±1 standard deviation of items_per_second across three repetitions",
                        "pim": "Observed min/max of two opposite-order sweeps; not a confidence interval"},
        "timing_scope": {"pim": report["timing_scope"],
                         "cpu": "Google Benchmark real-time BM_ConcurrentAnswer loop, including SlsnMVP::Answer and result allocation/destruction; excludes shared matrix/query setup and explicit warmup.",
                         "comparison": "CPU concurrency and PIM logical batching have different scheduling and timing boundaries; this is a throughput comparison, not matched per-request latency."},
        "cpu_points": cpu, "pim_series": pim, "pim_single_query_baseline": baseline,
        "cpu_128": "Not measured; not extrapolated",
        "outputs": {ext: str(path.relative_to(ROOT)) for ext, path in paths.items()},
    }
    fields = ["series", "x_kind", "x", "qps", "stddev_qps", "sample_min_qps", "sample_max_qps",
              "samples", "concurrency", "threads_per_query", "launch_capacity", "launch_count", "mean_batch_total_ms"]
    with paths["csv"].open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for label, points in pim.items():
            writer.writerows({"series": label, "x_kind": "logical_batch_size", **point} for point in points)
        writer.writerows({"series": "cpu", "x_kind": "concurrent_queries", **point} for point in cpu)
        writer.writerow({"series": "pim_single_query", "x_kind": "horizontal_reference",
                         **{key: baseline[key] for key in ("qps", "sample_min_qps", "sample_max_qps", "samples")}})
    paths["json"].write_text(json.dumps(metadata, indent=2) + "\n")
    plot(pim, cpu, baseline, paths)
    for path in paths.values():
        print(path.relative_to(ROOT))
    print(f"Validated {sum(map(len, pim.values()))} PIM points and {len(cpu)} CPU points; no hardware run.")


if __name__ == "__main__":
    main()
