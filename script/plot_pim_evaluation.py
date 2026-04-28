#!/usr/bin/env python3
"""Generate the 1x4 horizontal PIM evaluation figure.

Subplots:
  (a) Kernel Efficiency        – cycles/MAC bars, MRAM bandwidth % line (right y-axis)
  (b) Tasklets vs Kernel Time  – bars per kernel, speedup line (right y-axis)
  (c) DPUs vs Latency Breakdown – Fermat & RNS stacked bars (3 phases), speedup lines
  (d) DB Size vs Latency Breakdown – grouped-stacked: CPU | Fermat | RNS, speedup lines

Inputs:  Google Benchmark JSON files (db_size.json, scaling.json, tasklet.json,
         profile.json). profile.json carries BM_PimKernelProfile* records that
         source subplot (a); it is optional but required for accurate cycles/MAC
         and MRAM-BW numbers.
Output:  pim_evaluation.pdf
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch
from matplotlib.lines import Line2D


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
TIME_UNIT_TO_MS = {"ns": 1e-6, "us": 1e-3, "ms": 1.0, "s": 1000.0}

# DPU clock frequency in GHz (UPMEM v1B: 400 MHz)
DPU_CLOCK_GHZ = 0.400
# Peak MRAM bandwidth per DPU in MB/s (~800 MB/s)
DPU_PEAK_MRAM_MBS = 800.0

# Benchmark family names
FAMILY_TASKLET_FERMAT = "BM_PimTaskletScaleFermat"
FAMILY_TASKLET_NORMAL = "BM_PimTaskletScaleNormal"
FAMILY_TASKLET_RNS = "BM_PimTaskletScaleRns"

FAMILY_DPU_SCALE = "BM_PimAnswerDpusScale"
FAMILY_DPU_SCALE_NORMAL = "BM_PimAnswerDpusScaleNormal"
FAMILY_DPU_SCALE_RNS = "BM_PimAnswerDpusScaleRns"

FAMILY_ANSWER_CPU_DB = "BM_AnswerDbPreset"
FAMILY_ANSWER_PIM_DB = "BM_PimAnswerDbPreset"
FAMILY_ANSWER_PIM_DB_NORMAL = "BM_PimAnswerDbPresetNormal"
FAMILY_ANSWER_PIM_DB_RNS = "BM_PimAnswerDbPresetRns"

# Perf-instrumented kernels (read DPU-side PROF_* counters)
FAMILY_PROFILE_NORMAL = "BM_PimKernelProfileNormal"
FAMILY_PROFILE_FERMAT = "BM_PimKernelProfileFermat"
FAMILY_PROFILE_RNS = "BM_PimKernelProfileRns"

# Colours (consistent across all subplots)
COLOR_NAIVE = "#fe7070"
COLOR_FERMAT = "#6db1ff"
COLOR_RNS = "#00c2a8"
COLOR_CPU = "#dfe3e8"
COLOR_PHASE_H2D = "#fff3d9"
COLOR_PHASE_D2H = "#fcfcca"
COLOR_SPEEDUP_NAIVE = COLOR_NAIVE
COLOR_SPEEDUP_FERMAT = COLOR_FERMAT
COLOR_SPEEDUP_RNS = COLOR_RNS
COLOR_SPEEDUP = "#2B2B2B"


# Raw phases that get merged into the 3 display phases
RAW_PHASES_H2D = ["pack_query_ms", "h2d_query_ms"]
RAW_PHASES_KERNEL = ["kernel_ms"]
RAW_PHASES_D2H = ["d2h_result_ms", "result_reconstruct_ms", "unpack_ms"]

PHASE_NAMES = ["Process H2D", "Kernel", "Process D2H"]
PHASE_RAW = [RAW_PHASES_H2D, RAW_PHASES_KERNEL, RAW_PHASES_D2H]

# Kernel colour matches the kernel identity colour from subplots (a)/(b)
FERMAT_PHASE_COLORS = [COLOR_PHASE_H2D, COLOR_FERMAT, COLOR_PHASE_D2H]
RNS_PHASE_COLORS = [COLOR_PHASE_H2D, COLOR_RNS, COLOR_PHASE_D2H]

# Visual weight controls
BAR_EDGE_LINEWIDTH = 2
LINE_PLOT_LINEWIDTH = 2.5
AXIS_BORDER_LINEWIDTH = 1.5
BAR_ALPHA = 1


# ---------------------------------------------------------------------------
# Data helpers
# ---------------------------------------------------------------------------
@dataclass
class Record:
    family: str
    run_name: str
    time_ms: float
    metrics: dict[str, float] = field(default_factory=dict)

    def m(self, key: str, default: float = math.nan) -> float:
        v = self.metrics.get(key, default)
        try:
            return float(v)
        except (TypeError, ValueError):
            return default


def number(value: Any, default: float = math.nan) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def load_records(path: Path) -> list[Record]:
    data = json.loads(path.read_text())
    rows = data["benchmarks"] if isinstance(data, dict) else data

    # Prefer aggregate means when available
    chosen: dict[str, dict] = {}
    for row in rows:
        name = str(row.get("run_name") or row.get("name") or "")
        if not name:
            continue
        if row.get("aggregate_name") == "mean":
            chosen[name] = row
        elif name not in chosen:
            chosen[name] = row

    records = []
    for row in chosen.values():
        if row.get("error_occurred"):
            continue
        name = str(row.get("run_name") or row.get("name") or "")
        time_ms = number(row.get("time_ms"))
        if not math.isfinite(time_ms):
            real_time = number(row.get("real_time"))
            if not math.isfinite(real_time):
                continue
            unit = str(row.get("time_unit", "ns")).strip()
            factor = TIME_UNIT_TO_MS.get(unit)
            if factor is None:
                continue
            time_ms = real_time * factor
        metrics = {k: v for k, raw in row.items() if math.isfinite(v := number(raw))}
        family = str(row.get("family") or name.split("/")[0])
        records.append(Record(family=family, run_name=name, time_ms=time_ms, metrics=metrics))
    return records


def by_family(records: list[Record]) -> dict[str, list[Record]]:
    fam: dict[str, list[Record]] = {}
    for r in records:
        fam.setdefault(r.family, []).append(r)
    return fam


def indexed(records: list[Record], key: str) -> dict[float, Record]:
    out: dict[float, Record] = {}
    for r in records:
        v = r.m(key)
        if math.isfinite(v):
            out[round(v, 4)] = r
    return out


def safe_div(a: float, b: float) -> float:
    return a / b if math.isfinite(a) and math.isfinite(b) and b else math.nan


# ---------------------------------------------------------------------------
# Matplotlib setup
# ---------------------------------------------------------------------------
def configure_matplotlib() -> None:
    try:
        plt.style.use("seaborn-v0_8-whitegrid")
    except OSError:
        pass
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Helvectica","EB Garamond", "Garamond", "DejaVu Serif"],
        "font.size": 30,
        "text.color": "black",
        "axes.labelcolor": "black",
        "axes.edgecolor": "black",
        "axes.titlecolor": "black",
        "xtick.color": "black",
        "ytick.color": "black",
        "axes.titlesize": 30,
        "axes.titleweight": "semibold",
        "axes.titlepad": 18,
        "axes.labelsize": 30,
        "legend.fontsize": 20,
        "xtick.major.pad": 10,
        "ytick.major.pad": 10,
    })


def style_axis(ax: plt.Axes) -> None:
    """Apply consistent axis styling."""
    for spine in ax.spines.values():
        spine.set_linewidth(AXIS_BORDER_LINEWIDTH)
        spine.set_visible(True)
    ax.tick_params(axis="both", which="major", direction="in", length=8, width=2)
    ax.tick_params(axis="both", which="minor", bottom=False, left=False)
    ax.grid(True, axis="both", alpha=0.25, color="black", linestyle="dotted")
    ax.set_ylim(bottom=0)


def style_speedup_axis(ax2: plt.Axes) -> None:
    """Style the right-hand speedup axis."""
    ax2.set_ylabel("Speedup", color="black")
    ax2.tick_params(axis="y", colors="black", direction="in", length=8, width=2)
    ax2.spines["right"].set_color("black")
    ax2.spines["right"].set_linewidth(AXIS_BORDER_LINEWIDTH)
    ax2.set_ylim(bottom=0)


def _nice_step(raw_step: float) -> float:
    """Round a raw step size to a 'nice' value (1, 2, 2.5, 5 × 10^n)."""
    if raw_step <= 0:
        return 1.0
    exponent = math.floor(math.log10(raw_step))
    fraction = raw_step / (10 ** exponent)
    if fraction <= 1.0:
        nice = 1.0
    elif fraction <= 2.0:
        nice = 2.0
    elif fraction <= 2.5:
        nice = 2.5
    elif fraction <= 5.0:
        nice = 5.0
    else:
        nice = 10.0
    return nice * (10 ** exponent)


def _fmt_tick(val: float) -> str:
    """Format tick: integer if whole, else 1 decimal place."""
    if val == int(val):
        return f"{int(val)}"
    return f"{val:.1f}"


def align_y_axes(ax_left: plt.Axes, ax_right: plt.Axes, n_ticks: int = 6) -> None:
    """Align left and right y-axis ticks with nice round numbers.
    Only the left axis draws grid lines."""
    from matplotlib.ticker import FuncFormatter
    fmt = FuncFormatter(lambda v, _: _fmt_tick(v))

    for ax in (ax_left, ax_right):
        lo, hi = ax.get_ylim()
        raw_step = (hi - lo) / (n_ticks - 1) if n_ticks > 1 else hi
        step = _nice_step(raw_step)
        nice_hi = math.ceil(hi / step) * step
        ticks = np.arange(0, nice_hi + step * 0.5, step)
        ax.set_yticks(ticks)
        ax.set_ylim(0, nice_hi)
        ax.yaxis.set_major_formatter(fmt)

    # Only left axis draws grid; right axis has no grid
    ax_right.grid(False)


# ---------------------------------------------------------------------------
# Subplot (a): Tasklets vs Kernel Time
# ---------------------------------------------------------------------------
def plot_tasklets(ax: plt.Axes, families: dict[str, list[Record]]) -> None:
    kernel_families = [
        (FAMILY_TASKLET_NORMAL, "Naive", COLOR_NAIVE),
        (FAMILY_TASKLET_FERMAT, "Fermat", COLOR_FERMAT),
        (FAMILY_TASKLET_RNS, "RNS", COLOR_RNS),
    ]

    # Only plot these tasklet counts
    allowed_tasklets = {1, 2, 4, 8, 16}
    all_tasklets: set[int] = set()
    for fam_name, _, _ in kernel_families:
        for r in families.get(fam_name, []):
            t = r.m("tasklets")
            if math.isfinite(t) and int(t) in allowed_tasklets:
                all_tasklets.add(int(t))
    tasklets = sorted(all_tasklets)
    if not tasklets:
        ax.text(0.5, 0.5, "No tasklet data", transform=ax.transAxes, ha="center")
        return

    n_groups = len(tasklets)
    n_kernels = len(kernel_families)
    bar_width = 0.22
    x = np.arange(n_groups, dtype=float)

    for ki, (fam_name, label, color) in enumerate(kernel_families):
        by_tasklet = indexed(families.get(fam_name, []), "tasklets")
        kernel_ms = [by_tasklet[float(t)].m("kernel_ms") if float(t) in by_tasklet else math.nan
                     for t in tasklets]
        offset = (ki - (n_kernels - 1) / 2.0) * bar_width
        ax.bar(x + offset, kernel_ms, bar_width, color=color, edgecolor="black",
               linewidth=BAR_EDGE_LINEWIDTH, alpha=BAR_ALPHA, label=label)

    # One speedup line per kernel, each relative to its own 1-tasklet baseline.
    ax2 = ax.twinx()
    line_style = {
        "Naive":  ("o", COLOR_SPEEDUP_NAIVE,  "-."),
        "Fermat": ("D", COLOR_SPEEDUP_FERMAT, "--"),
        "RNS":    ("s", COLOR_SPEEDUP_RNS,    ":"),
    }
    drew_any = False
    for ki, (fam_name, label, _) in enumerate(kernel_families):
        by_t = indexed(families.get(fam_name, []), "tasklets")
        if 1.0 not in by_t:
            continue
        baseline = by_t[1.0].m("kernel_ms")
        if not (math.isfinite(baseline) and baseline > 0):
            continue
        speedups = [safe_div(baseline, by_t[float(t)].m("kernel_ms"))
                    if float(t) in by_t else math.nan for t in tasklets]
        marker, line_color, ls = line_style.get(label, ("D", COLOR_SPEEDUP, "--"))
        ax2.plot(x, speedups, color=line_color, marker=marker, markersize=8,
                 markeredgecolor="black", markeredgewidth=1.2,
                 linewidth=LINE_PLOT_LINEWIDTH, linestyle=ls,
                 label=f"Speedup ({label})", zorder=5)
        drew_any = True
    if drew_any:
        style_speedup_axis(ax2)

    ax.set_xticks(x)
    ax.set_xticklabels([str(t) for t in tasklets])
    ax.set_xlabel("#PIM Threads")
    ax.set_ylabel("Time (ms)")
    ax.set_title("(b) PIM Threads Scaling")
    style_axis(ax)
    align_y_axes(ax, ax2)


# ---------------------------------------------------------------------------
# Subplot (b): Kernel Efficiency — Cycles/MAC + MRAM BW%
# ---------------------------------------------------------------------------
def plot_kernel_efficiency(ax: plt.Axes, families: dict[str, list[Record]]) -> None:
    """
    Consumes BM_PimKernelProfile* records produced by the perf-instrumented
    DPU kernels. Each record carries per-DPU counters read back from
    __host arrays:
      - cycles_dpu       = max(PROF_cycles) across tasklets, mean across DPUs
      - mram_read_bytes  = sum(PROF_mram_read_bytes), mean across DPUs
      - mac_count        = sum(PROF_mac_count), mean across DPUs

    Metrics plotted:
      - Cycles / MAC  = cycles_dpu / mac_count
      - MRAM BW %     = (mram_read_bytes / (cycles_dpu / f_dpu)) / peak_MBs * 100

    No wall-clock or host-estimated byte counts are used; everything is what
    the DPU kernel itself observed.
    """
    kernel_sources = [
        (FAMILY_PROFILE_NORMAL, "Naive", COLOR_NAIVE),
        (FAMILY_PROFILE_FERMAT, "Fermat", COLOR_FERMAT),
        (FAMILY_PROFILE_RNS, "RNS", COLOR_RNS),
    ]

    records: list[Record | None] = []
    for fam_name, _, _ in kernel_sources:
        recs = families.get(fam_name, [])
        records.append(recs[0] if recs else None)

    if all(r is None for r in records):
        ax.text(0.5, 0.5, "No profile counters\n(run BM_PimKernelProfile*)",
                transform=ax.transAxes, ha="center", va="center")
        return

    labels = []
    cycles_per_mac: list[float] = []
    bw_pct: list[float] = []

    f_dpu_hz = DPU_CLOCK_GHZ * 1e9
    for (fam_name, label, _), r in zip(kernel_sources, records):
        labels.append(label)
        if r is None:
            cycles_per_mac.append(math.nan)
            bw_pct.append(math.nan)
            continue

        cycles = r.m("cycles_dpu")
        macs = r.m("mac_count")
        read_bytes = r.m("mram_read_bytes")

        c_mac = cycles / macs if macs > 0 else math.nan
        cycles_per_mac.append(c_mac)

        kernel_s = cycles / f_dpu_hz if cycles > 0 else 0.0
        achieved_mbs = (read_bytes / kernel_s) / 1e6 if kernel_s > 0 else 0.0
        bw_pct.append(100.0 * achieved_mbs / DPU_PEAK_MRAM_MBS)

    x = np.arange(len(labels), dtype=float)
    bar_width = 0.5
    colors = [COLOR_NAIVE, COLOR_FERMAT, COLOR_RNS]

    bars = ax.bar(x, cycles_per_mac, bar_width, color=colors, edgecolor="black",
                  linewidth=BAR_EDGE_LINEWIDTH, alpha=BAR_ALPHA)
    # Annotate bars with values
    for bar, val in zip(bars, cycles_per_mac):
        if math.isfinite(val):
            ax.text(bar.get_x() + bar.get_width() / 2.0, bar.get_height(),
                    f"{val:.0f}", ha="center", va="bottom", fontsize=12)

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_xlabel("DPU kernel")
    ax.set_ylabel("Cycles / MAC")
    ax.set_title("(a) Kernel Efficiency")

    # MRAM bandwidth % on right axis
    ax2 = ax.twinx()
    ax2.plot(x, bw_pct, color=COLOR_SPEEDUP, marker="D", markersize=6,
             linewidth=LINE_PLOT_LINEWIDTH, linestyle="--", zorder=5)
    for xi, val in zip(x, bw_pct):
        if math.isfinite(val):
            ax2.annotate(f"{val:.0f}%", (xi, val), textcoords="offset points",
                         xytext=(0, 8), ha="center", fontsize=14, color=COLOR_SPEEDUP)
    ax2.set_ylabel("MRAM BW (% of peak)", color="black")
    ax2.tick_params(axis="y", colors="black", direction="in", length=8, width=2)
    ax2.spines["right"].set_color("black")
    ax2.set_ylim(bottom=0)

    style_axis(ax)
    align_y_axes(ax, ax2)


# ---------------------------------------------------------------------------
# Subplot (c): DPUs vs Latency Breakdown + Speedup
# ---------------------------------------------------------------------------
def _merged_phase_value(record: Record, raw_phases: list[str]) -> float:
    """Sum raw phase metrics into a single merged value."""
    total = 0.0
    for phase in raw_phases:
        v = record.m(phase, 0.0)
        if math.isfinite(v):
            total += v
    return total


def _draw_stacked_bars(ax: plt.Axes, x_positions: np.ndarray, records: list[Record],
                       bar_width: float, colors: list[str],
                       kernel_label: str = "Kernel") -> None:
    """Draw 3-phase stacked bars. Legend is built manually by the caller."""
    bottom = np.zeros(len(records))
    for i, (phase_name, raw_phases) in enumerate(zip(PHASE_NAMES, PHASE_RAW)):
        values = np.array([_merged_phase_value(r, raw_phases) for r in records])
        ax.bar(x_positions, values, bar_width, bottom=bottom, color=colors[i],
               edgecolor="black", linewidth=BAR_EDGE_LINEWIDTH, alpha=BAR_ALPHA,
               label="_nolegend_")
        bottom += np.nan_to_num(values, nan=0.0)


def plot_dpu_breakdown(ax: plt.Axes, families: dict[str, list[Record]]) -> None:
    fermat_recs = sorted(families.get(FAMILY_DPU_SCALE, []), key=lambda r: r.m("nr_dpus"))
    rns_recs = sorted(families.get(FAMILY_DPU_SCALE_RNS, []), key=lambda r: r.m("nr_dpus"))

    if not fermat_recs and not rns_recs:
        ax.text(0.5, 0.5, "No DPU scaling data", transform=ax.transAxes, ha="center")
        return

    fermat_by_dpu = indexed(fermat_recs, "nr_dpus")
    rns_by_dpu = indexed(rns_recs, "nr_dpus")

    # Only keep DPU counts where EVERY present series has a value
    required = []
    if fermat_by_dpu:
        required.append(fermat_by_dpu)
    if rns_by_dpu:
        required.append(rns_by_dpu)
    common_keys = sorted(set.intersection(*(set(d) for d in required))) if required else []
    dpus = [int(k) for k in common_keys]
    if not dpus:
        ax.text(0.5, 0.5, "No DPU scaling data", transform=ax.transAxes, ha="center")
        return
    fermat_recs = [fermat_by_dpu[k] for k in common_keys] if fermat_by_dpu else []
    rns_recs_matched = [rns_by_dpu[k] for k in common_keys] if rns_by_dpu else []

    x = np.arange(len(dpus), dtype=float)
    bar_width = 0.30
    gap = bar_width / 2

    # Fermat stacked bars (left)
    if fermat_recs:
        _draw_stacked_bars(ax, x - gap, fermat_recs, bar_width,
                           colors=FERMAT_PHASE_COLORS, kernel_label="Fermat Kernel")

    # RNS stacked bars (right)
    if rns_recs_matched:
        _draw_stacked_bars(ax, x + gap, rns_recs_matched, bar_width,
                           colors=RNS_PHASE_COLORS, kernel_label="RNS Kernel")

    # Speedup lines relative to first DPU count
    ax2 = ax.twinx()
    if fermat_recs:
        baseline = fermat_recs[0].time_ms
        sp = [safe_div(baseline, r.time_ms) for r in fermat_recs]
        ax2.plot(x, sp, color=COLOR_SPEEDUP_FERMAT, marker="D", markersize=8,
                 markeredgecolor="black", markeredgewidth=1.2,
                 linewidth=LINE_PLOT_LINEWIDTH, linestyle="--", label="Speedup (Fermat)", zorder=5)
    if rns_recs_matched:
        rns_baseline = rns_recs_matched[0].time_ms
        if rns_baseline:
            sp_rns = [safe_div(rns_baseline, r.time_ms) for r in rns_recs_matched]
            ax2.plot(x, sp_rns, color=COLOR_SPEEDUP_RNS, marker="s", markersize=8,
                     markeredgecolor="black", markeredgewidth=1.2,
                     linewidth=LINE_PLOT_LINEWIDTH, linestyle=":", label="Speedup (RNS)", zorder=5)
    style_speedup_axis(ax2)

    ax.set_xticks(x)
    ax.set_xticklabels([str(d) for d in dpus])
    ax.set_xlabel("#DPUs")
    ax.set_ylabel("Time (ms)")
    ax.set_title("(c) DPU Scaling")
    style_axis(ax)
    align_y_axes(ax, ax2)


# ---------------------------------------------------------------------------
# Subplot (d): DB Size vs Latency Breakdown — grouped-stacked (CPU | PIM)
# ---------------------------------------------------------------------------
def plot_db_breakdown(ax: plt.Axes, families: dict[str, list[Record]]) -> None:
    fermat_by_db = indexed(families.get(FAMILY_ANSWER_PIM_DB, []), "db_gib")
    rns_by_db = indexed(families.get(FAMILY_ANSWER_PIM_DB_RNS, []), "db_gib")
    cpu_by_db = indexed(families.get(FAMILY_ANSWER_CPU_DB, []), "db_gib")

    # Only keep DB sizes where EVERY present series has a value
    required = [cpu_by_db]
    if fermat_by_db:
        required.append(fermat_by_db)
    if rns_by_db:
        required.append(rns_by_db)
    common = sorted(set.intersection(*(set(d) for d in required))) if required else []
    if not common:
        ax.text(0.5, 0.5, "No DB-size data", transform=ax.transAxes, ha="center")
        return

    db_labels = [f"{int(d)}" for d in common]
    x = np.arange(len(common), dtype=float)
    n_bars = 3  # RNS, Fermat, CPU
    bar_width = 0.25
    offsets = np.array([-bar_width, 0.0, bar_width])

    # RNS stacked bars — left
    rns_recs = [rns_by_db.get(d, Record("", "", 0.0)) for d in common]
    _draw_stacked_bars(ax, x + offsets[0], rns_recs, bar_width,
                       colors=RNS_PHASE_COLORS, kernel_label="RNS Kernel")

    # Fermat stacked bars — center
    fermat_recs = [fermat_by_db.get(d, Record("", "", 0.0)) for d in common]
    _draw_stacked_bars(ax, x + offsets[1], fermat_recs, bar_width,
                       colors=FERMAT_PHASE_COLORS, kernel_label="Fermat Kernel")

    # CPU bars (solid, single colour) — right
    cpu_times = np.array([cpu_by_db[d].time_ms for d in common])
    ax.bar(x + offsets[2], cpu_times, bar_width, color=COLOR_CPU, edgecolor="black",
            linewidth=BAR_EDGE_LINEWIDTH, alpha=BAR_ALPHA, label="CPU")

    # Two speedup lines: Fermat vs CPU and RNS vs CPU
    ax2 = ax.twinx()
    if any(d in fermat_by_db for d in common):
        sp_fermat = [safe_div(cpu_by_db[d].time_ms, fermat_by_db[d].time_ms)
                     if d in fermat_by_db else math.nan for d in common]
        ax2.plot(x, sp_fermat, color=COLOR_SPEEDUP_FERMAT, marker="D", markersize=8,
                 markeredgecolor="black", markeredgewidth=1.2,
                 linewidth=LINE_PLOT_LINEWIDTH, linestyle="--", label="Speedup Fermat", zorder=5)
    if any(d in rns_by_db for d in common):
        sp_rns = [safe_div(cpu_by_db[d].time_ms, rns_by_db[d].time_ms)
                  if d in rns_by_db else math.nan for d in common]
        ax2.plot(x, sp_rns, color=COLOR_SPEEDUP_RNS, marker="s", markersize=8,
                 markeredgecolor="black", markeredgewidth=1.2,
                 linewidth=LINE_PLOT_LINEWIDTH, linestyle=":", label="Speedup RNS", zorder=5)
    style_speedup_axis(ax2)

    ax.set_xticks(x)
    ax.set_xticklabels(db_labels)
    ax.set_xlabel("DB Size (GiB)")
    ax.set_ylabel("Time (ms)")
    ax.set_title("(d) Database Scaling")
    style_axis(ax)
    align_y_axes(ax, ax2)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    repo_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description="PIM evaluation 2x2 figure")
    parser.add_argument("--results-dir", type=Path,
                        default=repo_root / "benchmarks" / "pim" / "json")
    parser.add_argument("--output-dir", type=Path,
                        default=repo_root / "benchmarks" / "pim" / "plots")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    configure_matplotlib()

    # Load all available JSON files
    all_families: dict[str, list[Record]] = {}
    for name in ("db_size.json", "scaling.json", "tasklet.json", "profile.json"):
        path = args.results_dir / name
        if path.exists():
            for fam, recs in by_family(load_records(path)).items():
                all_families.setdefault(fam, []).extend(recs)

    if not all_families:
        raise SystemExit(f"No benchmark data found in {args.results_dir}")

    args.output_dir.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 4, figsize=(40, 8.5))

    plot_kernel_efficiency(axes[0], all_families)
    plot_tasklets(axes[1], all_families)
    plot_dpu_breakdown(axes[2], all_families)
    plot_db_breakdown(axes[3], all_families)

    merged_handles = [
         Patch(facecolor=COLOR_NAIVE, edgecolor="black", linewidth=BAR_EDGE_LINEWIDTH, alpha=BAR_ALPHA, label="Naive"),
         Patch(facecolor=COLOR_FERMAT, edgecolor="black", linewidth=BAR_EDGE_LINEWIDTH, alpha=BAR_ALPHA, label="Fermat"),
         Patch(facecolor=COLOR_RNS, edgecolor="black", linewidth=BAR_EDGE_LINEWIDTH, alpha=BAR_ALPHA, label="RNS"),
         Patch(facecolor=COLOR_CPU, edgecolor="black", linewidth=BAR_EDGE_LINEWIDTH, alpha=BAR_ALPHA, label="CPU"),
         Patch(facecolor=COLOR_PHASE_H2D, edgecolor="black", linewidth=BAR_EDGE_LINEWIDTH, alpha=BAR_ALPHA, label="Process H2D"),
         Patch(facecolor=COLOR_PHASE_D2H, edgecolor="black", linewidth=BAR_EDGE_LINEWIDTH, alpha=BAR_ALPHA, label="Process D2H"),
         Line2D([0], [0], color=COLOR_SPEEDUP, marker="D", linestyle="--", linewidth=LINE_PLOT_LINEWIDTH,
               markersize=6, label="MRAM BW"),
         Line2D([0], [0], color=COLOR_SPEEDUP_NAIVE, marker="o", linestyle="-.",
               linewidth=LINE_PLOT_LINEWIDTH, markersize=6,
               markeredgecolor="black", markeredgewidth=1.0, label="Speedup (Naive)"),
         Line2D([0], [0], color=COLOR_SPEEDUP_FERMAT, marker="D", linestyle="--",
               linewidth=LINE_PLOT_LINEWIDTH, markersize=6,
               markeredgecolor="black", markeredgewidth=1.0, label="Speedup (Fermat)"),
         Line2D([0], [0], color=COLOR_SPEEDUP_RNS, marker="s", linestyle=":",
               linewidth=LINE_PLOT_LINEWIDTH, markersize=6,
               markeredgecolor="black", markeredgewidth=1.0, label="Speedup (RNS)"),
    ]

    fig.legend(handles=merged_handles, loc="lower center", bbox_to_anchor=(0.5, 0.85),
               ncol=len(merged_handles), frameon=True, fancybox=True, edgecolor="#888888",
               labelspacing=0.2, handletextpad=0.6, columnspacing=1.2)

    fig.tight_layout(pad=2.2, h_pad=2, w_pad=2, rect=(0.0, 0.0, 1.0, 0.89))
    # Force columns to align vertically regardless of y-tick label widths
    fig.subplots_adjust(left=0.05, right=0.97, top=0.78, bottom=0.12,
                        wspace=0.55)
    for ext in ("pdf", "png"):
        out_path = args.output_dir / f"pim_evaluation.{ext}"
        fig.savefig(out_path, dpi=600, bbox_inches="tight")
        print(f"Saved: {out_path}")
    plt.close(fig)


if __name__ == "__main__":
    main()
