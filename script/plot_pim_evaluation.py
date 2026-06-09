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
from matplotlib.ticker import AutoMinorLocator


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

# Colour palette — matches plot_latency_vs_docs.py / plot_mrr_vs_latency.py
COLOR_NAIVE = "#7570b3"   # red
COLOR_FERMAT = "#1b9e77"  # blue
COLOR_RNS = "#d95f02"     # teal
COLOR_CPU = "#dfe3e8"     # light gray
COLOR_PHASE_H2D = "#8ac926"  # green
COLOR_PHASE_D2H = "#e9c46a"  # yellow
COLOR_SPEEDUP_NAIVE = COLOR_NAIVE
COLOR_SPEEDUP_FERMAT = COLOR_FERMAT
COLOR_SPEEDUP_RNS = COLOR_RNS
COLOR_SPEEDUP = "#444444"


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
BAR_EDGE_LINEWIDTH = 0.75
BAR_EDGE_COLOR = "white"
LINE_PLOT_LINEWIDTH = 2.8
MARKER_SIZE = 6

# Uniform solid line style across variants (diverging colors disambiguate).
LINESTYLE_NAIVE = "-"
LINESTYLE_FERMAT = "-"
LINESTYLE_RNS = "-"
MARKER_EDGE_WIDTH = 0.8
MARKER_EDGE_COLOR = "white"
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
    plt.rcParams["font.family"] = "serif"
    plt.rcParams["font.serif"] = ["Liberation Serif", "EB Garamond", "DejaVu Serif"]
    plt.rcParams["mathtext.fontset"] = "cm"
    plt.rcParams.update({
        "font.size":         12,
        "axes.titlesize":    12,
        "axes.titleweight":  "bold",
        "axes.labelsize":    12,
        "xtick.labelsize":   11,
        "ytick.labelsize":   11,
        "legend.fontsize":   9,
        "axes.linewidth":    1.5,
        "xtick.major.size":  6,
        "xtick.minor.size":  0,
        "ytick.major.size":  6,
        "ytick.minor.size":  0,
        "xtick.major.width": 2.0,
        "ytick.major.width": 2.0,
        "xtick.direction":   "in",
        "ytick.direction":   "in",
        "xtick.top":         False,
        "ytick.right":       False,
        # Embed TrueType fonts in PDF/PS — required by ACM, IEEE, etc.
        "pdf.fonttype":      42,
        "ps.fonttype":       42,
    })


def style_axis(ax: plt.Axes) -> None:
    """Apply paper-quality axis styling (matches plot_latency_vs_docs.py)."""
    ax.grid(True, which="major", linestyle="--", alpha=0.5)
    ax.set_axisbelow(True)
    ax.yaxis.set_minor_locator(AutoMinorLocator(2))
    ax.tick_params(axis="x", which="minor", bottom=False, top=False)
    ax.set_ylim(bottom=0)


def style_speedup_axis(ax2: plt.Axes) -> None:
    """Style the right-hand speedup axis."""
    ax2.set_ylabel("Speedup")
    ax2.set_ylim(bottom=0)
    ax2.grid(False)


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
        (FAMILY_TASKLET_NORMAL, r"PIM$_{\mathrm{NAIVE}}$",  COLOR_NAIVE,  "o", LINESTYLE_NAIVE),
        (FAMILY_TASKLET_FERMAT, r"PIM$_{\mathrm{FERMAT}}$", COLOR_FERMAT, "D", LINESTYLE_FERMAT),
        (FAMILY_TASKLET_RNS,    r"PIM$_{\mathrm{RNS}}$",    COLOR_RNS,    "s", LINESTYLE_RNS),
    ]

    # Only plot these tasklet counts
    allowed_tasklets = {1, 2, 4, 8, 16}
    all_tasklets: set[int] = set()
    for fam_name, _, _, _, _ in kernel_families:
        for r in families.get(fam_name, []):
            t = r.m("tasklets")
            if math.isfinite(t) and int(t) in allowed_tasklets:
                all_tasklets.add(int(t))
    tasklets = sorted(all_tasklets)
    if not tasklets:
        ax.text(0.5, 0.5, "No tasklet data", transform=ax.transAxes, ha="center")
        return

    x = np.arange(len(tasklets), dtype=float)

    for fam_name, label, color, marker, linestyle in kernel_families:
        by_tasklet = indexed(families.get(fam_name, []), "tasklets")
        kernel_ms = [by_tasklet[float(t)].m("kernel_ms") if float(t) in by_tasklet else math.nan
                     for t in tasklets]
        ax.plot(x, kernel_ms, color=color, marker=marker, markersize=MARKER_SIZE + 1,
                markeredgecolor=MARKER_EDGE_COLOR, markeredgewidth=MARKER_EDGE_WIDTH,
                linewidth=LINE_PLOT_LINEWIDTH, linestyle=linestyle, label=label)

    ax.set_xticks(x)
    ax.set_xticklabels([str(t) for t in tasklets])
    ax.set_xlabel("#DPU threads")
    ax.set_ylabel("Execution time (ms)")
    ax.set_title("(a) DPU threads vs Exec time")
    ax.set_yscale("log", base=2)
    ax.grid(True, which="major", linestyle="--", alpha=0.5)
    ax.grid(True, which="minor", linestyle=":", alpha=0.25)
    ax.set_axisbelow(True)
    ax.legend(loc="upper right", frameon=False, ncol=1,
              handlelength=1.4, handletextpad=0.5, borderaxespad=0.4)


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
        (FAMILY_PROFILE_NORMAL, r"PIM$_{\mathrm{NAIVE}}$",  COLOR_NAIVE),
        (FAMILY_PROFILE_FERMAT, r"PIM$_{\mathrm{FERMAT}}$", COLOR_FERMAT),
        (FAMILY_PROFILE_RNS,    r"PIM$_{\mathrm{RNS}}$",    COLOR_RNS),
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

    bars = ax.bar(x, cycles_per_mac, bar_width, color=colors, edgecolor=BAR_EDGE_COLOR,
                  linewidth=BAR_EDGE_LINEWIDTH, alpha=BAR_ALPHA)
    # Annotate bars with values
    for bar, val in zip(bars, cycles_per_mac):
        if math.isfinite(val):
            ax.text(bar.get_x() + bar.get_width() / 2.0, bar.get_height(),
                    f"{val:.0f}", ha="center", va="bottom", fontsize=8)

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_xlabel("DPU kernel")
    ax.set_ylabel("Cycles / MAC")
    ax.set_title("(a) Kernel Efficiency")

    # MRAM bandwidth % on right axis
    ax2 = ax.twinx()
    ax2.plot(x, bw_pct, color=COLOR_SPEEDUP, marker="D", markersize=MARKER_SIZE,
             markeredgecolor=MARKER_EDGE_COLOR, markeredgewidth=MARKER_EDGE_WIDTH,
             linewidth=LINE_PLOT_LINEWIDTH, linestyle="--", zorder=5)
    for xi, val in zip(x, bw_pct):
        if math.isfinite(val):
            ax2.annotate(f"{val:.0f}%", (xi, val), textcoords="offset points",
                         xytext=(0, 8), ha="center", fontsize=8, color=COLOR_SPEEDUP)
    ax2.set_ylabel("MRAM BW (% of peak)")
    ax2.set_ylim(bottom=0)
    ax2.grid(False)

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
               edgecolor=BAR_EDGE_COLOR, linewidth=BAR_EDGE_LINEWIDTH, alpha=BAR_ALPHA,
               label="_nolegend_")
        bottom += np.nan_to_num(values, nan=0.0)


def plot_dpu_breakdown(ax: plt.Axes, families: dict[str, list[Record]]) -> None:
    kernel_families = [
        (FAMILY_DPU_SCALE_NORMAL, r"PIM$_{\mathrm{NAIVE}}$",  COLOR_NAIVE,  "o", LINESTYLE_NAIVE),
        (FAMILY_DPU_SCALE,        r"PIM$_{\mathrm{FERMAT}}$", COLOR_FERMAT, "D", LINESTYLE_FERMAT),
        (FAMILY_DPU_SCALE_RNS,    r"PIM$_{\mathrm{RNS}}$",    COLOR_RNS,    "s", LINESTYLE_RNS),
    ]

    all_dpus: set[int] = set()
    for fam_name, _, _, _, _ in kernel_families:
        for r in families.get(fam_name, []):
            d = r.m("nr_dpus")
            if math.isfinite(d):
                all_dpus.add(int(d))

    if not all_dpus:
        ax.text(0.5, 0.5, "No DPU scaling data", transform=ax.transAxes, ha="center")
        return

    dpus = sorted(all_dpus)
    x = np.arange(len(dpus), dtype=float)

    for fam_name, label, color, marker, linestyle in kernel_families:
        by_dpu = indexed(families.get(fam_name, []), "nr_dpus")
        kernel_ms = [by_dpu[float(d)].m("kernel_ms") if float(d) in by_dpu else math.nan
                     for d in dpus]
        if not any(math.isfinite(v) for v in kernel_ms):
            continue
        ax.plot(x, kernel_ms, color=color, marker=marker, markersize=MARKER_SIZE + 1,
                markeredgecolor=MARKER_EDGE_COLOR, markeredgewidth=MARKER_EDGE_WIDTH,
                linewidth=LINE_PLOT_LINEWIDTH, linestyle=linestyle, label=label)

    ax.set_xticks(x)
    ax.set_xticklabels([str(d) for d in dpus])
    ax.set_xlabel("#DPUs")
    ax.set_title("(b) #DPU vs Exec time")
    ax.set_yscale("log", base=2)
    ax.grid(True, which="major", linestyle="--", alpha=0.5)
    ax.grid(True, which="minor", linestyle=":", alpha=0.25)
    ax.set_axisbelow(True)
    ax.legend(loc="upper right", frameon=False, ncol=1,
              handlelength=1.4, handletextpad=0.5, borderaxespad=0.4)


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
    ax.bar(x + offsets[2], cpu_times, bar_width, color=COLOR_CPU, edgecolor=BAR_EDGE_COLOR,
            linewidth=BAR_EDGE_LINEWIDTH, alpha=BAR_ALPHA, label="CPU")

    ax.set_xticks(x)
    ax.set_xticklabels(db_labels)
    ax.set_xlabel("DB Size (GiB)")
    ax.set_ylabel("Time (ms)")
    ax.set_title("(c) Database Scaling")
    style_axis(ax)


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

    fig, axes = plt.subplots(1, 2, figsize=(7, 3.2))

    plot_tasklets(axes[0], all_families)
    plot_dpu_breakdown(axes[1], all_families)
    # plot_db_breakdown(axes[2], all_families)

    plt.tight_layout()
    fig.subplots_adjust(wspace=0.18)
    for ext in ("pdf", "png"):
        out_path = args.output_dir / f"pim_evaluation.{ext}"
        fig.savefig(out_path, dpi=360, bbox_inches="tight")
        print(f"Saved: {out_path}")
    plt.close(fig)


if __name__ == "__main__":
    main()
