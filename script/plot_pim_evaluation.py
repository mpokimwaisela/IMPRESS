#!/usr/bin/env python3
"""Generate PIM evaluation figures.

pim_evaluation subplots:
  (a) DPU threads vs execution time
  (b) #DPU vs execution time

Also emits pim_prime_sweep from prime_sweep.json when available.
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import AutoMinorLocator, MaxNLocator


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
TIME_UNIT_TO_MS = {"ns": 1e-6, "us": 1e-3, "ms": 1.0, "s": 1000.0}

FAMILY_TASKLET_FERMAT = "BM_PimTaskletScaleFermat"
FAMILY_TASKLET_NORMAL = "BM_PimTaskletScaleNormal"
FAMILY_TASKLET_RNS = "BM_PimTaskletScaleRns"

FAMILY_DPU_SCALE = "BM_PimAnswerDpusScale"
FAMILY_DPU_SCALE_NORMAL = "BM_PimAnswerDpusScaleNormal"
FAMILY_DPU_SCALE_RNS = "BM_PimAnswerDpusScaleRns"

FAMILY_PRIME_NORMAL = "BM_PimPrimeSweepNormal"
FAMILY_PRIME_RNS = "BM_PimPrimeSweepRns"

COLOR_NAIVE = "#7570b3"
COLOR_FERMAT = "#1b9e77"
COLOR_RNS = "#d95f02"
COLOR_PRIME_NAIVE = "#bdc9e1"
COLOR_PRIME_RNS = "#74a9cf"

LINE_PLOT_LINEWIDTH = 2.8
MARKER_SIZE = 6

LINESTYLE_NAIVE = "-"
LINESTYLE_FERMAT = "-"
LINESTYLE_RNS = "-"
MARKER_EDGE_WIDTH = 0.8
MARKER_EDGE_COLOR = "white"
BAR_EDGE_LINEWIDTH = 1
BAR_EDGE_COLOR = "black"


# ---------------------------------------------------------------------------
# Data helpers
# ---------------------------------------------------------------------------
@dataclass
class Record:
    family: str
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
            if math.isfinite(real_time):
                unit = str(row.get("time_unit", "ns")).strip()
                factor = TIME_UNIT_TO_MS.get(unit)
                time_ms = real_time * factor if factor is not None else math.nan
        metrics = {k: v for k, raw in row.items() if math.isfinite(v := number(raw))}
        family = str(row.get("family") or name.split("/")[0])
        records.append(Record(family=family, time_ms=time_ms, metrics=metrics))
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


def load_families(results_dir: Path, names: tuple[str, ...]) -> dict[str, list[Record]]:
    families: dict[str, list[Record]] = {}
    for name in names:
        path = results_dir / name
        if path.exists():
            for fam, recs in by_family(load_records(path)).items():
                families.setdefault(fam, []).extend(recs)
    return families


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


def plot_tasklets(ax: plt.Axes, families: dict[str, list[Record]]) -> None:
    kernel_families = [
        (FAMILY_TASKLET_NORMAL, r"PIM$_{\mathrm{NAIVE}}$",  COLOR_NAIVE,  "o", LINESTYLE_NAIVE),
        (FAMILY_TASKLET_FERMAT, r"PIM$_{\mathrm{FERMAT}}$", COLOR_FERMAT, "D", LINESTYLE_FERMAT),
        (FAMILY_TASKLET_RNS,    r"PIM$_{\mathrm{RNS}}$",    COLOR_RNS,    "s", LINESTYLE_RNS),
    ]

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


def plot_dpus(ax: plt.Axes, families: dict[str, list[Record]]) -> None:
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


def format_prime_label(p: int) -> str:
    bits = int(math.log2(p)) + 1
    return f"{p}\n(~2$^{{{bits}}}$)"


def plot_prime_sweep(ax: plt.Axes, families: dict[str, list[Record]]) -> None:
    kernel_families = [
        (FAMILY_PRIME_NORMAL, r"PIM$_{\mathrm{NAIVE}}$", COLOR_PRIME_NAIVE),
        (FAMILY_PRIME_RNS,    r"PIM$_{\mathrm{RNS}}$",   COLOR_PRIME_RNS),
    ]

    all_primes: set[int] = set()
    for fam_name, _, _ in kernel_families:
        for r in families.get(fam_name, []):
            p = r.m("prime")
            if math.isfinite(p):
                all_primes.add(int(p))

    if not all_primes:
        ax.text(0.5, 0.5, "No prime-sweep data\n(run BM_PimPrimeSweep*)",
                transform=ax.transAxes, ha="center", va="center")
        return

    primes = sorted(all_primes)
    n_groups = len(primes)
    n_kernels = len(kernel_families)
    slot_width = 0.3
    bar_gap = 0.03
    bar_width = slot_width - bar_gap
    x = np.arange(n_groups, dtype=float)

    heights_by_family: dict[str, list[float]] = {}
    for ki, (fam_name, label, color) in enumerate(kernel_families):
        by_prime: dict[int, Record] = {}
        for r in families.get(fam_name, []):
            p = r.m("prime")
            if math.isfinite(p):
                by_prime[int(p)] = r
        total_ms = [by_prime[p].time_ms if p in by_prime else math.nan
                    for p in primes]
        heights_by_family[fam_name] = total_ms
        if not any(math.isfinite(v) for v in total_ms):
            continue
        offset = (ki - (n_kernels - 1) / 2.0) * slot_width
        ax.bar(x + offset, total_ms, bar_width, color=color,
               edgecolor=BAR_EDGE_COLOR, linewidth=BAR_EDGE_LINEWIDTH, label=label)

    naive_h = heights_by_family.get(FAMILY_PRIME_NORMAL, [])
    rns_h = heights_by_family.get(FAMILY_PRIME_RNS, [])
    for i in range(n_groups):
        if i >= len(naive_h) or i >= len(rns_h):
            continue
        n_val, r_val = naive_h[i], rns_h[i]
        if not (math.isfinite(n_val) and math.isfinite(r_val) and r_val > 0):
            continue
        ax.annotate(
            "",
            xy=(float(i), r_val), xytext=(float(i), n_val),
            arrowprops=dict(arrowstyle="<->", color="#333", lw=0.9,
                            shrinkA=0, shrinkB=0),
        )
        ax.text(
            float(i), (n_val + r_val) / 2.0,
            f"{n_val / r_val:.1f}x",
            ha="center", va="center", fontsize=8, color="#222",
            bbox=dict(facecolor="white", edgecolor="none", pad=1),
        )

    ax.set_xticks(x)
    ax.set_xticklabels([format_prime_label(p) for p in primes])
    ax.set_xlabel("Prime modulus $p$")
    ax.set_ylabel("Total Time (ms)")
    ax.grid(True, which="major", linestyle="--", alpha=0.5)
    ax.set_axisbelow(True)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=4, steps=[1, 2, 5, 10]))
    ax.yaxis.set_minor_locator(AutoMinorLocator(2))
    ax.set_ylim(bottom=0)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02),
              frameon=False, ncol=2,
              handlelength=1.4, handletextpad=0.5, columnspacing=1.2,
              borderaxespad=0.0)


def save_figure(fig: plt.Figure, output_dir: Path, stem: str) -> None:
    for ext in ("pdf", "png"):
        out_path = output_dir / f"{stem}.{ext}"
        fig.savefig(out_path, dpi=360, bbox_inches="tight")
        print(f"Saved: {out_path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    repo_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description="PIM evaluation figures")
    parser.add_argument("--results-dir", type=Path,
                        default=repo_root / "benchmarks" / "pim" / "json")
    parser.add_argument("--output-dir", type=Path,
                        default=repo_root / "benchmarks" / "pim" / "plots")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    configure_matplotlib()

    all_families = load_families(args.results_dir, ("tasklet.json", "scaling.json"))

    if not all_families:
        raise SystemExit(f"No benchmark data found in {args.results_dir}")

    args.output_dir.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(7, 3.2))

    plot_tasklets(axes[0], all_families)
    plot_dpus(axes[1], all_families)

    plt.tight_layout()
    fig.subplots_adjust(wspace=0.18)
    save_figure(fig, args.output_dir, "pim_evaluation")
    plt.close(fig)

    prime_families = load_families(args.results_dir, ("prime_sweep.json",))
    if prime_families:
        fig, ax = plt.subplots(1, 1, figsize=(6, 2.5))
        plot_prime_sweep(ax, prime_families)
        plt.tight_layout()
        save_figure(fig, args.output_dir, "pim_prime_sweep")
        plt.close(fig)
    else:
        print(f"Skipped: {args.results_dir / 'prime_sweep.json'} not found")


if __name__ == "__main__":
    main()
