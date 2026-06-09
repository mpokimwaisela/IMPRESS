#!/usr/bin/env python3
"""Plot DPU kernel time across a sweep of prime moduli (Naive vs RNS).

Input:  benchmarks/pim/json/prime_sweep.json (BM_PimPrimeSweep{Normal,Rns}).
Output: pim_prime_sweep.pdf / .png — single line panel, kernel_ms vs prime.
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


TIME_UNIT_TO_MS = {"ns": 1e-6, "us": 1e-3, "ms": 1.0, "s": 1000.0}

FAMILY_PRIME_NORMAL = "BM_PimPrimeSweepNormal"
FAMILY_PRIME_RNS = "BM_PimPrimeSweepRns"

COLOR_NAIVE = "#bdc9e1"
COLOR_RNS = "#74a9cf"

BAR_EDGE_LINEWIDTH = 1
BAR_EDGE_COLOR = "black"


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
        "pdf.fonttype":      42,
        "ps.fonttype":       42,
    })


def format_prime_label(p: int) -> str:
    """Render a prime as 'value\\n(~2^bits)' where bits = ceil(log2 p)."""
    bits = int(math.log2(p)) + 1
    return f"{p}\n(~2$^{{{bits}}}$)"


def plot_prime_sweep(ax: plt.Axes, families: dict[str, list[Record]]) -> None:
    kernel_families = [
        (FAMILY_PRIME_NORMAL, r"PIM$_{\mathrm{NAIVE}}$", COLOR_NAIVE),
        (FAMILY_PRIME_RNS,    r"PIM$_{\mathrm{RNS}}$",   COLOR_RNS),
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
    slot_width = 0.3   # center-to-center spacing within a group
    bar_gap = 0.03     # small gap between adjacent bars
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

    # Speedup indicator: vertical arrow from RNS top to Naive top per group.
    naive_h = heights_by_family.get(FAMILY_PRIME_NORMAL, [])
    rns_h = heights_by_family.get(FAMILY_PRIME_RNS, [])
    for i in range(n_groups):
        if i >= len(naive_h) or i >= len(rns_h):
            continue
        n_val, r_val = naive_h[i], rns_h[i]
        if not (math.isfinite(n_val) and math.isfinite(r_val) and r_val > 0):
            continue
        x_line = float(i)
        ax.annotate(
            "",
            xy=(x_line, r_val), xytext=(x_line, n_val),
            arrowprops=dict(arrowstyle="<->", color="#333", lw=0.9,
                            shrinkA=0, shrinkB=0),
        )
        ax.text(
            x_line, (n_val + r_val) / 2.0,
            f"{n_val / r_val:.1f}×",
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


def parse_args() -> argparse.Namespace:
    repo_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description="DPU prime-sweep figure")
    parser.add_argument("--results-dir", type=Path,
                        default=repo_root / "benchmarks" / "pim" / "json")
    parser.add_argument("--output-dir", type=Path,
                        default=repo_root / "benchmarks" / "pim" / "plots")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    configure_matplotlib()

    json_path = args.results_dir / "prime_sweep.json"
    if not json_path.exists():
        raise SystemExit(f"Missing {json_path}; run BM_PimPrimeSweep* first.")

    families = by_family(load_records(json_path))
    args.output_dir.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(1, 1, figsize=(6, 2.5))
    plot_prime_sweep(ax, families)

    plt.tight_layout()
    for ext in ("pdf", "png"):
        out_path = args.output_dir / f"pim_prime_sweep.{ext}"
        fig.savefig(out_path, dpi=360, bbox_inches="tight")
        print(f"Saved: {out_path}")
    plt.close(fig)


if __name__ == "__main__":
    main()
