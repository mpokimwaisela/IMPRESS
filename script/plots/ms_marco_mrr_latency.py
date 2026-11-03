#!/usr/bin/env python3
"""Plot MS MARCO all-query MRR against probe count and measured latency."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from common import PLOTS, latest


ROOT_DIR = Path(__file__).resolve().parents[2]
DEFAULT_QUALITY = latest("approximation") / "ms_marco.csv"
DEFAULT_LATENCY = latest("search") / "client.csv"
DEFAULT_OUT_DIR = PLOTS / "approximations"
COLOR = "#D55E00"


def bootstrap_summary(frame: pd.DataFrame, rounds: int,
                      seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for n_probe, group in frame.groupby("n_probe", sort=True):
        values = group.mrr_at_k.to_numpy(dtype=float)
        draws = rng.integers(0, len(values), size=(rounds, len(values)))
        means = values[draws].mean(axis=1)
        rows.append({
            "n_probe": int(n_probe),
            "mrr_at10": float(values.mean()),
            "mrr_lo": float(np.quantile(means, 0.025)),
            "mrr_hi": float(np.quantile(means, 0.975)),
        })
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--quality", type=Path, default=DEFAULT_QUALITY)
    parser.add_argument("--latency", type=Path, default=DEFAULT_LATENCY)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--bootstrap", type=int, default=1000)
    args = parser.parse_args()

    quality = pd.read_csv(args.quality)
    latency = pd.read_csv(args.latency)
    if "dataset" in latency.columns and (latency.dataset == "ms_marco").any():
        latency = latency[latency.dataset == "ms_marco"]
    required_latency = {"n_probe", "num_queries", "total_avg_ms"}
    missing = required_latency - set(latency.columns)
    if missing:
        raise ValueError(f"Latency CSV is missing columns: {sorted(missing)}")

    routed = quality[
        (quality.dataset == "MS MARCO") &
        (quality.stage == "hnsw_quantized")
    ].copy()
    if routed.empty:
        raise ValueError("No MS MARCO hnsw_quantized quality rows found")
    routed = routed[routed.scale == routed.scale.max()]
    summary = bootstrap_summary(routed, args.bootstrap, seed=41)

    brute_force = quality[
        (quality.dataset == "MS MARCO") &
        (quality.stage == "full_fp32")
    ].mrr_at_k.mean()
    if not np.isfinite(brute_force):
        raise ValueError("No MS MARCO full_fp32 reference rows found")

    latency_summary = latency.groupby("n_probe", as_index=False).agg(
        latency_ms=("total_avg_ms", "mean"),
        latency_queries=("num_queries", "min"),
    )
    joined = summary.merge(latency_summary, on="n_probe", how="inner")
    if joined.empty:
        raise ValueError("Quality and latency inputs have no common probe counts")
    joined = joined.sort_values("n_probe")

    fig, axes = plt.subplots(1, 2, figsize=(7.7, 3.25), sharey=True)
    probes = joined.n_probe.to_numpy()
    mrr = joined.mrr_at10.to_numpy()
    low = joined.mrr_lo.to_numpy()
    high = joined.mrr_hi.to_numpy()

    axes[0].plot(probes, mrr, marker="o", color=COLOR, label="IMPRESS")
    axes[0].fill_between(probes, low, high, color=COLOR, alpha=.15)
    axes[0].set_xscale("log", base=2)
    axes[0].set_xticks(probes)
    axes[0].get_xaxis().set_major_formatter(plt.ScalarFormatter())
    axes[0].set_xlabel("Number of probed shards")
    axes[0].set_ylabel("MRR@10")
    axes[0].set_title("(a) MRR vs. probes")

    latency_s = joined.latency_ms.to_numpy() / 1000.0
    axes[1].plot(latency_s, mrr, marker="o", color=COLOR, label="IMPRESS")
    axes[1].fill_between(latency_s, low, high, color=COLOR, alpha=.15)
    axes[1].set_xscale("log", base=2)
    axes[1].set_xticks([0.5, 1.0, 2.0, 4.0, 8.0])
    axes[1].get_xaxis().set_major_formatter(plt.ScalarFormatter())
    axes[1].set_xlabel("Mean end-to-end latency (s)")
    axes[1].set_title("(b) MRR vs. latency")
    for x, y, probe in zip(latency_s, mrr, probes):
        axes[1].annotate(
            f"{probe}", (x, y), xytext=(0, 7),
            textcoords="offset points", ha="center", fontsize=8)

    for ax in axes:
        ax.axhline(brute_force, color="0.25", linestyle="--",
                   linewidth=1.4, label="Brute-force")
        ax.grid(alpha=.25)
    axes[0].legend(frameon=False, loc="lower right")

    fig.suptitle("MS MARCO: IMPRESS quality–latency trade-off", y=1.02)
    fig.tight_layout()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    stem = args.out_dir / "ms_marco_mrr_vs_nprobe_latency"
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(stem.with_suffix(".png"), dpi=240, bbox_inches="tight")
    plt.close(fig)

    print(f"Saved: {stem.with_suffix('.pdf')}")
    print(f"Saved: {stem.with_suffix('.png')}")


if __name__ == "__main__":
    main()
