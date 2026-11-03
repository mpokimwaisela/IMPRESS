#!/usr/bin/env python3
"""Plot the reviewer-facing routing and quantization ablations."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from common import PLOTS, latest


DATASET_ORDER = ["DEEP1B-10M", "MS MARCO", "TripClick"]
COLORS = {
    "DEEP1B-10M": "#0072B2",
    "MS MARCO": "#D55E00",
    "TripClick": "#009E73",
}


def bootstrap_ci(values: np.ndarray, rng: np.random.Generator,
                 rounds: int) -> tuple[float, float]:
    values = values[np.isfinite(values)]
    if len(values) < 2 or rounds <= 0:
        mean = float(np.mean(values)) if len(values) else np.nan
        return mean, mean
    draws = rng.integers(0, len(values), size=(rounds, len(values)))
    means = values[draws].mean(axis=1)
    return tuple(np.quantile(means, [0.025, 0.975]))


def summarize(frame: pd.DataFrame, groups: list[str], metrics: list[str],
              rounds: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows: list[dict[str, float | str | int]] = []
    for keys, group in frame.groupby(groups, sort=False):
        if not isinstance(keys, tuple):
            keys = (keys,)
        row = dict(zip(groups, keys))
        for metric in metrics:
            values = group[metric].to_numpy(dtype=float)
            row[metric] = float(np.mean(values))
            low, high = bootstrap_ci(values, rng, rounds)
            row[f"{metric}_lo"] = low
            row[f"{metric}_hi"] = high
        rows.append(row)
    return pd.DataFrame(rows)


def dataset_order(frame: pd.DataFrame) -> list[str]:
    present = set(frame["dataset"].unique())
    ordered = [name for name in DATASET_ORDER if name in present]
    return ordered + sorted(present - set(ordered))


def save(fig: plt.Figure, out_dir: Path, stem: str) -> None:
    fig.savefig(out_dir / f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(out_dir / f"{stem}.png", dpi=240, bbox_inches="tight")
    plt.close(fig)


def routing_plot(frame: pd.DataFrame, out_dir: Path, rounds: int) -> None:
    routed = frame[frame.stage.isin(["exact_fp32", "hnsw_fp32"])].copy()
    routed["candidate_pct"] = 100.0 * routed.candidates / routed.n_docs
    summary = summarize(
        routed, ["dataset", "stage", "n_probe"],
        ["candidate_pct", "recall_at_k", "mrr_at_k", "route_agreement"],
        rounds, 11)
    datasets = dataset_order(routed)
    fig, axes = plt.subplots(1, len(datasets),
                             figsize=(4.0 * len(datasets), 3.4),
                             squeeze=False)
    styles = {"exact_fp32": ("Exact routing", "-", "o"),
              "hnsw_fp32": ("HNSW routing", "--", "s")}
    for col, dataset in enumerate(datasets):
        for stage, (label, linestyle, marker) in styles.items():
            part = summary[(summary.dataset == dataset) &
                           (summary.stage == stage)].sort_values("n_probe")
            if part.empty:
                continue
            x = part.candidate_pct.to_numpy()
            y = part.mrr_at_k.to_numpy()
            low = part.mrr_at_k_lo.to_numpy()
            high = part.mrr_at_k_hi.to_numpy()
            axes[0, col].plot(x, y, label=label, linestyle=linestyle,
                              marker=marker, color=COLORS.get(dataset))
            axes[0, col].fill_between(x, low, high,
                                      color=COLORS.get(dataset), alpha=.12)
        axes[0, col].set_title(dataset)
        axes[0, col].set_xlabel("Candidates scored (% of corpus)")
        axes[0, col].grid(alpha=.25)
    axes[0, 0].set_ylabel("MRR@10")
    axes[0, 0].legend(frameon=False)
    fig.suptitle("Routing quality–cost trade-off", y=1.01)
    fig.tight_layout()
    save(fig, out_dir, "routing_quality_cost")

    # Direct HNSW-versus-exact route agreement is less confounded by qrels.
    agreement = summary[summary.stage == "hnsw_fp32"]
    fig, ax = plt.subplots(figsize=(5.2, 3.4))
    for dataset in datasets:
        part = agreement[agreement.dataset == dataset].sort_values("n_probe")
        ax.plot(part.n_probe, part.route_agreement, marker="o",
                label=dataset, color=COLORS.get(dataset))
    ax.set_xscale("log", base=2)
    ax.set_xticks(sorted(agreement.n_probe.unique()))
    ax.get_xaxis().set_major_formatter(plt.ScalarFormatter())
    ax.set_xlabel("Probed shards")
    ax.set_ylabel("Shard-set agreement with exact routing")
    ax.set_ylim(0, 1.02)
    ax.grid(alpha=.25)
    ax.legend(frameon=False)
    fig.tight_layout()
    save(fig, out_dir, "routing_exact_agreement")


def probe_quality_plot(frame: pd.DataFrame, out_dir: Path,
                       rounds: int) -> None:
    """Plot end-to-end IMPRESS quality against the number of probed shards."""
    routed = frame[frame.stage == "hnsw_quantized"].copy()
    safe_scale = routed.groupby("dataset").scale.transform("max")
    routed = routed[routed.scale == safe_scale]
    summary = summarize(
        routed, ["dataset", "n_probe"],
        ["recall_at_k", "mrr_at_k"], rounds, 13)
    datasets = dataset_order(routed)
    fig, axes = plt.subplots(2, len(datasets),
                             figsize=(4.0 * len(datasets), 6.2),
                             sharex="col", squeeze=False)
    probe_ticks = sorted(routed.n_probe.unique())
    for col, dataset in enumerate(datasets):
        part = summary[summary.dataset == dataset].sort_values("n_probe")
        x = part.n_probe.to_numpy()
        for row, metric in enumerate(["recall_at_k", "mrr_at_k"]):
            y = part[metric].to_numpy()
            low = part[f"{metric}_lo"].to_numpy()
            high = part[f"{metric}_hi"].to_numpy()
            axes[row, col].plot(
                x, y, marker="o", color=COLORS.get(dataset))
            axes[row, col].fill_between(
                x, low, high, color=COLORS.get(dataset), alpha=.15)
        axes[0, col].set_title(dataset)
        axes[1, col].set_xlabel("Number of probed shards")
        for row in range(2):
            axes[row, col].set_xscale("log", base=2)
            axes[row, col].set_xticks(probe_ticks)
            axes[row, col].get_xaxis().set_major_formatter(plt.ScalarFormatter())
            axes[row, col].grid(alpha=.25)
    axes[0, 0].set_ylabel("Recall@10")
    axes[1, 0].set_ylabel("MRR@10")
    fig.suptitle("IMPRESS retrieval quality versus probed shards", y=1.01)
    fig.tight_layout()
    save(fig, out_dir, "quality_vs_nprobes")


def ms_marco_probe_quality_plot(frame: pd.DataFrame, out_dir: Path,
                                rounds: int) -> None:
    """Plot end-to-end IMPRESS quality for MS MARCO only."""
    routed = frame[(frame.dataset == "MS MARCO") &
                   (frame.stage == "hnsw_quantized")].copy()
    exhaustive = frame[(frame.dataset == "MS MARCO") &
                       (frame.stage == "full_fp32")]
    if routed.empty or exhaustive.empty:
        return
    routed = routed[routed.scale == routed.scale.max()]
    summary = summarize(
        routed, ["n_probe"], ["mrr_at_k"], rounds, 15)
    summary = summary.sort_values("n_probe")
    probe_ticks = sorted(routed.n_probe.unique())

    metric = "mrr_at_k"
    x = summary.n_probe.to_numpy()
    y = summary[metric].to_numpy()
    low = summary[f"{metric}_lo"].to_numpy()
    high = summary[f"{metric}_hi"].to_numpy()
    fig, ax = plt.subplots(figsize=(4.3, 3.2))
    ax.plot(x, y, marker="o", color=COLORS["MS MARCO"], label="IMPRESS")
    ax.fill_between(x, low, high, color=COLORS["MS MARCO"], alpha=.15)
    ax.axhline(exhaustive[metric].mean(), color="0.25", linestyle="--",
               linewidth=1.4, label="Exhaustive FP32")
    ax.set_xscale("log", base=2)
    ax.set_xticks(probe_ticks)
    ax.get_xaxis().set_major_formatter(plt.ScalarFormatter())
    ax.set_xlabel("Number of probed shards")
    ax.set_ylabel("MRR@10")
    ax.grid(alpha=.25)
    ax.legend(frameon=False)
    fig.suptitle("MS MARCO: IMPRESS retrieval quality", y=1.02)
    fig.tight_layout()
    save(fig, out_dir, "ms_marco_quality_vs_nprobes")


def decomposition_plot(frame: pd.DataFrame, out_dir: Path, probe: int,
                       rounds: int) -> None:
    selected = frame[
        (frame.stage == "full_fp32") |
        ((frame.n_probe == probe) & frame.stage.isin(
            ["exact_fp32", "hnsw_fp32", "hnsw_quantized"]))
    ].copy()
    safe = selected[selected.stage == "hnsw_quantized"].groupby(
        "dataset").scale.max()
    selected = selected[(selected.stage != "hnsw_quantized") |
                        (selected.scale == selected.dataset.map(safe))]
    labels = {
        "full_fp32": "Full\nFP32",
        "exact_fp32": "Exact route\nFP32",
        "hnsw_fp32": "HNSW route\nFP32",
        "hnsw_quantized": "HNSW route\nquantized",
    }
    order = list(labels)
    summary = summarize(selected, ["dataset", "stage"],
                        ["recall_at_k", "mrr_at_k"], rounds, 17)
    datasets = dataset_order(selected)
    fig, ax = plt.subplots(figsize=(6.0, 3.8))
    metric = "mrr_at_k"
    for dataset in datasets:
        part = summary[summary.dataset == dataset].set_index("stage")
        stages = [stage for stage in order if stage in part.index]
        x = np.arange(len(stages))
        y = np.array([part.loc[s, metric] for s in stages])
        lo = np.array([part.loc[s, f"{metric}_lo"] for s in stages])
        hi = np.array([part.loc[s, f"{metric}_hi"] for s in stages])
        ax.errorbar(x, y, yerr=[y - lo, hi - y], marker="o", capsize=2,
                    label=dataset, color=COLORS.get(dataset))
    ax.set_xticks(np.arange(len(order)), [labels[s] for s in order])
    ax.set_ylabel("MRR@10")
    ax.grid(axis="y", alpha=.25)
    ax.legend(frameon=False)
    fig.suptitle("Accuracy decomposition")
    fig.tight_layout()
    save(fig, out_dir, "accuracy_decomposition")


def quantization_plot(frame: pd.DataFrame, out_dir: Path, probe: int,
                      rounds: int) -> None:
    quant = frame[(frame.stage == "hnsw_quantized") &
                  (frame.n_probe == probe)].copy()
    if quant.empty:
        return
    summary = summarize(quant, ["dataset", "scale"],
                        ["topk_agreement", "recall_at_k", "mrr_at_k"],
                        rounds, 23)
    datasets = dataset_order(quant)
    fig, axes = plt.subplots(1, len(datasets), figsize=(4.0 * len(datasets), 3.4),
                             sharey=True, squeeze=False)
    for col, dataset in enumerate(datasets):
        ax = axes[0, col]
        part = summary[summary.dataset == dataset].sort_values("scale")
        x = part.scale.to_numpy()
        y = part.topk_agreement.to_numpy()
        ax.plot(x, y, marker="o", color=COLORS.get(dataset))
        ax.fill_between(x, part.topk_agreement_lo, part.topk_agreement_hi,
                        color=COLORS.get(dataset), alpha=.15)
        ax.axvline(x.max(), color="0.35", linestyle=":", linewidth=1)
        ax.text(x.max(), ax.get_ylim()[0], " safe $S_{max}$", rotation=90,
                va="bottom", ha="right", fontsize=8)
        ax.set_title(dataset)
        ax.set_xlabel("Quantization scale $S$")
        ax.grid(alpha=.25)
    axes[0, 0].set_ylabel("Top-10 agreement with FP32")
    fig.suptitle("Quantization sensitivity")
    fig.tight_layout()
    save(fig, out_dir, "quantization_sensitivity")


def paired_delta_plot(frame: pd.DataFrame, out_dir: Path, probe: int,
                      rounds: int) -> None:
    """Plot paired per-query changes, including the proven-zero RNS stage."""
    datasets = dataset_order(frame)
    fig, axes = plt.subplots(1, len(datasets),
                             figsize=(4.0 * len(datasets), 3.4),
                             squeeze=False)
    rng = np.random.default_rng(31)
    stage_labels = ["Routing /\npruning", "HNSW", "Quantization", "RNS"]
    stage_colors = ["#CC79A7", "#E69F00", "#56B4E9", "#999999"]
    for col, dataset in enumerate(datasets):
        data = frame[frame.dataset == dataset]
        full = data[data.stage == "full_fp32"].set_index("query_id")
        exact = data[(data.stage == "exact_fp32") &
                     (data.n_probe == probe)].set_index("query_id")
        hnsw = data[(data.stage == "hnsw_fp32") &
                    (data.n_probe == probe)].set_index("query_id")
        quant_all = data[(data.stage == "hnsw_quantized") &
                         (data.n_probe == probe)]
        safe_scale = quant_all.scale.max()
        quant = quant_all[quant_all.scale == safe_scale].set_index("query_id")
        metric = "mrr_at_k"
        joined = pd.concat(
            [full[metric].rename("full"), exact[metric].rename("exact"),
             hnsw[metric].rename("hnsw"), quant[metric].rename("quant")],
            axis=1, join="inner").dropna()
        deltas = [
            joined["exact"] - joined["full"],
            joined["hnsw"] - joined["exact"],
            joined["quant"] - joined["hnsw"],
            pd.Series(np.zeros(len(joined)), index=joined.index),
        ]
        means, lows, highs = [], [], []
        for delta in deltas:
            values = 100.0 * delta.to_numpy(dtype=float)
            means.append(float(values.mean()))
            low, high = bootstrap_ci(values, rng, rounds)
            lows.append(low)
            highs.append(high)
        means = np.asarray(means)
        ax = axes[0, col]
        ax.bar(np.arange(4), means, color=stage_colors, width=.72)
        ax.errorbar(np.arange(4), means,
                    yerr=[means - np.asarray(lows),
                          np.asarray(highs) - means],
                    fmt="none", ecolor="black", capsize=2, linewidth=1)
        ax.axhline(0, color="black", linewidth=.8)
        ax.grid(axis="y", alpha=.25)
        ax.set_title(dataset)
        ax.set_xticks(np.arange(4), stage_labels)
    axes[0, 0].set_ylabel("Δ MRR@10 (percentage points)")
    fig.suptitle("Paired accuracy change")
    fig.tight_layout()
    save(fig, out_dir, "paired_stage_deltas")


def write_summary(frame: pd.DataFrame, out_dir: Path, probe: int,
                  rounds: int) -> None:
    subset = frame[(frame.stage == "full_fp32") |
                   (frame.n_probe == probe)].copy()
    summary = summarize(
        subset, ["dataset", "stage", "scale", "n_probe"],
        ["candidates", "recall_at_k", "mrr_at_k", "topk_agreement",
         "route_agreement", "routing_ms", "scoring_ms"], rounds, 29)
    summary.to_csv(out_dir / "approximation_summary.csv", index=False)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("inputs", nargs="*", type=Path,
                        help="per-dataset CSVs (default: latest approximation run)")
    parser.add_argument("--out-dir", type=Path, default=PLOTS / "approximations")
    parser.add_argument("--operating-probe", type=int, default=1)
    parser.add_argument("--bootstrap", type=int, default=1000)
    args = parser.parse_args()

    if not args.inputs:
        args.inputs = sorted(p for p in latest("approximation").glob("*.csv")
                             if p.name != "rns_equivalence.csv")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    frame = pd.concat([pd.read_csv(path) for path in args.inputs],
                      ignore_index=True)
    routing_plot(frame, args.out_dir, args.bootstrap)
    probe_quality_plot(frame, args.out_dir, args.bootstrap)
    ms_marco_probe_quality_plot(frame, args.out_dir, args.bootstrap)
    decomposition_plot(frame, args.out_dir, args.operating_probe,
                       args.bootstrap)
    quantization_plot(frame, args.out_dir, args.operating_probe,
                      args.bootstrap)
    paired_delta_plot(frame, args.out_dir, args.operating_probe,
                      args.bootstrap)
    write_summary(frame, args.out_dir, args.operating_probe, args.bootstrap)


if __name__ == "__main__":
    main()
