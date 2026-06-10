from pathlib import Path

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch
from matplotlib.ticker import AutoMinorLocator, FuncFormatter

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT_DIR = SCRIPT_DIR.parent
DATA_DIR = ROOT_DIR / "benchmarks" / "data"
PLOTS_DIR = ROOT_DIR / "benchmarks" / "plots"
CLIENT_DATA_FILE = DATA_DIR / "latency_vs_docs_client.csv"
SERVER_DATA_FILE = DATA_DIR / "latency_vs_docs_server.csv"

# Use EB Garamond if available, fall back to a clean serif otherwise.
plt.rcParams["font.family"] = "serif"
plt.rcParams["font.serif"] = ["Liberation Serif", "EB Garamond", "DejaVu Serif"]
plt.rcParams["mathtext.fontset"] = "cm"

plt.rcParams.update({
    "font.size":         12,
    "axes.titlesize":    12,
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
    "hatch.color":       "white",
    "hatch.linewidth":   1.0,
})


def load_latency_data(client_csv, server_csv):
    df = pd.read_csv(client_csv)
    df = df[df["dataset"].str.startswith("deep1b")].copy()
    df = df[df["n_docs"] != 5_000_000].copy()
    df = df.sort_values(["backend", "n_docs"]).reset_index(drop=True)

    server_df = pd.read_csv(server_csv)
    server_df = server_df[[
        "backend", "dataset", "avg_recv_ms", "avg_send_ms", "avg_answer_ms",
    ]].rename(columns={
        "avg_recv_ms": "srv_recv_ms",
        "avg_send_ms": "srv_send_ms",
        "avg_answer_ms": "srv_answer_ms",
    })

    df = df.merge(server_df, on=["backend", "dataset"], how="left")
    missing = df[df["srv_answer_ms"].isna()][["backend", "dataset"]]
    if not missing.empty:
        raise ValueError(f"Missing server rows for: {missing.to_dict('records')}")

    # communication = client send + server network/send path, excluding server compute
    df["communication_ms"] = df["send_avg_ms"] + df["recv_avg_ms"] - df["srv_answer_ms"]
    df["computation_ms"] = df["srv_answer_ms"]

    seconds_cols = [
        "total_avg_ms", "query_prep_avg_ms", "communication_ms",
        "computation_ms", "decode_avg_ms", "ranking_avg_ms",
    ]
    df[seconds_cols] = df[seconds_cols] / 1000.0
    return df


df = load_latency_data(CLIENT_DATA_FILE, SERVER_DATA_FILE)
sizes_sorted = sorted(df["n_docs"].unique())
n_groups = len(sizes_sorted)
x_base = np.arange(n_groups)
bar_width = 0.35

stages = [
    "query_prep_avg_ms",
    "communication_ms",
    "computation_ms",
    "decode_avg_ms",
    "ranking_avg_ms",
]
stage_colors = ["#74a9cf", "#bdc9e1", "#045a8d", "#ffffcc", "#f1eef6"]
compute_color = "#045a8d"

fig, axes = plt.subplots(1, 2, figsize=(7, 3.2))

# ---------- subplot 1: speedup (CPU normalized to 1, PIM = speedup) ----------
ax1 = axes[0]

cpu_tot = df[df["backend"] == "cpu"].set_index("n_docs")["total_avg_ms"]
pim_tot = df[df["backend"] == "pim"].set_index("n_docs")["total_avg_ms"]
cpu_speedup = np.ones(n_groups)
pim_speedup = np.array([cpu_tot[n] / pim_tot[n] for n in sizes_sorted])

ax1.bar(
    x_base - bar_width / 2, cpu_speedup, bar_width,
    color=compute_color, edgecolor="black", linewidth=1,
)
ax1.bar(
    x_base + bar_width / 2, pim_speedup, bar_width,
    color=compute_color, hatch="////", edgecolor="white", linewidth=0,
)
ax1.bar(
    x_base + bar_width / 2, pim_speedup, bar_width,
    color="none", edgecolor="black", linewidth=1,
)
ax1.axhline(1.0, color="#8b0000", linewidth=1.5, linestyle="--", zorder=3)

ax1.set_xticks(x_base)
ax1.set_xticklabels([f"{int(s / 1e6)}M" for s in sizes_sorted])
ax1.tick_params(axis="x", pad=5)
ax1.set_xlabel("#documents", labelpad=5)
ax1.set_ylabel("Speedup")
ax1.set_title("(a) Speedup vs CPU baseline", fontweight="bold")
ax1.grid(True, axis="y", which="major", linestyle="--", alpha=0.4)
ax1.set_axisbelow(True)
ax1.yaxis.set_minor_locator(AutoMinorLocator(2))
ax1.tick_params(axis="x", which="minor", bottom=False, top=False)
ax1.set_ylim(0, max(pim_speedup.max() * 1.15, 1.15))

# ---------- subplot 2: execution breakdown ----------
ax2 = axes[1]

ymax = df.groupby(["backend", "n_docs"])[stages].sum().sum(axis=1).max()

for i, backend in enumerate(["cpu", "pim"]):
    sub = df[df["backend"] == backend].set_index("n_docs").loc[sizes_sorted]
    bottoms = np.zeros(n_groups)
    offset = (i - 0.5) * bar_width

    for stage, color in zip(stages, stage_colors):
        vals = sub[stage].values
        is_pim_compute = (backend == "pim") and (stage == "computation_ms")
        if is_pim_compute:
            ax2.bar(
                x_base + offset, vals, bar_width, bottom=bottoms,
                color=color, hatch="////", edgecolor="white", linewidth=0,
            )
            ax2.bar(
                x_base + offset, vals, bar_width, bottom=bottoms,
                color="none", edgecolor="black", linewidth=1,
            )
        else:
            ax2.bar(
                x_base + offset, vals, bar_width, bottom=bottoms,
                color=color, edgecolor="black", linewidth=1,
            )
        bottoms += vals

ax2.set_xticks(x_base)
ax2.set_xticklabels([f"{int(s / 1e6)}M" for s in sizes_sorted])
ax2.tick_params(axis="x", pad=5)
ax2.set_xlabel("#documents", labelpad=5)
ax2.set_ylabel("Latency (s)")
ax2.set_title("(b) Execution breakdown", fontweight="bold")
ax2.set_ylim(0, ymax * 1.05)
ax2.yaxis.set_minor_locator(AutoMinorLocator(2))
ax2.yaxis.set_major_formatter(FuncFormatter(lambda v, _: "" if abs(v) < 1e-9 else f"{v:.1f}"))
ax2.grid(True, axis="y", which="major", linestyle="--", alpha=0.4)
ax2.set_axisbelow(True)
ax2.tick_params(axis="x", which="minor", bottom=False, top=False)

legend_handles = [
    Patch(facecolor=stage_colors[2], edgecolor="black", linewidth=0.75, label="CPU"),
    Patch(facecolor=stage_colors[2], edgecolor="black", linewidth=0.75, hatch="////", label="PIM"),
    Patch(facecolor=stage_colors[0], edgecolor="black", linewidth=0.75, label="encrypt"),
    Patch(facecolor=stage_colors[1], edgecolor="black", linewidth=0.75, label="communication"),
    Patch(facecolor=stage_colors[3], edgecolor="black", linewidth=0.75, label="decrypt"),
    Patch(facecolor=stage_colors[4], edgecolor="black", linewidth=0.75, label="rank"),
]
legend_handles[1]._hatch_color = mcolors.to_rgba("white")
fig.legend(
    handles=legend_handles,
    frameon=False, fontsize=11, ncol=len(legend_handles),
    loc="center", bbox_to_anchor=(0.55, 0.975),
    handlelength=1.2, handletextpad=0.4, columnspacing=0.8,
)

plt.tight_layout(rect=[0, 0, 1, 0.98])
fig.subplots_adjust(wspace=0.32)

PLOTS_DIR.mkdir(parents=True, exist_ok=True)
out_pdf = PLOTS_DIR / "deep1b_speedup_breakdown.pdf"
out_png = PLOTS_DIR / "deep1b_speedup_breakdown.png"
fig.savefig(out_pdf, bbox_inches="tight")
fig.savefig(out_png, dpi=360, bbox_inches="tight")
print("Saved:", out_pdf)
print("Saved:", out_png)
