import io
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import AutoMinorLocator, FuncFormatter

# Use EB Garamond if available, fall back to a clean serif otherwise.
plt.rcParams["font.family"] = "serif"
plt.rcParams["font.serif"] = ["Liberation Serif","EB Garamond", "DejaVu Serif"]
plt.rcParams["mathtext.fontset"] = "cm"

# Paper-quality sizing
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
    # Embed TrueType fonts in PDF/PS — required by ACM, IEEE, etc.
    "pdf.fonttype":      42,
    "ps.fonttype":       42,
    "hatch.color":       "white",
    "hatch.linewidth":   1.0,
})

csv_data = """backend,dataset,n_docs,dim,clusters,num_queries,total_avg_ms,total_p95_ms,query_prep_avg_ms,send_avg_ms,recv_avg_ms,decode_avg_ms,ranking_avg_ms,mrr_at10,recall_at10
cpu,deep1b-1M,1000000,96,64,10,78.1257,86.1178,8.13676,0.0557038,56.6446,13.1667,0.120083,1,1
cpu,deep1b-5M,5000000,96,256,10,179.821,206.464,38.5597,0.110847,125.873,15.1203,0.155497,0.47,0.79
cpu,deep1b-10M,10000000,96,512,10,269.685,315.014,41.906,0.166178,212.779,14.6753,0.156321,1,1
cpu,deep1b-20M,20000000,96,1024,10,515.225,599.094,68.9327,1.05008,425.477,19.6052,0.158259,1,1
cpu,deep1b-50M,50000000,96,2048,10,1145.46,1361.48,57.1557,5.03477,1043.63,39.4766,0.15815,1,0.96
pim,deep1b-1M,1000000,96,64,10,86.7713,101.168,7.99576,0.0516534,64.6718,13.9224,0.127747,1,1
pim,deep1b-5M,5000000,96,256,10,165.853,177.164,36.9072,0.0969311,113.682,14.9901,0.175037,0.47,0.79
pim,deep1b-10M,10000000,96,512,10,218.678,223.007,42.2433,0.162882,161.526,14.593,0.150642,1,1
pim,deep1b-20M,20000000,96,1024,10,382.549,388.329,68.167,1.47117,293.143,19.6076,0.157361,1,1
pim,deep1b-50M,50000000,96,2048,10,787.466,801.969,58.782,4.34422,685.07,39.1094,0.158507,1,0.96
"""

df = pd.read_csv(io.StringIO(csv_data))
df = df[df["dataset"].str.startswith("deep1b")].copy()
df = df[df["n_docs"] != 5_000_000].copy()
df = df.sort_values(["backend", "n_docs"]).reset_index(drop=True)

# ---- server-side data (used to replace client `recv` with server-side breakdown) ----
cpu_server_csv = """dataset,samples,avg_recv_ms,avg_answer_ms,avg_send_ms,avg_total_ms
deep1b-1M,1000,0.230864,20.39869,27.63498,48.6927
deep1b-5M,1000,1.0105788,86.64479,27.74663,115.8736
deep1b-10M,1000,2.078583,173.7326,25.27583,202.5878
deep1b-20M,1000,4.234806,348.4436,59.59845,413.1608
deep1b-50M,1000,8.650828,852.9388,170.858,1034.4919
"""

pim_server_csv = """dataset,samples,avg_recv_ms,avg_answer_ms,avg_send_ms,avg_total_ms
deep1b-1M,1000,0.2551944,28.13391,27.81916,56.85748
deep1b-5M,1000,1.0474649,74.06181,28.92675,104.78206
deep1b-10M,1000,2.128355,123.2033,27.0301,153.0944
deep1b-20M,1000,4.256802,215.9647,59.64057,281.2176
deep1b-50M,1000,8.675739,493.4711,170.7503,675.7446
"""

cpu_srv = pd.read_csv(io.StringIO(cpu_server_csv))[["dataset", "avg_recv_ms", "avg_send_ms", "avg_answer_ms"]]
cpu_srv["backend"] = "cpu"
pim_srv = pd.read_csv(io.StringIO(pim_server_csv))[["dataset", "avg_recv_ms", "avg_send_ms", "avg_answer_ms"]]
pim_srv["backend"] = "pim"
server_df = pd.concat([cpu_srv, pim_srv], ignore_index=True).rename(columns={
    "avg_recv_ms": "srv_recv_ms",
    "avg_send_ms": "srv_send_ms",
    "avg_answer_ms": "srv_answer_ms",
})

df = df.merge(server_df, on=["backend", "dataset"], how="left")
# communication = everything that isn't compute/prep/decode/rank:
# client send + (server recv + server send) + on-the-wire network transit
# equivalently: client.send + client.recv - server.answer
df["communication_ms"] = df["send_avg_ms"] + df["recv_avg_ms"] - df["srv_answer_ms"]
df["computation_ms"]   = df["srv_answer_ms"]

# Convert ms columns to seconds (column names retained for brevity).
seconds_cols = [
    "total_avg_ms", "query_prep_avg_ms", "communication_ms",
    "computation_ms", "decode_avg_ms", "ranking_avg_ms",
]
df[seconds_cols] = df[seconds_cols] / 1000.0

# -------- figure --------
fig, axes = plt.subplots(1, 2, figsize=(7, 3.2))

# colours
cpu_color = "#d1495b"
pim_color = "#2e86ab"

# ---------- subplot 1: total latency vs n_docs (linear y, evenly spaced x) ----------
ax1 = axes[0]
sizes_sorted = sorted(df["n_docs"].unique())
x_positions = np.arange(len(sizes_sorted))
size_to_x = {n: i for i, n in enumerate(sizes_sorted)}

for backend, color, marker in [("cpu", cpu_color, "o"), ("pim", pim_color, "s")]:
    sub = df[df["backend"] == backend].sort_values("n_docs")
    xs = [size_to_x[n] for n in sub["n_docs"]]
    ax1.plot(
        xs, sub["total_avg_ms"],
        marker=marker, markersize=5, linewidth=2.2,
        color=color, label=backend.upper(),
    )

ax1.set_xticks(x_positions)
ax1.set_xticklabels([f"{int(s/1e6)}M" for s in sizes_sorted])
ax1.set_xlim(-0.25, len(sizes_sorted) - 1 + 0.45)
ax1.set_xlabel("#documents")
ax1.set_ylabel("Latency (s)")
ax1.set_title("(a) #Docs vs Latency", fontweight="bold")
ax1.grid(True, which="major", linestyle="--", alpha=0.6)
ax1.legend(frameon=False, loc="upper left", fontsize=9,
           handlelength=1.2, handletextpad=0.4, borderaxespad=0.3)
ax1.set_axisbelow(True)
ax1.yaxis.set_minor_locator(AutoMinorLocator(2))
ax1.yaxis.set_major_formatter(FuncFormatter(lambda v, _: "" if abs(v) < 1e-9 else f"{v:.1f}"))
ax1.set_ylim(bottom=0.05)  # smallest data point is ~0.08 s

# annotate speedup at each point
cpu_vals = df[df["backend"] == "cpu"].set_index("n_docs")["total_avg_ms"]
pim_vals = df[df["backend"] == "pim"].set_index("n_docs")["total_avg_ms"]
for n in sizes_sorted:
    ratio = cpu_vals[n] / pim_vals[n]
    ax1.annotate(
        f"{ratio:.2f}×",
        xy=(size_to_x[n], pim_vals[n]),
        xytext=(2, -3), textcoords="offset points",
        ha="left", fontsize=6, color="#444",
    )

# ---------- subplot 2: stacked latency breakdown ----------
ax2 = axes[1]

stages = ["query_prep_avg_ms", "communication_ms", "computation_ms", "decode_avg_ms", "ranking_avg_ms"]
stage_labels = ["prep", "comm", "compute", "decode", "rank"]
stage_colors = ["#f4a261", "#e9c46a", "#2e86ab", "#8ac926", "#9d4edd"]

sizes = sizes_sorted
n_groups = len(sizes)
bar_width = 0.35
x_base = np.arange(n_groups)

# global max across both backends — used for consistent label placement
ymax = df.groupby(["backend", "n_docs"])[stages].sum().sum(axis=1).max()
label_y = -ymax * 0.04   # single y for both CPU and PIM labels

for i, backend in enumerate(["cpu", "pim"]):
    sub = df[df["backend"] == backend].set_index("n_docs").loc[sizes]
    bottoms = np.zeros(n_groups)
    offset = (i - 0.5) * bar_width
    for stage, label, color in zip(stages, stage_labels, stage_colors):
        vals = sub[stage].values
        is_pim_compute = (backend == "pim") and (label == "compute")
        if is_pim_compute:
            # Layer 1: solid fill + white hatch (no outline so the white
            # rectangle stroke doesn't show through).
            ax2.bar(
                x_base + offset, vals, bar_width,
                bottom=bottoms, color=color,
                hatch="////", edgecolor="white", linewidth=0,
            )
            # Layer 2: black outline only.
            ax2.bar(
                x_base + offset, vals, bar_width,
                bottom=bottoms, color="none",
                edgecolor="black", linewidth=1,
            )
        else:
            ax2.bar(
                x_base + offset, vals, bar_width,
                bottom=bottoms, color=color,
                edgecolor="black", linewidth=1,
            )
        bottoms += vals

    # total on top of each bar
    for j, total in enumerate(bottoms):
        ax2.text(
            x_base[j] + offset, total + ymax * 0.012,
            f"{total:.2f}",
            ha="center", va="bottom", fontsize=5, color="#222",
        )

ax2.set_xticks(x_base)
ax2.set_xticklabels([f"{int(s/1e6)}M" for s in sizes])
ax2.set_xlabel("#documents")
ax2.set_title("(b) Latency breakdown", fontweight="bold")

from matplotlib.patches import Patch
import matplotlib.colors as mcolors
legend_handles = [
    Patch(facecolor=stage_colors[2], edgecolor="black", linewidth=0.75, label="CPU"),
    Patch(facecolor=stage_colors[2], edgecolor="black", linewidth=0.75, hatch="////", label="PIM"),
    Patch(facecolor=stage_colors[0], edgecolor="black", linewidth=0.75, label="encrypt"),
    Patch(facecolor=stage_colors[1], edgecolor="black", linewidth=0.75, label="communication"),
    Patch(facecolor=stage_colors[3], edgecolor="black", linewidth=0.75, label="decrypt"),
    Patch(facecolor=stage_colors[4], edgecolor="black", linewidth=0.75, label="rank"),
]
# Force white hatch on the compute (PIM) legend swatch (matplotlib ties hatch
# color to edgecolor by default; this overrides via the private attribute).
legend_handles[1]._hatch_color = mcolors.to_rgba("white")
ax2.legend(
    handles=legend_handles,
    frameon=False, fontsize=8, ncol=2,
    loc="upper left", handlelength=1.2, handletextpad=0.4,
    columnspacing=0.8, labelspacing=0.2, borderaxespad=0.4,
)
ax2.grid(True, axis="y", which="major", linestyle="--", alpha=0.4)
ax2.set_axisbelow(True)
ax2.yaxis.set_minor_locator(AutoMinorLocator(2))
ax2.tick_params(axis="x", which="minor", bottom=False, top=False)
ax2.yaxis.set_major_formatter(FuncFormatter(lambda v, _: "" if abs(v) < 1e-9 else f"{v:.1f}"))

# Headroom only on top (no bottom backend labels anymore)
ax2.set_ylim(0, ymax * 1.15)

fig.suptitle("")
plt.tight_layout()
fig.subplots_adjust(wspace=0.22)


out_pdf = "deep1b_cpu_vs_pim.pdf"
out_png = "deep1b_cpu_vs_pim.png"
plt.savefig(out_pdf, bbox_inches="tight")
plt.savefig(out_png, dpi=360, bbox_inches="tight")
print("Saved:", out_pdf)
print("Saved:", out_png)


# ============================================================================
# Independent figure: (a) speedup vs CPU baseline, (b) execution breakdown
# ============================================================================
fig2, axes2 = plt.subplots(1, 2, figsize=(7, 3.2))

# Per-stage colors for this figure (sequential PuBu ramp). compute (CPU & PIM)
# share one color; decrypt keeps its distinct hue.
# order matches `stages`: query_prep, communication, computation, decode, ranking
fig2_stage_colors = ["#74a9cf", "#bdc9e1", "#045a8d", "#ffffcc", "#f1eef6"]
fig2_compute_color = "#045a8d"

# ---------- subplot 1: speedup (CPU normalized to 1, PIM = speedup) ----------
ax3 = axes2[0]

cpu_tot = df[df["backend"] == "cpu"].set_index("n_docs")["total_avg_ms"]
pim_tot = df[df["backend"] == "pim"].set_index("n_docs")["total_avg_ms"]

n_groups = len(sizes_sorted)
x_base = np.arange(n_groups)
bar_width = 0.35

cpu_speedup = np.ones(n_groups)                                   # baseline = 1
pim_speedup = np.array([cpu_tot[n] / pim_tot[n] for n in sizes_sorted])

# CPU: solid compute-blue. PIM: same blue with white hatch (matches breakdown).
compute_color = fig2_compute_color
ax3.bar(x_base - bar_width / 2, cpu_speedup, bar_width,
        color=compute_color, edgecolor="black", linewidth=1)
ax3.bar(x_base + bar_width / 2, pim_speedup, bar_width,
        color=compute_color, hatch="////", edgecolor="white", linewidth=0)
ax3.bar(x_base + bar_width / 2, pim_speedup, bar_width,
        color="none", edgecolor="black", linewidth=1)

# horizontal baseline at 1x
ax3.axhline(1.0, color="#8b0000", linewidth=1.5, linestyle="--", zorder=3)

ax3.set_xticks(x_base)
ax3.set_xticklabels([f"{int(s/1e6)}M" for s in sizes_sorted])
ax3.tick_params(axis="x", pad=5)
ax3.set_xlabel("#documents", labelpad=5)
ax3.set_ylabel("Speedup")
ax3.set_title("(a) End-to-end speedup", fontweight="bold")
ax3.grid(True, axis="y", which="major", linestyle="--", alpha=0.4)
ax3.set_axisbelow(True)
ax3.yaxis.set_minor_locator(AutoMinorLocator(2))
ax3.tick_params(axis="x", which="minor", bottom=False, top=False)
ax3.set_ylim(0, max(pim_speedup.max() * 1.15, 1.15))

# ---------- subplot 2: execution breakdown (normalized contribution) ----------
ax4 = axes2[1]

b_ymax = df.groupby(["backend", "n_docs"])[stages].sum().sum(axis=1).max()

for i, backend in enumerate(["cpu", "pim"]):
    sub = df[df["backend"] == backend].set_index("n_docs").loc[sizes_sorted]
    bottoms = np.zeros(n_groups)
    offset = (i - 0.5) * bar_width
    for stage, color in zip(stages, fig2_stage_colors):
        vals = sub[stage].values  # absolute latency (seconds)
        is_pim_compute = (backend == "pim") and (stage == "computation_ms")
        if is_pim_compute:
            ax4.bar(x_base + offset, vals, bar_width, bottom=bottoms,
                    color=color, hatch="////", edgecolor="white", linewidth=0)
            ax4.bar(x_base + offset, vals, bar_width, bottom=bottoms,
                    color="none", edgecolor="black", linewidth=1)
        else:
            ax4.bar(x_base + offset, vals, bar_width, bottom=bottoms,
                    color=color, edgecolor="black", linewidth=1)
        bottoms += vals

ax4.set_xticks(x_base)
ax4.set_xticklabels([f"{int(s/1e6)}M" for s in sizes_sorted])
ax4.tick_params(axis="x", pad=5)
ax4.set_xlabel("#documents", labelpad=5)
ax4.set_ylabel("Latency (s)")
ax4.set_title("(b) Latency breakdown", fontweight="bold")
ax4.set_ylim(0, b_ymax * 1.05)
ax4.yaxis.set_minor_locator(AutoMinorLocator(2))
ax4.yaxis.set_major_formatter(FuncFormatter(lambda v, _: "" if abs(v) < 1e-9 else f"{v:.1f}"))
ax4.grid(True, axis="y", which="major", linestyle="--", alpha=0.4)
ax4.set_axisbelow(True)
ax4.tick_params(axis="x", which="minor", bottom=False, top=False)

# single shared legend, flat (one row) above both subplots
fig2_legend_handles = [
    Patch(facecolor=fig2_stage_colors[2], edgecolor="black", linewidth=0.75, label="CPU"),
    Patch(facecolor=fig2_stage_colors[2], edgecolor="black", linewidth=0.75, hatch="////", label="PIM"),
    Patch(facecolor=fig2_stage_colors[0], edgecolor="black", linewidth=0.75, label="encrypt"),
    Patch(facecolor=fig2_stage_colors[1], edgecolor="black", linewidth=0.75, label="communication"),
    Patch(facecolor=fig2_stage_colors[3], edgecolor="black", linewidth=0.75, label="decrypt"),
    Patch(facecolor=fig2_stage_colors[4], edgecolor="black", linewidth=0.75, label="rank"),
]
fig2_legend_handles[1]._hatch_color = mcolors.to_rgba("white")
fig2.legend(
    handles=fig2_legend_handles,
    frameon=False, fontsize=11, ncol=len(fig2_legend_handles),
    loc="center", bbox_to_anchor=(0.55, 0.975),
    handlelength=1.2, handletextpad=0.4, columnspacing=0.8,
)

fig2.suptitle("")
plt.tight_layout(rect=[0, 0, 1, 0.98])
fig2.subplots_adjust(wspace=0.32)

out_pdf2 = "deep1b_speedup_breakdown.pdf"
out_png2 = "deep1b_speedup_breakdown.png"
fig2.savefig(out_pdf2, bbox_inches="tight")
fig2.savefig(out_png2, dpi=360, bbox_inches="tight")
print("Saved:", out_pdf2)
print("Saved:", out_png2)
