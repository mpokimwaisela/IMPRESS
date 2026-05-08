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
cpu,deep1b-1M,1000000,96,64,1000,80.043,85.8983,8.10777,0.0500308,58.1428,13.6174,0.123039,0.999,0.09863
cpu,deep1b-5M,5000000,96,256,1000,203.956,210.606,39.1723,0.0751188,149.921,14.6345,0.151645,0.48975,0.08128
cpu,deep1b-10M,10000000,96,512,1000,286.342,298.563,43.5422,0.126159,228.492,14.026,0.153635,0.997,0.09748
cpu,deep1b-20M,20000000,96,1024,1000,555.899,559.137,74.6606,0.215863,461.844,19.0227,0.154321,0.9972,0.09728
cpu,deep1b-50M,50000000,96,2048,1000,1224.33,1234.34,61.2315,0.509611,1124.47,37.9506,0.161789,0.994,0.09661
cpu,ms_marco,8841823,384,512,1000,898.652,903.146,68.2464,0.479693,803.041,26.7455,0.137274,0.25426,0.422
pim,deep1b-1M,1000000,96,64,1000,79.7113,94.276,8.11967,0.0525799,57.4873,13.923,0.126808,0.999,0.09863
pim,deep1b-5M,5000000,96,256,1000,172.426,188.973,39.2267,0.0718397,118.353,14.6214,0.151431,0.48975,0.08128
pim,deep1b-10M,10000000,96,512,1000,238.297,253.409,44.0136,0.12536,179.966,14.037,0.153541,0.997,0.09748
pim,deep1b-20M,20000000,96,1024,1000,447.747,460.157,74.4555,0.223356,354.062,18.8512,0.152557,0.9972,0.09728
pim,deep1b-50M,50000000,96,2048,1000,934.497,951.225,61.4131,0.507519,834.629,37.7837,0.161414,0.994,0.09661
pim,ms_marco,8841823,384,512,1000,704.122,718.922,68.1638,0.517442,608.586,26.7155,0.136959,0.25426,0.422
"""

df = pd.read_csv(io.StringIO(csv_data))
df = df[df["dataset"].str.startswith("deep1b")].copy()
df = df[df["n_docs"] != 5_000_000].copy()
df = df.sort_values(["backend", "n_docs"]).reset_index(drop=True)

# ---- server-side data (used to replace client `recv` with server-side breakdown) ----
cpu_server_csv = """dataset,samples,avg_recv_ms,avg_answer_ms,avg_send_ms,avg_total_ms,avg_answer_per_probe_ms
deep1b-1M,1000,0.238115,22.288420,25.980688,48.547412,22.288420
deep1b-5M,1000,1.015839,111.225408,27.251823,139.535928,111.225408
deep1b-10M,1000,2.080963,191.062236,20.879286,214.109708,191.062236
deep1b-20M,1000,4.177096,384.627912,57.330144,446.255752,384.627912
deep1b-50M,1000,8.584834,932.279353,166.912050,1107.995510,932.279353
ms_marco,1000,8.484095,664.856749,112.152641,785.693029,664.856749
"""

pim_server_csv = """dataset,samples,avg_recv_ms,avg_answer_ms,avg_send_ms,avg_total_ms
deep1b-1M,1000,0.262701,21.775092,25.527356,47.645155
deep1b-5M,1000,1.073651,79.323424,26.656530,107.111890
deep1b-10M,1000,2.150003,142.206350,21.177138,165.628402
deep1b-20M,1000,4.283740,276.746005,56.392157,337.571497
deep1b-50M,1000,8.715961,642.798683,167.364884,819.080726
ms_marco,1000,8.636821,470.267685,114.231249,593.332001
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
    Patch(facecolor=stage_colors[0], edgecolor="black", linewidth=0.75, label="query_prep"),
    Patch(facecolor=stage_colors[1], edgecolor="black", linewidth=0.75, label="comm"),
    Patch(facecolor=stage_colors[2], edgecolor="black", linewidth=0.75, label="compute (CPU)"),
    Patch(facecolor=stage_colors[2], edgecolor="black", linewidth=0.75, hatch="////", label="compute (PIM)"),
    Patch(facecolor=stage_colors[3], edgecolor="black", linewidth=0.75, label="decrypt"),
    Patch(facecolor=stage_colors[4], edgecolor="black", linewidth=0.75, label="rank"),
]
# Force white hatch on the compute (PIM) legend swatch (matplotlib ties hatch
# color to edgecolor by default; this overrides via the private attribute).
legend_handles[3]._hatch_color = mcolors.to_rgba("white")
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
