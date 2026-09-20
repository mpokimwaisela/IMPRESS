import csv
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import AutoMinorLocator, FuncFormatter
from matplotlib.patches import Patch

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT_DIR = SCRIPT_DIR.parent
DATA_FILE = ROOT_DIR / "benchmarks" / "old_data" / "roofline.csv"
PLOTS_DIR = ROOT_DIR / "benchmarks" / "plots"

# Use EB Garamond if available, fall back to a clean serif otherwise.
plt.rcParams["font.family"] = "serif"
plt.rcParams["font.serif"] = ["Liberation Serif", "EB Garamond", "DejaVu Serif"]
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

def load_roofline_data(csv_path):
    rows = []
    with csv_path.open(newline="") as data_file:
        reader = csv.DictReader(data_file)
        for row in reader:
            rows.append({
                "size_gib": float(row["size_gib"]),
                "query_encrypt_ms": float(row["query_encrypt_ms"]),
                "emvp_ms": float(row["emvp_ms"]),
                "decrypt_ms": float(row["decrypt_ms"]),
                "m": float(row["m"]),
                "l": float(row["l"]),
                "s": float(row["s"]),
                "b_dram_gbs": float(row["b_dram_gbs"]),
                "p_peak_gops": float(row["p_peak_gops"]),
            })

    rows.sort(key=lambda row: row["size_gib"])
    b_dram_values = {row["b_dram_gbs"] for row in rows}
    p_peak_values = {row["p_peak_gops"] for row in rows}
    if len(b_dram_values) != 1 or len(p_peak_values) != 1:
        raise ValueError(f"Expected one roofline constant set in {csv_path}")

    return {
        "sizes_gib": np.array([row["size_gib"] for row in rows], dtype=float),
        "query_encrypt_ms": np.array([row["query_encrypt_ms"] for row in rows], dtype=float),
        "emvp_ms": np.array([row["emvp_ms"] for row in rows], dtype=float),
        "decrypt_ms": np.array([row["decrypt_ms"] for row in rows], dtype=float),
        "m_vals": np.array([row["m"] for row in rows], dtype=float),
        "l_vals": np.array([row["l"] for row in rows], dtype=float),
        "s_vals": np.array([row["s"] for row in rows], dtype=float),
        "b_dram_gbs": rows[0]["b_dram_gbs"],
        "p_peak_gops": rows[0]["p_peak_gops"],
    }


data = load_roofline_data(DATA_FILE)
sizes_gib = data["sizes_gib"]
query_encrypt_ms = data["query_encrypt_ms"]
emvp_ms = data["emvp_ms"]
decrypt_ms = data["decrypt_ms"]
m_vals = data["m_vals"]
l_vals = data["l_vals"]
s_vals = data["s_vals"]
B_DRAM = data["b_dram_gbs"]
P_PEAK = data["p_peak_gops"]
I_RIDGE = P_PEAK / B_DRAM


ops = 2.0 * m_vals * l_vals

bytes_moved = (
    4.0 * m_vals * l_vals +  # matrix read
    4.0 * l_vals +           # vector read
    4.0 * m_vals * s_vals    # result write
)

intensity = ops / bytes_moved
perf_gops = ops / (emvp_ms / 1000.0) / 1e9

# -------- figure --------
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7, 3.2))

# shared palette (matches plot_latency_vs_docs.py)
prep_color    = "#f4a261"
compute_color = "#2e86ab"
decode_color  = "#8ac926"

# ============================================================
# Subplot 1: stacked execution phases
# ============================================================
x = np.arange(len(sizes_gib))
bar_width = 0.3

phases = [
    (query_encrypt_ms, "Query Encrypt", prep_color),
    (emvp_ms,          "EMVP",          compute_color),
    (decrypt_ms,       "Decrypt",       decode_color),
]

bottoms = np.zeros(len(sizes_gib))
for vals, label, color in phases:
    ax1.bar(
        x, vals, bar_width,
        bottom=bottoms, color=color,
        edgecolor="black", linewidth=1, label=label,
    )
    bottoms += vals

totals = query_encrypt_ms + emvp_ms + decrypt_ms
ymax1 = totals.max()

ax1.set_xticks(x)
ax1.set_xticklabels([f"{int(v)}" for v in sizes_gib])
ax1.set_xlabel("Database size (GiB)")
ax1.set_ylabel("Time (ms)")
ax1.set_title("(a) Execution breakdown", fontweight="bold")

legend_handles = [
    Patch(facecolor=prep_color,    edgecolor="black", linewidth=0.75, label="Query"),
    Patch(facecolor=compute_color, edgecolor="black", linewidth=0.75, label="EMVP"),
    Patch(facecolor=decode_color,  edgecolor="black", linewidth=0.75, label="Decrypt"),
]
ax1.legend(
    handles=legend_handles,
    frameon=False, fontsize=9, loc="upper left",
    handlelength=1.2, handletextpad=0.4, borderaxespad=0.4,
    labelspacing=0.2,
)
ax1.grid(True, axis="y", which="major", linestyle="--", alpha=0.4)
ax1.set_axisbelow(True)
ax1.yaxis.set_minor_locator(AutoMinorLocator(2))
ax1.tick_params(axis="x", which="minor", bottom=False, top=False)
ax1.yaxis.set_major_formatter(FuncFormatter(lambda v, _: "" if abs(v) < 1e-9 else f"{v:.0f}"))
ax1.set_ylim(0, ymax1 * 1.15)

# ============================================================
# Subplot 2: DRAM roofline
# ============================================================
I_range = np.logspace(-3, 3, 800)
P_memory = B_DRAM * I_range
P_roof = np.minimum(P_memory, P_PEAK)

ax2.loglog(I_range, P_roof, linewidth=2.4, color=compute_color)

# Fix the axis limits so the roofline runs edge-to-edge: the slanted memory
# roof down to the bottom-left, the flat compute roof out to the right edge.
x_left, x_right = 1e-3, 1e3
y_bottom, y_top = 0.03, P_PEAK * 3.0
ax2.set_xlim(x_left, x_right)
ax2.set_ylim(y_bottom, y_top)

# Shade the memory-bound region (left of the ridge, under the roofline).
mem_bound = I_range <= I_RIDGE
ax2.fill_between(
    I_range[mem_bound], y_bottom, P_roof[mem_bound],
    color="#aed6e6", alpha=0.5, zorder=0,
)

# Drop a dashed line from the ridge (where the memory roof meets the compute
# peak) down to the x-axis to mark the ridge operational intensity.
ax2.plot(
    [I_RIDGE, I_RIDGE], [y_bottom, P_PEAK],
    linestyle="--", linewidth=2.4, color="black", zorder=1,
)

# Plot one point for each database size.
ax2.scatter(
    intensity, perf_gops, s=80, marker="o", color=compute_color,
    edgecolor="black", linewidth=1, zorder=5, label="EMVP",
)
label_offsets = {1: (6, -3), 5: (6, 0), 10: (6, 3)}
for size_gib, intensity_value, performance_value in zip(sizes_gib, intensity, perf_gops):
    ax2.annotate(
        f"{size_gib:g} GiB",
        (intensity_value, performance_value),
        xytext=label_offsets.get(int(size_gib), (5, 0)),
        textcoords="offset points",
        fontsize=6, color="black",
    )

ax2.set_xlabel("Operational intensity (ops/byte)")
ax2.set_ylabel("Performance (GOPS)")
ax2.set_title("(b) Roofline model", fontweight="bold")
ax2.grid(True, axis="y", which="major", linestyle="--", alpha=0.4)
ax2.set_axisbelow(True)
ax2.legend(
    frameon=False, fontsize=8, loc="upper left",
    handletextpad=0.3, borderaxespad=0.4, labelspacing=0.2,
)

# "Peak compute" labels the flat roof (no rotation needed).
ax2.text(
    1.2e2, P_PEAK * 1.1, "Peak",
    ha="center", va="bottom", fontsize=9, color="black",
)
ax2.text(
    1.2e2, P_PEAK * 0.9, "Compute",
    ha="center", va="top", fontsize=9, color="black",
)

# Label the shaded memory-bound region (two centered lines).
ax2.text(
    0.1, 0.1, "Memory Bound\nRegion",
    ha="center", va="center", multialignment="center",
    fontsize=9, color="black",
)

plt.tight_layout()
fig.subplots_adjust(wspace=0.32)

# "DRAM bandwidth" rides the middle of the slanted memory roof. Compute the
# rotation AFTER the final layout so the text slope matches the line exactly.
fig.canvas.draw()
p0 = ax2.transData.transform((1e-3, B_DRAM * 1e-3))
p1 = ax2.transData.transform((I_RIDGE, P_PEAK))
slope_angle = np.degrees(np.arctan2(p1[1] - p0[1], p1[0] - p0[0]))
xt = np.sqrt(1e-3 * I_RIDGE)   # geometric midpoint of the slanted segment
ax2.text(
    xt, B_DRAM * xt * 1.7, "DRAM bandwidth",
    rotation=slope_angle, rotation_mode="anchor",
    ha="center", va="bottom", fontsize=9, color="black",
)

PLOTS_DIR.mkdir(parents=True, exist_ok=True)
out_png = PLOTS_DIR / "combined_execution_roofline.png"
out_pdf = PLOTS_DIR / "combined_execution_roofline.pdf"
fig.savefig(out_png, dpi=360, bbox_inches="tight")
fig.savefig(out_pdf, bbox_inches="tight")
print("Saved:", out_pdf)
print("Saved:", out_png)
