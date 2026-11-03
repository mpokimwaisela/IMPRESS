"""Figure: CPU execution breakdown (a) and DRAM roofline of EMVP (b)."""
import csv

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

import style
from common import PLOTS, OLD_DATA

DATA_FILE = OLD_DATA / "roofline.csv"

style.apply()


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
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(style.DOUBLE, 2.3))

# ---- (a) share of end-to-end latency per phase on the CPU (100% stacked) ----
x = np.arange(len(sizes_gib))
bar_width = 0.5
phases = [
    (query_encrypt_ms, "Query encrypt", style.STAGE["encrypt"]),
    (emvp_ms, "EMVP (CPU)", style.CPU),
    (decrypt_ms, "Decrypt", style.STAGE["decrypt"]),
]
totals = query_encrypt_ms + emvp_ms + decrypt_ms
bottoms = np.zeros(len(sizes_gib))
for vals, label, color in phases:
    share = 100.0 * vals / totals
    ax1.bar(x, share, bar_width, bottom=bottoms, label=label, **style.bar_kwargs(color))
    # Print the share inside the segment only where it fits.
    for xi, b, v in zip(x, bottoms, share):
        if v >= 8:
            ax1.text(xi, b + v / 2, f"{v:.0f}%", ha="center", va="center", fontsize=6.5,
                     color="white" if color == style.STAGE["decrypt"] else style.INK)
    bottoms += share
ax1.set_xticks(x)
# Absolute end-to-end latency under each size, so the shares keep their scale.
ax1.set_xticklabels([f"{v:g} GiB\n({t:.0f} ms)" for v, t in zip(sizes_gib, totals)])
style.categorical_x(ax1)
ax1.set_xlabel("Database size (end-to-end latency)")
ax1.set_ylabel("Share of latency (%)")
ax1.set_title("(a) Execution breakdown", pad=14)
ax1.set_ylim(0, 100)
ax1.set_yticks(range(0, 101, 20))
ax1.margins(x=0.12)
ax1.legend(handles=[Patch(facecolor=c, edgecolor="black", linewidth=0.5, label=l)
                    for _, l, c in phases],
           loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3,
           borderaxespad=0.2)

# ---- (b) DRAM roofline ----
x_left, x_right = 1e-3, 1e3
y_bottom, y_top = 0.03, P_PEAK * 3.0
I_range = np.logspace(np.log10(x_left), np.log10(x_right), 800)
P_roof = np.minimum(B_DRAM * I_range, P_PEAK)

mem_bound = I_range <= I_RIDGE
ax2.fill_between(I_range[mem_bound], y_bottom, P_roof[mem_bound],
                 color="#EEEEEE", linewidth=0, zorder=0)
ax2.plot(I_range, P_roof, color=style.INK, linewidth=1.0, zorder=2)
ax2.plot([I_RIDGE, I_RIDGE], [y_bottom, P_PEAK], color=style.MUTED,
         linewidth=0.6, linestyle=(0, (3, 2)), zorder=1)
ax2.plot(intensity, perf_gops, linestyle="none", zorder=5,
         **{k: v for k, v in style.line_kwargs(style.CPU, "D").items() if k != "linewidth"})

ax2.set_xscale("log")
ax2.set_yscale("log")
ax2.set_xlim(x_left, x_right)
ax2.set_ylim(y_bottom, y_top)
ax2.set_xlabel("Operational intensity (ops/byte)")
ax2.set_ylabel("Performance (GOPS)")
ax2.set_title("(b) Roofline: EMVP on CPU", pad=14)

# Point labels: the three sizes sit close together, so label them as one
# stacked column to the right instead of one label per point.
label_y = perf_gops.max() * 1.0
ax2.annotate("\n".join(f"{s:g} GiB" for s in sizes_gib[::-1]),
             (intensity.max(), label_y), xytext=(8, 0), textcoords="offset points",
             ha="left", va="center", fontsize=6.5, color=style.INK_2, linespacing=1.05)
ax2.text(1.2e2, P_PEAK * 1.25, "Peak compute", ha="center", va="bottom",
         fontsize=7, color=style.INK_2)
ax2.text(I_RIDGE * 1.25, y_bottom * 1.6, f"ridge {I_RIDGE:.0f} ops/B", ha="left",
         va="bottom", fontsize=6.5, color=style.MUTED)
ax2.text(0.1, 0.12, "Memory-bound", ha="center", va="center", fontsize=7,
         color=style.MUTED)

plt.tight_layout()
fig.subplots_adjust(wspace=0.32)

# "DRAM bandwidth" rides the slanted roof; compute the angle after layout.
fig.canvas.draw()
p0 = ax2.transData.transform((x_left, B_DRAM * x_left))
p1 = ax2.transData.transform((I_RIDGE, P_PEAK))
slope_angle = np.degrees(np.arctan2(p1[1] - p0[1], p1[0] - p0[0]))
xt = np.sqrt(x_left * I_RIDGE)
ax2.text(xt, B_DRAM * xt * 1.6, f"DRAM {B_DRAM:g} GB/s", rotation=slope_angle,
         rotation_mode="anchor", ha="center", va="bottom", fontsize=7,
         color=style.INK_2)

style.save(fig, PLOTS, "combined_execution_roofline")
