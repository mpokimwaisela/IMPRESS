"""Figure: CPU execution breakdown (a) and DRAM roofline of EMVP (b), with the
in-cache control point (control.csv) on the roofline.

Reads roofline.csv of the newest `impress.py run roofline` (falls back to
benchmarks/results/old_data/roofline.csv), rows with THREADS OpenMP threads
(`-- --threads N` to pick another count). Work and traffic count the encoded
matrix the server streams (m x n, n ~ 1.25 l): 2mn operations, 4mn + 4n + 4ms
bytes. The roofs are the read-stream bandwidth and the peak of Answer's AVX2
multiply-accumulate loop, measured with the same threads.
"""
import argparse
import csv

import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

import style
from common import OLD_DATA, latest

THREADS = 32   # the whole server (both sockets); 16 = one socket
_args = argparse.ArgumentParser()
_args.add_argument("--threads", type=int, default=THREADS)
THREADS = _args.parse_args().threads
DATA_FILE = (latest("roofline") / "roofline.csv"
             if (latest("roofline") / "roofline.csv").is_file() else OLD_DATA / "roofline.csv")
# EMVP on the CPU: the pale ochre of the scalar PU in pim_architecture.py.
EMVP_COLOUR = tuple(np.array(matplotlib.colors.to_rgb(style.CPU)) * 0.4 + 0.6)

style.apply()
# Large type, as the PIM architecture figure (which sits at the same width).
FS = 11
plt.rcParams.update({"font.size": FS, "axes.labelsize": FS, "axes.titlesize": FS,
                     "xtick.labelsize": FS - 1, "ytick.labelsize": FS - 1,
                     "legend.fontsize": FS - 0.5})


def load_roofline_data(csv_path):
    rows = []
    with csv_path.open(newline="") as data_file:
        reader = csv.DictReader(data_file)
        for row in reader:
            if "threads" in row and int(row["threads"]) != THREADS:
                continue
            rows.append({
                "size_gib": float(row["size_gib"]),
                "query_encrypt_ms": float(row["query_encrypt_ms"]),
                "emvp_ms": float(row["emvp_ms"]),
                "decrypt_ms": float(row["decrypt_ms"]),
                "m": float(row["m"]),
                "l": float(row["l"]),
                "n": float(row.get("n") or row["l"]),   # old data: plaintext width only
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
        "n_vals": np.array([row["n"] for row in rows], dtype=float),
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
n_vals = data["n_vals"]
s_vals = data["s_vals"]
B_DRAM = data["b_dram_gbs"]
P_PEAK = data["p_peak_gops"]
I_RIDGE = P_PEAK / B_DRAM


ops = 2.0 * m_vals * n_vals   # one multiply-add per encoded-matrix element

bytes_moved = (
    4.0 * m_vals * n_vals +  # encoded matrix read
    4.0 * n_vals +           # query read
    4.0 * m_vals * s_vals    # result write
)

intensity = ops / bytes_moved
perf_gops = ops / (emvp_ms / 1000.0) / 1e9

# -------- figure --------
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(style.DOUBLE, 2.5))   # crops to about 2.98:1, as pim_architecture, as pim_architecture

# ---- (a) share of end-to-end latency per phase on the CPU (100% stacked) ----
x = np.arange(len(sizes_gib))
bar_width = 0.5
phases = [
    (query_encrypt_ms, "Query encrypt", style.STAGE["encrypt"]),
    (emvp_ms, "EMVP (CPU)", EMVP_COLOUR),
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
            ax1.text(xi, b + v / 2, f"{v:.0f}%", ha="center", va="center", fontsize=FS - 1,
                     color="white" if color == style.STAGE["decrypt"] else style.INK)
    bottoms += share
ax1.set_xticks(x)
ax1.set_xticklabels([f"{v:g}" for v in sizes_gib])
style.categorical_x(ax1)
ax1.set_xlabel("Database size (GiB)")
ax1.set_ylabel("Share of latency (%)")
ax1.set_title("(a) Execution breakdown", pad=11)
ax1.set_ylim(0, 100)
ax1.set_yticks(range(0, 101, 20))
ax1.margins(x=0.12)
legend_handles = [Patch(facecolor=c, edgecolor="black", linewidth=0.5, label=l)
                  for _, l, c in phases]

# ---- (b) DRAM roofline ----
x_left, x_right = 1e-2, 1e2   # the region the points and the ridge occupy
y_bottom, y_top = 0.2, P_PEAK * 3.0
I_range = np.logspace(np.log10(x_left), np.log10(x_right), 800)
P_roof = np.minimum(B_DRAM * I_range, P_PEAK)

mem_bound = I_range <= I_RIDGE
ax2.fill_between(I_range[mem_bound], y_bottom, P_roof[mem_bound],
                 color="#EEEEEE", linewidth=0, zorder=0)
ax2.plot(I_range, P_roof, color=style.INK, linewidth=1.0, zorder=2)
ax2.plot([I_RIDGE, I_RIDGE], [y_bottom, P_PEAK], color=style.MUTED,
         linewidth=0.6, linestyle=(0, (3, 2)), zorder=1)
ax2.plot(intensity, perf_gops, linestyle="none", zorder=5,
         **{k: v for k, v in style.line_kwargs(EMVP_COLOUR, "D").items() if k != "linewidth"})

# In-cache control (control.csv of the same run): the first size's kernel shape
# on so few rows that the encoded matrix stays in the last-level cache. Same
# intensity, higher rate: the DRAM point is held down by memory, not compute.
CONTROL_FILE = DATA_FILE.parent / "control.csv"
if CONTROL_FILE.is_file():
    with CONTROL_FILE.open(newline="") as f:
        cache = next((r for r in csv.DictReader(f)
                      if int(r["threads"]) == THREADS and r["case"] == "cache"), None)
    if cache:
        m_c, n_c, s_c = float(cache["m"]), float(cache["n"]), s_vals[0]
        i_cache = 2 * m_c * n_c / (4 * m_c * n_c + 4 * n_c + 4 * m_c * s_c)
        p_cache = float(cache["answer_gops"])
        ax2.plot([i_cache], [p_cache], linestyle="none", zorder=5,
                 **{**{k: v for k, v in style.line_kwargs(EMVP_COLOUR, "D").items()
                       if k != "linewidth"}, "markerfacecolor": "white"})
        ax2.annotate("", (i_cache, p_cache * 0.88), xytext=(intensity[0], perf_gops[0] * 1.12),
                     arrowprops={"arrowstyle": "-|>", "color": style.INK_2, "linewidth": 0.8,
                                 "mutation_scale": 7, "shrinkA": 0, "shrinkB": 0}, zorder=4)
        db_mib = m_c * l_vals[0] * 4 / 2**20   # database size, as the GiB labels
        ax2.annotate(f"{db_mib:.1f} MiB, in cache\n{p_cache / perf_gops[0]:.1f}$\\times$",
                     (i_cache, p_cache), xytext=(-6, 0), textcoords="offset points",
                     ha="right", va="center", fontsize=FS - 3.5, color=style.INK_2,
                     linespacing=0.95)

ax2.set_xscale("log")
ax2.set_yscale("log")
ax2.set_xlim(x_left, x_right)
ax2.set_ylim(y_bottom, y_top)
ax2.set_xlabel("Operational intensity (ops/byte)")
ax2.set_ylabel("Performance (GOPS)")
ax2.set_title("(b) Roofline: EMVP on CPU", pad=11)

# Point labels: the three sizes sit close together, so label them as one
# stacked column to the right (top line level with the top point).
ax2.annotate("\n".join(f"{s:g} GiB" for s in sizes_gib[::-1]),
             (intensity.max(), perf_gops.max()), xytext=(6, 4), textcoords="offset points",
             ha="left", va="top", fontsize=FS - 3.5, color=style.INK_2, linespacing=0.95)
ax2.text(x_right / 1.15, P_PEAK * 1.15, "Peak compute", ha="right", va="bottom",
         fontsize=FS - 1, color=style.INK_2)   # above the flat roof, clear of the ridge line
ax2.text(I_RIDGE * 1.18, y_bottom * 1.5, f"ridge {I_RIDGE:.0f} ops/B", rotation=90,
         ha="left", va="bottom", fontsize=FS - 1.5, color=style.MUTED)
ax2.text(np.sqrt(0.3 * I_RIDGE), y_bottom * 2.2, "Memory-bound", ha="center",
         va="center", fontsize=FS - 1, color=style.MUTED)

plt.tight_layout(rect=(0, 0, 1, 0.915))   # room for the legend inside the figure
fig.subplots_adjust(wspace=0.3)
fig.legend(handles=legend_handles, loc="upper center", bbox_to_anchor=(0.5, 1.0),
           ncol=len(legend_handles), frameon=False, columnspacing=1.6)

# "DRAM bandwidth" rides the slanted roof; compute the angle after layout.
fig.canvas.draw()
p0 = ax2.transData.transform((x_left, B_DRAM * x_left))
p1 = ax2.transData.transform((I_RIDGE, P_PEAK))
slope_angle = np.degrees(np.arctan2(p1[1] - p0[1], p1[0] - p0[0]))
xt = x_left * 1.8   # just under the roof, left of the points (the in-cache point is above it)
ax2.text(xt, B_DRAM * xt / 1.18, f"DRAM {B_DRAM:.1f} GB/s", rotation=slope_angle,
         rotation_mode="anchor", ha="left", va="top", fontsize=FS - 3,
         color=style.INK_2, transform_rotates_text=False)

style.save(fig, "execution_roofline")
