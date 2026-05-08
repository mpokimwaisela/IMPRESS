import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import AutoMinorLocator, MultipleLocator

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
})

# ---------------------------------------------------------------------------
# DUMMY DATA — replace with real numbers later.
# scatter techniques: single (latency_seconds, mrr_at10) point
# line techniques:    single mrr_at10 value (drawn as a horizontal reference)
# ---------------------------------------------------------------------------
RESULTS = {

    "DEEP1B-10M": {
        "scatter": {
            "IMPRESS":    (0.238297,  0.9991), # Good
            "Compass":    (0.672, 0.9963), # Both Good, but comm cost: 384552764 bytes 
            "HE-cluster": (216, 0.9998), # measured locally (single-query) + 6.3 transmission of ciphertexts of 786601508 bytes 
            "Plaintext":  (0.0012, 0.9976),
        },
        "lines": {
            "Bruteforce": 1,
        },
    },

    "TripClick": {
        "scatter": {
            "IMPRESS":    (0.323332001,   0.2309), # Good number
            "Compass":    (1.498,   0.2988), # Both Good, but without comm cost: 992894588 bytes 
            "HE-cluster": (507.0, 0.1317), # extrapolated from DEEP1B (compute scales as 2935*768/10000*96 = 2.35x; +15s comm @1Gbps)
            "Plaintext":  (0.0033, 0.3019),
        },
        "lines": { # Good numbers here from compass, as i use their embeddings
            "BM25":       0.276,
            "TF-IDF":     0.231,
            "Bruteforce": 0.305,  
        },
    },
    "MS MARCO": {
        "scatter": {
            "IMPRESS":    (0.704122,   0.223037), # Good
            "Compass":    (1.798,   0.3288), # Good, but without comm cost: 1069854524 bytes
            "HE-cluster": (863.0, 0.1913), # extrapolated from DEEP1B (compute 4x at npc=10000,dim=384; +25s comm @1Gbps)
            "Plaintext":  (0.0026, 0.3313),
        },
        "lines": { # Good numbers here
            "BM25":       0.187,
            "TF-IDF":     0.112,
            "Bruteforce": 0.3377, 
        },
    },
}

DATASETS = ["DEEP1B-10M", "TripClick", "MS MARCO"]

# Per-dataset y-axis: ymin/ymax bound the view; step controls major tick spacing.
# ymax is set slightly above the highest value to leave headroom under the spine
# while keeping ticks aligned to `step` (locator only shows ticks inside ylim).
Y_AXIS = {
    "TripClick":  {"ymin": 0.0, "ymax": 0.4,  "step": 0.1},
    "MS MARCO":   {"ymin": 0.0, "ymax": 0.4,  "step": 0.1},
    "DEEP1B-10M": {"ymin": 0.4, "ymax": 1.05, "step": 0.2},
}

# ---- styling: scatter techniques (Pareto curves) ----
SCATTER_STYLE = {
    "IMPRESS":    {"color": "#d1495b", "marker": "o", "label": "IMPRESS"},
    "Compass":    {"color": "#2e86ab", "marker": "s", "label": "Compass"},
    "HE-cluster": {"color": "#8ac926", "marker": "^", "label": "HE-cluster"},
    "Plaintext":  {"color": "#444444", "marker": "D", "label": "Plaintext"},
}

# ---- styling: reference lines ----
LINE_STYLE = {
    "BM25":       {"color": "#9d4edd", "linestyle": "--", "label": "BM25"},
    "TF-IDF":     {"color": "#f4a261", "linestyle": "-.", "label": "TF-IDF"},
    "Bruteforce": {"color": "#666666", "linestyle": ":",  "label": "Bruteforce"},
}

# -------- figure --------
fig, axes = plt.subplots(1, 3, figsize=(12, 4))

for ax, dataset in zip(axes, DATASETS):
    data = RESULTS[dataset]

    # scatter techniques (one point each)
    for tech, (lat, mrr) in data["scatter"].items():
        style = SCATTER_STYLE[tech]
        ax.plot(
            lat, mrr,
            marker=style["marker"], markersize=11, linestyle="none",
            color=style["color"], label=style["label"],
            markeredgecolor="white", markeredgewidth=1.0,
        )

    # horizontal reference lines
    for tech, mrr in data["lines"].items():
        style = LINE_STYLE[tech]
        ax.axhline(
            y=mrr,
            color=style["color"], linestyle=style["linestyle"],
            linewidth=2.0, label=style["label"],
        )

    ax.set_xscale("log")
    ax.set_xlabel("Latency (s)")
    ax.set_title(dataset, fontweight="bold")
    ax.grid(True, which="major", linestyle="--", alpha=0.5)
    ax.set_axisbelow(True)
    yconf = Y_AXIS[dataset]
    ax.set_ylim(yconf["ymin"], yconf["ymax"])
    ax.yaxis.set_major_locator(MultipleLocator(yconf["step"]))
    ax.yaxis.set_minor_locator(AutoMinorLocator(2))

axes[0].set_ylabel("MRR@10")

# Single legend across the whole figure (deduplicated, preserving order)
seen = set()
handles, labels = [], []
for ax in axes:
    for h, l in zip(*ax.get_legend_handles_labels()):
        if l not in seen:
            seen.add(l)
            handles.append(h)
            labels.append(l)

fig.legend(
    handles, labels,
    loc="upper center", ncol=len(labels),
    frameon=False, fontsize=10,
    handlelength=1.8, handletextpad=0.5, columnspacing=1.4,
    bbox_to_anchor=(0.5, 1.02),
)

plt.tight_layout()
fig.subplots_adjust(top=0.82, wspace=0.32)

out_pdf = "mrr_vs_latency.pdf"
out_png = "mrr_vs_latency.png"
plt.savefig(out_pdf, bbox_inches="tight")
plt.savefig(out_png, dpi=360, bbox_inches="tight")
print("Saved:", out_pdf)
print("Saved:", out_png)
