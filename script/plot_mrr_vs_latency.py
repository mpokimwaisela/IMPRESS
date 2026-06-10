import csv
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import AutoMinorLocator, MultipleLocator

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT_DIR = SCRIPT_DIR.parent
DATA_FILE = ROOT_DIR / "benchmarks" / "data" / "mrr_vs_latency.csv"
PLOTS_DIR = ROOT_DIR / "benchmarks" / "plots"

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

def load_results(csv_path):
    results = {}

    with csv_path.open(newline="") as data_file:
        reader = csv.DictReader(data_file)
        for row in reader:
            dataset = row["dataset"]
            kind = row["kind"]
            technique = row["technique"]
            mrr = float(row["mrr_at10"])

            data = results.setdefault(dataset, {"scatter": {}, "lines": {}})
            if kind == "scatter":
                data["scatter"][technique] = (float(row["latency_seconds"]), mrr)
            elif kind == "line":
                data["lines"][technique] = mrr
            else:
                raise ValueError(f"Unknown row kind {kind!r} in {csv_path}")

    return results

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
    "IMPRESS":    {"color": "#2e86ab", "marker": "o", "label": "IMPRESS"},
    "Compass":    {"color": "#d1495b", "marker": "s", "label": "Compass"},
    "HE-cluster": {"color": "#2a9d8f", "marker": "^", "label": "HE-cluster"},
    "Plaintext":  {"color": "#444444", "marker": "D", "label": "Plaintext"},
}

# ---- styling: reference lines ----
LINE_STYLE = {
    "BM25":       {"color": "#9d4edd", "linestyle": "--", "label": "BM25"},
    "TF-IDF":     {"color": "#f4a261", "linestyle": "-.", "label": "TF-IDF"},
    "Bruteforce": {"color": "#666666", "linestyle": ":",  "label": "Bruteforce"},
}

RESULTS = load_results(DATA_FILE)
DATASETS = list(RESULTS)

# -------- figure --------
fig, axes = plt.subplots(1, 3, figsize=(12, 4))

for ax, dataset in zip(axes, DATASETS):
    data = RESULTS[dataset]

    # scatter techniques (one point each)
    for tech, (lat, mrr) in data["scatter"].items():
        style = SCATTER_STYLE[tech]
        ax.plot(
            lat, mrr,
            marker=style["marker"], markersize=12, linestyle="none",
            color=style["color"], label=style["label"],
            markeredgecolor="black", markeredgewidth=1.0,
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

PLOTS_DIR.mkdir(parents=True, exist_ok=True)
out_pdf = PLOTS_DIR / "mrr_vs_latency.pdf"
out_png = PLOTS_DIR / "mrr_vs_latency.png"
plt.savefig(out_pdf, bbox_inches="tight")
plt.savefig(out_png, dpi=360, bbox_inches="tight")
print("Saved:", out_pdf)
print("Saved:", out_png)
