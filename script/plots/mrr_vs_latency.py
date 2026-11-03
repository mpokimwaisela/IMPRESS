"""Figure: retrieval quality (MRR@10) against query latency per dataset."""
import csv

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import LogLocator, MultipleLocator

import style
from common import PLOTS, OLD_DATA

DATA_FILE = OLD_DATA / "mrr_vs_latency.csv"

style.apply()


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

# Per-dataset y-axis range and major tick spacing.
Y_AXIS = {
    "TripClick": {"ymin": 0.0, "ymax": 0.4, "step": 0.1},
    "MS MARCO": {"ymin": 0.0, "ymax": 0.4, "step": 0.1},
    "DEEP1B-10M": {"ymin": 0.4, "ymax": 1.05, "step": 0.2},
}

# Systems: colour + shape identify each one; IMPRESS is drawn on top.
SYSTEMS = {
    "IMPRESS": {"color": style.PIM, "marker": style.MARKER["IMPRESS"], "z": 6},
    "Compass": {"color": style.COMPASS, "marker": style.MARKER["Compass"], "z": 5},
    "HE-cluster": {"color": style.HE_CLUSTER, "marker": style.MARKER["HE-cluster"], "z": 5},
    "Plaintext": {"color": style.PLAINTEXT, "marker": style.MARKER["Plaintext"], "z": 4},
}

RESULTS = load_results(DATA_FILE)
DATASETS = list(RESULTS)

fig, axes = plt.subplots(1, 3, figsize=(style.DOUBLE, 2.2))

for ax, dataset in zip(axes, DATASETS):
    data = RESULTS[dataset]
    for tech, mrr in data["lines"].items():
        ref = style.REFERENCE[tech]
        ax.axhline(mrr, color=ref["color"], linestyle=ref["linestyle"],
                   linewidth=0.9, zorder=2)
    for tech, (lat, mrr) in data["scatter"].items():
        sty = SYSTEMS[tech]
        ax.plot(lat, mrr, linestyle="none", marker=sty["marker"], markersize=5,
                color=sty["color"], markeredgecolor=style.EDGE,
                markeredgewidth=0.5, zorder=sty["z"], clip_on=False)

    ax.set_xscale("log")
    ax.set_xlim(5e-4, 2e3)   # same latency range in every panel
    ax.xaxis.set_major_locator(LogLocator(base=10, numticks=12))
    ax.set_xlabel("Latency (s)")
    ax.set_title(dataset)
    yconf = Y_AXIS[dataset]
    ax.set_ylim(yconf["ymin"], yconf["ymax"])
    ax.yaxis.set_major_locator(MultipleLocator(yconf["step"]))

axes[0].set_ylabel("MRR@10")

handles = [Line2D([], [], linestyle="none", marker=v["marker"], markersize=5,
                  color=v["color"], markeredgecolor=style.EDGE, markeredgewidth=0.5,
                  label=k)
           for k, v in SYSTEMS.items()]
handles += [Line2D([], [], color=v["color"], linestyle=v["linestyle"], linewidth=0.9,
                   label=k) for k, v in style.REFERENCE.items()]
fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.88),
           ncol=len(handles), handlelength=2.0)

plt.tight_layout(rect=[0, 0, 1, 0.89])
fig.subplots_adjust(wspace=0.28)
style.save(fig, PLOTS, "mrr_vs_latency")
