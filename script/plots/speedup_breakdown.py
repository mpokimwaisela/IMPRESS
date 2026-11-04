"""Figure: end-to-end speedup of PIM over CPU (a) and the per-stage latency
breakdown (b) on DEEP1B, for 1M-50M documents.

Reads the paper data in benchmarks/results/old_data/ by default (measured
with the client on a different CPU than the server; see the README there),
or an `impress.py run search` folder with --run (client.csv and server.csv),
written as deep1b_speedup_breakdown_<run>.{pdf,png}.
"""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch

import style
from common import OLD_DATA

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--run", type=Path,
                    help="search run folder with client.csv and server.csv")
args = parser.parse_args()
if args.run:
    CLIENT_DATA_FILE = args.run / "client.csv"
    SERVER_DATA_FILE = args.run / "server.csv"
else:
    CLIENT_DATA_FILE = OLD_DATA / "latency_vs_docs_client.csv"
    SERVER_DATA_FILE = OLD_DATA / "latency_vs_docs_server.csv"

style.apply()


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
size_labels = [f"{int(s / 1e6)}M" for s in sizes_sorted]
bar_width = 0.34
backend_color = {"cpu": style.CPU, "pim": style.PIM}

# Stages bottom-up; the EMVP stage takes the backend colour, the rest are gray.
stages = [
    ("query_prep_avg_ms", "Encrypt", style.STAGE["encrypt"]),
    ("communication_ms", "Communication", style.STAGE["communication"]),
    ("computation_ms", "EMVP", None),
    ("decode_avg_ms", "Decrypt", style.STAGE["decrypt"]),
    ("ranking_avg_ms", "Rank", style.STAGE["rank"]),
]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(style.DOUBLE, 2.3))

# ---- (a) speedup: CPU is the 1.0 baseline ----
cpu_tot = df[df["backend"] == "cpu"].set_index("n_docs")["total_avg_ms"]
pim_tot = df[df["backend"] == "pim"].set_index("n_docs")["total_avg_ms"]
pim_speedup = np.array([cpu_tot[n] / pim_tot[n] for n in sizes_sorted])

ax1.bar(x_base - bar_width / 2, np.ones(n_groups), bar_width, **style.bar_kwargs(style.CPU))
ax1.bar(x_base + bar_width / 2, pim_speedup, bar_width, **style.bar_kwargs(style.PIM))
ax1.axhline(1.0, color=style.INK, linewidth=0.6, linestyle=(0, (3, 2)), zorder=3)
for xi, v in zip(x_base, pim_speedup):
    # Keep labels clear of the 1.0 baseline when PIM is slower than CPU.
    ax1.annotate(f"{v:.2f}\u00d7", (xi + bar_width / 2, max(v, 1.0)), xytext=(0, 3),
                 textcoords="offset points", ha="center", va="bottom",
                 fontsize=7, color=style.INK_2)

ax1.set_xticks(x_base)
ax1.set_xticklabels(size_labels)
style.categorical_x(ax1)
ax1.set_xlabel("Documents")
ax1.set_ylabel("Speedup over CPU")
ax1.set_title("(a) End-to-end speedup")
ax1.set_ylim(0, max(pim_speedup.max() * 1.18, 1.2))

# ---- (b) per-stage latency, CPU and PIM side by side ----
for i, backend in enumerate(["cpu", "pim"]):
    sub = df[df["backend"] == backend].set_index("n_docs").loc[sizes_sorted]
    bottoms = np.zeros(n_groups)
    offset = (i - 0.5) * bar_width
    for column, _, color in stages:
        vals = sub[column].values
        ax2.bar(x_base + offset, vals, bar_width, bottom=bottoms,
                **style.bar_kwargs(color or backend_color[backend]))
        bottoms += vals

ymax = df.groupby(["backend", "n_docs"])[[c for c, _, _ in stages]].sum().sum(axis=1).max()
ax2.set_xticks(x_base)
ax2.set_xticklabels(size_labels)
style.categorical_x(ax2)
ax2.set_xlabel("Documents")
ax2.set_ylabel("Latency (s)")
ax2.set_title("(b) Latency breakdown")
ax2.set_ylim(0, ymax * 1.08)

# One legend for both panels: backends (bars in a, EMVP stage in b), then stages.
handles = [Patch(facecolor=style.CPU, edgecolor="black", linewidth=0.5, label="CPU"),
           Patch(facecolor=style.PIM, edgecolor="black", linewidth=0.5, label="PIM")]
handles += [Patch(facecolor=c, edgecolor="black", linewidth=0.5, label=l) for _, l, c in stages if c is not None]
fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.88),
           ncol=len(handles), frameon=False)

plt.tight_layout(rect=[0, 0, 1, 0.89])
fig.subplots_adjust(wspace=0.3)
# A run other than the paper data gets its run name in the file name, so it
# sits next to the paper figure in benchmarks/plots/ without replacing it.
stem = "deep1b_speedup_breakdown"
style.save(fig, f"{stem}_{args.run.name}" if args.run else stem)
