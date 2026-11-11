#!/usr/bin/env python3
"""Figure: end-to-end speedup of PIM over CPU (a) and where the time goes (b)
on DEEP1B, for two configurations at 0.9 recall, each with its own IVF index:
PIM_Fermat at p = 65537 and PIM_Limb at p = 7340033 (Limb fits up to 50M).

Per query (client.csv + server.csv of `impress.py run search --index ivf
--backend both`, runs labelled e2e-p<prime>*; later runs override earlier):
  query prep  client query building and encryption (query_prep_avg_ms)
  network     local transfer cost (send + recv - server Answer, i.e. encoding
              and copies) + modelled network time on Compass's fast (default)
              or slow network: 1 round trip x RTT + bytes x 8 / rate
  EMVP        server Answer (avg_answer_ms), in the backend's kernel style
  decrypt     client decode (decode_avg_ms)
  rank        client top-k (ranking_avg_ms)
One compact column: (a) speedup = CPU total / PIM total at the same prime,
both configurations, aligned above (b); (b) 100%-stacked shares at p = 65537 (CPU, PIM per size;
decrypt and rank merged) with the total latency above each bar. Writes end_to_end.{pdf,png}
(--network slow: end_to_end_slow_network.{pdf,png}).
"""
import argparse
import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

import style
from common import LATENCY_QUERIES, NETWORKS, ROOT, network_ms, run_queries

SEARCH = ROOT / "benchmarks" / "results" / "search"
CONFIGS = [  # (prime, PIM kernel binary, style key)
    (65537, "dpu_gemv_fermat16", "fermat"),
    (7340033, "dpu_gemv_p24", "limb"),
]
# The CPU EMVP bar takes the hatch of its prime's PIM kernel (Limb: "////"),
# so hatched = p = 7340033 on both platforms.
CPU_HATCH = {65537: None, 7340033: style.KERNEL["limb"][2]}
STAGES = [  # (key, label, face, hatch); EMVP takes the backend's style
    ("prep", "Query prep.", style.STAGE["encrypt"], None),
    ("network", "Network", style.STAGE["communication"], "...."),
    ("emvp", "EMVP", None, None),
    ("decrypt", "Decrypt", style.STAGE["decrypt"], None),
    ("rank", "Rank", style.STAGE["rank"], None),
]


def load(prime, kernel, network):
    """{dataset: {"cpu"|"pim": {stage: ms}}} from runs labelled e2e-p<prime>*."""
    out = {}
    for run in sorted(SEARCH.glob(f"*-e2e-p{prime}*")):
        if not (run / "client.csv").is_file() or not (run / "server.csv").is_file():
            continue
        if run_queries(run) != LATENCY_QUERIES:      # one query count in every figure
            continue
        server = {}
        with open(run / "server.csv", newline="") as f:
            for r in csv.DictReader(f):
                server[(r["backend"], r.get("kernel", ""), r["dataset"])] = float(r["avg_answer_ms"])
        with open(run / "client.csv", newline="") as f:
            for r in csv.DictReader(f):
                backend, k = r["backend"], r.get("kernel", "")
                if backend == "pim" and k != kernel:
                    continue
                answer = server.get((backend, k, r["dataset"]))
                if answer is None or not r.get("download_bytes_avg"):
                    continue
                wire_bytes = float(r["upload_bytes_avg"]) + float(r["download_bytes_avg"])
                local = float(r["send_avg_ms"]) + float(r["recv_avg_ms"]) - answer
                out.setdefault(r["dataset"], {})[backend] = {
                    "prep": float(r["query_prep_avg_ms"]),
                    "network": max(local, 0.0) + network_ms(wire_bytes, 1, network),
                    "emvp": answer,
                    "decrypt": float(r["decode_avg_ms"]),
                    "rank": float(r["ranking_avg_ms"]),
                }
    return out


def docs(name):
    return float(name.split("-")[-1].rstrip("M"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--network", choices=sorted(NETWORKS), default="fast",
                        help="modelled client-server network (Compass's settings)")
    args = parser.parse_args()
    style.apply()
    data = {prime: load(prime, kernel, args.network) for prime, kernel, _ in CONFIGS}
    datasets = sorted({d for v in data.values() for d, b in v.items()
                       if "cpu" in b and "pim" in b}, key=docs)
    labels = [d.split("-")[-1] for d in datasets]

    # One column, compact: (a) speedup of both configurations on top, each pair
    # of bars right above its size's [CPU, PIM] bars in (b), the latency
    # breakdown of the default configuration (p = 65537); one legend on top.
    fig, (ax_a, ax_b) = plt.subplots(2, 1, figsize=(style.COLUMN, 2.152), sharex=True,
                                     gridspec_kw={"height_ratios": [1, 1]})
    width, gap = 0.34, 0.04
    xs = [(j - 0.5) * (width + gap) for j in range(2)]          # pair offsets
    # (a) end-to-end speedup per configuration
    top = 0.0
    for (prime, _, key), off in zip(CONFIGS, xs):
        for i, ds in enumerate(datasets):
            b = data[prime].get(ds, {})
            if "cpu" in b and "pim" in b:
                h = sum(b["cpu"].values()) / sum(b["pim"].values())
                top = max(top, h)
                ax_a.bar(i + off, h, width, **style.kernel_bar(key))
                # white box: labels near 1x stay readable over the reference line
                ax_a.annotate(f"{h:.2f}" + r"$\times$", (i + off, h), xytext=(0, 1),
                              textcoords="offset points", ha="center", va="bottom",
                              fontsize=5, zorder=5,
                              bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.2})
    style.reference_line(ax_a)
    style.y_grid(ax_a)
    ax_a.set_ylim(0, max(top, 1.0) * 1.22)
    ax_a.set_yticks([0, 1, 2])
    ax_a.set_ylabel("Speedup")
    ax_a.set_xlabel("(a) End-to-end speedup of PIM over CPU", labelpad=1.5)
    style.categorical_x(ax_a)
    ax_a.tick_params(axis="x", labelbottom=False)

    # (b) 100%-stacked stage shares at p = 65537: [CPU, PIM] per size
    prime_b = CONFIGS[0][0]
    stages_b = [("prep", style.STAGE["encrypt"], None),
                ("network", style.STAGE["communication"], "...."),
                ("emvp", None, None),
                ("tail", style.STAGE["decrypt"], None)]          # decrypt + rank
    for i, ds in enumerate(datasets):
        for j, backend in enumerate(("cpu", "pim")):
            stages = dict(data[prime_b].get(ds, {}).get(backend) or {})
            if not stages:
                continue
            stages["tail"] = stages.pop("decrypt") + stages.pop("rank")
            total = sum(stages.values())
            bottom = 0.0
            for skey, face, hatch in stages_b:
                share = 100.0 * stages[skey] / total
                if skey != "emvp":
                    kw = {**style.bar_kwargs(face), "hatch": hatch}
                else:
                    kw = style.kernel_bar("avx2" if backend == "cpu" else CONFIGS[0][2])
                ax_b.bar(i + xs[j], share, width, bottom=bottom, **kw)
                bottom += share
            text = f"{total / 1e3:.2f}s" if total >= 1e3 else f"{total:.0f}"
            ax_b.text(i + xs[j], 101.5, text, ha="center", va="bottom", fontsize=5)
    ax_b.set_xticks(range(len(datasets)))
    ax_b.set_xticklabels(labels)
    style.categorical_x(ax_b)
    ax_b.set_ylim(0, 113)
    ax_b.set_yticks(range(0, 101, 50))
    ax_b.set_ylabel("Share (%)")
    ax_b.set_xlabel("DEEP1B size (vectors)\n(b) Latency breakdown", linespacing=1.35)
    for ax in (ax_a, ax_b):          # labels close to the axes
        ax.tick_params(axis="both", which="both", pad=1.5)
        ax.xaxis.labelpad = 1.5
        ax.yaxis.labelpad = 2
    fig.align_ylabels([ax_a, ax_b])

    handles = style.kernel_patches(["fermat", "limb", "avx2"])
    handles[0].set_label(r"PIM$_\mathrm{Fermat}$ (p = 65537)")
    handles[1].set_label(r"PIM$_\mathrm{Limb}$ (p = 7340033)")
    handles[2].set_label(r"CPU$_\mathrm{AVX2}$")
    handles += [Patch(facecolor=face, hatch=hatch, edgecolor=style.EDGE,
                      linewidth=style.EDGE_WIDTH, label=label)
                for label, (face, hatch) in (
                    ("Query prep.", (style.STAGE["encrypt"], None)),
                    (f"Network ({args.network})", (style.STAGE["communication"], "....")),
                    ("Decrypt + rank", (style.STAGE["decrypt"], None)))]
    fig.tight_layout(h_pad=0.3)
    top = max(ax.get_position().y1 for ax in fig.axes)   # legend just above the plots
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, top + 0.005), ncol=3,
               frameon=False, fontsize=6.5, handlelength=1.4, columnspacing=1.0,
               borderaxespad=0.1)
    style.save(fig, "end_to_end" if args.network == "fast" else "end_to_end_slow_network")


if __name__ == "__main__":
    main()
