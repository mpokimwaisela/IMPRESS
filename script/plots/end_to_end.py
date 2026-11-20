#!/usr/bin/env python3
"""Figure: end-to-end speedup of PIM over CPU (a) and where the time goes (b)
on DEEP1B at 0.9 recall, p = 65537 (PIM_Fermat against CPU_FFLAS; CPU rows only
from the fflas build, as `run search` uses by default).

Per query (client.csv + server.csv of `impress.py run search --backend both`,
runs labelled e2e-p<prime>*; later runs override earlier):
  query prep  client query building and encryption (query_prep_avg_ms)
  network     send + recv - server Answer, measured under netem on Compass's
              fast network (`run search --network`)
  EMVP        server Answer (avg_answer_ms), in the backend's kernel style
  decrypt     client decode (decode_avg_ms)
  rank        client top-k (ranking_avg_ms)
One compact column: (a) per size a CPU bar at 1x and a PIM bar at
CPU total / PIM total, aligned above (b); (b) 100%-stacked shares (CPU, PIM per
size; decrypt and rank merged) with the total latency above each bar. Writes end_to_end.{pdf,png}.
"""
import argparse
import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

import style
from common import CPU_QUERIES, LATENCY_QUERIES, ROOT, row_network, run_queries, timed_row

SEARCH = ROOT / "benchmarks" / "results" / "search"
PRIME, KERNEL, PIM_STYLE = 65537, "dpu_gemv_fermat16", "fermat"
NETWORK = "fast"   # Compass's fast network, measured under netem
CPU_BUILD, CPU_STYLE = "fflas", "fflas"
STAGES = [  # (key, label, face, hatch); EMVP takes the backend's style
    ("prep", "Query prep.", style.STAGE["encrypt"], None),
    ("network", "Network", style.STAGE["communication"], "...."),
    ("emvp", "EMVP", None, None),
    ("decrypt", "Decrypt", style.STAGE["decrypt"], None),
    ("rank", "Rank", style.STAGE["rank"], None),
]


def load(prime, kernel, network):
    """{dataset: {"cpu"|"pim": {stage: ms}}} from the rows measured on
    `network` of runs labelled e2e-p<prime>*; later runs override earlier.
    CPU rows come from CPU_QUERIES-query runs, PIM rows from LATENCY_QUERIES."""
    out = {}
    for run in sorted(SEARCH.glob(f"*-e2e-p{prime}*")):
        if not (run / "client.csv").is_file() or not (run / "server.csv").is_file():
            continue
        if run_queries(run) not in (LATENCY_QUERIES, CPU_QUERIES):
            continue
        server = {}
        with open(run / "server.csv", newline="") as f:
            for r in csv.DictReader(f):
                server[(r["backend"], r.get("kernel", ""), r["dataset"], row_network(r))] = \
                    float(r["avg_answer_ms"])
        with open(run / "client.csv", newline="") as f:
            for r in csv.DictReader(f):
                backend, k, net = r["backend"], r.get("kernel", ""), row_network(r)
                if (backend == "pim" and k != kernel) or net != network:
                    continue
                if backend == "cpu" and (r.get("build") or "default") != CPU_BUILD:
                    continue
                if not timed_row(run, backend):
                    continue
                answer = server.get((backend, k, r["dataset"], net))
                if answer is None or not r.get("download_bytes_avg"):
                    continue
                local = max(float(r["send_avg_ms"]) + float(r["recv_avg_ms"]) - answer, 0.0)
                out.setdefault(r["dataset"], {})[backend] = {
                    "prep": float(r["query_prep_avg_ms"]),
                    "network": local,
                    "emvp": answer,
                    "decrypt": float(r["decode_avg_ms"]),
                    "rank": float(r["ranking_avg_ms"]),
                }
    return out


def docs(name):
    return float(name.split("-")[-1].rstrip("M"))


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    style.apply()
    data = load(PRIME, KERNEL, NETWORK)
    datasets = sorted((d for d, b in data.items() if "cpu" in b and "pim" in b), key=docs)
    labels = [d.split("-")[-1] for d in datasets]

    # One column, compact: (a) speedup on top, its [CPU = 1x, PIM] bars right
    # above the same size's [CPU, PIM] bars in (b); one legend on top.
    fig, (ax_a, ax_b) = plt.subplots(2, 1, figsize=(style.COLUMN, 2.152), sharex=True,
                                     gridspec_kw={"height_ratios": [1, 1]})
    width, gap = 0.26, 0.04
    xs = [(j - 0.5) * (width + gap) for j in range(2)]          # pair offsets
    # (a) end-to-end speedup: CPU = 1x, PIM = CPU total / PIM total
    top = 0.0
    for i, ds in enumerate(datasets):
        b = data[ds]
        h = sum(b["cpu"].values()) / sum(b["pim"].values())
        top = max(top, h)
        ax_a.bar(i + xs[0], 1.0, width, **style.kernel_bar(CPU_STYLE))
        ax_a.bar(i + xs[1], h, width, **style.kernel_bar(PIM_STYLE))
        ax_a.annotate(f"{h:.2f}" + r"$\times$", (i + xs[1], h), xytext=(0, 1),
                      textcoords="offset points", ha="center", va="bottom", fontsize=5)
    style.reference_line(ax_a)
    style.y_grid(ax_a)
    ax_a.set_ylim(0, max(top, 1.0) * 1.22)
    ax_a.set_yticks(range(0, int(max(top, 1.0) * 1.22) + 1))
    ax_a.set_ylabel("Speedup")
    ax_a.set_xlabel("(a) End-to-end speedup of PIM over CPU", labelpad=1.5)
    style.categorical_x(ax_a)
    ax_a.tick_params(axis="x", labelbottom=False)

    # (b) 100%-stacked stage shares: [CPU, PIM] per size
    stages_b = [("prep", style.STAGE["encrypt"], None),
                ("network", style.STAGE["communication"], "...."),
                ("emvp", None, None),
                ("tail", style.STAGE["decrypt"], None)]          # decrypt + rank
    for i, ds in enumerate(datasets):
        for j, backend in enumerate(("cpu", "pim")):
            stages = dict(data.get(ds, {}).get(backend) or {})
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
                    kw = style.kernel_bar(CPU_STYLE if backend == "cpu" else PIM_STYLE)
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

    handles = style.kernel_patches([CPU_STYLE, PIM_STYLE])
    handles[0].set_label(style.LABEL["CPU_FFLAS"])
    handles[1].set_label(r"PIM$_\mathrm{Fermat}$")
    handles += [Patch(facecolor=face, hatch=hatch, edgecolor=style.EDGE,
                      linewidth=style.EDGE_WIDTH, label=label)
                for label, (face, hatch) in (
                    ("Query prep.", (style.STAGE["encrypt"], None)),
                    (f"Network ({NETWORK})", (style.STAGE["communication"], "....")),
                    ("Decrypt + rank", (style.STAGE["decrypt"], None)))]
    fig.tight_layout(h_pad=0.3)
    top = max(ax.get_position().y1 for ax in fig.axes)   # legend just above the plots
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, top + 0.005), ncol=3,
               frameon=False, fontsize=6.5, handlelength=1.4, columnspacing=1.0,
               borderaxespad=0.1)
    style.save(fig, "end_to_end")


if __name__ == "__main__":
    main()
