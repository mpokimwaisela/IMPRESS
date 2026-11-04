#!/usr/bin/env python3
"""Figure: EMVP Answer time on the CPU for 1-32 OpenMP threads, against PIM
with all DPUs, one panel per database size.

Reads `impress.py run cpu-threads` (cpu_t<N>.json, pim.json) from
benchmarks/results/cpu-threads/latest unless --run names another folder.
PIM time is the full Answer (query transfer, kernel, result transfer).
"""
import argparse
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, NullLocator

import style
from common import latest

TIME_TO_MS = {"ns": 1e-6, "us": 1e-3, "ms": 1.0, "s": 1e3}
PIM_KERNELS = [  # (benchmark family, label, colour, line style)
    ("BM_PimAnswerDbPreset", style.LABEL["PIM_FERMAT"], style.PIM, "-"),
    ("BM_PimAnswerDbPresetRns", style.LABEL["PIM_RNS"], style.PIM_RNS, (0, (4, 1.5))),
]


def means(path):
    """{(family, db_gib): (mean_ms, row)} from a Google Benchmark JSON."""
    out = {}
    for row in json.loads(Path(path).read_text())["benchmarks"]:
        if row.get("error_occurred"):
            continue
        if row.get("run_type") == "aggregate" and row.get("aggregate_name") != "mean":
            continue
        family = row["run_name"].split("/")[0]
        db = round(row["db_gib"])
        out[(family, db)] = (row["real_time"] * TIME_TO_MS[row["time_unit"]], row)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=latest("cpu-threads"))
    args = parser.parse_args()
    run = args.run.resolve()
    # Logical CPUs of the machine that ran it; 2-way SMT -> half are cores.
    logical = json.loads((run / "manifest.json").read_text())["host"]["cpus"]
    physical_cores = logical // 2

    cpu = {}  # db -> {threads: ms}
    for f in run.glob("cpu_t*.json"):
        threads = int(f.stem.split("_t")[1])
        for (_, db), (ms, _) in means(f).items():
            cpu.setdefault(db, {})[threads] = ms
    pim = means(run / "pim.json")
    dbs = sorted(cpu)
    if not dbs:
        raise SystemExit(f"No CPU results in {run}")

    style.apply()
    fig, axes = plt.subplots(1, len(dbs), figsize=(style.DOUBLE, 2.2), sharey=True,
                             squeeze=False)
    axes = axes[0]
    threads_all = sorted({t for d in cpu.values() for t in d})
    for i, (ax, db) in enumerate(zip(axes, dbs)):
        threads = sorted(cpu[db])
        times = [cpu[db][t] for t in threads]
        ax.plot(threads, times, **style.line_kwargs(style.CPU, style.MARKER["CPU"]),
                zorder=4)
        for family, _, color, ls in PIM_KERNELS:
            if (family, db) in pim:
                ax.axhline(pim[(family, db)][0], color=color, linestyle=ls,
                           linewidth=style.LINE_WIDTH, zorder=3)
        # How the best CPU point compares with PIM_FERMAT.
        fermat = pim.get((PIM_KERNELS[0][0], db))
        if fermat:
            best_t = min(threads, key=lambda t: cpu[db][t])
            ratio = cpu[db][best_t] / fermat[0]
            ax.text(0.97, 0.95,
                    rf"PIM$_\mathrm{{FERMAT}}$ {ratio:.2f}× faster" "\n"
                    f"than best CPU ({best_t} threads)",
                    transform=ax.transAxes, ha="right", va="top", fontsize=6.5)
        ax.set_xscale("log", base=2)
        ax.xaxis.set_major_locator(FixedLocator(threads_all))
        ax.xaxis.set_minor_locator(NullLocator())
        # Thread counts beyond the physical cores run on hyperthreads.
        ax.set_xticklabels([f"{t}\n(SMT)" if t > physical_cores else str(t)
                            for t in threads_all])
        ax.set_xlim(threads_all[0] / 1.3, threads_all[-1] * 1.3)
        ax.set_yscale("log")
        ax.set_xlabel("CPU threads")
        ax.set_title(f"({chr(97 + i)}) {db} GiB database")
    axes[0].set_ylabel("EMVP Answer time (ms)")

    n_dpus = next((int(row["nr_dpus"]) for _, row in pim.values() if "nr_dpus" in row), None)
    dpu_note = f" ({n_dpus} DPUs)" if n_dpus else ""
    handles = [Line2D([], [], label="CPU", **style.line_kwargs(style.CPU, style.MARKER["CPU"]))]
    handles += [Line2D([], [], color=c, linestyle=ls, linewidth=style.LINE_WIDTH,
                       label=label + dpu_note)
                for family, label, c, ls in PIM_KERNELS
                if any(f == family for f, _ in pim)]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.88),
               ncol=len(handles), handlelength=2.0)
    plt.tight_layout(rect=[0, 0, 1, 0.89])
    fig.subplots_adjust(wspace=0.08)
    style.save(fig, "cpu_threads_vs_pim")


if __name__ == "__main__":
    main()
