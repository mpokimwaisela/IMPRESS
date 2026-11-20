#!/usr/bin/env python3
"""Table: one-time setup cost of IMPRESS per dataset (DEEP1B-10M, MS MARCO,
TripClick), stage by stage, from setup.csv of the `impress.py run setup` runs
(each stage from the newest run that measured it; or --run <folder>):

  Index        clustering (balanced k-means), router (sub-centroids) and
               placement into the chosen chunks: data owner, plaintext
  Encryption   EMVP encoding of the database: data owner
  DPU load     PIM server, once per database: pack the encrypted database and
               transfer it into DPU memory (reading its file is not included)

Writes setup_table.csv and setup_table.tex next to the figures.
"""
import argparse
import csv
from pathlib import Path

from common import PLOTS, ROOT

NAMES = [("deep1b-10M", "DEEP1B-10M"), ("ms_marco", "MS MARCO"), ("tripclick", "TripClick"),
         ("deep1b-100M", "DEEP1B-100M")]   # the last row shows scale
STAGES = ["clustering", "router", "placement", "encryption", "load_pim"]


def duration(s):
    """Seconds as a table cell: '42 s', '9.9 min', '1.2 h'."""
    if s >= 3600:
        return f"{s / 3600:.1f} h"
    if s >= 60:
        return f"{s / 60:.1f} min"
    return f"{s:.0f} s" if s >= 10 else f"{s:.1f} s"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, help="setup run folder")
    args = parser.parse_args()
    runs = [args.run] if args.run else sorted((ROOT / "benchmarks" / "results" / "setup").glob("*Z-*"))
    data = {}
    for run in runs:   # later runs override earlier ones per (dataset, stage)
        if not (run / "setup.csv").is_file():
            continue
        with open(run / "setup.csv", newline="") as f:
            for r in csv.DictReader(f):
                data.setdefault(r["dataset"], {})[r["stage"]] = float(r["seconds"])

    out = []
    for key, name in NAMES:
        if key not in data:
            continue
        d = data[key]
        row = {"dataset": name, **{s: d.get(s) for s in STAGES}}
        index = sum(d.get(s, 0.0) for s in ("clustering", "router", "placement"))
        row["index_total"] = index
        row["total_pim"] = index + d.get("encryption", 0.0) + d.get("load_pim", 0.0)
        out.append(row)

    with open(PLOTS / "setup_table.csv", "w", newline="") as f:
        w = csv.DictWriter(f, ["dataset", *STAGES, "index_total", "total_pim"])
        w.writeheader()
        w.writerows(out)

    cell = lambda v: duration(v) if v is not None else "--"
    lines = [r"\begin{tabular}{l rrr rr r}", r"\toprule",
             r" & \multicolumn{3}{c}{Index (plaintext)} & & & \\",
             r"\cmidrule(lr){2-4}",
             r"Dataset & Clustering & Router & Placement & Encryption & DPU load & Total \\",
             r"\midrule"]
    for r in out:
        lines.append(" & ".join([r["dataset"], *(cell(r[s]) for s in STAGES),
                                 cell(r["total_pim"])]) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (PLOTS / "setup_table.tex").write_text("\n".join(lines) + "\n")
    for r in out:
        print(f"{r['dataset']:11s} " + "  ".join(f"{s} {cell(r[s]):>8s}" for s in STAGES)
              + f"  total (PIM) {cell(r['total_pim'])}")
    print("Saved:", PLOTS / "setup_table.csv", PLOTS / "setup_table.tex")


if __name__ == "__main__":
    main()
