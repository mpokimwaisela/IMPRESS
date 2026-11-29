#!/usr/bin/env python3
import argparse
import csv
from pathlib import Path

from common import PLOTS, DATA, ROOT

NAMES = [("deep1b-10M", "DEEP1B-10M"), ("ms_marco", "MS MARCO"), ("tripclick", "TripClick"),
         ("deep1b-100M", "DEEP1B-100M")]
STAGES = ["clustering", "router", "placement", "encryption", "load_pim"]


def duration(s):
    if s >= 3600:
        return f"{s / 3600:.1f} h"
    if s >= 60:
        return f"{s / 60:.1f} min"
    return f"{s:.0f} s" if s >= 10 else f"{s:.1f} s"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, help="setup run folder")
    args = parser.parse_args()
    runs = [args.run] if args.run else sorted((DATA / "setup").glob("*Z-*"))
    data = {}
    for run in runs:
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
    for r in out:
        print(f"{r['dataset']:11s} " + "  ".join(f"{s} {cell(r[s]):>8s}" for s in STAGES)
              + f"  total (PIM) {cell(r['total_pim'])}")
    print("Saved:", PLOTS / "setup_table.csv")


if __name__ == "__main__":
    main()
