#!/usr/bin/env python3
"""Table: one operating point per system and dataset (DEEP1B-10M, MS MARCO,
TripClick): Recall@10 (vs the exhaustive top-10), MRR@10 (vs qrels, text),
latency per query on Compass's fast and slow networks, data per query and
round trips, and persistent client and server state (as state_sizes.py: IMPRESS
server at 16 bits, 32-bit elements in parentheses).

  IMPRESS     the chosen index (fewest bins for 0.9 recall, p = 65537): quality
              from `run quality --label paper` on all queries, latency and
              bytes from its encrypted sweep run (local time + 1 round trip +
              bytes on the wire).
  Compass     at matched recall: the ef_search whose Recall@10 is closest to
              IMPRESS's on that dataset; latency including ORAM eviction.
  HE-cluster  `run baselines`, fitted to all clusters.
Writes summary_table.csv and summary_table.tex next to the figures.
"""
import csv

from common import (PLOTS, baseline_rows, impress_latency_ms, impress_run, latest_labelled,
                    quality_curves)
from state_sizes import fmt, he_cluster, impress as impress_state, size

DATASETS = [("deep1b-10M", "DEEP1B-10M"), ("ms_marco", "MS MARCO"), ("tripclick", "TripClick")]
PRIME = 65537
TARGET = 0.9


def chosen_bins():
    with open(latest_labelled("quality", "paper") / "indexes.csv", newline="") as f:
        return {r["dataset"]: int(r["chunks"]) for r in csv.DictReader(f)
                if int(r["prime"]) == PRIME and r["chunks_fixed"] == "False"}


def state_cols(client, server, server32=None):
    return {"client_bytes": client, "server_bytes": server, "server_32bit_bytes": server32}


def compass_row(base, ds, net, recall=TARGET):
    """Compass at matched recall: the ef_search whose Recall@10 is closest to
    `recall` (IMPRESS's at its operating point; 0.9 by default)."""
    rows = [r for r in base if r["system"] == "compass" and r["dataset"] == ds
            and r["network"] == net]
    return min(rows, key=lambda r: abs(float(r["recall_exact"]) - recall)) if rows else None


def main():
    curves, _ = quality_curves()
    base = baseline_rows()
    bins = chosen_bins()
    out = []
    for ds, name in DATASETS:
        run = impress_run(ds, PRIME, bins[ds])
        rec, mrr = curves[(ds, f"p={PRIME}")][bins[ds]]
        out.append({"dataset": name, "system": f"IMPRESS ($B$ = {bins[ds]})",
                    "recall": rec, "mrr": None if ds.startswith("deep1b") else mrr,
                    "fast_ms": impress_latency_ms(run, "fast"),
                    "slow_ms": impress_latency_ms(run, "slow"),
                    "mb": (float(run["upload_bytes_avg"]) + float(run["download_bytes_avg"])) / 1e6,
                    "rounds": 1, **state_cols(*impress_state(ds)[:3])})
        fast, slow = compass_row(base, ds, "fast", rec), compass_row(base, ds, "slow", rec)
        if fast and slow:
            ef = fast.get("ef_search") or "preset"
            out.append({"dataset": name, "system": f"Compass (ef = {ef})",
                        "recall": float(fast["recall_exact"]),
                        "mrr": float(fast["mrr_at10"]) if fast["mrr_at10"] else None,
                        "fast_ms": float(fast["full_latency_ms"]),
                        "slow_ms": float(slow["full_latency_ms"]),
                        "mb": float(fast["bytes"]) / 1e6, "rounds": float(fast["rounds"]),
                        **state_cols(size(f"datasets/{ds}/compass/snap/client"),
                                     size(f"datasets/{ds}/compass/snap/server"))})
        he = {r["network"]: r for r in base if r["system"] == "he-cluster" and r["dataset"] == ds}
        if "fast" in he and "slow" in he:
            r = he["fast"]
            out.append({"dataset": name, "system": "HE-cluster",
                        "recall": float(r["recall_exact"]),
                        "mrr": float(r["mrr_at10"]) if r["mrr_at10"] else None,
                        "fast_ms": float(r["latency_ms"]), "slow_ms": float(he["slow"]["latency_ms"]),
                        "mb": float(r["bytes"]) / 1e6, "rounds": float(r["rounds"]),
                        **state_cols(*(he_cluster(ds) or (None, None)))})
    with open(PLOTS / "summary_table.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)

    def lat(ms):
        if ms >= 60e3:
            return f"{ms / 60e3:.0f} min"
        return f"{ms / 1e3:.2f} s" if ms >= 1e3 else f"{ms:.0f} ms"

    lines = [r"\begin{tabular}{ll cc rr rr rr}", r"\toprule",
             r" & & & & \multicolumn{2}{c}{Latency} & Data & & \multicolumn{2}{c}{State} \\",
             r"\cmidrule(lr){5-6}\cmidrule(lr){9-10}",
             r"Dataset & System & R@10 & MRR@10 & Fast & Slow & (MB) & Rounds & Client & Server \\",
             r"\midrule"]
    last = None
    for r in out:
        if last and r["dataset"] != last:
            lines.append(r"\midrule")
        cells = [r["dataset"] if r["dataset"] != last else "", r["system"].replace("IMPRESS", r"\sys{}"),
                 f"{r['recall']:.3f}", f"{r['mrr']:.3f}" if r["mrr"] is not None else "--",
                 lat(r["fast_ms"]), lat(r["slow_ms"]),
                 f"{r['mb']:.1f}" if r["mb"] < 100 else f"{r['mb']:,.0f}",
                 f"{r['rounds']:.0f}", fmt(r["client_bytes"]),
                 fmt(r["server_bytes"]) + (f" ({fmt(r['server_32bit_bytes'])})"
                                           if r["server_32bit_bytes"] else "")]
        lines.append(" & ".join(cells) + r" \\")
        last = r["dataset"]
    lines += [r"\bottomrule", r"\end{tabular}"]
    (PLOTS / "summary_table.tex").write_text("\n".join(lines) + "\n")
    for r in out:
        print(f"{r['dataset']:11s} {r['system']:22s} R@10 {r['recall']:.3f}  "
              f"MRR {r['mrr'] if r['mrr'] is None else round(r['mrr'], 3)}  "
              f"fast {lat(r['fast_ms']):>8s}  slow {lat(r['slow_ms']):>8s}  "
              f"{r['mb']:9.1f} MB  {r['rounds']:.0f} rounds  client {fmt(r['client_bytes'])}  "
              f"server {fmt(r['server_bytes'])}")
    print("Saved:", PLOTS / "summary_table.csv", PLOTS / "summary_table.tex")


if __name__ == "__main__":
    main()
