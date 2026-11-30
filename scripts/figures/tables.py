#!/usr/bin/env python3
"""Summary table (one operating point per system) and setup-cost table, as CSV."""

import csv

from common import (
    DATA,
    PLOTS,
    baseline_rows,
    compass_config,
    dataset_facts,
    impress_latency_ms,
    impress_run,
    latest_labelled,
    quality_curves,
    read_csv,
)

DATASETS = [("deep1b-10M", "DEEP1B-10M"), ("ms_marco", "MS MARCO"), ("tripclick", "TripClick")]
PRIME = 65537
TARGET = 0.9
BFV_CT = 2 * 8192 * 4 * 8


def impress_state(ds):
    f = dataset_facts().get(ds, {}).get("impress")
    if not f:
        return None
    payload = f["payload_bytes"]
    return f["state_bytes"], payload // 4 * 2, payload, f["points"], f["dim"]


def he_cluster(ds):
    f = dataset_facts().get(ds, {}).get("he_cluster")
    if not f:
        return None
    cfg = f["config"]
    per_ct = 8192 // cfg["dim"]
    cts = cfg["nc"] * (cfg["node_per_cluster"] // per_ct + 1)
    return f["client_bytes"], cts * BFV_CT


def fmt(b):
    if b is None:
        return "--"
    for unit, scale in (("GB", 1e9), ("MB", 1e6), ("KB", 1e3)):
        if b >= scale:
            return f"{b / scale:.1f} {unit}" if b < 100 * scale else f"{b / scale:.0f} {unit}"
    return f"{b} B"


def chosen_bins():
    return {
        r["dataset"]: int(r["chunks"])
        for r in read_csv(latest_labelled("quality", "paper") / "indexes.csv")
        if int(r["prime"]) == PRIME and r["chunks_fixed"] == "False"
    }


def state_cols(client, server, server32=None):
    return {"client_bytes": client, "server_bytes": server, "server_32bit_bytes": server32}


def compass_row(base, ds, net, recall=TARGET):
    rows = [r for r in base if r["system"] == "compass" and r["dataset"] == ds and r["network"] == net]
    ef = str(compass_config(ds).get("ef_search", ""))
    at = [r for r in rows if r.get("ef_search") == ef]
    if at:
        return at[-1]
    return min(rows, key=lambda r: abs(float(r["recall_exact"]) - recall)) if rows else None


def summary_table():
    curves, _ = quality_curves()
    base = baseline_rows()
    bins = chosen_bins()
    out = []
    for ds, name in DATASETS:
        run_fast, run_slow = (impress_run(ds, PRIME, bins[ds], n) for n in ("fast", "slow"))
        rec, mrr = curves[(ds, f"p={PRIME}")][bins[ds]]
        out.append(
            {
                "dataset": name,
                "system": f"IMPRESS ($B$ = {bins[ds]})",
                "recall": rec,
                "mrr": None if ds.startswith("deep1b") else mrr,
                "fast_ms": impress_latency_ms(run_fast, "fast"),
                "slow_ms": impress_latency_ms(run_slow, "slow"),
                "mb": (float(run_fast["upload_bytes_avg"]) + float(run_fast["download_bytes_avg"])) / 1e6,
                "rounds": 1,
                **state_cols(impress_state(ds)[0], impress_state(ds)[2]),
            }
        )
        cpu_fast, cpu_slow = (impress_run(ds, PRIME, bins[ds], n, kind="cpu") for n in ("fast", "slow"))
        if cpu_fast and cpu_slow:
            st = impress_state(ds)
            out.append(
                {
                    "dataset": name,
                    "system": f"IMPRESS (CPU, $B$ = {bins[ds]})",
                    "recall": rec,
                    "mrr": None if ds.startswith("deep1b") else mrr,
                    "fast_ms": impress_latency_ms(cpu_fast, "fast"),
                    "slow_ms": impress_latency_ms(cpu_slow, "slow"),
                    "mb": (float(cpu_fast["upload_bytes_avg"]) + float(cpu_fast["download_bytes_avg"])) / 1e6,
                    "rounds": 1,
                    **state_cols(st[0], st[2] if st else None),
                }
            )
        fast, slow = compass_row(base, ds, "fast", rec), compass_row(base, ds, "slow", rec)
        if fast and slow:
            ef = fast.get("ef_search") or "preset"
            out.append(
                {
                    "dataset": name,
                    "system": f"Compass (ef = {ef})",
                    "recall": float(fast["recall_exact"]),
                    "mrr": float(fast["mrr_at10"]) if fast["mrr_at10"] else None,
                    "fast_ms": float(fast["full_latency_ms"]),
                    "slow_ms": float(slow["full_latency_ms"]),
                    "mb": float(fast["bytes"]) / 1e6,
                    "rounds": float(fast["rounds"]),
                    **state_cols(
                        *(lambda c: (c.get("client_bytes"), c.get("server_bytes")))(
                            dataset_facts().get(ds, {}).get("compass", {})
                        )
                    ),
                }
            )
        he = {r["network"]: r for r in base if r["system"] == "he-cluster" and r["dataset"] == ds}
        if "fast" in he and "slow" in he:
            r = he["fast"]
            out.append(
                {
                    "dataset": name,
                    "system": "HE-cluster",
                    "recall": float(r["recall_exact"]),
                    "mrr": float(r["mrr_at10"]) if r["mrr_at10"] else None,
                    "fast_ms": float(r["latency_ms"]),
                    "slow_ms": float(he["slow"]["latency_ms"]),
                    "mb": float(r["bytes"]) / 1e6,
                    "rounds": float(r["rounds"]),
                    **state_cols(*(he_cluster(ds) or (None, None))),
                }
            )
    with open(PLOTS / "summary_table.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)

    def lat(ms):
        if ms >= 60e3:
            return f"{ms / 60e3:.0f} min"
        return f"{ms / 1e3:.2f} s" if ms >= 1e3 else f"{ms:.0f} ms"

    for r in out:
        print(
            f"{r['dataset']:11s} {r['system']:22s} R@10 {r['recall']:.3f}  "
            f"MRR {r['mrr'] if r['mrr'] is None else round(r['mrr'], 3)}  "
            f"fast {lat(r['fast_ms']):>8s}  slow {lat(r['slow_ms']):>8s}  "
            f"{r['mb']:9.1f} MB  {r['rounds']:.0f} round trips  client {fmt(r['client_bytes'])}  "
            f"server {fmt(r['server_bytes'])}"
        )
    print("Saved:", PLOTS / "summary_table.csv")


NAMES = [
    ("deep1b-10M", "DEEP1B-10M"),
    ("ms_marco", "MS MARCO"),
    ("tripclick", "TripClick"),
    ("deep1b-100M", "DEEP1B-100M"),
]
STAGES = ["clustering", "router", "placement", "encryption", "load_pim"]


def duration(s):
    if s >= 3600:
        return f"{s / 3600:.1f} h"
    if s >= 60:
        return f"{s / 60:.1f} min"
    return f"{s:.0f} s" if s >= 10 else f"{s:.1f} s"


def setup_table():
    runs = sorted((DATA / "setup").glob("*Z-*"))
    data = {}
    for run in runs:
        if not (run / "setup.csv").is_file():
            continue
        for r in read_csv(run / "setup.csv"):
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
        print(
            f"{r['dataset']:11s} "
            + "  ".join(f"{s} {cell(r[s]):>8s}" for s in STAGES)
            + f"  total (PIM) {cell(r['total_pim'])}"
        )
    print("Saved:", PLOTS / "setup_table.csv")


if __name__ == "__main__":
    summary_table()
    setup_table()
