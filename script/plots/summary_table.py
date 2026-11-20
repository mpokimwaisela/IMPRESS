#!/usr/bin/env python3
"""Table: one operating point per system and dataset (DEEP1B-10M, MS MARCO,
TripClick): Recall@10 (vs the exhaustive top-10), MRR@10 (vs qrels, text),
latency per query on Compass's fast and slow networks, data per query and
round trips, and persistent client and server state (IMPRESS server at 16 bits,
32-bit elements in parentheses).

  IMPRESS (CPU)  the same index on the CPU server (CPU_FFLAS; runs labelled
              cpu-<dataset>-p65537-C<B>); server state = the payload as double.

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
import json

from common import (PLOTS, ROOT, baseline_rows, compass_config, impress_latency_ms, impress_run,
                    latest_labelled, quality_curves)

DATASETS = [("deep1b-10M", "DEEP1B-10M"), ("ms_marco", "MS MARCO"), ("tripclick", "TripClick")]
PRIME = 65537
TARGET = 0.9
BFV_CT = 2 * 8192 * 4 * 8   # bytes per fresh HE-cluster (BFV) ciphertext


def size(path):
    path = ROOT / path
    if path.is_dir():
        return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())
    return path.stat().st_size if path.exists() else None


def impress_state(ds):
    """(client bytes, server bytes at 16 / 32 bits, N, D) of the chosen
    p = 65537 index."""
    for folder in sorted((ROOT / "datasets" / ds / "ivf").glob("K=*")):
        meta = json.loads((folder / "meta.json").read_text())
        if meta.get("prime", PRIME) == PRIME and not meta.get("chunks_fixed"):
            state = folder / "impress_state.bin"
            if not state.exists():
                return None
            payload = state.with_name(state.name + ".payload.bin").stat().st_size
            return (state.stat().st_size, payload // 4 * 2, payload, meta["points"],
                    meta["dim"])
    return None


def he_cluster(ds):
    """(client bytes, server bytes) of HE-cluster: centroids + assignment on the
    client, one BFV ciphertext per packed cluster slice on the server."""
    cfg_path = ROOT / "datasets" / ds / "compass" / "cluster_config.json"
    if not cfg_path.exists():
        return None
    cfg = next(iter(json.loads(cfg_path.read_text()).values()))
    per_ct = 8192 // cfg["dim"]
    cts = cfg["nc"] * (cfg["node_per_cluster"] // per_ct + 1)
    client = sum(size(f"datasets/{ds}/compass/cluster/{f}") or 0
                 for f in ("centroids.index", "assignment.bin"))
    return client, cts * BFV_CT


def fmt(b):
    if b is None:
        return "--"
    for unit, scale in (("GB", 1e9), ("MB", 1e6), ("KB", 1e3)):
        if b >= scale:
            return f"{b / scale:.1f} {unit}" if b < 100 * scale else f"{b / scale:.0f} {unit}"
    return f"{b} B"


def chosen_bins():
    with open(latest_labelled("quality", "paper") / "indexes.csv", newline="") as f:
        return {r["dataset"]: int(r["chunks"]) for r in csv.DictReader(f)
                if int(r["prime"]) == PRIME and r["chunks_fixed"] == "False"}


def state_cols(client, server, server32=None):
    return {"client_bytes": client, "server_bytes": server, "server_32bit_bytes": server32}


def compass_row(base, ds, net, recall=TARGET):
    """Compass at its operating point (compass.OPERATING: ef_search, ef_spec,
    ef_neighbor, PQ chosen near IMPRESS's recall); without a row for that
    ef_search, the one whose Recall@10 is closest to `recall`."""
    rows = [r for r in base if r["system"] == "compass" and r["dataset"] == ds
            and r["network"] == net]
    ef = str(compass_config(ds).get("ef_search", ""))
    at = [r for r in rows if r.get("ef_search") == ef]
    if at:
        return at[-1]
    return min(rows, key=lambda r: abs(float(r["recall_exact"]) - recall)) if rows else None


def main():
    curves, _ = quality_curves()
    base = baseline_rows()
    bins = chosen_bins()
    out = []
    for ds, name in DATASETS:
        run_fast, run_slow = (impress_run(ds, PRIME, bins[ds], n) for n in ("fast", "slow"))
        rec, mrr = curves[(ds, f"p={PRIME}")][bins[ds]]
        out.append({"dataset": name, "system": f"IMPRESS ($B$ = {bins[ds]})",
                    "recall": rec, "mrr": None if ds.startswith("deep1b") else mrr,
                    "fast_ms": impress_latency_ms(run_fast, "fast"),
                    "slow_ms": impress_latency_ms(run_slow, "slow"),
                    "mb": (float(run_fast["upload_bytes_avg"])
                           + float(run_fast["download_bytes_avg"])) / 1e6,
                    "rounds": 1, **state_cols(*impress_state(ds)[:3])})
        # IMPRESS on CPU (CPU_FFLAS, same index and results): separates the
        # protocol's share of the gain from PIM's. Server state: the payload as
        # double, as fflas stores it.
        cpu_fast, cpu_slow = (impress_run(ds, PRIME, bins[ds], n, kind="cpu")
                              for n in ("fast", "slow"))
        if cpu_fast and cpu_slow:
            st = impress_state(ds)
            out.append({"dataset": name, "system": f"IMPRESS (CPU, $B$ = {bins[ds]})",
                        "recall": rec, "mrr": None if ds.startswith("deep1b") else mrr,
                        "fast_ms": impress_latency_ms(cpu_fast, "fast"),
                        "slow_ms": impress_latency_ms(cpu_slow, "slow"),
                        "mb": (float(cpu_fast["upload_bytes_avg"])
                               + float(cpu_fast["download_bytes_avg"])) / 1e6,
                        "rounds": 1, **state_cols(st[0], st[2] * 2 if st else None)})
        fast, slow = compass_row(base, ds, "fast", rec), compass_row(base, ds, "slow", rec)
        if fast and slow:
            ef = fast.get("ef_search") or "preset"
            out.append({"dataset": name, "system": f"Compass (ef = {ef})",
                        "recall": float(fast["recall_exact"]),
                        "mrr": float(fast["mrr_at10"]) if fast["mrr_at10"] else None,
                        "fast_ms": float(fast["full_latency_ms"]),
                        "slow_ms": float(slow["full_latency_ms"]),
                        "mb": float(fast["bytes"]) / 1e6, "rounds": float(fast["rounds"]),
                        # client: its ORAM snapshot plus the PQ codes it ranks
                        # neighbours with (loaded by the client only)
                        **state_cols(size(f"datasets/{ds}/compass/snap/client")
                                     + (size(f"datasets/{ds}/compass/pq.index") or 0),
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
             r" & & & & \multicolumn{2}{c}{Latency} & Data & Round & \multicolumn{2}{c}{State} \\",
             r"\cmidrule(lr){5-6}\cmidrule(lr){9-10}",
             r"Dataset & System & R@10 & MRR@10 & Fast & Slow & (MB) & trips & Client & Server \\",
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
              f"{r['mb']:9.1f} MB  {r['rounds']:.0f} round trips  client {fmt(r['client_bytes'])}  "
              f"server {fmt(r['server_bytes'])}")
    print("Saved:", PLOTS / "summary_table.csv", PLOTS / "summary_table.tex")


if __name__ == "__main__":
    main()
