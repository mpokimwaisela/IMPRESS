"""Shared locations for the paper figure scripts in this folder."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PLOTS = ROOT / "benchmarks" / "plots"
OLD_DATA = ROOT / "benchmarks" / "results" / "old_data"


def latest(experiment):
    """Newest successful run of an impress.py experiment."""
    return ROOT / "benchmarks" / "results" / experiment / "latest"


# Timed queries (or Answers) per latency run that the latency figures use:
# end_to_end, scalability, kernel_speedup, cpu_thread_scaling, prime_tradeoff,
# dpu_tasklet_scaling. Runs with another count are ignored.
LATENCY_QUERIES = 10


def run_queries(run):
    """`queries` parameter recorded in a run's manifest (None if absent)."""
    import json
    manifest = Path(run) / "manifest.json"
    if not manifest.is_file():
        return None
    return json.loads(manifest.read_text()).get("params", {}).get("queries")


def latest_labelled(experiment, label, queries=None):
    """Newest run of an experiment whose run id ends with -<label> (and, if
    given, that timed `queries` queries)."""
    runs = sorted((ROOT / "benchmarks" / "results" / experiment).glob(f"*-{label}"))
    if queries is not None:
        runs = [r for r in runs if run_queries(r) == queries]
    if not runs:
        raise SystemExit(f"no `{experiment}` run labelled {label!r}"
                         + (f" with {queries} queries" if queries is not None else ""))
    return runs[-1]


# Network settings of Compass (OSDI'25), which emulates them with tcconfig as a
# per-direction delay and rate: fast = 0.5 ms + 3 Gb/s, slow = 40 ms + 400 Mb/s.
# Every system's latency = its measured local time (client, server, encoding,
# loopback copies) + round trips x RTT + bytes on the wire / rate.
NETWORKS = {
    "fast": {"gbps": 3.0, "rtt_ms": 1.0, "label": "3 Gb/s, 1 ms RTT"},
    "slow": {"gbps": 0.4, "rtt_ms": 80.0, "label": "400 Mb/s, 80 ms RTT"},
}


def network_ms(wire_bytes, rounds, network):
    """Modelled network time of one query (ms)."""
    net = NETWORKS[network]
    return rounds * net["rtt_ms"] + wire_bytes * 8 / (net["gbps"] * 1e9) * 1e3


# --- quality data shared by the quality figures -------------------------------
SEARCH = ROOT / "benchmarks" / "results" / "search"
BASELINES = ROOT / "benchmarks" / "results" / "baselines"


def quality_curves(label="paper"):
    """{(dataset, stage): {C: (recall_exact, mrr_at10)}} and {dataset: exhaustive
    MRR} from the newest `run quality` labelled `label` (all evaluation queries;
    stage "p=<prime>" equals the encrypted search exactly)."""
    import csv
    run = latest_labelled("quality", label)
    curves, ceiling = {}, {}
    with open(run / "quality.csv", newline="") as f:
        for r in csv.DictReader(f):
            if r["stage"] == "exhaustive":
                ceiling[r["dataset"]] = float(r["mrr_at10"])
            elif r["C"]:
                curves.setdefault((r["dataset"], r["stage"]), {})[int(r["C"])] = (
                    float(r["recall_exact"]), float(r["mrr_at10"]))
    return curves, ceiling


def interp_log(points, x):
    """Linear interpolation in log x over {x: y} (y a tuple); None outside."""
    import math
    xs = sorted(points)
    if x in points:
        return points[x]
    for a, b in zip(xs, xs[1:]):
        if a < x < b:
            t = (math.log(x) - math.log(a)) / (math.log(b) - math.log(a))
            return tuple(pa + t * (pb - pa) for pa, pb in zip(points[a], points[b]))
    return None


def bins_for(points, target, index=0):
    """Smallest bin count reaching `target` (log-interpolated); None if never."""
    import math
    xs = sorted(points)
    for a, b in zip(xs, xs[1:]):
        ya, yb = points[a][index], points[b][index]
        if ya >= target:
            return a
        if ya < target <= yb:
            t = (target - ya) / (yb - ya)
            return math.exp(math.log(a) + t * (math.log(b) - math.log(a)))
    return xs[-1] if points[xs[-1]][index] >= target else None


def baseline_rows():
    """Latest row per (system, dataset, network, ef_search) over the `run
    baselines` runs labelled paper*; a Compass dataset swept over ef_search
    drops its preset-only rows."""
    import csv
    rows = {}
    for run in sorted(BASELINES.glob("*-paper*")):
        if not (run / "results.csv").is_file():
            continue
        with open(run / "results.csv", newline="") as f:
            for r in csv.DictReader(f):
                if r["network"]:
                    rows[(r["system"], r["dataset"], r["network"], r.get("ef_search", ""))] = r
    swept = {(s, d) for s, d, _, ef in rows if s == "compass" and ef}
    return [r for (s, d, _, ef), r in rows.items() if not ((s, d) in swept and not ef)]


def impress_run(dataset, prime, bins):
    """Last client.csv row of the encrypted sweep run at `bins` (or None)."""
    import csv
    runs = sorted(SEARCH.glob(f"*-qsweep-{dataset}-p{prime}-C{bins}"))
    if not runs:
        return None
    with open(runs[-1] / "client.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    return rows[-1] if rows else None


def impress_latency_ms(row, network):
    """Measured local time + 1 round trip + bytes on the wire (ms)."""
    wire = float(row["upload_bytes_avg"]) + float(row["download_bytes_avg"])
    return float(row["total_avg_ms"]) + network_ms(wire, 1, network)
