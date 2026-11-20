"""Shared locations for the paper figure scripts in this folder."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PLOTS = ROOT / "benchmarks" / "plots"        # paper plots and tables
FIGURES = ROOT / "benchmarks" / "figures"    # concept diagrams (script/figures/)
# Experiment runs; the ones the figures read are tracked in git (`impress.py track`).
RESULTS = ROOT / "benchmarks" / "results"


def latest(experiment):
    """Newest run of an impress.py experiment."""
    runs = sorted(r for r in (RESULTS / experiment).glob("*Z-*") if r.is_dir())
    if not runs:
        raise SystemExit(f"no `{experiment}` run in {RESULTS}")
    return runs[-1]


# Timed queries (or Answers) per latency run that the latency figures use:
# end_to_end, kernel_speedup, cpu_thread_scaling,
# dpu_tasklet_scaling. Runs with another count are ignored.
LATENCY_QUERIES = 10
# CPU rows come only from runs of CPU_QUERIES queries (no warm-up; CPU_FFLAS, 32
# threads, numactl --interleave=all):
# without numactl, one 10-query CPU search varied up to 2.6x; PIM is stable.
CPU_QUERIES = 20


def timed_row(run, backend):
    """True if a run's rows of `backend` use the figures' query count."""
    return run_queries(run) == (CPU_QUERIES if backend == "cpu" else LATENCY_QUERIES)


def run_queries(run):
    """Timed queries per configuration of a run, from its CSVs (kernels.csv
    `queries`, client.csv `num_queries`, server.csv `samples`); None if absent.
    (The run's manifest.json records it too, but manifests are not tracked.)"""
    import csv
    for name, column in (("kernels.csv", "queries"), ("client.csv", "num_queries"),
                         ("server.csv", "samples")):
        path = Path(run) / name
        if path.is_file():
            with open(path, newline="") as f:
                row = next(csv.DictReader(f), None)
            if row and row.get(column):
                return int(float(row[column]))
    return None


def latest_labelled(experiment, label, queries=None):
    """Newest run of an experiment whose run id ends with -<label> (and, if
    given, that timed `queries` queries)."""
    runs = sorted((RESULTS / experiment).glob(f"*-{label}"))
    if queries is not None:
        runs = [r for r in runs if run_queries(r) == queries]
    if not runs:
        raise SystemExit(f"no `{experiment}` run labelled {label!r}"
                         + (f" with {queries} queries" if queries is not None else ""))
    return runs[-1]


# Network settings of Compass (OSDI'25), emulated with tc netem on loopback as a
# per-direction delay and rate: fast = 0.5 ms + 3 Gb/s, slow = 40 ms + 400 Mb/s.
# IMPRESS and Compass latencies are measured under netem (`run search` writes
# one row per network; default fast,slow). Only measured rows are plotted.
NETWORKS = {
    "fast": {"gbps": 3.0, "rtt_ms": 1.0, "label": "3 Gb/s, 1 ms RTT"},
    "slow": {"gbps": 0.4, "rtt_ms": 80.0, "label": "400 Mb/s, 80 ms RTT"},
}


# --- quality data shared by the quality figures -------------------------------
SEARCH = RESULTS / "search"
BASELINES = RESULTS / "baselines"


DATASETS_DIR = ROOT / "datasets"
DATASETS_JSON = RESULTS / "datasets.json"


def _size(path):
    if path.is_dir():
        return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())
    return path.stat().st_size if path.is_file() else None


def _first_config(path):
    import json
    return next(iter(json.loads(path.read_text()).values())) if path.is_file() else None


def _facts(name):
    """Facts about one dataset's artifacts in datasets/ (the summary table's
    state sizes and the baselines' settings)."""
    import json
    ds, facts = DATASETS_DIR / name, {}
    for folder in sorted((ds / "ivf").glob("K=*")):   # the chosen p = 65537 index
        meta = json.loads((folder / "meta.json").read_text())
        if meta.get("prime", 65537) == 65537 and not meta.get("chunks_fixed"):
            state = folder / "impress_state.bin"
            payload = state.with_name(state.name + ".payload.bin")
            if state.is_file() and payload.is_file():
                facts["impress"] = {"index": folder.name, "state_bytes": state.stat().st_size,
                                    "payload_bytes": payload.stat().st_size,
                                    "points": meta["points"], "dim": meta["dim"]}
            break
    comp = ds / "compass"
    if (cfg := _first_config(comp / "config_ring.json")) is not None:
        facts["compass"] = {"config": cfg,
                            # client: its ORAM snapshot plus the PQ codes it ranks with
                            "client_bytes": (_size(comp / "snap" / "client") or 0)
                                            + (_size(comp / "pq.index") or 0),
                            "server_bytes": _size(comp / "snap" / "server")}
    if (cfg := _first_config(comp / "cluster_config.json")) is not None:
        facts["he_cluster"] = {"config": cfg,
                               "client_bytes": sum(_size(comp / "cluster" / f) or 0
                                                   for f in ("centroids.index", "assignment.bin"))}
    return facts


_FACTS = None


def dataset_facts():
    """{dataset: facts}: encrypted state sizes of the chosen index, Compass and
    HE-cluster settings and state sizes. Read from datasets/ when it is there
    (and saved to benchmarks/results/datasets.json, which git tracks), else
    from that file (a clone without the multi-GB datasets)."""
    import json
    global _FACTS
    if _FACTS is None:
        if DATASETS_DIR.is_dir():
            names = sorted(p.name for p in DATASETS_DIR.iterdir() if p.is_dir())
            _FACTS = {n: f for n in names if (f := _facts(n))}
            DATASETS_JSON.write_text(json.dumps(_FACTS, indent=1, sort_keys=True) + "\n")
        else:
            _FACTS = json.loads(DATASETS_JSON.read_text()) if DATASETS_JSON.is_file() else {}
    return _FACTS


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


# Compass rows of runs before the search settings were recorded (2026-11-19)
# used the preset of the dataset's closest Compass dataset (ef_spec, ef_neighbor).
COMPASS_LEGACY = {"deep1b-10M": (4, 12), "tripclick": (6, 24), "ms_marco": (8, 24)}


def compass_config(ds):
    """Compass's operating point for `ds` (its config_ring.json entry: ef_search,
    ef_spec, ef_neighbor, ...), or {} without a prepared Compass."""
    return dataset_facts().get(ds, {}).get("compass", {}).get("config", {})


def _current_compass(r):
    """Whether a Compass row used the dataset's current ef_spec / ef_neighbor."""
    cfg = compass_config(r["dataset"])
    if not cfg:
        return True
    used = ((int(r["ef_spec"]), int(r["ef_neighbor"])) if r.get("ef_spec")
            else COMPASS_LEGACY.get(r["dataset"]))
    return used == (cfg["ef_spec"], cfg["ef_neighbor"])


def baseline_rows():
    """Latest row per (system, dataset, network, ef_search) over the `run
    baselines` runs labelled paper*; Compass rows only with the dataset's
    current search settings (compass.OPERATING); a Compass dataset swept over
    ef_search drops its preset-only rows."""
    import csv
    rows = {}
    for run in sorted(BASELINES.glob("*-paper*")):
        if not (run / "results.csv").is_file():
            continue
        with open(run / "results.csv", newline="") as f:
            for r in csv.DictReader(f):
                if r["network"] and (r["system"] != "compass" or _current_compass(r)):
                    rows[(r["system"], r["dataset"], r["network"], r.get("ef_search", ""))] = r
    swept = {(s, d) for s, d, _, ef in rows if s == "compass" and ef}
    return [r for (s, d, _, ef), r in rows.items() if not ((s, d) in swept and not ef)]


def row_network(row):
    """The network a client.csv / server.csv row was measured on ("none" for
    plain loopback and for runs older than `run search --network`)."""
    return row.get("network") or "none"


def pick_network(rows, network):
    """The last row measured on `network`; None if there is none."""
    measured = [r for r in rows if row_network(r) == network]
    return measured[-1] if measured else None


def impress_run(dataset, prime, bins, network="fast", kind="qsweep"):
    """client.csv row of the encrypted run at `bins` for `network`
    (pick_network; None without a run): kind "qsweep" = the PIM sweep,
    "cpu" = IMPRESS on CPU (CPU_FFLAS) at the summary table's bins."""
    import csv
    runs = sorted(SEARCH.glob(f"*-{kind}-{dataset}-p{prime}-C{bins}"))
    if not runs:
        return None
    with open(runs[-1] / "client.csv", newline="") as f:
        return pick_network(list(csv.DictReader(f)), network)


def impress_latency_ms(row, network):
    """Per-query latency measured on `network` (ms): the client total."""
    if row_network(row) != network:
        raise ValueError(f"row measured on {row_network(row)!r}, not {network!r}")
    return float(row["total_avg_ms"])
