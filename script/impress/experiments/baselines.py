"""Compass (OSDI'25) and its HE-cluster baseline on IMPRESS datasets
(prepared by `impress.py prepare compass`; binaries from `make compass`).

  compass     accuracy: test_compass_accuracy (same results as the oblivious
              protocol, access pattern leaked for speed) on all test queries;
              latency, bytes and round trips: test_compass_ring (Ring ORAM)
              on --latency-queries queries, per network. --compass-ef sweeps
              the HNSW beam width ef_search (Compass's ef_spec / ef_neighbor
              stay at the preset); default: the preset's ef_search only.
  he-cluster  accuracy: kmeans_cluster's plaintext top-10 (BFV is exact);
              latency, bytes, round trips: test_cluster_search on subsets of
              --he-subsets clusters, fitted linearly in the cluster count and
              extrapolated to all clusters (as Compass did for MS MARCO).
              Measured on --he-network only (fast); other networks are
              computed from it: HE-cluster spends seconds to minutes per
              query in one round trip, so its latency is compute + rounds x
              RTT + bytes / bandwidth (estimated = 2 in results.csv).
Latency is measured under Compass's networks, emulated like Compass does (tc
netem on loopback, needs sudo): fast = 0.5 ms + 3 Gb/s and slow = 40 ms +
400 Mb/s per direction; `none` = plain loopback. Recall@10 is against the
exhaustive top-10 (datasets/<name>/truth_top10.ibin), MRR@10 against qrels.
Writes results.csv; plot with `impress.py plot quality-latency`.
"""
import csv
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from .. import compass, runs
from ..netem import network
from ..datasets import Dataset, is_deep1b
from ..ivf_index import qrels_metrics, recall_exact, read_bin

FIELDS = ["system", "dataset", "network", "queries", "recall_exact", "mrr_at10",
          "latency_ms", "full_latency_ms", "bytes", "rounds", "estimated", "clusters",
          "ef_search", "ef_spec", "ef_neighbor", "pq_m"]
NET_MODEL = {"fast": (1.0, 3e9), "slow": (80.0, 400e6), "none": (0.0, None)}  # RTT ms, bit/s
PORT = 8123


def add_arguments(p):
    p.add_argument("--system", default="compass,he-cluster")
    p.add_argument("--datasets", default="deep1b-10M,ms_marco,tripclick")
    p.add_argument("--networks", default="fast,slow", help="fast, slow and/or none")
    p.add_argument("--latency-queries", type=int, default=20)
    p.add_argument("--compass-ef", default="",
                   help="comma-separated ef_search values for Compass (default: the "
                        "operating point in config_ring.json; ef_spec / ef_neighbor / "
                        "PQ always from there, see compass.OPERATING)")
    p.add_argument("--he-subsets", default="32,64,128",
                   help="cluster counts measured for the HE-cluster fit")
    p.add_argument("--he-full", action="store_true",
                   help="run HE-cluster on all clusters instead of extrapolating")
    p.add_argument("--he-network", default="fast",
                   help="network HE-cluster is measured on; the others are computed")
    p.add_argument("--he-points",
                   help="earlier baselines run whose he_<dataset>_<network>_points.json "
                        "to reuse instead of measuring")
    p.add_argument("--accuracy-only", action="store_true")
    p.add_argument("--label")


def _pair(binary, name, args, log, env=None):
    """Run a Compass server (r=1) and client (r=2) and wait for both."""
    env = env or compass.env(name)
    with open(log, "a") as f:
        cmd = [str(compass.tool(binary)), f"d={compass.key(name)}", f"p={PORT}", *args]
        f.write("$ " + " ".join(cmd) + "\n")
        f.flush()
        server = subprocess.Popen(cmd + ["r=1"], cwd=compass.BIN, env=env, stdout=f,
                                  stderr=subprocess.STDOUT)
        time.sleep(2)
        client = subprocess.Popen(cmd + ["r=2"], cwd=compass.BIN, env=env, stdout=f,
                                  stderr=subprocess.STDOUT)
        # A crashed server leaves the client spinning on a closed socket: stop it.
        while client.poll() is None:
            if server.poll() not in (None, 0):
                client.kill()
                client.wait()
                break
            time.sleep(5)
        server.wait(timeout=3600)
    if client.returncode or server.returncode:
        raise RuntimeError(f"{binary} failed for {name}; see {log}")


def _read_vecs(path, dtype):
    raw = np.fromfile(path, dtype=np.int32)
    d = int(raw[0])
    return raw.reshape(-1, d + 1)[:, 1:].copy().view(dtype)


def _quality(name, ids):
    ds = Dataset(name)
    truth = np.asarray(read_bin(ds.truth, np.int32, len(ids)))
    rec = recall_exact(ids[: len(truth)], truth)
    mrr = "" if is_deep1b(name) else qrels_metrics(
        ids, np.asarray(read_bin(ds.qrels, np.int32, len(ids))))[1]
    return rec, mrr


def _comm(path, queries):
    """(bytes, round trips) per query from a Compass f_comm file. Compass's
    NetIO counts a "round" each time the client switches between sending and
    receiving, so one request + reply counts 2: halve it into round trips
    (HE-cluster's single exchange reads 2 -> 1)."""
    total, switches = open(path).read().split()
    return int(total) / queries, int(switches) / 2 / queries


def run_compass(name, nets, args, rec, rows):
    out = compass.out_dir(name)
    nq = len(_read_vecs(out / "queries.fvecs", np.float32))
    cfg = json.loads((out / "config_ring.json").read_text())
    k = compass.key(name)
    efs = [int(e) for e in args.compass_ef.split(",") if e] or [cfg[k]["ef_search"]]
    for ef in efs:
        tag = f"{name}_ef{ef}" if args.compass_ef else name
        cfg_path = rec.path(f"compass_{tag}_config.json")
        cfg_path.write_text(json.dumps({k: {**cfg[k], "ef_search": ef}}, indent=2))
        env = {**compass.env(name), "COMPASS_CONFIG": str(cfg_path)}
        acc = rec.path(f"compass_{tag}_ids.ivecs")
        _pair("test_compass_accuracy", name, [f"n={nq}", f"f_accuracy={acc}"],
              rec.path("logs", f"compass_{tag}_accuracy.log"), env)
        recall, mrr = _quality(name, _read_vecs(acc, np.int32))
        base = {"system": "compass", "dataset": name, "recall_exact": recall, "mrr_at10": mrr,
                "estimated": 0, "clusters": "", "ef_search": ef,
                "ef_spec": cfg[k]["ef_spec"], "ef_neighbor": cfg[k]["ef_neighbor"],
                "pq_m": compass.settings(name)["pq_m"]}
        print(f"[compass] {name} ef_search={ef}: recall {recall:.3f}", file=sys.stderr,
              flush=True)
        if args.accuracy_only:
            rows.append({**base, "network": "", "queries": nq})
            continue
        n = args.latency_queries
        for net in nets:
            lat = rec.path(f"compass_{tag}_{net}_lat.fvecs")
            com = rec.path(f"compass_{tag}_{net}.comm")
            with network(net):
                _pair("test_compass_ring", name, [f"n={n}", f"f_latency={lat}", f"f_comm={com}"],
                      rec.path("logs", f"compass_{tag}_{net}.log"), env)
            v = _read_vecs(lat, np.float32).ravel()
            b, r = _comm(com, n)
            rows.append({**base, "network": net, "queries": n,
                         "latency_ms": float(v[:n].mean()) * 1e3,
                         "full_latency_ms": float(v[n:].mean()) * 1e3, "bytes": b, "rounds": r})


def run_he_cluster(name, nets, args, rec, rows):
    out = compass.out_dir(name)
    cfg_path = out / "cluster_config.json"
    cfg = json.loads(cfg_path.read_text())
    k = compass.key(name)
    total_nc = cfg[k]["nc"]
    ids = _read_vecs(out / "cluster" / "top10.ivecs", np.int32)
    recall, mrr = _quality(name, ids)
    base = {"system": "he-cluster", "dataset": name, "recall_exact": recall, "mrr_at10": mrr,
            "clusters": total_nc}
    if args.accuracy_only:
        rows.append({**base, "network": "", "queries": len(ids), "estimated": 0})
        return
    n = args.latency_queries
    net0 = args.he_network
    subsets = [total_nc] if args.he_full else [int(s) for s in args.he_subsets.split(",")]
    if args.he_points:   # reuse an earlier measurement
        points = json.loads((Path(args.he_points) / f"he_{name}_{net0}_points.json").read_text())
    else:
        points = []   # (clusters, latency ms, bytes, rounds)
        for nc in subsets:
            sub = {k: {**cfg[k], "nc": min(nc, total_nc)}}
            sub_path = rec.path(f"he_{name}_nc{nc}.json")
            sub_path.write_text(json.dumps(sub))
            env = {**compass.env(name), "COMPASS_CLUSTER_CONFIG": str(sub_path)}
            lat, com = rec.path(f"he_{name}_{net0}_nc{nc}.fvecs"), rec.path(f"he_{name}_{net0}_nc{nc}.comm")
            with network(net0):
                _pair("test_cluster_search", name, [f"n={n}", f"f_latency={lat}", f"f_comm={com}"],
                      rec.path("logs", f"he_{name}_{net0}_nc{nc}.log"), env)
            b, r = _comm(com, n)
            # test_cluster_search writes one value: the time of all n queries.
            ms = float(_read_vecs(lat, np.float32).sum()) * 1e3 / n
            points.append((min(nc, total_nc), ms, b, r))
    rec.path(f"he_{name}_{net0}_points.json").write_text(json.dumps(points))
    if args.he_full:
        _, ms, b, r = points[0]
    else:   # linear in the cluster count: server work and upload grow with it
        xs = np.array([p[0] for p in points], dtype=float)
        ms = float(np.polyval(np.polyfit(xs, [p[1] for p in points], 1), total_nc))
        b = float(np.polyval(np.polyfit(xs, [p[2] for p in points], 1), total_nc))
        r = points[-1][3]
    compute = ms - _network_ms(net0, b, r)
    for net in nets:
        est = (0 if args.he_full else 1) if net == net0 else 2
        rows.append({**base, "network": net, "queries": n,
                     "latency_ms": compute + _network_ms(net, b, r), "bytes": b,
                     "rounds": r, "estimated": est})


def _network_ms(net, b, r):
    """Round trips and transfer time of `b` bytes on a Compass network."""
    rtt, bw = NET_MODEL[net]
    return r * rtt + (b * 8 / bw * 1e3 if bw else 0.0)


def run_experiment(args):
    systems = [s for s in args.system.split(",") if s]
    nets = [n for n in args.networks.split(",") if n]
    params = {k: v for k, v in vars(args).items() if k != "func"}
    rows = []
    with runs.start("baselines", params, args.label) as rec:
        for b in ("compass_init", "test_compass_ring", "test_cluster_search"):
            rec.record_binary(compass.tool(b))
        for name in [d for d in args.datasets.split(",") if d]:
            for system in systems:
                print(f"[{system}] {name}", file=sys.stderr, flush=True)
                (run_compass if system == "compass" else run_he_cluster)(name, nets, args, rec, rows)
                with open(rec.path("results.csv"), "w", newline="") as f:
                    w = csv.DictWriter(f, fieldnames=FIELDS)
                    w.writeheader()
                    for r in rows:
                        w.writerow({k: (f"{v:.6g}" if isinstance(v, float) else v)
                                    for k, v in r.items()})
