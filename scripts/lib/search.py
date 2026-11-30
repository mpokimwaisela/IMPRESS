"""End-to-end encrypted search: starts the server, runs the client and emulates the network."""

from contextlib import contextmanager
import json
import os
import shutil
import statistics
import subprocess
import sys
import time

import numpy as np

from . import core
from .core import CommandError, DEFAULT_SEARCH, Dataset, default_query_cap, parse_kv_line, run
from .ivf import read_bin, recall_exact

PORT = 9091
CLIENT_FIELDS = [
    "backend",
    "build",
    "kernel",
    "dataset",
    "n_docs",
    "dim",
    "clusters",
    "n_probe",
    "repeat",
    "num_queries",
    "total_avg_ms",
    "total_p95_ms",
    "query_prep_avg_ms",
    "send_avg_ms",
    "recv_avg_ms",
    "decode_avg_ms",
    "ranking_avg_ms",
    "mrr_at10",
    "recall_at10",
    "recall_exact",
    "upload_bytes_avg",
    "download_bytes_avg",
    "prime",
    "network",
]
SERVER_FIELDS = [
    "backend",
    "build",
    "kernel",
    "dataset",
    "n_probe",
    "repeat",
    "samples",
    "avg_recv_ms",
    "avg_answer_ms",
    "med_answer_ms",
    "avg_send_ms",
    "avg_total_ms",
    "prime",
    "network",
]
PIM_KERNELS = ["dpu_gemv_fermat16", "dpu_gemv", "dpu_gemv_p24", "dpu_gemv_rns"]
CPU_SERVER_THREADS = 32
PIM_SERVER_THREADS = 32
CLIENT_THREADS = 32
# DPU 2.4.2 (rank 2, slice 4, member 2) is faulty: it gets no rows.
SKIP_DPUS = "2.4.2"


def add_arguments(p):
    p.add_argument("--backend", choices=["cpu", "pim", "both"], default="both")
    p.add_argument(
        "--datasets", default=",".join(DEFAULT_SEARCH), help="comma-separated dataset names (default: all)"
    )
    p.add_argument(
        "--queries",
        type=int,
        default=None,
        help="queries per dataset; 0 = all (default: 1000 for deep1b, all otherwise)",
    )
    p.add_argument(
        "--prime", type=int, default=65537, help="use the IVF index (and state) tuned for this field prime"
    )
    p.add_argument(
        "--chunks", type=int, default=None, help="use the `prepare ivf --chunks` index with this many chunks"
    )
    p.add_argument(
        "--server-threads",
        type=int,
        default=None,
        help="server OpenMP threads (default: %d for cpu, one per physical "
        "core; %d for the pim host side)" % (CPU_SERVER_THREADS, PIM_SERVER_THREADS),
    )
    p.add_argument(
        "--pim-kernel",
        default="dpu_gemv_fermat16",
        type=_kernel_list,
        help="comma-separated DPU kernels, one server each: " + ", ".join(PIM_KERNELS),
    )
    p.add_argument(
        "--pim-split",
        choices=["rows", "blocks"],
        default="blocks",
        help="PIM layout: rows (each DPU holds every block of its rows; the "
        "whole query is broadcast) or blocks (DPU groups hold block "
        "ranges; each DPU gets only its query slice)",
    )
    p.add_argument(
        "--network",
        default="fast,slow",
        help="comma list of fast, slow: run every search on each of Compass's "
        "networks, emulated with tc netem on the search port (needs sudo)",
    )
    p.add_argument("--label", help="suffix for the run folder name")


def _kernel_list(text):
    kernels = [k for k in text.replace(",", " ").split() if k]
    unknown = [k for k in kernels if k not in PIM_KERNELS]
    if unknown or not kernels:
        raise ValueError(f"unknown DPU kernel(s) {unknown}; choose from {PIM_KERNELS}")
    return kernels


def _server_cmd(build_dir, backend, threads, pim_kernel="dpu_gemv_fermat16"):
    cmd = [build_dir / "search/server", "--port", PORT, "--threads", threads, "--answer-backend", backend]
    if backend == "cpu":
        cmd = ["numactl", "--interleave=all", *cmd]
    else:
        cmd += ["--pim-binary", core.dpu_binary(build_dir, pim_kernel), "--pim-skip-dpus", SKIP_DPUS]
    return [str(c) for c in cmd]


def _average(lines):
    rows = [parse_kv_line(l) for l in lines if l.startswith("Search timing:")]
    if not rows:
        return None
    n = len(rows)
    probes = {int(r.get("n_probe", 0)) for r in rows}
    return {
        "n_probe": probes.pop() if len(probes) == 1 else -1,
        "samples": n,
        **{f"avg_{k}_ms": sum(r.get(k, 0.0) for r in rows) / n for k in ("recv", "answer", "send", "total")},
        "med_answer_ms": statistics.median(r.get("answer", 0.0) for r in rows),
    }


class LocalServer:

    def __init__(self, cmd, log_path):
        self.log_path = log_path
        self.log = open(log_path, "w")
        if shutil.which("stdbuf"):
            cmd = ["stdbuf", "-oL", "-eL", *cmd]
        print("$ " + " ".join(cmd), file=sys.stderr)
        self.proc = subprocess.Popen(cmd, stdout=self.log, stderr=subprocess.STDOUT)
        self.offset = 0
        deadline = time.time() + 120
        while "server listening" not in log_path.read_text():
            if self.proc.poll() is not None or time.time() > deadline:
                self.stop()
                raise CommandError(f"server did not start; see {log_path}\n" + log_path.read_text()[-3000:])
            time.sleep(0.2)

    def new_lines(self):
        self.log.flush()
        text = self.log_path.read_text()
        chunk, self.offset = text[self.offset :], len(text)
        return chunk.splitlines()

    def stop(self):
        if self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                self.proc.kill()
        self.log.close()


def _drop_page_cache():
    # Leftover page cache fills one NUMA node and pushes the CPU server's
    # interleaved matrix onto the other.
    try:
        subprocess.run(
            ["sudo", "-n", "sh", "-c", "sync; echo 3 > /proc/sys/vm/drop_caches"],
            check=True,
            capture_output=True,
        )
    except (OSError, subprocess.CalledProcessError) as ex:
        raise CommandError(
            f"dropping the page cache needs passwordless sudo ({ex}); " "pass --no-drop-caches to skip"
        ) from ex


def _node_memory():
    out = subprocess.run(["numactl", "-H"], capture_output=True, text=True).stdout
    return " ".join(f"node{l.split()[1]}={l.split()[3]}MB" for l in out.splitlines() if " free:" in l)


def _record_placement(server, path):
    if server and shutil.which("numastat"):
        out = subprocess.run(["numastat", "-p", str(server.proc.pid)], capture_output=True, text=True).stdout
        with open(path, "a") as f:
            f.write(f"\n# free after load: {_node_memory()}\n{out}")


def _load(client, ds_state, log, server=None):
    for attempt in range(60):
        try:
            run(
                [client, "--mode", "load", "--port", PORT, "--threads", CLIENT_THREADS, "--state", ds_state],
                log=log,
                quiet=True,
            )
            return
        except CommandError:
            if attempt == 59:
                raise
            print(f"[retry] load failed; waiting for server ({attempt + 1}/60)", file=sys.stderr)
            time.sleep(2)
            failed = [line for line in (server.new_lines() if server else []) if "preload failed" in line]
            if failed:
                raise CommandError(failed[-1].strip())


def run_search(args):
    os.environ["EMVP_PIM_SPLIT"] = args.pim_split
    backends = ["cpu", "pim"] if args.backend == "both" else [args.backend]
    server_threads = {
        b: args.server_threads or (CPU_SERVER_THREADS if b == "cpu" else PIM_SERVER_THREADS)
        for b in ("cpu", "pim")
    }
    if args.server_threads is None:
        args.server_threads = server_threads[backends[0]]
        if len(backends) > 1:
            args.pim_server_threads = server_threads["pim"]
    build = "fflas"  # build label in the result CSVs; the figures select CPU rows by it
    names = [d for d in args.datasets.replace(",", " ").split() if d]
    build_dir = core.ensure(["client", "server"])
    client = build_dir / "search/client"
    servers = [(b, k) for b in backends for k in (args.pim_kernel if b == "pim" else [""])]
    nets = [n for n in args.network.split(",") if n]
    for n in nets:
        if n not in NETEM:
            raise SystemExit(f"--network: unknown {n!r}; choose from {', '.join(NETEM)}")

    datasets = []
    for name in names:
        ds = Dataset(name)
        folder = ds.single_ivf(args.prime, args.chunks)
        state, payload = Dataset.ivf_state(folder)
        layout = dict(line.split() for line in (folder / "index.txt").read_text().splitlines())
        shards, n_docs, probe = (int(layout["clusters"]), int(layout["points"]), int(layout["chunks"]))
        ds.require(ds.corpus, ds.queries, ds.qrels, state, payload)
        cap = args.queries if args.queries is not None else default_query_cap(name)
        datasets.append((ds, state, shards, n_docs, cap, probe))

    params = {k: v for k, v in vars(args).items() if k != "func"}
    with core.start("search", params, args.label) as rec:
        rec.record_binary(client)
        rec.record_binary(build_dir / "search/server")
        client_rows, server_rows = [], []
        for backend, kernel in servers:
            label = f"{backend}-{kernel}" if kernel else backend
            ids = {"backend": backend, "build": build, "kernel": kernel, "prime": args.prime}
            server = LocalServer(
                _server_cmd(build_dir, backend, server_threads[backend], kernel or "dpu_gemv_fermat16"),
                rec.path("logs", f"server_{label}.log"),
            )
            try:
                for ds, state, shards, n_docs, cap, probe in datasets:
                    tag = f"{label}_{ds.name}"
                    print(f"[load] {tag}", file=sys.stderr)
                    if backend == "cpu":
                        _drop_page_cache()
                        print(f"[load] page cache dropped; free {_node_memory()}", file=sys.stderr)
                    _load(client, state, rec.path("logs", f"{tag}_load.log"), server)
                    if backend == "cpu":
                        _record_placement(server, rec.path("logs", f"{tag}_load.log"))

                    server.new_lines()
                    for net in nets:
                        stem = f"{tag}_np{probe}_r1_{net}"
                        metrics = rec.path("logs", f"{stem}.json")
                        ids_out = rec.path("logs", f"{stem}_ids.ibin")
                        print(f"[search] {stem} max_queries={cap or 'all'} network={net}", file=sys.stderr)
                        cmd = [
                            client,
                            "--mode",
                            "search",
                            "--port",
                            PORT,
                            "--threads",
                            CLIENT_THREADS,
                            "--state",
                            state,
                            "--queries",
                            ds.queries,
                            "--qrels",
                            ds.qrels,
                            "--measure-recall",
                            "--k",
                            10,
                            "--metrics-json",
                            metrics,
                            "--results-out",
                            ids_out,
                        ]
                        with network(net, port=PORT):
                            run(
                                cmd + (["--max-queries", cap] if cap > 0 else []),
                                log=rec.path("logs", f"{stem}_client.log"),
                                quiet=True,
                            )
                        m = json.loads(metrics.read_text())
                        client_rows.append(
                            {
                                **ids,
                                "dataset": ds.name,
                                "n_docs": n_docs,
                                "dim": m["dim"],
                                "clusters": shards,
                                "n_probe": probe,
                                "repeat": 1,
                                "num_queries": m["num_queries"],
                                **{k: m[k] for k in CLIENT_FIELDS[10:17]},
                                "mrr_at10": m["mrr_at_k"],
                                "recall_at10": m["recall_at_k"],
                                "recall_exact": _recall_exact(ids_out, ds.truth),
                                "upload_bytes_avg": m.get("upload_bytes_avg", ""),
                                "download_bytes_avg": m.get("download_bytes_avg", ""),
                                "network": net,
                            }
                        )
                        print(
                            f"[done] {stem} total_avg_ms={m['total_avg_ms']:.2f} " f"mrr={m['mrr_at_k']:.4f}",
                            file=sys.stderr,
                        )
                        avg = _average(server.new_lines())
                        if avg:
                            server_rows.append(
                                {**ids, "dataset": ds.name, "repeat": 1, **avg, "network": net}
                            )
                        core.write_csv(rec.path("client.csv"), client_rows, CLIENT_FIELDS, 7)
                        if server_rows:
                            core.write_csv(rec.path("server.csv"), server_rows, SERVER_FIELDS, 7)
            finally:
                server.stop()


def _recall_exact(ids_path, truth_path):
    if not truth_path.is_file():
        return ""
    ids = read_bin(ids_path, np.int32)
    truth = read_bin(truth_path, np.int32, len(ids))
    return recall_exact(ids[: len(truth)], truth)


NETEM = {"fast": "delay 0.5ms rate 3gbit", "slow": "delay 40ms rate 400mbit"}
NETWORKS = ("none", *NETEM)


def _tc(*args, check=True):
    return subprocess.run(["sudo", "-n", "tc", *args], check=check, capture_output=True, text=True)


def clear():
    _tc("qdisc", "del", "dev", "lo", "root", check=False)


@contextmanager
def network(name, port=None):
    if name == "none":
        yield
        return
    if name not in NETEM:
        raise SystemExit(f"unknown network {name!r}; choose from {', '.join(NETWORKS)}")
    clear()
    try:
        if port is None:
            _tc("qdisc", "add", "dev", "lo", "root", "netem", *NETEM[name].split())
        else:
            _tc(
                "qdisc",
                "add",
                "dev",
                "lo",
                "root",
                "handle",
                "1:",
                "prio",
                "bands",
                "2",
                "priomap",
                *["1"] * 16,
            )
            _tc("qdisc", "add", "dev", "lo", "parent", "1:1", "handle", "10:", "netem", *NETEM[name].split())
            for field in ("dport", "sport"):
                _tc(
                    "filter",
                    "add",
                    "dev",
                    "lo",
                    "protocol",
                    "ip",
                    "parent",
                    "1:0",
                    "prio",
                    "1",
                    "u32",
                    "match",
                    "ip",
                    field,
                    str(port),
                    "0xffff",
                    "flowid",
                    "1:1",
                )
        yield
    finally:
        clear()
