"""Throughput under concurrent queries (closed loop), IMPRESS on CPU and PIM.

One local server per backend in --concurrent mode (one thread per connection,
queries answered one at a time in arrival order by a single Answer worker; no
batching). The server reads the dataset's payload file itself (`--mode load`).
For each --concurrency N, the client (`--mode search --concurrency N`) builds
and encrypts --queries queries first, sends each once on one connection (the
reference pass: recall and a checksum per response), then opens N connections
that send them round-robin, each the next as soon as the previous response
arrives, for --warmup-s + --duration seconds. Completions in the last
--duration seconds give queries/s and the latency percentiles; every response
is checked against its reference checksum. No network emulation (plain
loopback): this measures what the server sustains.

CPU servers use the `run search` defaults: CPU_FFLAS (fflas build), 32 threads,
numactl --interleave=all, page cache dropped before the load. PIM servers: 16
host threads, dpu_gemv_fermat16 by default.

Writes throughput.csv (one row per backend x dataset x N) and logs/.
"""
import csv
import json
import os
import sys

from .. import build, runs
from ..datasets import Dataset
from ..proc import run
from .search import (CPU_SERVER_THREADS, PIM_SERVER_THREADS, PORT, LocalServer,
                     _add_pim_kernel_arguments, _drop_page_cache, _node_memory,
                     _record_placement, _server_cmd, _upload)

FIELDS = ["backend", "kernel", "build", "dataset", "prime", "server_threads",
          "concurrency", "duration_s", "distinct_queries", "completed", "qps",
          "latency_mean_ms", "latency_p50_ms", "latency_p95_ms", "latency_p99_ms",
          "latency_max_ms", "server_answer_mean_ms", "server_wait_mean_ms",
          "responses_checked", "mismatches", "reference_recall", "reference_mrr"]


def add_arguments(p):
    p.add_argument("--backend", default="cpu,pim", help="comma list of cpu, pim")
    p.add_argument("--datasets", default="deep1b-10M", help="comma-separated dataset names")
    p.add_argument("--prime", type=int, default=65537)
    p.add_argument("--chunks", type=int, default=None,
                   help="use the `prepare ivf --chunks` index with this many chunks")
    p.add_argument("--concurrency", default="1,2,4,8,16",
                   help="comma list of concurrent client connections")
    p.add_argument("--duration", type=float, default=60.0, help="measured seconds per N")
    p.add_argument("--warmup-s", type=float, default=5.0, help="unmeasured seconds per N")
    p.add_argument("--queries", type=int, default=32,
                   help="distinct queries, built and encrypted before the run")
    p.add_argument("--k", type=int, default=10)
    p.add_argument("--port", type=int, default=PORT)
    p.add_argument("--client-threads", type=int, default=32)
    p.add_argument("--server-threads", type=int, default=None,
                   help="default: %d for cpu, %d for the pim host side"
                        % (CPU_SERVER_THREADS, PIM_SERVER_THREADS))
    p.add_argument("--server-numa", choices=["interleave", "none"], default="interleave")
    p.add_argument("--no-drop-caches", dest="drop_caches", action="store_false")
    p.add_argument("--pim-dpus", type=int, default=0, help="0 = all available")
    _add_pim_kernel_arguments(p)
    p.add_argument("--label", help="suffix for the run folder name")


def _server_means(lines):
    """Mean answer and queue wait (ms) of the server's `Concurrent timing:` lines."""
    rows = [dict(kv.split("=") for kv in l.split()[2:] if "=" in kv)
            for l in lines if l.startswith("Concurrent timing:")]
    mean = lambda key: (sum(float(r[key]) for r in rows) / len(rows)) if rows else ""
    return mean("answer"), mean("wait")


def run_throughput(args):
    os.environ["EMVP_PIM_SPLIT"] = args.pim_split   # read by the server's PimContext
    backends = [b for b in args.backend.split(",") if b]
    if not set(backends) <= {"cpu", "pim"}:
        raise SystemExit("--backend: comma list of cpu, pim")
    levels = [int(n) for n in args.concurrency.split(",") if n]
    threads = {b: args.server_threads or (CPU_SERVER_THREADS if b == "cpu" else PIM_SERVER_THREADS)
               for b in backends}
    build_name = "fflas" if "cpu" in backends else "default"   # the fflas build has PIM too
    build_dir = build.ensure(build_name, ["client", "server"])
    client = build_dir / "search/client"

    datasets = []
    for name in [d for d in args.datasets.split(",") if d]:
        ds = Dataset(name)
        state, payload = Dataset.ivf_state(ds.single_ivf(args.prime, args.chunks))
        ds.require(ds.queries, ds.qrels, state, payload)
        datasets.append((ds, state))

    params = {k: v for k, v in vars(args).items() if k != "func"}
    params["server_threads"] = threads
    params["build"] = build_name
    with runs.start("throughput", params, args.label) as rec:
        rec.record_binary(client)
        rec.record_binary(build_dir / "search/server")
        rows = []
        for backend in backends:
            kernel = args.pim_kernel if backend == "pim" else ""
            label = f"{backend}-{kernel}" if kernel else backend
            cmd = _server_cmd(build_dir, backend, args.port, "127.0.0.1", threads[backend],
                              args.pim_dpus, pim_kernel=args.pim_kernel,
                              pim_skip_dpus=args.pim_skip_dpus, numa=args.server_numa)
            server = LocalServer(cmd + ["--concurrent"], rec.path("logs", f"server_{label}.log"))
            try:
                for ds, state in datasets:
                    tag = f"{label}_{ds.name}"
                    if backend == "cpu" and args.drop_caches:
                        _drop_page_cache()
                        print(f"[load] page cache dropped; free {_node_memory()}", file=sys.stderr)
                    print(f"[load] {tag}", file=sys.stderr)
                    _upload(client, state, "127.0.0.1", args.port, args.client_threads,
                            rec.path("logs", f"{tag}_load.log"), server, mode="load")
                    if backend == "cpu":
                        _record_placement(server, rec.path("logs", f"{tag}_load.log"))
                    server.new_lines()
                    for n in levels:
                        stem = f"{tag}_c{n}"
                        metrics = rec.path("logs", f"{stem}.json")
                        print(f"[throughput] {stem} {args.warmup_s:g}+{args.duration:g} s",
                              file=sys.stderr)
                        run([client, "--mode", "search", "--host", "127.0.0.1",
                             "--port", args.port, "--threads", args.client_threads,
                             "--state", state, "--queries", ds.queries, "--qrels", ds.qrels,
                             "--measure-recall", "--k", args.k, "--max-queries", args.queries,
                             "--concurrency", n, "--duration", args.duration,
                             "--warmup-s", args.warmup_s, "--metrics-json", metrics],
                            log=rec.path("logs", f"{stem}_client.log"), quiet=True)
                        m = json.loads(metrics.read_text())
                        answer, wait = _server_means(server.new_lines())
                        rows.append({
                            "backend": backend, "kernel": kernel, "build": build_name,
                            "dataset": ds.name, "prime": args.prime,
                            "server_threads": threads[backend], "concurrency": n,
                            "duration_s": m["duration_s"], "distinct_queries": m["distinct_queries"],
                            **{k: m[k] for k in ("completed", "qps", "latency_mean_ms",
                                                 "latency_p50_ms", "latency_p95_ms",
                                                 "latency_p99_ms", "latency_max_ms",
                                                 "responses_checked", "mismatches",
                                                 "reference_recall", "reference_mrr")},
                            "server_answer_mean_ms": answer, "server_wait_mean_ms": wait})
                        print(f"[done] {stem} qps={m['qps']:.2f} p50={m['latency_p50_ms']:.0f} ms "
                              f"p99={m['latency_p99_ms']:.0f} ms mismatches={m['mismatches']}",
                              file=sys.stderr)
                        with open(rec.path("throughput.csv"), "w", newline="") as f:
                            w = csv.DictWriter(f, FIELDS)
                            w.writeheader()
                            w.writerows(rows)
            finally:
                server.stop()
