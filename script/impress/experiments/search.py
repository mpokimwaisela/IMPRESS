"""End-to-end encrypted search (client + server).

Local mode (default) starts the server for each backend, uploads every dataset
once and runs one client search per (n_probe, repeat). Remote mode
(--host <ip> or --external-server) only drives the client; start the server on
the other machine with `impress.py serve`.

Outputs in the run folder:
  client.csv   one row per (backend, dataset, n_probe, repeat)
  server.csv   matching server-side averages (local mode only)
  logs/        raw client/server logs and per-search metrics JSON
"""
import csv
import json
import shutil
import statistics
import subprocess
import sys
import time

from .. import build, paths, runs
from ..datasets import DEFAULT_SEARCH, Dataset, default_query_cap
from ..proc import CommandError, int_list, parse_kv_line, run

PORT = 9091
CLIENT_FIELDS = ["backend", "build", "kernel", "dataset", "n_docs", "dim", "clusters", "n_probe", "repeat",
                 "num_queries", "total_avg_ms", "total_p95_ms", "query_prep_avg_ms",
                 "send_avg_ms", "recv_avg_ms", "decode_avg_ms", "ranking_avg_ms",
                 "mrr_at10", "recall_at10", "recall_exact",
                 "upload_bytes_avg", "download_bytes_avg", "prime"]
SERVER_FIELDS = ["backend", "build", "kernel", "dataset", "n_probe", "repeat", "samples", "avg_recv_ms",
                 "avg_answer_ms", "med_answer_ms", "avg_send_ms", "avg_total_ms", "prime"]
LOCAL_HOSTS = {"127.0.0.1", "localhost", "::1"}
# DPU kernels the server can run (build/<name>.bin): naive uint32 (any p),
# uint32 / uint16 Fermat (p = 65537), 3-byte (p <= 2^24), RNS with host or
# on-DPU CRT (any p).
PIM_KERNELS = ["dpu_gemv_fermat16", "dpu_gemv_fermat", "dpu_gemv", "dpu_gemv_p24",
               "dpu_gemv_rns", "dpu_gemv_rns_crt"]


def add_arguments(p):
    p.add_argument("--backend", choices=["cpu", "pim", "both"], default="both")
    p.add_argument("--datasets", default=",".join(DEFAULT_SEARCH),
                   help="comma-separated dataset names (default: all)")
    p.add_argument("--queries", type=int, default=None,
                   help="queries per dataset; 0 = all (default: 1000 for deep1b, all otherwise)")
    p.add_argument("--index", choices=["ogp", "ivf"], default="ogp",
                   help="ivf: the `prepare ivf` index (one query fetches a cluster "
                        "per chunk; --n-probe is ignored)")
    p.add_argument("--n-probe", default="1", help="probe counts, e.g. 1,2,4,8,16 (OGP)")
    p.add_argument("--prime", type=int, default=65537,
                   help="IVF: use the index (and state) tuned for this field prime")
    p.add_argument("--chunks", type=int, default=None,
                   help="IVF: use the `prepare ivf --chunks` index with this many chunks")
    p.add_argument("--repeats", type=int, default=1)
    p.add_argument("--k", type=int, default=10)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=PORT)
    p.add_argument("--external-server", action="store_true",
                   help="do not start a server; one is already listening on --host/--port")
    p.add_argument("--client-threads", type=int, default=32)
    p.add_argument("--server-threads", type=int, default=16,
                   help="server OpenMP threads (CPU Answer and PIM host side)")
    p.add_argument("--pim-dpus", type=int, default=0, help="0 = all available")
    _add_pim_kernel_arguments(p, several=True)
    p.add_argument("--build", choices=["default", "fflas"], default="default",
                   help="fflas: client and server built with the fflas-ffpack "
                        "MatVec (CPU baseline)")
    p.add_argument("--label", help="suffix for the run folder name")


def add_serve_arguments(p):
    p.add_argument("--backend", choices=["cpu", "pim"], required=True)
    p.add_argument("--port", type=int, default=PORT)
    p.add_argument("--bind", default="0.0.0.0")
    p.add_argument("--threads", type=int, default=32)
    p.add_argument("--pim-dpus", type=int, default=0)
    _add_pim_kernel_arguments(p)
    p.add_argument("--datasets", default="",
                   help="names for each upload, in order (labels server.csv rows)")
    p.add_argument("--exit-after", type=int, default=0,
                   help="exit after this many searches (0 = run until Ctrl-C)")


def _add_pim_kernel_arguments(p, several=False):
    if several:
        p.add_argument("--pim-kernel", default="dpu_gemv_fermat16", type=_kernel_list,
                       help="comma-separated DPU kernels, one server each: "
                            + ", ".join(PIM_KERNELS))
    else:
        p.add_argument("--pim-kernel", default="dpu_gemv_fermat16", choices=PIM_KERNELS,
                       help="DPU kernel (default: uint16 Fermat)")
    # DPU rank 2, slice 4, member 2 (logical 162 when all DPUs are allocated)
    # computes wrong results with register-blocked kernels on this machine (see
    # src/emvp/pim/BATCH_EXPERIMENT.md); its rows go elsewhere.
    p.add_argument("--pim-skip-dpus", default="2.4.2",
                   help="DPUs left unused: rank.slice.member or logical index "
                        "(default: the faulty DPU 2.4.2; '' = none)")


def _kernel_list(text):
    kernels = [k for k in text.replace(",", " ").split() if k]
    unknown = [k for k in kernels if k not in PIM_KERNELS]
    if unknown or not kernels:
        raise ValueError(f"unknown DPU kernel(s) {unknown}; choose from {PIM_KERNELS}")
    return kernels


def _server_cmd(build_dir, backend, port, bind, threads, pim_dpus, exit_after=0,
                pim_kernel="dpu_gemv_fermat16", pim_skip_dpus=""):
    cmd = [build_dir / "search/server", "--ip", bind, "--port", port,
           "--threads", threads, "--answer-backend", backend]
    if exit_after:
        cmd += ["--exit-after-searches", exit_after]
    if backend == "pim":
        cmd += ["--pim-dpus", pim_dpus,
                "--pim-binary", build.dpu_binary(build_dir, pim_kernel)]
        if pim_skip_dpus:
            cmd += ["--pim-skip-dpus", pim_skip_dpus]
    return [str(c) for c in cmd]


def _average(lines):
    """Average the server's `Search timing:` lines (plus the median Answer
    time, which ignores the first, cold query of a short run)."""
    rows = [parse_kv_line(l) for l in lines if l.startswith("Search timing:")]
    if not rows:
        return None
    n = len(rows)
    probes = {int(r.get("n_probe", 0)) for r in rows}
    return {"n_probe": probes.pop() if len(probes) == 1 else -1, "samples": n,
            **{f"avg_{k}_ms": sum(r.get(k, 0.0) for r in rows) / n
               for k in ("recv", "answer", "send", "total")},
            "med_answer_ms": statistics.median(r.get("answer", 0.0) for r in rows)}


class LocalServer:
    """Server subprocess whose log can be read incrementally per search."""

    def __init__(self, cmd, log_path):
        self.log_path = log_path
        self.log = open(log_path, "w")
        # Line-buffer the server's stdout so its log can be read per search.
        if shutil.which("stdbuf"):
            cmd = ["stdbuf", "-oL", "-eL", *cmd]
        print("$ " + " ".join(cmd), file=sys.stderr)
        self.proc = subprocess.Popen(cmd, stdout=self.log, stderr=subprocess.STDOUT)
        self.offset = 0
        deadline = time.time() + 120
        while "server listening" not in log_path.read_text():
            if self.proc.poll() is not None or time.time() > deadline:
                self.stop()
                raise CommandError(f"server did not start; see {log_path}\n"
                                   + log_path.read_text()[-3000:])
            time.sleep(0.2)

    def new_lines(self):
        self.log.flush()
        text = self.log_path.read_text()
        chunk, self.offset = text[self.offset:], len(text)
        return chunk.splitlines()

    def stop(self):
        if self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                self.proc.kill()
        self.log.close()


def _upload(client, ds_state, host, port, threads, log):
    # The server may still be loading a previous payload; retry like the old runner.
    for attempt in range(60):
        try:
            run([client, "--mode", "upload", "--host", host, "--port", port,
                 "--threads", threads, "--state", ds_state], log=log, quiet=True)
            return
        except CommandError:
            if attempt == 59:
                raise
            print(f"[retry] upload failed; waiting for server ({attempt + 1}/60)",
                  file=sys.stderr)
            time.sleep(2)


def run_search(args):
    backends = ["cpu", "pim"] if args.backend == "both" else [args.backend]
    names = [d for d in args.datasets.replace(",", " ").split() if d]
    probes = int_list(args.n_probe)
    local = not args.external_server and args.host in LOCAL_HOSTS
    build_dir = build.ensure(args.build, ["client", "server"])
    client = build_dir / "search/client"
    # One server per (backend, kernel); the CPU backend has no kernel.
    servers = [(b, k) for b in backends for k in (args.pim_kernel if b == "pim" else [""])]

    datasets = []
    for name in names:
        ds = Dataset(name)
        if args.index == "ivf":
            folder = ds.single_ivf(args.prime, args.chunks)
            state, payload = Dataset.ivf_state(folder)
            layout = dict(line.split() for line in (folder / "index.txt").read_text().splitlines())
            shards, n_docs, clusters = int(layout["clusters"]), int(layout["points"]), None
            ds_probes = [int(layout["chunks"])]
        else:
            clusters = ds.single_clusters()
            state, payload = ds.state_for(clusters)
            shards, n_docs = ds.clusters_header(clusters)
            ds_probes = probes
        ds.require(ds.corpus, ds.queries, ds.qrels, state, payload)
        cap = args.queries if args.queries is not None else default_query_cap(name)
        datasets.append((ds, clusters, state, shards, n_docs, cap, ds_probes))

    params = {k: v for k, v in vars(args).items() if k != "func"}
    with runs.start("search", params, args.label) as rec:
        rec.record_binary(client)
        if local:
            rec.record_binary(build_dir / "search/server")
        client_rows, server_rows = [], []
        for backend, kernel in servers:
            server = None
            label = f"{backend}-{kernel}" if kernel else backend
            ids = {"backend": backend, "build": args.build, "kernel": kernel,
                   "prime": args.prime if args.index == "ivf" else ""}
            if local:
                server = LocalServer(
                    _server_cmd(build_dir, backend, args.port, "127.0.0.1",
                                args.server_threads, args.pim_dpus,
                                pim_kernel=kernel or "dpu_gemv_fermat16",
                                pim_skip_dpus=args.pim_skip_dpus),
                    rec.path("logs", f"server_{label}.log"))
            try:
                for ds, clusters, state, shards, n_docs, cap, ds_probes in datasets:
                    tag = f"{label}_{ds.name}"
                    print(f"[upload] {tag}", file=sys.stderr)
                    _upload(client, state, args.host, args.port, args.client_threads,
                            rec.path("logs", f"{tag}_upload.log"))
                    if server:
                        server.new_lines()
                    for probe in ds_probes:
                        for rep in range(1, args.repeats + 1):
                            stem = f"{tag}_np{probe}_r{rep}"
                            metrics = rec.path("logs", f"{stem}.json")
                            ids_out = rec.path("logs", f"{stem}_ids.ibin")
                            cmd = [client, "--mode", "search", "--host", args.host,
                                   "--port", args.port, "--threads", args.client_threads,
                                   "--state", state, "--queries", ds.queries,
                                   "--qrels", ds.qrels, "--measure-recall",
                                   "--k", args.k, "--metrics-json", metrics,
                                   "--results-out", ids_out]
                            if clusters is not None:
                                cmd += ["--ogp-clusters", clusters, "--n-probe", probe]
                            if cap > 0:
                                cmd += ["--max-queries", cap]
                            print(f"[search] {stem} max_queries={cap or 'all'}",
                                  file=sys.stderr)
                            run(cmd, log=rec.path("logs", f"{stem}_client.log"), quiet=True)
                            m = json.loads(metrics.read_text())
                            client_rows.append({
                                **ids, "dataset": ds.name, "n_docs": n_docs,
                                "dim": m["dim"], "clusters": shards, "n_probe": probe,
                                "repeat": rep, "num_queries": m["num_queries"],
                                **{k: m[k] for k in CLIENT_FIELDS[10:17]},
                                "mrr_at10": m["mrr_at_k"], "recall_at10": m["recall_at_k"],
                                "recall_exact": _recall_exact(ids_out, ds.truth),
                                "upload_bytes_avg": m.get("upload_bytes_avg", ""),
                                "download_bytes_avg": m.get("download_bytes_avg", "")})
                            print(f"[done] {stem} total_avg_ms={m['total_avg_ms']:.2f} "
                                  f"mrr={m['mrr_at_k']:.4f}", file=sys.stderr)
                            if server:
                                avg = _average(server.new_lines())
                                if avg:
                                    server_rows.append({**ids, "dataset": ds.name,
                                                        "repeat": rep, **avg})
                            _write_csv(rec.path("client.csv"), CLIENT_FIELDS, client_rows)
                            if server_rows:
                                _write_csv(rec.path("server.csv"), SERVER_FIELDS, server_rows)
            finally:
                if server:
                    server.stop()


def _recall_exact(ids_path, truth_path):
    """Overlap of the client's top-10 with the exhaustive top-10 (from
    `prepare ivf`); empty when the dataset has no truth file."""
    if not truth_path.is_file():
        return ""
    import numpy as np

    def load(path):
        n, d = np.fromfile(path, dtype=np.int32, count=2)
        return np.fromfile(path, dtype=np.int32, offset=8).reshape(n, d)

    ids, truth = load(ids_path), load(truth_path)
    n = min(len(ids), len(truth))
    return float(np.mean([len(set(ids[q, :10]) & set(truth[q, :10])) / 10
                          for q in range(n)]))


def _write_csv(path, fields, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.7g}" if isinstance(v, float) else v)
                        for k, v in r.items() if k in fields})


def serve(args):
    """Run a server in the foreground (for a remote client); writes server.csv on exit."""
    build_dir = build.ensure("default", ["server"])
    names = [d for d in args.datasets.replace(",", " ").split() if d]
    params = {k: v for k, v in vars(args).items() if k != "func"}
    with runs.start("serve", params) as rec:
        rec.record_binary(build_dir / "search/server")
        log = rec.path("server.log")
        try:
            run(_server_cmd(build_dir, args.backend, args.port, args.bind, args.threads,
                            args.pim_dpus, args.exit_after, args.pim_kernel,
                            args.pim_skip_dpus), log=log)
        except KeyboardInterrupt:
            pass
        rows, segment = [], []
        seg_index = 0

        def flush():
            avg = _average(segment)
            if avg:
                label = names[seg_index - 1] if 0 < seg_index <= len(names) \
                    else f"dataset{seg_index}"
                rows.append({"backend": args.backend, "dataset": label, "repeat": 1, **avg})

        for line in log.read_text().splitlines():
            if line.startswith("Payload matrix received successfully"):
                flush()
                segment, seg_index = [], seg_index + 1
            elif line.startswith("Search timing:"):
                if segment and parse_kv_line(segment[-1]).get("n_probe") != \
                        parse_kv_line(line).get("n_probe"):
                    flush()
                    segment = []
                segment.append(line)
        flush()
        _write_csv(rec.path("server.csv"), SERVER_FIELDS, rows)
