import csv

from .. import build, runs
from ..proc import int_list, parse_kv_line, run


def add_arguments(p):
    p.add_argument("--threads", default="16,32",
                   help="OpenMP thread counts (16 = the search server's default)")
    p.add_argument("--sizes", default="1,5,10", help="database sizes in GiB")
    p.add_argument("--rows", type=int, default=97657, help="matrix rows m")
    p.add_argument("--queries", type=int, default=10)
    p.add_argument("--mib", type=int, default=6144, help="bandwidth array size (MiB)")
    p.add_argument("--cache-mib", type=int, default=16,
                   help="cache-bandwidth array size (MiB), about the control's footprint")
    p.add_argument("--control-rows", type=int, default=1200,
                   help="rows of the in-cache control (0 = skip it)")
    p.add_argument("--control-queries", type=int, default=2000)
    p.add_argument("--socket-cores", type=int, default=16,
                   help="cores per socket: thread counts up to this stay on socket 0")
    p.add_argument("--label")


def run_experiment(args):
    build_dir = build.ensure("default", ["emvp_roofline"])
    binary = build_dir / "emvp/emvp_roofline"
    params = {k: v for k, v in vars(args).items() if k != "func"}
    rows, control = [], []
    with runs.start("roofline", params, args.label) as rec:
        rec.record_binary(binary)
        for threads in int_list(args.threads):
            env = {"OMP_NUM_THREADS": str(threads), "OMP_PROC_BIND": "close",
                   "OMP_PLACES": "cores"}
            numa = (["numactl", "--cpunodebind=0", "--membind=0"]
                    if threads <= args.socket_cores else ["numactl", "--interleave=all"])

            def measure(tag, *cmd):
                log = rec.path("logs", f"t{threads}_{tag}.log")
                run([*numa, binary, *cmd], env=env, log=log)
                line = next(l for l in log.read_text().splitlines()
                            if l.startswith(cmd[0] + " "))
                return parse_kv_line(line)

            bw = measure("bandwidth", "bandwidth", "--mib", args.mib,
                         "--cache-mib", args.cache_mib)
            peak = measure("peak", "peak", "--seconds", 3)
            first = None
            for gib in int_list(args.sizes):
                e = measure(f"emvp_{gib}gib", "emvp", "--gib", gib, "--rows", args.rows,
                            "--queries", args.queries)
                rows.append({
                    "size_gib": gib, "query_encrypt_ms": e["encrypt_ms"],
                    "emvp_ms": e["answer_ms"], "decrypt_ms": e["decrypt_ms"],
                    **{k: int(e[k]) for k in ("m", "l", "n", "s", "b")},
                    "threads": threads, "b_dram_gbs": bw["read_gbs"],
                    "b_triad_gbs": bw["triad_gbs"], "b_cache_gbs": bw["cache_gbs"],
                    "p_peak_gops": peak["gops"]})
                first = first or e
                _write(rec.path("roofline.csv"), rows)
            if args.control_rows and first:
                c = measure("emvp_cache", "emvp", "--cols", int(first["l"]),
                            "--rows", args.control_rows, "--queries", args.control_queries)
                for case, r in (("dram", first), ("cache", c)):
                    control.append({
                        "threads": threads, "case": case, "m": int(r["m"]), "n": int(r["n"]),
                        "encoded_mib": r["encoded_mib"], "answer_ms": r["answer_ms"],
                        "answer_gbs": r["answer_gbs"], "answer_gops": r["answer_gops"],
                        "b_dram_gbs": bw["read_gbs"], "b_cache_gbs": bw["cache_gbs"],
                        "p_peak_gops": peak["gops"]})
                _write(rec.path("control.csv"), control)


def _write(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
