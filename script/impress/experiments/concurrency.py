"""Concurrent EMVP Answer throughput on CPU and PIM across database sizes.

Replaces run_emvp_concurrency_bench.sh, run_pim_concurrency_bench.sh and
run_emvp_db_scaling.sh (they ran the same two benchmarks with different
defaults). Outputs cpu/db_<G>_gib.json (Google Benchmark) and
pim/db_<G>_gib.csv (pim_concurrency_bench) per database size.
"""
from .. import build, runs
from ..proc import numa_prefix, run
from .gbench import run_gbench


def add_arguments(p):
    p.add_argument("--components", default="cpu,pim")
    p.add_argument("--db-gibs", default="1,5,10,15,20")
    p.add_argument("--concurrency", default="1,2,4,8,16,32,64")
    p.add_argument("--l-cols", default="16384")
    p.add_argument("--cpu-threads-per-query", default="1")
    p.add_argument("--cpu-min-time", default="0.5s")
    p.add_argument("--cpu-repetitions", type=int, default=3)
    p.add_argument("--pim-mode", default="both", choices=["serialized", "pipelined", "both"])
    p.add_argument("--pim-requests", type=int, default=64)
    p.add_argument("--pim-repetitions", type=int, default=3)
    p.add_argument("--pim-dpus", type=int, default=0)
    p.add_argument("--label")


def run_experiment(args):
    components = args.components.split(",")
    targets = (["slsn_mvp_bench"] if "cpu" in components else []) + \
              (["pim_concurrency_bench"] if "pim" in components else [])
    build_dir = build.ensure("bench", targets)
    prefix = numa_prefix()
    params = {k: v for k, v in vars(args).items() if k != "func"}
    params["numa_policy"] = "interleave-all" if prefix else "default"
    with runs.start("concurrency", params, args.label) as rec:
        for t in targets:
            rec.record_binary(build_dir / "emvp" / t)
        for gib in args.db_gibs.split(","):
            if "cpu" in components:
                run_gbench(build_dir / "emvp/slsn_mvp_bench", "^BM_ConcurrentAnswer",
                           rec.path("cpu", f"db_{gib}_gib.json"),
                           repetitions=args.cpu_repetitions, min_time=args.cpu_min_time,
                           prefix=prefix, log=rec.path("logs", f"cpu_db_{gib}.log"),
                           env={"EMVP_BENCH_CONCURRENCY": args.concurrency,
                                "EMVP_BENCH_THREADS_PER_QUERY": args.cpu_threads_per_query,
                                "EMVP_BENCH_SCALE_DB_GIB": gib,
                                "EMVP_BENCH_DB_L": args.l_cols, "OMP_DYNAMIC": "FALSE"})
            if "pim" in components:
                run([*prefix, build_dir / "emvp/pim_concurrency_bench",
                     "--mode", args.pim_mode, "--concurrency", args.concurrency,
                     "--requests", args.pim_requests, "--repetitions", args.pim_repetitions,
                     "--db-gib", gib, "--l-cols", args.l_cols, "--dpus", args.pim_dpus,
                     "--dpu-binary", build.dpu_binary(build_dir),
                     "--out", rec.path("pim", f"db_{gib}_gib.csv")],
                    env={"OMP_DYNAMIC": "FALSE", "OMP_NUM_THREADS": "1"},
                    log=rec.path("logs", f"pim_db_{gib}.log"))
