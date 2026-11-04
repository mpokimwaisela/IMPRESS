"""EMVP Answer time on the CPU at 1-64 OpenMP threads vs PIM (all DPUs).

Runs slsn_mvp_bench's BM_AnswerDbPreset once per thread count
(OMP_NUM_THREADS) and BM_PimAnswerDbPreset{,Rns} once, on the same synthetic
encoded databases. Outputs cpu_t<N>.json per thread count and pim.json; plot
with `impress.py plot cpu-threads-vs-pim`.
"""
from .. import build, runs
from ..proc import int_list, numa_prefix
from .gbench import run_gbench


def add_arguments(p):
    p.add_argument("--db-gibs", default="1,5,10", help="plaintext database sizes (GiB)")
    p.add_argument("--threads", default="1,2,4,8,16,32,64",
                   help="CPU OpenMP thread counts (above the core count = SMT)")
    p.add_argument("--pim-kernels", default="fermat,rns", help="fermat and/or rns")
    p.add_argument("--dpus", type=int, default=0, help="0 = all available DPUs")
    p.add_argument("--repetitions", type=int, default=3)
    p.add_argument("--min-time", default="0.5s")
    p.add_argument("--label")


def run_experiment(args):
    build_dir = build.ensure("bench", ["slsn_mvp_bench"])
    binary = build_dir / "emvp/slsn_mvp_bench"
    prefix = numa_prefix()
    env = {"EMVP_BENCH_DB_GIBS": args.db_gibs, "EMVP_BENCH_SIZE_DPUS": str(args.dpus),
           "OMP_DYNAMIC": "FALSE", "OMP_PROC_BIND": "spread", "OMP_PLACES": "cores"}
    params = {k: v for k, v in vars(args).items() if k != "func"}
    params["numa_policy"] = "interleave-all" if prefix else "default"
    with runs.start("cpu-threads", params, args.label) as rec:
        rec.record_binary(binary)
        for threads in int_list(args.threads):
            run_gbench(binary, "^BM_AnswerDbPreset/", rec.path(f"cpu_t{threads}.json"),
                       repetitions=args.repetitions, min_time=args.min_time, prefix=prefix,
                       env={**env, "OMP_NUM_THREADS": str(threads)},
                       log=rec.path("logs", f"cpu_t{threads}.log"))
        kernels = {"fermat": "", "rns": "Rns"}
        suffixes = "|".join(kernels[k] for k in args.pim_kernels.split(","))
        run_gbench(binary, f"^BM_PimAnswerDbPreset({suffixes})/", rec.path("pim.json"),
                   repetitions=args.repetitions, min_time=args.min_time, prefix=prefix,
                   env={**env, "OMP_NUM_THREADS": "32"}, log=rec.path("logs", "pim.log"))
