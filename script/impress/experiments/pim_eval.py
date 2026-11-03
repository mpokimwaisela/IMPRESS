"""PIM DPU and tasklet scaling from slsn_mvp_bench. Outputs scaling.json and
tasklet.json; plot with `impress.py plot dpu-tasklet-scaling`."""
from .. import build, runs
from .gbench import run_gbench

GROUPS = {
    "scaling": ("BM_PimAnswerDpusScale.*", "scaling.json"),
    "tasklet": ("BM_PimTaskletScale.*", "tasklet.json"),
}


def add_arguments(p):
    p.add_argument("--groups", default="scaling,tasklet")
    p.add_argument("--db-gib", default="1", help="database size for DPU scaling")
    p.add_argument("--dpu-counts", default="64,128,256,509")
    p.add_argument("--tasklets", default="1,2,4,8,12,16")
    p.add_argument("--repetitions", type=int, default=3)
    p.add_argument("--min-time", default="0.05s")
    p.add_argument("--label")


def run_experiment(args):
    build_dir = build.ensure("bench", ["slsn_mvp_bench"])
    binary = build_dir / "emvp/slsn_mvp_bench"
    env = {"EMVP_BENCH_SCALE_DB_GIB": args.db_gib,
           "EMVP_BENCH_DPU_COUNTS": args.dpu_counts,
           "EMVP_BENCH_TASKLET_COUNTS": args.tasklets}
    params = {k: v for k, v in vars(args).items() if k != "func"}
    with runs.start("pim-eval", params, args.label) as rec:
        rec.record_binary(binary)
        for group in args.groups.split(","):
            filt, out = GROUPS[group]
            run_gbench(binary, filt, rec.path(out), repetitions=args.repetitions,
                       min_time=args.min_time, env=env, log=rec.path("logs", f"{group}.log"))
