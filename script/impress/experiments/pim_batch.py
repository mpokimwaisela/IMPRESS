"""Multi-query PIM batch kernels (replaces run_pim_batch_bench.sh and
run_pim_batch_qps_bench.sh). Extra arguments after `--` go to pim_batch_bench."""
from .. import build, runs
from ..proc import run


def add_arguments(p):
    p.add_argument("--kernel", choices=["batch", "qps"], default="batch")
    p.add_argument("--batch-sizes", default="1,2,4,8,16")
    p.add_argument("--repetitions", type=int, default=None, help="default: 3 batch, 5 qps")
    p.add_argument("--db-gib", default="1")
    p.add_argument("--l-cols", default="16384")
    p.add_argument("--dpus", type=int, default=0)
    p.add_argument("--label")


def run_experiment(args):
    build_dir = build.ensure("bench", ["pim_batch_bench"])
    binary = build_dir / "emvp/pim_batch_bench"
    reps = args.repetitions or (5 if args.kernel == "qps" else 3)
    params = {k: v for k, v in vars(args).items() if k != "func"}
    with runs.start(f"pim-batch-{args.kernel}" if args.kernel == "qps" else "pim-batch",
                    params, args.label) as rec:
        rec.record_binary(binary)
        cmd = [binary] + (["--kernel", "qps"] if args.kernel == "qps" else []) + [
            "--batch-sizes", args.batch_sizes, "--repetitions", reps,
            "--db-gib", args.db_gib, "--l-cols", args.l_cols, "--dpus", args.dpus,
            "--out", rec.path("results.csv"), *args.extra]
        run(cmd, log=rec.path("logs", "pim_batch_bench.log"))
