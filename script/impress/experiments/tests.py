"""Correctness suites (replaces test_pim_batch.sh and test_pim_batch_qps.sh,
and runs the C++ correctness tests)."""
from .. import build, runs
from ..proc import run

SUITES = ["core", "pim-batch", "pim-batch-qps"]


def add_arguments(p):
    p.add_argument("suites", nargs="*", help=f"any of {', '.join(SUITES)} (default: core)")
    p.add_argument("--dpus", type=int, default=64, help="DPUs for pim-batch-qps")
    p.add_argument("--timeout", type=int, default=120, help="seconds per pim-batch-qps case")


def _core(rec):
    build_dir = build.ensure("default")
    tests = ["emvp/emvp_test", "search/chunked_correctness_test"]
    if build.pim_available(build_dir):
        tests.append("emvp/rns_correctness_test")
    for t in tests:
        run([build_dir / t], log=rec.path("logs", t.split("/")[-1] + ".log"))


def _pim_batch(rec):
    bench = build.ensure("bench", ["pim_batch_bench"]) / "emvp/pim_batch_bench"
    out = rec.path("pim-batch")
    out.mkdir(exist_ok=True)
    # Unroll tails, DMA padding, chunk boundaries, random fast path and p-1 guards.
    for cols in (1, 7, 8, 9, 255, 256, 257, 385, 512, 1025):
        for mode in ("random", "edges"):
            run([bench, "--dpus", 4, "--rows", 79, "--blocks", 3, "--block-cols", cols,
                 "--batch-sizes", "1,2,3,7,16", "--repetitions", 2, "--cpu-check",
                 "--memory-check", "--out", out / f"cols{cols}_{mode}.csv",
                 *(["--edge-values"] if mode == "edges" else [])], quiet=True)
    # Every runtime batch size, odd final query, multiple output tiles, idle DPUs.
    for name, extra in [
            ("all_batches", ["--dpus", 4, "--rows", 79, "--block-cols", 385,
                             "--batch-sizes", "1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16"]),
            ("multiple_tiles", ["--dpus", 4, "--rows", 2051, "--block-cols", 257,
                                "--batch-sizes", "1,2,3,16", "--edge-values"]),
            ("idle_dpus", ["--dpus", 8, "--rows", 5, "--block-cols", 9,
                           "--batch-sizes", "1,2,3,16", "--edge-values"])]:
        run([bench, "--blocks", 3, "--repetitions", 2, "--cpu-check", *extra,
             "--out", out / f"{name}.csv"], quiet=True)


def _pim_batch_qps(rec, dpus, timeout):
    bench = build.ensure("bench", ["pim_batch_bench"]) / "emvp/pim_batch_bench"
    out = rec.path("pim-batch-qps")
    out.mkdir(exist_ok=True)

    def case(name, *extra):
        run([bench, "--kernel", "qps", "--dpus", dpus, "--cpu-check", "--repetitions", 2,
             "--out", out / f"{name}.csv", *extra], quiet=True, timeout=timeout)

    rows = dpus * 33 + 3  # every tasklet has work, including logical DPU 34
    for cols in (1, 2, 3, 7, 8, 9, 127, 128, 129, 255, 256, 257, 385, 512, 1025):
        for mode in ("random", "edges"):
            case(f"cols{cols}_{mode}", "--rows", rows, "--blocks", 3, "--block-cols", cols,
                 "--batch-sizes", "1,2,3,4,5,7,8,15,16", "--memory-check",
                 *(["--edge-values"] if mode == "edges" else []))
    case("all_batches", "--rows", rows, "--blocks", 3, "--block-cols", 385,
         "--batch-sizes", "1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16")
    # More than one output tile per tasklet, odd final row and block boundaries.
    case("multiple_tiles", "--rows", dpus * 800 + 1, "--blocks", 2, "--block-cols", 129,
         "--batch-sizes", "1,2,3,4,7,16", "--edge-values")
    case("idle_dpus", "--rows", 5, "--blocks", 3, "--block-cols", 9,
         "--batch-sizes", "1,2,3,4,7,16", "--edge-values")
    case("original_failure", "--rows", dpus * 33, "--blocks", 1, "--block-cols", 385,
         "--replicate-row", 0, "--batch-sizes", "1,2,3,4,8,16")


def run_tests(args):
    suites = args.suites or ["core"]
    unknown = set(suites) - set(SUITES)
    if unknown:
        raise SystemExit(f"unknown test suite(s): {', '.join(sorted(unknown))}")
    params = {k: v for k, v in vars(args).items() if k != "func"}
    with runs.start("test", params) as rec:
        for suite in suites:
            print(f"[test] {suite}")
            if suite == "core":
                _core(rec)
            elif suite == "pim-batch":
                _pim_batch(rec)
            else:
                _pim_batch_qps(rec, args.dpus, args.timeout)
            print(f"[pass] {suite}")
