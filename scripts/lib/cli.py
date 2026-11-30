"""Command-line parser of driver.py and its build, plot, test and results commands."""

import argparse
import json
import sys

from . import baselines, core, microbench, paper, prepare, search
from .core import CommandError, run

FIGURES = {
    n: core.ROOT / "scripts" / "figures" / f"{script}.py"
    for n, script in [
        ("figure2", "fig2_roofline"),
        ("figure7", "fig7_end_to_end"),
        ("figure8", "fig8_cpu_threads"),
        ("figure9", "fig9_kernel_speedup"),
        ("figure10", "fig10_dpu_scaling"),
        ("figure11", "fig11_recall_breakdown"),
        ("figure12", "fig12_quality_latency"),
        ("tables", "tables"),
    ]
}

EXPERIMENTS = [
    ("search", search.add_arguments, search.run_search, "encrypted search end to end (client+server)"),
    (
        "pim-kernels",
        microbench.add_kernels_arguments,
        microbench.run_kernels,
        "PIM kernel Answer time across primes, DPU and tasklet counts",
    ),
    (
        "setup",
        prepare.add_setup_arguments,
        prepare.run_setup,
        "one-time setup cost per stage (index build, encryption, server load)",
    ),
    (
        "baselines",
        baselines.add_arguments,
        baselines.run_experiment,
        "Compass and HE-cluster (third_party/compass)",
    ),
    (
        "quality",
        prepare.add_quality_arguments,
        prepare.run_quality,
        "plaintext quality of the saved IVF indexes",
    ),
    (
        "roofline",
        microbench.add_roofline_arguments,
        microbench.run_roofline,
        "EMVP CPU phases, DRAM bandwidth and peak throughput (roofline)",
    ),
]


def run_tests(args):
    build_dir = core.ensure()
    tests = ["emvp/emvp_test", "search/chunked_correctness_test", "search/wire_codec_test"]
    if core.pim_available(build_dir):
        tests.append("emvp/rns_correctness_test")
    with core.start("test", {"tests": tests}) as rec:
        for t in tests:
            run([build_dir / t], log=rec.path("logs", t.split("/")[-1] + ".log"))
            print(f"[pass] {t}")


def cmd_build(args):
    print(f"[built] {core.ensure()}")


def cmd_plot(args):
    names = list(FIGURES) if args.figures == ["all"] else args.figures
    unknown = [n for n in names if n not in FIGURES]
    if unknown:
        raise SystemExit(f"unknown figure(s) {', '.join(unknown)}; choose from: {', '.join(FIGURES)}")
    for name in names:
        run([sys.executable, FIGURES[name], *args.extra])


def cmd_results(args):
    root = core.DATA
    names = (
        [args.experiment]
        if args.experiment
        else (sorted(p.name for p in root.iterdir() if p.is_dir()) if root.is_dir() else [])
    )
    for exp in names:
        print(f"{exp}/")
        for run_dir in sorted(p for p in (root / exp).iterdir() if p.is_dir() and not p.is_symlink()):
            manifest = run_dir / "manifest.json"
            status = json.loads(manifest.read_text()).get("status", "?") if manifest.exists() else "?"
            print(f"  {run_dir.name:40s} {status}")


def build_parser():
    parser = argparse.ArgumentParser(
        prog="driver.py",
        description="Build, run and plot IMPRESS experiments. Runs go to results/data/, plots "
        "to results/figures/. Arguments after a bare `--` go to the underlying script.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("build", help="build everything into build/").set_defaults(func=cmd_build)

    p = sub.add_parser("prepare", help="build IVF indexes and encrypted states in datasets/")
    prepare.add_arguments(p)
    p.set_defaults(func=prepare.run_prepare)

    run_sub = sub.add_parser("run", help="run an experiment").add_subparsers(dest="experiment", required=True)
    for name, add_arguments, func, help_text in EXPERIMENTS:
        p = run_sub.add_parser(name, help=help_text)
        add_arguments(p)
        p.set_defaults(func=func)

    p = sub.add_parser("paper", help="run every experiment behind the paper's figures and tables")
    paper.add_arguments(p)
    p.set_defaults(func=paper.run_paper)

    p = sub.add_parser("plot", help="draw the paper figures", description="Figures: " + ", ".join(FIGURES))
    p.add_argument("figures", nargs="+", help="figure names, or 'all'")
    p.set_defaults(func=cmd_plot)

    sub.add_parser("test", help="C++ correctness tests").set_defaults(func=run_tests)

    p = sub.add_parser("results", help="list result runs")
    p.add_argument("experiment", nargs="?")
    p.set_defaults(func=cmd_results)
    return parser


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    passthrough = []
    if "--" in argv:
        cut = argv.index("--")
        argv, passthrough = argv[:cut], argv[cut + 1 :]
    args = build_parser().parse_args(argv)
    args.extra = passthrough
    try:
        args.func(args)
    except CommandError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130
    return 0
