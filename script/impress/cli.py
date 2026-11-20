"""Command-line interface: build, prepare, run, serve, plot, test, results."""
import argparse
import json
import sys

from . import build, paths
from .experiments import (baselines, pim_kernels, prepare, quality, roofline,
                          search, setup_cost, tests, throughput)
from .proc import CommandError, run

SCRIPT_DIR = paths.ROOT / "script"

# Paper figures: name -> script under script/. Plots and tables
# (script/plots/) write to benchmarks/plots/; concept diagrams
# (script/figures/, no data) write to benchmarks/figures/.
FIGURES = {
    # Performance plots; each reads its experiment's newest labelled runs
    # (see the script's docstring).
    "kernel-speedup": "plots/kernel_speedup.py",            # run search (emvp-comp-q10*, e2e-p65537-*) + pim-kernels --label primes --cpu
    "end-to-end": "plots/end_to_end.py",                    # run search (e2e-p<prime>*)
    "dpu-tasklet-scaling": "plots/dpu_tasklet_scaling.py",  # run pim-kernels --label dpus / tasklets
    "cpu-thread-scaling": "plots/cpu_thread_scaling.py",    # run search (cputhreads-t<N>)
    "throughput": "plots/throughput.py",                    # run throughput (DEEP1B-10M)
    "setup-table": "plots/setup_table.py",                  # table: run setup
    "quality-latency": "plots/quality_latency.py",          # run quality + search (qsweep-*) + baselines
    "recall-breakdown": "plots/recall_breakdown.py",        # run quality --label paper
    "summary-table": "plots/summary_table.py",              # table: quality + search (qsweep-*) + baselines
    "roofline": "plots/roofline.py",                        # run roofline (data in results/old_data/)
    # Concept diagrams (no data); script/figures/to_drawio.py exports them to draw.io.
    "ann-overview": "figures/ann_overview.py",
    "pim-architecture": "figures/pim_architecture.py",
    "bin-layout": "figures/bin_layout.py",
    "encrypted-bin-layout": "figures/encrypted_bin_layout.py",
    "impress-workflow": "figures/impress_workflow.py",
    "pim-scoring": "figures/pim_scoring.py",
}


def cmd_build(args):
    for variant in args.variants or ["default"]:
        build.ensure(variant)
        print(f"[built] {variant}")


def cmd_plot(args):
    names = list(FIGURES) if args.figures == ["all"] else args.figures
    unknown = [n for n in names if n not in FIGURES]
    if unknown:
        raise SystemExit(f"unknown figure(s) {', '.join(unknown)}; "
                         f"choose from: {', '.join(FIGURES)}")
    for name in names:
        run([sys.executable, SCRIPT_DIR / FIGURES[name], *args.extra])


def cmd_results(args):
    root = paths.RESULTS
    experiments = [args.experiment] if args.experiment else \
        sorted(p.name for p in root.iterdir() if p.is_dir()) if root.is_dir() else []
    for exp in experiments:
        folder = root / exp
        latest = (folder / "latest").resolve().name if (folder / "latest").exists() else None
        print(f"{exp}/")
        for run_dir in sorted(p for p in folder.iterdir() if p.is_dir() and not p.is_symlink()):
            manifest = run_dir / "manifest.json"
            status = json.loads(manifest.read_text()).get("status", "?") \
                if manifest.exists() else "legacy"
            mark = "  <- latest" if run_dir.name == latest else ""
            print(f"  {run_dir.name:40s} {status}{mark}")


def build_parser():
    parser = argparse.ArgumentParser(
        prog="impress.py",
        description="Build, run and plot IMPRESS experiments. Results go to "
                    "benchmarks/results/<experiment>/<run>/ with a manifest.json; "
                    "plots go to benchmarks/plots/, diagrams to benchmarks/figures/. "
                    "Arguments after a bare `--` "
                    "are passed to the underlying script/binary.")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("build", help="build a CMake variant")
    p.add_argument("variants", nargs="*",
                   help="default | bench | fflas (default: default)")
    p.set_defaults(func=cmd_build)

    p = sub.add_parser("prepare", help="build IVF indexes and encrypted states in datasets/",
                       description=prepare.__doc__,
                       formatter_class=argparse.RawDescriptionHelpFormatter)
    prepare.add_arguments(p)
    p.set_defaults(func=prepare.run_prepare)

    run_p = sub.add_parser("run", help="run an experiment")
    run_sub = run_p.add_subparsers(dest="experiment", required=True)
    p = run_sub.add_parser("search", help="encrypted search end to end (client+server)",
                           description=search.__doc__,
                           formatter_class=argparse.RawDescriptionHelpFormatter)
    search.add_arguments(p)
    p.set_defaults(func=search.run_search)
    p = run_sub.add_parser("pim-kernels",
                           help="PIM kernel Answer time across primes, DPU and tasklet counts",
                           description=pim_kernels.__doc__,
                           formatter_class=argparse.RawDescriptionHelpFormatter)
    pim_kernels.add_arguments(p)
    p.set_defaults(func=pim_kernels.run_experiment)
    p = run_sub.add_parser("throughput",
                           help="queries/s under concurrent queries, IMPRESS on CPU and PIM",
                           description=throughput.__doc__,
                           formatter_class=argparse.RawDescriptionHelpFormatter)
    throughput.add_arguments(p)
    p.set_defaults(func=throughput.run_throughput)
    p = run_sub.add_parser("setup", help="one-time setup cost per stage (index build, "
                                         "encryption, server load)",
                           description=setup_cost.__doc__,
                           formatter_class=argparse.RawDescriptionHelpFormatter)
    setup_cost.add_arguments(p)
    p.set_defaults(func=setup_cost.run_setup)
    p = run_sub.add_parser("baselines", help="Compass and HE-cluster (third_party/compass)",
                           description=baselines.__doc__,
                           formatter_class=argparse.RawDescriptionHelpFormatter)
    baselines.add_arguments(p)
    p.set_defaults(func=baselines.run_experiment)
    p = run_sub.add_parser("quality", help="plaintext quality of the saved IVF indexes",
                           description=quality.__doc__,
                           formatter_class=argparse.RawDescriptionHelpFormatter)
    quality.add_arguments(p)
    p.set_defaults(func=quality.run_experiment)
    p = run_sub.add_parser("roofline",
                           help="EMVP CPU phases, DRAM bandwidth and peak throughput (roofline)",
                           description=roofline.__doc__,
                           formatter_class=argparse.RawDescriptionHelpFormatter)
    roofline.add_arguments(p)
    p.set_defaults(func=roofline.run_experiment)

    p = sub.add_parser("serve", help="run a search server for a remote `run search --host`")
    search.add_serve_arguments(p)
    p.set_defaults(func=search.serve)

    p = sub.add_parser("plot", help="draw the paper figures",
                       description="Figures: " + ", ".join(FIGURES))
    p.add_argument("figures", nargs="+", help="figure names, or 'all'")
    p.set_defaults(func=cmd_plot)

    p = sub.add_parser("test", help="C++ correctness tests")
    p.set_defaults(func=tests.run_tests)

    p = sub.add_parser("results", help="list result runs")
    p.add_argument("experiment", nargs="?")
    p.set_defaults(func=cmd_results)
    return parser


def main(argv=None):
    # Everything after a bare `--` is passed through to the figure script.
    argv = list(sys.argv[1:] if argv is None else argv)
    passthrough = []
    if "--" in argv:
        cut = argv.index("--")
        argv, passthrough = argv[:cut], argv[cut + 1:]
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
