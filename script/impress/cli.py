"""Command-line interface: build, prepare, run, serve, plot, test, results."""
import argparse
import json
import sys

from . import build, paths
from .experiments import cpu_threads, pim_eval, prepare, search, tests
from .proc import CommandError, run

PLOTS_DIR = paths.ROOT / "script" / "plots"

# Paper figures: name -> script in script/plots/. They read the paper data in
# benchmarks/results/old_data/ and write to benchmarks/plots/.
FIGURES = {
    "roofline": "roofline.py",
    "speedup-breakdown": "speedup_breakdown.py",
    "emvp-comp": "emvp_comp.py",
    "mrr-vs-latency": "mrr_vs_latency.py",
    # Reads the latest `run pim-eval` (benchmarks/results/pim-eval/latest).
    "dpu-tasklet-scaling": "pim_evaluation.py",
    # Reads the latest `run cpu-threads`.
    "cpu-threads-vs-pim": "cpu_threads_vs_pim.py",
}


def cmd_build(args):
    for variant in args.variants or ["default"]:
        if variant == "gp-ann":
            build.ensure("gp-ann-l2")
            build.ensure("gp-ann-mips")
        else:
            build.ensure(variant)
        print(f"[built] {variant}")


def cmd_plot(args):
    names = list(FIGURES) if args.figures == ["all"] else args.figures
    unknown = [n for n in names if n not in FIGURES]
    if unknown:
        raise SystemExit(f"unknown figure(s) {', '.join(unknown)}; "
                         f"choose from: {', '.join(FIGURES)}")
    for name in names:
        run([sys.executable, PLOTS_DIR / FIGURES[name], *args.extra])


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
                    "figures go to benchmarks/plots/. Arguments after a bare `--` "
                    "are passed to the underlying script/binary.")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("build", help="build a CMake variant")
    p.add_argument("variants", nargs="*",
                   help="default | bench | fflas | gp-ann (default: default)")
    p.set_defaults(func=cmd_build)

    p = sub.add_parser("prepare", help="build OGP indexes / encrypted states in datasets/")
    prepare.add_arguments(p)
    p.set_defaults(func=prepare.run_prepare)

    run_p = sub.add_parser("run", help="run an experiment")
    run_sub = run_p.add_subparsers(dest="experiment", required=True)
    p = run_sub.add_parser("search", help="encrypted search end to end (client+server)",
                           description=search.__doc__,
                           formatter_class=argparse.RawDescriptionHelpFormatter)
    search.add_arguments(p)
    p.set_defaults(func=search.run_search)
    p = run_sub.add_parser("pim-eval", help="PIM DPU and tasklet scaling",
                           description=pim_eval.__doc__)
    pim_eval.add_arguments(p)
    p.set_defaults(func=pim_eval.run_experiment)
    p = run_sub.add_parser("cpu-threads", help="CPU Answer at 1-64 threads vs PIM",
                           description=cpu_threads.__doc__,
                           formatter_class=argparse.RawDescriptionHelpFormatter)
    cpu_threads.add_arguments(p)
    p.set_defaults(func=cpu_threads.run_experiment)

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
