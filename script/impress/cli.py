"""Command-line interface: build, prepare, run, serve, plot, test, results."""
import argparse
import json
import sys

from . import build, paths, runs
from .experiments import (approximation, concurrency, pim_batch, pim_eval, prepare,
                          search, tests)
from .proc import CommandError, run

PLOTS_DIR = paths.ROOT / "script" / "plots"

EXPERIMENTS = {
    "search": (search, search.run_search, "encrypted search end to end (client+server)"),
    "pim-eval": (pim_eval, pim_eval.run_experiment, "PIM DPU/tasklet scaling + prime sweep"),
    "concurrency": (concurrency, concurrency.run_experiment,
                    "concurrent Answer QPS on CPU/PIM across DB sizes"),
    "approximation": (approximation, approximation.run_experiment,
                      "routing/quantization ablation + RNS equivalence"),
    "pim-batch": (pim_batch, pim_batch.run_experiment, "multi-query PIM batch kernels"),
}


def _figures():
    """figure name -> (script, experiment it reads or None, args builder)."""
    def run_dir(exp):
        return lambda a: runs.resolve(exp, a.run)

    return {
        "pim-eval": ("pim_evaluation.py", "pim-eval",
                     lambda a: ["--results-dir", run_dir("pim-eval")(a),
                                "--output-dir", paths.PLOTS / "pim"]),
        "db-scaling": ("emvp_db_scaling.py", "concurrency",
                       lambda a: ["--input-dir", run_dir("concurrency")(a)]),
        "concurrency": ("emvp_concurrency_comparison.py", "concurrency",
                        lambda a: ["--cpu", run_dir("concurrency")(a) / "cpu/db_1_gib.json",
                                   "--pim", run_dir("concurrency")(a) / "pim/db_1_gib.csv"]),
        "pim-batch-cpu": ("pim_batch_cpu.py", "concurrency",
                          lambda a: ["--cpu-json",
                                     run_dir("concurrency")(a) / "cpu/db_1_gib.json"]),
        "approximation": ("approximation_ablation.py", "approximation",
                          lambda a: [p for p in sorted(run_dir("approximation")(a).glob("*.csv"))
                                     if p.name != "rns_equivalence.csv"]
                          + ["--operating-probe", "1"]),
        "ms-marco-mrr-latency": ("ms_marco_mrr_latency.py", "search",
                                 lambda a: ["--latency", run_dir("search")(a) / "client.csv"]),
        # Figures from the earlier paper data in benchmarks/results/old_data.
        "comp-gpu": ("comp_gpu.py", None, lambda a: []),
        "emvp-comp": ("emvp_comp.py", None, lambda a: []),
        "latency-vs-docs": ("latency_vs_docs.py", None, lambda a: []),
        "mrr-vs-latency": ("mrr_vs_latency.py", None, lambda a: []),
        "roofline": ("roofline.py", None, lambda a: []),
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
    figures = _figures()
    names = list(figures) if args.figures == ["all"] else args.figures
    unknown = [n for n in names if n not in figures]
    if unknown:
        raise SystemExit(f"unknown figure(s) {', '.join(unknown)}; "
                         f"choose from: {', '.join(figures)}")
    if args.run != "latest" and len(names) > 1:
        raise SystemExit("--run applies to a single figure")
    failed = []
    for name in names:
        script, _, builder = figures[name]
        try:
            run([sys.executable, PLOTS_DIR / script, *builder(args), *args.extra])
        except (CommandError, SystemExit) as e:
            print(f"[plot failed] {name}: {str(e).splitlines()[0]}", file=sys.stderr)
            failed.append(name)
    if failed:
        raise CommandError(f"{len(failed)} figure(s) failed: {', '.join(failed)}")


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
    for name, (module, fn, help_text) in EXPERIMENTS.items():
        p = run_sub.add_parser(name, help=help_text, description=module.__doc__,
                               formatter_class=argparse.RawDescriptionHelpFormatter)
        module.add_arguments(p)
        p.set_defaults(func=fn)

    p = sub.add_parser("serve", help="run a search server for a remote `run search --host`")
    search.add_serve_arguments(p)
    p.set_defaults(func=search.serve)

    p = sub.add_parser("plot", help="draw figures from results",
                       description="Figures: " + ", ".join(_figures()))
    p.add_argument("figures", nargs="+", help="figure names, or 'all'")
    p.add_argument("--run", default="latest",
                   help="run id or folder of the experiment to plot (default: latest)")
    p.set_defaults(func=cmd_plot)

    p = sub.add_parser("test", help="correctness suites")
    tests.add_arguments(p)
    p.set_defaults(func=tests.run_tests)

    p = sub.add_parser("results", help="list result runs")
    p.add_argument("experiment", nargs="?")
    p.set_defaults(func=cmd_results)
    return parser


def main(argv=None):
    # Everything after a bare `--` is passed through untouched (to the figure
    # script for `plot`, to pim_batch_bench for `run pim-batch`).
    argv = list(sys.argv[1:] if argv is None else argv)
    passthrough = []
    if "--" in argv:
        cut = argv.index("--")
        argv, passthrough = argv[:cut], argv[cut + 1:]
    args = build_parser().parse_args(argv)
    args.extra = list(getattr(args, "extra", None) or []) + passthrough
    try:
        args.func(args)
    except CommandError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130
    return 0
