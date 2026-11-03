"""Routing/quantization approximation ablation (replaces
run_approximation_ablation.sh). Outputs <dataset>.csv per dataset plus
rns_equivalence.csv; plot with `impress.py plot approximation`."""
from .. import build, paths, runs
from ..proc import run

# label, dataset dir, gp prefix, requested k, router metric, default max queries
DATASETS = [
    ("DEEP1B-10M", "deep1b-10M", "deep", 488, "l2", 1000),
    ("MS MARCO", "ms_marco", "msmarco", 122, "ip", 0),
    ("TripClick", "tripclick", "tripclick", 61, "ip", 0),
]


def add_arguments(p):
    p.add_argument("--datasets", default="deep1b-10M,ms_marco,tripclick")
    p.add_argument("--queries", type=int, default=None,
                   help="max queries for every dataset (default: 1000 deep1b, all otherwise)")
    p.add_argument("--probes", default="1,2,4,8,16")
    p.add_argument("--scales", default="32,64,128")
    p.add_argument("--skip-rns", action="store_true")
    p.add_argument("--label")


def run_experiment(args):
    wanted = args.datasets.split(",")
    targets = ["eval_approximations"] + ([] if args.skip_rns else ["rns_equivalence"])
    build_dir = build.ensure("default", targets)
    params = {k: v for k, v in vars(args).items() if k != "func"}
    with runs.start("approximation", params, args.label) as rec:
        rec.record_binary(build_dir / "search/eval_approximations")
        for label, name, prefix, k, metric, default_q in DATASETS:
            if name not in wanted:
                continue
            d = paths.DATASETS / name
            run([build_dir / "search/eval_approximations", "--dataset", label,
                 "--corpus", d / "corpus.fbin", "--queries", d / "queries.fbin",
                 "--qrels", d / "qrels.ibin", "--gp-prefix", d / "gp_index_ogp" / prefix,
                 "--overlap", "0.1", "--n-clusters", k, "--router-metric", metric,
                 "--max-queries", args.queries if args.queries is not None else default_q,
                 "--probes", args.probes, "--scales", args.scales,
                 "--out", rec.path(f"{name}.csv")], log=rec.path("logs", f"{name}.log"))
        if not args.skip_rns:
            rec.record_binary(build_dir / "emvp/rns_equivalence")
            run([build_dir / "emvp/rns_equivalence", "--out", rec.path("rns_equivalence.csv")],
                log=rec.path("logs", "rns_equivalence.log"))
