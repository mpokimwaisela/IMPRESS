"""Dataset preparation: OGP indexes (BuildGPIndex) and encrypted states
(client --mode build). Artifacts go next to each dataset in
datasets/<name>/gp_index_ogp/; existing ones are kept unless --force."""
import sys

from .. import build, paths
from ..datasets import OGP_INDEXES, Dataset, distance
from ..proc import run


def add_arguments(p):
    p.add_argument("what", choices=["indexes", "states", "all"])
    p.add_argument("--datasets", default="", help="comma-separated (default: all known)")
    p.add_argument("--force", action="store_true", help="rebuild existing artifacts")
    p.add_argument("--mode", default="strong", choices=["default", "strong"],
                   help="BuildGPIndex partitioning mode")
    p.add_argument("--overlap", default="0.1")
    p.add_argument("--threads", type=int, default=0, help="client threads (0 = all)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--chunk-b", type=int, default=None)
    p.add_argument("--prime", type=int, default=None)


def _selected(args, known):
    wanted = [d for d in args.datasets.split(",") if d]
    return [k for k in known if not wanted or k in wanted]


def build_indexes(args):
    for name, prefix, k, max_corpus, expected in [
            c for c in OGP_INDEXES if c[0] in _selected(args, [c[0] for c in OGP_INDEXES])]:
        ds = Dataset(name)
        ds.require(ds.corpus)
        base = ds.ogp_dir / f"{prefix}.k={k}.OGP.o={args.overlap}"
        outputs = [base.with_name(base.name + s) for s in
                   (".clusters", ".routing.hnsw", ".routing.hnsw.routing_index_partition")]
        if not args.force and all(o.is_file() and o.stat().st_size for o in outputs):
            print(f"[skip] {name}: OGP artifacts exist at {base}.*", file=sys.stderr)
            continue
        tool = build.ensure(f"gp-ann-{distance(name)}", rebuild=False) / "BuildGPIndex"
        ds.ogp_dir.mkdir(parents=True, exist_ok=True)
        run([tool, ds.corpus, ds.ogp_dir / prefix, k, args.mode,
             "--max-corpus", max_corpus, "--overlap", args.overlap])
        shards, _ = Dataset.clusters_header(outputs[0])
        if shards != expected:
            print(f"[warn] {name}: expected {expected} shards, got {shards}", file=sys.stderr)


def build_states(args):
    client = build.ensure("default", ["client"]) / "search/client"
    names = _selected(args, sorted(p.name for p in paths.DATASETS.iterdir() if p.is_dir()))
    for name in names:
        ds = Dataset(name)
        if not ds.corpus.is_file() or not ds.clusters_files():
            print(f"[skip] {name}: no corpus or OGP clusters", file=sys.stderr)
            continue
        for clusters in ds.clusters_files():
            state, payload = ds.state_for(clusters)
            if not args.force and state.is_file() and payload.is_file():
                print(f"[skip] {name}: state exists {state}", file=sys.stderr)
                continue
            cmd = [client, "--mode", "build", "--build-only", "--corpus", ds.corpus,
                   "--state", state, "--ogp-clusters", clusters,
                   "--threads", args.threads, "--seed", args.seed]
            if args.chunk_b:
                cmd += ["--chunk-B", args.chunk_b]
            if args.prime:
                cmd += ["--prime", args.prime]
            run(cmd)


def run_prepare(args):
    if args.what in ("indexes", "all"):
        build_indexes(args)
    if args.what in ("states", "all"):
        build_states(args)
