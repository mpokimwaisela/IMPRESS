"""Plaintext IVF routing quality vs probes (candidate replacement for OGP).

For each dataset: k-means into K = factor * sqrt(N) clusters (faiss
IndexIVFFlat; L2 for DEEP1B, inner product for the text datasets), then for
each probe count report, over the evaluation queries:

  recall_exact   overlap of the IVF top-10 with the exhaustive top-10
  recall_qrels   Recall@10 against qrels, as the C++ RecallAtK defines it
                 (DEEP1B qrels hold the true top-100, so this is lenient)
  mrr_qrels      MRR@10 against qrels
  scanned        mean fraction of the database in the probed clusters

plus cluster-size balance (IMPRESS pads every cluster to the largest one).

--balance B caps every cluster at B * N / K points: each point goes to its
nearest centroid that still has room (a full centroid keeps its closest
points), then --refine rounds of centroid update + capped reassignment.
Queries are routed to the nearest centroids as before.

--buckets C1,C2,... evaluates storing each cluster once in C equal-width
buckets (EMVP chunks). A query fetches the nearest cluster of every bucket,
so it gets C clusters but only the top-C ones that sit in distinct buckets.
Schemes compared per C:
  topC        ideal: the C nearest clusters (no bucket constraint)
  top2C/3     what a 3-copy batch code fetches with the same C buckets
  random      random equal-size placement
  coloured    placement that keeps clusters probed together (by a sample of
              database vectors) in different buckets: greedy + swap search

Outputs ivf_recall.csv, clusters.json and (with --buckets) placement.csv.
"""

import csv
import json
import math
import time

import numpy as np

from .. import runs
from ..datasets import Dataset, is_deep1b
from ..ivf_index import (
    CHUNK,
    MAX_WIDTH,
    PSEUDO_QUERIES,
    TOPK,
    balanced_assign,
    centroid_means,
    colour_buckets,
    cooccurrence,
    exact_knn,
    nearest_per_bucket,
    qrels_metrics,
    read_bin,
    search_blocks,
)
from ..proc import int_list


def evaluate_placement(
    name, index, quantizer, xb, xq, qrels, exact_sets, buckets, seed
):
    """Recall of fetching one cluster per bucket, per bucket count C and scheme."""
    from faiss.contrib.ivf_tools import search_preassigned

    K, D = index.nlist, index.d
    order = quantizer.search(xq, K)[1]  # all clusters, nearest first
    rng = np.random.default_rng(seed)
    sample = np.sort(rng.choice(len(xb), min(len(xb), PSEUDO_QUERIES), replace=False))
    out = []
    for C in buckets:
        cap = math.ceil(K / C)
        if C > K or cap * D > MAX_WIDTH:
            print(
                f"[place] {name} C={C}: skipped, bucket width {cap * D} > {MAX_WIDTH}",
                flush=True,
            )
            continue
        t0 = time.time()
        graph = cooccurrence(search_blocks(quantizer, xb, C, rows=sample)[1], K)
        edge_row = np.repeat(np.arange(K), np.diff(graph[0]))
        total = graph[2].sum()

        def shared(colour):  # fraction of co-probed weight inside a bucket
            return float(graph[2][colour[edge_row] == colour[graph[1]]].sum() / total)

        coloured, _ = colour_buckets(graph, K, C, seed)
        random_ = rng.permutation(K) % C
        print(
            f"[place] {name} C={C}: {cap} clusters/bucket, coloured in "
            f"{time.time() - t0:.0f}s",
            flush=True,
        )
        schemes = [
            ("topC", order[:, :C], cap * D, None),
            ("top2C/3", order[:, : 2 * C // 3], math.ceil(3 * K / C) * D, None),
            ("random", nearest_per_bucket(order, random_, C), cap * D, shared(random_)),
            (
                "coloured",
                nearest_per_bucket(order, coloured, C),
                cap * D,
                shared(coloured),
            ),
        ]
        for scheme, lists, width, sh in schemes:
            lists = np.ascontiguousarray(lists, dtype=np.int64)
            index.nprobe = lists.shape[1]
            _, ids = search_preassigned(index, xq, TOPK, lists)
            recall = float(
                np.mean([len(set(r) & e) / TOPK for r, e in zip(ids, exact_sets)])
            )
            rq, mq = qrels_metrics(ids, qrels)
            cover = float(
                np.mean([len(set(l) & set(o[:C])) / C for l, o in zip(lists, order)])
            )
            out.append(
                {
                    "dataset": name,
                    "K": K,
                    "C": C,
                    "scheme": scheme,
                    "fetched": lists.shape[1],
                    "bucket_width": width,
                    "topC_coverage": cover,
                    "shared_weight": sh,
                    "recall_exact": recall,
                    "recall_qrels": rq,
                    "mrr_qrels": mq,
                }
            )
            print(
                f"[place] {name} C={C:3d} {scheme:9s} fetched={lists.shape[1]:3d} "
                f"width={width:6d} topC_cover={cover:.3f} recall_exact={recall:.3f} "
                f"mrr={mq:.3f}" + (f" shared={sh:.4f}" if sh is not None else ""),
                flush=True,
            )
    return out


def add_arguments(p):
    p.add_argument(
        "--datasets", default="deep1b-1M,deep1b-10M,deep1b-50M,ms_marco,tripclick"
    )
    p.add_argument("--k-factor", type=float, default=1.0, help="K = factor * sqrt(N)")
    p.add_argument(
        "--balance",
        type=float,
        default=None,
        help="cap clusters at this x N/K (e.g. 1.1); default plain k-means",
    )
    p.add_argument(
        "--refine",
        type=int,
        default=3,
        help="with --balance: centroid-update + capped-reassignment rounds",
    )
    p.add_argument("--probes", default="1,2,4,8,16,32,64,128,256,512,1024")
    p.add_argument(
        "--stop-at",
        type=float,
        default=0.95,
        help="stop a dataset's probe sweep once recall_exact reaches this (0 = all)",
    )
    p.add_argument(
        "--buckets",
        default="",
        help="evaluate 1-copy bucket placement for these bucket counts, e.g. 24,48,96",
    )
    p.add_argument(
        "--queries",
        type=int,
        default=None,
        help="evaluation queries (default: 1000 for DEEP1B, all otherwise)",
    )
    p.add_argument(
        "--train-per-centroid",
        type=int,
        default=128,
        help="k-means training sample = K x this",
    )
    p.add_argument("--niter", type=int, default=20)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--label")


def run_experiment(args):
    import faiss  # imported here so other commands don't need it
    from faiss.contrib.ivf_tools import add_preassigned

    params = {k: v for k, v in vars(args).items() if k != "func"}
    with runs.start("ivf-recall", params, args.label) as rec:
        csv_path = rec.path("ivf_recall.csv")
        fields = [
            "dataset",
            "N",
            "D",
            "K",
            "n_probe",
            "probe_frac",
            "scanned",
            "recall_exact",
            "recall_qrels",
            "mrr_qrels",
            "ms_per_query",
        ]
        rows, clusters, placement = [], {}, []
        for name in [d for d in args.datasets.split(",") if d]:
            ds = Dataset(name)
            xb = read_bin(ds.corpus, np.float32)
            N, D = xb.shape
            nq = (
                args.queries
                if args.queries is not None
                else (1000 if is_deep1b(name) else None)
            )
            xq = np.ascontiguousarray(read_bin(ds.queries, np.float32, nq))
            qrels = np.asarray(read_bin(ds.qrels, np.int32, len(xq)))
            metric = faiss.METRIC_L2 if is_deep1b(name) else faiss.METRIC_INNER_PRODUCT
            K = max(1, round(args.k_factor * math.sqrt(N)))
            print(f"[ivf] {name}: N={N:,} D={D} K={K:,} queries={len(xq)}", flush=True)

            t0 = time.time()
            quantizer = faiss.IndexFlat(D, metric)
            index = faiss.IndexIVFFlat(quantizer, D, K, metric)
            index.cp.niter = args.niter
            index.cp.seed = args.seed
            index.cp.max_points_per_centroid = args.train_per_centroid
            rng = np.random.default_rng(args.seed)
            n_train = min(N, K * args.train_per_centroid)
            sample = np.sort(rng.choice(N, n_train, replace=False))
            index.train(np.ascontiguousarray(xb[sample]))
            train_s = time.time() - t0

            info = {"N": int(N), "K": int(K), "train_s": round(train_s, 1)}
            if args.balance:
                cap = math.ceil(args.balance * N / K)
                centroids = quantizer.reconstruct_n(0, K)
                for it in range(args.refine + 1):
                    assign, in_nearest, *_ = balanced_assign(xb, centroids, metric, cap)
                    print(
                        f"[ivf] {name}: balanced pass {it}: {100 * in_nearest:.1f}% in "
                        f"nearest centroid ({time.time() - t0:.0f}s)",
                        flush=True,
                    )
                    if it < args.refine:
                        centroids = centroid_means(
                            xb, assign, centroids, index.cp.spherical
                        )
                quantizer.reset()
                quantizer.add(centroids)
                info.update(
                    balance=args.balance,
                    cap=cap,
                    refine=args.refine,
                    in_nearest=round(in_nearest, 4),
                )
            else:
                assign = search_blocks(quantizer, xb, 1)[1][:, 0]
            for s in range(0, N, CHUNK):
                add_preassigned(
                    index,
                    np.ascontiguousarray(xb[s : s + CHUNK]),
                    assign[s : s + CHUNK].astype(np.int64),
                )
            del assign
            build_s = time.time() - t0

            sizes = np.array([index.invlists.list_size(c) for c in range(K)])
            clusters[name] = {
                **info,
                "build_s": round(build_s, 1),
                "mean": float(sizes.mean()),
                "max": int(sizes.max()),
                "p99": int(np.percentile(sizes, 99)),
                "min": int(sizes.min()),
                "padding": float(K * sizes.max() / N),  # IMPRESS rows x K / N
            }
            print(
                f"[ivf] {name}: built in {build_s:.0f}s, cluster size mean "
                f"{sizes.mean():.0f} max {sizes.max()} -> padding x{K * sizes.max() / N:.2f}",
                flush=True,
            )

            exact_sets = [set(r) for r in exact_knn(xq, xb, TOPK, metric)]
            for n_probe in [p for p in int_list(args.probes) if p <= K]:
                index.nprobe = n_probe
                t1 = time.time()
                _, ids = index.search(xq, TOPK)
                ms = 1000 * (time.time() - t1) / len(xq)
                _, lists = quantizer.search(xq, n_probe)
                scanned = float(sizes[lists].sum(axis=1).mean() / N)
                recall_exact = float(
                    np.mean([len(set(r) & e) / TOPK for r, e in zip(ids, exact_sets)])
                )
                rq, mq = qrels_metrics(ids, qrels)
                row = {
                    "dataset": name,
                    "N": N,
                    "D": D,
                    "K": K,
                    "n_probe": n_probe,
                    "probe_frac": n_probe / K,
                    "scanned": scanned,
                    "recall_exact": recall_exact,
                    "recall_qrels": rq,
                    "mrr_qrels": mq,
                    "ms_per_query": ms,
                }
                rows.append(row)
                print(
                    f"[ivf] {name} n_probe={n_probe:5d} scanned={100*scanned:6.2f}% "
                    f"recall_exact={recall_exact:.3f} recall_qrels={rq:.3f} mrr={mq:.3f}",
                    flush=True,
                )
                with open(csv_path, "w", newline="") as f:
                    w = csv.DictWriter(f, fieldnames=fields)
                    w.writeheader()
                    w.writerows(rows)
                if args.stop_at and recall_exact >= args.stop_at:
                    break
            if args.buckets:
                placement += evaluate_placement(
                    name,
                    index,
                    quantizer,
                    xb,
                    xq,
                    qrels,
                    exact_sets,
                    int_list(args.buckets),
                    args.seed,
                )
                with open(rec.path("placement.csv"), "w", newline="") as f:
                    w = csv.DictWriter(f, fieldnames=list(placement[0]))
                    w.writeheader()
                    w.writerows(placement)
            del index, quantizer
            rec.path("clusters.json").write_text(json.dumps(clusters, indent=2) + "\n")
