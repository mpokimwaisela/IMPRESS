"""IVF index for IMPRESS (replacement for the OGP partition).

Built offline by the data owner with `impress.py prepare ivf`; the client only
reads the files, encrypts them and runs the protocol.

1. Balanced k-means: K ~ sqrt(N) clusters (rounded to a multiple of 192 so
   that 24, 32, 48, 64, 96 ... chunks divide K), each holding at most
   `balance` x N/K points.
2. Fill: every cluster gets exactly M = cap rows. Free rows hold duplicates of
   real vectors assigned elsewhere: points displaced by balancing first, then
   the points closest to the cluster's border. No row is zero padding.
3. Placement: clusters go into C EMVP chunks of B = ceil(K/C) clusters (the
   last chunk may hold fewer) so that clusters often probed together sit in
   different chunks (greedy colouring + swaps). A query fetches one cluster of
   every chunk in one pass, chosen by the sub-centroid router (4.). C is the fewest chunks whose recall on
   held-out database vectors (or tuning queries) reaches the target (default
   0.9), found by a geometric search and bisection. Recall is measured as the
   client gets it (src/search/quantize.cpp): queries rounded to nearest at
   scale S_q; database vectors minus a centre c (when it shrinks the radius
   max |x - c|) rounded score-aware at scale S_x, ranked by integer inner
   product. So the target holds after encryption (decoding is exact;
   quantization is the only loss).
4. Router: R k-means sub-centroids u_kr per cluster (from up to ROUTER_SAMPLE
   members), stored int8 with one scale per cluster. In each chunk the client
   probes the cluster maximising (1 - s) max_r sim(q, u_kr) + s sim(q, c_k),
   sim = q.x (inner product) or 2 q.x - |x|^2 (L2), s = ROUTER_SHRINK; a
   single centroid misses clusters whose members spread around it.

Index folder:
  clusters.ibin   int32 (K, M) header + K x M document ids (-1 = empty row);
                  cluster s lies in chunk s // B
  centroids.fbin  int32 (K, D) header + K x D float32, same cluster order
  center.fbin     int32 (1, D) header + D float32, only when centring helps
  subcentroids.i8bin       int32 (K*R, D) header + int8 router codes
  subcentroid_scales.fbin  int32 (K, 1) header + float32 scale per cluster
  index.txt       what the client reads: metric, chunks, chunk_B, radius, ...
  meta.json       build parameters, sizes and measured recall
"""

import os
import json
import math
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

TOPK = 10
DEFAULT_PRIME = 65537   # Fermat prime; other primes get their own index folder
# faiss flat search is ~single-threaded in this wheel; run blocks in threads.
# IMPRESS_WORKERS lowers it when several builds share the machine.
WORKERS = int(os.environ.get("IMPRESS_WORKERS", "32"))
BLOCK = 65536  # rows per search block
CHUNK = 262144  # rows per exact-search / centroid-update chunk
CANDIDATES = 8  # nearest centroids each point may fall back to per pass
FILL_CANDIDATES = 8  # nearest centroids a point may be duplicated into
MAX_WIDTH = 49152  # widest EMVP chunk (plaintext columns) with 128-bit parameters
PSEUDO_QUERIES = 30000  # database vectors used to learn which clusters co-occur
MAX_PAIRS = 150_000_000  # cap on co-occurrence pairs (bounds memory for large C)
VALIDATION = 1000  # held-out database vectors that choose the chunk count
K_MULTIPLE = 192  # K is a multiple of this (from when C had to divide K)
ANISO_T = 0.9  # score-aware rounding: neighbours that matter have q.x >= T
ANISO_FLIPS = 8
CENTRE_GAIN = 0.97  # centre the database only if it shrinks the radius below this
ROUTER_REPS = 16  # sub-centroids per cluster (0: route by centroids alone)
ROUTER_SHRINK = 0.5  # weight of the centroid in the router score
ROUTER_SAMPLE = 1024  # members per cluster the sub-centroid k-means sees
ROUTER_ITERS = 20


# ----------------------------------------------------------------------------- io


def read_bin(path, dtype, rows=None):
    with open(path, "rb") as f:
        n, d = (int(v) for v in np.fromfile(f, dtype=np.int32, count=2))
    rows = n if rows is None else min(rows, n)
    return np.memmap(path, dtype=dtype, mode="r", offset=8, shape=(n, d))[:rows]


def write_bin(path, array):
    with open(path, "wb") as f:
        np.array(array.shape, dtype=np.int32).tofile(f)
        np.ascontiguousarray(array).tofile(f)


def qrels_metrics(ids, qrels):
    """Recall@10 / MRR@10 exactly as search_utils.cpp computes them."""
    recall, mrr = [], []
    for row, truth in zip(ids, qrels):
        rel = {int(t) for t in truth if t >= 0}
        if not rel:
            recall.append(0.0)
            mrr.append(0.0)
            continue
        top = [int(i) for i in row[:TOPK]]
        recall.append(len(set(top) & rel) / min(TOPK, len(rel)))
        mrr.append(next((1.0 / (r + 1) for r, i in enumerate(top) if i in rel), 0.0))
    return float(np.mean(recall)), float(np.mean(mrr))


def recall_exact(ids, truth):
    """Mean overlap of each result row's top-10 with the exhaustive top-10."""
    return float(
        np.mean(
            [
                len(
                    set(int(i) for i in r[:TOPK] if i >= 0)
                    & set(int(i) for i in t[:TOPK])
                )
                / TOPK
                for r, t in zip(ids, truth)
            ]
        )
    )


def query_truth(path, xq, xb, metric):
    """Exhaustive top-10 of the queries, cached at `path` (rows = queries).
    A cached file with fewer rows than queries is recomputed."""
    path = Path(path)
    if path.is_file():
        cached = read_bin(path, np.int32)
        if len(cached) >= len(xq):
            return np.asarray(cached[: len(xq)])
    truth = exact_knn(xq, xb, TOPK, metric).astype(np.int32)
    write_bin(path, truth)
    return truth


# ------------------------------------------------------------------------- search


def _parallel(fn, starts):
    import faiss

    def work(s):
        faiss.omp_set_num_threads(1)  # parallelism comes from the threads
        return fn(s)

    with ThreadPoolExecutor(WORKERS) as ex:
        return list(ex.map(work, starts))


def search_blocks(index, x, k, rows=None):
    """index.search(x[rows], k) in parallel blocks -> (dist float32, ids int32)."""
    n = len(x) if rows is None else len(rows)
    dist, ids = np.empty((n, k), np.float32), np.empty((n, k), np.int32)

    def block(s):
        part = x[s : s + BLOCK] if rows is None else x[rows[s : s + BLOCK]]
        dist[s : s + BLOCK], ids[s : s + BLOCK] = index.search(
            np.ascontiguousarray(part), k
        )

    _parallel(block, range(0, n, BLOCK))
    return dist, ids


def exact_knn(xq, xb, k, metric):
    import faiss

    def chunk(s):
        d, i = faiss.knn(xq, np.ascontiguousarray(xb[s : s + CHUNK]), k, metric=metric)
        return d, i + s

    parts = _parallel(chunk, range(0, len(xb), CHUNK))
    dist, ids = np.hstack([p[0] for p in parts]), np.hstack([p[1] for p in parts])
    order = np.argsort(
        dist if metric == faiss.METRIC_L2 else -dist, axis=1, kind="stable"
    )
    return np.take_along_axis(ids, order[:, :k], axis=1)


# ------------------------------------------------------------- balanced k-means


def _capped_rounds(points, cand, cost, free, assign):
    """Round j: every unplaced point proposes its j-th nearest centroid and each
    centroid keeps its closest proposers up to its free room. Returns the
    points still unplaced."""
    pending = np.arange(len(points))
    for j in range(cand.shape[1]):
        if not len(pending):
            break
        c = cand[pending, j]
        order = np.lexsort((cost[pending, j], c))
        cs = c[order]
        starts = np.flatnonzero(np.r_[True, cs[1:] != cs[:-1]])
        rank = np.arange(len(cs)) - np.repeat(starts, np.diff(np.r_[starts, len(cs)]))
        ok = rank < free[cs]
        assign[points[pending[order[ok]]]] = cs[ok]
        free -= np.bincount(cs[ok], minlength=len(free))
        pending = pending[order[~ok]]
    return points[pending]


def balanced_assign(xb, centroids, metric, cap):
    """Assign every point to a centroid holding at most `cap` points.
    Returns (assign, fraction in nearest centroid, nearest centroids, their
    costs); costs ascend (L2 distance, or minus inner product)."""
    import faiss

    K, D = centroids.shape
    sign = 1 if metric == faiss.METRIC_L2 else -1
    flat = faiss.IndexFlat(D, metric)
    flat.add(centroids)
    dist, cand = search_blocks(flat, xb, min(CANDIDATES, K))
    cost = sign * dist
    del dist
    assign = np.full(len(xb), -1, np.int32)
    free = np.full(K, cap, np.int64)
    left = _capped_rounds(np.arange(len(xb)), cand, cost, free, assign)
    while len(left):  # fall back to the nearest centroids with room
        room = np.flatnonzero(free > 0)
        flat = faiss.IndexFlat(D, metric)
        flat.add(centroids[room])
        d2, c2 = search_blocks(flat, xb, min(CANDIDATES, len(room)), rows=left)
        left = _capped_rounds(left, room[c2].astype(np.int32), sign * d2, free, assign)
    return assign, float(np.mean(assign == cand[:, 0])), cand, cost


def centroid_means(xb, assign, old, spherical):
    K, D = old.shape
    sums = np.zeros((K, D))
    for s in range(0, len(xb), CHUNK):
        a = assign[s : s + CHUNK]
        order = np.argsort(a, kind="stable")
        ids, starts = np.unique(a[order], return_index=True)
        sums[ids] += np.add.reduceat(
            np.asarray(xb[s : s + CHUNK])[order], starts, axis=0, dtype=np.float64
        )
    counts = np.bincount(assign, minlength=K)
    new = old.copy()
    new[counts > 0] = sums[counts > 0] / counts[counts > 0, None]
    if spherical:
        new /= np.linalg.norm(new, axis=1, keepdims=True)
    return new


def train_balanced(
    xb, K, metric, balance, refine, niter, seed, train_per_centroid, log
):
    """faiss k-means, then `refine` rounds of capped assignment + centroid update.
    Returns (centroids, assign, nearest centroids, costs, cap, in_nearest)."""
    import faiss

    N, D = xb.shape
    quantizer = faiss.IndexFlat(D, metric)
    index = faiss.IndexIVFFlat(quantizer, D, K, metric)
    index.cp.niter = niter
    index.cp.seed = seed
    index.cp.max_points_per_centroid = train_per_centroid
    rng = np.random.default_rng(seed)
    sample = np.sort(rng.choice(N, min(N, K * train_per_centroid), replace=False))
    index.train(np.ascontiguousarray(xb[sample]))
    centroids = quantizer.reconstruct_n(0, K)
    cap = math.ceil(balance * N / K)
    t0 = time.time()
    for it in range(refine + 1):
        assign, in_nearest, cand, cost = balanced_assign(xb, centroids, metric, cap)
        log(
            f"balanced pass {it}: {100 * in_nearest:.1f}% in nearest centroid "
            f"({time.time() - t0:.0f}s)"
        )
        if it < refine:
            del cand, cost
            centroids = centroid_means(xb, assign, centroids, index.cp.spherical)
    return centroids, assign, cand, cost, cap, in_nearest


# --------------------------------------------------------------------------- fill


def fill_rows(assign, cand, cost, K, M):
    """K x M document ids: each cluster's members, then its free rows filled with
    points assigned elsewhere that are closest to it, ranked by how much farther
    the cluster is than the point's nearest centroid (points displaced by
    balancing rank first). Returns (rows, members per cluster, rows filled)."""
    N = len(assign)
    sizes = np.bincount(assign, minlength=K)
    order = np.argsort(assign, kind="stable")
    rank = np.arange(N) - np.repeat(np.r_[0, np.cumsum(sizes)[:-1]], sizes)
    rows = np.full((K, M), -1, np.int32)
    rows[assign[order], rank] = order

    j = min(FILL_CANDIDATES, cand.shape[1])
    c = cand[:, :j].ravel()
    ok = c != np.repeat(assign, j)
    pts = np.repeat(np.arange(N, dtype=np.int32), j)[ok]
    gap = (cost[:, :j] - cost[:, :1]).ravel()[ok]
    c = c[ok]
    o = np.lexsort((gap, c))
    cs, pts = c[o], pts[o]
    del c, gap, o, ok
    starts = np.flatnonzero(np.r_[True, cs[1:] != cs[:-1]])
    rank = np.arange(len(cs)) - np.repeat(starts, np.diff(np.r_[starts, len(cs)]))
    take = rank < (M - sizes)[cs]
    rows[cs[take], sizes[cs[take]] + rank[take]] = pts[take]
    return rows, sizes, int(take.sum())


def top_up(rows, centroids, xb, metric, neighbours=8):
    """Fill rows that fill_rows left empty (clusters few points rank among their
    nearest centroids) with the points of the neighbouring clusters nearest to
    the cluster's centroid. Empty rows are at the end of each cluster's row
    list. Modifies `rows` in place; returns the number of rows filled."""
    import faiss

    K, M = rows.shape
    free = (rows < 0).sum(axis=1)
    todo = np.flatnonzero(free)
    if not len(todo):
        return 0
    flat = faiss.IndexFlat(centroids.shape[1], metric)
    flat.add(centroids)
    _, near = flat.search(centroids[todo], min(K, neighbours + 1))
    filled = 0
    for c, nb in zip(todo, near):
        pool = rows[nb[(nb >= 0) & (nb != c)]].ravel()
        pool = np.setdiff1d(np.unique(pool[pool >= 0]), rows[c][rows[c] >= 0])
        X = np.asarray(xb[pool])  # pool is sorted: sequential-ish reads
        cost = (((X - centroids[c]) ** 2).sum(axis=1) if metric == faiss.METRIC_L2
                else -(X @ centroids[c]))
        take = pool[np.argsort(cost, kind="stable")[: free[c]]]
        rows[c, M - free[c] : M - free[c] + len(take)] = take
        filled += len(take)
    return filled


def top_up_index(folder, xb):
    """Top up a saved index folder in place; drops its now-stale encrypted state."""
    import faiss

    folder = Path(folder)
    meta = json.loads((folder / "meta.json").read_text())
    if not meta.get("rows_empty"):
        return 0
    rows = np.array(read_bin(folder / "clusters.ibin", np.int32))
    centroids = np.asarray(read_bin(folder / "centroids.fbin", np.float32))
    metric = faiss.METRIC_L2 if meta["metric"] == "l2" else faiss.METRIC_INNER_PRODUCT
    filled = top_up(rows, centroids, xb, metric)
    write_bin(folder / "clusters.ibin", rows)
    meta["rows_topped_up"] = meta.get("rows_topped_up", 0) + filled
    meta["rows_empty"] = int((rows < 0).sum())
    (folder / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    for stale in folder.glob("impress_state.bin*"):
        stale.unlink()
    return filled


def safe_scale(p, dim):
    """Largest scale for nearest rounding on both sides whose scores cannot wrap
    mod p (ComputeSafeScale in src/search/quantize.cpp; the earlier method)."""
    half_p, sqrt_d = p / 2.0, math.sqrt(dim)
    disc = sqrt_d * sqrt_d + 4.0 * (half_p - dim / 4.0)
    return max(1, math.floor((-sqrt_d + math.sqrt(disc)) / 2.0)) if disc > 0 else 1


def quantize(x, scale):
    """round(x * scale) as float32 (queries; nearest rounding). Integer inner
    products stay exact in float32 (|score| < p/2, far below 2^24 for p < 2^24)."""
    return np.round(np.asarray(x, dtype=np.float32) * scale).astype(np.float32)


def query_scale(p, dim):
    """Query scale S_q (ComputeQueryScale): (S_q + sqrt(D)/2)(S_q + sqrt(D))
    <= (p-1)/2, i.e. the database scale at radius 1."""
    half, rq = (p - 1) // 2, math.sqrt(dim) / 2
    rx = 2 * rq
    b = (rq + rx) / 2
    disc = b * b - rq * rx + half
    return max(1, math.floor(-b + math.sqrt(disc))) if disc > 0 else 1


def database_scale(p, dim, radius=1.0):
    """Database scale S_x (ComputeDatabaseScale): score-aware rounding keeps each
    coordinate within 1 of S_x (x - c), so with max |x - c| <= radius scores stay
    within (S_q + sqrt(D)/2)(S_x radius + sqrt(D)) <= (p-1)/2."""
    half, rq = (p - 1) // 2, math.sqrt(dim) / 2
    return max(1, math.floor((half / (query_scale(p, dim) + rq) - 2 * rq) / radius))


def quantize_database(x, scale, center=None):
    """Score-aware rounding of scale * (x - center) (QuantizeDatabaseVec): from
    nearest rounding, flip single coordinates while that lowers
    eta (e.u)^2 + |e|^2 (e = rounding error, u = x/|x|, eta = (D-1)T^2/(1-T^2)):
    the error along x is what reaches the scores of x's near neighbours."""
    x = np.asarray(x, np.float32)
    D = x.shape[1]
    eta = (D - 1) * ANISO_T ** 2 / (1 - ANISO_T ** 2)
    out = np.empty(x.shape, np.float32)

    def block(s):
        xs = x[s:s + 16384].astype(np.float64)
        y = (xs - (0.0 if center is None else center.astype(np.float64))) * scale
        q = np.rint(y)
        e = q - y
        u = xs / np.maximum(np.linalg.norm(xs, axis=1, keepdims=True), 1e-300)
        par = (e * u).sum(1)
        idx = np.arange(len(xs))
        for _ in range(ANISO_FLIPS):
            de = np.where(e >= 0, -1.0, 1.0)
            new = par[:, None] + de * u
            cost = eta * (new * new - (par * par)[:, None]) + ((e + de) ** 2 - e * e)
            i = cost.argmin(1)
            ok = cost[idx, i] < 0
            if not ok.any():
                break
            r, c = idx[ok], i[ok]
            e[r, c] += de[r, c]
            q[r, c] += de[r, c]
            par[r] += de[r, c] * u[r, c]
        out[s:s + 16384] = q

    _parallel(block, range(0, len(x), 16384))
    return out


def database_center(xb, sample=200_000, iters=100, seed=0):
    """(centre or None, radius): an approximate smallest enclosing ball of the
    database (Badoiu-Clarkson on a sample), kept only when its radius over ALL
    vectors beats the origin's by CENTRE_GAIN. Shifting every database vector by
    the same c shifts all of a query's scores by q.c, so the ranking is unchanged
    while the score range (hence the safe scale) improves."""
    N = len(xb)
    rng = np.random.default_rng(seed)
    xs = np.asarray(xb[np.sort(rng.choice(N, min(N, sample), replace=False))], np.float32)
    c = xs.mean(0)
    for t in range(1, iters + 1):
        far = int(np.argmax(((xs - c) ** 2).sum(1)))
        c = c + (xs[far] - c) / (t + 1)
    c = c.astype(np.float32)
    r_c = np.zeros(1)
    r_0 = np.zeros(1)
    lock = __import__("threading").Lock()

    def block(s):
        xx = np.asarray(xb[s:s + CHUNK], np.float32)
        a = float(np.sqrt(((xx - c) ** 2).sum(1).max()))
        b = float(np.sqrt((xx * xx).sum(1).max()))
        with lock:
            r_c[0], r_0[0] = max(r_c[0], a), max(r_0[0], b)

    _parallel(block, range(0, N, CHUNK))
    radius_c = float(np.nextafter(r_c[0], np.inf))
    radius_0 = max(1.0, float(np.nextafter(r_0[0], np.inf)))
    if radius_c < CENTRE_GAIN * radius_0:
        return c, radius_c
    return None, radius_0


class Quant:
    """The client's quantization for one prime: queries rounded to nearest at
    S_q, the database score-aware (optionally centred) at S_x. aware=False is
    the earlier method (nearest rounding, one safe scale) for comparison."""

    def __init__(self, prime, dim, center=None, radius=1.0, aware=True):
        self.prime, self.center, self.radius, self.aware = prime, center, radius, aware
        if aware:
            self.sq, self.sx = query_scale(prime, dim), database_scale(prime, dim, radius)
        else:
            self.sq = self.sx = safe_scale(prime, dim)
            self.center = None

    def queries(self, x):
        return quantize(x, self.sq)

    def database(self, x):
        return (quantize_database(x, self.sx, self.center) if self.aware
                else quantize(x, self.sx))


def filled_ivf(xb, rows, centroids, metric, quant=None):
    """faiss IVF whose lists are exactly the filled cluster rows (ids = doc ids).
    With a Quant it stores the quantized database scored by inner product, the
    way the client ranks decoded scores. Callers always pass the lists to search."""
    import faiss
    from faiss.contrib.ivf_tools import add_preassigned

    K, M = rows.shape
    quantizer = faiss.IndexFlat(xb.shape[1], metric)
    quantizer.add(centroids)
    score_metric = faiss.METRIC_INNER_PRODUCT if quant else metric
    index = faiss.IndexIVFFlat(quantizer, xb.shape[1], K, score_metric)
    flat = rows.ravel()
    keep = flat >= 0
    ids, lists = flat[keep], np.repeat(np.arange(K), M)[keep]
    order = np.argsort(ids, kind="stable")  # read the corpus front to back
    for s in range(0, len(order), CHUNK):
        sel = order[s : s + CHUNK]
        # Keep named references: add_preassigned rebinds `ids` to a raw pointer,
        # so a temporary array would be freed before faiss reads it.
        labels = ids[sel].astype(np.int64)
        targets = lists[sel].astype(np.int64)
        vectors = np.ascontiguousarray(xb[labels])
        if quant:
            vectors = quant.database(vectors)
        add_preassigned(index, vectors, targets, labels)
    return index, quantizer


def search_lists(index, xq, lists, exclude=None, block=64):
    """Top-10 distinct ids from the given lists (a row may hold duplicates).
    Query blocks run in threads (faiss releases the GIL)."""
    from faiss.contrib.ivf_tools import search_preassigned

    lists = np.ascontiguousarray(lists, dtype=np.int64)
    index.nprobe = lists.shape[1]
    out = np.full((len(xq), TOPK), -1, np.int64)

    def run(s):
        _, ids = search_preassigned(index, np.ascontiguousarray(xq[s : s + block]),
                                    4 * TOPK, lists[s : s + block])
        for q, row in enumerate(ids, start=s):
            skip = -1 if exclude is None else exclude[q]
            top = list(dict.fromkeys(int(i) for i in row if i >= 0 and i != skip))[:TOPK]
            out[q, : len(top)] = top

    _parallel(run, range(0, len(xq), block))
    return out


# ---------------------------------------------------------------------- placement


def cooccurrence(cand, K):
    """CSR graph over clusters: w(i, j) = rows of `cand` that hold both.
    (Weighting pairs by rank gave the same recall on DEEP1B-1M, and was slower.)"""
    iu, ju = np.triu_indices(cand.shape[1], 1)
    a, b = cand[:, iu].astype(np.int64).ravel(), cand[:, ju].astype(np.int64).ravel()
    keys, w = np.unique(np.minimum(a, b) * K + np.maximum(a, b), return_counts=True)
    i, j = keys // K, keys % K
    rows, cols, ws = np.r_[i, j], np.r_[j, i], np.r_[w, w].astype(np.float64)
    order = np.argsort(rows, kind="stable")
    return np.searchsorted(rows[order], np.arange(K + 1)), cols[order], ws[order]


def chunk_layout(K, C):
    """(B, C') for a requested chunk count: B = ceil(K/C) clusters per chunk and
    C' = ceil(K/B) chunks (the last one may be short); C' == C for C*C <= K+C."""
    B = math.ceil(K / C)
    return B, math.ceil(K / B)


def colour_buckets(graph, K, C, seed, passes=30):
    """Buckets (colours) that rarely hold two clusters probed together: greedy
    colouring, then moves/swaps that lower the shared weight. Buckets 0..C-2
    hold B = ceil(K/C) clusters, the last one the rest (C must satisfy
    chunk_layout). Returns (colour per cluster, weight left inside buckets)."""
    indptr, nbr, w = graph
    B, C_eff = chunk_layout(K, C)
    if C_eff != C:
        raise ValueError(f"{C} chunks do not tile {K} clusters (use {C_eff})")
    cap = np.full(C, B, np.int64)
    cap[-1] = K - (C - 1) * B
    colour = np.full(K, -1, np.int64)
    size = np.zeros(C, np.int64)
    cost = np.zeros((K, C))  # cost[i, c]: weight between i and clusters coloured c
    degree = np.bincount(
        np.repeat(np.arange(K), np.diff(indptr)), weights=w, minlength=K
    )
    for i in np.argsort(-degree, kind="stable"):
        c = int(np.argmin(np.where(size < cap, cost[i] + 1e-9 * size, np.inf)))
        colour[i] = c
        size[c] += 1
        cost[nbr[indptr[i] : indptr[i + 1]], c] += w[indptr[i] : indptr[i + 1]]

    def move(i, a, b):
        s, e = indptr[i], indptr[i + 1]
        cost[nbr[s:e], a] -= w[s:e]
        cost[nbr[s:e], b] += w[s:e]
        colour[i] = b
        size[a] -= 1
        size[b] += 1

    rng, wi = np.random.default_rng(seed), np.zeros(K)
    for _ in range(passes):
        changed = 0
        for i in rng.permutation(K):
            a, b = colour[i], int(np.argmin(cost[i]))
            gain = cost[i, b] - cost[i, a]
            if gain >= -1e-9:
                continue
            if size[b] < cap[b]:
                move(i, a, b)
                changed += 1
                continue
            mem = np.flatnonzero(colour == b)  # swap i with a member of b
            s, e = indptr[i], indptr[i + 1]
            wi[nbr[s:e]] = w[s:e]
            delta = gain + cost[mem, a] - cost[mem, b] - 2 * wi[mem]
            wi[nbr[s:e]] = 0
            k = int(np.argmin(delta))
            if delta[k] < -1e-9:
                j = mem[k]
                move(i, a, b)
                move(j, b, a)
                changed += 1
        if not changed:
            break
    return colour, 0.5 * cost[np.arange(K), colour].sum()


def place_clusters(quantizer, xb, C, seed):
    """Colour the quantizer's K clusters into C equal chunks."""
    K = quantizer.ntotal
    n = min(PSEUDO_QUERIES, max(1000, MAX_PAIRS // max(1, C * (C - 1) // 2)))
    rng = np.random.default_rng(seed)
    sample = np.sort(rng.choice(len(xb), min(len(xb), n), replace=False))
    graph = cooccurrence(search_blocks(quantizer, xb, C, rows=sample)[1], K)
    return colour_buckets(graph, K, C, seed)[0]


def nearest_per_bucket(order, colour, C):
    """order: clusters by distance per query -> nearest cluster of each bucket."""
    out = np.full((len(order), C), -1, np.int64)
    for q, row in enumerate(order):
        _, first = np.unique(colour[row], return_index=True)
        out[q, : len(first)] = row[np.sort(first)]
    return out


# ------------------------------------------------------------------------- router


def sub_centroids(xb, rows, R, seed):
    """int8 codes (K, R, D) and per-cluster scales (K,) of R k-means
    sub-centroids per cluster (from up to ROUTER_SAMPLE distinct members)."""
    import faiss

    K, D = len(rows), xb.shape[1]
    reps = np.empty((K, R, D), np.float32)
    rng = np.random.default_rng(seed + R)
    for k in range(K):
        ids = np.unique(rows[k][rows[k] >= 0])
        if len(ids) > ROUTER_SAMPLE:
            ids = np.sort(rng.choice(ids, ROUTER_SAMPLE, replace=False))
        x = np.ascontiguousarray(xb[ids], dtype=np.float32)
        if len(x) <= R:
            reps[k] = x[np.arange(R) % len(x)]
            continue
        km = faiss.Kmeans(D, R, niter=ROUTER_ITERS, seed=seed + k, verbose=False,
                          min_points_per_centroid=1, max_points_per_centroid=10**6)
        km.train(x)
        reps[k] = km.centroids
    scales = (np.abs(reps).max(axis=(1, 2)) / 127.0).astype(np.float32)
    scales[scales == 0] = 1.0
    codes = np.rint(reps / scales[:, None, None]).clip(-127, 127).astype(np.int8)
    return codes, scales


class Router:
    """Cluster scores exactly as the client computes them (src/search/client.cpp:
    float64 sums of float query x int8 code, times the cluster's scale):
    higher is better; with R = 0 the nearest centroid wins."""

    def __init__(self, centroids, metric_name, codes=None, scales=None,
                 shrink=ROUTER_SHRINK):
        self.l2 = metric_name == "l2"
        self.c = np.asarray(centroids, dtype=np.float32).astype(np.float64)
        self.R = 0 if codes is None else codes.shape[1]
        self.shrink = float(np.float32(shrink))
        self.c_norm = (self.c * self.c).sum(1)
        if self.R:
            K, R, D = codes.shape
            self.codes, self.scales = codes, np.asarray(scales, np.float32)
            self.codes_flat = codes.reshape(K * R, D).astype(np.float64)
            sq = (codes.astype(np.int64) ** 2).sum(-1).astype(np.float64)   # (K, R)
            self.u_norm = self.scales.astype(np.float64)[:, None] ** 2 * sq

    @classmethod
    def from_folder(cls, folder, metric_name, centroids):
        folder = Path(folder)
        layout = dict(l.split() for l in (folder / "index.txt").read_text().splitlines())
        R = int(layout.get("router_reps", 0))
        if not R:
            return cls(centroids, metric_name)
        codes = np.array(read_bin(folder / "subcentroids.i8bin", np.int8))
        scales = np.array(read_bin(folder / "subcentroid_scales.fbin", np.float32))[:, 0]
        return cls(centroids, metric_name, codes.reshape(len(centroids), R, -1), scales,
                   float(layout["router_shrink"]))

    def scores(self, x, block=512):
        x = np.asarray(x, dtype=np.float32)
        K = len(self.c)
        out = np.empty((len(x), K), np.float64)
        for s in range(0, len(x), block):
            xs = x[s:s + block].astype(np.float64)
            sc = xs @ self.c.T
            if self.l2:
                sc = 2 * sc - self.c_norm
            if self.R:
                su = (xs @ self.codes_flat.T).reshape(len(xs), K, self.R)
                su = su * self.scales.astype(np.float64)[None, :, None]
                if self.l2:
                    su = 2 * su - self.u_norm[None]
                sc = (1 - self.shrink) * su.max(2) + self.shrink * sc
            out[s:s + block] = sc
        return out

    def save(self, folder, perm):
        """Router files for clusters renumbered by perm (none for R = 0)."""
        for f in ("subcentroids.i8bin", "subcentroid_scales.fbin"):
            (Path(folder) / f).unlink(missing_ok=True)
        if self.R:
            K, R, D = self.codes.shape
            write_bin(Path(folder) / "subcentroids.i8bin",
                      self.codes[perm].reshape(K * R, D))
            write_bin(Path(folder) / "subcentroid_scales.fbin", self.scales[perm][:, None])


def best_per_bucket(scores, colour, C):
    """Highest-scoring cluster of each bucket per query (nearest_per_bucket
    for router scores)."""
    out = np.full((len(scores), C), -1, np.int64)
    for b in range(C):
        members = np.flatnonzero(colour == b)
        if len(members):
            out[:, b] = members[np.argmax(scores[:, members], axis=1)]
    return out


# -------------------------------------------------------------------------- build


def num_clusters(N, factor=1.0):
    return max(K_MULTIPLE, K_MULTIPLE * round(factor * math.sqrt(N) / K_MULTIPLE))


def build(
    name,
    xb,
    xq,
    qrels,
    metric_name,
    out_root,
    target=0.9,
    chunks=None,
    balance=1.1,
    refine=3,
    k_factor=1.0,
    niter=20,
    seed=42,
    train_per_centroid=128,
    truth=None,
    prime=65537,
    tune=None,
    router_reps=ROUTER_REPS,
):
    """Cluster, fill, place and save one dataset's IVF index; returns its folder.
    `tune` = (queries, exhaustive top-10) chooses the chunk count; without it,
    held-out database vectors do (fine when queries resemble the database)."""
    import faiss

    def log(msg):
        print(f"[ivf] {name}: {msg}", flush=True)

    metric = faiss.METRIC_L2 if metric_name == "l2" else faiss.METRIC_INNER_PRODUCT
    N, D = xb.shape
    K = num_clusters(N, k_factor)
    log(f"N={N:,} D={D} K={K:,} metric={metric_name} target recall={target}")
    t0 = time.time()
    centroids, assign, cand, cost, M, in_nearest = train_balanced(
        xb, K, metric, balance, refine, niter, seed, train_per_centroid, log
    )
    rows, sizes, filled = fill_rows(assign, cand, cost, K, M)
    del assign, cand, cost
    topped = top_up(rows, centroids, xb, metric)
    empty = int((rows < 0).sum())
    log(
        f"{K} clusters x {M} rows: {filled + topped:,} rows filled with duplicates "
        f"({topped:,} by top-up), {empty:,} left empty ({time.time() - t0:.0f}s)"
    )
    build_meta = {
        "dataset": name,
        "balance": balance,
        "refine": refine,
        "k_factor": k_factor,
        "seed": seed,
        "in_nearest": round(in_nearest, 4),
        "members": {"min": int(sizes.min()), "max": int(sizes.max())},
        "rows_filled": filled + topped,
        "rows_topped_up": topped,
        "rows_empty": empty,
        "stored_rows_per_point": round(K * M / N, 4),
        "cluster_s": round(time.time() - t0, 1),
    }
    return place_and_save(name, xb, xq, qrels, rows, centroids, metric_name,
                          out_root, build_meta, target, chunks, seed, truth, prime,
                          tune, log, router_reps=router_reps)


def replace(folder, xb, xq, qrels, target=0.9, chunks=None, truth=None,
            prime=65537, tune=None, keep_source=False, router_reps=ROUTER_REPS):
    """Choose the chunk count and placement again for a saved index, reusing its
    clusters (no re-clustering) and its router (built with router_reps
    sub-centroids when the folder has none and router_reps > 0). The new index
    replaces `folder`, unless it is for a different prime or keep_source is set
    (then both are kept)."""
    folder = Path(folder)
    meta = json.loads((folder / "meta.json").read_text())
    name = meta["dataset"]

    def log(msg):
        print(f"[ivf] {name}: {msg}", flush=True)

    rows = np.array(read_bin(folder / "clusters.ibin", np.int32))
    centroids = np.array(read_bin(folder / "centroids.fbin", np.float32))
    keep = ("dataset", "balance", "refine", "k_factor", "seed", "in_nearest",
            "members", "rows_filled", "rows_topped_up", "rows_empty",
            "stored_rows_per_point", "cluster_s")
    build_meta = {k: meta[k] for k in keep if k in meta}
    log(f"re-placing {folder.name} ({len(rows)} clusters x {rows.shape[1]} rows)")
    router = Router.from_folder(folder, meta["metric"], centroids)
    new = place_and_save(name, xb, xq, qrels, rows, centroids, meta["metric"],
                         folder.parent, build_meta, target, chunks,
                         meta.get("seed", 42), truth, prime, tune, log,
                         router=router if router.R else None, router_reps=router_reps)
    if (new.resolve() != folder.resolve() and not keep_source
            and meta.get("prime", DEFAULT_PRIME) == prime):
        shutil.rmtree(folder)
    return new


def place_and_save(name, xb, xq, qrels, rows, centroids, metric_name, out_root,
                   build_meta, target, chunks, seed, truth, prime, tune, log,
                   router=None, router_reps=ROUTER_REPS):
    """Choose C (the fewest chunks reaching `target` with client quantization
    and routing), place clusters into chunks, measure the real queries and save
    the index. `router` (in the order of `rows`) is built when not given."""
    import faiss

    t0 = time.time()
    metric = faiss.METRIC_L2 if metric_name == "l2" else faiss.METRIC_INNER_PRODUCT
    N, D = xb.shape
    K, M = rows.shape
    center, radius = database_center(xb)
    quant = Quant(prime, D, center, radius)
    log(f"quantization: query S={quant.sq}, database S={quant.sx} (score-aware"
        + (f", centred, radius {radius:.3f})" if center is not None else ")"))
    index, quantizer = filled_ivf(xb, rows, centroids, metric, quant)
    if router is None:
        if router_reps:
            t = time.time()
            router = Router(centroids, metric_name, *sub_centroids(xb, rows, router_reps, seed))
            log(f"router: {router_reps} sub-centroids per cluster ({time.time() - t:.0f}s)")
        else:
            router = Router(centroids, metric_name)

    if tune is not None:  # dedicated tuning queries (e.g. MS MARCO train)
        xv, truth_v = np.ascontiguousarray(tune[0]), tune[1]
        exclude, selection = None, f"tuning queries (n={len(xv)})"
    else:  # held-out database vectors; self excluded from truth and results
        rng = np.random.default_rng(seed + 1)
        exclude = np.sort(rng.choice(N, min(N, VALIDATION), replace=False))
        xv = np.ascontiguousarray(xb[exclude])
        truth_v = [
            [int(i) for i in r if i != v][:TOPK]
            for r, v in zip(exact_knn(xv, xb, TOPK + 1, metric), exclude)
        ]
        selection = f"database vectors (n={len(xv)})"
    scores_v = router.scores(xv)
    xv_q = quant.queries(xv)
    tried, colours = {}, {}

    def evaluate(C):
        if C not in tried:
            colours[C] = place_clusters(quantizer, xb, C, seed)
            lists_v = best_per_bucket(scores_v, colours[C], C)
            tried[C] = recall_exact(search_lists(index, xv_q, lists_v, exclude), truth_v)
            log(f"C={C}: {chunk_layout(K, C)[0]} clusters/chunk, "
                f"selection recall {tried[C]:.3f}")
        return tried[C]

    # Fewest chunks: B = ceil(K/C) clusters of D columns may not exceed MAX_WIDTH.
    c_min = next(c for c in range(1, K + 1)
                 if chunk_layout(K, c)[0] * D <= MAX_WIDTH and chunk_layout(K, c)[1] == c)
    if chunks:
        C = chunk_layout(K, chunks)[1]
        if chunk_layout(K, C)[0] * D > MAX_WIDTH:
            raise SystemExit(f"{name}: {chunks} chunks give chunks over {MAX_WIDTH} columns")
        evaluate(C)
    else:
        # Geometric search for a passing C, then bisection on the integers below it
        # (chunk counts that do not tile K are mapped to ones that do).
        def tiling_counts(a, b):  # chunk counts in (a, b) that tile K
            return sorted({chunk_layout(K, c)[1] for c in range(a + 1, b)} - {a, b})

        lo, C = None, c_min
        while evaluate(C) < target:
            lo = C
            if C >= K:
                raise SystemExit(f"{name}: no chunk count reaches recall {target}")
            C = (tiling_counts(C, min(K, max(C + 1, math.ceil(C * 1.25))) + 1) or [K])[-1]
        hi = C
        between = tiling_counts(lo, hi) if lo is not None else []
        while between:  # bisection: recall grows with C
            mid = between[len(between) // 2]
            if evaluate(mid) >= target:
                hi, between = mid, [c for c in between if c < mid]
            else:
                lo, between = mid, [c for c in between if c > mid]
        C = hi
    colour = colours[C]

    # Real queries, for the record: quantized (what the client gets) and float.
    lists_q = best_per_bucket(router.scores(xq), colour, C)
    ids = search_lists(index, quant.queries(xq), lists_q)
    if truth is None:
        truth = exact_knn(xq, xb, TOPK, metric)
    test_recall = recall_exact(ids, truth)
    rq, mq = qrels_metrics(ids, qrels)
    del index
    float_index, _ = filled_ivf(xb, rows, centroids, metric)
    float_recall = recall_exact(search_lists(float_index, xq, lists_q), truth)
    del float_index
    log(
        f"chose C={C}: query recall {test_recall:.3f} (float {float_recall:.3f}), "
        f"qrels recall {rq:.3f}, MRR@10 {mq:.3f}"
    )

    # Renumber clusters so chunk c holds clusters c*B .. c*B+B-1, then save.
    perm = np.argsort(colour, kind="stable")
    B = chunk_layout(K, C)[0]
    assert (colour[perm] == np.arange(K) // B).all()
    folder = Path(out_root) / f"K={K}.C={C}.bal={build_meta.get('balance')}"
    if prime != DEFAULT_PRIME:   # one index per prime: C depends on the quantization
        folder = folder.with_name(f"{folder.name}.p={prime}")
    folder.mkdir(parents=True, exist_ok=True)
    for stale in folder.glob("impress_state.bin*"):  # placement changed
        stale.unlink()
    write_bin(folder / "clusters.ibin", rows[perm])
    write_bin(folder / "centroids.fbin", centroids[perm].astype(np.float32))
    (folder / "center.fbin").unlink(missing_ok=True)
    if center is not None:
        write_bin(folder / "center.fbin", center[None, :])
    router.save(folder, perm)
    layout = {
        "metric": metric_name,
        "chunks": C,
        "chunk_B": B,
        "clusters": K,
        "rows": M,
        "dim": D,
        "points": N,
        "radius": repr(float(radius)),
        "router_reps": router.R,
        "router_shrink": router.shrink,
    }
    (folder / "index.txt").write_text("".join(f"{k} {v}\n" for k, v in layout.items()))
    meta = {
        **build_meta,
        **layout,
        "target_recall": target,
        "selection": selection,
        "chunks_fixed": chunks is not None,   # --chunks (a sweep point), not chosen
        "selection_recall": {str(c): round(r, 4) for c, r in tried.items()},
        "prime": prime,
        "rounding": "score-aware",
        "query_scale": quant.sq,
        "database_scale": quant.sx,
        "centred": center is not None,
        "query_recall": round(test_recall, 4),
        "query_recall_float": round(float_recall, 4),
        "qrels_recall": round(rq, 4),
        "qrels_mrr": round(mq, 4),
        "queries": len(xq),
        "place_s": round(time.time() - t0, 1),
    }
    (folder / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    log(f"saved {folder} ({time.time() - t0:.0f}s placement)")
    return folder


# ------------------------------------------------------------------- quality

_POPCOUNT = np.array([bin(m).count("1") for m in range(1 << TOPK)], np.int64)


def truth_masks(rows, truth):
    """(Q, K) uint16: bit j of [q, k] is set when cluster k stores truth[q, j]
    (filled rows may replicate a document in several clusters)."""
    K, M = rows.shape
    flat = rows.ravel()
    keep = np.flatnonzero(flat >= 0)
    order = np.argsort(flat[keep], kind="stable")
    docs, clusters = flat[keep][order], keep[order] // M
    t = np.asarray(truth)[:, :TOPK].astype(docs.dtype).ravel()
    lo, hi = np.searchsorted(docs, t, "left"), np.searchsorted(docs, t, "right")
    masks = np.zeros((len(truth), K), np.uint16)
    for f in range(len(t)):
        q, j = divmod(f, TOPK)
        masks[q, clusters[lo[f]:hi[f]]] |= np.uint16(1 << j)
    return masks


def bin_oracle(masks, colour, fallback):
    """Per query, one cluster per bin whose stored rows hold the most of its
    exhaustive top-10 (a ceiling for any router on this placement; replicas
    count once). Exact: a DP over the 2^10 sets of covered neighbours, bin by
    bin. Bins with no top-10 neighbour keep the fallback's cluster."""
    out = np.array(fallback, np.int64, copy=True)
    n = 1 << TOPK
    for q in range(len(masks)):
        opts = {}
        for k in np.flatnonzero(masks[q]):
            opts.setdefault(int(colour[k]), {}).setdefault(int(masks[q, k]), int(k))
        reach = np.zeros(n, bool)
        reach[0] = True
        steps = []
        for b, choices in opts.items():
            src, new = np.flatnonzero(reach), reach.copy()
            par_s, par_c = np.full(n, -1, np.int64), np.full(n, -1, np.int64)
            for m, k in choices.items():   # one cluster per bin: all from src
                dst = src | m
                fresh = ~new[dst]
                new[dst[fresh]] = True
                par_s[dst[fresh]], par_c[dst[fresh]] = src[fresh], k
            reach = new
            steps.append((b, par_s, par_c))
        states = np.flatnonzero(reach)
        state = int(states[np.argmax(_POPCOUNT[states])])
        for b, par_s, par_c in reversed(steps):
            if par_c[state] >= 0:
                out[q, b], state = par_c[state], int(par_s[state])
    return out


def quality_sweep(folder, xb, xq, truth, qrels, chunk_counts, primes, log, seed=42):
    """Recall@10 (vs the exhaustive top-10) and MRR@10 (vs qrels) of the
    evaluation queries for a saved index's clusters, per chunk count C:
      exhaustive   the exhaustive top-10 itself (MRR ceiling)
      top-C        float, the C best clusters by router score (no chunks)
      placed       float, the best cluster of each chunk of a 1-copy placement,
                   by the index's router (sub-centroids when it has them)
      placed centroid   the same, routed by the centroids alone
      oracle       float, the same placement with each chunk's cluster chosen
                   from the exhaustive top-10 (bin_oracle): the routing ceiling
      random       float, the index's router with clusters assigned to chunks
                   at random (same chunk sizes): the placement ablation
      p=<prime>    placed, quantized for that prime as the client does (score-aware
                   database rounding, centred when that helps; equal to what the
                   encrypted search returns)
      p=<prime> nearest   the same with the earlier nearest rounding at one scale
    Returns rows {"C", "stage", "recall_exact", "mrr_at10"}."""
    import faiss

    meta = json.loads((Path(folder) / "meta.json").read_text())
    metric = faiss.METRIC_L2 if meta["metric"] == "l2" else faiss.METRIC_INNER_PRODUCT
    rows = np.array(read_bin(Path(folder) / "clusters.ibin", np.int32))
    centroids = np.array(read_bin(Path(folder) / "centroids.fbin", np.float32))
    K, D = len(rows), xb.shape[1]
    _, mrr = qrels_metrics(truth, qrels)
    out = [{"C": "", "stage": "exhaustive", "recall_exact": 1.0, "mrr_at10": mrr}]
    float_index, quantizer = filled_ivf(xb, rows, centroids, metric)
    router = Router.from_folder(folder, meta["metric"], centroids)   # as the client
    scores = router.scores(xq)
    centroid_scores = Router(centroids, meta["metric"]).scores(xq) if router.R else scores
    masks = truth_masks(rows, truth)
    order = np.argsort(-scores, axis=1, kind="stable")[:, :max(chunk_counts)]
    lists, colours = {}, {}
    for C in chunk_counts:
        ids = search_lists(float_index, xq, order[:, :C])
        out.append({"C": C, "stage": "top-C", "recall_exact": recall_exact(ids, truth),
                    "mrr_at10": qrels_metrics(ids, qrels)[1]})
        colours[C] = place_clusters(quantizer, xb, C, seed)
        lists[C] = best_per_bucket(scores, colours[C], C)
        perm = np.random.default_rng(seed + C).permutation(K)   # random placement
        random_colour = np.empty(K, np.int64)
        random_colour[perm] = np.arange(K) // chunk_layout(K, C)[0]
        for stage, probe in (
                ("placed", lists[C]),
                ("placed centroid", best_per_bucket(centroid_scores, colours[C], C)),
                ("oracle", bin_oracle(masks, colours[C], lists[C])),
                ("random", best_per_bucket(scores, random_colour, C))):
            ids = search_lists(float_index, xq, probe)
            out.append({"C": C, "stage": stage, "recall_exact": recall_exact(ids, truth),
                        "mrr_at10": qrels_metrics(ids, qrels)[1]})
        log(f"C={C}: " + ", ".join(f"{r['stage']} {r['recall_exact']:.3f}" for r in out[-5:]))
    del float_index
    center, radius = database_center(xb)
    for prime in primes:
        for quant, stage in ((Quant(prime, D, center, radius), f"p={prime}"),
                             (Quant(prime, D, aware=False), f"p={prime} nearest")):
            index, _ = filled_ivf(xb, rows, centroids, metric, quant)
            xq_q = quant.queries(xq)
            for C in chunk_counts:
                ids = search_lists(index, xq_q, lists[C])
                out.append({"C": C, "stage": stage, "recall_exact": recall_exact(ids, truth),
                            "mrr_at10": qrels_metrics(ids, qrels)[1]})
                log(f"C={C}: {stage} {out[-1]['recall_exact']:.3f}")
            del index
    return out
