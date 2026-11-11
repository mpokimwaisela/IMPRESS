#!/usr/bin/env python3
"""Tables: the parameters of the evaluation.

  params_system   settings shared by every run: EMVP security, primes and
                  kernels, bin selection, PIM / CPU configuration, networks,
                  baselines.
  params_full     one column per dataset: size, the chosen IVF index (clusters
                  K, largest cluster m, bins B, clusters per bin C), the EMVP
                  parameters of one bin (l_bin, k_bin, block b, s_bin; derived
                  exactly as src/emvp/src/utils/utils.cpp Prms() does and checked
                  against a run log), quantization scales, and the baselines'
                  settings (Compass ef_search swept / chosen, HE-cluster
                  clusters).
  params_full     the per-dataset table above (appendix / artifact).
  params_emvp     optional one-column table: l_bin, k_bin, b, s_bin per dataset.
  params_table    for the paper (one column): dataset, N, D, test queries;
                  the DEEP1B subsets share a row. K and B go in the text.
Index values come from datasets/<name>/ivf/*/meta.json, baseline values from
datasets/<name>/compass/*.json and the `run baselines` results. Writes
params_{system,table}.{csv,tex} next to the figures.
"""
import csv
import json
import math

from common import PLOTS, ROOT, baseline_rows
from summary_table import compass_row

DATASETS = [("deep1b-1M", "DEEP1B-1M"), ("deep1b-10M", "DEEP1B-10M"),
            ("deep1b-20M", "DEEP1B-20M"), ("deep1b-50M", "DEEP1B-50M"),
            ("deep1b-100M", "DEEP1B-100M"), ("ms_marco", "MS MARCO"),
            ("tripclick", "TripClick")]
SECURITY, EXPANSION = 128.0, 1.25


# ---------------------------------------------------------------- EMVP (Prms)
def _secure(sec, k, n, b):
    """eprint 2025/858 §7.4, fixed blocks of size b (utils.cpp FixedBlockSecure)."""
    if b < 2 or k < 1:
        return False
    d = (k + b - 2) // (b - 1)
    attack = (d - 1) * math.log2(b) + math.log2(min(b, d))
    return attack >= sec and (n / b + 1.0) * k - n > sec


def emvp_params(ll, sec=SECURITY, f=EXPANSION):
    """(l, k, s, b) of one bin of ll plaintext columns; n = l + k = s * b."""
    if sec == 128.0 and f == 1.25 and ll == 49152:
        return 49152, 13312, 61, 1024
    b = math.floor(f) + 1
    k = math.ceil(sec * (b - 1) / math.log2(b))
    l_loc = math.floor(k / (f - 1.0))
    if l_loc < ll:
        l_loc = ll
        n0 = math.floor(f * l_loc)
        k = n0 - l_loc
        for cand in range(b, k + 1):
            if _secure(sec, k, n0, cand):
                b = cand
    n = -(-(k + l_loc) // b) * b
    k = n - l_loc
    assert _secure(sec, k, n, b)
    return l_loc, k, n // b, b


# ---------------------------------------------------------------- data
def index_meta(ds, prime):
    """meta.json of the chosen (not fixed-B) index at this prime."""
    for folder in sorted((ROOT / "datasets" / ds / "ivf").glob("K=*")):
        meta = json.loads((folder / "meta.json").read_text())
        if meta.get("prime", 65537) == prime and not meta.get("chunks_fixed"):
            return meta
    return None


def he_clusters(ds, base):
    if not any(r["system"] == "he-cluster" and r["dataset"] == ds for r in base):
        return None
    cfg = json.loads((ROOT / "datasets" / ds / "compass" / "cluster_config.json").read_text())
    return f"{next(iter(cfg.values()))['nc']:,}"


def compass_ef(ds, base):
    efs = sorted({int(r["ef_search"]) for r in base if r["system"] == "compass"
                  and r["dataset"] == ds and r.get("ef_search")})
    if not efs:
        return None
    chosen = compass_row(base, ds, "fast")
    pick = chosen.get("ef_search") if chosen else ""
    span = f"{efs[0]}--{efs[-1]}" if len(efs) > 1 else str(efs[0])
    return f"{span} ({pick})" if len(efs) > 1 else span


def check_against_log():
    """deep1b-10M, B = 27: the client log reports n = 369495, s = 2295."""
    m = index_meta("deep1b-10M", 65537)
    l, k, s, b = emvp_params(m["chunk_B"] * m["dim"])
    bins = -(-m["clusters"] // m["chunk_B"])
    assert m["chunks"] == 27 and bins * (l + k) == 369495 and bins * s == 2295, (l, k, s, b)


# ---------------------------------------------------------------- tables
def short(n):
    return f"{n / 1e6:.0f}M" if n % 1_000_000 == 0 else f"{n / 1e6:.2f}M"


def write(stem, header, rows, tex):
    with open(PLOTS / f"{stem}.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    (PLOTS / f"{stem}.tex").write_text("\n".join(tex) + "\n")
    print("Saved:", PLOTS / f"{stem}.csv", PLOTS / f"{stem}.tex")


def system_table():
    rows = [
        ("EMVP", "Security level", r"128 bits (fixed-block split-LSN, 2025/858 \S7.4)"),
        ("", r"Expansion $f$", r"1.25 ($n_\mathrm{bin} \approx 1.25\,\ell_\mathrm{bin}$)"),
        ("", r"Primes $p$", r"$2^{16}{+}1$ (Fermat kernel, 16-bit storage; default); "
                            r"$7\cdot 2^{20}{+}1$ (Limb kernel, 32-bit)"),
        ("Index", "Clusters", r"balanced $k$-means, $\le 1.1\times$ mean size"),
        ("", r"Bins $B$", r"fewest with Recall@10 $\ge 0.9$ at $p$, chosen on 1,000 "
                          r"database vectors (not the test queries)"),
        ("", "Quantization", r"anisotropic rounding ($T = 0.9$); centred for text"),
        ("", "Results", r"top-$k$, $k = 10$"),
        ("PIM", "DPUs", r"509 of 512 (4 DIMMs, 8 ranks; 3 disabled), 16 tasklets"),
        ("", "Kernel tiling", r"query chunk $c = 256$ elements, tile of 256 rows"),
        ("CPU", "Server", r"2$\times$ Xeon Silver 4216, 16 threads; AVX2 EMVP backend"),
        ("Network", "Fast / slow", r"3~Gb/s, 1~ms RTT / 400~Mb/s, 80~ms RTT"),
        ("Compass", "Index / ORAM", r"HNSW ($M$ = 64 DEEP1B, 128 text); Ring ORAM, "
                                    r"32 real + 64 dummy slots, eviction every 36"),
        ("HE-cluster", "BFV", r"$N = 8192$, default modulus, 37-bit plaintext prime; "
                              r"fitted from 32/64/128-cluster subsets"),
    ]
    tex = [r"\begin{tabular}{l l p{0.55\linewidth}}", r"\toprule",
           r" & Parameter & Value \\", r"\midrule"]
    for i, (grp, k, v) in enumerate(rows):
        if grp and i:
            tex.append(r"\midrule")
        tex.append(f"{grp} & {k} & {v} \\\\")
    tex += [r"\bottomrule", r"\end{tabular}"]
    write("params_system", ["group", "parameter", "value"], rows, tex)


def dataset_table():
    base = baseline_rows()
    cols = []
    for ds, name in DATASETS:
        m = index_meta(ds, 65537)
        if m is None:
            continue
        l, k, s, b = emvp_params(m["chunk_B"] * m["dim"])
        limb = index_meta(ds, 7340033)
        cols.append({
            "dataset": name, "N": short(m["points"]), "D": m["dim"],
            "metric": "L2" if m["metric"] == "l2" else "IP", "queries": f"{m['queries']:,}",
            "K": f"{m['clusters']:,}", "m": f"{m['rows']:,}", "B": m["chunks"],
            "C": m["chunk_B"], "l_bin": f"{l:,}", "k_bin": f"{k:,}", "b": b, "s_bin": s,
            "s": f"{m['chunks'] * s:,}",
            "scales": f"{m['query_scale']} / {m['database_scale']}",
            "B_limb": limb["chunks"] if limb else None,
            "compass_ef": compass_ef(ds, base), "he_nc": he_clusters(ds, base),
        })
    spec = [  # (group, row label, key)
        ("Data", r"Vectors $N$", "N"), ("", r"Dimension $D$", "D"), ("", "Metric", "metric"),
        ("", "Test queries", "queries"),
        ("Index", r"Clusters $K$", "K"), ("", r"Largest cluster $m$ (rows)", "m"),
        ("", r"Bins $B$ ($p = 65537$)", "B"), ("", r"Clusters per bin $C$", "C"),
        ("", r"Bins $B$ ($p = 7340033$)", "B_limb"),
        ("EMVP (one bin)", r"Columns $\ell_\mathrm{bin} = C D$", "l_bin"),
        ("", r"Redundancy $k_\mathrm{bin}$", "k_bin"), ("", r"Block size $b$", "b"),
        ("", r"Blocks $s_\mathrm{bin}$", "s_bin"),
        ("", r"Response rows $s = B s_\mathrm{bin}$", "s"),
        ("Quantization", r"Scales $S_q$ / $S_x$", "scales"),
        ("Baselines", r"Compass ef\_search (chosen)", "compass_ef"),
        ("", "HE-cluster clusters", "he_nc"),
    ]
    tex = [r"\begin{tabular}{l l " + "r" * len(cols) + "}", r"\toprule",
           " & & " + " & ".join(c["dataset"] for c in cols) + r" \\", r"\midrule"]
    rows = []
    for i, (grp, label, key) in enumerate(spec):
        if grp and i:
            tex.append(r"\midrule")
        vals = ["--" if c[key] is None else str(c[key]) for c in cols]
        tex.append(f"{grp} & {label} & " + " & ".join(vals) + r" \\")
        rows.append([label] + vals)
    tex += [r"\bottomrule", r"\end{tabular}"]
    write("params_full", ["parameter"] + [c["dataset"] for c in cols], rows, tex)
    return cols


def paper_table(cols):
    """The table for the paper (one column): dataset, N, D, test queries. The
    DEEP1B subsets share one row (same D and queries); K (about sqrt N) and B
    are given in the text."""
    by = {c["dataset"]: c for c in cols}
    deep = [c for c in cols if c["dataset"].startswith("DEEP1B")]
    sizes = ", ".join(c["N"].rstrip("M") for c in deep) + "M"
    rows = [["DEEP1B", sizes, str(deep[0]["D"]), deep[0]["queries"]]]
    for name in ("MS MARCO", "TripClick"):
        c = by[name]
        n = float(c["N"].rstrip("M"))
        rows.append([name, f"{n:.1f}M", str(c["D"]), c["queries"]])
    header = ["Dataset", "$N$", "$D$", "Queries"]
    tex = [r"\begin{tabular}{@{}l r r r@{}}", r"\toprule", " & ".join(header) + r" \\",
           r"\midrule"]
    tex += [" & ".join(r) + r" \\" for r in rows]
    tex += [r"\bottomrule", r"\end{tabular}"]
    write("params_table", header, rows, tex)
    for r in rows:
        print("  " + " | ".join(r))


def emvp_table(cols):
    """Optional one-column table: the EMVP parameters of one bin per dataset."""
    header = ["Dataset", r"$\ell_\mathrm{bin}$", r"$k_\mathrm{bin}$", "$b$", r"$s_\mathrm{bin}$"]
    rows = [[c["dataset"], c["l_bin"], c["k_bin"], str(c["b"]), str(c["s_bin"])] for c in cols]
    tex = [r"\begin{tabular}{@{}l r r r r@{}}", r"\toprule", " & ".join(header) + r" \\",
           r"\midrule"] + [" & ".join(r) + r" \\" for r in rows] + [r"\bottomrule",
                                                                    r"\end{tabular}"]
    write("params_emvp", header, rows, tex)


def main():
    check_against_log()
    system_table()
    cols = dataset_table()
    paper_table(cols)
    emvp_table(cols)


if __name__ == "__main__":
    main()
