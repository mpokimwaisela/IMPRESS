#!/usr/bin/env python3
"""Table: persistent client and server state per system and dataset.

  IMPRESS     client = impress_state.bin of the chosen p = 65537 index (secret
              seed, EMVP parameters, K x D centroids, row -> document ids);
              server = the encrypted matrix held in DPU MRAM: the payload's
              m x n field elements at 2 bytes (Fermat kernel stores 16 bits);
              in parentheses at 4 bytes (32-bit elements, e.g. p = 7340033).
  Compass     client = datasets/<name>/compass/snap/client (position map, block
              mapping, metadata, graph cache); server = snap/server (Ring ORAM
              buckets).
  HE-cluster  client = its faiss centroid index and its cluster -> document-id
              assignment, which it needs to name its results, as IMPRESS keeps
              its row -> document-id map (+ the BFV secret key, under 1 MB);
              Compass's prototype keeps the assignment on the server and scores
              offline. Server = the encrypted database it keeps in memory:
              nc x (node_per_cluster / (8192 / D) + 1) BFV ciphertexts of
              2 x 8192 x 4 x 8 bytes (degree 8192, four data primes).
  plaintext   N x D float32, for reference.
Writes state_sizes.csv and state_sizes.tex next to the figures.
"""
import csv
import json
import struct

from common import PLOTS, ROOT

DATASETS = [("deep1b-10M", "DEEP1B-10M"), ("ms_marco", "MS MARCO"), ("tripclick", "TripClick"),
            ("deep1b-50M", "DEEP1B-50M"), ("deep1b-100M", "DEEP1B-100M")]
PRIME = 65537
BFV_CT = 2 * 8192 * 4 * 8   # bytes per fresh ciphertext


def size(path):
    path = ROOT / path
    if path.is_dir():
        return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())
    return path.stat().st_size if path.exists() else None


def impress(ds):
    """(client bytes, server bytes at 16 / 32 bits, N, D) of the chosen
    p = 65537 index."""
    for folder in sorted((ROOT / "datasets" / ds / "ivf").glob("K=*")):
        meta = json.loads((folder / "meta.json").read_text())
        if meta.get("prime", PRIME) == PRIME and not meta.get("chunks_fixed"):
            state = folder / "impress_state.bin"
            if not state.exists():
                return None
            payload = state.with_name(state.name + ".payload.bin").stat().st_size
            return (state.stat().st_size, payload // 4 * 2, payload, meta["points"],
                    meta["dim"])
    return None


def he_cluster(ds):
    cfg_path = ROOT / "datasets" / ds / "compass" / "cluster_config.json"
    if not cfg_path.exists():
        return None
    cfg = next(iter(json.loads(cfg_path.read_text()).values()))
    per_ct = 8192 // cfg["dim"]
    cts = cfg["nc"] * (cfg["node_per_cluster"] // per_ct + 1)
    # Client: centroids to route + the cluster -> document-id assignment to name
    # its results (as IMPRESS's client keeps its row -> document-id map).
    client = sum(size(f"datasets/{ds}/compass/cluster/{f}") or 0
                 for f in ("centroids.index", "assignment.bin"))
    return client, cts * BFV_CT


def fmt(b):
    if b is None:
        return "--"
    for unit, scale in (("GB", 1e9), ("MB", 1e6), ("KB", 1e3)):
        if b >= scale:
            return f"{b / scale:.1f} {unit}" if b < 100 * scale else f"{b / scale:.0f} {unit}"
    return f"{b} B"


def main():
    rows = []
    for ds, name in DATASETS:
        imp = impress(ds)
        if imp is None:
            continue
        client, server, server32, n, d = imp
        comp_c = size(f"datasets/{ds}/compass/snap/client")
        comp_s = size(f"datasets/{ds}/compass/snap/server")
        he = he_cluster(ds) or (None, None)
        rows.append({"dataset": name, "plaintext": n * d * 4,
                     "impress_client": client, "impress_server": server,
                     "impress_server_32bit": server32,
                     "compass_client": comp_c, "compass_server": comp_s,
                     "he_client": he[0], "he_server": he[1]})
    with open(PLOTS / "state_sizes.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    lines = [r"\begin{tabular}{l r rr rr rr}", r"\toprule",
             r" & Plaintext & \multicolumn{2}{c}{\sys} & \multicolumn{2}{c}{Compass} "
             r"& \multicolumn{2}{c}{HE-cluster} \\",
             r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}\cmidrule(lr){7-8}",
             r"Dataset & DB & Client & Server & Client & Server & Client & Server \\",
             r"\midrule"]
    for r in rows:
        cells = [r["dataset"], fmt(r["plaintext"]), fmt(r["impress_client"]),
                 f"{fmt(r['impress_server'])} ({fmt(r['impress_server_32bit'])})"]
        cells += [fmt(r[k]) for k in ("compass_client", "compass_server", "he_client",
                                      "he_server")]
        lines.append(" & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (PLOTS / "state_sizes.tex").write_text("\n".join(lines) + "\n")
    for r in rows:
        print(f"{r['dataset']:12s} " + "  ".join(f"{k}={fmt(v)}" for k, v in list(r.items())[1:]))
    print("Saved:", PLOTS / "state_sizes.csv", PLOTS / "state_sizes.tex")


if __name__ == "__main__":
    main()
