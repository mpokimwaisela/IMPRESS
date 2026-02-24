# IVF Client/Server prototype

This folder provides a split IVF flow:
- Client trains centroids and keeps them locally.
- Client uploads per-centroid lists (ids + vectors) to server.
- During search, client chooses probe centroids and asks server to score with either `ip` or `l2`.
- Server returns unsorted `(id, score)` candidates; client ranks top-k.

## Build

```bash
cd vector/cpp/IVF_CLIENT_SERVER
make
```

## Run server

```bash
./ivf_cs_server --port 9090
```

## Build + upload index from client

```bash
./ivf_cs_client \
  --mode build \
  --host 127.0.0.1 --port 9090 \
  --corpus ../../data/msmarco_bge_m3_100k/corpus.f32 \
  --centroids-out ../../data/msmarco_bge_m3_100k/ivf_centroids.f32
```

Optional:
- `--n-clusters <int>` to force cluster count.
- `--target-list-size <int>` when cluster count is auto-selected.

## Search from client

```bash
./ivf_cs_client \
  --mode search \
  --host 127.0.0.1 --port 9090 \
  --queries ../../data/msmarco_bge_m3_100k/queries.f32 \
  --centroids ../../data/msmarco_bge_m3_100k/ivf_centroids.f32 \
  --n-probe 8 --k 10 --metric ip
```

Measure recall with qrels:

```bash
./ivf_cs_client \
  --mode search \
  --host 127.0.0.1 --port 9090 \
  --queries ../../data/msmarco_bge_m3_100k/queries.f32 \
  --centroids ../../data/msmarco_bge_m3_100k/ivf_centroids.f32 \
  --qrels ../../data/msmarco_bge_m3_100k/qrels.int.tsv \
  --n-probe 8 --k 10 --metric ip --measure-recall
```

Measure recall without qrels (brute-force baseline from corpus):

```bash
./ivf_cs_client \
  --mode search \
  --host 127.0.0.1 --port 9090 \
  --queries ../../data/msmarco_bge_m3_100k/queries.f32 \
  --centroids ../../data/msmarco_bge_m3_100k/ivf_centroids.f32 \
  --corpus ../../data/msmarco_bge_m3_100k/corpus.f32 \
  --n-probe 8 --k 10 --metric ip --measure-recall
```

## Notes

- Current protocol is raw binary over TCP and assumes same-endian client/server.
- Search metric is selected per request by the client (`--metric ip|l2`).
- This is an in-memory prototype; server does not persist index to disk.
