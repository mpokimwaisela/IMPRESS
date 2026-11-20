#!/bin/bash
# Compass (OSDI'25) and HE-cluster baselines of the paper (the runs in
# benchmarks/results/baselines/). They do not depend on IMPRESS's index, so
# script/paper/impress.sh does not rerun them.
# Needs `impress.py prepare compass` and `make compass` first; Compass latency
# is measured under tc netem on loopback (sudo), so run it on an idle machine
# and never alongside script/paper/impress.sh (both use netem).
# Usage: setsid -f nohup script/paper/baselines.sh > benchmarks/results/baselines.log 2>&1 < /dev/null
cd /home/ubuntu/mpoki/IMPRESS || exit 1
I="stdbuf -oL /home/ubuntu/mpoki/.venv/bin/python script/impress.py"
step() { echo "=== $1 $(date -u '+%F %H:%M UTC')"; }
try() { "$@" || echo "=== FAILED: $* $(date -u '+%F %H:%M UTC')"; }
B="--networks fast,slow --he-subsets 32,64,128 --latency-queries 20"

step "HE-cluster: measured on the fast network, slow computed (linear fit over cluster subsets)"
try $I run baselines --system he-cluster --datasets deep1b-10M $B --label paper-he-deep1b
try $I run baselines --system he-cluster --datasets ms_marco $B --label paper-he-msmarco
try $I run baselines --system he-cluster --datasets tripclick $B --label paper-he-tripclick
try $I run baselines --system he-cluster --datasets deep1b-50M $B --label paper-he-scale

step "Compass: ef_search sweeps (presets: DEEP1B-10M 20, MS MARCO 48, TripClick 36)"
try $I run baselines --system compass --datasets deep1b-10M --compass-ef 20,40,80,160,320 $B \
    --label paper-compass-ef
try $I run baselines --system compass --datasets ms_marco --compass-ef 12,24,48,96 $B \
    --label paper-compass-ef-msmarco
try $I run baselines --system compass --datasets tripclick --compass-ef 10,18,36,72 $B \
    --label paper-compass-ef-tripclick

step "Compass near 0.9 Recall@10 (ef between the swept points bracketing 0.9)"
try $I run baselines --system compass --datasets deep1b-10M --compass-ef 112,128 $B \
    --label paper-compass-ef-near90-deep1b
try $I run baselines --system compass --datasets ms_marco --compass-ef 30,36 $B \
    --label paper-compass-ef-near90-msmarco
try $I run baselines --system compass --datasets tripclick --compass-ef 14,16 $B \
    --label paper-compass-ef-near90-tripclick

# Retuned operating points (compass.OPERATING, 2026-11-19): DEEP1B-10M ef_spec 8,
# ef_neighbor 24, 16-byte PQ; TripClick ef_spec 4, ef_neighbor 28.
step "Compass at the retuned operating points"
try $I run baselines --system compass --datasets deep1b-10M --networks fast,slow \
    --compass-ef 24,32,40,56,80,128 --label paper-compass-tuned-deep1b
try $I run baselines --system compass --datasets tripclick --networks fast,slow \
    --compass-ef 8,12,16,24,36,72 --label paper-compass-tuned-tripclick

sudo -n tc qdisc del dev lo root 2>/dev/null
step "all done"
