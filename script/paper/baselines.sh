#!/bin/bash
cd /home/ubuntu/mpoki/IMPRESS || exit 1
I="stdbuf -oL /home/ubuntu/mpoki/.venv/bin/python script/impress.py"
step() { echo "=== $1 $(date -u '+%F %H:%M UTC')"; }
try() { "$@" || echo "=== FAILED: $* $(date -u '+%F %H:%M UTC')"; }
B="--networks fast,slow --he-subsets 32,64,128 --latency-queries 20"

HE="--networks fast,slow --latency-queries 1"
step "HE-cluster: DEEP1B-10M and TripClick on all clusters"
try $I run baselines --system he-cluster --datasets deep1b-10M $HE --he-full --label paper-he-n1-deep1b-full
try $I run baselines --system he-cluster --datasets tripclick $HE --he-full --label paper-he-n1-tripclick-full
# MS MARCO's encrypted database (802 GiB) does not fit in memory, so its
# HE-cluster latency is extrapolated from 32, 64 and 128 clusters.
step "HE-cluster: MS MARCO extrapolated from 32/64/128 clusters"
try $I run baselines --system he-cluster --datasets ms_marco $HE --he-subsets 32,64,128 --label paper-he-n1-msmarco

step "Compass: MS MARCO ef_search sweep"
try $I run baselines --system compass --datasets ms_marco --compass-ef 12,24,48,96 $B \
    --label paper-compass-ef-msmarco
try $I run baselines --system compass --datasets ms_marco --compass-ef 30,36 $B \
    --label paper-compass-ef-near90-msmarco
step "Compass: DEEP1B-10M and TripClick at the retuned operating points"
try $I run baselines --system compass --datasets deep1b-10M --networks fast,slow \
    --compass-ef 24,32,40,56,80,128 --label paper-compass-tuned-deep1b
try $I run baselines --system compass --datasets tripclick --networks fast,slow \
    --compass-ef 8,12,16,24,36,72 --label paper-compass-tuned-tripclick

sudo -n tc qdisc del dev lo root 2>/dev/null
step "all done"
