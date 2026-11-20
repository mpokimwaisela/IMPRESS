#!/bin/bash
# The one-time setup cost table and the throughput figure: `run setup` for the
# three paper datasets and DEEP1B-100M (every stage; ~2 h, mostly k-means at
# 100M), and `run throughput` on DEEP1B-10M (PIM and CPU_FFLAS, 1-16 concurrent
# clients, no network emulation). Both time CPU-heavy work and use the DPUs:
# run alone on the machine.
# Usage: setsid -f nohup script/paper/extras.sh > benchmarks/results/extras.log 2>&1 < /dev/null
# Then:  script/impress.py plot setup-table throughput, and commit the new CSVs
cd /home/ubuntu/mpoki/IMPRESS || exit 1
I="stdbuf -oL /home/ubuntu/mpoki/.venv/bin/python script/impress.py"
step() { echo "=== $1 $(date -u '+%F %H:%M UTC')"; }
try() { "$@" || echo "=== FAILED: $* $(date -u '+%F %H:%M UTC')"; }

step "Setup cost: DEEP1B-10M, MS MARCO, TripClick, then DEEP1B-100M"
try $I run setup --label paper
try $I run setup --datasets deep1b-100M --label paper-100M

step "Throughput on DEEP1B-10M, PIM and CPU_FFLAS"
try $I run throughput --backend pim,cpu --datasets deep1b-10M --concurrency 1,2,4,8,16 \
    --duration 60 --warmup-s 5 --queries 32 --label deep1b-10M
step "all done"
