#!/bin/bash
cd /home/ubuntu/mpoki/IMPRESS || exit 1
I="stdbuf -oL /home/ubuntu/mpoki/.venv/bin/python script/impress.py"
step() { echo "=== $1 $(date -u '+%F %H:%M UTC')"; }
try() { "$@" || echo "=== FAILED: $* $(date -u '+%F %H:%M UTC')"; }

step "Setup cost: DEEP1B-10M, MS MARCO, TripClick, then DEEP1B-100M"
try $I run setup --label paper
try $I run setup --datasets deep1b-100M --label paper-100M

step "all done"
