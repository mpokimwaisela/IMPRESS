#!/bin/bash
cd /home/ubuntu/mpoki/IMPRESS || exit 1
P=/home/ubuntu/mpoki/.venv/bin/python
I="stdbuf -oL $P script/impress.py"
step() { echo "=== $1 $(date -u '+%F %H:%M UTC')"; }
try() { "$@" || echo "=== FAILED: $* $(date -u '+%F %H:%M UTC')"; }
DEEP=deep1b-1M,deep1b-10M,deep1b-20M,deep1b-50M
NETS=fast,slow
CPU="--backend cpu --queries 20 --warmup 0"

step "Checks: sudo, no netem left on loopback, binaries"
sudo -n tc qdisc show dev lo || { echo "=== FAILED: passwordless sudo"; exit 1; }
sudo -n tc qdisc show dev lo | grep -q netem && { echo "=== FAILED: netem active on lo (another run?)"; exit 1; }
$P - <<'PY' || exit 1
import sys; sys.path.insert(0, "script")
from impress import build
build.ensure("default", ["client", "server"])
build.ensure("fflas", ["client", "server"])
PY

if [ "${WITH_QUALITY:-0}" = 1 ]; then
  step "Plaintext quality curves (recall breakdown, recall columns)"
  try $I run quality --datasets deep1b-10M,ms_marco,tripclick --label paper
fi

step "Figure 9b prime trade-off and Figure 10 DPU/tasklet scaling (pim-kernels, DEEP1B-10M shape)"
try $I run pim-kernels --queries 10 --label primes --cpu
try $I run pim-kernels --queries 10 --label dpus --primes 65537 --dpus 128,192,256,384,0
try $I run pim-kernels --queries 10 --label dpus-rows --primes 65537 --dpus 128,192,256,384,0 \
    --kernels dpu_gemv_fermat16 --pim-split rows
K=""
for t in 1 2 4 8 12; do K="$K,dpu_gemv_t$t,dpu_gemv_rns_t$t,dpu_gemv_fermat16_t$t,dpu_gemv_p24_t$t"; done
try $I run pim-kernels --queries 10 --label tasklets --primes 65537 --kernels "dpu_gemv,dpu_gemv_rns$K"

step "Figure 9 kernel speedup: PIM Generic / Fermat / Limb (1M-50M) and RNS (1M-20M), server Answer"
try $I run search --backend pim --datasets $DEEP --queries 10 \
    --pim-kernel dpu_gemv,dpu_gemv_fermat16,dpu_gemv_p24 --network fast --label emvp-comp-q10
try $I run search --backend pim --datasets deep1b-1M,deep1b-10M,deep1b-20M --queries 10 \
    --pim-kernel dpu_gemv_rns --network fast --label emvp-comp-q10-rns

step "Figures 7 and 9 end-to-end, p = 65537: PIM Fermat and CPU_FFLAS, 1M-100M"
try $I run search --backend pim --prime 65537 --pim-kernel dpu_gemv_fermat16 \
    --datasets $DEEP,deep1b-100M --queries 10 --network $NETS --label e2e-p65537-pim
try $I run search $CPU --prime 65537 --datasets $DEEP,deep1b-100M \
    --network $NETS --label e2e-p65537-cpu

step "Figure 8 CPU thread scaling (CPU_FFLAS Answer at 10M and 50M; figure draws 1, 4, 16, 64)"
for t in 1 4 16 64; do
  try $I run search $CPU --server-threads $t --datasets deep1b-10M,deep1b-50M \
      --network fast --label cputhreads-t$t
done

step "Summary table: IMPRESS on CPU (CPU_FFLAS) at each dataset's chosen bins"
for dc in deep1b-10M:32 ms_marco:74 tripclick:30; do
  ds=${dc%%:*} C=${dc#*:}
  try $I run search $CPU --prime 65537 --chunks $C --datasets $ds \
      --network $NETS --label cpu-$ds-p65537-C$C
done

step "Figure 12 quality-latency sweep and summary table (PIM, 50 queries per point)"
for ds in deep1b-10M ms_marco tripclick; do
  for pk in 65537:dpu_gemv_fermat16 7340033:dpu_gemv_p24; do
    prime=${pk%%:*} kernel=${pk#*:}
    suffix=""; [ $prime = 7340033 ] && suffix=".p=7340033"
    for dir in datasets/$ds/ivf/K=*.C=*.bal=1.1$suffix; do
      [ -d "$dir" ] || continue
      case "$dir" in *p=7340033) [ $prime = 65537 ] && continue ;; esac
      C=$(basename "$dir" | sed -E 's/.*\.C=([0-9]+)\..*/\1/')
      try $I run search --backend pim --pim-kernel $kernel --prime $prime --chunks $C \
          --datasets $ds --queries 50 --network $NETS --label qsweep-$ds-p$prime-C$C
    done
  done
done

sudo -n tc qdisc show dev lo
step "all done"
