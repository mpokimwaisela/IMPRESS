#!/usr/bin/env bash
# Resident-matrix batch throughput; timings include packing and transfers.
set -euo pipefail
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD_DIR="${PIM_BATCH_BUILD_DIR:-$ROOT_DIR/build}"
OUTPUT="${PIM_BATCH_OUTPUT:-$ROOT_DIR/benchmarks/pim_batch/qps/results.csv}"
cmake -S "$ROOT_DIR/src" -B "$BUILD_DIR" -DENABLE_PIM=ON -DBUILD_EXPERIMENTS=ON
cmake --build "$BUILD_DIR" --target pim_batch_bench -j"$(nproc)"
mkdir -p "$(dirname "$OUTPUT")"
"$BUILD_DIR/emvp/pim_batch_bench" --kernel qps \
  --batch-sizes "${PIM_BATCH_SIZES:-1,2,4,8,16}" \
  --repetitions "${PIM_BATCH_REPETITIONS:-5}" \
  --db-gib "${PIM_BATCH_DB_GIB:-1}" \
  --l-cols "${PIM_BATCH_L_COLS:-16384}" \
  --dpus "${PIM_BATCH_DPUS:-0}" --out "$OUTPUT" "$@"
echo "Wrote $OUTPUT"
