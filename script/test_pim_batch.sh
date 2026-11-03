#!/usr/bin/env bash
# CPU-reference correctness tests, not performance measurements.
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD_DIR="${PIM_BATCH_BUILD_DIR:-$ROOT_DIR/build}"
OUTPUT_DIR="${PIM_BATCH_TEST_OUTPUT:-$ROOT_DIR/benchmarks/pim_batch/validation}"
cmake -S "$ROOT_DIR/src" -B "$BUILD_DIR" -DENABLE_PIM=ON -DBUILD_EXPERIMENTS=ON
cmake --build "$BUILD_DIR" --target pim_batch_bench -j"$(nproc)"
mkdir -p "$OUTPUT_DIR"
BENCH="$BUILD_DIR/emvp/pim_batch_bench"

# Unroll tails, DMA padding, chunk boundaries, random fast path and p-1 guards.
for cols in 1 7 8 9 255 256 257 385 512 1025; do
  for mode in random edges; do
    extra=()
    if [[ "$mode" == edges ]]; then extra+=(--edge-values); fi
    "$BENCH" --dpus 4 --rows 79 --blocks 3 --block-cols "$cols" \
      --batch-sizes 1,2,3,7,16 --repetitions 2 --cpu-check --memory-check \
      --out "$OUTPUT_DIR/cols${cols}_${mode}.csv" "${extra[@]}"
  done
done

# Every runtime batch size, odd final query, multiple output tiles, idle DPUs.
"$BENCH" --dpus 4 --rows 79 --blocks 3 --block-cols 385 \
  --batch-sizes 1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16 \
  --repetitions 2 --cpu-check --out "$OUTPUT_DIR/all_batches.csv"
"$BENCH" --dpus 4 --rows 2051 --blocks 3 --block-cols 257 \
  --batch-sizes 1,2,3,16 --repetitions 2 --cpu-check --edge-values \
  --out "$OUTPUT_DIR/multiple_tiles.csv"
"$BENCH" --dpus 8 --rows 5 --blocks 3 --block-cols 9 \
  --batch-sizes 1,2,3,16 --repetitions 2 --cpu-check --edge-values \
  --out "$OUTPUT_DIR/idle_dpus.csv"
echo "All CPU-reference checks passed; results in $OUTPUT_DIR"
