#!/usr/bin/env bash
# CPU-validated boundary suite for the separate throughput kernel.
set -euo pipefail
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD_DIR="${PIM_BATCH_BUILD_DIR:-$ROOT_DIR/build}"
OUTPUT_DIR="${PIM_BATCH_TEST_OUTPUT:-$ROOT_DIR/benchmarks/pim_batch/qps/validation}"
DPUS="${PIM_BATCH_DPUS:-64}"
if [[ ! "$DPUS" =~ ^[1-9][0-9]*$ ]]; then
  echo "PIM_BATCH_DPUS must be positive for the correctness suite" >&2
  exit 2
fi
cmake -S "$ROOT_DIR/src" -B "$BUILD_DIR" -DENABLE_PIM=ON -DBUILD_EXPERIMENTS=ON
cmake --build "$BUILD_DIR" --target pim_batch_bench -j"$(nproc)"
mkdir -p "$OUTPUT_DIR"
BENCH="$BUILD_DIR/emvp/pim_batch_bench"
run_case() {
  local name="$1"
  shift
  timeout --kill-after=5s "${PIM_BATCH_TEST_TIMEOUT:-120s}" \
    "$BENCH" --kernel qps --dpus "$DPUS" --cpu-check \
    --repetitions 2 --out "$OUTPUT_DIR/$name.csv" "$@"
}
# Every tasklet has work, including the affected rank's logical DPU 34.
ROWS=$((DPUS * 33 + 3))
for cols in 1 2 3 7 8 9 127 128 129 255 256 257 385 512 1025; do
  for mode in random edges; do
    extra=()
    if [[ "$mode" == edges ]]; then extra+=(--edge-values); fi
    run_case "cols${cols}_${mode}" --rows "$ROWS" --blocks 3 \
      --block-cols "$cols" --batch-sizes 1,2,3,4,5,7,8,15,16 \
      --memory-check "${extra[@]}"
  done
done
run_case all_batches --rows "$ROWS" --blocks 3 --block-cols 385 \
  --batch-sizes 1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16
# More than one output tile per tasklet, odd final row and block boundaries.
run_case multiple_tiles --rows "$((DPUS * 800 + 1))" --blocks 2 \
  --block-cols 129 --batch-sizes 1,2,3,4,7,16 --edge-values
run_case idle_dpus --rows 5 --blocks 3 --block-cols 9 \
  --batch-sizes 1,2,3,4,7,16 --edge-values
run_case original_failure --rows "$((DPUS * 33))" --blocks 1 \
  --block-cols 385 --replicate-row 0 --batch-sizes 1,2,3,4,8,16
printf 'All CPU-reference checks passed; results in %s\n' "$OUTPUT_DIR"
