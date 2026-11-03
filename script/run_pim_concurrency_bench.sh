#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD_DIR="$ROOT_DIR/build"
BENCH_BIN="$BUILD_DIR/emvp/pim_concurrency_bench"
OUTPUT_DIR="$ROOT_DIR/benchmarks/pim_concurrency"

MODE="${PIM_CONCURRENCY_MODE:-both}"
CONCURRENCY="${PIM_CONCURRENCY_COUNTS:-1,2,4,8,16,32,64}"
REQUESTS="${PIM_CONCURRENCY_REQUESTS:-128}"
REPETITIONS="${PIM_CONCURRENCY_REPETITIONS:-3}"
DB_GIB="${PIM_CONCURRENCY_DB_GIB:-1}"
L_COLS="${PIM_CONCURRENCY_L_COLS:-16384}"
DPUS="${PIM_CONCURRENCY_DPUS:-0}"
DPU_BINARY="${PIM_CONCURRENCY_DPU_BINARY:-$BUILD_DIR/dpu_gemv_fermat.bin}"

cmake -S "$ROOT_DIR/src" -B "$BUILD_DIR" \
  -DCMAKE_BUILD_TYPE=Release -DENABLE_PIM=ON -DBUILD_EXPERIMENTS=ON
cmake --build "$BUILD_DIR" -j "$(nproc)" --target pim_concurrency_bench

mkdir -p "$OUTPUT_DIR"

RUN_PREFIX=()
if command -v numactl >/dev/null 2>&1 &&
   numactl --interleave=all true >/dev/null 2>&1; then
  RUN_PREFIX=(numactl --interleave=all)
fi

echo "PIM serialized vs pipelined EMVP benchmark"
echo "  mode=$MODE"
echo "  concurrency=$CONCURRENCY"
echo "  requests_per_point=$REQUESTS"
echo "  repetitions=$REPETITIONS"
echo "  host_openmp_threads=1"
echo "  dpus=$DPUS"
echo "  output=$OUTPUT_DIR/results.csv"

OMP_DYNAMIC=FALSE OMP_NUM_THREADS=1 \
"${RUN_PREFIX[@]}" "$BENCH_BIN" \
  --mode "$MODE" \
  --concurrency "$CONCURRENCY" \
  --requests "$REQUESTS" \
  --repetitions "$REPETITIONS" \
  --db-gib "$DB_GIB" \
  --l-cols "$L_COLS" \
  --dpus "$DPUS" \
  --dpu-binary "$DPU_BINARY" \
  --out "$OUTPUT_DIR/results.csv"

