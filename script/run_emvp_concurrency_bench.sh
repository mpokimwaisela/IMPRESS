#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD_DIR="$ROOT_DIR/build"
BENCH_BIN="$BUILD_DIR/emvp/slsn_mvp_bench"
OUTPUT_DIR="$ROOT_DIR/benchmarks/emvp"

# Override these through the environment when needed.
CONCURRENCY_COUNTS="${EMVP_BENCH_CONCURRENCY:-1,2,4,8,16,32,64}"
THREADS_PER_QUERY="${EMVP_BENCH_THREADS_PER_QUERY:-1}"
DB_GIB="${EMVP_BENCH_SCALE_DB_GIB:-1}"
DB_L="${EMVP_BENCH_DB_L:-16384}"
MIN_TIME="${EMVP_BENCH_MIN_TIME:-1s}"
REPETITIONS="${EMVP_BENCH_REPETITIONS:-3}"

cmake -S "$ROOT_DIR/src" -B "$BUILD_DIR" \
  -DCMAKE_BUILD_TYPE=Release -DBUILD_BENCHMARKS=ON
cmake --build "$BUILD_DIR" -j "$(nproc)" --target slsn_mvp_bench

mkdir -p "$OUTPUT_DIR"

export EMVP_BENCH_CONCURRENCY="$CONCURRENCY_COUNTS"
export EMVP_BENCH_THREADS_PER_QUERY="$THREADS_PER_QUERY"
export EMVP_BENCH_SCALE_DB_GIB="$DB_GIB"
export EMVP_BENCH_DB_L="$DB_L"
export OMP_DYNAMIC=FALSE

RUN_PREFIX=()
if command -v numactl >/dev/null 2>&1 &&
   numactl --interleave=all true >/dev/null 2>&1; then
  RUN_PREFIX=(numactl --interleave=all)
fi

echo "EMVP concurrent Answer benchmark"
echo "  concurrency=$CONCURRENCY_COUNTS"
echo "  threads_per_query=$THREADS_PER_QUERY"
echo "  database_gib=$DB_GIB"
if [[ ${#RUN_PREFIX[@]} -gt 0 ]]; then
  echo "  numa_policy=interleave-all"
fi
echo "  output=$OUTPUT_DIR/concurrency.json"

"${RUN_PREFIX[@]}" "$BENCH_BIN" \
  --benchmark_filter='^BM_ConcurrentAnswer' \
  --benchmark_min_time="$MIN_TIME" \
  --benchmark_repetitions="$REPETITIONS" \
  --benchmark_report_aggregates_only=true \
  --benchmark_out="$OUTPUT_DIR/concurrency.json" \
  --benchmark_out_format=json
