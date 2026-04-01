#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SRC_DIR="$ROOT_DIR/src"
BUILD_DIR="$ROOT_DIR/build"
RESULTS_DIR="$ROOT_DIR/benchmark_results/latest"
JSON_DIR="$RESULTS_DIR/json"
PLOT_DIR="$RESULTS_DIR/plots"
BENCH_BIN="$BUILD_DIR/emvp/slsn_mvp_bench"

ENABLE_PIM="ON"
BUILD_JOBS="$(nproc)"
SIZE_FILTER='BM_(QueryDbPreset|AnswerDbPreset|DecodeDbPreset|PimAnswerDbPreset).*'
SCALING_FILTER='BM_(AnswerThreadsScale|PimAnswerDpusScale).*'
SIZE_REPETITIONS="3"
SCALING_REPETITIONS="3"
SIZE_MIN_TIME="0.05"
SCALING_MIN_TIME="0.05"
OMP_PLACES_VALUE="cores"
OMP_PROC_BIND_VALUE="close"
OMP_DYNAMIC_VALUE="false"

usage() {
  cat <<EOF
Usage:
  ./script/run_benchmarks.sh

This script uses only the defaults defined inside:
  /home/ubuntu/mpoki/IMPRESS/script/run_benchmarks.sh

Current defaults:
  src_dir=$SRC_DIR
  build_dir=$BUILD_DIR
  results_dir=$RESULTS_DIR
  bench_bin=$BENCH_BIN
  enable_pim=$ENABLE_PIM
  build_jobs=$BUILD_JOBS
  size_repetitions=$SIZE_REPETITIONS
  scaling_repetitions=$SCALING_REPETITIONS
EOF
}

normalize_benchmark_time() {
  local value="$1"
  if [[ "$value" =~ [[:alpha:]]$ ]]; then
    printf '%s' "$value"
  else
    printf '%ss' "$value"
  fi
}

run_group() {
  local filter="$1"
  local json_out="$2"
  local repetitions="$3"
  local min_time="$4"

  local -a args=(
    --benchmark_filter="$filter"
    --benchmark_min_time="$min_time"
    --benchmark_out="$json_out"
    --benchmark_out_format=json
  )

  if (( repetitions > 1 )); then
    args+=(
      --benchmark_repetitions="$repetitions"
      --benchmark_report_aggregates_only=true
      --benchmark_display_aggregates_only=true
    )
  fi

  "$BENCH_BIN" "${args[@]}"
}

if [[ $# -gt 0 ]]; then
  if [[ "$1" == "help" || "$1" == "-h" || "$1" == "--help" ]]; then
    usage
    exit 0
  fi
  echo "This script uses built-in defaults and does not accept arguments." >&2
  usage >&2
  exit 1
fi

mkdir -p "$JSON_DIR" "$PLOT_DIR"

cmake -S "$SRC_DIR" -B "$BUILD_DIR" \
  -DCMAKE_BUILD_TYPE=Release \
  -DENABLE_PIM="$ENABLE_PIM"
cmake --build "$BUILD_DIR" -j "$BUILD_JOBS" --target slsn_mvp_bench

if [[ ! -x "$BENCH_BIN" ]]; then
  echo "Benchmark binary not found: $BENCH_BIN" >&2
  exit 1
fi

export OMP_PLACES="$OMP_PLACES_VALUE"
export OMP_PROC_BIND="$OMP_PROC_BIND_VALUE"
export OMP_DYNAMIC="$OMP_DYNAMIC_VALUE"

SIZE_MIN_TIME="$(normalize_benchmark_time "$SIZE_MIN_TIME")"
SCALING_MIN_TIME="$(normalize_benchmark_time "$SCALING_MIN_TIME")"

echo "Output directory: $RESULTS_DIR"

run_group "$SIZE_FILTER" "$JSON_DIR/db_size.json" "$SIZE_REPETITIONS" "$SIZE_MIN_TIME"
run_group "$SCALING_FILTER" "$JSON_DIR/scaling.json" "$SCALING_REPETITIONS" "$SCALING_MIN_TIME"

python3 "$ROOT_DIR/script/plot_bench.py" \
  --results-dir "$JSON_DIR" \
  --output-dir "$PLOT_DIR"

echo "JSON files:"
echo "  $JSON_DIR/db_size.json"
echo "  $JSON_DIR/scaling.json"
echo "Plots and summary:"
echo "  $PLOT_DIR"
