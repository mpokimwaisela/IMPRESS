#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SRC_DIR="$ROOT_DIR/src"
BUILD_DIR="$ROOT_DIR/build"
RESULTS_DIR="$ROOT_DIR/benchmarks/pim"
JSON_DIR="$RESULTS_DIR/json"
PLOT_DIR="$RESULTS_DIR/plots"
BENCH_BIN="$BUILD_DIR/emvp/slsn_mvp_bench"

ENABLE_PIM="ON"
BUILD_JOBS="$(nproc)"
SIZE_FILTER='BM_(AnswerDbPreset|PimAnswerDbPreset).*'
SCALING_FILTER='BM_PimAnswerDpusScale.*'
TASKLET_FILTER='BM_PimTaskletScale.*'
PROFILE_FILTER='BM_PimKernelProfile.*'
SIZE_REPETITIONS="3"
SCALING_REPETITIONS="3"
TASKLET_REPETITIONS="3"
PROFILE_REPETITIONS="1"
SIZE_MIN_TIME="0.05"
SCALING_MIN_TIME="0.05"
TASKLET_MIN_TIME="0.05"
PROFILE_MIN_TIME="1x"
SCALING_DB_GIB="1"
PROFILE_DB_GIB="2"
SCALING_DPU_COUNTS="64,128,256,509"
TASKLET_COUNTS="1,2,4,8,12,16"

usage() {
  cat <<EOF
Usage:
  ./script/run_benchmarks.sh

Current defaults:
  enable_pim=$ENABLE_PIM
  build_jobs=$BUILD_JOBS
  size_repetitions=$SIZE_REPETITIONS
  scaling_repetitions=$SCALING_REPETITIONS
  tasklet_repetitions=$TASKLET_REPETITIONS
  scaling_db_gib=$SCALING_DB_GIB
  profile_db_gib=$PROFILE_DB_GIB
  scaling_dpu_counts=$SCALING_DPU_COUNTS
  tasklet_counts=$TASKLET_COUNTS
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

export EMVP_BENCH_SCALE_DB_GIB="$SCALING_DB_GIB"
export EMVP_BENCH_DPU_COUNTS="$SCALING_DPU_COUNTS"
export EMVP_BENCH_TASKLET_COUNTS="$TASKLET_COUNTS"
export EMVP_BENCH_PROFILE_DB_GIB="$PROFILE_DB_GIB"

SIZE_MIN_TIME="$(normalize_benchmark_time "$SIZE_MIN_TIME")"
SCALING_MIN_TIME="$(normalize_benchmark_time "$SCALING_MIN_TIME")"
TASKLET_MIN_TIME="$(normalize_benchmark_time "$TASKLET_MIN_TIME")"

echo "Output directory: $RESULTS_DIR"

run_group "$SIZE_FILTER" "$JSON_DIR/db_size.json" "$SIZE_REPETITIONS" "$SIZE_MIN_TIME"
run_group "$SCALING_FILTER" "$JSON_DIR/scaling.json" "$SCALING_REPETITIONS" "$SCALING_MIN_TIME"
run_group "$TASKLET_FILTER" "$JSON_DIR/tasklet.json" "$TASKLET_REPETITIONS" "$TASKLET_MIN_TIME"
run_group "$PROFILE_FILTER" "$JSON_DIR/profile.json" "$PROFILE_REPETITIONS" "$PROFILE_MIN_TIME"

python3 "$ROOT_DIR/script/plot_pim_evaluation.py" \
  --results-dir "$JSON_DIR" \
  --output-dir "$PLOT_DIR"

echo "JSON files:"
echo "  $JSON_DIR/db_size.json"
echo "  $JSON_DIR/scaling.json"
echo "  $JSON_DIR/tasklet.json"
echo "  $JSON_DIR/profile.json"
echo "Plots:"
echo "  $PLOT_DIR/pim_evaluation.pdf"
echo "  $PLOT_DIR/pim_evaluation.png"
