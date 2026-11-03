#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD_DIR="$ROOT_DIR/build"
CPU_BIN="$BUILD_DIR/emvp/slsn_mvp_bench"
PIM_BIN="$BUILD_DIR/emvp/pim_concurrency_bench"
OUTPUT_DIR="${EMVP_DB_SCALING_OUTPUT_DIR:-$ROOT_DIR/benchmarks/emvp_db_scaling}"

DB_GIBS="${EMVP_DB_SCALING_DB_GIBS:-1,5,10,15,20}"
CONCURRENCY="${EMVP_DB_SCALING_CONCURRENCY:-1,2,4,8,16,32,64}"
COMPONENTS="${EMVP_DB_SCALING_COMPONENTS:-cpu,pim}"
L_COLS="${EMVP_DB_SCALING_L_COLS:-16384}"
CPU_MIN_TIME="${EMVP_DB_SCALING_CPU_MIN_TIME:-0.5s}"
CPU_REPETITIONS="${EMVP_DB_SCALING_CPU_REPETITIONS:-3}"
PIM_REQUESTS="${EMVP_DB_SCALING_PIM_REQUESTS:-64}"
PIM_REPETITIONS="${EMVP_DB_SCALING_PIM_REPETITIONS:-3}"
PIM_DPUS="${EMVP_DB_SCALING_PIM_DPUS:-0}"
PIM_BINARY="${EMVP_DB_SCALING_PIM_BINARY:-$BUILD_DIR/dpu_gemv_fermat.bin}"
FORCE="${EMVP_DB_SCALING_FORCE:-0}"

contains_component() {
  [[ ",$COMPONENTS," == *",$1,"* ]]
}

IFS=',' read -r -a DB_SIZES <<< "$DB_GIBS"
if [[ ${#DB_SIZES[@]} -eq 0 ]]; then
  echo "No database sizes specified" >&2
  exit 1
fi

cmake -S "$ROOT_DIR/src" -B "$BUILD_DIR" \
  -DCMAKE_BUILD_TYPE=Release -DENABLE_PIM=ON \
  -DBUILD_BENCHMARKS=ON -DBUILD_EXPERIMENTS=ON

TARGETS=()
if contains_component cpu; then
  TARGETS+=(slsn_mvp_bench)
fi
if contains_component pim; then
  TARGETS+=(pim_concurrency_bench)
fi
if [[ ${#TARGETS[@]} -eq 0 ]]; then
  echo "EMVP_DB_SCALING_COMPONENTS must contain cpu, pim, or both" >&2
  exit 1
fi
cmake --build "$BUILD_DIR" -j "$(nproc)" --target "${TARGETS[@]}"

mkdir -p "$OUTPUT_DIR/cpu" "$OUTPUT_DIR/pim"

RUN_PREFIX=()
if command -v numactl >/dev/null 2>&1 &&
   numactl --interleave=all true >/dev/null 2>&1; then
  RUN_PREFIX=(numactl --interleave=all)
fi

cat > "$OUTPUT_DIR/config.txt" <<EOF
db_gibs=$DB_GIBS
concurrency=$CONCURRENCY
components=$COMPONENTS
l_cols=$L_COLS
cpu_threads_per_query=1
cpu_min_time=$CPU_MIN_TIME
cpu_repetitions=$CPU_REPETITIONS
pim_mode=both
pim_requests_per_point=$PIM_REQUESTS
pim_repetitions=$PIM_REPETITIONS
pim_dpus=$PIM_DPUS
pim_binary=$PIM_BINARY
numa_policy=$([[ ${#RUN_PREFIX[@]} -gt 0 ]] && echo interleave-all || echo default)
started_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)
EOF

echo "EMVP CPU/PIM database-size scaling experiment"
echo "  database_gib=$DB_GIBS"
echo "  concurrency=$CONCURRENCY"
echo "  components=$COMPONENTS"
echo "  output=$OUTPUT_DIR"

if contains_component cpu; then
  for db_gib in "${DB_SIZES[@]}"; do
    output="$OUTPUT_DIR/cpu/db_${db_gib}_gib.json"
    if [[ "$FORCE" != 1 && -s "$output" ]]; then
      echo "CPU db=${db_gib} GiB: keeping existing $output"
      continue
    fi
    echo "CPU db=${db_gib} GiB: starting"
    EMVP_BENCH_CONCURRENCY="$CONCURRENCY" \
    EMVP_BENCH_THREADS_PER_QUERY=1 \
    EMVP_BENCH_SCALE_DB_GIB="$db_gib" \
    EMVP_BENCH_DB_L="$L_COLS" \
    OMP_DYNAMIC=FALSE \
    "${RUN_PREFIX[@]}" "$CPU_BIN" \
      --benchmark_filter='^BM_ConcurrentAnswer' \
      --benchmark_min_time="$CPU_MIN_TIME" \
      --benchmark_repetitions="$CPU_REPETITIONS" \
      --benchmark_report_aggregates_only=true \
      --benchmark_out="$output" \
      --benchmark_out_format=json
    echo "CPU db=${db_gib} GiB: complete"
  done
fi

if contains_component pim; then
  for db_gib in "${DB_SIZES[@]}"; do
    output="$OUTPUT_DIR/pim/db_${db_gib}_gib.csv"
    if [[ "$FORCE" != 1 && -s "$output" ]]; then
      echo "PIM db=${db_gib} GiB: keeping existing $output"
      continue
    fi
    echo "PIM db=${db_gib} GiB: starting"
    OMP_DYNAMIC=FALSE OMP_NUM_THREADS=1 \
    "${RUN_PREFIX[@]}" "$PIM_BIN" \
      --mode both \
      --concurrency "$CONCURRENCY" \
      --requests "$PIM_REQUESTS" \
      --repetitions "$PIM_REPETITIONS" \
      --db-gib "$db_gib" \
      --l-cols "$L_COLS" \
      --dpus "$PIM_DPUS" \
      --dpu-binary "$PIM_BINARY" \
      --out "$output"
    echo "PIM db=${db_gib} GiB: complete"
  done
fi

echo "completed_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)" >> "$OUTPUT_DIR/config.txt"
echo "Experiment complete: $OUTPUT_DIR"
