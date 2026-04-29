#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SEARCH_BENCH_SCRIPT="$ROOT_DIR/script/search_bench.sh"
REPLICATE_SCRIPT="$ROOT_DIR/script/replicate_fbin.py"
PLOT_SCRIPT="$ROOT_DIR/script/plot_docs_latency.py"

BASE_CORPUS="${DOC_SWEEP_BASE_CORPUS:-$ROOT_DIR/data/deep1B/base.10M.fbin}"
QUERIES="${DOC_SWEEP_QUERIES:-$ROOT_DIR/data/deep1B/query.public.10K.fbin}"
DOC_COUNTS="${DOC_SWEEP_DOCS:-1000000 2000000 5000000 10000000 20000000 50000000}"
N_CLUSTERS="${DOC_SWEEP_N_CLUSTERS:-128}"
MAX_QUERIES="${DOC_SWEEP_MAX_QUERIES:-50}"
THREADS="${DOC_SWEEP_THREADS:-$(nproc)}"
LOCAL_PORT="${DOC_SWEEP_LOCAL_PORT:-9091}"
OUT_ROOT="${DOC_SWEEP_OUT_ROOT:-$ROOT_DIR/benchmarks/search_docs_latency/latest}"
DATA_ROOT="${DOC_SWEEP_DATA_ROOT:-$ROOT_DIR/data/deep1B_synthetic}"
TITLE="${DOC_SWEEP_TITLE:-End-to-End latency (DEEP1B Image dataset 50M samples) nprobe=1}"

usage() {
  cat <<EOF
Usage:
  ./script/search_docs_latency_sweep.sh

Environment overrides:
  DOC_SWEEP_DOCS="1000000 2000000 5000000 10000000 20000000 50000000"
  DOC_SWEEP_MAX_QUERIES=50
  DOC_SWEEP_THREADS=$(nproc)
  DOC_SWEEP_LOCAL_PORT=9091
  DOC_SWEEP_OUT_ROOT=$OUT_ROOT
  DOC_SWEEP_DATA_ROOT=$DATA_ROOT
EOF
}

if [[ $# -gt 0 ]]; then
  usage >&2
  exit 1
fi

require_file() {
  local path="$1"
  local label="$2"
  if [[ ! -f "$path" ]]; then
    echo "Missing $label: $path" >&2
    exit 1
  fi
}

docs_label() {
  local docs="$1"
  if (( docs % 1000000 == 0 )); then
    printf '%dM' "$((docs / 1000000))"
  else
    printf '%d' "$docs"
  fi
}

require_file "$BASE_CORPUS" "base corpus"
require_file "$QUERIES" "query file"
require_file "$SEARCH_BENCH_SCRIPT" "search bench script"
require_file "$REPLICATE_SCRIPT" "replication script"
require_file "$PLOT_SCRIPT" "plot script"

mkdir -p "$OUT_ROOT" "$DATA_ROOT"
MASTER_CSV="$OUT_ROOT/docs_latency.csv"
printf 'documents,backend,avg_total_ms,p95_ms,run_dir,corpus_path\n' > "$MASTER_CSV"

for docs in $DOC_COUNTS; do
  if [[ ! "$docs" =~ ^[0-9]+$ ]] || (( docs <= 0 )); then
    echo "Invalid DOC_SWEEP_DOCS value: $docs" >&2
    exit 1
  fi

  label="$(docs_label "$docs")"
  corpus_path="$DATA_ROOT/base.synthetic.${label}.fbin"
  artifact_dir="$OUT_ROOT/artifacts/${label}"
  run_dir="$OUT_ROOT/runs/${label}"
  state_path="$artifact_dir/impress_state.bin"
  centroids_path="$artifact_dir/impress_centroids.f32"
  run_csv="$run_dir/latency.csv"

  mkdir -p "$artifact_dir" "$run_dir"

  echo "[corpus] preparing synthetic corpus for $label ($docs docs)"
  python3 "$REPLICATE_SCRIPT" --src "$BASE_CORPUS" --out "$corpus_path" --rows "$docs"

  echo "[bench] documents=$docs label=$label"
  (
    cd "$ROOT_DIR"
    SEARCH_BENCH_SERVER_MODE=localhost \
    SEARCH_BENCH_LOCAL_PORT="$LOCAL_PORT" \
    SEARCH_BENCH_THREADS="$THREADS" \
    SEARCH_BENCH_N_PROBES=1 \
    SEARCH_BENCH_MAX_QUERIES="$MAX_QUERIES" \
    SEARCH_BENCH_N_CLUSTERS="$N_CLUSTERS" \
    SEARCH_BENCH_MEASURE_RECALL=0 \
    SEARCH_BENCH_CORPUS="$corpus_path" \
    SEARCH_BENCH_QUERIES="$QUERIES" \
    SEARCH_BENCH_STATE="$state_path" \
    SEARCH_BENCH_CENTROIDS_OUT="$centroids_path" \
    SEARCH_BENCH_CSV_OUT="$run_csv" \
    SEARCH_BENCH_OUT_DIR="$run_dir" \
    SEARCH_BENCH_TITLE="$TITLE" \
    ./script/search_bench.sh
  )

  awk -F, -v docs="$docs" -v run_dir="$run_dir" -v corpus_path="$corpus_path" '
    NR > 1 {
      printf "%s,%s,%s,%s,%s,%s\n", docs, $1, $3, $4, run_dir, corpus_path
    }
  ' "$run_csv" >> "$MASTER_CSV"
done

python3 "$PLOT_SCRIPT" \
  --csv-in "$MASTER_CSV" \
  --png-out "$OUT_ROOT/docs_latency.png" \
  --title "$TITLE"

echo "CSV: $MASTER_CSV"
echo "Plot: $OUT_ROOT/docs_latency.png"
