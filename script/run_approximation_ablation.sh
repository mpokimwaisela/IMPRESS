#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
EVAL="$ROOT_DIR/build/search/eval_approximations"
RAW_DIR="$ROOT_DIR/benchmarks/approximation"
PLOT_DIR="$ROOT_DIR/benchmarks/plots/approximations"
# Dataset-specific defaults: DEEP1B uses the standard 1,000-query evaluation
# subset; the text-retrieval datasets use every available query. Setting the
# legacy MAX_QUERIES variable overrides all three limits at once.
if [[ -n "${MAX_QUERIES+x}" ]]; then
  DEEP1B_QUERIES="$MAX_QUERIES"
  MS_MARCO_QUERIES="$MAX_QUERIES"
  TRIPCLICK_QUERIES="$MAX_QUERIES"
else
  DEEP1B_QUERIES="${DEEP1B_QUERIES:-1000}"
  MS_MARCO_QUERIES="${MS_MARCO_QUERIES:-0}"
  TRIPCLICK_QUERIES="${TRIPCLICK_QUERIES:-0}"
fi
PROBES="${PROBES:-1,2,4,8,16}"
SCALES="${SCALES:-32,64,128}"

mkdir -p "$RAW_DIR" "$PLOT_DIR"

run_dataset() {
  local label="$1" dir="$2" prefix="$3" requested_k="$4" metric="$5"
  local max_queries="$6" index_dir="${7:-gp_index_ogp}"
  "$EVAL" \
    --dataset "$label" \
    --corpus "$ROOT_DIR/datasets/$dir/corpus.fbin" \
    --queries "$ROOT_DIR/datasets/$dir/queries.fbin" \
    --qrels "$ROOT_DIR/datasets/$dir/qrels.ibin" \
    --gp-prefix "$ROOT_DIR/datasets/$dir/$index_dir/$prefix" \
    --overlap 0.1 \
    --n-clusters "$requested_k" \
    --router-metric "$metric" \
    --max-queries "$max_queries" \
    --probes "$PROBES" \
    --scales "$SCALES" \
    --out "$RAW_DIR/$dir.csv"
}

run_dataset "DEEP1B-10M" "deep1b-10M" "deep" 488 l2 "$DEEP1B_QUERIES"
run_dataset "MS MARCO" "ms_marco" "msmarco" 122 ip "$MS_MARCO_QUERIES"
run_dataset "TripClick" "tripclick" "tripclick" 61 ip "$TRIPCLICK_QUERIES"

"$ROOT_DIR/build/emvp/rns_equivalence" \
  --out "$PLOT_DIR/rns_equivalence.csv"

python3 "$ROOT_DIR/script/plot_approximation_ablation.py" \
  "$RAW_DIR/deep1b-10M.csv" \
  "$RAW_DIR/ms_marco.csv" \
  "$RAW_DIR/tripclick.csv" \
  --out-dir "$PLOT_DIR" \
  --operating-probe 1

echo "Raw results: $RAW_DIR"
echo "Plots:       $PLOT_DIR"
