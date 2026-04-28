#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD_DIR="$ROOT_DIR/build/search"
CLIENT_BIN="$BUILD_DIR/cs_encrypted_client"
SERVER_BIN="$BUILD_DIR/cs_encrypted_server"

DEFAULT_SERVER_IP="172.28.30.129"
DEFAULT_PORT="9091"
#DEFAULT_THREADS="$(nproc)"
DEFAULT_THREADS="16"
DEFAULT_BACKEND="cpu"
DEFAULT_PIM_DPUS="0"
DEFAULT_PIM_BINARY="$ROOT_DIR/build/dpu_gemv_fermat.bin"

DEFAULT_CORPUS="$ROOT_DIR/data/deep1B/base.10M.fbin"
DEFAULT_QUERIES="$ROOT_DIR/data/deep1B/query.public.10K.fbin"
DEFAULT_STATE="$ROOT_DIR/data/deep1B/enc_ivf_state.bin"
DEFAULT_CENTROIDS_OUT="$ROOT_DIR/data/deep1B/enc_ivf_centroids.f32"

DEFAULT_N_CLUSTERS="128"
DEFAULT_MAX_IMBALANCE="0.25"
DEFAULT_REBALANCE_ITERS="4"
DEFAULT_N_PROBE="8"
DEFAULT_TOPK="10"
DEFAULT_MAX_QUERIES="10"
DEFAULT_BALANCED_CLUSTERING="1"
DEFAULT_MEASURE_RECALL="1"
DEFAULT_QRELS=""

usage() {
  cat <<EOF
Usage:
  ./script/run.sh server
  ./script/run.sh build
  ./script/run.sh upload
  ./script/run.sh search
  ./script/run.sh help

This script uses only the defaults defined inside:
  /home/ubuntu/mpoki/IMPRESS/script/run.sh

Current defaults:
  backend=$DEFAULT_BACKEND
  server_ip=$DEFAULT_SERVER_IP
  port=$DEFAULT_PORT
  threads=$DEFAULT_THREADS
  corpus=$DEFAULT_CORPUS
  queries=$DEFAULT_QUERIES
  state=$DEFAULT_STATE
  centroids_out=$DEFAULT_CENTROIDS_OUT
  n_clusters=$DEFAULT_N_CLUSTERS
  max_imbalance=$DEFAULT_MAX_IMBALANCE
  rebalance_iters=$DEFAULT_REBALANCE_ITERS
  n_probe=$DEFAULT_N_PROBE
  k=$DEFAULT_TOPK
  max_queries=$DEFAULT_MAX_QUERIES
EOF
}

require_binary() {
  local path="$1"
  if [[ ! -x "$path" ]]; then
    echo "Missing binary: $path" >&2
    echo "Build first with:" >&2
    echo "  cd $ROOT_DIR && make" >&2
    exit 1
  fi
}

require_file() {
  local path="$1"
  local label="$2"
  if [[ ! -f "$path" ]]; then
    echo "Missing $label: $path" >&2
    exit 1
  fi
}

run_server() {
  require_binary "$SERVER_BIN"

  local -a args=(
    --port "$DEFAULT_PORT"
    --threads "$DEFAULT_THREADS"
    --answer-backend "$DEFAULT_BACKEND"
  )

  if [[ "$DEFAULT_BACKEND" == "pim" ]]; then
    require_file "$DEFAULT_PIM_BINARY" "PIM binary"
    args+=(--pim-dpus "$DEFAULT_PIM_DPUS" --pim-binary "$DEFAULT_PIM_BINARY")
  fi

  exec "$SERVER_BIN" "${args[@]}"
}

run_build() {
  require_binary "$CLIENT_BIN"
  require_file "$DEFAULT_CORPUS" "corpus"

  local -a args=(
    --mode build
    --host "$DEFAULT_SERVER_IP"
    --port "$DEFAULT_PORT"
    --threads "$DEFAULT_THREADS"
    --corpus "$DEFAULT_CORPUS"
    --state "$DEFAULT_STATE"
    --centroids-out "$DEFAULT_CENTROIDS_OUT"
    --n-clusters "$DEFAULT_N_CLUSTERS"
    --max-imbalance "$DEFAULT_MAX_IMBALANCE"
    --rebalance-iters "$DEFAULT_REBALANCE_ITERS"
  )

  if [[ "$DEFAULT_BALANCED_CLUSTERING" == "1" ]]; then
    args+=(--balanced-clustering)
  fi

  exec "$CLIENT_BIN" "${args[@]}"
}

run_upload() {
  require_binary "$CLIENT_BIN"
  require_file "$DEFAULT_STATE" "state"

  local -a args=(
    --mode upload
    --host "$DEFAULT_SERVER_IP"
    --port "$DEFAULT_PORT"
    --threads "$DEFAULT_THREADS"
    --state "$DEFAULT_STATE"
  )

  exec "$CLIENT_BIN" "${args[@]}"
}

run_search() {
  require_binary "$CLIENT_BIN"
  require_file "$DEFAULT_STATE" "state"
  require_file "$DEFAULT_QUERIES" "queries"

  local -a args=(
    --mode search
    --host "$DEFAULT_SERVER_IP"
    --port "$DEFAULT_PORT"
    --threads "$DEFAULT_THREADS"
    --state "$DEFAULT_STATE"
    --queries "$DEFAULT_QUERIES"
    --n-probe "$DEFAULT_N_PROBE"
    --k "$DEFAULT_TOPK"
    --max-queries "$DEFAULT_MAX_QUERIES"
  )

  if [[ -f "$DEFAULT_CORPUS" ]]; then
    args+=(--corpus "$DEFAULT_CORPUS")
  fi

  if [[ -n "$DEFAULT_QRELS" ]]; then
    require_file "$DEFAULT_QRELS" "qrels"
    args+=(--qrels "$DEFAULT_QRELS")
  fi

  if [[ "$DEFAULT_MEASURE_RECALL" == "1" ]]; then
    args+=(--measure-recall)
  fi

  exec "$CLIENT_BIN" "${args[@]}"
}

cmd="${1:-help}"
if [[ $# -gt 1 ]]; then
  echo "This script uses built-in defaults and does not accept extra arguments." >&2
  usage >&2
  exit 1
fi

case "$cmd" in
  server)
    run_server
    ;;
  build)
    run_build
    ;;
  upload)
    run_upload
    ;;
  search)
    run_search
    ;;
  help|-h|--help)
    usage
    ;;
  *)
    echo "Unknown command: $cmd" >&2
    usage >&2
    exit 1
    ;;
esac
