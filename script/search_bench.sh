#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CLIENT_BIN="$ROOT_DIR/build/search/cs_encrypted_client"
SERVER_BIN="$ROOT_DIR/build/search/cs_encrypted_server"
PLOT_SCRIPT="$ROOT_DIR/script/plot_recall_latency.py"

DEFAULT_SERVER_MODE="localhost"  # "localhost" or "remote"
DEFAULT_LOCAL_IP="127.0.0.1"
DEFAULT_LOCAL_PORT="9091"
DEFAULT_CPU_IP="127.0.0.1"
DEFAULT_CPU_PORT="9091"
DEFAULT_PIM_IP="127.0.0.1"
DEFAULT_PIM_PORT="9091"
DEFAULT_THREADS="$(nproc)"
DEFAULT_BACKENDS=("cpu" "pim")
DEFAULT_PIM_DPUS="0"
DEFAULT_PIM_BINARY="$ROOT_DIR/build/dpu_gemv_rns_pack8_seqread.bin"

DEFAULT_CORPUS="$ROOT_DIR/data/deep1B/base.10M.fbin"
DEFAULT_QUERIES="$ROOT_DIR/data/deep1B/query.public.10K.fbin"
DEFAULT_STATE="$ROOT_DIR/data/deep1B/enc_ivf_state.bin"
DEFAULT_CENTROIDS_OUT="$ROOT_DIR/data/deep1B/enc_ivf_centroids.f32"
DEFAULT_QRELS=""

DEFAULT_N_CLUSTERS="128"
DEFAULT_MAX_IMBALANCE="0.25"
DEFAULT_REBALANCE_ITERS="4"
DEFAULT_BALANCED_CLUSTERING="1"

DEFAULT_K="10"
DEFAULT_MAX_QUERIES="50"
DEFAULT_N_PROBES="1 2 4 8"
DEFAULT_OUT_DIR="$ROOT_DIR/benchmark_results/search/latest"
DEFAULT_CSV_OUT="$DEFAULT_OUT_DIR/recall_latency.csv"
DEFAULT_PNG_OUT="$DEFAULT_OUT_DIR/recall_latency.png"
DEFAULT_TITLE="Recall@10 vs Latency"

SERVER_PID=""
SERVER_LOG=""

usage() {
  cat <<EOF
Usage:
  ./script/search_bench.sh

This script uses the defaults defined inside:
  /home/ubuntu/mpoki/IMPRESS/script/search_bench.sh
If server_mode=localhost it starts the local server itself per backend.
If server_mode=remote it expects the CPU and PIM servers to already be
running at the configured endpoints.

Current defaults:
  server_mode=$DEFAULT_SERVER_MODE
  local_ip=$DEFAULT_LOCAL_IP
  local_port=$DEFAULT_LOCAL_PORT
  cpu_ip=$DEFAULT_CPU_IP
  cpu_port=$DEFAULT_CPU_PORT
  pim_ip=$DEFAULT_PIM_IP
  pim_port=$DEFAULT_PIM_PORT
  threads=$DEFAULT_THREADS
  backends=${DEFAULT_BACKENDS[*]}
  corpus=$DEFAULT_CORPUS
  queries=$DEFAULT_QUERIES
  state=$DEFAULT_STATE
  centroids_out=$DEFAULT_CENTROIDS_OUT
  n_clusters=$DEFAULT_N_CLUSTERS
  max_imbalance=$DEFAULT_MAX_IMBALANCE
  rebalance_iters=$DEFAULT_REBALANCE_ITERS
  k=$DEFAULT_K
  max_queries=$DEFAULT_MAX_QUERIES
  n_probes=$DEFAULT_N_PROBES
  csv_out=$DEFAULT_CSV_OUT
  png_out=$DEFAULT_PNG_OUT
EOF
}

require_file() {
  local path="$1"
  local label="$2"
  if [[ ! -f "$path" ]]; then
    echo "Missing $label: $path" >&2
    exit 1
  fi
}

require_binary() {
  local path="$1"
  local label="$2"
  if [[ ! -x "$path" ]]; then
    echo "Missing $label: $path" >&2
    exit 1
  fi
}

parse_probe_values() {
  local raw="$1"
  raw="${raw//,/ }"
  read -r -a PROBES <<< "$raw"
  if [[ "${#PROBES[@]}" -eq 0 ]]; then
    echo "No probe values supplied" >&2
    exit 1
  fi

  for probe in "${PROBES[@]}"; do
    if [[ ! "$probe" =~ ^[0-9]+$ ]] || [[ "$probe" -le 0 ]]; then
      echo "Invalid n_probe value: $probe" >&2
      exit 1
    fi
  done
}

validate_server_mode() {
  case "$DEFAULT_SERVER_MODE" in
    localhost|remote)
      ;;
    *)
      echo "Invalid DEFAULT_SERVER_MODE: $DEFAULT_SERVER_MODE" >&2
      exit 1
      ;;
  esac
}

endpoint_host() {
  local backend="$1"
  if [[ "$DEFAULT_SERVER_MODE" == "localhost" ]]; then
    printf '%s' "$DEFAULT_LOCAL_IP"
    return 0
  fi
  case "$backend" in
    cpu) printf '%s' "$DEFAULT_CPU_IP" ;;
    pim) printf '%s' "$DEFAULT_PIM_IP" ;;
    *) echo "Unknown backend: $backend" >&2; exit 1 ;;
  esac
}

endpoint_port() {
  local backend="$1"
  if [[ "$DEFAULT_SERVER_MODE" == "localhost" ]]; then
    printf '%s' "$DEFAULT_LOCAL_PORT"
    return 0
  fi
  case "$backend" in
    cpu) printf '%s' "$DEFAULT_CPU_PORT" ;;
    pim) printf '%s' "$DEFAULT_PIM_PORT" ;;
    *) echo "Unknown backend: $backend" >&2; exit 1 ;;
  esac
}

port_is_listening() {
  local port="$1"
  ss -ltnH | awk -v port=":$port" '$4 ~ port"$" {found=1} END {exit found ? 0 : 1}'
}

stop_local_server() {
  if [[ -n "$SERVER_PID" ]] && kill -0 "$SERVER_PID" 2>/dev/null; then
    kill "$SERVER_PID" 2>/dev/null || true
    wait "$SERVER_PID" 2>/dev/null || true
  fi
  SERVER_PID=""

  if [[ -n "$SERVER_LOG" && -f "$SERVER_LOG" ]]; then
    rm -f "$SERVER_LOG"
  fi
  SERVER_LOG=""
}

cleanup() {
  stop_local_server
}

wait_for_local_server() {
  local backend="$1"
  local port="$2"
  local attempt=0

  while (( attempt < 50 )); do
    if [[ -n "$SERVER_PID" ]] && ! kill -0 "$SERVER_PID" 2>/dev/null; then
      echo "Local server exited before becoming ready for backend=$backend" >&2
      if [[ -n "$SERVER_LOG" && -f "$SERVER_LOG" ]]; then
        cat "$SERVER_LOG" >&2
      fi
      exit 1
    fi

    if port_is_listening "$port"; then
      return 0
    fi

    sleep 0.2
    attempt=$((attempt + 1))
  done

  echo "Timed out waiting for local backend=$backend server on port $port" >&2
  if [[ -n "$SERVER_LOG" && -f "$SERVER_LOG" ]]; then
    cat "$SERVER_LOG" >&2
  fi
  exit 1
}

start_local_server() {
  local backend="$1"
  local port
  port="$(endpoint_port "$backend")"

  if port_is_listening "$port"; then
    echo "Local port $port is already in use; stop the existing server first." >&2
    exit 1
  fi

  SERVER_LOG="$(mktemp)"
  local -a args=(
    --port "$port"
    --threads "$DEFAULT_THREADS"
    --answer-backend "$backend"
  )

  if [[ "$backend" == "pim" ]]; then
    require_file "$DEFAULT_PIM_BINARY" "PIM binary"
    args+=(--pim-dpus "$DEFAULT_PIM_DPUS" --pim-binary "$DEFAULT_PIM_BINARY")
  fi

  echo "[server] start backend=$backend mode=localhost port=$port"
  "$SERVER_BIN" "${args[@]}" >"$SERVER_LOG" 2>&1 &
  SERVER_PID=$!
  wait_for_local_server "$backend" "$port"
}

run_build_upload() {
  local backend="$1"
  local host
  local port
  local build_log
  host="$(endpoint_host "$backend")"
  port="$(endpoint_port "$backend")"
  build_log="$(mktemp)"

  echo "[build] backend=$backend host=$host port=$port"

  local -a args=(
    --mode build
    --host "$host"
    --port "$port"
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

  if ! "$CLIENT_BIN" "${args[@]}" >"$build_log" 2>&1; then
    echo "Build/upload failed for backend=$backend" >&2
    cat "$build_log" >&2
    rm -f "$build_log"
    exit 1
  fi

  rm -f "$build_log"
}

collect_backend() {
  local backend="$1"
  local host
  local port
  host="$(endpoint_host "$backend")"
  port="$(endpoint_port "$backend")"

  echo "[search] backend=$backend host=$host port=$port"

  local -a common_args=(
    --mode search
    --host "$host"
    --port "$port"
    --threads "$DEFAULT_THREADS"
    --state "$DEFAULT_STATE"
    --queries "$DEFAULT_QUERIES"
    --k "$DEFAULT_K"
    --max-queries "$DEFAULT_MAX_QUERIES"
    --measure-recall
  )

  if [[ -n "$DEFAULT_QRELS" ]]; then
    common_args+=(--qrels "$DEFAULT_QRELS")
  else
    common_args+=(--corpus "$DEFAULT_CORPUS")
  fi

  for n_probe in "${PROBES[@]}"; do
    echo "[collect] backend=$backend n_probe=$n_probe"
    local tmp_log
    tmp_log="$(mktemp)"

    if ! "$CLIENT_BIN" "${common_args[@]}" --n-probe "$n_probe" >"$tmp_log" 2>&1; then
      echo "Search failed for backend=$backend n_probe=$n_probe" >&2
      cat "$tmp_log" >&2
      rm -f "$tmp_log"
      exit 1
    fi

    local parsed
    if ! parsed="$(
      awk '
        /Average stages\(ms\):/ {
          for (i = 1; i <= NF; ++i) {
            if ($i ~ /^total=/) {
              split($i, parts, "=")
              latency = parts[2]
            }
          }
        }
        /Recall@[0-9]+ =/ {
          recall = $3
        }
        END {
          if (latency == "" || recall == "") {
            exit 1
          }
          printf "%s,%s\n", latency, recall
        }
      ' "$tmp_log"
    )"; then
      echo "Failed to parse latency/recall for backend=$backend n_probe=$n_probe" >&2
      cat "$tmp_log" >&2
      rm -f "$tmp_log"
      exit 1
    fi

    local avg_total_ms recall
    IFS=, read -r avg_total_ms recall <<< "$parsed"
    printf '%s,%s,%s,%s\n' "$backend" "$n_probe" "$avg_total_ms" "$recall" >> "$DEFAULT_CSV_OUT"
    rm -f "$tmp_log"
  done
}

if [[ $# -gt 0 ]]; then
  if [[ "$1" == "help" || "$1" == "-h" || "$1" == "--help" ]]; then
    usage
    exit 0
  fi
  usage >&2
  exit 1
fi

trap cleanup EXIT

validate_server_mode
require_binary "$CLIENT_BIN" "encrypted client binary"
if [[ "$DEFAULT_SERVER_MODE" == "localhost" ]]; then
  require_binary "$SERVER_BIN" "encrypted server binary"
fi
require_file "$PLOT_SCRIPT" "plot script"
require_file "$DEFAULT_CORPUS" "corpus"
require_file "$DEFAULT_QUERIES" "queries"
if [[ -n "$DEFAULT_QRELS" ]]; then
  require_file "$DEFAULT_QRELS" "qrels"
fi

parse_probe_values "$DEFAULT_N_PROBES"

mkdir -p "$(dirname "$DEFAULT_CSV_OUT")" "$(dirname "$DEFAULT_PNG_OUT")"
printf 'backend,n_probe,avg_total_ms,recall\n' > "$DEFAULT_CSV_OUT"

for backend in "${DEFAULT_BACKENDS[@]}"; do
  echo "[backend] $backend mode=$DEFAULT_SERVER_MODE endpoint=$(endpoint_host "$backend"):$(endpoint_port "$backend")"
  if [[ "$DEFAULT_SERVER_MODE" == "localhost" ]]; then
    start_local_server "$backend"
  else
    echo "[server] expect-remote backend=$backend endpoint=$(endpoint_host "$backend"):$(endpoint_port "$backend")"
  fi
  run_build_upload "$backend"
  collect_backend "$backend"
  if [[ "$DEFAULT_SERVER_MODE" == "localhost" ]]; then
    stop_local_server
  fi
done

python3 "$PLOT_SCRIPT" \
  --csv-in "$DEFAULT_CSV_OUT" \
  --png-out "$DEFAULT_PNG_OUT" \
  --k "$DEFAULT_K" \
  --title "$DEFAULT_TITLE"

echo "CSV: $DEFAULT_CSV_OUT"
echo "Plot: $DEFAULT_PNG_OUT"
