#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RUNNER="$ROOT_DIR/script/run_search_bench.sh"

BACKEND="pim"
QUERIES="6980"
PROBES="1,2,4,8,16"
REPEATS="1"
OUT_DIR="$ROOT_DIR/benchmarks/data/msmarco_nprobe"

usage() {
  cat <<EOF
Usage: ./script/run_ms_marco_nprobe_sweep.sh [options]

Options:
  --backend <cpu|pim>   Search backend. Default: ${BACKEND}
  --queries N           Queries per point. Default: ${QUERIES} (all MS MARCO queries)
  --probes LIST         Comma- or space-separated probe counts. Default: ${PROBES}
  --repeats N           Repetitions per probe count. Default: ${REPEATS}
  --out-dir DIR         Output directory. Default: ${OUT_DIR}
  -h, --help            Show this help message.

The script starts a local server for each run, executes the matching client,
and waits for both to finish before advancing to the next probe count.
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --backend)
      shift; [[ $# -gt 0 ]] || { echo "--backend needs a value" >&2; exit 1; }
      BACKEND="$1"; shift ;;
    --backend=*) BACKEND="${1#*=}"; shift ;;
    --queries)
      shift; [[ $# -gt 0 ]] || { echo "--queries needs a value" >&2; exit 1; }
      QUERIES="$1"; shift ;;
    --queries=*) QUERIES="${1#*=}"; shift ;;
    --probes)
      shift; [[ $# -gt 0 ]] || { echo "--probes needs a value" >&2; exit 1; }
      PROBES="$1"; shift ;;
    --probes=*) PROBES="${1#*=}"; shift ;;
    --repeats)
      shift; [[ $# -gt 0 ]] || { echo "--repeats needs a value" >&2; exit 1; }
      REPEATS="$1"; shift ;;
    --repeats=*) REPEATS="${1#*=}"; shift ;;
    --out-dir)
      shift; [[ $# -gt 0 ]] || { echo "--out-dir needs a value" >&2; exit 1; }
      OUT_DIR="$1"; shift ;;
    --out-dir=*) OUT_DIR="${1#*=}"; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown argument: $1" >&2; usage >&2; exit 1 ;;
  esac
done

case "$BACKEND" in
  cpu|pim) ;;
  *) echo "--backend must be cpu or pim, got: ${BACKEND}" >&2; exit 1 ;;
esac
if [[ ! "$QUERIES" =~ ^[1-9][0-9]*$ ]]; then
  echo "--queries must be a positive integer, got: ${QUERIES}" >&2
  exit 1
fi
if [[ ! "$REPEATS" =~ ^[1-9][0-9]*$ ]]; then
  echo "--repeats must be a positive integer, got: ${REPEATS}" >&2
  exit 1
fi

probe_text="${PROBES//,/ }"
read -r -a probe_values <<< "$probe_text"
if [[ ${#probe_values[@]} -eq 0 ]]; then
  echo "--probes must contain at least one probe count" >&2
  exit 1
fi
for probe in "${probe_values[@]}"; do
  if [[ ! "$probe" =~ ^[1-9][0-9]*$ ]] || (( probe > 128 )); then
    echo "Each MS MARCO probe count must be an integer in [1, 128], got: ${probe}" >&2
    exit 1
  fi
done

mkdir -p "$OUT_DIR"

server_pid=""
cleanup_server() {
  if [[ -n "$server_pid" ]] && kill -0 "$server_pid" 2>/dev/null; then
    kill "$server_pid" 2>/dev/null || true
    wait "$server_pid" 2>/dev/null || true
  fi
}
trap cleanup_server EXIT
trap 'exit 130' INT TERM

client_csvs=()
server_csvs=()

for probe in "${probe_values[@]}"; do
  for ((repeat = 1; repeat <= REPEATS; ++repeat)); do
    stem="msmarco_nprobe${probe}_run${repeat}"
    server_csv="$OUT_DIR/${stem}_server.csv"
    client_csv="$OUT_DIR/${stem}_client.csv"
    server_log="$OUT_DIR/${stem}_server.log"
    client_log="$OUT_DIR/${stem}_client.log"

    echo "[sweep] backend=${BACKEND} n_probe=${probe} run=${repeat}/${REPEATS} queries=${QUERIES}"

    "$RUNNER" server "$BACKEND" \
      --datasets "ms_marco" \
      --queries "$QUERIES" \
      --out "$server_csv" \
      >"$server_log" 2>&1 &
    server_pid=$!

    if ! "$RUNNER" client "$BACKEND" \
        --datasets "ms_marco" \
        --queries "$QUERIES" \
        --n-probe "$probe" \
        --out "$client_csv" \
        >"$client_log" 2>&1; then
      echo "[error] Client failed; see ${client_log}" >&2
      tail -n 40 "$client_log" >&2 || true
      exit 1
    fi

    if ! wait "$server_pid"; then
      server_pid=""
      echo "[error] Server failed; see ${server_log}" >&2
      tail -n 40 "$server_log" >&2 || true
      exit 1
    fi
    server_pid=""

    client_csvs+=("$client_csv")
    server_csvs+=("$server_csv")
    echo "[done] client=${client_csv} server=${server_csv}"
  done
done

combine_csvs() {
  local destination="$1"
  shift
  local inputs=("$@")
  {
    head -n 1 "${inputs[0]}"
    for input in "${inputs[@]}"; do
      tail -n +2 "$input"
    done
  } > "$destination"
}

combined_client="$OUT_DIR/msmarco_nprobe_client.csv"
combined_server="$OUT_DIR/msmarco_nprobe_server.csv"
combine_csvs "$combined_client" "${client_csvs[@]}"
combine_csvs "$combined_server" "${server_csvs[@]}"

echo "[complete] Combined client results: ${combined_client}"
echo "[complete] Combined server results: ${combined_server}"
