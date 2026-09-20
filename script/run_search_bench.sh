#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CLIENT_BIN="$ROOT_DIR/build/search/client"
SERVER_BIN="$ROOT_DIR/build/search/server"
DATASETS_DIR="$ROOT_DIR/datasets"
DATA_DIR="$ROOT_DIR/benchmarks/data"

PORT="9091"
SERVER_BIND_IP="0.0.0.0"
# Host the client connects to. Defaults to localhost; override with --host/--ip.
# Known remote servers: cervino=172.28.30.129  muveran=172.28.100.133
HOST="127.0.0.1"

SERVER_THREADS="32"
CLIENT_THREADS="32"

PIM_DPUS="0"
PIM_BINARY="$ROOT_DIR/build/dpu_gemv_fermat.bin"
CONNECT_RETRIES="60"
CONNECT_RETRY_SLEEP="2"

TOPK="10"
N_PROBE="1"
DEFAULT_DEEP1B_QUERIES="1000"

# Datasets used when --datasets is not supplied (i.e. "test all").
DEFAULT_DATASETS=(
  "deep1b-1M"
  "deep1b-5M"
  "deep1b-10M"
  "deep1b-20M"
  "deep1b-50M"
  "ms_marco"
  "tripclick"
)

CLIENT_CSV_HEADER="backend,dataset,n_docs,dim,clusters,n_probe,num_queries,total_avg_ms,total_p95_ms,query_prep_avg_ms,send_avg_ms,recv_avg_ms,decode_avg_ms,ranking_avg_ms,mrr_at10,recall_at10"
SERVER_CSV_HEADER="backend,dataset,n_probe,samples,avg_recv_ms,avg_answer_ms,avg_send_ms,avg_total_ms"

# Set by the argument parser.
BACKEND=""
QUERIES="0"          # User --queries value; 0 = evaluate every query.
USER_QUERIES_SET="0" # If 0, deep1b-* defaults to DEFAULT_DEEP1B_QUERIES.
OUT_PATH=""          # empty = default path (or stdout for a single dataset).
CHOSEN_DATASETS=()

# Temp artifacts cleaned up on exit (we never persist logs / per-dataset CSVs).
TMP_FILES=()
TMP_DIRS=()
cleanup() {
  [[ ${#TMP_FILES[@]} -gt 0 ]] && rm -f "${TMP_FILES[@]}" 2>/dev/null || true
  [[ ${#TMP_DIRS[@]} -gt 0 ]] && rm -rf "${TMP_DIRS[@]}" 2>/dev/null || true
}
trap cleanup EXIT

usage() {
  cat <<EOF
Usage:
  ./script/run_search_bench.sh server <cpu|pim> [--host IP] [--datasets "a b c"] [--queries N] [--out FILE]
  ./script/run_search_bench.sh client <cpu|pim|both> [--host IP] [--datasets "a b c"] [--queries N] [--n-probe N] [--out FILE]

Options:
  --host IP            Server host the client connects to (alias: --ip).
                       Default: ${HOST} (localhost). Pass a remote IP to override.
  --datasets "a b c"   Space-separated dataset list. Omit to run all:
                       ${DEFAULT_DATASETS[*]}
                       Pass the SAME list (same order) to server and client.
  --queries N          Number of queries to evaluate per dataset.
                       Overrides defaults. If omitted, deep1b-* runs first
                       ${DEFAULT_DEEP1B_QUERIES} queries; other datasets run all.
  --n-probe N          Number of routed shards evaluated per query on the client.
                       Default: ${N_PROBE}. Client mode only.
  --out FILE           Where to write the final summary CSV.
                       Default (multi-dataset): ${DATA_DIR}/search_<role>.csv
                       Single dataset + no --out: printed to stdout, not saved.

The server stays up until every passed dataset has been evaluated, then exits.
Only one final summary CSV is produced per role (no logs, no per-dataset CSVs).

Hardcoded: port=${PORT}. Server binds ${SERVER_BIND_IP}; client connects to --host (default ${HOST}).
EOF
}

require_file() {
  local path="$1" label="$2"
  if [[ ! -f "$path" ]]; then
    echo "Missing ${label}: ${path}" >&2
    exit 1
  fi
}

require_binary() {
  local path="$1"
  if [[ ! -x "$path" ]]; then
    echo "Missing executable: ${path}" >&2
    exit 1
  fi
}

validate_backend() {
  local backend="$1"
  case "$backend" in
    cpu|pim) ;;
    *)
      echo "Backend must be cpu or pim, got: ${backend}" >&2
      exit 1
      ;;
  esac
}

backends_for_client() {
  local backend="${1:-both}"
  case "$backend" in
    both|"") printf '%s\n' cpu pim ;;
    cpu|pim) printf '%s\n' "$backend" ;;
    *)
      echo "Backend must be cpu, pim, or both; got: ${backend}" >&2
      exit 1
      ;;
  esac
}

resolve_single_artifact() {
  local dataset_dir="$1" pattern="$2" label="$3"
  local matches=()
  while IFS= read -r path; do
    matches+=("$path")
  done < <(find "$dataset_dir/gp_index_ogp" -maxdepth 1 -type f -name "$pattern" | sort)

  if [[ ${#matches[@]} -eq 0 ]]; then
    echo "Missing ${label} in ${dataset_dir}/gp_index_ogp" >&2
    exit 1
  fi
  if [[ ${#matches[@]} -gt 1 ]]; then
    echo "Ambiguous ${label} in ${dataset_dir}/gp_index_ogp:" >&2
    printf '  %s\n' "${matches[@]}" >&2
    exit 1
  fi
  printf '%s\n' "${matches[0]}"
}

extract_metric() {
  local log="$1" line_re="$2" key="$3"
  awk -v line_re="$line_re" -v key="$key" '
    $0 ~ line_re {
      for (i = 1; i <= NF; i++) {
        split($i, kv, "=")
        if (kv[1] == key) { print kv[2]; exit }
      }
    }
  ' "$log"
}

extract_mrr()    { awk '/^MRR@10 =/ { print $3; exit }' "$1"; }
extract_recall() { awk '/^Recall@10 =/ { print $3; exit }' "$1"; }

require_nonempty() {
  local value="$1" label="$2" log="$3"
  if [[ -z "$value" ]]; then
    echo "Failed to parse ${label} from search output" >&2
    exit 1
  fi
}

run_with_connect_retry() {
  local log="$1"
  shift
  local attempt=1
  while true; do
    if "$@" >"$log" 2>&1; then
      return 0
    fi
    if (( attempt >= CONNECT_RETRIES )); then
      echo "Command failed after ${attempt} attempt(s): $*" >&2
      cat "$log" >&2
      exit 1
    fi
    echo "[retry] command failed; waiting for server (${attempt}/${CONNECT_RETRIES})" >&2
    sleep "$CONNECT_RETRY_SLEEP"
    attempt=$((attempt + 1))
  done
}

# Number of query rows in a dataset's queries.fbin (int32 LE header), or empty
# if the file is not present on this machine.
query_count_for_dataset() {
  local f="$DATASETS_DIR/$1/queries.fbin"
  [[ -f "$f" ]] || return 0
  od -An -td4 -N4 "$f" | tr -d '[:space:]'
}

is_deep1b_dataset() {
  [[ "$1" == deep1b-* ]]
}

# Query cap for one dataset. 0 means no cap / all queries.
query_cap_for_dataset() {
  local dataset="$1"
  if (( USER_QUERIES_SET )); then
    printf '%s\n' "$QUERIES"
  elif is_deep1b_dataset "$dataset"; then
    printf '%s\n' "$DEFAULT_DEEP1B_QUERIES"
  else
    printf '0\n'
  fi
}

# Total Search RPCs the server should expect across all chosen datasets:
# sum over datasets of min(file_rows, cap). Falls back to the cap when the
# queries file is unavailable; errors if neither is known.
expected_searches_total() {
  local total=0 ds fc cap n
  for ds in "${CHOSEN_DATASETS[@]}"; do
    cap="$(query_cap_for_dataset "$ds")"
    fc="$(query_count_for_dataset "$ds")"
    if [[ -n "$fc" ]]; then
      if (( cap > 0 && cap < fc )); then n="$cap"; else n="$fc"; fi
    elif (( cap > 0 )); then
      n="$cap"
    else
      echo "Cannot determine query count for ${ds}: ${DATASETS_DIR}/${ds}/queries.fbin not found; pass --queries N" >&2
      exit 1
    fi
    total=$((total + n))
  done
  printf '%s\n' "$total"
}

# Reduce the server's per-search "Search timing:" lines into one averaged row
# per dataset. Dataset boundaries are the "Payload matrix received" (upload)
# markers; datasets are labeled from the chosen list, in order.
aggregate_server() {
  local backend="$1"
  shift
  awk -v backend="$backend" -v names_str="$*" '
    function flush() {
      if (cnt > 0) {
        ds = (seg >= 1 && seg <= n_names) ? names[seg] : ("dataset" seg)
        printf "%s,%s,%d,%d,%.7g,%.7g,%.7g,%.7g\n",
          backend, ds, probe, cnt, recv/cnt, ans/cnt, snd/cnt, tot/cnt
      }
    }
    function val(key,   i, kv) {
      for (i = 1; i <= NF; ++i) { split($i, kv, "="); if (kv[1] == key) return kv[2] + 0 }
      return 0
    }
    BEGIN { n_names = split(names_str, names, " "); seg = 0; cnt = 0; probe = 0 }
    /Payload matrix received successfully/ {
      flush(); seg++; recv = 0; ans = 0; snd = 0; tot = 0; cnt = 0; probe = 0; next
    }
    /^Search timing:/ {
      current_probe = val("n_probe")
      if (cnt == 0) probe = current_probe
      else if (probe != current_probe) probe = -1
      recv += val("recv"); ans += val("answer")
      snd  += val("send"); tot += val("total"); ++cnt; next
    }
    END { flush() }
  '
}

# Write the final summary. body holds the CSV data rows (no header).
# Single dataset with no --out -> stdout only; otherwise write to a file.
finalize_summary() {
  local role="$1" header="$2" body="$3"
  if (( ${#CHOSEN_DATASETS[@]} == 1 )) && [[ -z "$OUT_PATH" ]]; then
    printf '%s\n' "$header"
    cat "$body"
  else
    local out="${OUT_PATH:-$DATA_DIR/search_${role}.csv}"
    mkdir -p "$(dirname "$out")"
    { printf '%s\n' "$header"; cat "$body"; } > "$out"
    echo "[done] wrote summary: $out" >&2
  fi
}

run_server() {
  local backend="$BACKEND"
  validate_backend "$backend"
  require_binary "$SERVER_BIN"

  local total
  total="$(expected_searches_total)"

  local -a args=(
    --ip "$SERVER_BIND_IP"
    --port "$PORT"
    --threads "$SERVER_THREADS"
    --answer-backend "$backend"
    --exit-after-searches "$total"
  )
  if [[ "$backend" == "pim" ]]; then
    require_file "$PIM_BINARY" "PIM binary"
    args+=(--pim-dpus "$PIM_DPUS" --pim-binary "$PIM_BINARY")
  fi

  echo "[server] backend=${backend} datasets=${CHOSEN_DATASETS[*]}" >&2
  echo "[server] expected_searches=${total} (serves all datasets, then exits)" >&2

  local body
  body="$(mktemp)"
  TMP_FILES+=("$body")

  # Live server output goes to the terminal (stderr); a copy is reduced into
  # per-dataset rows that land in the final summary when the server exits.
  stdbuf -oL -eL "$SERVER_BIN" "${args[@]}" 2>&1 \
    | tee /dev/stderr \
    | aggregate_server "$backend" "${CHOSEN_DATASETS[@]}" > "$body"

  finalize_summary server "$SERVER_CSV_HEADER" "$body"
}

run_client_backend() {
  local backend="$1" body="$2"
  validate_backend "$backend"

  local host="$HOST"
  echo "[client] backend=${backend} host=${host} port=${PORT}" >&2

  local tmpd
  tmpd="$(mktemp -d)"
  TMP_DIRS+=("$tmpd")
  local upload_log="$tmpd/upload.log"
  local search_log="$tmpd/search.log"

  for dataset in "${CHOSEN_DATASETS[@]}"; do
    local dataset_dir="$DATASETS_DIR/$dataset"
    local corpus="$dataset_dir/corpus.fbin"
    local queries="$dataset_dir/queries.fbin"
    local qrels="$dataset_dir/qrels.ibin"
    require_file "$corpus" "${dataset} corpus"
    require_file "$queries" "${dataset} queries"
    require_file "$qrels" "${dataset} qrels"

    local clusters state payload
    clusters="$(resolve_single_artifact "$dataset_dir" '*.OGP*.clusters' "${dataset} OGP clusters")"
    state="${clusters%.clusters}.impress_state.bin"
    payload="${state}.payload.bin"
    require_file "$state" "${dataset} state"
    require_file "$payload" "${dataset} payload"

    local n_docs actual_shards
    read -r actual_shards n_docs < "$clusters"

    echo "[upload] dataset=${dataset} state=${state}" >&2
    run_with_connect_retry "$upload_log" \
      "$CLIENT_BIN" \
      --mode upload \
      --host "$host" \
      --port "$PORT" \
      --threads "$CLIENT_THREADS" \
      --state "$state"

    local -a search_args=(
      --mode search
      --host "$host"
      --port "$PORT"
      --threads "$CLIENT_THREADS"
      --state "$state"
      --queries "$queries"
      --qrels "$qrels"
      --measure-recall
      --ogp-clusters "$clusters"
      --n-probe "$N_PROBE"
      --k "$TOPK"
    )
    local query_cap
    query_cap="$(query_cap_for_dataset "$dataset")"
    if (( query_cap > 0 )); then
      search_args+=(--max-queries "$query_cap")
    fi

    if (( query_cap > 0 )); then
      echo "[search] dataset=${dataset} n_probe=${N_PROBE} max_queries=${query_cap}" >&2
    else
      echo "[search] dataset=${dataset} n_probe=${N_PROBE} max_queries=all" >&2
    fi
    "$CLIENT_BIN" "${search_args[@]}" >"$search_log" 2>&1

    local total_avg query_prep_avg send_avg recv_avg decode_avg ranking_avg
    local total_p95 samples mrr recall dim
    total_avg="$(extract_metric "$search_log" '^AVG Latency stages' 'total')"
    query_prep_avg="$(extract_metric "$search_log" '^AVG Latency stages' 'query_prep')"
    send_avg="$(extract_metric "$search_log" '^AVG Latency stages' 'send')"
    recv_avg="$(extract_metric "$search_log" '^AVG Latency stages' 'recv')"
    decode_avg="$(extract_metric "$search_log" '^AVG Latency stages' 'decode')"
    ranking_avg="$(extract_metric "$search_log" '^AVG Latency stages' 'ranking')"
    total_p95="$(extract_metric "$search_log" '^P95 Latency' 'p95')"
    samples="$(extract_metric "$search_log" '^P95 Latency' 'samples')"
    mrr="$(extract_mrr "$search_log")"
    recall="$(extract_recall "$search_log")"
    dim="$(awk '/^Loaded state:/ { for (i = 1; i <= NF; i++) { split($i, kv, "="); if (kv[1] == "D") { print kv[2]; exit } } }' "$search_log")"

    require_nonempty "$total_avg" "total_avg_ms" "$search_log"
    require_nonempty "$query_prep_avg" "query_prep_avg_ms" "$search_log"
    require_nonempty "$send_avg" "send_avg_ms" "$search_log"
    require_nonempty "$recv_avg" "recv_avg_ms" "$search_log"
    require_nonempty "$decode_avg" "decode_avg_ms" "$search_log"
    require_nonempty "$ranking_avg" "ranking_avg_ms" "$search_log"
    require_nonempty "$total_p95" "total_p95_ms" "$search_log"
    require_nonempty "$samples" "samples" "$search_log"
    require_nonempty "$mrr" "mrr_at10" "$search_log"
    require_nonempty "$recall" "recall_at10" "$search_log"
    require_nonempty "$dim" "dim" "$search_log"

    printf '%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s\n' \
      "$backend" "$dataset" "$n_docs" "$dim" "$actual_shards" "$N_PROBE" "$samples" \
      "$total_avg" "$total_p95" "$query_prep_avg" \
      "$send_avg" "$recv_avg" "$decode_avg" "$ranking_avg" "$mrr" "$recall" \
      >> "$body"

    echo "[done] dataset=${dataset} n_probe=${N_PROBE} total_avg_ms=${total_avg} total_p95_ms=${total_p95} mrr_at10=${mrr}" >&2
  done
}

run_client() {
  require_binary "$CLIENT_BIN"
  local body
  body="$(mktemp)"
  TMP_FILES+=("$body")

  local backend
  while IFS= read -r backend; do
    run_client_backend "$backend" "$body"
  done < <(backends_for_client "$BACKEND")

  finalize_summary client "$CLIENT_CSV_HEADER" "$body"
}

# ---- Argument parsing -------------------------------------------------------

if [[ $# -lt 1 ]]; then
  usage >&2
  exit 1
fi

mode="$1"
shift

if [[ $# -gt 0 && "$1" != --* ]]; then
  BACKEND="$1"
  shift
fi

while [[ $# -gt 0 ]]; do
  case "$1" in
    --host|--ip)
      shift; [[ $# -gt 0 ]] || { echo "--host needs a value" >&2; exit 1; }
      HOST="$1"; shift ;;
    --host=*|--ip=*) HOST="${1#*=}"; shift ;;
    --datasets|--dataset)
      shift; [[ $# -gt 0 ]] || { echo "--datasets needs a value" >&2; exit 1; }
      read -r -a CHOSEN_DATASETS <<< "$1"; shift ;;
    --datasets=*|--dataset=*) read -r -a CHOSEN_DATASETS <<< "${1#*=}"; shift ;;
    --queries)
      shift; [[ $# -gt 0 ]] || { echo "--queries needs a value" >&2; exit 1; }
      QUERIES="$1"; USER_QUERIES_SET="1"; shift ;;
    --queries=*) QUERIES="${1#*=}"; USER_QUERIES_SET="1"; shift ;;
    --n-probe)
      shift; [[ $# -gt 0 ]] || { echo "--n-probe needs a value" >&2; exit 1; }
      N_PROBE="$1"; shift ;;
    --n-probe=*) N_PROBE="${1#*=}"; shift ;;
    --out)
      shift; [[ $# -gt 0 ]] || { echo "--out needs a value" >&2; exit 1; }
      OUT_PATH="$1"; shift ;;
    --out=*) OUT_PATH="${1#*=}"; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown argument: $1" >&2; usage >&2; exit 1 ;;
  esac
done

if [[ ! "$QUERIES" =~ ^[0-9]+$ ]]; then
  echo "--queries must be a non-negative integer, got: ${QUERIES}" >&2
  exit 1
fi

if [[ ! "$N_PROBE" =~ ^[1-9][0-9]*$ ]]; then
  echo "--n-probe must be a positive integer, got: ${N_PROBE}" >&2
  exit 1
fi

if [[ "$mode" == "server" && "$N_PROBE" != "1" ]]; then
  echo "--n-probe is a client option; the server reads it from each request" >&2
  exit 1
fi

if [[ ${#CHOSEN_DATASETS[@]} -eq 0 ]]; then
  CHOSEN_DATASETS=("${DEFAULT_DATASETS[@]}")
fi

case "$mode" in
  server)
    if [[ -z "$BACKEND" ]]; then
      echo "server requires a backend: cpu|pim" >&2
      usage >&2
      exit 1
    fi
    run_server
    ;;
  client)
    [[ -n "$BACKEND" ]] || BACKEND="both"
    run_client
    ;;
  *)
    usage >&2
    exit 1
    ;;
esac
