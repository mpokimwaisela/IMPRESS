#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CLIENT_BIN="$ROOT_DIR/build/search/client"
SERVER_BIN="$ROOT_DIR/build/search/server"
DATASETS_DIR="$ROOT_DIR/datasets"

PORT="9091"
SERVER_BIND_IP="0.0.0.0"
# CPU_SERVER_IP="172.28.30.136"
CPU_SERVER_IP="127.0.0.1"
PIM_SERVER_IP="172.28.100.133"

# SERVER_THREADS="$(nproc)"
# CLIENT_THREADS="$(nproc)"
SERVER_THREADS="16"
CLIENT_THREADS="16"

PIM_DPUS="0"
PIM_BINARY="$ROOT_DIR/build/dpu_gemv_fermat.bin"
CONNECT_RETRIES="60"
CONNECT_RETRY_SLEEP="2"

TOPK="10"
MAX_QUERIES="1000"
OUT_ROOT="$ROOT_DIR/benchmarks/search_ogp"
DATASETS_OVERRIDE="${DATASETS:-}"

DATASETS=(
  "deep1b-1M"
  "deep1b-5M"
  "deep1b-10M"
  "deep1b-20M"
  "deep1b-50M"
  "ms_marco"
  "tripclick"
)

if [[ -n "$DATASETS_OVERRIDE" ]]; then
  read -r -a DATASETS <<< "$DATASETS_OVERRIDE"
fi

usage() {
  cat <<EOF
Usage:
  ./script/run_bench_test.sh server cpu
  ./script/run_bench_test.sh server pim
  ./script/run_bench_test.sh client        # runs cpu and pim into one summary CSV
  ./script/run_bench_test.sh client cpu
  ./script/run_bench_test.sh client pim
  ./script/run_bench_test.sh client both

Ports and IPs are intentionally hardcoded in this script:
  port=${PORT}
  cpu_server_ip=${CPU_SERVER_IP}
  pim_server_ip=${PIM_SERVER_IP}

Server mode writes:
  ${OUT_ROOT}/<timestamp>_server_<backend>/server_<backend>.log
  ${OUT_ROOT}/<timestamp>_server_<backend>/server_<backend>.csv
EOF
}

require_file() {
  local path="$1"
  local label="$2"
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

server_ip_for_backend() {
  local backend="$1"
  case "$backend" in
    cpu) printf '%s\n' "$CPU_SERVER_IP" ;;
    pim) printf '%s\n' "$PIM_SERVER_IP" ;;
  esac
}

resolve_single_artifact() {
  local dataset_dir="$1"
  local pattern="$2"
  local label="$3"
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
  local log="$1"
  local line_re="$2"
  local key="$3"
  awk -v line_re="$line_re" -v key="$key" '
    $0 ~ line_re {
      for (i = 1; i <= NF; i++) {
        split($i, kv, "=")
        if (kv[1] == key) {
          print kv[2]
          exit
        }
      }
    }
  ' "$log"
}

extract_mrr() {
  local log="$1"
  awk '/^MRR@10 =/ { print $3; exit }' "$log"
}

extract_recall() {
  local log="$1"
  awk '/^Recall@10 =/ { print $3; exit }' "$log"
}

require_nonempty() {
  local value="$1"
  local label="$2"
  local log="$3"
  if [[ -z "$value" ]]; then
    echo "Failed to parse ${label} from ${log}" >&2
    exit 1
  fi
}

write_csv_header() {
  local csv="$1"
  cat > "$csv" <<EOF
backend,dataset,n_docs,dim,clusters,num_queries,total_avg_ms,total_p95_ms,query_prep_avg_ms,send_avg_ms,recv_avg_ms,decode_avg_ms,ranking_avg_ms,mrr_at10,recall_at10
EOF
}

write_server_csv_header() {
  local csv="$1"
  cat > "$csv" <<EOF
backend,search_index,probes,recv_ms,answer_ms,send_ms,total_ms,avg_answer_per_probe_ms,pim_total_ms,pim_non_kernel_ms,pim_pack_query_ms,pim_h2d_query_ms,pim_d2h_prepare_ms,pim_kernel_ms,pim_d2h_result_ms,pim_result_reconstruct_ms,pim_unpack_ms,pim_residual_ms,pim_avg_total_per_probe_ms,pim_avg_kernel_per_probe_ms
EOF
}

parse_server_csv() {
  awk '
    function value_for(key,    i, kv) {
      for (i = 1; i <= NF; ++i) {
        split($i, kv, "=")
        if (kv[1] == key) return kv[2]
      }
      return ""
    }
    function reset_pending() {
      pending = 0
      backend = probes = recv = answer = send = total = avg_answer = ""
      pim_total = pim_non_kernel = pim_pack_query = pim_h2d_query = ""
      pim_d2h_prepare = pim_kernel = pim_d2h_result = ""
      pim_result_reconstruct = pim_unpack = pim_residual = ""
      pim_avg_total = pim_avg_kernel = ""
    }
    function print_pending() {
      if (!pending) return
      ++search_index
      printf "%s,%d,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s\n",
        backend, search_index, probes, recv, answer, send, total, avg_answer,
        pim_total, pim_non_kernel, pim_pack_query, pim_h2d_query,
        pim_d2h_prepare, pim_kernel, pim_d2h_result, pim_result_reconstruct,
        pim_unpack, pim_residual, pim_avg_total, pim_avg_kernel
      fflush()
      reset_pending()
    }
    /^Search timing:/ {
      print_pending()
      backend = value_for("backend")
      probes = value_for("probes")
      recv = value_for("recv")
      answer = value_for("answer")
      send = value_for("send")
      total = value_for("total")
      avg_answer = value_for("avg_answer_per_probe")
      pending = 1
      if (backend != "pim") {
        print_pending()
      }
      next
    }
    /^[[:space:]]*pim_answer\(ms\):/ {
      if (pending && backend == "pim") {
        pim_total = value_for("total")
        pim_non_kernel = value_for("non_kernel")
        pim_pack_query = value_for("pack_query")
        pim_h2d_query = value_for("h2d_query")
        pim_d2h_prepare = value_for("d2h_prepare")
        pim_kernel = value_for("kernel")
        pim_d2h_result = value_for("d2h_result")
        pim_result_reconstruct = value_for("result_reconstruct")
        pim_unpack = value_for("unpack")
        pim_residual = value_for("residual")
        pim_avg_total = value_for("avg_total_per_probe")
        pim_avg_kernel = value_for("avg_kernel_per_probe")
        print_pending()
      }
      next
    }
    END {
      print_pending()
    }
  '
}

append_csv_row() {
  local csv="$1"
  shift
  local first=1
  for field in "$@"; do
    if [[ "$first" == "1" ]]; then
      first=0
    else
      printf ',' >> "$csv"
    fi
    printf '%s' "$field" >> "$csv"
  done
  printf '\n' >> "$csv"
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
    echo "[retry] command failed; waiting for server (${attempt}/${CONNECT_RETRIES})"
    sleep "$CONNECT_RETRY_SLEEP"
    attempt=$((attempt + 1))
  done
}

run_server() {
  local backend="$1"
  validate_backend "$backend"
  require_binary "$SERVER_BIN"

  local run_id
  run_id="$(date +%Y%m%d_%H%M%S)_server_${backend}"
  local out_dir="$OUT_ROOT/$run_id"
  local server_log="$out_dir/server_${backend}.log"
  local server_csv="$out_dir/server_${backend}.csv"
  mkdir -p "$out_dir"
  write_server_csv_header "$server_csv"

  local -a args=(
    --ip "$SERVER_BIND_IP"
    --port "$PORT"
    --threads "$SERVER_THREADS"
    --answer-backend "$backend"
    --exit-after-searches 1
  )

  if [[ "$backend" == "pim" ]]; then
    require_file "$PIM_BINARY" "PIM binary"
    args+=(--pim-dpus "$PIM_DPUS" --pim-binary "$PIM_BINARY")
  fi

  echo "[server] backend=${backend} output=${out_dir}"
  echo "[server] log=${server_log}"
  echo "[server] csv=${server_csv}"
  stdbuf -oL -eL "$SERVER_BIN" "${args[@]}" 2>&1 \
    | tee "$server_log" >(parse_server_csv >> "$server_csv")
}

run_client_backend() {
  local backend="$1"
  local out_dir="$2"
  local summary_csv="$3"
  validate_backend "$backend"
  require_binary "$CLIENT_BIN"

  local host
  host="$(server_ip_for_backend "$backend")"

  local log_dir="$out_dir/logs"
  mkdir -p "$log_dir"

  echo "[bench] backend=${backend} host=${host} port=${PORT}"

  for dataset in "${DATASETS[@]}"; do
    local dataset_dir="$DATASETS_DIR/$dataset"
    local corpus="$dataset_dir/corpus.fbin"
    local queries="$dataset_dir/queries.fbin"
    local qrels="$dataset_dir/qrels.ibin"
    local clusters
    local state
    local payload

    require_file "$corpus" "${dataset} corpus"
    require_file "$queries" "${dataset} queries"
    require_file "$qrels" "${dataset} qrels"

    clusters="$(resolve_single_artifact "$dataset_dir" '*.OGP*.clusters' "${dataset} OGP clusters")"
    state="${clusters%.clusters}.impress_state.bin"
    payload="${state}.payload.bin"
    require_file "$state" "${dataset} state"
    require_file "$payload" "${dataset} payload"

    local n_docs
    local actual_shards
    read -r actual_shards n_docs < "$clusters"

    local upload_log="$log_dir/${backend}_${dataset}_upload.log"
    local search_log="$log_dir/${backend}_${dataset}_search.log"
    local dataset_csv="$out_dir/${backend}_${dataset}.csv"

    echo "[upload] dataset=${dataset} state=${state}"
    run_with_connect_retry "$upload_log" \
      "$CLIENT_BIN" \
      --mode upload \
      --host "$host" \
      --port "$PORT" \
      --threads "$CLIENT_THREADS" \
      --state "$state" \
      >"$upload_log" 2>&1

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
      --k "$TOPK"
    )

    search_args+=(--max-queries "$MAX_QUERIES")

    echo "[search] dataset=${dataset}"
    "$CLIENT_BIN" "${search_args[@]}" >"$search_log" 2>&1

    local total_avg
    local query_prep_avg
    local send_avg
    local recv_avg
    local decode_avg
    local ranking_avg
    local total_p95
    local samples
    local warmup
    local mrr
    local recall
    local dim
    local num_queries

    total_avg="$(extract_metric "$search_log" '^Steady-state average stages' 'total')"
    query_prep_avg="$(extract_metric "$search_log" '^Steady-state average stages' 'query_prep')"
    send_avg="$(extract_metric "$search_log" '^Steady-state average stages' 'send')"
    recv_avg="$(extract_metric "$search_log" '^Steady-state average stages' 'recv')"
    decode_avg="$(extract_metric "$search_log" '^Steady-state average stages' 'decode')"
    ranking_avg="$(extract_metric "$search_log" '^Steady-state average stages' 'ranking')"
    total_p95="$(extract_metric "$search_log" '^Steady-state latency' 'p95')"
    samples="$(extract_metric "$search_log" '^Steady-state latency' 'samples')"
    warmup="$(extract_metric "$search_log" '^Steady-state latency' 'warmup_discarded')"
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
    require_nonempty "$warmup" "warmup_discarded" "$search_log"
    require_nonempty "$mrr" "mrr_at10" "$search_log"
    require_nonempty "$recall" "recall_at10" "$search_log"
    require_nonempty "$dim" "dim" "$search_log"

    num_queries=$((samples + warmup))

    write_csv_header "$dataset_csv"
    append_csv_row "$dataset_csv" \
      "$backend" "$dataset" "$n_docs" "$dim" "$actual_shards" "$num_queries" \
      "$total_avg" "$total_p95" "$query_prep_avg" \
      "$send_avg" "$recv_avg" "$decode_avg" "$ranking_avg" "$mrr" "$recall"

    append_csv_row "$summary_csv" \
      "$backend" "$dataset" "$n_docs" "$dim" "$actual_shards" "$num_queries" \
      "$total_avg" "$total_p95" "$query_prep_avg" \
      "$send_avg" "$recv_avg" "$decode_avg" "$ranking_avg" "$mrr" "$recall"

    echo "[done] dataset=${dataset} total_avg_ms=${total_avg} total_p95_ms=${total_p95} mrr_at10=${mrr}"
  done
}

run_client() {
  local requested_backend="${1:-both}"
  local run_id
  run_id="$(date +%Y%m%d_%H%M%S)_${requested_backend}"
  local out_dir="$OUT_ROOT/$run_id"
  local summary_csv="$out_dir/summary.csv"
  mkdir -p "$out_dir"
  write_csv_header "$summary_csv"

  echo "[bench] output=${out_dir}"

  local backend
  while IFS= read -r backend; do
    run_client_backend "$backend" "$out_dir" "$summary_csv"
  done < <(backends_for_client "$requested_backend")

  echo "[done] summary=${summary_csv}"
}

if [[ $# -lt 1 || $# -gt 2 ]]; then
  usage >&2
  exit 1
fi

mode="$1"
backend="${2:-both}"

case "$mode" in
  server)
    if [[ $# -ne 2 ]]; then
      usage >&2
      exit 1
    fi
    run_server "$backend"
    ;;
  client) run_client "$backend" ;;
  *)
    usage >&2
    exit 1
    ;;
esac
