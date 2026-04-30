#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="${ROOT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
DATASETS_DIR="${DATASETS_DIR:-${ROOT_DIR}/datasets}"
CLIENT_BIN="${CLIENT_BIN:-${ROOT_DIR}/build/search/client}"

THREADS="${THREADS:-$(nproc)}"
SKIP_EXISTING="${SKIP_EXISTING:-1}"
SEED="${SEED:-42}"
CHUNK_B="${CHUNK_B:-}"
PRIME="${PRIME:-}"
DATASETS="${DATASETS:-}"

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

dataset_dirs=()
if [[ -n "$DATASETS" ]]; then
  for dataset in $DATASETS; do
    dataset_dirs+=("${DATASETS_DIR}/${dataset}")
  done
else
  while IFS= read -r dir; do
    dataset_dirs+=("$dir")
  done < <(find "$DATASETS_DIR" -mindepth 1 -maxdepth 1 -type d | sort)
fi

require_binary "$CLIENT_BIN"

if [[ ${#dataset_dirs[@]} -eq 0 ]]; then
  echo "No dataset directories found under ${DATASETS_DIR}" >&2
  exit 1
fi

for dataset_dir in "${dataset_dirs[@]}"; do
  dataset="$(basename "$dataset_dir")"
  corpus="${dataset_dir}/corpus.fbin"
  ogp_dir="${dataset_dir}/gp_index_ogp"

  require_file "$corpus" "${dataset} corpus"
  if [[ ! -d "$ogp_dir" ]]; then
    echo "Missing OGP index directory for ${dataset}: ${ogp_dir}" >&2
    exit 1
  fi

  clusters_files=()
  while IFS= read -r clusters; do
    clusters_files+=("$clusters")
  done < <(find "$ogp_dir" -maxdepth 1 -type f -name '*.OGP*.clusters' | sort)

  if [[ ${#clusters_files[@]} -eq 0 ]]; then
    echo "No OGP clusters file found for ${dataset} in ${ogp_dir}" >&2
    exit 1
  fi

  for clusters in "${clusters_files[@]}"; do
    base="${clusters%.clusters}"
    state="${base}.impress_state.bin"
    payload="${state}.payload.bin"

    if [[ "$SKIP_EXISTING" == "1" && -s "$state" && -s "$payload" ]]; then
      echo "[skip] ${dataset}: existing state=${state}"
      continue
    fi

    echo "============================================================"
    echo "[build-state] dataset=${dataset}"
    echo "              corpus=${corpus}"
    echo "              clusters=${clusters}"
    echo "              state=${state}"
    echo "              payload=${payload}"
    echo "============================================================"

    args=(
      --mode build
      --build-only
      --partitioner ogp
      --corpus "$corpus"
      --state "$state"
      --ogp-clusters "$clusters"
      --threads "$THREADS"
      --seed "$SEED"
    )

    if [[ -n "$CHUNK_B" ]]; then
      args+=(--chunk-B "$CHUNK_B")
    fi
    if [[ -n "$PRIME" ]]; then
      args+=(--prime "$PRIME")
    fi

    "$CLIENT_BIN" "${args[@]}"
  done
done
