#!/usr/bin/env bash
set -euo pipefail

ROOT="${ROOT:-/home/ubuntu/mpoki}"
DATASETS_DIR="${DATASETS_DIR:-${ROOT}/IMPRESS/datasets}"
BUILD_GP_INDEX="${BUILD_GP_INDEX:-${ROOT}/gp-ann/release_mips/BuildGPIndex}"

MODE="${MODE:-strong}"
OVERLAP="${OVERLAP:-0.1}"
SKIP_EXISTING="${SKIP_EXISTING:-1}"

# dataset_dir output_prefix requested_k max_corpus target_actual_shards
CONFIGS=(
  "deep1b-1M deep 61 1000000 64"
  "deep1b-5M deep 244 5000000 256"
  "deep1b-10M deep 488 10000000 512"
  "deep1b-20M deep 977 20000000 1024"
  "deep1b-50M deep 1954 50000000 2048"
  "ms_marco msmarco 488 8841823 512"
)

if [[ ! -x "${BUILD_GP_INDEX}" ]]; then
  echo "BuildGPIndex not found or not executable: ${BUILD_GP_INDEX}" >&2
  exit 1
fi

for cfg in "${CONFIGS[@]}"; do
  read -r dataset output_prefix requested_k max_corpus target_actual <<<"${cfg}"

  dataset_dir="${DATASETS_DIR}/${dataset}"
  corpus="${dataset_dir}/corpus.fbin"
  out_dir="${dataset_dir}/gp_index_ogp"
  prefix="${out_dir}/${output_prefix}"
  base="${prefix}.k=${requested_k}.OGP.o=${OVERLAP}"
  clusters="${base}.clusters"
  hnsw="${base}.routing.hnsw"
  routing_partition="${hnsw}.routing_index_partition"

  if [[ ! -f "${corpus}" ]]; then
    echo "Missing corpus: ${corpus}" >&2
    exit 1
  fi

  mkdir -p "${out_dir}"

  if [[ "${SKIP_EXISTING}" == "1" &&
        -s "${clusters}" &&
        -s "${hnsw}" &&
        -s "${routing_partition}" ]]; then
    echo "[skip] ${dataset}: existing OGP artifacts found at ${base}.*"
    continue
  fi

  echo "============================================================"
  echo "[build] dataset=${dataset}"
  echo "        requested_k=${requested_k}"
  echo "        target_actual_shards=${target_actual}"
  echo "        overlap=${OVERLAP}"
  echo "        output_prefix=${prefix}"
  echo "============================================================"

  "${BUILD_GP_INDEX}" \
    "${corpus}" \
    "${prefix}" \
    "${requested_k}" \
    "${MODE}" \
    --max-corpus "${max_corpus}" \
    --overlap "${OVERLAP}"

  if [[ -f "${clusters}" ]]; then
    read -r actual_shards actual_n < "${clusters}"
    echo "[done] ${dataset}: actual_shards=${actual_shards} N=${actual_n}"
    if [[ "${actual_shards}" != "${target_actual}" ]]; then
      echo "[warn] ${dataset}: expected actual_shards=${target_actual}, got ${actual_shards}" >&2
    fi
  else
    echo "[warn] ${dataset}: clusters file not found after build: ${clusters}" >&2
  fi
done
