#!/usr/bin/env bash
set -euo pipefail

ROOT="${ROOT:-/home/ubuntu/mpoki}"
DATASETS_DIR="${DATASETS_DIR:-${ROOT}/IMPRESS/datasets}"
BUILD_GP_INDEX_L2="${BUILD_GP_INDEX_L2:-${ROOT}/gp-ann/release_l2/BuildGPIndex}"
BUILD_GP_INDEX_MIPS="${BUILD_GP_INDEX_MIPS:-${ROOT}/gp-ann/release_mips/BuildGPIndex}"
AUTO_BUILD_GP_INDEX="${AUTO_BUILD_GP_INDEX:-1}"

MODE="${MODE:-strong}"
OVERLAP="${OVERLAP:-0.1}"
SKIP_EXISTING="${SKIP_EXISTING:-1}"
DATASETS="${DATASETS:-}"

ensure_build_gp_index() {
  local distance_mode="$1"  # l2|mips
  local binary_path="$2"
  local build_dir

  if [[ -x "${binary_path}" ]]; then
    return 0
  fi

  if [[ "${AUTO_BUILD_GP_INDEX}" != "1" ]]; then
    echo "BuildGPIndex not found or not executable: ${binary_path}" >&2
    echo "Set AUTO_BUILD_GP_INDEX=1 to auto-compile it." >&2
    return 1
  fi

  if [[ "${distance_mode}" == "l2" ]]; then
    build_dir="${ROOT}/gp-ann/release_l2"
    echo "[build-bin] Building L2 BuildGPIndex at ${binary_path}"
    cmake -S "${ROOT}/gp-ann" -B "${build_dir}" -DCMAKE_BUILD_TYPE=Release -DMIPS_DISTANCE=OFF
  else
    build_dir="${ROOT}/gp-ann/release_mips"
    echo "[build-bin] Building MIPS BuildGPIndex at ${binary_path}"
    cmake -S "${ROOT}/gp-ann" -B "${build_dir}" -DCMAKE_BUILD_TYPE=Release -DMIPS_DISTANCE=ON
  fi

  cmake --build "${build_dir}" --target BuildGPIndex -j

  if [[ ! -x "${binary_path}" ]]; then
    echo "Build succeeded but binary still missing: ${binary_path}" >&2
    return 1
  fi
}

# dataset_dir output_prefix requested_k max_corpus target_actual_shards
CONFIGS=(
  "deep1b-1M deep 61 1000000 64"
  "deep1b-5M deep 244 5000000 256"
  "deep1b-10M deep 488 10000000 512"
  "deep1b-20M deep 977 20000000 1024"
  "deep1b-50M deep 1954 50000000 2048"
  "ms_marco msmarco 488 8841823 512"
  "tripclick tripclick 122 1523871 128"
)

for cfg in "${CONFIGS[@]}"; do
  read -r dataset output_prefix requested_k max_corpus target_actual <<<"${cfg}"

  if [[ -n "${DATASETS}" && ! " ${DATASETS} " =~ " ${dataset} " ]]; then
    continue
  fi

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

  # DEEP1B-family datasets should use L2 partitioning/routing artifacts.
  distance_mode="mips"
  build_gp_index="${BUILD_GP_INDEX_MIPS}"
  if [[ "${dataset}" == deep1b-* ]]; then
    distance_mode="l2"
    build_gp_index="${BUILD_GP_INDEX_L2}"
  fi
  ensure_build_gp_index "${distance_mode}" "${build_gp_index}"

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
  echo "        distance_mode=${distance_mode}"
  echo "        build_gp_index=${build_gp_index}"
  echo "        overlap=${OVERLAP}"
  echo "        output_prefix=${prefix}"
  echo "============================================================"

  "${build_gp_index}" \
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
