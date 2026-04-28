#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD_ROOT="${ROOT_DIR}/build"
EMVP_BUILD_DIR="${BUILD_ROOT}/emvp"
TIMING_BIN="${EMVP_BUILD_DIR}/batch_timing_test"

OUT_DIR="${EMVP_KERNEL_COMPARE_OUT_DIR:-${ROOT_DIR}/benchmarks/kernel_compare/latest}"
OUT_CSV="${OUT_DIR}/kernel_timings.csv"
STATUS_CSV="${OUT_DIR}/kernel_status.csv"
LOG_DIR="${OUT_DIR}/logs"

M=8192
L=8192
K=16
N=""
S=2
MAX_BATCH=16
SEED=42

usage() {
  cat <<EOF
Usage: $0 [options] [pim_binary ...]

Options:
  --m M
  --l L
  --k K
  --n N              Overrides k as n-l
  --s S
  --max-batch N
  --seed N
  --out-dir PATH

If no kernel binaries are provided, the script compares a default set from ${BUILD_ROOT}.
EOF
}

require_value() {
  local flag="$1"
  local value="${2-}"
  if [[ -z "${value}" ]]; then
    echo "Missing value for ${flag}" >&2
    exit 1
  fi
  printf '%s' "${value}"
}

POSITIONAL=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --m) M="$(require_value "$1" "${2-}")"; shift 2 ;;
    --l) L="$(require_value "$1" "${2-}")"; shift 2 ;;
    --k) K="$(require_value "$1" "${2-}")"; shift 2 ;;
    --n) N="$(require_value "$1" "${2-}")"; shift 2 ;;
    --s) S="$(require_value "$1" "${2-}")"; shift 2 ;;
    --max-batch) MAX_BATCH="$(require_value "$1" "${2-}")"; shift 2 ;;
    --seed) SEED="$(require_value "$1" "${2-}")"; shift 2 ;;
    --out-dir) OUT_DIR="$(require_value "$1" "${2-}")"; shift 2 ;;
    --help|-h) usage; exit 0 ;;
    --*) echo "Unknown option: $1" >&2; usage; exit 1 ;;
    *) POSITIONAL+=("$1"); shift ;;
  esac
done

OUT_CSV="${OUT_DIR}/kernel_timings.csv"
STATUS_CSV="${OUT_DIR}/kernel_status.csv"
LOG_DIR="${OUT_DIR}/logs"

mkdir -p "${OUT_DIR}" "${LOG_DIR}"

if [[ ! -x "${TIMING_BIN}" ]]; then
  echo "Missing timing binary: ${TIMING_BIN}" >&2
  exit 1
fi

if [[ -n "${N}" ]]; then
  if (( N < L )); then
    echo "--n must be >= --l" >&2
    exit 1
  fi
  K=$((N - L))
fi

N=$((L + K))
if (( S <= 0 || (N % S) != 0 )); then
  echo "Invalid dimensions: require (l + k) % s == 0" >&2
  exit 1
fi

if [[ ${#POSITIONAL[@]} -eq 0 ]]; then
  CANDIDATES=(
    "${BUILD_ROOT}/dpu_gemv_fermat.bin"
    "${BUILD_ROOT}/dpu_gemv_batched_fermat.bin"
    "${BUILD_ROOT}/dpu_gemv_rns.bin"
  )
else
  CANDIDATES=("${POSITIONAL[@]}")
fi

KERNELS=()
for candidate in "${CANDIDATES[@]}"; do
  if [[ -f "${candidate}" ]]; then
    KERNELS+=("${candidate}")
  else
    echo "Skipping missing kernel binary: ${candidate}" >&2
  fi
done

if [[ ${#KERNELS[@]} -eq 0 ]]; then
  echo "No kernel binaries found to compare." >&2
  exit 1
fi

echo "kernel,status,log_path" > "${STATUS_CSV}"
master_initialized=0

for kernel in "${KERNELS[@]}"; do
  kernel_name="$(basename "${kernel}" .bin)"
  run_csv="${OUT_DIR}/${kernel_name}.csv"
  run_log="${LOG_DIR}/${kernel_name}.log"

  echo "Running ${kernel_name}" >&2
  set +e
  "${TIMING_BIN}" \
    --pim-binary "${kernel}" \
    --m "${M}" \
    --l "${L}" \
    --k "${K}" \
    --s "${S}" \
    --max-batch "${MAX_BATCH}" \
    --seed "${SEED}" \
    --csv-out "${run_csv}" > "${run_log}" 2>&1
  status=$?
  set -e

  if [[ ${status} -ne 0 ]]; then
    echo "${kernel_name},failed,${run_log}" >> "${STATUS_CSV}"
    echo "  failed: ${kernel_name} (see ${run_log})" >&2
    continue
  fi

  echo "${kernel_name},ok,${run_log}" >> "${STATUS_CSV}"

  if [[ ${master_initialized} -eq 0 ]]; then
    awk -F, -v kernel="${kernel_name}" '
      NR==1 { print "kernel," $0; next }
      { print kernel "," $0 }
    ' "${run_csv}" > "${OUT_CSV}"
    master_initialized=1
  else
    awk -F, -v kernel="${kernel_name}" '
      NR==1 { next }
      { print kernel "," $0 }
    ' "${run_csv}" >> "${OUT_CSV}"
  fi
done

if [[ ${master_initialized} -eq 0 ]]; then
  echo "All kernel runs failed. See ${STATUS_CSV}." >&2
  exit 1
fi

echo "Wrote ${OUT_CSV}" >&2
echo "Wrote ${STATUS_CSV}" >&2
