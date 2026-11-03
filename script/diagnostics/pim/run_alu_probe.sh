#!/usr/bin/env bash
# Standalone SDK-only build and run. UPMEM_PROFILE is inherited by the host.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/../../.." && pwd)"
OUTPUT_DIR="${PIM_DIAG_OUTPUT:-$ROOT_DIR/benchmarks/results/diagnostics/pim_batch/alu_probe}"
TASKLETS="${PIM_DIAG_TASKLETS:-12}"
mkdir -p "$OUTPUT_DIR"

dpu_flags=(-O2 -g -DNR_TASKLETS="$TASKLETS")
dpu-upmem-dpurte-clang "${dpu_flags[@]}" "$SCRIPT_DIR/alu_probe_dpu.c" \
  -o "$OUTPUT_DIR/alu_probe_dpu"
dpu-upmem-dpurte-clang "${dpu_flags[@]}" -S "$SCRIPT_DIR/alu_probe_dpu.c" \
  -o "$OUTPUT_DIR/alu_probe_dpu.s"
read -r -a sdk_flags <<< "$(dpu-pkg-config --cflags --libs dpu)"
"${CC:-cc}" -O2 -g -std=c11 -Wall -Wextra -Werror -DNR_TASKLETS="$TASKLETS" \
  "$SCRIPT_DIR/alu_probe_host.c" "${sdk_flags[@]}" -o "$OUTPUT_DIR/alu_probe_host"
if [[ "${1:-}" == "--build-only" ]]; then
  exit 0
fi
timeout --kill-after=5s "${PIM_DIAG_TIMEOUT:-30s}" \
  "$OUTPUT_DIR/alu_probe_host" "$OUTPUT_DIR/alu_probe_dpu" "$@"
