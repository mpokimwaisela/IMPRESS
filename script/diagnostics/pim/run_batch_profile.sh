#!/usr/bin/env bash
# Build and run only diagnostic copies; the working build is read-only.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/../../.." && pwd)"
OUTPUT_DIR="${PIM_PROFILE_OUTPUT:-$ROOT_DIR/benchmarks/results/diagnostics/pim_batch/qps_profile_20260927}"
BUILD_DIR="${PIM_PROFILE_BUILD_DIR:-$ROOT_DIR/build}"
TASKLET="${PIM_PROFILE_TASKLET:-0}"
# Refuse linked CSV destinations before either builder writes anything.
python3 - "$ROOT_DIR" "$OUTPUT_DIR" "$TASKLET" <<'PY_GUARD'
import sys
from pathlib import Path
root, output = (Path(value).resolve() for value in sys.argv[1:3])
tasklet = int(sys.argv[3])
if not 0 <= tasklet < 12:
    raise SystemExit('PIM_PROFILE_TASKLET must be in [0,11]')
artifact_root = root / 'benchmarks/results/diagnostics/pim_batch'
if output == artifact_root or not output.is_relative_to(artifact_root):
    raise SystemExit('PIM_PROFILE_OUTPUT must be a subdirectory of benchmarks/results/diagnostics/pim_batch')
for name in (f'control_t{tasklet}_timing.csv', f'profile_t{tasklet}_timing.csv',
             f'profile_t{tasklet}_raw.csv', f'profile_t{tasklet}_summary.json'):
    path = output / name
    if (path.is_symlink() or (path.exists() and
            (not path.is_file() or path.stat().st_nlink > 1))):
        raise SystemExit(f'refusing unsafe generated path: {path}')
PY_GUARD
python3 "$SCRIPT_DIR/build_batch_profile.py" --output-dir "$OUTPUT_DIR" \
  --tasklet "$TASKLET" --reference-binary "$BUILD_DIR/dpu_gemv_fermat_batch_qps.bin"
python3 "$SCRIPT_DIR/build_profile_host.py" --output-dir "$OUTPUT_DIR" \
  --build-dir "$BUILD_DIR"
BENCH="$OUTPUT_DIR/pim_batch_profile_bench"
COMMON=(--baseline-binary "$BUILD_DIR/dpu_gemv_fermat.bin"
  --dpus "${PIM_PROFILE_DPUS:-0}" --batch-sizes "${PIM_PROFILE_BATCHES:-4,16}"
  --repetitions "${PIM_PROFILE_REPETITIONS:-3}" "$@")
CONTROL="$OUTPUT_DIR/control_t${TASKLET}_timing.csv"
TIMING="$OUTPUT_DIR/profile_t${TASKLET}_timing.csv"
RAW="$OUTPUT_DIR/profile_t${TASKLET}_raw.csv"
timeout --kill-after=5s "${PIM_PROFILE_TIMEOUT:-180s}" "$BENCH" "${COMMON[@]}" \
  --batch-binary "$OUTPUT_DIR/batch_profile_none_t${TASKLET}.bin" --out "$CONTROL"
timeout --kill-after=5s "${PIM_PROFILE_TIMEOUT:-180s}" "$BENCH" "${COMMON[@]}" \
  --batch-binary "$OUTPUT_DIR/batch_profile_coarse_t${TASKLET}.bin" \
  --out "$TIMING" --profile-out "$RAW"
python3 "$SCRIPT_DIR/summarize_batch_profile.py" "$RAW" \
  --timings "$TIMING" --control-timings "$CONTROL" \
  --out "$OUTPUT_DIR/profile_t${TASKLET}_summary.json"
