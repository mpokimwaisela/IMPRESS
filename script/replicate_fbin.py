#!/usr/bin/env python3
"""Create a synthetic .fbin corpus by prefixing or replicating an existing one."""

from __future__ import annotations

import argparse
import os
import struct
from pathlib import Path


HEADER_STRUCT = struct.Struct("<ii")
CHUNK_BYTES = 16 * 1024 * 1024


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create a synthetic .fbin corpus by prefixing or replicating rows."
    )
    parser.add_argument("--src", required=True, help="Source .fbin file")
    parser.add_argument("--out", required=True, help="Output .fbin file")
    parser.add_argument(
        "--rows",
        required=True,
        type=int,
        help="Target number of rows in the output corpus",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Overwrite the output even if it already matches the requested shape",
    )
    return parser.parse_args()


def copy_exact(src_handle, dst_handle, remaining_bytes: int) -> None:
    while remaining_bytes > 0:
        chunk = src_handle.read(min(CHUNK_BYTES, remaining_bytes))
        if not chunk:
            raise RuntimeError("Unexpected EOF while replicating source corpus")
        dst_handle.write(chunk)
        remaining_bytes -= len(chunk)


def output_matches(path: Path, rows: int, dim: int, row_bytes: int) -> bool:
    if not path.exists():
        return False
    expected_bytes = HEADER_STRUCT.size + rows * row_bytes
    if path.stat().st_size != expected_bytes:
        return False
    with path.open("rb") as handle:
        header = handle.read(HEADER_STRUCT.size)
    if len(header) != HEADER_STRUCT.size:
        return False
    out_rows, out_dim = HEADER_STRUCT.unpack(header)
    return out_rows == rows and out_dim == dim


def main() -> int:
    args = parse_args()
    src_path = Path(args.src)
    out_path = Path(args.out)

    if args.rows <= 0:
        raise ValueError("--rows must be > 0")

    with src_path.open("rb") as src_handle:
        header = src_handle.read(HEADER_STRUCT.size)
        if len(header) != HEADER_STRUCT.size:
            raise RuntimeError(f"Invalid .fbin header: {src_path}")
        src_rows, dim = HEADER_STRUCT.unpack(header)
        if src_rows <= 0 or dim <= 0:
            raise RuntimeError(f"Invalid .fbin shape in: {src_path}")

        row_bytes = dim * 4
        payload_offset = HEADER_STRUCT.size
        payload_bytes = src_rows * row_bytes

        if not args.force and output_matches(out_path, args.rows, dim, row_bytes):
            print(
                f"Reusing existing synthetic corpus: {out_path} "
                f"rows={args.rows} dim={dim}"
            )
            return 0

        out_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
        if tmp_path.exists():
            tmp_path.unlink()

        full_repeats, remainder_rows = divmod(args.rows, src_rows)

        with tmp_path.open("wb") as dst_handle:
            dst_handle.write(HEADER_STRUCT.pack(args.rows, dim))

            for _ in range(full_repeats):
                src_handle.seek(payload_offset)
                copy_exact(src_handle, dst_handle, payload_bytes)

            if remainder_rows:
                src_handle.seek(payload_offset)
                copy_exact(src_handle, dst_handle, remainder_rows * row_bytes)

        os.replace(tmp_path, out_path)

    print(
        f"Wrote synthetic corpus: {out_path} rows={args.rows} dim={dim} "
        f"(source_rows={src_rows})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
