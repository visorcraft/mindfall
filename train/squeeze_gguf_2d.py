#!/usr/bin/env python3
"""Squeeze trailing 1-dimensions in GGUF v3 tensor descriptors for TriPi NPU packing.

`llama-quantize` pads tensor descriptors to 4D (e.g. [2560, 10240, 1, 1]), whereas
`tripi-pack-npu` strictly expects squeezed 2D/1D tensor dimensions ([2560, 10240]).
This tool rewrites only the GGUF header metadata (tensor n_dims + dims array) while
preserving tensor payloads and alignment bit-for-bit.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import struct
import sys
from pathlib import Path
from typing import List, Tuple

GGUF_MAGIC = b"GGUF"

# GGUF metadata value type IDs -> fixed byte sizes (None = variable length)
GGUF_FIXED_SIZES = {
    0: 1,  # UINT8
    1: 1,  # INT8
    2: 2,  # UINT16
    3: 2,  # INT16
    4: 4,  # UINT32
    5: 4,  # INT32
    6: 4,  # FLOAT32
    7: 1,  # BOOL
    10: 8,  # UINT64
    11: 8,  # INT64
    12: 8,  # FLOAT64
}


def _read_u32(buf: memoryview, pos: int) -> Tuple[int, int]:
    return struct.unpack_from("<I", buf, pos)[0], pos + 4


def _read_u64(buf: memoryview, pos: int) -> Tuple[int, int]:
    return struct.unpack_from("<Q", buf, pos)[0], pos + 8


def _read_str(buf: memoryview, pos: int) -> Tuple[bytes, int]:
    n, pos = _read_u64(buf, pos)
    return bytes(buf[pos : pos + n]), pos + n


def _skip_value(buf: memoryview, pos: int, vtype: int) -> Tuple[int, int | None]:
    """Skip a GGUF KV value; returns (new_pos, uint32_value_if_scalar_u32)."""
    if vtype == 8:  # STRING
        _, pos = _read_str(buf, pos)
        return pos, None
    if vtype == 9:  # ARRAY
        elem_type, pos = _read_u32(buf, pos)
        count, pos = _read_u64(buf, pos)
        if elem_type in GGUF_FIXED_SIZES:
            return pos + count * GGUF_FIXED_SIZES[elem_type], None
        for _ in range(count):
            pos, _ = _skip_value(buf, pos, elem_type)
        return pos, None
    size = GGUF_FIXED_SIZES.get(vtype)
    if size is None:
        raise ValueError(f"Unsupported GGUF metadata value type: {vtype}")
    val = struct.unpack_from("<I", buf, pos)[0] if vtype == 4 else None
    return pos + size, val


def _align_up(offset: int, alignment: int) -> int:
    rem = offset % alignment
    return offset if rem == 0 else offset + (alignment - rem)


def squeeze_gguf_file(src_path: Path, dst_path: Path) -> dict:
    """Rewrite GGUF v3 file squeezing trailing 1-dims in tensor descriptors."""
    file_size = src_path.stat().st_size
    # Read header portion (up to 64 MiB covers all known GGUF v3 headers)
    header_cap = min(file_size, 64 * 1024 * 1024)
    with open(src_path, "rb") as fh:
        head_bytes = fh.read(header_cap)
    buf = memoryview(head_bytes)

    if len(head_bytes) < 24 or bytes(buf[0:4]) != GGUF_MAGIC:
        raise ValueError(f"{src_path} is not a valid GGUF file")

    version, pos = _read_u32(buf, 4)
    if version < 2:
        raise ValueError(f"Unsupported GGUF version {version} (expected >= 2)")
    n_tensors, pos = _read_u64(buf, pos)
    n_kv, pos = _read_u64(buf, pos)

    alignment = 32
    kv_start = pos
    for _ in range(n_kv):
        key_b, pos = _read_str(buf, pos)
        vtype, pos = _read_u32(buf, pos)
        pos, u32_val = _skip_value(buf, pos, vtype)
        if key_b == b"general.alignment" and u32_val is not None and u32_val > 0:
            alignment = u32_val
    kv_end = pos

    out_header = bytearray()
    out_header.extend(buf[0:kv_end])

    squeezed_count = 0
    for _ in range(n_tensors):
        name_b, pos = _read_str(buf, pos)
        n_dims, pos = _read_u32(buf, pos)
        dims: List[int] = []
        for _ in range(n_dims):
            d, pos = _read_u64(buf, pos)
            dims.append(d)
        ggml_type, pos = _read_u32(buf, pos)
        tensor_offset, pos = _read_u64(buf, pos)

        new_dims = list(dims)
        while len(new_dims) > 1 and new_dims[-1] == 1:
            new_dims.pop()
        if len(new_dims) != len(dims):
            squeezed_count += 1

        out_header.extend(struct.pack("<Q", len(name_b)))
        out_header.extend(name_b)
        out_header.extend(struct.pack("<I", len(new_dims)))
        for d in new_dims:
            out_header.extend(struct.pack("<Q", d))
        out_header.extend(struct.pack("<I", ggml_type))
        out_header.extend(struct.pack("<Q", tensor_offset))

    src_data_offset = _align_up(pos, alignment)
    dst_data_offset = _align_up(len(out_header), alignment)
    pad_len = dst_data_offset - len(out_header)
    if pad_len > 0:
        out_header.extend(b"\x00" * pad_len)

    dst_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dst_path.with_suffix(dst_path.suffix + ".tmp")
    hasher = hashlib.sha256()
    with open(src_path, "rb") as fin, open(tmp_path, "wb") as fout:
        fout.write(out_header)
        hasher.update(out_header)
        fin.seek(src_data_offset)
        chunk_size = 16 * 1024 * 1024
        while True:
            chunk = fin.read(chunk_size)
            if not chunk:
                break
            fout.write(chunk)
            hasher.update(chunk)
    tmp_path.replace(dst_path)

    return {
        "status": "ok",
        "src": str(src_path),
        "dst": str(dst_path),
        "version": version,
        "n_tensors": n_tensors,
        "squeezed_tensors": squeezed_count,
        "alignment": alignment,
        "src_data_offset": src_data_offset,
        "dst_data_offset": dst_data_offset,
        "payload_bytes": file_size - src_data_offset,
        "output_bytes": dst_path.stat().st_size,
        "sha256": hasher.hexdigest(),
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Squeeze trailing 1-dims in GGUF v3 tensor descriptors.")
    p.add_argument("src", type=Path, help="Input GGUF path")
    p.add_argument("dst", type=Path, help="Output GGUF path")
    args = p.parse_args()
    summary = squeeze_gguf_file(args.src, args.dst)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
