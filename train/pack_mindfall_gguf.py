#!/usr/bin/env python3
"""Stamp lightweight `mindfall.*` metadata keys onto a standard GGUF v3 file.

Computes a canonical pre-stamp tensor-payload SHA-256 (excluding mutable GGUF
metadata keys so stamping never creates a self-referential hash paradox), writes
only lightweight `mindfall.*` KV entries (mode, kv_layers, kv_preset, embedder
sidecar name/SHA-256, optional model_family contract JSON), preserves every
tensor descriptor and payload byte bit-for-bit, and supports fail-closed
`--verify`.

Zero external dependencies (stdlib only).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import struct
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

GGUF_MAGIC = b"GGUF"
HEADER_READ_CAP = 64 * 1024 * 1024
COPY_CHUNK_BYTES = 16 * 1024 * 1024
MAX_VALUE_BYTES = 64 * 1024  # 64 KiB cap per stamped metadata string/JSON
MAX_KEY_BYTES = 256
SUPPORTED_MODES = {"mongrel_kv_v2", "cascade_chsp_v1", "qwen4_mhsp_v1"}
DEFAULT_KV_PRESET_BY_MODE = {
    "mongrel_kv_v2": "l23q8_restq4",
    "cascade_chsp_v1": "chsp_v1_fp32_q8",
    "qwen4_mhsp_v1": "mhsp_v1_fp32_q8",
}
DEFAULT_KV_LAYERS_BY_MODE = {
    "mongrel_kv_v2": [5, 11, 17, 23],
    "cascade_chsp_v1": [5, 12, 19, 26, 33, 42],
    "qwen4_mhsp_v1": [3, 7, 11, 15, 19, 23, 27, 31, 35, 39],
}
BOLT_ONLY_KV_PRESETS = {"l23q8_restq4", "all_q4", "all_q8"}
EMBEDDER_FILE_FORBIDDEN = ("/", "\\", "..")

# GGUF value types (spec v2/v3)
GGUF_TYPE_UINT8 = 0
GGUF_TYPE_INT8 = 1
GGUF_TYPE_UINT16 = 2
GGUF_TYPE_INT16 = 3
GGUF_TYPE_UINT32 = 4
GGUF_TYPE_INT32 = 5
GGUF_TYPE_FLOAT32 = 6
GGUF_TYPE_BOOL = 7
GGUF_TYPE_STRING = 8
GGUF_TYPE_ARRAY = 9
GGUF_TYPE_UINT64 = 10
GGUF_TYPE_INT64 = 11
GGUF_TYPE_FLOAT64 = 12

GGUF_FIXED_SIZES = {
    GGUF_TYPE_UINT8: 1,
    GGUF_TYPE_INT8: 1,
    GGUF_TYPE_UINT16: 2,
    GGUF_TYPE_INT16: 2,
    GGUF_TYPE_UINT32: 4,
    GGUF_TYPE_INT32: 4,
    GGUF_TYPE_FLOAT32: 4,
    GGUF_TYPE_BOOL: 1,
    GGUF_TYPE_UINT64: 8,
    GGUF_TYPE_INT64: 8,
    GGUF_TYPE_FLOAT64: 8,
}


def _read_u32(buf: memoryview, pos: int) -> Tuple[int, int]:
    if pos + 4 > len(buf):
        raise ValueError("Truncated GGUF header reading uint32")
    return struct.unpack_from("<I", buf, pos)[0], pos + 4


def _read_u64(buf: memoryview, pos: int) -> Tuple[int, int]:
    if pos + 8 > len(buf):
        raise ValueError("Truncated GGUF header reading uint64")
    return struct.unpack_from("<Q", buf, pos)[0], pos + 8


def _read_str(buf: memoryview, pos: int) -> Tuple[bytes, int]:
    n, pos = _read_u64(buf, pos)
    if pos + n > len(buf):
        raise ValueError(f"Truncated GGUF header reading string of {n} bytes")
    return bytes(buf[pos : pos + n]), pos + n


def _read_value(buf: memoryview, pos: int, vtype: int) -> Tuple[int, Any]:
    """Read a GGUF KV value returning (new_pos, decoded_python_value)."""
    if vtype == GGUF_TYPE_STRING:
        s, pos = _read_str(buf, pos)
        return pos, s.decode("utf-8", errors="replace")
    if vtype == GGUF_TYPE_ARRAY:
        elem_type, pos = _read_u32(buf, pos)
        count, pos = _read_u64(buf, pos)
        if elem_type in GGUF_FIXED_SIZES:
            esz = GGUF_FIXED_SIZES[elem_type]
            end = pos + count * esz
            if end > len(buf):
                raise ValueError("Truncated GGUF header reading fixed array")
            fmt_map = {
                GGUF_TYPE_UINT8: "B",
                GGUF_TYPE_INT8: "b",
                GGUF_TYPE_UINT16: "H",
                GGUF_TYPE_INT16: "h",
                GGUF_TYPE_UINT32: "I",
                GGUF_TYPE_INT32: "i",
                GGUF_TYPE_FLOAT32: "f",
                GGUF_TYPE_BOOL: "?",
                GGUF_TYPE_UINT64: "Q",
                GGUF_TYPE_INT64: "q",
                GGUF_TYPE_FLOAT64: "d",
            }
            fmt = f"<{count}{fmt_map[elem_type]}"
            vals = list(struct.unpack_from(fmt, buf, pos)) if count else []
            return end, vals
        vals = []
        for _ in range(count):
            pos, v = _read_value(buf, pos, elem_type)
            vals.append(v)
        return pos, vals
    size = GGUF_FIXED_SIZES.get(vtype)
    if size is None:
        raise ValueError(f"Unsupported GGUF metadata value type: {vtype}")
    if pos + size > len(buf):
        raise ValueError(f"Truncated GGUF header reading scalar type {vtype}")
    fmt_map = {
        GGUF_TYPE_UINT8: "<B",
        GGUF_TYPE_INT8: "<b",
        GGUF_TYPE_UINT16: "<H",
        GGUF_TYPE_INT16: "<h",
        GGUF_TYPE_UINT32: "<I",
        GGUF_TYPE_INT32: "<i",
        GGUF_TYPE_FLOAT32: "<f",
        GGUF_TYPE_BOOL: "<?",
        GGUF_TYPE_UINT64: "<Q",
        GGUF_TYPE_INT64: "<q",
        GGUF_TYPE_FLOAT64: "<d",
    }
    return pos + size, struct.unpack_from(fmt_map[vtype], buf, pos)[0]


def _align_up(offset: int, alignment: int) -> int:
    rem = offset % alignment
    return offset if rem == 0 else offset + (alignment - rem)


def _encode_str(text: str) -> bytes:
    raw = text.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def _encode_kv_entry(key: str, vtype: int, value: Any) -> bytes:
    key_b = key.encode("utf-8")
    if len(key_b) == 0 or len(key_b) > MAX_KEY_BYTES:
        raise ValueError(f"Invalid GGUF metadata key length: {key!r}")
    out = bytearray()
    out.extend(struct.pack("<Q", len(key_b)))
    out.extend(key_b)
    out.extend(struct.pack("<I", vtype))
    if vtype == GGUF_TYPE_BOOL:
        if not isinstance(value, bool):
            raise ValueError(f"Expected bool for {key}, got {type(value).__name__}")
        out.extend(struct.pack("<?", value))
    elif vtype == GGUF_TYPE_STRING:
        if not isinstance(value, str):
            raise ValueError(f"Expected str for {key}, got {type(value).__name__}")
        raw = value.encode("utf-8")
        if len(raw) > MAX_VALUE_BYTES:
            raise ValueError(f"Metadata value for {key} exceeds {MAX_VALUE_BYTES} bytes")
        out.extend(struct.pack("<Q", len(raw)))
        out.extend(raw)
    elif vtype == GGUF_TYPE_ARRAY:
        elem_type, items = value
        if elem_type != GGUF_TYPE_UINT32:
            raise ValueError(f"Unsupported stamped array elem type: {elem_type}")
        out.extend(struct.pack("<IQ", elem_type, len(items)))
        for item in items:
            if not isinstance(item, int) or isinstance(item, bool) or item < 0 or item > 0xFFFFFFFF:
                raise ValueError(f"Invalid uint32 element {item!r} for {key}")
            out.extend(struct.pack("<I", item))
    else:
        raise ValueError(f"Unsupported stamped metadata type: {vtype}")
    return bytes(out)


def _validate_sha256_hex(val: str, label: str) -> str:
    s = val.strip().lower()
    if len(s) != 64 or any(c not in "0123456789abcdef" for c in s):
        raise ValueError(f"Invalid {label} SHA-256 hex digest: {val!r}")
    return s


def _validate_embedder_filename(name: str) -> str:
    cleaned = name.strip()
    if not cleaned or any(tok in cleaned for tok in EMBEDDER_FILE_FORBIDDEN) or os.path.isabs(cleaned):
        raise ValueError(f"embedder.file must be a bare filename (no path separators or '..'): {name!r}")
    if not cleaned.endswith(".gguf"):
        raise ValueError(f"embedder.file must end with '.gguf': {name!r}")
    return cleaned


def parse_gguf_structure(path: Path) -> Dict[str, Any]:
    """Parse GGUF v2/v3 header, preserving raw KV slices and tensor descriptors."""
    file_size = path.stat().st_size
    with open(path, "rb") as fh:
        head_bytes = fh.read(min(file_size, HEADER_READ_CAP))
    buf = memoryview(head_bytes)

    if len(head_bytes) < 24 or bytes(buf[0:4]) != GGUF_MAGIC:
        raise ValueError(f"{path} is not a valid GGUF file")

    version, pos = _read_u32(buf, 4)
    if version < 2:
        raise ValueError(f"Unsupported GGUF version {version} (expected >= 2)")
    n_tensors, pos = _read_u64(buf, pos)
    n_kv, pos = _read_u64(buf, pos)

    alignment = 32
    kv_entries: List[Tuple[str, bytes, Any]] = []
    kv_map: Dict[str, Any] = {}
    for _ in range(n_kv):
        entry_start = pos
        key_b, pos = _read_str(buf, pos)
        key = key_b.decode("utf-8", errors="replace")
        vtype, pos = _read_u32(buf, pos)
        pos, val = _read_value(buf, pos, vtype)
        raw_entry = bytes(buf[entry_start:pos])
        kv_entries.append((key, raw_entry, val))
        kv_map[key] = val
        if key == "general.alignment" and isinstance(val, int) and val > 0:
            alignment = val

    tensor_table_start = pos
    for _ in range(n_tensors):
        _, pos = _read_str(buf, pos)
        n_dims, pos = _read_u32(buf, pos)
        pos += n_dims * 8
        pos += 4 + 8  # ggml_type + tensor_offset
        if pos > len(buf):
            raise ValueError("Truncated GGUF tensor descriptor table")
    tensor_table_end = pos
    tensor_table_raw = bytes(buf[tensor_table_start:tensor_table_end])
    data_offset = _align_up(tensor_table_end, alignment)
    if data_offset > file_size:
        raise ValueError(f"GGUF data offset {data_offset} exceeds file size {file_size}")

    return {
        "version": version,
        "n_tensors": n_tensors,
        "n_kv": n_kv,
        "alignment": alignment,
        "kv_entries": kv_entries,
        "kv_map": kv_map,
        "tensor_table_raw": tensor_table_raw,
        "data_offset": data_offset,
        "file_size": file_size,
    }


def _discover_gguf_split_shards(path: Path, info: Dict[str, Any]) -> List[Path]:
    """Return ordered shard paths when a GGUF declares `split.count > 1` (P1-10).

    Fails closed if `split.count` is invalid, if the filename does not match GGUF split
    naming (`-00001-of-0000N.gguf`), or if any sibling shard is missing or misnumbered.
    """
    kv = info.get("kv_map") or {}
    split_count = kv.get("split.count")
    if split_count is None:
        return [path]
    if isinstance(split_count, bool) or not isinstance(split_count, int) or split_count < 1:
        raise ValueError(f"Invalid split.count={split_count!r} in {path}")
    if split_count == 1:
        return [path]
    split_no = kv.get("split.no", 0)
    if isinstance(split_no, bool) or not isinstance(split_no, int) or split_no < 0 or split_no >= split_count:
        raise ValueError(f"Invalid split.no={split_no!r} for split.count={split_count} in {path}")
    import re as _re

    m = _re.match(r"^(.*)-(\d{5})-of-(\d{5})\.gguf$", path.name)
    if not m:
        raise ValueError(
            f"Split GGUF {path.name!r} (split.count={split_count}) does not follow "
            "canonical '*-XXXXX-of-YYYYY.gguf' shard naming"
        )
    prefix, _cur_s, total_s = m.group(1), m.group(2), m.group(3)
    if int(total_s) != split_count:
        raise ValueError(
            f"Split GGUF filename suffix {total_s} != split.count {split_count} in {path.name!r}"
        )
    shards: List[Path] = []
    for idx in range(split_count):
        cand = path.parent / f"{prefix}-{idx + 1:05d}-of-{split_count:05d}.gguf"
        if not cand.is_file():
            raise ValueError(
                f"Missing split GGUF shard {idx + 1}/{split_count}: expected {cand}"
            )
        shards.append(cand)
    return shards


def _hash_single_gguf_shard(hasher: "hashlib._Hash", shard_path: Path, shard_info: Dict[str, Any]) -> None:
    hasher.update(struct.pack("<Q", int(shard_info["n_tensors"])))
    hasher.update(shard_info["tensor_table_raw"])
    hasher.update(b"\x00MIND_PAYLOAD\x00")
    with open(shard_path, "rb") as fh:
        fh.seek(shard_info["data_offset"])
        while True:
            chunk = fh.read(COPY_CHUNK_BYTES)
            if not chunk:
                break
            hasher.update(chunk)


def compute_canonical_tensor_sha256(path: Path, parsed: Dict[str, Any] | None = None) -> str:
    """Compute SHA-256 over tensor descriptors + tensor payload bytes (metadata-invariant).

    Excluding mutable GGUF metadata KV entries avoids the self-referential hash
    paradox when stamping `mindfall.*` metadata keys after quantization/squeezing.
    For split GGUF archives (`split.count > 1`), discovers and hashes ALL shards in
    canonical `0..split.count-1` order, failing closed on any missing or misnumbered shard.
    """
    info = parsed if parsed is not None else parse_gguf_structure(path)
    shards = _discover_gguf_split_shards(path, info)
    hasher = hashlib.sha256()
    if len(shards) == 1:
        _hash_single_gguf_shard(hasher, path, info)
        return hasher.hexdigest()

    hasher.update(b"MIND_SPLIT_GGUF\x00")
    hasher.update(struct.pack("<I", len(shards)))
    for expected_no, shard_path in enumerate(shards):
        s_info = info if shard_path == path else parse_gguf_structure(shard_path)
        s_kv = s_info.get("kv_map") or {}
        if s_kv.get("split.count") != len(shards) or s_kv.get("split.no") != expected_no:
            raise ValueError(
                f"Split GGUF shard {shard_path.name!r} has split.no={s_kv.get('split.no')!r} / "
                f"split.count={s_kv.get('split.count')!r} (expected {expected_no}/{len(shards)})"
            )
        hasher.update(struct.pack("<I", expected_no))
        _hash_single_gguf_shard(hasher, shard_path, s_info)
    return hasher.hexdigest()


def _parse_kv_layers(spec: str) -> List[int]:
    layers: List[int] = []
    for part in spec.split(","):
        p = part.strip()
        if not p:
            continue
        val = int(p)
        if val < 0 or val > 0xFFFFFFFF:
            raise ValueError(f"Invalid layer index: {p!r}")
        layers.append(val)
    if not layers:
        raise ValueError("--kv-layers must contain at least one layer index")
    return layers


def pack_mindfall_gguf(
    src_path: Path,
    dst_path: Path,
    *,
    mode: str = "mongrel_kv_v2",
    kv_layers: List[int] | None = None,
    kv_preset: str | None = None,
    embedder_file: str | None = None,
    embedder_sha256: str | None = None,
    family_contract: Dict[str, Any] | None = None,
    enabled: bool = True,
) -> Dict[str, Any]:
    """Write a copy of `src_path` with lightweight `mindfall.*` metadata stamped."""
    if mode not in SUPPORTED_MODES:
        raise ValueError(f"Unsupported mindfall.mode {mode!r}; expected one of {sorted(SUPPORTED_MODES)}")
    resolved_preset = (
        DEFAULT_KV_PRESET_BY_MODE[mode]
        if kv_preset is None
        else str(kv_preset).strip()
    )
    if not resolved_preset:
        raise ValueError("kv_preset must be non-empty")
    # P1-10: Reject Bolt-only KV presets on hybrid CHSP/MHSP GGUFs.
    if mode != "mongrel_kv_v2" and resolved_preset in BOLT_ONLY_KV_PRESETS:
        raise ValueError(
            f"Bolt KV preset {resolved_preset!r} is invalid for hybrid mode {mode!r}; "
            f"use {DEFAULT_KV_PRESET_BY_MODE[mode]!r} or omit --kv-preset"
        )
    if (embedder_file is None) != (embedder_sha256 is None):
        raise ValueError("embedder_file and embedder_sha256 must be provided together")

    clean_embedder_file = _validate_embedder_filename(embedder_file) if embedder_file else None
    clean_embedder_sha = _validate_sha256_hex(embedder_sha256, "embedder.sha256") if embedder_sha256 else None

    if kv_layers is None:
        kv_layers = list(DEFAULT_KV_LAYERS_BY_MODE[mode])

    info = parse_gguf_structure(src_path)
    canonical_sha = compute_canonical_tensor_sha256(src_path, info)

    # Strip any prior mindfall.* entries for idempotent re-stamping
    kept_entries: List[bytes] = [
        raw for key, raw, _ in info["kv_entries"] if not key.startswith("mindfall.")
    ]

    stamped_items: List[Tuple[str, int, Any]] = [
        ("mindfall.enabled", GGUF_TYPE_BOOL, bool(enabled)),
        ("mindfall.mode", GGUF_TYPE_STRING, mode),
        ("mindfall.kv_preset", GGUF_TYPE_STRING, resolved_preset),
        ("mindfall.canonical_tensor_sha256", GGUF_TYPE_STRING, canonical_sha),
    ]
    if kv_layers:
        stamped_items.append(("mindfall.kv_layers", GGUF_TYPE_ARRAY, (GGUF_TYPE_UINT32, kv_layers)))
    if clean_embedder_file and clean_embedder_sha:
        stamped_items.append(("mindfall.embedder.file", GGUF_TYPE_STRING, clean_embedder_file))
        stamped_items.append(("mindfall.embedder.sha256", GGUF_TYPE_STRING, clean_embedder_sha))
    if family_contract is not None:
        if not isinstance(family_contract, dict):
            raise ValueError("family_contract must be a JSON object")
        contract_json = json.dumps(family_contract, sort_keys=True, separators=(",", ":"))
        stamped_items.append(("mindfall.family_contract_json", GGUF_TYPE_STRING, contract_json))

    encoded_new = [_encode_kv_entry(k, t, v) for k, t, v in stamped_items]
    total_kv = len(kept_entries) + len(encoded_new)

    header = bytearray()
    header.extend(GGUF_MAGIC)
    header.extend(struct.pack("<IQQ", info["version"], info["n_tensors"], total_kv))
    for raw in kept_entries:
        header.extend(raw)
    for raw in encoded_new:
        header.extend(raw)
    header.extend(info["tensor_table_raw"])
    dst_data_offset = _align_up(len(header), info["alignment"])
    pad_len = dst_data_offset - len(header)
    if pad_len > 0:
        header.extend(b"\x00" * pad_len)

    dst_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dst_path.with_suffix(dst_path.suffix + ".tmp")
    with open(src_path, "rb") as fin, open(tmp_path, "wb") as fout:
        fout.write(header)
        fin.seek(info["data_offset"])
        while True:
            chunk = fin.read(COPY_CHUNK_BYTES)
            if not chunk:
                break
            fout.write(chunk)
    tmp_path.replace(dst_path)

    return {
        "status": "ok",
        "src": str(src_path),
        "dst": str(dst_path),
        "version": info["version"],
        "n_tensors": info["n_tensors"],
        "n_kv": total_kv,
        "alignment": info["alignment"],
        "canonical_tensor_sha256": canonical_sha,
        "stamped_keys": [k for k, _, _ in stamped_items],
        "output_bytes": dst_path.stat().st_size,
    }


def verify_mindfall_gguf(path: Path) -> Dict[str, Any]:
    """Fail-closed verification of a stamped Mindfall GGUF file."""
    info = parse_gguf_structure(path)
    kv = info["kv_map"]

    if "mindfall.enabled" not in kv or not isinstance(kv["mindfall.enabled"], bool):
        raise ValueError("Missing or non-bool mindfall.enabled metadata")
    mode = kv.get("mindfall.mode")
    if mode not in SUPPORTED_MODES:
        raise ValueError(f"Invalid or missing mindfall.mode: {mode!r}")
    preset = kv.get("mindfall.kv_preset")
    if not isinstance(preset, str) or not preset.strip():
        raise ValueError("Missing or empty mindfall.kv_preset")
    if mode != "mongrel_kv_v2" and preset.strip() in BOLT_ONLY_KV_PRESETS:
        raise ValueError(
            f"Invalid Bolt-only mindfall.kv_preset {preset!r} stamped on hybrid mode {mode!r}"
        )
    recorded_sha = kv.get("mindfall.canonical_tensor_sha256")
    if not isinstance(recorded_sha, str):
        raise ValueError("Missing mindfall.canonical_tensor_sha256")
    recorded_sha = _validate_sha256_hex(recorded_sha, "mindfall.canonical_tensor_sha256")

    if "mindfall.embedder.file" in kv or "mindfall.embedder.sha256" in kv:
        ef = kv.get("mindfall.embedder.file")
        es = kv.get("mindfall.embedder.sha256")
        if not isinstance(ef, str) or not isinstance(es, str):
            raise ValueError("embedder.file and embedder.sha256 must both be strings")
        _validate_embedder_filename(ef)
        _validate_sha256_hex(es, "mindfall.embedder.sha256")

    if "mindfall.family_contract_json" in kv:
        raw_c = kv["mindfall.family_contract_json"]
        if not isinstance(raw_c, str):
            raise ValueError("mindfall.family_contract_json must be a string")
        parsed_c = json.loads(raw_c)
        if not isinstance(parsed_c, dict):
            raise ValueError("mindfall.family_contract_json must decode to an object")

    actual_sha = compute_canonical_tensor_sha256(path, info)
    if actual_sha != recorded_sha:
        raise ValueError(
            f"canonical_tensor_sha256 mismatch: recorded={recorded_sha} actual={actual_sha}"
        )

    return {
        "status": "ok",
        "path": str(path),
        "enabled": kv["mindfall.enabled"],
        "mode": mode,
        "kv_preset": preset,
        "kv_layers": kv.get("mindfall.kv_layers", []),
        "canonical_tensor_sha256": actual_sha,
        "embedder_file": kv.get("mindfall.embedder.file"),
        "embedder_sha256": kv.get("mindfall.embedder.sha256"),
        "has_family_contract": "mindfall.family_contract_json" in kv,
    }


def main(argv: List[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        description="Stamp/verify lightweight mindfall.* metadata keys on a GGUF v3 file."
    )
    sub = p.add_subparsers(dest="cmd", required=True)

    ps = sub.add_parser("stamp", help="Stamp mindfall.* metadata keys onto a copy of a GGUF.")
    ps.add_argument("src", type=Path)
    ps.add_argument("dst", type=Path)
    ps.add_argument("--mode", choices=sorted(SUPPORTED_MODES), default="mongrel_kv_v2")
    ps.add_argument("--kv-layers", default=None)
    ps.add_argument("--kv-preset", default=None)
    ps.add_argument("--embedder-file", default=None)
    ps.add_argument("--embedder-sha256", default=None)
    ps.add_argument("--family-contract-json", type=Path, default=None)
    ps.add_argument("--disabled", action="store_true")

    pv = sub.add_parser("verify", help="Verify mindfall.* metadata and canonical tensor SHA-256.")
    pv.add_argument("path", type=Path)

    args = p.parse_args(argv)
    try:
        if args.cmd == "stamp":
            contract = None
            if args.family_contract_json is not None:
                contract = json.loads(args.family_contract_json.read_text(encoding="utf-8"))
            layers = _parse_kv_layers(args.kv_layers) if args.kv_layers is not None else None
            out = pack_mindfall_gguf(
                args.src,
                args.dst,
                mode=args.mode,
                kv_layers=layers,
                kv_preset=args.kv_preset,
                embedder_file=args.embedder_file,
                embedder_sha256=args.embedder_sha256,
                family_contract=contract,
                enabled=not args.disabled,
            )
        else:
            out = verify_mindfall_gguf(args.path)
    except Exception as exc:
        print(json.dumps({"status": "error", "error": str(exc)}), file=sys.stderr)
        return 1
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
