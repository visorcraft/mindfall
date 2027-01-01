#!/usr/bin/env python3
"""Canonical `MongrelKV` v1/v2 binary MongrelKV page encoder/decoder & cross-language golden exporter.

Matches `src/memory_page.rs` byte-for-byte:
- Fixed 20-byte LE header: `<4sHBBHHIHH` (`MongrelKV`, version=1|2, scope_id, quant_id,
  group_size, n_kv_heads, n_tokens, n_layers, flags=0).
- `MongrelKV` v1: `quant_id` in `{0=bf16, 1=int8_g32, 2=int4_g32}`, per-layer descriptor
  (22 bytes LE, `<HHBBIIII`: `layer_id, head_dim, is_global, reserved=0, k_len,
  v_len, ks_len, vs_len`).
- `MongrelKV` v2 (mixed per-layer precision): `version=2`, header `quant_id=0xFF`,
  `group_size=0`, per-layer descriptor (24 bytes LE, `<HHBBBBIIII`: `layer_idx,
  head_dim, layer_quant_id, layer_group_size, reserved0=0, reserved1=0, k_len,
  v_len, ks_len, vs_len`). Note that v2 `layer_quant_id` uses `1=bf16, 2=int8_g32,
  3=int4_g32` (explicitly distinct from v1 header `0/1/2` so `0` fails closed).
- Each descriptor is followed by `k_data, v_data, k_scales_f16, v_scales_f16`.
- `int4_g32` packs two signed two's-complement 4-bit integers in `[-8, 7]` per byte
  (low nibble = even element index, high nibble = odd element index) with IEEE-754
  FP16 scales (`group_size=32`).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import struct
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

try:
    from memory_protocol import (
        VALID_ATTN_IMPLEMENTATIONS,
        hf_from_pretrained_attn_kwargs,
        resolve_hf_attn_implementation,
    )
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from memory_protocol import (
        VALID_ATTN_IMPLEMENTATIONS,
        hf_from_pretrained_attn_kwargs,
        resolve_hf_attn_implementation,
    )

MONGREL_KV_MAGIC = b"MKKV"  # TriPi v1.16.2 wire-protocol literal (4-byte binary header magic).
MONGREL_KV_VERSION = 1
MONGREL_KV_VERSION_V2 = 2
MONGREL_KV_QUANT_MIXED_V2 = 0xFF
MAX_MONGREL_KV_BLOB_BYTES = 1024 * 1024 * 1024
HARD_MAX_MONGREL_KV_BLOB_BYTES = 4 * 1024 * 1024 * 1024


def resolve_max_blob_bytes(max_blob_bytes: Optional[int] = None) -> int:
    """Resolve active MKKV blob ceiling (kwarg > MONGRELKV_MAX_BLOB_BYTES > module default)."""
    if max_blob_bytes is not None:
        if isinstance(max_blob_bytes, bool) or not isinstance(max_blob_bytes, int):
            raise ValueError("max_blob_bytes must be a positive integer")
        if max_blob_bytes <= 0 or max_blob_bytes > HARD_MAX_MONGREL_KV_BLOB_BYTES:
            raise ValueError(
                f"max_blob_bytes ({max_blob_bytes}) must be in 1..={HARD_MAX_MONGREL_KV_BLOB_BYTES}"
            )
        return max_blob_bytes
    raw = os.environ.get("MONGRELKV_MAX_BLOB_BYTES")
    if raw is None:
        return int(MAX_MONGREL_KV_BLOB_BYTES)
    if not raw or not raw.isascii() or not raw.isdigit():
        raise ValueError("MONGRELKV_MAX_BLOB_BYTES must be a positive base-10 integer byte count")
    parsed = int(raw)
    if parsed <= 0 or parsed > HARD_MAX_MONGREL_KV_BLOB_BYTES:
        raise ValueError(
            f"MONGRELKV_MAX_BLOB_BYTES ({parsed}) must be in 1..={HARD_MAX_MONGREL_KV_BLOB_BYTES}"
        )
    return parsed
MONGREL_KV_HEADER_FMT = "<4sHBBHHIHH"
MONGREL_KV_HEADER_BYTES = struct.calcsize(MONGREL_KV_HEADER_FMT)  # 20
MONGREL_KV_LAYER_DESC_FMT = "<HHBBIIII"
MONGREL_KV_LAYER_DESC_BYTES = struct.calcsize(MONGREL_KV_LAYER_DESC_FMT)  # 22
MONGREL_KV_V2_LAYER_DESC_FMT = "<HHBBBBIIII"
MONGREL_KV_V2_LAYER_DESC_BYTES = struct.calcsize(MONGREL_KV_V2_LAYER_DESC_FMT)  # 24
BOLT_KV_HEADS = 2

GLOBAL_LAYERS = frozenset({5, 11, 17, 23, 29, 35, 41})

SCOPE_LAYERS_MAP: Dict[str, Tuple[int, ...]] = {
    "full_0_23": tuple(range(24)),
    "top_17_23": (17, 18, 19, 20, 21, 22, 23),
    "donor_22_23": (22, 23),
    "donor_23_only": (23,),
    "fa_5_11_17_23": (5, 11, 17, 23),
    "fa_plus_22": (5, 11, 17, 22, 23),
    "fa_plus_top17": (5, 11, 17, 18, 19, 20, 21, 22, 23),
    "top_11_23": tuple(range(11, 24)),
}

SCOPE_TO_WIRE_ID: Dict[str, int] = {
    "full_0_23": 0,
    "top_17_23": 1,
    "donor_22_23": 2,
    "donor_23_only": 3,
    "fa_5_11_17_23": 4,
    "fa_plus_22": 5,
    "fa_plus_top17": 6,
    "top_11_23": 7,
}
WIRE_ID_TO_SCOPE: Dict[int, str] = {v: k for k, v in SCOPE_TO_WIRE_ID.items()}

QUANT_TO_WIRE_ID: Dict[str, int] = {
    "bf16": 0,
    "int8_g32": 1,
    "int4_g32": 2,
}
WIRE_ID_TO_QUANT: Dict[int, str] = {v: k for k, v in QUANT_TO_WIRE_ID.items()}

# MongrelKV v2 per-layer descriptor quant IDs are intentionally 1/2/3 (so 0 fails closed).
V2_QUANT_TO_WIRE_ID: Dict[str, int] = {
    "bf16": 1,
    "int8_g32": 2,
    "int4_g32": 3,
}
WIRE_ID_TO_V2_QUANT: Dict[int, str] = {v: k for k, v in V2_QUANT_TO_WIRE_ID.items()}

QUANT_GROUP_SIZE: Dict[str, int] = {
    "bf16": 0,
    "int8_g32": 32,
    "int4_g32": 32,
}


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def combined_page_checksum(raw_bytes: bytes, latent_blob: Optional[bytes]) -> str:
    h = hashlib.sha256()
    h.update(raw_bytes)
    if latent_blob is not None:
        h.update(b"\x01")
        h.update(latent_blob)
    else:
        h.update(b"\x00")
    return h.hexdigest()


def float32_to_bf16_bytes(arr: np.ndarray) -> bytes:
    """Round-to-nearest-even FP32 -> BF16 little-endian bytes."""
    f32 = np.ascontiguousarray(arr, dtype=np.float32).reshape(-1)
    u32 = f32.view(np.uint32)
    rounding_bias = np.uint32(0x7FFF) + ((u32 >> np.uint32(16)) & np.uint32(1))
    bf16 = ((u32 + rounding_bias) >> np.uint32(16)).astype("<u2")
    return bf16.tobytes()


def bf16_bytes_to_float32(data: bytes, shape: Tuple[int, ...]) -> np.ndarray:
    u16 = np.frombuffer(data, dtype="<u2")
    u32 = u16.astype(np.uint32) << np.uint32(16)
    return u32.view(np.float32).reshape(shape)


def pack_quantized_tensor(arr: np.ndarray, quant: str) -> Tuple[bytes, bytes]:
    """Pack a `[n_tokens, n_kv_heads, head_dim]` float array according to `quant`."""
    f32 = np.ascontiguousarray(arr, dtype=np.float32)
    if quant == "bf16":
        return float32_to_bf16_bytes(f32), b""
    flat = f32.reshape(-1)
    gs = 32
    if flat.size % gs != 0:
        raise ValueError(f"Element count {flat.size} must be divisible by group_size={gs}")
    groups = flat.reshape(-1, gs)
    amax = np.max(np.abs(groups), axis=1)
    qmax = 127.0 if quant == "int8_g32" else 7.0
    scales_f32 = np.where(amax > 0.0, amax / qmax, 1.0).astype(np.float32)
    scales_f16 = scales_f32.astype("<f2")
    # Dequantize using the exact rounded FP16 scale so quantization matches unpackers.
    eff_scales = scales_f16.astype(np.float32)[:, None]
    eff_scales = np.where(eff_scales > 0.0, eff_scales, 1.0)
    scaled = np.rint(groups / eff_scales)
    if quant == "int8_g32":
        q_i8 = np.clip(scaled, -127, 127).astype(np.int8)
        return q_i8.tobytes(), scales_f16.tobytes()
    if quant == "int4_g32":
        q_i8 = np.clip(scaled, -8, 7).astype(np.int8).reshape(-1)
        even = (q_i8[0::2].astype(np.uint8) & 0x0F)
        odd = (q_i8[1::2].astype(np.uint8) & 0x0F)
        packed = (even | (odd << 4)).astype(np.uint8)
        return packed.tobytes(), scales_f16.tobytes()
    raise ValueError(f"Unsupported quant kind: {quant}")


def _expected_layer_lengths(
    quant: str, n_tokens: int, n_kv_heads: int, head_dim: int
) -> Tuple[int, int]:
    """Match Rust `expected_layer_lengths` in `src/memory_page.rs` exactly."""
    if n_tokens <= 0:
        raise ValueError(f"n_tokens must be >= 1, got {n_tokens}")
    n_el = n_tokens * n_kv_heads * head_dim
    if quant == "bf16":
        return n_el * 2, 0
    if quant == "int8_g32":
        if n_el % 32 != 0:
            raise ValueError(f"int8_g32 element count {n_el} not divisible by 32")
        return n_el, (n_el // 32) * 2
    if quant == "int4_g32":
        if n_el % 32 != 0:
            raise ValueError(f"int4_g32 element count {n_el} not divisible by 32")
        return n_el // 2, (n_el // 32) * 2
    raise ValueError(f"Unsupported quant kind: {quant}")


def unpack_quantized_tensor(
    data: bytes, scales_f16_bytes: bytes, quant: str, shape: Tuple[int, ...]
) -> np.ndarray:
    if len(shape) != 3:
        raise ValueError(f"Expected 3D shape (n_tokens, n_kv_heads, head_dim), got {shape}")
    exp_data_len, exp_scales_len = _expected_layer_lengths(quant, shape[0], shape[1], shape[2])
    if len(data) != exp_data_len:
        raise ValueError(
            f"{quant} tensor data length {len(data)} != expected {exp_data_len} for shape {shape}"
        )
    if len(scales_f16_bytes) != exp_scales_len:
        raise ValueError(
            f"{quant} tensor scales length {len(scales_f16_bytes)} != expected {exp_scales_len} for shape {shape}"
        )
    n_el = shape[0] * shape[1] * shape[2]
    if quant == "bf16":
        return bf16_bytes_to_float32(data, shape)
    scales = np.frombuffer(scales_f16_bytes, dtype="<f2").astype(np.float32)
    if quant == "int8_g32":
        q = np.frombuffer(data, dtype=np.int8).astype(np.float32).reshape(-1, 32)
        return (q * scales[:, None]).reshape(shape)
    if quant == "int4_g32":
        packed = np.frombuffer(data, dtype=np.uint8)
        lo = (packed & 0x0F).astype(np.int8)
        hi = ((packed >> 4) & 0x0F).astype(np.int8)
        lo = np.where(lo >= 8, lo - 16, lo)
        hi = np.where(hi >= 8, hi - 16, hi)
        q = np.empty(n_el, dtype=np.float32)
        q[0::2] = lo.astype(np.float32)
        q[1::2] = hi.astype(np.float32)
        return (q.reshape(-1, 32) * scales[:, None]).reshape(shape)
    raise ValueError(f"Unsupported quant kind: {quant}")


def encode_mongrel_kv_v1(
    *,
    scope: str,
    quant: str,
    n_tokens: int,
    layers_kv: Dict[int, Tuple[np.ndarray, np.ndarray]],
    n_kv_heads: int = BOLT_KV_HEADS,
) -> bytes:
    """Encode layer KV dict `{layer_id: (k_arr, v_arr)}` into `MongrelKV` v1 bytes.

    Each `k_arr`/`v_arr` has shape `(n_tokens, n_kv_heads, head_dim)`.
    """
    if scope not in SCOPE_LAYERS_MAP:
        raise ValueError(f"Unknown scope '{scope}'")
    if quant not in QUANT_TO_WIRE_ID:
        raise ValueError(f"Unknown quant '{quant}'")
    if n_tokens <= 0:
        raise ValueError("n_tokens must be >= 1")
    if n_kv_heads != BOLT_KV_HEADS:
        raise ValueError(f"n_kv_heads must be {BOLT_KV_HEADS}, got {n_kv_heads}")

    exp_layers = SCOPE_LAYERS_MAP[scope]
    gs = QUANT_GROUP_SIZE[quant]
    out = bytearray()
    out.extend(
        struct.pack(
            MONGREL_KV_HEADER_FMT,
            MONGREL_KV_MAGIC,
            MONGREL_KV_VERSION,
            SCOPE_TO_WIRE_ID[scope],
            QUANT_TO_WIRE_ID[quant],
            gs,
            n_kv_heads,
            n_tokens,
            len(exp_layers),
            0,  # flags
        )
    )
    for lid in exp_layers:
        if lid not in layers_kv:
            raise KeyError(f"Missing layer {lid} for scope '{scope}'")
        k_arr, v_arr = layers_kv[lid]
        is_glob = lid in GLOBAL_LAYERS
        exp_hd = 512 if is_glob else 256
        exp_shape = (n_tokens, n_kv_heads, exp_hd)
        if tuple(k_arr.shape) != exp_shape or tuple(v_arr.shape) != exp_shape:
            raise ValueError(
                f"Layer {lid} shape {k_arr.shape}/{v_arr.shape} != expected {exp_shape}"
            )
        k_data, k_scales = pack_quantized_tensor(k_arr, quant)
        v_data, v_scales = pack_quantized_tensor(v_arr, quant)
        out.extend(
            struct.pack(
                MONGREL_KV_LAYER_DESC_FMT,
                lid,
                exp_hd,
                1 if is_glob else 0,
                0,
                len(k_data),
                len(v_data),
                len(k_scales),
                len(v_scales),
            )
        )
        out.extend(k_data)
        out.extend(v_data)
        out.extend(k_scales)
        out.extend(v_scales)
        max_blob = resolve_max_blob_bytes()
        if len(out) > max_blob:
            raise ValueError(
                f"MongrelKV encoded blob exceeds {max_blob} bytes (set MONGRELKV_MAX_BLOB_BYTES to override)"
            )
    return bytes(out)


def decode_mongrel_kv_v1(blob: bytes) -> Dict[str, Any]:
    """Decode and validate an `MongrelKV` v1 binary payload into float32 numpy arrays."""
    max_blob = resolve_max_blob_bytes()
    if len(blob) > max_blob:
        raise ValueError(
            f"MongrelKV blob length {len(blob)} exceeds {max_blob} bytes (set MONGRELKV_MAX_BLOB_BYTES to override)"
        )
    if len(blob) < MONGREL_KV_HEADER_BYTES:
        raise ValueError("MongrelKV blob truncated before header")
    magic, ver, scope_id, quant_id, gs, n_kv_heads, n_tokens, n_layers, flags = struct.unpack_from(
        MONGREL_KV_HEADER_FMT, blob, 0
    )
    if magic != MONGREL_KV_MAGIC:
        raise ValueError(f"Invalid MongrelKV magic: {magic!r}")
    if ver != MONGREL_KV_VERSION:
        raise ValueError(f"Unsupported MongrelKV version: {ver}")
    if flags != 0:
        raise ValueError(f"Unsupported non-zero MongrelKV flags: {flags}")
    if scope_id not in WIRE_ID_TO_SCOPE:
        raise ValueError(f"Unknown scope_id: {scope_id}")
    if quant_id not in WIRE_ID_TO_QUANT:
        raise ValueError(f"Unknown quant_id: {quant_id}")
    scope = WIRE_ID_TO_SCOPE[scope_id]
    quant = WIRE_ID_TO_QUANT[quant_id]
    if gs != QUANT_GROUP_SIZE[quant]:
        raise ValueError(f"group_size {gs} mismatch for {quant}")
    exp_layers = SCOPE_LAYERS_MAP[scope]
    if n_layers != len(exp_layers):
        raise ValueError(f"n_layers {n_layers} != expected {len(exp_layers)}")
    if n_tokens == 0 or n_kv_heads != BOLT_KV_HEADS:
        raise ValueError(f"Invalid geometry n_tokens={n_tokens}, n_kv_heads={n_kv_heads}")

    pos = MONGREL_KV_HEADER_BYTES
    layers: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
    for exp_lid in exp_layers:
        if pos + MONGREL_KV_LAYER_DESC_BYTES > len(blob):
            raise ValueError("Truncated MongrelKV layer descriptor")
        lid, hd, is_glob, res, k_len, v_len, ks_len, vs_len = struct.unpack_from(
            MONGREL_KV_LAYER_DESC_FMT, blob, pos
        )
        pos += MONGREL_KV_LAYER_DESC_BYTES
        if lid != exp_lid or res != 0:
            raise ValueError(f"Unexpected layer descriptor lid={lid} (exp {exp_lid}), res={res}")
        exp_glob = 1 if exp_lid in GLOBAL_LAYERS else 0
        exp_hd = 512 if exp_glob else 256
        if is_glob != exp_glob or hd != exp_hd:
            raise ValueError(f"Layer {lid} geometry mismatch is_glob={is_glob} hd={hd}")
        exp_data_len, exp_scales_len = _expected_layer_lengths(quant, n_tokens, n_kv_heads, hd)
        if k_len != exp_data_len or v_len != exp_data_len:
            raise ValueError(
                f"MongrelKV layer {lid} k/v byte length ({k_len}/{v_len}) != expected {exp_data_len}"
            )
        if ks_len != exp_scales_len or vs_len != exp_scales_len:
            raise ValueError(
                f"MongrelKV layer {lid} k/v scale byte length ({ks_len}/{vs_len}) != expected {exp_scales_len}"
            )
        need = k_len + v_len + ks_len + vs_len
        if pos + need > len(blob):
            raise ValueError(f"Truncated MongrelKV layer {lid} payload")
        k_data = blob[pos : pos + k_len]; pos += k_len
        v_data = blob[pos : pos + v_len]; pos += v_len
        k_sc = blob[pos : pos + ks_len]; pos += ks_len
        v_sc = blob[pos : pos + vs_len]; pos += vs_len
        shape = (n_tokens, n_kv_heads, hd)
        layers[lid] = (
            unpack_quantized_tensor(k_data, k_sc, quant, shape),
            unpack_quantized_tensor(v_data, v_sc, quant, shape),
        )
    if pos != len(blob):
        raise ValueError(f"MongrelKV trailing bytes: {len(blob) - pos}")
    return {
        "scope": scope,
        "quant": quant,
        "group_size": gs,
        "n_tokens": n_tokens,
        "n_kv_heads": n_kv_heads,
        "layers": layers,
    }


def encode_mongrel_kv_v2(
    *,
    scope: str,
    n_tokens: int,
    layers_kv: Dict[int, Tuple[np.ndarray, np.ndarray]],
    layer_quants: Dict[int, str],
    n_kv_heads: int = BOLT_KV_HEADS,
) -> bytes:
    """Encode mixed per-layer precision KV dict into canonical `MongrelKV` v2 bytes.

    Uses 20-byte header (`version=2, quant_id=0xFF, group_size=0, flags=0`) and
    24-byte per-layer descriptors (`<HHBBBBIIII`, `layer_quant_id` in `{1=bf16,
    2=int8_g32, 3=int4_g32}`, `reserved0=0, reserved1=0`).
    """
    if scope not in SCOPE_LAYERS_MAP:
        raise ValueError(f"Unknown scope '{scope}'")
    if n_tokens <= 0:
        raise ValueError("n_tokens must be >= 1")
    if n_kv_heads != BOLT_KV_HEADS:
        raise ValueError(f"n_kv_heads must be {BOLT_KV_HEADS}, got {n_kv_heads}")

    exp_layers = SCOPE_LAYERS_MAP[scope]
    exp_layer_set = set(exp_layers)
    extra_q_layers = sorted(set(layer_quants.keys()) - exp_layer_set)
    if extra_q_layers:
        raise ValueError(
            f"layer_quants contains layers outside scope '{scope}': {extra_q_layers}"
        )

    out = bytearray()
    out.extend(
        struct.pack(
            MONGREL_KV_HEADER_FMT,
            MONGREL_KV_MAGIC,
            MONGREL_KV_VERSION_V2,
            SCOPE_TO_WIRE_ID[scope],
            MONGREL_KV_QUANT_MIXED_V2,
            0,  # group_size
            n_kv_heads,
            n_tokens,
            len(exp_layers),
            0,  # flags
        )
    )
    for lid in exp_layers:
        if lid not in layers_kv:
            raise KeyError(f"Missing layer {lid} KV tensors for scope '{scope}'")
        if lid not in layer_quants:
            raise KeyError(f"Missing layer {lid} quant spec for scope '{scope}'")
        l_quant = layer_quants[lid]
        if l_quant not in V2_QUANT_TO_WIRE_ID:
            raise ValueError(f"Unsupported MongrelKV v2 quant '{l_quant}' for layer {lid}")
        l_qid = V2_QUANT_TO_WIRE_ID[l_quant]
        l_gs = QUANT_GROUP_SIZE[l_quant]
        k_arr, v_arr = layers_kv[lid]
        is_glob = lid in GLOBAL_LAYERS
        exp_hd = 512 if is_glob else 256
        exp_shape = (n_tokens, n_kv_heads, exp_hd)
        if tuple(k_arr.shape) != exp_shape or tuple(v_arr.shape) != exp_shape:
            raise ValueError(
                f"Layer {lid} shape {k_arr.shape}/{v_arr.shape} != expected {exp_shape}"
            )
        k_data, k_scales = pack_quantized_tensor(k_arr, l_quant)
        v_data, v_scales = pack_quantized_tensor(v_arr, l_quant)
        out.extend(
            struct.pack(
                MONGREL_KV_V2_LAYER_DESC_FMT,
                lid,
                exp_hd,
                l_qid,
                l_gs,
                0,  # reserved0
                0,  # reserved1
                len(k_data),
                len(v_data),
                len(k_scales),
                len(v_scales),
            )
        )
        out.extend(k_data)
        out.extend(v_data)
        out.extend(k_scales)
        out.extend(v_scales)
        max_blob = resolve_max_blob_bytes()
        if len(out) > max_blob:
            raise ValueError(
                f"MongrelKV v2 encoded blob exceeds {max_blob} bytes (set MONGRELKV_MAX_BLOB_BYTES to override)"
            )
    return bytes(out)


def decode_mongrel_kv_v2(blob: bytes) -> Dict[str, Any]:
    """Decode and validate an `MongrelKV` v2 mixed-precision binary payload."""
    max_blob = resolve_max_blob_bytes()
    if len(blob) > max_blob:
        raise ValueError(
            f"MongrelKV v2 blob length {len(blob)} exceeds {max_blob} bytes (set MONGRELKV_MAX_BLOB_BYTES to override)"
        )
    if len(blob) < MONGREL_KV_HEADER_BYTES:
        raise ValueError("MongrelKV v2 blob truncated before header")
    magic, ver, scope_id, quant_id, gs, n_kv_heads, n_tokens, n_layers, flags = struct.unpack_from(
        MONGREL_KV_HEADER_FMT, blob, 0
    )
    if magic != MONGREL_KV_MAGIC:
        raise ValueError(f"Invalid MongrelKV magic: {magic!r}")
    if ver != MONGREL_KV_VERSION_V2:
        raise ValueError(f"Unsupported MongrelKV v2 version: {ver}")
    if flags != 0:
        raise ValueError(f"Unsupported non-zero MongrelKV v2 flags: {flags}")
    if scope_id not in WIRE_ID_TO_SCOPE:
        raise ValueError(f"Unknown scope_id: {scope_id}")
    if quant_id != MONGREL_KV_QUANT_MIXED_V2:
        raise ValueError(
            f"Invalid MongrelKV v2 header quant_id={quant_id:#x} (expected {MONGREL_KV_QUANT_MIXED_V2:#x})"
        )
    if gs != 0:
        raise ValueError(f"Invalid MongrelKV v2 header group_size={gs} (expected 0)")
    scope = WIRE_ID_TO_SCOPE[scope_id]
    exp_layers = SCOPE_LAYERS_MAP[scope]
    if n_layers != len(exp_layers):
        raise ValueError(f"MongrelKV v2 n_layers {n_layers} != expected {len(exp_layers)}")
    if n_tokens == 0 or n_kv_heads != BOLT_KV_HEADS:
        raise ValueError(f"Invalid MongrelKV v2 geometry n_tokens={n_tokens}, n_kv_heads={n_kv_heads}")

    pos = MONGREL_KV_HEADER_BYTES
    layers: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
    layer_quants: Dict[int, str] = {}
    for exp_lid in exp_layers:
        if pos + MONGREL_KV_V2_LAYER_DESC_BYTES > len(blob):
            raise ValueError("Truncated MongrelKV v2 layer descriptor")
        lid, hd, l_qid, l_gs, res0, res1, k_len, v_len, ks_len, vs_len = struct.unpack_from(
            MONGREL_KV_V2_LAYER_DESC_FMT, blob, pos
        )
        pos += MONGREL_KV_V2_LAYER_DESC_BYTES
        if lid != exp_lid:
            raise ValueError(f"Unexpected MongrelKV v2 layer_idx={lid} (expected {exp_lid})")
        if res0 != 0 or res1 != 0:
            raise ValueError(
                f"MongrelKV v2 layer {lid} non-zero reserved bytes ({res0}, {res1})"
            )
        if l_qid not in WIRE_ID_TO_V2_QUANT:
            raise ValueError(
                f"Invalid MongrelKV v2 layer {lid} layer_quant_id={l_qid} (expected 1=bf16, 2=int8_g32, 3=int4_g32)"
            )
        l_quant = WIRE_ID_TO_V2_QUANT[l_qid]
        exp_gs = QUANT_GROUP_SIZE[l_quant]
        if l_gs != exp_gs:
            raise ValueError(
                f"MongrelKV v2 layer {lid} layer_group_size={l_gs} mismatch for {l_quant} (expected {exp_gs})"
            )
        exp_hd = 512 if exp_lid in GLOBAL_LAYERS else 256
        if hd != exp_hd:
            raise ValueError(f"MongrelKV v2 layer {lid} head_dim={hd} mismatch (expected {exp_hd})")
        exp_data_len, exp_scales_len = _expected_layer_lengths(l_quant, n_tokens, n_kv_heads, hd)
        if k_len != exp_data_len or v_len != exp_data_len:
            raise ValueError(
                f"MongrelKV v2 layer {lid} k/v byte length ({k_len}/{v_len}) != expected {exp_data_len}"
            )
        if ks_len != exp_scales_len or vs_len != exp_scales_len:
            raise ValueError(
                f"MongrelKV v2 layer {lid} k/v scale byte length ({ks_len}/{vs_len}) != expected {exp_scales_len}"
            )
        need = k_len + v_len + ks_len + vs_len
        if pos + need > len(blob):
            raise ValueError(f"Truncated MongrelKV v2 layer {lid} payload")
        k_data = blob[pos : pos + k_len]; pos += k_len
        v_data = blob[pos : pos + v_len]; pos += v_len
        k_sc = blob[pos : pos + ks_len]; pos += ks_len
        v_sc = blob[pos : pos + vs_len]; pos += vs_len
        shape = (n_tokens, n_kv_heads, hd)
        layers[lid] = (
            unpack_quantized_tensor(k_data, k_sc, l_quant, shape),
            unpack_quantized_tensor(v_data, v_sc, l_quant, shape),
        )
        layer_quants[lid] = l_quant
    if pos != len(blob):
        raise ValueError(f"MongrelKV v2 trailing bytes: {len(blob) - pos}")
    return {
        "version": MONGREL_KV_VERSION_V2,
        "scope": scope,
        "quant": "mixed_v2",
        "group_size": 0,
        "n_tokens": n_tokens,
        "n_kv_heads": n_kv_heads,
        "layer_quants": layer_quants,
        "layers": layers,
    }


def decode_mongrel_kv(blob: bytes) -> Dict[str, Any]:
    """Decode an `MongrelKV` v1 or v2 binary payload by inspecting its header version."""
    max_blob = resolve_max_blob_bytes()
    if len(blob) > max_blob:
        raise ValueError(
            f"MongrelKV blob length {len(blob)} exceeds {max_blob} bytes (set MONGRELKV_MAX_BLOB_BYTES to override)"
        )
    if len(blob) < MONGREL_KV_HEADER_BYTES:
        raise ValueError("MongrelKV blob truncated before header")
    magic, ver = struct.unpack_from("<4sH", blob, 0)
    if magic != MONGREL_KV_MAGIC:
        raise ValueError(f"Invalid MongrelKV magic: {magic!r}")
    if ver == MONGREL_KV_VERSION:
        return decode_mongrel_kv_v1(blob)
    if ver == MONGREL_KV_VERSION_V2:
        return decode_mongrel_kv_v2(blob)
    raise ValueError(f"Unsupported MongrelKV version: {ver}")


def write_memory_page(
    out_dir: Path,
    *,
    page_ref: str,
    raw_bytes: bytes,
    latent_blob: bytes,
    scope: str,
    quant: str,
    n_tokens: int,
    token_ids: Sequence[int],
    model_fp: str,
    tokenizer_fp: str,
    adapter_fp: Optional[str] = None,
    memory_id: int = 1,
) -> Path:
    """Publish `<ref>.raw`, `<ref>.lat`, and `<ref>.manifest.json` matching Rust `MemoryPageStore`."""
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_hash = sha256_hex(raw_bytes)
    checksum = combined_page_checksum(raw_bytes, latent_blob)
    manifest = {
        "memory_id": memory_id,
        "revision_id": 1,
        "parent_id": None,
        "lineage_id": memory_id,
        "principal_scope": [1, 1],
        "policy_generation": 1,
        "transaction_generation": 1,
        "valid_from_ts": 1000,
        "valid_to_ts": (1 << 63) - 1,
        "content_hash": raw_hash,
        "source_byte_ranges": [[0, len(raw_bytes)]],
        "tokenizer_fingerprint": tokenizer_fp,
        "token_ids": [int(t) for t in token_ids],
        "byte_token_map": [],
        "embedder_fingerprint": "mindfall-p2c-768d",
        "representation_kind": "mongrel_kv",
        "model_fingerprint": model_fp,
        "adapter_fingerprint": adapter_fp,
        "layer_set": list(SCOPE_LAYERS_MAP[scope]),
        "shape": [len(SCOPE_LAYERS_MAP[scope]), n_tokens, BOLT_KV_HEADS],
        "dtype": "mixed_v2" if quant == "mixed_v2" else ("bf16" if quant == "bf16" else quant.split("_")[0]),
        "quantization": "mixed_v2" if quant == "mixed_v2" else ("none" if quant == "bf16" else quant),
        "position_contract": "abs_rope_sw512",
        "payload_reference": page_ref,
        "checksum": checksum,
    }
    (out_dir / f"{page_ref}.raw").write_bytes(raw_bytes)
    (out_dir / f"{page_ref}.lat").write_bytes(latent_blob)
    man_path = out_dir / f"{page_ref}.manifest.json"
    man_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return man_path


def run_synthetic_self_test(out_dir: Path) -> Dict[str, Any]:
    """Zero-Torch synthetic multi-(scope, quant) page writer + exact f32 parity manifest."""
    rng = np.random.default_rng(7)
    n_tok = 4
    expected_pages: List[Dict[str, Any]] = []
    primary_blob_bytes = 0
    fa4_layers_kv: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
    for scope in ("fa_plus_22", "fa_5_11_17_23"):
        layers_kv = {}
        for lid in SCOPE_LAYERS_MAP[scope]:
            hd = 512 if lid in GLOBAL_LAYERS else 256
            k = rng.normal(0.0, 0.5, size=(n_tok, BOLT_KV_HEADS, hd)).astype(np.float32)
            v = rng.normal(0.0, 0.5, size=(n_tok, BOLT_KV_HEADS, hd)).astype(np.float32)
            layers_kv[lid] = (k, v)
        if scope == "fa_5_11_17_23":
            fa4_layers_kv = layers_kv
        for quant in ("bf16", "int8_g32", "int4_g32"):
            # Keep backward-compatible legacy page_ref for fa_plus_22 int8_g32.
            if scope == "fa_plus_22" and quant == "int8_g32":
                page_ref = "golden_synth_fa_plus_22_int8"
                raw = b"synthetic mongrelkv fa_plus_22 int8 page\n"
            else:
                page_ref = f"golden_synth_{scope}_{quant}"
                raw = f"synthetic mongrelkv {scope} {quant} page\n".encode("utf-8")
            blob = encode_mongrel_kv_v1(scope=scope, quant=quant, n_tokens=n_tok, layers_kv=layers_kv)
            decoded = decode_mongrel_kv_v1(blob)
            assert decoded["scope"] == scope and decoded["quant"] == quant and decoded["n_tokens"] == n_tok
            if page_ref == "golden_synth_fa_plus_22_int8":
                primary_blob_bytes = len(blob)
            write_memory_page(
                out_dir,
                page_ref=page_ref,
                raw_bytes=raw,
                latent_blob=blob,
                scope=scope,
                quant=quant,
                n_tokens=n_tok,
                token_ids=[1, 2, 3, 4],
                model_fp="synthetic-bolt-e4b",
                tokenizer_fp="synthetic-tok-v1",
                memory_id=1 + len(expected_pages),
            )
            layer_checks = []
            for lid in SCOPE_LAYERS_MAP[scope]:
                kd, vd = decoded["layers"][lid]
                k_f32 = np.ascontiguousarray(kd, dtype="<f4")
                v_f32 = np.ascontiguousarray(vd, dtype="<f4")
                layer_checks.append({
                    "layer_id": int(lid),
                    "n_elements": int(k_f32.size),
                    "k_f32_sha256": sha256_hex(k_f32.tobytes()),
                    "v_f32_sha256": sha256_hex(v_f32.tobytes()),
                    "k_head_bits": [int(x) for x in k_f32.reshape(-1).view("<u4")[:16].tolist()],
                    "v_head_bits": [int(x) for x in v_f32.reshape(-1).view("<u4")[:16].tolist()],
                })
            expected_pages.append({
                "page_ref": page_ref,
                "scope": scope,
                "quant": quant,
                "n_tokens": n_tok,
                "blob_bytes": len(blob),
                "layers": layer_checks,
            })

    # 7th synthetic golden page: MongrelKV v2 mixed per-layer precision (L23=int8_g32, L5/11/17=int4_g32).
    v2_scope = "fa_5_11_17_23"
    v2_page_ref = "golden_synth_fa_5_11_17_23_l23q8_restq4"
    v2_layer_quants = {5: "int4_g32", 11: "int4_g32", 17: "int4_g32", 23: "int8_g32"}
    v2_raw = b"synthetic mongrelkv fa_5_11_17_23 l23q8_restq4 mixed_v2 page\n"
    v2_blob = encode_mongrel_kv_v2(
        scope=v2_scope,
        n_tokens=n_tok,
        layers_kv=fa4_layers_kv,
        layer_quants=v2_layer_quants,
    )
    v2_decoded = decode_mongrel_kv(v2_blob)
    assert (
        v2_decoded["version"] == MONGREL_KV_VERSION_V2
        and v2_decoded["scope"] == v2_scope
        and v2_decoded["quant"] == "mixed_v2"
        and v2_decoded["n_tokens"] == n_tok
        and v2_decoded["layer_quants"] == v2_layer_quants
    )
    write_memory_page(
        out_dir,
        page_ref=v2_page_ref,
        raw_bytes=v2_raw,
        latent_blob=v2_blob,
        scope=v2_scope,
        quant="mixed_v2",
        n_tokens=n_tok,
        token_ids=[1, 2, 3, 4],
        model_fp="synthetic-bolt-e4b",
        tokenizer_fp="synthetic-tok-v1",
        memory_id=1 + len(expected_pages),
    )
    v2_layer_checks = []
    for lid in SCOPE_LAYERS_MAP[v2_scope]:
        kd, vd = v2_decoded["layers"][lid]
        k_f32 = np.ascontiguousarray(kd, dtype="<f4")
        v_f32 = np.ascontiguousarray(vd, dtype="<f4")
        v2_layer_checks.append({
            "layer_id": int(lid),
            "layer_quant": v2_layer_quants[lid],
            "n_elements": int(k_f32.size),
            "k_f32_sha256": sha256_hex(k_f32.tobytes()),
            "v_f32_sha256": sha256_hex(v_f32.tobytes()),
            "k_head_bits": [int(x) for x in k_f32.reshape(-1).view("<u4")[:16].tolist()],
            "v_head_bits": [int(x) for x in v_f32.reshape(-1).view("<u4")[:16].tolist()],
        })
    expected_pages.append({
        "page_ref": v2_page_ref,
        "scope": v2_scope,
        "quant": "mixed_v2",
        "mongrel_kv_version": MONGREL_KV_VERSION_V2,
        "layer_quants": {str(k): v for k, v in sorted(v2_layer_quants.items())},
        "n_tokens": n_tok,
        "blob_bytes": len(v2_blob),
        "layers": v2_layer_checks,
    })

    # 8th synthetic golden page: MongrelKV v2 l23bf16 (L23=bf16, L5/11/17=int8_g32).
    v2b_scope = "fa_5_11_17_23"
    v2b_page_ref = "golden_synth_fa_5_11_17_23_l23bf16"
    v2b_layer_quants = {5: "int8_g32", 11: "int8_g32", 17: "int8_g32", 23: "bf16"}
    v2b_raw = b"synthetic mongrelkv fa_5_11_17_23 l23bf16 mixed_v2 page\n"
    v2b_blob = encode_mongrel_kv_v2(
        scope=v2b_scope,
        n_tokens=n_tok,
        layers_kv=fa4_layers_kv,
        layer_quants=v2b_layer_quants,
    )
    v2b_decoded = decode_mongrel_kv(v2b_blob)
    assert (
        v2b_decoded["version"] == MONGREL_KV_VERSION_V2
        and v2b_decoded["scope"] == v2b_scope
        and v2b_decoded["quant"] == "mixed_v2"
        and v2b_decoded["n_tokens"] == n_tok
        and v2b_decoded["layer_quants"] == v2b_layer_quants
    )
    write_memory_page(
        out_dir,
        page_ref=v2b_page_ref,
        raw_bytes=v2b_raw,
        latent_blob=v2b_blob,
        scope=v2b_scope,
        quant="mixed_v2",
        n_tokens=n_tok,
        token_ids=[1, 2, 3, 4],
        model_fp="synthetic-bolt-e4b",
        tokenizer_fp="synthetic-tok-v1",
        memory_id=1 + len(expected_pages),
    )
    v2b_layer_checks = []
    for lid in SCOPE_LAYERS_MAP[v2b_scope]:
        kd, vd = v2b_decoded["layers"][lid]
        k_f32 = np.ascontiguousarray(kd, dtype="<f4")
        v_f32 = np.ascontiguousarray(vd, dtype="<f4")
        v2b_layer_checks.append({
            "layer_id": int(lid),
            "layer_quant": v2b_layer_quants[lid],
            "n_elements": int(k_f32.size),
            "k_f32_sha256": sha256_hex(k_f32.tobytes()),
            "v_f32_sha256": sha256_hex(v_f32.tobytes()),
            "k_head_bits": [int(x) for x in k_f32.reshape(-1).view("<u4")[:16].tolist()],
            "v_head_bits": [int(x) for x in v_f32.reshape(-1).view("<u4")[:16].tolist()],
        })
    expected_pages.append({
        "page_ref": v2b_page_ref,
        "scope": v2b_scope,
        "quant": "mixed_v2",
        "mongrel_kv_version": MONGREL_KV_VERSION_V2,
        "layer_quants": {str(k): v for k, v in sorted(v2b_layer_quants.items())},
        "n_tokens": n_tok,
        "blob_bytes": len(v2b_blob),
        "layers": v2b_layer_checks,
    })

    parity_path = out_dir / "golden_synth_expected_f32.json"
    parity_path.write_text(json.dumps({"version": 1, "pages": expected_pages}, indent=2) + "\n", encoding="utf-8")
    return {
        "out_dir": str(out_dir),
        "blob_bytes": primary_blob_bytes,
        "scope": "fa_plus_22",
        "quant": "int8_g32",
        "pages_written": len(expected_pages),
        "expected_f32_manifest": str(parity_path),
    }


def _normalize_quant_name(q: str) -> str:
    s = q.strip().lower()
    if s in ("bf16", "fp16"):
        return "bf16"
    if s in ("int8", "q8", "int8_g32"):
        return "int8_g32"
    if s in ("int4", "q4", "int4_g32"):
        return "int4_g32"
    if s in ("l23q8_restq4", "mixed_l23q8_restq4"):
        return "l23q8_restq4"
    if s in ("l23bf16", "mixed_l23bf16"):
        return "l23bf16"
    if s in ("earlyq8", "l5_11q8_l17_23q4"):
        return "l5_11q8_l17_23q4"
    if s in ("lateq8", "l17_23q8_l5_11q4"):
        return "l17_23q8_l5_11q4"
    if s in ("l5_23q8_l11_17q4", "donor_splitq8"):
        return "l5_23q8_l11_17q4"
    if s in ("l5_11_23q8_l17q4", "keep_l17q4"):
        return "l5_11_23q8_l17q4"
    if s in ("l5_17_23q8_l11q4", "keep_l11q4"):
        return "l5_17_23q8_l11q4"
    raise ValueError(f"Unsupported quant '{q}'")


MIXED_V2_PRESETS = (
    "l23q8_restq4",
    "l23bf16",
    "l5_11q8_l17_23q4",
    "l17_23q8_l5_11q4",
    "l5_23q8_l11_17q4",
    "l5_11_23q8_l17q4",
    "l5_17_23q8_l11q4",
)


def resolve_layer_quants_for_named_spec(scope: str, qname: str) -> Dict[int, str]:
    """Resolve a named mixed-precision preset into `{layer_id: v2_quant_name}`."""
    if scope not in SCOPE_LAYERS_MAP:
        raise ValueError(f"Unknown scope '{scope}'")
    layers = SCOPE_LAYERS_MAP[scope]
    qnorm = _normalize_quant_name(qname)
    if qnorm == "l23q8_restq4":
        if 23 not in layers:
            raise ValueError(f"Mixed quant preset '{qname}' requires layer 23 in scope '{scope}' ({layers})")
        return {lid: ("int8_g32" if lid == 23 else "int4_g32") for lid in layers}
    if qnorm == "l23bf16":
        if 23 not in layers:
            raise ValueError(f"Mixed quant preset '{qname}' requires layer 23 in scope '{scope}' ({layers})")
        return {lid: ("bf16" if lid == 23 else "int8_g32") for lid in layers}
    q8_sets = {
        "l5_11q8_l17_23q4": {5, 11},
        "l17_23q8_l5_11q4": {17, 23},
        "l5_23q8_l11_17q4": {5, 23},
        "l5_11_23q8_l17q4": {5, 11, 23},
        "l5_17_23q8_l11q4": {5, 17, 23},
    }
    if qnorm in q8_sets:
        if not all(lid in layers for lid in (5, 11, 17, 23)):
            raise ValueError(
                f"Mixed quant preset '{qname}' requires layers [5, 11, 17, 23] in scope '{scope}' ({layers})"
            )
        q8_lids = q8_sets[qnorm]
        return {lid: ("int8_g32" if lid in q8_lids else "int4_g32") for lid in layers}
    raise ValueError(f"Unknown mixed quant preset '{qname}'")


def _encode_and_decode_golden_blob(
    *,
    scope: str,
    qname: str,
    n_tokens: int,
    layers_np: Dict[int, Tuple[np.ndarray, np.ndarray]],
) -> Tuple[bytes, Dict[str, Any], str, Optional[Dict[int, str]]]:
    """Encode a golden page (MongrelKV v1 uniform or v2 mixed) and decode the serialized bytes."""
    if qname in MIXED_V2_PRESETS:
        lq_map = resolve_layer_quants_for_named_spec(scope, qname)
        blob = encode_mongrel_kv_v2(
            scope=scope,
            n_tokens=n_tokens,
            layers_kv=layers_np,
            layer_quants=lq_map,
        )
        decoded = decode_mongrel_kv(blob)
        return blob, decoded, "mixed_v2", lq_map
    blob = encode_mongrel_kv_v1(scope=scope, quant=qname, n_tokens=n_tokens, layers_kv=layers_np)
    decoded = decode_mongrel_kv(blob)
    return blob, decoded, qname, None


def export_model_golden(args: argparse.Namespace) -> Dict[str, Any]:
    import torch
    from transformers import AutoModelForImageTextToText, AutoTokenizer
    from transformers.models.gemma4 import modeling_gemma4 as mg4

    train_dir = str(Path(__file__).resolve().parent)
    if train_dir not in sys.path:
        sys.path.insert(0, train_dir)
    from approach2_p57_dual_channel import (
        _extract_decoder_layers,
        build_paired_chat_token_ids,
        validate_and_hash_adapter_dir,
    )
    from approach2_p58_mongrel_kv import (
        MongrelKvController,
        SCOPE_LAYERS,
        extract_doc_kv_pages_from_ids,
        greedy_generate_with_mongrel_kv,
    )

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if (args.bf16 and device == "cuda") else torch.float32
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    scope = args.scope
    scope_layers = SCOPE_LAYERS[scope]
    quants = [_normalize_quant_name(x) for x in args.quant.split(",") if x.strip()]
    if not quants:
        raise ValueError("--quant must specify at least one quantization mode")
    # Fail closed on incompatible mixed presets before loading an 8B model.
    for qname in quants:
        if qname in MIXED_V2_PRESETS:
            resolve_layer_quants_for_named_spec(scope, qname)

    _attn_impl = resolve_hf_attn_implementation(
        getattr(args, "attn_implementation", "auto"),
        needs_output_attentions=False,
    )
    mm_attn_kw = hf_from_pretrained_attn_kwargs(
        getattr(args, "attn_implementation", "auto"),
        needs_output_attentions=False,
        is_multimodal_conditional_gen=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(args.model, use_fast=True)
    base_model = AutoModelForImageTextToText.from_pretrained(
        args.model, dtype=dtype, **mm_attn_kw
    ).to(device).eval()

    adapter_fp: Optional[str] = None
    if args.adapter_path:
        from peft import PeftModel

        ap, w_sha, _ = validate_and_hash_adapter_dir(args.adapter_path)
        adapter_fp = f"sha256:{w_sha}"
        # Codex R11 P1-01: merge adapter into base identically to P5.7 before layer capture & golden logits.
        base_model = (
            PeftModel.from_pretrained(base_model, str(ap), is_trainable=False)
            .merge_and_unload()
            .to(device)
            .eval()
        )
        for pname, param in base_model.named_parameters():
            if not torch.isfinite(param).all():
                raise RuntimeError(f"Merged golden-export model parameter {pname!r} contains non-finite values")

    layers = _extract_decoder_layers(base_model)

    controller = MongrelKvController(
        layers=layers,
        apply_rotary_fn=mg4.apply_rotary_pos_emb,
        attention_fn=mg4.eager_attention_forward,
        sliding_window=512,
    )
    controller.install()

    prompts = [
        (
            "short",
            "Service atlas listens on port 49152 and uses bearer header X-Atlas-Key.",
            "What port does service atlas listen on?",
        ),
        (
            "long",
            " ".join(
                [
                    "Service kronos uses replica factor 3 and checkpoint interval 45s in cluster west-2."
                ]
                * 48
            )
            + " In override revision B, service kronos replica factor changed to 7 and port is 51923.",
            "What is the updated replica factor and port for service kronos?",
        ),
    ]

    golden_records: Dict[str, Any] = {
        "model": args.model,
        "adapter_fingerprint": adapter_fp,
        "scope": scope,
        "layer_set": list(scope_layers),
        "quants": quants,
        "cases": {},
    }

    tok_fp = sha256_hex(json.dumps(tokenizer.get_vocab(), sort_keys=True).encode("utf-8"))[:16]
    model_fp = f"{args.model}|{adapter_fp or 'base'}"

    for case_name, doc_txt, q_txt in prompts:
        d_ids, q_ids = build_paired_chat_token_ids(tokenizer, doc_txt, q_txt)
        pages_raw, d_len = extract_doc_kv_pages_from_ids(base_model, controller, d_ids, device, scope_layers)

        def _topk_next(logits_1d: torch.Tensor) -> Dict[str, Any]:
            lf = logits_1d.float().cpu()
            vals, idxs = torch.topk(lf, k=32)
            return {
                "token_ids": [int(i) for i in idxs.tolist()],
                "logits_f32": [round(float(v), 5) for v in vals.tolist()],
            }

        case_entry: Dict[str, Any] = {
            "doc_tokens": int(d_len),
            "doc_token_ids": [int(x) for x in d_ids],
            "query_token_ids": [int(x) for x in q_ids],
            "arms": {},
        }

        # mem_off baseline (Codex R10B P0-01: unpack 3-tuple and read raw_token_ids)
        controller.set_off()
        _, off_q_ids = build_paired_chat_token_ids(tokenizer, "", q_txt)
        with torch.no_grad():
            off_t = torch.tensor([off_q_ids], dtype=torch.long, device=device)
            off_text, off_first_logits, off_det = greedy_generate_with_mongrel_kv(
                base_model, tokenizer, off_t, pos_offset=0, max_new_tokens=20, return_details=True
            )
        case_entry["arms"]["mem_off"] = {
            "top32_next": _topk_next(off_first_logits[0]),
            "greedy_text": off_text,
            "greedy_ids": [int(x) for x in off_det["raw_token_ids"]],
        }

        # prompt_text baseline
        controller.set_off()
        with torch.no_grad():
            pt_t = torch.tensor([d_ids + q_ids], dtype=torch.long, device=device)
            pt_text, pt_first_logits, pt_det = greedy_generate_with_mongrel_kv(
                base_model, tokenizer, pt_t, pos_offset=0, max_new_tokens=20, return_details=True
            )
        case_entry["arms"]["prompt_text"] = {
            "top32_next": _topk_next(pt_first_logits[0]),
            "greedy_text": pt_text,
            "greedy_ids": [int(x) for x in pt_det["raw_token_ids"]],
        }

        for qname in quants:
            # Export canonical MongrelKV v1 (uniform) or v2 (mixed `l23q8_restq4`) page blob from real layer KV tensors.
            layers_np: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
            for lid in scope_layers:
                k_t, v_t = pages_raw[lid]
                # Stored tensors are [1, n_kv_heads, d_len, head_dim] -> [d_len, n_kv_heads, head_dim]
                k_np = k_t[0].permute(1, 0, 2).float().cpu().numpy()
                v_np = v_t[0].permute(1, 0, 2).float().cpu().numpy()
                layers_np[lid] = (k_np, v_np)
            # Codex R10B P1-01: compute golden logits from the DECODED serialized MongrelKV blob.
            blob, decoded_blob, manifest_quant, lq_map = _encode_and_decode_golden_blob(
                scope=scope,
                qname=qname,
                n_tokens=d_len,
                layers_np=layers_np,
            )
            page_ref = f"golden_{case_name}_{scope}_{qname}"
            write_memory_page(
                out_dir / "pages",
                page_ref=page_ref,
                raw_bytes=doc_txt.encode("utf-8"),
                latent_blob=blob,
                scope=scope,
                quant=manifest_quant,
                n_tokens=d_len,
                token_ids=d_ids,
                model_fp=model_fp,
                tokenizer_fp=tok_fp,
                adapter_fp=adapter_fp,
                memory_id=1 if case_name == "short" else 2,
            )

            use_pages: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}
            for lid in scope_layers:
                k_dec_np, v_dec_np = decoded_blob["layers"][lid]
                # [d_len, n_kv_heads, head_dim] -> [1, n_kv_heads, d_len, head_dim]
                k_dec_t = torch.from_numpy(k_dec_np.copy()).permute(1, 0, 2).unsqueeze(0).to(device=device, dtype=dtype)
                v_dec_t = torch.from_numpy(v_dec_np.copy()).permute(1, 0, 2).unsqueeze(0).to(device=device, dtype=dtype)
                use_pages[lid] = (k_dec_t, v_dec_t)
            controller.set_concat_kv(use_pages, scope_layers, target_device=torch.device(device))
            try:
                with torch.no_grad():
                    qt = torch.tensor([q_ids], dtype=torch.long, device=device)
                    kv_text, kv_first_logits, kv_det = greedy_generate_with_mongrel_kv(
                        base_model, tokenizer, qt, pos_offset=d_len, max_new_tokens=20, return_details=True
                    )
            finally:
                controller.set_off()
            arm_rec: Dict[str, Any] = {
                "page_ref": page_ref,
                "mongrel_kv_bytes": len(blob),
                "bytes_per_token": round(len(blob) / float(d_len), 2),
                "top32_next": _topk_next(kv_first_logits[0]),
                "greedy_text": kv_text,
                "greedy_ids": [int(x) for x in kv_det["raw_token_ids"]],
            }
            if lq_map is not None:
                arm_rec["mongrel_kv_version"] = MONGREL_KV_VERSION_V2
                arm_rec["quant"] = manifest_quant
                arm_rec["layer_quants"] = {str(k): v for k, v in sorted(lq_map.items())}
            case_entry["arms"][f"{scope}_{qname}"] = arm_rec

        golden_records["cases"][case_name] = case_entry

    controller.uninstall()
    out_json = out_dir / "golden_logits.json"
    out_json.write_text(json.dumps(golden_records, indent=2) + "\n", encoding="utf-8")
    return {"output_dir": str(out_dir), "golden_logits": str(out_json), "cases": list(golden_records["cases"])}


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Export canonical MongrelKV v1/v2 golden MongrelKV pages & logits.")
    p.add_argument("--self-test-synthetic", default="", help="Write zero-Torch synthetic v1+v2 golden pages to DIR")
    p.add_argument("--model", default="")
    p.add_argument(
        "--attn-implementation",
        default="auto",
        choices=VALID_ATTN_IMPLEMENTATIONS,
        help="HF attention backend (auto selects sdpa unless output_attentions is needed)",
    )
    p.add_argument("--adapter-path", default="")
    p.add_argument("--scope", default="fa_plus_22", choices=sorted(SCOPE_LAYERS_MAP))
    p.add_argument("--quant", default="bf16,int8,int4", help="Comma-separated quants from bf16,int8,int4,l23bf16,l23q8_restq4,l5_11q8_l17_23q4,l17_23q8_l5_11q4,l5_23q8_l11_17q4,l5_11_23q8_l17q4,l5_17_23q8_l11q4")
    p.add_argument("--bf16", action="store_true")
    p.add_argument("--output-dir", default="")
    return p


def main() -> int:
    args = build_arg_parser().parse_args()
    if args.self_test_synthetic:
        res = run_synthetic_self_test(Path(args.self_test_synthetic))
        print(json.dumps(res, indent=2))
        return 0
    if not args.model or not args.output_dir:
        raise SystemExit("--model and --output-dir are required unless --self-test-synthetic is set")
    res = export_model_golden(args)
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
