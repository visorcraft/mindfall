#!/usr/bin/env python3
"""Offline Frozen-Bitstream Scale / RMSNorm KL-Distillation Polish for Quantized LLMs.

Implements codec-agnostic post-quantization recovery while keeping every packed 4-bit
integer weight bitstream 100% bit-identical (verified via SHA-256 before and after):

  1. `polish` (default subcommand):
     Quantizes Transformer linear projections to canonical symmetric `int4_g32`
     (`[-8, 7]`, 2 nibbles/byte `uint8` + FP16 base scales), pre-computes exact BF16
     teacher pre-`lm_head` hidden states on strictly file- and chunk-disjoint
     calibration/evaluation splits, and minimizes exact full-vocab forward
     `KL(p_T || p_S)` updating only:
       - `--mode rmsnorm_only`: RMSNorm weights + optional `layer_scalar` (~1 MiB FP16)
       - `--mode scale_plus_rmsnorm`: per-superblock scale multipliers (`--scale-block-size`,
         default 256) + RMSNorm weights (~31 MiB FP16)
     Writes a serialized overlay (`.safetensors` or `.pt`) and canonical JSON report.

  2. `apply-rmsnorm`:
     Safely patches an RMSNorm-only overlay into a target `.safetensors` checkpoint or
     binary `.gguf` file (`F32` / `F16` / `BF16` RMSNorm tensors only), without touching
     or re-quantizing a single quantized weight tensor. Re-parses the written output and
     verifies every non-RMSNorm tensor's SHA-256 is 100% bit-identical before committing.

  3. `verify`:
     Validates a `polish_report.json` + overlay file offline (schema, SHA-256 integrity,
     finiteness, parameter count, tensor shapes/dtypes, bitstream digest), and optionally
     runs live held-out PyTorch KL/Top-1 verification against a model checkpoint.

Strictly offline with respect to MongrelDB and runtime inference (`train/`, flat
checkpoint/dataset files only; pass `--local-files-only` for air-gapped HF loading).
Optional ML packages (`torch`, `transformers`) are loaded lazily so CLI parsing,
bitstream hashing, safetensors/GGUF RMSNorm patching (`.safetensors` overlays), and
offline `.safetensors` overlay verification run without `torch` installed (`.pt`
overlays require `torch`).
"""

from __future__ import annotations

import argparse
import gc
import gzip
import hashlib
import importlib.util
import inspect
import json
import math
import os
import re
import struct
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

# ---------------------------------------------------------------------------
# Constants & Optional Dependency Detection
# ---------------------------------------------------------------------------

SCHEMA_VERSION = "mindfall.quantized_kl_polish.v1"
OVERLAY_FORMAT_VERSION = "1"
VALID_MODES = ("rmsnorm_only", "scale_plus_rmsnorm")
VALID_DTYPES = ("bf16", "fp16", "fp32")
VALID_SAVE_FORMATS = ("safetensors", "pt")
VALID_APPLY_FORMATS = ("auto", "safetensors", "gguf")

HAS_TORCH = importlib.util.find_spec("torch") is not None
HAS_TRANSFORMERS = importlib.util.find_spec("transformers") is not None
HAS_SAFETENSORS = importlib.util.find_spec("safetensors") is not None

DEFAULT_CODE_EXTENSIONS = (
    ".rs",
    ".py",
    ".md",
    ".txt",
    ".c",
    ".h",
    ".cpp",
    ".hpp",
    ".ts",
    ".js",
    ".go",
    ".toml",
)
IGNORED_DIR_NAMES = frozenset(
    {
        ".git",
        ".hg",
        ".svn",
        ".mindfall",
        ".venv",
        "venv",
        "node_modules",
        "target",
        "__pycache__",
        ".mypy_cache",
        ".pytest_cache",
        "build",
        "dist",
    }
)

# GGUF binary constants (spec v2/v3, matching ggml.h / pack_mindfall_gguf.py)
GGUF_MAGIC = b"GGUF"
GGUF_HEADER_READ_CAP = 128 * 1024 * 1024
COPY_CHUNK_BYTES = 16 * 1024 * 1024
SAFETENSORS_HEADER_CAP = 128 * 1024 * 1024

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

# GGML tensor element type IDs (ggml.h)
GGML_TYPE_F32 = 0
GGML_TYPE_F16 = 1
GGML_TYPE_BF16 = 30

GGML_FLOAT_TYPE_INFO: Dict[int, Tuple[str, int]] = {
    GGML_TYPE_F32: ("F32", 4),
    GGML_TYPE_F16: ("F16", 2),
    GGML_TYPE_BF16: ("BF16", 2),
}

# Exact GGML encoded block geometry `(block_elements, block_bytes)` per `ggml.h`
# used to validate non-overlapping tensor payloads in `parse_gguf_tensors`.
GGML_TYPE_BLOCK_GEOMETRY: Dict[int, Tuple[int, int]] = {
    0: (1, 4),      # F32
    1: (1, 2),      # F16
    2: (32, 18),    # Q4_0
    3: (32, 20),    # Q4_1
    6: (32, 22),    # Q5_0
    7: (32, 24),    # Q5_1
    8: (32, 34),    # Q8_0
    9: (32, 36),    # Q8_1
    10: (256, 84),  # Q2_K
    11: (256, 110), # Q3_K
    12: (256, 144), # Q4_K
    13: (256, 176), # Q5_K
    14: (256, 210), # Q6_K
    15: (256, 292), # Q8_K
    16: (256, 66),  # IQ2_XXS
    17: (256, 74),  # IQ2_XS
    18: (256, 98),  # IQ3_XXS
    19: (256, 50),  # IQ1_S
    20: (32, 18),   # IQ4_NL
    21: (256, 110), # IQ3_S
    22: (256, 82),  # IQ2_S
    23: (256, 136), # IQ4_XS
    24: (1, 1),     # I8
    25: (1, 2),     # I16
    26: (1, 4),     # I32
    27: (1, 8),     # I64
    28: (1, 8),     # F64
    29: (256, 56),  # IQ1_M
    30: (1, 2),     # BF16
    34: (256, 54),  # TQ1_0
    35: (256, 66),  # TQ2_0
    39: (32, 17),   # MXFP4
    40: (64, 36),   # NVFP4
    41: (128, 18),  # Q1_0
    42: (64, 18),   # Q2_0
    43: (1, 1),     # F8_E4M3
    143: (128, 28), # PTQ1_0
}

# GGUF architectures whose HF RMSNorm weights are zero-centered (`1 + w`), EXCEPT
# direct multiplicative `ssm_norm` (`linear_attn.norm.weight`) and `layer_output_scale`.
GGUF_ZERO_CENTERED_MIXED_ARCHES = frozenset(
    {"qwen4exp", "qwen3next", "qwen35", "qwen35moe", "clef2"}
)

SAFETENSORS_DTYPE_SIZES: Dict[str, int] = {
    "BOOL": 1,
    "U8": 1,
    "I8": 1,
    "F8_E5M2": 1,
    "F8_E4M3": 1,
    "I16": 2,
    "U16": 2,
    "F16": 2,
    "BF16": 2,
    "I32": 4,
    "U32": 4,
    "F32": 4,
    "I64": 8,
    "U64": 8,
    "F64": 8,
}

PATCHABLE_FLOAT_DTYPES = frozenset({"F32", "F16", "BF16"})

EXCLUDED_MULTIMODAL_PREFIXES = (
    "vision_tower",
    "audio_tower",
    "multi_modal_projector",
    "visual",
    "model.vision_tower",
    "model.audio_tower",
    "model.multi_modal_projector",
    "model.visual",
)


def _require_torch():
    if not HAS_TORCH:
        raise RuntimeError(
            "PyTorch (`torch`) is required for this command. Install torch in a GPU/CPU "
            "environment or use offline subcommands (`apply-rmsnorm` with `.safetensors`, "
            "`verify` without `--model`)."
        )
    import torch  # type: ignore

    return torch


def _require_transformers():
    if not HAS_TRANSFORMERS:
        raise RuntimeError(
            "HuggingFace `transformers` is required to load pretrained models for `polish` "
            "or live `--model` verification."
        )
    import transformers  # type: ignore

    return transformers


# ---------------------------------------------------------------------------
# Pure-NumPy IEEE-754 Float Encoding Helpers (Zero-Torch Safe)
# ---------------------------------------------------------------------------


def f32_to_bf16_u16(arr: np.ndarray) -> np.ndarray:
    """Exact IEEE-754 FP32 -> BF16 round-to-nearest-even (fail-closed on NaN/Inf, preserves 0D)."""
    orig_shape = np.asarray(arr).shape
    f32 = np.ascontiguousarray(arr, dtype=np.float32)
    if not np.all(np.isfinite(f32)):
        raise ValueError("Cannot convert non-finite float32 values to BF16")
    u32 = f32.view(np.uint32)
    rounding_bias = np.uint32(0x7FFF) + ((u32 >> np.uint32(16)) & np.uint32(1))
    bf16 = ((u32.astype(np.uint64) + rounding_bias.astype(np.uint64)) >> np.uint64(16)).astype(
        np.uint16
    )
    if np.any((bf16 & np.uint16(0x7F80)) == np.uint16(0x7F80)):
        raise ValueError("BF16 conversion overflowed to non-finite value")
    return np.ascontiguousarray(bf16, dtype="<u2").reshape(orig_shape)


def bf16_u16_to_f32(arr_u16: np.ndarray) -> np.ndarray:
    """Decode little-endian BF16 `uint16` array to float32 (fail-closed on NaN/Inf, preserves 0D)."""
    orig_shape = np.asarray(arr_u16).shape
    u16 = np.ascontiguousarray(arr_u16, dtype="<u2")
    u32 = (u16.astype(np.uint32)) << np.uint32(16)
    f32 = u32.view(np.float32)
    if not np.all(np.isfinite(f32)):
        raise ValueError("Decoded BF16 tensor contains non-finite values")
    return f32.reshape(orig_shape)


def encode_float_bytes(arr_f32: np.ndarray, target_dtype: str) -> bytes:
    """Encode a finite float32 ndarray to exact little-endian F32/F16/BF16 bytes."""
    f32 = np.ascontiguousarray(arr_f32, dtype="<f4")
    if not np.all(np.isfinite(f32)):
        raise ValueError("Overlay tensor contains non-finite (NaN/Inf) values")
    if target_dtype == "F32":
        return f32.tobytes()
    if target_dtype == "F16":
        with np.errstate(over="ignore", invalid="ignore"):
            f16 = f32.astype("<f2")
        if not np.all(np.isfinite(f16)):
            raise ValueError("Overlay tensor overflowed FP16 finite range")
        return f16.tobytes()
    if target_dtype == "BF16":
        return f32_to_bf16_u16(f32).tobytes()
    raise ValueError(f"Unsupported float target dtype: {target_dtype!r}")


def decode_float_bytes(raw: bytes, dtype_name: str, shape: Sequence[int]) -> np.ndarray:
    """Decode little-endian F32/F16/BF16 bytes into a float32 ndarray of `shape`."""
    numel = _shape_numel(shape)
    if dtype_name == "F32":
        if len(raw) != numel * 4:
            raise ValueError(f"F32 byte size mismatch: got {len(raw)}, expected {numel * 4}")
        arr = np.frombuffer(raw, dtype="<f4").reshape(tuple(shape)).copy()
    elif dtype_name == "F16":
        if len(raw) != numel * 2:
            raise ValueError(f"F16 byte size mismatch: got {len(raw)}, expected {numel * 2}")
        arr = np.frombuffer(raw, dtype="<f2").reshape(tuple(shape)).astype(np.float32)
    elif dtype_name == "BF16":
        if len(raw) != numel * 2:
            raise ValueError(f"BF16 byte size mismatch: got {len(raw)}, expected {numel * 2}")
        u16 = np.frombuffer(raw, dtype="<u2").reshape(tuple(shape))
        arr = bf16_u16_to_f32(u16)
    else:
        raise ValueError(f"Unsupported float dtype for decoding: {dtype_name!r}")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"Decoded {dtype_name} tensor contains non-finite values")
    return arr


def _shape_numel(shape: Sequence[int]) -> int:
    total = 1
    for d in shape:
        if not isinstance(d, int) or isinstance(d, bool) or d < 0:
            raise ValueError(f"Invalid tensor dimension: {d!r}")
        total *= d
    return total


def _validate_sha256_hex(val: str, label: str) -> str:
    s = val.strip().lower()
    if len(s) != 64 or any(c not in "0123456789abcdef" for c in s):
        raise ValueError(f"Invalid {label} SHA-256 hex digest: {val!r}")
    return s


def compute_file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            chunk = fh.read(COPY_CHUNK_BYTES)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------------------
# Canonical `int4_g32` Packing, Unpacking & Bitstream Hashing (NumPy + Torch)
# ---------------------------------------------------------------------------


def pack_weight_int4_g32_numpy(
    weight: np.ndarray, group_size: int = 32
) -> Tuple[np.ndarray, np.ndarray]:
    """Pack `[O, I]` float weight to canonical symmetric `int4_g32` (`uint8 [O, I//2]`, `fp16 [O, I//gs]`)."""
    if group_size < 2 or group_size % 2 != 0:
        raise ValueError(f"group_size must be a positive even integer, got {group_size}")
    w = np.ascontiguousarray(weight, dtype=np.float32)
    if w.ndim != 2:
        raise ValueError(f"Expected 2D weight matrix [O, I], got shape {w.shape}")
    out_f, in_f = w.shape
    if in_f % group_size != 0:
        raise ValueError(f"in_features={in_f} not divisible by group_size={group_size}")
    if not np.all(np.isfinite(w)):
        raise ValueError("Cannot quantize weight matrix containing non-finite values")

    wg = w.reshape(out_f, in_f // group_size, group_size)
    amax = np.max(np.abs(wg), axis=-1)
    raw_s = np.where(amax > 0.0, amax / 7.0, np.ones_like(amax, dtype=np.float32))
    with np.errstate(over="ignore", invalid="ignore"):
        s_f16 = raw_s.astype(np.float16)
    if not np.all(np.isfinite(s_f16)):
        raise ValueError("Base scale overflowed FP16 range during int4_g32 packing")
    s_f32 = s_f16.astype(np.float32)
    s_eff = np.where(s_f32 > 0.0, s_f32, np.ones_like(amax, dtype=np.float32))

    q = np.clip(np.rint(wg / s_eff[..., None]), -8.0, 7.0).astype(np.int8)
    q_flat = q.reshape(out_f, in_f)
    q_lo = q_flat[:, 0::2].astype(np.uint8) & np.uint8(0x0F)
    q_hi = (q_flat[:, 1::2].astype(np.uint8) & np.uint8(0x0F)) << np.uint8(4)
    q_packed = np.ascontiguousarray(q_lo | q_hi, dtype=np.uint8)
    return q_packed, np.ascontiguousarray(s_f16, dtype="<f2")


def unpack_weight_int4_g32_numpy(
    q_packed: np.ndarray, base_scale_f16: np.ndarray, group_size: int = 32
) -> np.ndarray:
    """Zero-borrow XOR-0x88 unpack of `int4_g32` codes * base_scale -> float32 `[O, I]`."""
    qp = np.ascontiguousarray(q_packed, dtype=np.uint8)
    if qp.ndim != 2:
        raise ValueError(f"Expected 2D packed matrix [O, I//2], got shape {qp.shape}")
    out_f, half_in = qp.shape
    in_f = half_in * 2
    if in_f % group_size != 0:
        raise ValueError(f"in_features={in_f} not divisible by group_size={group_size}")
    expected_scale_shape = (out_f, in_f // group_size)
    if tuple(base_scale_f16.shape) != expected_scale_shape:
        raise ValueError(
            f"base_scale_f16 shape mismatch: got {base_scale_f16.shape}, expected {expected_scale_shape}"
        )

    u = np.bitwise_xor(qp, np.uint8(0x88))
    lo = (u & np.uint8(0x0F)).astype(np.float32) - 8.0
    hi = (u >> np.uint8(4)).astype(np.float32) - 8.0
    q = np.stack((lo, hi), axis=-1).reshape(out_f, in_f // group_size, group_size)
    w0 = (q * base_scale_f16.astype(np.float32)[..., None]).reshape(out_f, in_f)
    return np.ascontiguousarray(w0, dtype=np.float32)


def pack_weight_int4_g32_3d_numpy(
    weight: np.ndarray, group_size: int = 32
) -> Tuple[np.ndarray, np.ndarray]:
    """Pack `[E, O, I]` 3D MoE expert weights to canonical symmetric `int4_g32` (`uint8 [E, O, I//2]`, `fp16 [E, O, I//gs]`)."""
    if group_size < 2 or group_size % 2 != 0:
        raise ValueError(f"group_size must be a positive even integer, got {group_size}")
    w = np.ascontiguousarray(weight, dtype=np.float32)
    if w.ndim != 3:
        raise ValueError(f"Expected 3D expert weight [E, O, I], got shape {w.shape}")
    n_exp, out_f, in_f = w.shape
    if n_exp <= 0 or out_f <= 0 or in_f <= 0:
        raise ValueError(f"3D expert weight must have positive dimensions, got shape {w.shape}")
    if in_f % group_size != 0:
        raise ValueError(f"in_features={in_f} not divisible by group_size={group_size}")
    if not np.all(np.isfinite(w)):
        raise ValueError("Cannot quantize 3D expert weight tensor containing non-finite values")

    qp_2d, s_2d = pack_weight_int4_g32_numpy(w.reshape(n_exp * out_f, in_f), group_size=group_size)
    return (
        np.ascontiguousarray(qp_2d.reshape(n_exp, out_f, in_f // 2), dtype=np.uint8),
        np.ascontiguousarray(s_2d.reshape(n_exp, out_f, in_f // group_size), dtype="<f2"),
    )


def unpack_weight_int4_g32_3d_numpy(
    q_packed: np.ndarray, base_scale_f16: np.ndarray, group_size: int = 32
) -> np.ndarray:
    """Zero-borrow XOR-0x88 unpack of 3D `int4_g32` expert weights -> float32 `[E, O, I]`."""
    qp = np.ascontiguousarray(q_packed, dtype=np.uint8)
    if qp.ndim != 3:
        raise ValueError(f"Expected 3D packed expert matrix [E, O, I//2], got shape {qp.shape}")
    n_exp, out_f, half_in = qp.shape
    in_f = half_in * 2
    if in_f % group_size != 0:
        raise ValueError(f"in_features={in_f} not divisible by group_size={group_size}")
    expected_scale_shape = (n_exp, out_f, in_f // group_size)
    if tuple(base_scale_f16.shape) != expected_scale_shape:
        raise ValueError(
            f"base_scale_f16 shape mismatch: got {base_scale_f16.shape}, expected {expected_scale_shape}"
        )
    w_2d = unpack_weight_int4_g32_numpy(
        qp.reshape(n_exp * out_f, half_in),
        np.ascontiguousarray(base_scale_f16, dtype="<f2").reshape(n_exp * out_f, in_f // group_size),
        group_size=group_size,
    )
    return np.ascontiguousarray(w_2d.reshape(n_exp, out_f, in_f), dtype=np.float32)


def compute_int4_bitstream_sha256(packed_tensors: Dict[str, np.ndarray]) -> str:
    """Compute collision-free canonical SHA-256 over all frozen `uint8` packed weight tensors.

    Each tensor is length-framed by `(utf8_name, shape, raw_uint8_bytes)` in sorted name order.
    """
    if not packed_tensors:
        raise ValueError("Cannot hash empty packed bitstream dictionary")
    h = hashlib.sha256()
    h.update(b"MINDFALL_INT4_BITSTREAM_V1\x00")
    h.update(struct.pack("<Q", len(packed_tensors)))
    for name in sorted(packed_tensors.keys()):
        arr = np.ascontiguousarray(packed_tensors[name])
        if arr.dtype != np.uint8:
            raise ValueError(f"Bitstream tensor {name!r} must have dtype uint8, got {arr.dtype}")
        name_b = name.encode("utf-8")
        raw = arr.tobytes()
        h.update(struct.pack("<Q", len(name_b)))
        h.update(name_b)
        h.update(struct.pack("<I", arr.ndim))
        for d in arr.shape:
            h.update(struct.pack("<Q", int(d)))
        h.update(struct.pack("<Q", len(raw)))
        h.update(raw)
    return h.hexdigest()


def assert_bitstream_immutable(sha_before: str, sha_after: str) -> None:
    """Fail-closed assertion that the frozen `int4_g32` bitstream digest never changed."""
    b = _validate_sha256_hex(sha_before, "bitstream_sha256_before")
    a = _validate_sha256_hex(sha_after, "bitstream_sha256_after")
    if b != a:
        raise RuntimeError(
            f"FATAL: Frozen int4 bitstream mutated during polish! before={b} after={a}"
        )


def compute_base_scale_sha256(base_scale_tensors: Dict[str, np.ndarray]) -> str:
    """Compute collision-free canonical SHA-256 over all frozen FP16 base scale tensors."""
    if not base_scale_tensors:
        raise ValueError("Cannot hash empty base scale dictionary")
    h = hashlib.sha256()
    h.update(b"MINDFALL_INT4_BASE_SCALE_V1\x00")
    h.update(struct.pack("<Q", len(base_scale_tensors)))
    for name in sorted(base_scale_tensors.keys()):
        arr = np.ascontiguousarray(base_scale_tensors[name], dtype="<f2")
        if arr.dtype != np.dtype("<f2"):
            raise ValueError(f"Base scale tensor {name!r} must be float16, got {arr.dtype}")
        name_b = name.encode("utf-8")
        raw = arr.tobytes()
        h.update(struct.pack("<Q", len(name_b)))
        h.update(name_b)
        h.update(struct.pack("<I", arr.ndim))
        for d in arr.shape:
            h.update(struct.pack("<Q", int(d)))
        h.update(struct.pack("<Q", len(raw)))
        h.update(raw)
    return h.hexdigest()


def assert_base_scale_immutable(sha_before: str, sha_after: str) -> None:
    """Fail-closed assertion that the frozen FP16 base scales never changed."""
    b = _validate_sha256_hex(sha_before, "base_scale_sha256_before")
    a = _validate_sha256_hex(sha_after, "base_scale_sha256_after")
    if b != a:
        raise RuntimeError(
            f"FATAL: Frozen int4 base scales mutated during polish! before={b} after={a}"
        )


# ---------------------------------------------------------------------------
# Pure-Python Safetensors Reader / Writer / RMSNorm Patcher (Zero-Torch Safe)
# ---------------------------------------------------------------------------


def read_safetensors_header(path: Path) -> Tuple[Dict[str, Dict[str, Any]], Dict[str, str], int, int]:
    """Parse a `.safetensors` header, returning `(tensors_meta, metadata, data_start, file_size)`."""
    file_size = path.stat().st_size
    if file_size < 8:
        raise ValueError(f"{path} is too small ({file_size} bytes) to be a safetensors file")
    with open(path, "rb") as fh:
        header_len = struct.unpack("<Q", fh.read(8))[0]
        if header_len == 0 or header_len > SAFETENSORS_HEADER_CAP or 8 + header_len > file_size:
            raise ValueError(
                f"Invalid safetensors header length {header_len} for file size {file_size}"
            )
        header_raw = fh.read(header_len)
    header = json.loads(header_raw.decode("utf-8"))
    if not isinstance(header, dict):
        raise ValueError("Safetensors header JSON must be an object")

    metadata: Dict[str, str] = {}
    tensors: Dict[str, Dict[str, Any]] = {}
    data_start = 8 + header_len
    data_bytes = file_size - data_start

    for k, v in header.items():
        if k == "__metadata__":
            if isinstance(v, dict):
                metadata = {str(mk): str(mv) for mk, mv in v.items()}
            continue
        if not isinstance(v, dict):
            raise ValueError(f"Malformed safetensors entry for {k!r}")
        dtype = v.get("dtype")
        shape = v.get("shape")
        offsets = v.get("data_offsets")
        if dtype not in SAFETENSORS_DTYPE_SIZES:
            raise ValueError(f"Unsupported safetensors dtype {dtype!r} for {k!r}")
        if not isinstance(shape, list) or not isinstance(offsets, list) or len(offsets) != 2:
            raise ValueError(f"Malformed shape/data_offsets for {k!r}")
        start, end = offsets[0], offsets[1]
        if (
            isinstance(start, bool)
            or isinstance(end, bool)
            or not isinstance(start, int)
            or not isinstance(end, int)
            or start < 0
            or end < start
            or end > data_bytes
        ):
            raise ValueError(f"Out-of-bounds data_offsets {offsets!r} for {k!r}")
        expected_nbytes = _shape_numel(shape) * SAFETENSORS_DTYPE_SIZES[dtype]
        if (end - start) != expected_nbytes:
            raise ValueError(
                f"Byte size mismatch for {k!r}: offsets span {end - start}, expected {expected_nbytes}"
            )
        tensors[k] = {"dtype": dtype, "shape": list(shape), "data_offsets": [start, end]}

    # Fail closed on overlapping tensor byte ranges (prevents aliasing during RMSNorm patching)
    ordered_spans = sorted(
        ((info["data_offsets"][0], info["data_offsets"][1], name) for name, info in tensors.items()),
        key=lambda item: (item[0], item[1]),
    )
    prev_end = 0
    prev_name = ""
    for start, end, name in ordered_spans:
        if start < prev_end:
            raise ValueError(
                f"Overlapping safetensors data_offsets between {prev_name!r} (end={prev_end}) and {name!r} (start={start})"
            )
        prev_end = end
        prev_name = name

    return tensors, metadata, data_start, file_size


def save_safetensors_raw(
    path: Path,
    tensors: Dict[str, Tuple[str, Sequence[int], bytes]],
    metadata: Optional[Dict[str, str]] = None,
) -> None:
    """Atomically write a spec-compliant `.safetensors` file from `(dtype, shape, raw_bytes)` entries."""
    header: Dict[str, Any] = {}
    if metadata:
        header["__metadata__"] = {str(k): str(v) for k, v in sorted(metadata.items())}

    ordered_names = sorted(tensors.keys())
    chunks: List[bytes] = []
    offset = 0
    for name in ordered_names:
        dtype, shape, raw = tensors[name]
        if dtype not in SAFETENSORS_DTYPE_SIZES:
            raise ValueError(f"Unsupported safetensors dtype {dtype!r} for {name!r}")
        expected = _shape_numel(shape) * SAFETENSORS_DTYPE_SIZES[dtype]
        if len(raw) != expected:
            raise ValueError(
                f"Raw byte length mismatch for {name!r}: got {len(raw)}, expected {expected}"
            )
        end = offset + len(raw)
        header[name] = {"dtype": dtype, "shape": [int(d) for d in shape], "data_offsets": [offset, end]}
        chunks.append(raw)
        offset = end

    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(struct.pack("<Q", len(header_bytes)))
            fh.write(header_bytes)
            for chunk in chunks:
                fh.write(chunk)
            fh.flush()
            os.fsync(fh.fileno())
        tmp_path.replace(path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


def save_safetensors_float_dict(
    path: Path,
    arrays: Dict[str, np.ndarray],
    *,
    dtype_name: str = "F16",
    metadata: Optional[Dict[str, str]] = None,
) -> None:
    """Save a dict of float numpy arrays to `.safetensors` in F16/BF16/F32."""
    packed: Dict[str, Tuple[str, Sequence[int], bytes]] = {}
    for name, arr in arrays.items():
        raw = encode_float_bytes(arr, dtype_name)
        packed[name] = (dtype_name, list(arr.shape), raw)
    save_safetensors_raw(path, packed, metadata=metadata)


def load_overlay_as_numpy(
    path: Path,
) -> Tuple[Dict[str, np.ndarray], Dict[str, Dict[str, Any]], Dict[str, str]]:
    """Load an overlay file (`.safetensors` or `.pt`) into `{name: float32_ndarray}`, specs, and metadata."""
    if not path.is_file():
        raise FileNotFoundError(f"Overlay file not found: {path}")

    suffix = path.suffix.lower()
    if suffix == ".safetensors":
        tmeta, metadata, data_start, _ = read_safetensors_header(path)
        arrays: Dict[str, np.ndarray] = {}
        specs: Dict[str, Dict[str, Any]] = {}
        with open(path, "rb") as fh:
            for name in sorted(tmeta.keys()):
                info = tmeta[name]
                dtype_name = info["dtype"]
                if dtype_name not in PATCHABLE_FLOAT_DTYPES:
                    raise ValueError(
                        f"Overlay tensor {name!r} has non-float dtype {dtype_name!r}; expected F16/BF16/F32"
                    )
                start, end = info["data_offsets"]
                fh.seek(data_start + start)
                raw = fh.read(end - start)
                arr = decode_float_bytes(raw, dtype_name, info["shape"])
                arrays[name] = arr
                specs[name] = {"dtype": dtype_name, "shape": list(info["shape"])}
        return arrays, specs, metadata

    if suffix == ".pt":
        torch = _require_torch()
        loaded = torch.load(path, map_location="cpu", weights_only=True)
        if not isinstance(loaded, dict):
            raise ValueError(f"Expected dict state in {path}, got {type(loaded).__name__}")
        metadata = {}
        if "__metadata__" in loaded and isinstance(loaded["__metadata__"], dict):
            metadata = {str(k): str(v) for k, v in loaded["__metadata__"].items()}
        dtype_map = {
            torch.float32: "F32",
            torch.float16: "F16",
            torch.bfloat16: "BF16",
        }
        arrays = {}
        specs = {}
        for name in sorted(k for k in loaded.keys() if k != "__metadata__"):
            t = loaded[name]
            if not isinstance(t, torch.Tensor):
                raise ValueError(f"Overlay entry {name!r} is not a torch.Tensor")
            if t.dtype not in dtype_map:
                raise ValueError(f"Overlay tensor {name!r} has unsupported dtype {t.dtype}")
            arr = t.detach().cpu().float().numpy()
            if not np.all(np.isfinite(arr)):
                raise ValueError(f"Overlay tensor {name!r} contains non-finite values")
            arrays[name] = arr
            specs[name] = {"dtype": dtype_map[t.dtype], "shape": list(t.shape)}
        return arrays, specs, metadata

    raise ValueError(f"Unsupported overlay extension {suffix!r} (expected '.safetensors' or '.pt')")


# ---------------------------------------------------------------------------
# RMSNorm, MoE Router/Expert Classification & HF <-> GGUF Mapping
# ---------------------------------------------------------------------------


def is_scale_mult_key(name: str) -> bool:
    return name.endswith(".scale_mult")


def is_excluded_multimodal_key(name: str) -> bool:
    return any(name == prefix or name.startswith(prefix + ".") for prefix in EXCLUDED_MULTIMODAL_PREFIXES)


_MOE_ALWAYS_ROUTER_SEGMENTS = frozenset(
    {
        "router",
        "shared_expert_gate",
        "gate_inp",
        "ffn_gate_inp",
        "ffn_gate_inp_shexp",
    }
)

_MOE_GATE_PARENT_NAMES = frozenset(
    {
        "mlp",
        "moe",
        "ffn",
        "feed_forward",
        "block_sparse_moe",
        "sparse_moe",
        "switch_mlp",
    }
)

_MOE_EXPERT_3D_PARAM_NAMES = frozenset(
    {
        "gate_up_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
        "w1",
        "w2",
        "w3",
        "wi",
        "wi_0",
        "wi_1",
        "wo",
        "fc1",
        "fc2",
        "gate_up_proj_weight",
        "down_proj_weight",
    }
)


def is_moe_router_key(name: str) -> bool:
    """Return True if `name` identifies an MoE router / expert-gate projection or its child tensors.

    Matches any path segment containing `router`, exact router segments (`shared_expert_gate`,
    `gate_inp`, `ffn_gate_inp*`), or exact `gate` scoped under an MoE/MLP parent (or top-level
    `gate`), while preserving attention/GDN output gates (`self_attn.gate`, `linear_attn.gate`)
    and SwiGLU/GeGLU `gate_proj`, `gate_up_proj`, and `ffn_gate*_exps`.
    """
    parts = [p.lower() for p in name.split(".") if p]
    if not parts:
        return False
    if parts[-1] in ("weight", "bias", "scale_mult"):
        parts = parts[:-1]
    if not parts:
        return False
    for idx, seg in enumerate(parts):
        if "router" in seg or seg in _MOE_ALWAYS_ROUTER_SEGMENTS:
            return True
        if seg == "gate" and (idx == 0 or parts[idx - 1] in _MOE_GATE_PARENT_NAMES):
            return True
    return False


def is_moe_expert_3d_param_key(name: str) -> bool:
    """Return True if a 3D Parameter path identifies a stacked MoE expert projection tensor."""
    if is_excluded_multimodal_key(name) or is_moe_router_key(name):
        return False
    if name == "lm_head" or name.endswith(".lm_head") or name.endswith(".lm_head.weight"):
        return False
    parts = [p.lower() for p in name.split(".") if p]
    if len(parts) < 2:
        return False
    leaf = parts[-1]
    if leaf in ("bias", "scale", "scale_mult", "per_expert_scale"):
        return False
    if any(seg in ("conv1d", "conv2d", "conv3d", "embed_tokens", "norm") for seg in parts):
        return False
    has_expert_parent = any("expert" in seg for seg in parts[:-1])
    return has_expert_parent and (leaf in _MOE_EXPERT_3D_PARAM_NAMES or leaf == "weight")


_LAYER_SCALAR_RE = re.compile(
    r"(?:^|\.)(?:layer_scalar|layer_output_scale(?:\.weight)?)$", re.IGNORECASE
)
_DIRECT_MULT_MIXED_ARCH_RE = re.compile(
    r"(?:^|\.)(?:ssm_norm|linear_attn\.norm)(?:\.weight)?$", re.IGNORECASE
)
_MIXED_ARCH_SIGNATURE_RE = re.compile(
    r"(?:^|\.)(?:hc_norm|hc_attn_norm|hc_ffn_norm|hc_head_norm|output_hc_norm|"
    r"ssm_norm|ple_norm_key|ple_norm_query|ple_norm_conv|"
    r"ple\.norm_key|ple\.norm_query|ple\.norm_conv)(?:\.weight)?$",
    re.IGNORECASE,
)
_HC_NORM_KEY_RE = re.compile(
    r"(?:^|\.)(?:hc_norm|hc_attn_norm|hc_ffn_norm|hc_head_norm|output_hc_norm)(?:\.weight)?$",
    re.IGNORECASE,
)
_RMSNORM_KEY_RE = re.compile(
    r"(?:^|\.)(?:"
    r"input_layernorm|post_attention_layernorm|post_attention_norm|"
    r"pre_feedforward_layernorm(?:_\d+)?|post_feedforward_layernorm(?:_\d+)?|"
    r"pre_ffw_norm(?:_\d+)?|post_ffw_norm(?:_\d+)?|ffn_norm(?:_\d+)?|"
    r"attn_norm(?:_\d+)?|attn_q_norm|attn_k_norm|q_norm|k_norm|"
    r"q_layernorm|k_layernorm|ssm_norm|"
    r"hc_norm|hc_attn_norm|hc_ffn_norm|hc_head_norm|output_hc_norm|"
    r"ple_norm_key|ple_norm_query|ple_norm_conv|"
    r"norm_key|norm_query|norm_conv|eh_proj_norm|enorm|hnorm|shared_head_norm|"
    r"pre_fc_norm_embedding|pre_fc_norm_hidden|"
    r"post_per_layer_input_norm|post_norm|per_layer_projection_norm|per_layer_proj_norm|"
    r"output_norm|final_layernorm|embedding_norm|token_embd_norm|"
    r"rms_norm|layer_norm|layernorm|norm_f|norm_1|norm_2|norm"
    r")(?:\.weight)?$",
    re.IGNORECASE,
)


def is_layer_scalar_key(name: str) -> bool:
    """Return True if `name` identifies a per-layer scalar weight (not an RMSNorm vector)."""
    if is_scale_mult_key(name) or is_excluded_multimodal_key(name) or is_moe_router_key(name):
        return False
    return bool(_LAYER_SCALAR_RE.search(name))


def is_hyper_connection_norm_key(name: str) -> bool:
    """Return True if `name` identifies a multi-stream hyper-connection RMSNorm (may be 2D `[hc, H]` in HF)."""
    if is_scale_mult_key(name) or is_excluded_multimodal_key(name) or is_moe_router_key(name):
        return False
    return bool(_HC_NORM_KEY_RE.search(name))


def is_rmsnorm_or_scalar_key(name: str) -> bool:
    """Return True if a tensor key names an RMSNorm weight or Gemma4 layer scalar."""
    lower = name.lower()
    if lower.endswith((".bias", ".base_scale_f16", ".q_packed", ".scale_mult")):
        return False
    if is_scale_mult_key(name) or is_excluded_multimodal_key(name) or is_moe_router_key(name):
        return False
    if is_layer_scalar_key(name):
        return True
    return bool(_RMSNORM_KEY_RE.search(name))


def _is_direct_mult_key(key: str) -> bool:
    """Return True for tensors that stay direct multiplicative (`0.0` offset) in mixed zero-centered arches."""
    return is_layer_scalar_key(key) or bool(_DIRECT_MULT_MIXED_ARCH_RE.search(key))


_HF_LAYER_RE = re.compile(r"^(?:model\.language_model\.)?(?:model\.)?layers\.(\d+)\.(.+)$")


def map_overlay_key_to_gguf(
    overlay_key: str,
    gguf_tensor_names: set[str],
    custom_name_map: Optional[Dict[str, str]] = None,
) -> Optional[str]:
    """Map an overlay RMSNorm / layer-scalar key to its exact GGUF tensor name."""
    if custom_name_map and overlay_key in custom_name_map:
        cand = custom_name_map[overlay_key]
        return cand if cand in gguf_tensor_names else None

    if overlay_key in gguf_tensor_names:
        return overlay_key

    norm_key = overlay_key
    if norm_key.startswith("model.language_model."):
        norm_key = norm_key[len("model.language_model.") :]

    static_candidates: Dict[str, Tuple[str, ...]] = {
        "model.norm.weight": ("output_norm.weight",),
        "norm.weight": ("output_norm.weight",),
        "transformer.norm_f.weight": ("output_norm.weight",),
        "model.final_layernorm.weight": ("output_norm.weight",),
        "model.per_layer_projection_norm.weight": ("per_layer_proj_norm.weight",),
        "per_layer_projection_norm.weight": ("per_layer_proj_norm.weight",),
        "model.embedding_norm.weight": ("token_embd_norm.weight",),
        # Qwen4 hyper-connection mixer, PLE, and NextN/MTP top-level RMSNorms
        "model.hyper_connection_mixer.hc_norm.weight": ("output_hc_norm.weight",),
        "hyper_connection_mixer.hc_norm.weight": ("output_hc_norm.weight",),
        "model.per_layer_embedding.norm_key.weight": ("ple.norm_key.weight",),
        "model.per_layer_embedding.norm_query.weight": ("ple.norm_query.weight",),
        "model.per_layer_embedding.norm_conv.weight": ("ple.norm_conv.weight",),
        "model.ple.norm_key.weight": ("ple.norm_key.weight",),
        "model.ple.norm_query.weight": ("ple.norm_query.weight",),
        "model.ple.norm_conv.weight": ("ple.norm_conv.weight",),
        "nextn_hc_head.hc_norm.weight": ("nextn.hc_head_norm.weight", "nextn_hc_head.hc_norm.weight"),
        "model.nextn_hc_head.hc_norm.weight": ("nextn.hc_head_norm.weight", "nextn_hc_head.hc_norm.weight"),
        "mtp.hc_head.hc_norm.weight": ("nextn.hc_head_norm.weight", "nextn_hc_head.hc_norm.weight"),
        "mtp.pre_fc_norm_embedding.weight": ("nextn.enorm.weight",),
        "mtp.pre_fc_norm_hidden.weight": ("nextn.hnorm.weight",),
        "mtp.norm.weight": ("nextn.shared_head_norm.weight",),
    }
    if norm_key in static_candidates:
        for cand in static_candidates[norm_key]:
            if cand in gguf_tensor_names:
                return cand
        return None

    m = _HF_LAYER_RE.match(overlay_key)
    if not m:
        return None
    bid, suffix = m.group(1), m.group(2)

    # Disambiguate post_attention_layernorm between Gemma2/3/4 (has dedicated
    # post_attention_norm + pre_feedforward_layernorm -> ffn_norm) and Llama/Qwen
    # (uses post_attention_layernorm directly as ffn_norm).
    if suffix == "post_attention_layernorm.weight":
        gemma_cand = f"blk.{bid}.post_attention_norm.weight"
        if gemma_cand in gguf_tensor_names:
            return gemma_cand
        llama_cand = f"blk.{bid}.ffn_norm.weight"
        if llama_cand in gguf_tensor_names:
            return llama_cand
        return None

    per_layer_map: Dict[str, Tuple[str, ...]] = {
        "input_layernorm.weight": (f"blk.{bid}.attn_norm.weight",),
        "pre_feedforward_layernorm.weight": (f"blk.{bid}.ffn_norm.weight",),
        "pre_feedforward_layernorm_2.weight": (f"blk.{bid}.pre_ffw_norm_2.weight",),
        "post_feedforward_layernorm.weight": (f"blk.{bid}.post_ffw_norm.weight",),
        "post_feedforward_layernorm_1.weight": (f"blk.{bid}.post_ffw_norm_1.weight",),
        "post_feedforward_layernorm_2.weight": (f"blk.{bid}.post_ffw_norm_2.weight",),
        "post_per_layer_input_norm.weight": (f"blk.{bid}.post_norm.weight",),
        "self_attn.q_norm.weight": (f"blk.{bid}.attn_q_norm.weight",),
        "self_attn.k_norm.weight": (f"blk.{bid}.attn_k_norm.weight",),
        "layer_scalar": (f"blk.{bid}.layer_output_scale", f"blk.{bid}.layer_output_scale.weight"),
        # Qwen4 GDN + QSA + Hyper-Connection + Indexer + PLE per-layer RMSNorms
        "attn_hyper_connection.hc_norm.weight": (f"blk.{bid}.hc_attn_norm.weight",),
        "mlp_hyper_connection.hc_norm.weight": (f"blk.{bid}.hc_ffn_norm.weight",),
        "linear_attn.norm.weight": (f"blk.{bid}.ssm_norm.weight",),
        "self_attn.indexer.q_layernorm.weight": (f"blk.{bid}.indexer.q_norm.weight",),
        "self_attn.indexer.k_layernorm.weight": (f"blk.{bid}.indexer.k_norm.weight",),
        "self_attn.indexer.q_norm.weight": (f"blk.{bid}.indexer.q_norm.weight",),
        "self_attn.indexer.k_norm.weight": (f"blk.{bid}.indexer.k_norm.weight",),
        "ple.norm_key.weight": (
            f"blk.{bid}.ple_norm_key.weight",
            f"blk.{bid}.ple.norm_key.weight",
            "ple.norm_key.weight",
        ),
        "ple.norm_query.weight": (
            f"blk.{bid}.ple_norm_query.weight",
            f"blk.{bid}.ple.norm_query.weight",
            "ple.norm_query.weight",
        ),
        "ple.norm_conv.weight": (
            f"blk.{bid}.ple_norm_conv.weight",
            f"blk.{bid}.ple.norm_conv.weight",
            "ple.norm_conv.weight",
        ),
        "nextn_hc_head.hc_norm.weight": (
            f"blk.{bid}.nextn.hc_head_norm.weight",
            f"blk.{bid}.nextn_hc_head.hc_norm.weight",
        ),
    }
    for cand in per_layer_map.get(suffix, ()):
        if cand in gguf_tensor_names:
            return cand
    return None


def map_overlay_key_to_safetensors(
    overlay_key: str,
    target_tensor_names: set[str],
    custom_name_map: Optional[Dict[str, str]] = None,
) -> Optional[str]:
    """Map an overlay RMSNorm / layer-scalar key to a target `.safetensors` key."""
    if custom_name_map and overlay_key in custom_name_map:
        cand = custom_name_map[overlay_key]
        return cand if cand in target_tensor_names else None
    if overlay_key in target_tensor_names:
        return overlay_key
    # Support multimodal HF checkpoints whose text weights live under `model.language_model.`
    if overlay_key.startswith("model.") and not overlay_key.startswith("model.language_model."):
        prefixed = "model.language_model." + overlay_key[len("model.") :]
        if prefixed in target_tensor_names:
            return prefixed
    if overlay_key.startswith("model.language_model."):
        stripped = "model." + overlay_key[len("model.language_model.") :]
        if stripped in target_tensor_names:
            return stripped
    return None


# ---------------------------------------------------------------------------
# Pure-Python Binary-Safe GGUF Parser & RMSNorm Patcher (Zero-Torch Safe)
# ---------------------------------------------------------------------------


def _gguf_read_u32(buf: memoryview, pos: int) -> Tuple[int, int]:
    if pos + 4 > len(buf):
        raise ValueError("Truncated GGUF header reading uint32")
    return struct.unpack_from("<I", buf, pos)[0], pos + 4


def _gguf_read_u64(buf: memoryview, pos: int) -> Tuple[int, int]:
    if pos + 8 > len(buf):
        raise ValueError("Truncated GGUF header reading uint64")
    return struct.unpack_from("<Q", buf, pos)[0], pos + 8


def _gguf_read_str(buf: memoryview, pos: int) -> Tuple[bytes, int]:
    n, pos = _gguf_read_u64(buf, pos)
    if pos + n > len(buf):
        raise ValueError(f"Truncated GGUF header reading string of {n} bytes")
    return bytes(buf[pos : pos + n]), pos + n


def _gguf_read_value(buf: memoryview, pos: int, vtype: int) -> Tuple[int, Any]:
    if vtype == GGUF_TYPE_STRING:
        s, pos = _gguf_read_str(buf, pos)
        return pos, s.decode("utf-8", errors="replace")
    if vtype == GGUF_TYPE_ARRAY:
        elem_type, pos = _gguf_read_u32(buf, pos)
        count, pos = _gguf_read_u64(buf, pos)
        if elem_type in GGUF_FIXED_SIZES:
            esz = GGUF_FIXED_SIZES[elem_type]
            end = pos + count * esz
            if end > len(buf):
                raise ValueError("Truncated GGUF header reading fixed array")
            return end, None
        for _ in range(count):
            pos, _ = _gguf_read_value(buf, pos, elem_type)
        return pos, None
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


def parse_gguf_tensors(path: Path) -> Dict[str, Any]:
    """Parse GGUF v2/v3 header and compute exact non-overlapping byte spans for every tensor."""
    file_size = path.stat().st_size
    with open(path, "rb") as fh:
        head_bytes = fh.read(min(file_size, GGUF_HEADER_READ_CAP))
    buf = memoryview(head_bytes)

    if len(head_bytes) < 24 or bytes(buf[0:4]) != GGUF_MAGIC:
        raise ValueError(f"{path} is not a valid GGUF file")

    version, pos = _gguf_read_u32(buf, 4)
    if version not in (2, 3):
        raise ValueError(f"Unsupported GGUF version {version} (expected 2 or 3)")
    n_tensors, pos = _gguf_read_u64(buf, pos)
    n_kv, pos = _gguf_read_u64(buf, pos)

    alignment = 32
    kv_map: Dict[str, Any] = {}
    for _ in range(n_kv):
        key_b, pos = _gguf_read_str(buf, pos)
        key = key_b.decode("utf-8", errors="replace")
        if key in kv_map:
            raise ValueError(f"Duplicate GGUF metadata KV key: {key!r}")
        vtype, pos = _gguf_read_u32(buf, pos)
        pos, val = _gguf_read_value(buf, pos, vtype)
        kv_map[key] = val
        if key == "general.alignment" and isinstance(val, int) and val > 0:
            alignment = val

    raw_tensors: List[Dict[str, Any]] = []
    seen_names: set[str] = set()
    for idx in range(n_tensors):
        name_b, pos = _gguf_read_str(buf, pos)
        name = name_b.decode("utf-8", errors="replace")
        if name in seen_names:
            raise ValueError(f"Duplicate GGUF tensor name: {name!r}")
        seen_names.add(name)
        n_dims, pos = _gguf_read_u32(buf, pos)
        if n_dims > 4:
            raise ValueError(
                f"GGUF tensor {name!r} has unsupported rank n_dims={n_dims} > 4 (GGML_MAX_DIMS)"
            )
        dims: List[int] = []
        for dim_idx in range(n_dims):
            d, pos = _gguf_read_u64(buf, pos)
            if d == 0:
                raise ValueError(
                    f"GGUF tensor {name!r} has zero-valued dimension at axis {dim_idx}"
                )
            dims.append(int(d))
        ggml_type, pos = _gguf_read_u32(buf, pos)
        rel_offset, pos = _gguf_read_u64(buf, pos)
        raw_tensors.append(
            {
                "index": idx,
                "name": name,
                "dims": dims,
                "ggml_type": int(ggml_type),
                "rel_offset": int(rel_offset),
            }
        )

    data_offset = _align_up(pos, alignment)
    if data_offset > file_size:
        raise ValueError(f"GGUF data offset {data_offset} exceeds file size {file_size}")
    if data_offset > len(head_bytes):
        raise ValueError(
            f"GGUF aligned header ({data_offset} bytes) exceeds GGUF_HEADER_READ_CAP "
            f"({GGUF_HEADER_READ_CAP} bytes); increase GGUF_HEADER_READ_CAP to parse this file"
        )

    ordered = sorted(raw_tensors, key=lambda t: (t["rel_offset"], t["index"]))
    tensors_by_name: Dict[str, Dict[str, Any]] = {}
    for i, t in enumerate(ordered):
        abs_start = data_offset + t["rel_offset"]
        if abs_start > file_size:
            raise ValueError(f"Tensor {t['name']!r} offset {abs_start} exceeds file size {file_size}")
        if i + 1 < len(ordered):
            next_start = data_offset + ordered[i + 1]["rel_offset"]
            if next_start < abs_start or (next_start == abs_start and _shape_numel(t["dims"]) > 0):
                raise ValueError(
                    f"Overlapping or duplicate GGUF tensor offsets for {t['name']!r} and {ordered[i + 1]['name']!r}"
                )
        else:
            next_start = file_size
        t["abs_start"] = abs_start
        t["slot_end"] = next_start
        t["slot_bytes"] = next_start - abs_start
        geom = GGML_TYPE_BLOCK_GEOMETRY.get(t["ggml_type"])
        if geom is None:
            raise ValueError(
                f"GGUF tensor {t['name']!r} has unknown/unsupported ggml_type={t['ggml_type']}; "
                "refusing to patch without verified block geometry"
            )
        blck_size, type_size = geom
        dims = t["dims"]
        numel = _shape_numel(dims)
        if blck_size > 1:
            if not dims or dims[0] % blck_size != 0:
                raise ValueError(
                    f"GGUF tensor {t['name']!r} (ggml_type={t['ggml_type']}) has invalid dims {dims} "
                    f"for block size {blck_size}"
                )
        encoded_bytes = (numel // blck_size) * type_size
        if encoded_bytes > t["slot_bytes"] or abs_start + encoded_bytes > file_size:
            raise ValueError(
                f"GGUF tensor {t['name']!r} (ggml_type={t['ggml_type']}) encoded size "
                f"{encoded_bytes} bytes exceeds available slot {t['slot_bytes']} bytes "
                "(overlapping or truncated tensor data)"
            )
        t["encoded_bytes"] = encoded_bytes
        tensors_by_name[t["name"]] = t

    return {
        "version": version,
        "n_tensors": n_tensors,
        "n_kv": n_kv,
        "alignment": alignment,
        "kv_map": kv_map,
        "data_offset": data_offset,
        "file_size": file_size,
        "header_sha256": hashlib.sha256(head_bytes[:data_offset]).hexdigest(),
        "tensors": tensors_by_name,
        "ordered_tensors": ordered,
    }


def _hash_file_slice(fh, start: int, length: int) -> str:
    fh.seek(start)
    h = hashlib.sha256()
    rem = length
    while rem > 0:
        chunk = fh.read(min(rem, COPY_CHUNK_BYTES))
        if not chunk:
            raise ValueError(f"Unexpected EOF hashing slice at {start} (remaining {rem} bytes)")
        h.update(chunk)
        rem -= len(chunk)
    return h.hexdigest()


def _prepare_rmsnorm_overlay_items(
    overlay_arrays: Dict[str, np.ndarray],
    *,
    ignore_scale_mult: bool = False,
) -> Dict[str, np.ndarray]:
    """Validate an overlay for `apply-rmsnorm`, failing closed on scale_mult unless opted out."""
    scale_keys = sorted(k for k in overlay_arrays if is_scale_mult_key(k))
    if scale_keys and not ignore_scale_mult:
        raise ValueError(
            f"Overlay contains {len(scale_keys)} super-block `*.scale_mult` tensor(s) (e.g. {scale_keys[0]!r}). "
            "`apply-rmsnorm` only patches RMSNorm/layer-scalar weights (GGUF/safetensors drop-in); "
            "`scale_plus_rmsnorm` overlays are loaded by `int4_g32` (`FrozenInt4Linear` / `verify --model`) "
            "or external scale-aware `int4_g32`/MLX loaders. "
            "Pass --ignore-scale-mult only if you intentionally want to apply the RMSNorm subset alone."
        )
    out: Dict[str, np.ndarray] = {}
    for k, arr in sorted(overlay_arrays.items()):
        if is_scale_mult_key(k):
            continue
        if not is_rmsnorm_or_scalar_key(k):
            raise ValueError(
                f"Overlay key {k!r} is not recognized as an RMSNorm weight or layer scalar; refusing to patch."
            )
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"Overlay tensor {k!r} contains non-finite values")
        max_ndim = 2 if is_hyper_connection_norm_key(k) else 1
        if len(arr.shape) > max_ndim:
            raise ValueError(
                f"Overlay RMSNorm tensor {k!r} must be <= {max_ndim}D, got shape {arr.shape}"
            )
        out[k] = arr
    if not out:
        raise ValueError("Overlay contains zero RMSNorm / layer-scalar tensors to apply")
    return out


def _resolve_norm_offset(
    okey: str,
    tname: str,
    default_offset: Optional[float],
    per_key_offsets: Optional[Dict[str, float]] = None,
    *,
    gguf_arch: str = "",
    has_mixed_arch_signature: bool = False,
) -> Tuple[float, List[str], bool]:
    if per_key_offsets is not None:
        has_o = okey in per_key_offsets
        has_t = tname in per_key_offsets
        if has_o and has_t:
            if float(per_key_offsets[okey]) != float(per_key_offsets[tname]):
                raise ValueError(
                    f"Conflicting --norm-weight-offsets entries for overlay key {okey!r} "
                    f"({per_key_offsets[okey]}) and target key {tname!r} ({per_key_offsets[tname]})"
                )
            return float(per_key_offsets[okey]), [okey, tname], False
        if has_o:
            return float(per_key_offsets[okey]), [okey], False
        if has_t:
            return float(per_key_offsets[tname]), [tname], False
    if is_layer_scalar_key(tname) or is_layer_scalar_key(okey):
        if is_layer_scalar_key(tname) != is_layer_scalar_key(okey):
            raise ValueError(
                f"Cross-convention mapping between layer_scalar and RMSNorm ({okey!r} -> {tname!r}); "
                "supply explicit --norm-weight-offsets if intended"
            )
        return 0.0, [], False
    if not gguf_arch and has_mixed_arch_signature:
        if default_offset is None:
            raise ValueError(
                f"GGUF contains mixed-architecture norm tensors (e.g. hc_*_norm / ssm_norm / ple_norm_*) "
                f"but is missing `general.architecture` metadata; cannot safely infer offset for {tname!r}. "
                "Pass explicit --norm-weight-offsets."
            )
    if gguf_arch in GGUF_ZERO_CENTERED_MIXED_ARCHES:
        if default_offset is not None:
            raise ValueError(
                f"GGUF architecture {gguf_arch!r} uses mixed RMSNorm conventions (`1 + w` for "
                f"zero-centered RMSNorm/HC/PLE/indexer norms, direct `w` for `ssm_norm`). "
                f"Refusing uniform --norm-weight-offset={default_offset} on {tname!r}; omit "
                "--norm-weight-offset to use automatic architecture offsets, or pass explicit "
                "--norm-weight-offsets covering this tensor."
            )
        o_direct = _is_direct_mult_key(okey)
        t_direct = _is_direct_mult_key(tname)
        if o_direct != t_direct:
            raise ValueError(
                f"Cross-convention mapping in mixed-architecture GGUF {gguf_arch!r}: overlay {okey!r} "
                f"(direct_mult={o_direct}) disagrees with target {tname!r} (direct_mult={t_direct}); "
                "pass explicit --norm-weight-offsets to disambiguate"
            )
        return (0.0 if t_direct else 1.0), [], True
    return (0.0 if default_offset is None else float(default_offset)), [], False


def _assert_all_norm_offsets_matched(
    per_key_offsets: Optional[Dict[str, float]],
    used_keys: set[str],
    *,
    allow_partial: bool,
) -> None:
    if not per_key_offsets or allow_partial:
        return
    unused = sorted(set(per_key_offsets.keys()) - used_keys)
    if unused:
        raise ValueError(
            f"{len(unused)} key(s) in --norm-weight-offsets did not match any patched tensor "
            f"(e.g. {unused[0]!r}); pass --allow-partial if expected"
        )


def _load_strict_json_object(path: Path, flag_label: str) -> Dict[str, Any]:
    """Parse a JSON file as a strict object, failing closed on duplicate keys or non-dict values (incl. null)."""
    def _reject_dups(pairs: List[Tuple[str, Any]]) -> Dict[str, Any]:
        out: Dict[str, Any] = {}
        for k, v in pairs:
            if k in out:
                raise ValueError(f"Duplicate JSON key {k!r} in {flag_label} ({path.name})")
            out[k] = v
        return out

    parsed = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_reject_dups)
    if not isinstance(parsed, dict):
        raise ValueError(f"{flag_label} JSON must be an object, got {type(parsed).__name__}")
    return parsed


def _validate_hc_or_norm_shape(
    okey: str,
    o_shape: Sequence[int],
    tname: str,
    t_shape: Sequence[int],
    *,
    is_gguf: bool,
) -> None:
    """Enforce strict physical rank and 2D orientation parity for RMSNorm / hyper-connection norm patching."""
    o_dims = tuple(int(d) for d in o_shape)
    t_dims = tuple(int(d) for d in t_shape)
    target_is_hc = is_hyper_connection_norm_key(tname)
    max_t_ndim = 2 if target_is_hc else 1
    if len(t_dims) > max_t_ndim:
        raise ValueError(
            f"Target tensor {tname!r} has shape {list(t_dims)} exceeding max ndim {max_t_ndim}; refusing to patch"
        )
    if _shape_numel(t_dims) != _shape_numel(o_dims):
        raise ValueError(
            f"Shape/numel mismatch for {tname!r}: target shape {list(t_dims)} ({_shape_numel(t_dims)} elems) "
            f"!= overlay {okey!r} shape {list(o_dims)} ({_shape_numel(o_dims)} elems)"
        )
    if not is_gguf:
        if t_dims == o_dims:
            return
        if (
            is_layer_scalar_key(tname)
            and is_layer_scalar_key(okey)
            and set((o_dims, t_dims)) == {(), (1,)}
        ):
            return
        if len(o_dims) == 2 and len(t_dims) == 2:
            raise ValueError(
                f"2D hyper-connection norm shape mismatch for safetensors target {tname!r}: "
                f"target {list(t_dims)} != exact overlay {okey!r} {list(o_dims)}"
            )
        raise ValueError(
            f"Physical shape mismatch for safetensors target {tname!r}: target {list(t_dims)} != "
            f"overlay {okey!r} {list(o_dims)}"
        )

    # GGUF shape validation (exact GGML reversed 2D `[H, hc]` for HC norms, no trailing-1 squeezing)
    if len(o_dims) == 2:
        if not target_is_hc:
            raise ValueError(
                f"Refusing to patch 2D hyper-connection overlay {okey!r} {list(o_dims)} into "
                f"non-HC GGUF tensor {tname!r} {list(t_dims)}"
            )
        if len(t_dims) == 2:
            expected_t = (o_dims[1], o_dims[0])
            if t_dims != expected_t:
                raise ValueError(
                    f"2D hyper-connection norm shape mismatch for {tname!r}: target {list(t_dims)} != "
                    f"expected {list(expected_t)} (GGML reversed [H, hc]) for overlay {okey!r} shape {list(o_dims)}"
                )
            return
        if len(t_dims) == 1:
            # GGUF HC norm stored flattened 1D with matching numel
            return
        raise ValueError(
            f"Incompatible GGUF shape {list(t_dims)} for 2D overlay {okey!r} {list(o_dims)}"
        )

    if len(t_dims) == 2:
        raise ValueError(
            f"Refusing to reshape 1D overlay {okey!r} {list(o_dims)} into 2D GGUF target {tname!r} {list(t_dims)}"
        )
    if len(o_dims) == 0 or len(t_dims) == 0:
        if is_layer_scalar_key(tname) and is_layer_scalar_key(okey) and _shape_numel(t_dims) == 1:
            return
        raise ValueError(
            f"0D scalar shape mismatch for GGUF target {tname!r} {list(t_dims)} vs overlay {okey!r} {list(o_dims)}"
        )
    if t_dims != o_dims:
        raise ValueError(
            f"1D GGUF shape mismatch for {tname!r}: target {list(t_dims)} != overlay {okey!r} {list(o_dims)}"
        )


def _validate_norm_weight_offsets(
    offsets: Optional[Dict[str, float]],
    *,
    allow_none: bool = True,
) -> Optional[Dict[str, float]]:
    if offsets is None:
        if allow_none:
            return None
        raise ValueError("norm_weight_offsets must be a JSON object mapping tensor names to finite floats, got null")
    if not isinstance(offsets, dict):
        raise ValueError("norm_weight_offsets must be a dict mapping tensor names to finite floats")
    clean: Dict[str, float] = {}
    for k, v in offsets.items():
        if not isinstance(k, str) or not k.strip():
            raise ValueError(f"Invalid key in norm_weight_offsets: {k!r}")
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)):
            raise ValueError(f"Non-finite or invalid offset for {k!r}: {v!r}")
        clean[k] = float(v)
    return clean


def _paths_collide(a: Path, b: Path) -> bool:
    if a.resolve() == b.resolve():
        return True
    if a.exists() and b.exists():
        try:
            return os.path.samefile(a, b)
        except OSError:
            return False
    return False


def _atomic_write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(json.dumps(payload, indent=2, sort_keys=False) + "\n")
            fh.flush()
            os.fsync(fh.fileno())
        tmp_path.replace(path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


def patch_safetensors_rmsnorm(
    src_path: Path,
    dst_path: Path,
    overlay_arrays: Dict[str, np.ndarray],
    *,
    custom_name_map: Optional[Dict[str, str]] = None,
    norm_weight_offset: Optional[float] = None,
    norm_weight_offsets: Optional[Dict[str, float]] = None,
    ignore_scale_mult: bool = False,
    allow_partial: bool = False,
    in_place: bool = False,
    force: bool = False,
) -> Dict[str, Any]:
    """Patch RMSNorm/layer-scalar tensors in a `.safetensors` file while verifying non-RMSNorm bit-identity."""
    if not src_path.is_file():
        raise FileNotFoundError(f"Source safetensors file not found: {src_path}")
    if norm_weight_offset is not None and (
        isinstance(norm_weight_offset, bool) or not math.isfinite(float(norm_weight_offset))
    ):
        raise ValueError(f"norm_weight_offset must be finite, got {norm_weight_offset!r}")
    per_key_offsets = _validate_norm_weight_offsets(norm_weight_offsets)
    same_target = _paths_collide(src_path, dst_path)
    if same_target and not in_place:
        raise ValueError("src and dst refer to the same file; pass --in-place to replace atomically")
    if not same_target and dst_path.exists() and not force:
        raise FileExistsError(
            f"Destination file already exists: {dst_path}; pass --force to overwrite"
        )

    norm_overlay = _prepare_rmsnorm_overlay_items(
        overlay_arrays, ignore_scale_mult=ignore_scale_mult
    )
    tmeta, metadata, data_start, _ = read_safetensors_header(src_path)
    target_names = set(tmeta.keys())

    # Resolve overlay -> target mapping fail-closed
    target_to_overlay: Dict[str, Tuple[str, np.ndarray]] = {}
    missing_keys: List[str] = []
    for okey, oarr in norm_overlay.items():
        tname = map_overlay_key_to_safetensors(okey, target_names, custom_name_map=custom_name_map)
        if tname is None:
            missing_keys.append(okey)
            continue
        if tname in target_to_overlay:
            raise ValueError(
                f"Duplicate target mapping: both {target_to_overlay[tname][0]!r} and {okey!r} map to {tname!r}"
            )
        info = tmeta[tname]
        dtype_name = info["dtype"]
        if dtype_name not in PATCHABLE_FLOAT_DTYPES:
            raise ValueError(
                f"Target tensor {tname!r} has non-float dtype {dtype_name!r}; refusing to patch"
            )
        if is_moe_router_key(tname):
            raise ValueError(f"Target tensor {tname!r} is an MoE router tensor; refusing to patch")
        if is_excluded_multimodal_key(tname):
            raise ValueError(f"Target tensor {tname!r} is an excluded multimodal tensor; refusing to patch")
        if not is_rmsnorm_or_scalar_key(tname):
            raise ValueError(
                f"Target tensor {tname!r} is not an RMSNorm/layer-scalar tensor; refusing to patch"
            )
        t_shape = info["shape"]
        _validate_hc_or_norm_shape(okey, oarr.shape, tname, t_shape, is_gguf=False)
        target_to_overlay[tname] = (okey, oarr)

    if missing_keys and not allow_partial:
        raise ValueError(
            f"{len(missing_keys)} overlay RMSNorm key(s) missing from {src_path.name} "
            f"(e.g. {missing_keys[0]!r}); pass --allow-partial or --name-map if expected"
        )
    if not target_to_overlay:
        raise ValueError("Zero overlay RMSNorm tensors matched target safetensors file")

    # Hash every non-patched tensor BEFORE patching and stage output + expected patched hashes
    non_patched_sha_before: Dict[str, str] = {}
    patched_sha_expected: Dict[str, str] = {}
    used_offset_keys: set[str] = set()
    applied_offsets: Dict[str, float] = {}
    out_tensors: Dict[str, Tuple[str, Sequence[int], bytes]] = {}
    with open(src_path, "rb") as fh:
        for tname in sorted(tmeta.keys()):
            info = tmeta[tname]
            start, end = info["data_offsets"]
            if tname in target_to_overlay:
                okey, oarr = target_to_overlay[tname]
                val = oarr.astype(np.float32).reshape(tuple(info["shape"]))
                eff_offset, matched_off_keys, _used_auto = _resolve_norm_offset(
                    okey, tname, norm_weight_offset, per_key_offsets
                )
                used_offset_keys.update(matched_off_keys)
                if eff_offset != 0.0:
                    val = val + np.float32(eff_offset)
                if eff_offset != 0.0 or matched_off_keys:
                    applied_offsets[tname] = float(eff_offset)
                raw = encode_float_bytes(val, info["dtype"])
                patched_sha_expected[tname] = hashlib.sha256(raw).hexdigest()
                out_tensors[tname] = (info["dtype"], info["shape"], raw)
            else:
                fh.seek(data_start + start)
                raw = fh.read(end - start)
                non_patched_sha_before[tname] = hashlib.sha256(raw).hexdigest()
                out_tensors[tname] = (info["dtype"], info["shape"], raw)
    _assert_all_norm_offsets_matched(per_key_offsets, used_offset_keys, allow_partial=allow_partial)

    # Write atomically to temp file, re-parse and verify BOTH non-patched AND patched SHA-256 BEFORE publish
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{dst_path.name}.", suffix=".tmp", dir=str(dst_path.parent))
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        save_safetensors_raw(tmp_path, out_tensors, metadata=metadata)
        tmeta_after, _, data_start_after, _ = read_safetensors_header(tmp_path)
        if set(tmeta_after.keys()) != set(tmeta.keys()):
            raise RuntimeError("FATAL: Tensor key set changed during safetensors patch")
        with open(tmp_path, "rb") as fh_after:
            for tname, expected_sha in non_patched_sha_before.items():
                info_a = tmeta_after[tname]
                if info_a["dtype"] != tmeta[tname]["dtype"] or info_a["shape"] != tmeta[tname]["shape"]:
                    raise RuntimeError(f"FATAL: Unpatched tensor descriptor changed for {tname!r}")
                s_a, e_a = info_a["data_offsets"]
                actual_sha = _hash_file_slice(fh_after, data_start_after + s_a, e_a - s_a)
                if actual_sha != expected_sha:
                    raise RuntimeError(f"FATAL: Non-RMSNorm tensor {tname!r} SHA-256 mismatch after patch!")
            for tname, expected_sha in patched_sha_expected.items():
                info_a = tmeta_after[tname]
                if info_a["dtype"] != tmeta[tname]["dtype"] or info_a["shape"] != tmeta[tname]["shape"]:
                    raise RuntimeError(f"FATAL: Patched tensor descriptor changed for {tname!r}")
                s_a, e_a = info_a["data_offsets"]
                actual_sha = _hash_file_slice(fh_after, data_start_after + s_a, e_a - s_a)
                if actual_sha != expected_sha:
                    raise RuntimeError(f"FATAL: Patched RMSNorm tensor {tname!r} SHA-256 mismatch after write!")
        tmp_path.replace(dst_path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)

    return {
        "status": "ok",
        "format": "safetensors",
        "src": str(src_path),
        "dst": str(dst_path),
        "patched_count": len(target_to_overlay),
        "patched_tensors": sorted(target_to_overlay.keys()),
        "missing_overlay_keys": missing_keys,
        "unchanged_tensors_verified": len(non_patched_sha_before),
        "non_rmsnorm_bit_identical": True,
        "patched_payloads_verified": True,
        "norm_weight_offset": 0.0 if norm_weight_offset is None else float(norm_weight_offset),
        "norm_weight_offsets_applied": applied_offsets,
        "output_bytes": dst_path.stat().st_size,
        "dst_sha256": compute_file_sha256(dst_path),
    }


def patch_gguf_rmsnorm(
    src_path: Path,
    dst_path: Path,
    overlay_arrays: Dict[str, np.ndarray],
    *,
    custom_name_map: Optional[Dict[str, str]] = None,
    norm_weight_offset: Optional[float] = None,
    norm_weight_offsets: Optional[Dict[str, float]] = None,
    ignore_scale_mult: bool = False,
    allow_partial: bool = False,
    in_place: bool = False,
    force: bool = False,
) -> Dict[str, Any]:
    """Binary-safely patch `F32`/`F16`/`BF16` RMSNorm tensors in a GGUF file without touching quantized weights.

    Preserves the GGUF header, every tensor offset, file length, alignment padding, and every
    non-RMSNorm tensor byte 100% bit-for-bit (verified via per-tensor SHA-256 before publish).
    """
    if not src_path.is_file():
        raise FileNotFoundError(f"Source GGUF file not found: {src_path}")
    if norm_weight_offset is not None and (
        isinstance(norm_weight_offset, bool) or not math.isfinite(float(norm_weight_offset))
    ):
        raise ValueError(f"norm_weight_offset must be finite, got {norm_weight_offset!r}")
    per_key_offsets = _validate_norm_weight_offsets(norm_weight_offsets)
    same_target = _paths_collide(src_path, dst_path)
    if same_target and not in_place:
        raise ValueError("src and dst refer to the same file; pass --in-place to replace atomically")
    if not same_target and dst_path.exists() and not force:
        raise FileExistsError(
            f"Destination file already exists: {dst_path}; pass --force to overwrite"
        )

    norm_overlay = _prepare_rmsnorm_overlay_items(
        overlay_arrays, ignore_scale_mult=ignore_scale_mult
    )
    parsed = parse_gguf_tensors(src_path)
    tensors = parsed["tensors"]
    target_names = set(tensors.keys())
    if "general.architecture" in parsed["kv_map"]:
        arch_raw = parsed["kv_map"]["general.architecture"]
        if not isinstance(arch_raw, str):
            raise ValueError(
                f"Invalid non-string general.architecture metadata in GGUF: {arch_raw!r}"
            )
    else:
        arch_raw = None
    gguf_arch = arch_raw.strip().lower() if isinstance(arch_raw, str) else ""
    is_mixed_arch = gguf_arch in GGUF_ZERO_CENTERED_MIXED_ARCHES
    has_mixed_sig = any(_MIXED_ARCH_SIGNATURE_RE.search(n) for n in target_names)

    # Resolve and validate every target tensor BEFORE writing any bytes
    patches: Dict[str, Tuple[str, int, bytes]] = {}  # tname -> (okey, abs_start, payload_bytes)
    missing_keys: List[str] = []
    used_offset_keys: set[str] = set()
    applied_offsets: Dict[str, float] = {}
    any_auto_arch_offset = False
    for okey, oarr in norm_overlay.items():
        tname = map_overlay_key_to_gguf(okey, target_names, custom_name_map=custom_name_map)
        if tname is None:
            missing_keys.append(okey)
            continue
        if tname in patches:
            raise ValueError(
                f"Duplicate target mapping: both {patches[tname][0]!r} and {okey!r} map to {tname!r}"
            )
        tinfo = tensors[tname]
        ggml_type = tinfo["ggml_type"]
        if ggml_type not in GGML_FLOAT_TYPE_INFO:
            raise ValueError(
                f"Target GGUF tensor {tname!r} has non-float ggml_type={ggml_type} "
                "(only F32=0, F16=1, BF16=30 RMSNorm tensors may be patched)"
            )
        dtype_name, elem_bytes = GGML_FLOAT_TYPE_INFO[ggml_type]
        if is_moe_router_key(tname):
            raise ValueError(f"Target GGUF tensor {tname!r} is an MoE router tensor; refusing to patch")
        if is_excluded_multimodal_key(tname):
            raise ValueError(f"Target GGUF tensor {tname!r} is an excluded multimodal tensor; refusing to patch")
        if not is_rmsnorm_or_scalar_key(tname):
            raise ValueError(
                f"Target GGUF tensor {tname!r} is not an RMSNorm/layer-scalar tensor; refusing to patch"
            )
        dims = tinfo["dims"]
        _validate_hc_or_norm_shape(okey, oarr.shape, tname, dims, is_gguf=True)
        numel = _shape_numel(dims)
        expected_nbytes = numel * elem_bytes
        if expected_nbytes > tinfo["slot_bytes"]:
            raise ValueError(
                f"GGUF tensor {tname!r} requires {expected_nbytes} bytes, exceeding slot {tinfo['slot_bytes']} bytes"
            )
        val = oarr.astype(np.float32).reshape(-1)
        eff_offset, matched_off_keys, used_auto_arch = _resolve_norm_offset(
            okey,
            tname,
            norm_weight_offset,
            per_key_offsets,
            gguf_arch=gguf_arch,
            has_mixed_arch_signature=has_mixed_sig,
        )
        any_auto_arch_offset = any_auto_arch_offset or used_auto_arch
        used_offset_keys.update(matched_off_keys)
        if eff_offset != 0.0:
            val = val + np.float32(eff_offset)
        if eff_offset != 0.0 or is_mixed_arch or matched_off_keys:
            applied_offsets[tname] = float(eff_offset)
        payload = encode_float_bytes(val, dtype_name)
        if len(payload) != expected_nbytes:
            raise RuntimeError(f"Internal payload size mismatch for {tname!r}")
        patches[tname] = (okey, tinfo["abs_start"], payload)

    if missing_keys and not allow_partial:
        raise ValueError(
            f"{len(missing_keys)} overlay RMSNorm key(s) missing from GGUF {src_path.name} "
            f"(e.g. {missing_keys[0]!r}); pass --allow-partial or --name-map if expected"
        )
    if not patches:
        raise ValueError("Zero overlay RMSNorm tensors matched target GGUF file")
    _assert_all_norm_offsets_matched(per_key_offsets, used_offset_keys, allow_partial=allow_partial)

    # Compute per-tensor SHA-256 of EVERY non-patched tensor + expected SHA-256 of patched spans
    non_patched_sha_before: Dict[str, str] = {}
    patched_sha_expected: Dict[str, Tuple[int, str]] = {}
    with open(src_path, "rb") as fh:
        for t in parsed["ordered_tensors"]:
            if t["name"] not in patches:
                non_patched_sha_before[t["name"]] = _hash_file_slice(
                    fh, t["abs_start"], t["slot_bytes"]
                )
    for tname, (_okey, _abs_start, payload) in patches.items():
        patched_sha_expected[tname] = (len(payload), hashlib.sha256(payload).hexdigest())

    # Copy full file to atomic temp sibling, overwrite ONLY exact RMSNorm payload byte spans
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{dst_path.name}.", suffix=".tmp", dir=str(dst_path.parent))
    tmp_path = Path(tmp_name)
    try:
        with open(src_path, "rb") as fin, os.fdopen(fd, "wb") as fout:
            while True:
                chunk = fin.read(COPY_CHUNK_BYTES)
                if not chunk:
                    break
                fout.write(chunk)
            fout.flush()

        with open(tmp_path, "r+b") as fpatch:
            for tname, (_okey, abs_start, payload) in patches.items():
                fpatch.seek(abs_start)
                written = fpatch.write(payload)
                if written != len(payload):
                    raise RuntimeError(f"Short write patching GGUF tensor {tname!r}: {written} != {len(payload)}")
            fpatch.flush()
            os.fsync(fpatch.fileno())

        # Re-parse written GGUF and verify header + file size + non-RMSNorm AND patched tensor SHA-256!
        parsed_after = parse_gguf_tensors(tmp_path)
        if parsed_after["file_size"] != parsed["file_size"]:
            raise RuntimeError("FATAL: GGUF file size changed during RMSNorm patch")
        if parsed_after["header_sha256"] != parsed["header_sha256"]:
            raise RuntimeError("FATAL: GGUF header bytes changed during RMSNorm patch")
        with open(tmp_path, "rb") as fafter:
            for tname, expected_sha in non_patched_sha_before.items():
                t_a = parsed_after["tensors"][tname]
                actual_sha = _hash_file_slice(fafter, t_a["abs_start"], t_a["slot_bytes"])
                if actual_sha != expected_sha:
                    raise RuntimeError(
                        f"FATAL: Non-RMSNorm GGUF tensor {tname!r} SHA-256 mismatch after patch!"
                    )
            for tname, (payload_len, expected_sha) in patched_sha_expected.items():
                t_a = parsed_after["tensors"][tname]
                actual_sha = _hash_file_slice(fafter, t_a["abs_start"], payload_len)
                if actual_sha != expected_sha:
                    raise RuntimeError(
                        f"FATAL: Patched GGUF RMSNorm tensor {tname!r} SHA-256 mismatch after write!"
                    )

        tmp_path.replace(dst_path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)

    had_mindfall_stamp = "mindfall.canonical_tensor_sha256" in parsed["kv_map"]
    return {
        "status": "ok",
        "format": "gguf",
        "src": str(src_path),
        "dst": str(dst_path),
        "gguf_version": parsed["version"],
        "patched_count": len(patches),
        "patched_tensors": sorted(patches.keys()),
        "missing_overlay_keys": missing_keys,
        "unchanged_tensors_verified": len(non_patched_sha_before),
        "non_rmsnorm_bit_identical": True,
        "patched_payloads_verified": True,
        "header_bit_identical": True,
        "gguf_architecture": gguf_arch or None,
        "architecture_auto_offset_applied": any_auto_arch_offset,
        "norm_weight_offset": 0.0 if (norm_weight_offset is None and not is_mixed_arch) else norm_weight_offset,
        "norm_weight_offsets_applied": applied_offsets,
        "requires_restamp": had_mindfall_stamp,
        "output_bytes": dst_path.stat().st_size,
        "dst_sha256": compute_file_sha256(dst_path),
    }


def apply_rmsnorm_overlay(
    overlay_path: Path,
    src_path: Path,
    dst_path: Path,
    *,
    fmt: str = "auto",
    name_map_path: Optional[Path] = None,
    norm_weight_offset: Optional[float] = None,
    norm_weight_offsets_path: Optional[Path] = None,
    ignore_scale_mult: bool = False,
    allow_partial: bool = False,
    in_place: bool = False,
    force: bool = False,
) -> Dict[str, Any]:
    """Dispatch RMSNorm overlay patching to `.safetensors` or `.gguf` with fail-closed checks."""
    if fmt not in VALID_APPLY_FORMATS:
        raise ValueError(f"Unsupported format {fmt!r}; expected one of {VALID_APPLY_FORMATS}")
    if not src_path.is_file():
        raise FileNotFoundError(f"Source checkpoint not found: {src_path}")

    resolved_fmt = fmt
    if resolved_fmt == "auto":
        with open(src_path, "rb") as fh:
            magic = fh.read(4)
        if magic == GGUF_MAGIC or src_path.suffix.lower() == ".gguf":
            resolved_fmt = "gguf"
        elif src_path.suffix.lower() == ".safetensors":
            resolved_fmt = "safetensors"
        else:
            raise ValueError(
                f"Cannot auto-detect format for {src_path.name!r}; pass --format gguf or --format safetensors"
            )

    custom_name_map: Optional[Dict[str, str]] = None
    if name_map_path is not None:
        raw_map = _load_strict_json_object(name_map_path, "--name-map")
        if not all(isinstance(k, str) and isinstance(v, str) for k, v in raw_map.items()):
            raise ValueError("--name-map JSON must be an object mapping string keys to string tensor names")
        custom_name_map = raw_map

    per_key_offsets: Optional[Dict[str, float]] = None
    if norm_weight_offsets_path is not None:
        raw_off = _load_strict_json_object(norm_weight_offsets_path, "--norm-weight-offsets")
        per_key_offsets = _validate_norm_weight_offsets(raw_off, allow_none=False)

    overlay_arrays, _, _ = load_overlay_as_numpy(overlay_path)
    if resolved_fmt == "gguf":
        return patch_gguf_rmsnorm(
            src_path,
            dst_path,
            overlay_arrays,
            custom_name_map=custom_name_map,
            norm_weight_offset=norm_weight_offset,
            norm_weight_offsets=per_key_offsets,
            ignore_scale_mult=ignore_scale_mult,
            allow_partial=allow_partial,
            in_place=in_place,
            force=force,
        )
    return patch_safetensors_rmsnorm(
        src_path,
        dst_path,
        overlay_arrays,
        custom_name_map=custom_name_map,
        norm_weight_offset=norm_weight_offset,
        norm_weight_offsets=per_key_offsets,
        ignore_scale_mult=ignore_scale_mult,
        allow_partial=allow_partial,
        in_place=in_place,
        force=force,
    )


# ---------------------------------------------------------------------------
# Disjoint Calibration / Evaluation Corpus Loader & Anti-Leakage Guard
# ---------------------------------------------------------------------------


def _extract_record_text(rec: Dict[str, Any]) -> str:
    for key in ("text", "content", "prompt", "body"):
        val = rec.get(key)
        if isinstance(val, str) and val.strip():
            return val
    msgs = rec.get("messages")
    if isinstance(msgs, list) and msgs:
        parts: List[str] = []
        for m in msgs:
            if isinstance(m, dict) and isinstance(m.get("content"), str):
                parts.append(m["content"])
        joined = "\n".join(p for p in parts if p.strip())
        if joined:
            return joined
    raise ValueError(
        "JSONL record missing non-empty text field (expected one of: text, content, prompt, body, messages)"
    )


def _iter_jsonl_texts(path: Path) -> List[Tuple[str, str]]:
    """Return list of `(source_id, text)` from a `.jsonl` or `.jsonl.gz` file."""
    opener = gzip.open if path.suffix.lower() == ".gz" else open
    records: List[Tuple[str, str]] = []
    with opener(path, "rt", encoding="utf-8") as fh:
        for line_no, raw_line in enumerate(fh, start=1):
            line = raw_line.strip()
            if not line:
                continue
            obj = json.loads(line)
            if not isinstance(obj, dict):
                raise ValueError(f"{path}:{line_no}: expected JSON object per line")
            txt = _extract_record_text(obj)
            records.append((f"{path.resolve()}#L{line_no}", txt))
    return records


def collect_source_documents(
    *,
    jsonl_paths: Sequence[Path] = (),
    dir_paths: Sequence[Path] = (),
    extensions: Sequence[str] = DEFAULT_CODE_EXTENSIONS,
    min_chars: int = 64,
) -> Tuple[List[Path], List[Tuple[str, str]]]:
    """Deterministically collect canonical source file paths and `(doc_id, text)` documents."""
    ext_set = {e.lower() if e.startswith(".") else f".{e.lower()}" for e in extensions}
    files: List[Path] = []
    seen_resolved: set[Path] = set()
    docs: List[Tuple[str, str]] = []

    for jp in sorted(jsonl_paths, key=lambda p: str(p)):
        rp = jp.resolve()
        if not rp.is_file():
            raise FileNotFoundError(f"JSONL corpus file not found: {jp}")
        if rp not in seen_resolved:
            seen_resolved.add(rp)
            files.append(rp)
        for doc_id, txt in _iter_jsonl_texts(rp):
            if len(txt) >= min_chars:
                docs.append((doc_id, txt))

    for dp in sorted(dir_paths, key=lambda p: str(p)):
        root = dp.resolve()
        if not root.is_dir():
            raise FileNotFoundError(f"Corpus directory not found: {dp}")
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = sorted(d for d in dirnames if d not in IGNORED_DIR_NAMES)
            for fn in sorted(filenames):
                fp = Path(dirpath) / fn
                if fp.is_symlink():
                    continue
                if fp.suffix.lower() not in ext_set:
                    continue
                rp = fp.resolve()
                try:
                    rp.relative_to(root)
                except ValueError:
                    continue
                if rp in seen_resolved:
                    continue
                seen_resolved.add(rp)
                files.append(rp)
                try:
                    txt = rp.read_text(encoding="utf-8", errors="ignore")
                except OSError:
                    continue
                if len(txt) >= min_chars:
                    docs.append((str(rp), txt))

    return files, docs


def _hash_normalized_text(text: str) -> str:
    norm = re.sub(r"\s+", " ", text.strip())
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()


def _hash_token_sequence(seq: Sequence[int]) -> str:
    h = hashlib.sha256()
    h.update(struct.pack("<Q", len(seq)))
    for tok in seq:
        h.update(struct.pack("<q", int(tok)))
    return h.hexdigest()


def assert_disjoint_corpora(
    calib_files: Sequence[Path],
    eval_files: Sequence[Path],
    calib_docs: Sequence[Tuple[str, str]],
    eval_docs: Sequence[Tuple[str, str]],
    calib_seqs: Optional[Sequence[Sequence[int]]] = None,
    eval_seqs: Optional[Sequence[Sequence[int]]] = None,
) -> Dict[str, Any]:
    """Fail-closed anti-leakage guard enforcing file, document-content, and token-chunk disjointness."""
    calib_set = {p.resolve() for p in calib_files}
    eval_set = {p.resolve() for p in eval_files}
    file_overlap = sorted(str(p) for p in (calib_set & eval_set))
    if file_overlap:
        raise ValueError(
            f"Train/eval file overlap detected ({len(file_overlap)} file(s), e.g. {file_overlap[0]!r}). "
            "Calibration and evaluation splits must be strictly file-disjoint."
        )

    calib_doc_hashes = {_hash_normalized_text(txt): doc_id for doc_id, txt in calib_docs}
    eval_doc_overlap: List[str] = []
    for doc_id, txt in eval_docs:
        digest = _hash_normalized_text(txt)
        if digest in calib_doc_hashes:
            eval_doc_overlap.append(f"{doc_id} == {calib_doc_hashes[digest]}")
    if eval_doc_overlap:
        raise ValueError(
            f"Train/eval duplicate document content detected ({len(eval_doc_overlap)} overlap(s), "
            f"e.g. {eval_doc_overlap[0]!r})."
        )

    if calib_seqs is not None and eval_seqs is not None:
        c_seq_hashes = {_hash_token_sequence(s) for s in calib_seqs}
        e_seq_hashes = {_hash_token_sequence(s) for s in eval_seqs}
        seq_overlap = c_seq_hashes & e_seq_hashes
        if seq_overlap:
            raise ValueError(
                f"Train/eval tokenized chunk overlap detected ({len(seq_overlap)} duplicate chunk(s))."
            )

    return {
        "calib_files_scanned": len(calib_set),
        "eval_files_scanned": len(eval_set),
        "calib_docs": len(calib_docs),
        "eval_docs": len(eval_docs),
        "zero_overlap_verified": True,
    }


def chunk_documents_to_sequences(
    docs: Sequence[Tuple[str, str]],
    tokenizer: Any,
    *,
    seq_len: int,
    target_n: int,
) -> List[List[int]]:
    """Tokenize documents into deterministic fixed-length `[seq_len]` sequences."""
    if seq_len < 2:
        raise ValueError(f"seq_len must be >= 2, got {seq_len}")
    if target_n < 1:
        raise ValueError(f"target_n must be >= 1, got {target_n}")

    bos = getattr(tokenizer, "bos_token_id", None)
    chunks: List[List[int]] = []
    body_len = seq_len - 1 if bos is not None else seq_len

    for _doc_id, txt in docs:
        ids = tokenizer.encode(txt, add_special_tokens=False)
        if len(ids) < body_len:
            continue
        stride = max(body_len, body_len * 2)
        for start in range(0, len(ids) - body_len + 1, stride):
            seq = ([int(bos)] if bos is not None else []) + [int(x) for x in ids[start : start + body_len]]
            chunks.append(seq)
            if len(chunks) >= target_n * 3:
                break
        if len(chunks) >= target_n * 3:
            break

    # Fall back to single-stride packing if corpus was compact
    if len(chunks) < target_n:
        chunks = []
        for _doc_id, txt in docs:
            ids = tokenizer.encode(txt, add_special_tokens=False)
            if len(ids) < body_len:
                continue
            for start in range(0, len(ids) - body_len + 1, body_len):
                seq = ([int(bos)] if bos is not None else []) + [
                    int(x) for x in ids[start : start + body_len]
                ]
                chunks.append(seq)
                if len(chunks) >= target_n * 2:
                    break
            if len(chunks) >= target_n * 2:
                break

    if not chunks:
        raise ValueError(
            f"Corpus produced zero sequences of length {seq_len}; provide longer documents or smaller --seq-len"
        )

    if len(chunks) > target_n:
        step = len(chunks) / float(target_n)
        chunks = [chunks[int(i * step)] for i in range(target_n)]
    return chunks


# ---------------------------------------------------------------------------
# Lazy PyTorch Implementation (FrozenInt4Linear + Full-Vocab KL Polish)
# ---------------------------------------------------------------------------


def _build_torch_primitives():
    """Define PyTorch-backed classes lazily so module import works without `torch`."""
    torch = _require_torch()
    nn = torch.nn
    F = torch.nn.functional

    def resolve_torch_dtype(name: str):
        mapping = {
            "bf16": torch.bfloat16,
            "fp16": torch.float16,
            "fp32": torch.float32,
        }
        if name not in mapping:
            raise ValueError(f"Unsupported dtype {name!r}; expected one of {VALID_DTYPES}")
        return mapping[name]

    def pack_weight_int4_g32_torch(
        weight: "torch.Tensor", group_size: int = 32
    ) -> Tuple["torch.Tensor", "torch.Tensor"]:
        if group_size < 2 or group_size % 2 != 0:
            raise ValueError(f"group_size must be a positive even integer, got {group_size}")
        w = weight.detach().float()
        if w.ndim != 2:
            raise ValueError(f"Expected 2D weight [O, I], got shape {tuple(w.shape)}")
        out_f, in_f = w.shape
        if in_f % group_size != 0:
            raise ValueError(f"in_features={in_f} not divisible by group_size={group_size}")
        if not torch.isfinite(w).all():
            raise ValueError("Cannot quantize weight matrix containing non-finite values")
        wg = w.view(out_f, in_f // group_size, group_size)
        amax = wg.abs().amax(dim=-1)
        raw_s = torch.where(amax > 0.0, amax / 7.0, torch.ones_like(amax))
        s_f16 = raw_s.to(torch.float16)
        if not torch.isfinite(s_f16).all():
            raise ValueError("Base scale overflowed FP16 range during int4_g32 packing")
        s_eff = torch.where(s_f16.float() > 0.0, s_f16.float(), torch.ones_like(amax))
        q = torch.round(wg / s_eff.unsqueeze(-1)).clamp(-8.0, 7.0).to(torch.int8)
        q_flat = q.view(out_f, in_f)
        q_lo = (q_flat[:, 0::2].to(torch.uint8)) & 0x0F
        q_hi = ((q_flat[:, 1::2].to(torch.uint8)) & 0x0F) << 4
        q_packed = (q_lo | q_hi).contiguous()
        return q_packed, s_f16.contiguous()

    def pack_weight_int4_g32_3d_torch(
        weight: "torch.Tensor", group_size: int = 32, *, expert_chunk: int = 32
    ) -> Tuple["torch.Tensor", "torch.Tensor"]:
        """Pack `[E, O, I]` 3D MoE expert weights to canonical symmetric `int4_g32` chunked along dim 0."""
        if group_size < 2 or group_size % 2 != 0:
            raise ValueError(f"group_size must be a positive even integer, got {group_size}")
        if weight.ndim != 3:
            raise ValueError(f"Expected 3D expert weight [E, O, I], got shape {tuple(weight.shape)}")
        n_exp, out_f, in_f = (int(weight.shape[0]), int(weight.shape[1]), int(weight.shape[2]))
        if n_exp <= 0 or out_f <= 0 or in_f <= 0:
            raise ValueError(
                f"3D expert weight must have positive dimensions, got shape {tuple(weight.shape)}"
            )
        if in_f % group_size != 0:
            raise ValueError(f"in_features={in_f} not divisible by group_size={group_size}")
        w_det = weight.detach()
        q_packed = torch.empty((n_exp, out_f, in_f // 2), dtype=torch.uint8, device=w_det.device)
        s_f16 = torch.empty((n_exp, out_f, in_f // group_size), dtype=torch.float16, device=w_det.device)
        step = max(1, int(expert_chunk))
        for start in range(0, n_exp, step):
            end = min(start + step, n_exp)
            chunk = w_det[start:end].reshape((end - start) * out_f, in_f)
            qp_2d, sc_2d = pack_weight_int4_g32_torch(chunk, group_size=group_size)
            q_packed[start:end] = qp_2d.view(end - start, out_f, in_f // 2)
            s_f16[start:end] = sc_2d.view(end - start, out_f, in_f // group_size)
        return q_packed.contiguous(), s_f16.contiguous()

    def unpack_weight_base_nd_torch(
        q_packed: "torch.Tensor",
        base_scale_f16: "torch.Tensor",
        group_size: int,
        compute_dtype: "torch.dtype",
    ) -> "torch.Tensor":
        """Zero-borrow XOR-0x88 unpack for arbitrary leading dims `[..., O, I//2]` -> `[..., O, I]`."""
        if group_size < 2 or group_size % 2 != 0:
            raise ValueError(f"group_size must be a positive even integer, got {group_size}")
        if q_packed.dtype != torch.uint8:
            raise ValueError(f"q_packed must have dtype torch.uint8, got {q_packed.dtype}")
        if q_packed.ndim < 2:
            raise ValueError(f"q_packed must have ndim >= 2, got shape {tuple(q_packed.shape)}")
        lead = q_packed.shape[:-2]
        out_f, half_in = int(q_packed.shape[-2]), int(q_packed.shape[-1])
        in_f = half_in * 2
        if in_f % group_size != 0:
            raise ValueError(f"in_features={in_f} not divisible by group_size={group_size}")
        expected_scale_shape = (*lead, out_f, in_f // group_size)
        if tuple(base_scale_f16.shape) != expected_scale_shape:
            raise ValueError(
                f"base_scale_f16 shape mismatch: got {tuple(base_scale_f16.shape)}, "
                f"expected {expected_scale_shape}"
            )
        u = torch.bitwise_xor(q_packed, 0x88)
        lo = (u & 0x0F).to(compute_dtype) - 8.0
        hi = (u >> 4).to(compute_dtype) - 8.0
        q = torch.stack((lo, hi), dim=-1).view(*lead, out_f, in_f // group_size, group_size)
        return (q * base_scale_f16.to(compute_dtype).unsqueeze(-1)).view(*lead, out_f, in_f)

    def unpack_weight_base_torch(
        q_packed: "torch.Tensor",
        base_scale_f16: "torch.Tensor",
        group_size: int,
        compute_dtype: "torch.dtype",
    ) -> "torch.Tensor":
        return unpack_weight_base_nd_torch(q_packed, base_scale_f16, group_size, compute_dtype)

    class _FrozenInt4DequantFn(torch.autograd.Function):
        """Exact analytical forward/backward dequantization for arbitrary-rank frozen `int4_g32` slices."""

        @staticmethod
        def forward(
            ctx,
            scale_mult: "torch.Tensor",
            q_packed: "torch.Tensor",
            base_scale_f16: "torch.Tensor",
            group_size: int,
            overlay_gs: int,
            compute_dtype: "torch.dtype",
        ):
            w0 = unpack_weight_base_nd_torch(q_packed, base_scale_f16, group_size, compute_dtype)
            lead = w0.shape[:-2]
            out_f, in_f = int(w0.shape[-2]), int(w0.shape[-1])
            w = (
                w0.view(*lead, out_f, in_f // overlay_gs, overlay_gs)
                * scale_mult.to(compute_dtype).unsqueeze(-1)
            ).view(*lead, out_f, in_f)
            ctx.save_for_backward(scale_mult, q_packed, base_scale_f16)
            ctx.group_size = group_size
            ctx.overlay_gs = overlay_gs
            ctx.compute_dtype = compute_dtype
            return w

        @staticmethod
        def backward(ctx, grad_w: "torch.Tensor"):
            scale_mult, q_packed, base_scale_f16 = ctx.saved_tensors
            grad_sm = None
            if ctx.needs_input_grad[0]:
                acc_dtype = (
                    torch.float64
                    if (grad_w.dtype == torch.float64 or scale_mult.dtype == torch.float64)
                    else torch.float32
                )
                w0 = unpack_weight_base_nd_torch(q_packed, base_scale_f16, ctx.group_size, ctx.compute_dtype)
                lead = w0.shape[:-2]
                out_f, in_f = int(w0.shape[-2]), int(w0.shape[-1])
                grad_sm = (
                    (grad_w.to(acc_dtype) * w0.to(acc_dtype))
                    .view(*lead, out_f, in_f // ctx.overlay_gs, ctx.overlay_gs)
                    .sum(dim=-1)
                    .to(scale_mult.dtype)
                )
            return grad_sm, None, None, None, None, None

    class _FrozenInt4LinearFn(torch.autograd.Function):
        """Exact analytical forward/backward for y = x @ (W0 * repeat(scale_mult))^T + bias."""

        @staticmethod
        def forward(
            ctx,
            x: "torch.Tensor",
            scale_mult: "torch.Tensor",
            q_packed: "torch.Tensor",
            base_scale_f16: "torch.Tensor",
            bias: Optional["torch.Tensor"],
            group_size: int,
            overlay_gs: int,
            compute_dtype: "torch.dtype",
        ):
            x_c = x.to(compute_dtype) if x.dtype != compute_dtype else x
            w0 = unpack_weight_base_torch(q_packed, base_scale_f16, group_size, compute_dtype)
            out_f, in_f = w0.shape
            w = (
                w0.view(out_f, in_f // overlay_gs, overlay_gs)
                * scale_mult.to(compute_dtype).unsqueeze(-1)
            ).view(out_f, in_f)
            b = bias.to(compute_dtype) if bias is not None else None
            y = F.linear(x_c, w, b)
            ctx.save_for_backward(x_c, scale_mult, q_packed, base_scale_f16)
            ctx.group_size = group_size
            ctx.overlay_gs = overlay_gs
            ctx.compute_dtype = compute_dtype
            ctx.in_dtype = x.dtype
            return y

        @staticmethod
        def backward(ctx, grad_out: "torch.Tensor"):
            x_c, scale_mult, q_packed, base_scale_f16 = ctx.saved_tensors
            group_size = ctx.group_size
            overlay_gs = ctx.overlay_gs
            compute_dtype = ctx.compute_dtype
            go_c = grad_out.to(compute_dtype) if grad_out.dtype != compute_dtype else grad_out
            w0 = unpack_weight_base_torch(q_packed, base_scale_f16, group_size, compute_dtype)
            out_f, in_f = w0.shape
            w = (
                w0.view(out_f, in_f // overlay_gs, overlay_gs)
                * scale_mult.to(compute_dtype).unsqueeze(-1)
            ).view(out_f, in_f)

            grad_x = None
            if ctx.needs_input_grad[0]:
                grad_x = torch.matmul(go_c, w).to(ctx.in_dtype)

            grad_sm = None
            if ctx.needs_input_grad[1]:
                go_2d = go_c.reshape(-1, out_f)
                x_2d = x_c.reshape(-1, in_f)
                grad_w = torch.matmul(go_2d.t(), x_2d)
                grad_sm = (
                    (grad_w.float() * w0.float())
                    .view(out_f, in_f // overlay_gs, overlay_gs)
                    .sum(dim=-1)
                    .to(scale_mult.dtype)
                )

            return grad_x, grad_sm, None, None, None, None, None, None

    class FrozenInt4Linear(nn.Module):
        """100%-frozen canonical `int4_g32` linear layer with optional trainable super-block scale overlay."""

        def __init__(
            self,
            linear: "nn.Linear",
            *,
            group_size: int = 32,
            scale_block_size: int = 256,
            train_scales: bool = True,
            compute_dtype: Optional["torch.dtype"] = None,
        ):
            super().__init__()
            self.in_features = int(linear.in_features)
            self.out_features = int(linear.out_features)
            self.group_size = int(group_size)
            self.compute_dtype = compute_dtype if compute_dtype is not None else linear.weight.dtype

            gs = int(scale_block_size)
            if gs < self.group_size:
                gs = self.group_size
            while gs > self.group_size and self.in_features % gs != 0:
                gs = max(self.group_size, gs // 2)
            if self.in_features % gs != 0:
                gs = self.group_size
            self.scale_block_size = gs

            q_packed, base_scale_f16 = pack_weight_int4_g32_torch(
                linear.weight, group_size=self.group_size
            )
            self.register_buffer("q_packed", q_packed)
            self.register_buffer("base_scale_f16", base_scale_f16)
            if linear.bias is not None:
                self.register_buffer("bias", linear.bias.detach().clone())
            else:
                self.register_buffer("bias", None)
            self.train_scales = bool(train_scales)
            self.scale_mult = nn.Parameter(
                torch.ones(
                    self.out_features,
                    self.in_features // self.scale_block_size,
                    dtype=torch.float32,
                    device=q_packed.device,
                ),
                requires_grad=self.train_scales,
            )

        def _apply(self, fn, recurse: bool = True):
            # Delegate non-dtype transforms (e.g. `share_memory()`, `to_empty()`, device moves with
            # `non_blocking=True`, custom `fn`) directly to `super()._apply`; intercept dtype casts
            # so `q_packed` (uint8), `base_scale_f16` (fp16), and `scale_mult` (fp32) stay immutable.
            dev = self.q_packed.device
            p32 = fn(torch.empty(0, dtype=torch.float32, device=dev))
            p16 = fn(torch.empty(0, dtype=torch.float16, device=dev))
            if p32.dtype == torch.float32 and p16.dtype == torch.float16:
                return super()._apply(fn, recurse=recurse)
            if p32.is_floating_point():
                self.compute_dtype = p32.dtype
            if self.bias is not None:
                self._buffers["bias"] = fn(self.bias)
            target_dev = p32.device
            if target_dev != dev:
                self._buffers["q_packed"] = self.q_packed.to(device=target_dev)
                self._buffers["base_scale_f16"] = self.base_scale_f16.to(device=target_dev)
                with torch.no_grad():
                    self.scale_mult.data = self.scale_mult.data.to(device=target_dev)
                    if self.scale_mult._grad is not None:
                        self.scale_mult._grad.data = self.scale_mult._grad.data.to(device=target_dev)
            return self

        def reset_scales(self) -> None:
            with torch.no_grad():
                self.scale_mult.fill_(1.0)

        def forward(self, x: "torch.Tensor") -> "torch.Tensor":
            return _FrozenInt4LinearFn.apply(
                x,
                self.scale_mult,
                self.q_packed,
                self.base_scale_f16,
                self.bias,
                self.group_size,
                self.scale_block_size,
                self.compute_dtype,
            )

    class FrozenInt4Expert3D(nn.Module):
        """100%-frozen canonical `int4_g32` stacked 3D MoE expert parameter `[E, O, I]` with lazy active-expert unpack.

        Replaces 3D `nn.Parameter` attributes (e.g. Gemma-4 / Qwen4 `experts.gate_up_proj` and
        `experts.down_proj`) directly on the parent experts module. Indexing `experts.gate_up_proj[idx]`
        unpacks ONLY the selected distinct expert slice(s) on the fly via `_FrozenInt4DequantFn` with
        exact analytical backward gradients routed back into `self.scale_mult`.
        """

        def __init__(
            self,
            weight_3d: "torch.Tensor",
            *,
            group_size: int = 32,
            scale_block_size: int = 256,
            train_scales: bool = True,
            compute_dtype: Optional["torch.dtype"] = None,
        ):
            super().__init__()
            if weight_3d.ndim != 3:
                raise ValueError(f"Expected 3D expert tensor [E, O, I], got shape {tuple(weight_3d.shape)}")
            self.num_experts = int(weight_3d.shape[0])
            self.out_features = int(weight_3d.shape[1])
            self.in_features = int(weight_3d.shape[2])
            self.group_size = int(group_size)
            self.compute_dtype = compute_dtype if compute_dtype is not None else weight_3d.dtype

            gs = int(scale_block_size)
            if gs < self.group_size:
                gs = self.group_size
            while gs > self.group_size and self.in_features % gs != 0:
                gs = max(self.group_size, gs // 2)
            if self.in_features % gs != 0:
                gs = self.group_size
            self.scale_block_size = gs

            q_packed, base_scale_f16 = pack_weight_int4_g32_3d_torch(
                weight_3d, group_size=self.group_size
            )
            self.register_buffer("q_packed", q_packed)
            self.register_buffer("base_scale_f16", base_scale_f16)
            self.train_scales = bool(train_scales)
            self.scale_mult = nn.Parameter(
                torch.ones(
                    self.num_experts,
                    self.out_features,
                    self.in_features // self.scale_block_size,
                    dtype=torch.float32,
                    device=q_packed.device,
                ),
                requires_grad=self.train_scales,
            )

        def _apply(self, fn, recurse: bool = True):
            # Delegate non-dtype transforms (`share_memory()`, `to_empty()`, `non_blocking=True`,
            # custom `fn`) to `super()._apply`; intercept dtype casts so frozen dtypes remain intact.
            dev = self.q_packed.device
            p32 = fn(torch.empty(0, dtype=torch.float32, device=dev))
            p16 = fn(torch.empty(0, dtype=torch.float16, device=dev))
            if p32.dtype == torch.float32 and p16.dtype == torch.float16:
                return super()._apply(fn, recurse=recurse)
            if p32.is_floating_point():
                self.compute_dtype = p32.dtype
            target_dev = p32.device
            if target_dev != dev:
                self._buffers["q_packed"] = self.q_packed.to(device=target_dev)
                self._buffers["base_scale_f16"] = self.base_scale_f16.to(device=target_dev)
                with torch.no_grad():
                    self.scale_mult.data = self.scale_mult.data.to(device=target_dev)
                    if self.scale_mult._grad is not None:
                        self.scale_mult._grad.data = self.scale_mult._grad.data.to(device=target_dev)
            return self

        @property
        def shape(self) -> "torch.Size":
            return torch.Size((self.num_experts, self.out_features, self.in_features))

        @property
        def ndim(self) -> int:
            return 3

        def dim(self) -> int:
            return 3

        def size(self, dim: Optional[int] = None):
            return self.shape if dim is None else self.shape[dim]

        def __len__(self) -> int:
            return self.num_experts

        def numel(self) -> int:
            return self.num_experts * self.out_features * self.in_features

        @property
        def dtype(self) -> "torch.dtype":
            return self.compute_dtype

        @property
        def device(self) -> "torch.device":
            return self.q_packed.device

        @property
        def requires_grad(self) -> bool:
            return bool(self.scale_mult.requires_grad)

        def reset_scales(self) -> None:
            with torch.no_grad():
                self.scale_mult.fill_(1.0)

        def _dequant_dim0_direct(self, idx0) -> "torch.Tensor":
            sm_slice = self.scale_mult[idx0]
            qp_slice = self.q_packed[idx0]
            bs_slice = self.base_scale_f16[idx0]
            return _FrozenInt4DequantFn.apply(
                sm_slice,
                qp_slice,
                bs_slice,
                self.group_size,
                self.scale_block_size,
                self.compute_dtype,
            )

        _VALID_INT_INDEX_DTYPES = (torch.int32, torch.int64)

        def _dequant_dim0_dedup(
            self,
            idx_t: "torch.Tensor",
            *,
            allow_bool: bool = True,
            allow_negative: bool = True,
        ) -> Tuple["torch.Tensor", "torch.Tensor"]:
            """Deduplicate integer expert indices along dim 0 so each active expert is unpacked once."""
            dev = self.q_packed.device
            if idx_t.device != dev:
                idx_t = idx_t.to(device=dev)
            if idx_t.dtype in (torch.bool, torch.uint8):
                if not allow_bool:
                    raise RuntimeError(
                        f"index_select(): Expected integer dtype (int32/int64) for index, got {idx_t.dtype}"
                    )
                mask = idx_t.to(torch.bool)
                if mask.ndim != 1 or mask.shape[0] != self.num_experts:
                    raise IndexError(
                        f"Boolean mask along dim 0 must have shape ({self.num_experts},), got {tuple(mask.shape)}"
                    )
                nz = torch.nonzero(mask, as_tuple=False).squeeze(-1)
                w_uniq = self._dequant_dim0_direct(nz)
                inv = torch.arange(nz.numel(), device=dev, dtype=torch.long)
                return w_uniq, inv
            if idx_t.dtype not in self._VALID_INT_INDEX_DTYPES:
                raise IndexError(
                    f"tensors used as indices must be int32 or int64 tensors, got {idx_t.dtype}"
                )
            idx_long = idx_t.long()
            if idx_long.numel() > 0:
                if not allow_negative:
                    if bool((idx_long < 0).any()) or bool((idx_long >= self.num_experts).any()):
                        raise IndexError(
                            f"index out of range in index_select for num_experts={self.num_experts}"
                        )
                    norm = idx_long
                else:
                    if bool((idx_long < -self.num_experts).any()) or bool((idx_long >= self.num_experts).any()):
                        raise IndexError(
                            f"Expert index out of range for num_experts={self.num_experts}"
                        )
                    norm = torch.where(idx_long < 0, idx_long + self.num_experts, idx_long)
            else:
                norm = idx_long
            uniq, inv = torch.unique(norm, return_inverse=True)
            w_uniq = self._dequant_dim0_direct(uniq)
            return w_uniq, inv

        def _to_index_tensor(self, obj) -> "torch.Tensor":
            if isinstance(obj, torch.Tensor):
                return obj
            if isinstance(obj, (list, tuple)) and len(obj) == 0:
                return torch.empty((0,), dtype=torch.long, device=self.q_packed.device)
            return torch.as_tensor(obj, device=self.q_packed.device)

        def _dequant_dim0(self, idx0) -> "torch.Tensor":
            if isinstance(idx0, (torch.Tensor, list, tuple, np.ndarray)):
                t = self._to_index_tensor(idx0)
                if t.dtype in (torch.bool, torch.uint8):
                    mask = t.to(torch.bool)
                    if mask.ndim != 1:
                        return self.dequantize_full()[mask]
                    return self._dequant_dim0_direct(mask)
                if t.dtype not in self._VALID_INT_INDEX_DTYPES:
                    raise IndexError(
                        f"tensors used as indices must be int32, int64, uint8, or bool tensors, got {t.dtype}"
                    )
                if t.ndim == 0 or t.numel() <= 1:
                    return self._dequant_dim0_direct(t.long())
                w_uniq, inv = self._dequant_dim0_dedup(t)
                return w_uniq[inv]
            return self._dequant_dim0_direct(idx0)

        def dequantize_full(self) -> "torch.Tensor":
            return _FrozenInt4DequantFn.apply(
                self.scale_mult,
                self.q_packed,
                self.base_scale_f16,
                self.group_size,
                self.scale_block_size,
                self.compute_dtype,
            )

        def __getitem__(self, idx) -> "torch.Tensor":
            if isinstance(idx, tuple):
                if len(idx) == 0:
                    return self.dequantize_full()
                first, rest = idx[0], idx[1:]
                if first is Ellipsis or first is None or isinstance(first, bool):
                    return self.dequantize_full()[idx]
                if len(rest) == 0:
                    return self._dequant_dim0(first)
                if isinstance(first, (int, np.integer)):
                    return self._dequant_dim0_direct(first)[rest]
                if isinstance(first, torch.Tensor) and first.ndim == 0 and first.dtype not in (torch.bool, torch.uint8):
                    if first.dtype not in self._VALID_INT_INDEX_DTYPES:
                        raise IndexError(
                            f"tensors used as indices must be long, int, byte or bool tensors, got {first.dtype}"
                        )
                    return self._dequant_dim0_direct(first.long())[rest]
                if isinstance(first, slice):
                    return self._dequant_dim0_direct(first)[(slice(None),) + rest]
                if isinstance(first, (torch.Tensor, list, tuple, np.ndarray)):
                    first_t = self._to_index_tensor(first)
                    if first_t.dtype in (torch.bool, torch.uint8) and first_t.ndim != 1:
                        return self.dequantize_full()[(first_t.to(torch.bool),) + rest]
                    w_uniq, inv = self._dequant_dim0_dedup(first_t)
                    return w_uniq[(inv,) + rest]
                return self.dequantize_full()[idx]
            if idx is Ellipsis or idx is None or isinstance(idx, bool):
                return self.dequantize_full()[idx]
            return self._dequant_dim0(idx)

        def detach(self) -> "torch.Tensor":
            return self.dequantize_full().detach()

        def contiguous(self) -> "torch.Tensor":
            return self.dequantize_full().contiguous()

        def t(self) -> "torch.Tensor":
            return self.dequantize_full().t()

        @property
        def T(self) -> "torch.Tensor":
            return self.dequantize_full().permute(2, 1, 0)

        @property
        def mT(self) -> "torch.Tensor":
            return self.dequantize_full().transpose(-2, -1)

        def transpose(self, dim0: int, dim1: int) -> "torch.Tensor":
            return self.dequantize_full().transpose(dim0, dim1)

        def chunk(self, chunks: int, dim: int = 0):
            return self.dequantize_full().chunk(chunks, dim=dim)

        def view(self, *shape):
            return self.dequantize_full().view(*shape)

        def reshape(self, *shape):
            return self.dequantize_full().reshape(*shape)

        def unbind(self, dim: int = 0):
            return self.dequantize_full().unbind(dim=dim)

        @classmethod
        def __torch_function__(cls, func, types, args=(), kwargs=None):
            kw = kwargs or {}
            # Lazy fast path for `torch.index_select(experts, dim=0, index=ids)` (positional or keyword-only)
            if func is torch.index_select:
                target = args[0] if len(args) >= 1 else kw.get("input")
                dim_val = args[1] if len(args) >= 2 else kw.get("dim")
                idx_val = args[2] if len(args) >= 3 else kw.get("index")
                out_kw = kw.get("out")
                if (
                    isinstance(target, cls)
                    and out_kw is None
                    and isinstance(dim_val, (int, np.integer))
                    and not isinstance(dim_val, bool)
                    and int(dim_val) in (0, -3)
                    and isinstance(idx_val, torch.Tensor)
                ):
                    if idx_val.dtype not in (torch.int32, torch.int64):
                        raise RuntimeError(
                            f"index_select(): Expected dtype int32 or int64 for index, got {idx_val.dtype}"
                        )
                    if idx_val.ndim > 1:
                        raise IndexError("index_select(): Index is supposed to be a vector")
                    if idx_val.ndim == 0:
                        iv = int(idx_val.item())
                        if iv < 0 or iv >= target.num_experts:
                            raise IndexError(
                                f"index out of range in index_select for num_experts={target.num_experts}"
                            )
                        return target._dequant_dim0_direct(idx_val.long()).unsqueeze(0)
                    w_uniq, inv = target._dequant_dim0_dedup(
                        idx_val, allow_bool=False, allow_negative=False
                    )
                    return w_uniq[inv]

            def _unwrap(obj):
                if isinstance(obj, cls):
                    return obj.dequantize_full()
                if isinstance(obj, tuple):
                    return tuple(_unwrap(x) for x in obj)
                if isinstance(obj, list):
                    return [_unwrap(x) for x in obj]
                if isinstance(obj, dict):
                    return {k: _unwrap(v) for k, v in obj.items()}
                return obj

            new_args = _unwrap(args)
            new_kwargs = _unwrap(kw)
            return func(*new_args, **new_kwargs)

    class CpuOffloadEmbedding(nn.Module):
        """Keeps large per-layer embedding tables (e.g. Bolt-E4B 5.64 GB / Qwen4 41 GB PLE) pinned on CPU RAM."""

        def __init__(self, orig_embed: "nn.Module"):
            super().__init__()
            self.orig = orig_embed.to("cpu")
            for p in self.orig.parameters():
                p.requires_grad_(False)

        @property
        def weight(self):
            return getattr(self.orig, "weight", None)

        def _apply(self, fn, recurse: bool = True):
            # Never allow parent `model.to(device=cuda)` calls to pull `self.orig` onto GPU.
            return self

        def forward(self, *args, **kwargs):
            def _find_dev(obj):
                if isinstance(obj, torch.Tensor):
                    return obj.device
                if isinstance(obj, (tuple, list)):
                    for x in obj:
                        d = _find_dev(x)
                        if d is not None:
                            return d
                if isinstance(obj, dict):
                    for v in obj.values():
                        d = _find_dev(v)
                        if d is not None:
                            return d
                return None

            def _move(obj, dev, non_blocking: bool = False):
                if isinstance(obj, torch.Tensor):
                    return obj.to(device=dev, non_blocking=non_blocking)
                if isinstance(obj, tuple):
                    return tuple(_move(x, dev, non_blocking) for x in obj)
                if isinstance(obj, list):
                    return [_move(x, dev, non_blocking) for x in obj]
                if isinstance(obj, dict):
                    return {k: _move(v, dev, non_blocking) for k, v in obj.items()}
                return obj

            target_dev = _find_dev(args) or _find_dev(kwargs)
            cpu_dev = torch.device("cpu")
            out_cpu = self.orig(*_move(args, cpu_dev), **_move(kwargs, cpu_dev))
            if target_dev is not None and target_dev.type != "cpu":
                return _move(out_cpu, target_dev, non_blocking=(target_dev.type == "cuda"))
            return out_cpu

    def _offload_large_ple_embeddings(model: "nn.Module", device: str) -> List[str]:
        """Pin unshared large per-layer embedding modules (`embed_tokens_per_layer`, Qwen4 `ple_embedding`) on CPU RAM."""
        if not device.startswith("cuda"):
            return []

        # Count module & parameter object references across the entire model so shared/tied
        # weights (e.g. tied with `embed_tokens`/`lm_head`) are NEVER offloaded inconsistently.
        mod_ref_counts: Dict[int, int] = {}
        param_ref_counts: Dict[int, int] = {}

        def _count_refs(mod: "nn.Module") -> None:
            mod_ref_counts[id(mod)] = mod_ref_counts.get(id(mod), 0) + 1
            for p in mod._parameters.values():
                if p is not None:
                    param_ref_counts[id(p)] = param_ref_counts.get(id(p), 0) + 1
            for child in mod._modules.values():
                if child is not None:
                    _count_refs(child)

        _count_refs(model)

        def _is_unshared_subtree(cand: "nn.Module") -> bool:
            if mod_ref_counts.get(id(cand), 0) > 1:
                return False
            sub_param_counts: Dict[int, int] = {}
            for m in cand.modules():
                if m is not cand and mod_ref_counts.get(id(m), 0) > 1:
                    return False
                for p in m._parameters.values():
                    if p is not None:
                        sub_param_counts[id(p)] = sub_param_counts.get(id(p), 0) + 1
            for pid, local_cnt in sub_param_counts.items():
                if param_ref_counts.get(pid, 0) > local_cnt:
                    return False
            return True

        offloaded: List[str] = []
        target_embed_names = {
            "embed_tokens_per_layer",
            "per_layer_token_embd",
            "ple_embed_tokens",
        }

        def _walk(parent: "nn.Module", prefix: str = "") -> None:
            for name, child in list(parent.named_children()):
                full = f"{prefix}.{name}" if prefix else name
                if isinstance(child, CpuOffloadEmbedding) or is_excluded_multimodal_key(full):
                    continue
                is_named_embed = name in target_embed_names and isinstance(child, nn.Embedding)
                is_qwen4_ple_emb = name == "ple_embedding" and (
                    ".ple." in full.lower() or full.lower().startswith("ple.")
                )
                is_large_ple_embed = (
                    isinstance(child, nn.Embedding)
                    and ("per_layer" in full.lower() or ".ple." in full.lower() or full.lower().startswith("ple."))
                    and child.weight.numel() >= 256_000_000
                )
                if is_named_embed or is_qwen4_ple_emb or is_large_ple_embed:
                    if _is_unshared_subtree(child):
                        setattr(parent, name, CpuOffloadEmbedding(child))
                        offloaded.append(full)
                else:
                    _walk(child, full)

        _walk(model)
        return offloaded

    def _wrap_fp32_norm_modules(
        model: "nn.Module", norm_param_names: set[str]
    ) -> List[Tuple["nn.Module", Any]]:
        """Ensure FP32 norm modules accept BF16/FP16 activations (including gated norms) and return primary input dtype."""
        patched: List[Tuple["nn.Module", Any]] = []
        target_mod_names = {
            pname.rsplit(".", 1)[0] for pname in norm_param_names if pname.endswith(".weight") and "." in pname
        }
        for mod_name, mod in model.named_modules():
            if mod_name not in target_mod_names:
                continue
            orig_fwd = mod.forward
            try:
                fwd_sig: Optional[inspect.Signature] = inspect.signature(orig_fwd)
            except (TypeError, ValueError):
                fwd_sig = None

            def _make_wrapped(fn, sig):
                preferred_kw_names = ("hidden_states", "x", "input", "inputs")

                def _first_fp_dtype(obj):
                    if isinstance(obj, torch.Tensor) and obj.is_floating_point():
                        return obj.dtype
                    if isinstance(obj, (tuple, list)):
                        for item in obj:
                            dt = _first_fp_dtype(item)
                            if dt is not None:
                                return dt
                    if isinstance(obj, dict):
                        for pk in preferred_kw_names:
                            if pk in obj:
                                dt = _first_fp_dtype(obj[pk])
                                if dt is not None:
                                    return dt
                        for val in obj.values():
                            dt = _first_fp_dtype(val)
                            if dt is not None:
                                return dt
                    return None

                def _cast_fp(v):
                    if isinstance(v, torch.Tensor) and v.is_floating_point() and v.dtype != torch.float32:
                        return v.float()
                    if isinstance(v, tuple):
                        return tuple(_cast_fp(x) for x in v)
                    if isinstance(v, list):
                        return [_cast_fp(x) for x in v]
                    if isinstance(v, dict):
                        return {k: _cast_fp(val) for k, val in v.items()}
                    return v

                def _cast_out(v, target_dt):
                    if isinstance(v, torch.Tensor) and v.is_floating_point() and v.dtype != target_dt:
                        return v.to(target_dt)
                    if isinstance(v, tuple):
                        return tuple(_cast_out(x, target_dt) for x in v)
                    if isinstance(v, list):
                        return [_cast_out(x, target_dt) for x in v]
                    return v

                def _wrapped(*args, **kwargs):
                    in_dtype = None
                    if sig is not None:
                        try:
                            bound = sig.bind(*args, **kwargs)
                            # 1. Check explicitly named primary activation parameters first
                            for pk in preferred_kw_names:
                                p_spec = sig.parameters.get(pk)
                                if (
                                    p_spec is not None
                                    and p_spec.kind not in (
                                        inspect.Parameter.VAR_POSITIONAL,
                                        inspect.Parameter.VAR_KEYWORD,
                                    )
                                    and pk in bound.arguments
                                ):
                                    in_dtype = _first_fp_dtype(bound.arguments[pk])
                                    if in_dtype is not None:
                                        break
                            # 2. For variadic signatures, check preferred names in VAR_KEYWORD before VAR_POSITIONAL
                            if in_dtype is None:
                                for pname, p_spec in sig.parameters.items():
                                    if p_spec.kind == inspect.Parameter.VAR_KEYWORD and pname in bound.arguments:
                                        kw_map = bound.arguments[pname]
                                        if isinstance(kw_map, dict):
                                            for pk in preferred_kw_names:
                                                if pk in kw_map:
                                                    in_dtype = _first_fp_dtype(kw_map[pk])
                                                    if in_dtype is not None:
                                                        break
                                    if in_dtype is not None:
                                        break
                            # 3. Fallback to bound argument order (positional / VAR_POSITIONAL / remaining)
                            if in_dtype is None:
                                for v in bound.arguments.values():
                                    in_dtype = _first_fp_dtype(v)
                                    if in_dtype is not None:
                                        break
                        except TypeError:
                            pass
                    if in_dtype is None:
                        for pk in preferred_kw_names:
                            if pk in kwargs:
                                in_dtype = _first_fp_dtype(kwargs[pk])
                                if in_dtype is not None:
                                    break
                    if in_dtype is None:
                        in_dtype = _first_fp_dtype(args)
                    if in_dtype is None:
                        in_dtype = _first_fp_dtype(kwargs)
                    c_args = tuple(_cast_fp(a) for a in args)
                    c_kwargs = {k: _cast_fp(v) for k, v in kwargs.items()}
                    out = fn(*c_args, **c_kwargs)
                    if in_dtype is not None:
                        return _cast_out(out, in_dtype)
                    return out

                return _wrapped

            mod.forward = _make_wrapped(orig_fwd, fwd_sig)
            patched.append((mod, orig_fwd))
        return patched

    def quantize_model_linears_in_place(
        model: "nn.Module",
        *,
        group_size: int = 32,
        scale_block_size: int = 256,
        train_scales: bool = True,
        compute_dtype: Optional["torch.dtype"] = None,
    ) -> Dict[str, Any]:
        """Replace Transformer `nn.Linear` projections and stacked 3D MoE expert weights with frozen `int4_g32`.

        Strictly excludes `lm_head`, multimodal towers (`vision_tower`/`audio_tower`/`multi_modal_projector`),
        and MoE routers (`*.router*`, `*.mlp.gate`, `*.shared_expert_gate`).
        """
        if group_size < 2 or group_size % 2 != 0:
            raise ValueError(f"group_size must be a positive even integer, got {group_size}")
        if scale_block_size < group_size or scale_block_size % group_size != 0:
            raise ValueError(
                f"scale_block_size ({scale_block_size}) must be >= group_size ({group_size}) "
                f"and an exact multiple of group_size"
            )
        replaced = 0
        replaced_3d = 0
        total_expert_matrices = 0
        total_weights = 0
        total_packed_bytes = 0
        total_base_scale_bytes = 0
        total_overlay_scale_params = 0
        skipped_layers: List[str] = []
        skipped_3d: List[str] = []
        excluded_router_layers: List[str] = []
        layer_scale_block_sizes: Dict[str, int] = {}
        fallback_layers = 0

        def _replace(parent: "nn.Module", prefix: str = "") -> None:
            nonlocal replaced, replaced_3d, total_expert_matrices, total_weights
            nonlocal total_packed_bytes, total_base_scale_bytes, total_overlay_scale_params, fallback_layers

            # 1. Quantize eligible 3D MoE expert parameter tensors attached directly to `parent`
            if not isinstance(parent, (nn.Conv1d, nn.Conv2d, nn.Conv3d, nn.Embedding, FrozenInt4Linear, FrozenInt4Expert3D)):
                for pname, param in list(parent._parameters.items()):
                    if param is None or param.ndim != 3:
                        continue
                    full_p = f"{prefix}.{pname}" if prefix else pname
                    if is_excluded_multimodal_key(full_p):
                        continue
                    if is_moe_router_key(full_p):
                        excluded_router_layers.append(full_p)
                        continue
                    if not is_moe_expert_3d_param_key(full_p):
                        continue
                    in_f = int(param.shape[-1])
                    if in_f % group_size != 0:
                        skipped_3d.append(f"{full_p}(shape={list(param.shape)})")
                        continue
                    qmod3d = FrozenInt4Expert3D(
                        param,
                        group_size=group_size,
                        scale_block_size=scale_block_size,
                        train_scales=train_scales,
                        compute_dtype=compute_dtype,
                    )
                    delattr(parent, pname)
                    setattr(parent, pname, qmod3d)
                    replaced_3d += 1
                    total_expert_matrices += qmod3d.num_experts
                    total_weights += qmod3d.numel()
                    total_packed_bytes += qmod3d.q_packed.numel()
                    total_base_scale_bytes += qmod3d.base_scale_f16.numel() * 2
                    total_overlay_scale_params += qmod3d.scale_mult.numel()
                    layer_scale_block_sizes[full_p] = qmod3d.scale_block_size
                    if qmod3d.scale_block_size != scale_block_size:
                        fallback_layers += 1

            # 2. Traverse child modules for 2D `nn.Linear` projections and deeper MoE submodules
            for name, child in list(parent.named_children()):
                if isinstance(child, (FrozenInt4Linear, FrozenInt4Expert3D, CpuOffloadEmbedding)):
                    continue
                full = f"{prefix}.{name}" if prefix else name
                if full == "lm_head" or full.endswith(".lm_head") or is_excluded_multimodal_key(full):
                    continue
                if is_moe_router_key(full):
                    if isinstance(child, nn.Linear):
                        excluded_router_layers.append(full)
                    else:
                        sub_linears = [
                            f"{full}.{sub_n}" if sub_n else full
                            for sub_n, sub_m in child.named_modules()
                            if isinstance(sub_m, nn.Linear)
                        ]
                        excluded_router_layers.extend(sub_linears or [full])
                    continue
                if isinstance(child, nn.Linear):
                    if child.in_features % group_size != 0:
                        skipped_layers.append(f"{full}(in={child.in_features})")
                        continue
                    qmod = FrozenInt4Linear(
                        child,
                        group_size=group_size,
                        scale_block_size=scale_block_size,
                        train_scales=train_scales,
                        compute_dtype=compute_dtype,
                    )
                    setattr(parent, name, qmod)
                    replaced += 1
                    total_weights += child.in_features * child.out_features
                    total_packed_bytes += qmod.q_packed.numel()
                    total_base_scale_bytes += qmod.base_scale_f16.numel() * 2
                    total_overlay_scale_params += qmod.scale_mult.numel()
                    layer_scale_block_sizes[full] = qmod.scale_block_size
                    if qmod.scale_block_size != scale_block_size:
                        fallback_layers += 1
                else:
                    _replace(child, full)

        _replace(model)
        if replaced == 0 and replaced_3d == 0:
            raise RuntimeError(
                f"No linear or 3D MoE expert layers were quantized "
                f"(group_size={group_size}, skipped_2d={skipped_layers}, skipped_3d={skipped_3d})"
            )
        return {
            "linear_layers_quantized": replaced,
            "expert_3d_tensors_quantized": replaced_3d,
            "expert_3d_matrices_quantized": total_expert_matrices,
            "excluded_router_layers": sorted(set(excluded_router_layers)),
            "skipped_linear_layers": skipped_layers,
            "skipped_expert_3d_tensors": skipped_3d,
            "quantized_weight_params": total_weights,
            "frozen_int4_code_bytes": total_packed_bytes,
            "frozen_base_scale_bytes": total_base_scale_bytes,
            "overlay_scale_params": total_overlay_scale_params,
            "requested_scale_block_size": scale_block_size,
            "scale_block_size_fallbacks": fallback_layers,
            "layer_scale_block_sizes": layer_scale_block_sizes,
        }

    def hash_model_int4_bitstream(model: "nn.Module") -> str:
        packed: Dict[str, np.ndarray] = {}
        for name, mod in model.named_modules():
            if isinstance(mod, (FrozenInt4Linear, FrozenInt4Expert3D)):
                packed[name] = mod.q_packed.detach().cpu().numpy()
        return compute_int4_bitstream_sha256(packed)

    def hash_model_base_scales(model: "nn.Module") -> str:
        scales: Dict[str, np.ndarray] = {}
        for name, mod in model.named_modules():
            if isinstance(mod, (FrozenInt4Linear, FrozenInt4Expert3D)):
                scales[name] = mod.base_scale_f16.detach().cpu().numpy()
        return compute_base_scale_sha256(scales)

    def collect_rmsnorm_param_names(model: "nn.Module") -> List[str]:
        """Collect all trainable RMSNorm/LayerNorm weight and `layer_scalar` parameter names."""
        names: List[str] = []
        for pname, _p in model.named_parameters():
            if is_scale_mult_key(pname) or is_excluded_multimodal_key(pname) or is_moe_router_key(pname):
                continue
            if not is_rmsnorm_or_scalar_key(pname):
                continue
            if is_layer_scalar_key(pname) or pname.endswith(".weight"):
                names.append(pname)
        return sorted(set(names))

    def extract_pre_lm_head_hidden(model: "nn.Module", input_ids: "torch.Tensor") -> "torch.Tensor":
        if hasattr(model, "forward_hidden"):
            return model.forward_hidden(input_ids)
        if hasattr(model, "model"):
            inner = model.model
            if hasattr(inner, "language_model"):
                inner = inner.language_model
            out = inner(input_ids=input_ids, use_cache=False)
            return out.last_hidden_state if hasattr(out, "last_hidden_state") else out[0]
        if hasattr(model, "transformer"):
            out = model.transformer(input_ids=input_ids, use_cache=False)
            return out.last_hidden_state if hasattr(out, "last_hidden_state") else out[0]
        raise RuntimeError("Model does not expose `.model`, `.transformer`, or `.forward_hidden`")

    def compute_logits_from_normed_hidden(model: "nn.Module", h_normed: "torch.Tensor") -> "torch.Tensor":
        lm_head = getattr(model, "lm_head", None)
        if lm_head is None:
            raise RuntimeError("Model does not expose `lm_head`")
        head_dtype = lm_head.weight.dtype
        logits = lm_head(h_normed.to(head_dtype))
        cfg = getattr(model, "config", None)
        softcap = getattr(cfg, "final_logit_softcapping", None) if cfg is not None else None
        if softcap is not None:
            sc = float(softcap)
            logits = torch.tanh(logits.float() / sc) * sc
            return logits
        return logits.float()

    def chunked_full_vocab_kl_loss(
        model: "nn.Module",
        h_student: "torch.Tensor",
        h_teacher: "torch.Tensor",
        chunk_tokens: int = 64,
    ) -> "torch.Tensor":
        """Exact full-vocab forward KL(p_T || p_S) chunked across tokens to bound VRAM."""
        hs_flat = h_student.reshape(-1, h_student.shape[-1])
        ht_flat = h_teacher.reshape(-1, h_teacher.shape[-1])
        n_tok = hs_flat.shape[0]
        total_kl = hs_flat.new_zeros((), dtype=torch.float32)
        for start in range(0, n_tok, chunk_tokens):
            end = min(start + chunk_tokens, n_tok)
            with torch.no_grad():
                t_logits = compute_logits_from_normed_hidden(model, ht_flat[start:end])
                t_logp = F.log_softmax(t_logits, dim=-1)
                t_p = t_logp.exp()
                del t_logits
            s_logits = compute_logits_from_normed_hidden(model, hs_flat[start:end])
            s_logp = F.log_softmax(s_logits, dim=-1)
            total_kl = total_kl + (t_p * (t_logp - s_logp)).sum(dim=-1).sum()
        return total_kl / float(n_tok)

    @torch.no_grad()
    def precompute_teacher_hiddens(
        model: "nn.Module",
        seqs: Sequence[Sequence[int]],
        *,
        device: str,
        cache_dtype: "torch.dtype",
        compute_nll: bool = False,
        chunk_tokens: int = 64,
    ) -> Tuple[List["torch.Tensor"], Optional[float], int]:
        model.eval()
        cached: List["torch.Tensor"] = []
        tot_nll = 0.0
        tot_toks = 0
        for seq in seqs:
            inp = torch.tensor([seq], dtype=torch.long, device=device)
            h = extract_pre_lm_head_hidden(model, inp)[:, :-1, :]
            cached.append(h.to(cache_dtype).cpu())
            n_tok = inp.shape[1] - 1
            tot_toks += n_tok
            if compute_nll:
                targets = inp[:, 1:].reshape(-1)
                hf = h.reshape(n_tok, -1)
                for st in range(0, n_tok, chunk_tokens):
                    en = min(st + chunk_tokens, n_tok)
                    logits = compute_logits_from_normed_hidden(model, hf[st:en])
                    logp = F.log_softmax(logits, dim=-1)
                    tot_nll += F.nll_loss(logp, targets[st:en], reduction="sum").item()
        mean_nll = (tot_nll / float(tot_toks)) if (compute_nll and tot_toks > 0) else None
        return cached, mean_nll, tot_toks

    @torch.no_grad()
    def evaluate_student_against_teacher(
        model: "nn.Module",
        eval_seqs: Sequence[Sequence[int]],
        h_teacher_eval: Sequence["torch.Tensor"],
        *,
        device: str,
        compute_dtype: "torch.dtype",
        chunk_tokens: int = 64,
    ) -> Dict[str, Any]:
        model.eval()
        tot_nll = 0.0
        tot_kl = 0.0
        tot_top1 = 0
        tot_toks = 0
        for seq, ht_cpu in zip(eval_seqs, h_teacher_eval):
            inp = torch.tensor([seq], dtype=torch.long, device=device)
            hs = extract_pre_lm_head_hidden(model, inp)[:, :-1, :]
            ht = ht_cpu.to(device=device, dtype=compute_dtype)
            targets = inp[:, 1:].reshape(-1)
            n_tok = targets.numel()
            hs_f = hs.reshape(n_tok, -1)
            ht_f = ht.reshape(n_tok, -1)
            for st in range(0, n_tok, chunk_tokens):
                en = min(st + chunk_tokens, n_tok)
                t_logits = compute_logits_from_normed_hidden(model, ht_f[st:en])
                s_logits = compute_logits_from_normed_hidden(model, hs_f[st:en])
                t_logp = F.log_softmax(t_logits, dim=-1)
                s_logp = F.log_softmax(s_logits, dim=-1)
                t_p = t_logp.exp()
                tot_kl += (t_p * (t_logp - s_logp)).sum(dim=-1).sum().item()
                tot_nll += F.nll_loss(s_logp, targets[st:en], reduction="sum").item()
                tot_top1 += (s_logits.argmax(dim=-1) == t_logits.argmax(dim=-1)).sum().item()
                tot_toks += (en - st)
        if tot_toks == 0:
            raise ValueError("Evaluation split produced zero target tokens")
        return {
            "nll": tot_nll / float(tot_toks),
            "full_vocab_kl": tot_kl / float(tot_toks),
            "top1_agreement_pct": 100.0 * float(tot_top1) / float(tot_toks),
            "eval_tokens": tot_toks,
        }

    def polish_quantized_model(
        model: "nn.Module",
        calib_seqs: Sequence[Sequence[int]],
        eval_seqs: Sequence[Sequence[int]],
        *,
        mode: str = "scale_plus_rmsnorm",
        group_size: int = 32,
        scale_block_size: int = 256,
        steps: int = 200,
        grad_accum: int = 4,
        lr: float = 1.5e-3,
        lr_norms: Optional[float] = None,
        dtype: str = "bf16",
        overlay_dtype: str = "fp16",
        device: str = "cpu",
        seed: int = 20270101,
        chunk_tokens: int = 64,
        max_grad_norm: float = 1.0,
        eval_every: int = 50,
        gradient_checkpointing: bool = False,
        output_dir: Optional[Path] = None,
        save_format: str = "safetensors",
        model_label: str = "custom",
        corpus_meta: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """End-to-end frozen-bitstream KL polish on a loaded PyTorch model (teacher -> int4 student -> overlay)."""
        if mode not in VALID_MODES:
            raise ValueError(f"Unsupported mode {mode!r}; expected one of {VALID_MODES}")
        if save_format not in VALID_SAVE_FORMATS:
            raise ValueError(f"Unsupported save_format {save_format!r}; expected one of {VALID_SAVE_FORMATS}")
        if group_size < 2 or group_size % 2 != 0:
            raise ValueError(f"group_size must be a positive even integer, got {group_size}")
        if scale_block_size < group_size or scale_block_size % group_size != 0:
            raise ValueError(
                f"scale_block_size ({scale_block_size}) must be >= group_size ({group_size}) "
                f"and an exact multiple of group_size"
            )
        if steps < 1:
            raise ValueError(f"steps must be >= 1, got {steps}")
        if grad_accum < 1:
            raise ValueError(f"grad_accum must be >= 1, got {grad_accum}")
        if lr <= 0.0:
            raise ValueError(f"lr must be > 0, got {lr}")
        if not calib_seqs or not eval_seqs:
            raise ValueError("Both calib_seqs and eval_seqs must be non-empty")
        if any(len(s) < 2 for s in calib_seqs) or any(len(s) < 2 for s in eval_seqs):
            raise ValueError("Every calibration and evaluation sequence must have length >= 2")

        # Always enforce token-sequence disjointness even for programmatic callers
        c_hashes = {_hash_token_sequence(s) for s in calib_seqs}
        e_hashes = {_hash_token_sequence(s) for s in eval_seqs}
        if not c_hashes.isdisjoint(e_hashes):
            raise ValueError("Tokenized calibration and evaluation sequences overlap!")

        torch.manual_seed(seed)
        if device.startswith("cuda") and torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

        compute_dtype = resolve_torch_dtype(dtype)
        train_scales = mode == "scale_plus_rmsnorm"
        effective_lr_norms = lr_norms if lr_norms is not None else (lr if not train_scales else min(lr, 5e-4))

        # Offload large per-layer embedding tables (Bolt-E4B / Gemma4 / Qwen4 PLE) onto CPU RAM on CUDA
        # (CpuOffloadEmbedding._apply blocks parent model.to(cuda) so PLE never transiently allocates VRAM).
        _offload_large_ple_embeddings(model, device)

        # 1. Pre-compute exact teacher hidden states BEFORE quantizing linear layers
        model.to(device=device, dtype=compute_dtype)
        model.eval()
        for p in model.parameters():
            p.requires_grad_(False)

        h_teacher_calib, _, calib_tokens = precompute_teacher_hiddens(
            model, calib_seqs, device=device, cache_dtype=compute_dtype, compute_nll=False, chunk_tokens=chunk_tokens
        )
        h_teacher_eval, teacher_nll, eval_tokens = precompute_teacher_hiddens(
            model, eval_seqs, device=device, cache_dtype=compute_dtype, compute_nll=True, chunk_tokens=chunk_tokens
        )

        # 2. Quantize linear projections in-place to 100%-frozen int4_g32
        quant_meta = quantize_model_linears_in_place(
            model,
            group_size=group_size,
            scale_block_size=scale_block_size,
            train_scales=train_scales,
            compute_dtype=compute_dtype,
        )
        model.to(device=device)

        # Cast trainable norm parameters to FP32 for stable small-step AdamW updates
        norm_names = set(collect_rmsnorm_param_names(model))
        if not norm_names:
            raise RuntimeError("No RMSNorm/LayerNorm parameters found in model")

        for p in model.parameters():
            p.requires_grad_(False)

        allowed_scale_names = {
            f"{mname}.scale_mult"
            for mname, mod in model.named_modules()
            if isinstance(mod, (FrozenInt4Linear, FrozenInt4Expert3D))
        }
        scale_params: List["torch.nn.Parameter"] = []
        norm_params: List["torch.nn.Parameter"] = []
        trainable_names: List[str] = []
        for pname, p in model.named_parameters():
            if pname in allowed_scale_names:
                if train_scales:
                    p.data = p.data.float()
                    p.requires_grad_(True)
                    scale_params.append(p)
                    trainable_names.append(pname)
            elif pname in norm_names:
                p.data = p.data.float()
                p.requires_grad_(True)
                norm_params.append(p)
                trainable_names.append(pname)

        patched_norms = _wrap_fp32_norm_modules(model, norm_names) if compute_dtype != torch.float32 else []

        if gradient_checkpointing and hasattr(model, "gradient_checkpointing_enable"):
            try:
                model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            except TypeError:
                model.gradient_checkpointing_enable()
            except Exception:
                pass

        try:
            # Verify frozen buffers have requires_grad == False and record pre-polish SHA-256 digests
            for _mname, mod in model.named_modules():
                if isinstance(mod, (FrozenInt4Linear, FrozenInt4Expert3D)):
                    if mod.q_packed.requires_grad or mod.base_scale_f16.requires_grad:
                        raise RuntimeError("Frozen int4 buffers must never require gradients")
            bitstream_sha_before = hash_model_int4_bitstream(model)
            base_scale_sha_before = hash_model_base_scales(model)

            # 3. Evaluate BEFORE polish
            before_eval = evaluate_student_against_teacher(
                model, eval_seqs, h_teacher_eval, device=device, compute_dtype=compute_dtype, chunk_tokens=chunk_tokens
            )

            # 4. Run full-vocab forward KL distillation
            param_groups: List[Dict[str, Any]] = [
                {"params": norm_params, "lr": effective_lr_norms, "weight_decay": 0.0}
            ]
            if scale_params:
                param_groups.append({"params": scale_params, "lr": lr, "weight_decay": 0.0})
            optimizer = torch.optim.AdamW(param_groups, betas=(0.9, 0.95), eps=1e-8)

            warmup_steps = max(1, min(10, steps // 10))

            def _lr_lambda(step_idx: int) -> float:
                if step_idx < warmup_steps:
                    return float(step_idx + 1) / float(warmup_steps)
                prog = float(step_idx - warmup_steps) / float(max(1, steps - warmup_steps))
                return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

            scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, _lr_lambda)

            t0 = time.time()
            n_calib = len(calib_seqs)
            cursor = 0
            eval_curve: List[Dict[str, Any]] = []
            all_trainable = norm_params + scale_params

            model.train()
            for step in range(1, steps + 1):
                optimizer.zero_grad(set_to_none=True)
                step_kl = 0.0
                for _ in range(grad_accum):
                    idx = cursor % n_calib
                    cursor += 1
                    inp = torch.tensor([calib_seqs[idx]], dtype=torch.long, device=device)
                    ht = h_teacher_calib[idx].to(device=device, dtype=compute_dtype)
                    hs = extract_pre_lm_head_hidden(model, inp)[:, :-1, :]
                    loss = chunked_full_vocab_kl_loss(model, hs, ht, chunk_tokens=chunk_tokens) / float(grad_accum)
                    loss.backward()
                    step_kl += float(loss.item())
                    del inp, ht, hs, loss

                if max_grad_norm > 0.0:
                    torch.nn.utils.clip_grad_norm_(all_trainable, max_grad_norm)
                optimizer.step()
                scheduler.step()

                if step == steps or (eval_every > 0 and step % eval_every == 0):
                    ev = evaluate_student_against_teacher(
                        model,
                        eval_seqs,
                        h_teacher_eval,
                        device=device,
                        compute_dtype=compute_dtype,
                        chunk_tokens=chunk_tokens,
                    )
                    eval_curve.append(
                        {
                            "step": step,
                            "elapsed_sec": round(time.time() - t0, 3),
                            "train_kl": round(step_kl, 6),
                            **ev,
                        }
                    )
                    model.train()

            train_wall_sec = round(time.time() - t0, 3)

            # 5. FAIL-CLOSED bitstream & base-scale immutability verification
            bitstream_sha_after = hash_model_int4_bitstream(model)
            assert_bitstream_immutable(bitstream_sha_before, bitstream_sha_after)
            base_scale_sha_after = hash_model_base_scales(model)
            assert_base_scale_immutable(base_scale_sha_before, base_scale_sha_after)
        finally:
            for mod, orig_fwd in patched_norms:
                mod.forward = orig_fwd

        after_eval = eval_curve[-1]
        kl_before = float(before_eval["full_vocab_kl"])
        kl_after = float(after_eval["full_vocab_kl"])
        kl_red_pct = (
            100.0 * (kl_before - kl_after) / kl_before if kl_before > 1e-12 else 0.0
        )

        # Scale multiplier diagnostics
        scale_stats: Dict[str, float] = {}
        if scale_params:
            all_s = torch.cat([p.detach().float().reshape(-1) for p in scale_params])
            scale_stats = {
                "min": float(all_s.min().item()),
                "max": float(all_s.max().item()),
                "mean": float(all_s.mean().item()),
                "std": float(all_s.std(unbiased=False).item()),
                "mean_abs_delta_from_1": float((all_s - 1.0).abs().mean().item()),
            }

        # Collect overlay state dict
        overlay_dtype_tag = {"fp16": "F16", "bf16": "BF16", "fp32": "F32"}[overlay_dtype]
        overlay_torch_dtype = resolve_torch_dtype(overlay_dtype)
        overlay_np: Dict[str, np.ndarray] = {}
        overlay_torch: Dict[str, "torch.Tensor"] = {}
        tensor_specs: Dict[str, Dict[str, Any]] = {}
        norm_param_count = sum(int(p.numel()) for p in norm_params)
        scale_param_count = sum(int(p.numel()) for p in scale_params)
        param_count = norm_param_count + scale_param_count

        for pname, p in model.named_parameters():
            if p.requires_grad:
                arr = p.detach().cpu().float().numpy()
                if not np.all(np.isfinite(arr)):
                    raise RuntimeError(f"Polished parameter {pname!r} became non-finite!")
                overlay_np[pname] = arr
                overlay_torch[pname] = p.detach().to(overlay_torch_dtype).cpu()
                tensor_specs[pname] = {"dtype": overlay_dtype_tag, "shape": list(arr.shape)}

        # Persist overlay + canonical JSON report if output_dir was requested
        overlay_file_name = f"overlay.{save_format}"
        overlay_bytes = 0
        overlay_sha256 = ""
        report_path_str: Optional[str] = None
        overlay_path_str: Optional[str] = None

        overlay_meta = {
            "format_version": OVERLAY_FORMAT_VERSION,
            "schema_version": SCHEMA_VERSION,
            "mode": mode,
            "bitstream_sha256": bitstream_sha_after,
            "base_scale_sha256": base_scale_sha_after,
            "group_size": str(group_size),
            "scale_block_size": str(scale_block_size),
            "overlay_dtype": overlay_dtype_tag,
            "param_count": str(param_count),
        }

        if output_dir is not None:
            output_dir.mkdir(parents=True, exist_ok=True)
            overlay_path = output_dir / overlay_file_name
            if save_format == "safetensors":
                save_safetensors_float_dict(
                    overlay_path, overlay_np, dtype_name=overlay_dtype_tag, metadata=overlay_meta
                )
            else:
                pt_payload: Dict[str, Any] = dict(overlay_torch)
                pt_payload["__metadata__"] = overlay_meta
                fd, tmp_name = tempfile.mkstemp(
                    prefix=f".{overlay_path.name}.", suffix=".tmp", dir=str(output_dir)
                )
                os.close(fd)
                tmp_path = Path(tmp_name)
                try:
                    torch.save(pt_payload, tmp_path)
                    tmp_path.replace(overlay_path)
                finally:
                    if tmp_path.exists():
                        tmp_path.unlink(missing_ok=True)

            overlay_bytes = int(overlay_path.stat().st_size)
            overlay_sha256 = compute_file_sha256(overlay_path)
            overlay_path_str = overlay_path.name
            report_path_str = "polish_report.json"

        report: Dict[str, Any] = {
            "schema_version": SCHEMA_VERSION,
            "model": model_label,
            "mode": mode,
            "group_size": group_size,
            "scale_block_size": scale_block_size,
            "dtype": dtype,
            "overlay_dtype": overlay_dtype_tag,
            "save_format": save_format,
            "seed": seed,
            "steps": steps,
            "grad_accum": grad_accum,
            "lr": lr,
            "lr_norms": effective_lr_norms,
            "seq_len": len(calib_seqs[0]),
            "calib_tokens": calib_tokens,
            "eval_tokens": eval_tokens,
            "corpus_meta": corpus_meta
            or {"split_verification": "token_chunk_only", "token_chunk_disjoint": True},
            "quant_meta": quant_meta,
            "bitstream_sha256_before": bitstream_sha_before,
            "bitstream_sha256_after": bitstream_sha_after,
            "bitstream_sha256": bitstream_sha_after,
            "bitstream_immutable": True,
            "base_scale_sha256_before": base_scale_sha_before,
            "base_scale_sha256_after": base_scale_sha_after,
            "base_scale_sha256": base_scale_sha_after,
            "base_scale_immutable": True,
            "kl_before": kl_before,
            "kl_after": kl_after,
            "kl_reduction_pct": round(kl_red_pct, 4),
            "top1_before": float(before_eval["top1_agreement_pct"]),
            "top1_after": float(after_eval["top1_agreement_pct"]),
            "top1_delta_pp": round(
                float(after_eval["top1_agreement_pct"]) - float(before_eval["top1_agreement_pct"]), 4
            ),
            "nll_before": float(before_eval["nll"]),
            "nll_after": float(after_eval["nll"]),
            "teacher_nll": float(teacher_nll) if teacher_nll is not None else None,
            "param_count": param_count,
            "norm_param_count": norm_param_count,
            "scale_param_count": scale_param_count,
            "overlay_bytes": overlay_bytes,
            "overlay_mib": round(overlay_bytes / (1024.0 * 1024.0), 4),
            "overlay_path": overlay_path_str,
            "overlay_sha256": overlay_sha256,
            "report_path": report_path_str,
            "tensor_specs": tensor_specs,
            "scale_mult_stats": scale_stats,
            "eval_curve": eval_curve,
            "train_wall_sec": train_wall_sec,
        }

        if output_dir is not None:
            _atomic_write_json(output_dir / "polish_report.json", report)

        del optimizer, scheduler
        gc.collect()
        if device.startswith("cuda") and torch.cuda.is_available():
            torch.cuda.empty_cache()
        return report

    def load_hf_model_and_tokenizer(
        model_id_or_path: str,
        dtype_name: str,
        *,
        local_files_only: bool = False,
        trust_remote_code: bool = False,
    ):
        transformers = _require_transformers()
        compute_dtype = resolve_torch_dtype(dtype_name)
        tokenizer = transformers.AutoTokenizer.from_pretrained(
            model_id_or_path,
            local_files_only=local_files_only,
            trust_remote_code=trust_remote_code,
        )
        model = transformers.AutoModelForCausalLM.from_pretrained(
            model_id_or_path,
            dtype=compute_dtype,
            low_cpu_mem_usage=True,
            local_files_only=local_files_only,
            trust_remote_code=trust_remote_code,
        )
        return model, tokenizer

    return {
        "resolve_torch_dtype": resolve_torch_dtype,
        "pack_weight_int4_g32_torch": pack_weight_int4_g32_torch,
        "pack_weight_int4_g32_3d_torch": pack_weight_int4_g32_3d_torch,
        "unpack_weight_base_nd_torch": unpack_weight_base_nd_torch,
        "unpack_weight_base_torch": unpack_weight_base_torch,
        "_FrozenInt4DequantFn": _FrozenInt4DequantFn,
        "FrozenInt4Linear": FrozenInt4Linear,
        "FrozenInt4Expert3D": FrozenInt4Expert3D,
        "CpuOffloadEmbedding": CpuOffloadEmbedding,
        "_offload_large_ple_embeddings": _offload_large_ple_embeddings,
        "_wrap_fp32_norm_modules": _wrap_fp32_norm_modules,
        "quantize_model_linears_in_place": quantize_model_linears_in_place,
        "hash_model_int4_bitstream": hash_model_int4_bitstream,
        "hash_model_base_scales": hash_model_base_scales,
        "collect_rmsnorm_param_names": collect_rmsnorm_param_names,
        "precompute_teacher_hiddens": precompute_teacher_hiddens,
        "evaluate_student_against_teacher": evaluate_student_against_teacher,
        "polish_quantized_model": polish_quantized_model,
        "load_hf_model_and_tokenizer": load_hf_model_and_tokenizer,
    }


# ---------------------------------------------------------------------------
# Offline & Optional Live Verification (`verify` subcommand)
# ---------------------------------------------------------------------------


def verify_polish_artifacts(
    report_path: Path,
    *,
    overlay_path: Optional[Path] = None,
    expected_bitstream_sha256: Optional[str] = None,
) -> Dict[str, Any]:
    """Fail-closed offline verification of `polish_report.json` + serialized overlay artifact."""
    if not report_path.is_file():
        raise FileNotFoundError(f"Polish report not found: {report_path}")
    report = json.loads(report_path.read_text(encoding="utf-8"))
    if not isinstance(report, dict):
        raise ValueError("polish_report.json must contain a JSON object")

    if report.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(
            f"Unsupported report schema_version {report.get('schema_version')!r} (expected {SCHEMA_VERSION!r})"
        )
    mode = report.get("mode")
    if mode not in VALID_MODES:
        raise ValueError(f"Invalid report mode {mode!r}")

    sha_before = _validate_sha256_hex(str(report.get("bitstream_sha256_before", "")), "bitstream_sha256_before")
    sha_after = _validate_sha256_hex(str(report.get("bitstream_sha256_after", "")), "bitstream_sha256_after")
    sha_canon = _validate_sha256_hex(str(report.get("bitstream_sha256", "")), "bitstream_sha256")
    if sha_before != sha_after or sha_after != sha_canon or report.get("bitstream_immutable") is not True:
        raise ValueError("Report failed bitstream immutability invariant")

    bs_before = _validate_sha256_hex(str(report.get("base_scale_sha256_before", "")), "base_scale_sha256_before")
    bs_after = _validate_sha256_hex(str(report.get("base_scale_sha256_after", "")), "base_scale_sha256_after")
    bs_canon = _validate_sha256_hex(str(report.get("base_scale_sha256", "")), "base_scale_sha256")
    if bs_before != bs_after or bs_after != bs_canon or report.get("base_scale_immutable") is not True:
        raise ValueError("Report failed base_scale immutability invariant")

    if expected_bitstream_sha256 is not None:
        exp = _validate_sha256_hex(expected_bitstream_sha256, "expected_bitstream_sha256")
        if sha_canon != exp:
            raise ValueError(f"bitstream_sha256 mismatch: report={sha_canon} expected={exp}")

    for metric_key in ("kl_before", "kl_after", "kl_reduction_pct", "top1_before", "top1_after"):
        val = report.get(metric_key)
        if not isinstance(val, (int, float)) or isinstance(val, bool) or not math.isfinite(float(val)):
            raise ValueError(f"Report metric {metric_key!r} is missing or non-finite: {val!r}")

    expected_kl_red = (
        100.0 * (float(report["kl_before"]) - float(report["kl_after"])) / float(report["kl_before"])
        if float(report["kl_before"]) > 1e-12
        else 0.0
    )
    if abs(float(report["kl_reduction_pct"]) - expected_kl_red) > 1e-2:
        raise ValueError(
            f"Report kl_reduction_pct={report['kl_reduction_pct']} inconsistent with "
            f"kl_before={report['kl_before']}, kl_after={report['kl_after']} (expected {expected_kl_red:.4f})"
        )

    # Resolve & verify overlay file bytes + SHA-256 + path traversal confinement
    resolved_overlay = overlay_path
    if resolved_overlay is None:
        rel = report.get("overlay_path")
        if not isinstance(rel, str) or not rel.strip():
            raise ValueError("Report missing overlay_path and --overlay not provided")
        report_dir = report_path.parent.resolve()
        candidate = (report_dir / rel).resolve()
        try:
            candidate.relative_to(report_dir)
        except ValueError as exc:
            raise ValueError(
                f"Report overlay_path {rel!r} escapes report directory {report_dir}"
            ) from exc
        resolved_overlay = candidate
    if not resolved_overlay.is_file():
        raise FileNotFoundError(f"Overlay file not found: {resolved_overlay}")

    actual_bytes = int(resolved_overlay.stat().st_size)
    recorded_bytes = report.get("overlay_bytes")
    if isinstance(recorded_bytes, bool) or not isinstance(recorded_bytes, int) or actual_bytes != recorded_bytes:
        raise ValueError(f"Overlay byte size mismatch: actual={actual_bytes} recorded={recorded_bytes}")

    recorded_overlay_sha = _validate_sha256_hex(str(report.get("overlay_sha256", "")), "overlay_sha256")
    actual_overlay_sha = compute_file_sha256(resolved_overlay)
    if actual_overlay_sha != recorded_overlay_sha:
        raise ValueError(
            f"Overlay SHA-256 mismatch: actual={actual_overlay_sha} recorded={recorded_overlay_sha}"
        )

    arrays, specs, metadata = load_overlay_as_numpy(resolved_overlay)
    if not arrays:
        raise ValueError("Overlay contains zero tensors")
    actual_params = sum(int(a.size) for a in arrays.values())
    recorded_params = report.get("param_count")
    if isinstance(recorded_params, bool) or not isinstance(recorded_params, int) or actual_params != recorded_params:
        raise ValueError(f"Overlay param_count mismatch: actual={actual_params} recorded={recorded_params}")

    recorded_specs = report.get("tensor_specs")
    if not isinstance(recorded_specs, dict) or set(recorded_specs.keys()) != set(specs.keys()):
        raise ValueError("Overlay tensor key set does not match report tensor_specs")
    for k, spec in specs.items():
        if recorded_specs[k] != spec:
            raise ValueError(f"Overlay tensor spec mismatch for {k!r}: actual={spec} recorded={recorded_specs[k]}")

    # Strict structural validation of overlay keys by mode (reject router & multimodal keys even for *.scale_mult!)
    disallowed_excluded = [
        k for k in arrays if is_moe_router_key(k) or is_excluded_multimodal_key(k)
    ]
    if disallowed_excluded:
        raise ValueError(
            f"Overlay contains excluded router/multimodal key(s) (e.g. {disallowed_excluded[0]!r}); "
            "refusing to verify"
        )
    scale_keys = [k for k in arrays if is_scale_mult_key(k)]
    norm_keys = [k for k in arrays if is_rmsnorm_or_scalar_key(k)]
    invalid_keys = [k for k in arrays if not (is_scale_mult_key(k) or is_rmsnorm_or_scalar_key(k))]
    if invalid_keys:
        raise ValueError(
            f"Overlay contains disallowed tensor key(s) (e.g. {invalid_keys[0]!r}); "
            "expected only RMSNorm/layer-scalar or *.scale_mult tensors"
        )
    if mode == "rmsnorm_only" and scale_keys:
        raise ValueError("rmsnorm_only overlay unexpectedly contains scale_mult tensors")
    if mode == "scale_plus_rmsnorm" and not scale_keys:
        raise ValueError("scale_plus_rmsnorm overlay must contain at least one *.scale_mult tensor")
    if not norm_keys:
        raise ValueError(f"{mode} overlay must contain at least one RMSNorm/layer-scalar tensor")

    # Mandatory overlay metadata verification
    overlay_dtype_val = report.get("overlay_dtype")
    if not isinstance(overlay_dtype_val, str) or overlay_dtype_val not in PATCHABLE_FLOAT_DTYPES:
        raise ValueError(
            f"Report missing or invalid overlay_dtype {overlay_dtype_val!r}; expected one of {sorted(PATCHABLE_FLOAT_DTYPES)}"
        )
    required_meta_expected = {
        "format_version": OVERLAY_FORMAT_VERSION,
        "schema_version": SCHEMA_VERSION,
        "mode": mode,
        "bitstream_sha256": sha_canon,
        "base_scale_sha256": bs_canon,
        "group_size": str(report.get("group_size")),
        "scale_block_size": str(report.get("scale_block_size")),
        "overlay_dtype": overlay_dtype_val,
        "param_count": str(actual_params),
    }
    for mkey, expected_val in required_meta_expected.items():
        if mkey not in metadata:
            raise ValueError(f"Overlay missing required metadata key {mkey!r}")
        actual_val = metadata[mkey].lower() if mkey.endswith("_sha256") else metadata[mkey]
        if actual_val != expected_val:
            raise ValueError(
                f"Overlay metadata {mkey!r}={metadata[mkey]!r} != expected {expected_val!r}"
            )

    if "quant_meta" in report:
        qmeta = report["quant_meta"]
        if not isinstance(qmeta, dict):
            raise ValueError("Report quant_meta must be a JSON object")
        lsb = qmeta.get("layer_scale_block_sizes")
        if lsb is not None:
            if not isinstance(lsb, dict) or not all(
                isinstance(lk, str) and isinstance(lv, int) and not isinstance(lv, bool) and lv > 0
                for lk, lv in lsb.items()
            ):
                raise ValueError("Report quant_meta.layer_scale_block_sizes must map layer names to positive ints")

    return {
        "status": "ok",
        "report": str(report_path),
        "overlay": str(resolved_overlay),
        "mode": mode,
        "bitstream_sha256": sha_canon,
        "bitstream_immutable": True,
        "base_scale_sha256": bs_canon,
        "base_scale_immutable": True,
        "overlay_sha256": actual_overlay_sha,
        "overlay_bytes": actual_bytes,
        "param_count": actual_params,
        "tensor_count": len(arrays),
        "kl_before": float(report["kl_before"]),
        "kl_after": float(report["kl_after"]),
        "kl_reduction_pct": float(report["kl_reduction_pct"]),
        "top1_before": float(report["top1_before"]),
        "top1_after": float(report["top1_after"]),
    }


def _run_live_verify(args: argparse.Namespace, offline_res: Dict[str, Any]) -> Dict[str, Any]:
    torch = _require_torch()
    tp = _build_torch_primitives()
    report = json.loads(args.report.read_text(encoding="utf-8"))
    if "dtype" in report and report["dtype"] != args.dtype:
        raise ValueError(
            f"Live verify --dtype {args.dtype!r} != report dtype {report['dtype']!r}; "
            f"pass --dtype {report['dtype']} to match the quantized teacher/student configuration"
        )
    if "seq_len" in report and int(report["seq_len"]) != int(args.seq_len):
        raise ValueError(
            f"Live verify --seq-len {args.seq_len} != report seq_len {report['seq_len']}; "
            f"pass --seq-len {report['seq_len']} to match the report configuration"
        )
    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    compute_dtype = tp["resolve_torch_dtype"](args.dtype)

    model, tokenizer = tp["load_hf_model_and_tokenizer"](
        args.model,
        args.dtype,
        local_files_only=args.local_files_only,
        trust_remote_code=args.trust_remote_code,
    )
    eval_files, eval_docs = collect_source_documents(
        jsonl_paths=args.eval_jsonl,
        dir_paths=args.eval_dir,
    )
    if not eval_docs:
        raise ValueError("Live verification requires non-empty --eval-jsonl or --eval-dir")
    eval_seqs = chunk_documents_to_sequences(
        eval_docs, tokenizer, seq_len=args.seq_len, target_n=args.n_eval
    )

    tp["_offload_large_ple_embeddings"](model, device)

    model.to(device=device, dtype=compute_dtype)

    h_teacher_eval, teacher_nll, eval_tokens = tp["precompute_teacher_hiddens"](
        model, eval_seqs, device=device, cache_dtype=compute_dtype, compute_nll=True, chunk_tokens=args.chunk_tokens
    )
    tp["quantize_model_linears_in_place"](
        model,
        group_size=int(report.get("group_size", 32)),
        scale_block_size=int(report.get("scale_block_size", 256)),
        train_scales=(report["mode"] == "scale_plus_rmsnorm"),
        compute_dtype=compute_dtype,
    )
    model.to(device=device)
    live_sha_before = tp["hash_model_int4_bitstream"](model)
    if live_sha_before != offline_res["bitstream_sha256"]:
        raise ValueError(
            f"Live model int4 bitstream_sha256={live_sha_before} != report={offline_res['bitstream_sha256']}"
        )
    live_bs_before = tp["hash_model_base_scales"](model)
    if live_bs_before != offline_res["base_scale_sha256"]:
        raise ValueError(
            f"Live model base_scale_sha256={live_bs_before} != report={offline_res['base_scale_sha256']}"
        )

    overlay_path = Path(offline_res["overlay"])
    arrays, _, _ = load_overlay_as_numpy(overlay_path)
    allowed_scale_names = {
        f"{mname}.scale_mult"
        for mname, mod in model.named_modules()
        if isinstance(mod, (tp["FrozenInt4Linear"], tp["FrozenInt4Expert3D"]))
    }
    for k in arrays:
        if is_moe_router_key(k) or is_excluded_multimodal_key(k):
            raise ValueError(f"Live verify refuses excluded router/multimodal overlay key {k!r}")
        if is_scale_mult_key(k) and k not in allowed_scale_names:
            raise ValueError(
                f"Live verify refuses scale_mult key {k!r} that does not belong to a quantized int4 module"
            )
    norm_names = set(tp["collect_rmsnorm_param_names"](model)) | {
        k for k in arrays if not is_scale_mult_key(k)
    }
    with torch.no_grad():
        for pname, p in model.named_parameters():
            if pname in norm_names:
                p.data = p.data.float()

    patched_norms = (
        tp["_wrap_fp32_norm_modules"](model, norm_names)
        if (compute_dtype != torch.float32 and norm_names)
        else []
    )
    try:
        before_ev = tp["evaluate_student_against_teacher"](
            model, eval_seqs, h_teacher_eval, device=device, compute_dtype=compute_dtype, chunk_tokens=args.chunk_tokens
        )

        loaded = 0
        with torch.no_grad():
            for pname, p in model.named_parameters():
                if pname in arrays:
                    t = torch.from_numpy(arrays[pname]).to(device=p.device, dtype=p.dtype)
                    if tuple(t.shape) != tuple(p.shape):
                        raise ValueError(
                            f"Live parameter shape mismatch for {pname!r}: {tuple(t.shape)} vs {tuple(p.shape)}"
                        )
                    p.copy_(t)
                    loaded += 1
        if loaded != len(arrays):
            raise ValueError(f"Live verify matched {loaded}/{len(arrays)} overlay tensors")

        live_sha_after = tp["hash_model_int4_bitstream"](model)
        assert_bitstream_immutable(live_sha_before, live_sha_after)
        live_bs_after = tp["hash_model_base_scales"](model)
        assert_base_scale_immutable(live_bs_before, live_bs_after)

        after_ev = tp["evaluate_student_against_teacher"](
            model, eval_seqs, h_teacher_eval, device=device, compute_dtype=compute_dtype, chunk_tokens=args.chunk_tokens
        )
    finally:
        for mod, orig_fwd in patched_norms:
            mod.forward = orig_fwd
    kl_red = (
        100.0 * (before_ev["full_vocab_kl"] - after_ev["full_vocab_kl"]) / before_ev["full_vocab_kl"]
        if before_ev["full_vocab_kl"] > 1e-12
        else 0.0
    )
    offline_res["live_eval"] = {
        "eval_files": len(eval_files),
        "eval_tokens": eval_tokens,
        "teacher_nll": teacher_nll,
        "kl_before": before_ev["full_vocab_kl"],
        "kl_after": after_ev["full_vocab_kl"],
        "kl_reduction_pct": round(kl_red, 4),
        "top1_before": before_ev["top1_agreement_pct"],
        "top1_after": after_ev["top1_agreement_pct"],
        "bitstream_sha256_verified": live_sha_after,
        "base_scale_sha256_verified": live_bs_after,
    }
    return offline_res


# ---------------------------------------------------------------------------
# CLI Argument Parsing & Entrypoint
# ---------------------------------------------------------------------------


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="polish_quantized_kl.py",
        description=(
            "Offline frozen-bitstream int4_g32 Scale / RMSNorm KL-distillation polish, "
            "binary-safe RMSNorm patching (safetensors & GGUF), and artifact verification."
        ),
        allow_abbrev=False,
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    # ---- polish ----
    pp = sub.add_parser(
        "polish",
        help="Run frozen-bitstream int4_g32 Scale / RMSNorm KL-distillation polish against a BF16 teacher.",
        allow_abbrev=False,
    )
    pp.add_argument("--model", required=True, help="HF model ID or local checkpoint directory")
    pp.add_argument(
        "--mode",
        choices=VALID_MODES,
        default="scale_plus_rmsnorm",
        help="Overlay mode: rmsnorm_only (~1 MiB FP16) or scale_plus_rmsnorm (~31 MiB FP16)",
    )
    pp.add_argument("--scale-block-size", type=int, default=256, help="Super-block size for scale multipliers (default: 256)")
    pp.add_argument("--group-size", type=int, default=32, help="Frozen int4 quantization group size (default: 32)")
    pp.add_argument("--calib-jsonl", type=Path, action="append", default=[], help="Calibration JSONL / JSONL.GZ path (repeatable)")
    pp.add_argument("--calib-dir", type=Path, action="append", default=[], help="Calibration source directory (repeatable)")
    pp.add_argument("--eval-jsonl", type=Path, action="append", default=[], help="Held-out eval JSONL / JSONL.GZ path (must be disjoint)")
    pp.add_argument("--eval-dir", type=Path, action="append", default=[], help="Held-out eval directory (must be disjoint)")
    pp.add_argument("--n-calib", type=int, default=200, help="Number of calibration sequences (default: 200)")
    pp.add_argument("--n-eval", type=int, default=48, help="Number of held-out eval sequences (default: 48)")
    pp.add_argument("--steps", type=int, default=200, help="Optimizer steps (default: 200)")
    pp.add_argument("--grad-accum", type=int, default=4, help="Gradient accumulation steps (default: 4)")
    pp.add_argument("--lr", type=float, default=1.5e-3, help="Primary learning rate (scale LR in scale_plus_rmsnorm; norm LR in rmsnorm_only)")
    pp.add_argument("--lr-norms", type=float, default=None, help="Optional explicit RMSNorm learning rate")
    pp.add_argument("--seq-len", type=int, default=256, help="Sequence length in tokens (default: 256)")
    pp.add_argument("--chunk-tokens", type=int, default=64, help="Token chunk size for full-vocab KL projection (default: 64)")
    pp.add_argument("--max-grad-norm", type=float, default=1.0, help="Gradient clipping norm (default: 1.0)")
    pp.add_argument("--eval-every", type=int, default=50, help="Held-out evaluation interval in steps (default: 50)")
    pp.add_argument("--output-dir", type=Path, required=True, help="Output directory for overlay and polish_report.json")
    pp.add_argument("--dtype", choices=VALID_DTYPES, default="bf16", help="Compute dtype (default: bf16)")
    pp.add_argument("--overlay-dtype", choices=VALID_DTYPES, default="fp16", help="Serialized overlay dtype (default: fp16)")
    pp.add_argument("--device", default="auto", help="Target device: auto, cuda, cpu (default: auto)")
    pp.add_argument("--seed", type=int, default=20270101, help="Random seed (default: 20270101)")
    pp.add_argument("--save-format", choices=VALID_SAVE_FORMATS, default="safetensors", help="Overlay file format (default: safetensors)")
    pp.add_argument("--gradient-checkpointing", action="store_true", help="Enable model gradient checkpointing")
    pp.add_argument("--local-files-only", action="store_true", help="Disallow Hugging Face network fetches (strictly local checkpoint files)")
    pp.add_argument("--trust-remote-code", action="store_true", help="Allow custom HuggingFace model code when loading checkpoints (default: False)")

    # ---- apply-rmsnorm ----
    pa = sub.add_parser(
        "apply-rmsnorm",
        help="Safely patch an RMSNorm-only overlay into a target safetensors or GGUF checkpoint.",
        allow_abbrev=False,
    )
    pa.add_argument("--overlay", type=Path, required=True, help="Path to overlay.safetensors or overlay.pt")
    pa.add_argument("--src", type=Path, required=True, help="Input .safetensors or .gguf file")
    pa.add_argument("--dst", type=Path, default=None, help="Output .safetensors or .gguf file (required unless --in-place)")
    pa.add_argument("--in-place", action="store_true", help="Atomically replace --src after verifying non-RMSNorm SHA-256 bit-identity")
    pa.add_argument("--force", action="store_true", help="Allow overwriting an existing --dst file")
    pa.add_argument("--format", choices=VALID_APPLY_FORMATS, default="auto", help="Target checkpoint format (default: auto)")
    pa.add_argument("--name-map", type=Path, default=None, help="Optional JSON mapping {overlay_key: target_tensor_name}")
    pa.add_argument(
        "--norm-weight-offset",
        type=float,
        default=None,
        help=(
            "Optional uniform additive offset on raw multiplicative norm weights "
            "(default: auto — 0.0 for Gemma4/Llama/Qwen2/Qwen3; automatic +1.0 zero-centered / "
            "0.0 ssm_norm for mixed GGUF architectures qwen4exp/qwen3next/qwen35/qwen35moe/clef2)"
        ),
    )
    pa.add_argument("--norm-weight-offsets", type=Path, default=None, help="Optional JSON mapping {overlay_or_target_key: float_offset} overriding --norm-weight-offset for specific norms")
    pa.add_argument("--ignore-scale-mult", action="store_true", help="Ignore *.scale_mult entries and apply only the RMSNorm subset")
    pa.add_argument("--allow-partial", action="store_true", help="Allow overlay RMSNorm keys missing from target checkpoint")
    pa.add_argument("--report-out", type=Path, default=None, help="Optional path to write JSON patch verification summary (must not collide with src/dst/overlay/name-map)")

    # ---- verify ----
    pv = sub.add_parser(
        "verify",
        help="Verify polish_report.json + overlay integrity (and optionally run live held-out KL verification).",
        allow_abbrev=False,
    )
    pv.add_argument("--report", type=Path, required=True, help="Path to polish_report.json")
    pv.add_argument("--overlay", type=Path, default=None, help="Optional explicit path to overlay file")
    pv.add_argument("--expected-bitstream-sha256", default=None, help="Optional expected 64-hex frozen bitstream SHA-256")
    pv.add_argument("--model", default=None, help="Optional HF model ID/path for live held-out KL verification")
    pv.add_argument("--eval-jsonl", type=Path, action="append", default=[], help="Held-out eval JSONL path for live verification")
    pv.add_argument("--eval-dir", type=Path, action="append", default=[], help="Held-out eval directory for live verification")
    pv.add_argument("--n-eval", type=int, default=48, help="Eval sequences for live verification (default: 48)")
    pv.add_argument("--seq-len", type=int, default=256, help="Sequence length for live verification (default: 256)")
    pv.add_argument("--chunk-tokens", type=int, default=64, help="Chunk tokens for live KL projection (default: 64)")
    pv.add_argument("--dtype", choices=VALID_DTYPES, default="bf16", help="Compute dtype for live verification")
    pv.add_argument("--device", default="auto", help="Device for live verification (default: auto)")
    pv.add_argument("--local-files-only", action="store_true", help="Disallow Hugging Face network fetches during live verification")
    pv.add_argument("--trust-remote-code", action="store_true", help="Allow custom HuggingFace model code during live verification (default: False)")

    return parser


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    raw = list(sys.argv[1:] if argv is None else argv)
    # Default mode: route direct flags (starting with `-`, except `-h`/`--help`) to `polish`
    # while letting mistyped subcommands produce clean argparse invalid-choice errors.
    if raw and raw[0].startswith("-") and raw[0] not in ("-h", "--help"):
        raw = ["polish"] + raw
    return build_arg_parser().parse_args(raw)


def _run_polish_cli(args: argparse.Namespace) -> Dict[str, Any]:
    if args.group_size < 2 or args.group_size % 2 != 0:
        raise ValueError(f"--group-size must be a positive even integer, got {args.group_size}")
    if args.scale_block_size < args.group_size or args.scale_block_size % args.group_size != 0:
        raise ValueError(
            f"--scale-block-size ({args.scale_block_size}) must be >= --group-size ({args.group_size}) "
            "and an exact multiple of --group-size"
        )
    if not args.calib_jsonl and not args.calib_dir:
        raise ValueError("Calibration data required: pass --calib-jsonl and/or --calib-dir")
    if not args.eval_jsonl and not args.eval_dir:
        raise ValueError("Disjoint held-out evaluation data required: pass --eval-jsonl and/or --eval-dir")

    calib_files, calib_docs = collect_source_documents(
        jsonl_paths=args.calib_jsonl, dir_paths=args.calib_dir
    )
    eval_files, eval_docs = collect_source_documents(
        jsonl_paths=args.eval_jsonl, dir_paths=args.eval_dir
    )
    if not calib_docs:
        raise ValueError("Calibration corpus produced zero usable documents")
    if not eval_docs:
        raise ValueError("Evaluation corpus produced zero usable documents")

    # Check file & document disjointness BEFORE loading any heavy model weights
    corpus_meta = assert_disjoint_corpora(calib_files, eval_files, calib_docs, eval_docs)

    torch = _require_torch()
    tp = _build_torch_primitives()
    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"

    model, tokenizer = tp["load_hf_model_and_tokenizer"](
        args.model,
        args.dtype,
        local_files_only=args.local_files_only,
        trust_remote_code=args.trust_remote_code,
    )
    calib_seqs = chunk_documents_to_sequences(
        calib_docs, tokenizer, seq_len=args.seq_len, target_n=args.n_calib
    )
    eval_seqs = chunk_documents_to_sequences(
        eval_docs, tokenizer, seq_len=args.seq_len, target_n=args.n_eval
    )
    # Re-verify token-chunk disjointness after tokenization
    corpus_meta = assert_disjoint_corpora(
        calib_files, eval_files, calib_docs, eval_docs, calib_seqs=calib_seqs, eval_seqs=eval_seqs
    )

    return tp["polish_quantized_model"](
        model,
        calib_seqs,
        eval_seqs,
        mode=args.mode,
        group_size=args.group_size,
        scale_block_size=args.scale_block_size,
        steps=args.steps,
        grad_accum=args.grad_accum,
        lr=args.lr,
        lr_norms=args.lr_norms,
        dtype=args.dtype,
        overlay_dtype=args.overlay_dtype,
        device=device,
        seed=args.seed,
        chunk_tokens=args.chunk_tokens,
        max_grad_norm=args.max_grad_norm,
        eval_every=args.eval_every,
        gradient_checkpointing=args.gradient_checkpointing,
        output_dir=args.output_dir,
        save_format=args.save_format,
        model_label=str(args.model),
        corpus_meta=corpus_meta,
    )


def main(argv: Optional[Sequence[str]] = None) -> int:
    try:
        args = parse_args(argv)
        if args.cmd == "polish":
            out = _run_polish_cli(args)
        elif args.cmd == "apply-rmsnorm":
            dst = args.src if args.in_place else args.dst
            if dst is None:
                raise ValueError("--dst is required unless --in-place is specified")
            if args.report_out is not None:
                protected: List[Tuple[str, Path]] = [
                    ("--src", args.src),
                    ("--dst", dst),
                    ("--overlay", args.overlay),
                ]
                if args.name_map is not None:
                    protected.append(("--name-map", args.name_map))
                if args.norm_weight_offsets is not None:
                    protected.append(("--norm-weight-offsets", args.norm_weight_offsets))
                for label, ppath in protected:
                    if _paths_collide(args.report_out, ppath):
                        raise ValueError(
                            f"--report-out ({args.report_out}) collides with {label} ({ppath}); "
                            "refusing to overwrite checkpoint or input artifact with JSON report"
                        )
            out = apply_rmsnorm_overlay(
                args.overlay,
                args.src,
                dst,
                fmt=args.format,
                name_map_path=args.name_map,
                norm_weight_offset=args.norm_weight_offset,
                norm_weight_offsets_path=args.norm_weight_offsets,
                ignore_scale_mult=args.ignore_scale_mult,
                allow_partial=args.allow_partial,
                in_place=args.in_place,
                force=args.force,
            )
            if args.report_out is not None:
                _atomic_write_json(args.report_out, out)
        elif args.cmd == "verify":
            out = verify_polish_artifacts(
                args.report,
                overlay_path=args.overlay,
                expected_bitstream_sha256=args.expected_bitstream_sha256,
            )
            if args.model is not None:
                out = _run_live_verify(args, out)
        else:
            raise ValueError(f"Unknown command: {args.cmd!r}")
    except SystemExit as exc:
        return int(exc.code) if isinstance(exc.code, int) else 1
    except Exception as exc:
        print(json.dumps({"status": "error", "error": str(exc)}), file=sys.stderr)
        return 1

    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
