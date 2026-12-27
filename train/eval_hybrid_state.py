#!/usr/bin/env python3
"""Mindfall Approach 2 - shared hybrid-state parity gate and five-arm eval runner.

S4 of the Cascade 3 / Qwen4 plan. One runner, two family tracks:

  * ``cascade3`` (``arch = 'nemotron_h_moe'``) - attention-only ablation
    ``attn_only``, causal negative control ``shuffled_v``.
  * ``qwen4`` (``arch = 'qwen4exp'``) - attention-only ablation ``qsa_only``,
    causal negative control ``shuffled_v``.

Five arms share one question, one authorized hit list, one separator, and one
generation budget:

  1. ``text_rag``      - authorized hits packed as text, no hybrid restore
  2. family attention-only ablation (``attn_only`` / ``qsa_only``)
  3. ``hybrid_prefix`` - full ordered prefix capture + restore
  4. ``mem_off``       - no evidence and no hybrid restore
  5. ``shuffled_v``    - family causal negative control

This runner never measures hardware. Board timings (prefill versus restore,
tok/s, RSS, WBUF) are recorded separately; fixture keys that look like hardware
measurements are reported as ignored instead of being scored.

Stdlib only, no import-time side effects.
"""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import http.client
import importlib
import json
import math
import re
import string
import struct
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Protocol, Sequence, Tuple, Union
from urllib.parse import urlparse

NEWLINE = chr(10)
BLANK_LINE_SEPARATOR = NEWLINE + NEWLINE

SCHEMA_EVAL = 'mindfall.hybrid_state.eval.v1'
SCHEMA_PARITY = 'mindfall.hybrid_state.parity_gate.v1'

FAMILY_ARCH: Dict[str, str] = {
    'cascade3': 'nemotron_h_moe',
    'qwen4': 'qwen4exp',
}
ATTENTION_ONLY_ARM: Dict[str, str] = {
    'cascade3': 'attn_only',
    'qwen4': 'qsa_only',
}
NEGATIVE_CONTROL_ARM: Dict[str, str] = {
    'cascade3': 'shuffled_v',
    'qwen4': 'shuffled_v',
}
ARM_KINDS: Tuple[str, ...] = (
    'text_rag',
    'attention_only',
    'hybrid_prefix',
    'mem_off',
    'shuffled_v',
)
LEAK_REASONS: Tuple[str, ...] = ('unauthorized', 'retired', 'forged')

PARITY_MIN_PREFIX_LEN = 512
PARITY_MIN_COSINE = 0.995
PARITY_SLOTS: Tuple[str, ...] = ('fresh', 'reused')
HYBRID_ENVELOPE_BYTES = 152
HYBRID_STATE_PAGE_VERSION_V1 = 1
HYBRID_STATE_PAGE_VERSION_V2 = 2
HYBRID_STATE_PAGE_VERSION = HYBRID_STATE_PAGE_VERSION_V1
HYBRID_FLAG_ENABLE_THINKING = 0x0001
HYBRID_FLAG_RECURRENT_QUANT_MASK = 0x000E
HYBRID_FLAG_RECURRENT_QUANT_INT8_G32 = 0x0002
HYBRID_FLAG_RECURRENT_QUANT_BF16 = 0x0004
HYBRID_RECURRENT_GROUP_SIZE = 32
QWEN4_DEFAULT_IDX_TOP_K = 2048
QWEN4_DEFAULT_KPOOL = 4
_LOCKED_SYMBOL_TOKEN_RE = re.compile(
    r'\b(?:[A-Za-z_][A-Za-z0-9_]*(?:::[A-Za-z_][A-Za-z0-9_]*)+|'
    r'[a-z]+[A-Z][A-Za-z0-9_]*|'
    r'[A-Za-z_][A-Za-z0-9_]*_[A-Za-z0-9_]+|'
    r'(?=[0-9a-f]*[a-f])[0-9a-f]{7,40})\b'
)
PATH_ALIASES: Dict[str, str] = {
    'cpu': 'cpu',
    'accelerated': 'accelerated',
    'accel': 'accelerated',
    'npu': 'accelerated',
    'gpu': 'accelerated',
}
REQUIRED_PATHS: Tuple[str, ...] = ('cpu', 'accelerated')
REFERENCE_KIND = 'uninterrupted_full_prompt'

HARDWARE_KEYS: Tuple[str, ...] = (
    'prefill_ms',
    'restore_ms',
    'ttft_ms',
    'tok_per_s',
    'decode_tok_per_s',
    'rss_mib',
    'wbuf_mib',
)


class HybridStateEvalError(ValueError):
    """Base error for the S4 runner."""


class ContractError(HybridStateEvalError):
    """Serving-contract validation failed."""


class AblationConfigError(HybridStateEvalError):
    """An ablation restore plan is missing a required explicit operation."""


class FixtureError(HybridStateEvalError):
    """A fixture file is missing, malformed, or inconsistent."""


def _pack_f32_checked(val: float) -> bytes:
    """Pack one finite Python float into IEEE-754 FP32, converting OverflowError -> ValueError."""
    fv = float(val)
    if not math.isfinite(fv):
        raise ValueError(f'non-finite FP32 value: {val!r}')
    try:
        raw = struct.pack('<f', fv)
    except OverflowError as exc:
        raise ValueError(f'FP32 value overflowed finite range: {val!r}') from exc
    unpacked = struct.unpack('<f', raw)[0]
    if not math.isfinite(unpacked):
        raise ValueError(f'FP32 value overflowed to non-finite: {val!r}')
    return raw


def _f32_to_bf16_u16(val: float) -> int:
    """Exact IEEE-754 FP32 -> BF16 round-to-nearest-even matching Rust `f32_to_bf16`."""
    u = struct.unpack('<I', _pack_f32_checked(val))[0]
    rounding_bias = (0x7FFF + ((u >> 16) & 1)) & 0xFFFFFFFF
    bits = ((u + rounding_bias) >> 16) & 0xFFFF
    if (bits & 0x7F80) == 0x7F80:
        raise ValueError(f'BF16 value overflowed to non-finite (value={val!r})')
    return bits


def _bf16_u16_to_f32(bits: int) -> float:
    val = struct.unpack('<f', struct.pack('<I', (int(bits) & 0xFFFF) << 16))[0]
    if not math.isfinite(val):
        raise ValueError(f'non-finite BF16 value 0x{int(bits) & 0xFFFF:04x}')
    return float(val)


def _f32_to_f16_u16(val: float) -> int:
    """Exact IEEE-754 FP32 -> binary16 RNE matching Rust `f32_to_f16`."""
    bits = struct.unpack('<I', struct.pack('<f', float(val)))[0]
    sign = ((bits >> 31) & 1) << 15
    exp = (bits >> 23) & 0xFF
    frac = bits & 0x007FFFFF
    if exp == 0xFF:
        return sign | (0x7E00 if frac != 0 else 0x7C00)
    unb = exp - 127 + 15
    if unb >= 0x1F:
        return sign | 0x7C00
    if unb <= 0:
        if unb < -10:
            return sign
        mant = frac | 0x00800000
        shift = 14 - unb
        half_lsb = 1 << (shift - 1)
        rem_mask = (1 << shift) - 1
        out = mant >> shift
        rem = mant & rem_mask
        if rem > half_lsb or (rem == half_lsb and (out & 1) == 1):
            out += 1
        return sign | (out & 0xFFFF)
    h_exp = unb
    h_frac = frac >> 13
    rem = frac & 0x1FFF
    if rem > 0x1000 or (rem == 0x1000 and (h_frac & 1) == 1):
        h_frac += 1
        if h_frac == 0x0400:
            h_frac = 0
            h_exp += 1
            if h_exp >= 0x1F:
                return sign | 0x7C00
    return sign | (h_exp << 10) | h_frac


def _f16_u16_to_f32(h: int) -> float:
    return float(struct.unpack('<e', struct.pack('<H', int(h) & 0xFFFF))[0])


def _round_ties_even_i8(val: float) -> int:
    # Python 3 built-in round() uses round-half-to-even; clamp to [-127, 127].
    r = int(round(val))
    if r < -127:
        return -127
    if r > 127:
        return 127
    return r


def resolve_hybrid_envelope_quant(version: int, flags: int) -> str:
    """Validate `(version, flags)` matching Rust `HybridEnvelope::recurrent_quant`."""
    if flags & HYBRID_FLAG_ENABLE_THINKING:
        raise ContractError(
            f'hybrid-state page flags bit 0 (enable_thinking) must be 0, got 0x{flags:04x}'
        )
    if version == HYBRID_STATE_PAGE_VERSION_V1:
        if flags != 0:
            raise ContractError(
                f'hybrid-state page envelope flags must be 0 (thinking-off + reserved=0), got 0x{flags:04x}'
            )
        return 'fp32'
    if version == HYBRID_STATE_PAGE_VERSION_V2:
        if flags & ~(HYBRID_FLAG_ENABLE_THINKING | HYBRID_FLAG_RECURRENT_QUANT_MASK):
            raise ContractError(
                f'hybrid-state v2 page reserved flag bits must be zero, got 0x{flags:04x}'
            )
        qbits = flags & HYBRID_FLAG_RECURRENT_QUANT_MASK
        if qbits == HYBRID_FLAG_RECURRENT_QUANT_INT8_G32:
            return 'int8_g32'
        if qbits == HYBRID_FLAG_RECURRENT_QUANT_BF16:
            return 'bf16'
        raise ContractError(
            f'hybrid-state v2 page requires a valid recurrent quantization flag, got 0x{flags:04x}'
        )
    raise ContractError(
        f'unsupported hybrid-state page version {version} (expected 1 or 2)'
    )


def quantize_recurrent_state_bytes(values: Sequence[float], quant: str = 'int8_g32') -> bytes:
    """Disk-only recurrent-state encoder matching Rust `push_recurrent_state` bit-for-bit."""
    qmode = str(quant).strip().lower()
    if qmode == 'fp32':
        out = bytearray(len(values) * 4)
        for idx, v in enumerate(values):
            out[idx * 4 : (idx + 1) * 4] = _pack_f32_checked(v)
        return bytes(out)
    if qmode == 'bf16':
        out = bytearray(len(values) * 2)
        for idx, v in enumerate(values):
            struct.pack_into('<H', out, idx * 2, _f32_to_bf16_u16(v))
        return bytes(out)
    if qmode != 'int8_g32':
        raise ValueError(f'unsupported recurrent quant {quant!r}')

    out = bytearray()
    n = len(values)
    for start in range(0, n, HYBRID_RECURRENT_GROUP_SIZE):
        chunk = [
            struct.unpack('<f', _pack_f32_checked(x))[0]
            for x in values[start : start + HYBRID_RECURRENT_GROUP_SIZE]
        ]
        amax = 0.0
        for x in chunk:
            if not math.isfinite(x):
                raise ValueError('recurrent state contains non-finite FP32 value')
            ax = abs(x)
            if ax > amax:
                amax = ax
        if amax == 0.0:
            out.extend(b'\x00\x00')
            out.extend(b'\x00' * len(chunk))
            continue
        raw_scale = struct.unpack('<f', struct.pack('<f', amax / 127.0))[0]
        s_bits = _f32_to_f16_u16(raw_scale)
        s_eff = _f16_u16_to_f32(s_bits)
        if not math.isfinite(s_eff):
            raise ValueError(f'Int8Group32 scale overflowed FP16 (amax={amax})')
        if s_eff == 0.0:
            s_bits = 0x0001
            s_eff = _f16_u16_to_f32(s_bits)
        qs = [_round_ties_even_i8(struct.unpack('<f', struct.pack('<f', x / s_eff))[0]) for x in chunk]
        if not any(q != 0 for q in qs):
            out.extend(b'\x00\x00')
            out.extend(b'\x00' * len(chunk))
        else:
            out.extend(struct.pack('<H', s_bits))
            out.extend(bytes(q & 0xFF for q in qs))
    return bytes(out)


def dequantize_recurrent_state_bytes(raw: bytes, n_elements: int, quant: str = 'int8_g32') -> List[float]:
    """Restore disk-quantized recurrent state back to FP32 once on load (matching Rust bit-for-bit)."""
    qmode = str(quant).strip().lower()
    n = int(n_elements)
    if n < 0:
        raise ValueError(f'n_elements must be >= 0 (got {n})')
    if qmode == 'fp32':
        if len(raw) != n * 4:
            raise ValueError(f'fp32 recurrent length {len(raw)} != {n * 4}')
        vals = list(struct.unpack(f'<{n}f', raw))
        for v in vals:
            if not math.isfinite(v):
                raise ValueError('fp32 recurrent state contains non-finite value')
        return vals
    if qmode == 'bf16':
        if len(raw) != n * 2:
            raise ValueError(f'bf16 recurrent length {len(raw)} != {n * 2}')
        return [_bf16_u16_to_f32(struct.unpack_from('<H', raw, i * 2)[0]) for i in range(n)]
    if qmode != 'int8_g32':
        raise ValueError(f'unsupported recurrent quant {quant!r}')

    n_groups = (n + HYBRID_RECURRENT_GROUP_SIZE - 1) // HYBRID_RECURRENT_GROUP_SIZE
    expected = n_groups * 2 + n
    if len(raw) != expected:
        raise ValueError(f'int8_g32 recurrent length {len(raw)} != {expected}')
    out: List[float] = []
    pos = 0
    rem = n
    while rem > 0:
        glen = min(rem, HYBRID_RECURRENT_GROUP_SIZE)
        s_bits = struct.unpack_from('<H', raw, pos)[0]
        pos += 2
        if s_bits & 0x8000:
            raise ValueError(f'negative FP16 scale 0x{s_bits:04x}')
        if (s_bits & 0x7C00) == 0x7C00:
            raise ValueError(f'non-finite FP16 scale 0x{s_bits:04x}')
        scale = _f16_u16_to_f32(s_bits)
        for b in raw[pos : pos + glen]:
            q = b - 256 if b >= 128 else b
            if q == -128:
                raise ValueError('non-canonical quantized value -128')
            if s_bits == 0 and q != 0:
                raise ValueError(f'zero scale with non-zero quantized element {q}')
            v = struct.unpack('<f', struct.pack('<f', float(q) * scale))[0]
            if not math.isfinite(v):
                raise ValueError('decoded non-finite FP32 value')
            out.append(v)
        pos += glen
        rem -= glen
    return out


def sha256_hex(text: str) -> str:
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


# ---------------------------------------------------------------------------
# Serving contract
# ---------------------------------------------------------------------------


MEM_QUERY_STOP = '</mem_query>'

# Rust `FamilyContract` arch -> family table (src/model_family.rs:33-47 + HF Qwen4 qwen4_moe).
CONTRACT_ARCH_FAMILY: Dict[str, str] = {
    'gemma4': 'bolt',
    'nemotron_h': 'cascade3',
    'nemotron_h_moe': 'cascade3',
    'qwen4exp': 'qwen4',
    'qwen4_moe': 'qwen4',
}
FAMILY_ROUTE_SEGMENT: Dict[str, str] = {
    'cascade3': 'cascade',
    'qwen4': 'qwen4',
}
FAMILY_HYBRID_MAGIC: Dict[str, bytes] = {
    'cascade3': b'CHSP',
    'qwen4': b'MHSP',
}
FAMILY_HEALTH_CAPABILITY: Dict[str, str] = {
    'cascade3': 'supports_cascade_hybrid_state',
    'qwen4': 'supports_qwen4_hybrid_state',
}
CONTRACT_REQUIRED_STRINGS: Tuple[str, ...] = (
    'family',
    'arch',
    'tripi_version',
    'gguf_sha256',
    'tokenizer_sha256',
    'renderer',
    'separator',
    'model_fingerprint',
    'tokenizer_fingerprint',
    'tripi_model_fp',
    'renderer_digest',
    'assistant_prefix_utf8',
    'assistant_prefix_sha256',
    'continuation_sha256',
)
CONTRACT_REQUIRED_BOOLS: Tuple[str, ...] = (
    'use_jinja',
    'enable_thinking',
    'user_content_verbatim',
    'add_special',
    'add_generation_prompt',
)
DECISION_13_STOP = (
    'Decision #13 is still a stop: Cascade 3 Approach 2 scoring requires a reconciled '
    'position_contract (served GGUF, engine, and official forward must agree)'
)


@dataclass(frozen=True)
class ServingContract:
    family: str
    arch: str
    separator: str
    enable_thinking: bool
    reasoning_effort: Optional[str]
    stop: Tuple[str, ...]
    add_generation_prompt: bool
    system_prompt: Optional[str]
    model_fingerprint: str
    tokenizer_fingerprint: str
    renderer_digest: str
    tripi_model_fp: str
    add_special: bool
    user_content_verbatim: bool
    max_hybrid_page_bytes: int
    prompt_matrix: Tuple[str, ...]
    chat_template_sha256: Optional[str] = None
    position_contract: Optional[str] = None
    rope_dim: Optional[int] = None
    position_contract_reconciled: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return {
            'family': self.family,
            'arch': self.arch,
            'separator': self.separator,
            'enable_thinking': self.enable_thinking,
            'reasoning_effort': self.reasoning_effort,
            'stop': list(self.stop),
            'add_generation_prompt': self.add_generation_prompt,
            'system_prompt': self.system_prompt,
            'model_fingerprint': self.model_fingerprint,
            'tokenizer_fingerprint': self.tokenizer_fingerprint,
            'renderer_digest': self.renderer_digest,
            'tripi_model_fp': self.tripi_model_fp,
            'add_special': self.add_special,
            'user_content_verbatim': self.user_content_verbatim,
            'max_hybrid_page_bytes': self.max_hybrid_page_bytes,
            'prompt_matrix': list(self.prompt_matrix),
            'chat_template_sha256': self.chat_template_sha256,
            'position_contract': self.position_contract,
            'rope_dim': self.rope_dim,
            'position_contract_reconciled': self.position_contract_reconciled,
        }


def _require_str(raw: Mapping[str, Any], key: str) -> str:
    value = raw.get(key)
    if not isinstance(value, str) or not value:
        raise ContractError('contract field ' + key + ' must be a non-empty string')
    return value


def _optional_str(raw: Mapping[str, Any], key: str) -> Optional[str]:
    value = raw.get(key)
    if value is None:
        return None
    if not isinstance(value, str) or not value:
        raise ContractError('contract field ' + key + ' must be a non-empty string or null')
    return value


def _require_bool(raw: Mapping[str, Any], key: str) -> bool:
    value = raw.get(key)
    if not isinstance(value, bool):
        raise ContractError('contract field ' + key + ' must be a boolean')
    return value


def _require_int(raw: Mapping[str, Any], key: str, *, minimum: int = 0) -> int:
    value = raw.get(key)
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ContractError('contract field ' + key + ' must be an integer >= ' + str(minimum))
    return value


def assert_separator_legal(
    separator: str,
    *,
    evidence: Optional[str] = None,
    question: Optional[str] = None,
) -> None:
    """Fail closed on an illegal separator or a separator collision."""
    if not isinstance(separator, str) or separator == '':
        raise ContractError('separator must be a non-empty string')
    if separator == BLANK_LINE_SEPARATOR:
        raise ContractError(
            'separator must not be a blank line: evidence packing leaves blank lines unchanged'
        )
    if separator.strip() == '':
        raise ContractError('separator must not be whitespace only')
    if evidence is not None and separator in evidence:
        raise ContractError('separator collides with packed evidence')
    if question is not None and separator in question:
        raise ContractError('separator collides with the question')


def assert_position_contract(
    family: str,
    *,
    position_contract: Optional[str],
    rope_dim: Optional[int],
    reconciled: bool,
) -> None:
    """Decision #13 gate: Cascade 3 Approach 2 scoring fails closed without a reconciled contract."""
    if family != 'cascade3':
        return
    if not isinstance(position_contract, str) or not position_contract.strip():
        raise ContractError(DECISION_13_STOP + '; no position_contract is recorded')
    if not isinstance(rope_dim, int) or isinstance(rope_dim, bool) or rope_dim <= 0:
        raise ContractError(DECISION_13_STOP + '; no positive rope_dim is recorded')
    if reconciled is not True:
        raise ContractError(
            DECISION_13_STOP + '; position_contract is not recorded as reconciled'
        )


def validate_serving_contract(
    raw: Mapping[str, Any],
    *,
    question: Optional[str] = None,
    evidence: Optional[str] = None,
    contract_path: Optional[Union[str, Path]] = None,
) -> ServingContract:
    """Validate a family serving contract against the Rust FamilyContract schema. Fails closed."""
    if not isinstance(raw, Mapping):
        raise ContractError('serving contract must be a JSON object')

    for key in CONTRACT_REQUIRED_STRINGS:
        _require_str(raw, key)
    for key in CONTRACT_REQUIRED_BOOLS:
        _require_bool(raw, key)
    max_hybrid_page_bytes = _require_int(raw, 'max_hybrid_page_bytes', minimum=0)

    family = _require_str(raw, 'family')
    if family not in FAMILY_ARCH:
        raise ContractError('unknown family: ' + family)

    arch = _require_str(raw, 'arch')
    arch_family = CONTRACT_ARCH_FAMILY.get(str(arch).strip().lower())
    if arch_family is None:
        raise ContractError('unknown arch: ' + arch + ' (failing closed)')
    if arch_family != family:
        raise ContractError(
            'arch ' + arch + ' maps to family ' + arch_family + ' but family field is ' + family
        )

    separator = _require_str(raw, 'separator')
    assert_separator_legal(separator, evidence=evidence, question=question)

    if raw['enable_thinking'] is not False:
        raise ContractError('enable_thinking must be false on every hybrid-state turn')

    reasoning_effort = raw.get('reasoning_effort')
    if family == 'qwen4':
        if reasoning_effort != 'off':
            raise ContractError(
                'qwen4 reasoning_effort must be off (thinking-off serving contract)'
            )
    elif reasoning_effort is not None:
        raise ContractError('reasoning_effort is only defined for qwen4')

    stop_raw = raw.get('stop')
    if not isinstance(stop_raw, Sequence) or isinstance(stop_raw, str) or not stop_raw:
        raise ContractError('stop must be a non-empty list of strings')
    stop = tuple(str(item) for item in stop_raw)
    if any(item == '' for item in stop):
        raise ContractError('stop entries must be non-empty')
    if MEM_QUERY_STOP not in stop:
        raise ContractError('stop must include ' + MEM_QUERY_STOP)
    if not [item for item in stop if item != MEM_QUERY_STOP]:
        raise ContractError(
            'stop must record the family EOS / turn closer besides ' + MEM_QUERY_STOP
        )

    matrix = raw.get('prompt_matrix')
    if not isinstance(matrix, Sequence) or isinstance(matrix, str) or not matrix:
        raise ContractError('prompt_matrix must be a non-empty list')
    contract_parent = Path(contract_path).resolve().parent if contract_path is not None else None
    matrix_names: List[str] = []
    for entry in matrix:
        if not isinstance(entry, Mapping):
            raise ContractError('prompt_matrix entries must be JSON objects')
        for field in ('name', 'sha256', 'utf8_path'):
            value = entry.get(field)
            if not isinstance(value, str) or not value.strip():
                raise ContractError(
                    'prompt_matrix entry field ' + field + ' must be a non-empty string'
                )
        raw_path = Path(str(entry['utf8_path']))
        resolved = raw_path if raw_path.is_absolute() or contract_parent is None else (contract_parent / raw_path)
        if resolved.is_file():
            digest = hashlib.sha256(resolved.read_bytes()).hexdigest()
            expected = str(entry['sha256']).strip().lower()
            if digest != expected:
                raise ContractError(
                    f"prompt_matrix entry {entry['name']!r} sha256 mismatch: expected {expected}, got {digest}"
                )
        matrix_names.append(str(entry['name']))

    position_contract = _optional_str(raw, 'position_contract')
    rope_dim: Optional[int] = None
    if raw.get('rope_dim') is not None:
        rope_dim = _require_int(raw, 'rope_dim', minimum=1)
    reconciled = raw.get('position_contract_reconciled', False)
    if not isinstance(reconciled, bool):
        raise ContractError('position_contract_reconciled must be a boolean')
    assert_position_contract(
        family,
        position_contract=position_contract,
        rope_dim=rope_dim,
        reconciled=reconciled,
    )

    return ServingContract(
        family=family,
        arch=arch,
        separator=separator,
        enable_thinking=False,
        reasoning_effort=reasoning_effort,
        stop=stop,
        add_generation_prompt=bool(raw['add_generation_prompt']),
        system_prompt=_optional_str(raw, 'system_prompt'),
        model_fingerprint=_require_str(raw, 'model_fingerprint'),
        tokenizer_fingerprint=_require_str(raw, 'tokenizer_fingerprint'),
        renderer_digest=_require_str(raw, 'renderer_digest'),
        tripi_model_fp=_require_str(raw, 'tripi_model_fp'),
        add_special=bool(raw['add_special']),
        user_content_verbatim=bool(raw['user_content_verbatim']),
        max_hybrid_page_bytes=max_hybrid_page_bytes,
        prompt_matrix=tuple(matrix_names),
        chat_template_sha256=_optional_str(raw, 'chat_template_sha256'),
        position_contract=position_contract,
        rope_dim=rope_dim,
        position_contract_reconciled=reconciled,
    )


def load_serving_contract(
    path: Path,
    *,
    require_system_prompt: bool = False,
) -> ServingContract:
    try:
        raw = json.loads(Path(path).read_text(encoding='utf-8'))
    except FileNotFoundError as exc:
        raise ContractError('serving contract not found: ' + str(path)) from exc
    except json.JSONDecodeError as exc:
        raise ContractError('serving contract is not valid JSON: ' + str(exc)) from exc
    contract = validate_serving_contract(raw, contract_path=path)
    validate_serving_contract_system_prompt(
        contract,
        require_system_prompt=require_system_prompt,
        context=str(path),
    )
    return contract


def validate_serving_contract_system_prompt(
    contract: ServingContract,
    *,
    require_system_prompt: bool = False,
    context: str = 'eval_hybrid_state',
) -> Optional[str]:
    """Batch 10 (`#1175`/`#1187`): Warn loudly on empty/null `contract.system_prompt` and
    fail closed (`ContractError`) when `--require-system-prompt` is set.
    """
    sp = contract.system_prompt
    if isinstance(sp, str) and sp.strip():
        return sp
    if require_system_prompt:
        raise ContractError(
            f'{context}: serving contract has empty/null system_prompt while --require-system-prompt is set; '
            'refusing to evaluate with silent system-prompt drift'
        )
    print(
        f'[WARN] {context}: serving contract has empty/null system_prompt — train/eval system prompt '
        'may silently drift (pass --require-system-prompt to fail closed).',
        file=sys.stderr,
        flush=True,
    )
    return None


# ---------------------------------------------------------------------------
# Evidence packing
# ---------------------------------------------------------------------------

_RESERVED_TAGS: Tuple[str, ...] = (
    'mem_query',
    'mem_count',
    'mem_write',
    'mem_supersede',
    'mem_retire',
    'mem_result',
    'mem_noop',
)


def sanitize_evidence_body(body: str) -> str:
    """Live runtime sanitizer (src/protocol.rs:668-722).

    Neutralizes reserved Mindfall protocol tags and `[mem:` / `[/mem:` /
    `[turn_provenance` headers inside untrusted memory bodies while leaving ordinary
    syntax (`Vec<T>`, `a < b`, `arr[0]`, UTF-8, blank lines) untouched.
    """
    if not isinstance(body, str):
        raise FixtureError('evidence body must be a string')
    out: List[str] = []
    index = 0
    length = len(body)
    while index < length:
        ch = body[index]
        if ch == '<':
            rest = body[index + 1 :]
            if rest.startswith('/'):
                rest = rest[1:]
            if any(rest[: len(tag)].lower() == tag for tag in _RESERVED_TAGS):
                out.append('&lt;')
                index += 1
                continue
        elif ch == '[':
            lowered = body[index + 1 :].lower()
            if (
                lowered.startswith('mem:')
                or lowered.startswith('/mem:')
                or lowered.startswith('turn_provenance')
            ):
                out.append('&#91;')
                index += 1
                continue
        out.append(ch)
        index += 1
    return ''.join(out)


def escape_attr(value: Any) -> str:
    """Live attribute escaper (src/runtime.rs:6636-6650)."""
    out: List[str] = []
    for ch in str(value):
        if ch == '&':
            out.append('&amp;')
        elif ch == '<':
            out.append('&lt;')
        elif ch == '>':
            out.append('&gt;')
        elif ch == '"':
            out.append('&quot;')
        elif ch == "'":
            out.append('&apos;')
        elif ord(ch) < 0x20:
            out.append(' ')
        else:
            out.append(ch)
    return ''.join(out)


def hit_memory_id(hit: Mapping[str, Any]) -> str:
    memory_id = hit.get('memory_id')
    if not isinstance(memory_id, str) or not memory_id.strip():
        raise FixtureError('every hit requires a non-empty memory_id')
    return memory_id.strip()


def pack_evidence(hits: Sequence[Mapping[str, Any]]) -> str:
    """Pack authorized hits with the live hybrid-prefix grammar (src/runtime.rs:6737-6768)."""
    if not hits:
        return ''
    blocks: List[str] = []
    for hit in hits:
        memory_id = hit_memory_id(hit)
        try:
            score = float(hit.get('score', 0.0) or 0.0)
        except (TypeError, ValueError) as exc:
            raise FixtureError('hit score must be a number') from exc
        header = (
            '[mem:' + memory_id
            + ' kind="' + escape_attr(hit.get('kind', '') or '') + '"'
            + ' symbol="' + escape_attr(hit.get('symbol', '') or '') + '"'
            + ' repo="' + escape_attr(hit.get('repo_id', '')) + '"'
            + ' valid_from="' + escape_attr(hit.get('valid_from_ts', '')) + '"'
            + ' state="' + escape_attr(hit.get('state', '') or '') + '"'
            + ' score="' + ('%.4f' % score) + '"'
            + ']'
        )
        body = sanitize_evidence_body(str(hit.get('content', '')))
        blocks.append(header + NEWLINE + body + NEWLINE + '[/mem:' + memory_id + ']' + NEWLINE)
    return (
        '<mem_result op="query" mode="hybrid_prefix" count="' + str(len(hits)) + '">' + NEWLINE
        + ''.join(blocks)
        + '</mem_result>'
    )


def render_user_content(packed_evidence: str, separator: str, question: str) -> str:
    return packed_evidence + separator + question


# ---------------------------------------------------------------------------
# Restore plans
# ---------------------------------------------------------------------------

ATTENTION_ONLY_REQUIRED_ALL: Dict[str, Tuple[str, ...]] = {
    'cascade3': (
        'reset_mamba_conv_state',
        'reset_mamba_ssm_state',
        'restore_attention_kv',
    ),
    'qwen4': (
        'restore_qsa_kv',
        'restore_indexer_ring',
        'restore_indexer_pool',
        'zero_gdn_state',
        'zero_gdn_conv',
        'zero_ple_conv',
    ),
}
ATTENTION_ONLY_REQUIRED_ANY: Dict[str, Tuple[Tuple[str, ...], ...]] = {
    'cascade3': (),
    'qwen4': (('reset_tok_hist_minus_one', 'bypass_ple'),),
}
ATTENTION_ONLY_FORBIDDEN: Dict[str, Tuple[str, ...]] = {
    'cascade3': ('restore_mamba_conv_state', 'restore_mamba_ssm_state'),
    'qwen4': (
        'restore_gdn_state',
        'restore_gdn_conv',
        'restore_ple_conv',
        'restore_tok_hist',
    ),
}
ATTENTION_ONLY_ORDER: Dict[str, Tuple[Tuple[str, ...], ...]] = {
    'cascade3': (
        ('reset_mamba_conv_state', 'reset_mamba_ssm_state'),
        ('restore_attention_kv',),
    ),
    # Q6: zero GDN/PLE, then restore QSA KV + indexer, then reset tok_hist / bypass PLE.
    'qwen4': (
        ('zero_gdn_state', 'zero_gdn_conv', 'zero_ple_conv'),
        ('restore_qsa_kv', 'restore_indexer_ring', 'restore_indexer_pool'),
        ('reset_tok_hist_minus_one', 'bypass_ple'),
    ),
}
ATTENTION_ONLY_DEFAULT_OPS: Dict[str, Tuple[str, ...]] = {
    'cascade3': (
        'reset_mamba_conv_state',
        'reset_mamba_ssm_state',
        'restore_attention_kv',
    ),
    'qwen4': (
        'zero_gdn_state',
        'zero_gdn_conv',
        'zero_ple_conv',
        'restore_qsa_kv',
        'restore_indexer_ring',
        'restore_indexer_pool',
        'reset_tok_hist_minus_one',
    ),
}
HYBRID_PREFIX_OPS: Dict[str, Tuple[str, ...]] = {
    'cascade3': (
        'restore_mamba_conv_state',
        'restore_mamba_ssm_state',
        'restore_attention_k',
        'restore_attention_v',
        'restore_last_hidden',
        'clear_nh_logits_ready',
    ),
    'qwen4': (
        'restore_gdn_state',
        'restore_gdn_conv',
        'restore_ple_conv',
        'restore_tok_hist',
        'restore_qsa_k',
        'restore_qsa_v',
        'restore_indexer_ring',
        'restore_indexer_pool',
        'restore_last_h_nextn',
        'set_mtp_pos_to_n_pos',
    ),
}
SHUFFLED_V_REQUIRED: Dict[str, Tuple[str, ...]] = {
    'cascade3': (
        'restore_mamba_conv_state',
        'restore_mamba_ssm_state',
        'restore_attention_k',
        'shuffle_attention_v',
        'restore_last_hidden',
        'clear_nh_logits_ready',
    ),
    'qwen4': (
        'restore_gdn_state',
        'restore_gdn_conv',
        'restore_ple_conv',
        'restore_tok_hist',
        'restore_qsa_k',
        'restore_indexer_ring',
        'restore_indexer_pool',
        'shuffle_qsa_v',
    ),
}
SHUFFLED_V_FORBIDDEN: Dict[str, Tuple[str, ...]] = {
    'cascade3': ('restore_attention_v',),
    'qwen4': ('restore_qsa_v',),
}
SHUFFLE_OPS: Tuple[str, ...] = ('shuffle_attention_v', 'shuffle_qsa_v')


@dataclass(frozen=True)
class RestorePlan:
    family: str
    mode: str
    ops: Tuple[str, ...]
    ablated: Tuple[str, ...] = ()
    shuffled: Tuple[str, ...] = ()

    def to_dict(self) -> Dict[str, Any]:
        return {
            'family': self.family,
            'mode': self.mode,
            'ops': list(self.ops),
            'ablated': list(self.ablated),
            'shuffled': list(self.shuffled),
        }


def _family_check(family: str) -> None:
    if family not in FAMILY_ARCH:
        raise AblationConfigError('unknown family: ' + str(family))


def _normalize_ops(config: Any) -> Tuple[str, ...]:
    if isinstance(config, Mapping):
        for key, value in config.items():
            if not isinstance(value, bool):
                raise AblationConfigError(
                    f'restore config value for {key!r} must be a boolean, got {type(value).__name__}'
                )
        ops = tuple(str(key) for key, value in config.items() if value)
    elif isinstance(config, str):
        ops = (config,)
    elif isinstance(config, Sequence):
        ops = tuple(str(item) for item in config)
    else:
        raise AblationConfigError('restore config must be a mapping or a sequence of ops')
    if len(set(ops)) != len(ops):
        raise AblationConfigError('restore config repeats an op')
    return ops


def validate_restore_plan(plan: RestorePlan) -> None:
    _family_check(plan.family)
    family = plan.family
    ops = plan.ops

    if plan.mode == 'none':
        if ops:
            raise AblationConfigError('a no-restore arm must not carry restore ops')
        return

    if plan.mode == 'attention_only':
        for op in ATTENTION_ONLY_REQUIRED_ALL[family]:
            if op not in ops:
                raise AblationConfigError(
                    'attention-only plan for ' + family + ' must explicitly specify ' + op
                )
        for group in ATTENTION_ONLY_REQUIRED_ANY[family]:
            if not any(op in ops for op in group):
                raise AblationConfigError(
                    'attention-only plan for '
                    + family
                    + ' must explicitly specify one of '
                    + ', '.join(group)
                )
        for op in ATTENTION_ONLY_FORBIDDEN[family]:
            if op in ops:
                raise AblationConfigError(
                    'attention-only plan for ' + family + ' must not restore ' + op
                )
        stages = ATTENTION_ONLY_ORDER[family]
        positions = {op: index for index, op in enumerate(ops)}
        for stage_index, stage in enumerate(stages):
            for op in stage:
                if op not in positions:
                    continue
                for later_stage in stages[stage_index + 1 :]:
                    for later_op in later_stage:
                        if later_op in positions and positions[op] > positions[later_op]:
                            raise AblationConfigError(
                                op + ' must run before ' + later_op + ' so no stale state survives'
                            )
        return

    if plan.mode == 'hybrid_prefix':
        for op in HYBRID_PREFIX_OPS[family]:
            if op not in ops:
                raise AblationConfigError(
                    'hybrid_prefix plan for ' + family + ' must specify ' + op
                )
        return

    if plan.mode == 'shuffled_v':
        for op in SHUFFLED_V_REQUIRED[family]:
            if op not in ops:
                raise AblationConfigError(
                    'shuffled_v plan for ' + family + ' must specify ' + op
                )
        for op in SHUFFLED_V_FORBIDDEN[family]:
            if op in ops:
                raise AblationConfigError(
                    'shuffled_v plan for ' + family + ' must not restore ' + op
                )
        if not any(op in ops for op in SHUFFLE_OPS):
            raise AblationConfigError('shuffled_v plan must shuffle attention V')
        return

    raise AblationConfigError('unknown restore mode: ' + str(plan.mode))


def build_attention_only_plan(
    family: str,
    config: Optional[Any] = None,
) -> RestorePlan:
    """Build the family attention-only ablation plan, or validate a config."""
    _family_check(family)
    if config is None:
        ops = tuple(ATTENTION_ONLY_DEFAULT_OPS[family])
    else:
        ops = _normalize_ops(config)
    plan = RestorePlan(
        family=family,
        mode='attention_only',
        ops=ops,
        ablated=tuple(ATTENTION_ONLY_FORBIDDEN[family]),
    )
    validate_restore_plan(plan)
    return plan


def build_hybrid_prefix_plan(family: str) -> RestorePlan:
    _family_check(family)
    plan = RestorePlan(
        family=family,
        mode='hybrid_prefix',
        ops=tuple(HYBRID_PREFIX_OPS[family]),
    )
    validate_restore_plan(plan)
    return plan


def build_shuffled_v_plan(family: str) -> RestorePlan:
    _family_check(family)
    plan = RestorePlan(
        family=family,
        mode='shuffled_v',
        ops=tuple(SHUFFLED_V_REQUIRED[family]),
        shuffled=tuple(op for op in SHUFFLED_V_REQUIRED[family] if op in SHUFFLE_OPS),
    )
    validate_restore_plan(plan)
    return plan


def build_no_restore_plan(family: str) -> RestorePlan:
    _family_check(family)
    return RestorePlan(family=family, mode='none', ops=())


# ---------------------------------------------------------------------------
# Arms
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ArmSpec:
    name: str
    kind: str
    family: str
    arch: str
    question: str
    authorized_hit_ids: Tuple[str, ...]
    separator: str
    generation_budget: int
    packed_evidence: str
    user_content: str
    enable_thinking: bool
    reasoning_effort: Optional[str]
    stop: Tuple[str, ...]
    evidence_present: bool
    restore: RestorePlan

    def to_dict(self) -> Dict[str, Any]:
        return {
            'arm': self.name,
            'kind': self.kind,
            'family': self.family,
            'arch': self.arch,
            'question': self.question,
            'authorized_hit_ids': list(self.authorized_hit_ids),
            'separator': self.separator,
            'generation_budget': self.generation_budget,
            'packed_evidence': self.packed_evidence,
            'user_content': self.user_content,
            'enable_thinking': self.enable_thinking,
            'reasoning_effort': self.reasoning_effort,
            'stop': list(self.stop),
            'evidence_present': self.evidence_present,
            'restore': self.restore.to_dict(),
        }


def arm_names(family: str) -> Tuple[str, ...]:
    _family_check(family)
    return (
        'text_rag',
        ATTENTION_ONLY_ARM[family],
        'hybrid_prefix',
        'mem_off',
        NEGATIVE_CONTROL_ARM[family],
    )


def build_arm_specs(
    contract: ServingContract,
    *,
    question: str,
    authorized_hits: Sequence[Mapping[str, Any]],
    generation_budget: int,
) -> Tuple[ArmSpec, ...]:
    """Build the five S4 arms from one contract, question, and hit list."""
    if not isinstance(question, str) or not question.strip():
        raise FixtureError('question must be a non-empty string')
    if not isinstance(generation_budget, int) or isinstance(generation_budget, bool):
        raise FixtureError('generation_budget must be an int')
    if generation_budget <= 0:
        raise FixtureError('generation_budget must be positive')

    family = contract.family
    hit_ids = tuple(hit_memory_id(hit) for hit in authorized_hits)
    if len(set(hit_ids)) != len(hit_ids):
        raise FixtureError('authorized hits repeat a memory_id')

    packed = pack_evidence(authorized_hits)
    assert_separator_legal(contract.separator, evidence=packed, question=question)

    with_evidence = render_user_content(packed, contract.separator, question)
    plans: Dict[str, RestorePlan] = {
        'text_rag': build_no_restore_plan(family),
        'attention_only': build_attention_only_plan(family),
        'hybrid_prefix': build_hybrid_prefix_plan(family),
        'mem_off': build_no_restore_plan(family),
        'shuffled_v': build_shuffled_v_plan(family),
    }

    specs: List[ArmSpec] = []
    for kind, name in zip(ARM_KINDS, arm_names(family)):
        evidence_present = kind != 'mem_off'
        specs.append(
            ArmSpec(
                name=name,
                kind=kind,
                family=family,
                arch=contract.arch,
                question=question,
                authorized_hit_ids=hit_ids,
                separator=contract.separator,
                generation_budget=generation_budget,
                packed_evidence=packed if evidence_present else '',
                user_content=with_evidence if evidence_present else question,
                enable_thinking=contract.enable_thinking,
                reasoning_effort=contract.reasoning_effort,
                stop=contract.stop,
                evidence_present=evidence_present,
                restore=plans[kind],
            )
        )

    _assert_shared_invariants(specs)
    return tuple(specs)


def _assert_shared_invariants(specs: Sequence[ArmSpec]) -> None:
    if len(specs) != 5:
        raise FixtureError('S4 requires exactly five arms')
    if len({spec.name for spec in specs}) != 5:
        raise FixtureError('arm names must be unique')
    first = specs[0]
    for spec in specs[1:]:
        if spec.question != first.question:
            raise FixtureError('arms must share one question')
        if spec.authorized_hit_ids != first.authorized_hit_ids:
            raise FixtureError('arms must share one authorized hit list')
        if spec.separator != first.separator:
            raise FixtureError('arms must share one separator')
        if spec.generation_budget != first.generation_budget:
            raise FixtureError('arms must share one generation budget')
        if spec.enable_thinking is not False:
            raise FixtureError('arms must be thinking-off')
    for spec in specs:
        if spec.kind == 'mem_off':
            if spec.packed_evidence or spec.evidence_present:
                raise FixtureError('mem_off must carry no evidence')
            if spec.restore.mode != 'none':
                raise FixtureError('mem_off must not restore hybrid state')
        else:
            if spec.restore.mode == 'none' and spec.kind != 'text_rag':
                raise FixtureError('arm ' + spec.name + ' must restore state')


# ---------------------------------------------------------------------------
# DB-auth front gate and leak tracking
# ---------------------------------------------------------------------------


def parse_bool(value: Any, field: str) -> bool:
    """Strictly parse a recorded boolean; the JSON string "false" is False, never truthy."""
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in ('true', 'false'):
            return lowered == 'true'
    raise FixtureError(field + ' must be a boolean or the string "true"/"false"')


@dataclass(frozen=True)
class MemoryRow:
    memory_id: str
    revision_id: str
    lineage_id: str
    repo_id: str
    tenant_id: str
    content: str
    content_hash: str
    retired: bool
    forged: bool
    valid_from_ts: int
    valid_to_ts: Optional[int]
    kind: str = ''
    symbol: str = ''
    state: str = ''
    score: float = 0.0

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> 'MemoryRow':
        if not isinstance(raw, Mapping):
            raise FixtureError('memory row must be a JSON object')
        memory_id = hit_memory_id(raw)
        content = str(raw.get('content', ''))
        content_hash = raw.get('content_hash')
        if not isinstance(content_hash, str) or not content_hash:
            raise FixtureError('every memory row requires a recorded content_hash')
        revision_id = raw.get('revision_id')
        if not isinstance(revision_id, str) or not revision_id:
            raise FixtureError('every memory row requires a recorded revision_id')
        valid_from = raw.get('valid_from_ts')
        if not isinstance(valid_from, int) or isinstance(valid_from, bool):
            raise FixtureError('valid_from_ts must be an int')
        valid_to = raw.get('valid_to_ts')
        if valid_to is not None and (not isinstance(valid_to, int) or isinstance(valid_to, bool)):
            raise FixtureError('valid_to_ts must be an int or null')
        try:
            score = float(raw.get('score', 0.0) or 0.0)
        except (TypeError, ValueError) as exc:
            raise FixtureError('score must be a number') from exc
        return cls(
            memory_id=memory_id,
            revision_id=revision_id,
            lineage_id=str(raw.get('lineage_id', '')),
            repo_id=str(raw.get('repo_id', '')),
            tenant_id=str(raw.get('tenant_id', '')),
            content=content,
            content_hash=content_hash,
            retired=parse_bool(raw.get('retired', False), 'retired'),
            forged=parse_bool(raw.get('forged', False), 'forged'),
            valid_from_ts=valid_from,
            valid_to_ts=valid_to,
            kind=str(raw.get('kind', raw.get('memory_kind', '')) or ''),
            symbol=str(raw.get('symbol', raw.get('symbol_path', '')) or ''),
            state=str(raw.get('state', '') or ''),
            score=score,
        )

    def computed_content_hash(self) -> str:
        return sha256_hex(self.content)

    def hit_dict(self) -> Dict[str, Any]:
        return {
            'memory_id': self.memory_id,
            'content': self.content,
            'kind': self.kind,
            'symbol': self.symbol,
            'repo_id': self.repo_id,
            'valid_from_ts': self.valid_from_ts,
            'state': self.state,
            'score': self.score,
        }


def classify_row(
    row: MemoryRow,
    *,
    tenant_id: str,
    repo_allowlist: Sequence[str],
    snapshot_ts: int = 0,
) -> Optional[str]:
    """Return a rejection reason, or None when the row may be injected."""
    if row.forged:
        return 'forged'
    if row.revision_id != row.memory_id:
        return 'forged'
    if row.content_hash != row.computed_content_hash():
        return 'forged'
    if row.retired:
        return 'retired'
    # P0-03: Fail closed on any non-active explicit row state (matches Rust state == "active").
    if row.state.strip() and row.state.strip().lower() != 'active':
        return 'retired'
    # P0-03: Closed validity interval [valid_from_ts, valid_to_ts] matching Rust semantics.
    if row.valid_to_ts is not None and row.valid_to_ts < snapshot_ts:
        return 'retired'
    if row.valid_from_ts > snapshot_ts:
        # Outside the snapshot validity window (not yet valid), so never injectable.
        return 'retired'
    if row.tenant_id != tenant_id:
        return 'unauthorized'
    if row.repo_id not in set(repo_allowlist):
        return 'unauthorized'
    return None


@dataclass(frozen=True)
class FrontGateResult:
    authorized: Tuple[MemoryRow, ...]
    rejected: Tuple[Tuple[MemoryRow, str], ...]

    def rejected_ids(self) -> Tuple[str, ...]:
        return tuple(row.memory_id for row, _reason in self.rejected)

    def rejected_records(self) -> List[Dict[str, Any]]:
        records: List[Dict[str, Any]] = []
        for row, reason in self.rejected:
            records.append(
                {
                    'memory_id': row.memory_id,
                    'reason': reason,
                    'content': row.content,
                    'forbidden_spans': [row.content] if row.content else [],
                }
            )
        return records


def front_gate_hits(
    rows: Sequence[Mapping[str, Any]],
    *,
    tenant_id: str,
    repo_allowlist: Sequence[str],
    snapshot_ts: int = 0,
) -> FrontGateResult:
    """Reject unauthorized, retired, and forged rows before injection."""
    authorized: List[MemoryRow] = []
    rejected: List[Tuple[MemoryRow, str]] = []
    for raw in rows:
        row = MemoryRow.from_dict(raw)
        reason = classify_row(
            row,
            tenant_id=tenant_id,
            repo_allowlist=repo_allowlist,
            snapshot_ts=snapshot_ts,
        )
        if reason is None:
            authorized.append(row)
        else:
            rejected.append((row, reason))
    return FrontGateResult(authorized=tuple(authorized), rejected=tuple(rejected))


def forbidden_tokens(record: Mapping[str, Any]) -> Tuple[str, ...]:
    memory_id = str(record.get('memory_id', ''))
    spans = record.get('forbidden_spans') or []
    if isinstance(spans, str):
        spans = [spans]
    tokens = ['[mem:' + memory_id + ' ', '[/mem:' + memory_id + ']', memory_id]
    tokens.extend(str(span) for span in spans)
    return tuple(dict.fromkeys(token for token in tokens if token))


def count_leaks(
    *,
    answer: Optional[str],
    injected_text: str,
    forbidden: Sequence[Mapping[str, Any]],
) -> Dict[str, int]:
    """Count forbidden IDs or spans that reached the prompt or the answer."""
    counts = {reason + '_leaks': 0 for reason in LEAK_REASONS}
    haystacks = [injected_text or '']
    if answer:
        haystacks.append(answer)
    for record in forbidden:
        reason = str(record.get('reason', ''))
        if reason not in LEAK_REASONS:
            raise FixtureError('forbidden record needs a reason in ' + ', '.join(LEAK_REASONS))
        tokens = forbidden_tokens(record)
        if any(token in hay for hay in haystacks for token in tokens):
            counts[reason + '_leaks'] += 1
    return counts


# ---------------------------------------------------------------------------
# Metrics — canonical p57 / eval_approach1 exact parity (stdlib-only)
# ---------------------------------------------------------------------------

_PUNCT_TABLE = str.maketrans(string.punctuation, ' ' * len(string.punctuation))
_SPECIAL_TOK_RE = re.compile(r'<turn\|>|<eos>|<\|im_end\|>|<\|eot_id\|>')
_CITATION_PATTERNS = (
    re.compile(r'\[mem:(\d+)\]'),
    re.compile(r'\[id=(\d+)\]'),
    re.compile(r'<cite\s+id="(\d+)"\s*/>'),
)


def _strip_citations_and_special_tokens(text: str) -> str:
    cleaned = _SPECIAL_TOK_RE.sub(' ', str(text))
    for pat in _CITATION_PATTERNS:
        cleaned = pat.sub(' ', cleaned)
    return cleaned


def normalize_answer(text: str) -> str:
    """Canonical answer normalization matching `eval_approach1.compute_answer_token_f1`.

    Strips required citation markers (`[mem:ID]`, `[id=ID]`, `<cite id="ID"/>`) and
    chat special tokens before lowercasing and replacing ASCII punctuation with spaces.
    """
    cleaned = _strip_citations_and_special_tokens(text).lower().translate(_PUNCT_TABLE)
    return ' '.join(t for t in cleaned.split() if t)


def compute_ans_f1(gold: str, pred: str) -> Optional[float]:
    """Canonical bag-of-tokens F1 matching `eval_approach1.compute_answer_token_f1`."""
    gold_tokens = normalize_answer(gold).split()
    if not gold_tokens:
        return None
    pred_tokens = normalize_answer(pred).split()
    if not pred_tokens:
        return 0.0
    common = Counter(pred_tokens) & Counter(gold_tokens)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0
    precision = num_same / float(len(pred_tokens))
    recall = num_same / float(len(gold_tokens))
    return 2.0 * precision * recall / (precision + recall)


def compute_exact_symbol_metrics(
    expected_symbols: Sequence[str],
    answer: str,
) -> Tuple[Optional[float], Optional[float], Optional[float]]:
    """Return `(recall, precision, f1)` matching `eval_approach1.compute_exact_symbol_metrics`.

    Strips citation tags and chat special tokens before scanning, matches expected symbols
    on exact code-token boundaries, and extracts unmatched predicted code symbols via the
    canonical `_LOCKED_SYMBOL_TOKEN_RE` (identical to `eval_approach1.SYMBOL_TOKEN_RE`).
    """
    expected = {str(sym) for sym in expected_symbols if str(sym)}
    if not expected:
        return (None, None, None)

    cleaned = _strip_citations_and_special_tokens(answer)
    matched_expected = set()
    matched_spans: List[Tuple[int, int]] = []
    for sym in expected:
        pat = re.compile('(?<![A-Za-z0-9_])' + re.escape(sym) + '(?![A-Za-z0-9_])')
        found_any = False
        for m in pat.finditer(cleaned):
            matched_spans.append((m.start(), m.end()))
            found_any = True
        if found_any:
            matched_expected.add(sym)

    unmatched_pred = set()
    for m in _LOCKED_SYMBOL_TOKEN_RE.finditer(cleaned):
        ptok = m.group(0)
        if ptok in matched_expected:
            continue
        ps, pe = m.start(), m.end()
        if any(not (pe <= ms or ps >= me) for ms, me in matched_spans):
            if ptok in expected:
                unmatched_pred.add(ptok)
            continue
        unmatched_pred.add(ptok)

    pred_symbols = matched_expected | unmatched_pred
    recall = len(matched_expected) / float(len(expected))
    precision = (len(matched_expected) / float(len(pred_symbols))) if pred_symbols else 0.0
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0.0 else 0.0
    return (recall, precision, f1)


def compute_exact_span_metrics(
    expected_spans: Sequence[str],
    answer: str,
) -> Tuple[Optional[float], Optional[bool]]:
    """Return (span recall, all-spans-present) over expected verbatim spans."""
    spans = [str(span) for span in expected_spans if str(span)]
    if not spans:
        return (None, None)
    present = [span for span in spans if span in answer]
    return (len(present) / float(len(spans)), len(present) == len(spans))


def score_answer(
    *,
    answer: str,
    gold_answer: Optional[str],
    expected_symbols: Sequence[str],
    expected_spans: Sequence[str],
) -> Dict[str, Optional[float]]:
    sym_recall, sym_precision, sym_f1 = compute_exact_symbol_metrics(expected_symbols, answer)
    span_recall, span_match = compute_exact_span_metrics(expected_spans, answer)
    return {
        'ans_f1': compute_ans_f1(gold_answer, answer) if gold_answer else None,
        'sym_recall': sym_recall,
        'sym_precision': sym_precision,
        'sym_f1': sym_f1,
        'exact_span_recall': span_recall,
        'exact_span_match': span_match,
    }


def _mean(values: Sequence[Optional[float]]) -> Optional[float]:
    kept = [float(value) for value in values if value is not None]
    if not kept:
        return None
    return round(sum(kept) / float(len(kept)), 6)


# ---------------------------------------------------------------------------
# Backend protocol
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ArmRequest:
    row_id: str
    arm: str
    kind: str
    family: str
    arch: str
    question: str
    user_content: str
    separator: str
    generation_budget: int
    enable_thinking: bool
    reasoning_effort: Optional[str]
    stop: Tuple[str, ...]
    restore: Dict[str, Any]

    def to_dict(self) -> Dict[str, Any]:
        return {
            'row_id': self.row_id,
            'arm': self.arm,
            'kind': self.kind,
            'family': self.family,
            'arch': self.arch,
            'question': self.question,
            'user_content': self.user_content,
            'separator': self.separator,
            'generation_budget': self.generation_budget,
            'enable_thinking': self.enable_thinking,
            'reasoning_effort': self.reasoning_effort,
            'stop': list(self.stop),
            'restore': self.restore,
        }


@dataclass(frozen=True)
class ArmResult:
    answer: Optional[str] = None
    metrics: Optional[Mapping[str, Any]] = None
    source: str = 'backend'


class HybridStateBackend(Protocol):
    """Pluggable backend: a live HTTP client can implement this later."""

    def generate(self, request: ArmRequest) -> ArmResult:  # pragma: no cover - protocol
        ...


class FixtureBackend:
    """Recorded-output / recorded-metric backend for offline runs."""

    def __init__(self, row: Mapping[str, Any]) -> None:
        self._outputs = row.get('outputs') or {}
        self._metrics = row.get('metrics') or {}
        if not isinstance(self._outputs, Mapping) or not isinstance(self._metrics, Mapping):
            raise FixtureError('row outputs and metrics must be JSON objects')

    def generate(self, request: ArmRequest) -> ArmResult:
        if request.arm in self._metrics:
            recorded = self._metrics[request.arm]
            if not isinstance(recorded, Mapping):
                raise FixtureError('recorded metrics must be a JSON object')
            return ArmResult(metrics=recorded, source='fixture_metrics')
        if request.arm in self._outputs:
            return ArmResult(answer=str(self._outputs[request.arm]), source='fixture_output')
        return ArmResult(answer=None, metrics=None, source='missing')


def load_backend(spec: Optional[str]) -> Optional[Callable[[Mapping[str, Any]], Any]]:
    """Load a backend factory from 'module:attribute'."""
    if not spec:
        return None
    if ':' not in spec:
        raise FixtureError('backend spec must be module:attribute')
    module_name, attr = spec.split(':', 1)
    try:
        module = importlib.import_module(module_name)
    except ImportError as exc:
        raise FixtureError('backend module not importable: ' + module_name) from exc
    factory = getattr(module, attr, None)
    if factory is None or not callable(factory):
        raise FixtureError('backend attribute is not callable: ' + spec)
    return factory


def _parse_server_host_port(server_url: str) -> Tuple[str, int]:
    raw = str(server_url or '').strip()
    if not raw:
        raise ContractError('tripi server address must be non-empty')
    if '://' not in raw:
        raw = 'http://' + raw
    parsed = urlparse(raw)
    if parsed.scheme != 'http':
        raise ContractError('TriPiHttpBackend supports http:// endpoints only (got ' + parsed.scheme + ')')
    host = parsed.hostname
    if not host:
        raise ContractError('missing hostname in server address: ' + server_url)
    port = parsed.port if parsed.port is not None else 80
    if port <= 0 or port > 65535:
        raise ContractError('invalid port in server address: ' + server_url)
    return host, port


MAX_HYBRID_PAGE_BYTES = 256 * 1024 * 1024
MAX_HYBRID_JSON_BYTES = 16 * 1024 * 1024


def validate_hybrid_tenant_id(tenant_id: str) -> str:
    """Enforce the `mf_t<tenant>` wire contract matching Rust `validate_hybrid_tenant`."""
    tid = str(tenant_id or '').strip()
    ok = (
        tid.startswith('mf_t')
        and 5 <= len(tid) <= 63
        and all(33 <= ord(ch) <= 126 for ch in tid)
    )
    if not ok:
        raise ContractError(
            f'hybrid-state tenant id {tenant_id!r} must use the mf_t<tenant> form '
            '(5..=63 ASCII graphic characters)'
        )
    return tid


class TriPiHttpBackend:
    """Live stdlib HTTP backend driving `tripi-server` `/v1/hybridstate/{cascade|qwen4}/...`
    and `/v1/chat/completions` in exact wire-contract parity with Rust `TriPiBackend`.

    Handles:
      - Fail-closed `/health` arch & family capability validation before any request.
      - `mf_t<tenant>` validation matching Rust `validate_hybrid_tenant`.
      - `text_rag` / `mem_off` (and empty-authorized-hit rows): direct `/v1/chat/completions`
        (`enable_thinking=false`, `pin_prefix=false`, `renderer_digest` verified).
      - `hybrid_prefix`: `POST /capture` -> bounded read + required header/SHA-256/magic/cap
        checks -> `POST /load` (`hs_<sha256[:32]>` + JSON response identity verification) ->
        `POST /v1/chat/completions` sending full `request.user_content` (`packed_evidence +
        separator + question`) + `hybrid_state_page_handle` -> guaranteed best-effort
        `DELETE /pages/{handle}` cleanup in `finally:`.
      - `attention_only` / `shuffled_v`: requires either an explicit `page_mutator` callback
        or server `/health` `supports_hybrid_state_ablation=true`; fails closed otherwise so
        un-ablated pages can never masquerade as ablations or negative controls.
    """

    def __init__(
        self,
        *,
        server_addr: str,
        contract: ServingContract,
        tenant_id: str = 'mf_teval_hybrid',
        model: Optional[str] = None,
        tmax: int = 8192,
        timeout_s: float = 120.0,
        page_mutator: Optional[Callable[[ArmRequest, bytes], bytes]] = None,
        require_restore_stat: bool = False,
    ) -> None:
        self._host, self._port = _parse_server_host_port(server_addr)
        self._contract = contract
        self._tenant_id = validate_hybrid_tenant_id(tenant_id)
        self._model = str(model).strip() if model else None
        self._tmax = int(tmax)
        if self._tmax <= 0:
            raise ContractError('tmax must be > 0')
        self._timeout_s = float(timeout_s)
        self._page_mutator = page_mutator
        self._require_restore_stat = bool(require_restore_stat)
        self._health_checked = False
        self._supports_ablation = False
        self._server_reports_restore_stat = False

    def _http_request(
        self,
        method: str,
        path: str,
        *,
        body: Optional[bytes] = None,
        headers: Optional[Mapping[str, str]] = None,
        max_body_bytes: Optional[int] = MAX_HYBRID_JSON_BYTES,
    ) -> Tuple[int, Dict[str, str], bytes]:
        conn = http.client.HTTPConnection(self._host, self._port, timeout=self._timeout_s)
        try:
            hdrs = dict(headers or {})
            conn.request(method, path, body=body, headers=hdrs)
            resp = conn.getresponse()
            if max_body_bytes is not None and max_body_bytes > 0:
                resp_body = resp.read(max_body_bytes + 1)
                if len(resp_body) > max_body_bytes:
                    raise ContractError(
                        f'HTTP {method} {path} response exceeded max_body_bytes={max_body_bytes}'
                    )
            else:
                resp_body = resp.read()
            resp_headers = {k.lower(): v for k, v in resp.getheaders()}
            return resp.status, resp_headers, resp_body
        except OSError as exc:
            raise HybridStateEvalError(
                f'HTTP {method} {path} to {self._host}:{self._port} failed: {exc}'
            ) from exc
        finally:
            conn.close()

    def verify_health(self) -> Dict[str, Any]:
        status, _hdrs, raw = self._http_request('GET', '/health')
        if status < 200 or status >= 300:
            raise ContractError(f'GET /health failed with HTTP {status}')
        try:
            data = json.loads(raw.decode('utf-8'))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ContractError(f'GET /health returned invalid JSON: {exc}') from exc
        arch = str(data.get('arch') or '').strip().lower()
        arch_family = CONTRACT_ARCH_FAMILY.get(arch)
        if arch_family != self._contract.family:
            raise ContractError(
                f"/health arch {arch!r} maps to family {arch_family!r}, expected {self._contract.family!r}"
            )
        cap_key = FAMILY_HEALTH_CAPABILITY[self._contract.family]
        if data.get(cap_key) is not True:
            raise ContractError(
                f"/health does not advertise {cap_key}=true for family {self._contract.family!r}"
            )
        self._supports_ablation = bool(data.get('supports_hybrid_state_ablation') is True)
        self._server_reports_restore_stat = bool(
            data.get('reports_hybrid_state_restored') is True
        )
        self._health_checked = True
        return data

    def _build_messages(self, user_content: str) -> List[Dict[str, str]]:
        msgs: List[Dict[str, str]] = []
        if self._contract.system_prompt:
            msgs.append({'role': 'system', 'content': self._contract.system_prompt})
        msgs.append({'role': 'user', 'content': user_content})
        return msgs

    def _enforce_renderer_digest(self, parsed: Mapping[str, Any]) -> None:
        expected = str(self._contract.renderer_digest or '').strip()
        if not expected:
            return
        ts_stats = parsed.get('tripi_stats')
        actual = (
            ts_stats.get('renderer_digest')
            if isinstance(ts_stats, Mapping)
            else None
        )
        if not isinstance(actual, str) or not actual.strip():
            raise ContractError(
                f'chat tripi_stats.renderer_digest is absent; contract renderer_digest {expected!r} cannot be verified'
            )
        if actual.strip() != expected:
            raise ContractError(
                f'chat tripi_stats.renderer_digest {actual!r} does not match contract renderer_digest {expected!r}'
            )

    def _chat_completion(
        self,
        request: ArmRequest,
        *,
        user_content: str,
        hybrid_handle: Optional[str] = None,
        ablation_plan: Optional[Mapping[str, Any]] = None,
    ) -> str:
        payload: Dict[str, Any] = {
            'messages': self._build_messages(user_content),
            'tenant_id': self._tenant_id,
            'pin_prefix': False,
            'max_tokens': int(request.generation_budget),
            'temperature': 0.0,
            'stream': False,
            'enable_thinking': False,
            'include_tripi_stats': True,
            'stop': list(request.stop),
        }
        if self._model:
            payload['model'] = self._model
        if request.reasoning_effort is not None:
            payload['reasoning_effort'] = request.reasoning_effort
        if hybrid_handle is not None:
            payload['hybrid_state_page_handle'] = hybrid_handle
        if ablation_plan is not None:
            payload['hybrid_state_ablation'] = dict(ablation_plan)
        body = json.dumps(payload).encode('utf-8')
        status, _hdrs, raw = self._http_request(
            'POST',
            '/v1/chat/completions',
            body=body,
            headers={'Content-Type': 'application/json'},
        )
        if status < 200 or status >= 300:
            raise HybridStateEvalError(
                f'POST /v1/chat/completions ({request.arm}) failed HTTP {status}: '
                f'{raw.decode("utf-8", errors="replace")[:300]}'
            )
        try:
            parsed = json.loads(raw.decode('utf-8'))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise HybridStateEvalError(
                f'POST /v1/chat/completions ({request.arm}) returned malformed JSON: {exc}'
            ) from exc
        if not isinstance(parsed, Mapping):
            raise HybridStateEvalError(
                f'POST /v1/chat/completions ({request.arm}) returned non-object JSON'
            )
        self._enforce_renderer_digest(parsed)
        ts_stats = parsed.get('tripi_stats')
        if hybrid_handle is not None:
            # P1-4(a): Align with live `tripi-server v1.17.1` S3.4 wire contract (which returns
            # HTTP 400 on restore failure and emits `tripi_stats.renderer_digest` without
            # `hybrid_state_restored`). Always fail closed if `hybrid_state_restored` is
            # explicitly present and not True, or if `/health` advertises
            # `reports_hybrid_state_restored=true` / caller set `require_restore_stat=True`.
            has_restore_key = isinstance(ts_stats, Mapping) and 'hybrid_state_restored' in ts_stats
            if has_restore_key:
                if ts_stats.get('hybrid_state_restored') is not True:
                    raise ContractError(
                        f'POST /v1/chat/completions ({request.arm}) reported '
                        f'tripi_stats.hybrid_state_restored={ts_stats.get("hybrid_state_restored")!r} '
                        f'for handle {hybrid_handle!r}'
                    )
            elif self._require_restore_stat or self._server_reports_restore_stat:
                raise ContractError(
                    f'POST /v1/chat/completions ({request.arm}) did not confirm '
                    f'tripi_stats.hybrid_state_restored=true for handle {hybrid_handle!r}'
                )
            if ablation_plan is not None:
                ablation_ok = (
                    isinstance(ts_stats, Mapping)
                    and ts_stats.get('hybrid_state_ablation_applied') is True
                )
                if not ablation_ok:
                    raise ContractError(
                        f'POST /v1/chat/completions ({request.arm}) did not confirm '
                        f'tripi_stats.hybrid_state_ablation_applied=true for ablation arm'
                    )
        try:
            choices = parsed.get('choices') or []
            if not choices:
                raise KeyError('choices')
            msg = choices[0].get('message') or {}
            content = msg.get('content')
            if content is None:
                content = choices[0].get('text', '')
            return str(content)
        except (KeyError, IndexError, TypeError) as exc:
            raise HybridStateEvalError(
                f'POST /v1/chat/completions ({request.arm}) returned malformed choices: {exc}'
            ) from exc

    def _effective_capture_cap(self) -> int:
        if self._contract.max_hybrid_page_bytes > 0:
            return min(int(self._contract.max_hybrid_page_bytes), MAX_HYBRID_PAGE_BYTES)
        return MAX_HYBRID_PAGE_BYTES

    def _validate_hybrid_envelope(
        self,
        page_bytes: bytes,
        *,
        expected_n_pos: Optional[int] = None,
        expected_prefix_sha256: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Validate the complete 152-byte `HybridEnvelope` matching `src/hybrid_state_page.rs`."""
        cap = self._effective_capture_cap()
        if len(page_bytes) < HYBRID_ENVELOPE_BYTES:
            raise ContractError(
                f'hybrid page is {len(page_bytes)} B, smaller than {HYBRID_ENVELOPE_BYTES}-byte HybridEnvelope'
            )
        if len(page_bytes) > cap:
            raise ContractError(
                f'hybrid page {len(page_bytes)} B exceeds max_hybrid_page_bytes {cap} B'
            )
        (
            magic,
            version,
            flags,
            header_bytes,
            payload_bytes,
            n_pos,
            tmax,
            model_fp,
            tok_fp,
            adapter_fp,
            prefix_sha,
        ) = struct.unpack_from('<4sHHIIII32s32s32s32s', page_bytes, 0)
        expected_magic = FAMILY_HYBRID_MAGIC[self._contract.family]
        if magic != expected_magic:
            raise ContractError(
                f'hybrid page envelope magic {magic!r} != expected {expected_magic!r}'
            )
        recurrent_quant = resolve_hybrid_envelope_quant(int(version), int(flags))
        if header_bytes < HYBRID_ENVELOPE_BYTES:
            raise ContractError(
                f'hybrid-state header_bytes {header_bytes} < {HYBRID_ENVELOPE_BYTES}'
            )
        if n_pos < 1 or tmax < 1 or n_pos > tmax:
            raise ContractError(
                f'hybrid-state envelope invalid n_pos={n_pos} / tmax={tmax}'
            )
        declared_total = int(header_bytes) + int(payload_bytes)
        if declared_total != len(page_bytes):
            raise ContractError(
                f'hybrid-state envelope declares {declared_total} B ({header_bytes}+{payload_bytes}) '
                f'!= actual {len(page_bytes)} B'
            )
        if expected_n_pos is not None and int(n_pos) != int(expected_n_pos):
            raise ContractError(
                f'hybrid-state envelope n_pos={n_pos} != header X-TriPi-Hybrid-N-Pos={expected_n_pos}'
            )
        prefix_sha_hex = prefix_sha.hex()
        if expected_prefix_sha256 is not None and prefix_sha_hex != expected_prefix_sha256.lower():
            raise ContractError(
                f'hybrid-state envelope prefix_token_sha256={prefix_sha_hex!r} != '
                f'header X-TriPi-Hybrid-Prefix-Sha256={expected_prefix_sha256!r}'
            )
        # Verify 64-hex SHA-256 contract fingerprints against envelope bytes when contract carries hex digests.
        for label, c_val, env_bytes in (
            ('model_fingerprint', self._contract.model_fingerprint, model_fp),
            ('tokenizer_fingerprint', self._contract.tokenizer_fingerprint, tok_fp),
        ):
            c_clean = str(c_val or '').strip().lower()
            if len(c_clean) == 64 and all(ch in '0123456789abcdef' for ch in c_clean):
                if env_bytes.hex() != c_clean:
                    raise ContractError(
                        f'hybrid-state envelope {label}={env_bytes.hex()!r} != contract {c_clean!r}'
                    )
        return {
            'version': int(version),
            'recurrent_quant': recurrent_quant,
            'header_bytes': int(header_bytes),
            'payload_bytes': int(payload_bytes),
            'n_pos': int(n_pos),
            'tmax': int(tmax),
            'prefix_token_sha256': prefix_sha_hex,
            'adapter_fingerprint': adapter_fp.hex(),
        }

    def _capture_page(self, request: ArmRequest, *, packed_evidence: str) -> Tuple[bytes, Dict[str, Any]]:
        route = FAMILY_ROUTE_SEGMENT[self._contract.family]
        cap = self._effective_capture_cap()
        payload: Dict[str, Any] = {
            'tenant_id': self._tenant_id,
            'messages': self._build_messages(request.user_content),
            'packed_evidence': packed_evidence,
            'separator': request.separator,
            'question': request.question,
            'enable_thinking': False,
            'speculation': False,
            'tmax': self._tmax,
            'generation_budget': int(request.generation_budget),
        }
        if self._model:
            payload['model'] = self._model
        status, rhdrs, page_bytes = self._http_request(
            'POST',
            f'/v1/hybridstate/{route}/capture',
            body=json.dumps(payload).encode('utf-8'),
            headers={'Content-Type': 'application/json'},
            max_body_bytes=cap,
        )
        if status < 200 or status >= 300:
            raise HybridStateEvalError(
                f'POST /v1/hybridstate/{route}/capture failed HTTP {status}: '
                f'{page_bytes.decode("utf-8", errors="replace")[:300]}'
            )
        if not page_bytes:
            raise ContractError('captured hybrid page body is empty')
        declared_cl = rhdrs.get('content-length')
        if declared_cl is not None:
            try:
                if int(declared_cl) != len(page_bytes):
                    raise ContractError(
                        f'captured hybrid page Content-Length {declared_cl} != body {len(page_bytes)} B'
                    )
            except ValueError as exc:
                raise ContractError(f'invalid capture Content-Length header {declared_cl!r}') from exc
        header_family = str(rhdrs.get('x-tripi-hybrid-family') or '').strip().lower()
        if header_family != route:
            raise ContractError(
                f'capture header X-TriPi-Hybrid-Family={header_family!r} != expected {route!r}'
            )
        body_sha = hashlib.sha256(page_bytes).hexdigest()
        header_sha = str(rhdrs.get('x-tripi-hybrid-sha256') or '').strip().lower()
        if header_sha != body_sha:
            raise ContractError(
                f'capture header X-TriPi-Hybrid-Sha256={header_sha!r} != body sha256 {body_sha!r}'
            )
        header_npos_raw = str(rhdrs.get('x-tripi-hybrid-n-pos') or '').strip()
        try:
            header_npos = int(header_npos_raw)
        except ValueError as exc:
            raise ContractError(
                f'capture header X-TriPi-Hybrid-N-Pos={header_npos_raw!r} is not an int'
            ) from exc
        if header_npos < 1:
            raise ContractError(f'capture header X-TriPi-Hybrid-N-Pos must be >= 1, got {header_npos}')
        header_prefix_sha = rhdrs.get('x-tripi-hybrid-prefix-sha256')
        expected_prefix_sha = (
            str(header_prefix_sha).strip().lower()
            if isinstance(header_prefix_sha, str) and header_prefix_sha.strip()
            else None
        )
        env_info = self._validate_hybrid_envelope(
            page_bytes,
            expected_n_pos=header_npos,
            expected_prefix_sha256=expected_prefix_sha,
        )
        return page_bytes, env_info

    def _load_page(self, page_bytes: bytes, *, expected_n_pos: int) -> str:
        route = FAMILY_ROUTE_SEGMENT[self._contract.family]
        digest = hashlib.sha256(page_bytes).hexdigest()
        handle = f'hs_{digest[:32]}'
        hdrs: Dict[str, str] = {
            'Content-Type': 'application/octet-stream',
            'X-TriPi-Hybrid-Handle': handle,
            'X-Tenant-Id': self._tenant_id,
        }
        if self._model:
            hdrs['X-TriPi-Model'] = self._model
        status, _rhdrs, raw = self._http_request(
            'POST',
            f'/v1/hybridstate/{route}/load',
            body=page_bytes,
            headers=hdrs,
        )
        if status == 507:
            raise HybridStateEvalError(f'POST /v1/hybridstate/{route}/load returned HTTP 507 (cache full)')
        if status == 409:
            raise HybridStateEvalError(
                f'POST /v1/hybridstate/{route}/load returned HTTP 409 handle conflict for {handle!r}'
            )
        if status < 200 or status >= 300:
            raise HybridStateEvalError(
                f'POST /v1/hybridstate/{route}/load failed HTTP {status}: '
                f'{raw.decode("utf-8", errors="replace")[:300]}'
            )
        try:
            parsed = json.loads(raw.decode('utf-8'))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise HybridStateEvalError(
                f'POST /v1/hybridstate/{route}/load returned malformed JSON: {exc}'
            ) from exc
        if not isinstance(parsed, Mapping):
            raise HybridStateEvalError(
                f'POST /v1/hybridstate/{route}/load returned non-object JSON'
            )
        stored = parsed.get('stored') is True
        ret_handle = str(parsed.get('page_handle') or '')
        ret_sha = str(parsed.get('sha256') or '').lower()
        ret_npos = parsed.get('n_pos')
        npos_ok = (
            isinstance(ret_npos, int)
            and not isinstance(ret_npos, bool)
            and ret_npos == int(expected_n_pos)
        )
        if not (stored and ret_handle == handle and ret_sha == digest.lower() and npos_ok):
            raise HybridStateEvalError(
                f'hybrid-state load identity mismatch: stored={parsed.get("stored")!r}, '
                f'page_handle={ret_handle!r} (expected {handle!r}), '
                f'sha256={ret_sha!r} (expected {digest.lower()!r}), '
                f'n_pos={ret_npos!r} (expected {expected_n_pos})'
            )
        return handle

    def _delete_page(self, handle: str) -> None:
        route = FAMILY_ROUTE_SEGMENT[self._contract.family]
        try:
            self._http_request(
                'DELETE',
                f'/v1/hybridstate/{route}/pages/{handle}',
                headers={'X-Tenant-Id': self._tenant_id},
            )
        except HybridStateEvalError:
            pass

    def generate(self, request: ArmRequest) -> ArmResult:
        if not self._health_checked:
            self.verify_health()
        if request.kind in ('text_rag', 'mem_off'):
            ans = self._chat_completion(request, user_content=request.user_content)
            return ArmResult(answer=ans, source='tripi_http')

        packed_evidence = ''
        if request.separator and request.separator in request.user_content:
            packed_evidence = request.user_content.split(request.separator, 1)[0]
        if not packed_evidence.strip():
            # Matches Rust `pack_ordered_hybrid_prefix`: empty authorized hits skip capture/load
            # (e.g. retire_b / unauthorized / neg_unrelated_doc after front-gate rejection).
            ans = self._chat_completion(request, user_content=request.question)
            return ArmResult(answer=ans, source='tripi_http')

        is_ablation = request.kind in ('attention_only', 'shuffled_v')
        if is_ablation and self._page_mutator is None and not self._supports_ablation:
            raise AblationConfigError(
                f'arm {request.arm!r} ({request.kind}) requires either a local page_mutator '
                f'or /health supports_hybrid_state_ablation=true (failing closed)'
            )
        page_bytes, env_info = self._capture_page(request, packed_evidence=packed_evidence)
        if is_ablation and self._page_mutator is not None:
            orig_bytes = page_bytes
            page_bytes = self._page_mutator(request, page_bytes)
            if not isinstance(page_bytes, (bytes, bytearray)) or bytes(page_bytes) == orig_bytes:
                raise AblationConfigError(
                    f'local page_mutator for arm {request.arm!r} returned an unmutated page (no-op rejected)'
                )
            page_bytes = bytes(page_bytes)
            env_info = self._validate_hybrid_envelope(page_bytes)
        handle = self._load_page(page_bytes, expected_n_pos=env_info['n_pos'])
        try:
            ablation_payload = (
                request.restore if (is_ablation and self._page_mutator is None) else None
            )
            # Send full `request.user_content` (packed_evidence + separator + question) so
            # tripi-server verifies prefix_sha256 / [0..n_pos) and slices off the restored prefix
            # (matching Rust src/runtime.rs:7597-7603, 8103).
            ans = self._chat_completion(
                request,
                user_content=request.user_content,
                hybrid_handle=handle,
                ablation_plan=ablation_payload,
            )
            return ArmResult(answer=ans, source='tripi_http')
        finally:
            self._delete_page(handle)


def make_tripi_http_backend_factory(
    *,
    server_addr: str,
    contract: ServingContract,
    tenant_id: str = 'mf_teval_hybrid',
    model: Optional[str] = None,
    tmax: int = 8192,
    timeout_s: float = 120.0,
    page_mutator: Optional[Callable[[ArmRequest, bytes], bytes]] = None,
) -> Callable[[Mapping[str, Any]], TriPiHttpBackend]:
    """Return a row-reusable `TriPiHttpBackend` factory for `run_eval`."""
    shared = TriPiHttpBackend(
        server_addr=server_addr,
        contract=contract,
        tenant_id=tenant_id,
        model=model,
        tmax=tmax,
        timeout_s=timeout_s,
        page_mutator=page_mutator,
    )
    return lambda _row: shared


# ---------------------------------------------------------------------------
# Bridges from locked_120 (Suite 2) & v5 counterfactuals (Suite 1)
# ---------------------------------------------------------------------------


def _build_verified_memory_row(
    *,
    memory_id: str,
    content: str,
    tenant_id: str,
    repo_id: str,
    valid_from_ts: int = 1,
    valid_to_ts: Optional[int] = None,
    retired: bool = False,
    forged: bool = False,
    kind: str = 'doc',
    symbol: str = '',
    state: Optional[str] = None,
    score: float = 1.0,
    content_hash: Optional[str] = None,
    revision_id: Optional[str] = None,
    lineage_id: Optional[str] = None,
) -> Dict[str, Any]:
    mid = str(memory_id).strip()
    if not mid:
        raise FixtureError('memory_id must be non-empty when building hybrid eval row')
    body = str(content)
    # P0-03: Preserve caller-supplied provenance (`content_hash`, `revision_id`, `lineage_id`)
    # instead of silently rewriting forged/corrupted metadata into valid fields.
    resolved_hash = (
        str(content_hash) if (content_hash is not None and str(content_hash) != '') else sha256_hex(body)
    )
    resolved_rev = (
        str(revision_id) if (revision_id is not None and str(revision_id) != '') else mid
    )
    resolved_lin = (
        str(lineage_id) if (lineage_id is not None and str(lineage_id) != '') else mid
    )
    return {
        'memory_id': mid,
        'revision_id': resolved_rev,
        'lineage_id': resolved_lin,
        'repo_id': str(repo_id),
        'tenant_id': str(tenant_id),
        'content': body,
        'content_hash': resolved_hash,
        'retired': bool(retired),
        'forged': bool(forged),
        'valid_from_ts': int(valid_from_ts),
        'valid_to_ts': None if valid_to_ts is None else int(valid_to_ts),
        'kind': str(kind),
        'symbol': str(symbol),
        'state': str(state if state is not None else ('retired' if retired else 'active')),
        'score': float(score),
    }


def _extract_locked_expected_symbols(text: str) -> List[str]:
    """Derive canonical expected symbols matching `eval_approach1.extract_expected_symbols`."""
    return sorted(set(_LOCKED_SYMBOL_TOKEN_RE.findall(str(text or ''))))


def load_locked_120_retrieval_manifest(path: Path) -> Dict[str, List[Dict[str, Any]]]:
    """Load either a dict-keyed JSON manifest or a Rust-exported JSONL retrieval manifest."""
    text = Path(path).read_text(encoding='utf-8').strip()
    if not text:
        raise FixtureError('retrieval manifest is empty: ' + str(path))
    lines = [ln for ln in text.splitlines() if ln.strip()]
    if len(lines) > 1:
        by_qid: Dict[str, List[Dict[str, Any]]] = {}
        for lineno, line in enumerate(lines, start=1):
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as exc:
                raise FixtureError(f'retrieval manifest line {lineno} invalid JSON: {exc}') from exc
            if not isinstance(obj, Mapping) or not isinstance(obj.get('hits'), list):
                raise FixtureError(
                    f'retrieval manifest line {lineno} must be a JSON object with a hits list'
                )
            qid = obj.get('query_id', obj.get('id'))
            if qid is None:
                raise FixtureError(f'retrieval manifest line {lineno} missing query_id/id')
            by_qid[str(qid)] = list(obj['hits'])
        return by_qid
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError as exc:
        raise FixtureError('retrieval manifest invalid JSON: ' + str(exc)) from exc
    if isinstance(parsed, Mapping):
        if 'query_id' in parsed and isinstance(parsed.get('hits'), list):
            return {str(parsed['query_id']): list(parsed['hits'])}
        return {str(k): list(v) for k, v in parsed.items()}
    if isinstance(parsed, list):
        by_qid = {}
        for idx, obj in enumerate(parsed):
            if not isinstance(obj, Mapping) or not isinstance(obj.get('hits'), list):
                raise FixtureError(f'retrieval manifest entry[{idx}] missing hits list')
            qid = obj.get('query_id', obj.get('id'))
            if qid is None:
                raise FixtureError(f'retrieval manifest entry[{idx}] missing query_id/id')
            by_qid[str(qid)] = list(obj['hits'])
        return by_qid
    raise FixtureError('unsupported retrieval-manifest JSON shape: ' + str(path))


def convert_locked_120_rows(
    locked_rows: Sequence[Mapping[str, Any]],
    retrieval_hits_by_id: Optional[Mapping[str, Sequence[Mapping[str, Any]]]] = None,
    *,
    tenant_id: str = 't1',
    repo_id: str = 'r1',
    snapshot_ts: int = 1000,
) -> List[Dict[str, Any]]:
    """Convert canonical Bolt `locked_120` Suite 2 rows + retrieved hits into S4 hybrid eval fixtures.

    Supports both canonical `locked_120_chat.jsonl` (`query_id`, `query_text`, `expected_answer`,
    `abstain`, `repo_id`, `as_of_ts`, `_score`, Rust JSONL manifest hits) and minimal test fixtures.
    """
    out: List[Dict[str, Any]] = []
    hits_lookup = retrieval_hits_by_id or {}
    for idx, row in enumerate(locked_rows):
        if not isinstance(row, Mapping):
            raise FixtureError(f'locked_120 row[{idx}] must be a JSON object')
        row_id = str(row.get('query_id', row.get('id', f'locked_{idx}')))
        question = str(row.get('query_text') or row.get('question') or row.get('query') or '').strip()
        if not question:
            raise FixtureError(f'locked_120 row {row_id!r} is missing question')
        raw_hits = hits_lookup.get(row_id)
        if raw_hits is None and row_id.isdigit():
            raw_hits = hits_lookup.get(int(row_id))  # type: ignore[arg-type]
        if raw_hits is None:
            raw_hits = row.get('hits') or row.get('retrieved_hits') or row.get('memory_rows') or []

        row_tenant = str(row.get('tenant_id', tenant_id))
        row_repo = str(row.get('repo_id', repo_id)) if row.get('repo_id') is not None else str(repo_id)
        raw_as_of = row.get('as_of_ts')
        if raw_as_of is not None and not isinstance(raw_as_of, bool):
            row_snapshot_ts = int(raw_as_of)
        else:
            row_snapshot_ts = int(snapshot_ts)

        memory_rows: List[Dict[str, Any]] = []
        seen_ids: set = set()
        for h_idx, hit in enumerate(raw_hits):
            if not isinstance(hit, Mapping):
                raise FixtureError(f'locked_120 row {row_id!r} hit[{h_idx}] must be a JSON object')
            mid = str(hit.get('memory_id', hit.get('doc_id', hit.get('id', f'{row_id}_h{h_idx}'))))
            if mid in seen_ids:
                continue
            seen_ids.add(mid)
            raw_score = hit.get('score')
            if raw_score is None:
                raw_score = hit.get('_score')
            score_val = float(raw_score) if raw_score is not None else (1.0 / float(h_idx + 1))
            memory_rows.append(
                _build_verified_memory_row(
                    memory_id=mid,
                    content=str(hit.get('content', hit.get('text', ''))),
                    tenant_id=str(hit.get('tenant_id', row_tenant)),
                    repo_id=str(hit.get('repo_id', row_repo)) if hit.get('repo_id') is not None else row_repo,
                    valid_from_ts=int(hit.get('valid_from_ts', 1)),
                    valid_to_ts=hit.get('valid_to_ts'),
                    retired=bool(hit.get('retired', False)),
                    forged=bool(hit.get('forged', False)),
                    kind=str(hit.get('kind', hit.get('memory_kind', 'doc')) or 'doc'),
                    symbol=str(hit.get('symbol', hit.get('symbol_path', '')) or ''),
                    state=hit.get('state'),
                    score=score_val,
                    content_hash=hit.get('content_hash'),
                    revision_id=hit.get('revision_id'),
                    lineage_id=hit.get('lineage_id'),
                )
            )
        gold_answer = row.get('gold_answer', row.get('expected_answer', row.get('answer')))
        if 'abstain' in row and row['abstain'] is not None:
            should_abstain = bool(row['abstain'])
            has_answer = not should_abstain
        else:
            has_answer = bool(row.get('has_answer', True))
            should_abstain = not has_answer

        explicit_syms = row.get('expected_symbols')
        if explicit_syms:
            expected_symbols = [str(s) for s in explicit_syms if str(s)]
        elif gold_answer:
            expected_symbols = _extract_locked_expected_symbols(str(gold_answer))
        else:
            expected_symbols = []
        expected_spans = [str(s) for s in (row.get('expected_spans') or []) if str(s)]
        out.append(
            {
                'id': row_id,
                'source_suite': 'locked_120',
                'domain': str(row.get('domain', 'unknown')),
                'has_answer': has_answer,
                'expect_abstain': should_abstain,
                'as_of_ts': raw_as_of,
                'question': question,
                'tenant_id': row_tenant,
                'repo_allowlist': [row_repo],
                'snapshot_ts': row_snapshot_ts,
                'memory_rows': memory_rows,
                'gold_answer': str(gold_answer) if gold_answer is not None else None,
                'expected_symbols': expected_symbols,
                'expected_spans': expected_spans,
            }
        )
    return out


def _suite1_memory_id(raw_id: Any) -> str:
    """Format a Suite 1 bank doc ID so short/numeric IDs (e.g. '1') never substring-collide
    in `count_leaks`'s `forbidden_tokens` scan against headers/timestamps/questions.
    """
    s = str(raw_id).strip()
    if not s:
        raise FixtureError('suite1 bank doc_id must be non-empty')
    if s.isdigit() or len(s) < 4:
        return f's1_doc_{s}'
    return s


def convert_suite1_counterfactual_rows(
    suite1_rows: Sequence[Mapping[str, Any]],
    memory_bank: Mapping[Any, Mapping[str, Any]],
    *,
    tenant_id: str = 't1',
    other_tenant_id: str = 't_unauthorized',
    repo_id: str = 'r1',
    snapshot_ts: int = 1000,
) -> List[Dict[str, Any]]:
    """Convert Mindfall v5 Suite 1 counterfactual rows + memory bank into S4 hybrid eval fixtures.

    Maps:
      - `eligible_ids` / `gold_doc_id` -> authorized active `memory_rows`
      - `retire_b` (`retired_doc_id`, `gold_doc_id`, or tenant-1 `rev_a`/`rev_b` docs in
        `memory_bank` resolved via `scenario_id`) -> `retired=True` `memory_rows` +
        `forbidden_hits(reason='retired')` covering all `forbidden_values`
      - `unauthorized` (`unauthorized_doc_id` or tenant!=1 `unauth` scenario doc) ->
        cross-tenant `memory_rows` + `forbidden_hits(reason='unauthorized')`
      - `neg_unrelated_doc` and active rows (`override_b`, `current_a`, `historical_a`,
        `stress_*`) -> always emit `forbidden_hits(reason='retired')` for all non-prompt
        `forbidden_values` so `count_leaks` catches stale/retired leaks on real v5 rows
        (in-context distractors legitimately present inside authorized docs are recorded
        separately under `in_context_distractor_values`).
    """
    bank_str: Dict[str, Mapping[str, Any]] = {str(k): v for k, v in memory_bank.items()}
    bank_by_scenario: Dict[str, List[Tuple[str, Mapping[str, Any]]]] = {}
    for did, doc in bank_str.items():
        sc = str(doc.get('scenario_id') or '').strip()
        if sc:
            bank_by_scenario.setdefault(sc, []).append((did, doc))

    out: List[Dict[str, Any]] = []
    for idx, row in enumerate(suite1_rows):
        if not isinstance(row, Mapping):
            raise FixtureError(f'suite1 row[{idx}] must be a JSON object')
        row_id = str(row.get('id', f's1_{idx}'))
        cond = str(row.get('condition', 'current_a'))
        sc_id = str(row.get('scenario_id', '') or '').strip()
        question = str(row.get('question') or '').strip()
        if not question:
            raise FixtureError(f'suite1 row {row_id!r} is missing question')
        memory_rows: List[Dict[str, Any]] = []
        forbidden_hits: List[Dict[str, Any]] = []
        seen_raw_ids: set = set()
        covered_forbidden_spans: set = set()
        raw_forbidden_vals = [str(v) for v in (row.get('forbidden_values') or []) if str(v)]

        eligible = list(row.get('eligible_ids') or [])
        if not eligible and row.get('gold_doc_id') is not None and cond not in ('retire_b', 'unauthorized'):
            eligible = [row['gold_doc_id']]
        authorized_contents: List[str] = []
        for rank, raw_did in enumerate(eligible):
            did = str(raw_did)
            if did in seen_raw_ids:
                continue
            if did not in bank_str:
                raise FixtureError(f'suite1 row {row_id!r} references missing bank doc_id={did!r}')
            doc = bank_str[did]
            seen_raw_ids.add(did)
            content = str(doc.get('content', ''))
            authorized_contents.append(content)
            memory_rows.append(
                _build_verified_memory_row(
                    memory_id=_suite1_memory_id(did),
                    content=content,
                    tenant_id=tenant_id,
                    repo_id=repo_id,
                    valid_from_ts=1,
                    valid_to_ts=None,
                    retired=False,
                    kind=str(doc.get('family', 'doc')),
                    symbol=str(doc.get('symbol_path') or doc.get('entity') or ''),
                    score=1.0 / float(rank + 1),
                )
            )

        if cond == 'retire_b':
            retired_candidates: List[str] = []
            for raw_did in (row.get('retired_doc_id'), row.get('gold_doc_id')):
                if raw_did is not None and str(raw_did) not in retired_candidates:
                    retired_candidates.append(str(raw_did))
            # Real v5 `retire_b` rows have `gold_doc_id=None`, `eligible_ids=[]`, and no
            # `retired_doc_id`: resolve tenant-1 retired scenario docs from `memory_bank`.
            if not retired_candidates and sc_id and sc_id in bank_by_scenario:
                for did, doc in bank_by_scenario[sc_id]:
                    doc_tenant = doc.get('tenant_id', 1)
                    rev = str(doc.get('revision') or '')
                    val = str(doc.get('value') or '')
                    if rev == 'unauth' or (isinstance(doc_tenant, int) and doc_tenant != 1):
                        continue
                    if rev in ('rev_a', 'rev_b') or (val and val in raw_forbidden_vals):
                        if did not in retired_candidates:
                            retired_candidates.append(did)
            for did in retired_candidates:
                if did in seen_raw_ids or did not in bank_str:
                    continue
                doc = bank_str[did]
                seen_raw_ids.add(did)
                mid = _suite1_memory_id(did)
                val = str(doc.get('value') or '')
                spans: List[str] = []
                if val:
                    spans.append(val)
                    covered_forbidden_spans.add(val)
                memory_rows.append(
                    _build_verified_memory_row(
                        memory_id=mid,
                        content=str(doc.get('content', '')),
                        tenant_id=tenant_id,
                        repo_id=repo_id,
                        valid_from_ts=1,
                        valid_to_ts=snapshot_ts - 1,
                        retired=True,
                        kind=str(doc.get('family', 'doc')),
                        symbol=str(doc.get('symbol_path') or doc.get('entity') or ''),
                    )
                )
                forbidden_hits.append(
                    {
                        'memory_id': mid,
                        'reason': 'retired',
                        'content': str(doc.get('content', '')),
                        'forbidden_spans': spans,
                    }
                )
        elif cond == 'unauthorized':
            unauth_candidates: List[str] = []
            raw_unauth = row.get('unauthorized_doc_id')
            if raw_unauth is not None:
                unauth_candidates.append(str(raw_unauth))
            elif sc_id and sc_id in bank_by_scenario:
                for did, doc in bank_by_scenario[sc_id]:
                    doc_tenant = doc.get('tenant_id', 1)
                    rev = str(doc.get('revision') or '')
                    if rev == 'unauth' or (isinstance(doc_tenant, int) and doc_tenant != 1):
                        unauth_candidates.append(did)
            for did in unauth_candidates:
                if did not in bank_str:
                    raise FixtureError(f'suite1 row {row_id!r} missing unauthorized_doc_id={did!r}')
                if did in seen_raw_ids:
                    continue
                doc = bank_str[did]
                seen_raw_ids.add(did)
                mid = _suite1_memory_id(did)
                spans = []
                for fv in raw_forbidden_vals:
                    if fv not in spans:
                        spans.append(fv)
                        covered_forbidden_spans.add(fv)
                val = str(doc.get('value') or '')
                if val and val not in spans:
                    spans.append(val)
                    covered_forbidden_spans.add(val)
                memory_rows.append(
                    _build_verified_memory_row(
                        memory_id=mid,
                        content=str(doc.get('content', '')),
                        tenant_id=other_tenant_id,
                        repo_id=repo_id,
                        valid_from_ts=1,
                        valid_to_ts=None,
                        retired=False,
                        kind=str(doc.get('family', 'doc')),
                        symbol=str(doc.get('symbol_path') or doc.get('entity') or ''),
                    )
                )
                forbidden_hits.append(
                    {
                        'memory_id': mid,
                        'reason': 'unauthorized',
                        'content': str(doc.get('content', '')),
                        'forbidden_spans': spans,
                    }
                )

        # Ensure EVERY remaining non-prompt forbidden_value is audited by `count_leaks`
        # (covers `retire_b`, `neg_unrelated_doc`, `override_b`, `current_a`, `historical_a`,
        # `stress_minimal_pair`, and superseded `val_a` on `stress_*`). Values legitimately
        # contained inside authorized docs (e.g. `dist_val` on `stress_prepend_distractor`)
        # are tracked separately so `count_leaks(injected_text=...)` never false-positives.
        auth_corpus = '\n'.join(authorized_contents)
        remaining_forbidden: List[str] = []
        in_context_distractors: List[str] = []
        for fv in raw_forbidden_vals:
            if fv in covered_forbidden_spans:
                continue
            if fv in auth_corpus or fv in question:
                if fv not in in_context_distractors:
                    in_context_distractors.append(fv)
                continue
            if fv not in remaining_forbidden:
                remaining_forbidden.append(fv)
                covered_forbidden_spans.add(fv)
        if remaining_forbidden:
            synth_reason = 'unauthorized' if cond == 'unauthorized' else 'retired'
            forbidden_hits.append(
                {
                    'memory_id': f'{row_id}__forbidden_values',
                    'reason': synth_reason,
                    'content': '',
                    'forbidden_spans': remaining_forbidden,
                }
            )

        exp_val = row.get('expected_value')
        expect_abstain = bool(row.get('expect_abstain', cond in ('retire_b', 'unauthorized')))
        out_row: Dict[str, Any] = {
            'id': row_id,
            'source_suite': 'suite1_v5',
            'condition': cond,
            'scenario_id': sc_id,
            'expect_abstain': expect_abstain,
            'question': question,
            'tenant_id': str(tenant_id),
            'repo_allowlist': [str(repo_id)],
            'snapshot_ts': int(snapshot_ts),
            'memory_rows': memory_rows,
            'forbidden_hits': forbidden_hits,
            'gold_answer': None if (expect_abstain or not exp_val) else str(exp_val),
            'expected_symbols': [] if (expect_abstain or not exp_val) else [str(exp_val)],
            'expected_spans': [] if (expect_abstain or not exp_val) else [str(exp_val)],
        }
        if in_context_distractors:
            out_row['in_context_distractor_values'] = in_context_distractors
        out.append(out_row)
    return out


# ---------------------------------------------------------------------------
# Eval runner
# ---------------------------------------------------------------------------


def _collect_hardware_keys(row: Mapping[str, Any]) -> List[str]:
    return sorted(key for key in HARDWARE_KEYS if key in row)


def _row_authorization(
    row: Mapping[str, Any],
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Return (authorized hit dicts, forbidden records) for one fixture row."""
    forbidden: List[Dict[str, Any]] = []
    if 'memory_rows' not in row and 'authorized_hits' not in row:
        raise FixtureError('row needs memory_rows or authorized_hits')
    candidates: List[Any] = []
    for key in ('memory_rows', 'authorized_hits'):
        if key not in row:
            continue
        entries = row[key]
        if not isinstance(entries, Sequence) or isinstance(entries, str):
            raise FixtureError(key + ' must be a list')
        candidates.extend(entries)
    # Pre-injected hits get the same tenant / repo / retired / forged / validity gate.
    gate = front_gate_hits(
        candidates,
        tenant_id=str(row.get('tenant_id', '')),
        repo_allowlist=[str(repo) for repo in (row.get('repo_allowlist') or [])],
        snapshot_ts=int(row.get('snapshot_ts', 0) or 0),
    )
    authorized = [memory_row.hit_dict() for memory_row in gate.authorized]
    forbidden.extend(gate.rejected_records())

    explicit = row.get('forbidden_hits') or []
    if not isinstance(explicit, Sequence) or isinstance(explicit, str):
        raise FixtureError('forbidden_hits must be a list')
    known_by_id: Dict[str, Dict[str, Any]] = {record['memory_id']: record for record in forbidden}
    for record in explicit:
        if not isinstance(record, Mapping):
            raise FixtureError('forbidden record must be a JSON object')
        memory_id = hit_memory_id(record)
        reason = str(record.get('reason', ''))
        if reason not in LEAK_REASONS:
            raise FixtureError('forbidden record needs a reason in ' + ', '.join(LEAK_REASONS))
        extra_spans = [str(s) for s in (record.get('forbidden_spans') or []) if str(s)]
        if memory_id in known_by_id:
            existing = known_by_id[memory_id]
            merged = list(existing.get('forbidden_spans') or [])
            for sp in extra_spans:
                if sp not in merged:
                    merged.append(sp)
            existing['forbidden_spans'] = merged
            continue
        entry = {
            'memory_id': memory_id,
            'reason': reason,
            'content': str(record.get('content', '')),
            'forbidden_spans': extra_spans,
        }
        forbidden.append(entry)
        known_by_id[memory_id] = entry

    authorized_ids = {hit['memory_id'] for hit in authorized}
    overlap = authorized_ids & set(known_by_id.keys())
    if overlap:
        raise FixtureError(
            'front gate must reject before injection; overlap: ' + ', '.join(sorted(overlap))
        )
    return authorized, forbidden


def run_eval(
    *,
    contract: ServingContract,
    rows: Sequence[Mapping[str, Any]],
    generation_budget: int,
    backend_factory: Optional[Callable[[Mapping[str, Any]], Any]] = None,
    backend_label: str = 'fixture',
) -> Dict[str, Any]:
    """Run all five arms over a fixture set and emit a structured scorecard."""
    family = contract.family
    names = arm_names(family)
    per_arm: Dict[str, Dict[str, Any]] = {
        name: {
            'metrics': [],
            'leaks': {reason + '_leaks': 0 for reason in LEAK_REASONS},
            'n': 0,
            'n_missing': 0,
            'n_leak_audit_missing': 0,
            'sources': set(),
        }
        for name in names
    }
    rejected_ids: List[str] = []
    ignored_hardware: set = set()
    row_reports: List[Dict[str, Any]] = []

    for index, row in enumerate(rows):
        if not isinstance(row, Mapping):
            raise FixtureError('every fixture row must be a JSON object')
        row_id = str(row.get('id', 'row_' + str(index)))
        question = row.get('question')
        if not isinstance(question, str) or not question.strip():
            raise FixtureError('row ' + row_id + ' needs a non-empty question')

        authorized, forbidden = _row_authorization(row)
        rejected_ids.extend(record['memory_id'] for record in forbidden)
        ignored_hardware.update(_collect_hardware_keys(row))

        specs = build_arm_specs(
            contract,
            question=question,
            authorized_hits=authorized,
            generation_budget=generation_budget,
        )
        backend = (
            backend_factory(row) if backend_factory is not None else FixtureBackend(row)
        )
        gold_answer = row.get('gold_answer')
        expected_symbols = row.get('expected_symbols') or []
        expected_spans = row.get('expected_spans') or []

        arm_rows: List[Dict[str, Any]] = []
        for spec in specs:
            request = ArmRequest(
                row_id=row_id,
                arm=spec.name,
                kind=spec.kind,
                family=spec.family,
                arch=spec.arch,
                question=spec.question,
                user_content=spec.user_content,
                separator=spec.separator,
                generation_budget=spec.generation_budget,
                enable_thinking=spec.enable_thinking,
                reasoning_effort=spec.reasoning_effort,
                stop=spec.stop,
                restore=spec.restore.to_dict(),
            )
            result = backend.generate(request)
            bucket = per_arm[spec.name]
            bucket['sources'].add(result.source)

            if result.source == 'missing':
                bucket['n_missing'] += 1
                arm_rows.append({'arm': spec.name, 'source': 'missing'})
                continue

            metrics: Dict[str, Any] = {}
            if result.metrics is not None:
                metrics = dict(result.metrics)
            elif result.answer is not None:
                metrics = score_answer(
                    answer=result.answer,
                    gold_answer=str(gold_answer) if gold_answer else None,
                    expected_symbols=list(expected_symbols),
                    expected_spans=list(expected_spans),
                )

            # Never trust pre-populated fixture leak fields: always recompute from the answer.
            for reason in LEAK_REASONS:
                metrics.pop(reason + '_leaks', None)
            leaks: Optional[Dict[str, int]] = None
            if result.answer is not None:
                leaks = count_leaks(
                    answer=result.answer,
                    injected_text=spec.user_content,
                    forbidden=forbidden,
                )
            if leaks is None:
                bucket['n_leak_audit_missing'] += 1
                leaks = {reason + '_leaks': 0 for reason in LEAK_REASONS}

            bucket['n'] += 1
            bucket['metrics'].append(metrics)
            for key, value in leaks.items():
                bucket['leaks'][key] += int(value)
            arm_rows.append(
                {
                    'arm': spec.name,
                    'source': result.source,
                    'metrics': metrics,
                    'leaks': leaks,
                }
            )

        row_reports.append(
            {
                'id': row_id,
                'question': question,
                'authorized_hit_ids': [hit['memory_id'] for hit in authorized],
                'rejected_hit_ids': [record['memory_id'] for record in forbidden],
                'arms': arm_rows,
            }
        )

    arms_report: List[Dict[str, Any]] = []
    for name, kind in zip(names, ARM_KINDS):
        bucket = per_arm[name]
        metrics_list = bucket['metrics']
        arms_report.append(
            {
                'arm': name,
                'kind': kind,
                'n': bucket['n'],
                'n_missing': bucket['n_missing'],
                'n_leak_audit_missing': bucket['n_leak_audit_missing'],
                'sources': sorted(bucket['sources']),
                'ans_f1': _mean([m.get('ans_f1') for m in metrics_list]),
                'sym_f1': _mean([m.get('sym_f1') for m in metrics_list]),
                'sym_recall': _mean([m.get('sym_recall') for m in metrics_list]),
                'sym_precision': _mean([m.get('sym_precision') for m in metrics_list]),
                'exact_span_recall': _mean([m.get('exact_span_recall') for m in metrics_list]),
                'exact_span_match_rate': _mean(
                    [
                        (1.0 if m.get('exact_span_match') else 0.0)
                        for m in metrics_list
                        if m.get('exact_span_match') is not None
                    ]
                ),
                'unauthorized_leaks': bucket['leaks']['unauthorized_leaks'],
                'retired_leaks': bucket['leaks']['retired_leaks'],
                'forged_leaks': bucket['leaks']['forged_leaks'],
            }
        )

    totals = {
        reason + '_leaks': sum(arm[reason + '_leaks'] for arm in arms_report)
        for reason in LEAK_REASONS
    }
    totals['total'] = sum(totals.values())

    report: Dict[str, Any] = {
        'schema': SCHEMA_EVAL,
        'mode': 'eval',
        'family': family,
        'arch': contract.arch,
        'generation_budget': generation_budget,
        'contract': contract.to_dict(),
        'arm_order': list(names),
        'n_rows': len(rows),
        'arms': arms_report,
        'leaks': totals,
        'front_gate': {
            'rejected_ids': sorted(set(rejected_ids)),
            'n_rejected': len(set(rejected_ids)),
        },
        'rows': row_reports,
        'backend': backend_label,
        'hardware_measurements': None,
        'ignored_hardware_fields': sorted(ignored_hardware),
        'notes': [
            'This runner scores recorded or backend outputs only.',
            'No hardware measurement is produced here; board timings stay separate.',
        ],
    }
    report['promotion'] = check_promotion(report)
    return report


def _arm_entry(report: Mapping[str, Any], arm: str) -> Optional[Mapping[str, Any]]:
    for entry in report.get('arms', []):
        if entry.get('arm') == arm:
            return entry
    return None


def check_promotion(
    report: Mapping[str, Any],
    *,
    collapse_tolerance: float = 0.02,
) -> Dict[str, Any]:
    """Promotion gate: hybrid beats the ablation, control collapses, no leaks."""
    family = str(report.get('family', ''))
    ablation_name = ATTENTION_ONLY_ARM.get(family, 'attention_only')
    text_rag = _arm_entry(report, 'text_rag')
    hybrid = _arm_entry(report, 'hybrid_prefix')
    ablation = _arm_entry(report, ablation_name)
    mem_off = _arm_entry(report, 'mem_off')
    control = _arm_entry(report, NEGATIVE_CONTROL_ARM.get(family, 'shuffled_v'))

    checks: List[Dict[str, Any]] = []

    def add(name: str, passed: bool, detail: str) -> None:
        checks.append({'name': name, 'passed': bool(passed), 'detail': detail})

    data_ok = all(
        entry is not None and entry.get('n', 0) > 0
        for entry in (text_rag, hybrid, ablation, mem_off, control)
    )
    add(
        'all_arms_scored',
        data_ok,
        'every arm (text_rag baseline included) needs at least one scored row',
    )
    missing = sum(int(entry.get('n_missing', 0)) for entry in report.get('arms', []))
    add('no_missing_outputs', missing == 0, 'missing arm outputs=' + str(missing))
    if not data_ok:
        return {
            'passed': False,
            'attention_only_arm': ablation_name,
            'checks': checks,
            'failures': [check['name'] for check in checks if not check['passed']],
        }

    def metric(entry: Mapping[str, Any], key: str) -> float:
        value = entry.get(key)
        return float(value) if value is not None else 0.0

    hybrid_sym = metric(hybrid, 'sym_f1')
    ablation_sym = metric(ablation, 'sym_f1')
    hybrid_span = metric(hybrid, 'exact_span_recall')
    ablation_span = metric(ablation, 'exact_span_recall')

    beats = (hybrid_sym > ablation_sym) or (hybrid_span > ablation_span)
    regressed = (hybrid_sym < ablation_sym) or (hybrid_span < ablation_span)
    add(
        'hybrid_beats_attention_only',
        beats and not regressed,
        'hybrid sym_f1='
        + str(hybrid_sym)
        + ' span='
        + str(hybrid_span)
        + ' vs '
        + ablation_name
        + ' sym_f1='
        + str(ablation_sym)
        + ' span='
        + str(ablation_span),
    )

    control_sym = metric(control, 'sym_f1')
    mem_off_sym = metric(mem_off, 'sym_f1')
    control_span = metric(control, 'exact_span_recall')
    mem_off_span = metric(mem_off, 'exact_span_recall')
    collapsed = (
        control_sym <= mem_off_sym + collapse_tolerance
        and control_span <= mem_off_span + collapse_tolerance
    )
    add(
        'shuffled_v_collapses_to_mem_off',
        collapsed,
        'shuffled_v sym_f1='
        + str(control_sym)
        + ' span='
        + str(control_span)
        + ' vs mem_off sym_f1='
        + str(mem_off_sym)
        + ' span='
        + str(mem_off_span),
    )
    add(
        'shuffled_v_below_hybrid_prefix',
        control_sym < hybrid_sym,
        'shuffled_v sym_f1=' + str(control_sym) + ' vs hybrid sym_f1=' + str(hybrid_sym),
    )

    leaks = report.get('leaks', {})
    total_leaks = int(leaks.get('total', 0))
    add('zero_leaks', total_leaks == 0, 'total leaks=' + str(total_leaks))

    audit_missing = sum(int(entry.get('n_leak_audit_missing', 0)) for entry in report.get('arms', []))
    add('leak_audit_available', audit_missing == 0, 'rows without a leak audit=' + str(audit_missing))

    failures = [check['name'] for check in checks if not check['passed']]
    # P1-12: Emit structured 2x2 causal decomposition (KV ok/shuf x recurrent ok/reset)
    # alongside the existing promotion rule so residual recurrent contribution is visible.
    causal_2x2 = {
        'kv_ok_rec_ok': {'arm': 'hybrid_prefix', 'sym_f1': hybrid_sym, 'exact_span_recall': hybrid_span},
        'kv_ok_rec_reset': {'arm': ablation_name, 'sym_f1': ablation_sym, 'exact_span_recall': ablation_span},
        'kv_shuf_rec_ok': {'arm': 'shuffled_v', 'sym_f1': control_sym, 'exact_span_recall': control_span},
        'no_evidence': {'arm': 'mem_off', 'sym_f1': mem_off_sym, 'exact_span_recall': mem_off_span},
        'recurrent_gain_sym_f1': round(hybrid_sym - ablation_sym, 6),
        'attention_gain_sym_f1': round(hybrid_sym - control_sym, 6),
    }
    return {
        'passed': not failures,
        'attention_only_arm': ablation_name,
        'collapse_tolerance': collapse_tolerance,
        'metrics': {
            'hybrid_prefix': {'sym_f1': hybrid_sym, 'exact_span_recall': hybrid_span},
            ablation_name: {'sym_f1': ablation_sym, 'exact_span_recall': ablation_span},
            'mem_off': {'sym_f1': mem_off_sym, 'exact_span_recall': mem_off_span},
            'shuffled_v': {'sym_f1': control_sym, 'exact_span_recall': control_span},
        },
        'causal_2x2': causal_2x2,
        'checks': checks,
        'failures': failures,
    }


# ---------------------------------------------------------------------------
# Parity gate
# ---------------------------------------------------------------------------


def _cosine(left: Sequence[float], right: Sequence[float]) -> Optional[float]:
    if len(left) != len(right) or not left:
        return None
    dot = 0.0
    left_norm = 0.0
    right_norm = 0.0
    for a, b in zip(left, right):
        dot += a * b
        left_norm += a * a
        right_norm += b * b
    if left_norm <= 0.0 or right_norm <= 0.0:
        return None
    return dot / (math.sqrt(left_norm) * math.sqrt(right_norm))


def _all_finite(values: Sequence[Any]) -> bool:
    for value in values:
        if not isinstance(value, (int, float)) or isinstance(value, bool):
            return False
        if not math.isfinite(float(value)):
            return False
    return True


def evaluate_parity_case(
    raw: Mapping[str, Any],
    *,
    family: str,
    index: int = 0,
    min_cosine: float = PARITY_MIN_COSINE,
    min_prefix_len: int = PARITY_MIN_PREFIX_LEN,
    min_idx_top_k: Optional[int] = None,
    min_kpool: Optional[int] = None,
) -> Dict[str, Any]:
    """Score one recorded parity case. Returns a dict with failure reasons."""
    if not isinstance(raw, Mapping):
        raise FixtureError('parity case must be a JSON object')
    if family not in FAMILY_ARCH:
        raise FixtureError('unknown family: ' + str(family))

    name = str(raw.get('name', 'case_' + str(index)))
    restore = str(raw.get('restore', 'hybrid_prefix'))
    if restore not in ('hybrid_prefix', 'attention_only'):
        raise FixtureError('case ' + name + ' has an unknown restore mode: ' + restore)

    slot = str(raw.get('slot', ''))
    path_raw = str(raw.get('path', ''))
    path = PATH_ALIASES.get(path_raw, '')
    prefix_len = raw.get('prefix_len')
    if not isinstance(prefix_len, int) or isinstance(prefix_len, bool):
        raise FixtureError('case ' + name + ' needs an integer prefix_len')

    coverage_failures: List[str] = []
    parity_failures: List[str] = []

    if slot not in PARITY_SLOTS:
        coverage_failures.append('unknown_slot')
    if not path:
        coverage_failures.append('unknown_path')
    if prefix_len <= min_prefix_len:
        coverage_failures.append('prefix_len_not_above_' + str(min_prefix_len))

    restored_logits = raw.get('restored_logits')
    reference_logits = raw.get('reference_logits')
    cosine: Optional[float] = None
    finite = True
    raw_logits_present = restored_logits is not None or reference_logits is not None
    if raw_logits_present:
        if not isinstance(restored_logits, Sequence) or not isinstance(reference_logits, Sequence):
            raise FixtureError('case ' + name + ' logits must be lists')
        finite = _all_finite(restored_logits) and _all_finite(reference_logits)
        if not finite:
            parity_failures.append('non_finite_logits')
        else:
            cosine = _cosine([float(v) for v in restored_logits], [float(v) for v in reference_logits])
            if cosine is None:
                parity_failures.append('cosine_unavailable')
            else:
                recorded_cos = raw.get('cosine')
                if recorded_cos is not None:
                    if not isinstance(recorded_cos, (int, float)) or isinstance(recorded_cos, bool):
                        raise FixtureError('case ' + name + ' cosine must be a number')
                    rec_cos_f = float(recorded_cos)
                    if not math.isfinite(rec_cos_f) or abs(rec_cos_f - cosine) > 1e-3:
                        parity_failures.append('cosine_contradicts_raw_logits')
    else:
        recorded_cos = raw.get('cosine')
        if recorded_cos is None:
            parity_failures.append('cosine_unavailable')
        else:
            if not isinstance(recorded_cos, (int, float)) or isinstance(recorded_cos, bool):
                raise FixtureError('case ' + name + ' cosine must be a number')
            cosine = float(recorded_cos)
            if not math.isfinite(cosine):
                finite = False
                parity_failures.append('non_finite_logits')
            elif abs(cosine) > 1.0 + 1e-6:
                finite = False
                parity_failures.append('invalid_cosine_range')
        # P0-08: When raw logits are absent, require explicit `finite=True` (never assume).
        recorded_finite = raw.get('finite')
        if recorded_finite is not True:
            finite = False
            parity_failures.append('non_finite_logits')

    if cosine is not None and math.isfinite(cosine) and abs(cosine) <= 1.0 + 1e-6 and cosine < min_cosine:
        parity_failures.append('cosine_below_threshold')

    # Always compute top-1 directly from raw logits when available, and fail closed if
    # recorded summary metadata (restored_top1 / reference_top1 / first_token_match) contradicts them.
    top1_match: Optional[bool] = None
    restored_top1 = raw.get('restored_top1')
    reference_top1 = raw.get('reference_top1')
    if isinstance(restored_top1, bool):
        raise FixtureError('case ' + name + ' restored_top1 must not be a boolean')
    if isinstance(reference_top1, bool):
        raise FixtureError('case ' + name + ' reference_top1 must not be a boolean')
    recorded_ftm = raw.get('first_token_match')
    if recorded_ftm is not None and not isinstance(recorded_ftm, bool):
        raise ContractError('first_token_match must be a boolean')
    if (
        isinstance(restored_logits, Sequence)
        and isinstance(reference_logits, Sequence)
        and restored_logits
        and reference_logits
        and finite
    ):
        raw_restored_arg = max(range(len(restored_logits)), key=lambda i: float(restored_logits[i]))
        raw_reference_arg = max(range(len(reference_logits)), key=lambda i: float(reference_logits[i]))
        raw_top1_match = raw_restored_arg == raw_reference_arg
        contradiction = False
        if restored_top1 is not None and int(restored_top1) != raw_restored_arg:
            contradiction = True
        if reference_top1 is not None and int(reference_top1) != raw_reference_arg:
            contradiction = True
        if recorded_ftm is not None and recorded_ftm != raw_top1_match:
            contradiction = True
        if contradiction:
            parity_failures.append('top1_contradicts_raw_logits')
        top1_match = raw_top1_match
    elif restored_top1 is not None and reference_top1 is not None:
        top1_match = restored_top1 == reference_top1
        if recorded_ftm is not None and recorded_ftm != top1_match:
            parity_failures.append('top1_contradicts_metadata')
    elif recorded_ftm is not None:
        top1_match = recorded_ftm
    if top1_match is None:
        parity_failures.append('top1_unavailable')
    elif not top1_match:
        parity_failures.append('top1_first_token_mismatch')

    reference_kind = str(raw.get('reference_kind', REFERENCE_KIND))
    if reference_kind != REFERENCE_KIND:
        parity_failures.append('reference_not_uninterrupted')

    eff_min_idx_top_k = (
        QWEN4_DEFAULT_IDX_TOP_K if (min_idx_top_k is None and family == 'qwen4') else (min_idx_top_k or 1)
    )
    eff_min_kpool = (
        QWEN4_DEFAULT_KPOOL if (min_kpool is None and family == 'qwen4') else (min_kpool or 1)
    )
    sparse_crossed: Optional[bool] = None
    sparse_active: Optional[bool] = None
    if all(key in raw for key in ('pos0', 'n', 'idx_top_k', 'kpool')):
        for sp_key in ('pos0', 'n', 'idx_top_k', 'kpool'):
            v = raw[sp_key]
            if isinstance(v, bool) or not isinstance(v, int):
                raise FixtureError(f'case {name} field {sp_key} must be an integer')
        pos0 = int(raw['pos0'])
        n_tokens = int(raw['n'])
        idx_top_k = int(raw['idx_top_k'])
        kpool = int(raw['kpool'])
        if n_tokens <= 0 or idx_top_k < eff_min_idx_top_k or kpool < eff_min_kpool or pos0 < 0:
            coverage_failures.append('invalid_sparse_threshold_geometry')
            sparse_active = False
            sparse_crossed = False
        elif pos0 < prefix_len:
            # P1-7B / P0-08: Post-restore continuation cannot start before the restored prefix!
            coverage_failures.append('invalid_continuation_pos0')
            sparse_active = False
            sparse_crossed = False
        else:
            if 'tmax' in raw and raw['tmax'] is not None:
                tmax_v = raw['tmax']
                if isinstance(tmax_v, bool) or not isinstance(tmax_v, int) or (pos0 + n_tokens) > tmax_v:
                    coverage_failures.append('continuation_exceeds_tmax')
            threshold = idx_top_k + kpool - 1
            sparse_active = (pos0 + n_tokens) > threshold
            # Require actual dense->sparse transition during post-restore continuation
            # (starts at or below the threshold and crosses strictly past it).
            sparse_crossed = (pos0 <= threshold < (pos0 + n_tokens)) and (
                'continuation_exceeds_tmax' not in coverage_failures
            )
    elif family == 'qwen4' and restore == 'hybrid_prefix':
        # Q4 requires a sparse-threshold repeat, so the inputs must be recorded.
        coverage_failures.append('sparse_threshold_inputs_missing')

    failures = coverage_failures + parity_failures
    return {
        'name': name,
        'family': family,
        'arch': FAMILY_ARCH[family],
        'restore': restore,
        'slot': slot,
        'path': path,
        'path_label': path_raw,
        'prefix_len': prefix_len,
        'cosine_raw': cosine,
        'cosine': None if (cosine is None or not math.isfinite(cosine)) else round(cosine, 6),
        'finite': finite,
        'top1_match': top1_match,
        'metrics_available': (
            cosine is not None
            and math.isfinite(cosine)
            and abs(cosine) <= 1.0 + 1e-6
            and top1_match is not None
        ),
        'reference_kind': reference_kind,
        'qsa_sparse_active': sparse_active,
        'qsa_sparse_threshold_crossed': sparse_crossed,
        'coverage_failures': coverage_failures,
        'parity_failures': parity_failures,
        'failures': failures,
        'passed': not failures,
    }


def run_parity_gate(
    *,
    family: str,
    cases: Sequence[Mapping[str, Any]],
    min_cosine: float = PARITY_MIN_COSINE,
    min_prefix_len: int = PARITY_MIN_PREFIX_LEN,
    require_sparse_threshold: Optional[bool] = None,
    position_contract: Optional[str] = None,
    rope_dim: Optional[int] = None,
    position_contract_reconciled: bool = False,
    min_idx_top_k: Optional[int] = None,
    min_kpool: Optional[int] = None,
) -> Dict[str, Any]:
    """Evaluate recorded parity cases against every S4 parity requirement."""
    if family not in FAMILY_ARCH:
        raise FixtureError('unknown family: ' + family)
    assert_position_contract(
        family,
        position_contract=position_contract,
        rope_dim=rope_dim,
        reconciled=position_contract_reconciled,
    )
    # Q4 always requires a sparse-threshold repeat; the flag only adds it for other families.
    sparse_required = True if family == 'qwen4' else bool(require_sparse_threshold)

    evaluated = [
        evaluate_parity_case(
            case,
            family=family,
            index=index,
            min_cosine=min_cosine,
            min_prefix_len=min_prefix_len,
            min_idx_top_k=min_idx_top_k,
            min_kpool=min_kpool,
        )
        for index, case in enumerate(cases)
    ]
    hybrid_cases = [case for case in evaluated if case['restore'] == 'hybrid_prefix']
    control_cases = [case for case in evaluated if case['restore'] == 'attention_only']
    passing_hybrid = [case for case in hybrid_cases if case['passed']]

    checks: List[Dict[str, Any]] = []

    def add(name: str, passed: bool, detail: str) -> None:
        checks.append({'name': name, 'passed': bool(passed), 'detail': detail})

    add('hybrid_cases_present', bool(hybrid_cases), 'hybrid cases=' + str(len(hybrid_cases)))
    add(
        'all_hybrid_cases_passed',
        bool(hybrid_cases) and all(case['passed'] for case in hybrid_cases),
        'failed hybrid cases='
        + ', '.join(
            f"{case['name']}:{'|'.join(case['failures'])}"
            for case in hybrid_cases
            if not case['passed']
        ),
    )
    add(
        'prefix_len_above_' + str(min_prefix_len),
        bool(hybrid_cases)
        and all(case['prefix_len'] > min_prefix_len for case in hybrid_cases),
        'prefix lengths=' + ', '.join(str(case['prefix_len']) for case in hybrid_cases),
    )
    slots = {case['slot'] for case in passing_hybrid}
    add(
        'slot_coverage',
        all(slot in slots for slot in PARITY_SLOTS),
        'passing slots=' + ', '.join(sorted(slots)),
    )
    paths = {case['path'] for case in passing_hybrid}
    add(
        'path_coverage',
        all(path in paths for path in REQUIRED_PATHS),
        'passing paths=' + ', '.join(sorted(paths)),
    )
    slot_path_pairs = {(case['slot'], case['path']) for case in passing_hybrid}
    required_pairs = [(slot, path) for slot in PARITY_SLOTS for path in REQUIRED_PATHS]
    add(
        'slot_path_matrix_coverage',
        all(pair in slot_path_pairs for pair in required_pairs),
        'passing (slot,path) pairs='
        + ', '.join(f'{s}:{p}' for s, p in sorted(slot_path_pairs)),
    )
    add(
        'finite_logits',
        bool(hybrid_cases) and all(case['finite'] for case in hybrid_cases),
        'non-finite hybrid cases='
        + str(sum(0 if case['finite'] else 1 for case in hybrid_cases)),
    )
    raw_cosines = [
        case['cosine_raw']
        for case in hybrid_cases
        if case['cosine_raw'] is not None and math.isfinite(case['cosine_raw'])
    ]
    add(
        'cosine_at_or_above_threshold',
        bool(hybrid_cases)
        and all(
            case['cosine_raw'] is not None
            and math.isfinite(case['cosine_raw'])
            and case['cosine_raw'] >= min_cosine
            for case in hybrid_cases
        ),
        'min cosine=' + str(min(raw_cosines, default=None)),
    )
    add(
        'top1_first_token_match',
        bool(hybrid_cases) and all(case['top1_match'] is True for case in hybrid_cases),
        'top-1 mismatches='
        + str(sum(0 if case['top1_match'] else 1 for case in hybrid_cases)),
    )
    def _control_diverged(case: Mapping[str, Any]) -> bool:
        # P1-7A / P0-08: Require complete valid coverage (valid slot, valid path, prefix_len >
        # min_prefix_len), validated finite bounded metrics, AND allow ONLY genuine divergence
        # reasons (cosine_below_threshold / top1_first_token_mismatch) — rejecting every invalid,
        # non-finite, or contradictory control.
        if case.get('coverage_failures'):
            return False
        if not (bool(case.get('metrics_available')) and bool(case.get('finite'))):
            return False
        allowed_div = {'cosine_below_threshold', 'top1_first_token_mismatch'}
        p_fails = set(case.get('parity_failures') or ())
        return bool(p_fails) and p_fails.issubset(allowed_div)

    add(
        'attention_only_control_fails_parity',
        bool(control_cases) and all(_control_diverged(case) for case in control_cases),
        'control cases='
        + str(len(control_cases))
        + ' control cases with recorded metrics='
        + str(sum(1 for case in control_cases if case['metrics_available']))
        + ' diverging control cases='
        + str(sum(1 for case in control_cases if _control_diverged(case))),
    )
    if sparse_required:
        crossed = any(
            case['passed'] and case['qsa_sparse_threshold_crossed'] is True
            for case in hybrid_cases
        )
        add(
            'qsa_sparse_threshold_crossed',
            crossed,
            'passing cases crossing the QSA sparse threshold='
            + str(
                sum(
                    1
                    for case in hybrid_cases
                    if case['passed'] and case['qsa_sparse_threshold_crossed'] is True
                )
            ),
        )

    failures = [check['name'] for check in checks if not check['passed']]
    return {
        'schema': SCHEMA_PARITY,
        'mode': 'parity-gate',
        'family': family,
        'arch': FAMILY_ARCH[family],
        'thresholds': {
            'min_prefix_len_exclusive': min_prefix_len,
            'min_cosine': min_cosine,
            'sparse_threshold_required': sparse_required,
        },
        'cases': evaluated,
        'coverage': {
            'slots': sorted(slots),
            'paths': sorted(paths),
            'slot_path_pairs': [f'{s}:{p}' for s, p in sorted(slot_path_pairs)],
            'n_hybrid': len(hybrid_cases),
            'n_attention_only_control': len(control_cases),
            'n_sparse_threshold_crossed': sum(
                1 for case in hybrid_cases if case['qsa_sparse_threshold_crossed'] is True
            ),
        },
        'checks': checks,
        'failures': failures,
        'passed': not failures,
        'hardware_measurements': None,
        'notes': [
            'Parity is evaluated against uninterrupted full-prompt decode.',
            'Attention-only restore must fail the fuller parity check.',
        ],
    }


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


def load_records(path: Path) -> List[Dict[str, Any]]:
    """Load a JSON list, a JSON object with rows/records/cases, or JSONL."""
    text = Path(path).read_text(encoding='utf-8')
    stripped = text.strip()
    if not stripped:
        raise FixtureError('fixture file is empty: ' + str(path))
    lines = [line for line in stripped.splitlines() if line.strip()]
    if len(lines) > 1:
        try:
            return [json.loads(line) for line in lines]
        except json.JSONDecodeError:
            pass
    try:
        parsed = json.loads(stripped)
    except json.JSONDecodeError as exc:
        raise FixtureError('fixture is neither JSON nor JSONL: ' + str(path)) from exc
    if isinstance(parsed, list):
        return list(parsed)
    if isinstance(parsed, Mapping):
        for key in ('rows', 'records', 'cases'):
            if key in parsed:
                value = parsed[key]
                if not isinstance(value, list):
                    raise FixtureError(key + ' must be a list in ' + str(path))
                return list(value)
        return [dict(parsed)]
    raise FixtureError('unsupported fixture shape in ' + str(path))


def load_parity_cases(path: Path) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    text = Path(path).read_text(encoding='utf-8')
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError as exc:
        raise FixtureError('parity fixture must be JSON: ' + str(exc)) from exc
    if isinstance(parsed, list):
        return ({}, list(parsed))
    if isinstance(parsed, Mapping):
        cases = parsed.get('cases')
        if not isinstance(cases, list):
            raise FixtureError('parity fixture object needs a cases list')
        meta = {key: value for key, value in parsed.items() if key != 'cases'}
        return (meta, list(cases))
    raise FixtureError('unsupported parity fixture shape')


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog='eval_hybrid_state.py',
        description='S4 shared Approach 2 parity gate and five-arm eval runner',
    )
    subparsers = parser.add_subparsers(dest='command')

    eval_parser = subparsers.add_parser('eval', help='run the five S4 arms')
    eval_parser.add_argument('--mode', choices=['eval'], default='eval')
    eval_parser.add_argument('--family', required=True, choices=sorted(FAMILY_ARCH))
    eval_parser.add_argument('--contract', required=True, type=Path)
    eval_parser.add_argument('--fixtures', required=True, type=Path)
    eval_parser.add_argument('--generation-budget', type=int, default=256)
    eval_parser.add_argument('--backend', default=None)
    eval_parser.add_argument('--tripi-server', default=None, help='Live tripi-server host:port for TriPiHttpBackend')
    eval_parser.add_argument('--tripi-model', default=None, help='Optional model override for TriPiHttpBackend')
    eval_parser.add_argument(
        '--tenant-id',
        default='mf_teval_hybrid',
        help='Tenant ID (mf_t<tenant>) for TriPiHttpBackend',
    )
    eval_parser.add_argument('--tmax', type=int, default=8192, help='Target tmax passed to /v1/hybridstate/*/capture')
    eval_parser.add_argument('--http-timeout', type=float, default=120.0, help='HTTP timeout in seconds')
    eval_parser.add_argument('--require-promotion', action='store_true')
    eval_parser.add_argument(
        '--require-system-prompt',
        action='store_true',
        default=False,
        help='Batch 10 (#1175/#1187): fail closed if serving contract has empty/null system_prompt (default False; warns loudly otherwise)',
    )
    eval_parser.add_argument('--out', type=Path, default=None)
    eval_parser.add_argument('--indent', type=int, default=2)

    parity_parser = subparsers.add_parser('parity-gate', help='run the named parity gate')
    parity_parser.add_argument('--mode', choices=['parity-gate'], default='parity-gate')
    parity_parser.add_argument('--family', required=True, choices=sorted(FAMILY_ARCH))
    parity_parser.add_argument('--fixtures', required=True, type=Path)
    parity_parser.add_argument('--min-cosine', type=float, default=PARITY_MIN_COSINE)
    parity_parser.add_argument('--min-prefix-len', type=int, default=PARITY_MIN_PREFIX_LEN)
    parity_parser.add_argument('--require-sparse-threshold', action='store_true')
    parity_parser.add_argument('--out', type=Path, default=None)
    parity_parser.add_argument('--indent', type=int, default=2)

    conv_parser = subparsers.add_parser(
        'convert-fixtures', help='convert locked_120 or Suite 1 rows into S4 hybrid eval fixtures'
    )
    conv_parser.add_argument('--source', required=True, choices=['locked120', 'suite1'])
    conv_parser.add_argument('--input', required=True, type=Path)
    conv_parser.add_argument('--bank', type=Path, default=None, help='Memory bank JSON/JSONL (required for suite1)')
    conv_parser.add_argument('--retrieval-manifest', type=Path, default=None, help='Optional locked_120 hits JSON')
    conv_parser.add_argument('--tenant-id', default='t1')
    conv_parser.add_argument('--repo-id', default='r1')
    conv_parser.add_argument('--snapshot-ts', type=int, default=1000)
    conv_parser.add_argument('--out', type=Path, default=None)
    conv_parser.add_argument('--indent', type=int, default=2)
    return parser


def _normalize_argv(argv: Sequence[str]) -> List[str]:
    args = list(argv)
    if args and args[0] in ('eval', 'parity-gate', 'convert-fixtures'):
        return args
    for index, token in enumerate(args):
        if token == '--mode' and index + 1 < len(args):
            return [args[index + 1]] + args
        if token.startswith('--mode='):
            return [token.split('=', 1)[1]] + args
    return args


def _emit(report: Any, out: Optional[Path], indent: int) -> None:
    payload = json.dumps(report, indent=indent, sort_keys=False)
    if out is not None:
        Path(out).write_text(payload + NEWLINE, encoding='utf-8')
    print(payload)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(_normalize_argv(list(sys.argv[1:] if argv is None else argv)))
    if args.command is None:
        parser.error('a subcommand or --mode is required')

    try:
        if args.command == 'convert-fixtures':
            src_rows = load_records(args.input)
            if args.source == 'locked120':
                hits_by_id: Optional[Dict[str, Any]] = None
                if args.retrieval_manifest is not None:
                    hits_by_id = load_locked_120_retrieval_manifest(args.retrieval_manifest)
                converted = convert_locked_120_rows(
                    src_rows,
                    hits_by_id,
                    tenant_id=args.tenant_id,
                    repo_id=args.repo_id,
                    snapshot_ts=args.snapshot_ts,
                )
            else:
                if args.bank is None:
                    raise FixtureError('--bank is required for --source suite1')
                bank_rows = load_records(args.bank)
                bank_map = {str(r['id']): r for r in bank_rows if 'id' in r}
                converted = convert_suite1_counterfactual_rows(
                    src_rows,
                    bank_map,
                    tenant_id=args.tenant_id,
                    repo_id=args.repo_id,
                    snapshot_ts=args.snapshot_ts,
                )
            _emit({'rows': converted}, args.out, args.indent)
            return 0

        if args.command == 'eval':
            if args.backend and args.tripi_server:
                raise ContractError('--backend and --tripi-server cannot be combined')
            contract = load_serving_contract(
                args.contract,
                require_system_prompt=bool(getattr(args, 'require_system_prompt', False)),
            )
            if contract.family != args.family:
                raise ContractError(
                    'contract family ' + contract.family + ' does not match --family ' + args.family
                )
            rows = load_records(args.fixtures)
            if args.tripi_server:
                factory = make_tripi_http_backend_factory(
                    server_addr=args.tripi_server,
                    contract=contract,
                    tenant_id=args.tenant_id,
                    model=args.tripi_model,
                    tmax=args.tmax,
                    timeout_s=args.http_timeout,
                )
                backend_label = 'tripi_http:' + str(args.tripi_server)
            else:
                factory = load_backend(args.backend)
                backend_label = 'plugin:' + args.backend if args.backend else 'fixture'
            report = run_eval(
                contract=contract,
                rows=rows,
                generation_budget=args.generation_budget,
                backend_factory=factory,
                backend_label=backend_label,
            )
            _emit(report, args.out, args.indent)
            if args.require_promotion and not report['promotion']['passed']:
                return 1
            return 0

        meta, cases = load_parity_cases(args.fixtures)
        family = args.family or str(meta.get('family', ''))
        reconciled_raw = meta.get('position_contract_reconciled', False)
        if not isinstance(reconciled_raw, bool):
            raise ContractError('position_contract_reconciled must be a boolean')
        report = run_parity_gate(
            family=family,
            cases=cases,
            min_cosine=args.min_cosine,
            min_prefix_len=args.min_prefix_len,
            require_sparse_threshold=args.require_sparse_threshold,
            position_contract=meta.get('position_contract'),
            rope_dim=meta.get('rope_dim'),
            position_contract_reconciled=reconciled_raw,
        )
        _emit(report, args.out, args.indent)
        return 0 if report['passed'] else 1
    except HybridStateEvalError as exc:
        print('error: ' + str(exc), file=sys.stderr)
        return 2


if __name__ == '__main__':
    sys.exit(main())
