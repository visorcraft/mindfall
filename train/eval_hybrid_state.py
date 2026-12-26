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
import hashlib
import importlib
import json
import math
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Protocol, Sequence, Tuple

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


def sha256_hex(text: str) -> str:
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


# ---------------------------------------------------------------------------
# Serving contract
# ---------------------------------------------------------------------------


MEM_QUERY_STOP = '</mem_query>'

# Rust `FamilyContract` arch -> family table (src/model_family.rs:33-47).
CONTRACT_ARCH_FAMILY: Dict[str, str] = {
    'gemma4': 'bolt',
    'nemotron_h': 'cascade3',
    'nemotron_h_moe': 'cascade3',
    'qwen4exp': 'qwen4',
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


def load_serving_contract(path: Path) -> ServingContract:
    try:
        raw = json.loads(Path(path).read_text(encoding='utf-8'))
    except FileNotFoundError as exc:
        raise ContractError('serving contract not found: ' + str(path)) from exc
    except json.JSONDecodeError as exc:
        raise ContractError('serving contract is not valid JSON: ' + str(exc)) from exc
    return validate_serving_contract(raw, contract_path=path)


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
    if row.valid_to_ts is not None and row.valid_to_ts <= snapshot_ts:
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
# Metrics
# ---------------------------------------------------------------------------

_SYMBOL_RE = re.compile('[A-Za-z_][A-Za-z0-9_]*(?:(?:[.]|::|->)[A-Za-z_][A-Za-z0-9_]*)*')
_ARTICLES = ('a', 'an', 'the')


def _is_code_like(symbol: str) -> bool:
    if any(ch in symbol for ch in ('_', '.', ':', '-')):
        return True
    if any(ch.isdigit() for ch in symbol):
        return True
    return any(ch.isupper() for ch in symbol[1:])


def normalize_answer(text: str) -> str:
    lowered = str(text).lower()
    cleaned = ''.join(
        ch if (ch.isalnum() or ch.isspace()) else ' ' for ch in lowered
    )
    tokens = [token for token in cleaned.split() if token not in _ARTICLES]
    return ' '.join(tokens)


def compute_ans_f1(gold: str, pred: str) -> float:
    gold_tokens = normalize_answer(gold).split()
    pred_tokens = normalize_answer(pred).split()
    if not gold_tokens or not pred_tokens:
        return 0.0
    common = 0
    remaining = list(pred_tokens)
    for token in gold_tokens:
        if token in remaining:
            remaining.remove(token)
            common += 1
    if common == 0:
        return 0.0
    precision = common / float(len(pred_tokens))
    recall = common / float(len(gold_tokens))
    return 2 * precision * recall / (precision + recall)


def _symbol_present_exact(symbol: str, text: str) -> bool:
    """Exact code-token boundary check so 'Foo' does NOT match 'FooBar'."""
    pattern = re.compile('(?<![A-Za-z0-9_])' + re.escape(symbol) + '(?![A-Za-z0-9_])')
    return bool(pattern.search(text))


def compute_exact_symbol_metrics(
    expected_symbols: Sequence[str],
    answer: str,
) -> Tuple[Optional[float], Optional[float], Optional[float]]:
    """Return (recall, precision, f1) over expected symbols present on a token boundary."""
    expected = [str(sym) for sym in expected_symbols if str(sym)]
    if not expected:
        return (None, None, None)
    found = [sym for sym in expected if _symbol_present_exact(sym, answer)]
    recall = len(found) / float(len(expected))
    answer_symbols = {sym for sym in _SYMBOL_RE.findall(answer) if _is_code_like(sym)}
    denom = max(len(answer_symbols), len(found))
    precision = (len(found) / float(denom)) if denom else 0.0
    if precision + recall == 0:
        return (recall, precision, 0.0)
    f1 = 2 * precision * recall / (precision + recall)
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
    known = {record['memory_id'] for record in forbidden}
    for record in explicit:
        if not isinstance(record, Mapping):
            raise FixtureError('forbidden record must be a JSON object')
        memory_id = hit_memory_id(record)
        reason = str(record.get('reason', ''))
        if reason not in LEAK_REASONS:
            raise FixtureError('forbidden record needs a reason in ' + ', '.join(LEAK_REASONS))
        if memory_id in known:
            continue
        forbidden.append(
            {
                'memory_id': memory_id,
                'reason': reason,
                'content': str(record.get('content', '')),
                'forbidden_spans': list(record.get('forbidden_spans') or []),
            }
        )
        known.add(memory_id)

    authorized_ids = {hit['memory_id'] for hit in authorized}
    overlap = authorized_ids & known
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
                parity_failures.append('non_finite_logits')
        recorded_finite = raw.get('finite')
        if recorded_finite is not None:
            if recorded_finite is not True:
                finite = False
                parity_failures.append('non_finite_logits')

    if cosine is not None and math.isfinite(cosine) and cosine < min_cosine:
        parity_failures.append('cosine_below_threshold')

    # Always compute top-1 directly from raw logits when available, and fail closed if
    # recorded summary metadata (restored_top1 / reference_top1 / first_token_match) contradicts them.
    top1_match: Optional[bool] = None
    restored_top1 = raw.get('restored_top1')
    reference_top1 = raw.get('reference_top1')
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

    sparse_crossed: Optional[bool] = None
    sparse_active: Optional[bool] = None
    if all(key in raw for key in ('pos0', 'n', 'idx_top_k', 'kpool')):
        pos0 = int(raw['pos0'])
        n_tokens = int(raw['n'])
        idx_top_k = int(raw['idx_top_k'])
        kpool = int(raw['kpool'])
        threshold = idx_top_k + kpool - 1
        sparse_active = (pos0 + n_tokens) > threshold
        # Require actual dense->sparse transition during post-restore continuation
        # (starts at or below the threshold and crosses strictly past it).
        sparse_crossed = pos0 <= threshold < (pos0 + n_tokens)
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
        'cosine': None if cosine is None else round(cosine, 6),
        'finite': finite,
        'top1_match': top1_match,
        'metrics_available': cosine is not None and top1_match is not None,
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
        invalid_control_reasons = {
            'reference_not_uninterrupted',
            'top1_contradicts_raw_logits',
            'top1_contradicts_metadata',
            'cosine_contradicts_raw_logits',
        }
        if any(r in case['parity_failures'] for r in invalid_control_reasons):
            return False
        return bool(case['metrics_available']) and bool(case['finite']) and (
            'cosine_below_threshold' in case['parity_failures']
            or 'top1_first_token_mismatch' in case['parity_failures']
        )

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
    eval_parser.add_argument('--require-promotion', action='store_true')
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
    return parser


def _normalize_argv(argv: Sequence[str]) -> List[str]:
    args = list(argv)
    if args and args[0] in ('eval', 'parity-gate'):
        return args
    for index, token in enumerate(args):
        if token == '--mode' and index + 1 < len(args):
            return [args[index + 1]] + args
        if token.startswith('--mode='):
            return [token.split('=', 1)[1]] + args
    return args


def _emit(report: Mapping[str, Any], out: Optional[Path], indent: int) -> None:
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
        if args.command == 'eval':
            contract = load_serving_contract(args.contract)
            if contract.family != args.family:
                raise ContractError(
                    'contract family ' + contract.family + ' does not match --family ' + args.family
                )
            rows = load_records(args.fixtures)
            factory = load_backend(args.backend)
            report = run_eval(
                contract=contract,
                rows=rows,
                generation_budget=args.generation_budget,
                backend_factory=factory,
                backend_label='plugin:' + args.backend if args.backend else 'fixture',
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
