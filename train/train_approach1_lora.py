#!/usr/bin/env python3
"""Mindfall P2d — Approach 1 Native Memory-Loop LoRA SFT Trainer.

Trains our primary commercial-clean backbone
(`nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-BF16`, `Gemma4ForConditionalGeneration`,
8B total / 4B effective, 64K context, OpenMDW-1.1, vision+audio preserved) or
configurable alternatives (`Qwen/Qwen3-4B-Instruct-2507`, `google/gemma-4-E4B-it`,
`google/gemma-4-E2B-it`) with LoRA so native memory-control spans
(<mem_query>, <mem_write>, <mem_supersede>, <mem_noop/>) are emitted directly
in the model's generation stream.

CRITICAL INVARIANTS:
1. Every token overlapping <mem_result>...</mem_result> (injected by MongrelDB
   at runtime) MUST have labels = -100 so the model NEVER learns to generate or
   hallucinate database outputs.
2. LoRA applies strictly to language-model projection layers only. All
   multimodal components (vision_tower, audio_tower, multi_modal_projector,
   embed_vision, embed_audio) remain 100% frozen so merged GGUF weights stay
   drop-in compatible with `Nemotron-3.5-Bolt-E4B-mmproj-BF16.gguf`.
3. Chat template formatting sets `enable_thinking=False` for fast memory-loop
   turns.

Zero-Python-on-MongrelDB contract:
Reads only flat JSONL / JSONL.GZ files and writes safetensors / merged HF
weights / GGUF export scripts. Never imports or connects to MongrelDB.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import re
import shutil
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

try:
    from memory_protocol import (
        MaskingStats,
        find_mem_result_char_spans,
        iter_jsonl,
        mask_labels_for_char_spans,
    )
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from memory_protocol import (
        MaskingStats,
        find_mem_result_char_spans,
        iter_jsonl,
        mask_labels_for_char_spans,
    )

DEFAULT_PRIMARY_MODEL = "nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-BF16"

MULTIMODAL_FROZEN_PREFIXES = (
    "vision_tower",
    "audio_tower",
    "multi_modal_projector",
    "mm_projector",
    "embed_vision",
    "embed_audio",
    "vision_model",
    "audio_model",
    "audio_projector",
    "vision_projector",
)

MODEL_PRESETS: Dict[str, Dict[str, Any]] = {
    "nemotron-bolt-e4b": {
        "model_name": DEFAULT_PRIMARY_MODEL,
        "license": "OpenMDW-1.1",
        "lora_target_modules": [
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
        "language_model_lora_regex": r".*language_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)$",
        "default_max_seq_len": 4096,
        "enable_thinking": False,
    },
    "qwen3-4b": {
        "model_name": "Qwen/Qwen3-4B-Instruct-2507",
        "license": "Apache-2.0",
        "lora_target_modules": [
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
        "default_max_seq_len": 4096,
        "enable_thinking": False,
    },
    "gemma4-e4b": {
        "model_name": "google/gemma-4-E4B-it",
        "license": "Apache-2.0",
        "lora_target_modules": [
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
        "language_model_lora_regex": r".*language_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)$",
        "default_max_seq_len": 4096,
        "enable_thinking": False,
    },
    "gemma4-e2b": {
        "model_name": "google/gemma-4-E2B-it",
        "license": "Apache-2.0",
        "lora_target_modules": [
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
        "language_model_lora_regex": r".*language_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)$",
        "default_max_seq_len": 4096,
        "enable_thinking": False,
    },
    "cascade-3-30b-a3b": {
        "model_name": "nvidia/Nemotron-Labs-Cascade-3-30B-A3B",
        "family": "cascade3",
        "arch": "nemotron_h_moe",
        "license": "OpenMDW-1.1",
        # Safe default hybrid LoRA: attention Q/K/V/O ONLY (router `gate`, routed experts,
        # and Mamba-2 recurrent projections stay frozen for initial qualification; P1-04).
        "lora_target_modules": [
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
        ],
        "language_model_lora_regex": r".*(language_model|backbone|model).*\.(q_proj|k_proj|v_proj|o_proj)$",
        "default_max_seq_len": 4096,
        "enable_thinking": False,
        "reasoning_effort": None,
        "requires_explicit_preset": True,
        "requires_family_contract": True,
    },
    "qwen4-35b-a3b": {
        "model_name": "Qwen/Qwen4-35B-A3B",
        "family": "qwen4",
        "arch": "qwen4exp",
        "license": "Apache-2.0",
        # Safe default hybrid LoRA: QSA attention Q/K/V/O ONLY (freezes all 256 routed experts,
        # MoE router `gate`, CPU-offloaded `ple_embedding`, and QSA `indexer`; P1-04).
        "lora_target_modules": [
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
        ],
        "language_model_lora_regex": r".*(language_model|model)\.(?!.*(?:experts|ple_embedding|indexer)).*\.(q_proj|k_proj|v_proj|o_proj)$",
        "default_max_seq_len": 4096,
        "enable_thinking": False,
        "reasoning_effort": "off",
        "requires_explicit_preset": True,
        "requires_family_contract": True,
    },
}

DEFAULT_PRESET = "nemotron-bolt-e4b"

# Presets that must never be selected implicitly and never warm-start from Bolt.
NEW_FAMILY_PRESETS = ("cascade-3-30b-a3b", "qwen4-35b-a3b")

PRESET_FAMILY: Dict[str, str] = {
    "nemotron-bolt-e4b": "bolt",
    "qwen3-4b": "legacy",
    "gemma4-e4b": "legacy",
    "gemma4-e2b": "legacy",
    "cascade-3-30b-a3b": "cascade3",
    "qwen4-35b-a3b": "qwen4",
}

# Families whose thinking-off control must fail closed (no silent kwarg drop).
FAIL_CLOSED_THINKING_FAMILIES = frozenset({"cascade3", "qwen4"})

DEFAULT_LORA_TARGET_LEAVES = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)

DEFAULT_LANGUAGE_MODEL_LORA_REGEX = (
    r".*language_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)$"
)

# GGUF tensor names for Cascade SSM state projections. LoRA target discovery must
# never resolve against GGUF tensor names.
GGUF_SSM_MODULE_NAMES = ("ssm_in", "ssm_out")

PROTOCOL_TAG_RE = re.compile(r"</?mem_(?:result|query)\b[^>]*>")

_CASCADE_MODEL_ID_RE = re.compile(
    r"(?:^|[^a-z0-9])(?:cascade(?:[-_. ]?3)?|nemotron[_-]?h(?:[_-]?moe)?)(?:[^a-z0-9]|$)",
    re.IGNORECASE,
)
_QWEN4_MODEL_ID_RE = re.compile(r"qwen[-_.]?4", re.IGNORECASE)


class ThinkingControlError(RuntimeError):
    """Raised when a family tokenizer rejects a required thinking-off control."""


def detect_model_family(model_id: Optional[str]) -> Optional[str]:
    """Detect a new-family backbone from a model id / path. None when unrecognized."""
    if not model_id:
        return None
    text = str(model_id)
    if _QWEN4_MODEL_ID_RE.search(text):
        return "qwen4"
    if _CASCADE_MODEL_ID_RE.search(text):
        return "cascade3"
    return None


def preset_family(preset_name: Optional[str]) -> str:
    return PRESET_FAMILY.get(str(preset_name), "bolt")


def module_names_from_model(model: Any) -> List[str]:
    """Collect actual module names from a loaded checkpoint (parameters as fallback)."""
    if hasattr(model, "named_modules"):
        names = [str(n) for n, _ in model.named_modules() if str(n)]
        if names:
            return names
    return [str(n) for n, _ in model.named_parameters()]


HYBRID_FORBIDDEN_LORA_PATH_TOKENS = (
    ".experts.",
    ".ple_embedding",
    ".indexer.",
    ".mlp.gate",
    ".block_sparse_moe.gate",
    ".mixer.gate",
)


def is_hybrid_forbidden_lora_target(name: str, *, family: str) -> bool:
    """Return True if `name` belongs to an MoE router, routed expert, PLE table, or QSA indexer."""
    if family not in FAIL_CLOSED_THINKING_FAMILIES:
        return False
    low = f".{str(name).strip().lower()}."
    if any(tok in low for tok in HYBRID_FORBIDDEN_LORA_PATH_TOKENS):
        return True
    parts = [p for p in str(name).strip().lower().split(".") if p]
    # P1-2(c): Match router `gate` component even when parameter/LoRA suffixes follow
    # (e.g. `model.layers.0.moe.gate.weight` or `...gate.lora_A.default.weight`); note that
    # MLP `gate_proj` has component `"gate_proj"` != `"gate"` so it is distinct.
    if "gate" in parts:
        return True
    return False


def audit_trainable_lora_parameters(
    model: Any,
    *,
    family: str,
) -> Dict[str, Any]:
    """Inventory all trainable parameters before optimizer creation and fail closed on
    forbidden hybrid targets (MoE routers, routed experts, PLE embeddings, QSA indexers)."""
    matched_names: List[str] = []
    total_params = 0
    for name, param in model.named_parameters():
        if not getattr(param, "requires_grad", False):
            continue
        if is_multimodal_param_name(name):
            raise RuntimeError(f"Multimodal parameter became trainable: {name!r}")
        if is_hybrid_forbidden_lora_target(name, family=family):
            raise RuntimeError(
                f"Forbidden hybrid parameter became trainable for family={family!r}: {name!r}"
            )
        matched_names.append(str(name))
        total_params += int(param.numel())
    return {
        "family": family,
        "trainable_param_tensors": len(matched_names),
        "trainable_params": total_params,
        "estimated_adamw_bytes": total_params * 16,
        "sample_names": matched_names[:16],
    }


def move_model_to_device_preserving_cpu_offload(
    model: Any,
    device: Any,
    *,
    family: str,
    config: Any = None,
) -> Tuple[Any, List[Any]]:
    """Move `model` onto `device` while keeping Qwen4's ~41 GB frozen `ple_embedding` on CPU
    (P0-07: never executes blanket `model.to(cuda)` over all 113.65 GB of Qwen4 weights)."""
    import torch

    dev = torch.device(device)
    hooks: List[Any] = []
    if family != "qwen4":
        return model.to(dev), hooks

    from hybrid_state_vjp import (
        _find_hybrid_decoder_layers,
        offload_qwen4_ple_embedding_to_cpu,
        resolve_qwen4_ple_layer_indices,
    )

    layers = _find_hybrid_decoder_layers(model)
    cfg_obj = config if config is not None else getattr(model, "config", None)
    ple_indices = resolve_qwen4_ple_layer_indices(cfg_obj, layers=layers) if cfg_obj is not None else ()
    if not ple_indices:
        ple_indices = tuple(
            idx
            for idx, lyr in enumerate(layers)
            if getattr(lyr, "ple", None) is not None
            and getattr(getattr(lyr, "ple", None), "ple_embedding", None) is not None
        )

    offloaded_mods: List[Any] = []
    for ple_idx in ple_indices:
        ple_emb, remove_fn = offload_qwen4_ple_embedding_to_cpu(
            model, ple_layer_idx=ple_idx, freeze=True
        )
        offloaded_mods.append(ple_emb)
        hooks.append(remove_fn)

    offloaded_ids = {id(m) for m in offloaded_mods}
    if dev.type != "cpu":
        # P1-2(a): Memoize moved parameters & buffers by object id so tied weights
        # (e.g. `embed_tokens.weight is lm_head.weight` on 248,320-vocab Qwen4) NEVER untie!
        param_memo: Dict[int, torch.nn.Parameter] = {}
        buf_memo: Dict[int, torch.Tensor] = {}

        def _selective_to(mod: Any) -> None:
            if id(mod) in offloaded_ids:
                return
            for p_name, p in list(mod._parameters.items()):
                if p is None:
                    continue
                pid = id(p)
                if pid in param_memo:
                    mod._parameters[p_name] = param_memo[pid]
                elif p.device != dev:
                    moved = torch.nn.Parameter(
                        p.data.to(dev), requires_grad=p.requires_grad
                    )
                    param_memo[pid] = moved
                    mod._parameters[p_name] = moved
                else:
                    param_memo[pid] = p
            for b_name, b in list(mod._buffers.items()):
                if b is None:
                    continue
                bid = id(b)
                if bid in buf_memo:
                    mod._buffers[b_name] = buf_memo[bid]
                elif b.device != dev:
                    moved_b = b.to(dev)
                    buf_memo[bid] = moved_b
                    mod._buffers[b_name] = moved_b
                else:
                    buf_memo[bid] = b
            for child in mod.children():
                _selective_to(child)

        _selective_to(model)
    # Verify every offloaded PLE embedding stayed frozen on CPU.
    for ple_emb in offloaded_mods:
        for p in ple_emb.parameters():
            if p.device.type != "cpu" or p.requires_grad:
                raise RuntimeError(
                    f"Qwen4 PLE offload violated: param on {p.device} requires_grad={p.requires_grad}"
                )
    return model, hooks


def discover_lora_target_modules(
    module_names: Sequence[str],
    preset: Optional[Dict[str, Any]] = None,
    *,
    source: str = "checkpoint",
) -> Dict[str, Any]:
    """Resolve LoRA targets from actual module names, language-model modules only.

    Fails closed when the resolved target set is empty, when a target would land on a
    vision/audio/merger tower, when GGUF SSM tensor names (ssm_in / ssm_out) appear,
    or when a hybrid target would land on an MoE router, routed expert, PLE table, or indexer.
    """
    preset = preset or {}
    family = str(preset.get("family") or "")
    allowed = set(preset.get("lora_target_modules") or DEFAULT_LORA_TARGET_LEAVES)
    targets: List[str] = []
    leaves: set = set()
    frozen: List[str] = []
    seen: set = set()
    names = [str(n) for n in module_names]
    for name in names:
        path = name
        for suffix in (".weight", ".bias"):
            if path.endswith(suffix):
                path = path[: -len(suffix)]
        parts = [p for p in path.split(".") if p]
        leaf = parts[-1] if parts else path
        if leaf in GGUF_SSM_MODULE_NAMES:
            raise ValueError(
                f"LoRA target discovery refused GGUF SSM tensor name {name!r} from {source}: "
                "resolve targets from HF checkpoint module names, never from GGUF tensor names"
            )
        if is_multimodal_param_name(path):
            frozen.append(name)
            if leaf in allowed:
                raise ValueError(
                    f"LoRA target discovery resolved unintended multimodal module {name!r} "
                    f"from {source}: vision/audio/merger towers must stay frozen"
                )
            continue
        if is_hybrid_forbidden_lora_target(path, family=family):
            frozen.append(name)
            continue
        if leaf in allowed and name not in seen:
            seen.add(name)
            targets.append(name)
            leaves.add(leaf)
    if not targets:
        raise ValueError(
            f"LoRA target discovery resolved an EMPTY target set from {source}; "
            f"inspected {len(names)} module names"
        )
    # For hybrid families, return exact resolved module paths so PEFT never leaks across
    # similarly-named routed experts or indexer projections (P1-04).
    regex = None
    if family not in FAIL_CLOSED_THINKING_FAMILIES and any("language_model" in t for t in targets):
        regex = str(preset.get("language_model_lora_regex", DEFAULT_LANGUAGE_MODEL_LORA_REGEX))
    return {
        "target_modules": sorted(targets),
        "target_leaf_names": sorted(leaves),
        "language_model_regex": regex,
        "frozen_multimodal_modules": sorted(frozen),
        "source": source,
    }


def build_thinking_off_kwargs(
    family: str,
    *,
    enable_thinking: bool = False,
    reasoning_effort: Optional[str] = None,
) -> Dict[str, Any]:
    """Build the thinking-off kwargs for a family, rejecting conflicting controls."""
    if enable_thinking and reasoning_effort is not None and str(reasoning_effort).lower() == "off":
        raise ThinkingControlError(
            "conflicting thinking controls: enable_thinking=True with reasoning_effort='off'"
        )
    kwargs: Dict[str, Any] = {"enable_thinking": bool(enable_thinking)}
    if family == "qwen4":
        effort = "off" if reasoning_effort is None else str(reasoning_effort)
        if effort.lower() != "off":
            raise ThinkingControlError(
                f"qwen4 requires reasoning_effort='off' (thinking-off serving contract), got {reasoning_effort!r}"
            )
        if not enable_thinking:
            kwargs["reasoning_effort"] = "off"
    elif reasoning_effort is not None:
        raise ThinkingControlError(
            f"reasoning_effort is only defined for the qwen4 family (got family '{family}')"
        )
    return kwargs


def apply_chat_template_thinking_off(
    tokenizer: Any,
    messages: Sequence[Dict[str, Any]],
    *,
    add_generation_prompt: bool,
    family: str = "bolt",
    enable_thinking: bool = False,
    reasoning_effort: Optional[str] = None,
    fail_closed: Optional[bool] = None,
    continue_final_message: Optional[bool] = None,
) -> str:
    """Render messages with thinking off. Cascade/Qwen4 fail closed on kwarg rejection."""
    if fail_closed is None:
        fail_closed = family in FAIL_CLOSED_THINKING_FAMILIES
    kwargs = build_thinking_off_kwargs(
        family, enable_thinking=enable_thinking, reasoning_effort=reasoning_effort
    )

    def _call(extra: Dict[str, Any]) -> str:
        call_kwargs = dict(extra)
        if continue_final_message is not None:
            call_kwargs["continue_final_message"] = bool(continue_final_message)
        return str(
            tokenizer.apply_chat_template(
                list(messages),
                tokenize=False,
                add_generation_prompt=add_generation_prompt,
                **call_kwargs,
            )
        )

    if "reasoning_effort" in kwargs:
        try:
            return _call(kwargs)
        except TypeError as exc:
            if fail_closed:
                # Qwen4 defaults to thinking-on unless reasoning_effort is forced off, so a
                # template that rejects it must fail closed instead of silently dropping it.
                raise ThinkingControlError(
                    f"tokenizer rejected the thinking-off controls {kwargs} for family "
                    f"'{family}': {exc}"
                ) from exc
            # Legacy families may retry without reasoning_effort but NEVER drop enable_thinking.
            reduced = {"enable_thinking": kwargs["enable_thinking"]}
            try:
                return _call(reduced)
            except TypeError as exc2:
                return str(
                    tokenizer.apply_chat_template(
                        list(messages), tokenize=False, add_generation_prompt=add_generation_prompt
                    )
                )
    try:
        return _call(kwargs)
    except TypeError as exc:
        if fail_closed:
            raise ThinkingControlError(
                f"tokenizer rejected enable_thinking={kwargs['enable_thinking']} for family "
                f"'{family}': {exc}"
            ) from exc
        return str(
            tokenizer.apply_chat_template(
                list(messages), tokenize=False, add_generation_prompt=add_generation_prompt
            )
        )


# ---------------------------------------------------------------------------
# Serving contract (Rust FamilyContract schema, src/model_family.rs:114-285)
# ---------------------------------------------------------------------------

MEM_QUERY_STOP = "</mem_query>"

CONTRACT_FAMILIES = ("bolt", "cascade3", "qwen4")
CONTRACT_ARCH_FAMILY: Dict[str, str] = {
    "gemma4": "bolt",
    "nemotron_h": "cascade3",
    "nemotron_h_moe": "cascade3",
    "qwen4exp": "qwen4",
    "qwen4_moe": "qwen4",
}

# Required non-empty string fields of the Rust FamilyContract (serde, no default).
_CONTRACT_REQUIRED_STRINGS = (
    "family",
    "arch",
    "tripi_version",
    "gguf_sha256",
    "tokenizer_sha256",
    "renderer",
    "separator",
    "model_fingerprint",
    "tokenizer_fingerprint",
    "tripi_model_fp",
    "renderer_digest",
    "assistant_prefix_utf8",
    "assistant_prefix_sha256",
    "continuation_sha256",
)
_CONTRACT_REQUIRED_BOOLS = (
    "use_jinja",
    "enable_thinking",
    "user_content_verbatim",
    "add_special",
    "add_generation_prompt",
)
# Optional Python-side token policy recorded alongside the Rust schema.
_CONTRACT_OPTIONAL_BOOLS = ("add_bos_token",)
_CONTRACT_OPTIONAL_INTS = ("bos_token_id", "eos_token_id", "pad_token_id")
_CONTRACT_OPTIONAL_STRINGS = ("chat_template_sha256", "eos_token", "turn_closer")


def _contract_bool(contract: Dict[str, Any], field: str) -> bool:
    value = contract.get(field)
    if not isinstance(value, bool):
        raise ValueError(f"family contract field '{field}' must be a boolean")
    return value


def _contract_int(contract: Dict[str, Any], field: str, *, minimum: int = 0) -> int:
    value = contract.get(field)
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"family contract field '{field}' must be an integer >= {minimum}")
    return value


def load_family_contract(path: Any) -> Dict[str, Any]:
    """Load and validate a recorded serving contract (--family-contract PATH).

    Mirrors the Rust `FamilyContract` schema (`src/model_family.rs:114-285`), including
    every fail-closed rule of `FamilyContract::validate` and the family/arch agreement
    check. Fails closed on any missing or malformed field.
    """
    contract_path = Path(path)
    if not contract_path.is_file():
        raise FileNotFoundError(f"family contract not found: {contract_path}")
    contract = json.loads(contract_path.read_text(encoding="utf-8"))
    if not isinstance(contract, dict):
        raise ValueError(f"family contract must be a JSON object: {contract_path}")
    return validate_family_contract(contract)


def validate_family_contract(contract: Dict[str, Any]) -> Dict[str, Any]:
    """Validate one serving-contract object against the Rust `FamilyContract` schema."""
    for field in _CONTRACT_REQUIRED_STRINGS:
        value = contract.get(field)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"family contract field '{field}' must be a non-empty string")
    for field in _CONTRACT_REQUIRED_BOOLS:
        _contract_bool(contract, field)
    _contract_int(contract, "max_hybrid_page_bytes", minimum=0)

    if contract["enable_thinking"] is not False:
        raise ValueError(
            "family contract field 'enable_thinking' must be false (thinking-off serving contract)"
        )
    if contract["separator"] == "\n\n":
        raise ValueError(
            'family contract separator "\\n\\n" is not legal: sanitize_evidence_body leaves blank lines unchanged'
        )

    stop = contract.get("stop")
    if not isinstance(stop, list) or not stop:
        raise ValueError("family contract field 'stop' must be a non-empty list")
    if any(not isinstance(s, str) or not s for s in stop):
        raise ValueError("family contract field 'stop' must not contain empty entries")
    if MEM_QUERY_STOP not in stop:
        raise ValueError(f"family contract field 'stop' must include '{MEM_QUERY_STOP}'")
    if not [entry for entry in stop if entry != MEM_QUERY_STOP]:
        raise ValueError(
            "family contract field 'stop' must record the family EOS / turn closer "
            f"besides '{MEM_QUERY_STOP}'"
        )
    for field in ("eos_token", "turn_closer"):
        recorded = contract.get(field)
        if recorded is None:
            continue
        if not isinstance(recorded, str) or not recorded:
            raise ValueError(f"family contract field '{field}' must be a non-empty string or null")
        if recorded not in stop:
            raise ValueError(
                f"family contract field 'stop' must include the recorded {field} {recorded!r}"
            )

    matrix = contract.get("prompt_matrix")
    if not isinstance(matrix, list) or not matrix:
        raise ValueError("family contract field 'prompt_matrix' must be a non-empty list")
    for entry in matrix:
        if not isinstance(entry, dict):
            raise ValueError("family contract prompt_matrix entries must be objects")
        for field in ("name", "sha256", "utf8_path"):
            value = entry.get(field)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(
                    f"family contract prompt_matrix entry field '{field}' must be a non-empty string"
                )

    family = str(contract["family"]).strip()
    if family not in CONTRACT_FAMILIES:
        raise ValueError(
            f"unknown family-contract family '{family}' (expected bolt, cascade3, or qwen4)"
        )
    arch_family = CONTRACT_ARCH_FAMILY.get(str(contract["arch"]).strip().lower())
    if arch_family is None:
        raise ValueError(
            f"unknown family contract arch '{contract['arch']}'; failing closed "
            "(no Bolt fall-through)"
        )
    if arch_family != family:
        raise ValueError(
            f"family contract arch '{contract['arch']}' maps to family '{arch_family}' "
            f"but family field is '{family}'"
        )

    effort = contract.get("reasoning_effort")
    if family == "qwen4":
        if effort != "off":
            raise ValueError(
                'family contract reasoning_effort must be "off" for qwen4exp '
                f"(got {effort!r}); Qwen4 defaults to thinking-on otherwise"
            )
    elif effort is not None:
        raise ValueError(
            f"family contract reasoning_effort is only defined for qwen4 (got {effort!r})"
        )

    system_prompt = contract.get("system_prompt")
    if system_prompt is not None and not isinstance(system_prompt, str):
        raise ValueError("family contract field 'system_prompt' must be a string or null")

    for field in _CONTRACT_OPTIONAL_BOOLS:
        if contract.get(field) is not None:
            _contract_bool(contract, field)
    for field in _CONTRACT_OPTIONAL_INTS:
        if contract.get(field) is not None:
            _contract_int(contract, field, minimum=0)
    for field in _CONTRACT_OPTIONAL_STRINGS:
        value = contract.get(field)
        if value is not None and (not isinstance(value, str) or not value.strip()):
            raise ValueError(f"family contract field '{field}' must be a non-empty string or null")
    return contract


def assert_contract_matches_family(
    contract: Optional[Dict[str, Any]],
    family: str,
    *,
    source: str = "--family-contract",
) -> None:
    """Fail closed when a contract records a family other than the resolved preset family."""
    if not contract:
        return
    recorded = str(contract.get("family", "")).strip()
    if recorded != str(family):
        raise ValueError(
            f"{source} records family '{recorded}' but the resolved family is '{family}'; "
            "refusing to train or evaluate against a foreign serving contract"
        )


def resolve_contract_token_policy(contract: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Resolve the recorded tokenizer / generation policy (Bolt defaults without a contract)."""
    policy: Dict[str, Any] = {
        "add_special_tokens": True,
        "add_bos_token": None,
        "bos_token_id": None,
        "eos_token_id": None,
        "pad_token_id": None,
        "chat_template_sha256": None,
        "contract_bound": False,
    }
    if not contract:
        return policy
    policy["contract_bound"] = True
    policy["add_special_tokens"] = bool(contract["add_special"])
    if contract.get("add_bos_token") is not None:
        policy["add_bos_token"] = bool(contract["add_bos_token"])
    for field in ("bos_token_id", "eos_token_id", "pad_token_id"):
        if contract.get(field) is not None:
            policy[field] = int(contract[field])
    if contract.get("chat_template_sha256") is not None:
        policy["chat_template_sha256"] = str(contract["chat_template_sha256"])
    return policy


def apply_contract_token_policy(
    tokenizer: Any,
    contract: Optional[Dict[str, Any]],
) -> Dict[str, Any]:
    """Bind a loaded tokenizer to the recorded contract policy. Fails closed on divergence."""
    policy = resolve_contract_token_policy(contract)
    if not contract:
        return policy

    recorded_sha = policy["chat_template_sha256"]
    if recorded_sha is not None:
        template = getattr(tokenizer, "chat_template", None)
        if not isinstance(template, str) or not template:
            raise ValueError(
                "family contract records chat_template_sha256 but the tokenizer exposes "
                "no chat template"
            )
        actual_sha = hashlib.sha256(template.encode("utf-8")).hexdigest()
        if actual_sha != recorded_sha:
            raise ValueError(
                f"family contract chat_template_sha256 mismatch: contract {recorded_sha} "
                f"!= tokenizer {actual_sha}"
            )

    if policy["add_bos_token"] is not None:
        tokenizer.add_bos_token = bool(policy["add_bos_token"])

    for field in ("bos_token_id", "eos_token_id", "pad_token_id"):
        recorded = policy[field]
        if recorded is None:
            continue
        actual = getattr(tokenizer, field, None)
        if actual is None or int(actual) != recorded:
            raise ValueError(
                f"family contract records {field}={recorded} but the tokenizer reports {actual}"
            )

    eos_token = getattr(tokenizer, "eos_token", None)
    if isinstance(eos_token, str) and eos_token and eos_token not in list(contract.get("stop") or []):
        raise ValueError(
            f"family contract field 'stop' must include the tokenizer EOS token {eos_token!r}"
        )
    return policy


def resolve_generation_pad_token_id(
    tokenizer: Any,
    policy: Optional[Dict[str, Any]] = None,
) -> Optional[int]:
    """Resolve the generation pad id; never clobbers a recorded PAD id with EOS.

    Without a contract the legacy Bolt behavior (EOS as PAD) is preserved.
    """
    policy = policy or {}
    recorded = policy.get("pad_token_id")
    if recorded is not None:
        return int(recorded)
    if policy.get("contract_bound"):
        pad_token_id = getattr(tokenizer, "pad_token_id", None)
        if pad_token_id is not None:
            return int(pad_token_id)
    eos_token_id = getattr(tokenizer, "eos_token_id", None)
    return int(eos_token_id) if eos_token_id is not None else None


def verify_family_contract_fixtures(
    contract_path: Any,
    render_fixture: Any,
) -> Dict[str, Any]:
    """Assert the Python prompt renderer reproduces every UTF-8 fixture byte-for-byte.

    render_fixture(name, contract, recorded_bytes) must return the rendered prompt
    (str or bytes). Fails closed on a missing fixture, a recorded-hash mismatch, or any
    byte divergence.
    """
    contract = load_family_contract(contract_path)
    base_dir = Path(contract_path).resolve().parent
    checked: List[str] = []
    for entry in contract["prompt_matrix"]:
        name = entry["name"]
        fixture_path = Path(entry["utf8_path"])
        if not fixture_path.is_absolute():
            fixture_path = base_dir / fixture_path
        if not fixture_path.is_file():
            raise FileNotFoundError(
                f"family contract fixture '{name}' missing recorded bytes: {fixture_path}"
            )
        recorded = fixture_path.read_bytes()
        digest = hashlib.sha256(recorded).hexdigest()
        if digest != entry["sha256"]:
            raise ValueError(
                f"family contract fixture '{name}' sha256 mismatch: recorded "
                f"{entry['sha256']} != actual {digest}"
            )
        rendered = render_fixture(name, contract, recorded)
        rendered_bytes = (
            rendered.encode("utf-8") if isinstance(rendered, str) else bytes(rendered)
        )
        if rendered_bytes != recorded:
            offset = next(
                (i for i, (a, b) in enumerate(zip(rendered_bytes, recorded)) if a != b),
                min(len(rendered_bytes), len(recorded)),
            )
            raise ValueError(
                f"family contract fixture '{name}' diverges at byte {offset}: "
                f"renderer produced {len(rendered_bytes)} bytes, contract recorded "
                f"{len(recorded)} bytes"
            )
        checked.append(name)
    return {
        "status": "ok",
        "family": contract.get("family"),
        "arch": contract.get("arch"),
        "fixtures": checked,
    }


def verify_protocol_tag_masking(
    text: str,
    labels: Sequence[int],
    offset_mapping: Sequence[Tuple[int, int]],
    ignore_index: int = -100,
) -> Dict[str, Any]:
    """Verify protocol-tag masking integrity after tokenizing with a family tokenizer.

    Every mem_result span must stay fully masked, and no protocol tag (mem_result,
    /mem_result, mem_query, /mem_query) may split into an unmasked interior token.
    Fails closed on violation.
    """
    mem_spans = find_mem_result_char_spans(text)
    for idx, (t_start, t_end) in enumerate(offset_mapping):
        if labels[idx] == ignore_index:
            continue
        for s_start, s_end in mem_spans:
            overlaps = (
                s_start < t_start < s_end
                if t_start == t_end
                else (t_start < s_end and t_end > s_start)
            )
            if overlaps:
                raise AssertionError(
                    f"protocol tag masking violation: token idx={idx} span=({t_start},{t_end}) "
                    f"text={text[t_start:t_end]!r} overlaps <mem_result> ({s_start},{s_end}) "
                    f"but has label={labels[idx]} != {ignore_index}"
                )

    tags_checked = 0
    for match in PROTOCOL_TAG_RE.finditer(text):
        tags_checked += 1
        g_start, g_end = match.start(), match.end()
        inside_mem = any(
            s_start <= g_start and g_end <= s_end for s_start, s_end in mem_spans
        )
        masked_flags: List[bool] = []
        for idx, (t_start, t_end) in enumerate(offset_mapping):
            overlaps = (
                g_start < t_start < g_end
                if t_start == t_end
                else (t_start < g_end and t_end > g_start)
            )
            if overlaps:
                masked_flags.append(labels[idx] == ignore_index)
        if not masked_flags:
            continue
        if inside_mem and not all(masked_flags):
            raise AssertionError(
                f"protocol tag {match.group(0)!r} at ({g_start},{g_end}) has an unmasked "
                "interior token inside a masked <mem_result> span"
            )
        # A tag splits into an unmasked interior token when an unmasked token sits
        # strictly between masked tokens of the same tag.
        for pos, is_masked in enumerate(masked_flags):
            if is_masked:
                continue
            if any(masked_flags[:pos]) and any(masked_flags[pos + 1 :]):
                raise AssertionError(
                    f"protocol tag {match.group(0)!r} at ({g_start},{g_end}) splits into an "
                    "unmasked interior token"
                )
    return {
        "mem_result_spans": len(mem_spans),
        "protocol_tags_checked": tags_checked,
    }


FIXTURE_PROBE_SENTINEL = "\u241fMINDFALL-FIXTURE-PROBE\u241f"


def _recover_fixture_messages(
    tokenizer: Any,
    name: str,
    contract: Dict[str, Any],
    recorded: Any,
    *,
    family: str,
    reasoning_effort: Optional[str],
) -> Tuple[List[Dict[str, Any]], bool]:
    """Recover the message list that produced one recorded prompt-matrix row.

    Returns (messages, continue_final_message). The Rust FamilyContract records rendered
    bytes only, so the row's user content is recovered by decomposing the recorded bytes
    into this renderer's frame (a sentinel probe render). Any divergence fails closed.
    """
    recorded_inputs = contract.get("fixture_inputs")
    if isinstance(recorded_inputs, dict) and name in recorded_inputs:
        messages = recorded_inputs[name]
        if not isinstance(messages, list) or not messages:
            raise ValueError(
                f"family contract fixture_inputs['{name}'] must be a non-empty message list"
            )
        return messages, False

    if isinstance(recorded, str):
        recorded_text = recorded
    else:
        try:
            recorded_text = bytes(recorded).decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ValueError(
                f"family contract fixture '{name}' is not valid UTF-8: {exc}"
            ) from exc

    system_prompt = contract.get("system_prompt")
    prefix_messages: List[Dict[str, Any]] = []
    if isinstance(system_prompt, str) and system_prompt:
        prefix_messages.append({"role": "system", "content": system_prompt})
    probe_messages = prefix_messages + [{"role": "user", "content": FIXTURE_PROBE_SENTINEL}]
    add_generation_prompt = bool(contract.get("add_generation_prompt", True))
    probe = apply_chat_template_thinking_off(
        tokenizer,
        probe_messages,
        add_generation_prompt=add_generation_prompt,
        family=family,
        enable_thinking=False,
        reasoning_effort=reasoning_effort,
    )
    if probe.count(FIXTURE_PROBE_SENTINEL) != 1:
        raise ValueError(
            f"family contract fixture '{name}' cannot be verified: the renderer probe did "
            "not place the sentinel exactly once"
        )
    head, tail = probe.split(FIXTURE_PROBE_SENTINEL, 1)
    if not recorded_text.startswith(head):
        raise ValueError(
            f"family contract fixture '{name}' diverges from the renderer prefix: the "
            "recorded bytes do not start with the rendered frame"
        )
    if tail:
        index = recorded_text.find(tail, len(head))
        if index == -1:
            raise ValueError(
                f"family contract fixture '{name}' diverges from the renderer assistant "
                f"prefix: {tail!r} is missing from the recorded bytes"
            )
        user_content = recorded_text[len(head) : index]
        continuation = recorded_text[index + len(tail) :]
    else:
        user_content = recorded_text[len(head) :]
        continuation = ""

    messages = prefix_messages + [{"role": "user", "content": user_content}]
    if continuation:
        messages.append({"role": "assistant", "content": continuation})
    return messages, bool(continuation)


def contract_fixture_renderer(
    tokenizer: Any,
    *,
    family: str = "bolt",
    reasoning_effort: Optional[str] = None,
) -> Any:
    """Return a render_fixture(name, contract, recorded_bytes) callable for the prompt matrix.

    Verification works against the schema fields only (prompt_matrix utf8_path + sha256):
    the row's messages are recovered from the recorded bytes, re-rendered, and compared
    byte-for-byte by verify_family_contract_fixtures. A contract that additionally records
    fixture_inputs is rendered from those recorded messages instead.
    """

    def _render(name: str, contract: Dict[str, Any], recorded: Any) -> str:
        messages, continue_final_message = _recover_fixture_messages(
            tokenizer,
            name,
            contract,
            recorded,
            family=family,
            reasoning_effort=reasoning_effort,
        )
        return apply_chat_template_thinking_off(
            tokenizer,
            messages,
            add_generation_prompt=bool(contract.get("add_generation_prompt", True))
            and not continue_final_message,
            family=family,
            enable_thinking=False,
            reasoning_effort=reasoning_effort,
            continue_final_message=True if continue_final_message else None,
        )

    return _render


def build_gguf_export_metadata(
    preset_name: str,
    *,
    quant: str = "Q4_K_M",
    model_tag: Optional[str] = None,
    split_e: Optional[int] = None,
) -> Dict[str, Any]:
    """Parameterized GGUF export metadata (model tag, quant, pack flags, companion files)."""
    family = preset_family(preset_name)
    tag = model_tag or f"mindfall-{preset_name}"
    meta: Dict[str, Any] = {
        "preset": str(preset_name),
        "family": family,
        "model_tag": tag,
        "quant": quant,
        "pack_flags": [],
        "companion_files": [],
        "squeeze_gguf_2d": False,
        "engine_load_path": None,
        "requires_family_contract": family in FAIL_CLOSED_THINKING_FAMILIES,
        "census_pending": False,
    }
    if family == "bolt":
        meta["companion_files"] = ["Nemotron-3.5-Bolt-E4B-mmproj-BF16.gguf"]
        meta["squeeze_gguf_2d"] = True
        meta["engine_load_path"] = (
            "cargo run --release --features llama-ffi --bin mindfall_runtime -- "
            "--model {gguf} --db <path>"
        )
    elif family == "cascade3":
        meta["engine_load_path"] = (
            "native engine load path: mindfall_runtime --model {gguf} "
            "--family-contract <PATH> (native Nemotron-H MoE engine)"
        )
    elif family == "qwen4":
        meta["pack_flags"] = [
            "tripi-pack-npu",
            "--mode",
            "moe-q4m",
            "--split-e",
            str(split_e) if split_e is not None else "<N>",
        ]
        meta["census_pending"] = split_e is None
        meta["engine_load_path"] = (
            "mindfall_runtime --model {gguf} --family-contract <PATH> "
            "(packed with tripi-pack-npu --mode moe-q4m --split-e <N>)"
        )
    return meta


DEFAULT_SYSTEM_PROMPT = (
    "You are Mindfall, a native neural-memory assistant backed by MongrelDB. "
    "Use <mem_query mode=\"hybrid|exact|as_of\" ...>...</mem_query> to retrieve "
    "grounded evidence, <mem_write kind=\"...\" symbol=\"...\">...</mem_write> "
    "to persist new facts, <mem_supersede id=\"...\">...</mem_supersede> to "
    "replace outdated memories, or <mem_noop/> when no memory update is needed. "
    "Cite retrieved memory IDs as [mem:<id>] and abstain if evidence is absent."
)


@dataclass
class LoRATrainConfig:
    model_preset: str = "nemotron-bolt-e4b"
    model_name: str = DEFAULT_PRIMARY_MODEL
    enable_thinking: bool = False
    max_seq_len: int = 4096
    lora_r: int = 32
    lora_alpha: int = 64
    lora_dropout: float = 0.05
    batch_size: int = 4
    grad_accum_steps: int = 8
    lr: float = 1e-4
    weight_decay: float = 0.01
    warmup_ratio: float = 0.05
    epochs: int = 2
    max_steps: int = -1
    save_steps: int = 200
    log_steps: int = 10
    bf16: bool = True
    grad_checkpointing: bool = True
    grad_clip: float = 1.0
    seed: int = 42


def is_multimodal_param_name(name: str) -> bool:
    """Return True if a parameter belongs to vision, audio, or multimodal projector towers."""
    parts = name.split(".")
    return any(
        part in MULTIMODAL_FROZEN_PREFIXES
        or any(part.startswith(prefix) for prefix in MULTIMODAL_FROZEN_PREFIXES)
        for part in parts
    )


def freeze_multimodal_towers(model: Any) -> int:
    """Strictly freeze all vision_tower, audio_tower, and multimodal projector parameters."""
    frozen_count = 0
    for name, param in model.named_parameters():
        if is_multimodal_param_name(name):
            param.requires_grad = False
            frozen_count += 1
    return frozen_count


def assert_multimodal_towers_frozen(model: Any) -> None:
    """Verify ZERO vision/audio/mmproj parameters are trainable (preserves mmproj GGUF compat)."""
    leaked = [
        name
        for name, param in model.named_parameters()
        if is_multimodal_param_name(name) and param.requires_grad
    ]
    if leaked:
        raise AssertionError(
            f"Multimodal tower parameters MUST stay 100% frozen, found trainable: {leaked[:8]}"
        )


def resolve_lora_target_modules(model: Any, preset: Dict[str, Any]) -> Any:
    """Restrict LoRA strictly to language-model projection layers when multimodal towers exist."""
    param_names = [n for n, _ in model.named_parameters()]
    has_language_model = any("language_model" in n for n in param_names)
    if has_language_model:
        return preset.get(
            "language_model_lora_regex",
            r".*language_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)$",
        )
    return list(preset["lora_target_modules"])


def render_sft_example(
    record: Dict[str, Any],
    tokenizer: Any = None,
    enable_thinking: bool = False,
    family: str = "bolt",
    reasoning_effort: Optional[str] = None,
) -> Tuple[str, int]:
    """Render an SFT record into (full_text, prompt_end_char).

    When a HF tokenizer with a chat_template is provided, formats `messages`
    using `apply_chat_template(..., enable_thinking=False)` so fast memory-loop
    turns do not emit unrequested reasoning preambles.

    Supports:
      1. {"messages": [{"role": "system"|"user"|"assistant", "content": ...}, ...]}
      2. {"prompt": ..., "completion": ...} (or "response" / "target")
      3. {"text": ...} (entire text supervised except <mem_result> spans)
    """
    if "messages" in record and isinstance(record["messages"], list):
        messages = record["messages"]
        if (
            tokenizer is not None
            and hasattr(tokenizer, "apply_chat_template")
            and getattr(tokenizer, "chat_template", None)
        ):
            first_asst = next(
                (i for i, m in enumerate(messages) if str(m.get("role", "")).lower() == "assistant"),
                len(messages),
            )
            prompt_msgs = messages[:first_asst]
            full_text = apply_chat_template_thinking_off(
                tokenizer,
                messages,
                add_generation_prompt=False,
                family=family,
                enable_thinking=enable_thinking,
                reasoning_effort=reasoning_effort,
            )
            prompt_text = (
                apply_chat_template_thinking_off(
                    tokenizer,
                    prompt_msgs,
                    add_generation_prompt=True,
                    family=family,
                    enable_thinking=enable_thinking,
                    reasoning_effort=reasoning_effort,
                )
                if prompt_msgs
                else ""
            )
            return str(full_text), len(str(prompt_text))

        if family in FAIL_CLOSED_THINKING_FAMILIES:
            raise ThinkingControlError(
                f"family '{family}' requires a pinned chat template; refusing to fall back "
                "to ChatML (Cascade is tekken, not ChatML)"
            )

        parts: List[str] = []
        prompt_end_char = 0
        seen_assistant = False
        for msg in messages:
            role = str(msg.get("role", "user")).strip().lower()
            content = str(msg.get("content", ""))
            chunk = f"<|im_start|>{role}\n{content}<|im_end|>\n"
            if role == "assistant" and not seen_assistant:
                # Mask everything up to and including "<|im_start|>assistant\n"
                prefix = "".join(parts) + "<|im_start|>assistant\n"
                prompt_end_char = len(prefix)
                seen_assistant = True
            parts.append(chunk)
        full_text = "".join(parts)
        return full_text, prompt_end_char

    if "prompt" in record and (
        "completion" in record or "response" in record or "target" in record
    ):
        prompt = str(record["prompt"])
        completion = str(
            record.get("completion")
            or record.get("response")
            or record.get("target")
            or ""
        )
        sep = "" if (prompt.endswith("\n") or completion.startswith("\n")) else "\n"
        full_text = f"{prompt}{sep}{completion}"
        return full_text, len(prompt) + len(sep)

    if "text" in record:
        return str(record["text"]), 0

    raise ValueError(
        "Record must contain 'messages', ('prompt' + 'completion'), or 'text'"
    )


def verify_mem_result_masking(
    text: str,
    labels: Sequence[int],
    offset_mapping: Sequence[Tuple[int, int]],
    ignore_index: int = -100,
) -> None:
    """Assert that NO token overlapping <mem_result>...</mem_result> is supervised."""
    mem_spans = find_mem_result_char_spans(text)
    for idx, (t_start, t_end) in enumerate(offset_mapping):
        if labels[idx] == ignore_index:
            continue
        for s_start, s_end in mem_spans:
            if t_start == t_end:
                overlaps = s_start < t_start < s_end
            else:
                overlaps = t_start < s_end and t_end > s_start
            if overlaps:
                snippet = text[t_start:t_end]
                raise AssertionError(
                    f"CRITICAL MASKING BUG: token idx={idx} span=({t_start},{t_end}) "
                    f"text={snippet!r} overlaps <mem_result> ({s_start},{s_end}) "
                    f"but has label={labels[idx]} != {ignore_index}"
                )


def _compute_symbol_token_weights(
    text: str,
    labels: Sequence[int],
    offsets: Sequence[Tuple[int, int]],
    copied_symbols: Sequence[str],
    symbol_loss_weight: float,
    ignore_index: int = -100,
) -> List[float]:
    """Up-weight supervised answer tokens overlapping exact copied symbols (never unmasking -100)."""
    weights = [1.0] * len(labels)
    if symbol_loss_weight <= 1.0 or not copied_symbols:
        return weights
    sym_char_spans: List[Tuple[int, int]] = []
    for sym in copied_symbols:
        if not sym or len(sym) < 2:
            continue
        start = 0
        while True:
            pos = text.find(sym, start)
            if pos < 0:
                break
            sym_char_spans.append((pos, pos + len(sym)))
            start = pos + len(sym)
    if not sym_char_spans:
        return weights
    for idx, (t_start, t_end) in enumerate(offsets):
        if labels[idx] == ignore_index:
            continue
        for s_start, s_end in sym_char_spans:
            if t_start < s_end and t_end > s_start:
                weights[idx] = float(symbol_loss_weight)
                break
    return weights


_REJECTED_MEM_OP_BEFORE_ERROR_RE = re.compile(
    r"(?is)(<mem_(?:supersede|write)\b[^>]*>.*?</mem_(?:supersede|write)>|<mem_retire\b[^>]*/>)(\s*<mem_result\b[^>]*\bop\s*=\s*[\"']error[\"'])"
)


def find_rejected_op_char_spans(text: str) -> List[Tuple[int, int]]:
    """Return char spans for mutating memory ops immediately followed by `<mem_result op="error">`.

    Recovery trajectories intentionally show a rejected attempt followed by a validation error
    and then a corrected operation. Masking the rejected op ensures the model never receives
    positive supervision for issuing an invalid/stale mutation.
    """
    return [(m.start(1), m.end(1)) for m in _REJECTED_MEM_OP_BEFORE_ERROR_RE.finditer(text)]


def tokenize_and_mask_example(
    text: str,
    prompt_end_char: int,
    tokenizer: Any,
    max_seq_len: int,
    ignore_index: int = -100,
    copied_symbols: Sequence[str] = (),
    symbol_loss_weight: float = 1.0,
    add_special_tokens: bool = True,
) -> Tuple[Dict[str, Any], MaskingStats]:
    """Tokenize a rendered example and mask prompt, <mem_result>, and rejected-op tokens.

    `add_special_tokens` follows the recorded serving contract (`add_special`); the
    offset-less segment fallback never adds special tokens.
    """
    mem_spans = find_mem_result_char_spans(text)
    rejected_spans = find_rejected_op_char_spans(text)
    masked_spans = sorted(mem_spans + rejected_spans)

    if getattr(tokenizer, "is_fast", False) or getattr(
        tokenizer, "supports_offsets", False
    ):
        enc = tokenizer(
            text,
            truncation=True,
            max_length=max_seq_len,
            return_offsets_mapping=True,
            add_special_tokens=add_special_tokens,
        )
        input_ids = list(enc["input_ids"])
        attention_mask = list(enc["attention_mask"])
        offsets = [tuple(pair) for pair in enc["offset_mapping"]]
    else:
        # Fallback for slow tokenizers without offset_mapping:
        # split text by <mem_result>...</mem_result> boundaries and tokenize segments.
        input_ids, attention_mask, offsets = _tokenize_segments_fallback(
            text, tokenizer, max_seq_len
        )

    labels, stats = mask_labels_for_char_spans(
        input_ids=input_ids,
        offset_mapping=offsets,
        masked_char_spans=masked_spans,
        prompt_end_char=prompt_end_char,
        ignore_index=ignore_index,
    )
    verify_mem_result_masking(text, labels, offsets, ignore_index=ignore_index)
    verify_protocol_tag_masking(text, labels, offsets, ignore_index=ignore_index)
    token_weights = _compute_symbol_token_weights(
        text=text,
        labels=labels,
        offsets=offsets,
        copied_symbols=copied_symbols,
        symbol_loss_weight=symbol_loss_weight,
        ignore_index=ignore_index,
    )

    return (
        {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
            "token_weights": token_weights,
        },
        stats,
    )


def _tokenize_segments_fallback(
    text: str, tokenizer: Any, max_seq_len: int
) -> Tuple[List[int], List[int], List[Tuple[int, int]]]:
    """Segment-based tokenizer fallback when offset_mapping is unavailable."""
    spans = find_mem_result_char_spans(text)
    boundaries = [0]
    for s, e in spans:
        boundaries.extend([s, e])
    boundaries.append(len(text))
    boundaries = sorted(set(boundaries))

    all_ids: List[int] = []
    all_offsets: List[Tuple[int, int]] = []
    for a, b in zip(boundaries[:-1], boundaries[1:]):
        if a >= b:
            continue
        seg = text[a:b]
        seg_ids = tokenizer.encode(seg, add_special_tokens=False)
        for tid in seg_ids:
            if len(all_ids) >= max_seq_len:
                break
            all_ids.append(int(tid))
            # Attribute token to full segment span so masking stays conservative
            all_offsets.append((a, b))
        if len(all_ids) >= max_seq_len:
            break

    return all_ids, [1] * len(all_ids), all_offsets


def generate_gguf_export_instructions(
    merged_dir: Path,
    gguf_out_dir: Path,
    quant: str = "Q4_K_M",
    model_tag: str = "mindfall-nemotron-bolt-e4b",
    *,
    preset_name: str = DEFAULT_PRESET,
    split_e: Optional[int] = None,
) -> str:
    """Return shell commands to convert merged HF weights to GGUF for the family runtime.

    Model tag, quant, pack flags, and companion files are parameterized per family:
    Cascade 3 records its native engine load path and Qwen4 records the census-selected
    tripi-pack-npu flags. Neither new family attaches Bolt mmproj or DFlash companions.
    """
    meta = build_gguf_export_metadata(
        preset_name, quant=quant, model_tag=model_tag, split_e=split_e
    )
    f16_path = gguf_out_dir / f"{model_tag}-bf16.gguf"
    q_path = gguf_out_dir / f"{model_tag}-{quant}.gguf"
    parts: List[str] = [
        "#!/usr/bin/env bash\n",
        "set -euo pipefail\n",
        "\n",
        "# Mindfall Approach 1 - GGUF Conversion & Quantization for native Rust llama.h runtime\n",
        f"# Family: {meta['family']} (preset {meta['preset']})\n",
        "# Prerequisite: llama.cpp built locally (or on g4) with LLAMA_CPP_DIR set.\n",
        'LLAMA_CPP_DIR="${LLAMA_CPP_DIR:-/content/llama.cpp}"\n',
        f'MERGED_DIR="{merged_dir}"\n',
        f'GGUF_OUT_DIR="{gguf_out_dir}"\n',
        'mkdir -p "${GGUF_OUT_DIR}"\n',
        "\n",
        "# 1. Convert merged HuggingFace safetensors to BF16 GGUF\n",
        'python3 "${LLAMA_CPP_DIR}/convert_hf_to_gguf.py" \\\n',
        '  "${MERGED_DIR}" \\\n',
        "  --outtype bf16 \\\n",
        f'  --outfile "{f16_path}"\n',
        "\n",
        f"# 2. Quantize to {quant} (recommended: Q4_K_M, or Q8_0 for lossless)\n",
        '"${LLAMA_CPP_DIR}/build/bin/llama-quantize" \\\n',
        f'  "{f16_path}" \\\n',
        f'  "{q_path}" \\\n',
        f"  {quant}\n",
    ]
    if meta["squeeze_gguf_2d"]:
        parts.append(
            "\n# 3. Normalize trailing 1-dims in GGUF tensor descriptors in-place so the same\n"
            "#    portable GGUF works directly on both llama.cpp and CIX P1 tripi-pack-npu:\n"
            'python3 "$(dirname "$0")/squeeze_gguf_2d.py" '
            f'"{q_path}" "{q_path}"\n'
        )
    if meta["companion_files"]:
        parts.append(
            "\n# Because vision_tower, audio_tower, and multi_modal_projector stay 100% frozen\n"
            "# during LoRA SFT, store NVIDIA's official companion mmproj alongside this GGUF:\n"
        )
        parts.extend(f"#   {name}\n" for name in meta["companion_files"])
    if meta["pack_flags"]:
        pack_cmd = " ".join(meta["pack_flags"])
        parts.append('\nTRIPI_PACK_NPU="${TRIPI_PACK_NPU:-tripi-pack-npu}"\n')
        if meta.get("census_pending"):
            parts.append(
                f"# Census split-e pending; set SPLIT_E before packing with: {pack_cmd}\n"
                'if [[ -n "${RUN_NPU_PACK:-}" ]]; then\n'
                '  : "${SPLIT_E:?set SPLIT_E to the census-selected expert split count}"\n'
                '  "${TRIPI_PACK_NPU}" --mode moe-q4m --split-e "${SPLIT_E}" '
                f'"{q_path}" "{gguf_out_dir}/npu-pack"\n'
                "fi\n"
            )
        else:
            pack_args = " ".join(meta["pack_flags"][1:])
            parts.append(
                f"# Pack for the NPU with the census-selected flags:\n"
                'if [[ -n "${RUN_NPU_PACK:-}" ]]; then\n'
                f'  "${{TRIPI_PACK_NPU}}" {pack_args} "{q_path}" "{gguf_out_dir}/npu-pack"\n'
                "fi\n"
            )
    parts.append(f'\necho "GGUF ready: {q_path}"\n')
    parts.append('echo "Run with the native runtime:"\n')
    parts.append(
        'echo "  '
        + str(meta["engine_load_path"]).replace("{gguf}", str(q_path))
        + '"\n'
    )
    return "".join(parts)


class CharOffsetSmokeTokenizer:
    """Deterministic character-level tokenizer with exact offsets for CPU smoke tests."""

    supports_offsets = True
    is_fast = True
    pad_token_id = 0
    eos_token_id = 2

    def __call__(
        self,
        text: str,
        truncation: bool = True,
        max_length: int = 512,
        return_offsets_mapping: bool = False,
        add_special_tokens: bool = True,
    ) -> Dict[str, Any]:
        # Group into small 4-char chunks to simulate subword tokens cleanly
        ids: List[int] = []
        offsets: List[Tuple[int, int]] = []
        step = 4
        for start in range(0, len(text), step):
            end = min(len(text), start + step)
            chunk = text[start:end]
            tid = (sum(chunk.encode("utf-8")) % 250) + 3
            ids.append(tid)
            offsets.append((start, end))
            if truncation and len(ids) >= max_length:
                break
        out: Dict[str, Any] = {
            "input_ids": ids,
            "attention_mask": [1] * len(ids),
        }
        if return_offsets_mapping:
            out["offset_mapping"] = offsets
        return out

    def save_pretrained(self, path: Path) -> None:
        path.mkdir(parents=True, exist_ok=True)
        (path / "smoke_tokenizer.json").write_text(
            json.dumps({"type": "CharOffsetSmokeTokenizer"}), encoding="utf-8"
        )


def _mirror_to_drive(local_dir: Path, drive_dir: Optional[Path]) -> None:
    if drive_dir is None:
        return
    drive_dir.mkdir(parents=True, exist_ok=True)
    dst = drive_dir / local_dir.name
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(local_dir, dst)


def compute_selected_row_ce_loss(
    logits: Any,
    labels: Any,
    token_weights: Optional[Any] = None,
) -> Any:
    """Compute shifted causal-LM cross-entropy selecting ONLY active supervised rows
    (`labels != -100`) BEFORE casting to FP32 (P1-2(b): avoids allocating multi-GiB full-sequence
    FP32 logits `[B, T, 248320]` inside HF `ForCausalLMLoss` for both `sym_w == 1.0` and `> 1.0`)."""
    import torch.nn.functional as F

    shift_logits = logits[:, :-1, :]
    shift_labels = labels[:, 1:]
    valid_mask = shift_labels != -100
    if not bool(valid_mask.any()):
        return shift_logits.sum() * 0.0
    sel_logits = shift_logits[valid_mask].float()
    sel_labels = shift_labels[valid_mask]
    if token_weights is None:
        return F.cross_entropy(sel_logits, sel_labels, reduction="mean")
    sel_w = token_weights[:, 1:][valid_mask].float()
    per_tok = F.cross_entropy(sel_logits, sel_labels, reduction="none")
    return (per_tok * sel_w).sum() / sel_w.sum().clamp(min=1.0)


def _find_latest_checkpoint(output_dir: Path, drive_dir: Optional[Path]) -> Optional[Path]:
    found: List[Tuple[int, Path]] = []
    for root in [output_dir, drive_dir]:
        if root is None or not root.exists():
            continue
        for child in root.iterdir():
            if child.is_dir() and child.name.startswith("checkpoint-"):
                try:
                    found.append((int(child.name.split("-", 1)[1]), child))
                except ValueError:
                    continue
    if not found:
        return None
    found.sort(key=lambda x: x[0])
    return found[-1][1]


def build_synthetic_sft_examples(n: int = 16) -> List[Dict[str, Any]]:
    examples = []
    for i in range(n):
        examples.append(
            {
                "messages": [
                    {"role": "system", "content": DEFAULT_SYSTEM_PROMPT},
                    {
                        "role": "user",
                        "content": f"Which function handles hybrid retrieval in repo mindfall (case {i})?",
                    },
                    {
                        "role": "assistant",
                        "content": (
                            f'<mem_query mode="hybrid" repo="mindfall">MindfallStore search_{i}</mem_query>\n'
                            f'<mem_result>\n[mem:{100 + i}] kind="symbol" state="active" '
                            f'symbol="MindfallStore::search_{i}"\n'
                            f"fn search_{i}() executes authorized hybrid search.\n"
                            f"</mem_result>\n"
                            f"The function `MindfallStore::search_{i}` handles authorized hybrid retrieval [mem:{100 + i}].\n"
                            f"<mem_noop/>"
                        ),
                    },
                ]
            }
        )
    return examples


def resolve_model_preset(args: argparse.Namespace) -> str:
    """Resolve the effective preset name (Bolt stays the default)."""
    return str(getattr(args, "model_preset", None) or DEFAULT_PRESET)


def resolve_model_name(args: argparse.Namespace) -> str:
    """Resolve effective HF model ID from --model override or --model-preset.

    Fails closed when a Cascade 3 / Qwen4 model id is passed without an explicit
    --model-preset: there is no silent fall-back to the Bolt preset.
    """
    explicit_preset = getattr(args, "model_preset", None)
    model = getattr(args, "model", None)
    if model:
        detected = detect_model_family(model)
        if detected is not None:
            if not explicit_preset:
                raise ValueError(
                    f"--model {model!r} targets family '{detected}'; an explicit "
                    "--model-preset is required (no silent fall-back to nemotron-bolt-e4b)"
                )
            chosen = preset_family(explicit_preset)
            if chosen != detected:
                raise ValueError(
                    f"--model {model!r} targets family '{detected}' but --model-preset "
                    f"{explicit_preset!r} is family '{chosen}'"
                )
        return str(model)
    return str(MODEL_PRESETS[resolve_model_preset(args)]["model_name"])


def validate_adapter_init_args(
    resume: Optional[str],
    init_adapter: Optional[str],
    *,
    preset_name: Optional[str] = None,
    model_name: Optional[str] = None,
) -> Optional[Path]:
    """Validate --resume / --init-adapter fail-closed before model load.

    Cascade 3 and Qwen4 adapters must never be warm-started from Bolt: the adapter
    family is detected from adapter_config.json and a mismatch fails closed.
    """
    if resume and init_adapter:
        raise ValueError("--resume and --init-adapter are mutually exclusive")
    if not init_adapter:
        return None
    init_path = Path(init_adapter)
    if not (init_path / "adapter_config.json").exists():
        raise FileNotFoundError(
            f"Requested --init-adapter missing adapter_config.json: {init_path}"
        )
    if not (init_path / "adapter_model.safetensors").exists():
        raise FileNotFoundError(
            f"Requested --init-adapter missing adapter_model.safetensors: {init_path}"
        )
    target_family = preset_family(preset_name) if preset_name else None
    if target_family is None and model_name:
        target_family = detect_model_family(model_name)
    if target_family in FAIL_CLOSED_THINKING_FAMILIES:
        try:
            adapter_cfg = json.loads(
                (init_path / "adapter_config.json").read_text(encoding="utf-8")
            )
        except (OSError, ValueError) as exc:
            raise ValueError(
                f"Requested --init-adapter has an unreadable adapter_config.json: {init_path} ({exc})"
            ) from exc
        base_id = str(adapter_cfg.get("base_model_name_or_path") or "")
        source_family = detect_model_family(base_id)
        if source_family is None and base_id:
            lowered = base_id.lower()
            if "bolt" in lowered or "nemotron-3.5" in lowered:
                source_family = "bolt"
        if source_family != target_family:
            raise ValueError(
                f"refusing to warm-start a '{target_family}' adapter from --init-adapter "
                f"{init_path} (detected source family '{source_family}', "
                f"base_model_name_or_path={base_id!r})"
            )
    return init_path


def _adapter_fingerprint_sha256(adapter_dir: Optional[Path]) -> Optional[str]:
    if adapter_dir is None:
        return None
    import hashlib

    for name in ("adapter_model.safetensors", "adapter_config.json"):
        p = adapter_dir / name
        if p.exists():
            h = hashlib.sha256()
            with p.open("rb") as f:
                for chunk in iter(lambda: f.read(1 << 20), b""):
                    h.update(chunk)
            return h.hexdigest()
    return None


def train(args: argparse.Namespace) -> Dict[str, Any]:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    preset_name = resolve_model_preset(args)
    preset = MODEL_PRESETS[preset_name]
    model_name = resolve_model_name(args)
    family = preset_family(preset_name)
    if family in FAIL_CLOSED_THINKING_FAMILIES and not getattr(args, "family_contract", None):
        raise ValueError(
            f"--family-contract is required for preset '{preset_name}' (family '{family}'); "
            "there is no default contract path"
        )
    family_contract = (
        load_family_contract(args.family_contract)
        if getattr(args, "family_contract", None)
        else None
    )
    assert_contract_matches_family(family_contract, family)
    token_policy = resolve_contract_token_policy(family_contract)
    cfg = LoRATrainConfig(
        model_preset=preset_name,
        model_name=model_name,
        enable_thinking=False,
        max_seq_len=args.max_seq_len or preset["default_max_seq_len"],
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        batch_size=args.batch_size,
        grad_accum_steps=args.grad_accum_steps,
        lr=args.lr,
        weight_decay=args.weight_decay,
        warmup_ratio=args.warmup_ratio,
        epochs=args.epochs,
        max_steps=args.max_steps,
        save_steps=args.save_steps,
        log_steps=args.log_steps,
        bf16=args.bf16 and torch.cuda.is_available(),
        grad_checkpointing=args.grad_checkpointing,
        grad_clip=args.grad_clip,
        seed=args.seed,
    )

    random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(cfg.seed)

    device = "cuda" if torch.cuda.is_available() and not args.cpu else "cpu"
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    drive_dir = Path(args.drive_dir) if args.drive_dir else None
    lora_target_discovery: Optional[Dict[str, Any]] = None

    if args.synthetic_smoke:
        class TinyCausalLM(nn.Module):
            def __init__(self, vocab: int = 256, d: int = 64) -> None:
                super().__init__()
                self.emb = nn.Embedding(vocab, d)
                self.attn = nn.Linear(d, d)
                self.lm_head = nn.Linear(d, vocab)

            def forward(self, input_ids, attention_mask=None, labels=None):
                h = torch.tanh(self.attn(self.emb(input_ids)))
                logits = self.lm_head(h)
                loss = None
                if labels is not None:
                    shift_logits = logits[:, :-1, :].contiguous()
                    shift_labels = labels[:, 1:].contiguous()
                    loss = F.cross_entropy(
                        shift_logits.view(-1, shift_logits.size(-1)),
                        shift_labels.view(-1),
                        ignore_index=-100,
                    )
                return type("CausalOut", (), {"loss": loss, "logits": logits})()

            def save_pretrained(self, path: Path) -> None:
                path.mkdir(parents=True, exist_ok=True)
                torch.save(self.state_dict(), path / "smoke_model.pt")

        tokenizer = CharOffsetSmokeTokenizer()
        model: Any = TinyCausalLM().to(device)
        raw_records = build_synthetic_sft_examples(n=max(8, cfg.batch_size * 2))
        init_adapter: Optional[Path] = None
        init_adapter_sha256: Optional[str] = None
    else:
        from peft import LoraConfig, PeftModel, get_peft_model
        from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

        init_adapter = validate_adapter_init_args(
            args.resume,
            getattr(args, "init_adapter", None),
            preset_name=preset_name,
            model_name=cfg.model_name,
        )
        init_adapter_sha256 = _adapter_fingerprint_sha256(init_adapter)

        tokenizer = AutoTokenizer.from_pretrained(cfg.model_name, use_fast=True)
        if family_contract is not None:
            token_policy = apply_contract_token_policy(tokenizer, family_contract)
            verify_family_contract_fixtures(
                args.family_contract,
                contract_fixture_renderer(
                    tokenizer,
                    family=family,
                    reasoning_effort=family_contract.get("reasoning_effort"),
                ),
            )
        elif tokenizer.pad_token_id is None:
            # Bolt default: no contract, so the legacy EOS-as-PAD fallback stays.
            tokenizer.pad_token = tokenizer.eos_token

        model_cfg = AutoConfig.from_pretrained(cfg.model_name)
        arch_list = getattr(model_cfg, "architectures", None) or []
        dtype = torch.bfloat16 if cfg.bf16 else torch.float32
        if any("ConditionalGeneration" in a for a in arch_list):
            from transformers import AutoModelForImageTextToText

            base_model = AutoModelForImageTextToText.from_pretrained(
                cfg.model_name,
                torch_dtype=dtype,
                attn_implementation="eager",
            )
        else:
            base_model = AutoModelForCausalLM.from_pretrained(
                cfg.model_name,
                torch_dtype=dtype,
                attn_implementation="sdpa",
            )
        if cfg.grad_checkpointing and hasattr(base_model, "gradient_checkpointing_enable"):
            try:
                base_model.gradient_checkpointing_enable(
                    gradient_checkpointing_kwargs={"use_reentrant": False}
                )
            except TypeError:
                base_model.gradient_checkpointing_enable()
            base_model.config.use_cache = False

        # Freeze vision_tower, audio_tower, and multimodal projectors before LoRA wrapping
        freeze_multimodal_towers(base_model)

        # New families resolve LoRA targets from the ACTUAL checkpoint module names.
        lora_target_discovery = (
            discover_lora_target_modules(
                module_names_from_model(base_model), preset, source=cfg.model_name
            )
            if family in FAIL_CLOSED_THINKING_FAMILIES
            else None
        )

        resume_ckpt = None
        if args.resume:
            resume_ckpt = (
                Path(args.resume)
                if args.resume != "latest"
                else _find_latest_checkpoint(output_dir, drive_dir)
            )

        if resume_ckpt is not None and (resume_ckpt / "adapter_config.json").exists():
            print(f"[resume] Loading LoRA adapter from {resume_ckpt}", flush=True)
            model = PeftModel.from_pretrained(base_model, str(resume_ckpt), is_trainable=True)
        elif init_adapter is not None:
            print(f"[init-adapter] Warm-starting trainable LoRA adapter from {init_adapter}", flush=True)
            warmstart_overfit_risk_warning = bool(
                (cfg.max_steps <= 0 and args.epochs >= 1 and args.lr > 2e-5)
                or (cfg.max_steps > 120 and args.lr > 2e-5)
            )
            if warmstart_overfit_risk_warning:
                print(
                    f"[WARN] Warm-starting --init-adapter for epochs={args.epochs} (max_steps={cfg.max_steps}) at lr={args.lr}: "
                    "v4.2 showed full-epoch warm-start at lr=5e-5 overfits converged LoRA (loss 0.2979 -> 0.0692) "
                    "and regresses abstention/gencap. Prefer fresh 1-epoch SFT or a short --max-steps run at lr<=1e-5.",
                    file=sys.stderr,
                    flush=True,
                )
            model = PeftModel.from_pretrained(base_model, str(init_adapter), is_trainable=True)
        else:
            if lora_target_discovery is not None:
                # Hybrid families pass exact discovered attention module paths (never broad leaf
                # names or regexes that could match 256 routed experts or routers; P1-04).
                target_modules = (
                    lora_target_discovery["target_modules"]
                    if family in FAIL_CLOSED_THINKING_FAMILIES
                    else (
                        lora_target_discovery["language_model_regex"]
                        or lora_target_discovery["target_leaf_names"]
                    )
                )
            else:
                target_modules = resolve_lora_target_modules(base_model, preset)
            lora_cfg = LoraConfig(
                r=cfg.lora_r,
                lora_alpha=cfg.lora_alpha,
                lora_dropout=cfg.lora_dropout,
                bias="none",
                task_type="CAUSAL_LM",
                target_modules=target_modules,
                exclude_modules=list(MULTIMODAL_FROZEN_PREFIXES),
            )
            model = get_peft_model(base_model, lora_cfg)
        freeze_multimodal_towers(model)
        assert_multimodal_towers_frozen(model)
        model, _ple_offload_hooks = move_model_to_device_preserving_cpu_offload(
            model, device, family=family, config=model_cfg
        )
        lora_audit = audit_trainable_lora_parameters(model, family=family)
        print(f"[lora-audit] {json.dumps(lora_audit)}", flush=True)

        raw_records = []
        for path_str in args.train_data:
            for rec in iter_jsonl(Path(path_str)):
                raw_records.append(rec)
                if args.max_samples is not None and len(raw_records) >= args.max_samples:
                    break
        if not raw_records:
            raise ValueError(f"No training records found in {args.train_data}")

    # Pre-tokenize and verify <mem_result> masking on every example
    sym_w = float(getattr(args, "symbol_loss_weight", 1.0))
    tokenized: List[Dict[str, Any]] = []
    agg_stats = MaskingStats()
    for rec in raw_records:
        text, prompt_end = render_sft_example(
            rec,
            tokenizer=tokenizer,
            enable_thinking=cfg.enable_thinking,
            family=family,
            reasoning_effort=(
                family_contract.get("reasoning_effort")
                if family_contract is not None
                else preset.get("reasoning_effort")
            ),
        )
        item, st = tokenize_and_mask_example(
            text=text,
            prompt_end_char=prompt_end,
            tokenizer=tokenizer,
            max_seq_len=cfg.max_seq_len,
            copied_symbols=rec.get("copied_symbols") or (),
            symbol_loss_weight=sym_w,
            add_special_tokens=bool(token_policy["add_special_tokens"]),
        )
        if st.supervised_tokens == 0:
            continue
        tokenized.append(item)
        agg_stats.total_tokens += st.total_tokens
        agg_stats.supervised_tokens += st.supervised_tokens
        agg_stats.mem_result_spans += st.mem_result_spans
        agg_stats.mem_result_tokens_masked += st.mem_result_tokens_masked
        agg_stats.prompt_tokens_masked += st.prompt_tokens_masked

    if not tokenized:
        raise RuntimeError("Zero examples had supervised tokens after masking!")

    print(
        json.dumps(
            {
                "event": "masking_audit",
                "examples": len(tokenized),
                "total_tokens": agg_stats.total_tokens,
                "supervised_tokens": agg_stats.supervised_tokens,
                "mem_result_spans_masked": agg_stats.mem_result_spans,
                "mem_result_tokens_masked": agg_stats.mem_result_tokens_masked,
                "prompt_tokens_masked": agg_stats.prompt_tokens_masked,
            }
        ),
        flush=True,
    )

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        trainable_params, lr=cfg.lr, weight_decay=cfg.weight_decay
    )
    num_microbatches_per_epoch = max(1, math.ceil(len(tokenized) / cfg.batch_size))
    steps_per_epoch = max(1, math.ceil(num_microbatches_per_epoch / cfg.grad_accum_steps))
    total_steps = cfg.max_steps if cfg.max_steps > 0 else steps_per_epoch * cfg.epochs
    warmup_steps = max(1, int(total_steps * cfg.warmup_ratio))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return max(0.05, 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog))))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    global_step = 0
    start_epoch = 0
    if args.resume:
        ckpt = (
            Path(args.resume)
            if args.resume != "latest"
            else _find_latest_checkpoint(output_dir, drive_dir)
        )
        if ckpt is not None and (ckpt / "trainer_state.pt").exists():
            st = torch.load(ckpt / "trainer_state.pt", map_location="cpu", weights_only=False)
            optimizer.load_state_dict(st["optimizer"])
            if st.get("scheduler") is not None:
                scheduler.load_state_dict(st["scheduler"])
            global_step = int(st["step"])
            start_epoch = int(st["epoch"])

    pad_id = resolve_generation_pad_token_id(tokenizer, token_policy)
    losses: List[float] = []
    t0 = time.time()
    model.train()

    def collate(batch_items: List[Dict[str, Any]]) -> Dict[str, Any]:
        max_len = max(len(x["input_ids"]) for x in batch_items)
        b_ids, b_mask, b_lbl, b_w = [], [], [], []
        for x in batch_items:
            pad = max_len - len(x["input_ids"])
            b_ids.append(x["input_ids"] + [pad_id] * pad)
            b_mask.append(x["attention_mask"] + [0] * pad)
            b_lbl.append(x["labels"] + [-100] * pad)
            b_w.append(list(x.get("token_weights") or [1.0] * len(x["input_ids"])) + [0.0] * pad)
        return {
            "input_ids": torch.tensor(b_ids, dtype=torch.long, device=device),
            "attention_mask": torch.tensor(b_mask, dtype=torch.long, device=device),
            "labels": torch.tensor(b_lbl, dtype=torch.long, device=device),
            "token_weights": torch.tensor(b_w, dtype=torch.float32, device=device),
        }

    def save_step_ckpt(ckpt_dir: Path, step: int, epoch: int) -> None:
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(ckpt_dir)
        tokenizer.save_pretrained(ckpt_dir)
        torch.save(
            {
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "step": step,
                "epoch": epoch,
            },
            ckpt_dir / "trainer_state.pt",
        )
        (ckpt_dir / "mindfall_lora_config.json").write_text(
            json.dumps(asdict(cfg), indent=2), encoding="utf-8"
        )
        _mirror_to_drive(ckpt_dir, drive_dir)

    for epoch in range(start_epoch, cfg.epochs):
        rng = random.Random(cfg.seed + epoch)
        order = list(range(len(tokenized)))
        rng.shuffle(order)
        optimizer.zero_grad(set_to_none=True)
        accum = 0
        num_microbatches = max(1, math.ceil(len(order) / cfg.batch_size))
        win_start_mb = 0
        accum_loss_sum = 0.0

        for mb_idx, start in enumerate(range(0, len(order), cfg.batch_size)):
            if cfg.max_steps > 0 and global_step >= cfg.max_steps:
                break
            eff_accum = max(1, min(cfg.grad_accum_steps, num_microbatches - win_start_mb))
            batch = collate([tokenized[i] for i in order[start : start + cfg.batch_size]])
            token_weights = batch.pop("token_weights")
            # P1-2(b): Always omit `labels` from `model(...)` and compute selected-row FP32 CE
            # for ALL `sym_w` (including default `sym_w == 1.0`) so HF `ForCausalLMLoss` never
            # materializes a full-sequence `[B, T, 248320]` FP32 logits tensor on Blackwell.
            if cfg.bf16 and device == "cuda":
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    logits = model(
                        input_ids=batch["input_ids"],
                        attention_mask=batch["attention_mask"],
                    ).logits
            else:
                logits = model(
                    input_ids=batch["input_ids"],
                    attention_mask=batch["attention_mask"],
                ).logits
            loss = compute_selected_row_ce_loss(
                logits,
                batch["labels"],
                token_weights=token_weights if sym_w > 1.0 else None,
            )
            if loss is None or not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite SFT loss at step {global_step}: {loss}")
            (loss / eff_accum).backward()
            accum += 1
            accum_loss_sum += float(loss.item())

            if accum >= eff_accum:
                gnorm = torch.nn.utils.clip_grad_norm_(trainable_params, cfg.grad_clip)
                if not math.isfinite(float(gnorm)):
                    raise RuntimeError(f"Non-finite grad_norm at step {global_step}: {gnorm}")
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                loss_val = accum_loss_sum / float(accum)
                accum = 0
                accum_loss_sum = 0.0
                win_start_mb = mb_idx + 1
                global_step += 1
                losses.append(loss_val)

                if global_step % cfg.log_steps == 0 or global_step == 1:
                    print(
                        json.dumps(
                            {
                                "step": global_step,
                                "epoch": epoch,
                                "loss": round(loss_val, 6),
                                "lr": scheduler.get_last_lr()[0],
                                "elapsed_s": round(time.time() - t0, 2),
                            }
                        ),
                        flush=True,
                    )

                if cfg.save_steps > 0 and global_step % cfg.save_steps == 0:
                    save_step_ckpt(output_dir / f"checkpoint-{global_step}", global_step, epoch)

        if cfg.max_steps > 0 and global_step >= cfg.max_steps:
            break

    # Always save the pure SFT checkpoint before optional DPO so SFT-only vs SFT+DPO can be ablated
    sft_adapter_dir = output_dir / "adapter_sft"
    save_step_ckpt(sft_adapter_dir, global_step, cfg.epochs)

    # Optional post-SFT RPO/DPO alignment (default: frozen post-SFT reference adapter + NLL anchor)
    dpo_metrics: Optional[Dict[str, Any]] = None
    if getattr(args, "dpo_data", None) and not args.synthetic_smoke:
        dpo_records = list(iter_jsonl(Path(args.dpo_data)))
        if dpo_records:
            ref_mode = getattr(args, "dpo_ref_mode", "frozen_sft")
            rpo_alpha = float(getattr(args, "rpo_alpha", 0.1))
            use_frozen_sft_ref = False
            if ref_mode == "frozen_sft" and hasattr(model, "load_adapter") and hasattr(model, "set_adapter"):
                model.load_adapter(str(sft_adapter_dir), adapter_name="ref_sft", is_trainable=False)
                for n, p in model.named_parameters():
                    if ".ref_sft." in n:
                        p.requires_grad = False
                model.set_adapter("default")
                use_frozen_sft_ref = True
                print(
                    f"[rpo] Loaded frozen post-SFT reference adapter 'ref_sft' from {sft_adapter_dir}",
                    flush=True,
                )
            print(
                f"[rpo] Starting RPO/DPO alignment on {len(dpo_records)} pairs "
                f"(ref_mode={'frozen_sft' if use_frozen_sft_ref else 'disable_adapter'}, "
                f"beta={args.dpo_beta}, rpo_alpha={rpo_alpha}, lr={args.dpo_lr}, max_steps={args.dpo_steps})",
                flush=True,
            )
            dpo_opt = torch.optim.AdamW(
                trainable_params, lr=args.dpo_lr, weight_decay=cfg.weight_decay
            )
            dpo_opt.zero_grad(set_to_none=True)
            dpo_step = 0
            dpo_losses: List[float] = []
            dpo_margins: List[float] = []
            rng_dpo = random.Random(cfg.seed + 999)
            rng_dpo.shuffle(dpo_records)
            dpo_accum = 0
            dpo_ga = max(1, args.dpo_grad_accum)

            def _seq_logp(m_obj: Any, text: str, prompt_end_char: int) -> torch.Tensor:
                item, _ = tokenize_and_mask_example(
                    text=text,
                    prompt_end_char=prompt_end_char,
                    tokenizer=tokenizer,
                    max_seq_len=cfg.max_seq_len,
                    add_special_tokens=bool(token_policy["add_special_tokens"]),
                )
                ids = torch.tensor([item["input_ids"]], dtype=torch.long, device=device)
                mask = torch.tensor([item["attention_mask"]], dtype=torch.long, device=device)
                lbl = torch.tensor([item["labels"]], dtype=torch.long, device=device)
                if cfg.bf16 and device == "cuda":
                    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                        logits = m_obj(input_ids=ids, attention_mask=mask).logits
                else:
                    logits = m_obj(input_ids=ids, attention_mask=mask).logits
                shift_logits = logits[:, :-1, :].float()
                shift_labels = lbl[:, 1:]
                valid = shift_labels != -100
                safe_labels = shift_labels.clamp(min=0)
                lp = F.log_softmax(shift_logits, dim=-1).gather(
                    -1, safe_labels.unsqueeze(-1)
                ).squeeze(-1)
                denom = valid.float().sum().clamp(min=1.0)
                return (lp * valid.float()).sum() / denom

            model.train()
            for rec in dpo_records:
                if args.dpo_steps > 0 and dpo_step >= args.dpo_steps:
                    break
                sys_p = str(rec.get("system") or DEFAULT_SYSTEM_PROMPT)
                user_p = str(rec.get("prompt") or "")
                chosen_rec = {
                    "messages": [
                        {"role": "system", "content": sys_p},
                        {"role": "user", "content": user_p},
                        {"role": "assistant", "content": str(rec["chosen"])},
                    ]
                }
                rejected_rec = {
                    "messages": [
                        {"role": "system", "content": sys_p},
                        {"role": "user", "content": user_p},
                        {"role": "assistant", "content": str(rec["rejected"])},
                    ]
                }
                c_text, c_pe = render_sft_example(
                    chosen_rec,
                    tokenizer=tokenizer,
                    enable_thinking=cfg.enable_thinking,
                    family=family,
                    reasoning_effort=preset.get("reasoning_effort"),
                )
                r_text, r_pe = render_sft_example(
                    rejected_rec,
                    tokenizer=tokenizer,
                    enable_thinking=cfg.enable_thinking,
                    family=family,
                    reasoning_effort=preset.get("reasoning_effort"),
                )
                pi_c = _seq_logp(model, c_text, c_pe)
                pi_r = _seq_logp(model, r_text, r_pe)
                with torch.no_grad():
                    if use_frozen_sft_ref:
                        model.set_adapter("ref_sft")
                        ref_c = _seq_logp(model, c_text, c_pe)
                        ref_r = _seq_logp(model, r_text, r_pe)
                        model.set_adapter("default")
                    else:
                        with model.disable_adapter():
                            ref_c = _seq_logp(model, c_text, c_pe)
                            ref_r = _seq_logp(model, r_text, r_pe)
                margin = (pi_c - ref_c) - (pi_r - ref_r)
                # RPO loss: DPO preference loss + rpo_alpha * chosen NLL anchor
                dpo_loss = -F.logsigmoid(args.dpo_beta * margin) + rpo_alpha * (-pi_c)
                if not torch.isfinite(dpo_loss):
                    continue
                (dpo_loss / dpo_ga).backward()
                dpo_accum += 1
                if dpo_accum >= dpo_ga:
                    torch.nn.utils.clip_grad_norm_(trainable_params, cfg.grad_clip)
                    dpo_opt.step()
                    dpo_opt.zero_grad(set_to_none=True)
                    dpo_accum = 0
                    dpo_step += 1
                    dpo_losses.append(float(dpo_loss.item()))
                    dpo_margins.append(float(margin.item()))
                    if dpo_step % 10 == 0 or dpo_step == 1:
                        print(
                            json.dumps(
                                {
                                    "event": "rpo_step",
                                    "step": dpo_step,
                                    "loss": round(dpo_losses[-1], 6),
                                    "margin": round(dpo_margins[-1], 6),
                                }
                            ),
                            flush=True,
                        )
            if use_frozen_sft_ref and hasattr(model, "delete_adapter"):
                model.set_adapter("default")
                model.delete_adapter("ref_sft")
            dpo_metrics = {
                "ref_mode": "frozen_sft" if use_frozen_sft_ref else "disable_adapter",
                "rpo_alpha": rpo_alpha,
                "steps": dpo_step,
                "final_loss": dpo_losses[-1] if dpo_losses else None,
                "mean_margin": round(sum(dpo_margins) / max(1, len(dpo_margins)), 6)
                if dpo_margins
                else None,
            }
            rpo_adapter_dir = output_dir / "adapter_rpo"
            save_step_ckpt(rpo_adapter_dir, global_step, cfg.epochs)

    adapter_dir = output_dir / "adapter_final"
    save_step_ckpt(adapter_dir, global_step, cfg.epochs)

    merged_dir = output_dir / "merged_hf"
    if args.merge_lora and not args.synthetic_smoke:
        print(f"[merge] Merging LoRA weights into {merged_dir}", flush=True)
        merged = model.merge_and_unload()
        merged_dir.mkdir(parents=True, exist_ok=True)
        merged.save_pretrained(merged_dir, safe_serialization=True)
        tokenizer.save_pretrained(merged_dir)
        _mirror_to_drive(merged_dir, drive_dir)

    gguf_script_path = output_dir / "export_gguf.sh"
    gguf_script = generate_gguf_export_instructions(
        merged_dir=merged_dir,
        gguf_out_dir=output_dir / "gguf",
        quant=args.gguf_quant,
        model_tag=f"mindfall-{cfg.model_preset}",
        preset_name=preset_name,
        split_e=getattr(args, "split_e", None),
    )
    gguf_script_path.write_text(gguf_script, encoding="utf-8")
    os.chmod(gguf_script_path, 0o755)

    summary = {
        "status": "ok",
        "model_preset": cfg.model_preset,
        "model_name": cfg.model_name,
        "family": family,
        "family_contract": str(args.family_contract) if getattr(args, "family_contract", None) else None,
        "family_contract_family": (family_contract or {}).get("family"),
        "token_policy": token_policy,
        "lora_target_discovery": lora_target_discovery,
        "steps": global_step,
        "final_loss": losses[-1] if losses else None,
        "dpo_metrics": dpo_metrics,
        "masking_stats": asdict(agg_stats),
        "init_adapter": str(init_adapter) if init_adapter is not None else None,
        "init_adapter_sha256": init_adapter_sha256,
        "warmstart_overfit_risk_warning": bool(
            init_adapter is not None
            and (
                (cfg.max_steps <= 0 and args.epochs >= 1 and args.lr > 2e-5)
                or (cfg.max_steps > 120 and args.lr > 2e-5)
            )
        ),
        "adapter_dir": str(adapter_dir),
        "merged_dir": str(merged_dir) if args.merge_lora else None,
        "gguf_script": str(gguf_script_path),
        "elapsed_s": round(time.time() - t0, 2),
    }
    (output_dir / "train_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Mindfall P2d Approach 1 Native Memory-Loop LoRA SFT Trainer"
    )
    p.add_argument("--train-data", nargs="+", default=[], help="JSONL(.gz) SFT files")
    p.add_argument("--output-dir", type=str, required=True)
    p.add_argument("--drive-dir", type=str, default=None)
    p.add_argument(
        "--model-preset",
        choices=sorted(MODEL_PRESETS.keys()),
        default=None,
        help=(
            "Model preset; defaults to nemotron-bolt-e4b. cascade-3-30b-a3b and "
            "qwen4-35b-a3b MUST be selected explicitly (never inferred from --model)"
        ),
    )
    p.add_argument(
        "--family-contract",
        type=str,
        default=None,
        help="Recorded serving-contract JSON (required for cascade-3-30b-a3b / qwen4-35b-a3b)",
    )
    p.add_argument(
        "--split-e",
        type=int,
        default=None,
        help="Census-selected tripi-pack-npu --split-e value for the Qwen4 MoE pack",
    )
    p.add_argument(
        "--model",
        "--model-name",
        dest="model",
        type=str,
        default=None,
        help=f"Override HF model ID (when omitted, uses --model-preset; default: {DEFAULT_PRIMARY_MODEL})",
    )
    p.add_argument("--max-seq-len", type=int, default=None)
    p.add_argument("--lora-r", type=int, default=32)
    p.add_argument("--lora-alpha", type=int, default=64)
    p.add_argument("--lora-dropout", type=float, default=0.05)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--grad-accum-steps", type=int, default=8)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--warmup-ratio", type=float, default=0.05)
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--max-steps", type=int, default=-1)
    p.add_argument("--max-samples", type=int, default=None)
    p.add_argument("--save-steps", type=int, default=200)
    p.add_argument("--log-steps", type=int, default=10)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--bf16", action="store_true", default=True)
    p.add_argument("--no-bf16", dest="bf16", action="store_false")
    p.add_argument("--grad-checkpointing", action="store_true", default=True)
    p.add_argument("--no-grad-checkpointing", dest="grad_checkpointing", action="store_false")
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--resume", type=str, default=None, help="'latest' or checkpoint path")
    p.add_argument("--init-adapter", type=str, default=None, help="Warm-start trainable LoRA adapter from an earlier stage (fresh optimizer/schedule)")
    p.add_argument("--merge-lora", action="store_true", help="Merge LoRA weights after training")
    p.add_argument("--gguf-quant", type=str, default="Q4_K_M")
    p.add_argument("--symbol-loss-weight", type=float, default=1.0, help="Exact-copy symbol token loss multiplier during SFT (e.g. 2.5 for v3)")
    p.add_argument("--dpo-data", type=str, default=None, help="Optional RPO/DPO preference JSONL for post-SFT alignment")
    p.add_argument("--dpo-ref-mode", choices=["frozen_sft", "disable_adapter"], default="frozen_sft", help="Reference policy for post-SFT RPO/DPO")
    p.add_argument("--rpo-alpha", type=float, default=0.1, help="SFT NLL anchor weight added to DPO loss (RPO)")
    p.add_argument("--dpo-steps", type=int, default=120)
    p.add_argument("--dpo-beta", type=float, default=0.1)
    p.add_argument("--dpo-lr", type=float, default=5e-6)
    p.add_argument("--dpo-grad-accum", type=int, default=8)
    p.add_argument("--synthetic-smoke", action="store_true")
    return p


def main() -> None:
    args = build_arg_parser().parse_args()
    summary = train(args)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
