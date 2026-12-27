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
            full_s = str(full_text)
            prompt_s = str(prompt_text)
            first_asst_content = (
                str(messages[first_asst].get("content") or "")
                if first_asst < len(messages)
                else ""
            )
            prompt_end_char = len(prompt_s)
            if prompt_s and not full_s.startswith(prompt_s):
                # `#1240`/`#1242`: Handle chat templates (e.g. Qwen4 with enable_thinking=False)
                # where `add_generation_prompt=True` appends an empty `<think>\n\n</think>\n\n`
                # stub not emitted in `add_generation_prompt=False`. Strip only that trailing
                # empty think stub and fail closed if the prefix STILL does not align!
                trimmed_prompt = re.sub(r"<think>\s*</think>\s*$", "", prompt_s)
                if trimmed_prompt and full_s.startswith(trimmed_prompt):
                    prompt_end_char = len(trimmed_prompt)
                else:
                    raise ValueError(
                        "render_sft_example: chat_template prompt_text is not a prefix of full_text "
                        f"(family={family!r}); refusing to silently misalign supervision labels"
                    )
            if not first_asst_content.lstrip().startswith("<think>"):
                m_stub_after = re.match(r"<think>\s*</think>\s*", full_s[prompt_end_char:])
                if m_stub_after is not None:
                    prompt_end_char += m_stub_after.end()
            return full_s, prompt_end_char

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


_MEM_CITE_TAG_SPAN_RE = re.compile(r"\[/?mem:[^\]]*\]")


def _compute_symbol_token_weights(
    text: str,
    labels: Sequence[int],
    offsets: Sequence[Tuple[int, int]],
    copied_symbols: Sequence[str],
    symbol_loss_weight: float,
    ignore_index: int = -100,
) -> List[float]:
    """Up-weight supervised answer tokens overlapping exact copied symbols (never unmasking -100).

    Supports 1-digit numeric literals (e.g. ``"3"``) using non-alphanumeric word boundaries while
    excluding ``[mem:ID]`` citation tag spans so digits inside ``[mem:301]`` are never mis-weighted,
    and supports multi-char code symbols and explicit ``fact_spans`` named entities (e.g.
    ``"Xfinity Center"``, ``"Absinthe"``).
    """
    weights = [1.0] * len(labels)
    if symbol_loss_weight <= 1.0 or not copied_symbols:
        return weights
    cite_spans = [(m.start(), m.end()) for m in _MEM_CITE_TAG_SPAN_RE.finditer(text)]

    def _overlaps_cite(s_pos: int, e_pos: int) -> bool:
        for cs, ce in cite_spans:
            if s_pos < ce and e_pos > cs:
                return True
        return False

    sym_char_spans: List[Tuple[int, int]] = []
    for raw_sym in copied_symbols:
        sym = str(raw_sym or "")
        if not sym:
            continue
        if len(sym) < 2 and not sym.isdigit():
            continue
        if sym.isdigit():
            pat = re.compile(rf"(?<![A-Za-z0-9_]){re.escape(sym)}(?![A-Za-z0-9_])")
            for m in pat.finditer(text):
                if not _overlaps_cite(m.start(), m.end()):
                    sym_char_spans.append((m.start(), m.end()))
            continue
        allow_cite_overlap = "[mem:" in sym.lower()
        start = 0
        while True:
            pos = text.find(sym, start)
            if pos < 0:
                break
            end = pos + len(sym)
            if allow_cite_overlap or not _overlaps_cite(pos, end):
                sym_char_spans.append((pos, end))
            start = end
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

    ans_start_idx, post_cite_tok_idx, ans_end_idx = _resolve_answer_span_token_indices(
        text=text,
        prompt_end_char=prompt_end_char,
        labels=labels,
        offsets=offsets,
        ignore_index=ignore_index,
    )
    cite_close_pred_positions = find_leading_cite_close_pred_positions(
        text=text,
        prompt_end_char=prompt_end_char,
        labels=labels,
        offsets=offsets,
        post_cite_tok_idx=post_cite_tok_idx,
        ignore_index=ignore_index,
    )

    return (
        {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
            "token_weights": token_weights,
            "ans_start_idx": ans_start_idx,
            "post_cite_tok_idx": post_cite_tok_idx,
            "ans_end_idx": ans_end_idx,
            "cite_close_pred_positions": cite_close_pred_positions,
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


# ---------------------------------------------------------------------------
# Batch 10 (`#1187`): Hybrid Anti-FA Brier, Abstain Brier / Token-2 Margin,
# Scoped Concise-Prose Onset/Direct-EOS, Long-Answer Anti-EOS, & System-Prompt Guard
# ---------------------------------------------------------------------------

CONCISE_PROSE_LOSS_SOURCES: Tuple[str, ...] = (
    "squad2_prose_qa",
    "bridge2hop_prose_qa",
    "commercial_concise_prose_qa",
    "commercial_bridge2hop_prose_qa",
)
_LEADING_MEM_CITES_STRIP_RE = re.compile(
    r"^\s*\[mem:\d+\](?:(?:\s*(?:,\s*and\b|,|&|\band\b)\s*|\s+)\[mem:\d+\])*\s*",
    re.IGNORECASE,
)
_PURE_NUMERAL_OR_BRACKET_RE = re.compile(r"^\[?\d[\d,\s\]]*\]?$")
_COMPOUND_PUNCT_CHARS: Tuple[str, ...] = (",", ";", "[", "]")
_COMPOUND_AND_RE = re.compile(r"\band\b", re.IGNORECASE)
_HYBRID_ABSTAIN_ANSWER_RE = re.compile(
    r"^\s*(?:I\s+(?:cannot|can't|do\s+not|don't)\s+(?:determine|know|have\s+(?:enough|sufficient|any)|find|answer)"
    r"|I'm\s+sorry,\s+but\s+I\s+(?:cannot|can't|do\s+not|don't)"
    r"|There\s+is\s+(?:insufficient|no)\s+(?:evidence|information)"
    r"|Insufficient\s+(?:evidence|information)"
    r"|Unable\s+to\s+determine)",
    re.IGNORECASE,
)

# Canonical abstention openings pushed UP on `y=1` true-abstain rows (`--abstain-brier-weight`).
# Strictly excludes ambiguous factual answer openings (`No`, `Not`, `Based`; `#1212`/`#1216`).
HYBRID_CANONICAL_ABSTAIN_OPENINGS: Tuple[str, ...] = (
    "I cannot determine the answer from the available memory records.",
    "I cannot determine",
    "Insufficient evidence",
    "Insufficient information",
    "Cannot determine",
    "Unable to determine",
)

# Tightened refusal openings pushed DOWN on `y=0` hard-positive rows (`--hard-pos-brier-weight`
# / `--hard-pos-anti-refusal-ul-weight`), covering Cascade 3 / Qwen4 refusal boilerplate while
# NEVER suppressing factual opening tokens `No`, `Not`, `Based`, or `can` (`#1212`/`#1214`/`#1216`).
HYBRID_REFUSAL_OPENING_STRINGS: Tuple[str, ...] = HYBRID_CANONICAL_ABSTAIN_OPENINGS + (
    "I'm sorry",
    "Sorry",
    "Unfortunately",
    "I apologize",
    "Apologize",
    "I don't have enough information",
    "I do not have enough information",
    "cannot",
    "unable",
)

# Opt-in access/privacy refusal continuation templates (`--anti-refusal-include-access-phrases`).
# `#1465` P1-2: Kept strictly in multi-token conditional prefix UL (skipping token 0) so benign
# factual single-token openings like `"As of 2024..."` are NEVER penalized in `hybrid_refusal_ids`!
HYBRID_ACCESS_REFUSAL_PREFIX_TEMPLATES: Tuple[str, ...] = (
    "I do not have access to personal information",
    "I don't have access to your personal information",
    "I cannot access your personal information",
    "As an AI, I do not have access to personal information",
)


def resolve_hybrid_refusal_opening_strings(
    *,
    include_access_phrases: bool = False,
) -> Tuple[str, ...]:
    """Return single-token refusal opening strings (unchanged by `include_access_phrases` so
    ambiguous openings like `"As"` are never added to single-token `hybrid_refusal_ids`; access
    refusals are penalized strictly via conditional multi-token `HYBRID_ACCESS_REFUSAL_PREFIX_TEMPLATES`)."""
    _ = include_access_phrases
    return HYBRID_REFUSAL_OPENING_STRINGS


def build_hybrid_access_refusal_prefix_id_lists(tokenizer: Any) -> List[List[int]]:
    """Resolve deduplicated multi-token refusal prefix ID lists (len >= 2) for access-refusal UL."""
    out: List[List[int]] = []
    seen: set[Tuple[int, ...]] = set()
    for phrase in HYBRID_ACCESS_REFUSAL_PREFIX_TEMPLATES:
        ids = _encode_ids_no_special(tokenizer, phrase)[:12]
        if len(ids) >= 2:
            key = tuple(ids)
            if key not in seen:
                seen.add(key)
                out.append(ids)
    return out

# First-token strings that MUST NEVER be suppressed on `y=0` answerable rows (protects HotpotQA
# yes/no `"No"` answers, `"Not ..."`, and `"Based on ..."` grounded factual openings; `#1212`/`#1216`).
_FORBIDDEN_REFUSAL_AMBIGUOUS_OPENINGS: Tuple[str, ...] = (
    "No",
    "Not",
    "Based",
)


def validate_contract_system_prompt(
    contract: Optional[Dict[str, Any]],
    *,
    require_system_prompt: bool = False,
    context: str = "train_approach1_lora",
) -> Optional[str]:
    """Batch 10 (`#1175`/`#1187`): Warn loudly when `contract.system_prompt` is empty/null,
    and fail closed (`ValueError`) when `--require-system-prompt` is enabled.
    """
    if contract is None:
        if require_system_prompt:
            raise ValueError(
                f"{context}: --require-system-prompt requires --family-contract with a non-empty system_prompt"
            )
        return None
    sp = contract.get("system_prompt")
    if isinstance(sp, str) and sp.strip():
        return sp
    if require_system_prompt:
        raise ValueError(
            f"{context}: family contract has empty/null 'system_prompt' while --require-system-prompt is set; "
            "refusing to run with silent system-prompt drift"
        )
    print(
        f"[WARN] {context}: family contract has empty/null 'system_prompt' — train/eval system prompt "
        "may silently drift (pass --require-system-prompt to fail closed).",
        file=sys.stderr,
        flush=True,
    )
    return None


def _encode_ids_no_special(tokenizer: Any, text: str) -> List[int]:
    try:
        enc = tokenizer(str(text), add_special_tokens=False)
        raw = enc.input_ids if hasattr(enc, "input_ids") else enc["input_ids"]
        return [int(x) for x in raw]
    except Exception:
        if hasattr(tokenizer, "encode"):
            try:
                return [int(x) for x in tokenizer.encode(str(text), add_special_tokens=False)]
            except Exception:
                return []
        return []


def resolve_hybrid_refusal_token_ids(
    tokenizer: Any,
    *,
    opening_strings: Optional[Sequence[str]] = None,
    include_space_prefixed: bool = False,
    reject_citation_prefix_collision: bool = True,
    allow_ambiguous_openings: bool = False,
    exclude_first_person_i: bool = False,
) -> List[int]:
    """Resolve deduplicated first-token IDs for hybrid refusal/abstention openings.

    Strictly excludes citation-prefix tokens (`[` from `[mem:<id>]`), bare whitespace, and
    ambiguous factual first tokens (`No`, `Not`, `Based`; `#1212`/`#1216`) so positive
    `[mem:<id>]` or yes/no answers never collide with refusal mass `p_refuse`.
    """
    cite_forbidden_ids: set[int] = set()
    for cite_probe in ("[mem:1]", "[mem:", "["):
        c_ids = _encode_ids_no_special(tokenizer, cite_probe)
        if c_ids:
            cite_forbidden_ids.add(int(c_ids[0]))
    soft_forbidden_ids: set[int] = set()
    if include_space_prefixed:
        for ws_probe in (" ", "\n", "\t"):
            w_ids = _encode_ids_no_special(tokenizer, ws_probe)
            if len(w_ids) == 1:
                soft_forbidden_ids.add(int(w_ids[0]))
    if not allow_ambiguous_openings:
        for amb in _FORBIDDEN_REFUSAL_AMBIGUOUS_OPENINGS:
            amb_vars = (amb, " " + amb) if include_space_prefixed else (amb,)
            for av in amb_vars:
                a_ids = _encode_ids_no_special(tokenizer, av)
                if a_ids:
                    soft_forbidden_ids.add(int(a_ids[0]))
    if exclude_first_person_i:
        for ip in (("I", " I") if include_space_prefixed else ("I",)):
            i_ids = _encode_ids_no_special(tokenizer, ip)
            if i_ids:
                soft_forbidden_ids.add(int(i_ids[0]))

    phrases = HYBRID_REFUSAL_OPENING_STRINGS if opening_strings is None else opening_strings
    tok_ids: List[int] = []
    seen: set[int] = set()
    for phrase in phrases:
        p_s = str(phrase or "").strip()
        if not p_s:
            continue
        variants = (p_s, " " + p_s) if include_space_prefixed else (p_s,)
        for var in variants:
            ids = _encode_ids_no_special(tokenizer, var)
            if not ids:
                continue
            tid = int(ids[0])
            if tid in cite_forbidden_ids:
                if reject_citation_prefix_collision and var == p_s:
                    raise ValueError(
                        f"Refusal/abstention opening {p_s!r} starts with forbidden citation prefix token id={tid}"
                    )
                continue
            if tid in soft_forbidden_ids:
                continue
            if tid >= 0 and tid not in seen:
                seen.add(tid)
                tok_ids.append(tid)
    if not tok_ids:
        raise ValueError("resolve_hybrid_refusal_token_ids resolved zero valid token IDs")
    return sorted(tok_ids)


def resolve_hybrid_abstain_token2_pair(tokenizer: Any) -> Tuple[Optional[int], Optional[int]]:
    """Resolve `(cannot_tok_id, do_tok_id)` separating `'I cannot'` vs `'I do'`."""
    c_ids = _encode_ids_no_special(tokenizer, "I cannot")
    d_ids = _encode_ids_no_special(tokenizer, "I do")
    if len(c_ids) >= 2 and len(d_ids) >= 2 and c_ids[0] == d_ids[0] and c_ids[1] != d_ids[1]:
        return c_ids[1], d_ids[1]
    c_sp = _encode_ids_no_special(tokenizer, " cannot")
    d_sp = _encode_ids_no_special(tokenizer, " do")
    if len(c_sp) == 1 and len(d_sp) == 1 and c_sp[0] != d_sp[0]:
        return c_sp[0], d_sp[0]
    return None, None


def resolve_hybrid_eos_token_ids(
    tokenizer: Any,
    *,
    family_contract: Optional[Dict[str, Any]] = None,
    token_policy: Optional[Dict[str, Any]] = None,
) -> List[int]:
    """Resolve clean EOS / turn-closer token IDs, dropping `<unk>` and `</mem_query>`."""
    unk_id = getattr(tokenizer, "unk_token_id", None)
    eos_set: set[int] = set()
    for cand in (
        getattr(tokenizer, "eos_token_id", None),
        (token_policy or {}).get("eos_token_id"),
    ):
        if isinstance(cand, int) and cand >= 0 and cand != unk_id:
            eos_set.add(int(cand))
    if family_contract:
        for s_tok in list(family_contract.get("stop") or ()):
            s_str = str(s_tok or "")
            if not s_str or s_str == MEM_QUERY_STOP:
                continue
            ids = _encode_ids_no_special(tokenizer, s_str)
            if len(ids) == 1 and ids[0] >= 0 and ids[0] != unk_id:
                eos_set.add(int(ids[0]))
    return sorted(eos_set)


def count_answer_body_words_without_leading_cites(answer_text: str) -> int:
    """Count answer body words after stripping leading `[mem:ID]` citation tokens."""
    body = _LEADING_MEM_CITES_STRIP_RE.sub("", str(answer_text or "").strip()).strip()
    return len(body.split()) if body else 0


def is_compound_or_multisymbol_answer_body(
    answer_text: str,
    copied_symbols: Sequence[str] = (),
    *,
    skip_conjunction_and: bool = True,
) -> bool:
    """Batch 10 (`#1187`/`#1237` P0-4): True when post-citation body contains compound/list
    punctuation (`,`, `;`, `[`, `]`), conjunction `'and'` (when `skip_conjunction_and=True`),
    or `>= 2` distinct copied symbols.
    """
    body = _LEADING_MEM_CITES_STRIP_RE.sub("", str(answer_text or "")).strip()
    if not body:
        return False
    if any(ch in body for ch in _COMPOUND_PUNCT_CHARS):
        return True
    if bool(skip_conjunction_and) and _COMPOUND_AND_RE.search(body):
        return True
    return len({str(s) for s in (copied_symbols or ()) if str(s)}) >= 2


def resolve_concise_prose_word_cutoffs(args: Any) -> Tuple[int, int]:
    """Batch 10 (`#1237` P0-4): Resolve independent `(onset_max_body_words, direct_eos_max_body_words)`
    cutoffs (defaults `4` and `8` for Qwen4 Q1B), honoring legacy `--concise-prose-max-body-words`
    as a fallback alias only for whichever cutoff was not explicitly set.
    """
    fallback = getattr(args, "concise_prose_max_body_words", None)
    onset_raw = getattr(args, "concise_prose_onset_max_body_words", None)
    direct_raw = getattr(args, "concise_prose_direct_eos_max_body_words", None)
    onset_max = int(onset_raw) if onset_raw is not None else (int(fallback) if fallback is not None else 4)
    direct_max = int(direct_raw) if direct_raw is not None else (int(fallback) if fallback is not None else 8)
    if onset_max < 1:
        raise ValueError(f"--concise-prose-onset-max-body-words must be >= 1 (got {onset_max!r})")
    if direct_max < 1:
        raise ValueError(f"--concise-prose-direct-eos-max-body-words must be >= 1 (got {direct_max!r})")
    return onset_max, direct_max


def validate_hybrid_base_kl_args(
    *,
    base_kl_anchor_weight: float,
    base_kl_temp: float = 1.0,
    empty_anchor_base_teacher: bool = False,
) -> None:
    """Batch 10 (`#1237` P0-3): Fail closed if `--empty-anchor-base-teacher` is set while
    `--base-kl-anchor-weight <= 0` (preventing a silent no-op flag).
    """
    w = float(base_kl_anchor_weight)
    t = float(base_kl_temp)
    if not math.isfinite(w) or w < 0.0:
        raise ValueError(f"--base-kl-anchor-weight must be finite >= 0 (got {base_kl_anchor_weight!r})")
    if not math.isfinite(t) or t <= 0.0:
        raise ValueError(f"--base-kl-temp must be finite > 0 (got {base_kl_temp!r})")
    if bool(empty_anchor_base_teacher) and w <= 0.0:
        raise ValueError(
            "--empty-anchor-base-teacher requires --base-kl-anchor-weight > 0 "
            "(refusing silent no-op)"
        )


def _resolve_record_is_abstain(rec: Dict[str, Any], ans_txt: str) -> bool:
    """Batch 10 (`#1240`/`#1242`): Honor explicit `abstain` / `is_abstain` booleans on a record
    before falling back to text-regex abstention detection (prevents flipping `abstain=False` rows).
    """
    if "abstain" in rec and rec["abstain"] is not None:
        return bool(rec["abstain"])
    if "is_abstain" in rec and rec["is_abstain"] is not None:
        return bool(rec["is_abstain"])
    return bool(_HYBRID_ABSTAIN_ANSWER_RE.match(str(ans_txt or "")))


def build_empty_memory_anchor_record(rec: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Batch 10 (`#1237` P0-3): Build a memory-stripped (empty-memory) view of a non-abstain SFT
    record for `--empty-anchor-base-teacher` KL anchoring (`KL(base(empty) || student(empty))`).
    Strips `<mem_query>...</mem_query>`, `<mem_result>...</mem_result>`, `<mem_noop/>`, and leading
    `[mem:ID]` citations from the assistant answer so neither base nor student sees retrieved memory.
    """
    ans_clean = _LEADING_MEM_CITES_STRIP_RE.sub("", _extract_record_final_answer_text(rec)).strip()
    if not ans_clean:
        return None
    if "messages" in rec and isinstance(rec["messages"], list):
        kept_msgs: List[Dict[str, Any]] = []
        for m in rec["messages"]:
            if not isinstance(m, dict):
                continue
            role = str(m.get("role", "")).strip().lower()
            if role in ("system", "user"):
                content = re.sub(
                    r"<mem_result\b[^>]*>.*?</mem_result>", "", str(m.get("content") or ""), flags=re.S | re.I
                ).strip()
                kept_msgs.append({"role": role, "content": content})
        if not any(m["role"] == "user" and m["content"] for m in kept_msgs):
            return None
        kept_msgs.append({"role": "assistant", "content": ans_clean})
        return {"messages": kept_msgs}
    if "prompt" in rec:
        prompt_clean = re.sub(
            r"<mem_result\b[^>]*>.*?</mem_result>", "", str(rec.get("prompt") or ""), flags=re.S | re.I
        ).strip()
        if not prompt_clean:
            return None
        return {"prompt": prompt_clean, "completion": ans_clean}
    return None


def mask_abstain_rows_for_base_kl(
    labels: Any,
    is_abstain_flags: Sequence[bool],
    *,
    ignore_index: int = -100,
) -> Any:
    """Batch 10 (`#1239` Extra #1): Return a copy of `labels` with all `is_abstain=True` rows
    masked to `ignore_index` (`-100`) so frozen-base KL never fights abstention calibration.
    """
    if hasattr(labels, "clone"):
        masked = labels.clone()
        for idx, is_abs in enumerate(is_abstain_flags):
            if bool(is_abs):
                masked[idx, :] = int(ignore_index)
        return masked
    # Pure-Python / mini-torch fallback for CPU tests
    rows = []
    for row, is_abs in zip(labels.data, is_abstain_flags):
        rows.append([int(ignore_index)] * len(row) if bool(is_abs) else list(row))
    return type(labels)(rows)


def _combined_event_unlikelihood_from_logits_1d(
    z_1d: Any,
    banned_ids: Sequence[int],
    torch_mod: Any,
) -> Optional[Any]:
    """Batch 10 (`#1237` P0-5): Exact numerically stable combined-event unlikelihood
    `-log(1 - sum_{i in S} p_i)` computed in FP32 as `logsumexp(z) - logsumexp(z_{not in S})`.
    Never hits a flat-gradient clamp cliff and is strictly invariant to inactive aliases in `S`.
    """
    z = z_1d.float()
    vocab = int(z.numel())
    valid = sorted({int(t) for t in banned_ids if 0 <= int(t) < vocab})
    if not valid or len(valid) >= vocab:
        return None
    idx = torch_mod.tensor(valid, dtype=torch_mod.long, device=z.device)
    ban_mask = torch_mod.zeros(vocab, dtype=torch_mod.bool, device=z.device)
    ban_mask.scatter_(0, idx, True)
    lse_all = torch_mod.logsumexp(z, dim=0)
    lse_non = torch_mod.logsumexp(z.masked_fill(ban_mask, float("-inf")), dim=0)
    return torch_mod.clamp(lse_all - lse_non, min=0.0)


def is_pure_numeral_or_bracket_body(answer_text: str) -> bool:
    """Batch 10 (`#1187`, parity with `07d582e`): True when post-citation body matches
    `^\\[?\\d[\\d,\\s\\]]*\\]?$`, preventing onset CE from reinforcing `digit -> ]`.
    """
    body = _LEADING_MEM_CITES_STRIP_RE.sub("", str(answer_text or "")).strip()
    if not body:
        return False
    return bool(_PURE_NUMERAL_OR_BRACKET_RE.fullmatch(body))


def should_apply_hybrid_concise_onset(
    *,
    concise_prose_onset_weight: float,
    is_abstain: bool,
    source: str,
    gold_body_words: int,
    max_body_words: int = 4,
    answer_text: str = "",
) -> bool:
    """Eligibility gate for hybrid `--concise-prose-onset-weight` (default `max_body_words=4`,
    strictly prose sources, skips pure-numeral/bracket bodies).
    """
    if float(concise_prose_onset_weight) <= 0.0 or bool(is_abstain):
        return False
    if str(source or "").strip() not in CONCISE_PROSE_LOSS_SOURCES:
        return False
    if not (1 <= int(gold_body_words) <= max(1, int(max_body_words))):
        return False
    if is_pure_numeral_or_bracket_body(answer_text):
        return False
    return True


def should_apply_hybrid_concise_direct_eos(
    *,
    concise_prose_direct_eos_weight: float,
    is_abstain: bool,
    source: str,
    gold_body_words: int,
    max_body_words: int = 8,
    answer_text: str = "",
    copied_symbols: Sequence[str] = (),
    skip_conjunction_and: bool = True,
) -> bool:
    """Eligibility gate for hybrid `--concise-prose-direct-eos-weight` (default `max_body_words=8`,
    strictly prose sources, skips compound/list/multi-symbol answers).
    """
    if float(concise_prose_direct_eos_weight) <= 0.0 or bool(is_abstain):
        return False
    if str(source or "").strip() not in CONCISE_PROSE_LOSS_SOURCES:
        return False
    if not (1 <= int(gold_body_words) <= max(1, int(max_body_words))):
        return False
    if is_compound_or_multisymbol_answer_body(
        answer_text, copied_symbols, skip_conjunction_and=skip_conjunction_and
    ):
        return False
    return True


def should_apply_hybrid_long_ans_anti_eos(
    *,
    long_ans_anti_eos_weight: float,
    is_abstain: bool,
    gold_body_words: int,
    min_words: int = 9,
) -> bool:
    """Eligibility gate for hybrid `--long-ans-anti-eos-weight` (default `min_words=9`)."""
    if float(long_ans_anti_eos_weight) <= 0.0 or bool(is_abstain):
        return False
    return int(gold_body_words) >= max(1, int(min_words))


def compute_hybrid_anti_fa_brier_loss(
    logits: Any,
    ans_start_idx: int,
    *,
    is_abstain: bool,
    refusal_token_ids: Sequence[int],
    canonical_abstain_token_ids: Optional[Sequence[int]] = None,
    gold_first_token_id: Optional[int] = None,
    post_cite_tok_idx: Optional[int] = None,
    post_cite_refusal_token_ids: Optional[Sequence[int]] = None,
    post_cite_gold_token_id: Optional[int] = None,
    post_cite_weight: float = 0.5,
    skip_on_positive_token_collision: bool = True,
    torch_mod: Any = None,
) -> Tuple[Optional[Any], Optional[float], Dict[str, float]]:
    """Batch 10 (`#1187`/`#1209`/`#1210`): Hybrid Anti-FA Hard-Positive + True-Abstain Brier loss.

    - On answerable rows (`is_abstain=False`, `y=0.0`): computes `p_refuse` over `refusal_token_ids`
      at `pos0 = ans_start_idx - 1` (and `post_cite_pos = post_cite_tok_idx - 1` when a leading
      `[mem:ID]` citation prefix is present) and applies a **weighted average** normalized strictly
      into `[0, 1]` (exact `1x` per-row scale matching `y=1`, preventing `2x` double-penalty on
      cited rows!). Skips any position whose gold token collides with the refusal set.
    - On abstention rows (`is_abstain=True`, `y=1.0`): computes `p_abstain` over
      `canonical_abstain_token_ids` (defaulting to `refusal_token_ids`) at `pos0` and applies
      `(p_abstain - 1.0)^2`, skipping if `gold_first_token_id` lies outside the canonical set.
      On `<= 4%` abstain mixes, pass `--abstain-brier-weight >= 6-8x --hard-pos-brier-weight`
      for balanced class pressure.
    """
    if torch_mod is None:
        import torch as torch_mod  # type: ignore[no-redef]

    seq_len = int(logits.shape[1])
    vocab_size = int(logits.shape[2])
    pos0 = int(ans_start_idx) - 1
    if pos0 < 0 or pos0 >= seq_len:
        return None, None, {"skipped": 1.0, "reason_oob": 1.0}

    def _clean_ids(raw_ids: Sequence[int]) -> Tuple[List[int], set[int]]:
        out: List[int] = []
        seen: set[int] = set()
        for tid_raw in raw_ids:
            tid = int(tid_raw)
            if 0 <= tid < vocab_size and tid not in seen:
                seen.add(tid)
                out.append(tid)
        return out, seen

    target_raw = (
        canonical_abstain_token_ids
        if (bool(is_abstain) and canonical_abstain_token_ids is not None)
        else refusal_token_ids
    )
    u_ids, s_ids = _clean_ids(target_raw)
    if not u_ids:
        return None, None, {"skipped": 1.0, "reason_empty_ids": 1.0}

    y_f = 1.0 if bool(is_abstain) else 0.0

    def _prob_mass(pos: int, id_list: Sequence[int]) -> Any:
        z = logits[0, pos, :].float()
        idx_t = torch_mod.tensor(list(id_list), dtype=torch_mod.long, device=z.device)
        log_p = torch_mod.logsumexp(z.index_select(0, idx_t), dim=0) - torch_mod.logsumexp(z, dim=0)
        return torch_mod.exp(log_p.clamp_max(0.0))

    if bool(is_abstain):
        if gold_first_token_id is not None and int(gold_first_token_id) not in s_ids:
            return None, None, {"skipped": 1.0, "skipped_abstain_opening_mismatch": 1.0}
        p_abs = _prob_mass(pos0, u_ids)
        loss = (p_abs - 1.0) * (p_abs - 1.0)
        loss_f = float(loss.detach().item())
        if not math.isfinite(loss_f):
            return None, None, {"skipped": 1.0}
        return loss, loss_f, {
            "skipped": 0.0,
            "y_abstain": 1.0,
            "p_abstain": float(p_abs.detach().item()),
            "brier": loss_f,
            "post_cite_applied": 0.0,
        }

    # Answerable (`y = 0.0`): suppress refusal probability at pos0 and (when present) post-cite body onset,
    # normalized by total position weight so every positive row stays strictly in [0, 1] (`#1209`/`#1210` P1)!
    loss_terms: List[Tuple[float, Any]] = []
    p0_val = 0.0
    pos0_applied = 0.0
    pos0_collided = bool(
        skip_on_positive_token_collision
        and gold_first_token_id is not None
        and int(gold_first_token_id) in s_ids
    )
    if not pos0_collided:
        p0 = _prob_mass(pos0, u_ids)
        loss_terms.append((1.0, p0 * p0))
        p0_val = float(p0.detach().item())
        pos0_applied = 1.0

    pc_applied = 0.0
    p_pc_val = 0.0
    pc_w = float(post_cite_weight)
    if (
        pc_w > 0.0
        and post_cite_tok_idx is not None
        and int(post_cite_tok_idx) > int(ans_start_idx)
    ):
        pc_pos = int(post_cite_tok_idx) - 1
        if 0 <= pc_pos < seq_len:
            pc_ids, pc_seen = _clean_ids(
                post_cite_refusal_token_ids
                if post_cite_refusal_token_ids is not None
                else refusal_token_ids
            )
            pc_collided = bool(
                skip_on_positive_token_collision
                and post_cite_gold_token_id is not None
                and int(post_cite_gold_token_id) in pc_seen
            )
            if pc_ids and not pc_collided:
                p_pc = _prob_mass(pc_pos, pc_ids)
                loss_terms.append((pc_w, p_pc * p_pc))
                p_pc_val = float(p_pc.detach().item())
                pc_applied = 1.0

    if not loss_terms:
        return None, None, {
            "skipped": 1.0,
            "skipped_token_collision": 1.0,
            "y_abstain": y_f,
        }
    w_sum = sum(w for w, _ in loss_terms)
    total_brier = loss_terms[0][0] * loss_terms[0][1]
    for w_i, t_i in loss_terms[1:]:
        total_brier = total_brier + w_i * t_i
    total_brier = total_brier / float(w_sum)
    loss_f = float(total_brier.detach().item())
    if not math.isfinite(loss_f):
        return None, None, {"skipped": 1.0}
    return total_brier, loss_f, {
        "skipped": 0.0,
        "y_abstain": 0.0,
        "p_refuse": p0_val,
        "p_refuse_post_cite": p_pc_val,
        "pos0_applied": pos0_applied,
        "post_cite_applied": pc_applied,
        "brier": loss_f,
    }


def compute_hybrid_anti_refusal_ul_loss(
    logits: Any,
    ans_start_idx: int,
    *,
    refusal_token_ids: Sequence[int],
    gold_first_token_id: Optional[int] = None,
    post_cite_tok_idx: Optional[int] = None,
    post_cite_refusal_token_ids: Optional[Sequence[int]] = None,
    post_cite_gold_token_id: Optional[int] = None,
    post_cite_weight: float = 0.5,
    torch_mod: Any = None,
) -> Tuple[Optional[Any], Optional[float], Dict[str, float]]:
    """Batch 10 (`#1189`/`#1190`/`#1210`): T1 Anti-Refusal Unlikelihood `-log(clamp(1 - p_tok, min=1e-6))`
    on answerable rows at answer onset `pos0 = ans_start_idx - 1` and (when leading `[mem:ID]` is
    present) post-citation body onset `post_cite_tok_idx - 1`, weighted-average normalized across
    active positions so cited rows do not get 2x weight. Strictly excludes the gold target token.
    """
    if torch_mod is None:
        import torch as torch_mod  # type: ignore[no-redef]

    seq_len = int(logits.shape[1])
    vocab_size = int(logits.shape[2])
    pos0 = int(ans_start_idx) - 1
    if pos0 < 0 or pos0 >= seq_len:
        return None, None, {"skipped": 1.0}

    def _ul_at(pos: int, raw_ids: Sequence[int], forbid_gold: Optional[int]) -> Optional[Any]:
        valid = sorted(
            {
                int(t)
                for t in raw_ids
                if 0 <= int(t) < vocab_size and (forbid_gold is None or int(t) != int(forbid_gold))
            }
        )
        if not valid:
            return None
        return _combined_event_unlikelihood_from_logits_1d(
            logits[0, pos, :], valid, torch_mod
        )

    terms: List[Tuple[float, Any]] = []
    pos0_applied = 0.0
    ul0 = _ul_at(pos0, refusal_token_ids, gold_first_token_id)
    if ul0 is not None:
        terms.append((1.0, ul0))
        pos0_applied = 1.0

    pc_applied = 0.0
    pc_w = float(post_cite_weight)
    if pc_w > 0.0 and post_cite_tok_idx is not None and int(post_cite_tok_idx) > int(ans_start_idx):
        pc_pos = int(post_cite_tok_idx) - 1
        if 0 <= pc_pos < seq_len:
            pc_src = (
                post_cite_refusal_token_ids
                if post_cite_refusal_token_ids is not None
                else refusal_token_ids
            )
            ul_pc = _ul_at(pc_pos, pc_src, post_cite_gold_token_id)
            if ul_pc is not None:
                terms.append((pc_w, ul_pc))
                pc_applied = 1.0

    if not terms:
        return None, None, {"skipped": 1.0}
    w_sum = sum(w for w, _ in terms)
    total = terms[0][0] * terms[0][1]
    for w_i, t_i in terms[1:]:
        total = total + w_i * t_i
    total = total / float(w_sum)
    val = float(total.detach().item())
    if not math.isfinite(val):
        return None, None, {"skipped": 1.0}
    return total, val, {
        "skipped": 0.0,
        "pos0_applied": pos0_applied,
        "post_cite_applied": pc_applied,
        "ul": val,
    }


def compute_hybrid_base_kl_loss(
    student_logits: Any,
    base_logits: Any,
    labels: Any,
    *,
    temp: float = 1.0,
    torch_mod: Any = None,
) -> Tuple[Optional[Any], Optional[float]]:
    """Batch 10 (`#1190`): Selected-row FP32 KL(base || student) * T^2 on active supervised
    positions (`labels[:, 1:] != -100`) to protect general capability (`gencap`) without
    allocating full `[B, T, V]` FP32 tensors on large-vocab hybrid models like Qwen4.
    """
    if torch_mod is None:
        import torch as torch_mod  # type: ignore[no-redef]
    t_f = float(temp)
    if not math.isfinite(t_f) or t_f <= 0.0:
        raise ValueError(f"temp must be finite > 0 (got {temp!r})")
    shift_s = student_logits[:, :-1, :]
    shift_b = base_logits[:, :-1, :]
    shift_l = labels[:, 1:]
    valid = shift_l != -100
    if not bool(valid.any()):
        return None, None
    sel_s = shift_s[valid].float() / t_f
    sel_b = shift_b[valid].detach().float() / t_f
    log_p_s = torch_mod.nn.functional.log_softmax(sel_s, dim=-1)
    p_b = torch_mod.nn.functional.softmax(sel_b, dim=-1)
    log_p_b = torch_mod.nn.functional.log_softmax(sel_b, dim=-1)
    kl = (p_b * (log_p_b - log_p_s)).sum(dim=-1).mean() * (t_f * t_f)
    val = float(kl.detach().item())
    if not math.isfinite(val):
        return None, None
    return kl, val


def compute_hybrid_abstain_token2_margin_loss(
    logits: Any,
    ans_start_idx: int,
    input_ids: Sequence[int],
    *,
    answer_text: str,
    cannot_token_id: Optional[int],
    do_token_id: Optional[int],
    gamma: float = 1.0,
    torch_mod: Any = None,
) -> Tuple[Optional[Any], Optional[float], Dict[str, float]]:
    """2nd-token canonical abstention margin `softplus(gamma - (z_cannot - z_do))` after `'I'`."""
    if torch_mod is None:
        import torch as torch_mod  # type: ignore[no-redef]
    if cannot_token_id is None or do_token_id is None or int(cannot_token_id) == int(do_token_id):
        return None, None, {"skipped": 1.0}
    if not str(answer_text or "").lstrip().lower().startswith("i cannot"):
        return None, None, {"skipped": 1.0}
    pos1 = int(ans_start_idx)  # predicts input_ids[ans_start_idx + 1]
    if pos1 < 0 or pos1 >= int(logits.shape[1]) or (pos1 + 1) >= len(input_ids):
        return None, None, {"skipped": 1.0}
    if int(input_ids[pos1 + 1]) != int(cannot_token_id):
        return None, None, {"skipped": 1.0}
    vocab_size = int(logits.shape[-1])
    c_id, d_id = int(cannot_token_id), int(do_token_id)
    if not (0 <= c_id < vocab_size and 0 <= d_id < vocab_size):
        return None, None, {"skipped": 1.0}
    z = logits[0, pos1, :].float()
    margin = z[c_id] - z[d_id]
    loss = torch_mod.nn.functional.softplus(float(gamma) - margin)
    loss_f = float(loss.detach().item())
    if not math.isfinite(loss_f):
        return None, None, {"skipped": 1.0}
    return loss, loss_f, {"skipped": 0.0, "margin": float(margin.detach().item())}


def compute_hybrid_concise_onset_ce_loss(
    logits: Any,
    input_ids: Sequence[int],
    labels: Sequence[int],
    onset_start_idx: int,
    *,
    eos_token_ids: Sequence[int] = (),
    n_onset_tokens: int = 2,
    torch_mod: Any = None,
) -> Tuple[Optional[Any], Optional[float], Dict[str, float]]:
    """Extra CE on the first `n_onset_tokens` factual body tokens of a scoped concise prose answer."""
    if torch_mod is None:
        import torch as torch_mod  # type: ignore[no-redef]
    if int(n_onset_tokens) <= 0:
        return None, None, {"skipped": 1.0}
    eos_set = {int(e) for e in eos_token_ids if isinstance(e, int) and e >= 0}
    seq_len = int(logits.shape[1])
    pred_positions: List[int] = []
    target_ids: List[int] = []
    for k in range(int(n_onset_tokens)):
        tgt_idx = int(onset_start_idx) + k
        pred_pos = tgt_idx - 1
        if pred_pos < 0 or pred_pos >= seq_len or tgt_idx >= len(input_ids) or tgt_idx >= len(labels):
            break
        if int(labels[tgt_idx]) == -100:
            break
        tid = int(input_ids[tgt_idx])
        if tid in eos_set:
            break
        pred_positions.append(pred_pos)
        target_ids.append(tid)
    if not pred_positions:
        return None, None, {"skipped": 1.0, "n_tokens": 0.0}
    sel_logits = logits[0, pred_positions[0] : pred_positions[-1] + 1, :].float()
    tgt_t = torch_mod.tensor(target_ids, dtype=torch_mod.long, device=sel_logits.device)
    loss = torch_mod.nn.functional.cross_entropy(sel_logits, tgt_t, reduction="mean")
    loss_f = float(loss.detach().item())
    if not math.isfinite(loss_f):
        return None, None, {"skipped": 1.0}
    return loss, loss_f, {"skipped": 0.0, "n_tokens": float(len(pred_positions))}


def compute_hybrid_direct_eos_margin_loss(
    logits: Any,
    eos_pred_pos: int,
    eos_token_ids: Sequence[int],
    *,
    should_stop: bool = True,
    gamma: float = 1.0,
    torch_mod: Any = None,
) -> Tuple[Optional[Any], Optional[float]]:
    """Direct stop-vs-continue log-odds margin `softplus(gamma -/+ (LSE_eos - LSE_non_eos))`."""
    if torch_mod is None:
        import torch as torch_mod  # type: ignore[no-redef]
    seq_len = int(logits.shape[1])
    if int(eos_pred_pos) < 0 or int(eos_pred_pos) >= seq_len or not eos_token_ids:
        return None, None
    z = logits[0, int(eos_pred_pos), :].float()
    vocab = int(z.numel())
    valid_eos = sorted({int(e) for e in eos_token_ids if 0 <= int(e) < vocab})
    if not valid_eos or len(valid_eos) >= vocab:
        return None, None
    eos_idx = torch_mod.tensor(valid_eos, dtype=torch_mod.long, device=z.device)
    lse_eos = torch_mod.logsumexp(z.index_select(0, eos_idx), dim=0)
    eos_mask = torch_mod.zeros(vocab, dtype=torch_mod.bool, device=z.device)
    eos_mask.scatter_(0, eos_idx, True)
    z_non = z.masked_fill(eos_mask, float("-inf"))
    lse_non = torch_mod.logsumexp(z_non, dim=0)
    margin = lse_eos - lse_non
    arg = (float(gamma) - margin) if should_stop else (float(gamma) + margin)
    loss = torch_mod.nn.functional.softplus(arg)
    val = float(loss.detach().item())
    if not math.isfinite(val):
        return None, None
    return loss, val


def compute_hybrid_long_ans_anti_eos_loss(
    logits: Any,
    ans_start_idx: int,
    eos_pred_pos: int,
    labels: Sequence[int],
    eos_token_ids: Sequence[int],
    *,
    max_positions: int = 8,
    torch_mod: Any = None,
) -> Tuple[Optional[Any], Optional[float]]:
    """Interior combined-event FP32 EOS unlikelihood `logsumexp(z) - logsumexp(z_non_eos)`
    on long answers (`>= min_words`; `#1237` P0-5).
    """
    if torch_mod is None:
        import torch as torch_mod  # type: ignore[no-redef]
    m = int(max_positions)
    if m <= 0:
        return None, None
    seq_len = int(logits.shape[1])
    vocab = int(logits.shape[2])
    valid_eos = sorted({int(e) for e in eos_token_ids if 0 <= int(e) < vocab})
    if not valid_eos or len(valid_eos) >= vocab:
        return None, None
    eos_set = set(valid_eos)
    # Candidate prediction positions strictly inside the factual answer body (before final EOS pred pos)
    cand_pos = [
        p
        for p in range(max(0, int(ans_start_idx)), min(int(eos_pred_pos), seq_len))
        if (p + 1) < len(labels) and int(labels[p + 1]) != -100 and int(labels[p + 1]) not in eos_set
    ]
    if not cand_pos:
        return None, None
    if len(cand_pos) > m:
        if m == 1:
            pos_list = [cand_pos[len(cand_pos) // 2]]
        else:
            n_c = len(cand_pos)
            pos_list = [cand_pos[int(round(i * (n_c - 1) / float(m - 1)))] for i in range(m)]
    else:
        pos_list = cand_pos
    terms: List[Any] = []
    for p in pos_list:
        t_ul = _combined_event_unlikelihood_from_logits_1d(logits[0, p, :], valid_eos, torch_mod)
        if t_ul is not None:
            terms.append(t_ul)
    if not terms:
        return None, None
    ul = torch_mod.stack(terms).mean()
    val = float(ul.detach().item())
    if not math.isfinite(val):
        return None, None
    return ul, val


def compute_hybrid_anti_bare_cite_eos_loss(
    logits: Any,
    eos_token_ids: Sequence[int],
    *,
    post_cite_tok_idx: Optional[int] = None,
    cite_close_pred_positions: Optional[Sequence[int]] = None,
    input_ids: Optional[Sequence[int]] = None,
    labels: Optional[Sequence[int]] = None,
    torch_mod: Any = None,
) -> Tuple[Optional[Any], Optional[float], Dict[str, float]]:
    """Batch 10 (`#1215`/`#1216`/`#1237` P0-5): Port of Bolt's `--anti-bare-cite-eos-weight`
    using exact FP32 combined-event unlikelihood `logsumexp(z) - logsumexp(z_non_eos)` at the
    closing `]` of leading `[mem:ID]` citation(s) whenever non-EOS answer text follows,
    preventing bare-cite EOS collapse (`"[mem:1]<eos>"` / `"[mem:62822]<eos>"`).

    Never penalizes EOS at any position whose gold next token is itself in `eos_token_ids` or
    masked (`labels[pos + 1] == -100`).
    """
    if torch_mod is None:
        import torch as torch_mod  # type: ignore[no-redef]
    seq_len = int(logits.shape[1])
    vocab = int(logits.shape[2])
    valid_eos = sorted({int(e) for e in eos_token_ids if 0 <= int(e) < vocab})
    if not valid_eos or len(valid_eos) >= vocab:
        return None, None, {"skipped": 1.0, "n_positions": 0.0}
    eos_set = set(valid_eos)

    if cite_close_pred_positions is not None:
        raw_pos = sorted({int(p) for p in cite_close_pred_positions})
    elif post_cite_tok_idx is not None:
        raw_pos = [int(post_cite_tok_idx) - 1]
    else:
        return None, None, {"skipped": 1.0, "n_positions": 0.0}

    active_pos: List[int] = []
    for p in raw_pos:
        if p < 0 or p >= seq_len:
            continue
        if labels is not None:
            if (p + 1) >= len(labels) or int(labels[p + 1]) == -100:
                continue
        if input_ids is not None:
            if (p + 1) >= len(input_ids) or int(input_ids[p + 1]) in eos_set:
                continue
        active_pos.append(p)
    if not active_pos:
        return None, None, {"skipped": 1.0, "n_positions": 0.0}

    terms: List[Any] = []
    p_eos_sum_acc = 0.0
    for p in active_pos:
        t_ul = _combined_event_unlikelihood_from_logits_1d(logits[0, p, :], valid_eos, torch_mod)
        if t_ul is None:
            continue
        terms.append(t_ul)
        ul_f = float(t_ul.detach().item())
        p_eos_sum_acc += max(0.0, min(1.0, 1.0 - math.exp(-max(0.0, ul_f))))
    if not terms:
        return None, None, {"skipped": 1.0, "n_positions": 0.0}
    ul = torch_mod.stack(terms).mean()
    val = float(ul.detach().item())
    if not math.isfinite(val):
        return None, None, {"skipped": 1.0, "n_positions": 0.0}
    return ul, val, {
        "skipped": 0.0,
        "n_positions": float(len(terms)),
        "mean_p_eos": p_eos_sum_acc / float(len(terms)),
        "ul": val,
    }


def find_leading_cite_close_pred_positions(
    text: str,
    prompt_end_char: int,
    labels: Sequence[int],
    offsets: Sequence[Tuple[int, int]],
    *,
    post_cite_tok_idx: Optional[int] = None,
    ignore_index: int = -100,
) -> List[int]:
    """Return sorted token indices covering the closing `]` of each leading `[mem:ID]` citation
    (including conjunction/comma-separated chains like `"[mem:1] and [mem:5] Paris"`,
    `"[mem:1], [mem:5] Oslo"`, `"[mem:1] & [mem:5] Paris"`, plus `post_cite_tok_idx - 1` when
    separated by whitespace) when non-empty body text follows (`#1215`/`#1216`/`#1237` P0-2).
    Returns `[]` on trailing citations.
    """
    if post_cite_tok_idx is None:
        return []
    mem_spans = find_mem_result_char_spans(text)
    char_start = int(prompt_end_char)
    if mem_spans:
        char_start = max(char_start, int(mem_spans[-1][1]))
    while char_start < len(text) and text[char_start] in " \t\r\n":
        char_start += 1
    if char_start >= len(text):
        return []

    close_chars: List[int] = []
    pos_char = char_start
    first = True
    while pos_char < len(text):
        pat = (
            r"\s*\[mem:(\d+)\]"
            if first
            else r"(?:\s*(?:,\s*and\b|,|&|\band\b)\s*|\s+)\[mem:(\d+)\]"
        )
        m = re.match(pat, text[pos_char:], re.IGNORECASE)
        if m is None:
            break
        close_chars.append(pos_char + m.end() - 1)
        pos_char += m.end()
        first = False
    if not close_chars:
        return []

    out: List[int] = []
    seen: set[int] = set()
    pc_lim = int(post_cite_tok_idx)
    for c_ch in close_chars:
        for idx, (t_start, t_end) in enumerate(offsets):
            if idx >= pc_lim:
                break
            if int(labels[idx]) == ignore_index:
                continue
            if t_start <= c_ch < t_end:
                if idx not in seen:
                    seen.add(idx)
                    out.append(idx)
                break
            if t_start > c_ch:
                break
    # Also include the token immediately preceding the first body token (handles standalone
    # whitespace token between `]` and body text).
    if pc_lim > 0 and (pc_lim - 1) not in seen and int(labels[pc_lim - 1]) != ignore_index:
        out.append(pc_lim - 1)
    return sorted(out)


def _extract_record_final_answer_text(rec: Dict[str, Any]) -> str:
    """Extract raw final assistant answer text (tail after last `</mem_result>`) for auxiliary gating."""
    raw_asst = ""
    if "messages" in rec and isinstance(rec["messages"], list):
        for m in reversed(rec["messages"]):
            if isinstance(m, dict) and str(m.get("role", "")).lower() == "assistant":
                raw_asst = str(m.get("content") or "")
                break
    elif "completion" in rec or "response" in rec or "target" in rec or "answer" in rec:
        raw_asst = str(
            rec.get("completion")
            or rec.get("response")
            or rec.get("target")
            or rec.get("answer")
            or ""
        )
    if not raw_asst:
        return ""
    m_last = None
    for m_end in re.finditer(r"</mem_result>", raw_asst, re.IGNORECASE):
        m_last = m_end
    tail = raw_asst[m_last.end() :] if m_last is not None else raw_asst
    tail = re.sub(r"<mem_noop\s*/?>", "", tail, flags=re.IGNORECASE).strip()
    return tail


def _resolve_answer_span_token_indices(
    text: str,
    prompt_end_char: int,
    labels: Sequence[int],
    offsets: Sequence[Tuple[int, int]],
    *,
    ignore_index: int = -100,
) -> Tuple[Optional[int], Optional[int], Optional[int]]:
    """Return `(ans_start_idx, post_cite_tok_idx, ans_end_idx)` for the final supervised answer span."""
    mem_spans = find_mem_result_char_spans(text)
    char_start = int(prompt_end_char)
    if mem_spans:
        char_start = max(char_start, int(mem_spans[-1][1]))
    while char_start < len(text) and text[char_start] in " \t\r\n":
        char_start += 1

    ans_start_idx: Optional[int] = None
    ans_end_idx: Optional[int] = None
    for idx, (t_start, t_end) in enumerate(offsets):
        if labels[idx] == ignore_index:
            continue
        if t_end > char_start:
            if ans_start_idx is None:
                ans_start_idx = idx
            ans_end_idx = idx

    post_cite_tok_idx: Optional[int] = None
    if ans_start_idx is not None and char_start < len(text):
        m_cite = _LEADING_MEM_CITES_STRIP_RE.match(text[char_start:])
        if m_cite is not None and m_cite.end() > 0:
            body_char_start = char_start + m_cite.end()
            for idx in range(ans_start_idx, len(offsets)):
                if labels[idx] == ignore_index:
                    continue
                if offsets[idx][1] > body_char_start:
                    post_cite_tok_idx = idx
                    break
    return ans_start_idx, post_cite_tok_idx, ans_end_idx


def _find_final_eos_pred_pos(
    input_ids: Sequence[int],
    labels: Sequence[int],
    ans_start_idx: Optional[int],
    ans_end_idx: Optional[int],
    eos_token_ids: Sequence[int],
) -> Optional[int]:
    """Find prediction index `eos_tgt_idx - 1` for the trailing EOS / turn-closer token."""
    if ans_start_idx is None or ans_end_idx is None or not eos_token_ids:
        return None
    eos_set = {int(e) for e in eos_token_ids}
    # Check up to 3 trailing supervised tokens (handles `<|im_end|>\n` / `<end_of_turn>\n`).
    lo = max(int(ans_start_idx) + 1, int(ans_end_idx) - 2)
    for idx in range(int(ans_end_idx), lo - 1, -1):
        if int(labels[idx]) != -100 and int(input_ids[idx]) in eos_set:
            return idx - 1
    return None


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
    validate_contract_system_prompt(
        family_contract,
        require_system_prompt=bool(getattr(args, "require_system_prompt", False)),
        context="train_approach1_lora",
    )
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
    hard_pos_brier_w = float(getattr(args, "hard_pos_brier_weight", 0.0) or 0.0)
    hard_pos_brier_pc_w = float(
        0.5 if getattr(args, "hard_pos_brier_post_cite_weight", None) is None else args.hard_pos_brier_post_cite_weight
    )
    hard_pos_anti_refusal_ul_w = float(getattr(args, "hard_pos_anti_refusal_ul_weight", 0.0) or 0.0)
    abstain_brier_w = float(getattr(args, "abstain_brier_weight", 0.0) or 0.0)
    abstain_tok2_w = float(getattr(args, "abstain_token2_margin_weight", 0.0) or 0.0)
    concise_onset_w = float(getattr(args, "concise_prose_onset_weight", 0.0) or 0.0)
    concise_direct_eos_w = float(getattr(args, "concise_prose_direct_eos_weight", 0.0) or 0.0)
    concise_direct_eos_gamma = float(getattr(args, "concise_prose_direct_eos_gamma", 1.0) or 1.0)
    concise_onset_max_body_words, concise_direct_eos_max_body_words = (
        resolve_concise_prose_word_cutoffs(args)
    )
    long_ans_anti_eos_w = float(getattr(args, "long_ans_anti_eos_weight", 0.0) or 0.0)
    long_ans_anti_eos_min_words = int(getattr(args, "long_ans_anti_eos_min_words", 9) or 9)
    anti_bare_cite_eos_w = float(getattr(args, "anti_bare_cite_eos_weight", 0.0) or 0.0)
    base_kl_anchor_w = float(getattr(args, "base_kl_anchor_weight", 0.0) or 0.0)
    base_kl_temp = float(getattr(args, "base_kl_temp", 1.0) or 1.0)
    empty_anchor_base_teacher = bool(getattr(args, "empty_anchor_base_teacher", False))
    validate_hybrid_base_kl_args(
        base_kl_anchor_weight=base_kl_anchor_w,
        base_kl_temp=base_kl_temp,
        empty_anchor_base_teacher=empty_anchor_base_teacher,
    )
    for w_name, w_val in (
        ("--hard-pos-brier-weight", hard_pos_brier_w),
        ("--hard-pos-brier-post-cite-weight", hard_pos_brier_pc_w),
        ("--hard-pos-anti-refusal-ul-weight", hard_pos_anti_refusal_ul_w),
        ("--abstain-brier-weight", abstain_brier_w),
        ("--abstain-token2-margin-weight", abstain_tok2_w),
        ("--concise-prose-onset-weight", concise_onset_w),
        ("--concise-prose-direct-eos-weight", concise_direct_eos_w),
        ("--long-ans-anti-eos-weight", long_ans_anti_eos_w),
        ("--anti-bare-cite-eos-weight", anti_bare_cite_eos_w),
    ):
        if not math.isfinite(w_val) or w_val < 0.0:
            raise ValueError(f"{w_name} must be finite >= 0 (got {w_val!r})")
    if long_ans_anti_eos_min_words < 1:
        raise ValueError(f"--long-ans-anti-eos-min-words must be >= 1 (got {long_ans_anti_eos_min_words!r})")

    any_aux_loss = (
        hard_pos_brier_w > 0.0
        or hard_pos_anti_refusal_ul_w > 0.0
        or abstain_brier_w > 0.0
        or abstain_tok2_w > 0.0
        or concise_onset_w > 0.0
        or concise_direct_eos_w > 0.0
        or long_ans_anti_eos_w > 0.0
        or anti_bare_cite_eos_w > 0.0
    )
    need_refusal_ids = hard_pos_brier_w > 0.0 or hard_pos_anti_refusal_ul_w > 0.0
    anti_refusal_include_access = bool(getattr(args, "anti_refusal_include_access_phrases", False))
    refusal_openings = resolve_hybrid_refusal_opening_strings(
        include_access_phrases=anti_refusal_include_access
    )
    hybrid_refusal_ids: List[int] = (
        resolve_hybrid_refusal_token_ids(
            tokenizer, opening_strings=refusal_openings, include_space_prefixed=False
        )
        if need_refusal_ids
        else []
    )
    hybrid_post_cite_refusal_ids: List[int] = (
        resolve_hybrid_refusal_token_ids(
            tokenizer, opening_strings=refusal_openings, include_space_prefixed=True
        )
        if need_refusal_ids
        else []
    )
    hybrid_access_refusal_prefixes: List[List[int]] = (
        build_hybrid_access_refusal_prefix_id_lists(tokenizer)
        if (hard_pos_anti_refusal_ul_w > 0.0 and anti_refusal_include_access)
        else []
    )
    hybrid_canon_abstain_ids: List[int] = (
        resolve_hybrid_refusal_token_ids(
            tokenizer,
            opening_strings=HYBRID_CANONICAL_ABSTAIN_OPENINGS,
            include_space_prefixed=False,
        )
        if abstain_brier_w > 0.0
        else []
    )
    hybrid_tok2_cannot_id, hybrid_tok2_do_id = (
        resolve_hybrid_abstain_token2_pair(tokenizer) if abstain_tok2_w > 0.0 else (None, None)
    )
    if abstain_tok2_w > 0.0 and (hybrid_tok2_cannot_id is None or hybrid_tok2_do_id is None):
        raise ValueError(
            "--abstain-token2-margin-weight > 0 failed to resolve distinct 'I cannot' vs 'I do' 2nd-token IDs"
        )
    hybrid_eos_ids: List[int] = (
        resolve_hybrid_eos_token_ids(
            tokenizer, family_contract=family_contract, token_policy=token_policy
        )
        if (
            concise_onset_w > 0.0
            or concise_direct_eos_w > 0.0
            or long_ans_anti_eos_w > 0.0
            or anti_bare_cite_eos_w > 0.0
        )
        else []
    )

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
        rec_copied = list(rec.get("copied_symbols") or ())
        for _fs in (rec.get("fact_spans") or ()):
            _fs_s = str(_fs or "").strip()
            if _fs_s and _fs_s not in rec_copied:
                rec_copied.append(_fs_s)
        item, st = tokenize_and_mask_example(
            text=text,
            prompt_end_char=prompt_end,
            tokenizer=tokenizer,
            max_seq_len=cfg.max_seq_len,
            copied_symbols=rec_copied,
            symbol_loss_weight=sym_w,
            add_special_tokens=bool(token_policy["add_special_tokens"]),
        )
        if st.supervised_tokens == 0:
            continue
        ans_txt = _extract_record_final_answer_text(rec)
        item["source"] = str(rec.get("source") or rec.get("domain") or "").strip()
        item["answer_text"] = ans_txt
        item["gold_body_words"] = count_answer_body_words_without_leading_cites(ans_txt)
        item["copied_symbols"] = [str(s) for s in (rec.get("copied_symbols") or ()) if str(s)]
        item["is_abstain"] = _resolve_record_is_abstain(rec, ans_txt)
        if base_kl_anchor_w > 0.0 and empty_anchor_base_teacher and not item["is_abstain"]:
            empty_rec = build_empty_memory_anchor_record(rec)
            if empty_rec is not None:
                e_text, e_pe = render_sft_example(
                    empty_rec,
                    tokenizer=tokenizer,
                    enable_thinking=cfg.enable_thinking,
                    family=family,
                    reasoning_effort=(
                        family_contract.get("reasoning_effort")
                        if family_contract is not None
                        else preset.get("reasoning_effort")
                    ),
                )
                e_item, e_st = tokenize_and_mask_example(
                    text=e_text,
                    prompt_end_char=e_pe,
                    tokenizer=tokenizer,
                    max_seq_len=cfg.max_seq_len,
                    add_special_tokens=bool(token_policy["add_special_tokens"]),
                )
                if e_st.supervised_tokens > 0:
                    item["empty_anchor_item"] = {
                        "input_ids": e_item["input_ids"],
                        "attention_mask": e_item["attention_mask"],
                        "labels": e_item["labels"],
                    }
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
    aux_counts: Dict[str, int] = {
        "hard_pos_brier_applied": 0,
        "hard_pos_anti_refusal_ul_applied": 0,
        "abstain_brier_applied": 0,
        "abstain_tok2_applied": 0,
        "concise_onset_applied": 0,
        "concise_direct_eos_applied": 0,
        "long_ans_anti_eos_applied": 0,
        "anti_bare_cite_eos_applied": 0,
        "base_kl_anchor_applied": 0,
        "base_kl_anchor_skipped_abstain": 0,
    }
    t0 = time.time()
    model.train()

    def collate(batch_items: List[Dict[str, Any]]) -> Dict[str, Any]:
        max_len = max(len(x["input_ids"]) for x in batch_items)
        b_ids, b_mask, b_lbl, b_w = [], [], [], []
        b_meta: List[Dict[str, Any]] = []
        for x in batch_items:
            pad = max_len - len(x["input_ids"])
            b_ids.append(x["input_ids"] + [pad_id] * pad)
            b_mask.append(x["attention_mask"] + [0] * pad)
            b_lbl.append(x["labels"] + [-100] * pad)
            b_w.append(list(x.get("token_weights") or [1.0] * len(x["input_ids"])) + [0.0] * pad)
            b_meta.append(
                {
                    "input_ids": x["input_ids"],
                    "labels": x["labels"],
                    "ans_start_idx": x.get("ans_start_idx"),
                    "post_cite_tok_idx": x.get("post_cite_tok_idx"),
                    "ans_end_idx": x.get("ans_end_idx"),
                    "cite_close_pred_positions": x.get("cite_close_pred_positions") or (),
                    "source": x.get("source", ""),
                    "answer_text": x.get("answer_text", ""),
                    "gold_body_words": int(x.get("gold_body_words", 0)),
                    "copied_symbols": x.get("copied_symbols") or (),
                    "is_abstain": bool(x.get("is_abstain", False)),
                    "empty_anchor_item": x.get("empty_anchor_item"),
                }
            )
        return {
            "input_ids": torch.tensor(b_ids, dtype=torch.long, device=device),
            "attention_mask": torch.tensor(b_mask, dtype=torch.long, device=device),
            "labels": torch.tensor(b_lbl, dtype=torch.long, device=device),
            "token_weights": torch.tensor(b_w, dtype=torch.float32, device=device),
            "meta": b_meta,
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
            batch_meta = batch.pop("meta")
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
            if any_aux_loss and batch_meta:
                b_scale = 1.0 / float(max(1, len(batch_meta)))
                for b_i, bm in enumerate(batch_meta):
                    ans_s = bm["ans_start_idx"]
                    if ans_s is None:
                        continue
                    row_logits = logits[b_i : b_i + 1]
                    row_ids = bm["input_ids"]
                    row_lbl = bm["labels"]
                    is_abs_row = bool(bm["is_abstain"])
                    g_words = int(bm["gold_body_words"])
                    ans_txt_row = str(bm["answer_text"])
                    pc_idx = bm["post_cite_tok_idx"]
                    gold_t0 = int(row_ids[ans_s]) if ans_s < len(row_ids) else None
                    pc_gold_t = int(row_ids[pc_idx]) if (pc_idx is not None and pc_idx < len(row_ids)) else None

                    if hard_pos_brier_w > 0.0 and not is_abs_row:
                        b_l, b_v, _ = compute_hybrid_anti_fa_brier_loss(
                            row_logits,
                            ans_s,
                            is_abstain=False,
                            refusal_token_ids=hybrid_refusal_ids,
                            gold_first_token_id=gold_t0,
                            post_cite_tok_idx=pc_idx,
                            post_cite_refusal_token_ids=hybrid_post_cite_refusal_ids,
                            post_cite_gold_token_id=pc_gold_t,
                            post_cite_weight=hard_pos_brier_pc_w,
                            torch_mod=torch,
                        )
                        if b_l is not None and b_v is not None and math.isfinite(b_v):
                            loss = loss + (hard_pos_brier_w * b_scale) * b_l.to(loss.dtype)
                            aux_counts["hard_pos_brier_applied"] += 1

                    if hard_pos_anti_refusal_ul_w > 0.0 and not is_abs_row:
                        ul_l, ul_v, _ = compute_hybrid_anti_refusal_ul_loss(
                            row_logits,
                            ans_s,
                            refusal_token_ids=hybrid_refusal_ids,
                            gold_first_token_id=gold_t0,
                            post_cite_tok_idx=pc_idx,
                            post_cite_refusal_token_ids=hybrid_post_cite_refusal_ids,
                            post_cite_gold_token_id=pc_gold_t,
                            post_cite_weight=hard_pos_brier_pc_w,
                            torch_mod=torch,
                        )
                        if ul_l is not None and ul_v is not None and math.isfinite(ul_v):
                            loss = loss + (hard_pos_anti_refusal_ul_w * b_scale) * ul_l.to(loss.dtype)
                            aux_counts["hard_pos_anti_refusal_ul_applied"] += 1
                        if hybrid_access_refusal_prefixes and ans_s > 0:
                            pref_ids = hybrid_access_refusal_prefixes[
                                (aux_counts["hard_pos_anti_refusal_ul_applied"] + b_i)
                                % len(hybrid_access_refusal_prefixes)
                            ]
                            prompt_ids = [int(t) for t in row_ids[:ans_s]]
                            ref_seq = prompt_ids + pref_ids[:-1]
                            if len(ref_seq) <= max_seq_len and len(pref_ids) >= 2:
                                ref_in = torch.tensor([ref_seq], dtype=torch.long, device=device)
                                ref_mask = torch.ones_like(ref_in)
                                if cfg.bf16 and device == "cuda":
                                    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                                        ref_logits = model(input_ids=ref_in, attention_mask=ref_mask).logits
                                else:
                                    ref_logits = model(input_ids=ref_in, attention_mask=ref_mask).logits
                                p_terms = [
                                    _combined_event_unlikelihood_from_logits_1d(
                                        ref_logits[0, len(prompt_ids) + k, :],
                                        [int(pref_ids[k + 1])],
                                        torch,
                                    )
                                    for k in range(len(pref_ids) - 1)
                                ]
                                p_ul = torch.stack(p_terms).mean()
                                if math.isfinite(float(p_ul.detach())):
                                    loss = loss + (hard_pos_anti_refusal_ul_w * b_scale) * p_ul.to(loss.dtype)
                                del ref_in, ref_mask, ref_logits, p_terms, p_ul

                    if abstain_brier_w > 0.0 and is_abs_row:
                        a_l, a_v, _ = compute_hybrid_anti_fa_brier_loss(
                            row_logits,
                            ans_s,
                            is_abstain=True,
                            refusal_token_ids=hybrid_canon_abstain_ids,
                            canonical_abstain_token_ids=hybrid_canon_abstain_ids,
                            gold_first_token_id=gold_t0,
                            torch_mod=torch,
                        )
                        if a_l is not None and a_v is not None and math.isfinite(a_v):
                            loss = loss + (abstain_brier_w * b_scale) * a_l.to(loss.dtype)
                            aux_counts["abstain_brier_applied"] += 1

                    if abstain_tok2_w > 0.0 and is_abs_row:
                        t2_l, t2_v, _ = compute_hybrid_abstain_token2_margin_loss(
                            row_logits,
                            ans_s,
                            row_ids,
                            answer_text=ans_txt_row,
                            cannot_token_id=hybrid_tok2_cannot_id,
                            do_token_id=hybrid_tok2_do_id,
                            torch_mod=torch,
                        )
                        if t2_l is not None and t2_v is not None and math.isfinite(t2_v):
                            loss = loss + (abstain_tok2_w * b_scale) * t2_l.to(loss.dtype)
                            aux_counts["abstain_tok2_applied"] += 1

                    if should_apply_hybrid_concise_onset(
                        concise_prose_onset_weight=concise_onset_w,
                        is_abstain=is_abs_row,
                        source=bm["source"],
                        gold_body_words=g_words,
                        max_body_words=concise_onset_max_body_words,
                        answer_text=ans_txt_row,
                    ):
                        onset_s = pc_idx if pc_idx is not None else ans_s
                        on_l, on_v, _ = compute_hybrid_concise_onset_ce_loss(
                            row_logits,
                            row_ids,
                            row_lbl,
                            onset_s,
                            eos_token_ids=hybrid_eos_ids,
                            n_onset_tokens=2,
                            torch_mod=torch,
                        )
                        if on_l is not None and on_v is not None and math.isfinite(on_v):
                            loss = loss + (concise_onset_w * b_scale) * on_l.to(loss.dtype)
                            aux_counts["concise_onset_applied"] += 1

                    eos_pred = _find_final_eos_pred_pos(
                        row_ids, row_lbl, ans_s, bm["ans_end_idx"], hybrid_eos_ids
                    )
                    if eos_pred is not None and should_apply_hybrid_concise_direct_eos(
                        concise_prose_direct_eos_weight=concise_direct_eos_w,
                        is_abstain=is_abs_row,
                        source=bm["source"],
                        gold_body_words=g_words,
                        max_body_words=concise_direct_eos_max_body_words,
                        answer_text=ans_txt_row,
                        copied_symbols=bm["copied_symbols"],
                    ):
                        de_l, de_v = compute_hybrid_direct_eos_margin_loss(
                            row_logits,
                            eos_pred,
                            hybrid_eos_ids,
                            should_stop=True,
                            gamma=concise_direct_eos_gamma,
                            torch_mod=torch,
                        )
                        if de_l is not None and de_v is not None and math.isfinite(de_v):
                            loss = loss + (concise_direct_eos_w * b_scale) * de_l.to(loss.dtype)
                            aux_counts["concise_direct_eos_applied"] += 1

                    if anti_bare_cite_eos_w > 0.0 and not is_abs_row and g_words >= 1:
                        bc_l, bc_v, _ = compute_hybrid_anti_bare_cite_eos_loss(
                            row_logits,
                            hybrid_eos_ids,
                            post_cite_tok_idx=pc_idx,
                            cite_close_pred_positions=bm.get("cite_close_pred_positions") or None,
                            input_ids=row_ids,
                            labels=row_lbl,
                            torch_mod=torch,
                        )
                        if bc_l is not None and bc_v is not None and math.isfinite(bc_v):
                            loss = loss + (anti_bare_cite_eos_w * b_scale) * bc_l.to(loss.dtype)
                            aux_counts["anti_bare_cite_eos_applied"] += 1

                    if should_apply_hybrid_long_ans_anti_eos(
                        long_ans_anti_eos_weight=long_ans_anti_eos_w,
                        is_abstain=is_abs_row,
                        gold_body_words=g_words,
                        min_words=long_ans_anti_eos_min_words,
                    ):
                        # `#1237` P0-5: start interval at factual body `pc_idx` (never waste limited
                        # sampled positions on leading `[mem:ID]` citation tokens!).
                        body_start_p = pc_idx if pc_idx is not None else ans_s
                        end_p = (
                            eos_pred
                            if eos_pred is not None
                            else (int(bm["ans_end_idx"]) if bm["ans_end_idx"] is not None else body_start_p)
                        )
                        la_l, la_v = compute_hybrid_long_ans_anti_eos_loss(
                            row_logits,
                            body_start_p,
                            end_p,
                            row_lbl,
                            hybrid_eos_ids,
                            torch_mod=torch,
                        )
                        if la_l is not None and la_v is not None and math.isfinite(la_v):
                            loss = loss + (long_ans_anti_eos_w * b_scale) * la_l.to(loss.dtype)
                            aux_counts["long_ans_anti_eos_applied"] += 1
            if base_kl_anchor_w > 0.0 and hasattr(model, "disable_adapter"):
                abs_flags = [bool(bm.get("is_abstain", False)) for bm in batch_meta]
                aux_counts["base_kl_anchor_skipped_abstain"] += sum(1 for f in abs_flags if f)
                if empty_anchor_base_teacher:
                    # `#1237` P0-3 + `#1239` Extra #1: True empty-memory KL(base(empty) || student(empty))
                    # strictly on non-abstain rows!
                    e_items = [
                        bm["empty_anchor_item"]
                        for bm in batch_meta
                        if (not bool(bm.get("is_abstain", False))) and bm.get("empty_anchor_item") is not None
                    ]
                    if e_items:
                        e_max_len = max(len(ei["input_ids"]) for ei in e_items)
                        e_ids_t = torch.tensor(
                            [ei["input_ids"] + [pad_id] * (e_max_len - len(ei["input_ids"])) for ei in e_items],
                            dtype=torch.long,
                            device=device,
                        )
                        e_mask_t = torch.tensor(
                            [ei["attention_mask"] + [0] * (e_max_len - len(ei["attention_mask"])) for ei in e_items],
                            dtype=torch.long,
                            device=device,
                        )
                        e_lbl_t = torch.tensor(
                            [ei["labels"] + [-100] * (e_max_len - len(ei["labels"])) for ei in e_items],
                            dtype=torch.long,
                            device=device,
                        )
                        if cfg.bf16 and device == "cuda":
                            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                                e_student_logits = model(input_ids=e_ids_t, attention_mask=e_mask_t).logits
                        else:
                            e_student_logits = model(input_ids=e_ids_t, attention_mask=e_mask_t).logits
                        model.eval()
                        try:
                            with torch.no_grad():
                                with model.disable_adapter():
                                    if cfg.bf16 and device == "cuda":
                                        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                                            e_base_logits = model(
                                                input_ids=e_ids_t, attention_mask=e_mask_t
                                            ).logits
                                    else:
                                        e_base_logits = model(
                                            input_ids=e_ids_t, attention_mask=e_mask_t
                                        ).logits
                        finally:
                            model.train()
                        bkl_l, bkl_v = compute_hybrid_base_kl_loss(
                            e_student_logits, e_base_logits, e_lbl_t, temp=base_kl_temp, torch_mod=torch
                        )
                        del e_student_logits, e_base_logits
                        if bkl_l is not None and bkl_v is not None and math.isfinite(bkl_v):
                            loss = loss + base_kl_anchor_w * bkl_l.to(loss.dtype)
                            aux_counts["base_kl_anchor_applied"] += 1
                else:
                    # Same-input frozen-base anchor with all `is_abstain=True` rows masked to `-100` (`#1239`).
                    bkl_labels = mask_abstain_rows_for_base_kl(batch["labels"], abs_flags)
                    if bool((bkl_labels[:, 1:] != -100).any()):
                        model.eval()
                        try:
                            with torch.no_grad():
                                with model.disable_adapter():
                                    if cfg.bf16 and device == "cuda":
                                        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                                            base_logits = model(
                                                input_ids=batch["input_ids"],
                                                attention_mask=batch["attention_mask"],
                                            ).logits
                                    else:
                                        base_logits = model(
                                            input_ids=batch["input_ids"],
                                            attention_mask=batch["attention_mask"],
                                        ).logits
                        finally:
                            model.train()
                        bkl_l, bkl_v = compute_hybrid_base_kl_loss(
                            logits, base_logits, bkl_labels, temp=base_kl_temp, torch_mod=torch
                        )
                        del base_logits
                        if bkl_l is not None and bkl_v is not None and math.isfinite(bkl_v):
                            loss = loss + base_kl_anchor_w * bkl_l.to(loss.dtype)
                            aux_counts["base_kl_anchor_applied"] += 1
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
        "aux_loss_config": {
            "hard_pos_brier_weight": hard_pos_brier_w,
            "hard_pos_brier_post_cite_weight": hard_pos_brier_pc_w,
            "hard_pos_anti_refusal_ul_weight": hard_pos_anti_refusal_ul_w,
            "abstain_brier_weight": abstain_brier_w,
            "abstain_token2_margin_weight": abstain_tok2_w,
            "concise_prose_onset_weight": concise_onset_w,
            "concise_prose_direct_eos_weight": concise_direct_eos_w,
            "concise_prose_direct_eos_gamma": concise_direct_eos_gamma,
            "concise_prose_onset_max_body_words": concise_onset_max_body_words,
            "concise_prose_direct_eos_max_body_words": concise_direct_eos_max_body_words,
            "long_ans_anti_eos_weight": long_ans_anti_eos_w,
            "long_ans_anti_eos_min_words": long_ans_anti_eos_min_words,
            "anti_bare_cite_eos_weight": anti_bare_cite_eos_w,
            "base_kl_anchor_weight": base_kl_anchor_w,
            "base_kl_temp": base_kl_temp,
            "empty_anchor_base_teacher": empty_anchor_base_teacher,
            "require_system_prompt": bool(getattr(args, "require_system_prompt", False)),
        },
        "aux_loss_counts": aux_counts,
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
    p.add_argument("--hard-pos-brier-weight", type=float, default=0.0, help="Batch 10 (#1187/#1210): opt-in anti-FA hard-positive Brier loss (normalized weighted average in [0,1] across answer onset & optional post-[mem:ID] onset; default 0.0)")
    p.add_argument("--hard-pos-brier-post-cite-weight", type=float, default=0.5, help="Batch 10 (#1209/#1210): relative weight of post-[mem:ID] body onset inside normalized y=0 Brier & anti-refusal UL (default 0.5; pass 0.0 for pos0-only)")
    p.add_argument("--hard-pos-anti-refusal-ul-weight", type=float, default=0.0, help="Batch 10 (#1190): opt-in T1 anti-refusal unlikelihood penalizing refusal-onset tokens on answerable rows (e.g. 0.15 for Cascade 3; default 0.0)")
    p.add_argument("--anti-refusal-include-access-phrases", action="store_true", default=False, help="Step 2 (#1432): extend anti-refusal openings and multi-token prefix UL to suppress generic 'I do not have access to personal information' / 'As an AI' privacy refusals on answerable rows (default False)")
    p.add_argument("--abstain-brier-weight", type=float, default=0.0, help="Batch 10 (#1187/#1210): opt-in true-abstain Brier loss (p_abstain_canonical - 1)^2 on abstain=True rows to hold locked_120 abs >= 0.90 (on <=4%% abstain mixes, set >= 6-8x --hard-pos-brier-weight; default 0.0)")
    p.add_argument("--abstain-token2-margin-weight", type=float, default=0.0, help="Batch 10 (#1187): opt-in 2nd-token canonical abstention margin softplus(1.0 - (z_cannot - z_do)) on abstain rows starting with 'I cannot' (default 0.0)")
    p.add_argument("--concise-prose-onset-weight", type=float, default=0.0, help="Batch 10 (#1187): opt-in extra CE on first 2 factual body tokens strictly on CONCISE_PROSE_LOSS_SOURCES (skips pure-numeral/bracket bodies; default 0.0)")
    p.add_argument("--concise-prose-direct-eos-weight", type=float, default=0.0, help="Batch 10 (#1187): opt-in direct stop-vs-continue EOS margin strictly on CONCISE_PROSE_LOSS_SOURCES (skips compound/multi-symbol bodies; default 0.0)")
    p.add_argument("--concise-prose-direct-eos-gamma", type=float, default=1.0, help="Batch 10 (#1187): target margin gamma for --concise-prose-direct-eos-weight (default 1.0)")
    p.add_argument("--concise-prose-onset-max-body-words", type=int, default=None, help="Batch 10 (#1237 P0-4): max post-citation body words eligible for concise prose onset CE (default 4; falls back to --concise-prose-max-body-words if unset)")
    p.add_argument("--concise-prose-direct-eos-max-body-words", type=int, default=None, help="Batch 10 (#1237 P0-4): max post-citation body words eligible for concise prose direct-EOS margin (default 8; falls back to --concise-prose-max-body-words if unset)")
    p.add_argument("--concise-prose-max-body-words", type=int, default=None, help="Batch 10 (#1187/#1237): legacy fallback alias for --concise-prose-onset-max-body-words and --concise-prose-direct-eos-max-body-words when those flags are omitted")
    p.add_argument("--long-ans-anti-eos-weight", type=float, default=0.0, help="Batch 10 (#1187): opt-in interior EOS unlikelihood protecting longer non-abstain answers >= --long-ans-anti-eos-min-words (default 0.0)")
    p.add_argument("--long-ans-anti-eos-min-words", type=int, default=9, help="Batch 10 (#1187): minimum post-citation body words eligible for --long-ans-anti-eos-weight (default 9)")
    p.add_argument("--anti-bare-cite-eos-weight", type=float, default=0.0, help="Batch 10 (#1215/#1216): opt-in unlikelihood suppressing EOS immediately after leading [mem:ID] citations when answer body follows (e.g. 0.35 for Cascade 3 C1C_clean; default 0.0)")
    p.add_argument("--base-kl-anchor-weight", type=float, default=0.0, help="Batch 10 (#1190): opt-in selected-row FP32 KL(base||student) anchor via disable_adapter() on non-abstain rows protecting general capability on Qwen4/Cascade 3 (default 0.0)")
    p.add_argument("--base-kl-temp", type=float, default=1.0, help="Batch 10 (#1190): temperature for --base-kl-anchor-weight (default 1.0)")
    p.add_argument("--empty-anchor-base-teacher", action="store_true", default=False, help="Batch 10 (#1190/#1237 P0-3): evaluate --base-kl-anchor-weight on memory-stripped (empty-memory) prompts against frozen base via disable_adapter() (requires --base-kl-anchor-weight > 0)")
    p.add_argument("--require-system-prompt", action="store_true", default=False, help="Batch 10 (#1175/#1187): fail closed if --family-contract is missing or has empty/null system_prompt (default False; warns loudly otherwise)")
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
