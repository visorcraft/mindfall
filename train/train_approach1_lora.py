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
}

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
            try:
                full_text = tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=False,
                    enable_thinking=enable_thinking,
                )
                prompt_text = (
                    tokenizer.apply_chat_template(
                        prompt_msgs,
                        tokenize=False,
                        add_generation_prompt=True,
                        enable_thinking=enable_thinking,
                    )
                    if prompt_msgs
                    else ""
                )
            except TypeError:
                full_text = tokenizer.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=False
                )
                prompt_text = (
                    tokenizer.apply_chat_template(
                        prompt_msgs, tokenize=False, add_generation_prompt=True
                    )
                    if prompt_msgs
                    else ""
                )
            return str(full_text), len(str(prompt_text))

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
) -> Tuple[Dict[str, Any], MaskingStats]:
    """Tokenize a rendered example and mask prompt, <mem_result>, and rejected-op tokens."""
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
            add_special_tokens=True,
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
) -> str:
    """Return shell commands to convert merged HF weights to GGUF for llama.cpp runtime."""
    f16_path = gguf_out_dir / f"{model_tag}-bf16.gguf"
    q_path = gguf_out_dir / f"{model_tag}-{quant}.gguf"
    return f"""#!/usr/bin/env bash
set -euo pipefail

# Mindfall Approach 1 — GGUF Conversion & Quantization for native Rust llama.h runtime
# Prerequisite: llama.cpp built locally (or on g4) with LLAMA_CPP_DIR set.
LLAMA_CPP_DIR="${{LLAMA_CPP_DIR:-/content/llama.cpp}}"
MERGED_DIR="{merged_dir}"
GGUF_OUT_DIR="{gguf_out_dir}"
mkdir -p "${{GGUF_OUT_DIR}}"

# 1. Convert merged HuggingFace safetensors to BF16 GGUF
python3 "${{LLAMA_CPP_DIR}}/convert_hf_to_gguf.py" \\
  "${{MERGED_DIR}}" \\
  --outtype bf16 \\
  --outfile "{f16_path}"

# 2. Quantize to {quant} (recommended: Q4_K_M for Nemotron-3.5-Bolt-E4B, or Q8_0 for lossless)
"${{LLAMA_CPP_DIR}}/build/bin/llama-quantize" \\
  "{f16_path}" \\
  "{q_path}" \\
  "{quant}"

# 3. Normalize trailing 1-dims in GGUF tensor descriptors in-place so the same
#    portable GGUF works directly on both llama.cpp and CIX P1 tripi-pack-npu:
python3 "$(dirname "$0")/squeeze_gguf_2d.py" "{q_path}" "{q_path}"

# Because vision_tower, audio_tower, and multi_modal_projector stay 100% frozen
# during LoRA SFT, store NVIDIA's official companion mmproj alongside this GGUF:
#   Nemotron-3.5-Bolt-E4B-mmproj-BF16.gguf (from nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-4GB)
echo "GGUF ready: {q_path}"
echo "Run with native Rust runtime:"
echo "  cargo run --release --features llama-ffi --bin mindfall_runtime -- --model {q_path} --db <path>"
"""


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


def resolve_model_name(args: argparse.Namespace) -> str:
    """Resolve effective HF model ID from --model override or --model-preset."""
    if getattr(args, "model", None):
        return str(args.model)
    return str(MODEL_PRESETS[args.model_preset]["model_name"])


def validate_adapter_init_args(
    resume: Optional[str],
    init_adapter: Optional[str],
) -> Optional[Path]:
    """Validate `--resume` / `--init-adapter` fail-closed before model load."""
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

    preset = MODEL_PRESETS[args.model_preset]
    model_name = resolve_model_name(args)
    cfg = LoRATrainConfig(
        model_preset=args.model_preset,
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

        init_adapter = validate_adapter_init_args(args.resume, getattr(args, "init_adapter", None))
        init_adapter_sha256 = _adapter_fingerprint_sha256(init_adapter)

        tokenizer = AutoTokenizer.from_pretrained(cfg.model_name, use_fast=True)
        if tokenizer.pad_token_id is None:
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
        model = model.to(device)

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
            rec, tokenizer=tokenizer, enable_thinking=cfg.enable_thinking
        )
        item, st = tokenize_and_mask_example(
            text=text,
            prompt_end_char=prompt_end,
            tokenizer=tokenizer,
            max_seq_len=cfg.max_seq_len,
            copied_symbols=rec.get("copied_symbols") or (),
            symbol_loss_weight=sym_w,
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

    pad_id = int(getattr(tokenizer, "pad_token_id", 0) or 0)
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
            if cfg.bf16 and device == "cuda":
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    if sym_w > 1.0:
                        logits = model(
                            input_ids=batch["input_ids"],
                            attention_mask=batch["attention_mask"],
                        ).logits
                    else:
                        out = model(**batch)
            else:
                if sym_w > 1.0:
                    logits = model(
                        input_ids=batch["input_ids"],
                        attention_mask=batch["attention_mask"],
                    ).logits
                else:
                    out = model(**batch)
            if sym_w > 1.0:
                shift_logits = logits[:, :-1, :].float()
                shift_labels = batch["labels"][:, 1:]
                shift_w = token_weights[:, 1:]
                valid = (shift_labels != -100).float()
                per_tok = F.cross_entropy(
                    shift_logits.reshape(-1, shift_logits.size(-1)),
                    shift_labels.reshape(-1),
                    ignore_index=-100,
                    reduction="none",
                ).view_as(shift_labels)
                eff_w = shift_w * valid
                loss = (per_tok * eff_w).sum() / eff_w.sum().clamp(min=1.0)
            else:
                loss = out.loss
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
                    chosen_rec, tokenizer=tokenizer, enable_thinking=cfg.enable_thinking
                )
                r_text, r_pe = render_sft_example(
                    rejected_rec, tokenizer=tokenizer, enable_thinking=cfg.enable_thinking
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
    )
    gguf_script_path.write_text(gguf_script, encoding="utf-8")
    os.chmod(gguf_script_path, 0o755)

    summary = {
        "status": "ok",
        "model_preset": cfg.model_preset,
        "model_name": cfg.model_name,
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
        default="nemotron-bolt-e4b",
        help="Primary nemotron-bolt-e4b (OpenMDW-1.1) or qwen3-4b / gemma4-e4b / gemma4-e2b",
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
