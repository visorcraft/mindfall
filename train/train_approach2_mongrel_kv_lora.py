#!/usr/bin/env python3
"""Mindfall Wave 3 — MongrelKV-Native Language-Only QAT LoRA Trainer.

Trains a language-only PEFT LoRA adapter directly through live `MongrelKvController`
concat-KV injection (`fa_plus_22` default: layers `[5, 11, 17, 22, 23]`) with optional
fake-INT8 KV quantization-aware training (`--quantize-kv-prob 0.5`).

Resolved Codex Round-9 invariants:
- P0-01: Reuses `_quantize_pages` from `approach2_p57_dual_channel`.
- P0-02: Matches exact `MongrelKvController(layers, apply_rotary_fn, attention_fn, sliding_window=512)`
  constructor and single-tensor rotary contract (`apply_fn(x, cos, sin, unsqueeze_dim=2)`).
- P1-08: Reads `eligible_ids` (matching `build_v5_counterfactual_dataset.py`), validates
  rows with `validate_v5_row_eligibility(..., expected_split="train")`, and preserves
  condition-specific eligibility (including `current_a` marked `superseded`).
- P1-09: Uses `find_mem_result_char_spans` from `memory_protocol.py`, rejects truncated
  `<mem_result>` tails, skips self-closing error results, and strips retry control spans.
- P1-10: Uses `resolve_lora_target_modules` (language-only regex for Gemma4/Bolt),
  verifies zero multimodal trainable params, runs startup `mem_off == 0.0` and long-context
  `d_len > 512` `full_0_23` equivalence gates (`cos >= 0.995`), and verifies saved
  adapter tensor names via `validate_and_hash_adapter_dir`.
- P2-09: Safely packs evidence blocks before chat rendering without slicing mid-tag,
  and enforces `len(qa_ids) <= max_qa_tokens`.
- P2-10: Uses offset-based copied-symbol weighting (`_compute_symbol_token_weights`)
  strictly over symbols extracted from retained evidence content.
- N-03/N-04: Logs representative skip reasons, normalizes gradients by actual valid
  accumulation count, fails closed on 0 optimization steps, and writes checkpoint
  summaries inside each checkpoint dir while reserving root `train_summary.json` for final.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

try:
    from memory_protocol import find_mem_result_char_spans, iter_jsonl
    from approach2_p57_dual_channel import (
        ABSTAIN_ANSWER,
        _build_question_prompt,
        _quantize_pages,
        build_paired_chat_token_ids,
        build_paired_token_ids,
        resolve_eos_token_ids,
        validate_and_hash_adapter_dir,
    )
    from approach2_p58_mongrel_kv import (
        MongrelKvController,
        SCOPE_LAYERS,
        extract_doc_kv_pages_from_ids,
    )
    from approach2_v5_literal_channel import validate_v5_row_eligibility
    from train_approach1_lora import (
        DEFAULT_PRIMARY_MODEL,
        MODEL_PRESETS,
        MULTIMODAL_FROZEN_PREFIXES,
        _compute_symbol_token_weights,
        resolve_lora_target_modules,
    )
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from memory_protocol import find_mem_result_char_spans, iter_jsonl
    from approach2_p57_dual_channel import (
        ABSTAIN_ANSWER,
        _build_question_prompt,
        _quantize_pages,
        build_paired_chat_token_ids,
        build_paired_token_ids,
        resolve_eos_token_ids,
        validate_and_hash_adapter_dir,
    )
    from approach2_p58_mongrel_kv import (
        MongrelKvController,
        SCOPE_LAYERS,
        extract_doc_kv_pages_from_ids,
    )
    from approach2_v5_literal_channel import validate_v5_row_eligibility
    from train_approach1_lora import (
        DEFAULT_PRIMARY_MODEL,
        MODEL_PRESETS,
        MULTIMODAL_FROZEN_PREFIXES,
        _compute_symbol_token_weights,
        resolve_lora_target_modules,
    )

CONTROL_SPAN_RE = re.compile(
    r"<mem_(?:query|write|supersede|retire|count|result)\b[^>]*>.*?</mem_(?:query|write|supersede|retire|count|result)>"
    r"|<mem_(?:noop|retire|count|result)\b[^>]*/?>",
    re.DOTALL | re.IGNORECASE,
)
MEM_HIT_BLOCK_RE = re.compile(
    r"(\[mem:\d+\b[^\]]*\].*?\[/mem:\d+\])",
    re.DOTALL | re.IGNORECASE,
)
MEM_RESULT_OP_RE = re.compile(r'\bop="([^"]+)"', re.IGNORECASE)
SYMBOL_TOKEN_RE = re.compile(
    r"\b(?:[A-Za-z_][A-Za-z0-9_]{2,}(?:::[A-Za-z0-9_]+|\.[A-Za-z0-9_]+)*|\d{2,})\b"
)


def _strip_control_spans(text: str) -> str:
    cleaned = CONTROL_SPAN_RE.sub(" ", text or "")
    cleaned = re.sub(r"[ \t]+", " ", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def _extract_from_sft_row(row: Dict[str, Any]) -> Optional[Dict[str, str]]:
    """Extract `(question, doc_txt, answer)` using protocol-aware `<mem_result>` span parsing (P1-09)."""
    user_txt = ""
    asst_txt = ""
    msgs = row.get("messages")
    if isinstance(msgs, list) and msgs:
        for m in msgs:
            if not isinstance(m, dict):
                continue
            role = str(m.get("role") or "")
            content = str(m.get("content") or "")
            if role == "user":
                user_txt = content
            elif role == "assistant":
                asst_txt = content
    else:
        user_txt = str(row.get("prompt") or row.get("user") or "")
        asst_txt = str(row.get("response") or row.get("assistant") or "")

    user_txt = user_txt.strip()
    if not user_txt or not asst_txt:
        return None

    spans = find_mem_result_char_spans(asst_txt)
    if spans:
        doc_parts: List[str] = []
        last_end = 0
        for s_start, s_end in spans:
            block = asst_txt[s_start:s_end]
            stripped = block.rstrip()
            # Reject truncated/unclosed `<mem_result>` tails so raw evidence is never supervised.
            is_paired = stripped.lower().endswith("</mem_result>")
            is_self_closing = stripped.endswith("/>")
            if not (is_paired or is_self_closing):
                return None
            last_end = max(last_end, s_end)
            if is_paired:
                open_end = block.find(">")
                header = block[: open_end + 1] if open_end >= 0 else block
                op_m = MEM_RESULT_OP_RE.search(header)
                op_val = op_m.group(1).lower() if op_m else "query"
                if op_val == "query":
                    doc_parts.append(stripped)
        doc_txt = "\n".join(doc_parts)
        tail = asst_txt[last_end:]
        answer = _strip_control_spans(tail)
    else:
        if "<mem_result" in asst_txt.lower():
            return None
        doc_txt = ""
        answer = _strip_control_spans(asst_txt)

    if not answer:
        return None
    if len(answer) > 4000:
        answer = answer[:4000].rstrip()

    return {
        "question": user_txt,
        "doc_txt": doc_txt,
        "answer": answer,
        "source": "sft",
    }


def _extract_cf_examples(
    cf_train_path: Path,
    cf_bank_path: Optional[Path],
) -> List[Dict[str, str]]:
    """Build v5 counterfactual rows using `eligible_ids` and exact eligibility validation (P1-08)."""
    bank: Dict[int, Dict[str, Any]] = {}
    if cf_bank_path is not None and cf_bank_path.is_file():
        for rec in iter_jsonl(cf_bank_path):
            if "id" in rec:
                bank[int(rec["id"])] = rec

    rows = list(iter_jsonl(cf_train_path))
    if bank:
        validate_v5_row_eligibility(rows, bank, expected_split="train")

    examples: List[Dict[str, str]] = []
    for row in rows:
        cond = str(row.get("condition") or "")
        q_txt = str(row.get("question") or "").strip()
        if not q_txt:
            continue
        eligible_ids = [int(x) for x in (row.get("eligible_ids") or [])]
        docs: List[str] = []
        for did in eligible_ids[:5]:
            rec = bank.get(did)
            if not rec:
                continue
            content = str(rec.get("content") or "").strip()
            sym = str(rec.get("symbol_path") or "")
            if content:
                docs.append(f'[mem:{did} kind="doc" symbol="{sym}"]\n{content}\n[/mem:{did}]')
        if cond in ("retire_b", "unauthorized", "neg_unrelated_doc") or bool(row.get("expect_abstain")):
            ans = ABSTAIN_ANSWER
        else:
            if not docs:
                raise ValueError(
                    f"Positive counterfactual row id={row.get('id')} cond={cond!r} resolved zero eligible docs"
                )
            ans = str(row.get("answer") or row.get("expected_value") or "").strip()
            if not ans:
                continue
        doc_txt = (
            f'<mem_result op="query" mode="hybrid" count="{len(docs)}">\n'
            + "\n".join(docs)
            + "\n</mem_result>"
            if docs
            else ""
        )
        examples.append({
            "question": q_txt,
            "doc_txt": doc_txt,
            "answer": ans,
            "source": f"cf:{cond or 'unknown'}",
        })
    return examples


def build_mongrel_kv_sft_examples(
    sft_paths: Sequence[Path],
    cf_train_path: Optional[Path] = None,
    cf_bank_path: Optional[Path] = None,
    cf_mix_ratio: float = 0.15,
    max_examples: Optional[int] = None,
    seed: int = 42,
) -> List[Dict[str, str]]:
    """Load and deterministically mix Approach 1 SFT + optional counterfactual rows."""
    rng = random.Random(seed)
    sft_rows: List[Dict[str, str]] = []
    for p in sft_paths:
        for row in iter_jsonl(p):
            ex = _extract_from_sft_row(row)
            if ex is not None:
                sft_rows.append(ex)
    rng.shuffle(sft_rows)

    cf_rows: List[Dict[str, str]] = []
    if cf_train_path is not None and cf_train_path.is_file() and cf_mix_ratio > 0.0:
        cf_rows = _extract_cf_examples(cf_train_path, cf_bank_path)
        rng.shuffle(cf_rows)

    if max_examples is not None and max_examples > 0:
        n_cf = min(len(cf_rows), int(round(max_examples * cf_mix_ratio))) if cf_rows else 0
        n_sft = max(0, max_examples - n_cf)
        mixed = sft_rows[:n_sft] + cf_rows[:n_cf]
    elif cf_rows:
        target_cf = int(round(len(sft_rows) * cf_mix_ratio / max(1e-6, 1.0 - cf_mix_ratio)))
        picked_cf = (cf_rows * ((target_cf // max(1, len(cf_rows))) + 1))[:target_cf]
        mixed = sft_rows + picked_cf
    else:
        mixed = sft_rows

    rng.shuffle(mixed)
    return mixed


def _pack_doc_txt_safely(tokenizer: Any, doc_txt: str, max_doc_tokens: int) -> Optional[str]:
    """Keep whole `[mem:ID]...[/mem:ID]` blocks inside `<mem_result>...</mem_result>` (P2-09).

    Returns `None` if no valid block fits within `max_doc_tokens`.
    """
    if not doc_txt:
        return ""
    if max_doc_tokens <= 0:
        return doc_txt
    tok_len = len(tokenizer(doc_txt, add_special_tokens=False).input_ids)
    if tok_len <= max_doc_tokens:
        return doc_txt

    blocks = MEM_HIT_BLOCK_RE.findall(doc_txt)
    if not blocks:
        return None
    kept: List[str] = []
    for blk in blocks:
        cand = f'<mem_result op="query" mode="hybrid" count="{len(kept) + 1}">\n' + "\n".join(kept + [blk]) + "\n</mem_result>"
        if len(tokenizer(cand, add_special_tokens=False).input_ids) <= max_doc_tokens:
            kept.append(blk)
        else:
            break
    if not kept:
        return None
    return f'<mem_result op="query" mode="hybrid" count="{len(kept)}">\n' + "\n".join(kept) + "\n</mem_result>"


def _extract_copied_symbols(doc_txt: str, answer: str) -> List[str]:
    """Return exact identifier/numeric literals appearing in both retained evidence body and answer (P2-10)."""
    if not doc_txt or not answer:
        return []
    blocks = MEM_HIT_BLOCK_RE.findall(doc_txt)
    evidence_body = "\n".join(blocks) if blocks else doc_txt
    # Strip `[mem:...]` attribute headers so headers/XML do not pollute symbol matching.
    evidence_body = re.sub(r"\[/?mem:[^\]]*\]", " ", evidence_body)
    doc_syms = set(SYMBOL_TOKEN_RE.findall(evidence_body))
    if not doc_syms:
        return []
    copied = [s for s in dict.fromkeys(SYMBOL_TOKEN_RE.findall(answer)) if s in doc_syms]
    return copied


def _compute_weighted_ce_loss_with_offsets(
    torch_mod: Any,
    logits: Any,
    qa_ids: Sequence[int],
    ans_text: str,
    ans_offsets: Sequence[Tuple[int, int]],
    q_len: int,
    copied_symbols: Sequence[str],
    symbol_loss_weight: float,
) -> Any:
    """Next-token CE using exact offset-based copied-symbol weights (P2-10)."""
    ans_len = len(qa_ids) - q_len
    if ans_len <= 0:
        return None
    labels_list = [-100] * q_len + list(qa_ids[q_len:])
    tok_weights = _compute_symbol_token_weights(
        ans_text,
        labels_list[q_len : q_len + len(ans_offsets)],
        ans_offsets,
        copied_symbols,
        symbol_loss_weight,
    )
    full_weights = [1.0] * q_len + tok_weights + [1.0] * max(0, ans_len - len(tok_weights))
    labels = torch_mod.tensor([labels_list], dtype=torch_mod.long, device=logits.device)
    weights = torch_mod.tensor([full_weights], dtype=logits.dtype, device=logits.device)

    shift_logits = logits[:, :-1, :].contiguous()
    shift_labels = labels[:, 1:].contiguous()
    shift_weights = weights[:, 1:].contiguous()
    active_mask = shift_labels != -100
    if not bool(active_mask.any()):
        return None
    eff_weights = shift_weights * active_mask.to(dtype=logits.dtype)
    loss_per_tok = torch_mod.nn.functional.cross_entropy(
        shift_logits.view(-1, shift_logits.shape[-1]),
        shift_labels.view(-1),
        ignore_index=-100,
        reduction="none",
    ).view(shift_labels.shape)
    return (loss_per_tok * eff_weights).sum() / eff_weights.sum().clamp_min(1.0)


def _find_decoder_layers(model: Any) -> Any:
    candidates = [
        model,
        getattr(model, "base_model", None),
        getattr(getattr(model, "base_model", None), "model", None),
    ]
    for root in candidates:
        if root is None:
            continue
        lm = getattr(root, "model", None)
        if lm is not None and hasattr(lm, "language_model") and hasattr(lm.language_model, "layers"):
            return lm.language_model.layers
        if hasattr(root, "language_model") and hasattr(root.language_model, "layers"):
            return root.language_model.layers
        if lm is not None and hasattr(lm, "layers"):
            return lm.layers
        if hasattr(root, "layers"):
            return root.layers
    raise RuntimeError("Could not locate decoder layers on model for MongrelKvController.")


def _save_adapter_checkpoint(
    peft_model: Any,
    tokenizer: Any,
    ckpt_dir: Path,
    meta: Dict[str, Any],
    summary_path: Path,
) -> Dict[str, Any]:
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    peft_model.save_pretrained(str(ckpt_dir))
    if tokenizer is not None and hasattr(tokenizer, "save_pretrained"):
        tokenizer.save_pretrained(str(ckpt_dir))
    _ap, weights_sha, cfg_sha = validate_and_hash_adapter_dir(str(ckpt_dir))
    summary = {
        **meta,
        "adapter_dir": str(ckpt_dir),
        "weights_sha256": weights_sha,
        "config_sha256": cfg_sha,
    }
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def run_synthetic_smoke(args: argparse.Namespace) -> Dict[str, Any]:
    """Fast CPU 2-step gradient descent smoke exercising `MongrelKvController` + INT8 QAT (P0-01/P0-02)."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class _DummyAttn(nn.Module):
        def __init__(self, d_model: int, head_dim: int, is_sliding: bool) -> None:
            super().__init__()
            self.head_dim = head_dim
            self.is_sliding = is_sliding
            self.layer_type = "sliding_attention" if is_sliding else "full_attention"
            self.sliding_window = 512 if is_sliding else None
            self.is_kv_shared_layer = False
            self.store_full_length_kv = True
            self.num_key_value_groups = 1
            self.scaling = 1.0
            self.q_proj = nn.Linear(d_model, head_dim, bias=False)
            self.k_proj = nn.Linear(d_model, head_dim, bias=False)
            self.v_proj = nn.Linear(d_model, head_dim, bias=False)
            self.o_proj = nn.Linear(head_dim, d_model, bias=False)
            self.q_norm = nn.Identity()
            self.k_norm = nn.Identity()
            self.v_norm = nn.Identity()

        def forward(
            self,
            hidden_states: torch.Tensor,
            position_embeddings: Tuple[torch.Tensor, torch.Tensor],
            attention_mask: Optional[torch.Tensor] = None,
            shared_kv_states: Any = None,
            cache: Any = None,
            **kwargs: Any,
        ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
            q = self.q_proj(hidden_states).unsqueeze(1)
            k = self.k_proj(hidden_states).unsqueeze(1)
            v = self.v_proj(hidden_states).unsqueeze(1)
            if self.store_full_length_kv and shared_kv_states is not None:
                shared_kv_states[self.layer_type] = (k, v)
            out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            return self.o_proj(out.squeeze(1)), None

    class _DummyLayer(nn.Module):
        def __init__(self, d_model: int, head_dim: int, is_sliding: bool) -> None:
            super().__init__()
            self.self_attn = _DummyAttn(d_model, head_dim, is_sliding)

        def forward(
            self,
            x: torch.Tensor,
            pos_emb: Tuple[torch.Tensor, torch.Tensor],
            shared_kv: Dict[str, Any],
        ) -> torch.Tensor:
            out, _ = self.self_attn(x, pos_emb, None, shared_kv)
            return x + out

    class _DummyModel(nn.Module):
        def __init__(self, vocab: int = 512, d_model: int = 32, head_dim: int = 16) -> None:
            super().__init__()
            self.embed = nn.Embedding(vocab, d_model)
            self.layers = nn.ModuleList(
                [_DummyLayer(d_model, head_dim, is_sliding=(i % 2 == 0)) for i in range(6)]
            )
            self.lm_head = nn.Linear(d_model, vocab, bias=False)
            self.head_dim = head_dim

        def forward(
            self,
            input_ids: torch.Tensor,
            position_ids: Optional[torch.Tensor] = None,
            **_kwargs: Any,
        ) -> Any:
            h = self.embed(input_ids)
            bsz, seq, _ = h.shape
            cos = torch.ones(bsz, seq, self.head_dim, device=h.device, dtype=h.dtype)
            sin = torch.zeros(bsz, seq, self.head_dim, device=h.device, dtype=h.dtype)
            shared: Dict[str, Any] = {}
            for layer in self.layers:
                h = layer(h, (cos, sin), shared)
            logits = self.lm_head(h)

            class _Out:
                pass

            o = _Out()
            o.logits = logits
            return o

    # Single-tensor rotary contract matching `mg4.apply_rotary_pos_emb(x, cos, sin, unsqueeze_dim=2)`.
    def _dummy_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, unsqueeze_dim: int = 2) -> torch.Tensor:
        return x

    def _dummy_attn_fn(module: Any, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, attention_mask: Any, scaling: float = 1.0, **_kw: Any) -> Tuple[torch.Tensor, None]:
        out = F.scaled_dot_product_attention(query, key, value, attn_mask=attention_mask, scale=scaling)
        return out.transpose(1, 2).contiguous(), None

    torch.manual_seed(0)
    model = _DummyModel()
    for p in model.parameters():
        p.requires_grad = False
    for layer in model.layers:
        layer.self_attn.q_proj.weight.requires_grad = True
    init_norm = sum(float(l.self_attn.q_proj.weight.data.norm()) for l in model.layers)

    controller = MongrelKvController(
        layers=model.layers,
        apply_rotary_fn=_dummy_rope,
        attention_fn=_dummy_attn_fn,
        sliding_window=512,
    )
    controller.sliding_donor_layer = 4
    controller.full_donor_layer = 5
    controller.first_consumer_layer = 6
    controller.install()

    opt = torch.optim.AdamW([l.self_attn.q_proj.weight for l in model.layers], lr=1e-2)
    scope = (1, 4, 5)
    d_ids = [10, 11, 12, 13, 14]
    q_ids = [20, 21, 22]
    ans_ids = [12, 13, 1]
    losses: List[float] = []
    for step in range(2):
        opt.zero_grad()
        doc_kv, d_len = extract_doc_kv_pages_from_ids(model, controller, d_ids, "cpu", scope)
        if step == 1:
            doc_kv = _quantize_pages(doc_kv, scope, 8)
        controller.set_concat_kv(doc_kv, scope, target_device=torch.device("cpu"))
        qa_ids = q_ids + ans_ids
        inp = torch.tensor([qa_ids], dtype=torch.long)
        pos = torch.arange(d_len, d_len + len(qa_ids), dtype=torch.long).unsqueeze(0)
        out = model(input_ids=inp, position_ids=pos)
        loss = _compute_weighted_ce_loss_with_offsets(
            torch,
            out.logits,
            qa_ids,
            "8443",
            [(0, 4)],
            len(q_ids),
            ["8443"],
            2.5,
        )
        assert loss is not None and math.isfinite(float(loss))
        loss.backward()
        opt.step()
        losses.append(float(loss.detach()))
        controller.set_off()
    controller.uninstall()

    final_norm = sum(float(l.self_attn.q_proj.weight.data.norm()) for l in model.layers)
    delta = abs(final_norm - init_norm)
    assert delta > 0.0, "expected trainable weights to move"

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "synthetic_smoke": True,
        "status": "ok",
        "scope": "smoke_1_4_5",
        "losses": losses,
        "weight_norm_delta": delta,
    }
    (out_dir / "train_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def train_mongrel_kv_lora(args: argparse.Namespace) -> Dict[str, Any]:
    if args.synthetic_smoke:
        return run_synthetic_smoke(args)

    import torch
    import torch.nn.functional as F
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from transformers.models.gemma4 import modeling_gemma4 as mg4

    if args.scope not in SCOPE_LAYERS:
        raise ValueError(f"Unknown --scope {args.scope!r}; expected one of {sorted(SCOPE_LAYERS)}")
    scope_layers = SCOPE_LAYERS[args.scope]

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    dtype = torch.bfloat16 if (args.bf16 and device.type == "cuda") else torch.float32

    sft_paths = [Path(p) for p in args.train_data]
    cf_train = Path(args.cf_train_data) if args.cf_train_data else None
    cf_bank = Path(args.cf_bank_data) if args.cf_bank_data else None
    examples = build_mongrel_kv_sft_examples(
        sft_paths=sft_paths,
        cf_train_path=cf_train,
        cf_bank_path=cf_bank,
        cf_mix_ratio=args.cf_mix_ratio,
        max_examples=args.max_examples,
        seed=args.seed,
    )
    if not examples:
        raise RuntimeError("No valid training examples extracted for MongrelKV LoRA SFT.")
    print(f"[mkv-lora] Loaded {len(examples)} examples | scope={args.scope} layers={scope_layers}")

    tokenizer = AutoTokenizer.from_pretrained(args.model, use_fast=True)
    if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
        tokenizer.pad_token = tokenizer.eos_token

    base_model = AutoModelForCausalLM.from_pretrained(
        args.model,
        dtype=dtype,
        device_map="auto" if device.type == "cuda" else None,
        trust_remote_code=False,
    )
    if device.type != "cuda":
        base_model.to(device)
    base_model.config.use_cache = False

    # Language-only LoRA targeting using the exact regex convention from train_approach1_lora.py (P1-10).
    target_modules = resolve_lora_target_modules(base_model, MODEL_PRESETS["nemotron-bolt-e4b"])
    lora_cfg = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=target_modules,
    )
    peft_model = get_peft_model(base_model, lora_cfg)
    peft_model.print_trainable_parameters()

    for pname, param in peft_model.named_parameters():
        if param.requires_grad and any(bad in pname for bad in MULTIMODAL_FROZEN_PREFIXES):
            raise RuntimeError(f"Forbidden multimodal parameter became trainable: {pname}")

    layers = _find_decoder_layers(peft_model)
    controller = MongrelKvController(
        layers=layers,
        apply_rotary_fn=mg4.apply_rotary_pos_emb,
        attention_fn=mg4.eager_attention_forward,
        sliding_window=512,
    )

    # Startup identity & long-context equivalence gates (matches P5.7 before spending GPU hours).
    peft_model.eval()
    sample_q = tokenizer(_build_question_prompt("What is the port of service alpha?"), return_tensors="pt").input_ids.to(device)
    with torch.no_grad():
        ref_logits = peft_model(input_ids=sample_q, use_cache=False).logits.float()
    controller.install()
    controller.set_off()
    with torch.no_grad():
        off_logits = peft_model(input_ids=sample_q, use_cache=False).logits.float()
    mem_off_diff = float((ref_logits - off_logits).abs().max().item())
    if mem_off_diff != 0.0:
        raise RuntimeError(f"[mkv-lora] mem_off identity FAILED: {mem_off_diff:.6e}")

    eq_seed = "Service alpha (port) is configured to 41827 in environment prod."
    eq_d_ids, eq_q_ids = build_paired_token_ids(tokenizer, " ".join([eq_seed] * 48), "What is the port of service alpha?")
    eq_full = torch.tensor([eq_d_ids + eq_q_ids], dtype=torch.long, device=device)
    controller.set_off()
    with torch.no_grad():
        eq_ref = peft_model(input_ids=eq_full, use_cache=False).logits[:, -1, :].float()
    eq_pages, eq_d_len = extract_doc_kv_pages_from_ids(peft_model, controller, eq_d_ids, str(device), SCOPE_LAYERS["full_0_23"])
    controller.set_concat_kv(eq_pages, SCOPE_LAYERS["full_0_23"], target_device=device)
    try:
        with torch.no_grad():
            eq_qt = torch.tensor([eq_q_ids], dtype=torch.long, device=device)
            eq_pos = torch.arange(eq_d_len, eq_d_len + eq_qt.shape[1], device=device).unsqueeze(0)
            eq_cat = peft_model(input_ids=eq_qt, position_ids=eq_pos, use_cache=True).logits[:, -1, :].float()
    finally:
        controller.set_off()
    eq_cos = float(F.cosine_similarity(eq_ref, eq_cat, dim=-1).item())
    if eq_d_len <= 512 or not math.isfinite(eq_cos) or eq_cos < 0.995:
        raise RuntimeError(f"[mkv-lora] long_context full_0_23 equiv FAILED (d_len={eq_d_len}, cos={eq_cos:.6f})")
    print(f"[mkv-lora] Startup gates PASS: mem_off=0.0, long_ctx d_len={eq_d_len} cos={eq_cos:.6f}")

    eos_ids = sorted(resolve_eos_token_ids(peft_model, tokenizer))
    eos_tok = eos_ids[0] if eos_ids else (tokenizer.eos_token_id or 1)

    trainable_params = [p for p in peft_model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=args.weight_decay)

    max_steps = max(1, int(args.max_steps))
    grad_accum = max(1, int(args.grad_accum_steps))
    warmup_steps = max(1, int(round(max_steps * args.warmup_ratio)))

    def _lr_for_step(step: int) -> float:
        if step < warmup_steps:
            return args.lr * float(step + 1) / float(warmup_steps)
        progress = float(step - warmup_steps) / float(max(1, max_steps - warmup_steps))
        return args.lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress))))

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    t_start = time.time()
    rng = random.Random(args.seed + 17)
    ex_idx = 0
    step_losses: List[float] = []
    skip_reasons: Counter[str] = Counter()

    peft_model.train()
    for step in range(max_steps):
        cur_lr = _lr_for_step(step)
        for pg in optimizer.param_groups:
            pg["lr"] = cur_lr

        optimizer.zero_grad(set_to_none=True)
        pending_losses: List[Any] = []

        for _ in range(grad_accum):
            if ex_idx >= len(examples):
                rng.shuffle(examples)
                ex_idx = 0
            ex = examples[ex_idx]
            ex_idx += 1

            try:
                safe_doc = _pack_doc_txt_safely(tokenizer, ex["doc_txt"], args.max_doc_tokens)
                if safe_doc is None:
                    skip_reasons["doc_unfit"] += 1
                    continue
                if safe_doc:
                    d_ids, q_ids = build_paired_chat_token_ids(tokenizer, safe_doc, ex["question"])
                else:
                    d_ids, q_ids = [], build_paired_chat_token_ids(tokenizer, "", ex["question"])[1]
            except Exception as exc:
                skip_reasons[f"tok_err:{type(exc).__name__}"] += 1
                continue

            if len(q_ids) + 17 > args.max_qa_tokens:
                skip_reasons["question_too_long"] += 1
                continue

            ans_enc = tokenizer(ex["answer"], add_special_tokens=False, return_offsets_mapping=True)
            ans_ids = [int(x) for x in ans_enc["input_ids"]]
            ans_offsets = [(int(a), int(b)) for a, b in ans_enc.get("offset_mapping", [])]
            if not ans_ids:
                skip_reasons["empty_answer"] += 1
                continue
            max_ans = args.max_qa_tokens - len(q_ids) - 1
            ans_ids = ans_ids[:max_ans] + [int(eos_tok)]
            ans_offsets = ans_offsets[:max_ans]
            qa_ids = q_ids + ans_ids

            if d_ids:
                peft_model.eval()
                with torch.no_grad():
                    doc_kv, d_len = extract_doc_kv_pages_from_ids(
                        peft_model, controller, d_ids, str(device), scope_layers
                    )
                peft_model.train()
                if args.quantize_kv_prob > 0.0 and rng.random() < args.quantize_kv_prob:
                    doc_kv = _quantize_pages(doc_kv, scope_layers, 8)
                controller.set_concat_kv(doc_kv, scope_layers, target_device=device)
                pos_ids = torch.arange(d_len, d_len + len(qa_ids), dtype=torch.long, device=device).unsqueeze(0)
                copied_syms = _extract_copied_symbols(safe_doc, ex["answer"])
            else:
                controller.set_off()
                pos_ids = torch.arange(0, len(qa_ids), dtype=torch.long, device=device).unsqueeze(0)
                copied_syms = []

            input_ids = torch.tensor([qa_ids], dtype=torch.long, device=device)
            cache_pos = torch.arange(0, len(qa_ids), dtype=torch.long, device=device)
            out = peft_model(
                input_ids=input_ids,
                position_ids=pos_ids,
                cache_position=cache_pos,
                use_cache=False,
            )
            loss = _compute_weighted_ce_loss_with_offsets(
                torch,
                out.logits,
                qa_ids,
                ex["answer"],
                ans_offsets,
                len(q_ids),
                copied_syms,
                args.symbol_loss_weight,
            )
            controller.set_off()
            if loss is None or not math.isfinite(float(loss.detach())):
                skip_reasons["non_finite_or_empty_loss"] += 1
                continue
            pending_losses.append(loss)

        if not pending_losses:
            continue
        # Normalize strictly by actual valid accumulation count (N-03).
        denom = float(len(pending_losses))
        accum_loss_val = 0.0
        for loss in pending_losses:
            (loss / denom).backward()
            accum_loss_val += float(loss.detach())
        torch.nn.utils.clip_grad_norm_(trainable_params, args.grad_clip)
        optimizer.step()

        mean_loss = accum_loss_val / denom
        step_losses.append(mean_loss)
        if (step + 1) % args.log_steps == 0 or step == 0 or step + 1 == max_steps:
            elapsed = time.time() - t_start
            print(
                f"[mkv-lora] step {step + 1}/{max_steps} loss={mean_loss:.4f} "
                f"lr={cur_lr:.2e} valid={len(pending_losses)}/{grad_accum} "
                f"skips={dict(skip_reasons.most_common(3))} elapsed={elapsed:.1f}s"
            )
        if args.save_steps > 0 and (step + 1) % args.save_steps == 0 and (step + 1) < max_steps:
            ckpt_dir = out_dir / f"checkpoint-{step + 1}"
            _save_adapter_checkpoint(
                peft_model,
                tokenizer,
                ckpt_dir,
                {
                    "scope": args.scope,
                    "layers": list(scope_layers),
                    "step": step + 1,
                    "loss": mean_loss,
                    "quantize_kv_prob": args.quantize_kv_prob,
                    "symbol_loss_weight": args.symbol_loss_weight,
                },
                summary_path=ckpt_dir / "checkpoint_summary.json",
            )

    controller.uninstall()
    if not step_losses:
        raise RuntimeError(
            f"[mkv-lora] Zero optimization steps completed! skip_reasons={dict(skip_reasons)}"
        )
    final_meta = {
        "model": args.model,
        "scope": args.scope,
        "layers": list(scope_layers),
        "steps": len(step_losses),
        "max_steps": max_steps,
        "grad_accum_steps": grad_accum,
        "lr": args.lr,
        "lora_r": args.lora_r,
        "lora_alpha": args.lora_alpha,
        "quantize_kv_prob": args.quantize_kv_prob,
        "symbol_loss_weight": args.symbol_loss_weight,
        "examples_loaded": len(examples),
        "skip_reasons": dict(skip_reasons),
        "mem_off_max_abs_diff": mem_off_diff,
        "long_context_equiv_d_len": eq_d_len,
        "long_context_equiv_cos": round(eq_cos, 6),
        "final_loss": step_losses[-1],
        "elapsed_s": round(time.time() - t_start, 2),
    }
    return _save_adapter_checkpoint(
        peft_model,
        tokenizer,
        out_dir / "adapter_final",
        final_meta,
        summary_path=out_dir / "train_summary.json",
    )


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Train MongrelKV-native QAT LoRA adapter.")
    p.add_argument("--model", default=DEFAULT_PRIMARY_MODEL)
    p.add_argument("--train-data", nargs="+", default=[], help="Approach 1 SFT JSONL(.gz) files")
    p.add_argument("--cf-train-data", default="", help="Optional v5 counterfactual train JSONL")
    p.add_argument("--cf-bank-data", default="", help="Optional v5 counterfactual bank JSONL(.gz)")
    p.add_argument("--cf-mix-ratio", type=float, default=0.15)
    p.add_argument("--max-examples", type=int, default=None)
    p.add_argument("--scope", default="fa_plus_22", choices=sorted(SCOPE_LAYERS))
    p.add_argument("--max-doc-tokens", type=int, default=2048)
    p.add_argument("--max-qa-tokens", type=int, default=512)
    p.add_argument("--quantize-kv-prob", type=float, default=0.5)
    p.add_argument("--symbol-loss-weight", type=float, default=2.5)
    p.add_argument("--lora-r", type=int, default=16)
    p.add_argument("--lora-alpha", type=int, default=32)
    p.add_argument("--lora-dropout", type=float, default=0.05)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--warmup-ratio", type=float, default=0.05)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--max-steps", type=int, default=800)
    p.add_argument("--grad-accum-steps", type=int, default=16)
    p.add_argument("--save-steps", type=int, default=200)
    p.add_argument("--log-steps", type=int, default=10)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--bf16", action="store_true", default=True)
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--output-dir", required=True)
    p.add_argument("--synthetic-smoke", action="store_true")
    return p


def main() -> int:
    args = build_arg_parser().parse_args()
    summary = train_mongrel_kv_lora(args)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
