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
import hashlib
import html
import json
import math
import random
import re
import sys
import time
from collections import Counter
from fractions import Fraction
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Set, Tuple

try:
    from memory_protocol import (
        VALID_ATTN_IMPLEMENTATIONS,
        find_mem_result_char_spans,
        format_mem_result,
        hf_from_pretrained_attn_kwargs,
        iter_jsonl,
        resolve_hf_attn_implementation,
    )
    from approach2_p57_dual_channel import (
        ABSTAIN_ANSWER,
        _build_question_prompt,
        _pack_evidence_hits_within_budget,
        _quantize_pages,
        build_paired_chat_token_ids,
        build_paired_token_ids,
        resolve_eos_token_ids,
        split_doc_ids_with_chunk_metadata,
        validate_and_hash_adapter_dir,
    )
    from approach2_p58_mongrel_kv import (
        MongrelKvController,
        SCOPE_LAYERS,
        detect_exact_nope_equal_gain_subspaces,
        extract_doc_kv_pages_from_ids,
        fit_exact_nope_key_rotation,
        fit_oscar_scales_and_value_rotation,
        fold_exact_nope_rk_into_qk_weights,
        fold_oscar_value_rotation_into_vo_weights,
        normalize_layer_kv_bits,
        parse_layer_bits_spec,
        quantize_dequantize_kv,
        quantize_pages_per_layer,
        replay_doc_kv_vjp,
        verify_startup_concat_kv_equivalence,
    )
    from approach2_v5_literal_channel import validate_v5_row_eligibility
    from eval_approach1 import extract_expected_symbols
    from train_approach1_lora import (
        DEFAULT_PRIMARY_MODEL,
        MODEL_PRESETS,
        MULTIMODAL_FROZEN_PREFIXES,
        _compute_symbol_token_weights,
        resolve_lora_target_modules,
    )
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from memory_protocol import (
        VALID_ATTN_IMPLEMENTATIONS,
        find_mem_result_char_spans,
        format_mem_result,
        hf_from_pretrained_attn_kwargs,
        iter_jsonl,
        resolve_hf_attn_implementation,
    )
    from approach2_p57_dual_channel import (
        ABSTAIN_ANSWER,
        _build_question_prompt,
        _pack_evidence_hits_within_budget,
        _quantize_pages,
        build_paired_chat_token_ids,
        build_paired_token_ids,
        resolve_eos_token_ids,
        split_doc_ids_with_chunk_metadata,
        validate_and_hash_adapter_dir,
    )
    from approach2_p58_mongrel_kv import (
        MongrelKvController,
        SCOPE_LAYERS,
        detect_exact_nope_equal_gain_subspaces,
        extract_doc_kv_pages_from_ids,
        fit_exact_nope_key_rotation,
        fit_oscar_scales_and_value_rotation,
        fold_exact_nope_rk_into_qk_weights,
        fold_oscar_value_rotation_into_vo_weights,
        normalize_layer_kv_bits,
        parse_layer_bits_spec,
        quantize_dequantize_kv,
        quantize_pages_per_layer,
        replay_doc_kv_vjp,
        verify_startup_concat_kv_equivalence,
    )
    from approach2_v5_literal_channel import validate_v5_row_eligibility
    from eval_approach1 import extract_expected_symbols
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
    """Preserve whitespace in fenced blocks and raw cited multiline excerpts."""
    raw = text or ""
    if "```" not in raw:
        cleaned = CONTROL_SPAN_RE.sub(" ", raw)
        if "\n" in cleaned.rstrip() and re.match(r"^\[mem:\d{5}\] ", cleaned):
            return cleaned.strip()
        cleaned = re.sub(r"[ \t]+", " ", cleaned)
        cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
        return cleaned.strip()
    parts = re.split(r"(```[^\n]*\n.*?\n```)", raw, flags=re.S)
    out_parts: List[str] = []
    for idx, part in enumerate(parts):
        if idx % 2 == 1:
            # Inside complete ```...``` block: preserve source code & literal tags verbatim.
            out_parts.append(part)
        else:
            cleaned = CONTROL_SPAN_RE.sub(" ", part)
            cleaned = re.sub(r"[ \t]+", " ", cleaned)
            cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
            out_parts.append(cleaned)
    return "".join(out_parts).strip()


def _strip_mem_result_envelope(doc_txt: str) -> str:
    """Convert `<mem_result ...>[mem:ID]...[/mem:ID]</mem_result>` into plain external-RAG blocks."""
    if not doc_txt:
        return ""
    blocks = _split_mem_result_blocks(doc_txt)
    if blocks:
        return "\n\n".join(blk.strip() for _, blk in blocks if blk.strip())
    stripped = re.sub(r"</?mem_result\b[^>]*>", "", doc_txt, flags=re.IGNORECASE)
    stripped = re.sub(r"\n{3,}", "\n\n", stripped)
    return stripped.strip()


def _leading_cite_close_token_pos(
    answer_text: str,
    ans_offsets: Sequence[Tuple[int, int]],
) -> Optional[int]:
    """Return the token index of the end of leading `[mem:ID]` citation(s) (including conjunction-
    or comma-separated multi-citations like `[mem:1] and [mem:5]`) when substantial answer text follows."""
    if not answer_text or not ans_offsets:
        return None
    m = re.match(
        r"^\s*\[mem:\d+\](?:(?:\s*(?:,\s*and\b|,|&|\band\b)\s*|\s+)\[mem:\d+\])*",
        answer_text,
        re.IGNORECASE,
    )
    if not m:
        return None
    tail = answer_text[m.end() :].strip()
    if len(tail) < 4:
        return None
    cite_end_char = m.end()
    last_idx: Optional[int] = None
    for idx, (st, en) in enumerate(ans_offsets):
        if int(en) <= int(st):
            continue
        if int(st) < cite_end_char:
            last_idx = idx
        else:
            break
    return last_idx


def resolve_protocol_echo_token_ids(tokenizer: Any) -> List[int]:
    """Return unique leading token IDs produced by `<mem_result` and `<mem_query`."""
    ids: List[int] = []
    seen: set[int] = set()
    for probe in ("<mem_result", "<mem_query"):
        toks = tokenizer(probe, add_special_tokens=False).input_ids
        if toks:
            tid = int(toks[0])
            if tid not in seen:
                seen.add(tid)
                ids.append(tid)
    return ids


def compute_unlikelihood_term(torch_mod: Any, logits_row: Any, banned_token_ids: Sequence[int]) -> Any:
    """Compute mean `-log(clamp(1 - softmax(logits_row)[tid], min=1e-6))` over valid banned IDs."""
    vsz = int(logits_row.shape[-1])
    valid = sorted({int(t) for t in banned_token_ids if 0 <= int(t) < vsz})
    if not valid:
        return logits_row.sum() * 0.0
    probs = torch_mod.softmax(logits_row.float(), dim=-1)
    idx = torch_mod.tensor(valid, dtype=torch_mod.long, device=logits_row.device)
    banned_probs = probs.index_select(-1, idx)
    return -torch_mod.log(torch_mod.clamp(1.0 - banned_probs, min=1e-6)).mean()


_CONCISE_PREAMBLE_PATTERNS = (
    re.compile(
        r"^\s*According to (\[mem:\d+\])(?:\s*\([^)]{1,160}\))?,\s*the answer is(?::\s*|\s+)(.+)$",
        re.S | re.I,
    ),
    re.compile(
        r"^\s*Resolving conflicting facts from (\[mem:\d+\]),\s*the latest valid answer is(?::\s*|\s+)(.+)$",
        re.S | re.I,
    ),
    re.compile(
        r"^\s*According to (\[mem:\d+\]),\s*the latest valid answer is(?::\s*|\s+)(.+)$",
        re.S | re.I,
    ),
)


def canonicalize_concise_answer_target(answer: str) -> Tuple[str, bool]:
    """Strip exact verbose SFT preambles into canonical `[mem:ID] <answer>` form.

    Leaves abstentions, already-concise `[mem:ID] <answer>` outputs, and arbitrary
    prose untouched (`changed=False`), and never returns an empty answer.
    """
    if not answer or not answer.strip():
        return answer, False
    for pat in _CONCISE_PREAMBLE_PATTERNS:
        m = pat.match(answer)
        if m:
            cite = m.group(1)
            rest = m.group(2).strip()
            if rest:
                return f"{cite} {rest}", True
    return answer, False


def _format_standalone_chunks_as_doc_txt(chunks: Sequence[Any]) -> str:
    """Convert standalone `chunks` list (strings or `{id, text/content}` dicts) into canonical `<mem_result>`."""
    blocks: List[str] = []
    for idx, ch in enumerate(chunks, start=1):
        if isinstance(ch, str):
            s = ch.strip()
            if not s:
                continue
            m = re.match(r"^\[mem:(\d+)([^\]]*)\]\s*(.*)$", s, re.S)
            if m is not None:
                cid, attrs, body = m.group(1), m.group(2), m.group(3).strip()
                if re.search(rf"\[/mem:{re.escape(cid)}\]\s*$", body):
                    blocks.append(s)
                else:
                    blocks.append(f"[mem:{cid}{attrs}]\n{body}\n[/mem:{cid}]")
            else:
                blocks.append(f"[mem:{idx}]\n{s}\n[/mem:{idx}]")
        elif isinstance(ch, Mapping):
            cid = str(ch.get("id") or ch.get("chunk_id") or idx).strip() or str(idx)
            body = str(ch.get("text") or ch.get("content") or "").strip()
            if body:
                blocks.append(f"[mem:{cid}]\n{body}\n[/mem:{cid}]")
    if not blocks:
        return ""
    return (
        f'<mem_result op="query" mode="hybrid" count="{len(blocks)}">\n'
        + "\n".join(blocks)
        + "\n</mem_result>"
    )


def _extract_from_sft_row(row: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Extract `(question, doc_txt, answer)` from chat (`messages`), `prompt`/`response`,
    or standalone `{question/query, doc_txt/chunks, answer}` rows (`P1-09` + Batch 5 `P0-1`).
    """
    if not isinstance(row, Mapping):
        return None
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
    if user_txt and asst_txt:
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
        ex_out: Dict[str, Any] = {
            "question": user_txt,
            "doc_txt": doc_txt,
            "answer": answer,
            "source": str(row.get("source") or "sft").strip() or "sft",
        }
        return _preserve_w20_example_metadata(row, ex_out)

    # Standalone `{question/query, doc_txt/chunks, answer}` schema (e.g. multidoc_conflict_sft, syn_tms).
    q_standalone = str(row.get("question") or row.get("query") or "").strip()
    a_raw = str(row.get("answer") or "").strip()
    d_raw = row.get("doc_txt")
    if isinstance(d_raw, str) and d_raw.strip():
        doc_standalone = d_raw.strip()
    elif isinstance(row.get("chunks"), list) and row.get("chunks"):
        doc_standalone = _format_standalone_chunks_as_doc_txt(row["chunks"])
    else:
        doc_standalone = ""
    if not (q_standalone and a_raw and doc_standalone):
        return None
    a_outside_fences = "".join(re.split(r"(```[^\n]*\n.*?\n```)", a_raw, flags=re.S)[::2])
    if "<mem_result" in a_outside_fences.lower():
        return None
    ans_standalone = _strip_control_spans(a_raw)
    if not ans_standalone:
        return None
    ex_standalone: Dict[str, Any] = {
        "question": q_standalone,
        "doc_txt": doc_standalone,
        "answer": ans_standalone,
        "source": str(row.get("source") or "sft").strip() or "sft",
    }
    return _preserve_w20_example_metadata(row, ex_standalone)


def _preserve_w20_example_metadata(row: Mapping[str, Any], ex: Dict[str, Any]) -> Dict[str, Any]:
    """Preserve validated W20 + Batch 5 source/domain/support metadata through SFT ingestion paths."""
    meta = row.get("metadata") if isinstance(row.get("metadata"), Mapping) else {}
    for src in (meta, row):
        raw_bridge = src.get("bridge_doc_ids")
        if isinstance(raw_bridge, (list, tuple)):
            cleaned = [str(x).strip() for x in raw_bridge if str(x).strip()]
            if cleaned:
                ex["bridge_doc_ids"] = cleaned
        raw_req = src.get("required_chunk_ids")
        if isinstance(raw_req, (list, tuple)):
            ex["required_chunk_ids"] = [str(x).strip() for x in raw_req if str(x).strip()]
        raw_fspans = src.get("fact_spans")
        if isinstance(raw_fspans, (list, tuple)):
            cleaned_fs = [str(x).strip() for x in raw_fspans if str(x).strip()]
            if cleaned_fs:
                ex["fact_spans"] = cleaned_fs
        raw_forbid = src.get("forbidden_values")
        if isinstance(raw_forbid, (list, tuple)):
            cleaned_fb = [str(x).strip() for x in raw_forbid if str(x).strip()]
            if cleaned_fb:
                ex["forbidden_values"] = cleaned_fb
        for skey in (
            "id",
            "source",
            "domain",
            "family",
            "subkind",
            "minimal_pair_id",
            "minimal_pair_role",
            "twin_pair_id",
            "twin_role",
        ):
            val = src.get(skey)
            if isinstance(val, str) and val.strip():
                ex[skey] = val.strip()
        for bkey in ("is_hard_positive", "sparse_needle", "is_abstain", "abstain", "raw_qa_format"):
            if bkey in src and isinstance(src.get(bkey), bool):
                ex[bkey] = bool(src.get(bkey))
    return ex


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
    if rows and not bank:
        raise ValueError("Counterfactual bank is required and must be non-empty when cf_train_path has rows")
    if bank:
        validate_v5_row_eligibility(rows, bank, expected_split="train")

    positive_conds = frozenset({"current_a", "historical_a", "override_b", "alt_c"})
    abstain_conds = frozenset({"retire_b", "unauthorized", "neg_unrelated_doc"})
    examples: List[Dict[str, str]] = []
    for row in rows:
        cond = str(row.get("condition") or "")
        if cond not in positive_conds and cond not in abstain_conds:
            raise ValueError(f"Counterfactual row id={row.get('id')} has unrecognized condition={cond!r}")
        q_txt = str(row.get("question") or "").strip()
        if not q_txt:
            continue
        eligible_ids = [int(x) for x in (row.get("eligible_ids") or [])]
        is_abstain = cond in abstain_conds or bool(row.get("expect_abstain"))
        if not is_abstain and not eligible_ids:
            raise ValueError(f"Positive counterfactual row id={row.get('id')} cond={cond!r} missing eligible_ids")
        # Codex R10B P1-05: fail-closed check on EVERY consumed doc (explicit split, tenant, state)
        # and verify gold_doc_id remains inside the consumed slice for positive rows.
        consumed_ids = eligible_ids[:5]
        if not is_abstain:
            gold_id = row.get("gold_doc_id")
            if gold_id is None or int(gold_id) not in consumed_ids:
                raise ValueError(
                    f"Positive counterfactual row id={row.get('id')} cond={cond!r} gold_doc_id={gold_id!r} not in consumed eligible_ids={consumed_ids}"
                )
        for did in consumed_ids:
            rec = bank.get(did)
            if not rec:
                raise ValueError(f"Counterfactual row id={row.get('id')} references missing eligible doc id={did}")
            if rec.get("split") != "train":
                raise ValueError(
                    f"Counterfactual row id={row.get('id')} cond={cond!r} references non-train eligible doc id={did} (split={rec.get('split')!r})"
                )
            tid_raw = rec.get("tenant_id")
            if isinstance(tid_raw, bool) or tid_raw is None or int(tid_raw) != 1:
                raise ValueError(
                    f"Counterfactual row id={row.get('id')} cond={cond!r} references unauthorized/missing tenant doc id={did} (tenant_id={tid_raw!r})"
                )
            state = str(rec.get("state") or "")
            if cond in ("current_a", "historical_a"):
                if state not in ("active", "superseded"):
                    raise ValueError(
                        f"Counterfactual row id={row.get('id')} cond={cond!r} doc id={did} invalid state={state!r}"
                    )
            elif cond in ("override_b", "alt_c"):
                if state != "active":
                    raise ValueError(
                        f"Counterfactual row id={row.get('id')} cond={cond!r} doc id={did} must be active (got {state!r})"
                    )
        docs: List[str] = []
        for did in consumed_ids:
            rec = bank[did]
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


def _is_odd_rank_cited_example(doc_txt: str, answer: str) -> bool:
    """Return True iff `doc_txt` has >=2 `[mem:ID]` blocks and any cited ID sits at an odd index."""
    blocks = _split_mem_result_blocks(doc_txt)
    if len(blocks) < 2:
        return False
    cited = set(_MEM_CITE_ID_RE.findall(str(answer or "")))
    if not cited:
        return False
    return any((idx % 2 == 1) and (bid in cited) for idx, (bid, _) in enumerate(blocks))


def _is_symbol_substring_collision(cand: str, ref_syms: Sequence[str]) -> bool:
    """Return True if `cand` is a case-insensitive substring or superstring of any ref symbol."""
    cl = cand.lower()
    for rs in ref_syms:
        rl = str(rs or "").lower()
        if not rl:
            continue
        if cl in rl or rl in cl:
            return True
    return False


# Training-only PascalCase identifier detector (e.g. DenoTargetPlugin, AlphaSymbol,
# TabletSplitExecutor) without matching ordinary TitleCase prose (The, Session, Answer).
# Kept strictly separate from eval_approach1.SYMBOL_TOKEN_RE to preserve historical eval parity.
_TRAIN_PASCAL_SYMBOL_RE = re.compile(r"\b[A-Z][a-z]+[A-Z][A-Za-z0-9_]*\b")


def extract_train_exact_symbols(text: str) -> List[str]:
    """Training-only exact-identifier extractor including PascalCase symbols."""
    s = str(text or "")
    if not s:
        return []
    syms = set(extract_expected_symbols(s))
    syms.update(_TRAIN_PASCAL_SYMBOL_RE.findall(s))
    return sorted(syms)


def _extract_slot0_distractor_literals(
    doc_txt: str,
    answer: str,
    max_literals: int = 8,
) -> List[str]:
    """Extract distinctive literal tokens from slot-0 when gold cited block is NOT slot 0.

    Returns identifiers / >=4-digit numerics appearing in the slot-0 block body that:
    - are absent from both the answer text and any cited block body,
    - have zero substring/superstring collision with any gold or answer symbol, and
    - are ranked by `(slot0_exclusive_vs_other_blocks, len(tok), tok)` rather than alphabetically.
    """
    blocks = _split_mem_result_blocks(doc_txt)
    if len(blocks) < 2:
        return []
    ans_str = str(answer or "")
    cited = set(_MEM_CITE_ID_RE.findall(ans_str))
    if not cited:
        return []
    slot0_id, slot0_blk = blocks[0]
    if slot0_id in cited:
        return []
    gold_bodies = "\n".join(blk for bid, blk in blocks if bid in cited)
    other_bodies = "\n".join(blk for _idx, (bid, blk) in enumerate(blocks[1:]) if bid not in cited)
    ans_syms = set(extract_train_exact_symbols(ans_str)) | set(_NUMERIC_LITERAL_RE.findall(ans_str))
    gold_syms = set(extract_train_exact_symbols(gold_bodies)) | set(_NUMERIC_LITERAL_RE.findall(gold_bodies))
    other_syms = set(extract_train_exact_symbols(other_bodies)) | set(_NUMERIC_LITERAL_RE.findall(other_bodies))
    protected_syms = list(ans_syms | gold_syms)
    slot0_body = re.sub(r"^\[mem:[^\]]+\]\s*|\s*\[/mem:[^\]]+\]$", "", slot0_blk)
    raw_cands = set(extract_train_exact_symbols(slot0_body)) | set(_NUMERIC_LITERAL_RE.findall(slot0_body))
    ans_lower = ans_str.lower()
    ranked_cands = sorted(
        raw_cands,
        key=lambda t: (0 if t not in other_syms else 1, -len(t), t),
    )
    out: List[str] = []
    for tok in ranked_cands:
        if len(tok) < 4 or tok in cited or tok in ans_syms or tok in gold_syms:
            continue
        if tok in ans_str or tok.lower() in ans_lower:
            continue
        if _is_symbol_substring_collision(tok, protected_syms):
            continue
        out.append(tok)
        if len(out) >= max_literals:
            break
    return out


_SIBLING_PROPER_NOUN_RE = re.compile(
    r"\b(?:[A-Z]{2,}|[A-Z][a-z]{2,})(?:\s+(?:[A-Z]{2,}|[A-Z][a-z]{2,})){0,2}\b"
)
_SIBLING_STOPWORDS: frozenset[str] = frozenset(
    {
        "session",
        "user",
        "assistant",
        "the",
        "this",
        "that",
        "these",
        "those",
        "there",
        "their",
        "here",
        "where",
        "when",
        "what",
        "which",
        "while",
        "after",
        "before",
        "during",
        "since",
        "until",
        "today",
        "yesterday",
        "tomorrow",
        "earlier",
        "later",
        "last",
        "next",
        "just",
        "also",
        "then",
        "first",
        "second",
        "third",
        "finally",
        "originally",
        "instead",
        "however",
        "because",
        "monday",
        "tuesday",
        "wednesday",
        "thursday",
        "friday",
        "saturday",
        "sunday",
        "january",
        "february",
        "march",
        "april",
        "may",
        "june",
        "july",
        "august",
        "september",
        "october",
        "november",
        "december",
        "service",
        "record",
        "note",
        "answer",
        "question",
        "sure",
        "yes",
        "great",
        "thanks",
        "thank",
        "please",
        "hello",
    }
)


def _extract_named_entity_candidates(text: str) -> Set[str]:
    """Extract proper-noun/named-entity phrases (e.g. 'TD Garden', 'Triple Sec', 'Absinthe')
    while excluding sentence-initial dialogue/calendar stopwords."""
    cands: Set[str] = set()
    for m in _SIBLING_PROPER_NOUN_RE.finditer(text or ""):
        phrase = m.group(0).strip()
        if len(phrase) < 3:
            continue
        parts = phrase.split()
        # Strip leading stopword if a multi-word match started at sentence start (e.g. "The Xfinity Center").
        while parts and parts[0].lower() in _SIBLING_STOPWORDS:
            parts.pop(0)
        if not parts:
            continue
        cleaned = " ".join(parts)
        if len(cleaned) < 3:
            continue
        if len(parts) == 1 and parts[0].lower() in _SIBLING_STOPWORDS:
            continue
        if all(p.lower() in _SIBLING_STOPWORDS for p in parts):
            continue
        cands.add(cleaned)
    return cands


def _extract_within_gold_sibling_literals(
    doc_txt: str,
    answer: str,
    max_literals: int = 8,
    extra_fact_spans: Optional[Sequence[str]] = None,
) -> List[str]:
    """Extract non-answer sibling identifiers, 1-digit+ numerics, and named entities from the
    cited gold block(s) itself.

    Targets Mechanism B & Step 2 same-cite fact flips (right `[mem:ID]` cited, wrong sibling
    number/entity copied, e.g. `3 -> 2`, `Xfinity Center -> TD Garden`, `Absinthe -> Triple Sec`).
    Uses boundary-aware checks for short numeric literals so `"2"` does not falsely collide with
    `"2024"` or `"[mem:12]"`, while strictly guarding against answer collisions.
    """
    blocks = _split_mem_result_blocks(doc_txt)
    if not blocks:
        return []
    ans_str = str(answer or "")
    cited = set(_MEM_CITE_ID_RE.findall(ans_str))
    if not cited:
        return []
    gold_bodies = "\n".join(
        re.sub(r"^\[mem:[^\]]+\]\s*|\s*\[/mem:[^\]]+\]$", "", blk)
        for bid, blk in blocks
        if bid in cited
    )
    if not gold_bodies.strip():
        return []
    ans_no_cite = re.sub(r"\[/?mem:[^\]]*\]", " ", ans_str)
    ans_exact_syms = set(extract_train_exact_symbols(ans_no_cite))
    ans_nums = set(_NUMERIC_LITERAL_RE.findall(ans_no_cite))
    ans_entities = _extract_named_entity_candidates(ans_no_cite)
    ans_fact_spans = {str(s).strip() for s in (extra_fact_spans or ()) if str(s or "").strip()}
    ans_syms = ans_exact_syms | ans_nums | ans_entities | ans_fact_spans
    if not ans_syms:
        return []
    non_num_ans_syms = [s for s in ans_syms if not s.isdigit()]
    gold_exact = set(extract_train_exact_symbols(gold_bodies))
    gold_nums = set(_NUMERIC_LITERAL_RE.findall(gold_bodies))
    gold_entities = _extract_named_entity_candidates(gold_bodies)
    gold_cands = gold_exact | gold_nums | gold_entities
    ans_no_cite_lower = ans_no_cite.lower()
    ranked = sorted(gold_cands, key=lambda t: (-len(t), t))
    out: List[str] = []
    for tok in ranked:
        if tok in cited or tok in ans_syms:
            continue
        if tok.isdigit():
            if len(tok) < 1:
                continue
            if tok in ans_nums:
                continue
            if re.search(rf"(?<![A-Za-z0-9_]){re.escape(tok)}(?![A-Za-z0-9_])", ans_no_cite):
                continue
            # Also skip numbers that only appear as a date component (YYYY-MM-DD) unless answer is numeric.
            if (not ans_nums) and len(tok) <= 4:
                continue
        else:
            if len(tok) < 3:
                continue
            if tok in ans_no_cite or tok.lower() in ans_no_cite_lower:
                continue
            if _is_symbol_substring_collision(tok, non_num_ans_syms):
                continue
        out.append(tok)
        if len(out) >= max_literals:
            break
    return out


def _extract_slot0_cite_decoy_target(
    doc_txt: str,
    answer: str,
) -> Optional[Tuple[int, int, str, str]]:
    """When answer leads with `[mem:{gold_id}]` and `slot0_id` is an uncited decoy,
    return `(id_char_start, id_char_end, gold_id, slot0_id)` so citation UL penalizes
    ONLY the decoy-specific ID digit tokens (never the shared `[mem:` prefix).
    """
    blocks = _split_mem_result_blocks(doc_txt)
    if len(blocks) < 2:
        return None
    ans_str = str(answer or "")
    cited = set(_MEM_CITE_ID_RE.findall(ans_str))
    if not cited:
        return None
    slot0_id = str(blocks[0][0])
    if slot0_id in cited:
        return None
    m = re.match(r"^\s*\[mem:(\d+)\]", ans_str)
    if not m:
        return None
    gold_id = m.group(1)
    if gold_id == slot0_id:
        return None
    return (int(m.start(1)), int(m.end(1)), gold_id, slot0_id)


_STAGE1_FORBIDDEN_EVAL_MARKERS: Tuple[str, ...] = (
    "longmemeval",
    "hotpotqa",
    "2wiki",
    "longbench",
    "locomo",
    "locked_eval",
    "locked_120",
    "locked_372",
    "gencap",
)
_STAGE1_LEAKAGE_KEYS: Tuple[str, ...] = (
    "source",
    "domain",
    "id",
    "question_id",
    "sample_id",
    "dataset",
    "benchmark",
)


def assert_disjoint_stage1_nearmiss_source(
    *,
    path_str: str = "",
    row: Optional[Mapping[str, Any]] = None,
    context: str = "",
) -> None:
    """Fail-closed eval-leakage guard for Stage-1 `--nearmiss-prose-qa-jsonl` paths & rows (`#1104`)."""
    if path_str:
        p_low = str(path_str).lower()
        for marker in _STAGE1_FORBIDDEN_EVAL_MARKERS:
            if marker in p_low:
                raise ValueError(
                    f"Refusing eval-named --nearmiss-prose-qa-jsonl path {path_str!r} "
                    f"(matched forbidden marker {marker!r})"
                )
    if row is not None:
        meta = row.get("metadata") if isinstance(row.get("metadata"), Mapping) else {}
        for src_map in (row, meta):
            for key in _STAGE1_LEAKAGE_KEYS:
                val = str(src_map.get(key) or "").strip().lower()
                if not val:
                    continue
                for marker in _STAGE1_FORBIDDEN_EVAL_MARKERS:
                    if marker in val:
                        raise ValueError(
                            f"Refusing eval-tagged --nearmiss-prose-qa-jsonl row "
                            f"({context or 'row'}: {key}={val!r}, matched {marker!r})"
                        )


def canonicalize_abstain_target_if_needed(
    ex: Dict[str, Any],
    *,
    canonicalize_abstain_targets: bool,
) -> bool:
    """Batch 8 Stage-1 (`#1104`): rewrite any abstention row (`v4_empty_abstain`,
    `v4_irrelevant_abstain`, etc.) to canonical `ABSTAIN_ANSWER` (`'I cannot determine...'`)
    so 100% of abstention rows fire `--w20-abstain-token2-margin-weight` and zero Stage-1 CE
    rows train `'I do'` against it!
    """
    if not bool(canonicalize_abstain_targets):
        return False
    if not _is_abstention_example(ex):
        return False
    cur = str(ex.get("answer") or "").strip()
    if cur == ABSTAIN_ANSWER:
        return False
    ex["answer"] = ABSTAIN_ANSWER
    return True


def compute_stage1_nearmiss_step_quota(
    grad_accum_steps: int,
    batch_fraction: float,
    has_nearmiss_pool: bool,
) -> int:
    """Compute exact per-step microbatch quota reserved for `--nearmiss-prose-qa-jsonl` (`#1104`)."""
    n_mb = max(1, int(grad_accum_steps))
    frac = float(batch_fraction)
    if not math.isfinite(frac) or frac < 0.0 or frac > 1.0:
        raise ValueError(
            f"--nearmiss-prose-qa-batch-fraction must be in [0.0, 1.0] (got {batch_fraction!r})"
        )
    if not bool(has_nearmiss_pool) or frac <= 0.0:
        return 0
    return max(1, min(n_mb, int(round(float(n_mb) * frac))))


def build_stratified_nearmiss_prose_qa_pool(
    rows: Sequence[Dict[str, Any]],
    *,
    rng: Optional[random.Random] = None,
) -> List[Dict[str, Any]]:
    """Proportional deficit-weighted stratification across source buckets (`#1237` P1 fix).

    Preserves EVERY source bucket's exact file-level frequency across EVERY prefix of the
    emitted pool (within +/-1 row per bucket via exact integer Bresenham deficit scheduling),
    preventing rare abstain buckets from being 10x oversampled in early steps while reducing to
    exact 1:1 round-robin (in `preferred_order`) whenever buckets have equal size!
    """
    if not rows:
        return []
    r = rng if rng is not None else random.Random(42)
    by_src: Dict[str, List[Dict[str, Any]]] = {}
    for item in rows:
        src = str(item.get("source") or "nearmiss_prose_qa").strip() or "nearmiss_prose_qa"
        by_src.setdefault(src, []).append(dict(item))
    preferred_order = (
        "commercial_multisession_dialogue_qa",
        "commercial_singlesession_dialogue_qa",
        "commercial_multisession_dialogue_abs",
        "commercial_bridge2hop_prose_qa",
        "bridge2hop_prose_qa",
        "commercial_concise_prose_qa",
        "squad2_prose_qa",
        "commercial_nearmiss_abs",
        "nearmiss_abs_twin",
        "nearmiss_pos_twin",
        "squad2_nearmiss_abs",
    )
    keys = [k for k in preferred_order if k in by_src]
    for k in sorted(by_src):
        if k not in keys:
            keys.append(k)
    for k in keys:
        r.shuffle(by_src[k])
    total = len(rows)
    sizes = {k: len(by_src[k]) for k in keys}
    cursors = {k: 0 for k in keys}
    out: List[Dict[str, Any]] = []
    for step in range(total):
        best_k: Optional[str] = None
        best_def: Optional[int] = None
        step1 = step + 1
        for k in keys:
            if cursors[k] >= sizes[k]:
                continue
            deficit = step1 * sizes[k] - cursors[k] * total
            if best_def is None or deficit > best_def:
                best_def = deficit
                best_k = k
        if best_k is None:
            break
        out.append(by_src[best_k][cursors[best_k]])
        cursors[best_k] += 1
    return out


def build_mongrel_kv_sft_examples(
    sft_paths: Sequence[Path],
    cf_train_path: Optional[Path] = None,
    cf_bank_path: Optional[Path] = None,
    cf_mix_ratio: float = 0.15,
    max_examples: Optional[int] = None,
    seed: int = 42,
    concise_answer_targets: bool = False,
    concise_target_upsample: int = 1,
    extra_sft_paths: Optional[Sequence[Path]] = None,
    extra_sft_upsample: int = 1,
    odd_rank_upsample: int = 1,
    canonicalize_abstain_targets: bool = False,
    stats_out: Optional[Dict[str, int]] = None,
) -> List[Dict[str, str]]:
    """Load and deterministically mix Approach 1 SFT + optional extra SFT + counterfactual rows."""
    if concise_target_upsample < 1 or concise_target_upsample > 8:
        raise ValueError(
            f"concise_target_upsample must be in 1..=8 (got {concise_target_upsample})"
        )
    if extra_sft_upsample < 1 or extra_sft_upsample > 8:
        raise ValueError(
            f"extra_sft_upsample must be in 1..=8 (got {extra_sft_upsample})"
        )
    if odd_rank_upsample < 1 or odd_rank_upsample > 8:
        raise ValueError(
            f"odd_rank_upsample must be in 1..=8 (got {odd_rank_upsample})"
        )
    rng = random.Random(seed)
    sft_rows: List[Dict[str, str]] = []
    concise_applied = 0
    abstain_canon_applied = 0
    for p in sft_paths:
        if not p.is_file():
            raise FileNotFoundError(f"SFT file does not exist: {p}")
        file_rows = 0
        for row in iter_jsonl(p):
            ex = _extract_from_sft_row(row)
            if ex is not None:
                file_rows += 1
                ex.setdefault("source_file", p.stem)
                if canonicalize_abstain_targets and canonicalize_abstain_target_if_needed(
                    ex, canonicalize_abstain_targets=True
                ):
                    abstain_canon_applied += 1
                if concise_answer_targets:
                    new_ans, changed = canonicalize_concise_answer_target(ex["answer"])
                    if changed:
                        ex["answer"] = new_ans
                        concise_applied += 1
                        for _ in range(concise_target_upsample):
                            sft_rows.append(dict(ex))
                        continue
                sft_rows.append(ex)
        if file_rows == 0:
            raise ValueError(f"SFT file yielded zero usable rows: {p}")
    extra_loaded = 0
    extra_used = 0
    if extra_sft_paths:
        for ep in extra_sft_paths:
            if not ep.is_file():
                raise FileNotFoundError(f"Extra SFT file does not exist: {ep}")
            file_rows = 0
            for row in iter_jsonl(ep):
                ex = _extract_from_sft_row(row)
                if ex is not None:
                    file_rows += 1
                    extra_loaded += 1
                    if ex.get("source") == "sft":
                        ex["source"] = "extra_sft"
                    ex.setdefault("source_file", ep.stem)
                    if canonicalize_abstain_targets and canonicalize_abstain_target_if_needed(
                        ex, canonicalize_abstain_targets=True
                    ):
                        abstain_canon_applied += 1
                    if concise_answer_targets:
                        new_ans, changed = canonicalize_concise_answer_target(ex["answer"])
                        if changed:
                            ex["answer"] = new_ans
                    for _ in range(extra_sft_upsample):
                        sft_rows.append(dict(ex))
                        extra_used += 1
            if file_rows == 0:
                raise ValueError(f"Extra SFT file yielded zero usable rows: {ep}")
    odd_rank_upsampled = 0
    if odd_rank_upsample > 1:
        extra_odd: List[Dict[str, str]] = []
        for ex in sft_rows:
            if _is_odd_rank_cited_example(ex.get("doc_txt", ""), ex.get("answer", "")):
                odd_rank_upsampled += 1
                for _ in range(odd_rank_upsample - 1):
                    extra_odd.append(dict(ex))
        sft_rows.extend(extra_odd)
    if stats_out is not None:
        stats_out["concise_targets_applied"] = concise_applied
        stats_out["concise_target_upsample"] = concise_target_upsample
        stats_out["abstain_targets_canonicalized"] = abstain_canon_applied
        stats_out["extra_sft_rows_loaded"] = extra_loaded
        stats_out["extra_sft_rows_used"] = extra_used
        stats_out["extra_sft_upsample"] = extra_sft_upsample
        stats_out["odd_rank_upsampled"] = odd_rank_upsampled
        stats_out["odd_rank_upsample"] = odd_rank_upsample
    rng.shuffle(sft_rows)

    cf_rows: List[Dict[str, str]] = []
    if cf_mix_ratio < 0.0 or cf_mix_ratio >= 1.0:
        if cf_mix_ratio == 1.0 and not sft_rows and max_examples:
            pass
        else:
            raise ValueError(
                f"cf_mix_ratio must satisfy 0.0 <= cf_mix_ratio < 1.0 (got {cf_mix_ratio})"
            )
    if cf_train_path is not None:
        if not cf_train_path.is_file():
            raise FileNotFoundError(f"Counterfactual train file does not exist: {cf_train_path}")
        if cf_bank_path is not None and not cf_bank_path.is_file():
            raise FileNotFoundError(f"Counterfactual bank file does not exist: {cf_bank_path}")
        if cf_mix_ratio > 0.0:
            cf_rows = _extract_cf_examples(cf_train_path, cf_bank_path)
            if not cf_rows:
                raise ValueError(f"Counterfactual train file yielded zero usable rows: {cf_train_path}")
            rng.shuffle(cf_rows)

    if max_examples is not None and max_examples > 0:
        n_cf = min(len(cf_rows), int(round(max_examples * cf_mix_ratio))) if cf_rows else 0
        n_sft = max(0, max_examples - n_cf)
        picked_sft = sft_rows[:n_sft]
        picked_cf = cf_rows[:n_cf]
        mixed = picked_sft + picked_cf
    elif cf_rows:
        if not sft_rows:
            picked_sft = []
            picked_cf = list(cf_rows)
        else:
            picked_sft = list(sft_rows)
            target_cf = int(round(len(sft_rows) * cf_mix_ratio / (1.0 - cf_mix_ratio)))
            picked_cf = (cf_rows * ((target_cf // max(1, len(cf_rows))) + 1))[:target_cf]
        mixed = picked_sft + picked_cf
    else:
        picked_sft = list(sft_rows)
        picked_cf = []
        mixed = picked_sft

    print(
        f"[mkv-lora] Dataset mix: sft={len(picked_sft)} cf={len(picked_cf)} total={len(mixed)} "
        f"(cf_mix_ratio={cf_mix_ratio})"
    )
    rng.shuffle(mixed)
    return mixed


def parse_max_abstain_frac(raw: Optional[float]) -> Optional[Fraction]:
    """Validate `--max-abstain-frac` in [0.0, 1.0] and convert to an exact rational `Fraction`."""
    if raw is None:
        return None
    val = float(raw)
    if not math.isfinite(val) or val < 0.0 or val > 1.0:
        raise ValueError(f"--max-abstain-frac must be finite in [0.0, 1.0] (got {raw!r})")
    return Fraction(str(raw))


def cap_post_mix_abstain_rows(
    rows: Sequence[Dict[str, Any]],
    max_abstain_frac: Optional[float],
    *,
    seed: int = 42,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Stage 1 pre-loop post-mix abstention cap (`#1432`).

    Deterministically drops excess abstain rows (CF first, then extra/non-base SFT, then base SFT)
    using exact rational arithmetic so ``post_cap_abstain / post_cap_total <= Fraction(str(cap))``
    holds strictly after dropping. Fails closed if ``cap < 1.0`` and zero positive rows exist.
    """
    all_rows = [dict(r) for r in rows]
    positives: List[Dict[str, Any]] = []
    abstains: List[Dict[str, Any]] = []
    for r in all_rows:
        if _is_abstention_example(r):
            abstains.append(r)
        else:
            positives.append(r)
    pre_total = len(all_rows)
    pre_abs = len(abstains)
    cap = parse_max_abstain_frac(max_abstain_frac)
    if cap is None or pre_abs == 0 or cap >= Fraction(1, 1):
        return all_rows, {
            "max_abstain_frac": None if cap is None else float(max_abstain_frac),
            "pre_cap_total": pre_total,
            "pre_cap_abstain": pre_abs,
            "dropped_abstain": 0,
            "post_cap_total": pre_total,
            "post_cap_abstain": pre_abs,
        }
    n_pos = len(positives)
    if n_pos == 0:
        raise ValueError(
            f"--max-abstain-frac={max_abstain_frac} cannot be satisfied on an all-abstention pool "
            f"(pre_cap_abstain={pre_abs}, pre_cap_total={pre_total})"
        )
    max_keep = 0 if cap == 0 else int((cap * n_pos) // (Fraction(1, 1) - cap))
    if pre_abs <= max_keep:
        return all_rows, {
            "max_abstain_frac": float(max_abstain_frac),
            "pre_cap_total": pre_total,
            "pre_cap_abstain": pre_abs,
            "dropped_abstain": 0,
            "post_cap_total": pre_total,
            "post_cap_abstain": pre_abs,
        }
    # Drop priority: CF first, then extra/non-base SFT, then base SFT last.
    rng = random.Random(int(seed) ^ 0xAB57A11)
    cf_abs: List[Dict[str, Any]] = []
    extra_abs: List[Dict[str, Any]] = []
    base_abs: List[Dict[str, Any]] = []
    for r in abstains:
        src = str(r.get("source") or "")
        if src.startswith("cf:"):
            cf_abs.append(r)
        elif src == "sft":
            base_abs.append(r)
        else:
            extra_abs.append(r)
    rng.shuffle(cf_abs)
    rng.shuffle(extra_abs)
    rng.shuffle(base_abs)
    # Keep priority is the exact reverse of drop priority: base SFT first, then extra, then CF.
    keep_ordered = base_abs + extra_abs + cf_abs
    kept_abs = keep_ordered[:max_keep]
    dropped = pre_abs - len(kept_abs)
    out = positives + kept_abs
    random.Random(int(seed) ^ 0x51C3CA9).shuffle(out)
    if out and Fraction(len(kept_abs), len(out)) > cap:
        raise AssertionError("Post-cap abstain ratio unexpectedly exceeded rational cap")
    return out, {
        "max_abstain_frac": float(max_abstain_frac),
        "pre_cap_total": pre_total,
        "pre_cap_abstain": pre_abs,
        "dropped_abstain": dropped,
        "post_cap_total": len(out),
        "post_cap_abstain": len(kept_abs),
    }


def cap_post_mix_abstain_pools(
    examples: Sequence[Dict[str, Any]],
    nearmiss_examples: Sequence[Dict[str, Any]],
    max_abstain_frac: Optional[float],
    *,
    seed: int = 42,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, Any]]:
    """Stage 1 joint pre-loop abstention cap across `examples` + `nearmiss_examples` (`#1465` P0-1).

    Guarantees ``post_cap_abstain / post_cap_total <= Fraction(str(max_abstain_frac))`` jointly
    even when `nearmiss_examples` is 100% abstentions (`nm_has_pos == False`), dropping CF first,
    then extra/nearmiss abstentions, then base SFT abstentions.
    """
    ex_list = [dict(r) for r in examples]
    nm_list = [dict(r) for r in nearmiss_examples]
    ex_pos = [r for r in ex_list if not _is_abstention_example(r)]
    ex_abs = [r for r in ex_list if _is_abstention_example(r)]
    nm_pos = [r for r in nm_list if not _is_abstention_example(r)]
    nm_abs = [r for r in nm_list if _is_abstention_example(r)]
    pre_total = len(ex_list) + len(nm_list)
    pre_abs = len(ex_abs) + len(nm_abs)
    cap = parse_max_abstain_frac(max_abstain_frac)
    if cap is None or pre_abs == 0 or cap >= Fraction(1, 1):
        return ex_list, nm_list, {
            "max_abstain_frac": None if cap is None else float(max_abstain_frac),
            "pre_cap_total": pre_total,
            "pre_cap_abstain": pre_abs,
            "dropped_abstain": 0,
            "post_cap_total": pre_total,
            "post_cap_abstain": pre_abs,
        }
    n_pos_all = len(ex_pos) + len(nm_pos)
    if n_pos_all == 0:
        raise ValueError(
            f"--max-abstain-frac={max_abstain_frac} cannot be satisfied with zero positive rows "
            f"(pre_cap_abstain={pre_abs}, pre_cap_total={pre_total})"
        )
    max_keep = 0 if cap == 0 else int((cap * n_pos_all) // (Fraction(1, 1) - cap))
    if pre_abs <= max_keep:
        return ex_list, nm_list, {
            "max_abstain_frac": float(max_abstain_frac),
            "pre_cap_total": pre_total,
            "pre_cap_abstain": pre_abs,
            "dropped_abstain": 0,
            "post_cap_total": pre_total,
            "post_cap_abstain": pre_abs,
        }

    # Assign keep priority across both pools: base SFT first -> extra/nearmiss second -> CF last.
    rng = random.Random(int(seed) ^ 0xAB57A11)
    tagged_base: List[Tuple[str, Dict[str, Any]]] = []
    tagged_extra: List[Tuple[str, Dict[str, Any]]] = []
    tagged_cf: List[Tuple[str, Dict[str, Any]]] = []
    for pool_tag, pool_abs in (("ex", ex_abs), ("nm", nm_abs)):
        for r in pool_abs:
            src = str(r.get("source") or "")
            if src.startswith("cf:"):
                tagged_cf.append((pool_tag, r))
            elif pool_tag == "ex" and src == "sft":
                tagged_base.append((pool_tag, r))
            else:
                tagged_extra.append((pool_tag, r))
    rng.shuffle(tagged_base)
    rng.shuffle(tagged_extra)
    rng.shuffle(tagged_cf)
    kept_tagged = (tagged_base + tagged_extra + tagged_cf)[:max_keep]
    kept_ex_abs = [r for ptag, r in kept_tagged if ptag == "ex"]
    kept_nm_abs = [r for ptag, r in kept_tagged if ptag == "nm"]

    out_ex = ex_pos + kept_ex_abs
    out_nm = nm_pos + kept_nm_abs
    random.Random(int(seed) ^ 0x51C3CA9).shuffle(out_ex)
    random.Random(int(seed) ^ 0x51C3CAB).shuffle(out_nm)
    post_abs = len(kept_ex_abs) + len(kept_nm_abs)
    post_total = len(out_ex) + len(out_nm)
    if post_total > 0 and Fraction(post_abs, post_total) > cap:
        raise AssertionError("Joint post-cap abstain ratio exceeded rational cap")
    return out_ex, out_nm, {
        "max_abstain_frac": float(max_abstain_frac),
        "pre_cap_total": pre_total,
        "pre_cap_abstain": pre_abs,
        "dropped_abstain": pre_abs - post_abs,
        "post_cap_total": post_total,
        "post_cap_abstain": post_abs,
    }


def should_apply_cf_unlikelihood(
    cf_unlikelihood_weight: float,
    *,
    has_doc: bool,
    is_abstain_ex: bool,
    is_raw_qa_row: bool,
    forbidden_values: Any,
) -> bool:
    """Step 2.1 (`#1503`): Restrict `--cf-unlikelihood-weight` strictly to `raw_qa_format=True`
    counterfactual OOD rows so non-OOD dialogue/code rows carrying `forbidden_values` never have
    digit/prose onset logits distorted against `locked_120`."""
    return bool(
        float(cf_unlikelihood_weight) > 0.0
        and bool(has_doc)
        and not bool(is_abstain_ex)
        and bool(is_raw_qa_row)
        and bool(forbidden_values)
    )


def resolve_cf_forbidden_targets_by_pos(
    tokenizer: Any,
    forbidden_values: Sequence[str],
    qa_ids: Sequence[int],
    q_len: int,
    *,
    ans_text: str = "",
    ans_offsets: Sequence[Tuple[int, int]] = (),
    eos_ids: Sequence[int] = (),
    max_logit_pos: Optional[int] = None,
) -> Dict[int, List[int]]:
    """Map answer-aligned logit positions `p_idx -> [forbidden_token_ids]` with per-position
    gold-next-token protection (`#1465` P1-3).

    Fixes the 1-digit SentencePiece bug where protecting `set(ans_ids)` dropped digits of
    `prior_default` that happened to appear later in a multi-digit answer (e.g. `answer="83013"`,
    `forbidden="389"`). Also advances to the first divergent token when a forbidden value shares
    a prefix with the gold answer (e.g. `"82818"` vs `"83013"` -> penalizes `'2'` after `'8'`).
    """
    if not forbidden_values or q_len <= 0 or len(qa_ids) <= q_len:
        return {}
    eos_set = {int(e) for e in eos_ids if isinstance(e, int) and e >= 0}
    cite_prefix_set: Set[int] = set()
    for probe in ("[", "[mem:"):
        p_ids = tokenizer(probe, add_special_tokens=False).input_ids
        if p_ids:
            cite_prefix_set.add(int(p_ids[0]))

    ans_ids = [int(x) for x in qa_ids[q_len:]]
    base_starts: List[int] = [q_len - 1]
    lead_fn = globals().get("_leading_cite_close_token_pos")
    if callable(lead_fn) and ans_text and ans_offsets:
        cite_end = lead_fn(ans_text, ans_offsets)
        if cite_end is not None:
            pc_start = q_len + int(cite_end)
            if pc_start not in base_starts:
                base_starts.append(pc_start)

    by_pos: Dict[int, List[int]] = {}
    seen_per_pos: Dict[int, Set[int]] = {}
    for raw_fv in forbidden_values:
        fv = str(raw_fv or "").strip()
        if not fv:
            continue
        for base_p in base_starts:
            # For post-cite onset, also check space-prefixed variant; for raw onset, bare & space.
            variants = (fv, " " + fv)
            for fvar in variants:
                f_ids = [int(x) for x in tokenizer(fvar, add_special_tokens=False).input_ids]
                if not f_ids:
                    continue
                # Find first divergent position relative to gold continuation starting at `base_p + 1`.
                div_offset = 0
                gold_start_idx = base_p + 1
                while (
                    div_offset < len(f_ids)
                    and (gold_start_idx + div_offset) < len(qa_ids)
                    and int(f_ids[div_offset]) == int(qa_ids[gold_start_idx + div_offset])
                ):
                    div_offset += 1
                if div_offset >= len(f_ids):
                    continue
                target_p = base_p + div_offset
                if target_p < 0 or (target_p + 1) >= len(qa_ids):
                    continue
                if max_logit_pos is not None and target_p >= int(max_logit_pos):
                    continue
                gold_next_tid = int(qa_ids[target_p + 1])
                cand_tid = int(f_ids[div_offset])
                if cand_tid == gold_next_tid or cand_tid in eos_set:
                    continue
                if target_p == (q_len - 1) and ans_ids and ans_ids[0] in cite_prefix_set and cand_tid in cite_prefix_set:
                    continue
                sp = seen_per_pos.setdefault(target_p, set())
                if cand_tid not in sp:
                    sp.add(cand_tid)
                    by_pos.setdefault(target_p, []).append(cand_tid)
    return by_pos


class StepWindowCommitTracker:
    """Stage 2 runtime exact-rational abstention gate + transactional window counters (`#1432`).

    Enforces ``Fraction(next_abs, next_total) <= cap`` strictly BEFORE forward passes and buffers
    per-window counts (`window_total`, `window_abstain`, `window_nearmiss`, `window_by_source`,
    per-route `kv`/`text` counts and loss sums) so discarded incomplete or non-finite gradient
    windows roll back cleanly without polluting committed totals.
    """

    def __init__(self, max_abstain_frac: Optional[float] = None) -> None:
        self.cap: Optional[Fraction] = parse_max_abstain_frac(max_abstain_frac)
        self.committed_total: int = 0
        self.committed_abstain: int = 0
        self.committed_nearmiss: int = 0
        self.committed_by_source: Counter[str] = Counter()
        self.committed_kv_count: int = 0
        self.committed_text_count: int = 0
        self.committed_kv_loss_sum: float = 0.0
        self.committed_text_loss_sum: float = 0.0
        self.window_total: int = 0
        self.window_abstain: int = 0
        self.window_nearmiss: int = 0
        self.window_by_source: Counter[str] = Counter()
        self.window_kv_count: int = 0
        self.window_text_count: int = 0
        self.window_kv_loss_sum: float = 0.0
        self.window_text_loss_sum: float = 0.0
        self.discarded_windows: int = 0
        self.discarded_incomplete_windows: int = 0

    def begin_window(self) -> None:
        self.window_total = 0
        self.window_abstain = 0
        self.window_nearmiss = 0
        self.window_by_source = Counter()
        self.window_kv_count = 0
        self.window_text_count = 0
        self.window_kv_loss_sum = 0.0
        self.window_text_loss_sum = 0.0

    def can_accept_abstain(self) -> bool:
        if self.cap is None:
            return True
        next_abs = self.committed_abstain + self.window_abstain + 1
        next_total = self.committed_total + self.window_total + 1
        return Fraction(next_abs, next_total) <= self.cap

    def record_microbatch(
        self,
        source: str,
        *,
        is_abstain: bool,
        is_nearmiss: bool = False,
        route: str = "kv",
        loss_val: Optional[float] = None,
    ) -> None:
        if route not in ("kv", "text"):
            raise ValueError(f"Unknown training route {route!r}; expected 'kv' or 'text'")
        self.window_total += 1
        if is_abstain:
            self.window_abstain += 1
        if is_nearmiss:
            self.window_nearmiss += 1
        self.window_by_source[str(source or "sft")] += 1
        if route == "text":
            self.window_text_count += 1
            if loss_val is not None and math.isfinite(float(loss_val)):
                self.window_text_loss_sum += float(loss_val)
        else:
            self.window_kv_count += 1
            if loss_val is not None and math.isfinite(float(loss_val)):
                self.window_kv_loss_sum += float(loss_val)

    def discard_window(self, *, incomplete: bool = False) -> None:
        if self.window_total > 0:
            if incomplete:
                self.discarded_incomplete_windows += 1
            else:
                self.discarded_windows += 1
        self.begin_window()

    def commit_window(self) -> None:
        self.committed_total += self.window_total
        self.committed_abstain += self.window_abstain
        self.committed_nearmiss += self.window_nearmiss
        self.committed_by_source.update(self.window_by_source)
        self.committed_kv_count += self.window_kv_count
        self.committed_text_count += self.window_text_count
        self.committed_kv_loss_sum += self.window_kv_loss_sum
        self.committed_text_loss_sum += self.window_text_loss_sum
        self.begin_window()
        if (
            self.cap is not None
            and self.committed_total > 0
            and Fraction(self.committed_abstain, self.committed_total) > self.cap
        ):
            raise RuntimeError(
                f"Committed abstention ratio {self.committed_abstain}/{self.committed_total} "
                f"exceeded --max-abstain-frac={self.cap}"
            )

    @property
    def committed_route_counts(self) -> Dict[str, int]:
        return {"kv": int(self.committed_kv_count), "text": int(self.committed_text_count)}

    @property
    def mean_kv_loss(self) -> Optional[float]:
        if self.committed_kv_count <= 0:
            return None
        return round(self.committed_kv_loss_sum / float(self.committed_kv_count), 6)

    @property
    def mean_text_rag_loss(self) -> Optional[float]:
        if self.committed_text_count <= 0:
            return None
        return round(self.committed_text_loss_sum / float(self.committed_text_count), 6)


_MEM_CITE_ID_RE = re.compile(r"\[mem:(\d+)\]")
_MEM_TAG_RE = re.compile(r"\[(/?)mem:(\d+)(?:\b[^\]]*)?\]")
_MEM_LINE_ATTR_OPEN_RE = re.compile(r"^[ \t]*\[mem:(\d+)\s+[^\]]+\][ \t]*$")
_MEM_LINE_CLOSE_RE = re.compile(r"^[ \t]*\[/mem:(\d+)\][ \t]*$")
_MEM_FENCE_RE = re.compile(r"^[ \t]*(`{3,}|~{3,})")


def _split_mem_result_blocks(doc_txt: str) -> List[Tuple[str, str]]:
    """Extract normalized `(mem_id, '[mem:ID ...]...[/mem:ID]')` blocks from `doc_txt`.

    Handles:
    - Complete paired `[mem:ID...]...[/mem:ID]` blocks (bare OR with attributes, indented,
      or with same-line `[/mem:ID]`), standalone or inside closed `<mem_result>...</mem_result>`.
    - Unclosed SFT line-start attribute-header blocks (`[mem:ID repo="..." ...]`) strictly
      when enclosed inside a **closed** `<mem_result ...>...</mem_result>` envelope and outside
      fenced code blocks (```` ``` ```` / `~~~`).
    Fails closed (returns `[]`) on:
    - Any unclosed/truncated `<mem_result` envelope.
    - Contradictory closing tags (`[/mem:7]` while `cur_id == "9"`).
    - Bare unclosed `[mem:9] unclosed` outside a closed envelope.
    - Nested `[mem:42 ...]` appearing inside fenced code blocks or inline inside a block body.
    """
    text = doc_txt or ""
    if not text:
        return []

    def _parse_inner(inner: str, allow_line_headers: bool) -> Optional[List[Tuple[str, str]]]:
        blocks: List[Tuple[str, str]] = []
        if not allow_line_headers:
            open_id: Optional[str] = None
            open_start = 0
            for m in _MEM_TAG_RE.finditer(inner):
                is_close = m.group(1) == "/"
                mid = m.group(2)
                if not is_close:
                    if open_id is None:
                        open_id = mid
                        open_start = m.start()
                else:
                    if open_id is not None and mid == open_id:
                        blocks.append((open_id, inner[open_start : m.end()].strip()))
                        open_id = None
                    elif open_id is not None and mid != open_id:
                        return None
            return blocks

        # Inside a closed `<mem_result>...</mem_result>`: track fenced code blocks and
        # recognize BOTH complete paired blocks (incl. bare/indented/same-line close) AND
        # legitimate unclosed SFT attribute-header blocks (only at top level outside fences).
        lines = inner.splitlines()
        cur_id: Optional[str] = None
        cur_is_attr_header = False
        cur_lines: List[str] = []
        fence_char: Optional[str] = None
        fence_len = 0

        def _flush(closed: bool) -> bool:
            nonlocal cur_id, cur_is_attr_header, cur_lines
            if cur_id is None:
                return True
            if not closed and not cur_is_attr_header:
                return False
            body = "\n".join(cur_lines).rstrip()
            if not closed:
                body = f"{body}\n[/mem:{cur_id}]"
            blocks.append((cur_id, body))
            cur_id = None
            cur_is_attr_header = False
            cur_lines = []
            return True

        for ln in lines:
            # Update markdown fence state before inspecting tags on body lines.
            fm = _MEM_FENCE_RE.match(ln)
            if fm:
                fstr = fm.group(1)
                if fence_char is None:
                    fence_char = fstr[0]
                    fence_len = len(fstr)
                elif fstr[0] == fence_char and len(fstr) >= fence_len:
                    fence_char = None
                    fence_len = 0
                if cur_id is not None:
                    cur_lines.append(ln)
                continue

            if fence_char is not None:
                if cur_id is not None:
                    cur_lines.append(ln)
                continue

            # Outside code fences: check explicit closing line first.
            cm = _MEM_LINE_CLOSE_RE.match(ln)
            if cm:
                if cur_id is None or cm.group(1) != cur_id:
                    return None
                cur_lines.append(ln)
                if not _flush(closed=True):
                    return None
                continue

            # Same-line closing tag (`value[/mem:ID]`) closes an open block cleanly;
            # reject mismatched closing IDs outright rather than fabricating a close.
            if cur_id is not None:
                same_close = re.search(rf"\[/mem:(\d+)\][ \t]*$", ln)
                if same_close:
                    if same_close.group(1) != cur_id:
                        return None
                    cur_lines.append(ln)
                    if not _flush(closed=True):
                        return None
                    continue

            # Single-line complete paired block (bare or attributed, indented OK),
            # e.g. `[mem:9] sym_alpha=42 [/mem:9]`.
            if cur_id is None:
                pair_m = re.match(
                    r"^[ \t]*(\[mem:(\d+)(?:\b[^\]]*)?\].*?\[/mem:\2\])[ \t]*$",
                    ln,
                )
                if pair_m:
                    blocks.append((pair_m.group(2), pair_m.group(1).strip()))
                    continue

            # Line-start attribute header (`[mem:ID repo="..." ...]`).
            om = _MEM_LINE_ATTR_OPEN_RE.match(ln)
            if om:
                if cur_id is not None:
                    if not _flush(closed=False):
                        return None
                cur_id = om.group(1)
                cur_is_attr_header = True
                cur_lines = [ln.strip()]
                continue

            # Line-start bare header (`[mem:ID]`) — only valid when explicitly paired later.
            if cur_id is None:
                bare_om = re.match(r"^[ \t]*\[mem:(\d+)\][ \t]*$", ln)
                if bare_om:
                    cur_id = bare_om.group(1)
                    cur_is_attr_header = False
                    cur_lines = [ln.strip()]
                    continue

            if cur_id is not None:
                cur_lines.append(ln)

        if cur_id is not None:
            if not _flush(closed=False):
                return None
        return blocks

    if "<mem_result" in text.lower():
        spans = find_mem_result_char_spans(text)
        if not spans:
            return []
        out: List[Tuple[str, str]] = []
        for s_start, s_end in spans:
            env = text[s_start:s_end]
            env_stripped = env.rstrip()
            if env_stripped.endswith("/>"):
                continue
            if not env_stripped.lower().endswith("</mem_result>"):
                return []
            gt = env_stripped.find(">")
            close_pos = env_stripped.lower().rfind("</mem_result>")
            if gt < 0 or close_pos <= gt:
                return []
            inner = env_stripped[gt + 1 : close_pos]
            parsed = _parse_inner(inner, allow_line_headers=True)
            if parsed is None:
                return []
            out.extend(parsed)
        return out
    parsed_plain = _parse_inner(text, allow_line_headers=False)
    return parsed_plain if parsed_plain is not None else []


def _extract_complete_mem_block_ids(doc_txt: str) -> set[str]:
    """Extract IDs strictly from valid top-level blocks (Codex R10B P1-06 + SFT header format)."""
    return {mid for mid, _ in _split_mem_result_blocks(doc_txt)}


def _collect_required_doc_ids(
    answer: str,
    bridge_doc_ids: Optional[Sequence[Any]] = None,
) -> Set[str]:
    """Return `S_required = S_cited U S_bridge` so hop-1 bridge docs are never dropped (P0-2)."""
    req: Set[str] = {str(cid) for cid in _MEM_CITE_ID_RE.findall(answer or "") if str(cid).strip()}
    if bridge_doc_ids:
        for bid in bridge_doc_ids:
            bs = str(bid).strip()
            if bs:
                req.add(bs)
    return req


def _all_cited_ids_retained(
    safe_doc: str,
    answer: str,
    *,
    required_doc_ids: Optional[Sequence[Any]] = None,
) -> bool:
    """Codex R10B P1-06 + P0-2: ensure every cited and bridge `[mem:ID]` maps to a complete retained block."""
    req = {str(cid) for cid in _MEM_CITE_ID_RE.findall(answer or "") if str(cid).strip()}
    if required_doc_ids:
        req.update(str(b).strip() for b in required_doc_ids if str(b).strip())
    if not req:
        return True
    retained = _extract_complete_mem_block_ids(safe_doc or "")
    return req.issubset(retained)


def _build_clean_support_only_doc(
    doc_txt: str,
    required_ids: Sequence[str],
) -> Tuple[Optional[str], int]:
    """Extract ONLY the required gold support `[mem:ID]` blocks (zero distractors) in original order.

    Used by the privileged clean-support-only Text-RAG super-teacher (`#740` Rank 1).
    Returns `(clean_doc_or_None, n_distractors_removed)`.
    """
    if not doc_txt:
        return None, 0
    req_set = {str(rid).strip() for rid in required_ids if str(rid).strip()}
    if not req_set:
        return None, 0
    blocks = _split_mem_result_blocks(doc_txt)
    if not blocks:
        return None, 0
    kept = [blk for mid, blk in blocks if str(mid) in req_set]
    if not kept:
        return None, 0
    n_removed = len(blocks) - len(kept)
    joined = "\n".join(kept)
    if "<mem_result" in doc_txt.lower():
        return f'<mem_result op="query" mode="hybrid" count="{len(kept)}">\n{joined}\n</mem_result>', n_removed
    return joined, n_removed


_NORM_HDR_RE = re.compile(r"^\[mem:(\d+)([^\]]*)\]")


def _normalize_mem_block_headers_to_eval_schema(doc_txt: str) -> str:
    """Normalize training `[mem:ID ...]` headers to uniform eval-matched attributes.

    Eliminates 100% SFT schema leakage where gold blocks carried `repo=... valid_from=...`
    while distractors carried `kind="note" source="near_miss"`.
    """
    if not doc_txt:
        return doc_txt
    blocks = _split_mem_result_blocks(doc_txt)
    if not blocks:
        return doc_txt
    out_blocks: List[str] = []
    for mid, blk in blocks:
        m_open = re.match(r"^\[mem:[^\]]+\]", blk)
        if not m_open:
            continue
        hdr = m_open.group(0)
        attrs = dict(re.findall(r'([A-Za-z_][A-Za-z0-9_-]*)="([^"]*)"', hdr))
        kind = attrs.get("kind", "code")
        symbol = attrs.get("symbol", "")
        repo = attrs.get("repo", "workspace")
        valid_from = attrs.get("valid_from", "1700000000000000000")
        state = attrs.get("state", "active")
        score = attrs.get("score", "0.1600")
        new_hdr = (
            f'[mem:{mid} kind="{kind}" symbol="{symbol}" '
            f'repo="{repo}" valid_from="{valid_from}" state="{state}" score="{score}"]'
        )
        # Replace ONLY the opening `[mem:...]` tag so inline single-line `[mem:1] body [/mem:1]`
        # content is preserved intact.
        out_blocks.append(new_hdr + blk[m_open.end() :])
    joined = "\n".join(out_blocks)
    if "<mem_result" in doc_txt.lower():
        return f'<mem_result op="query" mode="hybrid" count="{len(out_blocks)}">\n{joined}\n</mem_result>'
    return joined


def _move_cited_block_first(doc_txt: str, answer: str) -> str:
    """Place the gold-cited `[mem:ID]` block at slot 0 for SWA-free 24L teacher distillation."""
    if not doc_txt:
        return doc_txt
    blocks = _split_mem_result_blocks(doc_txt)
    if len(blocks) < 2:
        return doc_txt
    cited_ids = set(_MEM_CITE_ID_RE.findall(answer or ""))
    if not cited_ids:
        return doc_txt
    cited = [blk for mid, blk in blocks if mid in cited_ids]
    rest = [blk for mid, blk in blocks if mid not in cited_ids]
    if not cited:
        return doc_txt
    joined = "\n".join(cited + rest)
    if "<mem_result" in doc_txt.lower():
        spans = find_mem_result_char_spans(doc_txt)
        if spans:
            s0, e0 = spans[0]
            env = doc_txt[s0:e0]
            gt = env.find(">")
            close_pos = env.lower().rfind("</mem_result>")
            if gt >= 0 and close_pos > gt:
                return f"{doc_txt[:s0]}{env[:gt + 1]}\n{joined}\n{env[close_pos:]}{doc_txt[e0:]}"
        return f'<mem_result op="query" mode="hybrid" count="{len(blocks)}">\n{joined}\n</mem_result>'
    return joined


def _extract_gold_factual_tokens(answer: str) -> List[str]:
    """Extract non-citation factual tokens (code symbols + significant literals) from `answer`."""
    cleaned = re.sub(r"\[mem:\d+\]|\[id=\d+\]|<cite\s+id=\"\d+\"\s*/>", " ", str(answer or ""))
    stop = frozenset({
        "the", "and", "for", "from", "with", "that", "this", "these", "those",
        "are", "was", "were", "have", "has", "had", "not", "into", "onto",
        "under", "over", "above", "below", "about", "between", "according",
        "memory", "record", "records", "evidence", "insufficient", "based",
        "cannot", "determine", "answer", "value", "there", "their", "which",
    })
    out: List[str] = []
    seen: set[str] = set()
    for tok in re.findall(r"[A-Za-z0-9_./:-]{3,}", cleaned):
        tok_s = tok.strip(".,:;!?()[]{}\"'")
        if len(tok_s) < 3:
            continue
        low = tok_s.lower()
        if low in stop:
            continue
        if low not in seen:
            seen.add(low)
            out.append(tok_s)
    # Batch 9 (`#1143`/`#1148` P1): Also retain short standalone 1-2 digit numeric literals (e.g. "42")
    # and 2-letter uppercase acronyms (e.g. "NY", "LA", "UK") so compaction checks never silently drop them.
    for short_tok in re.findall(r"(?<![A-Za-z0-9_])(?:\d{1,2}|[A-Z]{2})(?![A-Za-z0-9_])", cleaned):
        key = f"short:{short_tok}"
        if key not in seen and short_tok.lower() not in seen:
            seen.add(key)
            out.append(short_tok)
    return out


def _gold_factual_spans_retained(
    packed_doc: str,
    required_hits: Sequence[Dict[str, Any]],
    answer: str,
    *,
    fact_spans: Optional[Sequence[str]] = None,
) -> bool:
    """Return True iff every gold factual token (and optional explicit `fact_spans`) present in each
    uncompacted required hit survives inside that specific cited/required block in `packed_doc`
    (never satisfied merely because an unrelated distractor block happened to contain the token).
    """
    if not required_hits:
        return True
    gold_toks = _extract_gold_factual_tokens(answer)
    extra_spans = [str(s).strip() for s in (fact_spans or ()) if str(s or "").strip()]
    if not gold_toks and not extra_spans:
        return True

    def _tokens_survive_in_pair(req_body: str, packed_body: str) -> bool:
        if not req_body:
            return True
        req_low = req_body.lower()
        pack_low = packed_body.lower()
        for tok in gold_toks:
            if len(tok) < 3:
                pat = re.compile(rf"(?<![A-Za-z0-9_]){re.escape(tok)}(?![A-Za-z0-9_])")
                if pat.search(req_body) and not pat.search(packed_body):
                    return False
                continue
            t_low = tok.lower()
            is_code = ("_" in tok) or ("::" in tok) or ("-" in tok) or any(c.isdigit() for c in tok)
            if is_code:
                if tok in req_body and tok not in packed_body:
                    return False
            else:
                if t_low in req_low and t_low not in pack_low:
                    return False
        for sp in extra_spans:
            if sp.isdigit() or len(sp) < 3:
                pat = re.compile(rf"(?<![A-Za-z0-9_]){re.escape(sp)}(?![A-Za-z0-9_])")
                if pat.search(req_body) and not pat.search(packed_body):
                    return False
            else:
                sp_low = sp.lower()
                if sp_low in req_low and sp_low not in pack_low:
                    return False
        return True

    split_fn = globals().get("_split_mem_result_blocks")
    if callable(split_fn):
        packed_blocks = split_fn(packed_doc)
    else:
        packed_blocks = [
            (m.group(1), m.group(0))
            for m in re.finditer(r"\[mem:(\d+)[^\]]*\](.*?)\[/mem:\1\]", packed_doc, re.DOTALL)
        ]
    req_ids_present = [str(h.get("id")).strip() for h in required_hits if h.get("id") is not None and str(h.get("id")).strip()]
    if packed_blocks and req_ids_present:
        packed_by_id: Dict[str, str] = {}
        for mid, blk in packed_blocks:
            body = re.sub(r"^\[mem:[^\]]+\]\s*|\s*\[/mem:[^\]]+\]$", "", blk).strip()
            smid = str(mid).strip()
            packed_by_id[smid] = (packed_by_id[smid] + "\n" + body) if smid in packed_by_id else body
        for h in required_hits:
            rid = str(h.get("id") or "").strip()
            req_body = str(h.get("content") or "")
            if not rid:
                continue
            if rid not in packed_by_id:
                return False
            if not _tokens_survive_in_pair(req_body, packed_by_id[rid]):
                return False
        return True

    # Fallback for plain non-`<mem_result>` documents without block IDs.
    req_body = "\n".join(str(h.get("content") or "") for h in required_hits)
    return _tokens_survive_in_pair(req_body, packed_doc)


def _pack_doc_txt_with_eval_packer(
    tokenizer: Any,
    doc_txt: str,
    max_doc_tokens: int,
    *,
    question: str = "",
    answer: str = "",
    normalize_headers: bool = False,
    required_doc_ids: Optional[Sequence[Any]] = None,
    compaction_stats: Optional[Dict[str, int]] = None,
    fact_spans: Optional[Sequence[str]] = None,
) -> Optional[str]:
    """Pack training `[mem:ID]` blocks through the exact eval packer (`_pack_evidence_hits_within_budget`).

    Aligns training chunk compaction (`compact_words` + `...`) with `locked_120`, `LongMemEval-S`,
    and `HotpotQA` evaluation while protecting `S_required = S_cited U S_bridge`.
    """
    if not doc_txt:
        return ""
    if normalize_headers:
        doc_txt = _normalize_mem_block_headers_to_eval_schema(doc_txt)
    blocks = _split_mem_result_blocks(doc_txt)
    if not blocks:
        return _pack_doc_txt_safely(
            tokenizer,
            doc_txt,
            max_doc_tokens,
            answer=answer,
            normalize_headers=False,
            required_doc_ids=required_doc_ids,
            use_eval_packer=False,
        )

    import html as _html

    try:
        from memory_protocol import format_mem_result as _format_mem_result
    except ImportError:
        from train.memory_protocol import format_mem_result as _format_mem_result

    req_ids = _collect_required_doc_ids(answer, bridge_doc_ids=required_doc_ids)
    hits: List[Dict[str, Any]] = []
    for mid, blk in blocks:
        m_open = re.match(r"^\[mem:[^\]]+\]", blk)
        hdr = m_open.group(0) if m_open else ""
        attrs = {
            k: _html.unescape(v)
            for k, v in re.findall(r'([A-Za-z_][A-Za-z0-9_-]*)="([^"]*)"', hdr)
        }
        raw_body = re.sub(r"^\s*\[mem:[^\]]+\][ \t]*\r?\n?", "", blk)
        raw_body = re.sub(r"\r?\n?[ \t]*\[/mem:[^\]]+\]\s*$", "", raw_body)
        body_nl = raw_body.strip("\r\n")
        body = body_nl if "\n" in body_nl else raw_body.strip()
        try:
            score_f = float(attrs.get("score", "0.1600"))
        except ValueError:
            score_f = 0.16
        try:
            vf_i = int(attrs.get("valid_from") or attrs.get("valid_from_ts") or "1700000000000000000")
        except ValueError:
            vf_i = 1700000000000000000
        hits.append(
            {
                "id": int(mid) if str(mid).isdigit() else str(mid),
                "content": body,
                "memory_kind": attrs.get("kind", "code"),
                "symbol_path": attrs.get("symbol", ""),
                "repo_id": attrs.get("repo", "workspace"),
                "valid_from_ts": vf_i,
                "state": attrs.get("state", "active"),
                "score": score_f,
            }
        )

    packed = _pack_evidence_hits_within_budget(
        hits,
        tokenizer,
        mode="hybrid",
        query=question or "",
        max_doc_tokens=int(max_doc_tokens),
        use_chat_template=True,
        pack_order="forward",
        rank_weighted_compaction=False,
    )
    packed_doc = str(packed.get("doc_txt") or "")
    # Fast path 1: entire page fits uncompacted (zero risk of truncating required gold evidence).
    if (
        packed_doc
        and not bool(packed.get("was_truncated", False))
        and _all_cited_ids_retained(packed_doc, answer, required_doc_ids=required_doc_ids)
    ):
        if compaction_stats is not None:
            compaction_stats["uniform_untruncated"] = compaction_stats.get("uniform_untruncated", 0) + 1
        return packed_doc

    # P1-1 (#781/#783): Try uniform eval-packer FIRST even when truncated, and keep it whenever
    # all required IDs AND all gold factual spans survive — eliminates the gold-length shortcut!
    req_indices = [idx for idx, h in enumerate(hits) if str(h.get("id")) in req_ids]
    dist_indices = [idx for idx, h in enumerate(hits) if str(h.get("id")) not in req_ids]
    req_only_hits = [hits[idx] for idx in req_indices]
    if (
        packed_doc
        and _all_cited_ids_retained(packed_doc, answer, required_doc_ids=required_doc_ids)
        and (
            not req_only_hits
            or _gold_factual_spans_retained(
                packed_doc, req_only_hits, answer, fact_spans=fact_spans
            )
        )
    ):
        if compaction_stats is not None:
            compaction_stats["uniform_compacted_kept"] = (
                compaction_stats.get("uniform_compacted_kept", 0) + 1
            )
        return packed_doc

    # Protected fallback (ONLY when uniform compaction actually dropped a required ID or gold literal):
    # keep required hits verbatim (`0`) AND ALSO keep >= 1 length-matched distractor(s) verbatim (`0`)
    # so the model cannot exploit block length or absence of `...` as a gold-block shortcut!
    if req_ids:
        if not req_only_hits:
            return None

        def _fmt_eval(cand_hits: Sequence[Dict[str, Any]], per_item: Optional[Sequence[int]] = None) -> str:
            return _format_mem_result(
                cand_hits,
                mode="hybrid",
                query=question or "",
                compact_tokens=0,
                compact_tokens_per_item=per_item,
                preserve_diff_header=False,
                low_confidence=False,
            )

        def _tok_len(txt: str) -> int:
            return len(tokenizer(txt, add_special_tokens=False).input_ids)

        req_only_doc = _fmt_eval(req_only_hits)
        if int(max_doc_tokens) > 0 and _tok_len(req_only_doc) > int(max_doc_tokens):
            return None
        if not _all_cited_ids_retained(req_only_doc, answer, required_doc_ids=required_doc_ids):
            return None

        req_word_lens = sorted(len(str(h.get("content") or "").split()) for h in req_only_hits)
        req_med_words = req_word_lens[len(req_word_lens) // 2] if req_word_lens else 0

        for k_dist in range(len(dist_indices), -1, -1):
            kept_dist = dist_indices[:k_dist]
            kept_idx_set = set(req_indices) | set(kept_dist)
            cand_hits = [h for idx, h in enumerate(hits) if idx in kept_idx_set]
            # First try all kept blocks uncompacted for this k_dist.
            uncomp_doc = _fmt_eval(cand_hits)
            if int(max_doc_tokens) <= 0 or _tok_len(uncomp_doc) <= int(max_doc_tokens):
                if _all_cited_ids_retained(uncomp_doc, answer, required_doc_ids=required_doc_ids):
                    if compaction_stats is not None:
                        compaction_stats["protected_fallback"] = (
                            compaction_stats.get("protected_fallback", 0) + 1
                        )
                    return uncomp_doc
            if k_dist == 0:
                break
            # Rank kept distractors by word-length proximity to required blocks so >= 1 matched
            # distractor stays uncompacted alongside required blocks whenever budget allows.
            matched_dist_order = sorted(
                kept_dist,
                key=lambda di: (
                    abs(len(str(hits[di].get("content") or "").split()) - req_med_words),
                    di,
                ),
            )
            max_uncomp_dist = min(len(matched_dist_order), max(1, len(req_indices)))
            for n_uncomp_d in range(max_uncomp_dist, -1, -1):
                uncomp_ids = set(req_ids) | {
                    str(hits[di].get("id")) for di in matched_dist_order[:n_uncomp_d]
                }
                if len(uncomp_ids) == len(cand_hits):
                    continue
                lo, hi = 1, max(16, int(max_doc_tokens))
                best_cand_doc: Optional[str] = None
                while lo <= hi:
                    mid_w = (lo + hi) // 2
                    per_item = [0 if str(h.get("id")) in uncomp_ids else mid_w for h in cand_hits]
                    cand_doc = _fmt_eval(cand_hits, per_item=per_item)
                    if _tok_len(cand_doc) <= int(max_doc_tokens):
                        best_cand_doc = cand_doc
                        lo = mid_w + 1
                    else:
                        hi = mid_w - 1
                if best_cand_doc and _all_cited_ids_retained(
                    best_cand_doc, answer, required_doc_ids=required_doc_ids
                ):
                    if compaction_stats is not None:
                        compaction_stats["protected_fallback"] = (
                            compaction_stats.get("protected_fallback", 0) + 1
                        )
                        if n_uncomp_d > 0:
                            compaction_stats["protected_matched_distractors"] = (
                                compaction_stats.get("protected_matched_distractors", 0) + 1
                            )
                    return best_cand_doc
        return None

    if packed_doc and _all_cited_ids_retained(packed_doc, answer, required_doc_ids=required_doc_ids):
        return packed_doc
    return None


def _pack_doc_txt_safely(
    tokenizer: Any,
    doc_txt: str,
    max_doc_tokens: int,
    answer: str = "",
    normalize_headers: bool = False,
    *,
    required_doc_ids: Optional[Sequence[Any]] = None,
    use_eval_packer: bool = False,
    question: str = "",
    fact_spans: Optional[Sequence[str]] = None,
) -> Optional[str]:
    """Normalize and pack `[mem:ID]...[/mem:ID]` blocks inside `<mem_result>...</mem_result>`.

    Uses cited+bridge-block-first packing (`S_required = S_cited U S_bridge`, P0-2) when over
    `max_doc_tokens` (or exact eval-matched compaction when `use_eval_packer=True`), filling
    remaining budget with distractors and sorting retained blocks back into original relative
    order to avoid positional shortcuts. Returns `None` if malformed or nothing fits.
    """
    if not doc_txt:
        return ""
    if use_eval_packer:
        return _pack_doc_txt_with_eval_packer(
            tokenizer,
            doc_txt,
            max_doc_tokens,
            question=question,
            answer=answer,
            normalize_headers=normalize_headers,
            required_doc_ids=required_doc_ids,
            fact_spans=fact_spans,
        )
    if normalize_headers:
        doc_txt = _normalize_mem_block_headers_to_eval_schema(doc_txt)
    blocks = _split_mem_result_blocks(doc_txt)
    if not blocks:
        # Distinguish legitimate empty `<mem_result ...></mem_result>` from malformed garbage.
        if "<mem_result" in doc_txt.lower():
            spans = find_mem_result_char_spans(doc_txt)
            if not spans:
                return None
            for s_start, s_end in spans:
                env = doc_txt[s_start:s_end].rstrip()
                if env.endswith("/>"):
                    continue
                if not env.lower().endswith("</mem_result>"):
                    return None
                gt = env.find(">")
                close_pos = env.lower().rfind("</mem_result>")
                if gt < 0 or close_pos <= gt or env[gt + 1 : close_pos].strip():
                    return None
            return '<mem_result op="query" mode="hybrid" count="0"></mem_result>'
        if max_doc_tokens <= 0:
            return doc_txt
        tok_len = len(tokenizer(doc_txt, add_special_tokens=False).input_ids)
        return doc_txt if tok_len <= max_doc_tokens else None

    def _wrap(items: Sequence[Tuple[int, str]]) -> str:
        body = "\n".join(blk for _, blk in items)
        return f'<mem_result op="query" mode="hybrid" count="{len(items)}">\n{body}\n</mem_result>'

    indexed = list(enumerate(blocks))
    full_norm = _wrap([(i, blk) for i, (_, blk) in indexed])
    if max_doc_tokens <= 0:
        return full_norm
    if len(tokenizer(full_norm, add_special_tokens=False).input_ids) <= max_doc_tokens:
        return full_norm

    required_set = {str(cid) for cid in _MEM_CITE_ID_RE.findall(answer or "") if str(cid).strip()}
    if required_doc_ids:
        required_set.update(str(b).strip() for b in required_doc_ids if str(b).strip())
    cited_first = [(i, mid, blk) for i, (mid, blk) in indexed if str(mid) in required_set]
    distractors = [(i, mid, blk) for i, (mid, blk) in indexed if str(mid) not in required_set]

    kept: List[Tuple[int, str]] = []
    for i, _mid, blk in cited_first + distractors:
        cand_items = sorted(kept + [(i, blk)], key=lambda x: x[0])
        cand = _wrap(cand_items)
        if len(tokenizer(cand, add_special_tokens=False).input_ids) <= max_doc_tokens:
            kept.append((i, blk))
    if not kept:
        return None
    kept.sort(key=lambda x: x[0])
    return _wrap(kept)


_NUMERIC_LITERAL_RE = re.compile(r"\b\d+\b")


def _extract_copied_symbols(
    doc_txt: str,
    answer: str,
    extra_fact_spans: Optional[Sequence[str]] = None,
) -> List[str]:
    """Return exact code symbols, 1-digit+ numerics, and verified `fact_spans` appearing in both
    retained evidence body and answer (P2-06 + Step 2 `#1432`)."""
    if not doc_txt or not answer:
        return []
    blocks = _split_mem_result_blocks(doc_txt)
    ans_no_cite = re.sub(r"\[/?mem:[^\]]*\]", " ", answer)
    cited_ids = set(_MEM_CITE_ID_RE.findall(answer))
    if blocks:
        target_blocks = [blk for bid, blk in blocks if bid in cited_ids] if cited_ids else [blk for _, blk in blocks]
        if not target_blocks:
            target_blocks = [blk for _, blk in blocks]
        evidence_body = "\n".join(
            re.sub(r"^\[mem:[^\]]+\]\s*|\s*\[/mem:[^\]]+\]$", "", blk)
            for blk in target_blocks
        )
    else:
        raw_blocks = MEM_HIT_BLOCK_RE.findall(doc_txt)
        evidence_body = "\n".join(raw_blocks) if raw_blocks else doc_txt
        evidence_body = re.sub(r"\[/?mem:[^\]]*\]", " ", evidence_body)

    ans_syms = set(extract_train_exact_symbols(ans_no_cite)) | set(_NUMERIC_LITERAL_RE.findall(ans_no_cite))
    doc_syms = set(extract_train_exact_symbols(evidence_body)) | set(_NUMERIC_LITERAL_RE.findall(evidence_body))
    matched: Set[str] = {s for s in ans_syms if s in doc_syms}

    # Include explicit per-row `fact_spans` (e.g. "Xfinity Center", "Absinthe", "3") verified in BOTH
    # the answer body and the retained cited/evidence body, preserving exact answer substring casing.
    if extra_fact_spans:
        ev_low = evidence_body.lower()
        for raw_sp in extra_fact_spans:
            sp = str(raw_sp or "").strip()
            if not sp:
                continue
            if sp.isdigit():
                pat = re.compile(rf"(?<![A-Za-z0-9_]){re.escape(sp)}(?![A-Za-z0-9_])")
                if pat.search(ans_no_cite) and pat.search(evidence_body):
                    matched.add(sp)
                continue
            if len(sp) < 2:
                continue
            # Match in evidence (exact or case-insensitive for prose entities) and locate exact casing in answer.
            in_ev = (sp in evidence_body) or (sp.lower() in ev_low)
            if not in_ev:
                continue
            if sp in ans_no_cite:
                matched.add(sp)
            else:
                m_ans = re.search(re.escape(sp), ans_no_cite, re.IGNORECASE)
                if m_ans is not None:
                    matched.add(m_ans.group(0))
    return sorted(matched)


def run_contrastive_binding_forwards_and_backward(
    torch_mod: Any,
    model: Any,
    controller: Any,
    *,
    scope_layers: Sequence[int],
    device: Any,
    doc_kv: Dict[int, Any],
    neg_kv: Dict[int, Any],
    b_in_p: Any,
    b_pos_p: Any,
    b_cp_p: Any,
    b_in_n: Any,
    b_pos_n: Any,
    b_cp_n: Any,
    tok_a: int,
    tok_b: int,
    margin: float,
    binding_weight: float,
    shuf_kv: Optional[Dict[int, Any]] = None,
    shuf_weight: float = 0.0,
) -> Optional[float]:
    """Run multi-document contrastive binding (pos / neg / optional shuffled-V) + `.backward()`
    with `gradient_checkpointing` disabled across the ENTIRE forward+backward region (P1-5).

    Non-reentrant gradient checkpointing recomputes earlier forwards during `.backward()` while
    reading mutable controller KV state; keeping GC disabled across all contrastive forwards
    and the combined `.backward()` guarantees exact parity with non-checkpointed execution on
    both equal-length and unequal-length documents, unconditionally restoring GC flags in `finally:`.
    """
    saved_cb_gc: List[Tuple[Any, bool]] = []
    for _mod in model.modules():
        if getattr(_mod, "gradient_checkpointing", False):
            saved_cb_gc.append((_mod, True))
            setattr(_mod, "gradient_checkpointing", False)
    try:
        controller.set_concat_kv(doc_kv, scope_layers, target_device=device)
        out_pos = model(input_ids=b_in_p, position_ids=b_pos_p, cache_position=b_cp_p, use_cache=False)
        pos_div = out_pos.logits[0, -1, :]
        controller.set_concat_kv(neg_kv, scope_layers, target_device=device)
        out_neg = model(input_ids=b_in_n, position_ids=b_pos_n, cache_position=b_cp_n, use_cache=False)
        neg_div = out_neg.logits[0, -1, :]
        shuf_div = None
        out_shuf = None
        if float(shuf_weight) > 0.0 and shuf_kv is not None:
            controller.set_concat_kv(shuf_kv, scope_layers, target_device=device)
            out_shuf = model(input_ids=b_in_p, position_ids=b_pos_p, cache_position=b_cp_p, use_cache=False)
            shuf_div = out_shuf.logits[0, -1, :]
        cb_loss, _, _, _ = compute_contrastive_binding_loss(
            torch_mod,
            pos_div,
            neg_div,
            tok_a,
            tok_b,
            margin=margin,
            shuf_logits_at_div=shuf_div,
            shuf_weight=shuf_weight,
        )
        cb_val = float(cb_loss.detach())
        if math.isfinite(cb_val):
            (float(binding_weight) * cb_loss).backward()
            return cb_val
        return None
    finally:
        for _mod, _prev_gc in saved_cb_gc:
            setattr(_mod, "gradient_checkpointing", _prev_gc)


def _compute_weighted_ce_loss_with_offsets(
    torch_mod: Any,
    logits: Any,
    qa_ids: Sequence[int],
    ans_text: str,
    ans_offsets: Sequence[Tuple[int, int]],
    q_len: int,
    copied_symbols: Sequence[str],
    symbol_loss_weight: float,
    teacher_logits: Any = None,
    teacher_kl_weight: float = 0.0,
    teacher_kl_temp: float = 1.0,
    teacher_kl_exclude_eos_ids: Optional[Sequence[int]] = None,
) -> Tuple[Any, Optional[float]]:
    """Next-token CE using exact offset-based copied-symbol weights (P2-10),
    plus optional cross-scope frozen-teacher KL distillation (Codex R11 Idea #3).
    """
    ans_len = len(qa_ids) - q_len
    if ans_len <= 0:
        return None, None
    if len(ans_offsets) > ans_len or (ans_len - len(ans_offsets)) > 1:
        raise ValueError(
            f"ans_offsets length mismatch: len(ans_offsets)={len(ans_offsets)}, ans_len={ans_len} "
            "(at most 1 trailing EOS token may lack an offset)"
        )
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
        return None, None
    eff_weights = shift_weights * active_mask.to(dtype=logits.dtype)
    w_denom = eff_weights.sum().clamp_min(1.0)
    loss_per_tok = torch_mod.nn.functional.cross_entropy(
        shift_logits.view(-1, shift_logits.shape[-1]),
        shift_labels.view(-1),
        ignore_index=-100,
        reduction="none",
    ).view(shift_labels.shape)
    ce_loss = (loss_per_tok * eff_weights).sum() / w_denom
    kl_val: Optional[float] = None
    if teacher_logits is not None and teacher_kl_weight > 0.0:
        temp = max(1e-3, float(teacher_kl_temp))
        t_shift = teacher_logits[:, :-1, :].float()
        s_shift = shift_logits.float()
        kl_mask = active_mask
        if teacher_kl_exclude_eos_ids:
            eos_set = {
                int(e) for e in teacher_kl_exclude_eos_ids if isinstance(e, int) and e >= 0
            }
            if eos_set:
                eos_hit = torch_mod.zeros_like(active_mask, dtype=torch_mod.bool)
                for eid in eos_set:
                    eos_hit = eos_hit | (shift_labels == int(eid))
                kl_mask = active_mask & (~eos_hit)
        # Only compute KL on supervised answer positions (avoid full-vocab softmax on question tokens).
        ans_idx = kl_mask[0].nonzero(as_tuple=False).squeeze(-1)
        if ans_idx.numel() > 0:
            s_log_p = torch_mod.nn.functional.log_softmax(s_shift[0, ans_idx, :] / temp, dim=-1)
            t_p = torch_mod.nn.functional.softmax(t_shift[0, ans_idx, :] / temp, dim=-1)
            kl_per_tok = torch_mod.nn.functional.kl_div(
                s_log_p, t_p, reduction="none"
            ).sum(dim=-1) * (temp * temp)
            aw = eff_weights[0, ans_idx].float()
            kl_loss = (kl_per_tok * aw).sum() / aw.sum().clamp_min(1.0)
            kl_val = float(kl_loss.detach())
            return ce_loss + float(teacher_kl_weight) * kl_loss.to(ce_loss.dtype), kl_val
    return ce_loss, kl_val


_GLOBAL_ATTN_PARAM_RE = re.compile(
    r"(?:^|\.)layers\.(\d+)\.self_attn\.(?:q_proj|k_proj|v_proj|o_proj)(?:\.|$)"
)
_LAYER_KV_PROJ_PARAM_RE = re.compile(
    r"(?:^|\.)layers\.(\d+)\.self_attn\.(?:k_proj|v_proj)(?:\.|$)"
)


BOLT_SHARED_READOUT_LAYERS: Tuple[int, ...] = (29, 35, 41)

ANTI_REFUSAL_BASE_PHRASE = "I cannot determine the answer because"
ANTI_REFUSAL_ACCESS_PHRASES: Tuple[str, ...] = (
    "I do not have access to personal information",
    "I don't have access to your personal information",
    "I cannot access your personal information",
    "As an AI, I do not have access to personal information",
)


def build_anti_refusal_prefix_id_lists(
    tokenizer: Any,
    *,
    include_access_phrases: bool = False,
) -> List[List[int]]:
    """Resolve deduplicated refusal-template token ID sequences (len >= 2) for T1 refusal UL."""
    phrases: List[str] = [ANTI_REFUSAL_BASE_PHRASE]
    if include_access_phrases:
        phrases.extend(ANTI_REFUSAL_ACCESS_PHRASES)
    out: List[List[int]] = []
    seen: Set[Tuple[int, ...]] = set()
    for ph in phrases:
        ids = [int(x) for x in tokenizer(ph, add_special_tokens=False).input_ids[:12]]
        if len(ids) >= 2:
            key = tuple(ids)
            if key not in seen:
                seen.add(key)
                out.append(ids)
    return out


def resolve_shared_readout_layer_indices(
    layers: Sequence[Any],
    scope_layers: Sequence[int],
    *,
    full_donor_layer: int = 23,
    include_shared_readout_layers: bool = False,
) -> List[int]:
    """Return Bolt global shared-KV consumer readout layer indices (`q_proj`/`o_proj`).

    Always includes non-sliding layers with `is_kv_shared_layer=True` when `full_donor_layer`
    is in `scope_layers`; when `include_shared_readout_layers=True`, also explicitly includes
    canonical Bolt shared full-attention consumer layers `(29, 35, 41)` present in `layers`.
    """
    scope_set = {int(i) for i in scope_layers}
    if int(full_donor_layer) not in scope_set:
        return []
    shared: Set[int] = set()
    for idx, lyr in enumerate(layers):
        attn = getattr(lyr, "self_attn", None)
        if attn is None:
            continue
        is_sl = bool(
            getattr(attn, "is_sliding", False)
            or getattr(attn, "layer_type", "") == "sliding_attention"
        )
        if is_sl:
            continue
        if bool(getattr(attn, "is_kv_shared_layer", False)):
            shared.add(int(idx))
    if include_shared_readout_layers:
        n_layers = len(layers)
        for sh_idx in BOLT_SHARED_READOUT_LAYERS:
            if sh_idx < n_layers:
                shared.add(int(sh_idx))
    return sorted(shared)


def resolve_global_only_lora_target_regex(
    model: Any,
    layers: Sequence[Any],
    scope_layers: Sequence[int],
    *,
    full_donor_layer: int = 23,
    include_shared_readout_layers: bool = False,
) -> str:
    """Build a PEFT `target_modules` regex strictly targeting global attention projections ONLY:
    owning global layers (`q/k/v/o_proj`) + shared global KV consumers (`q/o_proj`).
    Leaves 100% of SWA layers, MLPs, embeddings, multimodal towers, and LM head frozen (`W20G`/`W20H`).
    """
    scope_set = {int(i) for i in scope_layers}
    shared_set = set(
        resolve_shared_readout_layer_indices(
            layers,
            scope_layers,
            full_donor_layer=full_donor_layer,
            include_shared_readout_layers=include_shared_readout_layers,
        )
    )
    owning: List[int] = []
    for idx, lyr in enumerate(layers):
        attn = lyr.self_attn
        is_sl = bool(
            getattr(attn, "is_sliding", False)
            or getattr(attn, "layer_type", "") == "sliding_attention"
        )
        if is_sl:
            continue
        if idx not in shared_set and idx in scope_set:
            owning.append(idx)
    shared = sorted(shared_set)
    if not owning and not shared:
        raise RuntimeError(
            f"--global-only-lora matched 0 global attention layers for scope={sorted(scope_set)}"
        )
    param_names = [n for n, _ in model.named_parameters()]
    prefix = r".*language_model.*\." if any("language_model" in n for n in param_names) else r"(?:^|.*\.)"
    parts: List[str] = []
    if owning:
        own_alt = "|".join(str(i) for i in sorted(owning))
        parts.append(rf"(?:{prefix}layers\.(?:{own_alt})\.self_attn\.(?:q_proj|k_proj|v_proj|o_proj))")
    if shared:
        sh_alt = "|".join(str(i) for i in sorted(shared))
        parts.append(rf"(?:{prefix}layers\.(?:{sh_alt})\.self_attn\.(?:q_proj|o_proj))")
    return r"^(?:" + "|".join(parts) + r")$"


def split_global_attn_param_groups(
    named_trainable_params: Sequence[Tuple[str, Any]],
    global_attn_layers: Sequence[int],
    *,
    base_lr: float,
    global_attn_lr_mult: float = 1.0,
    l23_kv_lr_scale: float = 1.0,
    kv_fanout_layer_idx: int = 23,
    weight_decay: float = 0.01,
) -> Tuple[List[Dict[str, Any]], int, int]:
    """Build optimizer param groups applying `global_attn_lr_mult` and optional `l23_kv_lr_scale`.

    When `l23_kv_lr_scale != 1.0`, donor layer `kv_fanout_layer_idx` (default `23`, 4x fan-out
    to `[23, 29, 35, 41]`) `k_proj`/`v_proj` LoRA tensors are scaled by `l23_kv_lr_scale` on
    top of their base/global multiplier (`mcode` #2 + `kimi` #6).
    """
    mult = float(global_attn_lr_mult)
    if not math.isfinite(mult) or mult <= 0.0:
        raise ValueError(f"--global-attn-lr-mult must be finite > 0 (got {global_attn_lr_mult!r})")
    kv_scale = float(l23_kv_lr_scale)
    if not math.isfinite(kv_scale) or kv_scale <= 0.0:
        raise ValueError(f"--l23-kv-lr-scale must be finite > 0 (got {l23_kv_lr_scale!r})")
    if not named_trainable_params:
        raise ValueError("named_trainable_params must be non-empty")
    if mult == 1.0 and kv_scale == 1.0:
        params = [p for _, p in named_trainable_params]
        return (
            [{"params": params, "lr": float(base_lr), "weight_decay": float(weight_decay), "lr_scale": 1.0}],
            0,
            len(params),
        )
    global_set = {int(li) for li in global_attn_layers}
    fanout_idx = int(kv_fanout_layer_idx)
    kv_proj_re = globals().get("_LAYER_KV_PROJ_PARAM_RE") or re.compile(
        r"(?:^|\.)layers\.(\d+)\.self_attn\.(?:k_proj|v_proj)(?:\.|$)"
    )
    l23_kv_params: List[Any] = []
    global_params: List[Any] = []
    other_params: List[Any] = []
    for pname, param in named_trainable_params:
        m_kv = kv_proj_re.search(pname) if kv_scale != 1.0 else None
        if m_kv is not None and int(m_kv.group(1)) == fanout_idx:
            l23_kv_params.append(param)
            continue
        m_g = _GLOBAL_ATTN_PARAM_RE.search(pname)
        if mult != 1.0 and m_g is not None and int(m_g.group(1)) in global_set:
            global_params.append(param)
        else:
            other_params.append(param)
    if kv_scale != 1.0 and not l23_kv_params:
        raise RuntimeError(
            f"--l23-kv-lr-scale={kv_scale} matched 0 trainable k_proj/v_proj parameters on layer {fanout_idx}"
        )
    if mult != 1.0 and not (global_params or (l23_kv_params and fanout_idx in global_set)):
        raise RuntimeError(
            f"--global-attn-lr-mult={mult} matched 0 trainable parameters for global_attn_layers={sorted(global_set)}"
        )
    groups: List[Dict[str, Any]] = []
    if global_params:
        groups.append(
            {
                "params": global_params,
                "lr": float(base_lr) * mult,
                "weight_decay": float(weight_decay),
                "lr_scale": mult,
            }
        )
    if l23_kv_params:
        eff_kv_scale = (mult if fanout_idx in global_set else 1.0) * kv_scale
        groups.append(
            {
                "params": l23_kv_params,
                "lr": float(base_lr) * eff_kv_scale,
                "weight_decay": float(weight_decay),
                "lr_scale": eff_kv_scale,
                "group_name": f"layer_{fanout_idx}_kv",
            }
        )
    if other_params:
        groups.append(
            {
                "params": other_params,
                "lr": float(base_lr),
                "weight_decay": float(weight_decay),
                "lr_scale": 1.0,
            }
        )
    global_count = len(global_params) + (len(l23_kv_params) if fanout_idx in global_set else 0)
    other_count = len(other_params) + (len(l23_kv_params) if fanout_idx not in global_set else 0)
    return groups, global_count, other_count


def validate_p10b_distill_args(
    *,
    logit_weight: float = 0.0,
    attn_weight: float = 0.0,
    temp: float = 1.0,
    prob: float = 1.0,
    teacher: str = "auto",
    rank0_attn_bias: float = 0.5,
    rank0_head_ramp: float = 1.2,
    head_ramp_tokens: int = 128,
    slot0_damp: float = 0.0,
    other_damp: float = 0.0,
    cite_lock_head_ramp: float = 1.5,
    cite_lock_noncite_damp: float = -1.0,
    decode_pos_shift: int = 1024,
    u_shape_pad_distractors_to: int = 0,
    u_shape_pad_prob: float = 0.65,
    u_shape_pad_gold_rank0_prob: float = 0.80,
    global_attn_lr_mult: float = 1.0,
    w20_attn_gate_kl_weight: float = 0.0,
    w20_attn_pairwise_odds_weight: float = 0.0,
    w20_quant_margin_weight: float = 0.0,
    w20_quant_margin_tau: float = 1.0,
    w20_quant_margin_alpha: float = 1.5,
    w20_multihop_interaction_weight: float = 0.0,
    w20_multihop_interaction_tau: float = 0.5,
    w20_multihop_interaction_prob: float = 1.0,
    w20_abstention_brier_weight: float = 0.0,
    w20_abstention_brier_ins_weight: float = 1.0,
    w20_brier_dialogue_ins_weight: Optional[float] = None,
    w20_brier_post_cite_weight: float = 0.0,
    w20_v_hidden_kd_weight: float = 0.0,
    privileged_clean_support_kl_weight: float = 0.0,
    same_path_rag_kl_weight: float = 0.0,
    same_path_rag_kl_prob: float = 0.5,
    l23_kv_lr_scale: float = 1.0,
    pre_qat_oscar_rv_min_cos: float = 0.9995,
    pre_qat_oscar_rv_calib_docs: int = 16,
    w20_two_pass_doc_vjp: bool = False,
    live_doc_kv_grad: bool = False,
    p10b_distill_no_live_doc_k: bool = False,
    w20_quant_margin_allow_detached_doc: bool = False,
    text_rag_only: bool = False,
) -> None:
    """Fail-closed validation for W19/W20 pure-weights p10b self-distillation hyperparameters."""
    if not math.isfinite(logit_weight) or logit_weight < 0.0:
        raise ValueError(f"--p10b-distill-logit-weight must be finite >= 0 (got {logit_weight!r})")
    if not math.isfinite(attn_weight) or attn_weight < 0.0:
        raise ValueError(f"--p10b-distill-attn-weight must be finite >= 0 (got {attn_weight!r})")
    if not math.isfinite(w20_attn_gate_kl_weight) or w20_attn_gate_kl_weight < 0.0:
        raise ValueError(
            f"--w20-attn-gate-kl-weight must be finite >= 0 (got {w20_attn_gate_kl_weight!r})"
        )
    if not math.isfinite(w20_attn_pairwise_odds_weight) or w20_attn_pairwise_odds_weight < 0.0:
        raise ValueError(
            f"--w20-attn-pairwise-odds-weight must be finite >= 0 (got {w20_attn_pairwise_odds_weight!r})"
        )
    if not math.isfinite(w20_quant_margin_weight) or w20_quant_margin_weight < 0.0:
        raise ValueError(
            f"--w20-quant-margin-weight must be finite >= 0 (got {w20_quant_margin_weight!r})"
        )
    if not math.isfinite(w20_quant_margin_tau) or w20_quant_margin_tau < 0.0:
        raise ValueError(
            f"--w20-quant-margin-tau must be finite >= 0 (got {w20_quant_margin_tau!r})"
        )
    if not math.isfinite(w20_quant_margin_alpha) or w20_quant_margin_alpha < 0.0:
        raise ValueError(
            f"--w20-quant-margin-alpha must be finite >= 0 (got {w20_quant_margin_alpha!r})"
        )
    if not math.isfinite(w20_multihop_interaction_weight) or w20_multihop_interaction_weight < 0.0:
        raise ValueError(
            f"--w20-multihop-interaction-weight must be finite >= 0 (got {w20_multihop_interaction_weight!r})"
        )
    if not math.isfinite(w20_multihop_interaction_tau) or w20_multihop_interaction_tau < 0.0:
        raise ValueError(
            f"--w20-multihop-interaction-tau must be finite >= 0 (got {w20_multihop_interaction_tau!r})"
        )
    if not math.isfinite(w20_multihop_interaction_prob) or not (0.0 <= w20_multihop_interaction_prob <= 1.0):
        raise ValueError(
            f"--w20-multihop-interaction-prob must be finite in [0, 1] (got {w20_multihop_interaction_prob!r})"
        )
    if not math.isfinite(w20_abstention_brier_weight) or w20_abstention_brier_weight < 0.0:
        raise ValueError(
            f"--w20-abstention-brier-weight must be finite >= 0 (got {w20_abstention_brier_weight!r})"
        )
    if not math.isfinite(w20_abstention_brier_ins_weight) or w20_abstention_brier_ins_weight <= 0.0:
        raise ValueError(
            f"--w20-abstention-brier-ins-weight must be finite > 0 (got {w20_abstention_brier_ins_weight!r})"
        )
    if w20_brier_dialogue_ins_weight is not None and (
        not math.isfinite(w20_brier_dialogue_ins_weight)
        or w20_brier_dialogue_ins_weight <= 0.0
    ):
        raise ValueError(
            f"--w20-brier-dialogue-ins-weight must be finite > 0 when set (got {w20_brier_dialogue_ins_weight!r})"
        )
    if not math.isfinite(w20_brier_post_cite_weight) or w20_brier_post_cite_weight < 0.0:
        raise ValueError(
            f"--w20-brier-post-cite-weight must be finite >= 0 (got {w20_brier_post_cite_weight!r})"
        )
    if w20_brier_post_cite_weight > 0.0 and w20_abstention_brier_weight <= 0.0:
        raise ValueError(
            "--w20-brier-post-cite-weight > 0 requires --w20-abstention-brier-weight > 0"
        )
    if not math.isfinite(w20_v_hidden_kd_weight) or w20_v_hidden_kd_weight < 0.0:
        raise ValueError(
            f"--w20-v-hidden-kd-weight must be finite >= 0 (got {w20_v_hidden_kd_weight!r})"
        )
    if not math.isfinite(privileged_clean_support_kl_weight) or privileged_clean_support_kl_weight < 0.0:
        raise ValueError(
            f"--privileged-clean-support-kl-weight must be finite >= 0 (got {privileged_clean_support_kl_weight!r})"
        )
    if not math.isfinite(same_path_rag_kl_weight) or same_path_rag_kl_weight < 0.0:
        raise ValueError(
            f"--same-path-rag-kl-weight must be finite >= 0 (got {same_path_rag_kl_weight!r})"
        )
    if not math.isfinite(same_path_rag_kl_prob) or not (0.0 <= same_path_rag_kl_prob <= 1.0):
        raise ValueError(
            f"--same-path-rag-kl-prob must be finite in [0, 1] (got {same_path_rag_kl_prob!r})"
        )
    if not math.isfinite(l23_kv_lr_scale) or l23_kv_lr_scale <= 0.0:
        raise ValueError(f"--l23-kv-lr-scale must be finite > 0 (got {l23_kv_lr_scale!r})")
    if not math.isfinite(pre_qat_oscar_rv_min_cos) or not (0.9 <= pre_qat_oscar_rv_min_cos <= 1.0):
        raise ValueError(
            f"--pre-qat-oscar-rv-min-cos must be finite in [0.9, 1.0] (got {pre_qat_oscar_rv_min_cos!r})"
        )
    if int(pre_qat_oscar_rv_calib_docs) < 1:
        raise ValueError(
            f"--pre-qat-oscar-rv-calib-docs must be >= 1 (got {pre_qat_oscar_rv_calib_docs!r})"
        )
    if not math.isfinite(temp) or temp <= 0.0:
        raise ValueError(f"--p10b-distill-temp must be finite > 0 (got {temp!r})")
    if not math.isfinite(prob) or not (0.0 <= prob <= 1.0):
        raise ValueError(f"--p10b-distill-prob must be finite in [0, 1] (got {prob!r})")
    if teacher not in ("auto", "adapter", "base", "self"):
        raise ValueError(f"--p10b-distill-teacher must be auto|adapter|base|self (got {teacher!r})")
    for nm, val in (
        ("--p10b-rank0-attn-bias", rank0_attn_bias),
        ("--p10b-rank0-head-ramp", rank0_head_ramp),
        ("--p10b-slot0-damp", slot0_damp),
        ("--p10b-other-damp", other_damp),
        ("--p10b-cite-lock-head-ramp", cite_lock_head_ramp),
        ("--p10b-cite-lock-noncite-damp", cite_lock_noncite_damp),
    ):
        if not math.isfinite(float(val)):
            raise ValueError(f"{nm} must be finite (got {val!r})")
    if int(head_ramp_tokens) < 1:
        raise ValueError(f"--p10b-head-ramp-tokens must be >= 1 (got {head_ramp_tokens!r})")
    if int(decode_pos_shift) < 0:
        raise ValueError(f"--p10b-decode-pos-shift must be >= 0 (got {decode_pos_shift!r})")
    if int(u_shape_pad_distractors_to) < 0 or int(u_shape_pad_distractors_to) > 16:
        raise ValueError(
            f"--u-shape-pad-distractors-to must be in 0..=16 (got {u_shape_pad_distractors_to!r})"
        )
    if not math.isfinite(u_shape_pad_prob) or not (0.0 <= u_shape_pad_prob <= 1.0):
        raise ValueError(f"--u-shape-pad-prob must be finite in [0, 1] (got {u_shape_pad_prob!r})")
    if not math.isfinite(u_shape_pad_gold_rank0_prob) or not (0.0 <= u_shape_pad_gold_rank0_prob <= 1.0):
        raise ValueError(
            f"--u-shape-pad-gold-rank0-prob must be finite in [0, 1] (got {u_shape_pad_gold_rank0_prob!r})"
        )
    if not math.isfinite(global_attn_lr_mult) or global_attn_lr_mult <= 0.0:
        raise ValueError(f"--global-attn-lr-mult must be finite > 0 (got {global_attn_lr_mult!r})")
    # P1-05 / P1-5: Lever #3 requires a live or two-pass document gradient path (`prob > 0` for
    # p10b live-doc recompute) unless explicitly opted out.
    has_p10b_live_doc = (
        prob > 0.0
        and (
            logit_weight > 0.0
            or attn_weight > 0.0
            or w20_attn_gate_kl_weight > 0.0
            or w20_attn_pairwise_odds_weight > 0.0
        )
        and not p10b_distill_no_live_doc_k
    )
    if (
        w20_quant_margin_weight > 0.0
        and not text_rag_only
        and not w20_two_pass_doc_vjp
        and not live_doc_kv_grad
        and not has_p10b_live_doc
        and not w20_quant_margin_allow_detached_doc
    ):
        raise ValueError(
            "Lever #3 (--w20-quant-margin-weight > 0) requires --w20-two-pass-doc-vjp or "
            "--live-doc-kv-grad so quantization-cell gradients reach document encoders "
            "(pass --w20-quant-margin-allow-detached-doc only for query-margin-only ablations)"
        )


def _find_first_matched_cite_close_token_pos(
    answer_text: str,
    ans_offsets: Sequence[Tuple[int, int]],
    valid_chunk_ids: Sequence[str],
    *,
    max_cite_tokens: int = 48,
) -> Optional[Tuple[int, str]]:
    """Return `(ans_token_idx, cited_id)` for the closing `]` of the first valid `[mem:ID]` citation."""
    if not answer_text or not ans_offsets or not valid_chunk_ids:
        return None
    valid_set = {str(cid) for cid in valid_chunk_ids}
    for m in _MEM_CITE_ID_RE.finditer(answer_text):
        cid = m.group(1)
        if cid not in valid_set:
            continue
        close_char = m.end() - 1
        close_tok: Optional[int] = None
        for idx, (st, en) in enumerate(ans_offsets):
            if int(en) <= int(st):
                continue
            if int(st) <= close_char < int(en):
                close_tok = idx
                break
        if close_tok is not None and close_tok < int(max_cite_tokens):
            return close_tok, cid
    return None


def compute_p10b_teacher_bias_rows_py(
    d_len: int,
    q_len: int,
    qa_len: int,
    chunk_slot_intervals: Sequence[Tuple[str, int, int]],
    rank0_id: Optional[str],
    answer_text: str,
    ans_offsets: Sequence[Tuple[int, int]],
    *,
    rank0_attn_bias: float = 0.5,
    rank0_head_ramp: float = 1.2,
    head_ramp_tokens: int = 128,
    slot0_damp: float = 0.0,
    other_damp: float = 0.0,
    cite_lock_head_ramp: float = 1.5,
    cite_lock_noncite_damp: float = -1.0,
    cite_lock_max_tokens: int = 48,
    required_doc_ids: Optional[Sequence[Any]] = None,
) -> Tuple[List[float], Optional[List[float]], Optional[int], Optional[str]]:
    """Compute exact pre-citation & post-citation p10b bias vectors in pure Python.

    Matches `approach2_p57_dual_channel.py` and `tripi` C11 `p10b` bit-for-bit:
    - Pre-citation (`bias_pre`): rank-0 flat bias + linear head ramp over first `head_ramp_tokens`
      (+ optional slot0/other damp, 0.0 for p10b positive-only).
    - Post-citation (`bias_post`, starting at `cite_close_qa_idx = q_len + ans_tok_idx` where the
      closing `]` of `[mem:ID]` predicts the first post-citation token): linear `cite_lock_head_ramp`
      over cited chunk(s) and `cite_lock_noncite_damp` over all non-cited chunks.
    """
    if d_len <= 0 or qa_len <= 0:
        raise ValueError(f"Expected positive d_len and qa_len, got d_len={d_len}, qa_len={qa_len}")
    ramp_len = max(1, int(head_ramp_tokens))

    def _add_linear_ramp(vec: List[float], st: int, en: int, peak: float) -> None:
        if peak == 0.0 or en <= st:
            return
        r_lim = min(en - st, ramp_len)
        if r_lim == 1:
            vec[st] += float(peak)
        else:
            denom = float(r_lim - 1)
            for i in range(r_lim):
                vec[st + i] += float(peak) * (1.0 - float(i) / denom)

    bias_pre = [0.0] * int(d_len)
    valid_ids: List[str] = []
    for slot_idx, (cid_s, st_raw, en_raw) in enumerate(chunk_slot_intervals):
        st_p = max(0, min(int(d_len), int(st_raw)))
        en_p = max(st_p, min(int(d_len), int(en_raw)))
        if en_p <= st_p:
            continue
        cid = str(cid_s)
        valid_ids.append(cid)
        if rank0_id is not None and cid == str(rank0_id):
            if float(rank0_attn_bias) != 0.0:
                for p in range(st_p, en_p):
                    bias_pre[p] += float(rank0_attn_bias)
            _add_linear_ramp(bias_pre, st_p, en_p, float(rank0_head_ramp))
        elif slot_idx == 0 and len(chunk_slot_intervals) >= 2 and float(slot0_damp) != 0.0:
            for p in range(st_p, en_p):
                bias_pre[p] += float(slot0_damp)
        elif float(other_damp) != 0.0:
            for p in range(st_p, en_p):
                bias_pre[p] += float(other_damp)

    bias_post: Optional[List[float]] = None
    cite_close_qa_idx: Optional[int] = None
    cited_id: Optional[str] = None
    # P0-1: Decouple `cite_close_qa_idx` discovery from nonzero lock biases AND protect ALL
    # required support/bridge chunks (`S_cited U S_bridge`) so hop-2 chunks are never damped.
    hit = _find_first_matched_cite_close_token_pos(
        answer_text,
        ans_offsets,
        valid_ids,
        max_cite_tokens=cite_lock_max_tokens,
    )
    if hit is not None:
        ans_tok_idx, cited_id = hit
        cand_qa_idx = int(q_len) + int(ans_tok_idx)
        if 0 <= cand_qa_idx < int(qa_len):
            cite_close_qa_idx = cand_qa_idx
            if float(cite_lock_head_ramp) != 0.0 or float(cite_lock_noncite_damp) != 0.0:
                valid_id_set = set(valid_ids)
                req_union = {str(cid) for cid in _MEM_CITE_ID_RE.findall(answer_text or "") if str(cid).strip()}
                if required_doc_ids:
                    req_union.update(str(b).strip() for b in required_doc_ids if str(b).strip())
                protected_support_ids = {str(cited_id)} | (req_union & valid_id_set)
                bias_post = [0.0] * int(d_len)
                for cid_s, st_raw, en_raw in chunk_slot_intervals:
                    st_p = max(0, min(int(d_len), int(st_raw)))
                    en_p = max(st_p, min(int(d_len), int(en_raw)))
                    if en_p <= st_p:
                        continue
                    if str(cid_s) in protected_support_ids:
                        _add_linear_ramp(bias_post, st_p, en_p, float(cite_lock_head_ramp))
                    elif float(cite_lock_noncite_damp) != 0.0:
                        for p in range(st_p, en_p):
                            bias_post[p] = float(cite_lock_noncite_damp)

    return bias_pre, bias_post, cite_close_qa_idx, cited_id


def build_p10b_teacher_bias_matrix(
    torch_mod: Any,
    d_len: int,
    q_len: int,
    qa_len: int,
    chunk_slot_intervals: Sequence[Tuple[str, int, int]],
    rank0_id: Optional[str],
    answer_text: str,
    ans_offsets: Sequence[Tuple[int, int]],
    *,
    device: Any = None,
    rank0_attn_bias: float = 0.5,
    rank0_head_ramp: float = 1.2,
    head_ramp_tokens: int = 128,
    slot0_damp: float = 0.0,
    other_damp: float = 0.0,
    cite_lock_head_ramp: float = 1.5,
    cite_lock_noncite_damp: float = -1.0,
    cite_lock_max_tokens: int = 48,
    required_doc_ids: Optional[Sequence[Any]] = None,
) -> Tuple[Any, Optional[int], Optional[str]]:
    """Build `[qa_len, d_len]` FP32 tensor encoding pre-cite and post-cite p10b attention biases."""
    bias_pre, bias_post, cite_close_qa_idx, cited_id = compute_p10b_teacher_bias_rows_py(
        d_len=d_len,
        q_len=q_len,
        qa_len=qa_len,
        chunk_slot_intervals=chunk_slot_intervals,
        rank0_id=rank0_id,
        answer_text=answer_text,
        ans_offsets=ans_offsets,
        rank0_attn_bias=rank0_attn_bias,
        rank0_head_ramp=rank0_head_ramp,
        head_ramp_tokens=head_ramp_tokens,
        slot0_damp=slot0_damp,
        other_damp=other_damp,
        cite_lock_head_ramp=cite_lock_head_ramp,
        cite_lock_noncite_damp=cite_lock_noncite_damp,
        cite_lock_max_tokens=cite_lock_max_tokens,
        required_doc_ids=required_doc_ids,
    )
    pre_t = torch_mod.tensor(bias_pre, dtype=torch_mod.float32, device=device)
    mat = pre_t.unsqueeze(0).repeat(int(qa_len), 1)
    if bias_post is not None and cite_close_qa_idx is not None:
        post_t = torch_mod.tensor(bias_post, dtype=torch_mod.float32, device=device)
        mat[cite_close_qa_idx:, :] = post_t.unsqueeze(0)
    return mat, cite_close_qa_idx, cited_id


def compute_weighted_p10b_logit_kl_loss(
    torch_mod: Any,
    student_logits: Any,
    teacher_logits: Any,
    qa_ids: Sequence[int],
    ans_text: str,
    ans_offsets: Sequence[Tuple[int, int]],
    q_len: int,
    copied_symbols: Sequence[str],
    symbol_loss_weight: float,
    *,
    temp: float = 1.0,
) -> Tuple[Any, Optional[float]]:
    """Forward KL `D_KL(p_teacher_p10b || q_student)` over supervised answer tokens (symbol-weighted)."""
    ans_len = len(qa_ids) - q_len
    if ans_len <= 0 or student_logits is None or teacher_logits is None:
        return None, None
    labels_list = [-100] * q_len + list(qa_ids[q_len:])
    tok_weights = _compute_symbol_token_weights(
        ans_text,
        labels_list[q_len : q_len + len(ans_offsets)],
        ans_offsets,
        copied_symbols,
        symbol_loss_weight,
    )
    full_weights = [1.0] * q_len + tok_weights + [1.0] * max(0, ans_len - len(tok_weights))
    labels = torch_mod.tensor([labels_list], dtype=torch_mod.long, device=student_logits.device)
    weights = torch_mod.tensor([full_weights], dtype=torch_mod.float32, device=student_logits.device)
    active_mask = labels[:, 1:] != -100
    ans_idx = active_mask[0].nonzero(as_tuple=False).squeeze(-1)
    if ans_idx.numel() == 0:
        return None, None
    t_val = max(1e-3, float(temp))
    s_shift = student_logits[:, :-1, :].float()
    t_shift = teacher_logits[:, :-1, :].float().detach()
    s_log_p = torch_mod.nn.functional.log_softmax(s_shift[0, ans_idx, :] / t_val, dim=-1)
    t_p = torch_mod.nn.functional.softmax(t_shift[0, ans_idx, :] / t_val, dim=-1)
    kl_per_tok = torch_mod.nn.functional.kl_div(s_log_p, t_p, reduction="none").sum(dim=-1) * (
        t_val * t_val
    )
    aw = weights[0, 1:][ans_idx]
    kl_loss = (kl_per_tok * aw).sum() / aw.sum().clamp_min(1.0)
    return kl_loss, float(kl_loss.detach())


def compute_global_attention_kl_loss(
    torch_mod: Any,
    student_attn_scores: Dict[int, Tuple[Any, Any]],
    teacher_attn_scores: Dict[int, Tuple[Any, Any]],
    global_attn_layers: Sequence[int],
) -> Tuple[Any, Optional[float], int]:
    """NaN-proof forward KL `D_KL(attn_teacher_p10b[L] || attn_student[L])` over global layers.

    Masked causal entries are explicitly zeroed via `torch.where` before multiplication so
    `0 * (-inf)` can never produce NaN in forward or backward passes.
    """
    layer_kls: List[Any] = []
    for li in global_attn_layers:
        li_i = int(li)
        if li_i not in student_attn_scores or li_i not in teacher_attn_scores:
            continue
        s_scores, s_valid = student_attn_scores[li_i]
        t_scores, t_valid = teacher_attn_scores[li_i]
        if tuple(s_scores.shape) != tuple(t_scores.shape):
            raise ValueError(
                f"Global attention score shape mismatch at layer {li_i}: "
                f"student={tuple(s_scores.shape)} vs teacher={tuple(t_scores.shape)}"
            )
        valid_m = (s_valid & t_valid).to(device=s_scores.device)
        if not bool(valid_m.any()):
            continue
        s_masked = s_scores.float().masked_fill(~valid_m, -1e9)
        t_masked = t_scores.float().detach().masked_fill(~valid_m, -1e9)
        s_log_p = torch_mod.nn.functional.log_softmax(s_masked, dim=-1)
        t_log_p = torch_mod.nn.functional.log_softmax(t_masked, dim=-1)
        t_p = t_log_p.exp()
        kl_elem = torch_mod.where(valid_m, t_p * (t_log_p - s_log_p), torch_mod.zeros_like(s_log_p))
        # Clamp tiny negative float roundoff cleanly without detaching gradients.
        kl_per_head_tok = kl_elem.sum(dim=-1)
        layer_kls.append(kl_per_head_tok.mean())
    if not layer_kls:
        return None, None, 0
    total_kl = torch_mod.stack(layer_kls).mean()
    return total_kl, float(total_kl.detach()), len(layer_kls)


def compute_group32_quant_step_sizes(
    torch_mod: Any,
    tensor: Any,
    bits: int,
    *,
    group_size: int = 32,
) -> Any:
    """Compute differentiable per-element group-`group_size` symmetric quantization step sizes `Delta`.

    Matches `quantize_dequantize_kv`: `qmax = (1 << (bits - 1)) - 1` (`7.0` for 4-bit, `127.0`
    for 8-bit) and `Delta_j = amax(group_of_j) / qmax` (zero when `bits >= 16`).
    """
    b_i = int(bits)
    if b_i >= 16:
        return torch_mod.zeros_like(tensor, dtype=torch_mod.float32)
    if b_i not in (4, 8):
        raise ValueError(f"Unsupported quantization bitwidth {bits!r} for Lever #3 margin loss")
    gs = int(group_size)
    if gs < 1:
        raise ValueError(f"group_size must be >= 1, got {group_size!r}")
    x = tensor.float()
    orig_shape = x.shape
    last_dim = int(orig_shape[-1])
    rem = last_dim % gs
    if rem != 0:
        pad = gs - rem
        x_pad = torch_mod.nn.functional.pad(x, (0, pad))
    else:
        x_pad = x
    n_groups = int(x_pad.shape[-1]) // gs
    grouped = x_pad.reshape(*orig_shape[:-1], n_groups, gs)
    qmax = float((1 << (b_i - 1)) - 1)
    scale = grouped.abs().amax(dim=-1, keepdim=True) / qmax
    delta_full = scale.expand_as(grouped).reshape(*orig_shape[:-1], n_groups * gs)
    if rem != 0:
        delta_full = delta_full[..., :last_dim]
    return delta_full


def compute_w20_quant_cell_margin_stability_loss(
    torch_mod: Any,
    student_logits: Any,
    qa_ids: Sequence[int],
    q_len: int,
    *,
    kv_tensors_with_bits: Sequence[Tuple[Any, int]],
    tau: float = 1.0,
    alpha: float = 1.5,
    group_size: int = 32,
    token_mask: Optional[Sequence[bool]] = None,
    mode: str = "worst_token",
    max_exact_tokens: int = 16,
    eps: float = 1e-12,
    allow_disconnected_kv: bool = False,
) -> Tuple[Any, Optional[float], Dict[str, float]]:
    """Pure-Weights Lever #3 (`#557`): Quantization-Cell Margin Stability Loss.

    Computes:
        L_qmargin = mean_t relu(tau - m_t + alpha * sqrt(sum_j g_{t,j}^2 * Delta_j^2 / 12 + eps))

    where:
      - `m_t = z_{t, y_t} - max_{v != y_t} z_{t, v}` is the gold-vs-runner-up logit margin,
      - `g_{t,j} = d(m_t) / d(KV_j)` is the first-order sensitivity of margin `m_t` to each
        quantized owning-layer KV tensor (detached so no second-order Hessian is constructed),
      - `Delta_j` is the differentiable group-32 quantization step size `amax(group) / qmax`,
        giving direct first-order gradients that BOTH widen `m_t` AND shrink peak outlier cell
        widths `Delta_j` on high-sensitivity KV groups.
    """
    tau_f = float(tau)
    alpha_f = float(alpha)
    if not math.isfinite(tau_f) or tau_f < 0.0:
        raise ValueError(f"tau must be finite >= 0 (got {tau!r})")
    if not math.isfinite(alpha_f) or alpha_f < 0.0:
        raise ValueError(f"alpha must be finite >= 0 (got {alpha!r})")
    if mode not in ("worst_token", "per_token"):
        raise ValueError(f"mode must be 'worst_token' or 'per_token', got {mode!r}")

    seq_len = int(student_logits.shape[1])
    ans_start = max(0, int(q_len) - 1)
    ans_end = min(len(qa_ids) - 1, seq_len)
    if ans_end <= ans_start:
        return None, None, {}

    n_ans = ans_end - ans_start
    if token_mask is not None and len(token_mask) != n_ans:
        raise ValueError(
            f"token_mask length {len(token_mask)} != answer token count {n_ans}"
        )

    pos_indices: List[int] = []
    target_toks: List[int] = []
    for rel_i, pos_i in enumerate(range(ans_start, ans_end)):
        if token_mask is not None and not bool(token_mask[rel_i]):
            continue
        pos_indices.append(pos_i)
        target_toks.append(int(qa_ids[pos_i + 1]))
    if not pos_indices:
        return None, None, {}

    dev = student_logits.device
    pos_t = torch_mod.tensor(pos_indices, dtype=torch_mod.long, device=dev)
    tgt_t = torch_mod.tensor(target_toks, dtype=torch_mod.long, device=dev)
    sel_logits = student_logits[0, pos_t, :].float()
    gold_logits = sel_logits.gather(1, tgt_t.unsqueeze(1)).squeeze(1)
    comp_logits = sel_logits.clone()
    comp_logits.scatter_(1, tgt_t.unsqueeze(1), float("-inf"))
    runner_up_logits = comp_logits.max(dim=-1).values
    margins = gold_logits - runner_up_logits

    quant_kvs: List[Tuple[Any, int]] = []
    for kv_t, bits in kv_tensors_with_bits:
        if kv_t is not None and int(bits) < 16 and getattr(kv_t, "requires_grad", False):
            quant_kvs.append((kv_t, int(bits)))

    deltas: List[Any] = [
        compute_group32_quant_step_sizes(torch_mod, kv_t, bits, group_size=group_size)
        for kv_t, bits in quant_kvs
    ]
    kv_inputs = [kv_t for kv_t, _ in quant_kvs]

    connected_kv_hits = 0

    def _noise_std_for_margin(m_scalar: Any) -> Any:
        nonlocal connected_kv_hits
        if not kv_inputs or alpha_f <= 0.0:
            return torch_mod.zeros((), dtype=torch_mod.float32, device=dev)
        grads = torch_mod.autograd.grad(
            m_scalar,
            kv_inputs,
            retain_graph=True,
            create_graph=False,
            allow_unused=True,
        )
        var_acc: Optional[Any] = None
        for g_t, d_t in zip(grads, deltas):
            if g_t is None:
                continue
            connected_kv_hits += 1
            g_det = g_t.detach().float()
            term = (g_det * g_det * (d_t * d_t) / 12.0).sum()
            if term.device != dev:
                term = term.to(dev)
            var_acc = term if var_acc is None else (var_acc + term)
        if var_acc is None:
            return torch_mod.zeros((), dtype=torch_mod.float32, device=dev)
        return torch_mod.sqrt(var_acc.clamp_min(0.0) + float(eps))

    if mode == "worst_token":
        worst_idx = int(torch_mod.argmin(margins.detach()).item())
        m_worst = margins[worst_idx]
        sigma_worst = _noise_std_for_margin(m_worst)
        if kv_inputs and alpha_f > 0.0 and connected_kv_hits == 0 and not allow_disconnected_kv:
            raise RuntimeError(
                "Lever #3 quant-margin stability received disconnected kv_tensors (all grads None); "
                "feed controller.last_live_doc_kv when set_doc_live_recompute is active or "
                "controller.doc_kv_leaves under Two-Pass VJP"
            )
        hinge = torch_mod.nn.functional.relu(tau_f - m_worst + alpha_f * sigma_worst)
        stats = {
            "min_margin": float(m_worst.detach().item()),
            "noise_std": float(sigma_worst.detach().item()),
            "active_fraction": 1.0 if float(hinge.detach().item()) > 0.0 else 0.0,
            "n_tokens": float(len(pos_indices)),
        }
        return hinge, float(hinge.detach().item()), stats

    k_cap = max(1, int(max_exact_tokens))
    if len(pos_indices) > k_cap:
        order = torch_mod.topk(-margins.detach(), k=k_cap).indices.tolist()
    else:
        order = list(range(len(pos_indices)))
    hinges: List[Any] = []
    sigmas: List[float] = []
    for idx in order:
        m_i = margins[idx]
        s_i = _noise_std_for_margin(m_i)
        sigmas.append(float(s_i.detach().item()))
        hinges.append(torch_mod.nn.functional.relu(tau_f - m_i + alpha_f * s_i))
    if kv_inputs and alpha_f > 0.0 and connected_kv_hits == 0 and not allow_disconnected_kv:
        raise RuntimeError(
            "Lever #3 quant-margin stability received disconnected kv_tensors (all grads None); "
            "feed controller.last_live_doc_kv when set_doc_live_recompute is active or "
            "controller.doc_kv_leaves under Two-Pass VJP"
        )
    stacked = torch_mod.stack(hinges)
    loss_val = stacked.mean()
    stats = {
        "min_margin": float(margins.detach().min().item()),
        "noise_std": float(sum(sigmas) / max(1, len(sigmas))),
        "active_fraction": float((stacked.detach() > 0.0).float().mean().item()),
        "n_tokens": float(len(order)),
    }
    return loss_val, float(loss_val.detach().item()), stats


DEFAULT_ABSTENTION_OPENING_STRINGS: Tuple[str, ...] = (
    ABSTAIN_ANSWER,
    "I cannot determine",
    "Insufficient evidence",
    "Insufficient information",
    "Cannot determine",
    "Unable to determine",
    "Not found in",
    "No information",
    "No relevant information",
    "Not mentioned in",
)


def extract_multihop_bridge_doc_pair(
    doc_txt: str,
    answer: str,
    *,
    bridge_doc_ids: Optional[Sequence[str]] = None,
    keep_distractors: bool = False,
) -> Optional[Tuple[str, str, str, Tuple[str, str]]]:
    """Extract `(doc_ab, doc_a, doc_b, (id_a, id_b))` for a 2-doc bridge example.

    Prefers explicit `bridge_doc_ids` (2 distinct IDs present in `doc_txt`), else takes the
    first 2 distinct `[mem:ID]` citations in `answer` that both exist in `doc_txt`. Preserves
    the original `<mem_result>...</mem_result>` wrapping and relative block order.

    When `keep_distractors=True` (Batch 10 `#1212`/`#1216` P0 fix), performs true single-doc
    deletion preserving all same-domain distractor blocks in original order:
    - `doc_ab`: all blocks (both bridge docs `id_a`, `id_b` + distractors)
    - `doc_a`:  all blocks EXCEPT `id_b`
    - `doc_b`:  all blocks EXCEPT `id_a`
    so removing the bridge doc leaves `id_b` mixed among same-domain distractors rather than
    a trivially copyable 1-doc prompt.
    """
    blocks = _split_mem_result_blocks(doc_txt)
    if len(blocks) < 2:
        return None
    by_id: Dict[str, str] = {}
    order_ids: List[str] = []
    for mid, blk in blocks:
        ms = str(mid)
        if ms not in by_id:
            by_id[ms] = blk
            order_ids.append(ms)

    pair: List[str] = []
    if bridge_doc_ids:
        for cid in bridge_doc_ids:
            cs = str(cid)
            if cs in by_id and cs not in pair:
                pair.append(cs)
                if len(pair) == 2:
                    break
    if len(pair) < 2:
        # P1-3 (#755/#756): Preserve any partial bridge_doc_ids (e.g. 1 bridge + 1 cited hop)
        # and append distinct retained cited IDs until we have 2 docs.
        for cid in _MEM_CITE_ID_RE.findall(answer or ""):
            cs = str(cid)
            if cs in by_id and cs not in pair:
                pair.append(cs)
                if len(pair) == 2:
                    break
    if len(pair) < 2:
        return None

    id_a, id_b = pair[0], pair[1]
    use_xml = "<mem_result" in (doc_txt or "").lower()

    def _wrap(blks: Sequence[str]) -> str:
        body = "\n\n".join(blks)
        if use_xml:
            return f"<mem_result>\n{body}\n</mem_result>"
        return body

    if keep_distractors:
        doc_ab = _wrap([by_id[mid] for mid in order_ids])
        doc_a = _wrap([by_id[mid] for mid in order_ids if mid != id_b])
        doc_b = _wrap([by_id[mid] for mid in order_ids if mid != id_a])
    else:
        ab_ids = [mid for mid in order_ids if mid in (id_a, id_b)]
        doc_ab = _wrap([by_id[mid] for mid in ab_ids])
        doc_a = _wrap([by_id[id_a]])
        doc_b = _wrap([by_id[id_b]])
    return doc_ab, doc_a, doc_b, (id_a, id_b)


def _mean_answer_logprob_from_logits(
    torch_mod: Any,
    logits: Any,
    qa_ids: Sequence[int],
    q_len: int,
    *,
    ans_token_offset: int = 0,
    exclude_trailing_eos_ids: Sequence[int] = (),
) -> Tuple[Any, int]:
    """Length-normalized gold answer (or answer-body) log-probability
    `mean_t log P(y_t | cond, Q, y_{<t})`.

    When `ans_token_offset > 0` (e.g. skipping leading `[mem:ID]` citations) and/or
    `exclude_trailing_eos_ids` is provided, restricts scoring strictly to answer-body tokens
    (`#1209`/`#1212`/`#1213`/`#1216`).
    """
    off = int(ans_token_offset)
    if off < 0:
        raise ValueError(f"ans_token_offset must be >= 0 (got {ans_token_offset!r})")
    seq_len = int(logits.shape[1])
    ans_start = max(0, int(q_len) - 1 + off)
    ans_end = min(len(qa_ids) - 1, seq_len)
    if exclude_trailing_eos_ids:
        eos_set = {int(e) for e in exclude_trailing_eos_ids if isinstance(e, int) and e >= 0}
        while ans_end > ans_start and int(qa_ids[ans_end]) in eos_set:
            ans_end -= 1
    if ans_end <= ans_start:
        raise ValueError(
            f"Empty answer token span for log-prob calculation "
            f"(q_len={q_len}, ans_token_offset={off}, qa_len={len(qa_ids)}, seq_len={seq_len})"
        )
    dev = logits.device
    tgt = torch_mod.tensor(
        [int(qa_ids[pos + 1]) for pos in range(ans_start, ans_end)],
        dtype=torch_mod.long,
        device=dev,
    )
    log_probs = torch_mod.nn.functional.log_softmax(
        logits[0, ans_start:ans_end, :].float(), dim=-1
    )
    tok_lp = log_probs.gather(1, tgt.unsqueeze(1)).squeeze(1)
    return tok_lp.mean(), int(ans_end - ans_start)


def compute_w20_multihop_interaction_margin_loss(
    torch_mod: Any,
    logits_ab: Any,
    logits_a: Any,
    logits_b: Any,
    logits_empty: Any = None,
    qa_ids_ab: Sequence[int] = (),
    q_len_ab: int = 0,
    *,
    qa_ids_a: Optional[Sequence[int]] = None,
    q_len_a: Optional[int] = None,
    qa_ids_b: Optional[Sequence[int]] = None,
    q_len_b: Optional[int] = None,
    qa_ids_empty: Optional[Sequence[int]] = None,
    q_len_empty: Optional[int] = None,
    tau: float = 0.5,
    detach_empty: bool = True,
    ans_token_offset: int = 0,
    eos_token_ids: Sequence[int] = (),
    single_doc_sufficient_thresh: float = -0.2,
    feasible_tau_frac: float = 0.5,
) -> Tuple[Any, float, Dict[str, float]]:
    """Pure-Weights Lever #4 (`#1209`/`#1212`/`#1213`/`#1216`/`#1237` P0 fix): Feasible
    Stop-Grad Deletion Margin over answer-body tokens ONLY.

    Computes `b = max(l_body(A).detach(), l_body(B).detach())`. Because `l_body(A, B) <= 0`,
    `margin = l_body(A, B) - b <= -b`, so a fixed `tau` is infeasible whenever `b > -tau`:
    - Skips rows where `b > single_doc_sufficient_thresh` (default `-0.2`, i.e., a single doc
      is already `>82%` confident -> not genuinely multi-hop; returns 0 loss with zero grad).
    - Caps target margin to the strictly feasible `tau_eff = min(tau, feasible_tau_frac * (-b))`
      (`min(tau, 0.5 * (-b))`), and computes `loss = relu(tau_eff - (l_body(A, B) - b))`.

    Drops `empty` completely and detaches `l_body(A)` / `l_body(B)` so gradients flow ONLY
    upward into `l_body(A, B)`.
    """
    _ = (logits_empty, qa_ids_empty, q_len_empty, detach_empty)
    tau_f = float(tau)
    if not math.isfinite(tau_f) or tau_f < 0.0:
        raise ValueError(f"tau must be finite >= 0 (got {tau!r})")
    suff_th = float(single_doc_sufficient_thresh)
    feas_frac = float(feasible_tau_frac)
    if not math.isfinite(feas_frac) or not (0.0 < feas_frac <= 1.0):
        raise ValueError(f"feasible_tau_frac must be in (0, 1] (got {feasible_tau_frac!r})")

    l_ab, n_ab = _mean_answer_logprob_from_logits(
        torch_mod,
        logits_ab,
        qa_ids_ab,
        q_len_ab,
        ans_token_offset=ans_token_offset,
        exclude_trailing_eos_ids=eos_token_ids,
    )
    l_a, n_a = _mean_answer_logprob_from_logits(
        torch_mod,
        logits_a,
        qa_ids_ab if qa_ids_a is None else qa_ids_a,
        q_len_ab if q_len_a is None else int(q_len_a),
        ans_token_offset=ans_token_offset,
        exclude_trailing_eos_ids=eos_token_ids,
    )
    l_b, n_b = _mean_answer_logprob_from_logits(
        torch_mod,
        logits_b,
        qa_ids_ab if qa_ids_b is None else qa_ids_b,
        q_len_ab if q_len_b is None else int(q_len_b),
        ans_token_offset=ans_token_offset,
        exclude_trailing_eos_ids=eos_token_ids,
    )
    if not (n_ab == n_a == n_b):
        raise ValueError(
            f"Answer-body token length mismatch across 3 deletion conditions: "
            f"ab={n_ab}, a={n_a}, b={n_b}"
        )

    l_max_single_det = torch_mod.maximum(l_a.detach(), l_b.detach())
    b_val = float(l_max_single_det.item())
    interaction = l_ab - l_max_single_det
    i_val = float(interaction.detach().item())
    if math.isfinite(b_val) and b_val > suff_th:
        zero_loss = l_ab.detach() * 0.0
        return zero_loss, 0.0, {
            "l_ab": float(l_ab.detach().item()),
            "l_a": float(l_a.detach().item()),
            "l_b": float(l_b.detach().item()),
            "l_max_single": b_val,
            "l_empty": 0.0,
            "tau_eff": 0.0,
            "interaction_i_ab": i_val,
            "active_fraction": 0.0,
            "skipped_sufficient_single_doc": 1.0,
            "n_answer_tokens": float(n_ab),
        }

    tau_eff = min(tau_f, max(0.0, feas_frac * (-b_val))) if math.isfinite(b_val) else tau_f
    loss = torch_mod.nn.functional.relu(tau_eff - interaction)
    loss_f = float(loss.detach().item())
    stats = {
        "l_ab": float(l_ab.detach().item()),
        "l_a": float(l_a.detach().item()),
        "l_b": float(l_b.detach().item()),
        "l_max_single": b_val,
        "l_empty": 0.0,
        "tau_eff": float(tau_eff),
        "interaction_i_ab": i_val,
        "active_fraction": 1.0 if loss_f > 0.0 else 0.0,
        "skipped_sufficient_single_doc": 0.0,
        "n_answer_tokens": float(n_ab),
    }
    return loss, loss_f, stats


def run_w20_multihop_interaction_step(
    torch_mod: Any,
    model: Any,
    controller: Any,
    *,
    scope_layers: Sequence[int],
    device: Any,
    kv_ab: Dict[int, Tuple[Any, Any]],
    d_len_ab: int,
    kv_a: Dict[int, Tuple[Any, Any]],
    d_len_a: int,
    kv_b: Dict[int, Tuple[Any, Any]],
    d_len_b: int,
    qa_ids: Sequence[int],
    q_len: int,
    weight: float,
    tau: float = 0.5,
    detach_empty: bool = True,
    qa_ids_a: Optional[Sequence[int]] = None,
    q_len_a: Optional[int] = None,
    qa_ids_b: Optional[Sequence[int]] = None,
    q_len_b: Optional[int] = None,
    qa_ids_empty: Optional[Sequence[int]] = None,
    q_len_empty: Optional[int] = None,
    two_pass_doc_vjp: bool = False,
    doc_ids_ab: Optional[Sequence[int]] = None,
    doc_ids_a: Optional[Sequence[int]] = None,
    doc_ids_b: Optional[Sequence[int]] = None,
    replay_vjp_fn: Optional[Callable[..., int]] = None,
    ans_token_offset: int = 0,
    eos_token_ids: Sequence[int] = (),
    single_doc_sufficient_thresh: float = -0.2,
    feasible_tau_frac: float = 0.5,
) -> Tuple[Optional[float], Dict[str, float]]:
    """P1-1-immune Lever #4 feasible stop-grad deletion margin execution (`#1212`/`#1216`/`#1237`).

    Evaluates `margin = l_body(A, B) - max(l_body(A), l_body(B))` over answer-body tokens ONLY
    under `torch.no_grad()` (dropping `empty` completely). Skips rows where a single doc is
    already sufficient (`max(l_a, l_b) > single_doc_sufficient_thresh`, default `-0.2`), and
    caps the target margin to the feasible `tau_eff = min(tau, feasible_tau_frac * (-b))`.
    When `margin < tau_eff`, runs forward + `.backward()` ONLY on `"ab"` with coeff `-w_f`.
    """
    _ = (detach_empty, qa_ids_empty, q_len_empty, doc_ids_a, doc_ids_b)
    w_f = float(weight)
    tau_f = float(tau)
    suff_th = float(single_doc_sufficient_thresh)
    feas_frac = float(feasible_tau_frac)
    if not math.isfinite(w_f) or w_f < 0.0:
        raise ValueError(f"weight must be finite >= 0 (got {weight!r})")
    if not math.isfinite(tau_f) or tau_f < 0.0:
        raise ValueError(f"tau must be finite >= 0 (got {tau!r})")
    if not math.isfinite(feas_frac) or not (0.0 < feas_frac <= 1.0):
        raise ValueError(f"feasible_tau_frac must be in (0, 1] (got {feasible_tau_frac!r})")
    if w_f == 0.0:
        return 0.0, {"interaction_i_ab": 0.0, "active_fraction": 0.0, "skipped_sufficient_single_doc": 0.0}
    if two_pass_doc_vjp and not doc_ids_ab:
        raise ValueError(
            "run_w20_multihop_interaction_step(two_pass_doc_vjp=True) requires non-empty "
            "doc_ids_ab"
        )

    a_qa = list(qa_ids) if qa_ids_a is None else list(qa_ids_a)
    a_qlen = int(q_len) if q_len_a is None else int(q_len_a)
    b_qa = list(qa_ids) if qa_ids_b is None else list(qa_ids_b)
    b_qlen = int(q_len) if q_len_b is None else int(q_len_b)

    def _capture_rng() -> Tuple[Any, Optional[Any]]:
        cpu_st = torch_mod.get_rng_state()
        cuda_st = None
        if getattr(device, "type", str(device)).startswith("cuda") and torch_mod.cuda.is_available():
            cuda_st = torch_mod.cuda.get_rng_state(device)
        return cpu_st, cuda_st

    def _restore_rng(st: Tuple[Any, Optional[Any]]) -> None:
        torch_mod.set_rng_state(st[0])
        if st[1] is not None and torch_mod.cuda.is_available():
            torch_mod.cuda.set_rng_state(st[1], device)

    def _forward_logp(
        kv_pages: Dict[int, Tuple[Any, Any]],
        d_len_c: int,
        c_qa: Sequence[int],
        c_qlen: int,
        *,
        requires_kv_grad: bool = False,
    ) -> Tuple[Any, int]:
        inp = torch_mod.tensor([list(c_qa)], dtype=torch_mod.long, device=device)
        controller.set_concat_kv(
            kv_pages,
            scope_layers,
            target_device=device,
            requires_kv_grad=bool(requires_kv_grad),
        )
        pos = torch_mod.arange(
            int(d_len_c), int(d_len_c) + len(c_qa), dtype=torch_mod.long, device=device
        ).unsqueeze(0)
        cp = torch_mod.arange(0, len(c_qa), dtype=torch_mod.long, device=device)
        out = model(input_ids=inp, position_ids=pos, cache_position=cp, use_cache=False)
        return _mean_answer_logprob_from_logits(
            torch_mod,
            out.logits,
            c_qa,
            c_qlen,
            ans_token_offset=ans_token_offset,
            exclude_trailing_eos_ids=eos_token_ids,
        )

    # Stop-grad deletion margin: ONLY "ab" receives backward gradient (-w_f); "a" and "b" are
    # evaluated strictly under torch.no_grad() (coeff 0.0) so single-doc recall is never pushed down.
    conds = [
        ("ab", kv_ab, int(d_len_ab), list(qa_ids), int(q_len), -w_f, doc_ids_ab),
        ("a", kv_a, int(d_len_a), a_qa, a_qlen, 0.0, None),
        ("b", kv_b, int(d_len_b), b_qa, b_qlen, 0.0, None),
    ]

    rng_states: Dict[str, Tuple[Any, Optional[Any]]] = {}
    vals: Dict[str, float] = {}
    n_toks: Dict[str, int] = {}
    try:
        with torch_mod.no_grad():
            for cname, kv_p, dl_c, c_qa, c_ql, _coeff, _c_doc_ids in conds:
                rng_states[cname] = _capture_rng()
                lp_t, n_t = _forward_logp(kv_p, dl_c, c_qa, c_ql, requires_kv_grad=False)
                vals[cname] = float(lp_t.item())
                n_toks[cname] = int(n_t)

        if len(set(n_toks.values())) != 1:
            raise ValueError(f"Answer-body token length mismatch across 3 deletion conditions: {n_toks}")

        # P1-07: Validate finiteness BEFORE `max(0.0, tau_eff - i_ab)` so NaN cannot become 0.0!
        all_finite_vals = all(math.isfinite(v) for v in vals.values())
        l_max_single = max(vals["a"], vals["b"]) if all_finite_vals else float("nan")
        i_ab = (vals["ab"] - l_max_single) if all_finite_vals else float("nan")
        if not (all_finite_vals and math.isfinite(i_ab)):
            return None, {
                "l_ab": vals["ab"],
                "l_a": vals["a"],
                "l_b": vals["b"],
                "l_max_single": l_max_single,
                "l_empty": 0.0,
                "tau_eff": 0.0,
                "interaction_i_ab": i_ab,
                "active_fraction": 0.0,
                "skipped_sufficient_single_doc": 0.0,
                "nonfinite_skipped": 1.0,
                "n_answer_tokens": float(n_toks["ab"]),
                "vjp_replayed_conditions": 0.0,
                "vjp_replayed_layers": 0.0,
            }

        if l_max_single > suff_th:
            return 0.0, {
                "l_ab": vals["ab"],
                "l_a": vals["a"],
                "l_b": vals["b"],
                "l_max_single": l_max_single,
                "l_empty": 0.0,
                "tau_eff": 0.0,
                "interaction_i_ab": i_ab,
                "active_fraction": 0.0,
                "skipped_sufficient_single_doc": 1.0,
                "nonfinite_skipped": 0.0,
                "n_answer_tokens": float(n_toks["ab"]),
                "vjp_replayed_conditions": 0.0,
                "vjp_replayed_layers": 0.0,
            }

        tau_eff = min(tau_f, max(0.0, feas_frac * (-l_max_single)))
        hinge_val = max(0.0, tau_eff - i_ab)
        stats = {
            "l_ab": vals["ab"],
            "l_a": vals["a"],
            "l_b": vals["b"],
            "l_max_single": l_max_single,
            "l_empty": 0.0,
            "tau_eff": float(tau_eff),
            "interaction_i_ab": i_ab,
            "active_fraction": 1.0 if hinge_val > 0.0 else 0.0,
            "skipped_sufficient_single_doc": 0.0,
            "nonfinite_skipped": 0.0,
            "n_answer_tokens": float(n_toks["ab"]),
            "vjp_replayed_conditions": 0.0,
            "vjp_replayed_layers": 0.0,
        }
        if not math.isfinite(hinge_val):
            return None, stats
        if hinge_val > 0.0:
            post_rng = _capture_rng()
            eff_replay_fn = replay_vjp_fn if replay_vjp_fn is not None else replay_doc_kv_vjp
            try:
                for cname, kv_p, dl_c, c_qa, c_ql, coeff, c_doc_ids in conds:
                    if coeff == 0.0:
                        continue
                    _restore_rng(rng_states[cname])
                    use_cond_vjp = bool(two_pass_doc_vjp and kv_p is not None and c_doc_ids is not None)
                    lp_t, _ = _forward_logp(
                        kv_p, dl_c, c_qa, c_ql, requires_kv_grad=use_cond_vjp
                    )
                    if not bool(torch_mod.isfinite(lp_t).all()):
                        stats["nonfinite_skipped"] = 1.0
                        raise RuntimeError(
                            f"Non-finite Lever #4 replay log-prob on condition {cname!r}"
                        )
                    (float(coeff) * lp_t).backward()
                    if use_cond_vjp:
                        cond_kv_grads = controller.consume_doc_kv_grads()
                        n_replayed = int(
                            eff_replay_fn(
                                model,
                                controller,
                                c_doc_ids,
                                str(device),
                                scope_layers,
                                cond_kv_grads,
                            )
                        )
                        stats["vjp_replayed_conditions"] += 1.0
                        stats["vjp_replayed_layers"] += float(n_replayed)
            finally:
                _restore_rng(post_rng)
        return hinge_val, stats
    finally:
        controller.set_off()


def resolve_abstention_first_token_ids(
    tokenizer: Any,
    opening_strings: Optional[Sequence[str]] = None,
    *,
    reject_citation_prefix_collision: bool = True,
) -> List[int]:
    """Resolve deduplicated first-token IDs for accepted abstention openings.

    P1-1 guard: Never include the leading citation token (e.g. `'['` from `"[mem:..."`) so
    positive `[mem:<id>]` answers cannot collide with the abstention event set `A` and
    insufficient rows never push up `P('[')`.
    """
    forbidden_first_ids: set[int] = set()
    for cite_probe in ("[mem:1]", "[mem:", "["):
        enc_c = tokenizer(cite_probe, add_special_tokens=False)
        c_ids = enc_c.input_ids if hasattr(enc_c, "input_ids") else enc_c["input_ids"]
        if c_ids:
            forbidden_first_ids.add(int(c_ids[0]))

    phrases = DEFAULT_ABSTENTION_OPENING_STRINGS if opening_strings is None else opening_strings
    tok_ids: List[int] = []
    seen: set[int] = set()
    for phrase in phrases:
        if not phrase:
            continue
        encoded = tokenizer(str(phrase), add_special_tokens=False)
        ids = encoded.input_ids if hasattr(encoded, "input_ids") else encoded["input_ids"]
        if ids:
            tid = int(ids[0])
            if tid in forbidden_first_ids:
                if reject_citation_prefix_collision:
                    raise ValueError(
                        f"Abstention opening {phrase!r} starts with citation prefix token id={tid}; "
                        f"this collides with positive [mem:<id>] answers"
                    )
                continue
            if tid >= 0 and tid not in seen:
                seen.add(tid)
                tok_ids.append(tid)
    if not tok_ids:
        raise ValueError("resolve_abstention_first_token_ids resolved zero valid token IDs")
    return sorted(tok_ids)


def resolve_post_cite_abstention_first_token_ids(
    tokenizer: Any,
    opening_strings: Optional[Sequence[str]] = None,
) -> List[int]:
    """Resolve first-token IDs for refusal phrases immediately following `[mem:ID]`.

    Includes both raw `phrase` and space-prefixed `" " + phrase` tokenizations (filtering out
    bare whitespace and citation `'['`) so SentencePiece leading-space tokens (e.g. `▁I` in
    `"[mem:59520] I cannot determine..."`) are always penalized by post-`]` Brier (`kimi` #3).
    """
    base_ids = set(
        resolve_abstention_first_token_ids(
            tokenizer,
            opening_strings=opening_strings,
            reject_citation_prefix_collision=True,
        )
    )
    forbidden_ids: set[int] = set()
    for probe in ("[mem:1]", "[mem:", "[", " ", "\n"):
        enc = tokenizer(probe, add_special_tokens=False)
        p_ids = enc.input_ids if hasattr(enc, "input_ids") else enc["input_ids"]
        if p_ids and len(p_ids) == 1:
            forbidden_ids.add(int(p_ids[0]))
        elif p_ids and probe.startswith("["):
            forbidden_ids.add(int(p_ids[0]))

    phrases = DEFAULT_ABSTENTION_OPENING_STRINGS if opening_strings is None else opening_strings
    for phrase in phrases:
        if not phrase:
            continue
        enc_sp = tokenizer(" " + str(phrase), add_special_tokens=False)
        sp_ids = enc_sp.input_ids if hasattr(enc_sp, "input_ids") else enc_sp["input_ids"]
        if sp_ids:
            tid = int(sp_ids[0])
            if tid >= 0 and tid not in forbidden_ids:
                base_ids.add(tid)
    return sorted(base_ids)


def is_hard_positive_sparse_needle_example(
    ex: Dict[str, Any],
    doc_txt: str,
    *,
    is_abstain_ex: bool,
) -> bool:
    """Identify matched hard-positive sparse-needle / multi-chunk positive rows for Lever #5."""
    if is_abstain_ex:
        return False
    if bool(ex.get("is_hard_positive")) or bool(ex.get("sparse_needle")):
        return True
    src = str(ex.get("source") or "")
    if src.startswith("multidoc_"):
        return True
    if len(_split_mem_result_blocks(doc_txt)) >= 2:
        return True
    if len(doc_txt or "") >= 1200:
        return True
    return False


def compute_w20_abstention_brier_loss(
    torch_mod: Any,
    student_logits: Any,
    q_len: int,
    *,
    y_abstain: float,
    abstain_first_token_ids: Sequence[int],
    gold_first_token_id: Optional[int] = None,
    skip_on_positive_token_collision: bool = True,
    post_cite_pos: Optional[int] = None,
    post_cite_weight: float = 0.0,
    post_cite_abstain_token_ids: Optional[Sequence[int]] = None,
    post_cite_gold_token_id: Optional[int] = None,
) -> Tuple[Any, Optional[float], Dict[str, float]]:
    """Pure-Weights Lever #5 (`#557` Idea 5) + Post-`]` Citation-Conditioned Brier (`kimi` #3).

    Computes exact first-token abstention probability mass over a fixed token set `A`:
        p_abstain = sum_{v in A} softmax(z_{pos0})_v = exp(LSE_{v in A}(z_v) - LSE_{v in V}(z_v))
        L_brier = (p_abstain - y_abstain)^2
                  + post_cite_weight * 1[y=0] * p_abstain(z_{cite_close})^2

    Preserves strict proper scoring by keeping `A` fixed across `y=1` (insufficient) and `y=0`
    (hard-positive sparse-needle) rows; when `skip_on_positive_token_collision=True`, skips
    ambiguous positive rows whose gold first token collides with `A` (e.g. `"No, it was Oslo."`,
    `#739` P0-3) rather than distorting `A`.
    """
    y_f = float(y_abstain)
    if not math.isfinite(y_f) or not (0.0 <= y_f <= 1.0):
        raise ValueError(f"y_abstain must be finite in [0, 1] (got {y_abstain!r})")
    pc_w = float(post_cite_weight)
    if not math.isfinite(pc_w) or pc_w < 0.0:
        raise ValueError(f"post_cite_weight must be finite >= 0 (got {post_cite_weight!r})")

    seq_len = int(student_logits.shape[1])
    vocab_size = int(student_logits.shape[2])
    pos0 = int(q_len) - 1
    if pos0 < 0 or pos0 >= seq_len:
        raise ValueError(
            f"First answer logit position q_len-1={pos0} out of bounds for seq_len={seq_len}"
        )

    def _dedup_ids(raw_ids: Sequence[int]) -> Tuple[List[int], Set[int]]:
        u_ids: List[int] = []
        s_ids: Set[int] = set()
        for raw_tid in raw_ids:
            tid = int(raw_tid)
            if tid < 0 or tid >= vocab_size:
                raise ValueError(
                    f"abstain_first_token_id {tid} out of range for vocab_size={vocab_size}"
                )
            if tid not in s_ids:
                s_ids.add(tid)
                u_ids.append(tid)
        if not u_ids:
            raise ValueError("abstain_first_token_ids must be non-empty")
        return u_ids, s_ids

    unique_ids, seen_ids = _dedup_ids(abstain_first_token_ids)

    pos0_collided = bool(
        skip_on_positive_token_collision
        and y_f == 0.0
        and gold_first_token_id is not None
        and int(gold_first_token_id) in seen_ids
    )
    if pos0_collided:
        return None, None, {
            "skipped_token_collision": 1.0,
            "skipped_abstain_opening_mismatch": 0.0,
            "y_abstain": y_f,
            "n_abstain_tokens": float(len(unique_ids)),
            "post_cite_applied": 0.0,
        }
    # P1-2: Never create opposing CE-vs-Brier gradients on y=1 abstention rows whose gold
    # opening token (e.g. "There" in "There is insufficient evidence...") lies outside A.
    abstain_opening_mismatch = bool(
        y_f == 1.0
        and gold_first_token_id is not None
        and int(gold_first_token_id) not in seen_ids
    )
    if abstain_opening_mismatch:
        return None, None, {
            "skipped_token_collision": 0.0,
            "skipped_abstain_opening_mismatch": 1.0,
            "y_abstain": y_f,
            "n_abstain_tokens": float(len(unique_ids)),
            "post_cite_applied": 0.0,
        }

    z0 = student_logits[0, pos0, :].float()
    idx_t = torch_mod.tensor(unique_ids, dtype=torch_mod.long, device=z0.device)
    log_p_abstain = (
        torch_mod.logsumexp(z0.index_select(0, idx_t), dim=0) - torch_mod.logsumexp(z0, dim=0)
    )
    p_abstain = torch_mod.exp(log_p_abstain.clamp_max(0.0))
    y_t = torch_mod.tensor(y_f, dtype=torch_mod.float32, device=z0.device)
    brier = (p_abstain - y_t) * (p_abstain - y_t)

    post_cite_applied = 0.0
    p_abstain_post_f = 0.0
    if (
        pc_w > 0.0
        and y_f == 0.0
        and post_cite_pos is not None
        and 0 <= int(post_cite_pos) < seq_len
    ):
        pc_ids, pc_seen = (
            _dedup_ids(post_cite_abstain_token_ids)
            if post_cite_abstain_token_ids is not None
            else (unique_ids, seen_ids)
        )
        pc_collided = bool(
            skip_on_positive_token_collision
            and post_cite_gold_token_id is not None
            and int(post_cite_gold_token_id) in pc_seen
        )
        if not pc_collided:
            z_pc = student_logits[0, int(post_cite_pos), :].float()
            pc_idx_t = torch_mod.tensor(pc_ids, dtype=torch_mod.long, device=z_pc.device)
            log_p_pc = (
                torch_mod.logsumexp(z_pc.index_select(0, pc_idx_t), dim=0)
                - torch_mod.logsumexp(z_pc, dim=0)
            )
            p_pc = torch_mod.exp(log_p_pc.clamp_max(0.0))
            brier = brier + pc_w * (p_pc * p_pc)
            p_abstain_post_f = float(p_pc.detach().item())
            post_cite_applied = 1.0

    brier_f = float(brier.detach().item())
    stats = {
        "p_abstain": float(p_abstain.detach().item()),
        "y_abstain": y_f,
        "brier": brier_f,
        "skipped_token_collision": 0.0,
        "n_abstain_tokens": float(len(unique_ids)),
        "post_cite_applied": post_cite_applied,
        "p_abstain_post_cite": p_abstain_post_f,
    }
    return brier, brier_f, stats


def compute_v_hidden_kd_loss(
    torch_mod: Any,
    student_hidden_by_layer: Mapping[int, Any],
    teacher_hidden_by_layer: Mapping[int, Any],
    layer_indices: Sequence[int],
    *,
    eps: float = 1e-6,
) -> Tuple[Any, Optional[float], int]:
    """Answer-aligned normalized hidden-state / V-readout MSE KD (`kimi` #1, `#736`/`#740`).

    Computes `mean_{l in L} mean_t ||h_hat^S_{l,t} - h_hat^T_{l,t}||_2^2` where
    `h_hat = h / max(||h||_2, eps)`. Supervises content/value routing across global layers
    `{5, 11, 17, 23, 29, 35, 41}` rather than QK attention weights alone.
    """
    terms: List[Any] = []
    eps_f = max(1e-12, float(eps))
    for li in sorted({int(i) for i in layer_indices}):
        if li not in student_hidden_by_layer or li not in teacher_hidden_by_layer:
            continue
        hs = student_hidden_by_layer[li].float()
        ht = teacher_hidden_by_layer[li].detach().to(device=hs.device, dtype=torch_mod.float32)
        if tuple(hs.shape) != tuple(ht.shape):
            raise ValueError(
                f"V-hidden KD shape mismatch at layer {li}: student {tuple(hs.shape)} != teacher {tuple(ht.shape)}"
            )
        if hs.numel() == 0:
            continue
        hs_hat = hs / hs.norm(dim=-1, keepdim=True).clamp_min(eps_f)
        ht_hat = ht / ht.norm(dim=-1, keepdim=True).clamp_min(eps_f)
        mse = (hs_hat - ht_hat).pow(2).sum(dim=-1).mean()
        if bool(torch_mod.isfinite(mse).all()):
            terms.append(mse)
    if not terms:
        return None, None, 0
    loss = torch_mod.stack(terms).mean()
    return loss, float(loss.detach().item()), len(terms)


def _find_anchored_leading_cite_close_token_pos(
    answer_text: str,
    ans_offsets: Sequence[Tuple[int, int]],
    valid_chunk_ids: Sequence[Any],
) -> Optional[int]:
    """Return the answer-relative token index covering the closing `]` of the LAST
    anchored leading `[mem:ID]` citation at the start of `answer_text` whose ID is in
    `valid_chunk_ids`.

    Returns `None` when `answer_text` does not begin with a valid `[mem:ID]` citation
    (e.g. trailing citation `"Oslo [mem:20]"`), and skips past ALL contiguous leading
    citations including conjunction/comma-separated chains (`"[mem:10] [mem:20] Oslo"`,
    `"[mem:10] and [mem:20] Paris"`, `"[mem:10], [mem:20] Oslo"`, `"[mem:10] & [mem:20] Paris"`).
    """
    if not answer_text or not ans_offsets or not valid_chunk_ids:
        return None
    valid_set = {str(c) for c in valid_chunk_ids}
    pos_char = 0
    last_close_char = -1
    first = True
    while pos_char < len(answer_text):
        pat = (
            r"\s*\[mem:(\d+)\]"
            if first
            else r"(?:\s*(?:,\s*and\b|,|&|\band\b)\s*|\s+)\[mem:(\d+)\]"
        )
        m_lead = re.match(pat, answer_text[pos_char:], re.IGNORECASE)
        if m_lead is None or m_lead.group(1) not in valid_set:
            break
        last_close_char = pos_char + m_lead.end() - 1
        pos_char += m_lead.end()
        first = False
    if last_close_char < 0:
        return None
    for tok_i, (st, en) in enumerate(ans_offsets):
        if st <= last_close_char < en:
            return int(tok_i)
        if st > last_close_char:
            break
    return None


_LEADING_MEM_CITES_STRIP_RE = re.compile(
    r"^\s*\[mem:\d+\](?:(?:\s*(?:,\s*and\b|,|&|\band\b)\s*|\s+)\[mem:\d+\])*\s*",
    re.IGNORECASE,
)


def _build_same_path_rag_kl_labels(
    q_len: int,
    ans_ids: Sequence[int],
    eos_ids: Sequence[int],
    *,
    strip_final_eos: bool = True,
) -> List[int]:
    """Build shifted label list for `same_path_rag_kl` (`#1003`/`#1006`, `#1143`/`#1148`).

    - `strip_final_eos=True`: strips final EOS on concise extractive rows so verbose teacher EOS
      does not fight concise stopping.
    - `strip_final_eos=False`: retains terminal EOS on longer/retention rows (`gold_words > 8`
      and non-prose-QA) so own-RAG terminal length does not drift.
    """
    eos_set = {int(e) for e in eos_ids if isinstance(e, int) and e >= 0}
    ans_list = [int(t) for t in ans_ids]
    if strip_final_eos and ans_list and ans_list[-1] in eos_set:
        ans_list[-1] = -100
    return [-100] * int(q_len) + ans_list


def should_strip_same_path_rag_kl_eos(
    *,
    source: str,
    gold_words: int,
    concise_max_words: int = 8,
) -> bool:
    """Batch 9 (`#1143`/`#1148` P1): Strip final EOS in `same_path_rag_kl` ONLY on concise
    extractive rows (`source in CONCISE_PROSE_LOSS_SOURCES` or `1 <= gold_words <= concise_max_words`);
    keep terminal EOS anchored on all longer/retention rows!
    """
    if str(source or "").strip() in CONCISE_PROSE_LOSS_SOURCES:
        return True
    return 1 <= int(gold_words) <= max(1, int(concise_max_words))


def _count_answer_body_words_without_leading_cites(answer: str) -> int:
    """Count answer body words after stripping leading `[mem:ID]` citation tokens (`#1000` Batch 6)."""
    body = _LEADING_MEM_CITES_STRIP_RE.sub("", str(answer or "").strip()).strip()
    return len(body.split()) if body else 0


def _resolve_abstain_token2_pair(tokenizer: Any) -> Tuple[Optional[int], Optional[int]]:
    """Resolve `(cannot_tok_id, do_tok_id)` for the 2nd token separating `'I cannot'` vs `'I do'`."""
    try:
        c_ids = [int(x) for x in tokenizer("I cannot", add_special_tokens=False).input_ids]
        d_ids = [int(x) for x in tokenizer("I do", add_special_tokens=False).input_ids]
        if len(c_ids) >= 2 and len(d_ids) >= 2 and c_ids[0] == d_ids[0] and c_ids[1] != d_ids[1]:
            return c_ids[1], d_ids[1]
        c_sp = [int(x) for x in tokenizer(" cannot", add_special_tokens=False).input_ids]
        d_sp = [int(x) for x in tokenizer(" do", add_special_tokens=False).input_ids]
        if len(c_sp) == 1 and len(d_sp) == 1 and c_sp[0] != d_sp[0]:
            return c_sp[0], d_sp[0]
    except Exception:
        pass
    return None, None


def compute_w20_abstain_token2_margin_loss(
    torch_mod: Any,
    student_logits: Any,
    q_len: int,
    qa_ids: Sequence[int],
    *,
    answer_text: str,
    cannot_token_id: Optional[int],
    do_token_id: Optional[int],
    gamma: float = 1.0,
) -> Tuple[Optional[Any], Optional[float], Dict[str, float]]:
    """Batch 6 P0-4 (`#999`/`#1001`): 2nd-token abstention margin `softplus(gamma - (z_cannot - z_do))`
    at the token right after `'I'` on unanswerable rows starting with `'I cannot'`, separating
    canonical unanswerability (`'I cannot determine...'`) from Bolt privacy disclaimers (`'I do not have access...'`).
    """
    if cannot_token_id is None or do_token_id is None or int(cannot_token_id) == int(do_token_id):
        return None, None, {"skipped": 1.0}
    if not str(answer_text or "").lstrip().lower().startswith("i cannot"):
        return None, None, {"skipped": 1.0}
    pos1 = int(q_len)  # predicts qa_ids[q_len + 1] (the 2nd answer token after "I")
    if pos1 < 0 or pos1 >= int(student_logits.shape[1]) or (pos1 + 1) >= len(qa_ids):
        return None, None, {"skipped": 1.0}
    if int(qa_ids[pos1 + 1]) != int(cannot_token_id):
        return None, None, {"skipped": 1.0}
    vocab_size = int(student_logits.shape[-1])
    c_id = int(cannot_token_id)
    d_id = int(do_token_id)
    if not (0 <= c_id < vocab_size and 0 <= d_id < vocab_size):
        return None, None, {"skipped": 1.0}
    z = student_logits[0, pos1, :].float()
    margin = z[c_id] - z[d_id]
    loss = torch_mod.nn.functional.softplus(float(gamma) - margin)
    loss_f = float(loss.detach().item())
    if not math.isfinite(loss_f):
        return None, None, {"skipped": 1.0}
    return loss, loss_f, {"skipped": 0.0, "margin": float(margin.detach().item())}


def compute_w20_first_factual_onset_ce_loss(
    torch_mod: Any,
    student_logits: Any,
    qa_ids: Sequence[int],
    q_len: int,
    *,
    ans_offsets: Sequence[Tuple[int, int]],
    answer_text: str,
    valid_chunk_ids: Sequence[str],
    eos_token_ids: Sequence[int] = (),
    max_body_words: int = 8,
    n_onset_tokens: int = 2,
) -> Tuple[Optional[Any], Optional[float], Dict[str, float]]:
    """Batch 6 Onset Preamble Killer (`#1001`): extra CE on the first `n_onset_tokens` (default 2)
    factual body tokens immediately after a leading `[mem:ID]` citation on concise answers
    (`1..=max_body_words` body words), directly suppressing pre-span preamble reflexes.
    """
    body_words = _count_answer_body_words_without_leading_cites(answer_text)
    if not (1 <= body_words <= int(max_body_words)):
        return None, None, {"skipped": 1.0, "n_tokens": 0.0}
    if not ans_offsets or not answer_text or not valid_chunk_ids or int(n_onset_tokens) <= 0:
        return None, None, {"skipped": 1.0, "n_tokens": 0.0}
    cite_close_tok = _find_anchored_leading_cite_close_token_pos(
        answer_text, ans_offsets, valid_chunk_ids
    )
    if cite_close_tok is None:
        return None, None, {"skipped": 1.0, "n_tokens": 0.0}
    first_body_ans_idx = int(cite_close_tok) + 1
    eos_set = {int(e) for e in eos_token_ids if isinstance(e, int) and e >= 0}
    seq_len = int(student_logits.shape[1])
    pred_positions: List[int] = []
    target_ids: List[int] = []
    for k in range(int(n_onset_tokens)):
        ans_tok_idx = first_body_ans_idx + k
        pred_pos = int(q_len) + ans_tok_idx - 1
        tgt_pos = int(q_len) + ans_tok_idx
        if pred_pos < 0 or pred_pos >= seq_len or tgt_pos >= len(qa_ids):
            break
        tid = int(qa_ids[tgt_pos])
        if tid in eos_set:
            break
        pred_positions.append(pred_pos)
        target_ids.append(tid)
    if not pred_positions:
        return None, None, {"skipped": 1.0, "n_tokens": 0.0}
    dev = student_logits.device
    sel_logits = student_logits[0, pred_positions[0] : pred_positions[-1] + 1, :].float()
    tgt_t = torch_mod.tensor(target_ids, dtype=torch_mod.long, device=dev)
    loss = torch_mod.nn.functional.cross_entropy(sel_logits, tgt_t, reduction="mean")
    loss_f = float(loss.detach().item())
    if not math.isfinite(loss_f):
        return None, None, {"skipped": 1.0, "n_tokens": 0.0}
    return loss, loss_f, {
        "skipped": 0.0,
        "n_tokens": float(len(pred_positions)),
        "first_body_ans_idx": float(first_body_ans_idx),
    }


def compute_w20_direct_eos_margin_loss(
    torch_mod: Any,
    logits_1d: Any,
    eos_token_ids: Sequence[int],
    *,
    should_stop: bool = True,
    gamma: float = 1.0,
) -> Tuple[Optional[Any], Optional[float]]:
    """Direct stop-vs-continue log-odds margin loss (`#781`/`#783`):

        m = LSE_{e in eos}(z_e) - LSE_{i not in eos}(z_i) = log(p_eos / (1 - p_eos))
        should_stop=True  -> softplus(gamma - m)   (pushes EOS mass above ALL non-EOS!)
        should_stop=False -> softplus(gamma + m)   (suppresses premature EOS!)

    Fixes the ~111x gradient attenuation of mean top-8 non-EOS unlikelihood (`short_eos`)
    while remaining smoothly bounded with linear asymptote when `p_eos` is tiny.
    """
    if logits_1d is None or not eos_token_ids:
        return None, None
    z = logits_1d.float()
    if z.ndim != 1 or int(z.numel()) < 2:
        return None, None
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
    g = float(gamma)
    arg = (g - margin) if should_stop else (g + margin)
    loss = torch_mod.nn.functional.softplus(arg)
    val = float(loss.detach().item())
    if not math.isfinite(val):
        return None, None
    return loss, val


def compute_privileged_clean_support_kl_loss(
    torch_mod: Any,
    student_logits: Any,
    clean_teacher_logits: Any,
    qa_ids: Sequence[int],
    q_len: int,
    *,
    ans_offsets: Optional[Sequence[Tuple[int, int]]] = None,
    answer_text: str = "",
    valid_chunk_ids: Sequence[str] = (),
    exclude_cite_prefix: bool = True,
    temp: float = 1.0,
    ce_safety_max_teacher_nll: float = 3.0,
    ce_safety_margin: float = 1.0,
    copied_symbols: Optional[Sequence[str]] = None,
    symbol_loss_weight: float = 1.0,
    share_ce_weight_denom: bool = False,
    exclude_eos_ids: Optional[Sequence[int]] = None,
    per_token_nll_tol: Optional[float] = None,
) -> Tuple[Any, Optional[float], Dict[str, float]]:
    """Rank-1 Privileged Clean-Support-Only Text-RAG Super-Teacher KL (`#739` / `#740`, `#864` P1-2).

    Distills the distractor-free gold-support-only Text-RAG teacher distribution into the
    noisy 8-chunk `MongrelKV` student over answer-body tokens (excluding leading `[mem:ID]`
    citation prefix tokens when `exclude_cite_prefix=True`).

    `#864` P1-2 stabilization controls (all backwards-compatible):
    - `share_ce_weight_denom=True`: applies CE's exact `_compute_symbol_token_weights` and
      normalizes by the full CE symbol-weighted answer denominator `W = sum(all_ans_weights)`
      instead of unweighted body length `B`, eliminating the `8.25x–33x` short-answer gradient
      imbalance.
    - `exclude_eos_ids`: excludes EOS target token positions from factual `priv_kl`.
    - `per_token_nll_tol`: masks out individual token positions where `NLL_T > NLL_S + tol`
      so a worse teacher never pulls the student away from a confident gold symbol.
    """
    ans_len = len(qa_ids) - int(q_len)
    if ans_len <= 0 or student_logits is None or clean_teacher_logits is None:
        return None, None, {"skipped": 1.0, "ce_fallback": 0.0, "n_tokens": 0.0}

    start_pos = int(q_len) - 1
    end_pos = min(len(qa_ids) - 1, int(student_logits.shape[1]), int(clean_teacher_logits.shape[1]))
    if end_pos <= start_pos:
        return None, None, {"skipped": 1.0, "ce_fallback": 0.0, "n_tokens": 0.0}

    body_start_pos = start_pos
    if exclude_cite_prefix and ans_offsets and answer_text and valid_chunk_ids:
        # P1-1 (#755/#756) + P1-2 (#781/#783): Share anchored last-leading-citation helper so
        # trailing citations (`"Oslo [mem:20]"`) never drop factual prefixes and multi-cite
        # openings (`"[mem:10] [mem:20] Oslo"`) advance past the last leading citation.
        cite_close_tok = _find_anchored_leading_cite_close_token_pos(
            answer_text, ans_offsets, valid_chunk_ids
        )
        if cite_close_tok is not None:
            cand_start = int(q_len) + int(cite_close_tok)
            if start_pos < cand_start < end_pos:
                body_start_pos = cand_start

    dev = student_logits.device
    tgt_ids = [int(qa_ids[p + 1]) for p in range(body_start_pos, end_pos)]
    tgt = torch_mod.tensor(tgt_ids, dtype=torch_mod.long, device=dev)
    s_slice = student_logits[0, body_start_pos:end_pos, :].float()
    t_slice = clean_teacher_logits[0, body_start_pos:end_pos, :].detach().to(
        device=dev, dtype=torch_mod.float32
    )

    use_weighted_or_masked = bool(
        share_ce_weight_denom or exclude_eos_ids or (per_token_nll_tol is not None)
    )
    eos_set = {int(e) for e in (exclude_eos_ids or ()) if isinstance(e, int) and e >= 0}
    non_eos_list = [1.0 if (tid not in eos_set) else 0.0 for tid in tgt_ids]
    non_eos_count = sum(non_eos_list)
    non_eos_mask = None
    with torch_mod.no_grad():
        if use_weighted_or_masked:
            t_nll_vec = torch_mod.nn.functional.cross_entropy(t_slice, tgt, reduction="none")
            s_nll_vec = torch_mod.nn.functional.cross_entropy(s_slice.detach(), tgt, reduction="none")
            # Batch 6 P0-1 (#999/#1001): Mask `exclude_eos_ids` BEFORE computing row-level
            # `t_nll` / `s_nll` so teacher EOS disagreement never vetoes factual KL or `v_kd`!
            if eos_set:
                if non_eos_count <= 0.0:
                    return None, None, {
                        "skipped": 0.0,
                        "ce_fallback": 1.0,
                        "teacher_nll": float("nan"),
                        "student_nll": float("nan"),
                        "n_tokens": 0.0,
                    }
                non_eos_mask = torch_mod.tensor(non_eos_list, dtype=torch_mod.float32, device=dev)
                t_nll = float(((t_nll_vec * non_eos_mask).sum() / float(non_eos_count)).item())
                s_nll = float(((s_nll_vec * non_eos_mask).sum() / float(non_eos_count)).item())
            else:
                t_nll = float(t_nll_vec.mean().item())
                s_nll = float(s_nll_vec.mean().item())
        else:
            t_nll_vec = None
            s_nll_vec = None
            t_nll = float(torch_mod.nn.functional.cross_entropy(t_slice, tgt, reduction="mean").item())
            s_nll = float(torch_mod.nn.functional.cross_entropy(s_slice.detach(), tgt, reduction="mean").item())
    if (
        not math.isfinite(t_nll)
        or (ce_safety_max_teacher_nll > 0.0 and t_nll > float(ce_safety_max_teacher_nll))
        or (math.isfinite(s_nll) and ce_safety_margin > 0.0 and t_nll > s_nll + float(ce_safety_margin))
    ):
        return None, None, {
            "skipped": 0.0,
            "ce_fallback": 1.0,
            "teacher_nll": t_nll,
            "student_nll": s_nll,
            "n_tokens": float(non_eos_count if eos_set else (end_pos - body_start_pos)),
        }

    t_val = max(1e-3, float(temp))
    s_log_p = torch_mod.nn.functional.log_softmax(s_slice / t_val, dim=-1)
    t_p = torch_mod.nn.functional.softmax(t_slice / t_val, dim=-1)

    if not use_weighted_or_masked:
        kl = torch_mod.nn.functional.kl_div(s_log_p, t_p, reduction="none").sum(dim=-1).mean() * (
            t_val * t_val
        )
        kl_f = float(kl.detach().item())
        if not math.isfinite(kl_f):
            return None, None, {"skipped": 1.0, "ce_fallback": 0.0, "n_tokens": float(end_pos - body_start_pos)}
        return kl, kl_f, {
            "skipped": 0.0,
            "ce_fallback": 0.0,
            "teacher_nll": t_nll,
            "student_nll": s_nll,
            "n_tokens": float(end_pos - body_start_pos),
        }

    # `#864` P1-2: Exclude EOS targets, mask per-token where teacher NLL > student NLL + tol,
    # and share CE's symbol weights & full-answer denominator `W`.
    keep_mask = (
        non_eos_mask
        if non_eos_mask is not None
        else torch_mod.tensor(non_eos_list, dtype=torch_mod.float32, device=dev)
    )
    if per_token_nll_tol is not None and t_nll_vec is not None and s_nll_vec is not None:
        tol_f = float(per_token_nll_tol)
        better_mask = (t_nll_vec <= (s_nll_vec + tol_f)).to(dtype=torch_mod.float32)
        keep_mask = keep_mask * better_mask
    n_active = float(keep_mask.sum().item())
    if n_active <= 0.0:
        return None, None, {
            "skipped": 0.0,
            "ce_fallback": 1.0,
            "teacher_nll": t_nll,
            "student_nll": s_nll,
            "n_tokens": 0.0,
        }

    if share_ce_weight_denom:
        if ans_offsets and copied_symbols and float(symbol_loss_weight) > 1.0:
            tok_w = _compute_symbol_token_weights(
                answer_text,
                list(qa_ids[int(q_len) : int(q_len) + len(ans_offsets)]),
                ans_offsets,
                copied_symbols,
                float(symbol_loss_weight),
            )
            all_ans_w = tok_w + [1.0] * max(0, ans_len - len(tok_w))
        else:
            all_ans_w = [1.0] * ans_len
        ce_denom = max(1.0, float(sum(all_ans_w[: max(0, end_pos - start_pos)])))
        body_rel_start = max(0, body_start_pos - start_pos)
        body_rel_end = max(body_rel_start, end_pos - start_pos)
        body_w_list = [
            float(all_ans_w[i]) if i < len(all_ans_w) else 1.0
            for i in range(body_rel_start, body_rel_end)
        ]
        tok_weights = torch_mod.tensor(body_w_list, dtype=torch_mod.float32, device=dev) * keep_mask
        denom = float(ce_denom)
    else:
        tok_weights = keep_mask
        denom = max(1.0, n_active)

    kl_per_tok = torch_mod.nn.functional.kl_div(s_log_p, t_p, reduction="none").sum(dim=-1) * (
        t_val * t_val
    )
    kl = (kl_per_tok * tok_weights).sum() / float(denom)
    kl_f = float(kl.detach().item())
    if not math.isfinite(kl_f):
        return None, None, {"skipped": 1.0, "ce_fallback": 0.0, "n_tokens": n_active}
    return kl, kl_f, {
        "skipped": 0.0,
        "ce_fallback": 0.0,
        "teacher_nll": t_nll,
        "student_nll": s_nll,
        "n_tokens": n_active,
        "ce_weight_denom": float(denom),
    }


def _register_layer_hidden_capture_hooks(
    layers: Sequence[Any],
    layer_indices: Sequence[int],
    *,
    slice_start: int,
    slice_end: int,
    tail_len: Optional[int] = None,
    detach: bool = True,
) -> Tuple[Dict[int, Any], List[Any]]:
    """Register forward hooks on decoder layers (runs OUTSIDE gradient checkpointing!) to capture
    answer-aligned hidden states for `--w20-v-hidden-kd-weight`. Caller must remove handles in `finally:`.
    """
    captured: Dict[int, Any] = {}
    handles: List[Any] = []
    try:
        for li in sorted({int(i) for i in layer_indices}):
            if not (0 <= li < len(layers)):
                continue

            def _make_hook(idx: int) -> Callable[..., None]:
                def _hook(_mod: Any, _inp: Any, out: Any) -> None:
                    h = out[0] if isinstance(out, tuple) else out
                    if tail_len is not None:
                        h = h[:, -int(tail_len) :, :]
                    h_sub = h[:, int(slice_start) : int(slice_end), :]
                    captured[idx] = h_sub.detach().clone() if detach else h_sub

                return _hook

            handles.append(layers[li].register_forward_hook(_make_hook(li)))
    except Exception:
        for h in handles:
            h.remove()
        raise
    return captured, handles


def apply_pre_qat_pure_orthogonal_oscar_rv_gate(
    torch_mod: Any,
    base_model: Any,
    layers: Sequence[Any],
    controller: Any,
    calib_doc_ids_list: Sequence[Sequence[int]],
    probe_input_ids: Any,
    scope_layers: Sequence[int],
    device: Any,
    *,
    min_cos: float = 0.9995,
    strict: bool = False,
) -> Dict[str, Any]:
    """Pre-QAT pure-orthogonal OSCAR `R_V` fold (`use_channel_scales=False`) with atomic rollback gate.

    Calibrates per-KV-head pure-orthogonal `R_V` strictly on train-only docs, folds into untied
    `v_proj` + all KV-sharing consumer `o_proj` weights (e.g. Bolt `L23 -> [23, 29, 35, 41]`),
    and verifies BF16 logit equivalence (`min_cos >= min_cos` and `all_top1_match == True`).
    Atomically restores original weights on gate failure unless `strict=True` (which raises).
    """
    if not calib_doc_ids_list:
        raise ValueError("apply_pre_qat_pure_orthogonal_oscar_rv_gate requires at least 1 calibration doc")
    min_cos_f = float(min_cos)

    # Resolve owning global layers in scope_layers and their KV-sharing consumer layers.
    scope_set = {int(i) for i in scope_layers}
    owning_global: List[int] = []
    consumers_by_owner: Dict[int, List[int]] = {}
    for idx, lyr in enumerate(layers):
        attn = lyr.self_attn
        if controller._layer_is_sliding(attn):
            continue
        is_shared = bool(getattr(attn, "is_kv_shared_layer", False))
        if not is_shared and idx in scope_set:
            owning_global.append(idx)
            consumers_by_owner.setdefault(idx, [idx])
        elif is_shared and int(controller.full_donor_layer) in scope_set:
            consumers_by_owner.setdefault(int(controller.full_donor_layer), []).append(idx)
    if not owning_global:
        raise RuntimeError(f"Pre-QAT OSCAR R_V found 0 owning global layers in scope={sorted(scope_set)}")

    # Snapshot original weights on CPU for guaranteed atomic rollback.
    backup: Dict[Tuple[int, str], Tuple[Any, Any]] = {}
    for owner in owning_global:
        vp = layers[owner].self_attn.v_proj
        backup[(owner, "v_weight")] = (vp.weight, vp.weight.detach().cpu().clone())
        if getattr(vp, "bias", None) is not None:
            backup[(owner, "v_bias")] = (vp.bias, vp.bias.detach().cpu().clone())
        for c_idx in consumers_by_owner[owner]:
            op = layers[c_idx].self_attn.o_proj
            backup[(c_idx, "o_weight")] = (op.weight, op.weight.detach().cpu().clone())

    def _rollback() -> None:
        with torch_mod.no_grad():
            for param, orig_cpu in backup.values():
                param.data.copy_(orig_cpu.to(device=param.device, dtype=param.dtype))

    base_model.eval()
    controller.set_off()
    with torch_mod.no_grad():
        ref_logits = base_model(input_ids=probe_input_ids, use_cache=False).logits.float()

    # Collect calibration V activations from train-only docs.
    v_samples_by_layer: Dict[int, List[Any]] = {li: [] for li in owning_global}
    with torch_mod.no_grad():
        for doc_ids in calib_doc_ids_list:
            if not doc_ids:
                continue
            pages, _ = extract_doc_kv_pages_from_ids(
                base_model, controller, doc_ids, str(device), owning_global
            )
            for li in owning_global:
                _k, v_t = pages[li]
                # Shape [1, n_kv, L, D] -> [n_kv, L, D] on CPU FP32
                v_samples_by_layer[li].append(v_t[0].detach().to(device="cpu", dtype=torch_mod.float32))

    layer_reports: Dict[str, Any] = {}
    try:
        for li in owning_global:
            if not v_samples_by_layer[li]:
                raise RuntimeError(f"Pre-QAT OSCAR R_V collected 0 V samples for layer {li}")
            v_cat = torch_mod.cat(v_samples_by_layer[li], dim=1)  # [n_kv, total_L, D]
            attn = layers[li].self_attn
            n_kv = int(v_cat.shape[0])
            head_dim = int(v_cat.shape[-1])
            n_q = int(attn.o_proj.weight.shape[1]) // head_dim

            r_list: List[Any] = []
            mse_before_sum = 0.0
            mse_after_sum = 0.0
            for h in range(n_kv):
                vh = v_cat[h]  # [total_L, D]
                rv_h, _s_none, _meta = fit_oscar_scales_and_value_rotation(
                    vh, use_channel_scales=False
                )
                r_list.append(rv_h)
                # Measure pre-fold vs post-fold Q4 MSE on calibration V activations.
                vh_4d = vh.unsqueeze(0).unsqueeze(0)
                q_pre = quantize_dequantize_kv(vh_4d, 4)
                vh_rot = (vh @ rv_h).unsqueeze(0).unsqueeze(0)
                q_post_rot = quantize_dequantize_kv(vh_rot, 4)
                q_post = q_post_rot.squeeze(0).squeeze(0) @ rv_h.transpose(0, 1)
                mse_before_sum += float((q_pre.squeeze(0).squeeze(0) - vh).pow(2).mean().item())
                mse_after_sum += float((q_post - vh).pow(2).mean().item())

            consumer_o_projs = [layers[c_idx].self_attn.o_proj for c_idx in consumers_by_owner[li]]
            fold_meta = fold_oscar_value_rotation_into_vo_weights(
                attn.v_proj,
                consumer_o_projs,
                r_list,
                num_attention_heads=n_q,
                num_key_value_heads=n_kv,
                channel_scales_per_kv_head=None,
                k_proj=getattr(attn, "k_proj", None),
                q_proj=getattr(attn, "q_proj", None),
                v_norm=getattr(attn, "v_norm", None),
            )
            red_pct = (
                100.0 * (1.0 - (mse_after_sum / max(mse_before_sum, 1e-12)))
                if mse_before_sum > 0.0
                else 0.0
            )
            layer_reports[str(li)] = {
                "consumers": list(consumers_by_owner[li]),
                "v_q4_mse_before": round(mse_before_sum / float(n_kv), 8),
                "v_q4_mse_after": round(mse_after_sum / float(n_kv), 8),
                "v_q4_mse_reduction_pct": round(red_pct, 2),
                "max_orthogonality_err": fold_meta["max_orthogonality_err"],
            }

        controller.set_off()
        with torch_mod.no_grad():
            post_logits = base_model(input_ids=probe_input_ids, use_cache=False).logits.float()

        all_finite = bool(torch_mod.isfinite(post_logits).all())
        cos_per_pos = torch_mod.nn.functional.cosine_similarity(
            ref_logits.reshape(-1, ref_logits.shape[-1]),
            post_logits.reshape(-1, post_logits.shape[-1]),
            dim=-1,
        )
        measured_min_cos = float(cos_per_pos.min().item()) if all_finite else float("nan")
        max_abs_diff = float((ref_logits - post_logits).abs().max().item()) if all_finite else float("inf")
        all_top1 = bool((ref_logits.argmax(dim=-1) == post_logits.argmax(dim=-1)).all().item()) if all_finite else False
        passed = bool(all_finite and all_top1 and math.isfinite(measured_min_cos) and measured_min_cos >= min_cos_f)

        report = {
            "applied": passed,
            "min_cos_threshold": min_cos_f,
            "measured_min_cos": round(measured_min_cos, 6) if math.isfinite(measured_min_cos) else None,
            "max_abs_diff": round(max_abs_diff, 6) if math.isfinite(max_abs_diff) else None,
            "all_top1_match": all_top1,
            "calib_docs": len(calib_doc_ids_list),
            "layers": layer_reports,
        }
        if not passed:
            _rollback()
            if strict:
                raise RuntimeError(
                    f"Pre-QAT pure-orthogonal OSCAR R_V gate FAILED (min_cos={measured_min_cos:.6f} < {min_cos_f}, "
                    f"all_top1={all_top1}); weights rolled back."
                )
        return report
    except Exception:
        _rollback()
        raise


def _resolve_global_rope_dim_for_rk(base_model: Any, head_dim: int, explicit_rope_dim: Optional[int] = None) -> int:
    if explicit_rope_dim is not None:
        return int(explicit_rope_dim)
    cfg = getattr(base_model, "config", None)
    text_cfg = getattr(cfg, "text_config", cfg) if cfg is not None else None
    if text_cfg is not None:
        rp = getattr(text_cfg, "rope_parameters", None)
        if isinstance(rp, Mapping):
            full_rp = rp.get("full_attention")
            if isinstance(full_rp, Mapping) and full_rp.get("partial_rotary_factor") is not None:
                return int(round(float(full_rp["partial_rotary_factor"]) * float(head_dim)))
        prf = getattr(text_cfg, "partial_rotary_factor", None)
        if prf is not None:
            return int(round(float(prf) * float(head_dim)))
    if int(head_dim) == 512:
        return 128
    raise ValueError(
        f"Cannot infer global partial rope_dim for head_dim={head_dim}; pass explicit rope_dim"
    )


def apply_pre_qat_exact_nope_rk_gate(
    torch_mod: Any,
    base_model: Any,
    layers: Sequence[Any],
    controller: Any,
    calib_doc_ids_list: Sequence[Sequence[int]],
    probe_input_ids: Any,
    scope_layers: Sequence[int],
    device: Any,
    *,
    min_cos: float = 0.9995,
    strict: bool = False,
    rope_dim: Optional[int] = None,
    layout: str = "split_half_full",
    n_opt_steps: int = 0,
    include_l23: bool = True,
) -> Dict[str, Any]:
    """Pre-QAT exact 383/384D NoPE `R_K` orthogonal fold with atomic CPU rollback gate (`#784` Step 3).

    Auto-detects maximal equal-gain NoPE subspaces from actual `k_norm`/`q_norm` weights
    (Bolt L11/17/23: `384/384`; Bolt L5: `383/384` excluding coord `474`) so `D R_K = R_K D`
    holds to FP64 machine precision, calibrates per-KV-head `R_K` on train-only docs, folds into
    untied `k_proj` + all shared-KV consumer `q_proj`s (`L23 -> [23, 29, 35, 41]`), and gates on
    BF16 logit equivalence (`min_cos >= min_cos` and `all_top1_match == True`).
    Composes orthogonally with `apply_pre_qat_pure_orthogonal_oscar_rv_gate`.
    """
    if not calib_doc_ids_list:
        raise ValueError("apply_pre_qat_exact_nope_rk_gate requires at least 1 calibration doc")
    min_cos_f = float(min_cos)

    scope_set = {int(i) for i in scope_layers}
    owning_global: List[int] = []
    consumers_by_owner: Dict[int, List[int]] = {}
    for idx, lyr in enumerate(layers):
        attn = lyr.self_attn
        if controller._layer_is_sliding(attn):
            continue
        is_shared = bool(getattr(attn, "is_kv_shared_layer", False))
        if not is_shared and idx in scope_set:
            if not include_l23 and idx == int(controller.full_donor_layer):
                continue
            owning_global.append(idx)
            consumers_by_owner.setdefault(idx, [idx])
        elif is_shared and int(controller.full_donor_layer) in scope_set:
            if include_l23:
                consumers_by_owner.setdefault(int(controller.full_donor_layer), []).append(idx)
    if not owning_global:
        raise RuntimeError(f"Pre-QAT exact NoPE R_K found 0 owning global layers in scope={sorted(scope_set)}")

    # Snapshot k_proj + consumer q_proj weights on CPU for guaranteed atomic rollback.
    backup: Dict[Tuple[int, str], Tuple[Any, Any]] = {}
    for owner in owning_global:
        kp = layers[owner].self_attn.k_proj
        backup[(owner, "k_weight")] = (kp.weight, kp.weight.detach().cpu().clone())
        if getattr(kp, "bias", None) is not None:
            backup[(owner, "k_bias")] = (kp.bias, kp.bias.detach().cpu().clone())
        for c_idx in consumers_by_owner[owner]:
            qp = layers[c_idx].self_attn.q_proj
            backup[(c_idx, "q_weight")] = (qp.weight, qp.weight.detach().cpu().clone())
            if getattr(qp, "bias", None) is not None:
                backup[(c_idx, "q_bias")] = (qp.bias, qp.bias.detach().cpu().clone())

    def _rollback() -> None:
        with torch_mod.no_grad():
            for param, orig_cpu in backup.values():
                param.data.copy_(orig_cpu.to(device=param.device, dtype=param.dtype))

    base_model.eval()
    controller.set_off()
    with torch_mod.no_grad():
        ref_logits = base_model(input_ids=probe_input_ids, use_cache=False).logits.float()

    # Collect post-RoPE calibration K activations from train-only docs (NoPE coords are RoPE-invariant!).
    k_samples_by_layer: Dict[int, List[Any]] = {li: [] for li in owning_global}
    with torch_mod.no_grad():
        for doc_ids in calib_doc_ids_list:
            if not doc_ids:
                continue
            pages, _ = extract_doc_kv_pages_from_ids(
                base_model, controller, doc_ids, str(device), owning_global
            )
            for li in owning_global:
                k_t, _v_t = pages[li]
                k_samples_by_layer[li].append(k_t[0].detach().to(device="cpu", dtype=torch_mod.float32))

    layer_reports: Dict[str, Any] = {}
    try:
        for li in owning_global:
            if not k_samples_by_layer[li]:
                raise RuntimeError(f"Pre-QAT exact NoPE R_K collected 0 K samples for layer {li}")
            k_cat = torch_mod.cat(k_samples_by_layer[li], dim=1)  # [n_kv, total_L, D]
            attn = layers[li].self_attn
            n_kv = int(k_cat.shape[0])
            head_dim = int(k_cat.shape[-1])
            n_q = int(attn.o_proj.weight.shape[1]) // head_dim
            rd_eff = _resolve_global_rope_dim_for_rk(base_model, head_dim, explicit_rope_dim=rope_dim)
            consumer_attns = [layers[c_idx].self_attn for c_idx in consumers_by_owner[li]]
            sub_info = detect_exact_nope_equal_gain_subspaces(
                head_dim,
                rd_eff,
                k_norm=getattr(attn, "k_norm", None),
                q_norms=[getattr(ca, "q_norm", None) for ca in consumer_attns],
                layout=layout,
            )
            q_bits = 8 if li == int(controller.full_donor_layer) else 4
            r_list: List[Any] = []
            dist_before_sum = 0.0
            dist_after_sum = 0.0
            kept_id_heads = 0
            for h in range(n_kv):
                rk_h, rk_meta = fit_exact_nope_key_rotation(
                    k_cat[h],
                    head_dim=head_dim,
                    rope_dim=rd_eff,
                    subspaces=sub_info["subspaces"],
                    quant_bits=q_bits,
                    layout=layout,
                    n_opt_steps=int(n_opt_steps),
                    keep_best_of_identity=True,
                )
                r_list.append(rk_h)
                dist_before_sum += float(rk_meta["distortion_before"])
                dist_after_sum += float(rk_meta["distortion_after"])
                kept_id_heads += int(bool(rk_meta["kept_identity"]))

            fold_meta = fold_exact_nope_rk_into_qk_weights(
                donor_attn=attn,
                consumer_attns=consumer_attns,
                rotations_per_kv_head=r_list,
                num_attention_heads=n_q,
                num_key_value_heads=n_kv,
                rope_dim=rd_eff,
                layout=layout,
            )
            red_pct = (
                100.0 * (1.0 - (dist_after_sum / max(dist_before_sum, 1e-12)))
                if dist_before_sum > 0.0
                else 0.0
            )
            layer_reports[str(li)] = {
                "consumers": list(consumers_by_owner[li]),
                "rope_dim": rd_eff,
                "quant_bits": q_bits,
                "rotatable_nope_dims": int(sub_info["total_rotatable_dims"]),
                "fixed_nope_coords": list(sub_info["fixed_nope"]),
                "kept_identity_heads": kept_id_heads,
                "k_quant_mse_before": round(dist_before_sum / float(n_kv), 8),
                "k_quant_mse_after": round(dist_after_sum / float(n_kv), 8),
                "k_quant_mse_reduction_pct": round(red_pct, 2),
                "max_orthogonality_err": fold_meta["max_orthogonality_err"],
                "max_norm_commutativity_err": fold_meta["max_norm_commutativity_err"],
            }

        controller.set_off()
        with torch_mod.no_grad():
            post_logits = base_model(input_ids=probe_input_ids, use_cache=False).logits.float()

        all_finite = bool(torch_mod.isfinite(post_logits).all())
        cos_per_pos = torch_mod.nn.functional.cosine_similarity(
            ref_logits.reshape(-1, ref_logits.shape[-1]),
            post_logits.reshape(-1, post_logits.shape[-1]),
            dim=-1,
        )
        measured_min_cos = float(cos_per_pos.min().item()) if all_finite else float("nan")
        max_abs_diff = float((ref_logits - post_logits).abs().max().item()) if all_finite else float("inf")
        all_top1 = bool((ref_logits.argmax(dim=-1) == post_logits.argmax(dim=-1)).all().item()) if all_finite else False
        passed = bool(all_finite and all_top1 and math.isfinite(measured_min_cos) and measured_min_cos >= min_cos_f)

        report = {
            "applied": passed,
            "min_cos_threshold": min_cos_f,
            "measured_min_cos": round(measured_min_cos, 6) if math.isfinite(measured_min_cos) else None,
            "max_abs_diff": round(max_abs_diff, 6) if math.isfinite(max_abs_diff) else None,
            "all_top1_match": all_top1,
            "calib_docs": len(calib_doc_ids_list),
            "layers": layer_reports,
        }
        if not passed:
            _rollback()
            if strict:
                raise RuntimeError(
                    f"Pre-QAT exact NoPE R_K gate FAILED (min_cos={measured_min_cos:.6f} < {min_cos_f}, "
                    f"all_top1={all_top1}); weights rolled back."
                )
        return report
    except Exception:
        _rollback()
        raise


def compute_decomposed_memory_attn_loss(
    torch_mod: Any,
    student_attn_scores: Dict[int, Tuple[Any, Any]],
    teacher_attn_scores: Dict[int, Tuple[Any, Any]],
    global_attn_layers: Sequence[int],
    *,
    doc_len: int,
    gate_kl_weight: float = 0.0,
    pairwise_odds_weight: float = 0.0,
    chunk_slot_intervals: Optional[Sequence[Tuple[str, int, int]]] = None,
    rank0_id: Optional[str] = None,
    cited_id: Optional[str] = None,
    cite_close_qa_idx: Optional[int] = None,
    q_start_offset: int = 0,
    head_ramp_tokens: int = 128,
    gate_kl_evidence_only: bool = False,
) -> Tuple[Any, Optional[float], Optional[float]]:
    """W20 decomposed memory-gate Bernoulli KL + scale-invariant pairwise attention log-odds loss.

    1. Memory-gate Bernoulli KL `KL(Bern(m_T) || Bern(m_S))` over document mass `m = sum_{0..doc_len} P`
       directly matches teacher partition mass `D` (preventing false refusals).
    2. Pairwise post-norm attention log-odds Huber loss over `(target_chunk vs competitor_chunks)`
       (pre-cite: `rank0_id`; post-cite: `cited_id`) and target `head vs tail` spans.
    Returns `(combined_loss_or_None, gate_kl_float_or_None, odds_float_or_None)`.
    """
    d_len = int(doc_len)
    if d_len <= 0 or (float(gate_kl_weight) <= 0.0 and float(pairwise_odds_weight) <= 0.0):
        return None, None, None

    gate_terms: List[Any] = []
    odds_terms: List[Any] = []
    valid_chunks: List[Tuple[str, int, int]] = []
    for cid_s, st_raw, en_raw in (chunk_slot_intervals or ()):
        st_p = max(0, min(d_len, int(st_raw)))
        en_p = max(st_p, min(d_len, int(en_raw)))
        if en_p > st_p:
            valid_chunks.append((str(cid_s), st_p, en_p))

    h_ramp = max(1, int(head_ramp_tokens))
    for li in global_attn_layers:
        li_i = int(li)
        if li_i not in student_attn_scores or li_i not in teacher_attn_scores:
            continue
        s_scores, s_valid = student_attn_scores[li_i]
        t_scores, t_valid = teacher_attn_scores[li_i]
        if tuple(s_scores.shape) != tuple(t_scores.shape) or int(s_scores.shape[-1]) < d_len:
            continue
        s_f = s_scores.float()
        t_f = t_scores.float().detach()
        valid_m = (s_valid & t_valid).to(device=s_scores.device).expand_as(s_f)
        if not bool(valid_m.any()):
            continue
        s_masked = s_f.masked_fill(~valid_m, -1e9)
        t_masked = t_f.masked_fill(~valid_m, -1e9)

        if float(gate_kl_weight) > 0.0 and int(s_f.shape[-1]) > d_len:
            # P1-6: Exact logit-space Bernoulli KL (`binary_cross_entropy_with_logits` - H(m_T))
            # over supported rows that have at least one valid doc key AND one valid self key.
            # P0-4 / P2 (#755): When `gate_kl_evidence_only=True`, skip the gate term if no valid
            # evidence chunk intervals exist (never fall back to BOS/system/XML framing tokens!).
            if gate_kl_evidence_only and not valid_chunks:
                doc_valid = None
            else:
                doc_valid = valid_m[..., :d_len]
                if gate_kl_evidence_only:
                    ev_span_mask = torch_mod.zeros(d_len, dtype=torch_mod.bool, device=s_f.device)
                    for _cid_ev, st_ev, en_ev in valid_chunks:
                        ev_span_mask[st_ev:en_ev] = True
                    doc_valid = doc_valid & ev_span_mask
            self_valid = valid_m[..., d_len:]
            row_supported = (
                (doc_valid.any(dim=-1) & self_valid.any(dim=-1))
                if doc_valid is not None
                else None
            )
            if row_supported is not None and bool(row_supported.any()):
                s_sup = s_f[row_supported]
                t_sup = t_f[row_supported]
                dv_sup = doc_valid[row_supported]
                sv_sup = self_valid[row_supported]
                neg_inf = float("-inf")
                z_s = torch_mod.logsumexp(
                    s_sup[:, :d_len].masked_fill(~dv_sup, neg_inf), dim=-1
                ) - torch_mod.logsumexp(
                    s_sup[:, d_len:].masked_fill(~sv_sup, neg_inf), dim=-1
                )
                z_t = (
                    torch_mod.logsumexp(
                        t_sup[:, :d_len].masked_fill(~dv_sup, neg_inf), dim=-1
                    )
                    - torch_mod.logsumexp(
                        t_sup[:, d_len:].masked_fill(~sv_sup, neg_inf), dim=-1
                    )
                ).detach()
                m_t = torch_mod.sigmoid(z_t)
                ce = torch_mod.nn.functional.binary_cross_entropy_with_logits(
                    z_s, m_t, reduction="none"
                )
                h_t = -(
                    torch_mod.xlogy(m_t, m_t)
                    + torch_mod.xlogy(1.0 - m_t, 1.0 - m_t)
                )
                bern_kl = (ce - h_t).clamp_min(0.0)
                if bool(torch_mod.isfinite(bern_kl).all()):
                    gate_terms.append(bern_kl.mean())

        if float(pairwise_odds_weight) > 0.0 and len(valid_chunks) >= 1:
            q_cnt = int(s_masked.shape[2])
            cite_rel = (
                max(0, min(q_cnt, int(cite_close_qa_idx) - int(q_start_offset)))
                if cite_close_qa_idx is not None
                else q_cnt
            )
            # Group chunk log-masses per chunk ID (merging if split across intervals),
            # tracking per-chunk validity masks so invalid/masked competitor spans never dilute loss.
            chunk_s_lse: Dict[str, Any] = {}
            chunk_t_lse: Dict[str, Any] = {}
            chunk_valid: Dict[str, Any] = {}
            chunk_spans_by_id: Dict[str, List[Tuple[int, int]]] = {}
            for cid_s, st_p, en_p in valid_chunks:
                sl = torch_mod.logsumexp(s_masked[..., st_p:en_p], dim=-1)
                tl = torch_mod.logsumexp(t_masked[..., st_p:en_p], dim=-1)
                cv = valid_m[..., st_p:en_p].any(dim=-1)
                if cid_s in chunk_s_lse:
                    chunk_s_lse[cid_s] = torch_mod.logaddexp(chunk_s_lse[cid_s], sl)
                    chunk_t_lse[cid_s] = torch_mod.logaddexp(chunk_t_lse[cid_s], tl)
                    chunk_valid[cid_s] = chunk_valid[cid_s] | cv
                    chunk_spans_by_id[cid_s].append((st_p, en_p))
                else:
                    chunk_s_lse[cid_s] = sl
                    chunk_t_lse[cid_s] = tl
                    chunk_valid[cid_s] = cv
                    chunk_spans_by_id[cid_s] = [(st_p, en_p)]

            phase_slices: List[Tuple[int, int, Optional[str]]] = []
            if cite_rel > 0 and rank0_id is not None and str(rank0_id) in chunk_s_lse:
                phase_slices.append((0, cite_rel, str(rank0_id)))
            if cite_rel < q_cnt and cited_id is not None and str(cited_id) in chunk_s_lse:
                phase_slices.append((cite_rel, q_cnt, str(cited_id)))

            layer_odds: List[Any] = []
            for q0, q1, tgt_cid in phase_slices:
                if tgt_cid is None or q1 <= q0:
                    continue
                s_tgt = chunk_s_lse[tgt_cid][:, :, q0:q1]
                t_tgt = chunk_t_lse[tgt_cid][:, :, q0:q1].detach()
                v_tgt = chunk_valid[tgt_cid][:, :, q0:q1]
                if len(chunk_s_lse) >= 2:
                    for comp_cid in chunk_s_lse:
                        if comp_cid == tgt_cid:
                            continue
                        pair_v = v_tgt & chunk_valid[comp_cid][:, :, q0:q1]
                        if not bool(pair_v.any()):
                            continue
                        s_odds = (s_tgt - chunk_s_lse[comp_cid][:, :, q0:q1])[pair_v]
                        t_odds = (t_tgt - chunk_t_lse[comp_cid][:, :, q0:q1]).detach()[pair_v]
                        layer_odds.append(
                            torch_mod.nn.functional.huber_loss(s_odds, t_odds, delta=1.0)
                        )
                # P2-4: Compute within-chunk head-vs-tail odds independently of multi-chunk
                # availability so even a single long chunk receives head-vs-tail supervision.
                for st_t, en_t in chunk_spans_by_id[tgt_cid]:
                    if (en_t - st_t) <= h_ramp:
                        continue
                    v_hd = valid_m[:, :, q0:q1, st_t : st_t + h_ramp].any(dim=-1)
                    v_tl = valid_m[:, :, q0:q1, st_t + h_ramp : en_t].any(dim=-1)
                    ht_v = v_hd & v_tl
                    if not bool(ht_v.any()):
                        continue
                    s_hd = torch_mod.logsumexp(s_masked[:, :, q0:q1, st_t : st_t + h_ramp], dim=-1)
                    s_tl = torch_mod.logsumexp(s_masked[:, :, q0:q1, st_t + h_ramp : en_t], dim=-1)
                    t_hd = torch_mod.logsumexp(t_masked[:, :, q0:q1, st_t : st_t + h_ramp], dim=-1)
                    t_tl = torch_mod.logsumexp(t_masked[:, :, q0:q1, st_t + h_ramp : en_t], dim=-1)
                    layer_odds.append(
                        torch_mod.nn.functional.huber_loss(
                            (s_hd - s_tl)[ht_v], (t_hd - t_tl).detach()[ht_v], delta=1.0
                        )
                    )
            if layer_odds:
                o_stack = torch_mod.stack(layer_odds)
                if bool(torch_mod.isfinite(o_stack).all()):
                    odds_terms.append(o_stack.mean())

    total_loss = None
    gate_val: Optional[float] = None
    odds_val: Optional[float] = None
    if gate_terms and float(gate_kl_weight) > 0.0:
        g_l = torch_mod.stack(gate_terms).mean()
        gate_val = float(g_l.detach())
        total_loss = float(gate_kl_weight) * g_l
    if odds_terms and float(pairwise_odds_weight) > 0.0:
        o_l = torch_mod.stack(odds_terms).mean()
        odds_val = float(o_l.detach())
        term = float(pairwise_odds_weight) * o_l
        total_loss = term if total_loss is None else (total_loss + term)
    return total_loss, gate_val, odds_val


def build_train_distractor_block_pool(
    examples: Sequence[Dict[str, Any]],
    *,
    normalize_headers: bool = False,
) -> List[Dict[str, Any]]:
    """Build a train-only pool of individual `[mem:ID]` distractor blocks from non-CF SFT rows.

    Keys each entry by immutable object identity `id(ex)` (`source_ex_uid`) so in-place
    epoch-boundary `rng.shuffle(examples)` never causes index drift or self-sampling.
    """
    pool: List[Dict[str, Any]] = []
    for ex in examples:
        if _is_cf_or_abstention_example(ex):
            continue
        doc_txt = str(ex.get("doc_txt") or "")
        if not doc_txt:
            continue
        ex_uid = id(ex)
        norm_doc = _normalize_mem_block_headers_to_eval_schema(doc_txt) if normalize_headers else doc_txt
        blocks = _split_mem_result_blocks(norm_doc)
        for mid, blk in blocks:
            body = re.sub(r"^\[mem:[^\]]+\]\s*|\s*\[/mem:[^\]]+\]$", "", blk)
            syms = {s.lower() for s in extract_train_exact_symbols(body)} | {
                s.lower() for s in _NUMERIC_LITERAL_RE.findall(body)
            }
            pool.append(
                {
                    "source_ex_uid": ex_uid,
                    "mem_id": str(mid),
                    "block": blk,
                    "syms": syms,
                }
            )
    return pool


def pad_doc_with_train_distractors(
    tokenizer: Any,
    doc_txt: str,
    question: str,
    answer: str,
    cur_ex_uid: int,
    block_pool: Sequence[Dict[str, Any]],
    rng: random.Random,
    *,
    target_blocks: int,
    max_doc_tokens: int,
    gold_rank0_prob: float = 0.80,
    max_attempts: int = 48,
) -> Tuple[str, int, bool]:
    """Pad a train-only `<mem_result>` doc up to `target_blocks` using disjoint train-only distractors.

    Places gold-cited block at retrieval rank 0 with probability `gold_rank0_prob` (so `u_shape`
    places it at the last slot with a distractor at Slot 0) and at a non-0 rank otherwise.
    Strictly preserves `_all_cited_ids_retained` and `<= max_doc_tokens` (fail-closed).
    """
    if not doc_txt or target_blocks <= 1 or not block_pool:
        return doc_txt, len(_split_mem_result_blocks(doc_txt)), False
    cur_blocks = _split_mem_result_blocks(doc_txt)
    if not cur_blocks or len(cur_blocks) >= int(target_blocks):
        return doc_txt, len(cur_blocks), False
    cited_ids = set(_MEM_CITE_ID_RE.findall(answer or ""))
    used_ids = {str(mid) for mid, _ in cur_blocks}
    protected_syms = {
        s.lower() for s in extract_train_exact_symbols(f"{question} {answer}")
    } | {s.lower() for s in _NUMERIC_LITERAL_RE.findall(answer or "")}

    def _wrap_blocks(items: Sequence[Tuple[str, str]]) -> str:
        body = "\n".join(blk for _, blk in items)
        if "<mem_result" in doc_txt.lower():
            return f'<mem_result op="query" mode="hybrid" count="{len(items)}">\n{body}\n</mem_result>'
        return body

    work_blocks: List[Tuple[str, str]] = list(cur_blocks)
    cur_chars = sum(len(blk) for _, blk in work_blocks)
    char_prefilter_cap = int(max_doc_tokens) * 6 if max_doc_tokens > 0 else 0
    n_pool = len(block_pool)
    added = 0
    for _ in range(int(max_attempts)):
        if len(work_blocks) >= int(target_blocks):
            break
        cand = block_pool[rng.randrange(n_pool)]
        if cand["source_ex_uid"] == cur_ex_uid:
            continue
        cmid = str(cand["mem_id"])
        if cmid in used_ids:
            continue
        if protected_syms and (protected_syms & cand["syms"]):
            continue
        cblk = str(cand["block"])
        if char_prefilter_cap > 0 and (cur_chars + len(cblk)) > char_prefilter_cap:
            continue
        trial_blocks = work_blocks + [(cmid, cblk)]
        if max_doc_tokens > 0:
            cand_txt = _wrap_blocks(trial_blocks)
            if len(tokenizer(cand_txt, add_special_tokens=False).input_ids) > int(max_doc_tokens):
                continue
        work_blocks = trial_blocks
        cur_chars += len(cblk)
        used_ids.add(cmid)
        added += 1

    if added == 0:
        return doc_txt, len(cur_blocks), False

    # Position primary gold-cited block cleanly before u_shape reordering.
    if cited_ids and len(work_blocks) >= 2:
        gold_indices = [i for i, (mid, _) in enumerate(work_blocks) if mid in cited_ids]
        if gold_indices:
            g_idx = gold_indices[0]
            gold_item = work_blocks.pop(g_idx)
            if rng.random() < float(gold_rank0_prob):
                work_blocks.insert(0, gold_item)
            else:
                ins_pos = rng.randint(1, len(work_blocks))
                work_blocks.insert(ins_pos, gold_item)

    padded = _wrap_blocks(work_blocks)
    if max_doc_tokens > 0 and len(tokenizer(padded, add_special_tokens=False).input_ids) > int(max_doc_tokens):
        return doc_txt, len(cur_blocks), False
    if not _all_cited_ids_retained(padded, answer):
        return doc_txt, len(cur_blocks), False
    return padded, len(work_blocks), True


PLAIN_ANCHOR_SYSTEM_PROMPT = (
    "You are a concise, accurate assistant. Follow formatting instructions exactly."
)

# 48 diverse, strictly disjoint non-memory general-assistant prompts for True FWEM Eq. 11
# prior anchoring under PLAIN_ANCHOR_SYSTEM_PROMPT (zero overlap with eval_general_capability.py).
BUILTIN_PLAIN_ANCHOR_PROMPTS: Tuple[str, ...] = (
    # --- 16 angle-bracket FINAL placeholder prompts (unrelated CS/net/Python/Rust/SQL/math) ---
    "What is the default TCP port for SSH? End with `FINAL: <port>`.",
    "What is the default UDP port for DNS? End with `FINAL: <port>`.",
    "Which HTTP status code means 'Service Unavailable'? End with `FINAL: <status>`.",
    "Which HTTP status code means 'Created' after a successful POST? End with `FINAL: <status>`.",
    "Which HTTP status code means 'OK'? End with `FINAL: <status>`.",
    "In SQL, which keyword removes duplicate rows from a SELECT result? End with `FINAL: <keyword>`.",
    "In SQL, which clause sorts query output rows? End with `FINAL: <clause>`.",
    "In Python, what built-in function pairs elements from two iterables element-wise? End with `FINAL: <name>`.",
    "What does Python `[1, 2, 3][::-1]` evaluate to? End with `FINAL: <answer>`.",
    "What does `len('hello')` return in Python? End with `FINAL: <number>`.",
    "In Rust, which enum represents an optional value that is either `Some(T)` or `None`? End with `FINAL: <type>`.",
    "In Rust, which growable heap-allocated array type is standard? End with `FINAL: <type>`.",
    "What is the worst-case time complexity of mergesort on n elements? End with `FINAL: <complexity>`.",
    "What is the average-case lookup time complexity of a hash table? End with `FINAL: <complexity>`.",
    "Compute `13 * 19`. End with `FINAL: <number>`.",
    "Solve for y: `4y - 5 = 23`. End with `FINAL: <number>`.",
    # --- 16 strict instruction-following format prompts (disjoint counts/keys/letters/tags) ---
    'Output ONLY a valid JSON object with exact keys `"host"` and `"port"`.',
    'Output ONLY a valid JSON object with exact keys `"lang"`, `"year"`, and `"typed"`.',
    "Provide four seasonal names using a dash-bulleted list only, omitting any preamble or summary.",
    "Name five common polygons as separate `- ` list entries with zero extra prose.",
    "Compose a crisp declarative headline made of strictly five space-separated terms.",
    "Produce one complete proverb or observation spanning precisely seven words.",
    "Draft a warm brief hello (four+ words) completely avoiding the vowel `a`.",
    "Shout a five-or-more-word description of an alpine peak using strictly capital letters.",
    "Return three mammals comma-delimited on one standalone row without commentary.",
    "Print five solar-system bodies joined by commas on a single unadorned row.",
    "Write exactly 3 non-empty lines explaining how DNS resolves domain names.",
    "Output ONLY the integer result of `18 + 29`, with no words or punctuation.",
    "Give one concise remark opening with `START:` and closing with `:STOP`.",
    "Evaluate the factorial of five and append `FINAL: <result>`.",
    "Compute `2^8`. End with `FINAL: <number>`.",
    "Craft a vivid weather caption consisting of exactly four tokens.",
    # --- 16 general coding/CS/systems Q&A prompts ---
    "Briefly explain what the TCP three-way handshake accomplishes.",
    "What data structure follows Last-In First-Out (LIFO) order?",
    "What data structure follows First-In First-Out (FIFO) order?",
    "What is the difference between a process and a thread in operating systems?",
    "In Git, which command shows the working tree status and staged changes?",
    "In POSIX systems, what command changes file permission bits?",
    "In Python, what does `dict.get(key, default)` do when `key` is missing?",
    "In Rust, which keyword defines methods associated with a struct or enum?",
    "Why are B-trees widely used for on-disk relational database indexes?",
    "What is the difference between symmetric and asymmetric encryption?",
    "In HTTP, which request method is normally used to replace an entire resource idempotently?",
    "What does virtual memory paging prevent between separate user processes?",
    "In Python, what is the difference between a list and a tuple?",
    "What is the purpose of a foreign key constraint in a relational table?",
    "Briefly explain what exponential backoff does during network retries.",
    "In Unix shells, what does the pipe operator `|` do between two commands?",
)

_FORBIDDEN_GENCAP_PHRASES: Tuple[str, ...] = (
    "not found",
    "too many requests",
    "1000 mod 37",
    "write-ahead",
    "exactly 6 words",
    "15 + 27",
    "17 * 23",
    "3x + 7",
    "git checkout -b feat",
    "git switch -c feat",
    "&mut t",
    "begin:",
    ":end",
    "primary colors",
    "c(6, 2)",
    "180 km",
    "2^10",
    "first 20 positive",
    "0b1100",
    "abcdef",
    "temp_c",
    "6!",
)

_FORBIDDEN_GENCAP_WORDS: Tuple[str, ...] = (
    "404",
    "429",
    "443",
    "https",
    "bloops",
    "razzies",
    "lazzies",
    "acid",
    "wal",
    "sstable",
    "enumerate",
    "having",
    "subsets",
)


def _content_words(text: str) -> set[str]:
    stop = {
        "the", "a", "an", "of", "in", "on", "to", "for", "with", "and", "or",
        "is", "are", "what", "which", "does", "end", "final", "output", "write",
    }
    return {w for w in re.findall(r"[a-z0-9_]+", text.lower()) if len(w) >= 2 and w not in stop}


def assert_plain_anchor_disjoint_from_gencap(prompts: Sequence[str]) -> None:
    """Fail closed if any plain-anchor prompt overlaps locked eval_general_capability.py items."""
    locked_norms: List[str] = []
    locked_words: List[set[str]] = []
    try:
        from eval_general_capability import build_benchmark_items

        for it in build_benchmark_items():
            p_norm = " ".join(str(it["prompt"]).strip().lower().split())
            locked_norms.append(p_norm)
            locked_words.append(_content_words(p_norm))
    except ImportError:
        pass

    for raw in prompts:
        norm = " ".join(str(raw).strip().lower().split())
        if not norm:
            raise ValueError("Plain anchor prompt must be non-empty")
        for phrase in _FORBIDDEN_GENCAP_PHRASES:
            if phrase in norm:
                raise ValueError(f"Plain anchor prompt contains forbidden locked-gencap phrase {phrase!r}: {raw!r}")
        for word in _FORBIDDEN_GENCAP_WORDS:
            if re.search(rf"(?<![a-z0-9_]){re.escape(word)}(?![a-z0-9_])", norm):
                raise ValueError(f"Plain anchor prompt contains forbidden locked-gencap word {word!r}: {raw!r}")
        for lp, lw in zip(locked_norms, locked_words):
            if norm == lp:
                raise ValueError(f"Plain anchor prompt duplicates locked gencap item: {raw!r}")
            cw = _content_words(norm)
            if cw and lw:
                jacc = len(cw & lw) / float(len(cw | lw))
                if jacc > 0.60:
                    raise ValueError(
                        f"Plain anchor prompt too similar (Jaccard={jacc:.2f}) to locked gencap item: {raw!r}"
                    )


def validate_anchor_args(
    empty_anchor_weight: float,
    irrel_anchor_weight: float,
    anchor_prob: float,
    plain_anchor_weight: float = 0.0,
    plain_anchor_prob: float = 0.35,
    plain_anchor_teacher: str = "auto",
) -> None:
    """Fail closed on negative, non-finite, or out-of-range Eq. 11 anchor settings."""
    if not math.isfinite(empty_anchor_weight) or empty_anchor_weight < 0.0:
        raise ValueError(f"--empty-anchor-weight must be finite >= 0 (got {empty_anchor_weight!r})")
    if not math.isfinite(irrel_anchor_weight) or irrel_anchor_weight < 0.0:
        raise ValueError(f"--irrel-anchor-weight must be finite >= 0 (got {irrel_anchor_weight!r})")
    if not math.isfinite(anchor_prob) or anchor_prob < 0.0 or anchor_prob > 1.0:
        raise ValueError(f"--anchor-prob must be finite in [0, 1] (got {anchor_prob!r})")
    if not math.isfinite(plain_anchor_weight) or plain_anchor_weight < 0.0:
        raise ValueError(f"--plain-anchor-weight must be finite >= 0 (got {plain_anchor_weight!r})")
    if not math.isfinite(plain_anchor_prob) or plain_anchor_prob < 0.0 or plain_anchor_prob > 1.0:
        raise ValueError(f"--plain-anchor-prob must be finite in [0, 1] (got {plain_anchor_prob!r})")
    if plain_anchor_teacher not in ("auto", "adapter", "base"):
        raise ValueError(f"--plain-anchor-teacher must be auto|adapter|base (got {plain_anchor_teacher!r})")


def _compute_prior_anchor_kl(
    torch_mod: Any,
    student_logits: Any,
    teacher_logits: Any,
    active_mask: Any,
    temp: float = 1.0,
) -> Tuple[Any, Optional[float]]:
    """Forward KL `D_KL(p_teacher || p_student)` over supervised answer positions only (FWEM Eq. 11)."""
    if student_logits is None or teacher_logits is None or active_mask is None:
        return None, None
    ans_idx = active_mask[0].nonzero(as_tuple=False).squeeze(-1)
    if ans_idx.numel() == 0:
        return None, None
    t_val = max(1e-3, float(temp))
    s_shift = student_logits[:, :-1, :].float()
    t_shift = teacher_logits[:, :-1, :].float()
    s_log_p = torch_mod.nn.functional.log_softmax(s_shift[0, ans_idx, :] / t_val, dim=-1)
    t_p = torch_mod.nn.functional.softmax(t_shift[0, ans_idx, :] / t_val, dim=-1)
    kl_per_tok = torch_mod.nn.functional.kl_div(s_log_p, t_p, reduction="none").sum(dim=-1) * (
        t_val * t_val
    )
    kl_loss = kl_per_tok.mean()
    return kl_loss, float(kl_loss.detach())


_STRICT_ABSTAIN_ANSWER_RE = re.compile(
    r"^(?:\[mem:none\]\s*)?"
    r"(?:"
    r"i\s+(?:cannot|can't|do\s+not|don't|am\s+unable\s+to)\s+(?:determine|answer|know|find|confirm|verify)\b"
    r"|i\s+(?:do\s+not|don't)\s+have\s+(?:enough|sufficient|any)\s+(?:evidence|information)\b"
    r"|there\s+is\s+(?:insufficient|no)\s+(?:relevant\s+)?(?:evidence|information|record|records|memory|memories)\b"
    r"|insufficient\s+(?:evidence|information)\b"
    r"|unable\s+to\s+(?:answer|determine)\b"
    r"|cannot\s+(?:determine|answer)\b"
    r"|not\s+mentioned\b"
    r"|(?:the\s+)?(?:provided\s+|available\s+|retrieved\s+)?(?:memory|memories|records|context|documents|evidence)\s+(?:do(?:es)?\s+not|don't)\s+(?:mention|contain|specify|provide|include)\b"
    r"|not\s+found\s+in\s+(?:the\s+)?(?:provided\s+|available\s+|retrieved\s+)?(?:memory|memories|records|context|documents|evidence)\b"
    r"|no\s+(?:relevant\s+)?(?:evidence|information|record|memory)\s+(?:was\s+)?(?:found|provided|available)\b"
    r")",
    re.IGNORECASE,
)


def _is_abstention_example(ex: Dict[str, Any]) -> bool:
    """Return True strictly for abstention-labeled examples (excluding positive counterfactuals).

    P1-06: Prefers explicit boolean `abstain`/`is_abstain` labels and canonical `ABSTAIN_ANSWER`,
    restricting fallback text matching to complete refusal constructions so factual positives
    containing refusal words (e.g. `"HTTP 404 means Not Found [mem:7]"`) are never inverted.
    """
    if isinstance(ex.get("abstain"), bool):
        return bool(ex["abstain"])
    if isinstance(ex.get("is_abstain"), bool):
        return bool(ex["is_abstain"])
    ans_s = str(ex.get("answer") or "").strip()
    if not ans_s:
        return False
    if ans_s == ABSTAIN_ANSWER:
        return True
    if _STRICT_ABSTAIN_ANSWER_RE.match(ans_s):
        return True
    try:
        from eval_longmemeval_s import is_access_refusal_prediction as _is_acc_ref
    except ImportError:
        try:
            from train.eval_longmemeval_s import is_access_refusal_prediction as _is_acc_ref
        except ImportError:
            _is_acc_ref = None
    if _is_acc_ref is not None and _is_acc_ref(ans_s)[0]:
        return True
    return False


def _is_cf_or_abstention_example(ex: Dict[str, Any]) -> bool:
    """Return True for synthetic counterfactual (`cf:*`) OR abstention examples (anchor/pool guard)."""
    if str(ex.get("source") or "").startswith("cf:"):
        return True
    return _is_abstention_example(ex)


_MEM_ID_TAG_RE = re.compile(r"\[mem:([A-Za-z0-9_.:-]+)")
_ANSWER_VALUE_RE = re.compile(r"(?:\b\d+(?:\.\d+)*\b|[A-Za-z_][A-Za-z0-9_]{3,})")


def extract_first_mem_id_from_doc(doc_txt: str) -> Optional[str]:
    """Return the first authorized `[mem:ID]` identifier present in `doc_txt`, or None."""
    if not doc_txt:
        return None
    blocks = _split_mem_result_blocks(doc_txt)
    if blocks:
        mid = str(blocks[0][0]).strip()
        if mid:
            return mid
    m = _MEM_ID_TAG_RE.search(doc_txt)
    if m:
        mid = m.group(1).rstrip("]")
        if mid:
            return mid
    return None


_T3_STOPWORDS = frozenset(
    {
        "that", "with", "this", "from", "have", "were", "they", "them", "then",
        "than", "when", "what", "where", "which", "while", "will", "would",
        "could", "should", "into", "about", "there", "their", "these", "those",
        "been", "being", "does", "done", "also", "only", "very", "more", "most",
        "some", "such", "each", "other", "both", "after", "before", "under",
        "over", "between", "through", "during", "without", "within", "because",
    }
)
_T3_BLOCK_BODY_OPEN_RE = re.compile(r"^\s*\[mem:[^\]]+\]\s*")
_T3_BLOCK_BODY_CLOSE_RE = re.compile(r"\s*\[/mem:[^\]]+\]\s*$")


def _extract_t3_content_tokens(text: str) -> set[str]:
    """Extract lowercase token-boundary content words (>=4 chars, non-stopword) and numeric/date tokens."""
    toks = {
        w.lower()
        for w in re.findall(r"[A-Za-z_][A-Za-z0-9_]{3,}", text or "")
        if w.lower() not in _T3_STOPWORDS
    }
    toks.update(m.lower() for m in re.findall(r"(?<![A-Za-z0-9_])\d[\d.,:/-]*(?![A-Za-z0-9_])", text or ""))
    return toks


def apply_distractor_page_dropout(
    doc_txt: str,
    answer: str,
    rng: random.Random,
    drop_prob: float,
    *,
    required_doc_ids: Optional[Sequence[Any]] = None,
) -> Tuple[str, int]:
    """Wave 9 T3 + P0-2: Drop uncited/distractor `[mem:ID]` blocks with probability `drop_prob`.

    Protects any block in `S_required = S_cited U S_bridge`, or (when uncited) any block whose
    body (excluding `[mem:ID]` headers) shares a token-boundary content word (non-stopword) or
    numeric/date token with `answer`. Preserves original `<mem_result ...>` wrapper attributes
    and surrounding text. Fails closed (`return doc_txt, 0`) whenever zero blocks are protected.
    Returns `(updated_doc_txt, num_blocks_dropped)`.
    """
    if not doc_txt or drop_prob <= 0.0:
        return doc_txt, 0
    blocks = _split_mem_result_blocks(doc_txt)
    if len(blocks) < 2:
        return doc_txt, 0
    cited_ids = {str(cid) for cid in _MEM_CITE_ID_RE.findall(answer or "") if str(cid).strip()}
    if required_doc_ids:
        cited_ids.update(str(b).strip() for b in required_doc_ids if str(b).strip())
    ans_toks = _extract_t3_content_tokens(answer or "")
    protected_indices: set[int] = set()
    for idx, (mid, blk) in enumerate(blocks):
        if str(mid) in cited_ids:
            protected_indices.add(idx)
            continue
        if ans_toks:
            body = _T3_BLOCK_BODY_CLOSE_RE.sub("", _T3_BLOCK_BODY_OPEN_RE.sub("", blk))
            overlap = ans_toks & _extract_t3_content_tokens(body)
            if (not cited_ids and overlap) or (cited_ids and len(overlap) >= 2):
                protected_indices.add(idx)
    if not protected_indices:
        return doc_txt, 0
    kept_blocks: List[str] = []
    dropped = 0
    for idx, (_mid, blk) in enumerate(blocks):
        if idx not in protected_indices and rng.random() < drop_prob:
            dropped += 1
            continue
        kept_blocks.append(blk)
    if dropped == 0:
        return doc_txt, 0
    joined = "\n".join(kept_blocks)
    if "<mem_result" in doc_txt.lower():
        spans = find_mem_result_char_spans(doc_txt)
        if len(spans) > 1:
            # Fail closed on multi-envelope documents rather than folding later envelopes into spans[0].
            return doc_txt, 0
        if spans:
            s0, e0 = spans[0]
            env = doc_txt[s0:e0]
            gt = env.find(">")
            close_pos = env.lower().rfind("</mem_result>")
            if gt >= 0 and close_pos > gt:
                open_tag = re.sub(
                    r'\bcount="(\d+)"',
                    f'count="{len(kept_blocks)}"',
                    env[: gt + 1],
                )
                prefix = doc_txt[:s0] + open_tag
                suffix = env[close_pos:] + doc_txt[e0:]
                return f"{prefix}\n{joined}\n{suffix}", dropped
        return f'<mem_result count="{len(kept_blocks)}">\n{joined}\n</mem_result>', dropped
    return joined, dropped


def apply_pack_order_to_doc(
    doc_txt: str,
    pack_order: str,
    *,
    rng: Optional[random.Random] = None,
) -> Tuple[str, bool]:
    """Reorder `[mem:ID]` blocks inside a packed `<mem_result>` document to match eval pack order.

    Permutations mirror `approach2_p57_dual_channel._reorder_packed_hits`:
    - `forward`: no-op.
    - `u_shape`: odds ascending (`1, 3, 5, ...`), then evens descending (`..., 2, 0`).
    - `mix_3way`: per-call draw `40% forward / 40% u_shape / 20% random shuffle`.
    Fails closed (`return doc_txt, False`) on multi-envelope docs or < 2 blocks.
    """
    if pack_order not in ("forward", "u_shape", "mix_3way"):
        raise ValueError(
            f"pack_order must be one of forward|u_shape|mix_3way, got {pack_order!r}"
        )
    if not doc_txt or pack_order == "forward":
        return doc_txt, False
    blocks = _split_mem_result_blocks(doc_txt)
    if len(blocks) < 2:
        return doc_txt, False
    if "<mem_result" in doc_txt.lower():
        spans = find_mem_result_char_spans(doc_txt)
        if len(spans) > 1:
            return doc_txt, False
    else:
        spans = []

    # Fail closed if non-whitespace prose exists outside parsed [mem:ID] blocks.
    if spans:
        s0, e0 = spans[0]
        env = doc_txt[s0:e0]
        gt = env.find(">")
        close_pos = env.lower().rfind("</mem_result>")
        if gt < 0 or close_pos <= gt:
            return doc_txt, False
        remainder = env[gt + 1 : close_pos]
    else:
        remainder = doc_txt
    for _mid, blk in blocks:
        pos = remainder.find(blk)
        if pos < 0:
            return doc_txt, False
        remainder = remainder[:pos] + remainder[pos + len(blk) :]
    if remainder.strip():
        return doc_txt, False

    n = len(blocks)
    eff_order = pack_order
    if pack_order == "mix_3way":
        r = rng if rng is not None else random
        draw = r.random()
        if draw < 0.40:
            return doc_txt, False
        if draw < 0.80:
            eff_order = "u_shape"
        else:
            order = list(range(n))
            r.shuffle(order)
            if order == list(range(n)):
                r.shuffle(order)
            eff_order = "shuffle"
    if eff_order == "u_shape":
        order = list(range(1, n, 2)) + list(range(n - 2 if (n % 2 == 0) else n - 1, -1, -2))
    reordered = [blocks[i][1] for i in order]
    orig = [blk for _, blk in blocks]
    if reordered == orig:
        return doc_txt, False

    joined = "\n".join(reordered)
    if "<mem_result" in doc_txt.lower():
        if spans:
            s0, e0 = spans[0]
            env = doc_txt[s0:e0]
            gt = env.find(">")
            close_pos = env.lower().rfind("</mem_result>")
            if gt >= 0 and close_pos > gt:
                prefix = doc_txt[:s0] + env[: gt + 1]
                suffix = env[close_pos:] + doc_txt[e0:]
                return f"{prefix}\n{joined}\n{suffix}", True
        return f'<mem_result count="{len(reordered)}">\n{joined}\n</mem_result>', True
    return joined, True


def _sample_irrelevant_authorized_doc(
    examples: Sequence[Dict[str, Any]],
    cur_idx: int,
    rng: random.Random,
    *,
    max_attempts: int = 32,
    cur_example: Optional[Dict[str, Any]] = None,
) -> Optional[str]:
    """Sample a strictly disjoint authorized `doc_txt` from another non-CF, non-abstention row.

    Checks complete `doc_txt` (never truncated), `[mem:ID]` identifiers, symbol tokens, and
    normalized answer values. Returns `None` if strict disjointness cannot be established
    (never falls back to an overlapping candidate).
    """
    n = len(examples)
    if n <= 1:
        return None
    cur = cur_example if cur_example is not None else examples[cur_idx]
    cur_q = str(cur.get("question") or "").strip().lower()
    cur_id = cur.get("id")
    cur_doc = str(cur.get("doc_txt") or "")
    cur_ans = str(cur.get("answer") or "")
    cur_mem_ids = {m.lower() for m in _MEM_ID_TAG_RE.findall(f"{cur_doc} {cur_ans}")}
    cur_syms = {
        tok.lower()
        for tok in re.findall(r"[A-Za-z_][A-Za-z0-9_]{3,}", f"{cur.get('question', '')} {cur_ans}")
    }
    cur_vals = {
        tok.lower()
        for tok in _ANSWER_VALUE_RE.findall(cur_ans)
        if any(ch.isdigit() for ch in tok) or "_" in tok or len(tok) >= 6
    }
    for _ in range(max_attempts):
        cand_idx = rng.randrange(n)
        if cand_idx == cur_idx:
            continue
        cand = examples[cand_idx]
        if _is_cf_or_abstention_example(cand):
            continue
        if cur_id is not None and cand.get("id") == cur_id:
            continue
        if str(cand.get("question") or "").strip().lower() == cur_q:
            continue
        doc_txt = str(cand.get("doc_txt") or "").strip()
        if not doc_txt:
            continue
        cand_mem_ids = {m.lower() for m in _MEM_ID_TAG_RE.findall(doc_txt)}
        if cur_mem_ids & cand_mem_ids:
            continue
        cand_syms = {tok.lower() for tok in re.findall(r"[A-Za-z_][A-Za-z0-9_]{3,}", doc_txt)}
        if cur_syms & cand_syms:
            continue
        if cur_vals:
            doc_low = doc_txt.lower()
            if any(v in doc_low for v in cur_vals):
                continue
        return doc_txt
    return None


_BINDING_LITERAL_RE = re.compile(r"(?<![A-Za-z0-9_])(\d{2,}|[A-Za-z][A-Za-z0-9_]*_\d+)(?![A-Za-z0-9_])")


def _mutate_sibling_literal(lit: str, rng: random.Random) -> Optional[str]:
    """Generate a plausible distinct sibling literal preserving shape/length."""
    if lit.isdigit():
        val = int(lit)
        delta = rng.choice((1, 2, 3, 7, 11, 13, 17, 29))
        sign = 1 if rng.random() < 0.7 else -1
        cand = max(0, val + sign * delta)
        if cand == val:
            cand = val + 1
        return str(cand).zfill(len(lit)) if lit.startswith("0") else str(cand)
    m = re.match(r"^(.*_)(\d+)$", lit)
    if m:
        prefix, num_s = m.group(1), m.group(2)
        val = int(num_s)
        cand = val + rng.choice((1, 2, 3, 5, 9))
        return f"{prefix}{str(cand).zfill(len(num_s))}"
    return None


def build_counterfactual_sibling_pair(
    doc_txt: str,
    answer: str,
    rng: random.Random,
) -> Optional[Tuple[str, str, str, str]]:
    """Construct `(doc_neg, ans_neg, lit_a, lit_b)` swapping one shared literal `a -> b`.

    Returns `None` when no unambiguous shared literal appears in both `doc_txt` and `answer`.
    """
    if not doc_txt or not answer:
        return None
    strip_tags_re = re.compile(r"\[/?mem:[^\]]*\]")
    doc_body = strip_tags_re.sub(" ", doc_txt)
    ans_body = strip_tags_re.sub(" ", answer)
    doc_lits = set(_BINDING_LITERAL_RE.findall(doc_body))
    ans_lits = [lit for lit in _BINDING_LITERAL_RE.findall(ans_body) if lit in doc_lits]
    if not ans_lits:
        return None
    # Prefer the longest shared literal so swaps carry high semantic specificity.
    lit_a = max(ans_lits, key=len)
    lit_b = _mutate_sibling_literal(lit_a, rng)
    if not lit_b or lit_b == lit_a:
        return None
    pat = re.compile(rf"(?<![A-Za-z0-9_]){re.escape(lit_a)}(?![A-Za-z0-9_])")
    # Never mutate digits inside [mem:ID] / [/mem:ID] headers or citations.
    def _sub_outside_mem_tags(text: str) -> Tuple[str, int]:
        parts: List[str] = []
        last = 0
        count = 0
        for m in strip_tags_re.finditer(text):
            seg, n = pat.subn(lit_b, text[last : m.start()])
            parts.append(seg)
            parts.append(m.group(0))
            count += n
            last = m.end()
        tail, n = pat.subn(lit_b, text[last:])
        parts.append(tail)
        count += n
        return "".join(parts), count

    doc_neg, n_doc = _sub_outside_mem_tags(doc_txt)
    ans_neg, n_ans = _sub_outside_mem_tags(answer)
    if n_doc == 0 or n_ans == 0 or doc_neg == doc_txt or ans_neg == answer:
        return None
    return doc_neg, ans_neg, lit_a, lit_b


def find_first_divergent_from_token_ids(
    ids_a: Sequence[int],
    ids_b: Sequence[int],
) -> Optional[Tuple[int, int, int]]:
    """Return `(prefix_len, tok_a, tok_b)` at the first token index where `ids_a` and `ids_b` diverge."""
    lim = min(len(ids_a), len(ids_b))
    for i in range(lim):
        a_i = int(ids_a[i])
        b_i = int(ids_b[i])
        if a_i != b_i:
            return i, a_i, b_i
    return None


def find_first_divergent_token_ids(
    tokenizer: Any,
    ans_a: str,
    ans_b: str,
    *,
    eos_token_id: Optional[int] = None,
) -> Optional[Tuple[int, int, int]]:
    """Return `(prefix_len, tok_a, tok_b)` at the first token where `ans_a` and `ans_b` diverge.

    When `eos_token_id` is supplied, appends it to both token sequences before diffing so
    prefix-extension pairs (e.g. concise `y+` + EOS vs verbose `y-` + EOS) return the exact
    `(prefix_len, eos_token_id, continuation_tok)` decision point instead of `None`.
    """
    ids_a = [int(x) for x in tokenizer(ans_a, add_special_tokens=False)["input_ids"]]
    ids_b = [int(x) for x in tokenizer(ans_b, add_special_tokens=False)["input_ids"]]
    if eos_token_id is not None:
        eos_i = int(eos_token_id)
        ids_a.append(eos_i)
        ids_b.append(eos_i)
    return find_first_divergent_from_token_ids(ids_a, ids_b)


def compute_contrastive_binding_loss(
    torch_mod: Any,
    pos_logits_at_div: Any,
    neg_logits_at_div: Any,
    tok_a: int,
    tok_b: int,
    *,
    margin: float = 1.5,
    shuf_logits_at_div: Any = None,
    shuf_weight: float = 0.0,
) -> Tuple[Any, float, float, float]:
    """Contrastive evidence-dependent binding loss over `(K+, K-, optional K^pi)`.

    Define `m(K) = z_a(K) - z_b(K)` at the first divergent token:
        L_bind = softplus(margin - m(K+)) + softplus(margin + m(K-))
                 [+ shuf_weight * softplus(0.5 - (m(K+) - m(K^pi)))]
    Returns `(loss_tensor, m_pos_val, m_neg_val, m_shuf_val)`.
    """
    import torch.nn.functional as F_local

    p = pos_logits_at_div.float()
    n = neg_logits_at_div.float()
    m_pos = p[tok_a] - p[tok_b]
    m_neg = n[tok_a] - n[tok_b]
    loss = F_local.softplus(float(margin) - m_pos) + F_local.softplus(float(margin) + m_neg)
    m_shuf_val = 0.0
    if shuf_logits_at_div is not None and float(shuf_weight) > 0.0:
        s = shuf_logits_at_div.float()
        m_shuf = s[tok_a] - s[tok_b]
        loss = loss + float(shuf_weight) * F_local.softplus(0.5 - (m_pos - m_shuf))
        m_shuf_val = float(m_shuf.detach())
    return loss, float(m_pos.detach()), float(m_neg.detach()), m_shuf_val


def _shuffle_kv_pages_values(pages: Dict[Any, Any], seed: int) -> Dict[Any, Any]:
    """Permute value vectors along the token dimension per layer for K^pi binding control."""
    import torch as _torch

    out: Dict[Any, Any] = {}
    for lid, kv in pages.items():
        if not isinstance(kv, (tuple, list)) or len(kv) != 2:
            out[lid] = kv
            continue
        k, v = kv
        t_len = int(v.shape[2]) if v.ndim == 4 else int(v.shape[1])
        if t_len <= 1:
            out[lid] = (k, v)
            continue
        gen = _torch.Generator(device=v.device)
        gen.manual_seed((int(seed) * 131 + int(lid) * 31) & 0x7FFFFFFF)
        perm = _torch.randperm(t_len, generator=gen, device=v.device)
        v_shuf = v.index_select(2 if v.ndim == 4 else 1, perm)
        out[lid] = (k, v_shuf)
    return out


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


def _resolve_and_sync_checkpoint_base_vo_fingerprint(
    ckpt_dir: Path,
    meta: Mapping[str, Any],
) -> Dict[str, Any]:
    """Resolve and persist the immutable V/O base fingerprint using the actual runtime model.

    Prevents stale `init_adapter/adapter_config.json` `base_model_name_or_path` values (e.g.
    remote HF IDs or paths from another VM) from overwriting `mindfall_base_fingerprint.json`
    with `vo_basis_sha256: null` (`#919`/`#920`).
    """
    from task_arithmetic_global_merge import (
        compute_base_model_vo_fingerprint,
        write_base_fingerprint_file,
    )

    runtime_base = str(meta.get("folded_base_model_dir") or meta.get("model") or "").strip()
    cfg_p = ckpt_dir / "adapter_config.json"
    adp_base = ""
    cfg_obj: Optional[Dict[str, Any]] = None
    if cfg_p.is_file():
        loaded_cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
        if isinstance(loaded_cfg, dict):
            cfg_obj = loaded_cfg
            adp_base = str(loaded_cfg.get("base_model_name_or_path") or "").strip()
    if runtime_base and cfg_obj is not None and adp_base != runtime_base:
        cfg_obj["base_model_name_or_path"] = runtime_base
        cfg_p.write_text(json.dumps(cfg_obj, indent=2) + "\n", encoding="utf-8")

    provided_fp = meta.get("base_vo_fingerprint")
    if isinstance(provided_fp, Mapping) and provided_fp.get("vo_basis_sha256"):
        base_fp = dict(provided_fp)
    else:
        chosen_base = runtime_base
        if (not chosen_base or not Path(chosen_base).is_dir()) and adp_base and Path(adp_base).is_dir():
            chosen_base = adp_base
        elif not chosen_base:
            chosen_base = adp_base
        base_fp = compute_base_model_vo_fingerprint(chosen_base)
    write_base_fingerprint_file(ckpt_dir, base_fp)
    return base_fp


CONCISE_PROSE_LOSS_SOURCES: Tuple[str, ...] = (
    "squad2_prose_qa",
    "bridge2hop_prose_qa",
    "commercial_concise_prose_qa",
    "commercial_bridge2hop_prose_qa",
)


def should_apply_teacher_kl(
    *,
    teacher_kl_weight: float,
    is_abstain_ex: bool,
    skip_abstain: bool = False,
) -> bool:
    """Batch 11 (`#1357`): Gate full-doc `teacher_kl` off on abstention rows when
    `--w20-teacher-kl-skip-abstain` is enabled so noisy full-doc teacher abstention logits are
    never distilled into the student.
    """
    if float(teacher_kl_weight) <= 0.0:
        return False
    if bool(skip_abstain) and bool(is_abstain_ex):
        return False
    return True


def should_exclude_eos_from_teacher_kl(
    *,
    source: str,
    eos_prose_only: bool = False,
) -> bool:
    """Batch 11 (`#1357`): When `--w20-teacher-kl-eos-prose-only` is enabled, strip EOS from
    `teacher_kl` on every row whose `source` is NOT in `CONCISE_PROSE_LOSS_SOURCES`, so concise
    prose rows retain the concise Own-RAG teacher's EOS stop while dialogue and `v4_sft`/`L120`
    rows strip EOS from `teacher_kl`.
    """
    if not bool(eos_prose_only):
        return False
    return str(source or "").strip() not in CONCISE_PROSE_LOSS_SOURCES


def resolve_w20_brier_ins_weight(
    *,
    source: str,
    is_abstain_ex: bool,
    default_ins_weight: float,
    dialogue_ins_weight: Optional[float] = None,
) -> float:
    """Batch 11 (`#1357`): Resolve per-row abstention Brier class multiplier.

    Returns `1.0` for positive rows (`not is_abstain_ex`), `dialogue_ins_weight` for
    `source == "commercial_multisession_dialogue_abs"` when set, and `default_ins_weight` for all
    other abstention rows.
    """
    if not bool(is_abstain_ex):
        return 1.0
    if (
        dialogue_ins_weight is not None
        and str(source or "").strip() == "commercial_multisession_dialogue_abs"
    ):
        return float(dialogue_ins_weight)
    return float(default_ins_weight)
_PURE_NUMERAL_OR_BRACKET_RE = re.compile(r"^\[?\d[\d,\s\]]*\]?$")
_COMPOUND_PUNCT_CHARS: Tuple[str, ...] = (",", ";", "[", "]")
_MLP_LORA_PROJ_NAMES: Tuple[str, ...] = ("gate_proj", "up_proj", "down_proj")


def is_compound_or_multisymbol_answer_body(
    answer_text: str,
    copied_symbols: Sequence[str] = (),
) -> bool:
    """Batch 9 (`#1138`): True when post-citation answer body contains compound/list punctuation
    (`,`, `;`, `[`, `]`) OR >= 2 distinct copied symbols, so `direct_eos` does not truncate
    multi-element lists (e.g. `code_01` `[4, 16]`) or multi-symbol `L120` answers.
    """
    body = _LEADING_MEM_CITES_STRIP_RE.sub("", str(answer_text or "")).strip()
    if not body:
        return False
    if any(ch in body for ch in _COMPOUND_PUNCT_CHARS):
        return True
    return len({str(s) for s in (copied_symbols or ()) if str(s)}) >= 2


def is_pure_numeral_or_bracket_body(answer_text: str) -> bool:
    """Batch 9 (`#1138`): True when post-citation answer body is purely numeric/bracketed
    (matching `^\\[?\\d[\\d,\\s\\]]*\\]?$`), guarding `onset_ce` from reinforcing `digit -> ]`.
    """
    body = _LEADING_MEM_CITES_STRIP_RE.sub("", str(answer_text or "")).strip()
    if not body:
        return False
    return bool(_PURE_NUMERAL_OR_BRACKET_RE.fullmatch(body))


def should_apply_short_qa_eos(
    *,
    short_qa_eos_weight: float,
    has_doc: bool,
    is_abstain_ex: bool,
    gold_words: int,
    max_body_words: int = 20,
    source: str = "",
    prose_only: bool = False,
    skip_compound: bool = False,
    answer_text: str = "",
    copied_symbols: Sequence[str] = (),
) -> bool:
    """Batch 10 (`#1189`/`#1190` P1): Gate `--short-qa-eos-weight` by `--w20-concise-losses-prose-only`
    and `--w20-direct-eos-skip-compound` so re-enabling it never truncates multi-session answers.
    """
    if float(short_qa_eos_weight) <= 0.0 or not has_doc or is_abstain_ex:
        return False
    if not (1 <= int(gold_words) <= max(1, int(max_body_words))):
        return False
    if bool(prose_only) and str(source or "").strip() not in CONCISE_PROSE_LOSS_SOURCES:
        return False
    if bool(skip_compound) and is_compound_or_multisymbol_answer_body(answer_text, copied_symbols):
        return False
    return True


def should_apply_w20_direct_eos(
    *,
    w20_direct_eos_margin_weight: float,
    has_doc: bool,
    is_abstain_ex: bool,
    gold_words: int,
    max_body_words: int = 20,
    source: str = "",
    prose_only: bool = False,
    skip_compound: bool = False,
    answer_text: str = "",
    copied_symbols: Sequence[str] = (),
) -> bool:
    """Batch 9 (`#1138`) eligibility gate for `--w20-direct-eos-margin-weight`."""
    if float(w20_direct_eos_margin_weight) <= 0.0 or not has_doc or is_abstain_ex:
        return False
    if not (1 <= int(gold_words) <= max(1, int(max_body_words))):
        return False
    if bool(prose_only) and str(source or "").strip() not in CONCISE_PROSE_LOSS_SOURCES:
        return False
    if bool(skip_compound) and is_compound_or_multisymbol_answer_body(answer_text, copied_symbols):
        return False
    return True


def should_apply_w20_onset_ce(
    *,
    w20_first_factual_onset_ce_weight: float,
    has_doc: bool,
    is_abstain_ex: bool,
    has_pre_reorder_doc: bool,
    source: str = "",
    prose_only: bool = False,
    skip_compound: bool = False,
    answer_text: str = "",
) -> bool:
    """Batch 9 (`#1138`) eligibility gate for `--w20-first-factual-onset-ce-weight`."""
    if (
        float(w20_first_factual_onset_ce_weight) <= 0.0
        or not has_doc
        or is_abstain_ex
        or not has_pre_reorder_doc
    ):
        return False
    if bool(prose_only) and str(source or "").strip() not in CONCISE_PROSE_LOSS_SOURCES:
        return False
    if (bool(prose_only) or bool(skip_compound)) and is_pure_numeral_or_bracket_body(answer_text):
        return False
    return True


def should_apply_long_ans_anti_eos(
    *,
    long_ans_anti_eos_weight: float,
    has_doc: bool,
    is_abstain_ex: bool,
    gold_words: int,
    min_words: int = 200,
) -> bool:
    """Batch 9 (`#1138`) eligibility gate closing the `21–199w` anti-EOS hole."""
    if float(long_ans_anti_eos_weight) <= 0.0 or not has_doc or is_abstain_ex:
        return False
    return int(gold_words) >= max(1, int(min_words))


def validate_merge_init_global_only_args(
    *,
    merge_init_before_global_only: bool,
    global_only_lora: bool,
    init_adapter: str,
    teacher_adapter: str = "",
    p10b_distill_active: bool = False,
    p10b_distill_teacher: str = "auto",
    plain_anchor_weight: float = 0.0,
    plain_anchor_teacher: str = "auto",
    empty_or_irrel_anchor_active: bool = False,
    empty_anchor_base_teacher: bool = False,
) -> bool:
    """Validate `--merge-init-adapter-before-global-only` (`#1138`) fail-closed.

    Returns True when `init_adapter` should be merged in-memory into `base_model` before
    attaching fresh `--global-only-lora`. Fails closed if:
      - `--global-only-lora` or `--init-adapter` is missing, OR
      - a distinct `--teacher-adapter` path is passed (which would double-stack on top of the
        already-merged `init_adapter` weights; omit `--teacher-adapter` or pass the identical
        `--init-adapter` path to anchor `same_path_rag_kl` / `teacher_kl` cleanly via `disable_adapter()`), OR
      - any teacher option explicitly requests unmerged stock `"base"` (which is no longer
        separately resident once `--init-adapter` is merged into `base_model` in-memory).
    """
    if not bool(merge_init_before_global_only):
        return False
    init_s = str(init_adapter or "").strip()
    if not bool(global_only_lora):
        raise ValueError("--merge-init-adapter-before-global-only requires --global-only-lora")
    if not init_s:
        raise ValueError("--merge-init-adapter-before-global-only requires --init-adapter")
    teach_s = str(teacher_adapter or "").strip()
    if teach_s:
        try:
            same_path = Path(teach_s).resolve() == Path(init_s).resolve()
        except Exception:
            same_path = teach_s == init_s
        if not same_path:
            raise ValueError(
                "--merge-init-adapter-before-global-only merges --init-adapter into base_model in-memory; "
                f"a distinct --teacher-adapter ({teach_s!r} != {init_s!r}) would stack onto merged weights. "
                "Omit --teacher-adapter (or pass the same path as --init-adapter) to anchor teacher KL / "
                "same_path_rag_kl to the merged init adapter via disable_adapter()."
            )
    if bool(p10b_distill_active) and str(p10b_distill_teacher or "auto").strip() == "base":
        raise ValueError(
            "--p10b-distill-teacher base is incompatible with --merge-init-adapter-before-global-only "
            "because --init-adapter is merged into base_model in-memory (use auto, adapter, or self)"
        )
    if float(plain_anchor_weight or 0.0) > 0.0 and str(plain_anchor_teacher or "auto").strip() == "base":
        raise ValueError(
            "--plain-anchor-teacher base is incompatible with --merge-init-adapter-before-global-only "
            "because --init-adapter is merged into base_model in-memory (use auto or adapter)"
        )
    if bool(empty_or_irrel_anchor_active) and bool(empty_anchor_base_teacher):
        raise ValueError(
            "--empty-anchor-base-teacher is incompatible with --merge-init-adapter-before-global-only "
            "because --init-adapter is merged into base_model in-memory"
        )
    return True


def _freeze_mlp_lora_params(peft_model: Any) -> int:
    """Set `requires_grad=False` on all MLP LoRA parameters (`gate_proj`/`up_proj`/`down_proj`)."""
    frozen = 0
    for pname, param in peft_model.named_parameters():
        if param.requires_grad and any(f".{m}." in pname for m in _MLP_LORA_PROJ_NAMES):
            param.requires_grad_(False)
            frozen += 1
    return frozen


def strip_mlp_modules_from_lora_targets(target_modules: Any) -> Any:
    """Batch 9 (`#1138`): Strip `gate_proj`/`up_proj`/`down_proj` from PEFT `target_modules`
    (list or regex string) for `--freeze-mlp-lora`. Fails closed if empty or if MLP names remain.
    """
    if isinstance(target_modules, list):
        kept = [
            m
            for m in target_modules
            if not any(
                m == mlp or str(m).endswith(f".{mlp}") for mlp in _MLP_LORA_PROJ_NAMES
            )
        ]
        if not kept:
            raise ValueError("--freeze-mlp-lora left zero LoRA target modules")
        return kept
    if isinstance(target_modules, str):
        updated = target_modules
        for mlp in _MLP_LORA_PROJ_NAMES:
            updated = re.sub(rf"\|{mlp}\b", "", updated)
            updated = re.sub(rf"\b{mlp}\|", "", updated)
            updated = re.sub(rf"\b{mlp}\b", "", updated)
        if not updated or any(mlp in updated for mlp in _MLP_LORA_PROJ_NAMES) or "()" in updated:
            raise ValueError(
                f"--freeze-mlp-lora could not cleanly strip MLP modules from target_modules={target_modules!r}"
            )
        return updated
    raise ValueError(f"--freeze-mlp-lora unsupported target_modules type: {type(target_modules).__name__}")


def _save_adapter_checkpoint(
    peft_model: Any,
    tokenizer: Any,
    ckpt_dir: Path,
    meta: Dict[str, Any],
    summary_path: Path,
    *,
    compose_merged_init_adapter_dir: Optional[Path] = None,
    compose_global_layers: Optional[Sequence[int]] = None,
) -> Dict[str, Any]:
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    compose_report: Optional[Dict[str, Any]] = None
    if compose_merged_init_adapter_dir is not None:
        import shutil
        from task_arithmetic_global_merge import merge_global_task_arithmetic_dirs

        delta_dir = ckpt_dir / "_global_only_delta_tmp"
        if delta_dir.exists():
            shutil.rmtree(delta_dir)
        delta_dir.mkdir(parents=True, exist_ok=True)
        try:
            try:
                peft_model.save_pretrained(str(delta_dir), selected_adapters=["default"])
            except TypeError:
                peft_model.save_pretrained(str(delta_dir))
            try:
                _resolve_and_sync_checkpoint_base_vo_fingerprint(delta_dir, meta)
            except Exception:
                pass
            if not compose_global_layers:
                raise ValueError("compose_global_layers must be non-empty when composing merged init adapter")
            compose_report = merge_global_task_arithmetic_dirs(
                clean_adapter_dir=Path(compose_merged_init_adapter_dir),
                cand_adapter_dir=delta_dir,
                output_dir=ckpt_dir,
                alpha=1.0,
                global_layers=compose_global_layers,
                mode="exact",
                residual=True,
                allow_mismatched_base=False,
            )
        finally:
            if delta_dir.exists():
                shutil.rmtree(delta_dir)
        if tokenizer is not None and hasattr(tokenizer, "save_pretrained"):
            tokenizer.save_pretrained(str(ckpt_dir))
        try:
            _resolve_and_sync_checkpoint_base_vo_fingerprint(ckpt_dir, meta)
        except Exception:
            pass
    else:
        try:
            peft_model.save_pretrained(str(ckpt_dir), selected_adapters=["default"])
        except TypeError:
            peft_model.save_pretrained(str(ckpt_dir))
        if tokenizer is not None and hasattr(tokenizer, "save_pretrained"):
            tokenizer.save_pretrained(str(ckpt_dir))
        # P1-3 (#781/#783) + #919/#920: Always sync adapter_config.json & persist immutable V/O base
        # fingerprint from the actual runtime model BEFORE hashing config_sha256.
        try:
            _resolve_and_sync_checkpoint_base_vo_fingerprint(ckpt_dir, meta)
        except Exception:
            pass
    _ap, weights_sha, cfg_sha = validate_and_hash_adapter_dir(str(ckpt_dir))
    summary = {
        **meta,
        "adapter_dir": str(ckpt_dir),
        "weights_sha256": weights_sha,
        "config_sha256": cfg_sha,
    }
    if compose_report is not None:
        summary["merged_init_compose_report"] = compose_report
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
        loss, _kl_val = _compute_weighted_ce_loss_with_offsets(
            torch,
            out.logits,
            qa_ids,
            "8443",
            [(0, 4)],
            len(q_ids),
            ["8443"],
            2.5,
        )
        assert loss is not None and math.isfinite(float(loss.detach()))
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

    text_rag_only = bool(getattr(args, "text_rag_only", False))
    text_rag_mix_ratio = float(
        0.0
        if getattr(args, "text_rag_mix_ratio", None) is None
        else args.text_rag_mix_ratio
    )
    require_document_memory = bool(getattr(args, "require_document_memory", False))
    grad_accum_pre = int(getattr(args, "grad_accum_steps", 16))
    fill_grad_accum_pre = bool(getattr(args, "fill_grad_accum", False))
    validate_text_rag_mix_args(
        text_rag_mix_ratio,
        text_rag_only=text_rag_only,
        grad_accum_steps=grad_accum_pre,
        fill_grad_accum=fill_grad_accum_pre,
    )

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    dtype = torch.bfloat16 if (args.bf16 and device.type == "cuda") else torch.float32

    sft_paths = [Path(p) for p in args.train_data]
    cf_train = Path(args.cf_train_data) if args.cf_train_data else None
    cf_bank = Path(args.cf_bank_data) if args.cf_bank_data else None
    concise_answer_targets = bool(getattr(args, "concise_answer_targets", False))
    concise_target_upsample = int(getattr(args, "concise_target_upsample", 1) or 1)
    extra_sft_paths = [Path(p) for p in (getattr(args, "extra_sft_jsonl", None) or []) if str(p).strip()]
    extra_sft_upsample = int(getattr(args, "extra_sft_upsample", 1) or 1)
    odd_rank_upsample = int(getattr(args, "odd_rank_upsample", 1) or 1)
    w20_abstain_tok2_w_pre = float(
        0.0
        if getattr(args, "w20_abstain_token2_margin_weight", None) is None
        else args.w20_abstain_token2_margin_weight
    )
    canonicalize_abstain_targets = bool(getattr(args, "canonicalize_abstain_targets", False)) or (
        w20_abstain_tok2_w_pre > 0.0
    )
    nearmiss_prose_qa_paths = [
        Path(p) for p in (getattr(args, "nearmiss_prose_qa_jsonl", None) or []) if str(p).strip()
    ]
    nm_frac_raw = getattr(args, "nearmiss_prose_qa_batch_fraction", None)
    if nm_frac_raw is None:
        nearmiss_batch_fraction = 0.35 if nearmiss_prose_qa_paths else 0.0
    else:
        nearmiss_batch_fraction = float(nm_frac_raw)
    if not math.isfinite(nearmiss_batch_fraction) or nearmiss_batch_fraction < 0.0 or nearmiss_batch_fraction > 1.0:
        raise ValueError(
            f"--nearmiss-prose-qa-batch-fraction must be in [0.0, 1.0] (got {nm_frac_raw!r})"
        )
    sft_build_stats: Dict[str, int] = {}
    examples = (
        build_mongrel_kv_sft_examples(
            sft_paths=sft_paths,
            cf_train_path=cf_train,
            cf_bank_path=cf_bank,
            cf_mix_ratio=args.cf_mix_ratio,
            max_examples=args.max_examples,
            seed=args.seed,
            concise_answer_targets=concise_answer_targets,
            concise_target_upsample=concise_target_upsample,
            extra_sft_paths=extra_sft_paths or None,
            extra_sft_upsample=extra_sft_upsample,
            odd_rank_upsample=odd_rank_upsample,
            canonicalize_abstain_targets=canonicalize_abstain_targets,
            stats_out=sft_build_stats,
        )
        if (sft_paths or extra_sft_paths or cf_train is not None)
        else []
    )
    nearmiss_examples_raw: List[Dict[str, Any]] = []
    nearmiss_canon_applied = 0
    for np_path in nearmiss_prose_qa_paths:
        assert_disjoint_stage1_nearmiss_source(path_str=str(np_path))
        if not np_path.is_file():
            raise FileNotFoundError(f"--nearmiss-prose-qa-jsonl file does not exist: {np_path}")
        file_rows = 0
        for lineno, row in enumerate(iter_jsonl(np_path), start=1):
            assert_disjoint_stage1_nearmiss_source(row=row, context=f"{np_path}:{lineno}")
            ex_nm = _extract_from_sft_row(row)
            if ex_nm is not None:
                file_rows += 1
                ex_nm.setdefault("source_file", np_path.stem)
                if canonicalize_abstain_target_if_needed(
                    ex_nm, canonicalize_abstain_targets=canonicalize_abstain_targets
                ):
                    nearmiss_canon_applied += 1
                if concise_answer_targets:
                    new_ans, changed = canonicalize_concise_answer_target(ex_nm["answer"])
                    if changed:
                        ex_nm["answer"] = new_ans
                nearmiss_examples_raw.append(ex_nm)
        if file_rows == 0:
            raise ValueError(f"--nearmiss-prose-qa-jsonl yielded zero usable rows: {np_path}")
    nearmiss_examples = build_stratified_nearmiss_prose_qa_pool(
        nearmiss_examples_raw, rng=random.Random(int(args.seed) + 131)
    )
    nearmiss_rows_loaded = len(nearmiss_examples)
    if nearmiss_examples and nearmiss_batch_fraction == 0.0:
        print(
            f"[mkv-lora] WARNING: --nearmiss-prose-qa-batch-fraction=0.0 with --nearmiss-prose-qa-jsonl "
            f"merges {len(nearmiss_examples)} rows into base examples (proportional sampling; omit "
            "--nearmiss-prose-qa-jsonl to disable).",
            flush=True,
        )
        examples.extend(nearmiss_examples)
        random.Random(int(args.seed) + 137).shuffle(examples)
        nearmiss_examples = []
    concise_targets_applied = int(sft_build_stats.get("concise_targets_applied", 0))
    abstain_targets_canonicalized = (
        int(sft_build_stats.get("abstain_targets_canonicalized", 0)) + nearmiss_canon_applied
    )
    extra_sft_rows_loaded = int(sft_build_stats.get("extra_sft_rows_loaded", 0))
    extra_sft_rows_used = int(sft_build_stats.get("extra_sft_rows_used", 0))
    if not examples and not nearmiss_examples:
        raise RuntimeError("No valid training examples extracted for MongrelKV LoRA SFT.")

    # Step 2 (`#1432` / `#1465` P0-1): Stage 1 exact joint pre-loop post-mix abstention cap.
    raw_max_abstain_frac = getattr(args, "max_abstain_frac", None)
    max_abstain_frac_val: Optional[float] = (
        None if raw_max_abstain_frac is None else float(raw_max_abstain_frac)
    )
    examples, nearmiss_examples, abstain_cap_stats = cap_post_mix_abstain_pools(
        examples,
        nearmiss_examples,
        max_abstain_frac_val,
        seed=int(args.seed) + 193,
    )
    validate_examples_require_document_memory(
        examples,
        nearmiss_examples,
        require_document_memory=require_document_memory,
    )
    data_file_sha256 = _compute_input_data_hashes(
        sft_paths=sft_paths,
        cf_train=cf_train,
        cf_bank=cf_bank,
        extra_sft_paths=extra_sft_paths,
        nearmiss_prose_qa_paths=nearmiss_prose_qa_paths,
    )
    if max_abstain_frac_val is not None:
        if nearmiss_examples:
            nearmiss_examples = build_stratified_nearmiss_prose_qa_pool(
                nearmiss_examples, rng=random.Random(int(args.seed) + 199)
            )
        print(
            f"[mkv-lora] Pre-loop --max-abstain-frac={max_abstain_frac_val}: "
            f"abstain {abstain_cap_stats['pre_cap_abstain']}/{abstain_cap_stats['pre_cap_total']} -> "
            f"{abstain_cap_stats['post_cap_abstain']}/{abstain_cap_stats['post_cap_total']} "
            f"(dropped={abstain_cap_stats['dropped_abstain']})",
            flush=True,
        )
    print(
        f"[mkv-lora] Loaded {len(examples)} base examples | nearmiss_prose_qa={nearmiss_rows_loaded} "
        f"(batch_frac={nearmiss_batch_fraction:.2f}) | scope={args.scope} layers={scope_layers}"
        + (
            f" | concise_targets_applied={concise_targets_applied} (upsample={concise_target_upsample}x)"
            if concise_answer_targets
            else ""
        )
        + (
            f" | abstain_targets_canonicalized={abstain_targets_canonicalized}"
            if canonicalize_abstain_targets
            else ""
        )
        + (
            f" | extra_sft_loaded={extra_sft_rows_loaded} used={extra_sft_rows_used} ({extra_sft_upsample}x)"
            if extra_sft_paths
            else ""
        )
    )

    tokenizer = AutoTokenizer.from_pretrained(args.model, use_fast=True)
    if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
        tokenizer.pad_token = tokenizer.eos_token

    # Match P5.7/P5.8 conditional-generation loader; default auto -> sdpa (avoids transformers 5.27.1 eager cache drift).
    attn_impl = resolve_hf_attn_implementation(
        getattr(args, "attn_implementation", "auto"),
        needs_output_attentions=False,
    )
    from transformers import AutoConfig
    cfg = AutoConfig.from_pretrained(args.model)
    arch_list = getattr(cfg, "architectures", None) or []
    if any("ConditionalGeneration" in a for a in arch_list):
        from transformers import AutoModelForImageTextToText

        mm_attn_kw = hf_from_pretrained_attn_kwargs(
            getattr(args, "attn_implementation", "auto"),
            needs_output_attentions=False,
            is_multimodal_conditional_gen=True,
        )
        base_model = AutoModelForImageTextToText.from_pretrained(
            args.model, dtype=dtype, **mm_attn_kw
        ).to(device)
    else:
        base_model = AutoModelForCausalLM.from_pretrained(
            args.model, dtype=dtype, attn_implementation=attn_impl
        ).to(device)
    base_model.config.use_cache = False

    # Opt-in Pre-QAT pure-orthogonal OSCAR R_V fold (4-way panel convergence; must run on unadapted/merged base BEFORE LoRA).
    pre_qat_oscar_rv = bool(getattr(args, "pre_qat_oscar_rv", False))
    pre_qat_oscar_rv_min_cos = float(
        0.9995
        if getattr(args, "pre_qat_oscar_rv_min_cos", None) is None
        else args.pre_qat_oscar_rv_min_cos
    )
    pre_qat_oscar_rv_calib_docs = int(
        16
        if getattr(args, "pre_qat_oscar_rv_calib_docs", None) is None
        else args.pre_qat_oscar_rv_calib_docs
    )
    pre_qat_oscar_rv_strict = bool(getattr(args, "pre_qat_oscar_rv_strict", False))
    pre_qat_oscar_rk = bool(getattr(args, "pre_qat_oscar_rk", False))
    pre_qat_oscar_rk_min_cos = float(
        0.9995
        if getattr(args, "pre_qat_oscar_rk_min_cos", None) is None
        else args.pre_qat_oscar_rk_min_cos
    )
    pre_qat_oscar_rk_calib_docs = int(
        16
        if getattr(args, "pre_qat_oscar_rk_calib_docs", None) is None
        else args.pre_qat_oscar_rk_calib_docs
    )
    pre_qat_oscar_rk_opt_steps = int(
        0
        if getattr(args, "pre_qat_oscar_rk_opt_steps", None) is None
        else args.pre_qat_oscar_rk_opt_steps
    )
    pre_qat_oscar_rk_strict = bool(getattr(args, "pre_qat_oscar_rk_strict", False))
    pre_qat_oscar_rv_report: Optional[Dict[str, Any]] = None
    pre_qat_oscar_rk_report: Optional[Dict[str, Any]] = None
    folded_base_vo_fingerprint: Optional[Dict[str, Any]] = None
    folded_base_model_dir: Optional[str] = None
    if pre_qat_oscar_rv or pre_qat_oscar_rk:
        if getattr(args, "init_adapter", "") or getattr(args, "teacher_adapter", ""):
            raise ValueError(
                "--pre-qat-oscar-rv / --pre-qat-oscar-rk cannot be combined with --init-adapter or --teacher-adapter "
                "(rotating base_model in-place creates a Q/K/V/O basis mismatch with unrotated adapters); "
                "merge your clean adapter and fold OSCAR into base_model first, then omit pre-QAT fold flags"
            )
        if pre_qat_oscar_rv:
            if not math.isfinite(pre_qat_oscar_rv_min_cos) or not (0.9 <= pre_qat_oscar_rv_min_cos <= 1.0):
                raise ValueError(
                    f"--pre-qat-oscar-rv-min-cos must be finite in [0.9, 1.0] (got {pre_qat_oscar_rv_min_cos!r})"
                )
            if pre_qat_oscar_rv_calib_docs < 1:
                raise ValueError(
                    f"--pre-qat-oscar-rv-calib-docs must be >= 1 (got {pre_qat_oscar_rv_calib_docs!r})"
                )
        if pre_qat_oscar_rk:
            if not math.isfinite(pre_qat_oscar_rk_min_cos) or not (0.9 <= pre_qat_oscar_rk_min_cos <= 1.0):
                raise ValueError(
                    f"--pre-qat-oscar-rk-min-cos must be finite in [0.9, 1.0] (got {pre_qat_oscar_rk_min_cos!r})"
                )
            if pre_qat_oscar_rk_calib_docs < 1:
                raise ValueError(
                    f"--pre-qat-oscar-rk-calib-docs must be >= 1 (got {pre_qat_oscar_rk_calib_docs!r})"
                )
            if pre_qat_oscar_rk_opt_steps < 0:
                raise ValueError(
                    f"--pre-qat-oscar-rk-opt-steps must be >= 0 (got {pre_qat_oscar_rk_opt_steps!r})"
                )
        need_calib = max(
            pre_qat_oscar_rv_calib_docs if pre_qat_oscar_rv else 0,
            pre_qat_oscar_rk_calib_docs if pre_qat_oscar_rk else 0,
        )
        base_layers_pre = _find_decoder_layers(base_model)
        oscar_ctrl = MongrelKvController(
            layers=base_layers_pre,
            apply_rotary_fn=mg4.apply_rotary_pos_emb,
            attention_fn=mg4.eager_attention_forward,
            sliding_window=512,
        )
        oscar_calib_ids: List[List[int]] = []
        for ex_cal in (examples if examples else nearmiss_examples):
            if len(oscar_calib_ids) >= need_calib:
                break
            if not ex_cal.get("doc_txt") or _is_cf_or_abstention_example(ex_cal):
                continue
            packed_cal = _pack_doc_txt_safely(
                tokenizer,
                ex_cal["doc_txt"],
                min(int(args.max_doc_tokens), 1024),
                answer=ex_cal.get("answer", ""),
                normalize_headers=bool(getattr(args, "normalize_train_mem_headers", False)),
            )
            if not packed_cal:
                continue
            try:
                c_d_ids, _ = build_paired_chat_token_ids(tokenizer, packed_cal, ex_cal["question"])
            except Exception:
                continue
            if c_d_ids:
                oscar_calib_ids.append(c_d_ids)
        probe_q_pre = tokenizer(
            _build_question_prompt("What is the port of service alpha?"), return_tensors="pt"
        ).input_ids.to(device)
        oscar_ctrl.install()
        try:
            if pre_qat_oscar_rv:
                pre_qat_oscar_rv_report = apply_pre_qat_pure_orthogonal_oscar_rv_gate(
                    torch,
                    base_model,
                    base_layers_pre,
                    oscar_ctrl,
                    oscar_calib_ids[:pre_qat_oscar_rv_calib_docs],
                    probe_q_pre,
                    scope_layers,
                    device,
                    min_cos=pre_qat_oscar_rv_min_cos,
                    strict=pre_qat_oscar_rv_strict,
                )
            if pre_qat_oscar_rk:
                pre_qat_oscar_rk_report = apply_pre_qat_exact_nope_rk_gate(
                    torch,
                    base_model,
                    base_layers_pre,
                    oscar_ctrl,
                    oscar_calib_ids[:pre_qat_oscar_rk_calib_docs],
                    probe_q_pre,
                    scope_layers,
                    device,
                    min_cos=pre_qat_oscar_rk_min_cos,
                    strict=pre_qat_oscar_rk_strict,
                    n_opt_steps=pre_qat_oscar_rk_opt_steps,
                )
        finally:
            oscar_ctrl.uninstall()

        rv_ok = bool(pre_qat_oscar_rv_report and pre_qat_oscar_rv_report.get("applied"))
        rk_ok = bool(pre_qat_oscar_rk_report and pre_qat_oscar_rk_report.get("applied"))
        if rv_ok or rk_ok:
            # Persist the combined folded base model BEFORE LoRA attachment and update base_model.name_or_path!
            folded_dir = Path(args.output_dir) / "folded_base_model"
            folded_dir.mkdir(parents=True, exist_ok=True)
            base_model.save_pretrained(str(folded_dir))
            tokenizer.save_pretrained(str(folded_dir))
            folded_base_model_dir = str(folded_dir)
            base_model.name_or_path = folded_base_model_dir
            if hasattr(base_model, "config") and hasattr(base_model.config, "_name_or_path"):
                base_model.config._name_or_path = folded_base_model_dir
            if rv_ok and pre_qat_oscar_rv_report is not None:
                pre_qat_oscar_rv_report["folded_base_model_dir"] = folded_base_model_dir
            if rk_ok and pre_qat_oscar_rk_report is not None:
                pre_qat_oscar_rk_report["folded_base_model_dir"] = folded_base_model_dir
            try:
                from task_arithmetic_global_merge import (
                    compute_base_model_vo_fingerprint,
                    write_base_fingerprint_file,
                )

                rot_kind = "oscar_rk_rv" if (rv_ok and rk_ok) else ("oscar_rk" if rk_ok else "oscar_rv")
                rot_payload = {
                    "rv": (pre_qat_oscar_rv_report.get("layers") if rv_ok and pre_qat_oscar_rv_report else {}),
                    "rk": (pre_qat_oscar_rk_report.get("layers") if rk_ok and pre_qat_oscar_rk_report else {}),
                }
                rot_sha = hashlib.sha256(json.dumps(rot_payload, sort_keys=True).encode("utf-8")).hexdigest()
                rot_layers = sorted(
                    {int(k) for k in rot_payload["rv"].keys()} | {int(k) for k in rot_payload["rk"].keys()}
                )
                folded_base_vo_fingerprint = compute_base_model_vo_fingerprint(
                    folded_base_model_dir,
                    is_oscar_rv_folded=True,
                    rotation_kind=rot_kind,
                    rotation_layers=rot_layers,
                    rotation_sha256=rot_sha,
                )
                write_base_fingerprint_file(folded_dir, folded_base_vo_fingerprint)
                if rv_ok and pre_qat_oscar_rv_report is not None:
                    pre_qat_oscar_rv_report["base_vo_fingerprint"] = folded_base_vo_fingerprint
                if rk_ok and pre_qat_oscar_rk_report is not None:
                    pre_qat_oscar_rk_report["base_vo_fingerprint"] = folded_base_vo_fingerprint
            except Exception:
                pass
        if pre_qat_oscar_rv_report is not None:
            print(
                f"[mkv-lora] Pre-QAT pure-orthogonal OSCAR R_V gate: applied={pre_qat_oscar_rv_report['applied']} "
                f"min_cos={pre_qat_oscar_rv_report['measured_min_cos']} (thresh={pre_qat_oscar_rv_min_cos}) "
                f"top1={pre_qat_oscar_rv_report['all_top1_match']} layers={list(pre_qat_oscar_rv_report['layers'].keys())}"
                + (f" saved_base={folded_base_model_dir}" if folded_base_model_dir else ""),
                flush=True,
            )
        if pre_qat_oscar_rk_report is not None:
            print(
                f"[mkv-lora] Pre-QAT exact NoPE OSCAR R_K gate: applied={pre_qat_oscar_rk_report['applied']} "
                f"min_cos={pre_qat_oscar_rk_report['measured_min_cos']} (thresh={pre_qat_oscar_rk_min_cos}) "
                f"top1={pre_qat_oscar_rk_report['all_top1_match']} layers={list(pre_qat_oscar_rk_report['layers'].keys())}"
                + (f" saved_base={folded_base_model_dir}" if folded_base_model_dir else ""),
                flush=True,
            )

    # Language-only LoRA targeting (or warm-start / in-memory merge from --init-adapter).
    global_only_lora = bool(getattr(args, "global_only_lora", False))
    include_shared_readout_layers = bool(getattr(args, "include_shared_readout_layers", False))
    merge_init_before_global_only = bool(getattr(args, "merge_init_adapter_before_global_only", False))
    freeze_mlp_lora = bool(getattr(args, "freeze_mlp_lora", False))
    effective_base_model_ref = str(folded_base_model_dir or args.model or "").strip()
    if folded_base_vo_fingerprint is None and effective_base_model_ref:
        from task_arithmetic_global_merge import compute_base_model_vo_fingerprint

        folded_base_vo_fingerprint = compute_base_model_vo_fingerprint(effective_base_model_ref)
    do_merge_init = validate_merge_init_global_only_args(
        merge_init_before_global_only=merge_init_before_global_only,
        global_only_lora=global_only_lora,
        init_adapter=str(getattr(args, "init_adapter", "") or ""),
        teacher_adapter=str(getattr(args, "teacher_adapter", "") or ""),
    )
    init_adapter_meta: Dict[str, Any] = {}
    merged_init_adapter_path: Optional[Path] = None
    if getattr(args, "init_adapter", ""):
        from peft import PeftModel
        from approach2_p57_dual_channel import validate_and_hash_adapter_dir
        from task_arithmetic_global_merge import verify_adapter_base_compatibility

        ap, w_sha, c_sha = validate_and_hash_adapter_dir(args.init_adapter)
        if global_only_lora and not do_merge_init:
            raise ValueError(
                "--global-only-lora cannot be combined with --init-adapter unless "
                "--merge-init-adapter-before-global-only is passed (or merge your clean adapter into base_model first)"
            )
        if do_merge_init:
            verify_adapter_base_compatibility(effective_base_model_ref, ap)
            print(
                f"[mkv-lora] Merging --init-adapter {ap} (weights_sha256={w_sha[:12]}...) "
                "in-memory into base_model (zero 16 GB disk copy!) before attaching fresh --global-only-lora",
                flush=True,
            )
            base_model = PeftModel.from_pretrained(base_model, str(ap), is_trainable=False).merge_and_unload()
            base_layers_gl = _find_decoder_layers(base_model)
            target_modules = resolve_global_only_lora_target_regex(
                base_model,
                base_layers_gl,
                scope_layers,
                include_shared_readout_layers=include_shared_readout_layers,
            )
            print(f"[mkv-lora] Global-only LoRA target regex: {target_modules}", flush=True)
            lora_cfg = LoraConfig(
                r=args.lora_r,
                lora_alpha=args.lora_alpha,
                lora_dropout=args.lora_dropout,
                bias="none",
                task_type="CAUSAL_LM",
                target_modules=target_modules,
            )
            peft_model = get_peft_model(base_model, lora_cfg)
            merged_init_adapter_path = ap
            init_adapter_meta = {
                "init_adapter": str(ap),
                "init_adapter_merged_into_base": True,
                "init_adapter_weights_sha256": w_sha,
                "init_adapter_config_sha256": c_sha,
            }
        else:
            print(f"[mkv-lora] Warm-starting trainable LoRA from {ap} (weights_sha256={w_sha[:12]}...)")
            peft_model = PeftModel.from_pretrained(base_model, str(ap), is_trainable=True)
            if freeze_mlp_lora:
                frozen_mlp_n = _freeze_mlp_lora_params(peft_model)
                print(f"[mkv-lora] --freeze-mlp-lora froze {frozen_mlp_n} MLP LoRA tensors", flush=True)
            init_adapter_meta = {
                "init_adapter": str(ap),
                "init_adapter_weights_sha256": w_sha,
                "init_adapter_config_sha256": c_sha,
            }
    else:
        if global_only_lora:
            base_layers_gl = _find_decoder_layers(base_model)
            target_modules = resolve_global_only_lora_target_regex(
                base_model,
                base_layers_gl,
                scope_layers,
                include_shared_readout_layers=include_shared_readout_layers,
            )
            print(f"[mkv-lora] Global-only LoRA target regex: {target_modules}", flush=True)
        else:
            target_modules = resolve_lora_target_modules(base_model, MODEL_PRESETS["nemotron-bolt-e4b"])
            if freeze_mlp_lora:
                target_modules = strip_mlp_modules_from_lora_targets(target_modules)
                print(f"[mkv-lora] --freeze-mlp-lora target_modules: {target_modules}", flush=True)
        lora_cfg = LoraConfig(
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=target_modules,
        )
        peft_model = get_peft_model(base_model, lora_cfg)
    if effective_base_model_ref and hasattr(peft_model, "peft_config") and "default" in peft_model.peft_config:
        peft_model.peft_config["default"].base_model_name_or_path = effective_base_model_ref
    peft_model.print_trainable_parameters()

    q_bits_pool = _parse_quantize_kv_bits(getattr(args, "quantize_kv_bits", "8"))
    raw_q_layer_bits = str(getattr(args, "quantize_kv_layer_bits", "") or "").strip()
    raw_q_profile_menu = str(getattr(args, "quantize_kv_profile_menu", "") or "").strip()
    if raw_q_layer_bits and raw_q_profile_menu:
        raise ValueError(
            "--quantize-kv-layer-bits and --quantize-kv-profile-menu are mutually exclusive"
        )
    q_layer_bits_override = (
        parse_layer_bits_spec(
            raw_q_layer_bits, allowed_layers=scope_layers, require_all_layers=True
        )
        if raw_q_layer_bits
        else {}
    )
    q_profile_menu: List[Tuple[str, Dict[int, Any]]] = (
        _parse_quantize_kv_profile_menu(raw_q_profile_menu, scope_layers)
        if raw_q_profile_menu
        else []
    )
    if raw_q_layer_bits and not q_layer_bits_override:
        raise ValueError(
            f"--quantize-kv-layer-bits must specify at least one layer:bits pair (got {raw_q_layer_bits!r})"
        )
    def _fmt_bits_meta(v: Any) -> Any:
        if isinstance(v, tuple):
            return f"{int(v[0])}/{int(v[1])}"
        return int(v)

    resolved_q_profiles: Dict[str, Dict[str, Any]] = {}
    if q_profile_menu:
        resolved_q_profiles = {
            pname: {str(k): _fmt_bits_meta(v) for k, v in sorted(pmap.items())}
            for pname, pmap in q_profile_menu
        }
    elif q_layer_bits_override:
        resolved_q_profiles = {
            "fixed_layer_bits": {
                str(k): _fmt_bits_meta(v) for k, v in sorted(q_layer_bits_override.items())
            }
        }
    teacher_kl_weight = float(getattr(args, "teacher_kl_weight", 0.0) or 0.0)
    teacher_kl_temp = float(getattr(args, "teacher_kl_temp", 1.0) or 1.0)
    w20_teacher_kl_eos_prose_only = bool(getattr(args, "w20_teacher_kl_eos_prose_only", False))
    w20_teacher_kl_skip_abstain = bool(getattr(args, "w20_teacher_kl_skip_abstain", False))
    empty_anchor_weight = float(getattr(args, "empty_anchor_weight", 0.0) or 0.0)
    irrel_anchor_weight = float(getattr(args, "irrel_anchor_weight", 0.0) or 0.0)
    anchor_prob = float(getattr(args, "anchor_prob", 0.25))
    empty_anchor_base_teacher = bool(getattr(args, "empty_anchor_base_teacher", False))
    plain_anchor_weight = float(getattr(args, "plain_anchor_weight", 0.0) or 0.0)
    plain_anchor_prob = float(getattr(args, "plain_anchor_prob", 0.35))
    plain_anchor_teacher = str(getattr(args, "plain_anchor_teacher", "auto") or "auto")
    plain_anchor_max_new_tokens = max(8, int(getattr(args, "plain_anchor_max_new_tokens", 48)))
    contrastive_binding_weight = float(getattr(args, "contrastive_binding_weight", 0.0) or 0.0)
    contrastive_binding_margin = float(getattr(args, "contrastive_binding_margin", 1.5))
    contrastive_binding_prob = float(getattr(args, "contrastive_binding_prob", 0.30))
    contrastive_shuffled_v_weight = float(getattr(args, "contrastive_shuffled_v_weight", 0.05) or 0.0)
    external_rag_plain_doc_prob = float(getattr(args, "external_rag_plain_doc_prob", 0.0) or 0.0)
    anti_echo_weight = float(getattr(args, "anti_echo_weight", 0.0) or 0.0)
    anti_bare_cite_eos_weight = float(getattr(args, "anti_bare_cite_eos_weight", 0.0) or 0.0)
    anti_bare_cite_cf_prob = float(getattr(args, "anti_bare_cite_cf_prob", 0.25) or 0.0)
    anti_refusal_weight = float(getattr(args, "anti_refusal_weight", 0.0) or 0.0)
    anti_refusal_prob = float(getattr(args, "anti_refusal_prob", 0.50) or 0.0)
    anti_refusal_include_access_phrases = bool(
        getattr(args, "anti_refusal_include_access_phrases", False)
    )
    cf_unlikelihood_weight = float(getattr(args, "cf_unlikelihood_weight", 0.0) or 0.0)
    short_qa_eos_weight = float(getattr(args, "short_qa_eos_weight", 0.0) or 0.0)
    w20_direct_eos_margin_weight = float(
        0.0 if getattr(args, "w20_direct_eos_margin_weight", None) is None else args.w20_direct_eos_margin_weight
    )
    w20_direct_eos_margin_gamma = float(
        1.0 if getattr(args, "w20_direct_eos_margin_gamma", None) is None else args.w20_direct_eos_margin_gamma
    )
    w20_abstain_token2_margin_weight = float(
        0.0
        if getattr(args, "w20_abstain_token2_margin_weight", None) is None
        else args.w20_abstain_token2_margin_weight
    )
    w20_first_factual_onset_ce_weight = float(
        0.0
        if getattr(args, "w20_first_factual_onset_ce_weight", None) is None
        else args.w20_first_factual_onset_ce_weight
    )
    w20_concise_losses_prose_only = bool(getattr(args, "w20_concise_losses_prose_only", False))
    w20_direct_eos_max_body_words = int(
        20 if getattr(args, "w20_direct_eos_max_body_words", None) is None else args.w20_direct_eos_max_body_words
    )
    w20_direct_eos_skip_compound = bool(getattr(args, "w20_direct_eos_skip_compound", False))
    w20_onset_max_body_words = int(
        8 if getattr(args, "w20_onset_max_body_words", None) is None else args.w20_onset_max_body_words
    )
    long_ans_anti_eos_weight = float(getattr(args, "long_ans_anti_eos_weight", 0.0) or 0.0)
    long_ans_anti_eos_min_words = int(
        200 if getattr(args, "long_ans_anti_eos_min_words", None) is None else args.long_ans_anti_eos_min_words
    )
    slot0_distractor_ul_weight = float(getattr(args, "slot0_distractor_ul_weight", 0.0) or 0.0)
    slot0_cite_ul_weight = float(getattr(args, "slot0_cite_ul_weight", 0.0) or 0.0)
    within_gold_sibling_ul_weight = float(getattr(args, "within_gold_sibling_ul_weight", 0.0) or 0.0)
    distractor_page_dropout_prob = float(getattr(args, "distractor_page_dropout_prob", 0.0) or 0.0)
    p10b_distill_logit_weight = float(
        0.0 if getattr(args, "p10b_distill_logit_weight", None) is None else args.p10b_distill_logit_weight
    )
    p10b_distill_attn_weight = float(
        0.0 if getattr(args, "p10b_distill_attn_weight", None) is None else args.p10b_distill_attn_weight
    )
    p10b_distill_temp = float(
        1.0 if getattr(args, "p10b_distill_temp", None) is None else args.p10b_distill_temp
    )
    p10b_distill_prob = float(
        1.0 if getattr(args, "p10b_distill_prob", None) is None else args.p10b_distill_prob
    )
    p10b_distill_teacher = str(getattr(args, "p10b_distill_teacher", "auto") or "auto")
    p10b_distill_live_doc_k = not bool(getattr(args, "p10b_distill_no_live_doc_k", False))
    live_doc_kv_grad = bool(getattr(args, "live_doc_kv_grad", False))
    w20_two_pass_doc_vjp = bool(getattr(args, "w20_two_pass_doc_vjp", False))
    w20_attn_gate_kl_weight = float(
        0.0
        if getattr(args, "w20_attn_gate_kl_weight", None) is None
        else args.w20_attn_gate_kl_weight
    )
    w20_attn_pairwise_odds_weight = float(
        0.0
        if getattr(args, "w20_attn_pairwise_odds_weight", None) is None
        else args.w20_attn_pairwise_odds_weight
    )
    w20_quant_margin_weight = float(
        0.0
        if getattr(args, "w20_quant_margin_weight", None) is None
        else args.w20_quant_margin_weight
    )
    w20_quant_margin_tau = float(
        1.0
        if getattr(args, "w20_quant_margin_tau", None) is None
        else args.w20_quant_margin_tau
    )
    w20_quant_margin_alpha = float(
        1.5
        if getattr(args, "w20_quant_margin_alpha", None) is None
        else args.w20_quant_margin_alpha
    )
    w20_multihop_interaction_weight = float(
        0.0
        if getattr(args, "w20_multihop_interaction_weight", None) is None
        else args.w20_multihop_interaction_weight
    )
    w20_multihop_interaction_tau = float(
        0.5
        if getattr(args, "w20_multihop_interaction_tau", None) is None
        else args.w20_multihop_interaction_tau
    )
    w20_multihop_interaction_prob = float(
        1.0
        if getattr(args, "w20_multihop_interaction_prob", None) is None
        else args.w20_multihop_interaction_prob
    )
    w20_multihop_detach_empty = bool(getattr(args, "w20_multihop_detach_empty", True))
    w20_quant_margin_allow_detached_doc = bool(
        getattr(args, "w20_quant_margin_allow_detached_doc", False)
    )
    w20_quant_margin_deploy_bits_raw = str(
        getattr(args, "w20_quant_margin_deploy_bits", "") or ""
    ).strip()
    w20_quant_margin_deploy_bits: Optional[Dict[int, Any]] = (
        parse_layer_bits_spec(
            w20_quant_margin_deploy_bits_raw,
            allowed_layers=scope_layers,
            require_all_layers=True,
        )
        if w20_quant_margin_deploy_bits_raw
        else None
    )
    w20_abstention_brier_weight = float(
        0.0
        if getattr(args, "w20_abstention_brier_weight", None) is None
        else args.w20_abstention_brier_weight
    )
    w20_abstention_brier_ins_weight = float(
        1.0
        if getattr(args, "w20_abstention_brier_ins_weight", None) is None
        else args.w20_abstention_brier_ins_weight
    )
    if not math.isfinite(w20_abstention_brier_ins_weight) or w20_abstention_brier_ins_weight <= 0.0:
        raise ValueError(
            f"--w20-abstention-brier-ins-weight must be finite > 0 (got {w20_abstention_brier_ins_weight!r})"
        )
    raw_w20_brier_dialogue_ins_weight = getattr(args, "w20_brier_dialogue_ins_weight", None)
    w20_brier_dialogue_ins_weight: Optional[float] = (
        None
        if raw_w20_brier_dialogue_ins_weight is None
        else float(raw_w20_brier_dialogue_ins_weight)
    )
    if w20_brier_dialogue_ins_weight is not None and (
        not math.isfinite(w20_brier_dialogue_ins_weight)
        or w20_brier_dialogue_ins_weight <= 0.0
    ):
        raise ValueError(
            f"--w20-brier-dialogue-ins-weight must be finite > 0 when set (got {w20_brier_dialogue_ins_weight!r})"
        )
    w20_abstention_brier_all_positives = bool(
        getattr(args, "w20_abstention_brier_all_positives", False)
    )
    w20_brier_post_cite_weight = float(
        0.0
        if getattr(args, "w20_brier_post_cite_weight", None) is None
        else args.w20_brier_post_cite_weight
    )
    w20_v_hidden_kd_weight = float(
        0.0
        if getattr(args, "w20_v_hidden_kd_weight", None) is None
        else args.w20_v_hidden_kd_weight
    )
    w20_v_kd_teacher_source = str(
        getattr(args, "w20_v_kd_teacher_source", "clean_support") or "clean_support"
    ).strip().lower()
    if w20_v_kd_teacher_source not in ("clean_support", "full_doc"):
        raise ValueError(
            f"--w20-v-kd-teacher-source must be 'clean_support' or 'full_doc' (got {w20_v_kd_teacher_source!r})"
        )
    privileged_clean_support_kl_weight = float(
        0.0
        if getattr(args, "privileged_clean_support_kl_weight", None) is None
        else args.privileged_clean_support_kl_weight
    )
    priv_kl_per_token_nll_tol = getattr(args, "priv_kl_per_token_nll_tol", 0.0)
    priv_kl_per_token_nll_tol_f = (
        None if priv_kl_per_token_nll_tol is None else float(priv_kl_per_token_nll_tol)
    )
    same_path_rag_kl_weight = float(
        0.0
        if getattr(args, "same_path_rag_kl_weight", None) is None
        else args.same_path_rag_kl_weight
    )
    same_path_rag_kl_prob = float(
        0.5
        if getattr(args, "same_path_rag_kl_prob", None) is None
        else args.same_path_rag_kl_prob
    )
    w20_gate_kl_evidence_only = bool(getattr(args, "w20_gate_kl_evidence_only", False))
    use_eval_packer = bool(getattr(args, "use_eval_packer", False))
    l23_kv_lr_scale = float(
        1.0 if getattr(args, "l23_kv_lr_scale", None) is None else args.l23_kv_lr_scale
    )
    p10b_rank0_attn_bias = float(getattr(args, "p10b_rank0_attn_bias", 0.5))
    p10b_rank0_head_ramp = float(getattr(args, "p10b_rank0_head_ramp", 1.2))
    p10b_head_ramp_tokens = int(getattr(args, "p10b_head_ramp_tokens", 128))
    p10b_slot0_damp = float(getattr(args, "p10b_slot0_damp", 0.0))
    p10b_other_damp = float(getattr(args, "p10b_other_damp", 0.0))
    p10b_cite_lock_head_ramp = float(getattr(args, "p10b_cite_lock_head_ramp", 1.5))
    p10b_cite_lock_noncite_damp = float(getattr(args, "p10b_cite_lock_noncite_damp", -1.0))
    p10b_decode_pos_shift = int(getattr(args, "p10b_decode_pos_shift", 1024))
    u_shape_pad_distractors_to = int(
        0 if getattr(args, "u_shape_pad_distractors_to", None) is None else args.u_shape_pad_distractors_to
    )
    u_shape_pad_prob = float(getattr(args, "u_shape_pad_prob", 0.65))
    u_shape_pad_gold_rank0_prob = float(getattr(args, "u_shape_pad_gold_rank0_prob", 0.80))
    global_attn_lr_mult = float(
        1.0 if getattr(args, "global_attn_lr_mult", None) is None else args.global_attn_lr_mult
    )
    validate_p10b_distill_args(
        logit_weight=p10b_distill_logit_weight,
        attn_weight=p10b_distill_attn_weight,
        temp=p10b_distill_temp,
        prob=p10b_distill_prob,
        teacher=p10b_distill_teacher,
        rank0_attn_bias=p10b_rank0_attn_bias,
        rank0_head_ramp=p10b_rank0_head_ramp,
        head_ramp_tokens=p10b_head_ramp_tokens,
        slot0_damp=p10b_slot0_damp,
        other_damp=p10b_other_damp,
        cite_lock_head_ramp=p10b_cite_lock_head_ramp,
        cite_lock_noncite_damp=p10b_cite_lock_noncite_damp,
        decode_pos_shift=p10b_decode_pos_shift,
        u_shape_pad_distractors_to=u_shape_pad_distractors_to,
        u_shape_pad_prob=u_shape_pad_prob,
        u_shape_pad_gold_rank0_prob=u_shape_pad_gold_rank0_prob,
        global_attn_lr_mult=global_attn_lr_mult,
        w20_attn_gate_kl_weight=w20_attn_gate_kl_weight,
        w20_attn_pairwise_odds_weight=w20_attn_pairwise_odds_weight,
        w20_quant_margin_weight=w20_quant_margin_weight,
        w20_quant_margin_tau=w20_quant_margin_tau,
        w20_quant_margin_alpha=w20_quant_margin_alpha,
        w20_multihop_interaction_weight=w20_multihop_interaction_weight,
        w20_multihop_interaction_tau=w20_multihop_interaction_tau,
        w20_multihop_interaction_prob=w20_multihop_interaction_prob,
        w20_abstention_brier_weight=w20_abstention_brier_weight,
        w20_abstention_brier_ins_weight=w20_abstention_brier_ins_weight,
        w20_brier_dialogue_ins_weight=w20_brier_dialogue_ins_weight,
        w20_brier_post_cite_weight=w20_brier_post_cite_weight,
        w20_v_hidden_kd_weight=w20_v_hidden_kd_weight,
        privileged_clean_support_kl_weight=privileged_clean_support_kl_weight,
        same_path_rag_kl_weight=same_path_rag_kl_weight,
        same_path_rag_kl_prob=same_path_rag_kl_prob,
        l23_kv_lr_scale=l23_kv_lr_scale,
        pre_qat_oscar_rv_min_cos=pre_qat_oscar_rv_min_cos,
        pre_qat_oscar_rv_calib_docs=pre_qat_oscar_rv_calib_docs,
        w20_two_pass_doc_vjp=w20_two_pass_doc_vjp,
        live_doc_kv_grad=live_doc_kv_grad,
        p10b_distill_no_live_doc_k=bool(getattr(args, "p10b_distill_no_live_doc_k", False)),
        w20_quant_margin_allow_detached_doc=w20_quant_margin_allow_detached_doc,
        text_rag_only=text_rag_only,
    )
    validate_text_rag_only_args(
        text_rag_only,
        contrastive_binding_weight,
        slot0_distractor_ul_weight,
        slot0_cite_ul_weight=slot0_cite_ul_weight,
        within_gold_sibling_ul_weight=within_gold_sibling_ul_weight,
        p10b_distill_logit_weight=p10b_distill_logit_weight,
        p10b_distill_attn_weight=p10b_distill_attn_weight,
        w20_two_pass_doc_vjp=w20_two_pass_doc_vjp,
        w20_attn_gate_kl_weight=w20_attn_gate_kl_weight,
        w20_attn_pairwise_odds_weight=w20_attn_pairwise_odds_weight,
        w20_quant_margin_weight=w20_quant_margin_weight,
        w20_multihop_interaction_weight=w20_multihop_interaction_weight,
        w20_abstention_brier_weight=w20_abstention_brier_weight,
        w20_brier_post_cite_weight=w20_brier_post_cite_weight,
        w20_v_hidden_kd_weight=w20_v_hidden_kd_weight,
        privileged_clean_support_kl_weight=privileged_clean_support_kl_weight,
        same_path_rag_kl_weight=same_path_rag_kl_weight,
    )
    if w20_two_pass_doc_vjp:
        # Enable non-reentrant gradient checkpointing so Pass 2 full-document VJP replay
        # (layers 0..max(scope)) stays well within 40 GB VRAM while keeping autograd live
        # on captured attention scores and KV tensors.
        if hasattr(peft_model, "enable_input_require_grads"):
            peft_model.enable_input_require_grads()
        if hasattr(peft_model, "gradient_checkpointing_enable"):
            peft_model.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False}
            )
    if text_rag_only:
        # Neutralize KV-QAT config metadata when running Text-RAG-only control so summary
        # never advertises quantization that did not run.
        q_layer_bits_override = {}
        q_profile_menu = []
        resolved_q_profiles = {}
    doc_pack_order = str(getattr(args, "doc_pack_order", "forward") or "forward")
    raw_pack_prob = getattr(args, "doc_pack_order_prob", None)
    if doc_pack_order not in ("forward", "u_shape", "mix_3way"):
        raise ValueError(f"--doc-pack-order must be one of forward|u_shape|mix_3way (got {doc_pack_order!r})")
    doc_pack_order_prob = (
        (1.0 if doc_pack_order != "forward" else 0.0) if raw_pack_prob is None else float(raw_pack_prob)
    )
    if not math.isfinite(doc_pack_order_prob) or not (0.0 <= doc_pack_order_prob <= 1.0):
        raise ValueError(f"--doc-pack-order-prob must be in [0, 1] (got {doc_pack_order_prob!r})")
    if not math.isfinite(external_rag_plain_doc_prob) or not (0.0 <= external_rag_plain_doc_prob <= 1.0):
        raise ValueError(f"--external-rag-plain-doc-prob must be in [0, 1] (got {external_rag_plain_doc_prob!r})")
    if not math.isfinite(anti_echo_weight) or anti_echo_weight < 0.0:
        raise ValueError(f"--anti-echo-weight must be finite >= 0 (got {anti_echo_weight!r})")
    if not math.isfinite(anti_bare_cite_eos_weight) or anti_bare_cite_eos_weight < 0.0:
        raise ValueError(f"--anti-bare-cite-eos-weight must be finite >= 0 (got {anti_bare_cite_eos_weight!r})")
    if not math.isfinite(anti_bare_cite_cf_prob) or not (0.0 <= anti_bare_cite_cf_prob <= 1.0):
        raise ValueError(f"--anti-bare-cite-cf-prob must be in [0, 1] (got {anti_bare_cite_cf_prob!r})")
    if not math.isfinite(anti_refusal_weight) or anti_refusal_weight < 0.0:
        raise ValueError(f"--anti-refusal-weight must be finite >= 0 (got {anti_refusal_weight!r})")
    if not math.isfinite(anti_refusal_prob) or not (0.0 <= anti_refusal_prob <= 1.0):
        raise ValueError(f"--anti-refusal-prob must be in [0, 1] (got {anti_refusal_prob!r})")
    if not math.isfinite(cf_unlikelihood_weight) or cf_unlikelihood_weight < 0.0:
        raise ValueError(
            f"--cf-unlikelihood-weight must be finite >= 0 (got {cf_unlikelihood_weight!r})"
        )
    if not math.isfinite(short_qa_eos_weight) or short_qa_eos_weight < 0.0:
        raise ValueError(f"--short-qa-eos-weight must be finite >= 0 (got {short_qa_eos_weight!r})")
    if not math.isfinite(w20_direct_eos_margin_weight) or w20_direct_eos_margin_weight < 0.0:
        raise ValueError(
            f"--w20-direct-eos-margin-weight must be finite >= 0 (got {w20_direct_eos_margin_weight!r})"
        )
    if not math.isfinite(w20_direct_eos_margin_gamma) or w20_direct_eos_margin_gamma < 0.0:
        raise ValueError(
            f"--w20-direct-eos-margin-gamma must be finite >= 0 (got {w20_direct_eos_margin_gamma!r})"
        )
    if not math.isfinite(w20_abstain_token2_margin_weight) or w20_abstain_token2_margin_weight < 0.0:
        raise ValueError(
            f"--w20-abstain-token2-margin-weight must be finite >= 0 (got {w20_abstain_token2_margin_weight!r})"
        )
    if not math.isfinite(w20_first_factual_onset_ce_weight) or w20_first_factual_onset_ce_weight < 0.0:
        raise ValueError(
            f"--w20-first-factual-onset-ce-weight must be finite >= 0 (got {w20_first_factual_onset_ce_weight!r})"
        )
    if not math.isfinite(long_ans_anti_eos_weight) or long_ans_anti_eos_weight < 0.0:
        raise ValueError(f"--long-ans-anti-eos-weight must be finite >= 0 (got {long_ans_anti_eos_weight!r})")
    if long_ans_anti_eos_min_words < 1:
        raise ValueError(
            f"--long-ans-anti-eos-min-words must be >= 1 (got {long_ans_anti_eos_min_words!r})"
        )
    if w20_direct_eos_max_body_words < 1:
        raise ValueError(
            f"--w20-direct-eos-max-body-words must be >= 1 (got {w20_direct_eos_max_body_words!r})"
        )
    if w20_onset_max_body_words < 1:
        raise ValueError(
            f"--w20-onset-max-body-words must be >= 1 (got {w20_onset_max_body_words!r})"
        )
    if not math.isfinite(slot0_distractor_ul_weight) or slot0_distractor_ul_weight < 0.0:
        raise ValueError(f"--slot0-distractor-ul-weight must be finite >= 0 (got {slot0_distractor_ul_weight!r})")
    if not math.isfinite(slot0_cite_ul_weight) or slot0_cite_ul_weight < 0.0:
        raise ValueError(f"--slot0-cite-ul-weight must be finite >= 0 (got {slot0_cite_ul_weight!r})")
    if not math.isfinite(within_gold_sibling_ul_weight) or within_gold_sibling_ul_weight < 0.0:
        raise ValueError(
            f"--within-gold-sibling-ul-weight must be finite >= 0 (got {within_gold_sibling_ul_weight!r})"
        )
    if (slot0_distractor_ul_weight > 0.0 or slot0_cite_ul_weight > 0.0) and (
        doc_pack_order == "forward" or doc_pack_order_prob <= 0.0
    ):
        print(
            "[mkv-lora] WARNING: slot0 UL enabled with forward or doc_pack_order_prob==0.0: "
            "block 0 is retrieval rank 0, NOT the u_shape rank-1 decoy. Use --doc-pack-order u_shape with prob > 0.",
            file=sys.stderr,
            flush=True,
        )
    teacher_gold_first = bool(getattr(args, "teacher_gold_first", False))
    normalize_train_mem_headers = bool(getattr(args, "normalize_train_mem_headers", False))
    if not math.isfinite(distractor_page_dropout_prob) or not (0.0 <= distractor_page_dropout_prob <= 1.0):
        raise ValueError(f"--distractor-page-dropout-prob must be in [0, 1] (got {distractor_page_dropout_prob!r})")
    if (
        not math.isfinite(contrastive_binding_weight)
        or contrastive_binding_weight < 0.0
        or not math.isfinite(contrastive_binding_margin)
        or contrastive_binding_margin <= 0.0
        or not (0.0 <= contrastive_binding_prob <= 1.0)
        or not math.isfinite(contrastive_shuffled_v_weight)
        or contrastive_shuffled_v_weight < 0.0
    ):
        raise ValueError("Invalid contrastive binding hyperparameters")
    teacher_uses_adapter = False
    teacher_adapter_meta: Dict[str, Any] = {}
    if (
        not math.isfinite(teacher_kl_weight)
        or not math.isfinite(teacher_kl_temp)
        or teacher_kl_weight < 0.0
        or teacher_kl_temp <= 0.0
    ):
        raise ValueError("--teacher-kl-weight must be finite >= 0 and --teacher-kl-temp must be finite > 0")
    validate_anchor_args(
        empty_anchor_weight,
        irrel_anchor_weight,
        anchor_prob,
        plain_anchor_weight=plain_anchor_weight,
        plain_anchor_prob=plain_anchor_prob,
        plain_anchor_teacher=plain_anchor_teacher,
    )
    need_teacher = (
        teacher_kl_weight > 0.0
        or w20_v_hidden_kd_weight > 0.0
        or privileged_clean_support_kl_weight > 0.0
        or same_path_rag_kl_weight > 0.0
        or p10b_distill_logit_weight > 0.0
        or p10b_distill_attn_weight > 0.0
        or w20_attn_gate_kl_weight > 0.0
        or w20_attn_pairwise_odds_weight > 0.0
        or empty_anchor_weight > 0.0
        or irrel_anchor_weight > 0.0
        or plain_anchor_weight > 0.0
    )
    teacher_src = (
        ""
        if merged_init_adapter_path is not None
        else ((getattr(args, "teacher_adapter", "") or "").strip() or init_adapter_meta.get("init_adapter", ""))
    )
    if need_teacher and teacher_src:
        from approach2_p57_dual_channel import validate_and_hash_adapter_dir

        t_ap, t_w_sha, t_c_sha = validate_and_hash_adapter_dir(teacher_src)
        # Load a frozen copy of the teacher adapter under a separate PEFT name (zero extra base VRAM).
        peft_model.load_adapter(str(t_ap), adapter_name="teacher", is_trainable=False)
        for pname, param in peft_model.named_parameters():
            if ".teacher." in pname and param.requires_grad:
                param.requires_grad_(False)
        peft_model.set_adapter("default")
        if freeze_mlp_lora:
            _freeze_mlp_lora_params(peft_model)
        teacher_uses_adapter = True
        teacher_adapter_meta = {
            "teacher_adapter": str(t_ap),
            "teacher_adapter_weights_sha256": t_w_sha,
            "teacher_adapter_config_sha256": t_c_sha,
        }
        print(
            f"[mkv-lora] Frozen teacher enabled: rag_kl={teacher_kl_weight}, empty_anchor={empty_anchor_weight}, "
            f"irrel_anchor={irrel_anchor_weight}, anchor_prob={anchor_prob}, temp={teacher_kl_temp}, "
            f"teacher={t_ap} (weights_sha256={t_w_sha[:12]}...)",
            flush=True,
        )
    elif need_teacher:
        if (
            same_path_rag_kl_weight > 0.0
            and bool((getattr(args, "init_adapter", "") or "").strip())
            and merged_init_adapter_path is None
        ):
            raise ValueError(
                "--same-path-rag-kl-weight > 0 with --init-adapter requires an adapter teacher "
                "(teacher_uses_adapter=True); refusing silent fallback to disabled base model"
            )
        if merged_init_adapter_path is not None:
            teacher_adapter_meta = {
                "teacher_source": "merged_init_base_disable_adapter",
                "teacher_merged_init_adapter": str(merged_init_adapter_path),
            }
        print(
            f"[mkv-lora] Frozen teacher enabled "
            f"({'merged_init_base_disable_adapter' if merged_init_adapter_path is not None else 'disabled_base_model'}): "
            f"rag_kl={teacher_kl_weight}, empty_anchor={empty_anchor_weight}, "
            f"irrel_anchor={irrel_anchor_weight}, anchor_prob={anchor_prob}, temp={teacher_kl_temp}",
            flush=True,
        )

    for pname, param in peft_model.named_parameters():
        if param.requires_grad and any(bad in pname for bad in MULTIMODAL_FROZEN_PREFIXES):
            raise RuntimeError(f"Forbidden multimodal parameter became trainable: {pname}")

    layers = _find_decoder_layers(peft_model)
    if len(layers) < 24:
        raise RuntimeError(f"[mkv-lora] Expected >= 24 decoder layers for Bolt E4B, got {len(layers)}")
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

    eq_report = verify_startup_concat_kv_equivalence(
        peft_model,
        controller,
        tokenizer,
        str(device),
        scope_layers=SCOPE_LAYERS["full_0_23"],
        quant_scope_layers=SCOPE_LAYERS["fa_5_11_17_23"],
        quant_layer_bits={5: 4, 11: 4, 17: 4, 23: 8},
        decode_steps=8,
        require_cached_decode=True,
    )
    eq_d_len = int(eq_report["long_doc_tokens"])
    eq_cos = float(eq_report["concat_full_0_23_long_cosine"])
    print(
        f"[mkv-lora] Startup gates PASS: mem_off=0.0, long_ctx d_len={eq_d_len} cos={eq_cos:.6f} "
        f"suffixes={len(eq_report['short_suffixes'])} "
        f"decode_steps={(eq_report.get('cached_decode_continuation') or {}).get('steps', 0)}"
    )

    eos_ids = sorted(resolve_eos_token_ids(peft_model, tokenizer))
    eos_tok = eos_ids[0] if eos_ids else (tokenizer.eos_token_id or 1)
    echo_tok_ids = resolve_protocol_echo_token_ids(tokenizer) if anti_echo_weight > 0.0 else []
    refusal_prefix_id_lists = (
        build_anti_refusal_prefix_id_lists(
            tokenizer, include_access_phrases=anti_refusal_include_access_phrases
        )
        if anti_refusal_weight > 0.0
        else []
    )
    plain_doc_draws = 0
    anti_echo_applied = 0
    anti_bare_cite_applied = 0
    anti_bare_cite_cf_applied = 0
    anti_refusal_applied = 0
    cf_unlikelihood_applied = 0
    short_qa_eos_applied = 0
    w20_direct_eos_margin_applied = 0
    w20_abstain_token2_margin_applied = 0
    w20_first_factual_onset_ce_applied = 0
    w20_abstain_tok2_cannot_id, w20_abstain_tok2_do_id = (
        _resolve_abstain_token2_pair(tokenizer) if w20_abstain_token2_margin_weight > 0.0 else (None, None)
    )
    if w20_abstain_token2_margin_weight > 0.0 and (
        w20_abstain_tok2_cannot_id is None
        or w20_abstain_tok2_do_id is None
        or int(w20_abstain_tok2_cannot_id) == int(w20_abstain_tok2_do_id)
    ):
        raise ValueError(
            f"--w20-abstain-token2-margin-weight={w20_abstain_token2_margin_weight} requires unambiguous "
            f"'I cannot' vs 'I do' 2nd-token IDs from tokenizer, got "
            f"({w20_abstain_tok2_cannot_id!r}, {w20_abstain_tok2_do_id!r})"
        )
    long_ans_anti_eos_applied = 0
    slot0_distractor_ul_applied = 0
    slot0_cite_ul_applied = 0
    within_gold_sibling_ul_applied = 0
    distractor_dropout_applied = 0
    distractor_blocks_dropped = 0
    doc_pack_order_applied = 0
    p10b_distill_active = (
        p10b_distill_logit_weight > 0.0
        or p10b_distill_attn_weight > 0.0
        or w20_attn_gate_kl_weight > 0.0
        or w20_attn_pairwise_odds_weight > 0.0
    )
    if merged_init_adapter_path is not None:
        validate_merge_init_global_only_args(
            merge_init_before_global_only=True,
            global_only_lora=global_only_lora,
            init_adapter=str(merged_init_adapter_path),
            teacher_adapter=str(getattr(args, "teacher_adapter", "") or ""),
            p10b_distill_active=p10b_distill_active,
            p10b_distill_teacher=p10b_distill_teacher,
            plain_anchor_weight=plain_anchor_weight,
            plain_anchor_teacher=plain_anchor_teacher,
            empty_or_irrel_anchor_active=(empty_anchor_weight > 0.0 or irrel_anchor_weight > 0.0),
            empty_anchor_base_teacher=empty_anchor_base_teacher,
        )
        eff_p10b_teacher = (
            "merged_init_base"
            if p10b_distill_teacher in ("auto", "adapter")
            else p10b_distill_teacher
        )
    else:
        eff_p10b_teacher = (
            ("adapter" if teacher_uses_adapter else "self")
            if p10b_distill_teacher == "auto"
            else p10b_distill_teacher
        )
        if p10b_distill_active and eff_p10b_teacher == "adapter" and not teacher_uses_adapter:
            raise ValueError("--p10b-distill-teacher adapter requires --teacher-adapter or --init-adapter")
    global_attn_layers = controller.resolve_global_attention_layers(scope_layers)
    shared_readout_layers = resolve_shared_readout_layer_indices(
        layers,
        scope_layers,
        include_shared_readout_layers=include_shared_readout_layers,
    )
    if include_shared_readout_layers and shared_readout_layers:
        global_attn_layers = sorted(set(global_attn_layers) | set(shared_readout_layers))
        print(
            f"[mkv-lora] --include-shared-readout-layers enabled: shared_readout_layers={shared_readout_layers} "
            f"global_attn_layers={global_attn_layers}",
            flush=True,
        )
    if (
        p10b_distill_attn_weight > 0.0
        or w20_attn_gate_kl_weight > 0.0
        or w20_attn_pairwise_odds_weight > 0.0
    ) and not global_attn_layers:
        raise RuntimeError(
            f"Attention distillation weight > 0 resolved 0 global attention layers for scope={args.scope} ({scope_layers})"
        )
    train_distractor_pool: List[Dict[str, Any]] = (
        build_train_distractor_block_pool(
            examples if examples else nearmiss_examples,
            normalize_headers=normalize_train_mem_headers,
        )
        if u_shape_pad_distractors_to > 0
        else []
    )
    if u_shape_pad_distractors_to > 0:
        print(
            f"[mkv-lora] Train-only u_shape distractor padding enabled: target={u_shape_pad_distractors_to} "
            f"prob={u_shape_pad_prob} gold_r0_prob={u_shape_pad_gold_rank0_prob} pool_blocks={len(train_distractor_pool)}",
            flush=True,
        )
    if p10b_distill_active:
        print(
            f"[mkv-lora] W19 pure-weights p10b self-distill enabled: logit_w={p10b_distill_logit_weight} "
            f"attn_w={p10b_distill_attn_weight} temp={p10b_distill_temp} prob={p10b_distill_prob} "
            f"teacher={eff_p10b_teacher} live_doc_k={p10b_distill_live_doc_k} "
            f"global_attn_layers={global_attn_layers} global_lr_mult={global_attn_lr_mult} "
            f"p10b(r0={p10b_rank0_attn_bias},ramp={p10b_rank0_head_ramp}/{p10b_head_ramp_tokens},"
            f"lock={p10b_cite_lock_head_ramp}/{p10b_cite_lock_noncite_damp},shift={p10b_decode_pos_shift})",
            flush=True,
        )

    if freeze_mlp_lora:
        _freeze_mlp_lora_params(peft_model)
    named_trainable_params = [(n, p) for n, p in peft_model.named_parameters() if p.requires_grad]
    if freeze_mlp_lora:
        bad_mlp = [n for n, _ in named_trainable_params if any(f".{m}." in n for m in _MLP_LORA_PROJ_NAMES)]
        if bad_mlp:
            raise RuntimeError(f"--freeze-mlp-lora failed to freeze MLP LoRA parameters: {bad_mlp[:4]}")
    trainable_params = [p for _, p in named_trainable_params]
    if not trainable_params:
        raise RuntimeError("[mkv-lora] No trainable parameters found after PEFT/teacher adapter setup.")

    def _restore_default_adapter_after_teacher() -> None:
        peft_model.set_adapter("default")
        for _p in trainable_params:
            _p.requires_grad_(True)
        for _pname, _param in peft_model.named_parameters():
            if ".teacher." in _pname and _param.requires_grad:
                _param.requires_grad_(False)
        if freeze_mlp_lora:
            _freeze_mlp_lora_params(peft_model)
    param_groups, global_attn_param_count, _other_param_count = split_global_attn_param_groups(
        named_trainable_params,
        global_attn_layers,
        base_lr=args.lr,
        global_attn_lr_mult=global_attn_lr_mult,
        l23_kv_lr_scale=l23_kv_lr_scale,
        weight_decay=args.weight_decay,
    )
    if l23_kv_lr_scale != 1.0:
        l23_n = sum(len(g["params"]) for g in param_groups if g.get("group_name") == "layer_23_kv")
        print(
            f"[mkv-lora] Applied --l23-kv-lr-scale={l23_kv_lr_scale} to {l23_n} L23 k/v LoRA tensors",
            flush=True,
        )
    optimizer = torch.optim.AdamW(param_groups, lr=args.lr, weight_decay=args.weight_decay)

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
    # Independent RNG stream for KV quantization draws so --text-rag-only consumes the
    # exact same `rng` draws for data/augmentation/anchors as MongrelKV under the same seed.
    qat_rng = random.Random(int(args.seed) ^ 0x51A7BEEF)
    # Independent RNG stream for W19 p10b distillation & distractor padding so matched-seed
    # ablations consume identical base augmentation/data draws regardless of W19 flags.
    p10b_rng = random.Random(int(args.seed) ^ 0x19B10B5E)
    ex_idx = 0
    nearmiss_idx = 0
    kept_nearmiss_prose_qa = 0
    step_losses: List[float] = []
    step_kl_losses: List[float] = []
    step_p10b_logit_kls: List[float] = []
    step_p10b_attn_kls: List[float] = []
    step_w20_gate_kls: List[float] = []
    step_w20_odds_losses: List[float] = []
    step_w20_quant_margin_losses: List[float] = []
    step_w20_multihop_losses: List[float] = []
    step_w20_multihop_i_abs: List[float] = []
    step_w20_multihop_l_abs: List[float] = []
    step_w20_multihop_l_as: List[float] = []
    step_w20_multihop_l_bs: List[float] = []
    step_w20_abstain_brier_losses: List[float] = []
    step_w20_v_hidden_kd_losses: List[float] = []
    step_priv_clean_kl_losses: List[float] = []
    step_same_path_rag_kls: List[float] = []
    w20_multihop_interaction_applied = 0
    w20_multihop_vjp_replayed_conds = 0
    w20_multihop_skipped_sufficient_single_doc = 0
    w20_abstain_brier_insufficient_applied = 0
    w20_abstain_brier_hard_pos_applied = 0
    w20_abstain_brier_post_cite_applied = 0
    w20_abstain_brier_skipped_collision = 0
    w20_abstain_brier_skipped_opening_mismatch = 0
    w20_abstain_brier_insufficient_loss_sum = 0.0
    w20_abstain_brier_hard_pos_loss_sum = 0.0
    w20_abstain_p_insufficient_sum = 0.0
    w20_abstain_p_hard_pos_sum = 0.0
    w20_v_hidden_kd_applied = 0
    priv_clean_kl_applied = 0
    priv_clean_kl_ce_fallback = 0
    priv_clean_distractors_removed_sum = 0
    same_path_rag_kl_applied = 0
    teacher_kl_abstain_skipped = 0
    teacher_kl_eos_stripped_rows = 0
    w20_abstain_first_token_ids: List[int] = (
        resolve_abstention_first_token_ids(tokenizer)
        if w20_abstention_brier_weight > 0.0
        else []
    )
    w20_post_cite_abstain_token_ids: List[int] = (
        resolve_post_cite_abstention_first_token_ids(tokenizer)
        if w20_brier_post_cite_weight > 0.0
        else []
    )
    step_empty_anchor_kls: List[float] = []
    step_irrel_anchor_kls: List[float] = []
    step_plain_anchor_kls: List[float] = []
    step_binding_losses: List[float] = []
    p10b_distill_applied = 0
    p10b_distill_cite_lock_rows = 0
    p10b_distill_skipped_no_chunks = 0
    u_shape_padded_applied = 0
    u_shape_padded_chunks_sum = 0
    anchor_applied_count = 0
    empty_anchor_applied = 0
    irrel_anchor_applied = 0
    plain_anchor_applied = 0
    irrel_sample_hits = 0
    irrel_sample_misses = 0
    binding_applied_count = 0
    if merged_init_adapter_path is not None:
        eff_plain_teacher = "merged_init_base" if plain_anchor_teacher in ("auto", "adapter") else plain_anchor_teacher
    else:
        eff_plain_teacher = (
            ("adapter" if teacher_uses_adapter else "base")
            if plain_anchor_teacher == "auto"
            else plain_anchor_teacher
        )
        if eff_plain_teacher == "adapter" and not teacher_uses_adapter:
            raise ValueError("--plain-anchor-teacher adapter requires --teacher-adapter or --init-adapter")
    plain_anchor_cache: List[Tuple[List[int], List[int]]] = []
    if plain_anchor_weight > 0.0:
        assert_plain_anchor_disjoint_from_gencap(BUILTIN_PLAIN_ANCHOR_PROMPTS)
        print(
            f"[mkv-lora] Pre-caching {len(BUILTIN_PLAIN_ANCHOR_PROMPTS)} plain-assistant Eq. 11 anchor rollouts "
            f"(teacher={eff_plain_teacher}, max_new={plain_anchor_max_new_tokens})...",
            flush=True,
        )
        t_pa0 = time.time()
        controller.set_off()
        peft_model.eval()
        use_pa_adapter = (eff_plain_teacher == "adapter") and teacher_uses_adapter
        try:
            with torch.no_grad():
                for pa_prompt in BUILTIN_PLAIN_ANCHOR_PROMPTS:
                    pa_msgs = [
                        {"role": "system", "content": PLAIN_ANCHOR_SYSTEM_PROMPT},
                        {"role": "user", "content": pa_prompt},
                    ]
                    try:
                        pa_txt = tokenizer.apply_chat_template(
                            pa_msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
                        )
                    except TypeError:
                        pa_txt = tokenizer.apply_chat_template(
                            pa_msgs, tokenize=False, add_generation_prompt=True
                        )
                    pa_ids = [int(x) for x in tokenizer(pa_txt, add_special_tokens=False).input_ids]
                    pa_in = torch.tensor([pa_ids], dtype=torch.long, device=device)
                    pa_mask = torch.ones_like(pa_in)
                    if use_pa_adapter:
                        peft_model.set_adapter("teacher")
                        gen_out = peft_model.generate(
                            input_ids=pa_in,
                            attention_mask=pa_mask,
                            max_new_tokens=plain_anchor_max_new_tokens,
                            do_sample=False,
                            pad_token_id=tokenizer.eos_token_id,
                        )
                    else:
                        with peft_model.disable_adapter():
                            gen_out = peft_model.generate(
                                input_ids=pa_in,
                                attention_mask=pa_mask,
                                max_new_tokens=plain_anchor_max_new_tokens,
                                do_sample=False,
                                pad_token_id=tokenizer.eos_token_id,
                            )
                    resp_ids = [int(x) for x in gen_out[0, len(pa_ids) :].tolist()]
                    if resp_ids:
                        plain_anchor_cache.append((pa_ids, resp_ids))
        finally:
            if use_pa_adapter:
                _restore_default_adapter_after_teacher()
            peft_model.train()
            controller.set_off()
        print(
            f"[mkv-lora] Pre-cached {len(plain_anchor_cache)}/{len(BUILTIN_PLAIN_ANCHOR_PROMPTS)} "
            f"plain-anchor rollouts in {time.time() - t_pa0:.1f}s",
            flush=True,
        )
    total_valid_microbatches = 0
    skip_reasons: Counter[str] = Counter()
    kept_by_source: Counter[str] = Counter()
    kept_abstain = 0
    window_tracker = StepWindowCommitTracker(max_abstain_frac=max_abstain_frac_val)
    nearmiss_has_positives = any(not _is_abstention_example(r) for r in nearmiss_examples)
    quantize_kv_bit_counts: Counter[str] = Counter()
    consecutive_empty_windows = 0
    consecutive_nonfinite_grad_windows = 0
    MAX_CONSECUTIVE_NONFINITE_GRAD_WINDOWS = 16
    completed_steps = 0
    fill_grad_accum = bool(getattr(args, "fill_grad_accum", False))
    max_attempts_per_window = grad_accum * 8 if fill_grad_accum else grad_accum
    total_sampled = 0

    peft_model.train()
    while completed_steps < max_steps:
        cur_lr = _lr_for_step(completed_steps)
        for pg in optimizer.param_groups:
            pg["lr"] = cur_lr * float(pg.get("lr_scale", 1.0))

        optimizer.zero_grad(set_to_none=True)
        valid_count = 0
        accum_loss_val = 0.0
        accum_kl_val = 0.0
        accum_kl_count = 0
        accum_p10b_logit_kl_val = 0.0
        accum_p10b_logit_kl_count = 0
        accum_p10b_attn_kl_val = 0.0
        accum_p10b_attn_kl_count = 0
        accum_w20_gate_kl_val = 0.0
        accum_w20_gate_kl_count = 0
        accum_w20_odds_val = 0.0
        accum_w20_odds_count = 0
        accum_w20_quant_margin_val = 0.0
        accum_w20_quant_margin_count = 0
        accum_w20_multihop_val = 0.0
        accum_w20_multihop_i_ab_val = 0.0
        accum_w20_multihop_count = 0
        accum_w20_abstain_brier_val = 0.0
        accum_w20_abstain_brier_count = 0
        accum_w20_v_hidden_kd_val = 0.0
        accum_w20_v_hidden_kd_count = 0
        accum_priv_clean_kl_val = 0.0
        accum_priv_clean_kl_count = 0
        accum_same_path_rag_kl_val = 0.0
        accum_same_path_rag_kl_count = 0
        accum_empty_kl_val = 0.0
        accum_empty_kl_count = 0
        accum_irrel_kl_val = 0.0
        accum_irrel_kl_count = 0
        accum_plain_kl_val = 0.0
        accum_plain_kl_count = 0
        accum_binding_val = 0.0
        accum_binding_count = 0
        window_attempts = 0
        step_nearmiss_quota = compute_stage1_nearmiss_step_quota(
            grad_accum, nearmiss_batch_fraction, bool(nearmiss_examples)
        )
        step_base_quota = grad_accum - step_nearmiss_quota
        step_nearmiss_valid = 0
        step_base_valid = 0
        step_routes = build_step_route_schedule(
            grad_accum,
            text_rag_mix_ratio,
            text_rag_only=text_rag_only,
        )
        window_quantize_kv_bit_counts: Counter[str] = Counter()
        window_tracker.begin_window()

        while window_attempts < max_attempts_per_window and valid_count < grad_accum:
            window_attempts += 1
            total_sampled += 1
            draw_nearmiss = (
                bool(nearmiss_examples)
                and (nearmiss_has_positives or window_tracker.can_accept_abstain())
                and (
                    not examples
                    or (
                        step_nearmiss_valid < step_nearmiss_quota
                        and (
                            step_base_valid >= step_base_quota
                            or (step_nearmiss_valid * grad_accum <= valid_count * step_nearmiss_quota)
                        )
                    )
                )
            )
            if draw_nearmiss:
                if nearmiss_idx >= len(nearmiss_examples):
                    nearmiss_examples = build_stratified_nearmiss_prose_qa_pool(
                        nearmiss_examples, rng=rng
                    )
                    nearmiss_idx = 0
                cur_ex_idx = -1
                ex = nearmiss_examples[nearmiss_idx]
                nearmiss_idx += 1
            else:
                if ex_idx >= len(examples):
                    rng.shuffle(examples)
                    ex_idx = 0
                cur_ex_idx = ex_idx
                ex = examples[cur_ex_idx]
                ex_idx += 1

            is_abstain_ex_pre = _is_abstention_example(ex)
            if is_abstain_ex_pre and not window_tracker.can_accept_abstain():
                skip_reasons["abstain_cap_exceeded"] += 1
                continue
            is_raw_qa_row = bool(ex.get("raw_qa_format", False))
            want_teacher_kl_here = should_apply_teacher_kl(
                teacher_kl_weight=teacher_kl_weight,
                is_abstain_ex=is_abstain_ex_pre,
                skip_abstain=w20_teacher_kl_skip_abstain,
            )
            req_doc_ids = sorted(
                _collect_required_doc_ids(
                    ex["answer"],
                    bridge_doc_ids=(
                        list(ex.get("bridge_doc_ids") or ()) + list(ex.get("required_chunk_ids") or ())
                    ),
                )
            )
            try:
                if is_raw_qa_row:
                    raw_d = str(ex.get("doc_txt") or "").strip()
                    if not raw_d:
                        if require_document_memory:
                            raise RuntimeError(
                                "--require-document-memory: sampled raw_qa row has empty doc_txt "
                                f"(source={ex.get('source')!r}, id={ex.get('id')!r})"
                            )
                        skip_reasons["doc_unfit"] += 1
                        continue
                    if (
                        int(args.max_doc_tokens) > 0
                        and len(tokenizer(raw_d, add_special_tokens=False).input_ids) > int(args.max_doc_tokens)
                    ):
                        skip_reasons["doc_unfit"] += 1
                        continue
                    safe_doc = raw_d
                else:
                    safe_doc = _pack_doc_txt_safely(
                        tokenizer,
                        ex["doc_txt"],
                        args.max_doc_tokens,
                        answer=ex["answer"],
                        normalize_headers=normalize_train_mem_headers,
                        required_doc_ids=req_doc_ids,
                        use_eval_packer=use_eval_packer,
                        question=ex["question"],
                        fact_spans=ex.get("fact_spans"),
                    )
                    if safe_doc is None:
                        skip_reasons["doc_unfit"] += 1
                        continue
                    # Codex R10B P1-06 + P0-2: validate all cited + bridge [mem:ID] blocks.
                    if not _all_cited_ids_retained(safe_doc, ex["answer"], required_doc_ids=req_doc_ids):
                        skip_reasons["cited_block_truncated"] += 1
                        continue
                teacher_d_ids: Optional[List[int]] = None
                pre_reorder_rank0_id: Optional[str] = None
                pre_reorder_doc = safe_doc
                # P1-2 (#755/#756): Preserve uncompacted original doc for privileged clean-support teacher.
                raw_uncompacted_doc = (
                    ex["doc_txt"]
                    if is_raw_qa_row
                    else (
                        _normalize_mem_block_headers_to_eval_schema(ex["doc_txt"])
                        if normalize_train_mem_headers
                        else ex["doc_txt"]
                    )
                )
                doc_for_prompt = ""
                if safe_doc and is_raw_qa_row:
                    doc_for_prompt = safe_doc
                    d_ids, q_ids = build_paired_token_ids(tokenizer, doc_for_prompt, ex["question"])
                elif safe_doc:
                    if distractor_page_dropout_prob > 0.0 and not _is_cf_or_abstention_example(ex):
                        dropped_doc, n_dropped = apply_distractor_page_dropout(
                            safe_doc,
                            ex["answer"],
                            rng,
                            distractor_page_dropout_prob,
                            required_doc_ids=req_doc_ids,
                        )
                        if n_dropped > 0 and _all_cited_ids_retained(
                            dropped_doc, ex["answer"], required_doc_ids=req_doc_ids
                        ):
                            safe_doc = dropped_doc
                            distractor_dropout_applied += 1
                            distractor_blocks_dropped += n_dropped
                    did_pad = False
                    # P1 guard (#739) + Batch 5 (#933): NEVER pad abstention rows or controlled
                    # synthetic_temporal_multisession (D+, D-) rows asymmetrically!
                    if (
                        u_shape_pad_distractors_to > 0
                        and train_distractor_pool
                        and not is_abstain_ex_pre
                        and not str(ex.get("source") or "").startswith("cf:")
                        and str(ex.get("domain") or "") != "synthetic_temporal_multisession"
                        and str(ex.get("domain") or "") != "nearmiss_v4_twin"
                        and p10b_rng.random() < u_shape_pad_prob
                    ):
                        padded_doc, n_pad_blks, did_pad = pad_doc_with_train_distractors(
                            tokenizer,
                            safe_doc,
                            ex["question"],
                            ex["answer"],
                            id(ex),
                            train_distractor_pool,
                            p10b_rng,
                            target_blocks=u_shape_pad_distractors_to,
                            max_doc_tokens=args.max_doc_tokens,
                            gold_rank0_prob=u_shape_pad_gold_rank0_prob,
                        )
                        if did_pad:
                            safe_doc = padded_doc
                            u_shape_padded_applied += 1
                            u_shape_padded_chunks_sum += n_pad_blks
                    pre_reorder_doc = safe_doc
                    pre_blks = _split_mem_result_blocks(pre_reorder_doc)
                    # Only apply pre-cite rank-0 bias when authentic rank-0 ordering exists
                    # (padded with realistic rank-0 simulation or single-block doc); on unpadded
                    # shuffled multidoc rows pre_blks[0] is a random distractor so disable pre-cite
                    # rank-0 boost while retaining post-citation cite-lock.
                    if pre_blks and (did_pad or len(pre_blks) == 1):
                        pre_reorder_rank0_id = str(pre_blks[0][0])
                    else:
                        pre_reorder_rank0_id = None
                    if doc_pack_order != "forward" and doc_pack_order_prob > 0.0 and rng.random() < doc_pack_order_prob:
                        reordered_doc, did_reorder = apply_pack_order_to_doc(safe_doc, doc_pack_order, rng=rng)
                        if did_reorder and _all_cited_ids_retained(
                            reordered_doc, ex["answer"], required_doc_ids=req_doc_ids
                        ):
                            safe_doc = reordered_doc
                            doc_pack_order_applied += 1
                    doc_for_prompt = safe_doc
                    use_plain_doc = False
                    if external_rag_plain_doc_prob > 0.0 and rng.random() < external_rag_plain_doc_prob:
                        stripped_doc = _strip_mem_result_envelope(safe_doc)
                        if stripped_doc:
                            doc_for_prompt = stripped_doc
                            plain_doc_draws += 1
                            use_plain_doc = True
                    d_ids, q_ids = build_paired_chat_token_ids(tokenizer, doc_for_prompt, ex["question"])
                    if teacher_gold_first and want_teacher_kl_here:
                        t_doc = _move_cited_block_first(pre_reorder_doc, ex["answer"])
                        if use_plain_doc:
                            t_stripped = _strip_mem_result_envelope(t_doc)
                            if t_stripped:
                                t_doc = t_stripped
                        teacher_d_ids, _ = build_paired_chat_token_ids(tokenizer, t_doc, ex["question"])
                else:
                    if require_document_memory:
                        raise RuntimeError(
                            "--require-document-memory: sampled example produced empty safe_doc "
                            f"(source={ex.get('source')!r}, id={ex.get('id')!r})"
                        )
                    # Codex R16 P1: Preserve full no-memory chat prefix (system prompt + BOS + turn tags).
                    p1, p2 = build_paired_chat_token_ids(tokenizer, "", ex["question"])
                    d_ids, q_ids = [], p1 + p2
            except RuntimeError:
                raise
            except Exception as exc:
                skip_reasons[f"tok_err:{type(exc).__name__}"] += 1
                continue

            if require_document_memory and not d_ids:
                raise RuntimeError(
                    "--require-document-memory: sampled example produced 0 document tokens "
                    f"(source={ex.get('source')!r}, id={ex.get('id')!r})"
                )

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
            # P2-05: skip overlong targets instead of inserting an artificial mid-sentence EOS.
            if len(ans_ids) > max_ans:
                skip_reasons["answer_truncated"] += 1
                continue
            ans_ids = ans_ids + [int(eos_tok)]
            qa_ids = q_ids + ans_ids

            ex_text_rag = bool(step_routes[valid_count])
            doc_kv = None
            d_len = 0
            ex_quant_bit_key: Optional[str] = None
            student_doc_inputs: Optional[Dict[int, Any]] = None
            student_quant_bits_by_layer: Dict[int, Any] = {}
            want_p10b_attn_terms = bool(
                p10b_distill_attn_weight > 0.0
                or w20_attn_gate_kl_weight > 0.0
                or w20_attn_pairwise_odds_weight > 0.0
            )
            # Consume identical p10b_rng & qat_rng draws on plain-text route so matched-seed
            # KV-only vs mixed-route runs stay RNG-aligned without applying quant/distill.
            p10b_distill_draw = bool(
                p10b_distill_active and d_ids and (p10b_rng.random() < p10b_distill_prob)
            )
            use_p10b_distill_here = bool((not ex_text_rag) and p10b_distill_draw)
            use_two_pass_vjp_here = bool(w20_two_pass_doc_vjp and d_ids and not ex_text_rag)
            # When Two-Pass Full-Doc VJP Replay is active, Pass 2 already backprops exact gradients
            # through layers 0..23 including k_proj/v_proj, so disable single-layer live STE recompute
            # to prevent double-counting target-layer K/V gradients.
            want_live_doc_k = bool(
                d_ids
                and not ex_text_rag
                and not use_two_pass_vjp_here
                and (live_doc_kv_grad or (use_p10b_distill_here and p10b_distill_live_doc_k))
            )
            qat_kv_decision: Tuple[str, Any] = (
                _sample_qat_kv_decision(
                    qat_rng,
                    quantize_kv_prob=args.quantize_kv_prob,
                    q_profile_menu=q_profile_menu,
                    q_layer_bits_override=q_layer_bits_override,
                    q_bits_pool=q_bits_pool,
                )
                if (d_ids and not text_rag_only)
                else ("none", None)
            )
            if d_ids and ex_text_rag:
                controller.set_off()
                doc_kv = None
                d_len = len(d_ids)
                doc_kv_quant_mode: Tuple[str, Any] = (
                    ("text_rag_only" if text_rag_only else "text_rag_route"),
                    None,
                )
                copied_syms = _extract_copied_symbols(
                    safe_doc, ex["answer"], extra_fact_spans=ex.get("fact_spans")
                )
            elif d_ids:
                peft_model.eval()
                with torch.no_grad():
                    if want_live_doc_k:
                        doc_kv, d_len, student_doc_inputs = extract_doc_kv_pages_from_ids(
                            peft_model,
                            controller,
                            d_ids,
                            str(device),
                            scope_layers,
                            return_doc_inputs=True,
                        )
                    else:
                        doc_kv, d_len = extract_doc_kv_pages_from_ids(
                            peft_model, controller, d_ids, str(device), scope_layers
                        )
                peft_model.train()
                # Record the exact quantization mode applied to K+ so contrastive K- and live STE match it.
                q_dec_kind, q_dec_val = qat_kv_decision
                doc_kv_quant_mode = qat_kv_decision
                if q_dec_kind == "profile":
                    prof_name, prof_map = q_dec_val
                    doc_kv = quantize_pages_per_layer(
                        doc_kv, scope_layers, default_bits=8, layer_bits_override=prof_map
                    )
                    student_quant_bits_by_layer = {
                        int(k): normalize_layer_kv_bits(v) for k, v in prof_map.items()
                    }
                    ex_quant_bit_key = f"profile:{prof_name}"
                elif q_dec_kind == "mixed_explicit":
                    doc_kv = quantize_pages_per_layer(
                        doc_kv, scope_layers, default_bits=8, layer_bits_override=q_dec_val
                    )
                    student_quant_bits_by_layer = {
                        int(k): normalize_layer_kv_bits(v)
                        for k, v in q_dec_val.items()
                    }
                    ex_quant_bit_key = "mixed_explicit"
                elif q_dec_kind == "bits":
                    q_bits = q_dec_val
                    doc_kv = _quantize_pages(doc_kv, scope_layers, q_bits)
                    student_quant_bits_by_layer = {int(li): int(q_bits) for li in scope_layers}
                    ex_quant_bit_key = f"int{q_bits}"
                else:
                    student_quant_bits_by_layer = {int(li): (16, 16) for li in scope_layers}
                    ex_quant_bit_key = "bf16"
                controller.set_concat_kv(
                    doc_kv,
                    scope_layers,
                    target_device=device,
                    requires_kv_grad=(use_two_pass_vjp_here or w20_quant_margin_weight > 0.0),
                )
                pos_ids = torch.arange(d_len, d_len + len(qa_ids), dtype=torch.long, device=device).unsqueeze(0)
                copied_syms = _extract_copied_symbols(
                    safe_doc, ex["answer"], extra_fact_spans=ex.get("fact_spans")
                )
            else:
                controller.set_off()
                pos_ids = torch.arange(0, len(qa_ids), dtype=torch.long, device=device).unsqueeze(0)
                copied_syms = []

            input_ids = torch.tensor([qa_ids], dtype=torch.long, device=device)
            cache_pos = torch.arange(0, len(qa_ids), dtype=torch.long, device=device)
            out = None
            student_logits = None
            loss = None
            teacher_logits = None
            priv_clean_teacher_logits = None
            teacher_v_hidden: Dict[int, Any] = {}
            teacher_v_hidden_from_priv = False
            student_v_hidden: Dict[int, Any] = {}
            p10b_teacher_logits = None
            p10b_teacher_attn: Dict[int, Tuple[Any, Any]] = {}
            p10b_ans_q_indices = None
            p10b_cite_locked_here = False
            p10b_cite_idx = None
            p10b_cited_id_here = None
            chunk_slot_intervals: List[Tuple[str, int, int]] = []
            ans_h_start = max(0, len(q_ids) - 1)
            ans_h_end = max(ans_h_start, len(qa_ids) - 1)
            try:
                if use_p10b_distill_here:
                    try:
                        p_segs, p_cidx, p_mids = split_doc_ids_with_chunk_metadata(
                            tokenizer, doc_for_prompt, ex["question"], d_ids, use_chat_template=True
                        )
                        cur_p = 0
                        p_spans: List[Tuple[int, int]] = []
                        for sg in p_segs:
                            p_spans.append((cur_p, cur_p + len(sg)))
                            cur_p += len(sg)
                        for si in p_cidx:
                            if si < len(p_mids) and p_mids[si]:
                                st_p, en_p = p_spans[si]
                                chunk_slot_intervals.append((str(p_mids[si]), st_p, en_p))
                    except Exception:
                        chunk_slot_intervals = []
                    if not chunk_slot_intervals:
                        p10b_distill_skipped_no_chunks += 1
                        use_p10b_distill_here = False
                    else:
                        bias_mat, p10b_cite_idx, p10b_cited_id_here = build_p10b_teacher_bias_matrix(
                            torch,
                            d_len=d_len,
                            q_len=len(q_ids),
                            qa_len=len(qa_ids),
                            chunk_slot_intervals=chunk_slot_intervals,
                            rank0_id=pre_reorder_rank0_id,
                            answer_text=ex["answer"],
                            ans_offsets=ans_offsets,
                            device=device,
                            rank0_attn_bias=p10b_rank0_attn_bias,
                            rank0_head_ramp=p10b_rank0_head_ramp,
                            head_ramp_tokens=p10b_head_ramp_tokens,
                            slot0_damp=p10b_slot0_damp,
                            other_damp=p10b_other_damp,
                            cite_lock_head_ramp=p10b_cite_lock_head_ramp,
                            cite_lock_noncite_damp=p10b_cite_lock_noncite_damp,
                            required_doc_ids=req_doc_ids,
                        )
                        p10b_cite_locked_here = p10b_cite_idx is not None
                        p10b_ans_q_indices = torch.arange(
                            len(q_ids) - 1, len(qa_ids) - 1, dtype=torch.long, device=device
                        )
                        t_pos_ids = torch.arange(
                            d_len + p10b_decode_pos_shift,
                            d_len + p10b_decode_pos_shift + len(qa_ids),
                            dtype=torch.long,
                            device=device,
                        ).unsqueeze(0)
                        controller.set_off()
                        peft_model.eval()
                        use_p10b_adapter = (eff_p10b_teacher == "adapter") and teacher_uses_adapter
                        t_p10b_kv = None
                        t_p10b_out = None
                        try:
                            with torch.no_grad():
                                if use_p10b_adapter:
                                    peft_model.set_adapter("teacher")
                                    t_p10b_kv, _ = extract_doc_kv_pages_from_ids(
                                        peft_model, controller, d_ids, str(device), scope_layers
                                    )
                                    controller.set_concat_kv(
                                        t_p10b_kv,
                                        scope_layers,
                                        target_device=device,
                                        doc_logit_bias_vec=bias_mat,
                                    )
                                    if want_p10b_attn_terms:
                                        controller.set_attn_capture(
                                            global_attn_layers,
                                            query_indices=p10b_ans_q_indices,
                                            detach=True,
                                        )
                                    t_p10b_out = peft_model(
                                        input_ids=input_ids,
                                        position_ids=t_pos_ids,
                                        cache_position=cache_pos,
                                        use_cache=False,
                                    )
                                elif eff_p10b_teacher in ("base", "merged_init_base"):
                                    with peft_model.disable_adapter():
                                        t_p10b_kv, _ = extract_doc_kv_pages_from_ids(
                                            peft_model, controller, d_ids, str(device), scope_layers
                                        )
                                        controller.set_concat_kv(
                                            t_p10b_kv,
                                            scope_layers,
                                            target_device=device,
                                            doc_logit_bias_vec=bias_mat,
                                        )
                                        if want_p10b_attn_terms:
                                            controller.set_attn_capture(
                                                global_attn_layers,
                                                query_indices=p10b_ans_q_indices,
                                                detach=True,
                                            )
                                        t_p10b_out = peft_model(
                                            input_ids=input_ids,
                                            position_ids=t_pos_ids,
                                            cache_position=cache_pos,
                                            use_cache=False,
                                        )
                                else:
                                    t_p10b_kv, _ = extract_doc_kv_pages_from_ids(
                                        peft_model, controller, d_ids, str(device), scope_layers
                                    )
                                    controller.set_concat_kv(
                                        t_p10b_kv,
                                        scope_layers,
                                        target_device=device,
                                        doc_logit_bias_vec=bias_mat,
                                    )
                                    if want_p10b_attn_terms:
                                        controller.set_attn_capture(
                                            global_attn_layers,
                                            query_indices=p10b_ans_q_indices,
                                            detach=True,
                                        )
                                    t_p10b_out = peft_model(
                                        input_ids=input_ids,
                                        position_ids=t_pos_ids,
                                        cache_position=cache_pos,
                                        use_cache=False,
                                    )
                                if p10b_distill_logit_weight > 0.0 and t_p10b_out is not None:
                                    p10b_teacher_logits = t_p10b_out.logits.detach()
                                if want_p10b_attn_terms:
                                    p10b_teacher_attn = dict(controller.captured_attn_scores)
                        finally:
                            controller.set_off()
                            if use_p10b_adapter:
                                _restore_default_adapter_after_teacher()
                            peft_model.train()
                            del t_p10b_out, t_p10b_kv, bias_mat, t_pos_ids
                        if (not ex_text_rag) and doc_kv is not None:
                            controller.set_concat_kv(
                                doc_kv,
                                scope_layers,
                                target_device=device,
                                requires_kv_grad=(use_two_pass_vjp_here or w20_quant_margin_weight > 0.0),
                            )

                # Rank-1 Privileged Clean-Support-Only Text-RAG Super-Teacher (#739 / #740 / #864 P1-2):
                # Frozen teacher reads ONLY gold support blocks (S_required, zero distractors!)
                # while student reads full noisy u_shape MongrelKV page (S U N). Decoupled from
                # `priv_kl=0.0` so `--w20-v-hidden-kd-weight` still receives clean-support hidden
                # states unless `--w20-v-kd-teacher-source full_doc` is explicitly selected!
                if (
                    (
                        privileged_clean_support_kl_weight > 0.0
                        or (
                            w20_v_hidden_kd_weight > 0.0
                            and w20_v_kd_teacher_source == "clean_support"
                        )
                    )
                    and d_ids
                    and not ex_text_rag
                    and not is_abstain_ex_pre
                    and req_doc_ids
                ):
                    clean_sup_doc, n_dist_rm = _build_clean_support_only_doc(raw_uncompacted_doc, req_doc_ids)
                    if not clean_sup_doc:
                        clean_sup_doc, n_dist_rm = _build_clean_support_only_doc(pre_reorder_doc, req_doc_ids)
                    elif use_eval_packer:
                        # Format uncompacted required blocks with eval-matched headers (zero word compaction).
                        clean_sup_eval = _pack_doc_txt_with_eval_packer(
                            tokenizer,
                            clean_sup_doc,
                            0,
                            question=ex["question"],
                            answer=ex["answer"],
                            normalize_headers=normalize_train_mem_headers,
                            required_doc_ids=req_doc_ids,
                        )
                        if clean_sup_eval:
                            clean_sup_doc = clean_sup_eval
                    if clean_sup_doc:
                        try:
                            clean_d_ids, _ = build_paired_chat_token_ids(
                                tokenizer, clean_sup_doc, ex["question"]
                            )
                        except Exception:
                            clean_d_ids = []
                        if clean_d_ids and (
                            int(args.max_doc_tokens) <= 0 or len(clean_d_ids) <= int(args.max_doc_tokens) + 128
                        ):
                            controller.set_off()
                            peft_model.eval()
                            priv_full_ids = torch.tensor(
                                [clean_d_ids + qa_ids], dtype=torch.long, device=device
                            )
                            priv_hooks: List[Any] = []
                            try:
                                if w20_v_hidden_kd_weight > 0.0 and ans_h_end > ans_h_start:
                                    teacher_v_hidden, priv_hooks = _register_layer_hidden_capture_hooks(
                                        layers,
                                        global_attn_layers,
                                        slice_start=ans_h_start,
                                        slice_end=ans_h_end,
                                        tail_len=len(qa_ids),
                                        detach=True,
                                    )
                                with torch.no_grad():
                                    if teacher_uses_adapter:
                                        peft_model.set_adapter("teacher")
                                        tp_out = peft_model(input_ids=priv_full_ids, use_cache=False)
                                    else:
                                        with peft_model.disable_adapter():
                                            tp_out = peft_model(input_ids=priv_full_ids, use_cache=False)
                                    priv_clean_teacher_logits = (
                                        tp_out.logits[:, -len(qa_ids) :, :].detach().clone()
                                    )
                                    if teacher_v_hidden:
                                        teacher_v_hidden_from_priv = True
                                    priv_clean_distractors_removed_sum += int(n_dist_rm)
                                    del tp_out, priv_full_ids
                            finally:
                                for _hk in priv_hooks:
                                    _hk.remove()
                                if teacher_uses_adapter:
                                    _restore_default_adapter_after_teacher()
                                peft_model.train()
                            if (not ex_text_rag) and doc_kv is not None:
                                controller.set_concat_kv(
                                    doc_kv,
                                    scope_layers,
                                    target_device=device,
                                    requires_kv_grad=(use_two_pass_vjp_here or w20_quant_margin_weight > 0.0),
                                )

                if d_ids and teacher_kl_weight > 0.0 and not want_teacher_kl_here:
                    teacher_kl_abstain_skipped += 1
                want_full_rag_teacher = bool(
                    d_ids
                    and (
                        want_teacher_kl_here
                        or (
                            w20_v_hidden_kd_weight > 0.0
                            and not ex_text_rag
                            and not teacher_v_hidden
                            and ans_h_end > ans_h_start
                        )
                    )
                )
                if want_full_rag_teacher:
                    controller.set_off()
                    peft_model.eval()
                    t_src_d_ids = teacher_d_ids if (teacher_d_ids is not None and len(teacher_d_ids) > 0) else d_ids
                    full_ids = torch.tensor([t_src_d_ids + qa_ids], dtype=torch.long, device=device)
                    t_v_hooks: List[Any] = []
                    try:
                        if (
                            w20_v_hidden_kd_weight > 0.0
                            and not ex_text_rag
                            and not teacher_v_hidden
                            and ans_h_end > ans_h_start
                        ):
                            teacher_v_hidden, t_v_hooks = _register_layer_hidden_capture_hooks(
                                layers,
                                global_attn_layers,
                                slice_start=ans_h_start,
                                slice_end=ans_h_end,
                                tail_len=len(qa_ids),
                                detach=True,
                            )
                        with torch.no_grad():
                            if teacher_uses_adapter:
                                peft_model.set_adapter("teacher")
                                t_out = peft_model(input_ids=full_ids, use_cache=False)
                            else:
                                with peft_model.disable_adapter():
                                    t_out = peft_model(input_ids=full_ids, use_cache=False)
                            if want_teacher_kl_here or (
                                same_path_rag_kl_weight > 0.0
                                and not teacher_gold_first
                                and not is_abstain_ex_pre
                            ):
                                teacher_logits = t_out.logits[:, -len(qa_ids) :, :].detach().clone()
                            del t_out, full_ids
                    finally:
                        for _hk in t_v_hooks:
                            _hk.remove()
                        if teacher_uses_adapter:
                            _restore_default_adapter_after_teacher()
                        peft_model.train()
                    if (not ex_text_rag) and doc_kv is not None:
                        controller.set_concat_kv(
                            doc_kv,
                            scope_layers,
                            target_device=device,
                            requires_kv_grad=(use_two_pass_vjp_here or w20_quant_margin_weight > 0.0),
                        )
                if d_ids and ex_text_rag:
                    controller.set_off()
                    _assert_controller_matches_route(
                        controller, ex_text_rag=True, has_doc=True, context="student_main_forward"
                    )
                    rag_in = torch.tensor([d_ids + qa_ids], dtype=torch.long, device=device)
                    out = peft_model(input_ids=rag_in, use_cache=False)
                    student_logits = out.logits[:, -len(qa_ids) :, :]
                    del rag_in
                else:
                    _assert_controller_matches_route(
                        controller,
                        ex_text_rag=False,
                        has_doc=bool(d_ids),
                        context="student_main_forward",
                    )
                    if d_ids and want_live_doc_k and student_doc_inputs:
                        controller.set_doc_live_recompute(
                            student_doc_inputs,
                            quant_bits_by_layer=student_quant_bits_by_layer,
                        )
                    if use_p10b_distill_here and want_p10b_attn_terms and p10b_teacher_attn:
                        controller.set_attn_capture(
                            global_attn_layers,
                            query_indices=p10b_ans_q_indices,
                            detach=False,
                        )
                    s_v_hooks: List[Any] = []
                    try:
                        if (
                            w20_v_hidden_kd_weight > 0.0
                            and teacher_v_hidden
                            and ans_h_end > ans_h_start
                        ):
                            student_v_hidden, s_v_hooks = _register_layer_hidden_capture_hooks(
                                layers,
                                global_attn_layers,
                                slice_start=ans_h_start,
                                slice_end=ans_h_end,
                                tail_len=None,
                                detach=False,
                            )
                        out = peft_model(
                            input_ids=input_ids,
                            position_ids=pos_ids,
                            cache_position=cache_pos,
                            use_cache=False,
                        )
                    finally:
                        for _hk in s_v_hooks:
                            _hk.remove()
                    student_logits = out.logits
                eff_teacher_kl_weight_here = teacher_kl_weight if want_teacher_kl_here else 0.0
                tkl_strip_eos_here = bool(
                    want_teacher_kl_here
                    and teacher_logits is not None
                    and should_exclude_eos_from_teacher_kl(
                        source=str(ex.get("source") or ""),
                        eos_prose_only=w20_teacher_kl_eos_prose_only,
                    )
                )
                if tkl_strip_eos_here:
                    teacher_kl_eos_stripped_rows += 1
                loss, kl_val = _compute_weighted_ce_loss_with_offsets(
                    torch,
                    student_logits,
                    qa_ids,
                    ex["answer"],
                    ans_offsets,
                    len(q_ids),
                    copied_syms,
                    args.symbol_loss_weight,
                    teacher_logits=teacher_logits if want_teacher_kl_here else None,
                    teacher_kl_weight=eff_teacher_kl_weight_here,
                    teacher_kl_temp=teacher_kl_temp,
                    teacher_kl_exclude_eos_ids=eos_ids if tkl_strip_eos_here else None,
                )
                if loss is None or not math.isfinite(float(loss.detach())):
                    skip_reasons["non_finite_or_empty_loss"] += 1
                    continue
                priv_teacher_ce_fallback = False
                if (
                    (
                        privileged_clean_support_kl_weight > 0.0
                        or (teacher_v_hidden_from_priv and w20_v_hidden_kd_weight > 0.0)
                    )
                    and priv_clean_teacher_logits is not None
                    and not ex_text_rag
                ):
                    priv_valid_ids = [str(mid) for mid, _ in _split_mem_result_blocks(pre_reorder_doc)]
                    p_kl, p_kl_val, p_kl_stats = compute_privileged_clean_support_kl_loss(
                        torch,
                        student_logits,
                        priv_clean_teacher_logits,
                        qa_ids,
                        len(q_ids),
                        ans_offsets=ans_offsets,
                        answer_text=ex["answer"],
                        valid_chunk_ids=priv_valid_ids,
                        exclude_cite_prefix=True,
                        temp=teacher_kl_temp,
                        copied_symbols=copied_syms,
                        symbol_loss_weight=float(args.symbol_loss_weight),
                        share_ce_weight_denom=True,
                        exclude_eos_ids=eos_ids,
                        per_token_nll_tol=priv_kl_per_token_nll_tol_f,
                    )
                    if p_kl_stats.get("ce_fallback", 0.0) > 0.0:
                        priv_clean_kl_ce_fallback += 1
                        priv_teacher_ce_fallback = True
                    elif (
                        privileged_clean_support_kl_weight > 0.0
                        and p_kl is not None
                        and p_kl_val is not None
                        and math.isfinite(p_kl_val)
                    ):
                        loss = loss + float(privileged_clean_support_kl_weight) * p_kl.to(loss.dtype)
                        accum_priv_clean_kl_val += p_kl_val
                        accum_priv_clean_kl_count += 1
                        priv_clean_kl_applied += 1
                # P1-1: Never distill hidden states from a privileged teacher rejected by ce_fallback.
                if (
                    w20_v_hidden_kd_weight > 0.0
                    and student_v_hidden
                    and teacher_v_hidden
                    and not (teacher_v_hidden_from_priv and priv_teacher_ce_fallback)
                    and not ex_text_rag
                ):
                    v_kd_loss, v_kd_val, n_v_kd_layers = compute_v_hidden_kd_loss(
                        torch,
                        student_v_hidden,
                        teacher_v_hidden,
                        global_attn_layers,
                    )
                    if (
                        v_kd_loss is not None
                        and v_kd_val is not None
                        and n_v_kd_layers > 0
                        and math.isfinite(v_kd_val)
                    ):
                        loss = loss + float(w20_v_hidden_kd_weight) * v_kd_loss.to(loss.dtype)
                        accum_w20_v_hidden_kd_val += v_kd_val
                        accum_w20_v_hidden_kd_count += 1
                        w20_v_hidden_kd_applied += 1
                p10b_applied_here = False
                if use_p10b_distill_here and p10b_distill_logit_weight > 0.0 and p10b_teacher_logits is not None:
                    p10b_lkl, p10b_lkl_val = compute_weighted_p10b_logit_kl_loss(
                        torch,
                        student_logits,
                        p10b_teacher_logits,
                        qa_ids,
                        ex["answer"],
                        ans_offsets,
                        len(q_ids),
                        copied_syms,
                        args.symbol_loss_weight,
                        temp=p10b_distill_temp,
                    )
                    if p10b_lkl is not None and p10b_lkl_val is not None and math.isfinite(p10b_lkl_val):
                        loss = loss + float(p10b_distill_logit_weight) * p10b_lkl.to(loss.dtype)
                        accum_p10b_logit_kl_val += p10b_lkl_val
                        accum_p10b_logit_kl_count += 1
                        p10b_applied_here = True
                if use_p10b_distill_here and p10b_distill_attn_weight > 0.0 and p10b_teacher_attn:
                    p10b_akl, p10b_akl_val, n_akl_layers = compute_global_attention_kl_loss(
                        torch,
                        controller.captured_attn_scores,
                        p10b_teacher_attn,
                        global_attn_layers,
                    )
                    if n_akl_layers != len(global_attn_layers):
                        raise RuntimeError(
                            f"[mkv-lora] Expected attention KL on {len(global_attn_layers)} global layers "
                            f"{global_attn_layers}, got {n_akl_layers}"
                        )
                    if (
                        p10b_akl is not None
                        and p10b_akl_val is not None
                        and math.isfinite(p10b_akl_val)
                    ):
                        loss = loss + float(p10b_distill_attn_weight) * p10b_akl.to(loss.dtype)
                        accum_p10b_attn_kl_val += p10b_akl_val
                        accum_p10b_attn_kl_count += 1
                        p10b_applied_here = True
                if (
                    use_p10b_distill_here
                    and (w20_attn_gate_kl_weight > 0.0 or w20_attn_pairwise_odds_weight > 0.0)
                    and p10b_teacher_attn
                ):
                    decomp_l, dg_val, do_val = compute_decomposed_memory_attn_loss(
                        torch,
                        controller.captured_attn_scores,
                        p10b_teacher_attn,
                        global_attn_layers,
                        doc_len=d_len,
                        gate_kl_weight=w20_attn_gate_kl_weight,
                        pairwise_odds_weight=w20_attn_pairwise_odds_weight,
                        chunk_slot_intervals=chunk_slot_intervals,
                        rank0_id=pre_reorder_rank0_id,
                        cited_id=p10b_cited_id_here,
                        cite_close_qa_idx=p10b_cite_idx,
                        q_start_offset=len(q_ids) - 1,
                        head_ramp_tokens=p10b_head_ramp_tokens,
                        gate_kl_evidence_only=w20_gate_kl_evidence_only,
                    )
                    if decomp_l is not None and math.isfinite(float(decomp_l.detach())):
                        loss = loss + decomp_l.to(loss.dtype)
                        if dg_val is not None and math.isfinite(dg_val):
                            accum_w20_gate_kl_val += dg_val
                            accum_w20_gate_kl_count += 1
                        if do_val is not None and math.isfinite(do_val):
                            accum_w20_odds_val += do_val
                            accum_w20_odds_count += 1
                        p10b_applied_here = True
                if p10b_applied_here:
                    p10b_distill_applied += 1
                    if p10b_cite_locked_here:
                        p10b_distill_cite_lock_rows += 1
                is_abstain_ex = _is_abstention_example(ex)
                if (
                    anti_echo_weight > 0.0
                    and d_ids
                    and echo_tok_ids
                    and not ex["answer"].lstrip().startswith("<")
                    and ans_ids[0] not in echo_tok_ids
                ):
                    ul_echo = compute_unlikelihood_term(torch, student_logits[0, len(q_ids) - 1, :], echo_tok_ids)
                    if math.isfinite(float(ul_echo.detach())):
                        loss = loss + anti_echo_weight * ul_echo
                        anti_echo_applied += 1
                bare_cite_direct_hit = False
                if anti_bare_cite_eos_weight > 0.0 and d_ids:
                    cite_end_idx = _leading_cite_close_token_pos(ex["answer"], ans_offsets)
                    if cite_end_idx is not None and (len(q_ids) + cite_end_idx) < int(student_logits.shape[1]):
                        ul_cite = compute_unlikelihood_term(torch, student_logits[0, len(q_ids) + cite_end_idx, :], eos_ids)
                        if math.isfinite(float(ul_cite.detach())):
                            loss = loss + anti_bare_cite_eos_weight * ul_cite
                            anti_bare_cite_applied += 1
                            bare_cite_direct_hit = True
                gold_words = _count_answer_body_words_without_leading_cites(ex.get("answer") or "")
                raw_gold_words = len(str(ex.get("answer") or "").split())
                if should_apply_short_qa_eos(
                    short_qa_eos_weight=short_qa_eos_weight,
                    has_doc=bool(d_ids),
                    is_abstain_ex=is_abstain_ex,
                    gold_words=gold_words,
                    max_body_words=w20_direct_eos_max_body_words,
                    source=str(ex.get("source") or ""),
                    prose_only=w20_concise_losses_prose_only,
                    skip_compound=w20_direct_eos_skip_compound,
                    answer_text=ex["answer"],
                    copied_symbols=copied_syms,
                ):
                    eos_pred_pos = len(qa_ids) - 2
                    if eos_pred_pos >= len(q_ids) - 1 and eos_pred_pos < int(student_logits.shape[1]):
                        logits_eos = student_logits[0, eos_pred_pos, :].float()
                        probs_eos = F.softmax(logits_eos, dim=-1)
                        p_eos_val = float(probs_eos[eos_ids].sum().detach())
                        if math.isfinite(p_eos_val) and p_eos_val < 0.5:
                            masked_logits = logits_eos.detach().clone()
                            for eid in eos_ids:
                                if 0 <= int(eid) < masked_logits.numel():
                                    masked_logits[int(eid)] = float("-inf")
                            k_top = min(8, int(masked_logits.numel()))
                            if k_top > 0:
                                top_non_eos = [int(x) for x in torch.topk(masked_logits, k=k_top).indices.tolist()]
                                ul_short = compute_unlikelihood_term(torch, student_logits[0, eos_pred_pos, :], top_non_eos)
                                if math.isfinite(float(ul_short.detach())):
                                    loss = loss + short_qa_eos_weight * ul_short
                                    short_qa_eos_applied += 1
                if should_apply_w20_direct_eos(
                    w20_direct_eos_margin_weight=w20_direct_eos_margin_weight,
                    has_doc=bool(d_ids),
                    is_abstain_ex=is_abstain_ex,
                    gold_words=gold_words,
                    max_body_words=w20_direct_eos_max_body_words,
                    source=str(ex.get("source") or ""),
                    prose_only=w20_concise_losses_prose_only,
                    skip_compound=w20_direct_eos_skip_compound,
                    answer_text=ex["answer"],
                    copied_symbols=copied_syms,
                ):
                    eos_pred_pos = len(qa_ids) - 2
                    if eos_pred_pos >= len(q_ids) - 1 and eos_pred_pos < int(student_logits.shape[1]):
                        eos_m_loss, eos_m_val = compute_w20_direct_eos_margin_loss(
                            torch,
                            student_logits[0, eos_pred_pos, :],
                            eos_ids,
                            should_stop=True,
                            gamma=w20_direct_eos_margin_gamma,
                        )
                        if eos_m_loss is not None and eos_m_val is not None and math.isfinite(eos_m_val):
                            loss = loss + float(w20_direct_eos_margin_weight) * eos_m_loss.to(loss.dtype)
                            w20_direct_eos_margin_applied += 1
                if should_apply_w20_onset_ce(
                    w20_first_factual_onset_ce_weight=w20_first_factual_onset_ce_weight,
                    has_doc=bool(d_ids),
                    is_abstain_ex=is_abstain_ex,
                    has_pre_reorder_doc=bool(pre_reorder_doc),
                    source=str(ex.get("source") or ""),
                    prose_only=w20_concise_losses_prose_only,
                    skip_compound=w20_direct_eos_skip_compound,
                    answer_text=ex["answer"],
                ):
                    onset_valid_ids = [
                        str(mid) for mid, _ in _split_mem_result_blocks(pre_reorder_doc)
                    ]
                    onset_loss, onset_val, _onset_st = compute_w20_first_factual_onset_ce_loss(
                        torch,
                        student_logits,
                        qa_ids,
                        len(q_ids),
                        ans_offsets=ans_offsets,
                        answer_text=ex["answer"],
                        valid_chunk_ids=onset_valid_ids,
                        eos_token_ids=eos_ids,
                        max_body_words=w20_onset_max_body_words,
                        n_onset_tokens=2,
                    )
                    if onset_loss is not None and onset_val is not None and math.isfinite(onset_val):
                        loss = loss + float(w20_first_factual_onset_ce_weight) * onset_loss.to(loss.dtype)
                        w20_first_factual_onset_ce_applied += 1
                if w20_abstain_token2_margin_weight > 0.0 and is_abstain_ex:
                    tok2_loss, tok2_val, _tok2_st = compute_w20_abstain_token2_margin_loss(
                        torch,
                        student_logits,
                        len(q_ids),
                        qa_ids,
                        answer_text=ex["answer"],
                        cannot_token_id=w20_abstain_tok2_cannot_id,
                        do_token_id=w20_abstain_tok2_do_id,
                        gamma=1.0,
                    )
                    if tok2_loss is not None and tok2_val is not None and math.isfinite(tok2_val):
                        loss = loss + float(w20_abstain_token2_margin_weight) * tok2_loss.to(loss.dtype)
                        w20_abstain_token2_margin_applied += 1
                if should_apply_long_ans_anti_eos(
                    long_ans_anti_eos_weight=long_ans_anti_eos_weight,
                    has_doc=bool(d_ids),
                    is_abstain_ex=is_abstain_ex,
                    gold_words=gold_words,
                    min_words=long_ans_anti_eos_min_words,
                ):
                    start_p = len(q_ids)
                    end_p = min(len(qa_ids) - 2, int(student_logits.shape[1]))
                    if end_p > start_p:
                        n_int = end_p - start_p
                        if n_int <= 8:
                            pos_list = list(range(start_p, end_p))
                        else:
                            pos_list = [start_p + int(round(i * (n_int - 1) / 7.0)) for i in range(8)]
                        ul_terms = [compute_unlikelihood_term(torch, student_logits[0, p_idx, :], eos_ids) for p_idx in pos_list]
                        ul_long = torch.stack(ul_terms).mean()
                        if math.isfinite(float(ul_long.detach())):
                            loss = loss + long_ans_anti_eos_weight * ul_long
                            long_ans_anti_eos_applied += 1
                if slot0_distractor_ul_weight > 0.0 and d_ids and not is_abstain_ex and safe_doc:
                    bad_lits = _extract_slot0_distractor_literals(safe_doc, ex["answer"])
                    if bad_lits:
                        # Exclude every token ID appearing in ans_ids OR in any copied gold symbol.
                        protected_tids: set[int] = set(ans_ids)
                        for gsym in copied_syms:
                            for gtid in tokenizer(gsym, add_special_tokens=False).input_ids:
                                protected_tids.add(int(gtid))
                        bad_tids: List[int] = []
                        seen_bt: set[int] = set()
                        for bl in bad_lits:
                            for tid in tokenizer(bl, add_special_tokens=False).input_ids:
                                itid = int(tid)
                                if itid not in seen_bt and itid not in eos_ids and itid not in protected_tids:
                                    seen_bt.add(itid)
                                    bad_tids.append(itid)
                        if bad_tids:
                            start_p = len(q_ids) - 1
                            end_p = min(len(qa_ids) - 1, int(student_logits.shape[1]))
                            if end_p > start_p:
                                n_pos = end_p - start_p
                                pos_list = (
                                    list(range(start_p, end_p))
                                    if n_pos <= 6
                                    else [start_p + int(round(i * (n_pos - 1) / 5.0)) for i in range(6)]
                                )
                                ul_s0_terms = [
                                    compute_unlikelihood_term(torch, student_logits[0, p_idx, :], bad_tids)
                                    for p_idx in pos_list
                                ]
                                ul_s0 = torch.stack(ul_s0_terms).mean()
                                if math.isfinite(float(ul_s0.detach())):
                                    loss = loss + slot0_distractor_ul_weight * ul_s0
                                    slot0_distractor_ul_applied += 1
                if slot0_cite_ul_weight > 0.0 and d_ids and not is_abstain_ex and safe_doc:
                    cite_tgt = _extract_slot0_cite_decoy_target(safe_doc, ex["answer"])
                    if cite_tgt is not None:
                        c_st, c_en, gold_id_s, decoy_id_s = cite_tgt
                        gold_digit_tids = [int(t) for t in tokenizer(gold_id_s, add_special_tokens=False).input_ids]
                        decoy_digit_tids = [int(t) for t in tokenizer(decoy_id_s, add_special_tokens=False).input_ids]
                        gold_id_pos = [
                            ti for ti, (os_i, oe_i) in enumerate(ans_offsets) if oe_i > c_st and os_i < c_en
                        ]
                        cite_ul_terms = []
                        for k_i, ti in enumerate(gold_id_pos):
                            pred_pos = len(q_ids) + ti - 1
                            if pred_pos < 0 or pred_pos >= int(student_logits.shape[1]):
                                continue
                            gold_tid = int(ans_ids[ti]) if ti < len(ans_ids) else -1
                            decoy_cand = [
                                dt for dt in (
                                    [decoy_digit_tids[k_i]] if k_i < len(decoy_digit_tids) else decoy_digit_tids
                                )
                                if dt != gold_tid and dt not in eos_ids
                            ]
                            if decoy_cand:
                                cite_ul_terms.append(
                                    compute_unlikelihood_term(torch, student_logits[0, pred_pos, :], decoy_cand)
                                )
                        if cite_ul_terms:
                            ul_c0 = torch.stack(cite_ul_terms).mean()
                            if math.isfinite(float(ul_c0.detach())):
                                loss = loss + slot0_cite_ul_weight * ul_c0
                                slot0_cite_ul_applied += 1
                if within_gold_sibling_ul_weight > 0.0 and d_ids and not is_abstain_ex and safe_doc:
                    sib_lits = _extract_within_gold_sibling_literals(
                        safe_doc, ex["answer"], extra_fact_spans=ex.get("fact_spans")
                    )
                    if sib_lits:
                        protected_tids_sib: set[int] = set(ans_ids)
                        for gsym in copied_syms:
                            for gtid in tokenizer(gsym, add_special_tokens=False).input_ids:
                                protected_tids_sib.add(int(gtid))
                        sib_tids: List[int] = []
                        seen_st: set[int] = set()
                        for sl in sib_lits:
                            variants = (sl, " " + sl) if (sl.isdigit() or len(sl) <= 6) else (sl,)
                            for sv in variants:
                                for tid in tokenizer(sv, add_special_tokens=False).input_ids:
                                    itid = int(tid)
                                    if itid not in seen_st and itid not in eos_ids and itid not in protected_tids_sib:
                                        seen_st.add(itid)
                                        sib_tids.append(itid)
                        if sib_tids:
                            start_p = len(q_ids) - 1
                            end_p = min(len(qa_ids) - 1, int(student_logits.shape[1]))
                            if end_p > start_p:
                                n_pos = end_p - start_p
                                pos_list = (
                                    list(range(start_p, end_p))
                                    if n_pos <= 6
                                    else [start_p + int(round(i * (n_pos - 1) / 5.0)) for i in range(6)]
                                )
                                ul_sib_terms = [
                                    compute_unlikelihood_term(torch, student_logits[0, p_idx, :], sib_tids)
                                    for p_idx in pos_list
                                ]
                                ul_sib = torch.stack(ul_sib_terms).mean()
                                if math.isfinite(float(ul_sib.detach())):
                                    loss = loss + within_gold_sibling_ul_weight * ul_sib
                                    within_gold_sibling_ul_applied += 1
                if should_apply_cf_unlikelihood(
                    cf_unlikelihood_weight,
                    has_doc=bool(d_ids),
                    is_abstain_ex=bool(is_abstain_ex),
                    is_raw_qa_row=bool(is_raw_qa_row),
                    forbidden_values=ex.get("forbidden_values"),
                ):
                    cf_targets_by_pos = resolve_cf_forbidden_targets_by_pos(
                        tokenizer,
                        ex.get("forbidden_values") or (),
                        qa_ids,
                        len(q_ids),
                        ans_text=ex["answer"],
                        ans_offsets=ans_offsets,
                        eos_ids=eos_ids,
                        max_logit_pos=int(student_logits.shape[1]),
                    )
                    if cf_targets_by_pos:
                        ul_cf_terms = [
                            compute_unlikelihood_term(torch, student_logits[0, p_idx, :], f_tids)
                            for p_idx, f_tids in sorted(cf_targets_by_pos.items())
                        ]
                        ul_cf_forb = torch.stack(ul_cf_terms).mean()
                        if math.isfinite(float(ul_cf_forb.detach())):
                            loss = loss + cf_unlikelihood_weight * ul_cf_forb
                            cf_unlikelihood_applied += 1
                has_live_doc_for_qmargin = bool(
                    use_two_pass_vjp_here
                    or (want_live_doc_k and bool(getattr(controller, "last_live_doc_kv", None)))
                    or w20_quant_margin_allow_detached_doc
                )
                if (
                    w20_quant_margin_weight > 0.0
                    and d_ids
                    and not ex_text_rag
                    and not is_abstain_ex
                    and has_live_doc_for_qmargin
                ):
                    qmargin_kvs: List[Tuple[Any, int]] = []
                    # P1-05: Use either explicit hypothetical deploy bits OR the exact realized
                    # per-layer K/V bitwidth map of this forward (including 16 on BF16 draws so
                    # BF16 draws never silently fall back to min(q_bits_pool)).
                    active_qmap = (
                        w20_quant_margin_deploy_bits
                        if w20_quant_margin_deploy_bits is not None
                        else student_quant_bits_by_layer
                    )
                    # P1-2: Under W19 `set_doc_live_recompute`, `student_logits` reads the live
                    # recomputed `(dk_live, dv_live)` captured in `controller.last_live_doc_kv`
                    # (bypassing `controller.doc_kv_leaves`); feed the connected tensors!
                    kv_source = (
                        controller.last_live_doc_kv
                        if (want_live_doc_k and getattr(controller, "last_live_doc_kv", None))
                        else controller.doc_kv_leaves
                    )
                    for li_q, (k_leaf, v_leaf) in sorted(kv_source.items()):
                        b_spec = active_qmap.get(int(li_q), (16, 16))
                        kb, vb = normalize_layer_kv_bits(b_spec)
                        qmargin_kvs.append((k_leaf, kb))
                        qmargin_kvs.append((v_leaf, vb))
                    has_quantized_kv_for_margin = any(b < 16 for _, b in qmargin_kvs)
                    qm_loss, qm_val, _qm_stats = (
                        compute_w20_quant_cell_margin_stability_loss(
                            torch,
                            student_logits,
                            qa_ids,
                            len(q_ids),
                            kv_tensors_with_bits=qmargin_kvs,
                            tau=w20_quant_margin_tau,
                            alpha=w20_quant_margin_alpha,
                        )
                        if has_quantized_kv_for_margin
                        else (None, None, {})
                    )
                    if qm_loss is not None and qm_val is not None and math.isfinite(qm_val):
                        loss = loss + float(w20_quant_margin_weight) * qm_loss.to(loss.dtype)
                        accum_w20_quant_margin_val += qm_val
                        accum_w20_quant_margin_count += 1
                if (
                    w20_abstention_brier_weight > 0.0
                    and not ex_text_rag
                    and w20_abstain_first_token_ids
                    and len(qa_ids) > len(q_ids)
                ):
                    apply_brier = bool(is_abstain_ex) or bool(w20_abstention_brier_all_positives) or (
                        is_hard_positive_sparse_needle_example(
                            ex, pre_reorder_doc, is_abstain_ex=is_abstain_ex
                        )
                    )
                    if apply_brier:
                        y_abs_target = 1.0 if is_abstain_ex else 0.0
                        brier_cite_pos: Optional[int] = None
                        brier_post_cite_gold_tid: Optional[int] = None
                        if w20_brier_post_cite_weight > 0.0 and not is_abstain_ex and pre_reorder_doc:
                            # P1-2 (#781/#783): Use anchored LAST leading `[mem:ID]` citation helper
                            # (never first cite anywhere / trailing cite!) and require a non-EOS
                            # factual token immediately after it.
                            valid_brier_ids = [
                                str(mid) for mid, _ in _split_mem_result_blocks(pre_reorder_doc)
                            ]
                            lead_cite_tok = _find_anchored_leading_cite_close_token_pos(
                                ex["answer"], ans_offsets, valid_brier_ids
                            )
                            if lead_cite_tok is not None:
                                b_cand = len(q_ids) + int(lead_cite_tok)
                                if 0 <= b_cand and (b_cand + 1) < len(qa_ids):
                                    cand_next_tid = int(qa_ids[b_cand + 1])
                                    if cand_next_tid not in set(int(e) for e in eos_ids):
                                        brier_cite_pos = b_cand
                                        brier_post_cite_gold_tid = cand_next_tid
                        brier_loss, brier_val, brier_stats = compute_w20_abstention_brier_loss(
                            torch,
                            student_logits,
                            len(q_ids),
                            y_abstain=y_abs_target,
                            abstain_first_token_ids=w20_abstain_first_token_ids,
                            gold_first_token_id=int(qa_ids[len(q_ids)]),
                            skip_on_positive_token_collision=True,
                            post_cite_pos=brier_cite_pos,
                            post_cite_weight=w20_brier_post_cite_weight,
                            post_cite_abstain_token_ids=(
                                w20_post_cite_abstain_token_ids
                                if w20_post_cite_abstain_token_ids
                                else None
                            ),
                            post_cite_gold_token_id=brier_post_cite_gold_tid,
                        )
                        if brier_stats.get("skipped_token_collision", 0.0) > 0.0:
                            w20_abstain_brier_skipped_collision += 1
                        elif brier_stats.get("skipped_abstain_opening_mismatch", 0.0) > 0.0:
                            w20_abstain_brier_skipped_opening_mismatch += 1
                        elif brier_loss is not None and brier_val is not None and math.isfinite(brier_val):
                            eff_brier_w = float(w20_abstention_brier_weight) * resolve_w20_brier_ins_weight(
                                source=str(ex.get("source") or ""),
                                is_abstain_ex=is_abstain_ex,
                                default_ins_weight=w20_abstention_brier_ins_weight,
                                dialogue_ins_weight=w20_brier_dialogue_ins_weight,
                            )
                            loss = loss + eff_brier_w * brier_loss.to(loss.dtype)
                            accum_w20_abstain_brier_val += brier_val
                            accum_w20_abstain_brier_count += 1
                            if brier_stats.get("post_cite_applied", 0.0) > 0.0:
                                w20_abstain_brier_post_cite_applied += 1
                            if is_abstain_ex:
                                w20_abstain_brier_insufficient_applied += 1
                                w20_abstain_brier_insufficient_loss_sum += brier_val
                                w20_abstain_p_insufficient_sum += float(brier_stats.get("p_abstain", 0.0))
                            else:
                                w20_abstain_brier_hard_pos_applied += 1
                                w20_abstain_brier_hard_pos_loss_sum += brier_val
                                w20_abstain_p_hard_pos_sum += float(brier_stats.get("p_abstain", 0.0))
                # P0-01: Immediate backward frees this microbatch graph before next forward!
                ex_loss_val = float(loss.detach())
                accum_loss_val += ex_loss_val
                if kl_val is not None and math.isfinite(kl_val):
                    accum_kl_val += kl_val
                    accum_kl_count += 1
                loss.backward()
                # Clear attention-capture & live-doc-recompute hooks AFTER loss.backward() so
                # gradient-checkpointed recomputation sees the exact same forward path, while
                # downstream auxiliary passes cannot index out-of-bounds.
                controller.set_attn_capture(None)
                controller.set_doc_live_recompute(None)
                if use_two_pass_vjp_here:
                    vjp_grads = controller.consume_doc_kv_grads()
                    replay_doc_kv_vjp(
                        peft_model,
                        controller,
                        d_ids,
                        str(device),
                        scope_layers,
                        vjp_grads,
                    )
                    # Restore detached doc_kv for any downstream auxiliary forward passes.
                    if (not ex_text_rag) and doc_kv is not None:
                        controller.set_concat_kv(doc_kv, scope_layers, target_device=device)
                elif controller.doc_kv_leaves:
                    controller.consume_doc_kv_grads()
                    if (not ex_text_rag) and doc_kv is not None:
                        controller.set_concat_kv(doc_kv, scope_layers, target_device=device)
                del student_v_hidden, teacher_v_hidden, priv_clean_teacher_logits
                valid_count += 1
                if ex_quant_bit_key is not None:
                    window_quantize_kv_bit_counts[ex_quant_bit_key] += 1
                if draw_nearmiss:
                    step_nearmiss_valid += 1
                else:
                    step_base_valid += 1
                window_tracker.record_microbatch(
                    ex["source"],
                    is_abstain=bool(is_abstain_ex),
                    is_nearmiss=bool(draw_nearmiss),
                    route=("text" if ex_text_rag else "kv"),
                    loss_val=ex_loss_val,
                )

                # Opt-in Same-Path Text-RAG Preservation Anchor (`opencode` #1):
                # Backprops through the student's OWN full Text-RAG forward anchored to frozen
                # CleanRAG Text-RAG logits to preserve shared SWA/MLP in-context reading.
                if (
                    same_path_rag_kl_weight > 0.0
                    and d_ids
                    and not ex_text_rag
                    and not is_abstain_ex
                    and same_path_rag_kl_prob > 0.0
                    and rng.random() < same_path_rag_kl_prob
                ):
                    sp_full_ids = torch.tensor([d_ids + qa_ids], dtype=torch.long, device=device)
                    sp_t_logits = teacher_logits if (teacher_logits is not None and not teacher_gold_first) else None
                    try:
                        controller.set_off()
                        if sp_t_logits is None:
                            peft_model.eval()
                            try:
                                with torch.no_grad():
                                    if teacher_uses_adapter:
                                        peft_model.set_adapter("teacher")
                                        sp_t_out = peft_model(input_ids=sp_full_ids, use_cache=False)
                                    else:
                                        with peft_model.disable_adapter():
                                            sp_t_out = peft_model(input_ids=sp_full_ids, use_cache=False)
                                    sp_t_logits = sp_t_out.logits[:, -len(qa_ids) :, :].detach().clone()
                                    del sp_t_out
                            finally:
                                if teacher_uses_adapter:
                                    _restore_default_adapter_after_teacher()
                                peft_model.train()
                        sp_strip_eos = should_strip_same_path_rag_kl_eos(
                            source=str(ex.get("source") or ""),
                            gold_words=gold_words,
                            concise_max_words=min(8, w20_direct_eos_max_body_words),
                        )
                        sp_labels = (
                            _build_same_path_rag_kl_labels(len(q_ids), ans_ids, eos_ids)
                            if sp_strip_eos
                            else _build_same_path_rag_kl_labels(
                                len(q_ids), ans_ids, eos_ids, strip_final_eos=False
                            )
                        )
                        sp_active = torch.tensor([sp_labels], dtype=torch.long, device=device)[:, 1:] != -100
                        if bool(sp_active.any()):
                            sp_s_out = peft_model(input_ids=sp_full_ids, use_cache=False)
                            sp_s_logits = sp_s_out.logits[:, -len(qa_ids) :, :]
                            sp_kl, sp_kl_val = _compute_prior_anchor_kl(
                                torch, sp_s_logits, sp_t_logits, sp_active, temp=teacher_kl_temp
                            )
                            if sp_kl is not None and sp_kl_val is not None and math.isfinite(sp_kl_val):
                                (float(same_path_rag_kl_weight) * sp_kl).backward()
                                accum_same_path_rag_kl_val += sp_kl_val
                                accum_same_path_rag_kl_count += 1
                                same_path_rag_kl_applied += 1
                            del sp_s_out, sp_s_logits, sp_kl
                        del sp_active
                    finally:
                        del sp_full_ids
                        sp_t_logits = None
                        if (not ex_text_rag) and doc_kv is not None:
                            controller.set_concat_kv(doc_kv, scope_layers, target_device=device)
                        else:
                            controller.set_off()

                # Counterfactual `[mem:ID]` bare-cite EOS UL when gold answer does not start with `[mem:ID]`.
                if (
                    anti_bare_cite_eos_weight > 0.0
                    and not bare_cite_direct_hit
                    and d_ids
                    and not is_abstain_ex
                    and anti_bare_cite_cf_prob > 0.0
                    and rng.random() < anti_bare_cite_cf_prob
                ):
                    pre_doc_ids = {str(mid) for mid, _ in _split_mem_result_blocks(pre_reorder_doc)}
                    ans_cited_ids = _MEM_CITE_ID_RE.findall(ex["answer"] or "")
                    cf_mem_id = next((cid for cid in ans_cited_ids if cid in pre_doc_ids), None)
                    if not cf_mem_id:
                        cf_mem_id = extract_first_mem_id_from_doc(pre_reorder_doc)
                    if cf_mem_id:
                        cite_prefix_ids = [
                            int(x) for x in tokenizer(f"[mem:{cf_mem_id}]", add_special_tokens=False).input_ids
                        ]
                        cf_qa_ids = q_ids + cite_prefix_ids
                        if cite_prefix_ids and len(cf_qa_ids) <= args.max_qa_tokens:
                            if ex_text_rag:
                                controller.set_off()
                                _assert_controller_matches_route(
                                    controller,
                                    ex_text_rag=True,
                                    has_doc=True,
                                    context="anti_bare_cite_cf",
                                )
                                cf_in = torch.tensor([d_ids + cf_qa_ids], dtype=torch.long, device=device)
                                cf_out = peft_model(input_ids=cf_in, use_cache=False)
                                cf_pos = cf_cp = None
                            else:
                                _assert_controller_matches_route(
                                    controller,
                                    ex_text_rag=False,
                                    has_doc=True,
                                    context="anti_bare_cite_cf",
                                )
                                cf_in = torch.tensor([cf_qa_ids], dtype=torch.long, device=device)
                                cf_pos = torch.arange(d_len, d_len + len(cf_qa_ids), dtype=torch.long, device=device).unsqueeze(0)
                                cf_cp = torch.arange(0, len(cf_qa_ids), dtype=torch.long, device=device)
                                cf_out = peft_model(
                                    input_ids=cf_in,
                                    position_ids=cf_pos,
                                    cache_position=cf_cp,
                                    use_cache=False,
                                )
                            ul_cf_cite = anti_bare_cite_eos_weight * compute_unlikelihood_term(
                                torch, cf_out.logits[0, -1, :], eos_ids
                            )
                            if math.isfinite(float(ul_cf_cite.detach())):
                                ul_cf_cite.backward()
                                anti_bare_cite_applied += 1
                                anti_bare_cite_cf_applied += 1
                            del cf_out, ul_cf_cite, cf_in, cf_pos, cf_cp

                # Wave 9 T1: Prefix-conditioned refusal-template UL on answerable rows (skipping token 0 "I").
                if (
                    anti_refusal_weight > 0.0
                    and d_ids
                    and not is_abstain_ex
                    and refusal_prefix_id_lists
                    and anti_refusal_prob > 0.0
                    and rng.random() < anti_refusal_prob
                ):
                    refusal_prefix_ids = (
                        refusal_prefix_id_lists[0]
                        if len(refusal_prefix_id_lists) == 1
                        else rng.choice(refusal_prefix_id_lists)
                    )
                    ref_qa_ids = q_ids + refusal_prefix_ids[:-1]
                    if len(ref_qa_ids) <= args.max_qa_tokens:
                        if ex_text_rag:
                            controller.set_off()
                            _assert_controller_matches_route(
                                controller,
                                ex_text_rag=True,
                                has_doc=True,
                                context="anti_refusal",
                            )
                            ref_in = torch.tensor([d_ids + ref_qa_ids], dtype=torch.long, device=device)
                            ref_out = peft_model(input_ids=ref_in, use_cache=False)
                            ref_logits = ref_out.logits[:, -len(ref_qa_ids) :, :]
                            ref_pos = ref_cp = None
                        else:
                            _assert_controller_matches_route(
                                controller,
                                ex_text_rag=False,
                                has_doc=True,
                                context="anti_refusal",
                            )
                            ref_in = torch.tensor([ref_qa_ids], dtype=torch.long, device=device)
                            ref_pos = torch.arange(d_len, d_len + len(ref_qa_ids), dtype=torch.long, device=device).unsqueeze(0)
                            ref_cp = torch.arange(0, len(ref_qa_ids), dtype=torch.long, device=device)
                            ref_out = peft_model(
                                input_ids=ref_in,
                                position_ids=ref_pos,
                                cache_position=ref_cp,
                                use_cache=False,
                            )
                            ref_logits = ref_out.logits
                        ref_ul_terms = [
                            compute_unlikelihood_term(
                                torch,
                                ref_logits[0, len(q_ids) + k, :],
                                [refusal_prefix_ids[k + 1]],
                            )
                            for k in range(len(refusal_prefix_ids) - 1)
                        ]
                        ul_ref = anti_refusal_weight * torch.stack(ref_ul_terms).mean()
                        if math.isfinite(float(ul_ref.detach())):
                            ul_ref.backward()
                            anti_refusal_applied += 1
                        del ref_out, ref_logits, ref_ul_terms, ul_ref, ref_in, ref_pos, ref_cp

                # Opt-in Wave 7A contrastive evidence-dependent binding loss over (K+, K-, optional K^pi).
                if (
                    contrastive_binding_weight > 0.0
                    and d_ids
                    and not ex_text_rag
                    and doc_kv is not None
                    and not is_abstain_ex
                    and rng.random() < contrastive_binding_prob
                ):
                    cb_pair = build_counterfactual_sibling_pair(safe_doc, ex["answer"], rng)
                    if cb_pair is not None:
                        doc_neg, ans_neg, lit_a, lit_b = cb_pair
                        div_info = find_first_divergent_token_ids(tokenizer, ex["answer"], ans_neg)
                        if div_info is not None:
                            prefix_len, tok_a, tok_b = div_info
                            pref_ids = ans_ids[:prefix_len]
                            bind_qa_ids = q_ids + pref_ids
                            if len(bind_qa_ids) >= 1 and len(bind_qa_ids) <= args.max_qa_tokens:
                                neg_d_ids, neg_q_ids = build_paired_chat_token_ids(
                                    tokenizer, doc_neg, ex["question"]
                                )
                                neg_qa_ids = neg_q_ids + pref_ids
                                if neg_d_ids and len(neg_qa_ids) <= args.max_qa_tokens:
                                    b_in_p = torch.tensor([bind_qa_ids], dtype=torch.long, device=device)
                                    b_pos_p = torch.arange(d_len, d_len + len(bind_qa_ids), dtype=torch.long, device=device).unsqueeze(0)
                                    b_cp_p = torch.arange(0, len(bind_qa_ids), dtype=torch.long, device=device)
                                    b_in_n = torch.tensor([neg_qa_ids], dtype=torch.long, device=device)
                                    b_cp_n = torch.arange(0, len(neg_qa_ids), dtype=torch.long, device=device)
                                    neg_kv = None
                                    shuf_kv = None
                                    try:
                                        peft_model.eval()
                                        with torch.no_grad():
                                            neg_kv, neg_d_len = extract_doc_kv_pages_from_ids(
                                                peft_model, controller, neg_d_ids, str(device), scope_layers
                                            )
                                        peft_model.train()
                                        # Apply the exact same quantization decision used on K+ (doc_kv) so
                                        # contrastive binding loss cannot exploit BF16-vs-INT4 noise differences.
                                        q_kind, q_val = doc_kv_quant_mode
                                        if q_kind == "profile":
                                            bprof_name, bprof_map = q_val
                                            neg_kv = quantize_pages_per_layer(
                                                neg_kv, scope_layers, default_bits=8, layer_bits_override=bprof_map
                                            )
                                            window_quantize_kv_bit_counts[f"neg_profile:{bprof_name}"] += 1
                                        elif q_kind == "mixed_explicit":
                                            neg_kv = quantize_pages_per_layer(
                                                neg_kv, scope_layers, default_bits=8, layer_bits_override=q_val
                                            )
                                        elif q_kind == "bits":
                                            neg_kv = _quantize_pages(neg_kv, scope_layers, q_val)
                                        b_pos_n = torch.arange(neg_d_len, neg_d_len + len(neg_qa_ids), dtype=torch.long, device=device).unsqueeze(0)
                                        if contrastive_shuffled_v_weight > 0.0:
                                            shuf_kv = _shuffle_kv_pages_values(doc_kv, args.seed + completed_steps * 31 + valid_count)
                                        cb_val = run_contrastive_binding_forwards_and_backward(
                                            torch,
                                            peft_model,
                                            controller,
                                            scope_layers=scope_layers,
                                            device=device,
                                            doc_kv=doc_kv,
                                            neg_kv=neg_kv,
                                            b_in_p=b_in_p,
                                            b_pos_p=b_pos_p,
                                            b_cp_p=b_cp_p,
                                            b_in_n=b_in_n,
                                            b_pos_n=b_pos_n,
                                            b_cp_n=b_cp_n,
                                            tok_a=tok_a,
                                            tok_b=tok_b,
                                            margin=contrastive_binding_margin,
                                            binding_weight=contrastive_binding_weight,
                                            shuf_kv=shuf_kv,
                                            shuf_weight=contrastive_shuffled_v_weight,
                                        )
                                        if cb_val is not None:
                                            accum_binding_val += cb_val
                                            accum_binding_count += 1
                                            binding_applied_count += 1
                                    finally:
                                        controller.set_off()
                                        del neg_kv, shuf_kv, b_in_p, b_pos_p, b_cp_p, b_in_n, b_cp_n

                # Opt-in W20 Lever #4: Stop-grad deletion margin over answer-body tokens ONLY
                # (`#1212`/`#1213`/`#1216`: true single-doc deletion keeping distractors + strip
                # leading `[mem:ID]` citations & trailing EOS + drop `empty`, backprop ONLY on AB).
                mh_interaction_draw = bool(
                    w20_multihop_interaction_weight > 0.0
                    and d_ids
                    and not is_abstain_ex
                    and (p10b_rng.random() < w20_multihop_interaction_prob)
                )
                if (not ex_text_rag) and mh_interaction_draw:
                    mh_pair = extract_multihop_bridge_doc_pair(
                        safe_doc,
                        ex["answer"],
                        bridge_doc_ids=ex.get("bridge_doc_ids"),
                        keep_distractors=True,
                    )
                    if mh_pair is not None:
                        doc_ab_s, doc_a_s, doc_b_s, _mh_ids = mh_pair
                        mh_valid_cids = [str(mid) for mid, _ in _split_mem_result_blocks(safe_doc)]
                        mh_lead_cite_tok = _find_anchored_leading_cite_close_token_pos(
                            ex["answer"], ans_offsets, mh_valid_cids
                        )
                        mh_body_offset = (int(mh_lead_cite_tok) + 1) if mh_lead_cite_tok is not None else 0
                        mh_eos_set = {int(e) for e in eos_ids if isinstance(e, int) and e >= 0}
                        mh_body_tail = list(ans_ids[mh_body_offset:])
                        while mh_body_tail and int(mh_body_tail[-1]) in mh_eos_set:
                            mh_body_tail.pop()
                        if mh_body_tail:
                            ab_d_ids, ab_q_ids = build_paired_chat_token_ids(tokenizer, doc_ab_s, ex["question"])
                            a_d_ids, a_q_ids = build_paired_chat_token_ids(tokenizer, doc_a_s, ex["question"])
                            b_d_ids, b_q_ids = build_paired_chat_token_ids(tokenizer, doc_b_s, ex["question"])
                            mh_qa = ab_q_ids + ans_ids
                            mh_qa_a = a_q_ids + ans_ids
                            mh_qa_b = b_q_ids + ans_ids
                            if (
                                ab_d_ids
                                and a_d_ids
                                and b_d_ids
                                and len(ab_d_ids) <= args.max_doc_tokens
                                and len(a_d_ids) <= args.max_doc_tokens
                                and len(b_d_ids) <= args.max_doc_tokens
                                and len(mh_qa) <= args.max_qa_tokens
                                and len(mh_qa_a) <= args.max_qa_tokens
                                and len(mh_qa_b) <= args.max_qa_tokens
                            ):
                                kv_ab = kv_a = kv_b = None
                                try:
                                    peft_model.eval()
                                    with torch.no_grad():
                                        kv_ab, mh_dl_ab = extract_doc_kv_pages_from_ids(
                                            peft_model, controller, ab_d_ids, str(device), scope_layers
                                        )
                                        kv_a, mh_dl_a = extract_doc_kv_pages_from_ids(
                                            peft_model, controller, a_d_ids, str(device), scope_layers
                                        )
                                        kv_b, mh_dl_b = extract_doc_kv_pages_from_ids(
                                            peft_model, controller, b_d_ids, str(device), scope_layers
                                        )
                                    peft_model.train()
                                    q_kind_m, q_val_m = doc_kv_quant_mode

                                    def _apply_mh_q(pages_d: Dict[int, Tuple[Any, Any]]) -> Dict[int, Tuple[Any, Any]]:
                                        if q_kind_m == "profile":
                                            return quantize_pages_per_layer(
                                                pages_d, scope_layers, default_bits=8, layer_bits_override=q_val_m[1]
                                            )
                                        if q_kind_m == "mixed_explicit":
                                            return quantize_pages_per_layer(
                                                pages_d, scope_layers, default_bits=8, layer_bits_override=q_val_m
                                            )
                                        if q_kind_m == "bits":
                                            return _quantize_pages(pages_d, scope_layers, q_val_m)
                                        return pages_d

                                    kv_ab = _apply_mh_q(kv_ab)
                                    kv_a = _apply_mh_q(kv_a)
                                    kv_b = _apply_mh_q(kv_b)
                                    mh_val, mh_stats = run_w20_multihop_interaction_step(
                                        torch,
                                        peft_model,
                                        controller,
                                        scope_layers=scope_layers,
                                        device=device,
                                        kv_ab=kv_ab,
                                        d_len_ab=mh_dl_ab,
                                        kv_a=kv_a,
                                        d_len_a=mh_dl_a,
                                        kv_b=kv_b,
                                        d_len_b=mh_dl_b,
                                        qa_ids=mh_qa,
                                        q_len=len(ab_q_ids),
                                        weight=w20_multihop_interaction_weight,
                                        tau=w20_multihop_interaction_tau,
                                        qa_ids_a=mh_qa_a,
                                        q_len_a=len(a_q_ids),
                                        qa_ids_b=mh_qa_b,
                                        q_len_b=len(b_q_ids),
                                        two_pass_doc_vjp=use_two_pass_vjp_here,
                                        doc_ids_ab=ab_d_ids,
                                        ans_token_offset=mh_body_offset,
                                        eos_token_ids=eos_ids,
                                    )
                                    if mh_val is not None and math.isfinite(mh_val):
                                        if mh_stats.get("skipped_sufficient_single_doc", 0.0) > 0.0:
                                            w20_multihop_skipped_sufficient_single_doc += 1
                                        else:
                                            accum_w20_multihop_val += mh_val
                                            accum_w20_multihop_i_ab_val += float(mh_stats.get("interaction_i_ab", 0.0))
                                            accum_w20_multihop_count += 1
                                            w20_multihop_interaction_applied += 1
                                            w20_multihop_vjp_replayed_conds += int(
                                                mh_stats.get("vjp_replayed_conditions", 0.0)
                                            )
                                        if math.isfinite(float(mh_stats.get("l_ab", float("nan")))):
                                            step_w20_multihop_l_abs.append(float(mh_stats["l_ab"]))
                                            step_w20_multihop_l_as.append(float(mh_stats["l_a"]))
                                            step_w20_multihop_l_bs.append(float(mh_stats["l_b"]))
                                finally:
                                    peft_model.train()
                                    controller.set_off()
                                    del kv_ab, kv_a, kv_b

                # Opt-in FWEM Eq. 11 dual prior anchoring (empty-memory + irrelevant-authorized-memory KL).
                # NEVER apply no-memory anchoring to abstention/CF rows (avoids teaching hallucination; #739 P1).
                if (
                    not _is_cf_or_abstention_example(ex)
                    and (empty_anchor_weight > 0.0 or irrel_anchor_weight > 0.0)
                    and rng.random() < anchor_prob
                ):
                    ep1, ep2 = build_paired_chat_token_ids(tokenizer, "", ex["question"])
                    empty_q_ids = ep1 + ep2
                    empty_qa_ids = empty_q_ids + ans_ids
                    if len(empty_qa_ids) <= args.max_qa_tokens:
                        t_empty_logits = None
                        anc_applied_here = False
                        try:
                            controller.set_off()
                            peft_model.eval()
                            e_labels = [-100] * len(empty_q_ids) + list(ans_ids)
                            e_labels_t = torch.tensor([e_labels], dtype=torch.long, device=device)
                            e_active_mask = e_labels_t[:, 1:] != -100
                            e_input_ids = torch.tensor([empty_qa_ids], dtype=torch.long, device=device)
                            use_adapter_for_empty = teacher_uses_adapter and (not empty_anchor_base_teacher)
                            try:
                                with torch.no_grad():
                                    if use_adapter_for_empty:
                                        peft_model.set_adapter("teacher")
                                        te_out = peft_model(input_ids=e_input_ids, use_cache=False)
                                    else:
                                        with peft_model.disable_adapter():
                                            te_out = peft_model(input_ids=e_input_ids, use_cache=False)
                                    t_empty_logits = te_out.logits.detach()
                                    del te_out
                            finally:
                                if use_adapter_for_empty:
                                    _restore_default_adapter_after_teacher()
                                peft_model.train()

                            if empty_anchor_weight > 0.0:
                                controller.set_off()
                                _assert_controller_matches_route(
                                    controller, ex_text_rag=True, has_doc=False, context="empty_anchor"
                                )
                                s_empty_out = peft_model(input_ids=e_input_ids, use_cache=False)
                                ek_loss, ek_val = _compute_prior_anchor_kl(
                                    torch, s_empty_out.logits, t_empty_logits, e_active_mask, temp=teacher_kl_temp
                                )
                                if ek_loss is not None and ek_val is not None and math.isfinite(ek_val):
                                    (float(empty_anchor_weight) * ek_loss).backward()
                                    accum_empty_kl_val += ek_val
                                    accum_empty_kl_count += 1
                                    empty_anchor_applied += 1
                                    anc_applied_here = True
                                del s_empty_out, ek_loss

                            if irrel_anchor_weight > 0.0:
                                irrel_pool = examples if examples else nearmiss_examples
                                irrel_doc = _sample_irrelevant_authorized_doc(
                                    irrel_pool, cur_ex_idx, rng, cur_example=ex
                                )
                                if irrel_doc:
                                    irrel_sample_hits += 1
                                    safe_irrel = _pack_doc_txt_safely(
                                        tokenizer, irrel_doc, args.max_doc_tokens, answer=""
                                    )
                                    if safe_irrel:
                                        ir_d_ids, ir_q_ids = build_paired_chat_token_ids(
                                            tokenizer, safe_irrel, ex["question"]
                                        )
                                        ir_qa_ids = ir_q_ids + ans_ids
                                        if ir_d_ids and len(ir_qa_ids) <= args.max_qa_tokens:
                                            ir_labels = [-100] * len(ir_q_ids) + list(ans_ids)
                                            ir_active = torch.tensor([ir_labels], dtype=torch.long, device=device)[:, 1:] != -100
                                            ir_kv = None
                                            ir_pos = ir_cpos = None
                                            if ex_text_rag:
                                                controller.set_off()
                                                _assert_controller_matches_route(
                                                    controller,
                                                    ex_text_rag=True,
                                                    has_doc=True,
                                                    context="irrel_anchor",
                                                )
                                                ir_in = torch.tensor([ir_d_ids + ir_qa_ids], dtype=torch.long, device=device)
                                                s_ir_out = peft_model(input_ids=ir_in, use_cache=False)
                                            else:
                                                peft_model.eval()
                                                with torch.no_grad():
                                                    ir_kv, ir_d_len = extract_doc_kv_pages_from_ids(
                                                        peft_model, controller, ir_d_ids, str(device), scope_layers
                                                    )
                                                peft_model.train()
                                                if args.quantize_kv_prob > 0.0 and rng.random() < args.quantize_kv_prob:
                                                    if q_profile_menu:
                                                        iprof_name, iprof_map = rng.choice(q_profile_menu)
                                                        ir_kv = quantize_pages_per_layer(
                                                            ir_kv, scope_layers, default_bits=8, layer_bits_override=iprof_map
                                                        )
                                                        window_quantize_kv_bit_counts[f"irrel_profile:{iprof_name}"] += 1
                                                    elif q_layer_bits_override:
                                                        iq_bits = rng.choice(q_bits_pool)
                                                        ir_kv = quantize_pages_per_layer(
                                                            ir_kv, scope_layers, default_bits=iq_bits, layer_bits_override=q_layer_bits_override
                                                        )
                                                    else:
                                                        iq_bits = rng.choice(q_bits_pool)
                                                        ir_kv = _quantize_pages(ir_kv, scope_layers, iq_bits)
                                                controller.set_concat_kv(ir_kv, scope_layers, target_device=device)
                                                _assert_controller_matches_route(
                                                    controller,
                                                    ex_text_rag=False,
                                                    has_doc=True,
                                                    context="irrel_anchor",
                                                )
                                                ir_in = torch.tensor([ir_qa_ids], dtype=torch.long, device=device)
                                                ir_pos = torch.arange(ir_d_len, ir_d_len + len(ir_qa_ids), dtype=torch.long, device=device).unsqueeze(0)
                                                ir_cpos = torch.arange(0, len(ir_qa_ids), dtype=torch.long, device=device)
                                                s_ir_out = peft_model(
                                                    input_ids=ir_in,
                                                    position_ids=ir_pos,
                                                    cache_position=ir_cpos,
                                                    use_cache=False,
                                                )
                                            # Align teacher & student answer logits strictly by slicing answer tail.
                                            n_ans_shift = len(ans_ids)
                                            ik_loss, ik_val = _compute_prior_anchor_kl(
                                                torch,
                                                s_ir_out.logits[:, -(n_ans_shift + 1) :, :],
                                                t_empty_logits[:, -(n_ans_shift + 1) :, :],
                                                ir_active[:, -n_ans_shift:],
                                                temp=teacher_kl_temp,
                                            )
                                            if ik_loss is not None and ik_val is not None and math.isfinite(ik_val):
                                                (float(irrel_anchor_weight) * ik_loss).backward()
                                                accum_irrel_kl_val += ik_val
                                                accum_irrel_kl_count += 1
                                                irrel_anchor_applied += 1
                                                anc_applied_here = True
                                            del s_ir_out, ik_loss, ir_kv, ir_in, ir_pos, ir_cpos, ir_active
                                else:
                                    irrel_sample_misses += 1
                            if anc_applied_here:
                                anchor_applied_count += 1
                        finally:
                            controller.set_off()
                            del t_empty_logits

                # True FWEM Eq. 11 plain-assistant general prior anchor (D_general under PLAIN_ANCHOR_SYSTEM_PROMPT).
                if (
                    plain_anchor_weight > 0.0
                    and plain_anchor_cache
                    and rng.random() < plain_anchor_prob
                ):
                    pa_p_ids, pa_r_ids = rng.choice(plain_anchor_cache)
                    pa_full = pa_p_ids + pa_r_ids
                    pa_in = torch.tensor([pa_full], dtype=torch.long, device=device)
                    pa_labels = [-100] * len(pa_p_ids) + list(pa_r_ids)
                    pa_active = torch.tensor([pa_labels], dtype=torch.long, device=device)[:, 1:] != -100
                    t_plain_logits = None
                    use_pa_adapter = (eff_plain_teacher == "adapter") and teacher_uses_adapter
                    try:
                        controller.set_off()
                        peft_model.eval()
                        try:
                            with torch.no_grad():
                                if use_pa_adapter:
                                    peft_model.set_adapter("teacher")
                                    tp_out = peft_model(input_ids=pa_in, use_cache=False)
                                else:
                                    with peft_model.disable_adapter():
                                        tp_out = peft_model(input_ids=pa_in, use_cache=False)
                                t_plain_logits = tp_out.logits.detach()
                                del tp_out
                        finally:
                            if use_pa_adapter:
                                _restore_default_adapter_after_teacher()
                        peft_model.train()
                        controller.set_off()
                        _assert_controller_matches_route(
                            controller, ex_text_rag=True, has_doc=False, context="plain_anchor"
                        )
                        s_plain_out = peft_model(input_ids=pa_in, use_cache=False)
                        pk_loss, pk_val = _compute_prior_anchor_kl(
                            torch, s_plain_out.logits, t_plain_logits, pa_active, temp=teacher_kl_temp
                        )
                        if pk_loss is not None and pk_val is not None and math.isfinite(pk_val):
                            (float(plain_anchor_weight) * pk_loss).backward()
                            accum_plain_kl_val += pk_val
                            accum_plain_kl_count += 1
                            plain_anchor_applied += 1
                        del s_plain_out, pk_loss
                    finally:
                        controller.set_off()
                        del t_plain_logits, pa_in, pa_active
            finally:
                controller.set_off()
                del out, loss, teacher_logits, p10b_teacher_logits, p10b_teacher_attn, student_doc_inputs

        require_full_window = bool(fill_grad_accum or text_rag_mix_ratio > 0.0)
        if valid_count == 0 or (require_full_window and valid_count < grad_accum):
            is_incomplete_window = valid_count > 0
            if is_incomplete_window:
                skip_reasons["incomplete_window_discarded"] += 1
            window_tracker.discard_window(incomplete=is_incomplete_window)
            optimizer.zero_grad(set_to_none=True)
            consecutive_empty_windows += 1
            if consecutive_empty_windows >= 32:
                raise RuntimeError(
                    f"[mkv-lora] {consecutive_empty_windows} consecutive empty/incomplete accumulation windows! "
                    f"valid_count={valid_count}/{grad_accum} skip_reasons={dict(skip_reasons)}"
                )
            continue
        consecutive_empty_windows = 0

        # Normalize accumulated gradients strictly by actual valid microbatch count.
        inv_denom = 1.0 / float(valid_count)
        for p in trainable_params:
            if p.grad is not None:
                p.grad.mul_(inv_denom)
        # Codex R10B P2-04 & R11 P1-05: discard non-finite grad windows AND roll back window-local counters (`#1432`).
        try:
            torch.nn.utils.clip_grad_norm_(
                trainable_params, args.grad_clip, error_if_nonfinite=True
            )
        except RuntimeError as exc:
            if "non-finite" in str(exc).lower() or "nonfinite" in str(exc).lower() or "inf" in str(exc).lower() or "nan" in str(exc).lower():
                skip_reasons["non_finite_grad_norm"] += 1
                window_tracker.discard_window()
                optimizer.zero_grad(set_to_none=True)
                consecutive_nonfinite_grad_windows += 1
                if consecutive_nonfinite_grad_windows >= MAX_CONSECUTIVE_NONFINITE_GRAD_WINDOWS:
                    raise RuntimeError(
                        f"[mkv-lora] {consecutive_nonfinite_grad_windows} consecutive non-finite gradient windows! "
                        f"Aborting to preserve GPU budget. skip_reasons={dict(skip_reasons)}"
                    ) from exc
                continue
            raise
        step_kv_count = int(window_tracker.window_kv_count)
        step_text_count = int(window_tracker.window_text_count)
        step_kv_mean_loss = (
            window_tracker.window_kv_loss_sum / float(step_kv_count)
            if step_kv_count > 0
            else None
        )
        step_text_mean_loss = (
            window_tracker.window_text_loss_sum / float(step_text_count)
            if step_text_count > 0
            else None
        )
        optimizer.step()
        window_tracker.commit_window()
        quantize_kv_bit_counts.update(window_quantize_kv_bit_counts)
        total_valid_microbatches = window_tracker.committed_total
        kept_by_source = Counter(window_tracker.committed_by_source)
        kept_abstain = window_tracker.committed_abstain
        kept_nearmiss_prose_qa = window_tracker.committed_nearmiss
        consecutive_nonfinite_grad_windows = 0

        completed_steps += 1
        mean_loss = accum_loss_val / float(valid_count)
        step_losses.append(mean_loss)
        if accum_kl_count > 0:
            step_kl_losses.append(accum_kl_val / float(accum_kl_count))
        if accum_p10b_logit_kl_count > 0:
            step_p10b_logit_kls.append(accum_p10b_logit_kl_val / float(accum_p10b_logit_kl_count))
        if accum_p10b_attn_kl_count > 0:
            step_p10b_attn_kls.append(accum_p10b_attn_kl_val / float(accum_p10b_attn_kl_count))
        if accum_w20_gate_kl_count > 0:
            step_w20_gate_kls.append(accum_w20_gate_kl_val / float(accum_w20_gate_kl_count))
        if accum_w20_odds_count > 0:
            step_w20_odds_losses.append(accum_w20_odds_val / float(accum_w20_odds_count))
        if accum_w20_quant_margin_count > 0:
            step_w20_quant_margin_losses.append(
                accum_w20_quant_margin_val / float(accum_w20_quant_margin_count)
            )
        if accum_w20_multihop_count > 0:
            step_w20_multihop_losses.append(
                accum_w20_multihop_val / float(accum_w20_multihop_count)
            )
            step_w20_multihop_i_abs.append(
                accum_w20_multihop_i_ab_val / float(accum_w20_multihop_count)
            )
        if accum_w20_abstain_brier_count > 0:
            step_w20_abstain_brier_losses.append(
                accum_w20_abstain_brier_val / float(accum_w20_abstain_brier_count)
            )
        if accum_w20_v_hidden_kd_count > 0:
            step_w20_v_hidden_kd_losses.append(
                accum_w20_v_hidden_kd_val / float(accum_w20_v_hidden_kd_count)
            )
        if accum_priv_clean_kl_count > 0:
            step_priv_clean_kl_losses.append(
                accum_priv_clean_kl_val / float(accum_priv_clean_kl_count)
            )
        if accum_same_path_rag_kl_count > 0:
            step_same_path_rag_kls.append(
                accum_same_path_rag_kl_val / float(accum_same_path_rag_kl_count)
            )
        if accum_empty_kl_count > 0:
            step_empty_anchor_kls.append(accum_empty_kl_val / float(accum_empty_kl_count))
        if accum_irrel_kl_count > 0:
            step_irrel_anchor_kls.append(accum_irrel_kl_val / float(accum_irrel_kl_count))
        if accum_plain_kl_count > 0:
            step_plain_anchor_kls.append(accum_plain_kl_val / float(accum_plain_kl_count))
        if accum_binding_count > 0:
            step_binding_losses.append(accum_binding_val / float(accum_binding_count))
        if completed_steps % args.log_steps == 0 or completed_steps == 1 or completed_steps == max_steps:
            elapsed = time.time() - t_start
            spmb = elapsed / float(max(1, total_valid_microbatches))
            p10b_log = ""
            if p10b_distill_active:
                lk_s = f"{step_p10b_logit_kls[-1]:.4f}" if step_p10b_logit_kls else "n/a"
                ak_s = f"{step_p10b_attn_kls[-1]:.4f}" if step_p10b_attn_kls else "n/a"
                gk_s = f",gkl={step_w20_gate_kls[-1]:.4f}" if step_w20_gate_kls else ""
                od_s = f",odds={step_w20_odds_losses[-1]:.4f}" if step_w20_odds_losses else ""
                p10b_log = f" p10b(n={p10b_distill_applied},lock={p10b_distill_cite_lock_rows},lkl={lk_s},akl={ak_s}{gk_s}{od_s})"
            kv_loss_s = f"{step_kv_mean_loss:.4f}" if step_kv_mean_loss is not None else "n/a"
            text_loss_s = f"{step_text_mean_loss:.4f}" if step_text_mean_loss is not None else "n/a"
            routes_log = (
                f" routes(kv={step_kv_count},text={step_text_count},"
                f"kv_loss={kv_loss_s},text_loss={text_loss_s},"
                f"cum_kv={window_tracker.committed_kv_count},"
                f"cum_text={window_tracker.committed_text_count})"
            )
            print(
                f"[mkv-lora] step {completed_steps}/{max_steps} loss={mean_loss:.4f} "
                f"lr={cur_lr:.2e} valid={valid_count}/{grad_accum}{routes_log} spmb={spmb:.2f}s{p10b_log} "
                f"anc(e={empty_anchor_applied},i={irrel_anchor_applied},p={plain_anchor_applied},miss={irrel_sample_misses}) "
                f"bind={binding_applied_count} skips={dict(skip_reasons.most_common(3))} elapsed={elapsed:.1f}s"
            )
        if args.save_steps > 0 and completed_steps % args.save_steps == 0 and completed_steps < max_steps:
            ckpt_dir = out_dir / f"checkpoint-{completed_steps}"
            _save_adapter_checkpoint(
                peft_model,
                tokenizer,
                ckpt_dir,
                {
                    "scope": args.scope,
                    "model": str(args.model),
                    "folded_base_model_dir": folded_base_model_dir,
                    "base_vo_fingerprint": folded_base_vo_fingerprint,
                    "layers": list(scope_layers),
                    "step": completed_steps,
                    "loss": mean_loss,
                    "text_rag_only": bool(text_rag_only),
                    "text_rag_mix_ratio": float(text_rag_mix_ratio),
                    "require_document_memory": bool(require_document_memory),
                    "data_file_sha256": data_file_sha256,
                    "committed_kv_microbatches": int(window_tracker.committed_kv_count),
                    "committed_text_rag_microbatches": int(window_tracker.committed_text_count),
                    "committed_route_counts": window_tracker.committed_route_counts,
                    "mean_kv_loss": window_tracker.mean_kv_loss,
                    "mean_text_rag_loss": window_tracker.mean_text_rag_loss,
                    "quantize_kv_effective": not bool(text_rag_only),
                    "quantize_kv_prob": 0.0 if text_rag_only else args.quantize_kv_prob,
                    "quantize_kv_bits": [] if text_rag_only else list(q_bits_pool),
                    "quantize_kv_layer_bits": None if text_rag_only else (raw_q_layer_bits or None),
                    "quantize_kv_profile_menu": None if text_rag_only else (raw_q_profile_menu or None),
                    "quantize_kv_resolved_profiles": None if text_rag_only else (resolved_q_profiles or None),
                    "quantize_kv_bit_counts": dict(quantize_kv_bit_counts),
                    "symbol_loss_weight": args.symbol_loss_weight,
                    "teacher_kl_weight": teacher_kl_weight,
                    "teacher_kl_temp": teacher_kl_temp,
                    "empty_anchor_weight": empty_anchor_weight,
                    "irrel_anchor_weight": irrel_anchor_weight,
                    "anchor_prob": anchor_prob,
                    "anchor_applied_count": anchor_applied_count,
                    "max_abstain_frac": max_abstain_frac_val,
                    "kept_abstain": kept_abstain,
                    "total_valid_microbatches": total_valid_microbatches,
                    "discarded_nonfinite_windows": window_tracker.discarded_windows,
                    "discarded_incomplete_windows": window_tracker.discarded_incomplete_windows,
                    "include_shared_readout_layers": include_shared_readout_layers,
                    "shared_readout_layers": list(shared_readout_layers),
                },
                summary_path=ckpt_dir / "checkpoint_summary.json",
                compose_merged_init_adapter_dir=merged_init_adapter_path,
                compose_global_layers=global_attn_layers if merged_init_adapter_path is not None else None,
            )

    controller.uninstall()
    if not step_losses:
        raise RuntimeError(
            f"[mkv-lora] Zero optimization steps completed! skip_reasons={dict(skip_reasons)}"
        )
    eff_peft_cfg = (getattr(peft_model, "peft_config", None) or {}).get("default")
    eff_lora_r = getattr(eff_peft_cfg, "r", args.lora_r) if eff_peft_cfg is not None else args.lora_r
    eff_lora_alpha = (
        getattr(eff_peft_cfg, "lora_alpha", args.lora_alpha) if eff_peft_cfg is not None else args.lora_alpha
    )
    mix_telemetry = compute_training_mix_telemetry(
        kept_by_source=dict(kept_by_source),
        kept_abstain=kept_abstain,
        skip_reasons=dict(skip_reasons),
        total_sampled=total_sampled,
        completed_steps=len(step_losses),
        requested_cf_mix_ratio=float(args.cf_mix_ratio),
        max_abstain_frac=max_abstain_frac_val,
    )
    for warn_msg in mix_telemetry["warnings"]:
        print(f"[mkv-lora] WARNING: {warn_msg}", file=sys.stderr, flush=True)
    final_meta = {
        "model": args.model,
        "scope": args.scope,
        "layers": list(scope_layers),
        "steps": len(step_losses),
        "max_steps": max_steps,
        "grad_accum_steps": grad_accum,
        "fill_grad_accum": fill_grad_accum,
        "lr": args.lr,
        "lora_r": eff_lora_r,
        "lora_alpha": eff_lora_alpha,
        "quantize_kv_effective": not bool(text_rag_only),
        "quantize_kv_prob": 0.0 if text_rag_only else args.quantize_kv_prob,
        "quantize_kv_bits": [] if text_rag_only else list(q_bits_pool),
        "quantize_kv_layer_bits": None if text_rag_only else (raw_q_layer_bits or None),
        "quantize_kv_profile_menu": None if text_rag_only else (raw_q_profile_menu or None),
        "quantize_kv_resolved_profiles": None if text_rag_only else (resolved_q_profiles or None),
        "quantize_kv_bit_counts": dict(quantize_kv_bit_counts),
        "symbol_loss_weight": args.symbol_loss_weight,
        "teacher_kl_weight": teacher_kl_weight,
        "teacher_kl_temp": teacher_kl_temp,
        "w20_teacher_kl_eos_prose_only": w20_teacher_kl_eos_prose_only,
        "w20_teacher_kl_skip_abstain": w20_teacher_kl_skip_abstain,
        "teacher_kl_abstain_skipped": teacher_kl_abstain_skipped,
        "teacher_kl_eos_stripped_rows": teacher_kl_eos_stripped_rows,
        "mean_kl_loss": round(sum(step_kl_losses) / len(step_kl_losses), 6) if step_kl_losses else None,
        "p10b_distill_logit_weight": p10b_distill_logit_weight,
        "p10b_distill_attn_weight": p10b_distill_attn_weight,
        "p10b_distill_temp": p10b_distill_temp,
        "p10b_distill_prob": p10b_distill_prob,
        "p10b_distill_teacher": eff_p10b_teacher if p10b_distill_active else None,
        "p10b_distill_live_doc_k": bool(p10b_distill_live_doc_k) if p10b_distill_active else False,
        "live_doc_kv_grad": bool(live_doc_kv_grad),
        "w20_two_pass_doc_vjp": bool(w20_two_pass_doc_vjp),
        "w20_attn_gate_kl_weight": w20_attn_gate_kl_weight,
        "w20_attn_pairwise_odds_weight": w20_attn_pairwise_odds_weight,
        "w20_quant_margin_weight": w20_quant_margin_weight,
        "w20_quant_margin_tau": w20_quant_margin_tau,
        "w20_quant_margin_alpha": w20_quant_margin_alpha,
        "w20_multihop_interaction_weight": w20_multihop_interaction_weight,
        "w20_multihop_interaction_tau": w20_multihop_interaction_tau,
        "w20_multihop_interaction_prob": w20_multihop_interaction_prob,
        "w20_multihop_detach_empty": w20_multihop_detach_empty,
        "w20_multihop_interaction_applied": w20_multihop_interaction_applied,
        "w20_multihop_vjp_replayed_conds": w20_multihop_vjp_replayed_conds,
        "w20_multihop_skipped_sufficient_single_doc": w20_multihop_skipped_sufficient_single_doc,
        "mean_w20_multihop_l_ab": (
            round(sum(step_w20_multihop_l_abs) / len(step_w20_multihop_l_abs), 6)
            if step_w20_multihop_l_abs
            else None
        ),
        "mean_w20_multihop_l_a": (
            round(sum(step_w20_multihop_l_as) / len(step_w20_multihop_l_as), 6)
            if step_w20_multihop_l_as
            else None
        ),
        "mean_w20_multihop_l_b": (
            round(sum(step_w20_multihop_l_bs) / len(step_w20_multihop_l_bs), 6)
            if step_w20_multihop_l_bs
            else None
        ),
        "w20_abstention_brier_weight": w20_abstention_brier_weight,
        "w20_abstention_brier_ins_weight": w20_abstention_brier_ins_weight,
        "w20_brier_dialogue_ins_weight": w20_brier_dialogue_ins_weight,
        "w20_abstention_brier_all_positives": w20_abstention_brier_all_positives,
        "w20_brier_post_cite_weight": w20_brier_post_cite_weight,
        "w20_abstention_brier_post_cite_applied": w20_abstain_brier_post_cite_applied,
        "w20_abstention_brier_insufficient_applied": w20_abstain_brier_insufficient_applied,
        "w20_abstention_brier_hard_pos_applied": w20_abstain_brier_hard_pos_applied,
        "w20_abstention_brier_skipped_collision": w20_abstain_brier_skipped_collision,
        "w20_abstention_brier_skipped_opening_mismatch": w20_abstain_brier_skipped_opening_mismatch,
        "w20_v_hidden_kd_weight": w20_v_hidden_kd_weight,
        "w20_v_hidden_kd_applied": w20_v_hidden_kd_applied,
        "mean_w20_v_hidden_kd_loss": (
            round(sum(step_w20_v_hidden_kd_losses) / len(step_w20_v_hidden_kd_losses), 6)
            if step_w20_v_hidden_kd_losses
            else None
        ),
        "privileged_clean_support_kl_weight": privileged_clean_support_kl_weight,
        "privileged_clean_support_kl_applied": priv_clean_kl_applied,
        "privileged_clean_support_kl_ce_fallback": priv_clean_kl_ce_fallback,
        "privileged_clean_support_distractors_removed_sum": priv_clean_distractors_removed_sum,
        "mean_privileged_clean_support_kl": (
            round(sum(step_priv_clean_kl_losses) / len(step_priv_clean_kl_losses), 6)
            if step_priv_clean_kl_losses
            else None
        ),
        "same_path_rag_kl_weight": same_path_rag_kl_weight,
        "same_path_rag_kl_prob": same_path_rag_kl_prob,
        "same_path_rag_kl_applied": same_path_rag_kl_applied,
        "mean_same_path_rag_kl": (
            round(sum(step_same_path_rag_kls) / len(step_same_path_rag_kls), 6)
            if step_same_path_rag_kls
            else None
        ),
        "w20_gate_kl_evidence_only": w20_gate_kl_evidence_only,
        "use_eval_packer": use_eval_packer,
        "l23_kv_lr_scale": l23_kv_lr_scale,
        "global_only_lora": global_only_lora,
        "pre_qat_oscar_rv": pre_qat_oscar_rv,
        "pre_qat_oscar_rv_report": pre_qat_oscar_rv_report,
        "pre_qat_oscar_rk": pre_qat_oscar_rk,
        "pre_qat_oscar_rk_report": pre_qat_oscar_rk_report,
        "folded_base_model_dir": folded_base_model_dir,
        "base_vo_fingerprint": folded_base_vo_fingerprint,
        "p10b_distill_applied": p10b_distill_applied,
        "p10b_distill_cite_lock_rows": p10b_distill_cite_lock_rows,
        "p10b_distill_skipped_no_chunks": p10b_distill_skipped_no_chunks,
        "mean_p10b_logit_kl": (
            round(sum(step_p10b_logit_kls) / len(step_p10b_logit_kls), 6) if step_p10b_logit_kls else None
        ),
        "mean_p10b_attn_kl": (
            round(sum(step_p10b_attn_kls) / len(step_p10b_attn_kls), 6) if step_p10b_attn_kls else None
        ),
        "mean_w20_attn_gate_kl": (
            round(sum(step_w20_gate_kls) / len(step_w20_gate_kls), 6) if step_w20_gate_kls else None
        ),
        "mean_w20_attn_pairwise_odds": (
            round(sum(step_w20_odds_losses) / len(step_w20_odds_losses), 6)
            if step_w20_odds_losses
            else None
        ),
        "mean_w20_quant_margin_loss": (
            round(sum(step_w20_quant_margin_losses) / len(step_w20_quant_margin_losses), 6)
            if step_w20_quant_margin_losses
            else None
        ),
        "mean_w20_multihop_interaction_loss": (
            round(sum(step_w20_multihop_losses) / len(step_w20_multihop_losses), 6)
            if step_w20_multihop_losses
            else None
        ),
        "mean_w20_multihop_interaction_i_ab": (
            round(sum(step_w20_multihop_i_abs) / len(step_w20_multihop_i_abs), 6)
            if step_w20_multihop_i_abs
            else None
        ),
        "mean_w20_abstention_brier_loss": (
            round(sum(step_w20_abstain_brier_losses) / len(step_w20_abstain_brier_losses), 6)
            if step_w20_abstain_brier_losses
            else None
        ),
        "mean_w20_abstention_brier_insufficient": (
            round(
                w20_abstain_brier_insufficient_loss_sum
                / float(w20_abstain_brier_insufficient_applied),
                6,
            )
            if w20_abstain_brier_insufficient_applied > 0
            else None
        ),
        "mean_w20_abstention_brier_hard_pos": (
            round(
                w20_abstain_brier_hard_pos_loss_sum / float(w20_abstain_brier_hard_pos_applied),
                6,
            )
            if w20_abstain_brier_hard_pos_applied > 0
            else None
        ),
        "mean_w20_abstention_p_insufficient": (
            round(
                w20_abstain_p_insufficient_sum / float(w20_abstain_brier_insufficient_applied),
                6,
            )
            if w20_abstain_brier_insufficient_applied > 0
            else None
        ),
        "mean_w20_abstention_p_hard_pos": (
            round(
                w20_abstain_p_hard_pos_sum / float(w20_abstain_brier_hard_pos_applied),
                6,
            )
            if w20_abstain_brier_hard_pos_applied > 0
            else None
        ),
        "p10b_teacher_config": (
            {
                "rank0_attn_bias": p10b_rank0_attn_bias,
                "rank0_head_ramp": p10b_rank0_head_ramp,
                "head_ramp_tokens": p10b_head_ramp_tokens,
                "slot0_damp": p10b_slot0_damp,
                "other_damp": p10b_other_damp,
                "cite_lock_head_ramp": p10b_cite_lock_head_ramp,
                "cite_lock_noncite_damp": p10b_cite_lock_noncite_damp,
                "decode_pos_shift": p10b_decode_pos_shift,
            }
            if p10b_distill_active
            else None
        ),
        "u_shape_pad_distractors_to": u_shape_pad_distractors_to,
        "u_shape_pad_prob": u_shape_pad_prob if u_shape_pad_distractors_to > 0 else 0.0,
        "u_shape_pad_gold_rank0_prob": u_shape_pad_gold_rank0_prob if u_shape_pad_distractors_to > 0 else 0.0,
        "u_shape_padded_applied": u_shape_padded_applied,
        "mean_u_shape_padded_chunks": (
            round(float(u_shape_padded_chunks_sum) / float(u_shape_padded_applied), 3)
            if u_shape_padded_applied > 0
            else None
        ),
        "global_attn_lr_mult": global_attn_lr_mult,
        "global_attn_layers": list(global_attn_layers),
        "include_shared_readout_layers": include_shared_readout_layers,
        "shared_readout_layers": list(shared_readout_layers),
        "global_attn_param_count": global_attn_param_count,
        "empty_anchor_weight": empty_anchor_weight,
        "irrel_anchor_weight": irrel_anchor_weight,
        "anchor_prob": anchor_prob,
        "empty_anchor_base_teacher": empty_anchor_base_teacher,
        "mean_empty_anchor_kl": round(sum(step_empty_anchor_kls) / len(step_empty_anchor_kls), 6) if step_empty_anchor_kls else None,
        "mean_irrel_anchor_kl": round(sum(step_irrel_anchor_kls) / len(step_irrel_anchor_kls), 6) if step_irrel_anchor_kls else None,
        "anchor_applied_count": anchor_applied_count,
        "empty_anchor_applied": empty_anchor_applied,
        "irrel_anchor_applied": irrel_anchor_applied,
        "plain_anchor_weight": plain_anchor_weight,
        "plain_anchor_prob": plain_anchor_prob,
        "plain_anchor_teacher": eff_plain_teacher if plain_anchor_weight > 0.0 else None,
        "plain_anchor_cache_size": len(plain_anchor_cache),
        "plain_anchor_applied": plain_anchor_applied,
        "mean_plain_anchor_kl": round(sum(step_plain_anchor_kls) / len(step_plain_anchor_kls), 6) if step_plain_anchor_kls else None,
        "irrel_sample_hits": irrel_sample_hits,
        "irrel_sample_misses": irrel_sample_misses,
        "contrastive_binding_weight": contrastive_binding_weight,
        "contrastive_binding_margin": contrastive_binding_margin,
        "contrastive_binding_prob": contrastive_binding_prob,
        "contrastive_shuffled_v_weight": contrastive_shuffled_v_weight,
        "binding_applied_count": binding_applied_count,
        "mean_binding_loss": round(sum(step_binding_losses) / len(step_binding_losses), 6) if step_binding_losses else None,
        "external_rag_plain_doc_prob": external_rag_plain_doc_prob,
        "anti_echo_weight": anti_echo_weight,
        "anti_bare_cite_eos_weight": anti_bare_cite_eos_weight,
        "anti_bare_cite_cf_prob": anti_bare_cite_cf_prob,
        "anti_refusal_weight": anti_refusal_weight,
        "anti_refusal_prob": anti_refusal_prob,
        "anti_refusal_include_access_phrases": anti_refusal_include_access_phrases,
        "cf_unlikelihood_weight": cf_unlikelihood_weight,
        "cf_unlikelihood_applied": cf_unlikelihood_applied,
        "max_abstain_frac": max_abstain_frac_val,
        "pre_cap_total": abstain_cap_stats["pre_cap_total"],
        "pre_cap_abstain": abstain_cap_stats["pre_cap_abstain"],
        "dropped_abstain": abstain_cap_stats["dropped_abstain"],
        "post_cap_total": abstain_cap_stats["post_cap_total"],
        "post_cap_abstain": abstain_cap_stats["post_cap_abstain"],
        "discarded_nonfinite_windows": window_tracker.discarded_windows,
        "discarded_incomplete_windows": window_tracker.discarded_incomplete_windows,
        "short_qa_eos_weight": short_qa_eos_weight,
        "long_ans_anti_eos_weight": long_ans_anti_eos_weight,
        "distractor_page_dropout_prob": distractor_page_dropout_prob,
        "doc_pack_order": doc_pack_order,
        "doc_pack_order_prob": doc_pack_order_prob,
        "concise_answer_targets": concise_answer_targets,
        "concise_target_upsample": concise_target_upsample,
        "concise_targets_applied": concise_targets_applied,
        "canonicalize_abstain_targets": canonicalize_abstain_targets,
        "abstain_targets_canonicalized": abstain_targets_canonicalized,
        "nearmiss_prose_qa_jsonl": [str(p) for p in nearmiss_prose_qa_paths],
        "nearmiss_prose_qa_batch_fraction": nearmiss_batch_fraction,
        "nearmiss_prose_qa_rows_loaded": nearmiss_rows_loaded,
        "nearmiss_prose_qa_microbatches": kept_nearmiss_prose_qa,
        "extra_sft_jsonl": [str(p) for p in extra_sft_paths],
        "extra_sft_upsample": extra_sft_upsample,
        "extra_sft_rows_loaded": extra_sft_rows_loaded,
        "extra_sft_rows_used": extra_sft_rows_used,
        "plain_doc_draws": plain_doc_draws,
        "anti_echo_applied": anti_echo_applied,
        "anti_bare_cite_applied": anti_bare_cite_applied,
        "anti_bare_cite_cf_applied": anti_bare_cite_cf_applied,
        "anti_refusal_applied": anti_refusal_applied,
        "short_qa_eos_applied": short_qa_eos_applied,
        "w20_direct_eos_margin_weight": w20_direct_eos_margin_weight,
        "w20_direct_eos_margin_gamma": w20_direct_eos_margin_gamma,
        "w20_direct_eos_max_body_words": w20_direct_eos_max_body_words,
        "w20_direct_eos_skip_compound": w20_direct_eos_skip_compound,
        "w20_direct_eos_margin_applied": w20_direct_eos_margin_applied,
        "w20_abstain_token2_margin_weight": w20_abstain_token2_margin_weight,
        "w20_abstain_token2_margin_applied": w20_abstain_token2_margin_applied,
        "w20_first_factual_onset_ce_weight": w20_first_factual_onset_ce_weight,
        "w20_onset_max_body_words": w20_onset_max_body_words,
        "w20_concise_losses_prose_only": w20_concise_losses_prose_only,
        "w20_first_factual_onset_ce_applied": w20_first_factual_onset_ce_applied,
        "long_ans_anti_eos_min_words": long_ans_anti_eos_min_words,
        "long_ans_anti_eos_applied": long_ans_anti_eos_applied,
        "merge_init_adapter_before_global_only": merge_init_before_global_only,
        "freeze_mlp_lora": freeze_mlp_lora,
        "slot0_distractor_ul_applied": slot0_distractor_ul_applied,
        "slot0_distractor_ul_fire_rate": round(
            float(slot0_distractor_ul_applied) / float(max(1, mix_telemetry["total_kept"])), 4
        ),
        "slot0_cite_ul_weight": slot0_cite_ul_weight,
        "slot0_cite_ul_applied": slot0_cite_ul_applied,
        "within_gold_sibling_ul_weight": within_gold_sibling_ul_weight,
        "within_gold_sibling_ul_applied": within_gold_sibling_ul_applied,
        "odd_rank_upsampled": int(sft_build_stats.get("odd_rank_upsampled", 0)),
        "odd_rank_upsample": odd_rank_upsample,
        "slot0_distractor_ul_weight": slot0_distractor_ul_weight,
        "text_rag_only": bool(text_rag_only),
        "text_rag_mix_ratio": float(text_rag_mix_ratio),
        "require_document_memory": bool(require_document_memory),
        "data_file_sha256": data_file_sha256,
        "committed_kv_microbatches": int(window_tracker.committed_kv_count),
        "committed_text_rag_microbatches": int(window_tracker.committed_text_count),
        "committed_route_counts": window_tracker.committed_route_counts,
        "mean_kv_loss": window_tracker.mean_kv_loss,
        "mean_text_rag_loss": window_tracker.mean_text_rag_loss,
        "distractor_dropout_applied": distractor_dropout_applied,
        "distractor_blocks_dropped": distractor_blocks_dropped,
        "doc_pack_order_applied": doc_pack_order_applied,
        "sec_per_valid_microbatch": round((time.time() - t_start) / float(max(1, total_valid_microbatches)), 4),
        **init_adapter_meta,
        **teacher_adapter_meta,
        "examples_loaded": len(examples),
        "kept_by_source": dict(kept_by_source),
        "kept_abstain": kept_abstain,
        "skip_reasons": dict(skip_reasons),
        "total_sampled": mix_telemetry["total_sampled"],
        "total_kept": mix_telemetry["total_kept"],
        "skip_rate": mix_telemetry["skip_rate"],
        "effective_cf_ratio": mix_telemetry["effective_cf_ratio"],
        "effective_abstain_ratio": mix_telemetry["effective_abstain_ratio"],
        "avg_valid_per_step": mix_telemetry["avg_valid_per_step"],
        "mix_warnings": mix_telemetry["warnings"],
        "mem_off_max_abs_diff": mem_off_diff,
        "long_context_equiv_d_len": eq_d_len,
        "long_context_equiv_cos": round(eq_cos, 6),
        "startup_equiv_report": eq_report,
        "final_loss": step_losses[-1],
        "elapsed_s": round(time.time() - t_start, 2),
    }
    return _save_adapter_checkpoint(
        peft_model,
        tokenizer,
        out_dir / "adapter_final",
        final_meta,
        summary_path=out_dir / "train_summary.json",
        compose_merged_init_adapter_dir=merged_init_adapter_path,
        compose_global_layers=global_attn_layers if merged_init_adapter_path is not None else None,
    )


def compute_training_mix_telemetry(
    *,
    kept_by_source: Dict[str, int],
    kept_abstain: int,
    skip_reasons: Dict[str, int],
    total_sampled: int,
    completed_steps: int,
    requested_cf_mix_ratio: float,
    max_abstain_frac: Optional[float] = None,
) -> Dict[str, Any]:
    """Compute effective kept/skip/CF/abstain ratios and drift warnings for train_summary.json."""
    total_kept = int(sum(max(0, int(v)) for v in kept_by_source.values()))
    cf_kept = int(
        sum(max(0, int(v)) for k, v in kept_by_source.items() if str(k).startswith("cf:"))
    )
    eff_sampled = max(int(total_sampled), total_kept + int(sum(max(0, int(v)) for v in skip_reasons.values())))
    skip_rate = float(eff_sampled - total_kept) / float(eff_sampled) if eff_sampled > 0 else 0.0
    effective_cf_ratio = float(cf_kept) / float(total_kept) if total_kept > 0 else 0.0
    effective_abstain_ratio = float(max(0, int(kept_abstain))) / float(total_kept) if total_kept > 0 else 0.0
    avg_valid_per_step = (
        float(total_kept) / float(completed_steps) if int(completed_steps) > 0 else 0.0
    )
    warnings: List[str] = []
    if eff_sampled > 0 and skip_rate > 0.25:
        warnings.append(
            f"high skip_rate={skip_rate:.3f} ({eff_sampled - total_kept}/{eff_sampled} dropped; "
            f"avg_valid_per_step={avg_valid_per_step:.2f})"
        )
    cf_warn_cap = max(0.15, 2.0 * float(requested_cf_mix_ratio))
    if float(requested_cf_mix_ratio) >= 0.0 and total_kept > 0 and effective_cf_ratio > cf_warn_cap:
        warnings.append(
            f"effective_cf_ratio={effective_cf_ratio:.3f} exceeds cap {cf_warn_cap:.3f} "
            f"(requested cf_mix_ratio={requested_cf_mix_ratio:.3f})"
        )
    elif (
        float(requested_cf_mix_ratio) > 0.0
        and total_kept > 0
        and effective_cf_ratio > 1.5 * float(requested_cf_mix_ratio)
    ):
        warnings.append(
            f"effective_cf_ratio={effective_cf_ratio:.3f} drifted >1.5x above requested "
            f"cf_mix_ratio={requested_cf_mix_ratio:.3f} due to differential skipping"
        )
    parsed_cap = parse_max_abstain_frac(max_abstain_frac)
    if (
        parsed_cap is not None
        and total_kept > 0
        and Fraction(max(0, int(kept_abstain)), total_kept) > parsed_cap
    ):
        raise RuntimeError(
            f"Final effective_abstain_ratio={kept_abstain}/{total_kept} ({effective_abstain_ratio:.6f}) "
            f"exceeded --max-abstain-frac={max_abstain_frac}"
        )
    return {
        "total_sampled": eff_sampled,
        "total_kept": total_kept,
        "skip_rate": round(skip_rate, 6),
        "effective_cf_ratio": round(effective_cf_ratio, 6),
        "effective_abstain_ratio": round(effective_abstain_ratio, 6),
        "max_abstain_frac": max_abstain_frac,
        "avg_valid_per_step": round(avg_valid_per_step, 4),
        "warnings": warnings,
    }


def _parse_quantize_kv_bits(raw: str) -> Tuple[int, ...]:
    vals: List[int] = []
    for part in str(raw or "8").split(","):
        tok = part.strip()
        if not tok:
            continue
        b = int(tok)
        if b not in (4, 8):
            raise ValueError(f"--quantize-kv-bits entries must be 4 or 8 (got {b})")
        if b not in vals:
            vals.append(b)
    if not vals:
        raise ValueError("--quantize-kv-bits must contain at least one of 4 or 8")
    return tuple(vals)


def _parse_quantize_kv_profile_menu(
    raw: str,
    scope_layers: Sequence[int],
) -> List[Tuple[str, Dict[int, Any]]]:
    """Parse semicolon-separated per-layer QAT profile menu for bit-dropout training.

    Format: ``'l23q8_restq4=23:8,5:4,11:4,17:4;l23q8_k8v4=23:8,5:8/4,11:8/4,17:8/4'``.
    Every profile must explicitly cover every layer in `scope_layers` with no
    out-of-scope or duplicate entries.
    """
    out: List[Tuple[str, Dict[int, Any]]] = []
    seen_names: set[str] = set()
    for part in str(raw or "").split(";"):
        entry = part.strip()
        if not entry:
            continue
        if "=" not in entry:
            raise ValueError(f"Invalid profile menu entry {entry!r}; expected 'name=L:bits,...'")
        name, spec = entry.split("=", 1)
        name = name.strip()
        if not name:
            raise ValueError(f"Empty profile name in {entry!r}")
        if name in seen_names:
            raise ValueError(f"Duplicate profile name {name!r} in --quantize-kv-profile-menu")
        seen_names.add(name)
        pmap = parse_layer_bits_spec(
            spec.strip(), allowed_layers=scope_layers, require_all_layers=True
        )
        out.append((name, pmap))
    if not out:
        raise ValueError(f"--quantize-kv-profile-menu must contain at least one profile (got {raw!r})")
    return out


def validate_text_rag_only_args(
    text_rag_only: bool,
    contrastive_binding_weight: float,
    slot0_distractor_ul_weight: float,
    *,
    slot0_cite_ul_weight: float = 0.0,
    within_gold_sibling_ul_weight: float = 0.0,
    p10b_distill_logit_weight: float = 0.0,
    p10b_distill_attn_weight: float = 0.0,
    w20_two_pass_doc_vjp: bool = False,
    w20_attn_gate_kl_weight: float = 0.0,
    w20_attn_pairwise_odds_weight: float = 0.0,
    w20_quant_margin_weight: float = 0.0,
    w20_multihop_interaction_weight: float = 0.0,
    w20_abstention_brier_weight: float = 0.0,
    w20_brier_post_cite_weight: float = 0.0,
    w20_v_hidden_kd_weight: float = 0.0,
    privileged_clean_support_kl_weight: float = 0.0,
    same_path_rag_kl_weight: float = 0.0,
) -> None:
    """Fail closed if --text-rag-only is combined with KV-only auxiliary losses."""
    if not text_rag_only:
        return
    if contrastive_binding_weight > 0.0:
        raise ValueError("--text-rag-only cannot be combined with --contrastive-binding-weight > 0")
    if slot0_distractor_ul_weight > 0.0:
        raise ValueError("--text-rag-only cannot be combined with --slot0-distractor-ul-weight > 0")
    if slot0_cite_ul_weight > 0.0:
        raise ValueError("--text-rag-only cannot be combined with --slot0-cite-ul-weight > 0")
    if within_gold_sibling_ul_weight > 0.0:
        raise ValueError("--text-rag-only cannot be combined with --within-gold-sibling-ul-weight > 0")
    if (
        p10b_distill_logit_weight > 0.0
        or p10b_distill_attn_weight > 0.0
        or w20_attn_gate_kl_weight > 0.0
        or w20_attn_pairwise_odds_weight > 0.0
        or w20_quant_margin_weight > 0.0
        or w20_multihop_interaction_weight > 0.0
        or w20_abstention_brier_weight > 0.0
        or w20_brier_post_cite_weight > 0.0
        or w20_v_hidden_kd_weight > 0.0
        or privileged_clean_support_kl_weight > 0.0
        or same_path_rag_kl_weight > 0.0
    ):
        raise ValueError(
            "--text-rag-only cannot be combined with --p10b-distill-*, --w20-*, "
            "--privileged-clean-support-kl-weight, or --same-path-rag-kl-weight > 0"
        )
    if w20_two_pass_doc_vjp:
        raise ValueError("--text-rag-only cannot be combined with --w20-two-pass-doc-vjp")


def validate_text_rag_mix_args(
    text_rag_mix_ratio: float,
    *,
    text_rag_only: bool = False,
    grad_accum_steps: int = 16,
    fill_grad_accum: bool = False,
) -> int:
    """Validate --text-rag-mix-ratio and return integer plain-text slots per optimizer window."""
    if not isinstance(text_rag_mix_ratio, (int, float)) or isinstance(text_rag_mix_ratio, bool):
        raise ValueError(
            f"--text-rag-mix-ratio must be a finite float in [0.0, 1.0) (got {text_rag_mix_ratio!r})"
        )
    ratio = float(text_rag_mix_ratio)
    if not math.isfinite(ratio) or ratio < 0.0 or ratio >= 1.0:
        raise ValueError(
            f"--text-rag-mix-ratio must be finite in [0.0, 1.0) (got {text_rag_mix_ratio!r})"
        )
    if int(grad_accum_steps) < 1:
        raise ValueError(f"--grad-accum-steps must be >= 1 (got {grad_accum_steps!r})")
    if ratio > 0.0 and text_rag_only:
        raise ValueError("--text-rag-mix-ratio > 0 cannot be combined with --text-rag-only")
    raw_slots = ratio * float(int(grad_accum_steps))
    n_text = int(round(raw_slots))
    if abs(raw_slots - float(n_text)) > 1e-9:
        raise ValueError(
            f"--text-rag-mix-ratio ({ratio}) * --grad-accum-steps ({grad_accum_steps}) = {raw_slots} "
            "must be an exact integer"
        )
    if ratio > 0.0 and (n_text <= 0 or n_text >= int(grad_accum_steps)):
        raise ValueError(
            f"--text-rag-mix-ratio ({ratio}) yields {n_text}/{grad_accum_steps} plain-text slots; "
            "mixed routing requires strictly between 0 and grad_accum_steps plain-text slots"
        )
    if ratio > 0.0 and not fill_grad_accum:
        raise ValueError(
            "--text-rag-mix-ratio > 0 requires --fill-grad-accum so every committed optimizer step "
            "contains exact route counts"
        )
    return n_text


def build_step_route_schedule(
    grad_accum_steps: int,
    text_rag_mix_ratio: float,
    *,
    text_rag_only: bool = False,
) -> List[bool]:
    """Build deterministic per-window boolean route schedule (`True` = plain-text RAG, `False` = MongrelKV).

    For `grad_accum_steps=16, text_rag_mix_ratio=0.25`, valid 1-indexed slots 4, 8, 12, 16
    (0-indexed 3, 7, 11, 15) are routed to plain-text RAG and the other 12 to MongrelKV.
    """
    n_slots = int(grad_accum_steps)
    n_text = validate_text_rag_mix_args(
        text_rag_mix_ratio,
        text_rag_only=text_rag_only,
        grad_accum_steps=n_slots,
        fill_grad_accum=True,
    )
    if text_rag_only:
        return [True] * n_slots
    if n_text == 0:
        return [False] * n_slots
    routes = [False] * n_slots
    for j in range(1, n_text + 1):
        slot_0idx = ((j * n_slots) // n_text) - 1
        routes[slot_0idx] = True
    if sum(1 for r in routes if r) != n_text:
        raise RuntimeError(
            f"Internal error building route schedule: expected {n_text} text slots in {n_slots}, got {routes}"
        )
    return routes


def validate_examples_require_document_memory(
    examples: Sequence[Mapping[str, Any]],
    nearmiss_examples: Sequence[Mapping[str, Any]],
    *,
    require_document_memory: bool,
) -> None:
    """Fail closed if --require-document-memory is enabled and any training example lacks doc_txt."""
    if not require_document_memory:
        return
    bad_hits: List[str] = []
    for pool_name, pool in (("examples", examples), ("nearmiss_examples", nearmiss_examples)):
        for idx, ex in enumerate(pool):
            if not str(ex.get("doc_txt") or "").strip():
                if len(bad_hits) < 5:
                    bad_hits.append(
                        f"{pool_name}[{idx}](source={ex.get('source')!r},id={ex.get('id')!r})"
                    )
                else:
                    bad_hits.append("")
    if bad_hits:
        sample = ", ".join(h for h in bad_hits if h)
        raise ValueError(
            f"--require-document-memory rejected {len(bad_hits)} training example(s) with empty doc_txt "
            f"(first examples: {sample})"
        )


def _sample_qat_kv_decision(
    qat_rng: random.Random,
    *,
    quantize_kv_prob: float,
    q_profile_menu: Sequence[Tuple[str, Dict[int, Any]]],
    q_layer_bits_override: Mapping[int, Any],
    q_bits_pool: Sequence[int],
) -> Tuple[str, Any]:
    """Consume the exact QAT RNG draws for one document example and return `(kind, payload)`."""
    if quantize_kv_prob > 0.0 and qat_rng.random() < quantize_kv_prob:
        if q_profile_menu:
            prof_name, prof_map = qat_rng.choice(q_profile_menu)
            return ("profile", (prof_name, prof_map))
        if q_layer_bits_override:
            return ("mixed_explicit", q_layer_bits_override)
        q_bits = qat_rng.choice(q_bits_pool)
        return ("bits", q_bits)
    return ("none", None)


def _assert_controller_matches_route(
    controller: Any,
    *,
    ex_text_rag: bool,
    has_doc: bool,
    context: str,
) -> None:
    """Assert before each student forward that MongrelKvController state matches the active route."""
    mode = getattr(controller, "mode", None)
    doc_kv_map = getattr(controller, "doc_kv", None)
    if ex_text_rag or not has_doc:
        if mode != "off" or bool(doc_kv_map):
            raise AssertionError(
                f"[{context}] Expected controller mode='off' with empty doc_kv for "
                f"ex_text_rag={ex_text_rag}, has_doc={has_doc}; got mode={mode!r}, "
                f"doc_kv_layers={sorted(doc_kv_map.keys()) if isinstance(doc_kv_map, Mapping) else bool(doc_kv_map)}"
            )
    else:
        if mode != "concat_kv" or not bool(doc_kv_map):
            raise AssertionError(
                f"[{context}] Expected controller mode='concat_kv' with active doc_kv for "
                f"MongrelKV route; got mode={mode!r}, "
                f"doc_kv_layers={sorted(doc_kv_map.keys()) if isinstance(doc_kv_map, Mapping) else bool(doc_kv_map)}"
            )


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _compute_input_data_hashes(
    *,
    sft_paths: Sequence[Path],
    cf_train: Optional[Path],
    cf_bank: Optional[Path],
    extra_sft_paths: Sequence[Path],
    nearmiss_prose_qa_paths: Sequence[Path],
) -> Dict[str, Any]:
    return {
        "train_data": {str(p): _sha256_file(p) for p in sft_paths if p.is_file()},
        "cf_train_data": (
            {str(cf_train): _sha256_file(cf_train)}
            if (cf_train is not None and cf_train.is_file())
            else None
        ),
        "cf_bank_data": (
            {str(cf_bank): _sha256_file(cf_bank)}
            if (cf_bank is not None and cf_bank.is_file())
            else None
        ),
        "extra_sft_jsonl": {str(p): _sha256_file(p) for p in extra_sft_paths if p.is_file()},
        "nearmiss_prose_qa_jsonl": {
            str(p): _sha256_file(p) for p in nearmiss_prose_qa_paths if p.is_file()
        },
    }


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Train MongrelKV-native QAT LoRA adapter.")
    p.add_argument("--model", default=DEFAULT_PRIMARY_MODEL)
    p.add_argument(
        "--attn-implementation",
        default="auto",
        choices=("auto", "sdpa", "eager"),
        help="HF attention backend (auto selects sdpa unless output_attentions is needed)",
    )
    p.add_argument("--init-adapter", default="", help="Optional LoRA adapter dir to warm-start from")
    p.add_argument("--train-data", nargs="+", default=[], help="Approach 1 SFT JSONL(.gz) files")
    p.add_argument("--cf-train-data", default="", help="Optional v5 counterfactual train JSONL")
    p.add_argument("--cf-bank-data", default="", help="Optional v5 counterfactual bank JSONL(.gz)")
    p.add_argument("--cf-mix-ratio", type=float, default=0.15)
    p.add_argument("--max-abstain-frac", type=float, default=None, help="Step 2 (#1432): exact maximum post-mix abstention fraction in [0.0, 1.0] enforced both pre-loop (dropping CF/extra abstains first) and pre-forward via exact rational Fraction with window-local rollback on non-finite grad steps (default None)")
    p.add_argument("--cf-unlikelihood-weight", type=float, default=0.0, help="Step 2 (#1432): unlikelihood weight penalizing per-row forbidden_values (e.g. overridden parametric prior defaults on Suite 1 OOD rows) at answer onset (default 0.0)")
    p.add_argument("--max-examples", type=int, default=None)
    p.add_argument("--scope", default="fa_plus_22", choices=sorted(SCOPE_LAYERS))
    p.add_argument("--max-doc-tokens", type=int, default=2048)
    p.add_argument("--max-qa-tokens", type=int, default=512)
    p.add_argument("--quantize-kv-prob", type=float, default=0.5)
    p.add_argument("--quantize-kv-bits", default="8", help="Comma-separated QAT bitwidths from {8,4}, e.g. '8,4'")
    p.add_argument("--quantize-kv-layer-bits", default="", help="Optional per-layer QAT bitwidth overrides covering every scope layer, e.g. '23:8,5:4,11:4,17:4'")
    p.add_argument("--quantize-kv-profile-menu", default="", help="Optional semicolon-separated per-layer QAT profile menu for bit-dropout training (mutually exclusive with --quantize-kv-layer-bits)")
    p.add_argument("--symbol-loss-weight", type=float, default=2.5)
    p.add_argument("--teacher-kl-weight", type=float, default=0.0, help="Optional cross-scope text-RAG teacher KL distillation weight (Codex R11 Idea #3)")
    p.add_argument("--teacher-kl-temp", type=float, default=1.0, help="Temperature for teacher KL distillation")
    p.add_argument("--w20-teacher-kl-eos-prose-only", action="store_true", default=False, help="Batch 11 (#1357): strip EOS tokens from teacher_kl on every row whose source is NOT in CONCISE_PROSE_LOSS_SOURCES (keeps concise Own-RAG teacher EOS stop on concise prose rows while stripping EOS on dialogue and v4_sft/L120 rows; default False)")
    p.add_argument("--w20-teacher-kl-skip-abstain", action="store_true", default=False, help="Batch 11 (#1357): skip full-doc teacher_kl (and its teacher_logits capture) on abstention rows so noisy full-doc teacher abstention logits are never distilled (default False)")
    p.add_argument("--teacher-adapter", default="", help="Optional explicit frozen teacher adapter dir for --teacher-kl-weight > 0 (defaults to --init-adapter)")
    p.add_argument("--empty-anchor-weight", type=float, default=0.0, help="Optional FWEM Eq. 11 empty-memory prior anchor KL weight (default 0.0)")
    p.add_argument("--irrel-anchor-weight", type=float, default=0.0, help="Optional FWEM Eq. 11 irrelevant-authorized-memory prior anchor KL weight (default 0.0)")
    p.add_argument("--anchor-prob", type=float, default=0.25, help="Probability of applying Eq. 11 anchor terms on eligible non-abstention examples")
    p.add_argument("--empty-anchor-base-teacher", action="store_true", default=False, help="Use disabled frozen base model as empty-memory Eq. 11 anchor teacher while RAG KL keeps --teacher-adapter")
    p.add_argument("--plain-anchor-weight", type=float, default=0.0, help="True FWEM Eq. 11 plain-assistant general prior anchor KL weight (default 0.0)")
    p.add_argument("--plain-anchor-prob", type=float, default=0.35, help="Probability of applying plain-assistant Eq. 11 anchor per valid microbatch")
    p.add_argument("--plain-anchor-teacher", choices=("auto", "adapter", "base"), default="auto", help="Teacher for plain-assistant Eq. 11 anchor (auto uses adapter when --teacher-adapter is set else base)")
    p.add_argument("--plain-anchor-max-new-tokens", type=int, default=48, help="Max new tokens when pre-caching plain-assistant Eq. 11 anchor rollouts")
    p.add_argument("--contrastive-binding-weight", type=float, default=0.0, help="Wave 7A contrastive evidence-binding loss weight (default 0.0)")
    p.add_argument("--contrastive-binding-margin", type=float, default=1.5, help="Margin gamma for contrastive evidence-binding loss")
    p.add_argument("--contrastive-binding-prob", type=float, default=0.30, help="Probability of applying contrastive binding per eligible microbatch")
    p.add_argument("--contrastive-shuffled-v-weight", type=float, default=0.05, help="Relative weight for shuffled-V dependence control inside contrastive binding")
    p.add_argument("--external-rag-plain-doc-prob", type=float, default=0.0, help="Probability of stripping <mem_result> XML wrapper on training docs to match external-RAG format (default 0.0)")
    p.add_argument("--anti-echo-weight", type=float, default=0.0, help="Unlikelihood weight penalizing echoed <mem_result/<mem_query starter tokens at assistant pos 0 (default 0.0)")
    p.add_argument("--anti-bare-cite-eos-weight", type=float, default=0.0, help="Unlikelihood weight penalizing premature EOS right after a leading [mem:ID] tag when answer text follows (default 0.0)")
    p.add_argument("--anti-bare-cite-cf-prob", type=float, default=0.25, help="Probability of counterfactual [mem:ID] bare-cite EOS UL on non-leading-cite answerable rows when --anti-bare-cite-eos-weight > 0 (default 0.25)")
    p.add_argument("--anti-refusal-weight", type=float, default=0.0, help="Wave 9 T1 refusal-template UL weight on answerable rows, skipping token 0 'I' (default 0.0)")
    p.add_argument("--anti-refusal-prob", type=float, default=0.50, help="Probability of applying Wave 9 T1 refusal-template UL on eligible answerable rows (default 0.50)")
    p.add_argument("--anti-refusal-include-access-phrases", action="store_true", default=False, help="Step 2 (#1432): extend Wave 9 T1 refusal-template UL to also suppress 'I do not have access to personal information' / 'As an AI' privacy refusals on answerable rows (default False)")
    p.add_argument("--short-qa-eos-weight", type=float, default=0.0, help="Wave 9 T2 UL weight suppressing top-8 non-EOS continuations at final EOS on short gold answers (1..20 words) when p(EOS) < 0.5 (default 0.0)")
    p.add_argument("--w20-direct-eos-margin-weight", type=float, default=0.0, help="W20 opt-in (#781/#783): direct stop-vs-continue EOS margin softplus(gamma - (LSE_eos - LSE_non_eos)) at final EOS on short gold answers, ~111x stronger than short_qa_eos_weight (default 0.0)")
    p.add_argument("--w20-direct-eos-margin-gamma", type=float, default=1.0, help="Target log-odds margin gamma for --w20-direct-eos-margin-weight (default 1.0)")
    p.add_argument("--w20-direct-eos-max-body-words", type=int, default=20, help="Batch 9 (#1138): max post-citation body words eligible for --w20-direct-eos-margin-weight (default 20)")
    p.add_argument("--w20-direct-eos-skip-compound", action="store_true", default=False, help="Batch 9 (#1138): skip direct_eos on compound/list/multi-symbol answers (',', ';', '[', ']', or >=2 copied symbols) and skip onset_ce on pure-numeral/bracket bodies")
    p.add_argument("--w20-concise-losses-prose-only", action="store_true", default=False, help="Batch 9 (#1138/#1148): scope direct_eos and onset_ce strictly to source in {squad2_prose_qa, bridge2hop_prose_qa, commercial_concise_prose_qa, commercial_bridge2hop_prose_qa} (also skips onset_ce on pure-numeral/bracket bodies)")
    p.add_argument("--w20-abstain-token2-margin-weight", type=float, default=0.0, help="Batch 6 P0-4 opt-in (#999/#1001): 2nd-token abstention margin softplus(1.0 - (z_cannot - z_do)) after 'I' on unanswerable rows starting with 'I cannot', separating canonical unanswerability from generic privacy disclaimers (default 0.0)")
    p.add_argument("--w20-first-factual-onset-ce-weight", type=float, default=0.0, help="Batch 6 opt-in (#1001): extra CE weight on the first 2 body tokens immediately after leading [mem:ID] on concise factual answers, suppressing pre-span preambles (default 0.0)")
    p.add_argument("--w20-onset-max-body-words", type=int, default=8, help="Batch 9 (#1138): max post-citation body words eligible for --w20-first-factual-onset-ce-weight (default 8)")
    p.add_argument("--long-ans-anti-eos-weight", type=float, default=0.0, help="Wave 9 T2 UL weight suppressing interior EOS on long gold answers (default 0.0)")
    p.add_argument("--long-ans-anti-eos-min-words", type=int, default=200, help="Batch 9 (#1138/#1148): minimum post-citation body words eligible for --long-ans-anti-eos-weight (default 200; pass 9 or 21 to close the anti-EOS hole!)")
    p.add_argument("--distractor-page-dropout-prob", type=float, default=0.0, help="Wave 9 T3 probability of dropping each uncited distractor [mem:ID] block on answerable training docs (default 0.0)")
    p.add_argument("--doc-pack-order", choices=("forward", "u_shape", "mix_3way"), default="forward", help="Wave 13/14 opt-in: reorder [mem:ID] blocks in training docs to match eval pack order (default forward; mix_3way=40%% forward/40%% u_shape/20%% shuffle)")
    p.add_argument("--doc-pack-order-prob", type=float, default=None, help="Wave 13 opt-in: probability of applying --doc-pack-order per example (default: 1.0 when non-forward, else 0.0)")
    p.add_argument("--concise-answer-targets", action="store_true", default=False, help="Wave 10 opt-in: rewrite verbose SFT preambles (According to / Resolving conflicting facts) into canonical [mem:ID] <answer> during MongrelKV SFT only")
    p.add_argument("--concise-target-upsample", type=int, default=1, help="Wave 10 opt-in: repeat rewritten concise preamble rows N times (1..8, default 1) so short warm-starts override learned preamble reflexes")
    p.add_argument("--extra-sft-jsonl", action="append", default=[], help="Wave 10B opt-in: append verified standalone SFT JSONL slice (e.g. build_multidoc_conflict_slice.py output); fails closed if missing/empty")
    p.add_argument("--extra-sft-upsample", type=int, default=1, help="Wave 10B opt-in: repeat --extra-sft-jsonl rows N times (1..8, default 1)")
    p.add_argument("--nearmiss-prose-qa-jsonl", action="append", default=[], help="Batch 8 Stage-1 (#1104): disjoint near-miss abstention + SQuAD v2 short-span prose-QA JSONL (leakage-checked fail-closed) mixed at guaranteed per-step quota")
    p.add_argument("--nearmiss-prose-qa-batch-fraction", type=float, default=None, help="Batch 8 Stage-1 (#1104): exact per-step microbatch fraction in [0.0, 1.0] reserved for --nearmiss-prose-qa-jsonl (default None -> 0.35 when --nearmiss-prose-qa-jsonl is set, else 0.0)")
    p.add_argument("--canonicalize-abstain-targets", action="store_true", default=False, help="Batch 8 Stage-1 (#1104): rewrite all abstention targets (e.g. 'I do not...') to canonical ABSTAIN_ANSWER ('I cannot determine...') so 100%% fire tok2m (auto-enabled when --w20-abstain-token2-margin-weight > 0)")
    p.add_argument("--slot0-distractor-ul-weight", type=float, default=0.0, help="Wave 16 B1 opt-in: unlikelihood weight against slot-0 distractor literals when gold block is not slot 0 (default 0.0)")
    p.add_argument("--slot0-cite-ul-weight", type=float, default=0.0, help="Mechanism A opt-in: unlikelihood weight against slot-0 decoy [mem:ID] digit tokens at aligned leading citation positions (default 0.0)")
    p.add_argument("--within-gold-sibling-ul-weight", type=float, default=0.0, help="Mechanism B opt-in: unlikelihood weight against uncited sibling literals from the cited gold block itself (default 0.0)")
    p.add_argument("--odd-rank-upsample", type=int, default=1, help="Wave 16 B1 opt-in: repeat multi-block rows where a cited block sits at odd retrieval index (1..8, default 1)")
    p.add_argument("--teacher-gold-first", action="store_true", default=False, help="Cross-order teacher KL: place gold-cited block at slot 0 for 24L teacher forward to prevent SWA clipping during u_shape training")
    p.add_argument("--normalize-train-mem-headers", action="store_true", default=False, help="Normalize all training [mem:ID ...] headers to uniform eval-matched schema (eliminates repo= vs kind=note leakage)")
    p.add_argument("--p10b-distill-logit-weight", type=float, default=0.0, help="W19 pure-weights self-distill: output logit KL weight from p10b-active teacher into pure-weights student (default 0.0)")
    p.add_argument("--p10b-distill-attn-weight", type=float, default=0.0, help="W19 pure-weights self-distill: direct global-attention-map KL weight across global layers [5,11,17,23,29,35,41] (default 0.0)")
    p.add_argument("--p10b-distill-temp", type=float, default=1.0, help="Temperature for W19 p10b output logit KL distillation (default 1.0)")
    p.add_argument("--p10b-distill-prob", type=float, default=1.0, help="Probability of applying W19 p10b self-distillation per eligible document microbatch (default 1.0)")
    p.add_argument("--p10b-distill-teacher", choices=("auto", "adapter", "base", "self"), default="auto", help="Teacher source for W19 p10b self-distillation (auto uses frozen --teacher-adapter/--init-adapter else detached self)")
    p.add_argument("--p10b-distill-no-live-doc-k", action="store_true", default=False, help="Disable live document K/V STE recomputation on owning global layers during W19 p10b self-distillation")
    p.add_argument("--live-doc-kv-grad", action="store_true", default=False, help="Enable live document K/V STE recomputation on owning global layers for direct k_proj/v_proj document gradients even without p10b distillation")
    p.add_argument("--w20-two-pass-doc-vjp", action="store_true", default=False, help="W20 opt-in: Two-Pass Full-Document VJP Replay backpropagating exact dL/dK_l, dL/dV_l through all upstream document layers 0..max(scope) with gradient checkpointing")
    p.add_argument("--w20-attn-gate-kl-weight", type=float, default=0.0, help="W20 opt-in: decomposed Bernoulli memory-gate KL weight KL(Bern(m_T) || Bern(m_S)) over document attention mass (default 0.0)")
    p.add_argument("--w20-attn-pairwise-odds-weight", type=float, default=0.0, help="W20 opt-in: scale-invariant pairwise post-norm attention log-odds Huber loss over target vs competitor chunks and head vs tail (default 0.0)")
    p.add_argument("--w20-quant-margin-weight", type=float, default=0.0, help="W20 Lever #3 opt-in: quantization-cell margin stability loss [tau - m_t + alpha*sqrt(sum g^2 Delta^2 / 12)]_+ (default 0.0)")
    p.add_argument("--w20-quant-margin-tau", type=float, default=1.0, help="W20 Lever #3 safety logit margin floor tau (default 1.0)")
    p.add_argument("--w20-quant-margin-alpha", type=float, default=1.5, help="W20 Lever #3 quantization-noise std multiplier alpha (default 1.5)")
    p.add_argument("--w20-quant-margin-deploy-bits", default="", help="Optional explicit hypothetical deploy per-layer K/V bitwidth map for Lever #3 (default uses realized forward bitwidths)")
    p.add_argument("--w20-quant-margin-allow-detached-doc", action="store_true", default=False, help="Allow Lever #3 without live/Two-Pass doc KV gradients (query-margin-only ablation)")
    p.add_argument("--w20-multihop-interaction-weight", type=float, default=0.0, help="W20 Lever #4 opt-in: deletion-based 2-doc multi-hop interaction margin relu(tau - (l(A,B) - l(A) - l(B) + l(empty))) (default 0.0)")
    p.add_argument("--w20-multihop-interaction-tau", type=float, default=0.5, help="W20 Lever #4 positive interaction margin floor tau (default 0.5)")
    p.add_argument("--w20-multihop-interaction-prob", type=float, default=1.0, help="W20 Lever #4 probability of applying multi-hop interaction step on eligible 2-doc bridge rows (default 1.0)")
    p.add_argument("--w20-multihop-detach-empty", action=argparse.BooleanOptionalAction, default=True, help="W20 Lever #4 safety toggle (default True): detach l(empty) baseline so interaction margin cannot train mem_off hallucination shortcuts")
    p.add_argument("--w20-abstention-brier-weight", type=float, default=0.0, help="W20 Lever #5 opt-in: proper-scoring abstention Brier calibration (p_abstain - y_abstain)^2 over matched insufficient vs hard-positive rows (default 0.0)")
    p.add_argument("--w20-abstention-brier-ins-weight", type=float, default=1.0, help="Batch 10 (#1209/#1210 P1): class-balance multiplier applied to y=1 (insufficient/abstain) Brier rows relative to y=0 hard-positives (default 1.0; e.g. 6.0-10.0 to counter 1:17 class imbalance)")
    p.add_argument("--w20-brier-dialogue-ins-weight", type=float, default=None, help="Batch 11 (#1357): optional class-balance multiplier overriding --w20-abstention-brier-ins-weight strictly on source == 'commercial_multisession_dialogue_abs' (default None -> inherit --w20-abstention-brier-ins-weight; must be finite > 0 if set)")
    p.add_argument("--w20-abstention-brier-all-positives", action="store_true", default=False, help="W20 Lever #5 opt-in: apply Brier y=0 calibration to all non-abstain rows instead of restricting to matched hard-positive sparse-needle rows")
    p.add_argument("--w20-brier-post-cite-weight", type=float, default=0.0, help="W20H opt-in: post-']' citation-conditioned Brier penalty weight on positive rows suppressing refusal openings immediately after [mem:ID] (default 0.0)")
    p.add_argument("--w20-v-hidden-kd-weight", type=float, default=0.0, help="W20H opt-in: answer-aligned normalized hidden-state / V-readout MSE KD weight across global layers {5,11,17,23,29,35,41} from frozen CleanRAG/privileged teacher (default 0.0)")
    p.add_argument("--w20-v-kd-teacher-source", default="clean_support", choices=("clean_support", "full_doc"), help="Teacher forward source for --w20-v-hidden-kd-weight decoupled from --privileged-clean-support-kl-weight (default 'clean_support')")
    p.add_argument("--privileged-clean-support-kl-weight", type=float, default=0.0, help="W20H Rank-1 opt-in: privileged clean-support-only Text-RAG super-teacher answer-body KL weight (teacher reads gold S_required only with zero distractors; student reads noisy u_shape MongrelKV; default 0.0)")
    p.add_argument("--priv-kl-per-token-nll-tol", type=float, default=0.0, help="Per-token teacher-vs-student NLL tolerance for privileged KL masking (mask tokens where NLL_T > NLL_S + tol; default 0.0)")
    p.add_argument("--same-path-rag-kl-weight", type=float, default=0.0, help="W20H opt-in: same-path Text-RAG preservation KL weight anchoring student's own Text-RAG forward to frozen CleanRAG (default 0.0)")
    p.add_argument("--same-path-rag-kl-prob", type=float, default=0.50, help="W20H opt-in: probability of applying --same-path-rag-kl-weight per eligible positive document microbatch (default 0.50)")
    p.add_argument("--w20-gate-kl-evidence-only", action="store_true", default=False, help="W20H P0-4 opt-in: restrict Bern(m) memory-gate KL mask strictly to evidence chunk spans, excluding BOS/system/XML framing (default False)")
    p.add_argument("--use-eval-packer", action="store_true", default=False, help="W20H opt-in: route training document packing through exact eval packer _pack_evidence_hits_within_budget (default False)")
    p.add_argument("--l23-kv-lr-scale", type=float, default=1.0, help="W20H opt-in: LR multiplier applied to donor L23 k_proj/v_proj LoRA params to counter 4x shared-KV fan-out (e.g. 0.25; default 1.0)")
    p.add_argument("--global-only-lora", action="store_true", default=False, help="W20G/W20H opt-in: attach LoRA strictly to global KV-owning layers (q/k/v/o_proj) and global shared-KV consumers (q/o_proj), leaving 100%% of SWA layers and MLPs frozen (default False)")
    p.add_argument("--include-shared-readout-layers", action="store_true", default=False, help="Step 2 (#1432 / kimi #1429): explicitly include Bolt shared full-attention readout consumer layers (29, 35, 41) q_proj/o_proj in global-only LoRA targeting and --global-attn-lr-mult at 0 extra KV bytes/tok (default False)")
    p.add_argument("--merge-init-adapter-before-global-only", action="store_true", default=False, help="Batch 9 (#1138): merge --init-adapter into base_model in-memory (zero 16 GB disk copy) before attaching fresh --global-only-lora, composing exact standalone PEFT checkpoints via rank_pattern/alpha_pattern")
    p.add_argument("--freeze-mlp-lora", action="store_true", default=False, help="Batch 9 (#1138): exclude gate_proj/up_proj/down_proj MLP projections from non-global-only LoRA (freezing MLPs to protect local token priors like code_01)")
    p.add_argument("--pre-qat-oscar-rv", action="store_true", default=False, help="W20H opt-in: calibrate and fold pure-orthogonal OSCAR R_V (use_channel_scales=False) into base v_proj + consumer o_projs BEFORE LoRA/QAT, gated by BF16 cosine equivalence (default False)")
    p.add_argument("--pre-qat-oscar-rv-min-cos", type=float, default=0.9995, help="Minimum BF16 logit cosine required for --pre-qat-oscar-rv gate (default 0.9995)")
    p.add_argument("--pre-qat-oscar-rv-calib-docs", type=int, default=16, help="Number of train-only docs used to calibrate --pre-qat-oscar-rv (default 16)")
    p.add_argument("--pre-qat-oscar-rv-strict", action="store_true", default=False, help="Raise instead of rolling back cleanly if --pre-qat-oscar-rv fails the BF16 equivalence gate")
    p.add_argument("--pre-qat-oscar-rk", action="store_true", default=False, help="Batch 3 (#784) opt-in: calibrate and fold exact equal-gain 383/384D NoPE R_K orthogonal rotation into base k_proj + consumer q_projs BEFORE LoRA/QAT, gated by BF16 cosine equivalence (composes with --pre-qat-oscar-rv; default False)")
    p.add_argument("--pre-qat-oscar-rk-min-cos", type=float, default=0.9995, help="Minimum BF16 logit cosine required for --pre-qat-oscar-rk gate (default 0.9995)")
    p.add_argument("--pre-qat-oscar-rk-calib-docs", type=int, default=16, help="Number of train-only docs used to calibrate --pre-qat-oscar-rk (default 16)")
    p.add_argument("--pre-qat-oscar-rk-opt-steps", type=int, default=0, help="Optional Cayley refinement steps minimizing group-32 Q4/Q8 K distortion for --pre-qat-oscar-rk (default 0 = closed-form spectral+DCT-II)")
    p.add_argument("--pre-qat-oscar-rk-strict", action="store_true", default=False, help="Raise instead of rolling back cleanly if --pre-qat-oscar-rk fails the BF16 equivalence gate")
    p.add_argument("--p10b-rank0-attn-bias", type=float, default=0.5, help="W19 p10b teacher pre-citation flat rank-0 bias (default 0.5)")
    p.add_argument("--p10b-rank0-head-ramp", type=float, default=1.2, help="W19 p10b teacher pre-citation rank-0 linear head ramp peak (default 1.2)")
    p.add_argument("--p10b-head-ramp-tokens", type=int, default=128, help="W19 p10b teacher linear head ramp span in tokens (default 128)")
    p.add_argument("--p10b-slot0-damp", type=float, default=0.0, help="W19 p10b teacher pre-citation slot-0 damp (default 0.0 positive-only)")
    p.add_argument("--p10b-other-damp", type=float, default=0.0, help="W19 p10b teacher pre-citation other-chunk damp (default 0.0 positive-only)")
    p.add_argument("--p10b-cite-lock-head-ramp", type=float, default=1.5, help="W19 p10b teacher post-citation cite-lock linear head ramp peak (default 1.5)")
    p.add_argument("--p10b-cite-lock-noncite-damp", type=float, default=-1.0, help="W19 p10b teacher post-citation non-cited chunk damp (default -1.0)")
    p.add_argument("--p10b-decode-pos-shift", type=int, default=1024, help="W19 p10b teacher decode RoPE position shift (default 1024; student always uses 0)")
    p.add_argument("--u-shape-pad-distractors-to", type=int, default=0, help="W19 train-only multi-chunk synthesis: pad non-abstention docs with disjoint train-only distractors up to N chunks (0=off, e.g. 8)")
    p.add_argument("--u-shape-pad-prob", type=float, default=0.65, help="Probability of applying train-only distractor padding per eligible row (default 0.65)")
    p.add_argument("--u-shape-pad-gold-rank0-prob", type=float, default=0.80, help="Probability of placing gold block at retrieval rank 0 (Slot N-1 under u_shape) vs non-0 rank when padding (default 0.80)")
    p.add_argument("--global-attn-lr-mult", type=float, default=1.0, help="LR multiplier applied exclusively to global attention projections (q/k/v/o_proj on global layers) to preserve gencap on local SWA/MLP layers (default 1.0)")
    p.add_argument("--text-rag-only", action="store_true", default=False, help="Control mode: run full [doc + query + answer] prompt-text RAG forward with KV injection off using the identical loss/data recipe")
    p.add_argument("--text-rag-mix-ratio", type=float, default=0.0, help="Fraction in [0.0, 1.0) of valid main examples per optimizer step routed to plain-text RAG (requires exact integer ratio*grad_accum_steps and --fill-grad-accum when > 0; incompatible with --text-rag-only)")
    p.add_argument("--require-document-memory", action="store_true", default=False, help="Fail closed after loading/mixing if any training row has empty doc_txt, and fail during training if any sampled example produces 0 document tokens")
    p.add_argument("--lora-r", type=int, default=16)
    p.add_argument("--lora-alpha", type=int, default=32)
    p.add_argument("--lora-dropout", type=float, default=0.05)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--warmup-ratio", type=float, default=0.05)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--max-steps", type=int, default=800)
    p.add_argument("--grad-accum-steps", type=int, default=16)
    p.add_argument(
        "--fill-grad-accum",
        action="store_true",
        default=False,
        help="Continue drawing examples (up to 8x grad_accum_steps) until grad_accum_steps valid microbatches accumulate.",
    )
    p.add_argument("--save-steps", type=int, default=200)
    p.add_argument("--log-steps", type=int, default=10)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--bf16", action="store_true", default=False)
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
