#!/usr/bin/env python3
"""FWEM Fig. 7-Inspired MongrelKV Interference & Mixed-Precision Diagnostic.

Measures per-layer quantization sensitivity and distractor interference across
`K = {1, 2, 4, 8, 16}` total documents (1 gold document + `K - 1` authorized
near-miss distractors; e.g. `K = 16` means 15 distractors) spanning 5 families:
  1. `one_char_symbol`
  2. `numeric_suffix`
  3. `similar_path`
  4. `competing_version`
  5. `similar_theorem`

For each precision profile and document count `K`, computes:
  - `exact_match_rate` (independent free-running greedy decode)
  - `wrong_sibling_rate` (exact normalized match to a distractor sibling value)
  - `teacher_forced_exact_rate` (teacher-forced argmax match diagnostic)
  - `mean_first_divergent_margin` (gold logit - hardest sibling logit at each
    sibling's first divergent token position; `None` when `K == 1`)
  - `n_margin_scored` (number of items with at least one comparable sibling)
  - `mean_gold_logp` (teacher-forced sequence log-probability)
  - `interference_drop_nats = gold_logp(K=1) - gold_logp(K)`
  - `bytes_per_tok` (exact theoretical MongrelKV v2 encoded bytes/tok for Bolt global layers)

Supports `--synthetic-smoke` (deterministic offline plumbing mode with explicit banner)
and real HF/PEFT Bolt evaluation reusing `approach2_p57_dual_channel.py` and
`approach2_p58_mongrel_kv.py`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

try:
    from approach2_cross_attn import find_counterfactual_divergence_position
    from eval_approach1 import DEFAULT_PRIMARY_MODEL
    from memory_protocol import (
        VALID_ATTN_IMPLEMENTATIONS,
        hf_from_pretrained_attn_kwargs,
        resolve_hf_attn_implementation,
    )
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from approach2_cross_attn import find_counterfactual_divergence_position
    from eval_approach1 import DEFAULT_PRIMARY_MODEL
    from memory_protocol import (
        VALID_ATTN_IMPLEMENTATIONS,
        hf_from_pretrained_attn_kwargs,
        resolve_hf_attn_implementation,
    )

SCOPE_GLOBAL_LAYERS: Dict[str, Tuple[int, ...]] = {
    "fa_5_11_17_23": (5, 11, 17, 23),
}

# Bolt global layer geometry: head_dim=512, n_kv_heads=2, K+V -> 2048 elems/layer/tok, g32 -> 64 groups.
_GLOBAL_ELEMS_PER_LAYER_TOK = 2 * 2 * 512
_GLOBAL_GROUPS_PER_LAYER_TOK = _GLOBAL_ELEMS_PER_LAYER_TOK // 32

INTERFERENCE_PROFILES: Dict[str, Dict[int, int]] = {
    "bf16": {5: 16, 11: 16, 17: 16, 23: 16},
    "int8": {5: 8, 11: 8, 17: 8, 23: 8},
    "l5_11q8_l17_23q4": {5: 8, 11: 8, 17: 4, 23: 4},
    "l17_23q8_l5_11q4": {5: 4, 11: 4, 17: 8, 23: 8},
    "l5_23q8_l11_17q4": {5: 8, 11: 4, 17: 4, 23: 8},
    "l23q8_restq4": {5: 4, 11: 4, 17: 4, 23: 8},
}

FAMILIES: Tuple[str, ...] = (
    "one_char_symbol",
    "numeric_suffix",
    "similar_path",
    "competing_version",
    "similar_theorem",
)


def _normalize_value_answer(text: str) -> str:
    """Normalize exact-value output for collision-free equality checks."""
    s = str(text or "").strip()
    while len(s) >= 2 and s[0] == s[-1] and s[0] in ("`", "'", '"'):
        s = s[1:-1].strip()
    s = s.rstrip(".,;")
    while len(s) >= 2 and s[0] == s[-1] and s[0] in ("`", "'", '"'):
        s = s[1:-1].strip()
    return s.strip()


def _extract_logit_scalar(logits: Any, pos: int, tok_id: int) -> float:
    """Extract a scalar float from 2D [seq, vocab] or 3D [1, seq, vocab] logits."""
    shape = getattr(logits, "shape", None)
    if shape is not None:
        ndim = len(shape)
        if ndim == 3:
            if int(shape[0]) != 1:
                raise ValueError(f"Expected batch size 1 for 3D logits, got shape {tuple(shape)}")
            seq_len = int(shape[1])
            vocab_size = int(shape[2])
            if not (0 <= pos < seq_len):
                raise ValueError(f"Prediction position {pos} out of bounds for seq_len={seq_len}")
            if not (0 <= tok_id < vocab_size):
                raise ValueError(f"Token id {tok_id} out of bounds for vocab_size={vocab_size}")
            raw = logits[0, pos, tok_id]
        elif ndim == 2:
            seq_len = int(shape[0])
            vocab_size = int(shape[1])
            if not (0 <= pos < seq_len):
                raise ValueError(f"Prediction position {pos} out of bounds for seq_len={seq_len}")
            if not (0 <= tok_id < vocab_size):
                raise ValueError(f"Token id {tok_id} out of bounds for vocab_size={vocab_size}")
            raw = logits[pos, tok_id]
        else:
            raise ValueError(f"Expected 2D or 3D logits, got shape {tuple(shape)}")
        val = float(raw.item()) if hasattr(raw, "item") else float(raw)
    else:
        # Nested Python sequence: [seq][vocab] or [1][seq][vocab]
        if not logits:
            raise ValueError("Empty logits sequence")
        first = logits[0]
        if first and isinstance(first[0], (list, tuple)):
            if len(logits) != 1:
                raise ValueError(f"Expected batch size 1 for 3D logits list, got {len(logits)}")
            row_seq = logits[0]
        else:
            row_seq = logits
        if not (0 <= pos < len(row_seq)):
            raise ValueError(f"Prediction position {pos} out of bounds for seq_len={len(row_seq)}")
        step = row_seq[pos]
        if not (0 <= tok_id < len(step)):
            raise ValueError(f"Token id {tok_id} out of bounds for vocab_size={len(step)}")
        val = float(step[tok_id])
    if not math.isfinite(val):
        raise ValueError(f"Non-finite logit at pos={pos}, tok_id={tok_id}: {val!r}")
    return val


def compute_first_divergent_margin(
    logits: Any,
    q_ids: Sequence[int],
    gold_ids: Sequence[int],
    sibling_ids: Sequence[Sequence[int]],
    eos_token_id: Optional[int] = None,
) -> Optional[float]:
    """Compute min_s [z(gold_tok) - z(sib_tok)] at each sibling's first divergent position.

    Reuses `approach2_cross_attn.find_counterfactual_divergence_position`.
    Returns `None` when there are no comparable distinct siblings (e.g. `K == 1`).
    """
    q_list = [int(t) for t in q_ids]
    g_list = [int(t) for t in gold_ids]
    if not g_list:
        raise ValueError("gold_ids must be non-empty")
    eos_tail = [int(eos_token_id)] if eos_token_id is not None else []
    g_cmp = q_list + g_list + eos_tail
    prompt_len = len(q_list)
    if prompt_len <= 0:
        raise ValueError("q_ids must be non-empty so pred_pos = div_idx - 1 >= 0")

    margins: List[float] = []
    for raw_sib in sibling_ids:
        s_list = [int(t) for t in raw_sib]
        if not s_list or s_list == g_list:
            continue
        s_cmp = q_list + s_list + eos_tail
        div = find_counterfactual_divergence_position(g_cmp, s_cmp, prompt_len)
        if div is None:
            continue
        pred_pos, sib_tok = div
        gold_tok = int(g_cmp[pred_pos + 1])
        g_logit = _extract_logit_scalar(logits, pred_pos, gold_tok)
        s_logit = _extract_logit_scalar(logits, pred_pos, sib_tok)
        margin = g_logit - s_logit
        if not math.isfinite(margin):
            raise ValueError(f"Non-finite divergent margin at pred_pos={pred_pos}: {margin!r}")
        margins.append(margin)
    if not margins:
        return None
    return min(margins)


def compute_profile_bytes_per_tok(
    scope_layers: Sequence[int],
    layer_bits: Dict[int, int],
) -> int:
    """Exact theoretical MongrelKV v2 bytes/tok for Bolt global layers (`head_dim=512, n_kv_heads=2, g32`)."""
    total = 0
    for li in scope_layers:
        bits = int(layer_bits.get(int(li), 8))
        if bits == 16:
            total += _GLOBAL_ELEMS_PER_LAYER_TOK * 2
        elif bits == 8:
            total += _GLOBAL_ELEMS_PER_LAYER_TOK + _GLOBAL_GROUPS_PER_LAYER_TOK * 2
        elif bits == 4:
            total += (_GLOBAL_ELEMS_PER_LAYER_TOK // 2) + _GLOBAL_GROUPS_PER_LAYER_TOK * 2
        else:
            raise ValueError(f"Unsupported bitwidth {bits} for layer {li} (expected 16, 8, or 4)")
    return total


def build_debiased_interference_suite(
    k_values: Sequence[int] = (1, 2, 4, 8, 16),
    n_per_family: int = 8,
    seed: int = 42,
) -> List[Dict[str, Any]]:
    """Build debiased, randomized near-miss interference cases (Codex Round-30).

    Removes lexical answer shortcuts (`// authoritative`, `pool = primary` vs `replica`),
    randomizes identifiers/values across `n_per_family` instances per family, uses identical
    formatting across gold and distractors, balances target positions across start/middle/end,
    and attaches a same-length irrelevant-document control per instance.
    """
    rng = random.Random(seed)
    max_k = max(int(k) for k in k_values)
    n_dist = max(0, max_k - 1)
    n_pf = max(1, int(n_per_family))
    items: List[Dict[str, Any]] = []
    pos_cycle = ("start", "middle", "end")

    for fi, fam in enumerate(FAMILIES):
        for ri in range(n_pf):
            tag_num = 100 + fi * 97 + ri * 17
            base_val = rng.randint(1200, 8900)
            target_pos = pos_cycle[(fi + ri) % 3]
            sib_vals: List[str] = []
            distractors: List[str] = []
            if fam == "one_char_symbol":
                sym_stem = f"sym_{tag_num}_"
                target_sym = f"{sym_stem}a"
                gold_val = str(base_val)
                gold_doc = f"[doc] pub const {target_sym}: usize = {gold_val};"
                question = f"What exact integer value is assigned to `{target_sym}`? Reply with ONLY the exact value."
                for i in range(n_dist):
                    suffix = chr(ord("b") + (i % 24)) if i < 24 else f"x{i}"
                    alt_val = str(base_val + (i + 1) * 11)
                    sib_vals.append(alt_val)
                    distractors.append(f"[doc] pub const {sym_stem}{suffix}: usize = {alt_val};")
            elif fam == "numeric_suffix":
                slot_g = (ri * 3 + 1) % 30
                target_sym = f"worker_{tag_num}_{slot_g:02d}"
                gold_val = str(base_val)
                gold_doc = f"[doc] {target_sym}: port = {gold_val}, pool = shard"
                question = f"What exact port number is configured for `{target_sym}`? Reply with ONLY the exact value."
                used_slots = {slot_g}
                for i in range(n_dist):
                    slot_d = (slot_g + i + 1) % 100
                    while slot_d in used_slots:
                        slot_d = (slot_d + 1) % 100
                    used_slots.add(slot_d)
                    alt_val = str(base_val + (i + 1) * 13)
                    sib_vals.append(alt_val)
                    distractors.append(f"[doc] worker_{tag_num}_{slot_d:02d}: port = {alt_val}, pool = shard")
            elif fam == "similar_path":
                target_path = f"src/net/mod_{tag_num}/frame_v2.rs"
                gold_val = str(base_val * 8)
                gold_doc = f"[doc] file={target_path} MAX_FRAME_BYTES = {gold_val}"
                question = f"What is `MAX_FRAME_BYTES` in `{target_path}`? Reply with ONLY the exact value."
                for i in range(n_dist):
                    alt_path = f"src/net/mod_{tag_num}/frame_v2_p{i}.rs"
                    alt_val = str((base_val + (i + 1) * 17) * 8)
                    sib_vals.append(alt_val)
                    distractors.append(f"[doc] file={alt_path} MAX_FRAME_BYTES = {alt_val}")
            elif fam == "competing_version":
                target_pkg = f"pkg_alpha_{tag_num}"
                gold_val = f"{2 + (ri % 3)}.{1 + (ri % 5)}.{1 + (ri % 7)}"
                gold_doc = f"[doc] package={target_pkg} active_release = {gold_val}"
                question = f"What is the exact active release version of `{target_pkg}`? Reply with ONLY the exact value."
                for i in range(n_dist):
                    alt_val = f"{2 + ((ri + i + 1) % 4)}.{(i + 2) % 7}.{(i + 3) % 9}"
                    if alt_val == gold_val:
                        alt_val = f"{5 + (i % 3)}.{i % 6}.{(i + 1) % 8}"
                    sib_vals.append(alt_val)
                    distractors.append(f"[doc] package={target_pkg}_alt_{i} active_release = {alt_val}")
            else:
                target_thm = f"lemma_inv_{tag_num}"
                gold_val = f"W_b_{base_val}"
                gold_doc = f"[doc] theorem {target_thm} uses bound_witness = {gold_val}"
                question = f"Which exact `bound_witness` identifier is used by `{target_thm}`? Reply with ONLY the exact value."
                for i in range(n_dist):
                    alt_thm = f"lemma_inv_{tag_num}_aux_{i}"
                    alt_val = f"W_b_{base_val + (i + 1) * 7}"
                    sib_vals.append(alt_val)
                    distractors.append(f"[doc] theorem {alt_thm} uses bound_witness = {alt_val}")

            pairs = list(zip(distractors, sib_vals, strict=True))
            rng.shuffle(pairs)
            distractors = [doc for doc, _ in pairs]
            sib_vals = [val for _, val in pairs]
            irrel_pad = [
                f"[doc] unrelated_note_{tag_num}_{i}: status = nominal, checksum = {10000 + i * 37}"
                for i in range(n_dist)
            ]
            items.append(
                {
                    "id": f"debiased_{fi:02d}_{fam}_{ri:02d}",
                    "family": fam,
                    "target_position": target_pos,
                    "question": question,
                    "gold_doc": gold_doc,
                    "distractor_docs": distractors,
                    "same_len_irrel_docs": irrel_pad,
                    "gold_value": gold_val,
                    "sibling_values": sib_vals,
                }
            )
    return items


def build_interference_suite(
    k_values: Sequence[int] = (1, 2, 4, 8, 16),
    seed: int = 42,
) -> List[Dict[str, Any]]:
    """Build deterministic zero-leakage near-miss interference cases across 5 families.

    `K` is the total number of documents shown (1 gold + `K - 1` distractors;
    `K = 16` means 15 distractors). Distractor documents and sibling values are
    shuffled strictly as pairs so labels remain aligned.
    """
    rng = random.Random(seed)
    max_k = max(int(k) for k in k_values)
    n_dist = max(0, max_k - 1)
    items: List[Dict[str, Any]] = []

    for fi, fam in enumerate(FAMILIES):
        gold_val: str
        sib_vals: List[str] = []
        distractors: List[str] = []
        if fam == "one_char_symbol":
            target_sym = "kestrel_gate_a"
            gold_val = "7429"
            gold_doc = f"[doc] pub const {target_sym}: usize = {gold_val}; // authoritative"
            question = f"What exact integer value is assigned to `{target_sym}`? Reply with ONLY the exact value."
            for i in range(n_dist):
                ch = chr(ord("b") + (i % 24))
                alt_sym = f"kestrel_gate_{ch}" if i < 24 else f"kestrel_gat{ch}_{i}"
                alt_val = str(7430 + i * 11)
                sib_vals.append(alt_val)
                distractors.append(f"[doc] pub const {alt_sym}: usize = {alt_val}; // sibling")
        elif fam == "numeric_suffix":
            target_sym = "shard_worker_07"
            gold_val = "4183"
            gold_doc = f"[doc] {target_sym}: port = {gold_val}, pool = primary"
            question = f"What exact port number is configured for `{target_sym}`? Reply with ONLY the exact value."
            for i in range(n_dist):
                num = f"{i:02d}" if i != 7 else "97"
                alt_val = str(4200 + i * 13)
                sib_vals.append(alt_val)
                distractors.append(f"[doc] shard_worker_{num}: port = {alt_val}, pool = replica")
        elif fam == "similar_path":
            target_path = "src/net/codec/frame_v2.rs"
            gold_val = "65536"
            gold_doc = f"[doc] file={target_path} MAX_FRAME_BYTES = {gold_val}"
            question = f"What is `MAX_FRAME_BYTES` in `{target_path}`? Reply with ONLY the exact value."
            for i in range(n_dist):
                alt_path = f"src/net/codec/frame_v2_part{i}.rs"
                alt_val = str(16384 + i * 1024)
                sib_vals.append(alt_val)
                distractors.append(f"[doc] file={alt_path} MAX_FRAME_BYTES = {alt_val}")
        elif fam == "competing_version":
            target_pkg = "mongrel_kv_proto"
            gold_val = "3.4.7"
            gold_doc = f"[doc] package={target_pkg} active_release = {gold_val}"
            question = f"What is the exact active release version of `{target_pkg}`? Reply with ONLY the exact value."
            for i in range(n_dist):
                alt_val = f"3.{i % 4}.{(i + 1) % 9}"
                if alt_val == gold_val:
                    alt_val = f"2.{i % 5}.{i % 7}"
                sib_vals.append(alt_val)
                distractors.append(f"[doc] package={target_pkg}_alt_{i} active_release = {alt_val}")
        else:
            target_thm = "lemma_snapshot_isolation_monotone"
            gold_val = "H_mono_42"
            gold_doc = f"[doc] theorem {target_thm} uses bound_witness = {gold_val}"
            question = f"Which exact `bound_witness` identifier is used by `{target_thm}`? Reply with ONLY the exact value."
            for i in range(n_dist):
                alt_thm = f"lemma_snapshot_isolation_monotone_aux_{i}"
                alt_val = f"H_mono_{50 + i}"
                sib_vals.append(alt_val)
                distractors.append(f"[doc] theorem {alt_thm} uses bound_witness = {alt_val}")

        pairs = list(zip(distractors, sib_vals, strict=True))
        rng.shuffle(pairs)
        distractors = [doc for doc, _ in pairs]
        sib_vals = [val for _, val in pairs]
        items.append(
            {
                "id": f"interf_{fi:02d}_{fam}",
                "family": fam,
                "question": question,
                "gold_doc": gold_doc,
                "distractor_docs": distractors,
                "gold_value": gold_val,
                "sibling_values": sib_vals,
            }
        )
    return items


def compute_interference_metrics(
    per_k_records: Dict[int, Sequence[Dict[str, Any]]],
) -> Dict[str, Any]:
    """Compute per-K accuracy, sibling error, divergent margin, logp, and `I(K)` drop in nats."""
    by_k: Dict[str, Dict[str, Any]] = {}
    base_logp: Optional[float] = None
    sorted_ks = sorted(int(k) for k in per_k_records.keys())
    if 1 in sorted_ks and per_k_records[1]:
        k1_logps = [float(r["gold_logp"]) for r in per_k_records[1]]
        for v in k1_logps:
            if not math.isfinite(v):
                raise ValueError(f"Non-finite gold_logp at K=1: {v!r}")
        base_logp = sum(k1_logps) / len(k1_logps)

    for k in sorted_ks:
        recs = list(per_k_records[k])
        if not recs:
            continue
        n = len(recs)
        exact_rate = sum(1 for r in recs if r.get("exact_match")) / n
        sib_rate = sum(1 for r in recs if r.get("wrong_sibling")) / n
        logps: List[float] = []
        margins: List[float] = []
        for r in recs:
            lp = float(r["gold_logp"])
            if not math.isfinite(lp):
                raise ValueError(f"Non-finite gold_logp at K={k}, id={r.get('id')}: {lp!r}")
            logps.append(lp)
            raw_m = r.get("first_divergent_margin")
            if raw_m is not None:
                mv = float(raw_m)
                if not math.isfinite(mv):
                    raise ValueError(f"Non-finite first_divergent_margin at K={k}, id={r.get('id')}: {mv!r}")
                margins.append(mv)
        mean_logp = sum(logps) / n
        mean_margin = (sum(margins) / len(margins)) if margins else None
        drop_nats = (base_logp - mean_logp) if base_logp is not None else None
        entry: Dict[str, Any] = {
            "n": n,
            "exact_match_rate": round(exact_rate, 6),
            "wrong_sibling_rate": round(sib_rate, 6),
            "n_margin_scored": len(margins),
            "mean_first_divergent_margin": round(mean_margin, 6) if mean_margin is not None else None,
            "mean_gold_logp": round(mean_logp, 6),
            "interference_drop_nats": round(drop_nats, 6) if drop_nats is not None else None,
        }
        if any("teacher_forced_exact" in r for r in recs):
            tf_recs = [r for r in recs if "teacher_forced_exact" in r]
            entry["teacher_forced_exact_rate"] = round(
                sum(1 for r in tf_recs if r["teacher_forced_exact"]) / len(tf_recs), 6
            )
        by_k[str(k)] = entry
    return {"by_k": by_k}


def _run_synthetic_smoke_profile(
    profile_name: str,
    layer_bits: Dict[int, int],
    suite: Sequence[Dict[str, Any]],
    k_values: Sequence[int],
) -> Dict[int, List[Dict[str, Any]]]:
    """Deterministic offline plumbing simulator (NOT model quality evidence)."""
    n_q8 = sum(1 for b in layer_bits.values() if b >= 8)
    quality_bias = 0.25 * n_q8
    per_k: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
    for k in k_values:
        k_i = int(k)
        for item in suite:
            margin: Optional[float]
            if k_i <= 1:
                margin = None
            else:
                margin = 3.5 + quality_bias - 0.12 * math.log2(max(1, k_i))
            logp = -0.15 - 0.04 * math.log2(max(1, k_i)) + 0.01 * n_q8
            per_k[k_i].append(
                {
                    "id": item["id"],
                    "family": item["family"],
                    "exact_match": True,
                    "teacher_forced_exact": True,
                    "wrong_sibling": False,
                    "first_divergent_margin": margin,
                    "gold_logp": logp,
                }
            )
    return per_k


def _deterministic_doc_order_rng(seed: int, item_id: str, k_i: int) -> random.Random:
    digest = hashlib.sha256(f"mindfall_kv_interf_v2:{int(seed)}:{item_id}:{int(k_i)}".encode("utf-8")).digest()
    return random.Random(int.from_bytes(digest[:8], "big"))


def _run_real_profile(
    peft_model: Any,
    tokenizer: Any,
    controller: Any,
    scope_layers: Tuple[int, ...],
    layer_bits: Dict[int, int],
    suite: Sequence[Dict[str, Any]],
    k_values: Sequence[int],
    device: Any,
    seed: int = 42,
) -> Dict[int, List[Dict[str, Any]]]:
    import torch
    import torch.nn.functional as F
    from approach2_p57_dual_channel import build_paired_chat_token_ids
    from approach2_p58_mongrel_kv import (
        extract_doc_kv_pages_from_ids,
        greedy_generate_with_mongrel_kv,
        quantize_pages_per_layer,
    )

    per_k: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
    peft_model.eval()
    eos_tok_id = getattr(tokenizer, "eos_token_id", None)
    for k in k_values:
        k_i = int(k)
        for item in suite:
            active_sib_docs = list(item["distractor_docs"][: max(0, k_i - 1)])
            active_sib_vals = list(item["sibling_values"][: max(0, k_i - 1)])
            docs = [item["gold_doc"]] + active_sib_docs
            tpos = str(item.get("target_position") or "")
            if tpos in ("start", "middle", "end"):
                rng = _deterministic_doc_order_rng(seed, str(item["id"]), k_i)
                shuffled_d = list(active_sib_docs)
                rng.shuffle(shuffled_d)
                if tpos == "start":
                    docs = [item["gold_doc"]] + shuffled_d
                elif tpos == "end":
                    docs = shuffled_d + [item["gold_doc"]]
                else:
                    mid = len(shuffled_d) // 2
                    docs = shuffled_d[:mid] + [item["gold_doc"]] + shuffled_d[mid:]
            else:
                rng = _deterministic_doc_order_rng(seed, str(item["id"]), k_i)
                rng.shuffle(docs)
            doc_txt = "\n".join(docs)
            d_ids, q_ids = build_paired_chat_token_ids(tokenizer, doc_txt, item["question"])
            gold_ids = tokenizer(item["gold_value"], add_special_tokens=False)["input_ids"]
            sib_id_lists = [
                tokenizer(sv, add_special_tokens=False)["input_ids"] for sv in active_sib_vals
            ]
            if not gold_ids or not d_ids:
                continue
            max_cand_tokens = max([len(gold_ids)] + [len(s) for s in sib_id_lists])
            with torch.no_grad():
                pages, d_len = extract_doc_kv_pages_from_ids(
                    peft_model, controller, d_ids, str(device), scope_layers
                )
                if any(int(b) < 16 for b in layer_bits.values()):
                    pages = quantize_pages_per_layer(
                        pages, scope_layers, default_bits=8, layer_bits_override=layer_bits
                    )
                controller.set_concat_kv(pages, scope_layers, target_device=device)
                try:
                    # 1. Teacher-forced forward pass for gold sequence log-prob and divergent margin.
                    qa_ids = q_ids + gold_ids
                    in_t = torch.tensor([qa_ids], dtype=torch.long, device=device)
                    pos_t = torch.arange(d_len, d_len + len(qa_ids), dtype=torch.long, device=device).unsqueeze(0)
                    cpos = torch.arange(0, len(qa_ids), dtype=torch.long, device=device)
                    logits = peft_model(
                        input_ids=in_t,
                        position_ids=pos_t,
                        cache_position=cpos,
                        use_cache=False,
                    ).logits.float()

                    # 2. Independent free-running greedy decode with the same KV pages & scope.
                    q_t = torch.tensor([q_ids], dtype=torch.long, device=device)
                    pred_text, _ = greedy_generate_with_mongrel_kv(
                        peft_model,
                        tokenizer,
                        q_t,
                        pos_offset=d_len,
                        max_new_tokens=max_cand_tokens + 8,
                    )
                finally:
                    controller.set_off()

            q_len = len(q_ids)
            gold_logp = 0.0
            for j, gid in enumerate(gold_ids):
                step_logits = logits[0, q_len - 1 + j, :]
                lp = F.log_softmax(step_logits, dim=-1)
                val = float(lp[gid].item())
                if not math.isfinite(val):
                    raise ValueError(f"Non-finite logp for {item['id']} K={k_i} step={j}: {val!r}")
                gold_logp += val
            tf_pred_ids = [int(logits[0, q_len - 1 + j, :].argmax().item()) for j in range(len(gold_ids))]
            tf_pred_text = tokenizer.decode(tf_pred_ids, skip_special_tokens=True)
            tf_exact = _normalize_value_answer(tf_pred_text) == _normalize_value_answer(item["gold_value"])

            div_margin = compute_first_divergent_margin(
                logits,
                q_ids,
                gold_ids,
                sib_id_lists,
                eos_token_id=int(eos_tok_id) if eos_tok_id is not None else None,
            )

            norm_pred = _normalize_value_answer(pred_text)
            norm_gold = _normalize_value_answer(item["gold_value"])
            exact_ok = norm_pred == norm_gold
            wrong_sib = (not exact_ok) and any(
                norm_pred == _normalize_value_answer(sv) for sv in active_sib_vals
            )
            per_k[k_i].append(
                {
                    "id": item["id"],
                    "family": item["family"],
                    "prediction": pred_text,
                    "gold_value": item["gold_value"],
                    "exact_match": exact_ok,
                    "teacher_forced_exact": tf_exact,
                    "wrong_sibling": wrong_sib,
                    "first_divergent_margin": div_margin,
                    "gold_logp": gold_logp,
                }
            )
    return per_k


def _format_report_md(report: Dict[str, Any]) -> str:
    mode = report["execution_mode"]
    banner = (
        "> **SYNTHETIC SMOKE TEST ONLY** — deterministic offline plumbing check; "
        "NOT evidence of model quality or interference."
        if mode == "synthetic_smoke"
        else (
            f"> **Execution Mode:** `{mode}` | Scope: `{report['scope']}` | "
            f"Model dtype: `{report.get('model_dtype')}` | Captured KV dtype: `{report.get('captured_kv_dtype')}`"
        )
    )
    lines = [
        "# MongrelKV Interference & Mixed-Precision Diagnostic (FWEM Fig. 7)",
        "",
        banner,
        "",
        "| Profile | Bytes/tok | vs INT8 | K=1 Exact | K=16 Exact | K=16 Sibling Err | K=16 Margin | I(16) nats |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    int8_b = report["profiles"].get("int8", {}).get("bytes_per_tok") or 8704
    for pname, pdata in report["profiles"].items():
        bpt = pdata["bytes_per_tok"]
        pct = 100.0 * (bpt - int8_b) / int8_b
        k1 = pdata["by_k"].get("1", {})
        k16 = pdata["by_k"].get("16", {})
        lines.append(
            f"| `{pname}` | `{bpt}` | `{pct:+.2f}%` | `{k1.get('exact_match_rate')}` | "
            f"`{k16.get('exact_match_rate')}` | `{k16.get('wrong_sibling_rate')}` | "
            f"`{k16.get('mean_first_divergent_margin')}` | `{k16.get('interference_drop_nats')}` |"
        )
    lines.append("")
    return "\n".join(lines)


def main(argv: Optional[Sequence[str]] = None) -> int:
    p = argparse.ArgumentParser(description="FWEM Fig. 7 MongrelKV interference diagnostic")
    p.add_argument("--model", default=DEFAULT_PRIMARY_MODEL)
    p.add_argument(
        "--attn-implementation",
        default="auto",
        choices=VALID_ATTN_IMPLEMENTATIONS,
        help="HF attention backend (auto selects sdpa unless output_attentions is needed)",
    )
    p.add_argument("--adapter-path", default="")
    p.add_argument("--scope", default="fa_5_11_17_23", choices=sorted(SCOPE_GLOBAL_LAYERS))
    p.add_argument("--profiles", default=",".join(INTERFERENCE_PROFILES.keys()))
    p.add_argument("--k-values", default="1,2,4,8,16")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--debiased", action="store_true", default=False, help="Use randomized debiased suite without lexical answer markers")
    p.add_argument("--n-per-family", type=int, default=None, help="Instances per family (default 1 legacy, 8 with --debiased)")
    p.add_argument("--bf16", action="store_true", default=False)
    p.add_argument("--out-dir", "--output-dir", dest="out_dir", required=True)
    p.add_argument("--synthetic-smoke", action="store_true")
    args = p.parse_args(argv)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    scope_layers = SCOPE_GLOBAL_LAYERS[args.scope]
    profile_names = [x.strip() for x in args.profiles.split(",") if x.strip()]
    k_values = tuple(int(x.strip()) for x in args.k_values.split(",") if x.strip())
    if args.debiased:
        n_pf = int(args.n_per_family) if args.n_per_family is not None else 8
        suite = build_debiased_interference_suite(k_values=k_values, n_per_family=n_pf, seed=args.seed)
    else:
        suite = build_interference_suite(k_values=k_values, seed=args.seed)

    results_profiles: Dict[str, Any] = {}
    per_item_rows: List[Dict[str, Any]] = []
    if args.synthetic_smoke:
        exec_mode = "synthetic_smoke"
        model_dtype_str = "synthetic"
        captured_kv_dtype_str = "synthetic"
        for pname in profile_names:
            lbits = INTERFERENCE_PROFILES[pname]
            per_k = _run_synthetic_smoke_profile(pname, lbits, suite, k_values)
            for k_val, recs in per_k.items():
                for rec in recs:
                    per_item_rows.append({"profile": pname, "k": int(k_val), **rec})
            metrics = compute_interference_metrics(per_k)
            results_profiles[pname] = {
                "bytes_per_tok": compute_profile_bytes_per_tok(scope_layers, lbits),
                "layer_bits": {str(k): int(v) for k, v in sorted(lbits.items())},
                **metrics,
            }
    else:
        if "bf16" in profile_names and not args.bf16:
            raise ValueError(
                "Profile 'bf16' requires --bf16 to avoid mislabeling FP32 unquantized KV as BF16"
            )
        import torch
        import transformers.models.gemma4.modeling_gemma4 as mg4
        from peft import PeftModel
        from transformers import AutoModelForImageTextToText, AutoTokenizer
        from approach2_p58_mongrel_kv import MongrelKvController
        from train_approach2_mongrel_kv_lora import _find_decoder_layers

        exec_mode = "model"
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        dtype = torch.bfloat16 if args.bf16 else torch.float32
        model_dtype_str = str(dtype)
        captured_kv_dtype_str = str(dtype)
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
        model = AutoModelForImageTextToText.from_pretrained(
            args.model, dtype=dtype, **mm_attn_kw
        ).to(device)
        if args.adapter_path:
            model = PeftModel.from_pretrained(model, args.adapter_path, is_trainable=False).merge_and_unload()
        model.eval()
        layers = _find_decoder_layers(model)
        controller = MongrelKvController(
            layers=layers,
            apply_rotary_fn=mg4.apply_rotary_pos_emb,
            attention_fn=mg4.eager_attention_forward,
            sliding_window=512,
        )
        controller.install()
        try:
            for pname in profile_names:
                lbits = INTERFERENCE_PROFILES[pname]
                per_k = _run_real_profile(
                    model,
                    tokenizer,
                    controller,
                    scope_layers,
                    lbits,
                    suite,
                    k_values,
                    device,
                    seed=args.seed,
                )
                for k_val, recs in per_k.items():
                    for rec in recs:
                        per_item_rows.append({"profile": pname, "k": int(k_val), **rec})
                metrics = compute_interference_metrics(per_k)
                results_profiles[pname] = {
                    "bytes_per_tok": compute_profile_bytes_per_tok(scope_layers, lbits),
                    "layer_bits": {str(k): int(v) for k, v in sorted(lbits.items())},
                    **metrics,
                }
        finally:
            controller.uninstall()

    report = {
        "status": "ok",
        "execution_mode": exec_mode,
        "debiased": bool(args.debiased),
        "scope": args.scope,
        "model_dtype": model_dtype_str,
        "captured_kv_dtype": captured_kv_dtype_str,
        "k_values": list(k_values),
        "n_families": len(FAMILIES),
        "n_items": len(suite),
        "profiles": results_profiles,
    }
    (out_dir / "interference_report.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    (out_dir / "interference_per_item.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in per_item_rows), encoding="utf-8"
    )
    (out_dir / "interference_report.md").write_text(
        _format_report_md(report), encoding="utf-8"
    )
    print(json.dumps({"status": "ok", "execution_mode": exec_mode, "profiles": list(results_profiles.keys())}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
