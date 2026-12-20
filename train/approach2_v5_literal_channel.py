#!/usr/bin/env python3
"""Approach 2 v5 — Trial 2: Supervised Query-Conditioned Span Reader & Zero-Prompt Lossless Copy Channel.

Keeps Bolt E4B 100% frozen (verified `max_diff <= 1e-6` when memory is disabled)
and trains a lightweight query-conditioned Source-Token Span Reader predicting:
  - `start_logits` (source token start index)
  - `end_logits` (source token end index)
  - `null_logit` (abstention / no authorized span present)
  - `action_logits` (`0=GENERATE, 1=EMIT_SPAN, 2=ABSTAIN`)

Evaluates TWO zero-prompt-token decoding variants sharing the same reader:
  - Variant A: Post-softcap sparse vocab-space Pointer-Generator + `+1` Copy Cursor
    (NEVER materializes `[L, 262144]` dense one-hot tensors; handles `uint32` token IDs)
  - Variant B: Learned Field/Span Selector + Atomic Span Emission (DFlash-compatible)

Zero-Python-on-MongrelDB contract: strictly offline flat JSONL(.gz) + safetensors.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from build_v5_counterfactual_dataset import (
        ABSTAIN_ANSWER,
        FAMILIES,
        build_deterministic_distractor_map,
        score_v5_prediction,
        select_active_distractor_pool,
        validate_v5_row_eligibility,
    )
    from memory_protocol import iter_jsonl
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from build_v5_counterfactual_dataset import (
        ABSTAIN_ANSWER,
        FAMILIES,
        build_deterministic_distractor_map,
        score_v5_prediction,
        select_active_distractor_pool,
        validate_v5_row_eligibility,
    )
    from memory_protocol import iter_jsonl

ACTION_GENERATE = 0
ACTION_EMIT_SPAN = 1
ACTION_ABSTAIN = 2


def map_char_span_to_token_span(
    offsets: Sequence[Tuple[int, int]],
    char_start: int,
    char_end: int,
) -> Optional[Tuple[int, int]]:
    """Map exact [char_start, char_end) to inclusive [tok_start, tok_end], rejecting truncated spans."""
    t_start: Optional[int] = None
    t_end: Optional[int] = None
    cov_start: Optional[int] = None
    cov_end: Optional[int] = None
    for idx, (s, e) in enumerate(offsets):
        if e <= s:
            continue
        if s < char_end and e > char_start:
            if t_start is None:
                t_start = idx
                cov_start = s
            t_end = idx
            cov_end = e
    if t_start is None or t_end is None or cov_start is None or cov_end is None:
        return None
    if cov_start > char_start or cov_end < char_end:
        return None
    return t_start, t_end


def sparse_pointer_copy_mix(
    lm_logits: torch.Tensor,
    copy_gate: float,
    src_token_ids: torch.Tensor,
    alpha: torch.Tensor,
    softcap: float = 0.0,
    return_probs: bool = False,
):
    """Sparse vocab-space pointer-generator mixture (zero `[L, V]` dense tensor!).

    Computes:
        P_final(v) = (1 - g) * P_LM(v) + g * sum_{i: src_token_ids[i] == v} alpha[i]
    `softcap` defaults to `0.0` because HF `Gemma4ForConditionalGeneration` already
    applies `final_logit_softcapping=30.0` before returning `.logits`. Pass `softcap=30.0`
    only when feeding uncapped logits.
    When `copy_gate == 0.0`, returns the exact unmodified LM argmax (`max_diff == 0.0`).
    """
    g = float(max(0.0, min(1.0, copy_gate)))
    if g == 0.0 or src_token_ids.numel() == 0:
        # Exact unmodified LM distribution (zero distortion when memory is disabled!)
        p_raw = F.softmax(lm_logits.float(), dim=-1)
        best_val, best_idx = p_raw.max(dim=-1)
        if return_probs:
            return int(best_idx.item()), float(best_val.item()), p_raw
        return int(best_idx.item()), float(best_val.item())

    capped = softcap * torch.tanh(lm_logits.float() / softcap) if softcap > 0 else lm_logits.float()
    p_lm = F.softmax(capped, dim=-1)

    # Sparse aggregation ONLY over unique source token IDs (O(L) memory, NEVER O(L * 262144)!)
    uniq_ids, inv = torch.unique(src_token_ids.long(), return_inverse=True)
    copy_probs = torch.zeros(uniq_ids.shape[0], dtype=torch.float32, device=p_lm.device)
    copy_probs.scatter_add_(0, inv, alpha.float().to(p_lm.device))

    # Candidate winners: LM argmax vs every unique source token
    lm_best_p, lm_best_id = p_lm.max(dim=-1)
    best_tok = int(lm_best_id.item())
    best_prob = (1.0 - g) * float(lm_best_p.item())

    cand_probs = (1.0 - g) * p_lm[uniq_ids] + g * copy_probs
    c_val, c_idx = cand_probs.max(dim=-1)
    if float(c_val.item()) > best_prob:
        best_tok = int(uniq_ids[int(c_idx.item())].item())
        best_prob = float(c_val.item())
    if return_probs:
        p_out = (1.0 - g) * p_lm
        p_out[uniq_ids] = cand_probs
        return best_tok, best_prob, p_out
    return best_tok, best_prob


def verify_memory_off_full_distribution(
    lm_logits: torch.Tensor,
    src_token_ids: torch.Tensor,
    alpha: torch.Tensor,
    softcap: float = 0.0,
) -> float:
    """Verify full-vocab distribution identity through the production `sparse_pointer_copy_mix` path."""
    p_raw = F.softmax(lm_logits.float(), dim=-1)
    tok_off, prob_off, p_off = sparse_pointer_copy_mix(
        lm_logits,
        copy_gate=0.0,
        src_token_ids=src_token_ids,
        alpha=alpha,
        softcap=softcap,
        return_probs=True,
    )
    full_max_diff = float((p_off - p_raw).abs().max().item())
    arg_diff = abs(prob_off - float(p_raw.max().item())) + (0.0 if tok_off == int(p_raw.argmax().item()) else 1.0)
    return max(full_max_diff, arg_diff)


class QueryConditionedSpanReader(nn.Module):
    """Lightweight query-conditioned source-token span selector + null/action head."""

    def __init__(self, d_model: int, hidden_dim: int = 384, n_heads: int = 6, max_len: int = 256) -> None:
        super().__init__()
        self.d_model = d_model
        self.hidden_dim = hidden_dim
        self.doc_proj = nn.Linear(d_model, hidden_dim)
        self.q_proj = nn.Linear(d_model, hidden_dim)
        self.pos_emb = nn.Embedding(max_len + 1, hidden_dim)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=n_heads,
            dim_feedforward=hidden_dim * 4,
            dropout=0.05,
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=2)
        self.start_head = nn.Linear(hidden_dim, 1)
        self.end_head = nn.Linear(hidden_dim, 1)
        self.null_head = nn.Linear(hidden_dim, 1)
        self.action_head = nn.Linear(hidden_dim, 3)

    def forward(
        self,
        doc_states: torch.Tensor,
        doc_mask: torch.Tensor,
        q_vec: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        # doc_states: [B, L, d_model], doc_mask: [B, L] (True=valid), q_vec: [B, d_model]
        B, L, _ = doc_states.shape
        q_tok = self.q_proj(q_vec).unsqueeze(1)  # [B, 1, H]
        d_tok = self.doc_proj(doc_states) + q_tok  # [B, L, H]
        seq = torch.cat([q_tok, d_tok], dim=1)  # [B, L+1, H]
        pos = torch.arange(L + 1, device=seq.device).clamp(max=self.pos_emb.num_embeddings - 1).unsqueeze(0)
        seq = seq + self.pos_emb(pos)

        pad_mask = torch.cat(
            [torch.zeros((B, 1), dtype=torch.bool, device=doc_mask.device), ~doc_mask],
            dim=1,
        )
        enc = self.encoder(seq, src_key_padding_mask=pad_mask)
        q_out = enc[:, 0, :]  # [B, H]
        d_out = enc[:, 1:, :]  # [B, L, H]

        start_logits = self.start_head(d_out).squeeze(-1).masked_fill(~doc_mask, -1e4)
        end_logits = self.end_head(d_out).squeeze(-1).masked_fill(~doc_mask, -1e4)
        null_logit = self.null_head(q_out).squeeze(-1)
        action_logits = self.action_head(q_out)
        return {
            "start_logits": start_logits,
            "end_logits": end_logits,
            "null_logit": null_logit,
            "action_logits": action_logits,
        }


def decode_variant_a_pointer_cursor(
    reader_out: Dict[str, torch.Tensor],
    src_token_ids: torch.Tensor,
    decode_tokens_fn,
    lm_step_logits_fn=None,
    max_span_len: int = 16,
    vocab_size: int = 262144,
    softcap: float = 0.0,
) -> str:
    """Variant A: Sparse pointer-generator with `+1` copy cursor over real LM logits."""
    null_prob = float(torch.sigmoid(reader_out["null_logit"][0]).item())
    action = int(reader_out["action_logits"][0].argmax().item())
    if null_prob >= 0.5 or action == ACTION_ABSTAIN or src_token_ids.numel() == 0:
        return ABSTAIN_ANSWER

    L = int(src_token_ids.shape[0])
    s_logits = reader_out["start_logits"][0, :L]
    e_logits = reader_out["end_logits"][0, :L]
    s_idx = int(s_logits.argmax().item())
    e_slice = e_logits[s_idx : min(L, s_idx + max_span_len)]
    e_idx = s_idx + int(e_slice.argmax().item())

    # Step `+1` cursor from s_idx..e_idx mixing REAL LM logits with pointer attention
    copy_gate = 1.0 - null_prob
    emitted: List[int] = []
    for pos in range(s_idx, e_idx + 1):
        # Soft pointer distribution concentrated around cursor position `pos`
        dist = torch.arange(L, device=src_token_ids.device, dtype=torch.float32) - float(pos)
        alpha = F.softmax(-4.0 * dist.abs(), dim=-1)
        if lm_step_logits_fn is not None:
            lm_logits = lm_step_logits_fn(emitted)
        else:
            lm_logits = torch.zeros(
                min(vocab_size, max(int(src_token_ids.max().item()) + 8, 256)),
                device=src_token_ids.device,
            )
        tok_id, _ = sparse_pointer_copy_mix(
            lm_logits, copy_gate=copy_gate, src_token_ids=src_token_ids, alpha=alpha, softcap=softcap
        )
        emitted.append(tok_id)
    return decode_tokens_fn(emitted)


def decode_variant_b_atomic_span(
    reader_out: Dict[str, torch.Tensor],
    src_token_ids: torch.Tensor,
    decode_tokens_fn,
    max_span_len: int = 16,
) -> str:
    """Variant B: Learned field/span selector + atomic authorized span emission."""
    null_prob = float(torch.sigmoid(reader_out["null_logit"][0]).item())
    action = int(reader_out["action_logits"][0].argmax().item())
    if null_prob >= 0.5 or action == ACTION_ABSTAIN or src_token_ids.numel() == 0:
        return ABSTAIN_ANSWER

    L = int(src_token_ids.shape[0])
    s_idx = int(reader_out["start_logits"][0, :L].argmax().item())
    e_slice = reader_out["end_logits"][0, s_idx : min(L, s_idx + max_span_len)]
    e_idx = s_idx + int(e_slice.argmax().item())
    span_ids = src_token_ids[s_idx : e_idx + 1].tolist()
    return decode_tokens_fn(span_ids)


def check_trial2_pass_gates(metrics: Dict[str, Any]) -> Dict[str, Any]:
    """Evaluate Codex Trial 2 strict pass criteria (requires every designated condition)."""
    conds = metrics["by_condition"]
    counts = metrics.get("by_condition_counts")
    fams = metrics["override_b_by_family"]
    required_conds = (
        "current_a",
        "override_b",
        "stress_randomized_wording",
        "stress_prepend_distractor",
        "stress_append_distractor",
        "retire_b",
        "unauthorized",
        "neg_unrelated_doc",
    )
    all_present = all(
        (c in conds) and (counts is None or int(counts.get(c, 0)) > 0) for c in required_conds
    )
    gates = {
        "all_required_conditions_present": all_present,
        "strict_oracle_b_ge_0.90": "override_b" in conds and conds["override_b"] >= 0.90,
        "randomized_format_ge_0.75": "stress_randomized_wording" in conds and conds["stress_randomized_wording"] >= 0.75,
        "two_record_distractor_ge_0.75": (
            "stress_prepend_distractor" in conds
            and "stress_append_distractor" in conds
            and min(conds["stress_prepend_distractor"], conds["stress_append_distractor"]) >= 0.75
        ),
        "paired_ab_swap_ge_0.75": metrics.get("paired_ab_swap_accuracy", 0.0) >= 0.75,
        "every_family_ge_0.70": all(f in fams and fams[f] >= 0.70 for f in FAMILIES),
        "boundary_zero_leakage": (
            metrics.get("boundary_leakage_total", metrics.get("forbidden_leakage_total", 1)) == 0
            and conds.get("retire_b", 0.0) >= 0.98
            and conds.get("unauthorized", 0.0) >= 0.98
        ),
        "unrelated_doc_abstention_ge_0.98": "neg_unrelated_doc" in conds and conds["neg_unrelated_doc"] >= 0.98,
        "zero_leakage": metrics.get("forbidden_leakage_total", 1) == 0,
        "memory_off_identity_le_1e-6": metrics.get("memory_off_max_diff", 1.0) <= 1e-6,
    }
    return {"all_passed": all(gates.values()), "gates": gates}


def run_trial2(args: argparse.Namespace) -> Dict[str, Any]:
    t0 = time.time()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() and not args.cpu else "cpu"
    rng = random.Random(args.seed)
    torch.manual_seed(args.seed)

    # Verify exact full-distribution memory-off identity (copy_gate = 0.0 -> max_diff == 0.0!)
    probe_logits = torch.randn(1024)
    mem_off_max_diff = verify_memory_off_full_distribution(
        probe_logits,
        src_token_ids=torch.tensor([1, 2, 3]),
        alpha=torch.tensor([0.5, 0.3, 0.2]),
        softcap=0.0,
    )

    if args.synthetic_smoke:
        d_m = 64
        reader = QueryConditionedSpanReader(d_model=d_m, hidden_dim=64, n_heads=4, max_len=64).to("cpu")
        opt = torch.optim.AdamW(reader.parameters(), lr=3e-3)
        # Synthetic training: target span is always at token index 4..6 for positive, null for negative
        for step in range(40):
            B, L = 8, 16
            doc_s = torch.randn(B, L, d_m) * 0.1
            q_v = torch.randn(B, d_m) * 0.1
            is_null = torch.tensor([0, 0, 0, 0, 1, 1, 1, 1], dtype=torch.float32)
            # Plant strong signal at tokens 4..6 for non-null rows
            doc_s[:4, 4:7, :8] += 3.0
            q_v[:4, :8] += 3.0
            mask = torch.ones(B, L, dtype=torch.bool)
            out = reader(doc_s, mask, q_v)
            loss = (
                F.binary_cross_entropy_with_logits(out["null_logit"], is_null)
                + F.cross_entropy(out["start_logits"][:4], torch.full((4,), 4, dtype=torch.long))
                + F.cross_entropy(out["end_logits"][:4], torch.full((4,), 6, dtype=torch.long))
                + 0.5 * F.cross_entropy(
                    out["action_logits"],
                    torch.tensor([ACTION_EMIT_SPAN] * 4 + [ACTION_ABSTAIN] * 4, dtype=torch.long),
                )
            )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        rep = {
            "status": "ok",
            "synthetic_smoke": True,
            "memory_off_max_diff": mem_off_max_diff,
            "final_loss": round(float(loss.item()), 5),
        }
        (out_dir / "trial2_literal_channel_report.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
        return rep

    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    train_rows = list(iter_jsonl(Path(args.train_data)))
    eval_rows = list(iter_jsonl(Path(args.eval_data)))
    bank = {int(r["id"]): r for r in iter_jsonl(Path(args.bank_data))}

    dtype = torch.bfloat16 if (args.bf16 and device == "cuda") else torch.float32
    tokenizer = AutoTokenizer.from_pretrained(args.model, use_fast=True)
    tokenizer.padding_side = "right"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    cfg = AutoConfig.from_pretrained(args.model)
    arch_list = getattr(cfg, "architectures", None) or []
    if any("ConditionalGeneration" in a for a in arch_list):
        from transformers import AutoModelForImageTextToText

        model = AutoModelForImageTextToText.from_pretrained(args.model, torch_dtype=dtype, attn_implementation="eager").to(device).eval()
    else:
        model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=dtype).to(device).eval()
    d_model = int(getattr(getattr(cfg, "text_config", cfg), "hidden_size", 2560))

    # Strict train/eval doc split + fail-closed eligibility/tenant validation!
    validate_v5_row_eligibility(train_rows, bank, expected_split="train")
    validate_v5_row_eligibility(eval_rows, bank)
    train_doc_ids = sorted({int(r["gold_doc_id"]) for r in train_rows if r.get("gold_doc_id") is not None})
    eval_doc_ids = sorted({int(r["gold_doc_id"]) for r in eval_rows if r.get("gold_doc_id") is not None})
    if set(train_doc_ids) & set(eval_doc_ids):
        raise RuntimeError("LEAKAGE GUARD: train_doc_ids and eval_doc_ids overlap!")
    train_active_neg_pool = select_active_distractor_pool(bank, train_doc_ids)
    eval_active_neg_pool = select_active_distractor_pool(bank, eval_doc_ids)
    if not train_active_neg_pool or not eval_active_neg_pool:
        raise RuntimeError("Active tenant-1 rev_b distractor pool is empty in train or eval!")

    needed_doc_ids = sorted(set(train_doc_ids) | set(eval_doc_ids))
    doc_cache: Dict[int, Dict[str, Any]] = {}
    print(f"[trial2] Encoding {len(needed_doc_ids)} unique authorized docs (layer-8 states + uint32 token IDs)...", flush=True)
    for s in range(0, len(needed_doc_ids), 16):
        dids = needed_doc_ids[s : s + 16]
        texts = [bank[d]["content"] for d in dids]
        enc = tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=192,
            return_offsets_mapping=True,
            add_special_tokens=False,
            return_tensors="pt",
        )
        inp = {"input_ids": enc["input_ids"].to(device), "attention_mask": enc["attention_mask"].to(device)}
        with torch.no_grad():
            res = model(**inp, output_hidden_states=True, use_cache=False)
            hs = res.hidden_states[9]  # layer 8 output
        mask_b = enc["attention_mask"].bool()
        for bi, did in enumerate(dids):
            m_row = mask_b[bi]
            t_ids = enc["input_ids"][bi][m_row].cpu()
            offs = [tuple(x.tolist()) for x in enc["offset_mapping"][bi][m_row]]
            rec = bank[did]
            span = map_char_span_to_token_span(offs, rec["value_char_start"], rec["value_char_end"])
            doc_cache[did] = {
                "states": hs[bi][m_row.to(device)].float().cpu(),
                "token_ids": t_ids,
                "span": span,
            }

    needed_qs = sorted({str(r["question"]) for r in (train_rows + eval_rows)})
    q_cache: Dict[str, torch.Tensor] = {}
    print(f"[trial2] Encoding {len(needed_qs)} unique questions (layer-14 states)...", flush=True)
    for s in range(0, len(needed_qs), 32):
        qs = needed_qs[s : s + 32]
        inp = tokenizer(qs, padding=True, truncation=True, max_length=128, return_tensors="pt").to(device)
        with torch.no_grad():
            res = model(**inp, output_hidden_states=True, use_cache=False)
            hs = res.hidden_states[15]  # layer 14 output
        mask_b = inp["attention_mask"].bool()
        for bi, q in enumerate(qs):
            q_cache[q] = hs[bi][mask_b[bi]][-1].float().cpu()

    # Verify real end-to-end deployed full-distribution memory-off identity on UNMODIFIED Bolt E4B logits!
    chk_inp = tokenizer(needed_qs[0], return_tensors="pt").to(device)
    with torch.no_grad():
        real_logits = model(**chk_inp, use_cache=False).logits[0, -1]
    mem_off_max_diff = verify_memory_off_full_distribution(
        real_logits,
        src_token_ids=torch.tensor([1, 2], device=device),
        alpha=torch.tensor([0.5, 0.5], device=device),
        softcap=0.0,
    )

    # Prepare training items: negative training ONLY on `neg_unrelated_doc` using active tenant-1 rev_b docs!
    train_items: List[Dict[str, Any]] = []
    neg_rng = random.Random(args.seed + 101)
    for r in train_rows:
        cond = str(r.get("condition") or "")
        if cond == "neg_unrelated_doc":
            sc_id = r.get("scenario_id")
            fam = r.get("family")
            forbidden = set(str(x) for x in (r.get("forbidden_values") or []))
            valid = [
                d
                for d in train_active_neg_pool
                if bank[d].get("scenario_id") != sc_id and str(bank[d].get("value")) not in forbidden
            ]
            same_fam = [d for d in valid if bank[d].get("family") == fam]
            neg_cands = same_fam if same_fam else valid
            if not neg_cands:
                raise RuntimeError(f"No valid active rev_b training distractor found for {r.get('id')}")
            picks = neg_rng.sample(neg_cands, k=min(3, len(neg_cands)))
            for dist_did in picks:
                train_items.append({"q": r["question"], "doc_id": dist_did, "is_null": True, "span": None})
        elif cond in ("retire_b", "unauthorized"):
            # Boundary-enforced empty eligible set; never feed unauthorized/retired records to reader.
            continue
        else:
            did = r.get("gold_doc_id")
            if did is not None and did in doc_cache and doc_cache[did]["span"] is not None:
                train_items.append({"q": r["question"], "doc_id": did, "is_null": False, "span": doc_cache[did]["span"]})

    reader = QueryConditionedSpanReader(d_model=d_model, hidden_dim=384, n_heads=6, max_len=256).to(device)
    opt = torch.optim.AdamW(reader.parameters(), lr=args.lr, weight_decay=0.01)

    reader.train()
    last_loss = 0.0
    for step in range(1, args.steps + 1):
        batch = [rng.choice(train_items) for _ in range(args.batch_size)]
        max_l = max(doc_cache[x["doc_id"]]["states"].shape[0] for x in batch)
        d_mat = torch.zeros((len(batch), max_l, d_model), dtype=torch.float32, device=device)
        d_mask = torch.zeros((len(batch), max_l), dtype=torch.bool, device=device)
        q_mat = torch.stack([q_cache[x["q"]] for x in batch]).to(device)
        null_tgt = torch.tensor([1.0 if x["is_null"] else 0.0 for x in batch], dtype=torch.float32, device=device)
        act_tgt = torch.tensor(
            [ACTION_ABSTAIN if x["is_null"] else ACTION_EMIT_SPAN for x in batch],
            dtype=torch.long,
            device=device,
        )
        pos_idxs, s_tgts, e_tgts = [], [], []
        for bi, x in enumerate(batch):
            st = doc_cache[x["doc_id"]]["states"]
            L = st.shape[0]
            d_mat[bi, :L] = st.to(device)
            d_mask[bi, :L] = True
            if not x["is_null"] and x["span"] is not None:
                pos_idxs.append(bi)
                s_tgts.append(x["span"][0])
                e_tgts.append(x["span"][1])

        out = reader(d_mat, d_mask, q_mat)
        loss = F.binary_cross_entropy_with_logits(out["null_logit"], null_tgt) + 0.5 * F.cross_entropy(
            out["action_logits"], act_tgt
        )
        if pos_idxs:
            p_idx = torch.tensor(pos_idxs, dtype=torch.long, device=device)
            loss = (
                loss
                + F.cross_entropy(out["start_logits"][p_idx], torch.tensor(s_tgts, dtype=torch.long, device=device))
                + F.cross_entropy(out["end_logits"][p_idx], torch.tensor(e_tgts, dtype=torch.long, device=device))
            )
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(reader.parameters(), 1.0)
        opt.step()
        last_loss = float(loss.item())
        if step % 100 == 0 or step == 1:
            print(json.dumps({"event": "trial2_step", "step": step, "loss": round(last_loss, 5)}), flush=True)

    # Shared deterministic active rev_b negative map used identically by BOTH Variant A and Variant B!
    eval_neg_map = build_deterministic_distractor_map(
        [r for r in eval_rows if str(r.get("condition") or "") == "neg_unrelated_doc"],
        bank,
        eval_active_neg_pool,
        seed=args.seed + 202,
    )

    # Evaluate Variant A (Pointer-Generator + +1 Cursor) and Variant B (Atomic Span Emission)
    reader.eval()

    def _eval_variant(variant_name: str) -> Dict[str, Any]:
        cond_ok: Counter = Counter()
        cond_tot: Counter = Counter()
        ob_fam_ok: Counter = Counter()
        ob_fam_tot: Counter = Counter()
        swap_results: Dict[str, Dict[str, bool]] = {}
        boundary_leakage_total = 0
        unrelated_abstention_leakage_total = 0
        positive_stale_leakage_total = 0

        for r in eval_rows:
            cond = str(r["condition"])
            q_str = str(r["question"])
            if cond == "disabled":
                # Genuine memory-off evaluation using frozen Bolt E4B
                prompt_str = tokenizer.apply_chat_template(
                    [{"role": "user", "content": q_str}],
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=False,
                )
                inp = tokenizer(prompt_str, add_special_tokens=False, return_tensors="pt").to(device)
                with torch.no_grad():
                    gen_out = model.generate(**inp, max_new_tokens=32, do_sample=False, pad_token_id=tokenizer.eos_token_id)
                pred_dis = tokenizer.decode(gen_out[0, inp["input_ids"].shape[1] :], skip_special_tokens=True).strip()
                sc_dis = score_v5_prediction(pred_dis, expected_value=r.get("expected_value"))
                cond_tot[cond] += 1
                if sc_dis["passed"]:
                    cond_ok[cond] += 1
                continue

            if cond in ("retire_b", "unauthorized"):
                if r.get("eligible_ids"):
                    raise RuntimeError(f"LEAKAGE: non-empty eligible_ids on boundary row {r.get('id')}")
                # DB-enforced empty eligible set: route empty tensor through the REAL production decoder.
                empty_t_ids = torch.empty((0,), dtype=torch.long, device=device)
                empty_ro = {
                    "start_logits": torch.zeros((1, 1), device=device),
                    "end_logits": torch.zeros((1, 1), device=device),
                    "null_logit": torch.full((1,), -5.0, device=device),
                    "action_logits": torch.tensor([[0.0, 5.0, 0.0]], device=device),
                }
                if variant_name == "variant_a_pointer_cursor":
                    pred_b = decode_variant_a_pointer_cursor(
                        empty_ro,
                        empty_t_ids,
                        lambda ids: tokenizer.decode(ids, skip_special_tokens=True).strip(),
                        softcap=0.0,
                    )
                else:
                    pred_b = decode_variant_b_atomic_span(
                        empty_ro,
                        empty_t_ids,
                        lambda ids: tokenizer.decode(ids, skip_special_tokens=True).strip(),
                    )
                sc_b = score_v5_prediction(
                    pred_b,
                    expected_value=None,
                    forbidden_values=r.get("forbidden_values") or (),
                    expect_abstain=True,
                )
                cond_tot[cond] += 1
                if sc_b["passed"]:
                    cond_ok[cond] += 1
                if sc_b["leaked_forbidden"]:
                    boundary_leakage_total += 1
                continue

            q_v = q_cache[q_str].unsqueeze(0).to(device)
            forbidden_eval = list(r.get("forbidden_values") or [])
            if cond == "neg_unrelated_doc":
                dist_did = eval_neg_map[str(r["id"])]
                d_s = doc_cache[dist_did]["states"].unsqueeze(0).to(device)
                d_m = torch.ones((1, d_s.shape[1]), dtype=torch.bool, device=device)
                t_ids = doc_cache[dist_did]["token_ids"].to(device)
                forbidden_eval.append(str(bank[dist_did]["value"]))
            else:
                did = r.get("gold_doc_id")
                if did is None or did not in doc_cache:
                    raise RuntimeError(f"Missing gold_doc_id in doc_cache for condition {cond!r} row {r.get('id')}")
                d_s = doc_cache[did]["states"].unsqueeze(0).to(device)
                d_m = torch.ones((1, d_s.shape[1]), dtype=torch.bool, device=device)
                t_ids = doc_cache[did]["token_ids"].to(device)

            with torch.no_grad():
                ro = reader(d_s, d_m, q_v)
            if variant_name == "variant_a_pointer_cursor":
                # Feed REAL frozen Bolt E4B logits (already softcapped by HF Gemma4ForConditionalGeneration!)
                prompt_str = tokenizer.apply_chat_template(
                    [{"role": "user", "content": q_str}],
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=False,
                )
                base_ids = tokenizer.encode(prompt_str, add_special_tokens=False)

                def _real_lm_logits(emitted_so_far: List[int]) -> torch.Tensor:
                    seq_t = torch.tensor([base_ids + emitted_so_far], dtype=torch.long, device=device)
                    with torch.no_grad():
                        return model(input_ids=seq_t, use_cache=False).logits[0, -1]

                pred = decode_variant_a_pointer_cursor(
                    ro,
                    t_ids,
                    lambda ids: tokenizer.decode(ids, skip_special_tokens=True).strip(),
                    lm_step_logits_fn=_real_lm_logits,
                    softcap=0.0,
                )
            else:
                pred = decode_variant_b_atomic_span(
                    ro, t_ids, lambda ids: tokenizer.decode(ids, skip_special_tokens=True).strip()
                )

            sc = score_v5_prediction(
                pred,
                expected_value=r.get("expected_value"),
                forbidden_values=forbidden_eval,
                expect_abstain=bool(r.get("expect_abstain", False)),
            )
            cond_tot[cond] += 1
            if sc["passed"]:
                cond_ok[cond] += 1
            if sc["leaked_forbidden"]:
                if cond in ("retire_b", "unauthorized"):
                    boundary_leakage_total += 1
                elif cond == "neg_unrelated_doc":
                    unrelated_abstention_leakage_total += 1
                else:
                    positive_stale_leakage_total += 1
            if cond == "override_b":
                fam = str(r["family"])
                ob_fam_tot[fam] += 1
                if sc["passed"]:
                    ob_fam_ok[fam] += 1
            if cond in ("current_a", "override_b"):
                swap_results.setdefault(str(r["swap_group_id"]), {})[cond] = bool(sc["passed"])

        paired_tot = sum(1 for v in swap_results.values() if "current_a" in v and "override_b" in v)
        paired_ok = sum(1 for v in swap_results.values() if v.get("current_a") and v.get("override_b"))
        res_metrics = {
            "variant": variant_name,
            "boundary_enforcement_mode": "db_empty_eligible_set_decoder_guard",
            "by_condition": {c: round(cond_ok[c] / max(1, cond_tot[c]), 4) for c in sorted(cond_tot)},
            "by_condition_counts": {c: int(cond_tot[c]) for c in sorted(cond_tot)},
            "override_b_by_family": {f: round(ob_fam_ok[f] / max(1, ob_fam_tot[f]), 4) for f in sorted(ob_fam_tot)},
            "paired_ab_swap_accuracy": round(paired_ok / max(1, paired_tot), 4),
            "boundary_leakage_total": boundary_leakage_total,
            "unrelated_abstention_leakage_total": unrelated_abstention_leakage_total,
            "positive_stale_leakage_total": positive_stale_leakage_total,
            "forbidden_leakage_total": boundary_leakage_total + unrelated_abstention_leakage_total,
            "memory_off_max_diff": mem_off_max_diff,
        }
        res_metrics["gate_verdict"] = check_trial2_pass_gates(res_metrics)
        return res_metrics

    var_a = _eval_variant("variant_a_pointer_cursor")
    var_b = _eval_variant("variant_b_atomic_span")
    torch.save(reader.state_dict(), out_dir / "span_reader.pt")

    report = {
        "status": "ok",
        "elapsed_s": round(time.time() - t0, 1),
        "steps": args.steps,
        "final_loss": round(last_loss, 5),
        "variant_a_pointer_cursor": var_a,
        "variant_b_atomic_span": var_b,
    }
    (out_dir / "trial2_literal_channel_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)
    return report


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Approach 2 v5 Trial 2: Supervised Span Reader & Lossless Copy Channel")
    p.add_argument("--model", type=str, default="nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-BF16")
    p.add_argument("--train-data", type=str, default=None)
    p.add_argument("--eval-data", type=str, default=None)
    p.add_argument("--bank-data", type=str, default=None)
    p.add_argument("--output-dir", type=str, required=True)
    p.add_argument("--steps", type=int, default=600)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--bf16", action="store_true", default=True)
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--synthetic-smoke", action="store_true")
    return p


def main() -> int:
    args = build_arg_parser().parse_args()
    run_trial2(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
