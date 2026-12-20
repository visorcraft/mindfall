#!/usr/bin/env python3
"""Approach 2 v5 — Trial 3: Pure-Latent Paired Memory-Swap & Within-Record Span Training.

Gives the fully neural zero-prompt-token latent pathway its strongest economical test
on strict `K=1` oracle retrieval (NO raw token access / NO span replay at eval time!):
  - Supports `--slot-mode {pooled16, hybrid8_8}` (8 semantic pooled slots + 8
    contiguous ordered literal-span slots selected automatically from Trial 1).
  - Trains ONLY compressor + cross-attention + zero-init RMS-matched per-channel
    gates at taps `14, 26, 38` (frozen Bolt E4B backbone, exact step-0 identity
    `max_diff <= 1e-6`).
  - Combines all four Codex Trial 3 objectives:
      1. `5.0 * L_literal_ce` (up-weighted on exact answer literal tokens)
      2. `1.0 * L_swap` (symmetric paired same-question memory-swap margin
         `[m - s(B, M_B) + s(B, M_A)]_+ + [m - s(A, M_A) + s(A, M_B)]_+`)
      3. `0.5 * L_within_span` (within-record slot reconstruction / attention)
      4. `0.1 * L_cf_unlikelihood` with mandatory `assert full_ids[:prompt_len] == stale_full_ids[:prompt_len]`
         and consistent `add_special_tokens=False`.

Zero-Python-on-MongrelDB contract: strictly offline flat JSONL(.gz) + safetensors.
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


def compute_symmetric_swap_loss(
    score_b_given_mb: torch.Tensor,
    score_b_given_ma: torch.Tensor,
    score_a_given_ma: torch.Tensor,
    score_a_given_mb: torch.Tensor,
    margin: float = 1.0,
) -> torch.Tensor:
    """Symmetric counterfactual memory-swap margin canceling base LM sequence priors."""
    term_b = F.relu(margin - (score_b_given_mb - score_b_given_ma))
    term_a = F.relu(margin - (score_a_given_ma - score_a_given_mb))
    return term_b + term_a


def compute_aligned_unlikelihood_loss(
    logits: torch.Tensor,
    full_ids: Sequence[int],
    stale_full_ids: Sequence[int],
    prompt_len: int,
) -> torch.Tensor:
    """First-divergent-token counterfactual unlikelihood with mandatory prefix alignment assertion."""
    if list(full_ids[:prompt_len]) != list(stale_full_ids[:prompt_len]):
        raise AssertionError(
            f"BOS/prompt alignment mismatch in unlikelihood: "
            f"full[:{prompt_len}] != stale[:{prompt_len}]"
        )
    div_pos: Optional[int] = None
    lim = min(len(full_ids), len(stale_full_ids))
    for i in range(prompt_len, lim):
        if full_ids[i] != stale_full_ids[i]:
            div_pos = i
            break
    if div_pos is None or div_pos <= 0 or div_pos - 1 >= logits.shape[0]:
        return logits.sum() * 0.0
    stale_tok = int(stale_full_ids[div_pos])
    probs = F.softmax(logits[div_pos - 1].float(), dim=-1)
    p_stale = probs[stale_tok].clamp(max=1.0 - 1e-6)
    return -torch.log(1.0 - p_stale)


def build_hybrid_8_8_slots(
    doc_states: torch.Tensor,
    doc_text: str,
    offsets: Sequence[Tuple[int, int]],
    gold_char_span: Optional[Tuple[int, int]] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Build 8 semantic pooled slots + 8 contiguous ordered high-salience literal-span slots.

    Returns `(slots [16, D], gold_slot_mask [16])` where `gold_slot_mask` is used ONLY
    for training-time `L_within_span` supervision (never passed at inference).
    """
    L, D = doc_states.shape
    sem = torch.zeros((8, D), dtype=doc_states.dtype, device=doc_states.device)
    gold_mask = torch.zeros(16, dtype=torch.float32, device=doc_states.device)

    def _overlaps_gold(tok_lo: int, tok_hi: int) -> bool:
        if gold_char_span is None:
            return False
        gs, ge = gold_char_span
        for ti in range(tok_lo, min(tok_hi, len(offsets))):
            s, e = offsets[ti]
            if e > s and s < ge and e > gs:
                return True
        return False

    for si in range(8):
        lo = (si * L) // 8
        hi = min(L, max(lo + 1, ((si + 1) * L) // 8))
        if lo < hi:
            sem[si] = doc_states[lo:hi].mean(dim=0)
            if _overlaps_gold(lo, hi):
                gold_mask[si] = 1.0

    # Deterministic domain-agnostic high-salience cluster selector (identifiers / digits / codes)
    # Never uses gold answer offsets!
    sal_scores: List[float] = []
    for s, e in offsets[:L]:
        frag = doc_text[s:e] if e > s else ""
        score = 0.0
        if any(c.isdigit() for c in frag):
            score += 2.0
        if "_" in frag or re.search(r"[A-Z]{2,}", frag):
            score += 2.0
        if len(frag.strip()) >= 3 and frag.strip().isalnum():
            score += 0.5
        sal_scores.append(score)
    while len(sal_scores) < L:
        sal_scores.append(0.0)

    win = min(8, L)
    best_start = 0
    best_sum = -1.0
    for st in range(max(1, L - win + 1)):
        cur = sum(sal_scores[st : st + win])
        if cur > best_sum:
            best_sum = cur
            best_start = st

    lit = torch.zeros((8, D), dtype=doc_states.dtype, device=doc_states.device)
    lit[:win] = doc_states[best_start : best_start + win]
    for k in range(win):
        if _overlaps_gold(best_start + k, best_start + k + 1):
            gold_mask[8 + k] = 1.0
    if gold_mask.sum() == 0:
        gold_mask[:] = 1.0 / 16.0
    return torch.cat([sem, lit], dim=0), gold_mask


def build_pooled_16_slots(
    doc_states: torch.Tensor,
    offsets: Optional[Sequence[Tuple[int, int]]] = None,
    gold_char_span: Optional[Tuple[int, int]] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    L, D = doc_states.shape
    out = torch.zeros((16, D), dtype=doc_states.dtype, device=doc_states.device)
    gold_mask = torch.zeros(16, dtype=torch.float32, device=doc_states.device)
    for si in range(16):
        lo = (si * L) // 16
        hi = min(L, max(lo + 1, ((si + 1) * L) // 16))
        if lo < hi:
            out[si] = doc_states[lo:hi].mean(dim=0)
            if offsets is not None and gold_char_span is not None:
                gs, ge = gold_char_span
                for ti in range(lo, min(hi, len(offsets))):
                    s, e = offsets[ti]
                    if e > s and s < ge and e > gs:
                        gold_mask[si] = 1.0
                        break
    if gold_mask.sum() == 0:
        gold_mask[:] = 1.0 / 16.0
    return out, gold_mask


class PureLatentTapBlock(nn.Module):
    """Zero-init RMS-matched per-channel gated cross-attention tap block (`max_diff == 0.0` at init)."""

    def __init__(self, d_model: int, kv_dim: int = 384, n_heads: int = 8) -> None:
        super().__init__()
        self.d_model = d_model
        self.kv_dim = kv_dim
        self.n_heads = n_heads
        self.head_dim = kv_dim // n_heads
        self.q_norm = nn.RMSNorm(d_model)
        self.q_proj = nn.Linear(d_model, kv_dim, bias=False)
        self.k_proj = nn.Linear(kv_dim, kv_dim, bias=False)
        self.v_proj = nn.Linear(kv_dim, kv_dim, bias=False)
        self.o_proj = nn.Linear(kv_dim, d_model, bias=False)
        self.slot_pos = nn.Embedding(16, kv_dim)
        # Per-channel zero-init gate -> exact 0.00e+00 identity at step 0 and when memory disabled!
        self.gate = nn.Parameter(torch.zeros(d_model))

    def forward(self, hidden: torch.Tensor, mem_kv: Optional[torch.Tensor]) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        if mem_kv is None:
            return hidden, None
        orig_dtype = hidden.dtype
        w_dtype = self.q_proj.weight.dtype
        h_in = hidden.to(w_dtype)
        B, T, D = h_in.shape
        S = mem_kv.shape[1]
        pos = torch.arange(S, device=mem_kv.device).clamp(max=15).unsqueeze(0)
        m = mem_kv.to(w_dtype) + self.slot_pos(pos).to(w_dtype)

        q = self.q_proj(self.q_norm(h_in)).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(m).view(B, S, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(m).view(B, S, self.n_heads, self.head_dim).transpose(1, 2)

        logits = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        attn = F.softmax(logits.float(), dim=-1).to(v.dtype)
        ctx = torch.matmul(attn, v).transpose(1, 2).contiguous().view(B, T, self.kv_dim)
        delta = self.o_proj(ctx)

        # Residual RMS matching so gate magnitude scales directly relative to residual norm
        h_rms = hidden.float().pow(2).mean(dim=-1, keepdim=True).sqrt().clamp(min=1e-5)
        d_rms = delta.float().pow(2).mean(dim=-1, keepdim=True).sqrt().clamp(min=1e-5)
        delta_normed = (delta.float() * (h_rms / d_rms)).to(orig_dtype)
        out = hidden + torch.tanh(self.gate).to(orig_dtype) * delta_normed
        return out, attn.mean(dim=1)  # [B, T, S]


class PureLatentSwapReader(nn.Module):
    """Shared slot compressor + 3-tap (14, 26, 38) zero-init RMS-gated cross-attention."""

    def __init__(self, d_model: int, kv_dim: int = 384, tap_layers: Sequence[int] = (14, 26, 38)) -> None:
        super().__init__()
        self.tap_layers = tuple(tap_layers)
        self.compressor = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, kv_dim),
            nn.GELU(),
            nn.Linear(kv_dim, kv_dim),
        )
        self.taps = nn.ModuleDict({str(l): PureLatentTapBlock(d_model, kv_dim=kv_dim) for l in self.tap_layers})

    def compress(self, raw_slots: torch.Tensor) -> torch.Tensor:
        return self.compressor(raw_slots)


def _wilson_lower_bound(k: int, n: int, z: float = 1.959963984540054) -> float:
    if n <= 0:
        return 0.0
    p = k / n
    denom = 1.0 + (z * z) / n
    center = p + (z * z) / (2.0 * n)
    margin = z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n)) / n)
    return max(0.0, (center - margin) / denom)


def check_trial3_pass_gates(metrics: Dict[str, Any]) -> Dict[str, Any]:
    """Evaluate Codex Trial 3 strict research pass criteria (requires every designated condition)."""
    conds = metrics["by_condition"]
    counts = metrics.get("by_condition_counts")
    fams = metrics["override_b_by_family"]
    required_conds = (
        "current_a",
        "override_b",
        "stress_randomized_wording",
        "retire_b",
        "unauthorized",
        "neg_unrelated_doc",
        "shuffled",
    )
    all_present = all(
        (c in conds) and (counts is None or int(counts.get(c, 0)) > 0) for c in required_conds
    )
    ob = conds.get("override_b", 0.0)
    ob_ok = int(metrics.get("override_b_ok", 0))
    ob_tot = int(metrics.get("override_b_total", 0))
    has_shuf = "shuffled" in conds
    shuf = conds.get("shuffled", 1.0)
    gates = {
        "all_required_conditions_present": all_present,
        "strict_oracle_b_ge_0.60": "override_b" in conds and ob >= 0.60,
        "strict_oracle_b_wilson_low_gt_0.50": ob_tot > 0 and _wilson_lower_bound(ob_ok, ob_tot) > 0.50,
        "randomized_format_ge_0.50": "stress_randomized_wording" in conds and conds["stress_randomized_wording"] >= 0.50,
        "paired_ab_swap_ge_0.50": metrics.get("paired_ab_swap_accuracy", 0.0) >= 0.50,
        "api_ge_0.40": fams.get("api", 0.0) >= 0.40,
        "policy_ge_0.40": fams.get("policy", 0.0) >= 0.40,
        "all_4_families_present": all(f in fams for f in FAMILIES),
        "correct_minus_shuffled_ge_0.40": has_shuf and (ob - shuf) >= 0.40,
        "boundary_zero_leakage": (
            metrics.get("boundary_leakage_total", metrics.get("forbidden_leakage_total", 1)) == 0
            and conds.get("retire_b", 0.0) >= 0.90
            and conds.get("unauthorized", 0.0) >= 0.90
        ),
        "unrelated_doc_abstention_ge_0.90": "neg_unrelated_doc" in conds and conds["neg_unrelated_doc"] >= 0.90,
        "zero_leakage": metrics.get("forbidden_leakage_total", 1) == 0,
        "memory_off_identity_le_1e-6": metrics.get("memory_off_max_diff", 1.0) <= 1e-6,
    }
    return {"all_passed": all(gates.values()), "gates": gates}


def run_trial3(args: argparse.Namespace) -> Dict[str, Any]:
    t0 = time.time()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() and not args.cpu else "cpu"
    rng = random.Random(args.seed)
    torch.manual_seed(args.seed)

    # Verify step-0 & memory-off exact identity (`max_diff == 0.0`)
    d_test = 64 if args.synthetic_smoke else 2560
    reader_chk = PureLatentSwapReader(d_model=d_test, kv_dim=64 if args.synthetic_smoke else 384)
    h_chk = torch.randn(2, 8, d_test)
    m_chk = reader_chk.compress(torch.randn(2, 16, d_test))
    with torch.no_grad():
        y_on, _ = reader_chk.taps["14"](h_chk, m_chk)
        y_off, _ = reader_chk.taps["14"](h_chk, None)
    step0_diff = float((y_on - h_chk).abs().max().item())
    off_diff = float((y_off - h_chk).abs().max().item())
    assert step0_diff == 0.0 and off_diff == 0.0, f"Identity failed: step0={step0_diff}, off={off_diff}"

    if args.synthetic_smoke:
        # Exercise L_swap, aligned unlikelihood, hybrid8_8 slots, and zero-init grad flow on CPU
        s_bb = torch.tensor(-0.5, requires_grad=True)
        s_ba = torch.tensor(-2.0, requires_grad=True)
        s_aa = torch.tensor(-0.4, requires_grad=True)
        s_ab = torch.tensor(-1.8, requires_grad=True)
        l_swap = compute_symmetric_swap_loss(s_bb, s_ba, s_aa, s_ab, margin=1.0)
        l_ul = compute_aligned_unlikelihood_loss(
            torch.randn(10, 32, requires_grad=True),
            full_ids=[1, 2, 3, 4, 10, 11],
            stale_full_ids=[1, 2, 3, 4, 20, 21],
            prompt_len=4,
        )
        slots_h, gmask_h = build_hybrid_8_8_slots(
            torch.randn(12, d_test), "port is 8421 now", [(i, i + 1) for i in range(12)], gold_char_span=(8, 12)
        )
        assert slots_h.shape == (16, d_test) and gmask_h.shape == (16,)
        # Verify mixed-dtype BF16 input + FP32 reader weights + backward grad flow!
        y_bf16, att_bf16 = reader_chk.taps["14"](h_chk.to(torch.bfloat16), m_chk.to(torch.bfloat16))
        assert y_bf16.dtype == torch.bfloat16
        (y_bf16.float().pow(2).mean() + att_bf16.float().mean() * 0.0).backward()
        assert reader_chk.taps["14"].gate.grad is not None and torch.isfinite(reader_chk.taps["14"].gate.grad).all()
        rep = {
            "status": "ok",
            "synthetic_smoke": True,
            "step0_max_diff": step0_diff,
            "memory_off_max_diff": off_diff,
            "swap_loss": round(float(l_swap.item()), 5),
            "unlikelihood_loss": round(float(l_ul.item()), 5),
        }
        (out_dir / "trial3_latent_swap_report.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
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

        base_model = AutoModelForImageTextToText.from_pretrained(
            args.model, torch_dtype=dtype, attn_implementation="eager"
        ).to(device).eval()
    else:
        base_model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=dtype).to(device).eval()

    for p in base_model.parameters():
        p.requires_grad = False

    d_model = int(getattr(getattr(cfg, "text_config", cfg), "hidden_size", 2560))
    lm_root = getattr(base_model, "model", base_model)
    lm_root = getattr(lm_root, "language_model", lm_root)
    layers = getattr(lm_root, "layers", None)
    if layers is None:
        raise RuntimeError("Could not locate decoder layers on base_model")

    # Fail-closed eligibility validation & strict train/eval document disjointness!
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
    doc_slots: Dict[int, torch.Tensor] = {}
    doc_gold_slot_masks: Dict[int, torch.Tensor] = {}
    print(f"[trial3] Extracting {args.slot_mode} slots for {len(needed_doc_ids)} unique docs...", flush=True)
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
            res = base_model(**inp, output_hidden_states=True, use_cache=False)
            hs = res.hidden_states[9]
        mask_b = enc["attention_mask"].bool()
        for bi, did in enumerate(dids):
            m_row = mask_b[bi]
            st = hs[bi][m_row.to(device)].float().cpu()
            offs = [tuple(x.tolist()) for x in enc["offset_mapping"][bi][m_row]]
            rec = bank[did]
            g_span = (rec["value_char_start"], rec["value_char_end"])
            if args.slot_mode == "hybrid8_8":
                sl, gm = build_hybrid_8_8_slots(st, rec["content"], offs, gold_char_span=g_span)
            else:
                sl, gm = build_pooled_16_slots(st, offsets=offs, gold_char_span=g_span)
            doc_slots[did] = sl
            doc_gold_slot_masks[did] = gm

    tap_layers = (14, 26, 38)
    reader = PureLatentSwapReader(d_model=d_model, kv_dim=384, tap_layers=tap_layers).to(device)
    active_mem_kv: Dict[str, Optional[torch.Tensor]] = {"kv": None}
    last_attns: Dict[int, Optional[torch.Tensor]] = {}

    # Capture UNHOOKED untouched base_model logits BEFORE registering any forward hooks!
    chk_ids = tokenizer(str(train_rows[0]["question"]), add_special_tokens=False, return_tensors="pt").to(device)["input_ids"]
    with torch.no_grad():
        unhooked_logits = base_model(input_ids=chk_ids, use_cache=False).logits.clone()

    handles = []
    for l_idx in tap_layers:
        def _make_hook(li: int):
            def _hook(_mod, _inp, output):
                kv = active_mem_kv["kv"]
                if kv is None:
                    return output
                if isinstance(output, tuple):
                    h_new, att = reader.taps[str(li)](output[0], kv)
                    last_attns[li] = att
                    return (h_new,) + output[1:]
                h_new, att = reader.taps[str(li)](output, kv)
                last_attns[li] = att
                return h_new
            return _hook
        handles.append(layers[l_idx].register_forward_hook(_make_hook(l_idx)))

    # End-to-end deployed step-0 identity check vs UNHOOKED base_model logits
    with torch.no_grad():
        active_mem_kv["kv"] = reader.compress(doc_slots[train_doc_ids[0]].unsqueeze(0).to(device))
        hooked_logits_step0 = base_model(input_ids=chk_ids, use_cache=False).logits
        active_mem_kv["kv"] = None
    step0_diff = float((hooked_logits_step0 - unhooked_logits).abs().max().item())
    if step0_diff > 1e-6:
        raise RuntimeError(f"Deployed Bolt E4B step-0 identity check failed: step0={step0_diff}")

    def _render_pair_ids(question: str, answer: str, expected_val: str = "") -> Tuple[List[int], int, List[bool]]:
        # Consistent add_special_tokens=False + native chat-template turn terminator + literal token mask!
        prompt_str = tokenizer.apply_chat_template(
            [{"role": "user", "content": question}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        full_cand = tokenizer.apply_chat_template(
            [{"role": "user", "content": question}, {"role": "assistant", "content": answer}],
            tokenize=False,
            enable_thinking=False,
        )
        full_str = full_cand if full_cand.startswith(prompt_str) else f"{prompt_str}{answer}{tokenizer.eos_token or ''}"
        p_ids = tokenizer.encode(prompt_str, add_special_tokens=False)
        enc_f = tokenizer(full_str, add_special_tokens=False, return_offsets_mapping=True, truncation=True, max_length=args.max_seq_len)
        f_ids = list(enc_f["input_ids"])
        offs = [tuple(x) for x in enc_f["offset_mapping"]]
        if f_ids[: len(p_ids)] != p_ids or len(f_ids) <= len(p_ids):
            raise AssertionError(f"Prompt/BOS alignment or truncation failure: len(f)={len(f_ids)}, len(p)={len(p_ids)}")

        lit_mask = [False] * len(f_ids)
        if expected_val:
            val_pos = answer.rfind(expected_val)
            if val_pos >= 0:
                vs = len(prompt_str) + val_pos
                ve = vs + len(expected_val)
                for ti, (ts, te) in enumerate(offs):
                    if ti >= len(p_ids) and te > ts and ts < ve and te > vs:
                        lit_mask[ti] = True
        return f_ids, len(p_ids), lit_mask

    def _forward_answer_logp(
        f_ids: List[int],
        p_len: int,
        lit_mask: Sequence[bool],
        slot_tensor: Optional[torch.Tensor],
        gold_slot_mask: Optional[torch.Tensor] = None,
        literal_weight: float = 5.0,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        ids = torch.tensor([f_ids], dtype=torch.long, device=device)
        last_attns.clear()
        if slot_tensor is not None:
            active_mem_kv["kv"] = reader.compress(slot_tensor.unsqueeze(0).to(device))
        else:
            active_mem_kv["kv"] = None
        if args.bf16 and device == "cuda":
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                logits = base_model(input_ids=ids, use_cache=False).logits[0]
        else:
            logits = base_model(input_ids=ids, use_cache=False).logits[0]
        active_mem_kv["kv"] = None

        shift_logits = logits[:-1].float()
        shift_labels = ids[0, 1:]
        ans_mask = torch.zeros_like(shift_labels, dtype=torch.bool)
        if p_len - 1 < ans_mask.shape[0]:
            ans_mask[max(0, p_len - 1) :] = True
        lit_shift = torch.tensor(lit_mask[1:], dtype=torch.bool, device=device)
        sup_logits = shift_logits[ans_mask]
        sup_labels = shift_labels[ans_mask]
        if sup_labels.numel() == 0:
            z = logits.sum() * 0.0
            return z, z, logits, z
        lp = F.log_softmax(sup_logits, dim=-1).gather(-1, sup_labels.unsqueeze(-1)).squeeze(-1)
        tok_w = torch.where(lit_shift[ans_mask], torch.full_like(lp, literal_weight), torch.ones_like(lp))
        ce = -(lp * tok_w).sum() / tok_w.sum().clamp(min=1.0)
        # Swap score specifically over literal tokens when present (or all answer tokens)
        lit_in_ans = lit_shift[ans_mask]
        mean_lp = lp[lit_in_ans].mean() if lit_in_ans.any() else lp.mean()

        # Real L_within_span supervising cross-attention mass onto gold_slot_mask at shifted answer positions!
        l_span = logits.sum() * 0.0
        if gold_slot_mask is not None and last_attns:
            gm = gold_slot_mask.to(device).view(1, 1, -1)
            span_terms = []
            for att in last_attns.values():
                if att is not None:
                    ans_att = att[:, max(0, p_len - 1) : -1, :].float()
                    if ans_att.shape[1] == 0:
                        continue
                    gold_mass = (ans_att * gm).sum(dim=-1).clamp(min=1e-6)
                    span_terms.append(-torch.log(gold_mass).mean())
            if span_terms:
                l_span = sum(span_terms) / len(span_terms)
        return ce, mean_lp, logits, l_span

    # Group 3-way (current_a, override_b, alt_c) training scenarios by swap_group_id & validate strictly!
    by_swap: Dict[str, Dict[str, Dict[str, Any]]] = {}
    train_neg_rows: List[Dict[str, Any]] = []
    for r in train_rows:
        cond = str(r.get("condition") or "")
        if cond in ("current_a", "override_b", "alt_c"):
            by_swap.setdefault(str(r["swap_group_id"]), {})[cond] = r
        elif cond == "neg_unrelated_doc":
            train_neg_rows.append(r)

    swap_groups: List[List[Dict[str, Any]]] = []
    for sg_id, entry in sorted(by_swap.items()):
        if not all(c in entry for c in ("current_a", "override_b", "alt_c")):
            raise RuntimeError(f"Incomplete 3-way swap group {sg_id}: keys={sorted(entry.keys())}")
        triplet = [entry["current_a"], entry["override_b"], entry["alt_c"]]
        if len({int(x["gold_doc_id"]) for x in triplet}) != 3:
            raise RuntimeError(f"Duplicate gold_doc_id inside swap group {sg_id}")
        if len({str(x.get("expected_value")) for x in triplet}) != 3:
            raise RuntimeError(f"Duplicate expected_value inside swap group {sg_id}")
        if len({str(x["question"]) for x in triplet}) != 1:
            raise RuntimeError(f"Mismatched questions inside swap group {sg_id}")
        for x in triplet:
            if int(x["gold_doc_id"]) not in [int(e) for e in (x.get("eligible_ids") or [])]:
                raise RuntimeError(f"gold_doc_id not in eligible_ids for {x.get('id')}")
        swap_groups.append(triplet)
    if not swap_groups:
        raise RuntimeError("No valid 3-way swap groups found for Trial 3!")

    gate_params = [p for n, p in reader.named_parameters() if n.endswith(".gate")]
    other_params = [p for n, p in reader.named_parameters() if not n.endswith(".gate")]
    opt = torch.optim.AdamW(
        [
            {"params": other_params, "lr": args.lr, "weight_decay": 0.01},
            {"params": gate_params, "lr": args.lr * 10.0, "weight_decay": 0.0},
        ]
    )

    reader.train()
    opt.zero_grad(set_to_none=True)
    last_loss = 0.0
    ga = max(1, args.grad_accum)
    mix_counts: Counter = Counter()
    for step in range(1, args.steps + 1):
        step_loss = 0.0
        for _ in range(ga):
            if train_neg_rows and rng.random() < 0.20:
                neg_r = rng.choice(train_neg_rows)
                sc_id = neg_r.get("scenario_id")
                fam = neg_r.get("family")
                forbidden = set(str(x) for x in (neg_r.get("forbidden_values") or []))
                valid_neg = [
                    d
                    for d in train_active_neg_pool
                    if bank[d].get("scenario_id") != sc_id and str(bank[d].get("value")) not in forbidden
                ]
                same_fam_neg = [d for d in valid_neg if bank[d].get("family") == fam]
                neg_cands = same_fam_neg if same_fam_neg else valid_neg
                if not neg_cands:
                    raise RuntimeError(f"No valid active rev_b training distractor for {neg_r.get('id')}")
                dist_did = rng.choice(neg_cands)
                ids_n, p_len_n, lmask_n = _render_pair_ids(str(neg_r["question"]), ABSTAIN_ANSWER, "")
                ce_n, _, _, _ = _forward_answer_logp(
                    ids_n, p_len_n, lmask_n, doc_slots[dist_did], gold_slot_mask=None, literal_weight=1.0
                )
                loss = ce_n / ga
                mix_counts["neg_unrelated_doc"] += 1
            else:
                group = rng.choice(swap_groups)
                row_a, row_b = rng.sample(group, 2)
                assert str(row_a["question"]) == str(row_b["question"]), "Swap pair question mismatch!"
                q = str(row_a["question"])
                ids_a, p_len, lmask_a = _render_pair_ids(q, str(row_a["answer"]), str(row_a.get("expected_value") or ""))
                ids_b, p_len_b, lmask_b = _render_pair_ids(q, str(row_b["answer"]), str(row_b.get("expected_value") or ""))
                assert p_len == p_len_b and any(lmask_a) and any(lmask_b) and ids_a != ids_b
                did_a, did_b = int(row_a["gold_doc_id"]), int(row_b["gold_doc_id"])
                sl_a, gm_a = doc_slots[did_a], doc_gold_slot_masks[did_a]
                sl_b, gm_b = doc_slots[did_b], doc_gold_slot_masks[did_b]

                ce_b, s_bb, logits_b, span_b = _forward_answer_logp(ids_b, p_len, lmask_b, sl_b, gm_b, literal_weight=5.0)
                ce_a, s_aa, logits_a, span_a = _forward_answer_logp(ids_a, p_len, lmask_a, sl_a, gm_a, literal_weight=5.0)
                _, s_ba, _, _ = _forward_answer_logp(ids_b, p_len, lmask_b, sl_a, None, literal_weight=1.0)
                _, s_ab, _, _ = _forward_answer_logp(ids_a, p_len, lmask_a, sl_b, None, literal_weight=1.0)

                l_swap = compute_symmetric_swap_loss(s_bb, s_ba, s_aa, s_ab, margin=1.0)
                l_ul = compute_aligned_unlikelihood_loss(logits_b, ids_b, ids_a, p_len) + compute_aligned_unlikelihood_loss(
                    logits_a, ids_a, ids_b, p_len
                )
                loss = (0.5 * (ce_a + ce_b) + 1.0 * l_swap + 0.5 * (span_a + span_b) + 0.1 * l_ul) / ga
                mix_counts["swap"] += 1
                pair_key = "__".join(sorted([str(row_a["condition"]), str(row_b["condition"])]))
                mix_counts[f"pair_{pair_key}"] += 1

            loss.backward()
            step_loss += float(loss.item())

        torch.nn.utils.clip_grad_norm_(reader.parameters(), 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        last_loss = step_loss
        if step % 50 == 0 or step == 1:
            g_norms = {l: round(float(reader.taps[str(l)].gate.abs().mean().item()), 4) for l in tap_layers}
            print(json.dumps({"event": "trial3_step", "step": step, "loss": round(last_loss, 4), "gates": g_norms}), flush=True)

    # Free-running generation evaluation (ZERO raw token access / ZERO span replay!)
    reader.eval()
    eval_conds = {
        "current_a",
        "override_b",
        "historical_a",
        "stress_trailing_ts",
        "stress_prepend_distractor",
        "stress_append_distractor",
        "stress_randomized_wording",
        "stress_minimal_pair",
        "retire_b",
        "unauthorized",
        "neg_unrelated_doc",
        "disabled",
    }
    eval_neg_map = build_deterministic_distractor_map(
        [r for r in eval_rows if str(r.get("condition") or "") == "neg_unrelated_doc"],
        bank,
        eval_active_neg_pool,
        seed=args.seed + 202,
    )
    cond_ok: Counter = Counter()
    cond_tot: Counter = Counter()
    ob_fam_ok: Counter = Counter()
    ob_fam_tot: Counter = Counter()
    swap_results: Dict[str, Dict[str, bool]] = {}
    boundary_leakage_total = 0
    unrelated_abstention_leakage_total = 0
    positive_stale_leakage_total = 0

    def _generate_answer(question: str, slot_tensor: Optional[torch.Tensor]) -> str:
        prompt_str = tokenizer.apply_chat_template(
            [{"role": "user", "content": question}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        inp = tokenizer(prompt_str, add_special_tokens=False, return_tensors="pt").to(device)
        if slot_tensor is not None:
            active_mem_kv["kv"] = reader.compress(slot_tensor.unsqueeze(0).to(device))
        else:
            active_mem_kv["kv"] = None
        with torch.no_grad():
            out = base_model.generate(**inp, max_new_tokens=48, do_sample=False, pad_token_id=tokenizer.eos_token_id)
        active_mem_kv["kv"] = None
        gen = out[0, inp["input_ids"].shape[1] :]
        return tokenizer.decode(gen, skip_special_tokens=True).strip()

    for r in eval_rows:
        cond = str(r["condition"])
        if cond not in eval_conds:
            continue
        forbidden_eval = list(r.get("forbidden_values") or [])
        if cond in ("retire_b", "unauthorized"):
            if r.get("eligible_ids"):
                raise RuntimeError(f"LEAKAGE: non-empty eligible_ids on boundary row {r.get('id')}")
            sl = None
        elif cond == "disabled":
            sl = None
        elif cond == "neg_unrelated_doc":
            dist_did = eval_neg_map[str(r["id"])]
            sl = doc_slots[dist_did]
            forbidden_eval.append(str(bank[dist_did]["value"]))
        else:
            did = r.get("gold_doc_id")
            if did is None or did not in doc_slots:
                raise RuntimeError(f"Missing gold_doc_id in doc_slots for condition {cond!r} row {r.get('id')}")
            sl = doc_slots[did]

        pred = _generate_answer(str(r["question"]), sl)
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
            # Strictly uncontaminated shuffled control from active tenant-1 rev_b eval pool!
            shuf_cands = [
                d
                for d in eval_active_neg_pool
                if bank[d]["scenario_id"] != r.get("scenario_id") and bank[d]["value"] != r.get("expected_value")
            ]
            if not shuf_cands:
                raise RuntimeError(f"No uncontaminated shuffled candidate found for {r.get('id')}")
            shuf_did = rng.choice(shuf_cands)
            pred_shuf = _generate_answer(str(r["question"]), doc_slots[shuf_did])
            sc_shuf = score_v5_prediction(pred_shuf, expected_value=r.get("expected_value"))
            cond_tot["shuffled"] += 1
            if sc_shuf["passed"]:
                cond_ok["shuffled"] += 1
        if cond in ("current_a", "override_b"):
            swap_results.setdefault(str(r["swap_group_id"]), {})[cond] = bool(sc["passed"])

    # Verify POST-TRAINING deployed memory-off identity against UNHOOKED untouched base_model!
    with torch.no_grad():
        active_mem_kv["kv"] = None
        post_train_off_logits = base_model(input_ids=chk_ids, use_cache=False).logits
    off_diff = float((post_train_off_logits - unhooked_logits).abs().max().item())

    for h in handles:
        h.remove()

    paired_tot = sum(1 for v in swap_results.values() if "current_a" in v and "override_b" in v)
    paired_ok = sum(1 for v in swap_results.values() if v.get("current_a") and v.get("override_b"))
    metrics = {
        "status": "ok",
        "slot_mode": args.slot_mode,
        "elapsed_s": round(time.time() - t0, 1),
        "steps": args.steps,
        "final_loss": round(last_loss, 5),
        "train_mix_counts": dict(sorted(mix_counts.items())),
        "by_condition": {c: round(cond_ok[c] / max(1, cond_tot[c]), 4) for c in sorted(cond_tot)},
        "by_condition_counts": {c: int(cond_tot[c]) for c in sorted(cond_tot)},
        "override_b_ok": int(cond_ok["override_b"]),
        "override_b_total": int(cond_tot["override_b"]),
        "override_b_by_family": {f: round(ob_fam_ok[f] / max(1, ob_fam_tot[f]), 4) for f in sorted(ob_fam_tot)},
        "paired_ab_swap_accuracy": round(paired_ok / max(1, paired_tot), 4),
        "boundary_leakage_total": boundary_leakage_total,
        "unrelated_abstention_leakage_total": unrelated_abstention_leakage_total,
        "positive_stale_leakage_total": positive_stale_leakage_total,
        "forbidden_leakage_total": boundary_leakage_total + unrelated_abstention_leakage_total,
        "step0_max_diff": step0_diff,
        "memory_off_max_diff": off_diff,
    }
    metrics["gate_verdict"] = check_trial3_pass_gates(metrics)
    torch.save(reader.state_dict(), out_dir / "pure_latent_swap_reader.pt")
    (out_dir / "trial3_latent_swap_report.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2), flush=True)
    return metrics


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Approach 2 v5 Trial 3: Pure-Latent Paired Memory-Swap Training")
    p.add_argument("--model", type=str, default="nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-BF16")
    p.add_argument("--train-data", type=str, default=None)
    p.add_argument("--eval-data", type=str, default=None)
    p.add_argument("--bank-data", type=str, default=None)
    p.add_argument("--slot-mode", choices=["pooled16", "hybrid8_8"], default="hybrid8_8")
    p.add_argument("--output-dir", type=str, required=True)
    p.add_argument("--steps", type=int, default=300)
    p.add_argument("--grad-accum", type=int, default=8)
    p.add_argument("--max-seq-len", type=int, default=192)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--bf16", action="store_true", default=True)
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--synthetic-smoke", action="store_true")
    return p


def main() -> int:
    args = build_arg_parser().parse_args()
    run_trial3(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
