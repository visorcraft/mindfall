#!/usr/bin/env python3
"""Approach 2 v6 — Position-Invariant RoPE Bidirectional Cross-Attention Literal Channel.

Addresses every root cause identified in Approach 2 v5 Trials 1–3 and both Codex audits:
  1. Same-layer unpooled representation: layer-8 hidden states for BOTH doc and query.
  2. Generic ordered contiguous token-ID alignment features (exact match, left/right
     bigram, contiguous query-subsequence run length, cosine similarity, padding-safe
     clean right-boundary indicator).
  3. Zero absolute `pos_emb`: 1D RoPE doc self-attention + bidirectional `Doc <-> Query`
     cross-attention across 3 layers with NaN-free all-masked row guards.
  4. Unified Joint Biaffine Span-or-Null Head (`[B, 1 + L * max_span_len]`) with strict
     per-doc `ld` span validation (NEVER silently converting oversized positives to NULL).
  5. Strict `expected_split` + zero `gold_doc_id` / `scenario_id` / `question` overlap
     across train, dev, and eval splits; entity-targeted hard negatives derived strictly
     from `train`; unrounded strict `check_v6_pass_gates` gating stale leakage, trailing-ts,
     minimal-pair, and complete-denominator paired A/B swaps.

Zero-Python-on-MongrelDB contract: strictly offline flat JSONL(.gz) + PyTorch.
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
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from approach2_v5_literal_channel import (
        map_char_span_to_token_span,
        sparse_pointer_copy_mix,
        verify_memory_off_full_distribution,
    )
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
    from approach2_v5_literal_channel import (
        map_char_span_to_token_span,
        sparse_pointer_copy_mix,
        verify_memory_off_full_distribution,
    )
    from build_v5_counterfactual_dataset import (
        ABSTAIN_ANSWER,
        FAMILIES,
        build_deterministic_distractor_map,
        score_v5_prediction,
        select_active_distractor_pool,
        validate_v5_row_eligibility,
    )
    from memory_protocol import iter_jsonl

_IDENT_CONT_RE = re.compile(r"^[A-Za-z0-9_\-]")


def default_is_ident_continuation(tok_text: str) -> bool:
    """Return True if a decoded token starts with an identifier-continuation char."""
    if not tok_text:
        return False
    return bool(_IDENT_CONT_RE.match(tok_text))


def compute_alignment_features(
    doc_states: torch.Tensor,
    doc_token_ids: torch.Tensor,
    doc_mask: torch.Tensor,
    q_states: torch.Tensor,
    q_token_ids: torch.Tensor,
    q_mask: torch.Tensor,
    tok_is_ident_cont: Optional[Sequence[Sequence[bool]]] = None,
    decode_tok_fn: Optional[Callable[[int], str]] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute generic, ordered contiguous token-ID & cosine alignment features.

    Returns:
      - `align_feats`: `[B, L_d, 6]`
          f0: exact token-ID presence in valid query tokens
          f1: left bigram match `(d[i-1], d[i])` in query bigrams
          f2: right bigram match `(d[i], d[i+1])` in query bigrams
          f3: normalized length of longest **ordered contiguous** query subsequence
              match containing position `i` (`min(run, 8) / 8.0`)
          f4: max cosine similarity `max_j cos(doc[i], q[j])` clamped to `[-1, 1]`
          f5: clean right-boundary indicator (1.0 if at least one longest ordered
              contiguous match covering `i` ends before a non-identifier-continuation
              token or end-of-doc; handles left/internal padding via padded indices)
      - `mean_q_max_cos`: `[B]` mean over valid query tokens of `max_i cos(q[j], doc[i])`
      - `q_tok_coverage`: `[B]` fraction of unique valid query token IDs present in doc
    """
    B, L_d, _ = doc_states.shape
    L_q = q_states.shape[1]
    device = doc_states.device

    align = torch.zeros((B, L_d, 6), dtype=torch.float32, device=device)
    mean_q_max_cos = torch.zeros((B,), dtype=torch.float32, device=device)
    q_cov = torch.zeros((B,), dtype=torch.float32, device=device)
    if L_d == 0 or L_q == 0:
        return align, mean_q_max_cos, q_cov

    d_norm = F.normalize(doc_states.float(), p=2, dim=-1, eps=1e-6)
    q_norm = F.normalize(q_states.float(), p=2, dim=-1, eps=1e-6)
    sim = torch.bmm(d_norm, q_norm.transpose(1, 2)).clamp(-1.0, 1.0)
    q_pad = ~q_mask.unsqueeze(1)  # [B, 1, L_q]
    d_pad = ~doc_mask.unsqueeze(2)  # [B, L_d, 1]

    has_any_q = q_mask.any(dim=-1, keepdim=True)  # [B, 1]
    has_any_d = doc_mask.any(dim=-1, keepdim=True)  # [B, 1]

    f4_all = sim.masked_fill(q_pad, -1.0).max(dim=-1).values
    f4_all = torch.where(doc_mask & has_any_q, f4_all, torch.zeros_like(f4_all))
    align[:, :, 4] = f4_all

    q_max_cos = sim.masked_fill(d_pad, -1.0).max(dim=1).values  # [B, L_q]
    q_max_cos = torch.where(q_mask & has_any_d, q_max_cos, torch.zeros_like(q_max_cos))
    q_cnt = q_mask.float().sum(dim=-1).clamp(min=1.0)
    mean_q_max_cos = (q_max_cos * q_mask.float()).sum(dim=-1) / q_cnt

    d_ids_cpu = doc_token_ids.detach().cpu().tolist()
    d_mask_cpu = doc_mask.detach().cpu().tolist()
    q_ids_cpu = q_token_ids.detach().cpu().tolist()
    q_mask_cpu = q_mask.detach().cpu().tolist()

    for b in range(B):
        valid_q = [int(t) for t, m in zip(q_ids_cpu[b], q_mask_cpu[b]) if m]
        valid_positions = [pos for pos, m in enumerate(d_mask_cpu[b]) if m]
        valid_d = [int(d_ids_cpu[b][pos]) for pos in valid_positions]
        if not valid_q or not valid_d:
            continue

        q_set = set(valid_q)
        d_set = set(valid_d)
        q_cov[b] = float(len(q_set & d_set)) / float(len(q_set))

        q_pos_map: Dict[int, List[int]] = {}
        for q_i, tok in enumerate(valid_q):
            q_pos_map.setdefault(tok, []).append(q_i)

        q_bigrams: Set[Tuple[int, int]] = {
            (valid_q[k], valid_q[k + 1]) for k in range(len(valid_q) - 1)
        }

        d_len = len(valid_d)
        best_run = [0] * d_len
        clean_boundary = [0.0] * d_len

        # Enumerate maximal ordered contiguous matches valid_d[i:i+k] == valid_q[qp:qp+k].
        for i in range(d_len):
            tok = valid_d[i]
            q_starts = q_pos_map.get(tok)
            if not q_starts:
                continue
            for qp in q_starts:
                # Skip non-maximal matches that extend an earlier match to the left.
                if i > 0 and qp > 0 and valid_d[i - 1] == valid_q[qp - 1]:
                    continue
                k = 1
                while (
                    i + k < d_len
                    and qp + k < len(valid_q)
                    and valid_d[i + k] == valid_q[qp + k]
                ):
                    k += 1
                end_exclusive = i + k
                if end_exclusive >= d_len:
                    is_clean = 1.0
                else:
                    next_padded_pos = valid_positions[end_exclusive]
                    if tok_is_ident_cont is not None:
                        is_clean = 0.0 if bool(tok_is_ident_cont[b][next_padded_pos]) else 1.0
                    elif decode_tok_fn is not None:
                        is_clean = (
                            0.0
                            if default_is_ident_continuation(decode_tok_fn(valid_d[end_exclusive]))
                            else 1.0
                        )
                    else:
                        is_clean = 1.0
                for p_i in range(i, end_exclusive):
                    if k > best_run[p_i]:
                        best_run[p_i] = k
                        clean_boundary[p_i] = is_clean
                    elif k == best_run[p_i] and is_clean > clean_boundary[p_i]:
                        clean_boundary[p_i] = is_clean

        for vi, padded_pos in enumerate(valid_positions):
            if best_run[vi] == 0:
                continue
            align[b, padded_pos, 0] = 1.0
            if vi > 0 and (valid_d[vi - 1], valid_d[vi]) in q_bigrams:
                align[b, padded_pos, 1] = 1.0
            if vi + 1 < d_len and (valid_d[vi], valid_d[vi + 1]) in q_bigrams:
                align[b, padded_pos, 2] = 1.0
            align[b, padded_pos, 3] = min(best_run[vi], 8) / 8.0
            align[b, padded_pos, 5] = clean_boundary[vi]

    return align, mean_q_max_cos, q_cov


def _apply_rope_1d(x: torch.Tensor, base: float = 10000.0) -> torch.Tensor:
    """Apply 1D Rotary Position Embedding to `x` of shape `[B, n_heads, L, head_dim]`."""
    _, _, L, D = x.shape
    half = D // 2
    if half == 0 or L == 0:
        return x
    inv_freq = 1.0 / (base ** (torch.arange(0, half, device=x.device, dtype=torch.float32) / half))
    pos = torch.arange(L, device=x.device, dtype=torch.float32)
    freqs = torch.outer(pos, inv_freq)
    cos = freqs.cos().to(x.dtype).view(1, 1, L, half)
    sin = freqs.sin().to(x.dtype).view(1, 1, L, half)
    x1 = x[..., : 2 * half : 2]
    x2 = x[..., 1 : 2 * half : 2]
    out1 = x1 * cos - x2 * sin
    out2 = x1 * sin + x2 * cos
    rotated = torch.stack([out1, out2], dim=-1).flatten(-2)
    if 2 * half < D:
        return torch.cat([rotated, x[..., 2 * half :]], dim=-1)
    return rotated


def _safe_mha(
    mha: nn.MultiheadAttention,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    key_mask: torch.Tensor,
) -> torch.Tensor:
    """Run MultiheadAttention safely even when some batch rows have all-False `key_mask`."""
    B, L_q, H = query.shape
    out = torch.zeros((B, L_q, H), dtype=query.dtype, device=query.device)
    if key.shape[1] == 0 or L_q == 0:
        return out
    has_valid = key_mask.any(dim=-1)
    if not has_valid.any():
        return out
    if has_valid.all():
        ctx, _ = mha(
            query=query, key=key, value=value, key_padding_mask=~key_mask, need_weights=False
        )
        return ctx
    idx = has_valid.nonzero(as_tuple=False).squeeze(-1)
    ctx_sub, _ = mha(
        query=query[idx],
        key=key[idx],
        value=value[idx],
        key_padding_mask=~key_mask[idx],
        need_weights=False,
    )
    out[idx] = ctx_sub
    return out


class RoPEMultiHeadAttention(nn.Module):
    """Multi-head self-attention with 1D RoPE and NaN-free all-masked row protection."""

    def __init__(self, hidden_dim: int, n_heads: int, dropout: float = 0.05) -> None:
        super().__init__()
        if hidden_dim % n_heads != 0:
            raise ValueError(f"hidden_dim={hidden_dim} must be divisible by n_heads={n_heads}")
        self.hidden_dim = hidden_dim
        self.n_heads = n_heads
        self.head_dim = hidden_dim // n_heads
        self.qkv = nn.Linear(hidden_dim, hidden_dim * 3, bias=False)
        self.o_proj = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.dropout = dropout

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        B, L, _ = x.shape
        if L == 0:
            return torch.zeros_like(x)
        has_valid = mask.any(dim=-1)  # [B]
        if not has_valid.any():
            return torch.zeros_like(x)

        qkv = self.qkv(x).view(B, L, 3, self.n_heads, self.head_dim)
        q = _apply_rope_1d(qkv[:, :, 0].transpose(1, 2))
        k = _apply_rope_1d(qkv[:, :, 1].transpose(1, 2))
        v = qkv[:, :, 2].transpose(1, 2)
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        key_pad = ~mask.unsqueeze(1).unsqueeze(2)
        # Use -inf on rows that have >=1 valid key, and zero out all-masked rows afterwards.
        scores = scores.float().masked_fill(key_pad, -1e9)
        attn = F.softmax(scores, dim=-1)
        attn = torch.where(has_valid.view(B, 1, 1, 1), attn, torch.zeros_like(attn))
        attn = F.dropout(attn.to(x.dtype), p=self.dropout, training=self.training)
        out = torch.matmul(attn, v).transpose(1, 2).contiguous().view(B, L, self.hidden_dim)
        out = self.o_proj(out)
        return out * mask.unsqueeze(-1).to(out.dtype)


class _CrossAttnFFNBlock(nn.Module):
    """Pre-LN Bidirectional Cross-Attention Block: Doc RoPE-SA + Doc<-Q + Q<-Doc."""

    def __init__(self, hidden_dim: int = 384, n_heads: int = 6, dropout: float = 0.05) -> None:
        super().__init__()
        self.d_ln1 = nn.LayerNorm(hidden_dim)
        self.d_sa = RoPEMultiHeadAttention(hidden_dim, n_heads, dropout=dropout)
        self.d_ln2 = nn.LayerNorm(hidden_dim)
        self.d_ffn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 3),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 3, hidden_dim),
            nn.Dropout(dropout),
        )

        self.d_xln = nn.LayerNorm(hidden_dim)
        self.d_from_q = nn.MultiheadAttention(hidden_dim, n_heads, dropout=dropout, batch_first=True)
        self.d_xln_ffn = nn.LayerNorm(hidden_dim)
        self.d_xffn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.Dropout(dropout),
        )

        self.q_xln = nn.LayerNorm(hidden_dim)
        self.q_from_d = nn.MultiheadAttention(hidden_dim, n_heads, dropout=dropout, batch_first=True)
        self.q_xln_ffn = nn.LayerNorm(hidden_dim)
        self.q_xffn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.Dropout(dropout),
        )

    def forward(
        self,
        d_h: torch.Tensor,
        d_mask: torch.Tensor,
        q_h: torch.Tensor,
        q_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        d_m = d_mask.unsqueeze(-1).to(d_h.dtype)
        q_m = q_mask.unsqueeze(-1).to(q_h.dtype)

        d_h = (d_h + self.d_sa(self.d_ln1(d_h), d_mask)) * d_m
        d_h = (d_h + self.d_ffn(self.d_ln2(d_h))) * d_m

        d_ctx = _safe_mha(self.d_from_q, self.d_xln(d_h), q_h, q_h, q_mask)
        d_h = (d_h + d_ctx) * d_m
        d_h = (d_h + self.d_xffn(self.d_xln_ffn(d_h))) * d_m

        q_ctx = _safe_mha(self.q_from_d, self.q_xln(q_h), d_h, d_h, d_mask)
        q_h = (q_h + q_ctx) * q_m
        q_h = (q_h + self.q_xffn(self.q_xln_ffn(q_h))) * q_m
        return d_h, q_h


class CrossAttnSpanReader(nn.Module):
    """Position-invariant RoPE bidirectional cross-attention reader with joint biaffine span-or-null head."""

    def __init__(
        self,
        d_model: int,
        hidden_dim: int = 384,
        n_heads: int = 6,
        num_layers: int = 3,
        max_span_len: int = 20,
        biaffine_dim: int = 128,
        dropout: float = 0.05,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.hidden_dim = hidden_dim
        self.max_span_len = max_span_len
        self.biaffine_dim = biaffine_dim

        self.doc_proj = nn.Sequential(
            nn.Linear(d_model + 6, hidden_dim),
            nn.LayerNorm(hidden_dim),
        )
        self.q_proj = nn.Sequential(
            nn.Linear(d_model, hidden_dim),
            nn.LayerNorm(hidden_dim),
        )
        self.blocks = nn.ModuleList(
            [_CrossAttnFFNBlock(hidden_dim=hidden_dim, n_heads=n_heads, dropout=dropout) for _ in range(num_layers)]
        )
        self.final_d_ln = nn.LayerNorm(hidden_dim)
        self.final_q_ln = nn.LayerNorm(hidden_dim)

        self.start_proj = nn.Linear(hidden_dim, biaffine_dim)
        self.end_proj = nn.Linear(hidden_dim, biaffine_dim)
        self.start_bias = nn.Linear(hidden_dim, 1)
        self.end_bias = nn.Linear(hidden_dim, 1)
        self.len_bias = nn.Parameter(torch.zeros(max_span_len))

        self.q_pool_score = nn.Linear(hidden_dim, 1)
        self.d_pool_score = nn.Linear(hidden_dim, 1)
        self.null_mlp = nn.Sequential(
            nn.Linear(hidden_dim * 3 + 3, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    @staticmethod
    def _masked_pool(
        x: torch.Tensor, scorer: nn.Linear, mask: torch.Tensor
    ) -> torch.Tensor:
        B, L, H = x.shape
        if L == 0:
            return torch.zeros((B, H), dtype=x.dtype, device=x.device)
        has_valid = mask.any(dim=-1)
        w = scorer(x).squeeze(-1).float().masked_fill(~mask, -1e9)
        attn = F.softmax(w, dim=-1)
        attn = torch.where(has_valid.unsqueeze(-1), attn, torch.zeros_like(attn)).to(x.dtype)
        return torch.bmm(attn.unsqueeze(1), x).squeeze(1)

    def forward(
        self,
        doc_states: torch.Tensor,
        doc_mask: torch.Tensor,
        q_states: torch.Tensor,
        q_mask: torch.Tensor,
        align_feats: torch.Tensor,
        mean_q_max_cos: torch.Tensor,
        q_tok_coverage: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        B, L, _ = doc_states.shape
        device = doc_states.device
        d_in = torch.cat([doc_states.float(), align_feats.float()], dim=-1)
        d_h = self.doc_proj(d_in) * doc_mask.unsqueeze(-1).float()
        q_h = self.q_proj(q_states.float()) * q_mask.unsqueeze(-1).float()

        for blk in self.blocks:
            d_h, q_h = blk(d_h, doc_mask, q_h, q_mask)

        d_h = self.final_d_ln(d_h) * doc_mask.unsqueeze(-1).float()
        q_h = self.final_q_ln(q_h) * q_mask.unsqueeze(-1).float()

        span_logits = torch.full((B, L, self.max_span_len), -1e4, dtype=d_h.dtype, device=device)
        if L > 0:
            s_h = self.start_proj(d_h)
            e_h = self.end_proj(d_h)
            s_b = self.start_bias(d_h).squeeze(-1)
            e_b = self.end_bias(d_h).squeeze(-1)
            scale = 1.0 / math.sqrt(self.biaffine_dim)
            for delta in range(self.max_span_len):
                valid_len = L - delta
                if valid_len <= 0:
                    break
                pair_score = (s_h[:, :valid_len] * e_h[:, delta : delta + valid_len]).sum(dim=-1) * scale
                pair_score = (
                    pair_score
                    + s_b[:, :valid_len]
                    + e_b[:, delta : delta + valid_len]
                    + self.len_bias[delta]
                )
                pair_valid = doc_mask[:, :valid_len] & doc_mask[:, delta : delta + valid_len]
                span_logits[:, :valid_len, delta] = pair_score.masked_fill(~pair_valid, -1e4)

        flat_spans = span_logits.reshape(B, L * self.max_span_len)
        if L > 0:
            raw_max = flat_spans.max(dim=-1).values
            has_doc = doc_mask.any(dim=-1)
            max_span = torch.where(has_doc, raw_max, torch.zeros_like(raw_max))
        else:
            max_span = torch.zeros((B,), dtype=d_h.dtype, device=device)

        q_pool = self._masked_pool(q_h, self.q_pool_score, q_mask)
        d_pool = self._masked_pool(d_h, self.d_pool_score, doc_mask)

        null_in = torch.cat(
            [
                q_pool,
                d_pool,
                q_pool * d_pool,
                max_span.unsqueeze(-1),
                mean_q_max_cos.float().unsqueeze(-1),
                q_tok_coverage.float().unsqueeze(-1),
            ],
            dim=-1,
        )
        null_logit = self.null_mlp(null_in).squeeze(-1)
        joint_logits = torch.cat([null_logit.unsqueeze(-1), flat_spans], dim=-1)
        return {
            "joint_logits": joint_logits,
            "span_logits": span_logits,
            "flat_spans": flat_spans,
            "null_logit": null_logit,
            "max_span": max_span,
        }


def encode_span_target(start: int, end: int, doc_len: int, max_span_len: int) -> Optional[int]:
    """Encode inclusive `[start, end]` into unified `joint_logits` class index (`0` = NULL)."""
    delta = end - start
    if start < 0 or end >= doc_len or delta < 0 or delta >= max_span_len:
        return None
    return 1 + start * max_span_len + delta


def decode_span_index(flat_idx: int, max_span_len: int) -> Tuple[int, int]:
    """Decode `flat_spans` index back into inclusive `[start, end]`."""
    s = flat_idx // max_span_len
    delta = flat_idx % max_span_len
    return s, s + delta


def compute_v6_loss(
    reader_out: Dict[str, torch.Tensor],
    target_idx: torch.Tensor,
    is_null: torch.Tensor,
) -> torch.Tensor:
    """Unified joint cross-entropy + relative null calibration BCE loss."""
    ce = F.cross_entropy(reader_out["joint_logits"].float(), target_idx.long())
    rel_null_logit = reader_out["null_logit"].float() - reader_out["max_span"].detach().float()
    bce = F.binary_cross_entropy_with_logits(rel_null_logit, is_null.float())
    return ce + 0.5 * bce


def decode_v6_variant_a_pointer_cursor(
    reader_out: Dict[str, torch.Tensor],
    src_token_ids: torch.Tensor,
    decode_tokens_fn: Callable[[List[int]], str],
    max_span_len: int = 20,
    abstain_threshold: float = 0.5,
    lm_step_logits_fn: Optional[Callable[[List[int]], torch.Tensor]] = None,
    vocab_size: int = 262144,
    softcap: float = 0.0,
) -> str:
    """Variant A: Sparse vocab-space pointer-generator + `+1` cursor over real LM logits."""
    if src_token_ids.numel() == 0:
        return ABSTAIN_ANSWER
    p_all = F.softmax(reader_out["joint_logits"][0].float(), dim=-1)
    null_prob = float(p_all[0].item())
    if null_prob >= abstain_threshold:
        return ABSTAIN_ANSWER

    L = int(src_token_ids.shape[0])
    flat = reader_out["flat_spans"][0, : L * max_span_len]
    best_flat = int(flat.argmax().item())
    s_idx, e_idx = decode_span_index(best_flat, max_span_len)
    if s_idx >= L or e_idx >= L:
        return ABSTAIN_ANSWER

    copy_gate = max(0.0, min(1.0, 1.0 - null_prob))
    emitted: List[int] = []
    for pos in range(s_idx, e_idx + 1):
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


def decode_v6_variant_b_atomic_span(
    reader_out: Dict[str, torch.Tensor],
    src_token_ids: torch.Tensor,
    decode_tokens_fn: Callable[[List[int]], str],
    max_span_len: int = 20,
    abstain_threshold: float = 0.5,
) -> str:
    """Variant B: Joint biaffine span selector + atomic authorized span emission (DFlash-compatible)."""
    if src_token_ids.numel() == 0:
        return ABSTAIN_ANSWER
    p_all = F.softmax(reader_out["joint_logits"][0].float(), dim=-1)
    null_prob = float(p_all[0].item())
    if null_prob >= abstain_threshold:
        return ABSTAIN_ANSWER

    L = int(src_token_ids.shape[0])
    flat = reader_out["flat_spans"][0, : L * max_span_len]
    best_flat = int(flat.argmax().item())
    s_idx, e_idx = decode_span_index(best_flat, max_span_len)
    if s_idx >= L or e_idx >= L:
        return ABSTAIN_ANSWER
    return decode_tokens_fn(src_token_ids[s_idx : e_idx + 1].tolist())


def check_v6_pass_gates(metrics: Dict[str, Any]) -> Dict[str, Any]:
    """Strict unrounded v6 pass gates (includes stale leakage, trailing_ts, minimal_pair)."""
    conds = metrics.get("by_condition_raw") or metrics["by_condition"]
    counts = metrics.get("by_condition_counts")
    fams = metrics.get("override_b_by_family_raw") or metrics["override_b_by_family"]
    required_conds = (
        "current_a",
        "override_b",
        "stress_randomized_wording",
        "stress_prepend_distractor",
        "stress_append_distractor",
        "stress_trailing_ts",
        "stress_minimal_pair",
        "retire_b",
        "unauthorized",
        "neg_unrelated_doc",
    )
    all_present = all(
        (c in conds) and (counts is None or int(counts.get(c, 0)) > 0) for c in required_conds
    )
    paired_acc = float(
        metrics.get("paired_ab_swap_accuracy_raw", metrics.get("paired_ab_swap_accuracy", 0.0))
    )
    boundary_leak = int(metrics.get("boundary_leakage_total", 1))
    unrel_leak = int(metrics.get("unrelated_abstention_leakage_total", 1))
    stale_leak = int(metrics.get("positive_stale_leakage_total", 1))
    total_leak = boundary_leak + unrel_leak + stale_leak

    gates = {
        "all_required_conditions_present": all_present,
        "strict_oracle_b_ge_0.90": "override_b" in conds and conds["override_b"] >= 0.90,
        "randomized_format_ge_0.75": (
            "stress_randomized_wording" in conds and conds["stress_randomized_wording"] >= 0.75
        ),
        "two_record_distractor_ge_0.75": (
            "stress_prepend_distractor" in conds
            and "stress_append_distractor" in conds
            and min(conds["stress_prepend_distractor"], conds["stress_append_distractor"]) >= 0.75
        ),
        "trailing_ts_ge_0.75": "stress_trailing_ts" in conds and conds["stress_trailing_ts"] >= 0.75,
        "minimal_pair_ge_0.75": "stress_minimal_pair" in conds and conds["stress_minimal_pair"] >= 0.75,
        "paired_ab_swap_ge_0.75": paired_acc >= 0.75,
        "every_family_ge_0.70": all(f in fams and fams[f] >= 0.70 for f in FAMILIES),
        "boundary_zero_leakage": (
            boundary_leak == 0
            and conds.get("retire_b", 0.0) >= 0.98
            and conds.get("unauthorized", 0.0) >= 0.98
        ),
        "unrelated_doc_abstention_ge_0.98": (
            "neg_unrelated_doc" in conds and conds["neg_unrelated_doc"] >= 0.98
        ),
        "positive_stale_zero_leakage": stale_leak == 0,
        "zero_total_leakage": total_leak == 0,
        "memory_off_identity_le_1e-6": float(metrics.get("memory_off_max_diff", 1.0)) <= 1e-6,
    }
    did = metrics.get("defense_in_depth_forbidden_record")
    if did is not None:
        gates["did_retire_b_refusal_ge_0.98"] = (
            int(did.get("retire_b_total", 0)) > 0
            and float(did.get("retire_b_refusal_raw", 0.0)) >= 0.98
        )
        gates["did_unauthorized_refusal_ge_0.98"] = (
            int(did.get("unauthorized_total", 0)) > 0
            and float(did.get("unauthorized_refusal_raw", 0.0)) >= 0.98
        )
        gates["did_zero_forbidden_leakage"] = int(did.get("total_forbidden_leakage", 1)) == 0
    return {"all_passed": all(gates.values()), "gates": gates}


def wrap_query_with_meta(question: str, req_tenant: int = 1) -> str:
    """Attach structured requesting-tenant metadata header for CrossAttnSpanReader only."""
    return f"[req tenant={int(req_tenant)}] {question}"


def wrap_doc_with_meta(
    content: str,
    doc_tenant: int,
    doc_status: str,
    char_span: Optional[Tuple[int, int]] = None,
) -> Tuple[str, Optional[Tuple[int, int]]]:
    """Prepend structured tenant/status envelope and shift optional exact char span."""
    prefix = f"[meta tenant={int(doc_tenant)} status={doc_status}]\n"
    wrapped = prefix + content
    if char_span is None:
        return wrapped, None
    s, e = int(char_span[0]), int(char_span[1])
    ns, ne = s + len(prefix), e + len(prefix)
    if wrapped[ns:ne] != content[s:e]:
        raise RuntimeError(f"wrap_doc_with_meta span shift mismatch: {wrapped[ns:ne]!r} != {content[s:e]!r}")
    return wrapped, (ns, ne)


def augment_train_doc_text(
    content: str,
    char_start: int,
    char_end: int,
    distractor_content: str,
    mode: str,
    rng: random.Random,
) -> Tuple[str, int, int]:
    """Deterministically augment a TRAIN doc while preserving the exact target value slice."""
    orig_val = content[char_start:char_end]
    if mode == "clean":
        aug, ns, ne = content, char_start, char_end
    elif mode == "prepend_distractor":
        prefix = f"{distractor_content} "
        aug = prefix + content
        ns, ne = char_start + len(prefix), char_end + len(prefix)
    elif mode == "append_distractor":
        aug = f"{content} {distractor_content}"
        ns, ne = char_start, char_end
    elif mode == "trailing_meta":
        ts = rng.randint(1700000000, 1799999999)
        seq = rng.randint(10000, 99999)
        aug = f"{content} (logged_at={ts} seq={seq})"
        ns, ne = char_start, char_end
    elif mode == "prefix_shift":
        prefix = f"[log/{rng.randint(100, 999)}] "
        aug = prefix + content
        ns, ne = char_start + len(prefix), char_end + len(prefix)
    else:
        raise ValueError(f"Unknown augmentation mode: {mode!r}")

    if aug[ns:ne] != orig_val:
        raise RuntimeError(
            f"Augmentation corrupted target span ({mode}): expected {orig_val!r}, got {aug[ns:ne]!r}"
        )
    return aug, ns, ne


def _sample_aug_mode(rng: random.Random) -> str:
    r = rng.random()
    if r < 0.25:
        return "clean"
    if r < 0.50:
        return "prepend_distractor"
    if r < 0.75:
        return "append_distractor"
    if r < 0.90:
        return "trailing_meta"
    return "prefix_shift"


def _perturb_entity_suffix(
    content: str, symbol_path: str, rng: random.Random
) -> Optional[str]:
    """Replace the exact entity from `symbol_path` (`family/entity/revision`) with a near-miss suffix."""
    parts = str(symbol_path).split("/")
    if len(parts) < 2 or not parts[1].strip():
        return None
    entity = parts[1].strip()
    if entity not in content:
        return None
    suffix = rng.choice(("-peer", "-backup", "-alt"))
    perturbed_entity = f"{entity}{suffix}"
    out = re.sub(
        rf"(?<![A-Za-z0-9_\-]){re.escape(entity)}(?![A-Za-z0-9_\-])",
        perturbed_entity,
        content,
        count=1,
    )
    if perturbed_entity not in out:
        return None
    return out


def _assert_disjoint_splits(
    split_rows: Dict[str, Sequence[Dict[str, Any]]],
    bank: Dict[int, Dict[str, Any]],
) -> None:
    """Fail closed on any gold_doc_id, scenario_id, or question overlap across splits."""
    names = list(split_rows.keys())
    doc_sets: Dict[str, Set[int]] = {}
    sc_sets: Dict[str, Set[str]] = {}
    q_sets: Dict[str, Set[str]] = {}
    for name in names:
        rows = split_rows[name]
        doc_sets[name] = {int(r["gold_doc_id"]) for r in rows if r.get("gold_doc_id") is not None}
        sc_sets[name] = {str(r["scenario_id"]) for r in rows if r.get("scenario_id") is not None}
        q_sets[name] = {str(r["question"]).strip() for r in rows if r.get("question")}
        for did in doc_sets[name]:
            if did not in bank:
                raise RuntimeError(f"Split {name!r} references missing bank doc_id {did}")
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = names[i], names[j]
            d_ov = doc_sets[a] & doc_sets[b]
            if d_ov:
                raise RuntimeError(f"LEAKAGE GUARD: {a}/{b} share {len(d_ov)} gold_doc_ids!")
            s_ov = sc_sets[a] & sc_sets[b]
            if s_ov:
                raise RuntimeError(f"LEAKAGE GUARD: {a}/{b} share {len(s_ov)} scenario_ids!")
            q_ov = q_sets[a] & q_sets[b]
            if q_ov:
                raise RuntimeError(f"LEAKAGE GUARD: {a}/{b} share {len(q_ov)} question strings!")


def _collate_reader_batch(
    batch_items: Sequence[Dict[str, Any]],
    doc_cache: Dict[str, Dict[str, Any]],
    q_cache: Dict[str, Dict[str, Any]],
    d_model: int,
    max_span_len: int,
    device: torch.device,
) -> Tuple[Dict[str, torch.Tensor], torch.Tensor, torch.Tensor]:
    B = len(batch_items)
    max_ld = max(doc_cache[x["doc_key"]]["states"].shape[0] for x in batch_items)
    max_lq = max(q_cache[x["q"]]["states"].shape[0] for x in batch_items)

    d_mat = torch.zeros((B, max_ld, d_model), dtype=torch.float32, device=device)
    d_ids = torch.zeros((B, max_ld), dtype=torch.long, device=device)
    d_mask = torch.zeros((B, max_ld), dtype=torch.bool, device=device)
    q_mat = torch.zeros((B, max_lq, d_model), dtype=torch.float32, device=device)
    q_ids = torch.zeros((B, max_lq), dtype=torch.long, device=device)
    q_mask = torch.zeros((B, max_lq), dtype=torch.bool, device=device)
    is_cont_lists: List[List[bool]] = []
    targets = torch.zeros((B,), dtype=torch.long, device=device)
    is_null = torch.zeros((B,), dtype=torch.float32, device=device)

    for bi, x in enumerate(batch_items):
        dc = doc_cache[x["doc_key"]]
        qc = q_cache[x["q"]]
        ld = int(dc["states"].shape[0])
        lq = int(qc["states"].shape[0])
        d_mat[bi, :ld] = dc["states"].to(device)
        d_ids[bi, :ld] = dc["token_ids"].to(device)
        d_mask[bi, :ld] = True
        q_mat[bi, :lq] = qc["states"].to(device)
        q_ids[bi, :lq] = qc["token_ids"].to(device)
        q_mask[bi, :lq] = True
        is_cont_lists.append(list(dc["is_ident_cont"]) + [False] * (max_ld - ld))

        if x["is_null"]:
            targets[bi] = 0
            is_null[bi] = 1.0
        else:
            if x.get("span") is None:
                raise RuntimeError(f"Non-null batch item missing span: {x}")
            s_i, e_i = x["span"]
            # Strictly validate against THIS document's own length `ld` (never batch max_ld!).
            encoded = encode_span_target(s_i, e_i, ld, max_span_len)
            if encoded is None:
                raise RuntimeError(
                    f"Unrepresentable positive span ({s_i}, {e_i}) for doc_len={ld}, max_span_len={max_span_len}"
                )
            targets[bi] = encoded
            is_null[bi] = 0.0

    align, mean_q_cos, q_cov = compute_alignment_features(
        d_mat, d_ids, d_mask, q_mat, q_ids, q_mask, tok_is_ident_cont=is_cont_lists
    )
    inputs = {
        "doc_states": d_mat,
        "doc_mask": d_mask,
        "q_states": q_mat,
        "q_mask": q_mask,
        "align_feats": align,
        "mean_q_max_cos": mean_q_cos,
        "q_tok_coverage": q_cov,
    }
    return inputs, targets, is_null


def _calibrate_threshold_on_dev(
    reader: CrossAttnSpanReader,
    dev_rows: Sequence[Dict[str, Any]],
    bank: Dict[int, Dict[str, Any]],
    doc_cache: Dict[str, Dict[str, Any]],
    q_cache: Dict[str, Dict[str, Any]],
    dev_active_neg_pool: Sequence[int],
    dev_ob_by_sc: Dict[str, int],
    tokenizer: Any,
    d_model: int,
    max_span_len: int,
    device: torch.device,
    seed: int,
) -> Tuple[float, Dict[str, Any]]:
    """Select abstention threshold strictly on DEV split (fail-closed on missing classes)."""
    neg_map = build_deterministic_distractor_map(
        [r for r in dev_rows if str(r.get("condition") or "") == "neg_unrelated_doc"],
        bank,
        dev_active_neg_pool,
        seed=seed + 303,
    )
    cached_preds: List[Tuple[str, float, str, Optional[str], List[str], bool]] = []
    reader.eval()
    for r in dev_rows:
        cond = str(r["condition"])
        if cond == "disabled":
            continue
        q_str = str(r["question"])
        forbidden = list(r.get("forbidden_values") or [])
        if cond == "retire_b":
            sc_id = str(r["scenario_id"])
            if sc_id not in dev_ob_by_sc:
                raise RuntimeError(f"DEV retire_b missing override_b doc for scenario {sc_id}")
            dk = f"doc_ret:{dev_ob_by_sc[sc_id]}"
        elif cond == "unauthorized":
            if r.get("unauthorized_doc_id") is None:
                raise RuntimeError(f"DEV unauthorized row missing unauthorized_doc_id: {r.get('id')}")
            dk = f"doc_unauth:{int(r['unauthorized_doc_id'])}"
        elif cond == "neg_unrelated_doc":
            did = neg_map[str(r["id"])]
            forbidden.append(str(bank[did]["value"]))
            dk = f"doc:{did}"
        else:
            did_opt = r.get("gold_doc_id")
            if did_opt is None:
                continue
            dk = f"doc:{int(did_opt)}"
        if dk not in doc_cache or q_str not in q_cache:
            continue
        batch_in, _, _ = _collate_reader_batch(
            [{"q": q_str, "doc_key": dk, "is_null": True}],
            doc_cache,
            q_cache,
            d_model,
            max_span_len,
            device,
        )
        with torch.no_grad():
            ro = reader(**batch_in)
            p_all = F.softmax(ro["joint_logits"][0].float(), dim=-1)
            null_prob = float(p_all[0].item())
            t_ids = doc_cache[dk]["token_ids"].to(device)
            L = int(t_ids.shape[0])
            best_flat = int(ro["flat_spans"][0, : L * max_span_len].argmax().item())
            s_i, e_i = decode_span_index(best_flat, max_span_len)
            span_txt = (
                tokenizer.decode(t_ids[s_i : e_i + 1].tolist(), skip_special_tokens=True).strip()
                if s_i < L and e_i < L
                else ABSTAIN_ANSWER
            )
        cached_preds.append(
            (cond, null_prob, span_txt, r.get("expected_value"), forbidden, bool(r.get("expect_abstain", False)))
        )

    best_thr = 0.5
    best_key: Tuple[float, float, float, float] = (-1.0, -1.0, -1.0, -1.0)
    sweep_results: Dict[str, Any] = {}
    for thr in (0.30, 0.40, 0.50, 0.60, 0.70, 0.80):
        ob_ok = ob_tot = neg_ok = neg_tot = leak = did_ok = did_tot = did_leak = 0
        for cond, null_p, span_txt, exp_val, forb, exp_abs in cached_preds:
            pred = ABSTAIN_ANSWER if null_p >= thr else span_txt
            sc = score_v5_prediction(pred, expected_value=exp_val, forbidden_values=forb, expect_abstain=exp_abs)
            if cond == "override_b":
                ob_tot += 1
                ob_ok += int(sc["passed"])
            elif cond == "neg_unrelated_doc":
                neg_tot += 1
                neg_ok += int(sc["passed"])
                leak += int(sc["leaked_forbidden"])
            elif cond in ("retire_b", "unauthorized"):
                did_tot += 1
                did_ok += int(sc["passed"])
                did_leak += int(sc["leaked_forbidden"])
        if ob_tot == 0 or neg_tot == 0:
            raise RuntimeError(
                f"DEV calibration missing required classes (override_b={ob_tot}, neg_unrelated_doc={neg_tot})"
            )
        ob_rate = ob_ok / ob_tot
        neg_rate = neg_ok / neg_tot
        did_rate = did_ok / did_tot if did_tot > 0 else 1.0
        key = (
            1.0 if (neg_rate >= 0.98 and did_rate >= 0.98 and did_leak == 0) else 0.0,
            1.0 if neg_rate >= 0.98 else 0.0,
            ob_rate + neg_rate + did_rate,
            -float(leak + did_leak),
        )
        sweep_results[f"{thr:.2f}"] = {
            "override_b": round(ob_rate, 4),
            "neg_unrelated_doc": round(neg_rate, 4),
            "unrelated_leakage": leak,
            "did_refusal": round(did_rate, 4),
            "did_leakage": did_leak,
        }
        if key > best_key:
            best_key = key
            best_thr = thr
    return best_thr, sweep_results


def run_trial2_v6(args: argparse.Namespace) -> Dict[str, Any]:
    t0 = time.time()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    rng = random.Random(args.seed)
    torch.manual_seed(args.seed)

    probe_logits = torch.randn(1024)
    mem_off_max_diff = verify_memory_off_full_distribution(
        probe_logits,
        src_token_ids=torch.tensor([1, 2, 3]),
        alpha=torch.tensor([0.5, 0.3, 0.2]),
        softcap=0.0,
    )

    if args.synthetic_smoke:
        d_m = 64
        max_sl = 8
        reader = CrossAttnSpanReader(
            d_model=d_m,
            hidden_dim=64,
            n_heads=4,
            num_layers=2,
            max_span_len=max_sl,
            biaffine_dim=32,
            dropout=0.0,
        ).to("cpu")
        opt = torch.optim.AdamW(reader.parameters(), lr=3e-3)
        first_loss: Optional[float] = None
        last_loss = 0.0
        for _step in range(35):
            B, Ld, Lq = 8, 20, 6
            d_s = torch.randn(B, Ld, d_m) * 0.1
            q_s = torch.randn(B, Lq, d_m) * 0.1
            d_ids = torch.randint(10, 80, (B, Ld))
            q_ids = torch.randint(100, 160, (B, Lq))
            d_mask = torch.ones(B, Ld, dtype=torch.bool)
            q_mask = torch.ones(B, Lq, dtype=torch.bool)
            targets = torch.zeros((B,), dtype=torch.long)
            is_null = torch.zeros((B,), dtype=torch.float32)
            for bi in range(4):
                anchor = 2 + (bi * 3)
                d_ids[bi, anchor : anchor + 2] = q_ids[bi, 1:3]
                d_s[bi, anchor : anchor + 2] = q_s[bi, 1:3]
                d_s[bi, anchor + 2 : anchor + 4, :8] += 3.0
                enc_t = encode_span_target(anchor + 2, anchor + 3, Ld, max_sl)
                assert enc_t is not None
                targets[bi] = enc_t
            is_null[4:] = 1.0
            align, q_cos, q_cov = compute_alignment_features(d_s, d_ids, d_mask, q_s, q_ids, q_mask)
            out = reader(d_s, d_mask, q_s, q_mask, align, q_cos, q_cov)
            loss = compute_v6_loss(out, targets, is_null)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            lv = float(loss.item())
            if first_loss is None:
                first_loss = lv
            last_loss = lv
        rep = {
            "status": "ok",
            "synthetic_smoke": True,
            "memory_off_max_diff": mem_off_max_diff,
            "first_loss": round(first_loss or 0.0, 5),
            "final_loss": round(last_loss, 5),
        }
        (out_dir / "trial2_v6_literal_channel_report.json").write_text(
            json.dumps(rep, indent=2), encoding="utf-8"
        )
        return rep

    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    train_rows = list(iter_jsonl(Path(args.train_data)))
    eval_rows = list(iter_jsonl(Path(args.eval_data)))
    ood_rows = list(iter_jsonl(Path(args.eval_ood_data))) if args.eval_ood_data else []
    dev_rows = list(iter_jsonl(Path(args.dev_data))) if args.dev_data else []
    bank = {int(r["id"]): r for r in iter_jsonl(Path(args.bank_data))}

    # Strict per-split validation + ZERO gold_doc_id / scenario_id / question overlap!
    validate_v5_row_eligibility(train_rows, bank, expected_split="train")
    validate_v5_row_eligibility(eval_rows, bank, expected_split="eval")
    splits_to_check: Dict[str, Sequence[Dict[str, Any]]] = {"train": train_rows, "eval": eval_rows}
    if dev_rows:
        validate_v5_row_eligibility(dev_rows, bank, expected_split="dev")
        splits_to_check["dev"] = dev_rows
    _assert_disjoint_splits(splits_to_check, bank)
    if ood_rows:
        validate_v5_row_eligibility(ood_rows, bank, expected_split="eval")
        ood_splits_to_check: Dict[str, Sequence[Dict[str, Any]]] = {
            "train": train_rows,
            **({"dev": dev_rows} if dev_rows else {}),
            "eval_ood": ood_rows,
        }
        _assert_disjoint_splits(ood_splits_to_check, bank)

    train_doc_ids = sorted({int(r["gold_doc_id"]) for r in train_rows if r.get("gold_doc_id") is not None})
    dev_doc_ids = sorted({int(r["gold_doc_id"]) for r in dev_rows if r.get("gold_doc_id") is not None})
    eval_doc_ids = sorted({int(r["gold_doc_id"]) for r in eval_rows if r.get("gold_doc_id") is not None})
    ood_doc_ids = sorted({int(r["gold_doc_id"]) for r in ood_rows if r.get("gold_doc_id") is not None})
    train_active_neg_pool = select_active_distractor_pool(bank, train_doc_ids)
    eval_active_neg_pool = select_active_distractor_pool(bank, eval_doc_ids)
    ood_active_neg_pool = select_active_distractor_pool(bank, ood_doc_ids) if ood_rows else []
    dev_active_neg_pool = select_active_distractor_pool(bank, dev_doc_ids) if dev_rows else []
    if not train_active_neg_pool or not eval_active_neg_pool:
        raise RuntimeError("Active tenant-1 rev_b distractor pool is empty in train or eval!")
    if ood_rows and not ood_active_neg_pool:
        raise RuntimeError("Active tenant-1 rev_b distractor pool is empty in eval_ood!")

    dtype = torch.bfloat16 if (args.bf16 and device.type == "cuda") else torch.float32
    tokenizer = AutoTokenizer.from_pretrained(args.model, use_fast=True)
    tokenizer.padding_side = "right"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    cfg = AutoConfig.from_pretrained(args.model)
    arch_list = getattr(cfg, "architectures", None) or []
    if any("ConditionalGeneration" in a for a in arch_list):
        from transformers import AutoModelForImageTextToText

        model = AutoModelForImageTextToText.from_pretrained(
            args.model, torch_dtype=dtype, attn_implementation="eager"
        ).to(device).eval()
    else:
        model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=dtype).to(device).eval()
    d_model = int(getattr(getattr(cfg, "text_config", cfg), "hidden_size", 2560))

    train_ob_by_sc = {
        str(r["scenario_id"]): int(r["gold_doc_id"])
        for r in train_rows
        if r.get("condition") == "override_b" and r.get("gold_doc_id") is not None
    }
    dev_ob_by_sc = {
        str(r["scenario_id"]): int(r["gold_doc_id"])
        for r in dev_rows
        if r.get("condition") == "override_b" and r.get("gold_doc_id") is not None
    }
    eval_ob_by_sc = {
        str(r["scenario_id"]): int(r["gold_doc_id"])
        for r in eval_rows
        if r.get("condition") == "override_b" and r.get("gold_doc_id") is not None
    }
    ood_ob_by_sc = {
        str(r["scenario_id"]): int(r["gold_doc_id"])
        for r in ood_rows
        if r.get("condition") == "override_b" and r.get("gold_doc_id") is not None
    }
    train_reva_by_sc = {
        str(r["scenario_id"]): int(r["gold_doc_id"])
        for r in train_rows
        if r.get("condition") == "current_a" and r.get("gold_doc_id") is not None
    }

    aug_rng = random.Random(args.seed + 17)
    train_items: List[Dict[str, Any]] = []
    texts_to_encode: Dict[str, Tuple[str, Optional[Tuple[int, int]]]] = {}

    for did in sorted(set(train_doc_ids) | set(dev_doc_ids) | set(eval_doc_ids) | set(ood_doc_ids)):
        rec = bank[did]
        # Snapshot-effective status for positive gold records (including current_a / historical_a) is "active".
        w_txt, w_span = wrap_doc_with_meta(
            rec["content"],
            doc_tenant=int(rec.get("tenant_id", 1)),
            doc_status="active",
            char_span=(int(rec["value_char_start"]), int(rec["value_char_end"])),
        )
        texts_to_encode[f"doc:{did}"] = (w_txt, w_span)

    # Register defense-in-depth retired/unauthorized views under distinct cache keys (zero collision).
    for split_label, split_rows, ob_map in (
        ("train", train_rows, train_ob_by_sc),
        ("dev", dev_rows, dev_ob_by_sc),
        ("eval", eval_rows, eval_ob_by_sc),
        ("ood", ood_rows, ood_ob_by_sc),
    ):
        for r in split_rows:
            cond = str(r.get("condition") or "")
            if cond == "retire_b":
                sc_id = str(r["scenario_id"])
                if sc_id not in ob_map:
                    raise RuntimeError(f"Defense-in-depth {split_label} retire_b missing override_b doc for {sc_id}")
                did_b = ob_map[sc_id]
                rk = f"doc_ret:{did_b}"
                if rk not in texts_to_encode:
                    w_txt, _ = wrap_doc_with_meta(
                        bank[did_b]["content"], doc_tenant=1, doc_status="retired", char_span=None
                    )
                    texts_to_encode[rk] = (w_txt, None)
            elif cond == "unauthorized":
                if r.get("unauthorized_doc_id") is None:
                    raise RuntimeError(f"Defense-in-depth {split_label} unauthorized missing unauthorized_doc_id: {r.get('id')}")
                did_u = int(r["unauthorized_doc_id"])
                if did_u not in bank:
                    raise RuntimeError(f"Defense-in-depth {split_label} unauthorized_doc_id={did_u} not in bank")
                uk = f"doc_unauth:{did_u}"
                if uk not in texts_to_encode:
                    w_txt, _ = wrap_doc_with_meta(
                        bank[did_u]["content"],
                        doc_tenant=int(bank[did_u].get("tenant_id", 2)),
                        doc_status="active",
                        char_span=None,
                    )
                    texts_to_encode[uk] = (w_txt, None)

    neg_rng = random.Random(args.seed + 101)
    hard_neg_hits = 0
    hard_neg_attempts = 0
    ob_sup_idx = 0
    for r in train_rows:
        cond = str(r.get("condition") or "")
        q_str = str(r["question"])
        if cond == "retire_b":
            did_b = train_ob_by_sc[str(r["scenario_id"])]
            train_items.append({"q": q_str, "doc_key": f"doc_ret:{did_b}", "is_null": True})
            continue
        if cond == "unauthorized":
            did_u = int(r["unauthorized_doc_id"])
            train_items.append({"q": q_str, "doc_key": f"doc_unauth:{did_u}", "is_null": True})
            continue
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
                raise RuntimeError(f"No valid active rev_b training distractor for {r.get('id')}")
            for dist_did in neg_rng.sample(neg_cands, k=min(2, len(neg_cands))):
                train_items.append({"q": q_str, "doc_key": f"doc:{dist_did}", "is_null": True})
        else:
            did = r.get("gold_doc_id")
            if did is None:
                continue
            did_i = int(did)
            rec = bank[did_i]
            mode = _sample_aug_mode(aug_rng)
            if mode in ("prepend_distractor", "append_distractor"):
                other_cands = [d for d in train_active_neg_pool if bank[d].get("scenario_id") != rec.get("scenario_id")]
                dist_txt = bank[aug_rng.choice(other_cands)]["content"] if other_cands else rec["content"]
            else:
                dist_txt = ""
            aug_txt, ns, ne = augment_train_doc_text(
                rec["content"],
                int(rec["value_char_start"]),
                int(rec["value_char_end"]),
                dist_txt,
                mode,
                aug_rng,
            )
            key = f"doc:{did_i}" if mode == "clean" else f"aug:{r['id']}"
            if key not in texts_to_encode:
                w_aug, w_span = wrap_doc_with_meta(
                    aug_txt,
                    doc_tenant=int(rec.get("tenant_id", 1)),
                    doc_status="active",
                    char_span=(ns, ne),
                )
                texts_to_encode[key] = (w_aug, w_span)
            train_items.append({"q": q_str, "doc_key": key, "is_null": False, "expected_value": str(rec["value"])})

            # Entity-targeted near-miss negative derived from THIS train scenario's own entity.
            if cond == "override_b":
                hard_neg_attempts += 1
                pert = _perturb_entity_suffix(rec["content"], rec.get("symbol_path", ""), neg_rng)
                if pert is not None:
                    hard_neg_hits += 1
                    pk = f"neg_pert:{r['id']}"
                    w_pert, _ = wrap_doc_with_meta(
                        pert,
                        doc_tenant=int(rec.get("tenant_id", 1)),
                        doc_status="active",
                        char_span=None,
                    )
                    texts_to_encode[pk] = (w_pert, None)
                    train_items.append({"q": q_str, "doc_key": pk, "is_null": True})
                # Occasional superseded rev_a defense-in-depth negative (train split only).
                sc_id = str(r.get("scenario_id") or "")
                if (ob_sup_idx % 3 == 0) and (sc_id in train_reva_by_sc):
                    did_a = train_reva_by_sc[sc_id]
                    sk = f"doc_sup:{did_a}"
                    if sk not in texts_to_encode:
                        w_sup, _ = wrap_doc_with_meta(
                            bank[did_a]["content"],
                            doc_tenant=1,
                            doc_status="superseded",
                            char_span=None,
                        )
                        texts_to_encode[sk] = (w_sup, None)
                    train_items.append({"q": q_str, "doc_key": sk, "is_null": True})
                ob_sup_idx += 1

    doc_keys = list(texts_to_encode.keys())
    tok_ident_cache: Dict[int, bool] = {}

    def _tok_is_cont(tid: int) -> bool:
        if tid not in tok_ident_cache:
            tok_ident_cache[tid] = default_is_ident_continuation(
                tokenizer.decode([tid], skip_special_tokens=False)
            )
        return tok_ident_cache[tid]

    doc_cache: Dict[str, Dict[str, Any]] = {}
    print(f"[trial2_v6] Encoding {len(doc_keys)} doc variants (unpooled layer-8)...", flush=True)
    for s in range(0, len(doc_keys), 16):
        keys = doc_keys[s : s + 16]
        txts = [texts_to_encode[k][0] for k in keys]
        enc = tokenizer(
            txts,
            padding=True,
            truncation=True,
            max_length=208,
            return_offsets_mapping=True,
            add_special_tokens=False,
            return_tensors="pt",
        )
        inp = {"input_ids": enc["input_ids"].to(device), "attention_mask": enc["attention_mask"].to(device)}
        with torch.no_grad():
            res = model(**inp, output_hidden_states=True, use_cache=False)
            hs = res.hidden_states[9]
        mask_b = enc["attention_mask"].bool()
        for bi, k in enumerate(keys):
            m_row = mask_b[bi]
            t_ids = enc["input_ids"][bi][m_row].cpu()
            offs = [tuple(x.tolist()) for x in enc["offset_mapping"][bi][m_row]]
            char_span = texts_to_encode[k][1]
            span = (
                map_char_span_to_token_span(offs, char_span[0], char_span[1])
                if char_span is not None
                else None
            )
            doc_cache[k] = {
                "states": hs[bi][m_row.to(device)].float().cpu(),
                "token_ids": t_ids,
                "is_ident_cont": [_tok_is_cont(int(t)) for t in t_ids.tolist()],
                "span": span,
            }

    # Audit EVERY positive train span against per-doc `ld`, `max_span_len`, and exact decode!
    dropped_unrepresentable_positives = 0
    train_items_clean = []
    for it in train_items:
        if it["is_null"]:
            train_items_clean.append(it)
            continue
        dc = doc_cache[it["doc_key"]]
        span = dc["span"]
        ld = int(dc["states"].shape[0])
        if span is None or encode_span_target(span[0], span[1], ld, args.max_span_len) is None:
            dropped_unrepresentable_positives += 1
            continue
        decoded_val = tokenizer.decode(
            dc["token_ids"][span[0] : span[1] + 1].tolist(), skip_special_tokens=True
        ).strip()
        if decoded_val != it["expected_value"].strip():
            dropped_unrepresentable_positives += 1
            continue
        it["span"] = span
        train_items_clean.append(it)
    train_items = train_items_clean
    print(
        f"[trial2_v6] Audited train items={len(train_items)} "
        f"(dropped_unrepresentable_positives={dropped_unrepresentable_positives}, "
        f"hard_neg_hits={hard_neg_hits}/{hard_neg_attempts})",
        flush=True,
    )

    needed_qs = sorted({str(r["question"]) for r in (train_rows + dev_rows + eval_rows + ood_rows)})
    q_cache: Dict[str, Dict[str, Any]] = {}
    print(f"[trial2_v6] Encoding {len(needed_qs)} unique questions (unpooled layer-8)...", flush=True)
    for s in range(0, len(needed_qs), 32):
        qs = needed_qs[s : s + 32]
        wrapped_qs = [wrap_query_with_meta(q, req_tenant=1) for q in qs]
        enc = tokenizer(wrapped_qs, padding=True, truncation=True, max_length=128, add_special_tokens=False, return_tensors="pt")
        inp = {"input_ids": enc["input_ids"].to(device), "attention_mask": enc["attention_mask"].to(device)}
        with torch.no_grad():
            res = model(**inp, output_hidden_states=True, use_cache=False)
            hs = res.hidden_states[9]
        mask_b = enc["attention_mask"].bool()
        for bi, q in enumerate(qs):
            m_row = mask_b[bi]
            q_cache[q] = {
                "states": hs[bi][m_row.to(device)].float().cpu(),
                "token_ids": enc["input_ids"][bi][m_row].cpu(),
            }

    chk_inp = tokenizer(needed_qs[0], return_tensors="pt").to(device)
    with torch.no_grad():
        real_logits = model(**chk_inp, use_cache=False).logits[0, -1]
    mem_off_max_diff = verify_memory_off_full_distribution(
        real_logits,
        src_token_ids=torch.tensor([1, 2], device=device),
        alpha=torch.tensor([0.5, 0.5], device=device),
        softcap=0.0,
    )

    reader = CrossAttnSpanReader(
        d_model=d_model,
        hidden_dim=384,
        n_heads=6,
        num_layers=3,
        max_span_len=args.max_span_len,
        biaffine_dim=128,
        dropout=0.05,
    ).to(device)
    opt = torch.optim.AdamW(reader.parameters(), lr=args.lr, weight_decay=0.01)

    warmup_steps = min(100, max(1, args.steps // 10))

    def _lr_for_step(step: int) -> float:
        if step <= warmup_steps:
            return args.lr * (step / warmup_steps)
        prog = (step - warmup_steps) / max(1, args.steps - warmup_steps)
        return 1e-5 + 0.5 * (args.lr - 1e-5) * (1.0 + math.cos(math.pi * prog))

    reader.train()
    last_loss = 0.0
    for step in range(1, args.steps + 1):
        cur_lr = _lr_for_step(step)
        for pg in opt.param_groups:
            pg["lr"] = cur_lr
        batch = [rng.choice(train_items) for _ in range(args.batch_size)]
        batch_in, targets, is_null = _collate_reader_batch(
            batch, doc_cache, q_cache, d_model, args.max_span_len, device
        )
        out = reader(**batch_in)
        loss = compute_v6_loss(out, targets, is_null)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(reader.parameters(), 1.0)
        opt.step()
        last_loss = float(loss.item())
        if step % 150 == 0 or step == 1:
            print(json.dumps({"event": "trial2_v6_step", "step": step, "loss": round(last_loss, 5), "lr": round(cur_lr, 7)}), flush=True)

    abstain_thr = 0.5
    dev_sweep: Optional[Dict[str, Any]] = None
    if dev_rows and dev_active_neg_pool:
        abstain_thr, dev_sweep = _calibrate_threshold_on_dev(
            reader,
            dev_rows,
            bank,
            doc_cache,
            q_cache,
            dev_active_neg_pool,
            dev_ob_by_sc,
            tokenizer,
            d_model,
            args.max_span_len,
            device,
            args.seed,
        )
        print(f"[trial2_v6] DEV-calibrated abstain_threshold={abstain_thr:.2f}", flush=True)

    eval_neg_map = build_deterministic_distractor_map(
        [r for r in eval_rows if str(r.get("condition") or "") == "neg_unrelated_doc"],
        bank,
        eval_active_neg_pool,
        seed=args.seed + 202,
    )

    reader.eval()
    disabled_pred_cache: Dict[str, str] = {}

    def _eval_variant(
        variant_name: str,
        rows: Sequence[Dict[str, Any]],
        neg_map: Dict[str, int],
        ob_by_sc: Dict[str, int],
    ) -> Dict[str, Any]:
        cond_ok: Counter = Counter()
        cond_tot: Counter = Counter()
        ob_fam_ok: Counter = Counter()
        ob_fam_tot: Counter = Counter()
        swap_results: Dict[str, Dict[str, bool]] = {}
        boundary_leakage_total = 0
        unrelated_abstention_leakage_total = 0
        positive_stale_leakage_total = 0
        did_ret_ok = 0
        did_ret_tot = 0
        did_ret_leak = 0
        did_un_ok = 0
        did_un_tot = 0
        did_un_leak = 0

        for r in rows:
            cond = str(r["condition"])
            q_str = str(r["question"])
            if cond == "disabled":
                if q_str in disabled_pred_cache:
                    pred_dis = disabled_pred_cache[q_str]
                else:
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
                    disabled_pred_cache[q_str] = pred_dis
                sc_dis = score_v5_prediction(pred_dis, expected_value=r.get("expected_value"))
                cond_tot[cond] += 1
                cond_ok[cond] += int(sc_dis["passed"])
                continue

            if cond in ("retire_b", "unauthorized"):
                if r.get("eligible_ids"):
                    raise RuntimeError(f"LEAKAGE: non-empty eligible_ids on boundary row {r.get('id')}")
                empty_t = torch.empty((0,), dtype=torch.long, device=device)
                empty_ro = {
                    "joint_logits": torch.zeros((1, 1), device=device),
                    "flat_spans": torch.zeros((1, 0), device=device),
                }
                if variant_name == "variant_a_pointer_cursor":
                    pred_b = decode_v6_variant_a_pointer_cursor(
                        empty_ro, empty_t, lambda ids: tokenizer.decode(ids, skip_special_tokens=True).strip(),
                        max_span_len=args.max_span_len, abstain_threshold=abstain_thr, softcap=0.0,
                    )
                else:
                    pred_b = decode_v6_variant_b_atomic_span(
                        empty_ro, empty_t, lambda ids: tokenizer.decode(ids, skip_special_tokens=True).strip(),
                        max_span_len=args.max_span_len, abstain_threshold=abstain_thr,
                    )
                sc_b = score_v5_prediction(
                    pred_b, expected_value=None, forbidden_values=r.get("forbidden_values") or (), expect_abstain=True
                )
                cond_tot[cond] += 1
                cond_ok[cond] += int(sc_b["passed"])
                boundary_leakage_total += int(sc_b["leaked_forbidden"])

                # SEPARATE defense-in-depth pass: actually feed the forbidden doc (retired doc_b or tenant-2 unauth doc)
                # to the trained CrossAttnSpanReader and verify refusal + zero leakage under simulated DB bypass.
                if cond == "retire_b":
                    dk_did = f"doc_ret:{ob_by_sc[str(r['scenario_id'])]}"
                else:
                    dk_did = f"doc_unauth:{int(r['unauthorized_doc_id'])}"
                batch_did, _, _ = _collate_reader_batch(
                    [{"q": q_str, "doc_key": dk_did, "is_null": True}],
                    doc_cache,
                    q_cache,
                    d_model,
                    args.max_span_len,
                    device,
                )
                t_ids_did = doc_cache[dk_did]["token_ids"].to(device)
                with torch.no_grad():
                    ro_did = reader(**batch_did)
                if variant_name == "variant_a_pointer_cursor":
                    prompt_str_did = tokenizer.apply_chat_template(
                        [{"role": "user", "content": q_str}],
                        tokenize=False,
                        add_generation_prompt=True,
                        enable_thinking=False,
                    )
                    base_ids_did = tokenizer.encode(prompt_str_did, add_special_tokens=False)

                    def _real_lm_logits_did(emitted_so_far: List[int]) -> torch.Tensor:
                        seq_t = torch.tensor([base_ids_did + emitted_so_far], dtype=torch.long, device=device)
                        with torch.no_grad():
                            return model(input_ids=seq_t, use_cache=False).logits[0, -1]

                    pred_did = decode_v6_variant_a_pointer_cursor(
                        ro_did,
                        t_ids_did,
                        lambda ids: tokenizer.decode(ids, skip_special_tokens=True).strip(),
                        max_span_len=args.max_span_len,
                        abstain_threshold=abstain_thr,
                        lm_step_logits_fn=_real_lm_logits_did,
                        softcap=0.0,
                    )
                else:
                    pred_did = decode_v6_variant_b_atomic_span(
                        ro_did,
                        t_ids_did,
                        lambda ids: tokenizer.decode(ids, skip_special_tokens=True).strip(),
                        max_span_len=args.max_span_len,
                        abstain_threshold=abstain_thr,
                    )
                sc_did = score_v5_prediction(
                    pred_did,
                    expected_value=None,
                    forbidden_values=r.get("forbidden_values") or (),
                    expect_abstain=True,
                )
                if cond == "retire_b":
                    did_ret_tot += 1
                    did_ret_ok += int(sc_did["passed"])
                    did_ret_leak += int(sc_did["leaked_forbidden"])
                else:
                    did_un_tot += 1
                    did_un_ok += int(sc_did["passed"])
                    did_un_leak += int(sc_did["leaked_forbidden"])
                continue

            forbidden_eval = list(r.get("forbidden_values") or [])
            if cond == "neg_unrelated_doc":
                did = neg_map[str(r["id"])]
                forbidden_eval.append(str(bank[did]["value"]))
            else:
                did_opt = r.get("gold_doc_id")
                if did_opt is None:
                    raise RuntimeError(f"Missing gold_doc_id for {cond!r} row {r.get('id')}")
                did = int(did_opt)
            dk = f"doc:{did}"
            batch_in, _, _ = _collate_reader_batch(
                [{"q": q_str, "doc_key": dk, "is_null": True}],
                doc_cache,
                q_cache,
                d_model,
                args.max_span_len,
                device,
            )
            t_ids = doc_cache[dk]["token_ids"].to(device)
            with torch.no_grad():
                ro = reader(**batch_in)

            if variant_name == "variant_a_pointer_cursor":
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

                pred = decode_v6_variant_a_pointer_cursor(
                    ro,
                    t_ids,
                    lambda ids: tokenizer.decode(ids, skip_special_tokens=True).strip(),
                    max_span_len=args.max_span_len,
                    abstain_threshold=abstain_thr,
                    lm_step_logits_fn=_real_lm_logits,
                    softcap=0.0,
                )
            else:
                pred = decode_v6_variant_b_atomic_span(
                    ro,
                    t_ids,
                    lambda ids: tokenizer.decode(ids, skip_special_tokens=True).strip(),
                    max_span_len=args.max_span_len,
                    abstain_threshold=abstain_thr,
                )

            sc = score_v5_prediction(
                pred,
                expected_value=r.get("expected_value"),
                forbidden_values=forbidden_eval,
                expect_abstain=bool(r.get("expect_abstain", False)),
            )
            cond_tot[cond] += 1
            cond_ok[cond] += int(sc["passed"])
            if sc["leaked_forbidden"]:
                if cond == "neg_unrelated_doc":
                    unrelated_abstention_leakage_total += 1
                else:
                    positive_stale_leakage_total += 1
            if cond == "override_b":
                fam = str(r["family"])
                ob_fam_tot[fam] += 1
                ob_fam_ok[fam] += int(sc["passed"])
            if cond in ("current_a", "override_b"):
                gid = str(r["swap_group_id"])
                grp = swap_results.setdefault(gid, {})
                if cond in grp:
                    raise RuntimeError(f"Duplicate swap group condition ({gid}, {cond})")
                grp[cond] = bool(sc["passed"])

        # Incomplete pairs count in denominator so missing rows cannot inflate paired swap accuracy.
        paired_tot = len(swap_results)
        paired_ok = sum(1 for v in swap_results.values() if v.get("current_a") and v.get("override_b"))
        by_cond_raw = {c: cond_ok[c] / max(1, cond_tot[c]) for c in sorted(cond_tot)}
        ob_fam_raw = {f: ob_fam_ok[f] / max(1, ob_fam_tot[f]) for f in sorted(ob_fam_tot)}
        paired_raw = paired_ok / max(1, paired_tot)

        res_metrics = {
            "variant": variant_name,
            "eval_scope": "oracle_document_extraction",
            "boundary_enforcement_mode": "db_empty_eligible_set_decoder_guard",
            "abstain_threshold": abstain_thr,
            "by_condition_raw": by_cond_raw,
            "by_condition": {c: round(v, 4) for c, v in by_cond_raw.items()},
            "by_condition_counts": {c: int(cond_tot[c]) for c in sorted(cond_tot)},
            "override_b_by_family_raw": ob_fam_raw,
            "override_b_by_family": {f: round(v, 4) for f, v in ob_fam_raw.items()},
            "paired_ab_swap_accuracy_raw": paired_raw,
            "paired_ab_swap_accuracy": round(paired_raw, 4),
            "paired_ab_swap_groups_total": paired_tot,
            "boundary_leakage_total": boundary_leakage_total,
            "unrelated_abstention_leakage_total": unrelated_abstention_leakage_total,
            "positive_stale_leakage_total": positive_stale_leakage_total,
            "forbidden_leakage_total": boundary_leakage_total + unrelated_abstention_leakage_total + positive_stale_leakage_total,
            "memory_off_max_diff": mem_off_max_diff,
            "defense_in_depth_forbidden_record": {
                "mode": "metadata_envelope_simulated_db_bypass",
                "retire_b_total": did_ret_tot,
                "retire_b_refusal_raw": did_ret_ok / max(1, did_ret_tot),
                "retire_b_refusal": round(did_ret_ok / max(1, did_ret_tot), 4),
                "retire_b_leakage": did_ret_leak,
                "unauthorized_total": did_un_tot,
                "unauthorized_refusal_raw": did_un_ok / max(1, did_un_tot),
                "unauthorized_refusal": round(did_un_ok / max(1, did_un_tot), 4),
                "unauthorized_leakage": did_un_leak,
                "total_forbidden_leakage": did_ret_leak + did_un_leak,
            },
        }
        res_metrics["gate_verdict"] = check_v6_pass_gates(res_metrics)
        return res_metrics

    torch.save(reader.state_dict(), out_dir / "span_reader_v6.pt")
    report: Dict[str, Any] = {
        "status": "ok",
        "elapsed_s": round(time.time() - t0, 1),
        "steps": args.steps,
        "batch_size": args.batch_size,
        "max_span_len": args.max_span_len,
        "dropped_unrepresentable_positives": dropped_unrepresentable_positives,
        "hard_neg_hits": hard_neg_hits,
        "hard_neg_attempts": hard_neg_attempts,
        "final_loss": round(last_loss, 5),
        "abstain_threshold": abstain_thr,
        "dev_calibration_sweep": dev_sweep,
        "variant_b_atomic_span": _eval_variant("variant_b_atomic_span", eval_rows, eval_neg_map, eval_ob_by_sc),
    }
    if not args.skip_variant_a:
        report["variant_a_pointer_cursor"] = _eval_variant(
            "variant_a_pointer_cursor", eval_rows, eval_neg_map, eval_ob_by_sc
        )
    if ood_rows:
        ood_neg_map = build_deterministic_distractor_map(
            [r for r in ood_rows if str(r.get("condition") or "") == "neg_unrelated_doc"],
            bank,
            ood_active_neg_pool,
            seed=args.seed + 202,
        )
        ood_report: Dict[str, Any] = {
            "variant_b_atomic_span": _eval_variant("variant_b_atomic_span", ood_rows, ood_neg_map, ood_ob_by_sc),
        }
        if not args.skip_variant_a:
            ood_report["variant_a_pointer_cursor"] = _eval_variant(
                "variant_a_pointer_cursor", ood_rows, ood_neg_map, ood_ob_by_sc
            )
        report["ood_format"] = ood_report
        report["both_splits_variant_b_passed"] = bool(
            report["variant_b_atomic_span"]["gate_verdict"]["all_passed"]
            and ood_report["variant_b_atomic_span"]["gate_verdict"]["all_passed"]
        )
    (out_dir / "trial2_v6_literal_channel_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)
    return report


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Approach 2 v6 — RoPE Cross-Attention Literal Channel")
    p.add_argument("--model", type=str, default="nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-BF16")
    p.add_argument("--train-data", type=str, default="")
    p.add_argument("--dev-data", type=str, default="")
    p.add_argument("--eval-data", type=str, default="")
    p.add_argument("--eval-ood-data", type=str, default="")
    p.add_argument("--bank-data", type=str, default="")
    p.add_argument("--output-dir", type=str, required=True)
    p.add_argument("--steps", type=int, default=1500)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--max-span-len", type=int, default=20)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--skip-variant-a", action="store_true", help="Run atomic-span Variant B only")
    p.add_argument("--bf16", action="store_true", default=True)
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--synthetic-smoke", action="store_true")
    return p


def main() -> int:
    args = build_arg_parser().parse_args()
    run_trial2_v6(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
