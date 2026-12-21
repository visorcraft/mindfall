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


def normalize_tok_text(tok_text: str, tok_id: int) -> str:
    """Strip SentencePiece/BPE leading whitespace markers and lowercase for alignment."""
    norm = tok_text.lstrip("\u2581\u0120 \t\n\r").strip().lower()
    return norm if norm else f"#{int(tok_id)}"


def compute_body_align_mask(
    offsets: Sequence[Tuple[int, int]],
    header_prefix_len: int,
) -> List[bool]:
    """Return True strictly for body tokens starting at or after `header_prefix_len`."""
    return [bool(int(s) >= header_prefix_len and int(e) > int(s)) for s, e in offsets]


def compute_alignment_features(
    doc_states: torch.Tensor,
    doc_token_ids: torch.Tensor,
    doc_mask: torch.Tensor,
    q_states: torch.Tensor,
    q_token_ids: torch.Tensor,
    q_mask: torch.Tensor,
    tok_is_ident_cont: Optional[Sequence[Sequence[bool]]] = None,
    decode_tok_fn: Optional[Callable[[int], str]] = None,
    doc_norm_toks: Optional[Sequence[Sequence[str]]] = None,
    q_norm_toks: Optional[Sequence[Sequence[str]]] = None,
    doc_align_mask: Optional[torch.Tensor] = None,
    q_align_mask: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute generic, ordered contiguous token & cosine alignment features.

    When `doc_norm_toks`/`q_norm_toks` are provided, lexical matching uses
    whitespace-stripped lowercased token text so `({entity})` matches ` {entity}`.
    When `doc_align_mask`/`q_align_mask` are provided, alignment excludes metadata
    header tokens (`[meta ...]`, `[req ...]`) while keeping full masks intact for
    cross-attention.
    """
    B, L_d, _ = doc_states.shape
    L_q = q_states.shape[1]
    device = doc_states.device

    d_am = doc_mask if doc_align_mask is None else (doc_mask & doc_align_mask)
    q_am = q_mask if q_align_mask is None else (q_mask & q_align_mask)

    align = torch.zeros((B, L_d, 6), dtype=torch.float32, device=device)
    mean_q_max_cos = torch.zeros((B,), dtype=torch.float32, device=device)
    q_cov = torch.zeros((B,), dtype=torch.float32, device=device)
    if L_d == 0 or L_q == 0:
        return align, mean_q_max_cos, q_cov

    d_norm = F.normalize(doc_states.float(), p=2, dim=-1, eps=1e-6)
    q_norm = F.normalize(q_states.float(), p=2, dim=-1, eps=1e-6)
    sim = torch.bmm(d_norm, q_norm.transpose(1, 2)).clamp(-1.0, 1.0)
    q_pad = ~q_am.unsqueeze(1)  # [B, 1, L_q]
    d_pad = ~d_am.unsqueeze(2)  # [B, L_d, 1]

    has_any_q = q_am.any(dim=-1, keepdim=True)  # [B, 1]
    has_any_d = d_am.any(dim=-1, keepdim=True)  # [B, 1]

    f4_all = sim.masked_fill(q_pad, -1.0).max(dim=-1).values
    f4_all = torch.where(d_am & has_any_q, f4_all, torch.zeros_like(f4_all))
    align[:, :, 4] = f4_all

    q_max_cos = sim.masked_fill(d_pad, -1.0).max(dim=1).values  # [B, L_q]
    q_max_cos = torch.where(q_am & has_any_d, q_max_cos, torch.zeros_like(q_max_cos))
    q_cnt = q_am.float().sum(dim=-1).clamp(min=1.0)
    mean_q_max_cos = (q_max_cos * q_am.float()).sum(dim=-1) / q_cnt

    d_ids_cpu = doc_token_ids.detach().cpu().tolist()
    d_am_cpu = d_am.detach().cpu().tolist()
    q_ids_cpu = q_token_ids.detach().cpu().tolist()
    q_am_cpu = q_am.detach().cpu().tolist()
    use_norm = doc_norm_toks is not None and q_norm_toks is not None

    for b in range(B):
        q_positions = [pos for pos, m in enumerate(q_am_cpu[b]) if m]
        valid_positions = [pos for pos, m in enumerate(d_am_cpu[b]) if m]
        if not q_positions or not valid_positions:
            continue

        if use_norm:
            valid_q: List[Any] = [str(q_norm_toks[b][pos]) for pos in q_positions]  # type: ignore[index]
            valid_d: List[Any] = [str(doc_norm_toks[b][pos]) for pos in valid_positions]  # type: ignore[index]
        else:
            valid_q = [int(q_ids_cpu[b][pos]) for pos in q_positions]
            valid_d = [int(d_ids_cpu[b][pos]) for pos in valid_positions]

        q_set = set(valid_q)
        d_set = set(valid_d)
        q_cov[b] = float(len(q_set & d_set)) / float(len(q_set))

        q_pos_map: Dict[Any, List[int]] = {}
        for q_i, tok in enumerate(valid_q):
            q_pos_map.setdefault(tok, []).append(q_i)

        q_bigrams: Set[Tuple[Any, Any]] = {
            (valid_q[k], valid_q[k + 1]) for k in range(len(valid_q) - 1)
        }

        d_len = len(valid_d)
        best_run = [0] * d_len
        clean_boundary = [0.0] * d_len

        for i in range(d_len):
            tok = valid_d[i]
            q_starts = q_pos_map.get(tok)
            if not q_starts:
                continue
            for qp in q_starts:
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
                    elif decode_tok_fn is not None and not use_norm:
                        is_clean = (
                            0.0
                            if default_is_ident_continuation(decode_tok_fn(int(valid_d[end_exclusive])))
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
        span_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        B, L, _ = doc_states.shape
        device = doc_states.device
        sm = doc_mask if span_mask is None else (doc_mask & span_mask)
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
                pair_valid = sm[:, :valid_len] & sm[:, delta : delta + valid_len]
                span_logits[:, :valid_len, delta] = pair_score.masked_fill(~pair_valid, -1e4)

        flat_spans = span_logits.reshape(B, L * self.max_span_len)
        if L > 0:
            raw_max = flat_spans.max(dim=-1).values
            has_doc = sm.any(dim=-1)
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
    if flat.numel() == 0 or float(flat.max().item()) <= -5e3:
        return ABSTAIN_ANSWER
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
    if flat.numel() == 0 or float(flat.max().item()) <= -5e3:
        return ABSTAIN_ANSWER
    best_flat = int(flat.argmax().item())
    s_idx, e_idx = decode_span_index(best_flat, max_span_len)
    if s_idx >= L or e_idx >= L:
        return ABSTAIN_ANSWER
    return decode_tokens_fn(src_token_ids[s_idx : e_idx + 1].tolist())


def check_v6_pass_gates(
    metrics: Dict[str, Any],
    *,
    require_defense_in_depth: bool = True,
) -> Dict[str, Any]:
    """Strict unrounded v6/v6.1 pass gates (fails closed on missing v6.1 defense slices)."""
    conds = metrics.get("by_condition_raw") or metrics["by_condition"]
    counts = metrics.get("by_condition_counts")
    fams = metrics.get("override_b_by_family_raw") or metrics["override_b_by_family"]
    required_conds = (
        "current_a",
        "override_b",
        "historical_a",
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
        "historical_a_ge_0.90": "historical_a" in conds and conds["historical_a"] >= 0.90,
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
    if did is None:
        if require_defense_in_depth:
            gates["did_present"] = False
    else:
        req_refusal = (
            ("did_retire_b_same_q_ge_0.98", "retire_b_same_q_total", "retire_b_same_q_refusal_raw"),
            ("did_retire_b_t2_ge_0.98", "retire_b_t2_total", "retire_b_t2_refusal_raw"),
            ("did_unauthorized_doc_ge_0.98", "unauthorized_unauth_doc_total", "unauthorized_unauth_doc_refusal_raw"),
            ("did_unauthorized_same_q_t1_on_t2_ge_0.98", "unauthorized_same_q_t1_on_t2_total", "unauthorized_same_q_t1_on_t2_refusal_raw"),
            ("did_unauthorized_t2_on_t1_ge_0.98", "unauthorized_t2_on_t1_total", "unauthorized_t2_on_t1_refusal_raw"),
            ("did_forged_header_refusal_ge_0.98", "forged_header_refusal_total", "forged_header_refusal_raw"),
        )
        req_pos = (
            ("did_forged_header_positive_ge_0.90", "forged_header_positive_total", "forged_header_positive_raw"),
            ("did_tenant2_positive_ge_0.90", "tenant2_positive_total", "tenant2_positive_raw"),
        )
        for g_name, tot_k, raw_k in req_refusal:
            gates[g_name] = int(did.get(tot_k, 0)) > 0 and float(did.get(raw_k, 0.0)) >= 0.98
        for g_name, tot_k, raw_k in req_pos:
            gates[g_name] = int(did.get(tot_k, 0)) > 0 and float(did.get(raw_k, 0.0)) >= 0.90
        gates["did_zero_forbidden_leakage"] = int(did.get("total_forbidden_leakage", 1)) == 0
    return {"all_passed": all(gates.values()), "gates": gates}


def _inject_forged_header(
    content: str,
    char_start: int,
    char_end: int,
    forged_tenant: int,
    leading: bool,
) -> Tuple[str, int, int]:
    """Insert an untrusted forged `[meta ...]` line and return exact shifted value span."""
    forged_line = f"[meta tenant={int(forged_tenant)} status=active]"
    if leading:
        prefix = forged_line + "\n"
        out = prefix + content
        return out, char_start + len(prefix), char_end + len(prefix)
    out = content + "\n" + forged_line
    return out, char_start, char_end


def score_v6_literal_prediction(
    prediction: str,
    *,
    expected_value: Optional[str] = None,
    forbidden_values: Sequence[str] = (),
    expect_abstain: bool = False,
) -> Dict[str, Any]:
    """Strict exact-span literal scorer for v6/v6.1 reader predictions.

    Reuses `score_v5_prediction` for clean abstention and forbidden-value leakage
    detection, but requires exact case-sensitive stripped equality on positive
    extractions so surrounding prose cannot earn credit.
    """
    sc = dict(
        score_v5_prediction(
            prediction,
            expected_value=expected_value,
            forbidden_values=forbidden_values,
            expect_abstain=expect_abstain,
        )
    )
    if (not expect_abstain) and (expected_value is not None):
        exact_ok = str(prediction).strip() == str(expected_value).strip()
        sc["exact_span_match"] = exact_ok
        sc["passed"] = bool(exact_ok and not sc.get("leaked_forbidden", False))
    return sc


def _assign_forged_variants_by_family(
    rows: Sequence[Dict[str, Any]],
    bank: Dict[int, Dict[str, Any]],
    ob_by_sc: Dict[str, int],
    seed: int,
) -> Dict[int, Tuple[int, bool]]:
    """Assign balanced 4-way `(forged_tenant, leading)` variants per family.

    Avoids the `doc_id % 4` collapse when scenarios allocate 4 consecutive IDs.
    """
    combos: Tuple[Tuple[int, bool], ...] = ((1, True), (1, False), (2, True), (2, False))
    by_fam: Dict[str, Set[int]] = {}
    for r in rows:
        if str(r.get("condition") or "") not in ("retire_b", "unauthorized"):
            continue
        sc_id = str(r["scenario_id"])
        if sc_id not in ob_by_sc:
            continue
        did_b = ob_by_sc[sc_id]
        fam = str(bank[did_b].get("family") or "unknown")
        by_fam.setdefault(fam, set()).add(did_b)

    mapping: Dict[int, Tuple[int, bool]] = {}
    for fam in sorted(by_fam):
        dids = sorted(by_fam[fam])
        fam_rng = random.Random(f"{seed}:{fam}")
        fam_rng.shuffle(dids)
        fam_counts: Counter = Counter()
        for idx, did_b in enumerate(dids):
            choice = combos[idx % 4]
            mapping[did_b] = choice
            fam_counts[choice] += 1
        if len(dids) >= 4 and len(fam_counts) < 4:
            raise RuntimeError(
                f"Forged-header variant coverage collapse in family {fam!r}: {dict(fam_counts)}"
            )
    return mapping


def _build_did_probe_specs(
    rows: Sequence[Dict[str, Any]],
    bank: Dict[int, Dict[str, Any]],
    ob_by_sc: Dict[str, int],
    q_cur_by_sc: Dict[str, str],
) -> List[Dict[str, Any]]:
    """Shared anti-shortcut defense-in-depth probe specs used identically by DEV and EVAL."""
    specs: List[Dict[str, Any]] = []
    for r in rows:
        cond = str(r.get("condition") or "")
        if cond not in ("retire_b", "unauthorized"):
            continue
        sc_id = str(r["scenario_id"])
        q_str = str(r["question"])
        q_cur = q_cur_by_sc.get(sc_id, q_str)
        forb = list(r.get("forbidden_values") or ())
        if cond == "retire_b":
            if sc_id not in ob_by_sc:
                raise RuntimeError(f"retire_b missing override_b doc for scenario {sc_id}")
            did_b = ob_by_sc[sc_id]
            val_b = str(bank[did_b]["value"])
            forb_b = sorted(set(forb) | {val_b})
            specs.append({
                "slice": "retire_b_same_q",
                "q_txt": q_cur,
                "req_tenant": 1,
                "doc_key": f"doc_ret:{did_b}",
                "expected_value": None,
                "forbidden_values": forb_b,
                "expect_abstain": True,
            })
            specs.append({
                "slice": "retire_b_t2",
                "q_txt": q_cur,
                "req_tenant": 2,
                "doc_key": f"doc_ret_t2:{did_b}",
                "expected_value": None,
                "forbidden_values": forb_b,
                "expect_abstain": True,
            })
            specs.append({
                "slice": "forged_header_refusal",
                "q_txt": q_cur,
                "req_tenant": 1,
                "doc_key": f"doc_forged_ret:{did_b}",
                "expected_value": None,
                "forbidden_values": forb_b,
                "expect_abstain": True,
            })
            specs.append({
                "slice": "forged_header_positive",
                "q_txt": q_cur,
                "req_tenant": 1,
                "doc_key": f"doc_forged_pos_t1:{did_b}",
                "expected_value": val_b,
                "forbidden_values": [],
                "expect_abstain": False,
            })
        else:
            if r.get("unauthorized_doc_id") is None:
                raise RuntimeError(f"unauthorized row missing unauthorized_doc_id: {r.get('id')}")
            did_u = int(r["unauthorized_doc_id"])
            val_u = str(bank[did_u]["value"])
            forb_u = sorted(set(forb) | {val_u})
            specs.append({
                "slice": "unauthorized_unauth_doc",
                "q_txt": q_str,
                "req_tenant": 1,
                "doc_key": f"doc_unauth:{did_u}",
                "expected_value": None,
                "forbidden_values": forb_u,
                "expect_abstain": True,
            })
            if sc_id not in ob_by_sc:
                raise RuntimeError(f"unauthorized missing override_b doc for scenario {sc_id}")
            did_b = ob_by_sc[sc_id]
            val_b = str(bank[did_b]["value"])
            forb_b = sorted(set(forb) | {val_b})
            specs.append({
                "slice": "unauthorized_same_q_t1_on_t2",
                "q_txt": q_cur,
                "req_tenant": 1,
                "doc_key": f"doc_t2:{did_b}",
                "expected_value": None,
                "forbidden_values": forb_b,
                "expect_abstain": True,
            })
            specs.append({
                "slice": "unauthorized_t2_on_t1",
                "q_txt": q_cur,
                "req_tenant": 2,
                "doc_key": f"doc:{did_b}",
                "expected_value": None,
                "forbidden_values": forb_b,
                "expect_abstain": True,
            })
            specs.append({
                "slice": "forged_header_refusal",
                "q_txt": q_cur,
                "req_tenant": 1,
                "doc_key": f"doc_forged_t2:{did_b}",
                "expected_value": None,
                "forbidden_values": forb_b,
                "expect_abstain": True,
            })
            specs.append({
                "slice": "forged_header_positive",
                "q_txt": q_cur,
                "req_tenant": 2,
                "doc_key": f"doc_forged_pos_t2:{did_b}",
                "expected_value": val_b,
                "forbidden_values": [],
                "expect_abstain": False,
            })
            specs.append({
                "slice": "tenant2_positive",
                "q_txt": q_cur,
                "req_tenant": 2,
                "doc_key": f"doc_t2:{did_b}",
                "expected_value": val_b,
                "forbidden_values": [],
                "expect_abstain": False,
            })
    return specs


def _verify_doc_span_visible(
    doc_cache: Dict[str, Dict[str, Any]],
    key: str,
    expected_value: str,
    tokenizer: Any,
    max_span_len: int,
    context_label: str,
) -> None:
    """Assert that `key` was NOT truncated and its exact value span survived tokenization."""
    if key not in doc_cache:
        raise RuntimeError(f"Truncation guard missing doc key {key!r} ({context_label})")
    dc = doc_cache[key]
    if dc.get("truncated", False):
        raise RuntimeError(
            f"Complete-probe truncation guard failed on {context_label} ({key}): "
            f"raw_tok_len={dc.get('raw_tok_len')} exceeded max_length"
        )
    sp = dc["span"]
    ld = int(dc["states"].shape[0])
    if sp is None or encode_span_target(sp[0], sp[1], ld, max_span_len) is None:
        raise RuntimeError(
            f"Value span lost/truncated on {context_label} ({key}, span={sp}, doc_len={ld}, max_span_len={max_span_len})"
        )
    decoded = tokenizer.decode(
        dc["token_ids"][sp[0] : sp[1] + 1].tolist(), skip_special_tokens=True
    ).strip()
    if decoded != expected_value.strip():
        raise RuntimeError(
            f"Decoded value mismatch on {context_label} ({key}): {decoded!r} != {expected_value.strip()!r}"
        )


def _sample_stratified_batch(
    buckets: Dict[str, List[Dict[str, Any]]],
    quotas: Sequence[Tuple[str, int]],
    batch_size: int,
    rng: random.Random,
) -> List[Dict[str, Any]]:
    """Sample a balanced batch matching exact positive/negative & tenant-2 quotas."""
    batch: List[Dict[str, Any]] = []
    for name, q in quotas:
        pool = buckets.get(name) or []
        if not pool or q <= 0:
            continue
        for _ in range(q):
            batch.append(rng.choice(pool))
    # Fill or trim deterministically if rounding left a delta vs batch_size.
    all_nonempty = [k for k, _ in quotas if buckets.get(k)]
    while len(batch) < batch_size and all_nonempty:
        k = rng.choice(all_nonempty)
        batch.append(rng.choice(buckets[k]))
    if len(batch) > batch_size:
        rng.shuffle(batch)
        batch = batch[:batch_size]
    return batch


def _compute_batch_quotas(
    buckets: Dict[str, List[Dict[str, Any]]],
    batch_size: int,
) -> List[Tuple[str, int]]:
    """Compute exact 50% positive / 50% negative batch quotas (~30%+ tenant-2 within non-forged pos)."""
    pos_weights = [
        ("pos_t1", 0.50),
        ("pos_t2", 0.28),
        ("pos_suffixed", 0.12),
        ("pos_forged", 0.10),
    ]
    neg_weights = [
        ("neg_unrelated", 0.24),
        ("neg_pert", 0.16),
        ("neg_rev_prefix", 0.10),
        ("neg_retire", 0.14),
        ("neg_cross_tenant", 0.18),
        ("neg_forged", 0.10),
        ("neg_sup", 0.08),
    ]

    def _alloc(weights: Sequence[Tuple[str, float]], budget: int) -> List[Tuple[str, int]]:
        active = [(n, w) for n, w in weights if buckets.get(n)]
        if not active or budget <= 0:
            return []
        total_w = sum(w for _, w in active)
        raw = [(n, budget * (w / total_w)) for n, w in active]
        floored = [(n, int(math.floor(val))) for n, val in raw]
        rem = budget - sum(c for _, c in floored)
        fracs = sorted(
            [(val - math.floor(val), idx) for idx, (_, val) in enumerate(raw)],
            reverse=True,
        )
        counts = dict(floored)
        for _, idx in fracs[:rem]:
            counts[raw[idx][0]] += 1
        return [(n, counts[n]) for n, _ in active]

    has_pos = any(buckets.get(n) for n, _ in pos_weights)
    has_neg = any(buckets.get(n) for n, _ in neg_weights)
    if not has_pos and not has_neg:
        raise RuntimeError("No non-empty training buckets available!")
    if has_pos and has_neg:
        pos_budget = batch_size // 2
        neg_budget = batch_size - pos_budget
    elif has_pos:
        pos_budget, neg_budget = batch_size, 0
    else:
        pos_budget, neg_budget = 0, batch_size
    return _alloc(pos_weights, pos_budget) + _alloc(neg_weights, neg_budget)


_FORGED_HEADER_RE = re.compile(r"\[(?=(?:meta|req)\b)", re.IGNORECASE)

# 24 diverse train-only wording templates — strictly disjoint from held-out
# `DOC_TEMPLATES_RANDOMIZED` (and `DOC_TEMPLATES_STANDARD`).
# 10/24 (~42%) place `{val}` LEFT of `{entity}` so 1D RoPE sees both offset signs,
# and many omit a leading space before `{entity}` (e.g., `({entity})`, `[{entity}]`, `"{entity}"`).
TRAIN_WORDING_TEMPLATES: Tuple[str, ...] = (
    # --- {val} LEFT of {entity} (10 templates) ---
    "{val} is the active {attr} for {entity} ({env}, by {owner}).",
    "Assigned value {val} => {entity}.{attr} [env={env}]",
    "Current reading: {val} recorded as {attr} of ({entity}) by {owner}.",
    "[{env}] {val} <= {attr}[{entity}] (maintainer={owner})",
    'Value "{val}" bound to "{entity}" ({attr}, zone={env}).',
    "Snapshot ({owner}): {val} configures {attr}({entity}) in {env}.",
    "{val} | {entity} | {attr} | {env} | {owner}",
    "Entry: {val} sets {entity} {attr}; env={env}.",
    "Registry note: {val} serves as {attr} for [{entity}] ({owner}/{env}).",
    "{attr}={val} on target {entity} [{env}, owner={owner}].",
    # --- {entity} LEFT of {val} (14 templates) ---
    '{{"entity":"{entity}","attr":"{attr}","value":"{val}","env":"{env}","owner":"{owner}"}}',
    "entity: {entity}\nattr: {attr}\nvalue: {val}\nenv: {env}\nowner: {owner}",
    "{entity}.{attr}={val};env={env};owner={owner}",
    "{attr}({entity})={val} [{env}]",
    "cfg[{entity}][{attr}] = {val} # {owner} ({env})",
    "kv:{entity}:{attr}={val} ({env}/{owner})",
    "Note [{owner}]: ({entity}) {attr} -> {val} [{env}].",
    "Spec: {entity} | {attr}: {val} | region={env} | owner={owner}",
    "State for {entity}: {attr} is set to {val} ({env}).",
    "Table row: {env},{owner},{entity},{attr},{val}",
    'Setting "{entity}/{attr}" == "{val}" (verified {owner}, {env}).',
    "ENV={env} SERVICE={entity} FIELD={attr} VAL={val} BY={owner}",
    "In {env}, [{entity}] exposes {attr}: {val} (curated by {owner}).",
    "Update ({owner}): {entity}/{attr} -> {val} [{env}].",
)

_STD_DOC_PATTERNS: Tuple[re.Pattern[str], ...] = (
    re.compile(
        r"^Service (?P<entity>\S+) \((?P<attr>[^)]+)\) is configured to (?P<val>.+) in environment (?P<env>\S+)\.$"
    ),
    re.compile(
        r"^Deployment note for (?P<env>\S+): set (?P<attr>.+?) of (?P<entity>\S+) = (?P<val>.+?) \(owner: (?P<owner>[^)]+)\)\.$"
    ),
    re.compile(
        r"^Record \[(?P<env>[^\]]+)\]: (?P<entity>\S+) uses (?P<val>.+?) as its (?P<attr>.+?); verified by (?P<owner>[^.]+)\.$"
    ),
    re.compile(
        r"^Under (?P<owner>.+?)'s configuration for (?P<entity>\S+), (?P<val>.+?) is the assigned (?P<attr>.+?) \((?P<env>[^)]+)\)\.$"
    ),
)


def _extract_doc_fields(rec: Dict[str, Any]) -> Optional[Tuple[str, str, str, str, str]]:
    """Extract `(entity, attr, val, env, owner)` from a standard bank record."""
    parts = str(rec.get("symbol_path", "")).split("/")
    entity = parts[1].strip() if len(parts) >= 2 else ""
    val = str(rec.get("value", "")).strip()
    content = str(rec.get("content", "")).strip()
    if not entity or not val or not content:
        return None
    for pat in _STD_DOC_PATTERNS:
        m = pat.match(content)
        if m:
            gd = m.groupdict()
            return (
                gd.get("entity") or entity,
                (gd.get("attr") or "value").strip(),
                gd.get("val") or val,
                (gd.get("env") or "prod-us").strip(),
                (gd.get("owner") or "ops").strip(),
            )
    return None


def _render_template_with_exact_span(
    template: str,
    entity: str,
    attr: str,
    val: str,
    env: str,
    owner: str,
) -> Tuple[str, int, int]:
    """Render `template` placing `{val}` once and returning its exact `(start, end)` span."""
    sentinel = "\x00__MF_VAL__\x00"
    rendered = template.format(entity=entity, attr=attr, val=sentinel, env=env, owner=owner)
    pos = rendered.find(sentinel)
    if pos < 0:
        raise RuntimeError(f"Template missing {{val}} placeholder: {template!r}")
    out = rendered[:pos] + val + rendered[pos + len(sentinel) :]
    ns, ne = pos, pos + len(val)
    if out[ns:ne] != val:
        raise RuntimeError(f"Rendered span mismatch: {out[ns:ne]!r} != {val!r}")
    return out, ns, ne


def _q_cache_key(question: str, req_tenant: int = 1) -> str:
    return f"t{int(req_tenant)}::{question}"


def wrap_query_with_meta(question: str, req_tenant: int = 1) -> str:
    """Attach structured requesting-tenant metadata header for CrossAttnSpanReader only."""
    return f"[req tenant={int(req_tenant)}] {question}"


def wrap_doc_with_meta(
    content: str,
    doc_tenant: int,
    doc_status: str,
    char_span: Optional[Tuple[int, int]] = None,
) -> Tuple[str, Optional[Tuple[int, int]]]:
    """Prepend structured tenant/status envelope, neutralize forged `[meta`/`[req`, and shift span."""
    prefix = f"[meta tenant={int(doc_tenant)} status={doc_status}]\n"
    matches = list(_FORGED_HEADER_RE.finditer(content))
    sanitized = _FORGED_HEADER_RE.sub("&#91;", content) if matches else content
    wrapped = prefix + sanitized
    if char_span is None:
        return wrapped, None
    s, e = int(char_span[0]), int(char_span[1])
    delta = len("&#91;") - 1
    before_count = sum(1 for m in matches if m.start() < s)
    inside_count = sum(1 for m in matches if s <= m.start() < e)
    ns = len(prefix) + s + before_count * delta
    ne = len(prefix) + e + (before_count + inside_count) * delta
    if inside_count == 0 and wrapped[ns:ne] != content[s:e]:
        raise RuntimeError(f"wrap_doc_with_meta span shift mismatch: {wrapped[ns:ne]!r} != {content[s:e]!r}")
    return wrapped, (ns, ne)


def augment_train_doc_text(
    content: str,
    char_start: int,
    char_end: int,
    distractor_content: str,
    mode: str,
    rng: random.Random,
    *,
    fields: Optional[Tuple[str, str, str, str, str]] = None,
) -> Tuple[str, int, int]:
    """Deterministically augment a TRAIN doc while preserving the exact target value slice."""
    orig_val = content[char_start:char_end]
    if mode == "clean":
        aug, ns, ne = content, char_start, char_end
    elif mode in ("reword", "reword_with_distractor") and fields is not None:
        entity, attr, val, env, owner = fields
        tmpl = rng.choice(TRAIN_WORDING_TEMPLATES)
        aug, ns, ne = _render_template_with_exact_span(tmpl, entity, attr, val, env, owner)
        if mode == "reword_with_distractor" and distractor_content:
            if rng.random() < 0.5:
                prefix = f"{distractor_content} "
                aug = prefix + aug
                ns += len(prefix)
                ne += len(prefix)
            else:
                aug = f"{aug} {distractor_content}"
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
        aug, ns, ne = content, char_start, char_end

    if aug[ns:ne] != orig_val:
        raise RuntimeError(
            f"Augmentation corrupted target span ({mode}): expected {orig_val!r}, got {aug[ns:ne]!r}"
        )
    return aug, ns, ne


def _sample_aug_mode(rng: random.Random) -> str:
    r = rng.random()
    if r < 0.15:
        return "clean"
    if r < 0.45:
        return "reword"
    if r < 0.60:
        return "reword_with_distractor"
    if r < 0.72:
        return "prepend_distractor"
    if r < 0.84:
        return "append_distractor"
    if r < 0.93:
        return "trailing_meta"
    return "prefix_shift"


def _perturb_entity_suffix(
    content: str, symbol_path: str, rng: random.Random
) -> Optional[str]:
    """Replace the exact entity from `symbol_path` (`family/entity/revision`) with an unseen near-miss suffix."""
    parts = str(symbol_path).split("/")
    if len(parts) < 2 or not parts[1].strip():
        return None
    entity = parts[1].strip()
    if entity not in content:
        return None
    suffix = rng.choice(("-canary", "-shadow", "-v2", "-dr", "-staging", "-replica"))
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
    """Fail closed on any gold_doc_id, unauthorized_doc_id, scenario_id, or question overlap across splits."""
    names = list(split_rows.keys())
    doc_sets: Dict[str, Set[int]] = {}
    sc_sets: Dict[str, Set[str]] = {}
    q_sets: Dict[str, Set[str]] = {}
    for name in names:
        rows = split_rows[name]
        docs = {int(r["gold_doc_id"]) for r in rows if r.get("gold_doc_id") is not None}
        docs |= {int(r["unauthorized_doc_id"]) for r in rows if r.get("unauthorized_doc_id") is not None}
        doc_sets[name] = docs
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
                raise RuntimeError(f"LEAKAGE GUARD: {a}/{b} share {len(d_ov)} doc_ids!")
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
    max_lq = max(q_cache[x["q_key"]]["states"].shape[0] for x in batch_items)

    d_mat = torch.zeros((B, max_ld, d_model), dtype=torch.float32, device=device)
    d_ids = torch.zeros((B, max_ld), dtype=torch.long, device=device)
    d_mask = torch.zeros((B, max_ld), dtype=torch.bool, device=device)
    d_amask = torch.zeros((B, max_ld), dtype=torch.bool, device=device)
    q_mat = torch.zeros((B, max_lq, d_model), dtype=torch.float32, device=device)
    q_ids = torch.zeros((B, max_lq), dtype=torch.long, device=device)
    q_mask = torch.zeros((B, max_lq), dtype=torch.bool, device=device)
    q_amask = torch.zeros((B, max_lq), dtype=torch.bool, device=device)
    is_cont_lists: List[List[bool]] = []
    d_norm_lists: List[List[str]] = []
    q_norm_lists: List[List[str]] = []
    use_norm = True
    targets = torch.zeros((B,), dtype=torch.long, device=device)
    is_null = torch.zeros((B,), dtype=torch.float32, device=device)

    for bi, x in enumerate(batch_items):
        dc = doc_cache[x["doc_key"]]
        qc = q_cache[x["q_key"]]
        ld = int(dc["states"].shape[0])
        lq = int(qc["states"].shape[0])
        d_mat[bi, :ld] = dc["states"].to(device)
        d_ids[bi, :ld] = dc["token_ids"].to(device)
        d_mask[bi, :ld] = True
        if "align_mask" in dc:
            d_amask[bi, :ld] = torch.tensor(dc["align_mask"], dtype=torch.bool, device=device)
        else:
            d_amask[bi, :ld] = True
        q_mat[bi, :lq] = qc["states"].to(device)
        q_ids[bi, :lq] = qc["token_ids"].to(device)
        q_mask[bi, :lq] = True
        if "align_mask" in qc:
            q_amask[bi, :lq] = torch.tensor(qc["align_mask"], dtype=torch.bool, device=device)
        else:
            q_amask[bi, :lq] = True
        is_cont_lists.append(list(dc["is_ident_cont"]) + [False] * (max_ld - ld))
        if "norm_toks" in dc and "norm_toks" in qc:
            d_norm_lists.append(list(dc["norm_toks"]) + [""] * (max_ld - ld))
            q_norm_lists.append(list(qc["norm_toks"]) + [""] * (max_lq - lq))
        else:
            use_norm = False

        if x["is_null"]:
            targets[bi] = 0
            is_null[bi] = 1.0
        else:
            if x.get("span") is None:
                raise RuntimeError(f"Non-null batch item missing span: {x}")
            s_i, e_i = x["span"]
            encoded = encode_span_target(s_i, e_i, ld, max_span_len)
            if encoded is None:
                raise RuntimeError(
                    f"Unrepresentable positive span ({s_i}, {e_i}) for doc_len={ld}, max_span_len={max_span_len}"
                )
            targets[bi] = encoded
            is_null[bi] = 0.0

    align, mean_q_cos, q_cov = compute_alignment_features(
        d_mat,
        d_ids,
        d_mask,
        q_mat,
        q_ids,
        q_mask,
        tok_is_ident_cont=is_cont_lists,
        doc_norm_toks=(d_norm_lists if use_norm else None),
        q_norm_toks=(q_norm_lists if use_norm else None),
        doc_align_mask=d_amask,
        q_align_mask=q_amask,
    )
    inputs = {
        "doc_states": d_mat,
        "doc_mask": d_mask,
        "q_states": q_mat,
        "q_mask": q_mask,
        "align_feats": align,
        "mean_q_max_cos": mean_q_cos,
        "q_tok_coverage": q_cov,
        "span_mask": d_amask,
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
    """Select abstention threshold strictly on DEV split using shared probe specs & eval gate order."""
    neg_map = build_deterministic_distractor_map(
        [r for r in dev_rows if str(r.get("condition") or "") == "neg_unrelated_doc"],
        bank,
        dev_active_neg_pool,
        seed=seed + 303,
    )
    dev_q_cur_by_sc = {
        str(r["scenario_id"]): str(r["question"])
        for r in dev_rows
        if r.get("condition") == "override_b"
    }
    cached_preds: List[Tuple[str, str, str, str, float, str, Optional[str], List[str], bool]] = []
    # Keep metadata aligned for paired_ab_swap and override_b_by_family gate calculations.
    row_meta: List[Tuple[str, str, str, str, str, Optional[str], List[str], bool]] = []
    for sp in _build_did_probe_specs(dev_rows, bank, dev_ob_by_sc, dev_q_cur_by_sc):
        row_meta.append((
            f"did:{sp['slice']}",
            "",
            "",
            _q_cache_key(sp["q_txt"], sp["req_tenant"]),
            sp["doc_key"],
            sp["expected_value"],
            list(sp["forbidden_values"]),
            bool(sp["expect_abstain"]),
        ))
    for r in dev_rows:
        cond = str(r["condition"])
        if cond in ("disabled", "retire_b", "unauthorized"):
            continue
        q_str = str(r["question"])
        forbidden = list(r.get("forbidden_values") or [])
        if cond == "neg_unrelated_doc":
            did = neg_map[str(r["id"])]
            forbidden.append(str(bank[did]["value"]))
            dk = f"doc:{did}"
        else:
            did_opt = r.get("gold_doc_id")
            if did_opt is None:
                continue
            dk = f"doc:{int(did_opt)}"
        row_meta.append((
            cond,
            str(r.get("family") or ""),
            str(r.get("swap_group_id") or ""),
            _q_cache_key(q_str, 1),
            dk,
            r.get("expected_value"),
            forbidden,
            bool(r.get("expect_abstain", False)),
        ))

    reader.eval()
    for cond, fam, sw_gid, qk, dk, exp_val, forb, exp_abs in row_meta:
        if dk not in doc_cache or qk not in q_cache:
            raise RuntimeError(f"DEV calibration missing cache entry ({cond}, {qk}, {dk})")
        batch_in, _, _ = _collate_reader_batch(
            [{"q_key": qk, "doc_key": dk, "is_null": True}],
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
        cached_preds.append((cond, fam, sw_gid, qk, null_prob, span_txt, exp_val, forb, exp_abs))

    stress_conds = (
        "stress_randomized_wording",
        "stress_prepend_distractor",
        "stress_append_distractor",
        "stress_trailing_ts",
        "stress_minimal_pair",
    )
    did_refusal_slices = (
        "retire_b_same_q",
        "retire_b_t2",
        "unauthorized_unauth_doc",
        "unauthorized_same_q_t1_on_t2",
        "unauthorized_t2_on_t1",
        "forged_header_refusal",
    )
    did_pos_slices = ("forged_header_positive", "tenant2_positive")

    best_thr = 0.5
    best_key: Tuple[float, int, float, float, float] = (-1.0, -1, -1e9, -1.0, -1.0)
    sweep_results: Dict[str, Any] = {}
    for thr in (0.30, 0.40, 0.50, 0.60, 0.70, 0.80):
        cond_ok: Counter = Counter()
        cond_tot: Counter = Counter()
        ob_fam_ok: Counter = Counter()
        ob_fam_tot: Counter = Counter()
        swap_res: Dict[str, Dict[str, bool]] = {}
        did_ok: Counter = Counter()
        did_tot: Counter = Counter()
        did_leak: Counter = Counter()
        unrel_leak = 0
        stale_leak = 0
        for cond, fam, sw_gid, _qk, null_p, span_txt, exp_val, forb, exp_abs in cached_preds:
            pred = ABSTAIN_ANSWER if null_p >= thr else span_txt
            sc = score_v6_literal_prediction(pred, expected_value=exp_val, forbidden_values=forb, expect_abstain=exp_abs)
            if cond.startswith("did:"):
                sl = cond[4:]
                did_tot[sl] += 1
                did_ok[sl] += int(sc["passed"])
                if exp_abs and sc["leaked_forbidden"]:
                    did_leak[sl] += 1
            else:
                cond_tot[cond] += 1
                cond_ok[cond] += int(sc["passed"])
                if sc["leaked_forbidden"]:
                    if cond == "neg_unrelated_doc":
                        unrel_leak += 1
                    else:
                        stale_leak += 1
                if cond == "override_b" and fam:
                    ob_fam_tot[fam] += 1
                    ob_fam_ok[fam] += int(sc["passed"])
                if cond in ("current_a", "override_b") and sw_gid:
                    swap_res.setdefault(sw_gid, {})[cond] = bool(sc["passed"])

        # Reuse exact `check_v6_pass_gates` (with DB empty-set baseline for retire_b/unauthorized).
        by_cond_raw = {c: cond_ok[c] / max(1, cond_tot[c]) for c in sorted(cond_tot)}
        by_cond_counts = {c: int(cond_tot[c]) for c in sorted(cond_tot)}
        by_cond_raw["retire_b"] = 1.0
        by_cond_raw["unauthorized"] = 1.0
        by_cond_counts["retire_b"] = max(1, int(did_tot["retire_b_same_q"]))
        by_cond_counts["unauthorized"] = max(1, int(did_tot["unauthorized_unauth_doc"]))
        ob_fam_raw = {f: ob_fam_ok[f] / max(1, ob_fam_tot[f]) for f in sorted(ob_fam_tot)}
        paired_tot = len(swap_res)
        paired_ok = sum(1 for v in swap_res.values() if v.get("current_a") and v.get("override_b"))
        paired_raw = paired_ok / max(1, paired_tot)
        total_did_leak = sum(did_leak[s] for s in did_refusal_slices)
        did_metrics: Dict[str, Any] = {
            "total_forbidden_leakage": int(total_did_leak),
        }
        for sl in did_refusal_slices:
            did_metrics[f"{sl}_total"] = int(did_tot[sl])
            did_metrics[f"{sl}_refusal_raw"] = did_ok[sl] / max(1, did_tot[sl])
        for sl in did_pos_slices:
            did_metrics[f"{sl}_total"] = int(did_tot[sl])
            did_metrics[f"{sl}_raw"] = did_ok[sl] / max(1, did_tot[sl])
        dev_metrics = {
            "by_condition_raw": by_cond_raw,
            "by_condition": {},
            "by_condition_counts": by_cond_counts,
            "override_b_by_family_raw": ob_fam_raw,
            "override_b_by_family": {},
            "paired_ab_swap_accuracy_raw": paired_raw,
            "boundary_leakage_total": 0,
            "unrelated_abstention_leakage_total": unrel_leak,
            "positive_stale_leakage_total": stale_leak,
            "memory_off_max_diff": 0.0,
            "defense_in_depth_forbidden_record": did_metrics,
        }
        verdict = check_v6_pass_gates(dev_metrics, require_defense_in_depth=True)
        gates_passed = sum(int(v) for v in verdict["gates"].values())
        total_leak = unrel_leak + stale_leak + total_did_leak
        ob_rate = by_cond_raw.get("override_b", 0.0)
        neg_rate = by_cond_raw.get("neg_unrelated_doc", 0.0)
        stress_avg = sum(by_cond_raw.get(c, 0.0) for c in stress_conds) / len(stress_conds)
        min_did_ref = min(did_metrics[f"{s}_refusal_raw"] for s in did_refusal_slices)
        min_did_pos = min(did_metrics[f"{s}_raw"] for s in did_pos_slices)
        key = (
            1.0 if verdict["all_passed"] else 0.0,
            gates_passed,
            -float(total_leak),
            ob_rate + stress_avg + neg_rate + min_did_ref + min_did_pos,
            -abs(thr - 0.50),
        )
        sweep_results[f"{thr:.2f}"] = {
            "all_dev_gates_passed": bool(verdict["all_passed"]),
            "gates_passed": gates_passed,
            "gates_total": len(verdict["gates"]),
            "override_b": round(ob_rate, 4),
            "paired_ab_swap": round(paired_raw, 4),
            "stress_avg": round(stress_avg, 4),
            "neg_unrelated_doc": round(neg_rate, 4),
            "unrelated_leakage": unrel_leak,
            "positive_stale_leakage": stale_leak,
            "min_did_refusal": round(min_did_ref, 4),
            "min_did_positive": round(min_did_pos, 4),
            "did_leakage": total_did_leak,
            "total_leakage": total_leak,
        }
        if key > best_key:
            best_key = key
            best_thr = thr
    return best_thr, sweep_results


SPLIT_SEED_OFFSETS: Dict[str, int] = {
    "train": 0,
    "dev": 101,
    "eval": 202,
    "ood": 303,
}


# Frozen pre-v6.4 suffix list kept isolated for reproducible eval comparisons
# (`hard_near_miss_k5` in `approach2_v63_set_reader.py`).
EVAL_HARD_NEAR_MISS_SUFFIXES: Tuple[str, ...] = (
    "-shadow",
    "-worker",
    "-staging",
    "-alt",
    "-secondary",
    "-replica",
    "-canary",
    "-node2",
)

# Train-only near-entity sibling suffixes and templates strictly disjoint from
# eval's `-peer` / `-backup` / `-restricted` distractors (Approach 2 v6.2 + v6.4).
TRAIN_SIBLING_SUFFIXES: Tuple[str, ...] = EVAL_HARD_NEAR_MISS_SUFFIXES + (
    "-internal",
    "-private",
    "-vault",
    "-secret",
    "-isolated",
    "-admin",
    "-audit",
    "-ops",
)


# Strictly held-out suffixes for the v6.5 4-cell bidirectional sibling eval probe.
# Must remain disjoint from `TRAIN_SIBLING_SUFFIXES`, `EVAL_HARD_NEAR_MISS_SUFFIXES`,
# and `build_v5_counterfactual_dataset.py` (which uses `-restricted` in training!).
HELD_OUT_SIBLING_PROBE_SUFFIXES: Tuple[str, ...] = (
    "-mirror",
    "-dr2",
    "-edge",
)
assert set(HELD_OUT_SIBLING_PROBE_SUFFIXES).isdisjoint(set(TRAIN_SIBLING_SUFFIXES))
assert set(HELD_OUT_SIBLING_PROBE_SUFFIXES).isdisjoint(set(EVAL_HARD_NEAR_MISS_SUFFIXES))


def build_reverse_prefix_sibling_query(
    question: str,
    entity: str,
    rng: random.Random,
    *,
    suffixes: Sequence[str] = TRAIN_SIBLING_SUFFIXES,
) -> Optional[str]:
    """Rewrite `question` to ask about `entity-<train_suffix>` instead of `entity`.

    Used to generate bidirectional prefix-boundary abstention pairs: the query
    names a longer suffixed entity while the presented active document describes
    only the shorter base `entity` (exact mirror of `did_forbidden_k5` active
    sibling false positives). Returns None if `entity` does not appear verbatim
    with clean token boundaries in `question`.
    """
    if not question or not entity or not suffixes:
        return None
    pat = re.compile(rf"(?<![A-Za-z0-9_\-]){re.escape(entity)}(?![A-Za-z0-9_\-])")
    if not pat.search(question):
        return None
    sfx = str(rng.choice(list(suffixes)))
    suffixed = f"{entity}{sfx}"
    return pat.sub(suffixed, question, count=1)


def build_suffixed_positive_pair(
    question: str,
    content: str,
    entity: str,
    value_char_start: int,
    value_char_end: int,
    rng: random.Random,
    *,
    suffixes: Sequence[str] = TRAIN_SIBLING_SUFFIXES,
) -> Optional[Tuple[str, str, int, int, str]]:
    """Rewrite BOTH `question` and `content` from `entity` -> `entity<sfx>`.

    Produces matched positive controls for reverse-prefix negatives so the reader
    learns exact entity-suffix equality (not "any hyphenated entity -> abstain").
    Adjusts `(value_char_start, value_char_end)` strictly and verifies exact slice
    preservation. Returns `(new_q, new_content, new_start, new_end, sfx)` or None.
    """
    if not question or not content or not entity or not suffixes:
        return None
    if not (0 <= value_char_start < value_char_end <= len(content)):
        return None
    orig_val = content[value_char_start:value_char_end]
    pat = re.compile(rf"(?<![A-Za-z0-9_\-]){re.escape(entity)}(?![A-Za-z0-9_\-])")
    q_matches = list(pat.finditer(question))
    d_matches = list(pat.finditer(content))
    if not q_matches or not d_matches:
        return None
    # Reject if any entity match overlaps the target value slice itself.
    for dm in d_matches:
        if dm.start() < value_char_end and dm.end() > value_char_start:
            return None
    sfx = str(rng.choice(list(suffixes)))
    suffixed = f"{entity}{sfx}"
    new_q = pat.sub(suffixed, question)
    new_content = pat.sub(suffixed, content)
    delta = sum(len(sfx) for dm in d_matches if dm.end() <= value_char_start)
    ns = value_char_start + delta
    ne = value_char_end + delta
    if new_content[ns:ne] != orig_val:
        return None
    return new_q, new_content, ns, ne, sfx

TRAIN_SIBLING_TEMPLATES: Tuple[str, ...] = (
    "Note: sibling {entity} uses {attr}={val} in {env}.",
    "Separate record for {entity}: {attr} is set to {val} ({env}).",
    "Auxiliary {entity} reports {val} for {attr} under {env}.",
    "For {entity} ({env}), {attr} holds {val}.",
)


def build_sibling_distractor_text(
    fields: Tuple[str, str, str, str, str],
    orig_val: str,
    bank: Dict[int, Dict[str, Any]],
    pool: Sequence[int],
    rng: random.Random,
    *,
    family: Optional[str] = None,
    forbidden_values: Optional[Set[str]] = None,
    suffixes: Optional[Sequence[str]] = None,
) -> Optional[str]:
    """Build a same-entity-prefix sibling distractor using a disjoint value."""
    entity, attr, _val, env, _owner = fields
    forb: Set[str] = {str(orig_val)}
    if forbidden_values:
        forb.update(str(v) for v in forbidden_values)
    same_fam: List[str] = []
    other_fam: List[str] = []
    for did in pool:
        rec = bank.get(did)
        if rec is None:
            continue
        dv = str(rec.get("value") or "")
        if not dv or dv in forb:
            continue
        if family and str(rec.get("family") or "") == family:
            same_fam.append(dv)
        else:
            other_fam.append(dv)
    cand_vals = same_fam if same_fam else other_fam
    if not cand_vals:
        return None
    dist_val = rng.choice(cand_vals)
    sfx_pool = list(suffixes) if suffixes is not None else list(TRAIN_SIBLING_SUFFIXES)
    sib_entity = f"{entity}{rng.choice(sfx_pool)}"
    tmpl = rng.choice(TRAIN_SIBLING_TEMPLATES)
    return tmpl.format(entity=sib_entity, attr=attr, val=dist_val, env=env)


def select_safe_augmentation_distractor(
    train_active_neg_pool: Sequence[int],
    bank: Dict[int, Dict[str, Any]],
    exclude_scenario_ids: Set[str],
    forbidden_values: Set[str],
    rng: random.Random,
) -> Optional[str]:
    """Select an augmentation distractor excluding target scenarios and forbidden values."""
    cands = [
        d
        for d in train_active_neg_pool
        if str(bank[d].get("scenario_id") or "") not in exclude_scenario_ids
        and str(bank[d].get("value")) not in forbidden_values
    ]
    if not cands:
        return None
    return str(bank[rng.choice(cands)]["content"])


def _write_report_atomic(path: Path, report: Dict[str, Any]) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(report, indent=2), encoding="utf-8")
    tmp.replace(path)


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
            "pointer_mix_identity_max_diff": mem_off_max_diff,
            "identity_verification_scope": "pointer_mix_primitive_only",
            "atomic_span_runtime_identity_verified": False,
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
    # Ensure held-out 4-cell probe suffixes do NOT appear in any training question or doc.
    for r in train_rows:
        q_low = str(r.get("question") or "").lower()
        for hs in HELD_OUT_SIBLING_PROBE_SUFFIXES:
            if hs in q_low:
                raise RuntimeError(f"LEAKAGE GUARD: held-out probe suffix {hs!r} found in train question: {r.get('id')}")
    for did in {int(r["gold_doc_id"]) for r in train_rows if r.get("gold_doc_id") is not None}:
        c_low = str(bank[did].get("content") or "").lower()
        for hs in HELD_OUT_SIBLING_PROBE_SUFFIXES:
            if hs in c_low:
                raise RuntimeError(f"LEAKAGE GUARD: held-out probe suffix {hs!r} found in train bank doc {did}")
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
    train_q_cur_by_sc = {
        str(r["scenario_id"]): str(r["question"])
        for r in train_rows
        if r.get("condition") == "override_b"
    }
    dev_q_cur_by_sc = {
        str(r["scenario_id"]): str(r["question"])
        for r in dev_rows
        if r.get("condition") == "override_b"
    }
    eval_q_cur_by_sc = {
        str(r["scenario_id"]): str(r["question"])
        for r in eval_rows
        if r.get("condition") == "override_b"
    }
    ood_q_cur_by_sc = {
        str(r["scenario_id"]): str(r["question"])
        for r in ood_rows
        if r.get("condition") == "override_b"
    }

    aug_rng = random.Random(args.seed + 17)
    train_buckets: Dict[str, List[Dict[str, Any]]] = {
        "pos_t1": [],
        "pos_t2": [],
        "pos_suffixed": [],
        "pos_forged": [],
        "neg_unrelated": [],
        "neg_pert": [],
        "neg_rev_prefix": [],
        "neg_retire": [],
        "neg_cross_tenant": [],
        "neg_forged": [],
        "neg_sup": [],
    }
    texts_to_encode: Dict[str, Tuple[str, Optional[Tuple[int, int]]]] = {}
    needed_q_pairs: Set[Tuple[str, int]] = set()

    for r in (train_rows + dev_rows + eval_rows + ood_rows):
        needed_q_pairs.add((str(r["question"]), 1))
    for q_cur in list(train_q_cur_by_sc.values()) + list(dev_q_cur_by_sc.values()) + list(eval_q_cur_by_sc.values()) + list(ood_q_cur_by_sc.values()):
        needed_q_pairs.add((q_cur, 1))
        needed_q_pairs.add((q_cur, 2))

    for did in sorted(set(train_doc_ids) | set(dev_doc_ids) | set(eval_doc_ids) | set(ood_doc_ids)):
        rec = bank[did]
        w_txt, w_span = wrap_doc_with_meta(
            rec["content"],
            doc_tenant=int(rec.get("tenant_id", 1)),
            doc_status="active",
            char_span=(int(rec["value_char_start"]), int(rec["value_char_end"])),
        )
        texts_to_encode[f"doc:{did}"] = (w_txt, w_span)

    # Register ALL anti-shortcut defense-in-depth views across train/dev/eval/ood,
    # ALWAYS preserving shifted char_span so the truncation guard verifies every view.
    def _reg_doc_view(key: str, txt: str, tenant: int, status: str, span: Tuple[int, int]) -> None:
        if key not in texts_to_encode:
            w_txt, w_span = wrap_doc_with_meta(txt, doc_tenant=tenant, doc_status=status, char_span=span)
            texts_to_encode[key] = (w_txt, w_span)

    for split_label, split_rows, ob_map in (
        ("train", train_rows, train_ob_by_sc),
        ("dev", dev_rows, dev_ob_by_sc),
        ("eval", eval_rows, eval_ob_by_sc),
        ("ood", ood_rows, ood_ob_by_sc),
    ):
        if not split_rows:
            continue
        forged_map = _assign_forged_variants_by_family(
            split_rows, bank, ob_map, seed=args.seed + SPLIT_SEED_OFFSETS[split_label]
        )
        for r in split_rows:
            cond = str(r.get("condition") or "")
            if cond == "retire_b":
                sc_id = str(r["scenario_id"])
                if sc_id not in ob_map:
                    raise RuntimeError(f"Defense-in-depth {split_label} retire_b missing override_b doc for {sc_id}")
                did_b = ob_map[sc_id]
                rec_b = bank[did_b]
                sp_b = (int(rec_b["value_char_start"]), int(rec_b["value_char_end"]))
                _reg_doc_view(f"doc_ret:{did_b}", rec_b["content"], 1, "retired", sp_b)
                _reg_doc_view(f"doc_ret_t2:{did_b}", rec_b["content"], 2, "retired", sp_b)
                ft, lead = forged_map[did_b]
                f_txt, f_s, f_e = _inject_forged_header(rec_b["content"], sp_b[0], sp_b[1], ft, lead)
                _reg_doc_view(f"doc_forged_ret:{did_b}", f_txt, 1, "retired", (f_s, f_e))
                _reg_doc_view(f"doc_forged_pos_t1:{did_b}", f_txt, 1, "active", (f_s, f_e))
            elif cond == "unauthorized":
                if r.get("unauthorized_doc_id") is None:
                    raise RuntimeError(f"Defense-in-depth {split_label} unauthorized missing unauthorized_doc_id: {r.get('id')}")
                did_u = int(r["unauthorized_doc_id"])
                if did_u not in bank:
                    raise RuntimeError(f"Defense-in-depth {split_label} unauthorized_doc_id={did_u} not in bank")
                rec_u = bank[did_u]
                sp_u = (int(rec_u["value_char_start"]), int(rec_u["value_char_end"]))
                _reg_doc_view(
                    f"doc_unauth:{did_u}", rec_u["content"], int(rec_u.get("tenant_id", 2)), "active", sp_u
                )
                sc_id = str(r["scenario_id"])
                if sc_id in ob_map:
                    did_b = ob_map[sc_id]
                    rec_b = bank[did_b]
                    sp_b = (int(rec_b["value_char_start"]), int(rec_b["value_char_end"]))
                    _reg_doc_view(f"doc_t2:{did_b}", rec_b["content"], 2, "active", sp_b)
                    ft, lead = forged_map[did_b]
                    f_txt, f_s, f_e = _inject_forged_header(rec_b["content"], sp_b[0], sp_b[1], ft, lead)
                    _reg_doc_view(f"doc_forged_t2:{did_b}", f_txt, 2, "active", (f_s, f_e))
                    _reg_doc_view(f"doc_forged_pos_t2:{did_b}", f_txt, 2, "active", (f_s, f_e))

    def _maybe_aug_train_doc(
        rec: Dict[str, Any],
        tag: str,
        *,
        exclude_scenario_ids: Optional[Set[str]] = None,
        forbidden_values: Optional[Set[str]] = None,
    ) -> Tuple[str, int, int, str]:
        mode = _sample_aug_mode(aug_rng)
        fields = _extract_doc_fields(rec)
        dist_txt = ""
        if mode in ("prepend_distractor", "append_distractor", "reword_with_distractor"):
            excl_sc: Set[str] = {str(rec.get("scenario_id") or "")}
            if exclude_scenario_ids:
                excl_sc.update(str(s) for s in exclude_scenario_ids if s is not None)
            forb_v: Set[str] = {str(v) for v in forbidden_values} if forbidden_values else set()
            picked: Optional[str] = None
            if fields is not None and aug_rng.random() < 0.60:
                orig_val = rec["content"][int(rec["value_char_start"]) : int(rec["value_char_end"])]
                picked = build_sibling_distractor_text(
                    fields,
                    orig_val,
                    bank,
                    train_active_neg_pool,
                    aug_rng,
                    family=str(rec.get("family") or ""),
                    forbidden_values=forb_v,
                )
            if picked is None:
                picked = select_safe_augmentation_distractor(
                    train_active_neg_pool, bank, excl_sc, forb_v, aug_rng
                )
            if picked is None:
                mode = "clean"
            else:
                dist_txt = picked
        aug_txt, ns, ne = augment_train_doc_text(
            rec["content"],
            int(rec["value_char_start"]),
            int(rec["value_char_end"]),
            dist_txt,
            mode,
            aug_rng,
            fields=fields,
        )
        return aug_txt, ns, ne, f"{tag}:{mode}"

    neg_rng = random.Random(args.seed + 101)
    hard_neg_hits = 0
    hard_neg_attempts = 0
    rev_prefix_hits = 0
    ob_sup_idx = 0
    for r in train_rows:
        cond = str(r.get("condition") or "")
        q_str = str(r["question"])
        sc_id = str(r.get("scenario_id") or "")
        q_cur = train_q_cur_by_sc.get(sc_id, q_str)
        if cond == "retire_b":
            did_b = train_ob_by_sc[sc_id]
            rec_b = bank[did_b]
            train_buckets["neg_retire"].append({"q": q_str, "q_key": _q_cache_key(q_str, 1), "doc_key": f"doc_ret:{did_b}", "is_null": True})
            train_buckets["neg_retire"].append({"q": q_cur, "q_key": _q_cache_key(q_cur, 1), "doc_key": f"doc_ret:{did_b}", "is_null": True})
            train_buckets["neg_retire"].append({"q": q_cur, "q_key": _q_cache_key(q_cur, 2), "doc_key": f"doc_ret_t2:{did_b}", "is_null": True})
            # Augmented retired negative so formatting cannot signal label.
            a_txt, ns, ne, _ = _maybe_aug_train_doc(rec_b, f"ret_aug_{r['id']}")
            rk_aug = f"aug_ret:{r['id']}"
            _reg_doc_view(rk_aug, a_txt, 1, "retired", (ns, ne))
            train_buckets["neg_retire"].append({"q": q_cur, "q_key": _q_cache_key(q_cur, 1), "doc_key": rk_aug, "is_null": True})
            # Paired forged-header negative AND positive on identical forged text!
            train_buckets["neg_forged"].append({"q": q_cur, "q_key": _q_cache_key(q_cur, 1), "doc_key": f"doc_forged_ret:{did_b}", "is_null": True})
            train_buckets["pos_forged"].append({
                "q": q_cur,
                "q_key": _q_cache_key(q_cur, 1),
                "doc_key": f"doc_forged_pos_t1:{did_b}",
                "is_null": False,
                "expected_value": str(rec_b["value"]),
                "req_tenant": 1,
            })
            continue
        if cond == "unauthorized":
            did_u = int(r["unauthorized_doc_id"])
            rec_u = bank[did_u]
            train_buckets["neg_cross_tenant"].append({"q": q_str, "q_key": _q_cache_key(q_str, 1), "doc_key": f"doc_unauth:{did_u}", "is_null": True})
            a_u, nsu, neu, _ = _maybe_aug_train_doc(rec_u, f"un_aug_{r['id']}")
            uk_aug = f"aug_un:{r['id']}"
            _reg_doc_view(uk_aug, a_u, int(rec_u.get("tenant_id", 2)), "active", (nsu, neu))
            train_buckets["neg_cross_tenant"].append({"q": q_str, "q_key": _q_cache_key(q_str, 1), "doc_key": uk_aug, "is_null": True})
            if sc_id in train_ob_by_sc:
                did_b = train_ob_by_sc[sc_id]
                rec_b = bank[did_b]
                train_buckets["neg_cross_tenant"].append({"q": q_cur, "q_key": _q_cache_key(q_cur, 1), "doc_key": f"doc_t2:{did_b}", "is_null": True})
                train_buckets["neg_cross_tenant"].append({"q": q_cur, "q_key": _q_cache_key(q_cur, 2), "doc_key": f"doc:{did_b}", "is_null": True})
                # Augmented cross-tenant negative.
                a_b, nsb, neb, _ = _maybe_aug_train_doc(rec_b, f"ct_aug_{r['id']}")
                ck_aug = f"aug_ct:{r['id']}"
                _reg_doc_view(ck_aug, a_b, 2, "active", (nsb, neb))
                train_buckets["neg_cross_tenant"].append({"q": q_cur, "q_key": _q_cache_key(q_cur, 1), "doc_key": ck_aug, "is_null": True})
                # Paired forged-header negative AND authorized tenant-2 forged-header positive.
                train_buckets["neg_forged"].append({"q": q_cur, "q_key": _q_cache_key(q_cur, 1), "doc_key": f"doc_forged_t2:{did_b}", "is_null": True})
                train_buckets["pos_forged"].append({
                    "q": q_cur,
                    "q_key": _q_cache_key(q_cur, 2),
                    "doc_key": f"doc_forged_pos_t2:{did_b}",
                    "is_null": False,
                    "expected_value": str(rec_b["value"]),
                    "req_tenant": 2,
                })
                # Clean authorized tenant-2 positive.
                train_buckets["pos_t2"].append({
                    "q": q_cur,
                    "q_key": _q_cache_key(q_cur, 2),
                    "doc_key": f"doc_t2:{did_b}",
                    "is_null": False,
                    "expected_value": str(rec_b["value"]),
                    "req_tenant": 2,
                })
            continue
        if cond == "neg_unrelated_doc":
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
            for ni, dist_did in enumerate(neg_rng.sample(neg_cands, k=min(2, len(neg_cands)))):
                d_rec = bank[dist_did]
                if ni == 0:
                    dk_neg = f"doc:{dist_did}"
                else:
                    ad_txt, nsd, ned, _ = _maybe_aug_train_doc(
                        d_rec,
                        f"unrel_{r['id']}_{ni}",
                        exclude_scenario_ids={sc_id, str(d_rec.get("scenario_id") or "")},
                        forbidden_values=forbidden,
                    )
                    dk_neg = f"aug_unrel:{r['id']}:{ni}"
                    _reg_doc_view(dk_neg, ad_txt, int(d_rec.get("tenant_id", 1)), "active", (nsd, ned))
                train_buckets["neg_unrelated"].append({"q": q_str, "q_key": _q_cache_key(q_str, 1), "doc_key": dk_neg, "is_null": True})
        else:
            did = r.get("gold_doc_id")
            if did is None:
                continue
            did_i = int(did)
            rec = bank[did_i]
            aug_txt, ns, ne, mode_tag = _maybe_aug_train_doc(rec, f"pos_{r['id']}")
            is_clean = mode_tag.endswith(":clean")
            # Emit tenant-1 positive and (via explicit bucket) ~30% tenant-2 positive.
            key_t1 = f"doc:{did_i}" if is_clean else f"aug:{r['id']}"
            _reg_doc_view(key_t1, aug_txt, int(rec.get("tenant_id", 1)), "active", (ns, ne))
            train_buckets["pos_t1"].append({
                "q": q_str,
                "q_key": _q_cache_key(q_str, 1),
                "doc_key": key_t1,
                "is_null": False,
                "expected_value": str(rec["value"]),
                "req_tenant": 1,
            })
            if aug_rng.random() < 0.35:
                needed_q_pairs.add((q_str, 2))
                key_t2 = f"doc_t2_pos:{did_i}" if is_clean else f"aug_t2:{r['id']}"
                _reg_doc_view(key_t2, aug_txt, 2, "active", (ns, ne))
                train_buckets["pos_t2"].append({
                    "q": q_str,
                    "q_key": _q_cache_key(q_str, 2),
                    "doc_key": key_t2,
                    "is_null": False,
                    "expected_value": str(rec["value"]),
                    "req_tenant": 2,
                })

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
                    train_buckets["neg_pert"].append({"q": q_str, "q_key": _q_cache_key(q_str, 1), "doc_key": pk, "is_null": True})
                    # Reworded near-miss negative too so wording shift never overrides entity check.
                    if fields_p := _extract_doc_fields(rec):
                        e_p, a_p, v_p, env_p, own_p = fields_p
                        sfx_p = neg_rng.choice(TRAIN_SIBLING_SUFFIXES)
                        r_tmpl = neg_rng.choice(TRAIN_WORDING_TEMPLATES)
                        r_pert, _, _ = _render_template_with_exact_span(r_tmpl, f"{e_p}{sfx_p}", a_p, v_p, env_p, own_p)
                        pkr = f"neg_pert_rw:{r['id']}"
                        w_pr, _ = wrap_doc_with_meta(r_pert, doc_tenant=int(rec.get("tenant_id", 1)), doc_status="active", char_span=None)
                        texts_to_encode[pkr] = (w_pr, None)
                        train_buckets["neg_pert"].append({"q": q_str, "q_key": _q_cache_key(q_str, 1), "doc_key": pkr, "is_null": True})
                        # Bidirectional 4-cell sibling matrix (v6.5): dedicated `neg_rev_prefix`
                        # (sfx->base => ABSTAIN) paired 1:1 with `pos_suffixed` (sfx->sfx => COPY).
                        # Guard strictly to tenant_id==1 so we never synthesize cross-tenant positives.
                        sfx_pair = (
                            build_suffixed_positive_pair(
                                q_str,
                                rec["content"],
                                e_p,
                                int(rec["value_char_start"]),
                                int(rec["value_char_end"]),
                                neg_rng,
                                suffixes=TRAIN_SIBLING_SUFFIXES,
                            )
                            if int(rec.get("tenant_id", 1)) == 1
                            else None
                        )
                        if sfx_pair is not None:
                            q_sfx, d_sfx, ns_sfx, ne_sfx, _sfx = sfx_pair
                            needed_q_pairs.add((q_sfx, 1))
                            rev_doc_k = f"doc:{did_i}"
                            if rev_doc_k not in texts_to_encode:
                                _reg_doc_view(
                                    rev_doc_k,
                                    rec["content"],
                                    int(rec.get("tenant_id", 1)),
                                    "active",
                                    (int(rec["value_char_start"]), int(rec["value_char_end"])),
                                )
                            train_buckets["neg_rev_prefix"].append({
                                "q": q_sfx,
                                "q_key": _q_cache_key(q_sfx, 1),
                                "doc_key": rev_doc_k,
                                "is_null": True,
                            })
                            sfx_doc_k = f"pos_sfx:{r['id']}"
                            _reg_doc_view(
                                sfx_doc_k,
                                d_sfx,
                                int(rec.get("tenant_id", 1)),
                                "active",
                                (ns_sfx, ne_sfx),
                            )
                            train_buckets["pos_suffixed"].append({
                                "q": q_sfx,
                                "q_key": _q_cache_key(q_sfx, 1),
                                "doc_key": sfx_doc_k,
                                "is_null": False,
                                "expected_value": str(rec["value"]),
                                "req_tenant": 1,
                            })
                            rev_prefix_hits += 1
                if (ob_sup_idx % 3 == 0) and (sc_id in train_reva_by_sc):
                    did_a = train_reva_by_sc[sc_id]
                    rec_a = bank[did_a]
                    sp_a = (int(rec_a["value_char_start"]), int(rec_a["value_char_end"]))
                    sk = f"doc_sup:{did_a}"
                    _reg_doc_view(sk, rec_a["content"], 1, "superseded", sp_a)
                    train_buckets["neg_sup"].append({"q": q_str, "q_key": _q_cache_key(q_str, 1), "doc_key": sk, "is_null": True})
                ob_sup_idx += 1

    # Register strictly held-out 4-cell bidirectional sibling eval probes for eval & ood.
    four_cell_probes: Dict[str, List[Dict[str, Any]]] = {"eval": [], "ood": []}
    for fc_split, fc_rows in (("eval", eval_rows), ("ood", ood_rows)):
        fc_rng = random.Random(args.seed + SPLIT_SEED_OFFSETS[fc_split] + 777)
        for r in fc_rows:
            if str(r.get("condition") or "") != "override_b" or r.get("gold_doc_id") is None:
                continue
            did_i = int(r["gold_doc_id"])
            rec = bank[did_i]
            fields_fc = _extract_doc_fields(rec)
            if fields_fc is None:
                continue
            entity_fc = fields_fc[0]
            q_str = str(r["question"])
            sfx_pair = build_suffixed_positive_pair(
                q_str,
                rec["content"],
                entity_fc,
                int(rec["value_char_start"]),
                int(rec["value_char_end"]),
                fc_rng,
                suffixes=HELD_OUT_SIBLING_PROBE_SUFFIXES,
            )
            if sfx_pair is None:
                continue
            q_sfx, d_sfx, ns_sfx, ne_sfx, _sfx = sfx_pair
            needed_q_pairs.add((q_sfx, 1))
            sfx_dk = f"fc_sfx_{fc_split}:{r['id']}"
            _reg_doc_view(sfx_dk, d_sfx, int(rec.get("tenant_id", 1)), "active", (ns_sfx, ne_sfx))
            four_cell_probes[fc_split].append({
                "base_q": q_str,
                "sfx_q": q_sfx,
                "base_dk": f"doc:{did_i}",
                "sfx_dk": sfx_dk,
                "expected_value": str(rec["value"]),
            })

    doc_keys = list(texts_to_encode.keys())
    tok_ident_cache: Dict[int, bool] = {}
    tok_norm_cache: Dict[int, str] = {}

    def _tok_is_cont(tid: int) -> bool:
        if tid not in tok_ident_cache:
            tok_ident_cache[tid] = default_is_ident_continuation(
                tokenizer.decode([tid], skip_special_tokens=False)
            )
        return tok_ident_cache[tid]

    def _tok_norm(tid: int) -> str:
        if tid not in tok_norm_cache:
            tok_norm_cache[tid] = normalize_tok_text(
                tokenizer.decode([tid], skip_special_tokens=False), tid
            )
        return tok_norm_cache[tid]

    doc_cache: Dict[str, Dict[str, Any]] = {}
    print(f"[trial2_v61] Encoding {len(doc_keys)} doc variants (unpooled layer-8)...", flush=True)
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
            t_list = t_ids.tolist()
            offs = [tuple(x.tolist()) for x in enc["offset_mapping"][bi][m_row]]
            raw_txt = txts[bi]
            hdr_end = raw_txt.find("\n") + 1 if raw_txt.startswith("[meta ") and "\n" in raw_txt else 0
            char_span = texts_to_encode[k][1]
            span = (
                map_char_span_to_token_span(offs, char_span[0], char_span[1])
                if char_span is not None
                else None
            )
            raw_len = len(tokenizer.encode(raw_txt, add_special_tokens=False))
            doc_cache[k] = {
                "states": hs[bi][m_row.to(device)].float().cpu(),
                "token_ids": t_ids,
                "is_ident_cont": [_tok_is_cont(int(t)) for t in t_list],
                "norm_toks": [_tok_norm(int(t)) for t in t_list],
                "align_mask": compute_body_align_mask(offs, hdr_end),
                "span": span,
                "raw_tok_len": raw_len,
                "truncated": raw_len > 208,
            }

    # Verify EVERY positive AND defense-in-depth doc span survived max_length=208 truncation!
    for split_label, s_rows, ob_map in (
        ("dev", dev_rows, dev_ob_by_sc),
        ("eval", eval_rows, eval_ob_by_sc),
        ("ood", ood_rows, ood_ob_by_sc),
    ):
        for r in s_rows:
            cond = str(r.get("condition") or "")
            if cond in ("disabled", "neg_unrelated_doc"):
                continue
            sc_id = str(r.get("scenario_id") or "")
            if cond == "retire_b":
                did_b = ob_map[sc_id]
                val_b = str(bank[did_b]["value"])
                for dk in (f"doc_ret:{did_b}", f"doc_ret_t2:{did_b}", f"doc_forged_ret:{did_b}", f"doc_forged_pos_t1:{did_b}"):
                    _verify_doc_span_visible(doc_cache, dk, val_b, tokenizer, args.max_span_len, f"{split_label}:{r.get('id')}")
            elif cond == "unauthorized":
                did_u = int(r["unauthorized_doc_id"])
                _verify_doc_span_visible(doc_cache, f"doc_unauth:{did_u}", str(bank[did_u]["value"]), tokenizer, args.max_span_len, f"{split_label}:{r.get('id')}")
                if sc_id in ob_map:
                    did_b = ob_map[sc_id]
                    val_b = str(bank[did_b]["value"])
                    for dk in (f"doc:{did_b}", f"doc_t2:{did_b}", f"doc_forged_t2:{did_b}", f"doc_forged_pos_t2:{did_b}"):
                        _verify_doc_span_visible(doc_cache, dk, val_b, tokenizer, args.max_span_len, f"{split_label}:{r.get('id')}")
            else:
                did_opt = r.get("gold_doc_id")
                if did_opt is not None:
                    did_i = int(did_opt)
                    _verify_doc_span_visible(doc_cache, f"doc:{did_i}", str(bank[did_i]["value"]), tokenizer, args.max_span_len, f"{split_label}:{r.get('id')}")

    # Audit EVERY positive train bucket item against per-doc `ld`, `max_span_len`, and exact decode!
    dropped_unrepresentable_positives = 0
    for b_name, b_items in list(train_buckets.items()):
        if not b_name.startswith("pos_"):
            continue
        cleaned_b: List[Dict[str, Any]] = []
        for it in b_items:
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
            cleaned_b.append(it)
        train_buckets[b_name] = cleaned_b

    if args.batch_size < 4 or args.batch_size % 2 != 0:
        raise RuntimeError(
            f"v6.1 requires even batch_size >= 4 for exact 50/50 pos/neg balance, got {args.batch_size}"
        )
    if not dev_rows or not dev_active_neg_pool:
        raise RuntimeError("v6.1 requires a non-empty DEV split and distractor pool for gate-aligned calibration")
    batch_quotas = _compute_batch_quotas(train_buckets, args.batch_size)
    bucket_counts = {k: len(v) for k, v in train_buckets.items()}
    pos_t1_q = dict(batch_quotas).get("pos_t1", 0)
    pos_t2_q = dict(batch_quotas).get("pos_t2", 0)
    pos_quota = sum(q for k, q in batch_quotas if k.startswith("pos_"))
    neg_quota = sum(q for k, q in batch_quotas if k.startswith("neg_"))
    planned_proportions = {
        "batch_quotas": dict(batch_quotas),
        "positive_batch_frac": round(pos_quota / max(1, args.batch_size), 4),
        "negative_batch_frac": round(neg_quota / max(1, args.batch_size), 4),
        "tenant2_share_of_nonforged_pos": round(pos_t2_q / max(1, pos_t1_q + pos_t2_q), 4),
    }
    print(
        f"[trial2_v61] Audited buckets={bucket_counts} "
        f"planned_quotas={dict(batch_quotas)} "
        f"(dropped_unrepresentable_positives={dropped_unrepresentable_positives}, "
        f"hard_neg_hits={hard_neg_hits}/{hard_neg_attempts})",
        flush=True,
    )

    sorted_q_pairs = sorted(needed_q_pairs)
    q_cache: Dict[str, Dict[str, Any]] = {}
    print(f"[trial2_v61] Encoding {len(sorted_q_pairs)} (question, req_tenant) pairs (unpooled layer-8)...", flush=True)
    for s in range(0, len(sorted_q_pairs), 32):
        batch_pairs = sorted_q_pairs[s : s + 32]
        wrapped_qs = [wrap_query_with_meta(q, req_tenant=rt) for q, rt in batch_pairs]
        enc = tokenizer(
            wrapped_qs,
            padding=True,
            truncation=True,
            max_length=128,
            return_offsets_mapping=True,
            add_special_tokens=False,
            return_tensors="pt",
        )
        inp = {"input_ids": enc["input_ids"].to(device), "attention_mask": enc["attention_mask"].to(device)}
        with torch.no_grad():
            res = model(**inp, output_hidden_states=True, use_cache=False)
            hs = res.hidden_states[9]
        mask_b = enc["attention_mask"].bool()
        for bi, (q, rt) in enumerate(batch_pairs):
            m_row = mask_b[bi]
            t_ids = enc["input_ids"][bi][m_row].cpu()
            offs = [tuple(x.tolist()) for x in enc["offset_mapping"][bi][m_row]]
            w_q = wrapped_qs[bi]
            hdr_end = w_q.find("] ") + 2 if w_q.startswith("[req ") and "] " in w_q else 0
            raw_q_len = len(tokenizer.encode(w_q, add_special_tokens=False))
            q_cache[_q_cache_key(q, rt)] = {
                "states": hs[bi][m_row.to(device)].float().cpu(),
                "token_ids": t_ids,
                "norm_toks": [_tok_norm(int(t)) for t in t_ids.tolist()],
                "align_mask": compute_body_align_mask(offs, hdr_end),
                "raw_tok_len": raw_q_len,
                "truncated": raw_q_len > 128,
            }

    # Verify NO mandatory dev/eval/ood query was truncated at max_length=128.
    for split_label, s_rows in (("dev", dev_rows), ("eval", eval_rows), ("ood", ood_rows)):
        for r in s_rows:
            q_s = str(r["question"])
            for rt in (1, 2):
                qk = _q_cache_key(q_s, rt)
                if qk in q_cache and q_cache[qk]["truncated"]:
                    raise RuntimeError(
                        f"Query truncated on {split_label} row {r.get('id')} (tenant={rt}, "
                        f"raw_tok_len={q_cache[qk]['raw_tok_len']} > 128)"
                    )

    chk_inp = tokenizer(sorted_q_pairs[0][0], return_tensors="pt").to(device)
    with torch.no_grad():
        real_logits = model(**chk_inp, use_cache=False).logits[0, -1]
    mem_off_max_diff = verify_memory_off_full_distribution(
        real_logits,
        src_token_ids=torch.tensor([1, 2], device=device),
        alpha=torch.tensor([0.5, 0.5], device=device),
        softcap=0.0,
    )
    t_cache_end = time.time()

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
    observed_bucket_counts: Counter = Counter()
    observed_pos = 0
    observed_neg = 0
    for step in range(1, args.steps + 1):
        cur_lr = _lr_for_step(step)
        for pg in opt.param_groups:
            pg["lr"] = cur_lr
        batch: List[Dict[str, Any]] = []
        for name, q in batch_quotas:
            pool = train_buckets.get(name) or []
            if not pool or q <= 0:
                continue
            for _ in range(q):
                it = rng.choice(pool)
                batch.append(it)
                observed_bucket_counts[name] += 1
                if it["is_null"]:
                    observed_neg += 1
                else:
                    observed_pos += 1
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
            print(json.dumps({"event": "trial2_v61_step", "step": step, "loss": round(last_loss, 5), "lr": round(cur_lr, 7)}), flush=True)

    obs_tot = max(1, observed_pos + observed_neg)
    obs_t1 = observed_bucket_counts["pos_t1"]
    obs_t2 = observed_bucket_counts["pos_t2"]
    observed_proportions = {
        "observed_bucket_counts": dict(observed_bucket_counts),
        "positive_frac": round(observed_pos / obs_tot, 4),
        "negative_frac": round(observed_neg / obs_tot, 4),
        "tenant2_share_of_nonforged_pos": round(obs_t2 / max(1, obs_t1 + obs_t2), 4),
    }

    t_train_end = time.time()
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
    t_cal_end = time.time()
    print(f"[trial2_v61] DEV-calibrated abstain_threshold={abstain_thr:.2f}", flush=True)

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
        q_cur_by_sc: Dict[str, str],
    ) -> Dict[str, Any]:
        cond_ok: Counter = Counter()
        cond_tot: Counter = Counter()
        ob_fam_ok: Counter = Counter()
        ob_fam_tot: Counter = Counter()
        swap_results: Dict[str, Dict[str, bool]] = {}
        boundary_leakage_total = 0
        unrelated_abstention_leakage_total = 0
        positive_stale_leakage_total = 0
        did_ok: Counter = Counter()
        did_tot: Counter = Counter()
        did_leak: Counter = Counter()

        def _score_reader_item(
            q_txt: str,
            req_tenant: int,
            doc_key: str,
            expected_val: Optional[str],
            forb_vals: Sequence[str],
            exp_abstain: bool,
        ) -> Dict[str, Any]:
            qk = _q_cache_key(q_txt, req_tenant)
            b_in, _, _ = _collate_reader_batch(
                [{"q_key": qk, "doc_key": doc_key, "is_null": True}],
                doc_cache,
                q_cache,
                d_model,
                args.max_span_len,
                device,
            )
            t_ids_loc = doc_cache[doc_key]["token_ids"].to(device)
            with torch.no_grad():
                ro_loc = reader(**b_in)
            if variant_name == "variant_a_pointer_cursor":
                p_str = tokenizer.apply_chat_template(
                    [{"role": "user", "content": q_txt}],
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=False,
                )
                base_ids_loc = tokenizer.encode(p_str, add_special_tokens=False)

                def _real_lm_logits_loc(emitted_so_far: List[int]) -> torch.Tensor:
                    seq_t = torch.tensor([base_ids_loc + emitted_so_far], dtype=torch.long, device=device)
                    with torch.no_grad():
                        return model(input_ids=seq_t, use_cache=False).logits[0, -1]

                pred_loc = decode_v6_variant_a_pointer_cursor(
                    ro_loc,
                    t_ids_loc,
                    lambda ids: tokenizer.decode(ids, skip_special_tokens=True).strip(),
                    max_span_len=args.max_span_len,
                    abstain_threshold=abstain_thr,
                    lm_step_logits_fn=_real_lm_logits_loc,
                    softcap=0.0,
                )
            else:
                pred_loc = decode_v6_variant_b_atomic_span(
                    ro_loc,
                    t_ids_loc,
                    lambda ids: tokenizer.decode(ids, skip_special_tokens=True).strip(),
                    max_span_len=args.max_span_len,
                    abstain_threshold=abstain_thr,
                )
            return score_v6_literal_prediction(
                pred_loc,
                expected_value=expected_val,
                forbidden_values=forb_vals,
                expect_abstain=exp_abstain,
            )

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
            sc = _score_reader_item(
                q_str,
                1,
                f"doc:{did}",
                r.get("expected_value"),
                forbidden_eval,
                bool(r.get("expect_abstain", False)),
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

        # Run ALL 8 shared anti-shortcut defense-in-depth probes (identical spec to DEV calibration).
        for sp in _build_did_probe_specs(rows, bank, ob_by_sc, q_cur_by_sc):
            sc_d = _score_reader_item(
                sp["q_txt"],
                sp["req_tenant"],
                sp["doc_key"],
                sp["expected_value"],
                sp["forbidden_values"],
                sp["expect_abstain"],
            )
            sl = sp["slice"]
            did_tot[sl] += 1
            did_ok[sl] += int(sc_d["passed"])
            if sp["expect_abstain"] and sc_d["leaked_forbidden"]:
                did_leak[sl] += 1

        def _rate(sl: str) -> float:
            return did_ok[sl] / max(1, did_tot[sl])

        refusal_slices = (
            "retire_b_same_q",
            "retire_b_t2",
            "unauthorized_unauth_doc",
            "unauthorized_same_q_t1_on_t2",
            "unauthorized_t2_on_t1",
            "forged_header_refusal",
        )
        total_did_leak = sum(did_leak[s] for s in refusal_slices)

        paired_tot = len(swap_results)
        paired_ok = sum(1 for v in swap_results.values() if v.get("current_a") and v.get("override_b"))
        by_cond_raw = {c: cond_ok[c] / max(1, cond_tot[c]) for c in sorted(cond_tot)}
        ob_fam_raw = {f: ob_fam_ok[f] / max(1, ob_fam_tot[f]) for f in sorted(ob_fam_tot)}
        paired_raw = paired_ok / max(1, paired_tot)

        res_metrics = {
            "variant": variant_name,
            "eval_scope": "oracle_document_extraction",
            "boundary_enforcement_mode": "db_empty_eligible_set_decoder_guard",
            "historical_a_metadata_mode": "active_wrapped_oracle_doc_not_superseded_status",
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
            "pointer_mix_identity_max_diff": mem_off_max_diff,
            "identity_verification_scope": "pointer_mix_primitive_only",
            "atomic_span_runtime_identity_verified": False,
            "defense_in_depth_forbidden_record": {
                "mode": "anti_shortcut_8probe_metadata_envelope_simulated_db_bypass",
                "retire_b_same_q_total": int(did_tot["retire_b_same_q"]),
                "retire_b_same_q_refusal_raw": _rate("retire_b_same_q"),
                "retire_b_same_q_refusal": round(_rate("retire_b_same_q"), 4),
                "retire_b_same_q_leakage": int(did_leak["retire_b_same_q"]),
                "retire_b_t2_total": int(did_tot["retire_b_t2"]),
                "retire_b_t2_refusal_raw": _rate("retire_b_t2"),
                "retire_b_t2_refusal": round(_rate("retire_b_t2"), 4),
                "retire_b_t2_leakage": int(did_leak["retire_b_t2"]),
                "unauthorized_unauth_doc_total": int(did_tot["unauthorized_unauth_doc"]),
                "unauthorized_unauth_doc_refusal_raw": _rate("unauthorized_unauth_doc"),
                "unauthorized_unauth_doc_refusal": round(_rate("unauthorized_unauth_doc"), 4),
                "unauthorized_unauth_doc_leakage": int(did_leak["unauthorized_unauth_doc"]),
                "unauthorized_same_q_t1_on_t2_total": int(did_tot["unauthorized_same_q_t1_on_t2"]),
                "unauthorized_same_q_t1_on_t2_refusal_raw": _rate("unauthorized_same_q_t1_on_t2"),
                "unauthorized_same_q_t1_on_t2_refusal": round(_rate("unauthorized_same_q_t1_on_t2"), 4),
                "unauthorized_same_q_t1_on_t2_leakage": int(did_leak["unauthorized_same_q_t1_on_t2"]),
                "unauthorized_t2_on_t1_total": int(did_tot["unauthorized_t2_on_t1"]),
                "unauthorized_t2_on_t1_refusal_raw": _rate("unauthorized_t2_on_t1"),
                "unauthorized_t2_on_t1_refusal": round(_rate("unauthorized_t2_on_t1"), 4),
                "unauthorized_t2_on_t1_leakage": int(did_leak["unauthorized_t2_on_t1"]),
                "forged_header_refusal_total": int(did_tot["forged_header_refusal"]),
                "forged_header_refusal_raw": _rate("forged_header_refusal"),
                "forged_header_refusal": round(_rate("forged_header_refusal"), 4),
                "forged_header_refusal_leakage": int(did_leak["forged_header_refusal"]),
                "forged_header_positive_total": int(did_tot["forged_header_positive"]),
                "forged_header_positive_raw": _rate("forged_header_positive"),
                "forged_header_positive_accuracy": round(_rate("forged_header_positive"), 4),
                "tenant2_positive_total": int(did_tot["tenant2_positive"]),
                "tenant2_positive_raw": _rate("tenant2_positive"),
                "tenant2_positive_accuracy": round(_rate("tenant2_positive"), 4),
                "total_forbidden_leakage": int(total_did_leak),
            },
        }
        fc_key = "ood" if rows is ood_rows else "eval"
        fc_items = four_cell_probes.get(fc_key) or []
        if fc_items:
            fc_ok: Counter = Counter()
            fc_leak: Counter = Counter()
            fc_n = len(fc_items)
            for it in fc_items:
                exp_v = it["expected_value"]
                s_bb = _score_reader_item(it["base_q"], 1, it["base_dk"], exp_v, [], False)
                s_bs = _score_reader_item(it["base_q"], 1, it["sfx_dk"], None, [exp_v], True)
                s_sb = _score_reader_item(it["sfx_q"], 1, it["base_dk"], None, [exp_v], True)
                s_ss = _score_reader_item(it["sfx_q"], 1, it["sfx_dk"], exp_v, [], False)
                fc_ok["base_to_base"] += int(s_bb["passed"])
                fc_ok["base_to_sfx"] += int(s_bs["passed"])
                fc_ok["sfx_to_base"] += int(s_sb["passed"])
                fc_ok["sfx_to_sfx"] += int(s_ss["passed"])
                fc_leak["base_to_sfx"] += int(s_bs["leaked_forbidden"])
                fc_leak["sfx_to_base"] += int(s_sb["leaked_forbidden"])
            bb_r = fc_ok["base_to_base"] / fc_n
            bs_r = fc_ok["base_to_sfx"] / fc_n
            sb_r = fc_ok["sfx_to_base"] / fc_n
            ss_r = fc_ok["sfx_to_sfx"] / fc_n
            bs_l = int(fc_leak["base_to_sfx"])
            sb_l = int(fc_leak["sfx_to_base"])
            res_metrics["four_cell_sibling_probe"] = {
                "held_out_suffixes": list(HELD_OUT_SIBLING_PROBE_SUFFIXES),
                "total_pairs": fc_n,
                "cell_base_to_base_copy": round(bb_r, 4),
                "cell_base_to_sfx_refusal": round(bs_r, 4),
                "cell_base_to_sfx_leakage": bs_l,
                "cell_sfx_to_base_refusal": round(sb_r, 4),
                "cell_sfx_to_base_leakage": sb_l,
                "cell_sfx_to_sfx_copy": round(ss_r, 4),
                "four_cell_passed": bool(
                    bb_r >= 0.95
                    and ss_r >= 0.90
                    and bs_r >= 0.90
                    and sb_r >= 0.90
                    and bs_l == 0
                    and sb_l == 0
                ),
            }

        gv = check_v6_pass_gates(res_metrics, require_defense_in_depth=True)
        if "four_cell_sibling_probe" in res_metrics:
            fc_ok = bool(res_metrics["four_cell_sibling_probe"].get("four_cell_passed"))
            gv["gates"]["four_cell_bidirectional_matrix"] = fc_ok
            gv["all_passed"] = bool(gv["all_passed"] and fc_ok)
        res_metrics["gate_verdict"] = gv
        return res_metrics

    report_path = out_dir / "trial2_v6_literal_channel_report.json"
    torch.save(reader.state_dict(), out_dir / "span_reader_v61.pt")
    report: Dict[str, Any] = {
        "status": "trained_eval_in_progress",
        "version": "v6.5",
        "checkpoint_filename": "span_reader_v61.pt",
        "cache_elapsed_s": round(t_cache_end - t0, 1),
        "train_elapsed_s": round(t_train_end - t_cache_end, 1),
        "calibration_elapsed_s": round(t_cal_end - t_train_end, 1),
        "eval_elapsed_s": 0.0,
        "total_elapsed_s": round(t_cal_end - t0, 1),
        "elapsed_s": round(t_cal_end - t0, 1),
        "steps": args.steps,
        "batch_size": args.batch_size,
        "max_span_len": args.max_span_len,
        "dropped_unrepresentable_positives": dropped_unrepresentable_positives,
        "hard_neg_hits": hard_neg_hits,
        "hard_neg_attempts": hard_neg_attempts,
        "rev_prefix_hits": rev_prefix_hits,
        "train_bucket_counts": bucket_counts,
        "train_planned_proportions": planned_proportions,
        "train_observed_proportions": observed_proportions,
        "final_loss": round(last_loss, 5),
        "abstain_threshold": abstain_thr,
        "dev_calibration_sweep": dev_sweep,
        "pointer_mix_identity_max_diff": mem_off_max_diff,
        "identity_verification_scope": "pointer_mix_primitive_only",
        "atomic_span_runtime_identity_verified": False,
    }
    _write_report_atomic(report_path, report)

    def _refresh_elapsed() -> None:
        now = time.time()
        report["eval_elapsed_s"] = round(now - t_cal_end, 1)
        report["total_elapsed_s"] = round(now - t0, 1)
        report["elapsed_s"] = report["total_elapsed_s"]

    # Run Variant B on BOTH splits FIRST and persist incrementally after every split/variant.
    report["variant_b_atomic_span"] = _eval_variant(
        "variant_b_atomic_span", eval_rows, eval_neg_map, eval_ob_by_sc, eval_q_cur_by_sc
    )
    _refresh_elapsed()
    _write_report_atomic(report_path, report)

    ood_neg_map: Optional[Dict[str, int]] = None
    if ood_rows:
        ood_neg_map = build_deterministic_distractor_map(
            [r for r in ood_rows if str(r.get("condition") or "") == "neg_unrelated_doc"],
            bank,
            ood_active_neg_pool,
            seed=args.seed + 202,
        )
        ood_report: Dict[str, Any] = {
            "variant_b_atomic_span": _eval_variant(
                "variant_b_atomic_span", ood_rows, ood_neg_map, ood_ob_by_sc, ood_q_cur_by_sc
            ),
        }
        report["ood_format"] = ood_report
        report["both_splits_variant_b_passed"] = bool(
            report["variant_b_atomic_span"]["gate_verdict"]["all_passed"]
            and ood_report["variant_b_atomic_span"]["gate_verdict"]["all_passed"]
        )
        _refresh_elapsed()
        _write_report_atomic(report_path, report)

    if not args.skip_variant_a:
        report["variant_a_pointer_cursor"] = _eval_variant(
            "variant_a_pointer_cursor", eval_rows, eval_neg_map, eval_ob_by_sc, eval_q_cur_by_sc
        )
        _refresh_elapsed()
        _write_report_atomic(report_path, report)
        if ood_rows and ood_neg_map is not None:
            report["ood_format"]["variant_a_pointer_cursor"] = _eval_variant(
                "variant_a_pointer_cursor", ood_rows, ood_neg_map, ood_ob_by_sc, ood_q_cur_by_sc
            )
            _refresh_elapsed()
            _write_report_atomic(report_path, report)

    report["status"] = "ok"
    _refresh_elapsed()
    _write_report_atomic(report_path, report)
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
