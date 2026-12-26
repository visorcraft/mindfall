#!/usr/bin/env python3
"""Offline real-Q Tier-2 vs Tier-1 MongrelKV page-selection benchmark (NexKV transfer eval).

Compares 6 matched-budget page-selection policies without requiring any TriPi Q-hook changes:
  1. `full_kv`
  2. `tier1_protected_span` (sinks + `[mem:...]` headers + authorized literal spans)
  3. `tier2_nexkv_pooled_q` (NexKV GQA-pooled mean Q + summed per-KV-head min/max upper bound)
  4. `tier2_per_qhead_max` (unpooled per-query-head max over exact min/max upper bounds)
  5. `tier1_plus_tier2_hybrid` (Tier-1 protected first, remaining budget by Tier-2 score)
  6. `random_control`

Implements mathematically sound inverse-RoPE query rotation (`q . R_d k = (R_d^T q) . k`)
for uniform position offsets and outward-rounded INT8/BF16 min/max key summaries with explicit
interval-containment verification against exact dot products.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

try:
    from authorized_span_trie import extract_authorized_literal_spans
except ImportError:
    from train.authorized_span_trie import extract_authorized_literal_spans  # type: ignore

DEFAULT_BUDGETS: Tuple[float, ...] = (0.125, 0.25, 0.50, 0.75, 1.0)
DEFAULT_SUBPAGE_SIZES: Tuple[int, ...] = (16, 32, 64, 128)
DEFAULT_TOKEN_EVICTION_BUDGETS: Tuple[int, ...] = (256, 512)
DEFAULT_MAX_SPAN_LENS: Tuple[int, ...] = (20, 12)
DEFAULT_ROPE_DIM = 128
DEFAULT_ROPE_THETA = 1_000_000.0
DEFAULT_ATTN_SCALE = 1.0  # Gemma-4 / Nemotron Bolt uses scaling=1.0 (not 1/sqrt(head_dim)).
_MEM_HEADER_RE = re.compile(r"\[/?mem:\d+[^\]]*\]?")


def load_manifest_by_query_id(manifest_path: Path) -> Dict[str, Dict[str, Any]]:
    """Load a Rust retrieval manifest JSONL keyed by `str(query_id)` (fail-closed on duplicates)."""
    by_qid: Dict[str, Dict[str, Any]] = {}
    for line_no, raw in enumerate(manifest_path.read_text(encoding="utf-8").splitlines(), start=1):
        s = raw.strip()
        if not s:
            continue
        obj = json.loads(s)
        qid = obj.get("query_id")
        if qid is None:
            raise ValueError(f"Manifest {manifest_path} line {line_no} missing query_id")
        key = str(qid)
        if key in by_qid:
            raise ValueError(f"Duplicate query_id={key!r} in manifest {manifest_path} at line {line_no}")
        if not isinstance(obj.get("hits"), list):
            raise ValueError(f"Manifest {manifest_path} line {line_no} missing 'hits' list")
        by_qid[key] = obj
    return by_qid


def extract_row_query_text(row: Dict[str, Any]) -> str:
    """Resolve query text from `query_text`, `question`, `query`, or `messages` user turn."""
    for key in ("query_text", "question", "query"):
        val = row.get(key)
        if val is not None and str(val).strip():
            return str(val)
    for msg in row.get("messages") or ():
        if isinstance(msg, dict) and msg.get("role") == "user":
            c = str(msg.get("content") or "").strip()
            if c:
                return c
    return ""


def locate_token_spans(
    token_texts: Sequence[str],
    target_spans: Sequence[str],
) -> List[Tuple[str, List[Tuple[int, int]]]]:
    """Map each unique target span string to all exact contiguous token intervals `(t_start, t_end_excl)`.

    Intervals span EVERY token intersecting the character match, so boundary-spanning spans
    strictly require every overlapping token/page to survive.
    """
    if not token_texts or not target_spans:
        return []
    chunks: List[str] = []
    tok_ranges: List[Tuple[int, int, int]] = []
    pos = 0
    for ti, tok_s in enumerate(token_texts):
        s = str(tok_s)
        chunks.append(s)
        tok_ranges.append((pos, pos + len(s), ti))
        pos += len(s)
    full_text = "".join(chunks)

    out: List[Tuple[str, List[Tuple[int, int]]]] = []
    seen: Set[str] = set()
    for raw_sp in target_spans:
        sp = str(raw_sp or "").strip()
        if not sp or sp in seen:
            continue
        seen.add(sp)
        occs: List[Tuple[int, int]] = []
        start = 0
        while True:
            idx = full_text.find(sp, start)
            if idx < 0:
                break
            end = idx + len(sp)
            t_first: Optional[int] = None
            t_last: Optional[int] = None
            for cs, ce, ti in tok_ranges:
                if ce <= idx:
                    continue
                if cs >= end:
                    break
                if t_first is None:
                    t_first = ti
                t_last = ti
            if t_first is not None and t_last is not None:
                occs.append((t_first, t_last + 1))
            start = idx + 1
        if occs:
            out.append((sp, occs))
    return out


def compute_exact_span_survival(
    span_token_intervals: Sequence[Tuple[str, Sequence[Tuple[int, int]]]],
    kept_token_indices: Set[int],
) -> Dict[str, Any]:
    """Strict full-identifier survival: a span survives iff >=1 occurrence has EVERY token kept."""
    total = len(span_token_intervals)
    if total == 0:
        return {
            "survived_spans": 0,
            "total_present_spans": 0,
            "exact_span_survival_rate": None,
            "all_spans_survived": None,
        }
    survived = 0
    for _sp, occs in span_token_intervals:
        if any(all(t in kept_token_indices for t in range(ts, te)) for ts, te in occs):
            survived += 1
    return {
        "survived_spans": survived,
        "total_present_spans": total,
        "exact_span_survival_rate": round(survived / float(total), 6),
        "all_spans_survived": bool(survived == total),
    }


def compute_span_length_histogram(
    span_token_intervals: Sequence[Tuple[str, Sequence[Tuple[int, int]]]],
) -> Dict[str, Any]:
    """Bucket span token lengths (min occurrence length per span) into 1..10, 11..20, >20."""
    bins = {"1..10": 0, "11..20": 0, ">20": 0}
    max_len = 0
    for _sp, occs in span_token_intervals:
        if not occs:
            continue
        slen = min(te - ts for ts, te in occs)
        if slen > max_len:
            max_len = slen
        if slen <= 10:
            bins["1..10"] += 1
        elif slen <= 20:
            bins["11..20"] += 1
        else:
            bins[">20"] += 1
    return {"count": len(span_token_intervals), "max_len": max_len, "bins": bins}


def select_tokens_protected_span_eviction(
    n_tokens: int,
    token_texts: Sequence[str],
    budget_tokens: int,
    *,
    protected_spans: Sequence[str] = (),
    max_span_len: int = 20,
    sink_tokens: int = 16,
    tail_tokens: int = 16,
    token_scores: Optional[Sequence[float]] = None,
) -> List[int]:
    """Token-level protected-span eviction keeping original token positions (no attention-kernel change).

    Protects:
      1. Attention sinks `[0..sink_tokens)` and tail `[n_tokens - tail_tokens..n_tokens)`
      2. `[mem:...]` / `[/mem:...]` header token intervals
      3. Authorized literal span intervals whose token length `<= max_span_len`
    Remaining budget is filled by descending `token_scores` (or earliest-first fallback).
    """
    n_tok = max(0, int(n_tokens))
    k_keep = max(1, min(n_tok, int(budget_tokens))) if n_tok > 0 else 0
    if k_keep >= n_tok:
        return list(range(n_tok))

    # Build char-span table once.
    chunks: List[str] = []
    tok_ranges: List[Tuple[int, int, int]] = []
    pos = 0
    for ti, tok_s in enumerate(token_texts[:n_tok]):
        s = str(tok_s)
        chunks.append(s)
        tok_ranges.append((pos, pos + len(s), ti))
        pos += len(s)
    full_text = "".join(chunks)

    # Priority tiers: (1) sinks+tail, (2) [mem:...] headers, (3) protected spans <= max_span_len.
    tier_sinks: List[int] = list(range(min(sink_tokens, n_tok)))
    for t in range(max(0, n_tok - tail_tokens), n_tok):
        if t not in tier_sinks:
            tier_sinks.append(t)

    header_set: Set[int] = set()
    for m in _MEM_HEADER_RE.finditer(full_text):
        for cs, ce, ti in tok_ranges:
            if ce <= m.start():
                continue
            if cs >= m.end():
                break
            header_set.add(ti)

    span_intervals = locate_token_spans(token_texts[:n_tok], protected_spans)
    span_tok_set: Set[int] = set()
    for _sp, occs in span_intervals:
        for ts, te in occs:
            if (te - ts) <= int(max_span_len):
                span_tok_set.update(range(ts, te))

    scores = (
        [float(x) for x in token_scores[:n_tok]]
        if token_scores is not None and len(token_scores) >= n_tok
        else [0.0] * n_tok
    )

    chosen: List[int] = []
    chosen_set: Set[int] = set()

    def _add_ordered(cands: Sequence[int]) -> None:
        for t in cands:
            if len(chosen) >= k_keep:
                break
            if t not in chosen_set:
                chosen.append(t)
                chosen_set.add(t)

    _add_ordered(tier_sinks)
    _add_ordered(sorted(header_set, key=lambda t: (-scores[t], t)))
    _add_ordered(sorted(span_tok_set, key=lambda t: (-scores[t], t)))
    if len(chosen) < k_keep:
        rest = sorted((t for t in range(n_tok) if t not in chosen_set), key=lambda t: (-scores[t], t))
        _add_ordered(rest)
    return sorted(chosen)


_MEM_OPEN_HDR_RE = re.compile(r"\[mem:\d+[^\]]*\]")


def select_tokens_query_ranked_dedup_atomic(
    n_tokens: int,
    token_texts: Sequence[str],
    budget_tokens: int,
    query_text: str,
    *,
    protected_spans: Sequence[str] = (),
    max_span_len: int = 20,
    sink_tokens: int = 16,
    tail_tokens: int = 16,
    top_header_hits: int = 2,
    token_scores: Optional[Sequence[float]] = None,
) -> List[int]:
    """Query-ranked, hit-rank-gated, deduplicated atomic protected-span eviction (integer Q16 tie-breaking).

    Combines deduplicated atomic hit-rank/query-overlap admission with
    `HRG-Evict`'s integer-only Q16 scoring so Python and Rust produce bit-identical tie-breaking:
      1. Reserves sinks `[0..sink_tokens)` + tail `[n_tokens - tail_tokens..n_tokens)`.
      2. Reserves `[mem:...]` / `[/mem:...]` headers for top `top_header_hits` ranks.
      3. Scores each authorized span occurrence `(ts, te)` (`te - ts <= max_span_len`) in Q16 integers:
           `rank_q = (65536 * 5) // (5 + 4 * r_idx)`  (exact integer equivalent of `1 / (1 + 0.8 * r_idx)`)
           `spec_q = (52429 if has_ident_sep else 26214) + (26214 * min(len(sp), 24)) // 24`
           `base_q = 65536 + 262144 * q_ov + 32768 * min(ctx_ov, 6) + spec_q`
           `score_q = (rank_q * base_q) >> 16`
      4. Sorts by total order `(-score_q, te - ts, r_idx, ts, te, sp)`, deduplicates per unique
         span string `sp`, and admits `[ts..te)` atomically (all-or-nothing, never partial-fills).
      5. Fills remaining budget by descending `token_scores` (or earliest-first).
    """
    n_tok = max(0, int(n_tokens))
    k_keep = max(1, min(n_tok, int(budget_tokens))) if n_tok > 0 else 0
    if k_keep >= n_tok:
        return list(range(n_tok))

    chunks: List[str] = []
    tok_ranges: List[Tuple[int, int, int]] = []
    pos = 0
    for ti, tok_s in enumerate(token_texts[:n_tok]):
        s = str(tok_s)
        chunks.append(s)
        tok_ranges.append((pos, pos + len(s), ti))
        pos += len(s)
    full_text = "".join(chunks)

    open_starts = [m.start() for m in _MEM_OPEN_HDR_RE.finditer(full_text)]
    hit_char_ranges: List[Tuple[int, int, int]] = []
    for r_idx, st in enumerate(open_starts):
        en = open_starts[r_idx + 1] if r_idx + 1 < len(open_starts) else len(full_text)
        hit_char_ranges.append((st, en, r_idx))
    if not hit_char_ranges:
        hit_char_ranges.append((0, len(full_text), 0))

    def _hit_rank_at(char_pos: int) -> int:
        for cs, ce, r_idx in hit_char_ranges:
            if cs <= char_pos < ce:
                return r_idx
        return len(hit_char_ranges) - 1

    kept_set: Set[int] = set(range(min(sink_tokens, n_tok))) | set(
        range(max(0, n_tok - tail_tokens), n_tok)
    )
    if len(kept_set) >= k_keep:
        return sorted(kept_set)[:k_keep]

    hdr_by_hit: Dict[int, List[int]] = {}
    for m in _MEM_HEADER_RE.finditer(full_text):
        r_idx = _hit_rank_at(m.start())
        hdr_by_hit.setdefault(r_idx, []).extend(
            ti for cs, ce, ti in tok_ranges if ce > m.start() and cs < m.end()
        )
    for r_idx in range(min(int(top_header_hits), len(hit_char_ranges))):
        for ti in hdr_by_hit.get(r_idx, ()):
            if len(kept_set) < k_keep:
                kept_set.add(ti)

    q_terms = {t for t in re.findall(r"[a-z0-9]+", (query_text or "").lower()) if len(t) >= 2}
    iv_list = locate_token_spans(token_texts[:n_tok], protected_spans)
    scored_occs: List[Tuple[int, int, int, int, int, str]] = []
    for sp, occs in iv_list:
        sp_parts = set(re.findall(r"[a-z0-9]+", sp.lower()))
        q_ov = len(sp_parts & q_terms)
        has_sep = ("_" in sp) or ("::" in sp) or ("." in sp) or ("-" in sp)
        spec_q = (52429 if has_sep else 26214) + (26214 * min(len(sp), 24)) // 24
        for ts, te in occs:
            span_len = te - ts
            if span_len <= 0 or span_len > int(max_span_len):
                continue
            ch_start = tok_ranges[ts][0]
            r_idx = _hit_rank_at(ch_start)
            ctx = full_text[max(0, ch_start - 80) : min(len(full_text), ch_start + 120)].lower()
            ctx_ov = sum(1 for qt in q_terms if qt in ctx)
            rank_q = (65536 * 5) // (5 + 4 * r_idx)
            base_q = 65536 + 262144 * q_ov + 32768 * min(ctx_ov, 6) + spec_q
            score_q = (rank_q * base_q) >> 16
            scored_occs.append((-score_q, span_len, r_idx, ts, te, sp))

    scored_occs.sort()
    seen_sp: Set[str] = set()
    for _neg_sc, _slen, _r_idx, ts, te, sp in scored_occs:
        if sp in seen_sp:
            continue
        need = [t for t in range(ts, te) if t not in kept_set]
        if len(kept_set) + len(need) <= k_keep:
            kept_set.update(need)
            seen_sp.add(sp)

    if len(kept_set) < k_keep:
        scores = (
            [float(x) for x in token_scores[:n_tok]]
            if token_scores is not None and len(token_scores) >= n_tok
            else [0.0] * n_tok
        )
        for ti in sorted((t for t in range(n_tok) if t not in kept_set), key=lambda t: (-scores[t], t)):
            if len(kept_set) >= k_keep:
                break
            kept_set.add(ti)

    return sorted(kept_set)


def _require_torch() -> Any:
    import torch

    return torch


def inverse_rotate_query_split_half(
    q: Any,
    delta: float,
    *,
    rope_dim: int = DEFAULT_ROPE_DIM,
    rope_theta: float = DEFAULT_ROPE_THETA,
) -> Any:
    """Apply transpose Gemma-4 proportional split-half RoPE `R_delta^T q` so `q . (R_d k) == (R_d^T q) . k`.

    Matches `src/kv_economics.rs` and `TriPi MongrelKV RoPE implementation`: pairs `(j, j + head_dim // 2)` for
    `j in 0..(rope_dim // 2)` with frequency exponent `-(2.0 * j) / head_dim`.
    """
    torch = _require_torch()
    if delta == 0.0 or rope_dim <= 0:
        return q
    head_dim = int(q.shape[-1])
    half = head_dim // 2
    pairs = rope_dim // 2
    if head_dim % 2 != 0 or rope_dim % 2 != 0 or rope_dim > head_dim:
        raise ValueError(f"Invalid rope_dim={rope_dim} for head_dim={head_dim}")

    q_f = q.float()
    out = q_f.clone()
    idx = torch.arange(0, pairs, device=q_f.device, dtype=torch.float64)
    inv_freq = float(rope_theta) ** (-(2.0 * idx) / float(head_dim))
    ang = float(delta) * inv_freq
    cos = torch.cos(ang).to(torch.float32)
    sin = torch.sin(ang).to(torch.float32)

    x0 = q_f[..., :pairs]
    x1 = q_f[..., half : half + pairs]
    # Forward R_d: (x0*c - x1*s, x1*c + x0*s); transpose R_d^T negates sin.
    out[..., :pairs] = x0 * cos + x1 * sin
    out[..., half : half + pairs] = x1 * cos - x0 * sin
    return out.to(dtype=q.dtype)


def build_minmax_summaries(
    k: Any,
    subpage_tokens: int,
    *,
    quant_bits: int = 8,
) -> Dict[str, Any]:
    """Build per-sub-page min/max K summaries with outward rounding for INT8.

    `k`: `[n_kv_heads, n_tokens, head_dim]`.
    Returns padded sub-page arrays `[n_kv_heads, n_pages, head_dim]` and exact byte overhead.
    """
    torch = _require_torch()
    if k.ndim != 3:
        raise ValueError(f"Expected k shape [n_kv_heads, n_tokens, head_dim], got {tuple(k.shape)}")
    n_kvh, n_tok, hd = k.shape
    sp = max(1, int(subpage_tokens))
    n_pages = (n_tok + sp - 1) // sp
    pad_tok = n_pages * sp - n_tok
    kf = k.float()

    lo_pages = []
    hi_pages = []
    for p in range(n_pages):
        s = p * sp
        e = min(n_tok, s + sp)
        seg = kf[:, s:e, :]
        lo_pages.append(seg.min(dim=1).values)
        hi_pages.append(seg.max(dim=1).values)
    lo = torch.stack(lo_pages, dim=1)  # [H_kv, P, D]
    hi = torch.stack(hi_pages, dim=1)

    if quant_bits == 16:
        # True serialized BF16 outward rounding (no hidden FP32 repair tensor).
        lo_q = lo.to(torch.bfloat16)
        hi_q = hi.to(torch.bfloat16)
        neg_inf = torch.full_like(lo_q, float("-inf"))
        pos_inf = torch.full_like(hi_q, float("inf"))
        lo_q = torch.where(lo_q.float() > lo, torch.nextafter(lo_q, neg_inf), lo_q)
        hi_q = torch.where(hi_q.float() < hi, torch.nextafter(hi_q, pos_inf), hi_q)
        lo_rec = lo_q.float()
        hi_rec = hi_q.float()
        bytes_per_page = 2 * n_kvh * hd * 2
        summary_bytes = n_pages * bytes_per_page
    elif quant_bits == 8:
        # True serialized FP16 scale + INT8 outward floor(lo)/ceil(hi) (no hidden FP32 repair).
        max_abs = torch.maximum(lo.abs(), hi.abs()).amax(dim=-1, keepdim=True).clamp_min(1e-6)
        scale_raw = max_abs / 127.0
        scale_f16 = scale_raw.to(torch.float16)
        # Round serialized FP16 scale upward if rounding reduced it below scale_raw.
        pos_inf_h = torch.full_like(scale_f16, float("inf"))
        scale_f16 = torch.where(scale_f16.float() < scale_raw, torch.nextafter(scale_f16, pos_inf_h), scale_f16)
        scale_ser = scale_f16.float().clamp_min(1e-6)
        lo_i8 = torch.floor(lo / scale_ser).clamp(-128.0, 127.0).to(torch.int8)
        hi_i8 = torch.ceil(hi / scale_ser).clamp(-128.0, 127.0).to(torch.int8)
        lo_rec = lo_i8.float() * scale_ser
        hi_rec = hi_i8.float() * scale_ser
        bytes_per_page = 2 * n_kvh * hd + n_kvh * 2  # INT8 min+max + FP16 scale
        summary_bytes = n_pages * bytes_per_page
    else:
        raise ValueError(f"Unsupported quant_bits={quant_bits}; expected 8 or 16")

    return {
        "lo": lo_rec,
        "hi": hi_rec,
        "n_pages": n_pages,
        "n_tokens": n_tok,
        "subpage_tokens": sp,
        "pad_tokens": pad_tok,
        "quant_bits": quant_bits,
        "summary_bytes": summary_bytes,
    }


def verify_interval_containment(
    q: Any,
    k: Any,
    summary: Dict[str, Any],
    *,
    atol: float = 1e-4,
) -> Dict[str, Any]:
    """Assert `upper_bound >= max_t <q, K_t> - atol` for every `(q_head, page)` (fail-closed on NaN/Inf)."""
    torch = _require_torch()
    n_qh, _q_tok, hd = q.shape
    n_kvh, n_tok, _ = k.shape
    gqa = n_qh // n_kvh
    sp = summary["subpage_tokens"]
    n_pages = summary["n_pages"]
    lo = summary["lo"].float()  # [H_kv, P, D]
    hi = summary["hi"].float()
    qf = q.float().mean(dim=1)  # [H_q, D] for fixed-q check
    kf = k.float()

    if not (
        bool(torch.isfinite(qf).all().item())
        and bool(torch.isfinite(kf).all().item())
        and bool(torch.isfinite(lo).all().item())
        and bool(torch.isfinite(hi).all().item())
    ):
        return {
            "ok": False,
            "max_violation": float("inf"),
            "checked_pairs": 0,
            "error": "non_finite_input",
        }

    max_violation = 0.0
    checked = 0
    for qh in range(n_qh):
        kvh = qh // gqa
        qv = qf[qh]  # [D]
        bound_vec = torch.where(qv >= 0.0, hi[kvh], lo[kvh])  # [P, D]
        bounds = (bound_vec * qv.unsqueeze(0)).sum(dim=-1)  # [P]
        for p in range(n_pages):
            s = p * sp
            e = min(n_tok, s + sp)
            exact_max = (kf[kvh, s:e, :] @ qv).max()
            viol = float((exact_max - bounds[p]).item())
            if not math.isfinite(viol):
                return {
                    "ok": False,
                    "max_violation": float("inf"),
                    "checked_pairs": checked,
                    "error": "non_finite_violation",
                }
            if viol > max_violation:
                max_violation = viol
            checked += 1
    return {
        "ok": checked > 0 and math.isfinite(max_violation) and max_violation <= atol,
        "max_violation": max_violation,
        "checked_pairs": checked,
    }


def score_subpages_nexkv_pooled(q: Any, summary: Dict[str, Any]) -> List[float]:
    """NexKV §3.3.2 score: mean-pool Q over positions & GQA group, sum across KV heads."""
    torch = _require_torch()
    n_qh, _q_tok, hd = q.shape
    lo = summary["lo"].float()
    hi = summary["hi"].float()
    n_kvh = lo.shape[0]
    gqa = n_qh // n_kvh
    q_pooled = q.float().mean(dim=1).view(n_kvh, gqa, hd).mean(dim=1)  # [H_kv, D]
    eff = torch.where(q_pooled.unsqueeze(1) >= 0.0, hi, lo)  # [H_kv, P, D]
    per_kvh = (eff * q_pooled.unsqueeze(1)).sum(dim=-1)  # [H_kv, P]
    scores = per_kvh.sum(dim=0)  # [P]
    return [float(x) for x in scores.tolist()]


def score_subpages_per_qhead_max(q: Any, summary: Dict[str, Any]) -> List[float]:
    """Per-query-head max bound (avoids GQA mean-pooling loss at tight budgets)."""
    torch = _require_torch()
    n_qh, _q_tok, hd = q.shape
    lo = summary["lo"].float()
    hi = summary["hi"].float()
    n_kvh = lo.shape[0]
    gqa = n_qh // n_kvh
    qf = q.float().mean(dim=1)  # [H_q, D]
    all_scores = []
    for qh in range(n_qh):
        kvh = qh // gqa
        qv = qf[qh]
        eff = torch.where(qv >= 0.0, hi[kvh], lo[kvh])  # [P, D]
        all_scores.append((eff * qv.unsqueeze(0)).sum(dim=-1))
    stacked = torch.stack(all_scores, dim=0)  # [H_q, P]
    return [float(x) for x in stacked.max(dim=0).values.tolist()]


def exact_token_attention_mass(
    q: Any,
    k: Any,
    *,
    attn_scale: float = DEFAULT_ATTN_SCALE,
) -> List[float]:
    """Compute ground-truth per-token softmax attention mass (averaged over Q heads & Q positions)."""
    torch = _require_torch()
    n_qh, _q_tok, _hd = q.shape
    n_kvh, n_tok, _ = k.shape
    gqa = n_qh // n_kvh
    qf = q.float()
    kf = k.float()
    tok_mass = torch.zeros(n_tok, dtype=torch.float32)
    for qh in range(n_qh):
        kvh = qh // gqa
        logits = (qf[qh] @ kf[kvh].transpose(0, 1)) * float(attn_scale)
        tok_mass += torch.softmax(logits, dim=-1).mean(dim=0)
    tok_mass = tok_mass / float(max(1, n_qh))
    return [float(x) for x in tok_mass.tolist()]


def exact_subpage_attention_mass(
    q: Any,
    k: Any,
    subpage_tokens: int,
    *,
    attn_scale: float = DEFAULT_ATTN_SCALE,
) -> List[float]:
    """Compute ground-truth softmax attention mass per sub-page (per-position softmax averaged)."""
    torch = _require_torch()
    n_qh, q_tok, _hd = q.shape
    n_kvh, n_tok, _ = k.shape
    gqa = n_qh // n_kvh
    sp = max(1, int(subpage_tokens))
    n_pages = (n_tok + sp - 1) // sp
    qf = q.float()  # [H_q, Q_tok, D]
    kf = k.float()  # [H_kv, N_tok, D]
    mass = torch.zeros(n_pages, dtype=torch.float32)
    for qh in range(n_qh):
        kvh = qh // gqa
        logits = (qf[qh] @ kf[kvh].transpose(0, 1)) * float(attn_scale)  # [Q_tok, N_tok]
        probs = torch.softmax(logits, dim=-1).mean(dim=0)  # avg per-position softmax
        for p in range(n_pages):
            s = p * sp
            e = min(n_tok, s + sp)
            mass[p] += probs[s:e].sum()
    mass = mass / float(max(1, n_qh))
    return [float(x) for x in mass.tolist()]


def identify_tier1_protected_pages(
    n_pages: int,
    token_texts: Optional[Sequence[str]] = None,
    subpage_tokens: int = 64,
    *,
    protected_spans: Optional[Sequence[str]] = None,
    sink_pages: int = 1,
) -> List[int]:
    """Identify Tier-1 protected sub-pages across the FULL joined text (catches boundary-spanning literals)."""
    prot = set()
    for i in range(min(sink_pages, n_pages)):
        prot.add(i)
    if n_pages > 0:
        prot.add(n_pages - 1)
    if token_texts and n_pages > 0:
        # Build token char-span table and map full-sequence matches onto every intersecting page.
        chunks: List[str] = []
        tok_page_ranges: List[Tuple[int, int, int]] = []
        pos = 0
        for ti, tok_s in enumerate(token_texts):
            p_idx = min(n_pages - 1, ti // subpage_tokens)
            chunks.append(tok_s)
            tok_page_ranges.append((pos, pos + len(tok_s), p_idx))
            pos += len(tok_s)
        full_text = "".join(chunks)

        def _mark_char_range(cs: int, ce: int) -> None:
            for ts, te, pidx in tok_page_ranges:
                if te <= cs:
                    continue
                if ts >= ce:
                    break
                prot.add(pidx)

        for m in _MEM_HEADER_RE.finditer(full_text):
            _mark_char_range(m.start(), m.end())
        for sp in protected_spans or ():
            if not sp:
                continue
            start = 0
            while True:
                idx = full_text.find(sp, start)
                if idx < 0:
                    break
                _mark_char_range(idx, idx + len(sp))
                start = idx + 1
    return sorted(prot)


def select_pages_for_policy(
    policy: str,
    n_pages: int,
    k_keep: int,
    *,
    tier1_pages: Sequence[int],
    scores_pooled: Sequence[float],
    scores_qhead_max: Sequence[float],
    seed: int = 42,
) -> List[int]:
    """Select exactly `k_keep` sub-page indices for a matched-budget policy."""
    k_keep = max(1, min(n_pages, int(k_keep)))
    if policy == "full_kv" or k_keep >= n_pages:
        return list(range(n_pages))
    if policy == "tier1_protected_span":
        ordered = list(tier1_pages)
        rem = [i for i in range(n_pages) if i not in set(ordered)]
        # Deterministic boundary-first fallback for remaining budget.
        return sorted((ordered + rem)[:k_keep])
    if policy == "tier2_nexkv_pooled_q":
        ranked = sorted(range(n_pages), key=lambda i: (-scores_pooled[i], i))
        return sorted(ranked[:k_keep])
    if policy == "tier2_per_qhead_max":
        ranked = sorted(range(n_pages), key=lambda i: (-scores_qhead_max[i], i))
        return sorted(ranked[:k_keep])
    if policy == "tier1_plus_tier2_hybrid":
        t1_set = set(tier1_pages)
        # Always reserve mandatory sinks (page 0 and last page) before ranking other Tier-1 pages.
        sinks = [i for i in (0, n_pages - 1) if i in t1_set]
        sinks = list(dict.fromkeys(sinks))
        chosen = sinks[:k_keep]
        chosen_set = set(chosen)
        if len(chosen) < k_keep:
            t1_rest = sorted(
                (i for i in tier1_pages if i not in chosen_set),
                key=lambda i: (-scores_qhead_max[i], i),
            )
            take = t1_rest[: k_keep - len(chosen)]
            chosen.extend(take)
            chosen_set.update(take)
        if len(chosen) < k_keep:
            rest = sorted(
                (i for i in range(n_pages) if i not in chosen_set),
                key=lambda i: (-scores_qhead_max[i], i),
            )
            chosen.extend(rest[: k_keep - len(chosen)])
        return sorted(chosen)
    if policy == "random_control":
        rng = random.Random(seed)
        pool = list(range(n_pages))
        rng.shuffle(pool)
        return sorted(pool[:k_keep])
    raise ValueError(f"Unknown policy: {policy!r}")


POLICIES: Tuple[str, ...] = (
    "full_kv",
    "tier1_protected_span",
    "tier2_nexkv_pooled_q",
    "tier2_per_qhead_max",
    "tier1_plus_tier2_hybrid",
    "random_control",
)


def evaluate_layer_selection(
    q: Any,
    k: Any,
    *,
    subpage_tokens: int = 64,
    quant_bits: int = 8,
    budgets: Sequence[float] = DEFAULT_BUDGETS,
    token_texts: Optional[Sequence[str]] = None,
    gold_pages: Optional[Sequence[int]] = None,
    protected_spans: Optional[Sequence[str]] = None,
    gold_target_spans: Optional[Sequence[str]] = None,
    seed: int = 42,
) -> Dict[str, Any]:
    """Run all 6 matched-budget policies on one `(Q, K)` pair, incl. strict full-identifier survival."""
    summary = build_minmax_summaries(k, subpage_tokens, quant_bits=quant_bits)
    contain = verify_interval_containment(q, k, summary)
    n_pages = summary["n_pages"]
    n_tokens = summary["n_tokens"]
    scores_pooled = score_subpages_nexkv_pooled(q, summary)
    scores_qmax = score_subpages_per_qhead_max(q, summary)
    mass = exact_subpage_attention_mass(q, k, subpage_tokens)
    t1_pages = identify_tier1_protected_pages(
        n_pages, token_texts, subpage_tokens, protected_spans=protected_spans
    )
    gold_set = set(gold_pages or ())
    gold_intervals = (
        locate_token_spans(token_texts[:n_tokens], gold_target_spans)
        if (token_texts and gold_target_spans)
        else []
    )
    results: Dict[str, Dict[str, Any]] = {}
    for b in budgets:
        b_key = f"{b:.3f}" if b == 0.125 else f"{b:.2f}"
        k_keep = max(1, int(math.ceil(n_pages * float(b))))
        results[b_key] = {}
        for pol in POLICIES:
            sel = select_pages_for_policy(
                pol,
                n_pages,
                k_keep,
                tier1_pages=t1_pages,
                scores_pooled=scores_pooled,
                scores_qhead_max=scores_qmax,
                seed=seed,
            )
            sel_mass = sum(mass[i] for i in sel)
            gold_rec = (
                sum(1 for g in gold_set if g in sel) / float(len(gold_set))
                if gold_set
                else None
            )
            kept_toks: Set[int] = set()
            for p_idx in sel:
                kept_toks.update(range(p_idx * subpage_tokens, min(n_tokens, (p_idx + 1) * subpage_tokens)))
            span_surv = compute_exact_span_survival(gold_intervals, kept_toks)
            results[b_key][pol] = {
                "kept_pages": len(sel),
                "total_pages": n_pages,
                "kept_tokens_approx": min(n_tokens, len(sel) * subpage_tokens),
                "attention_mass_retained": round(sel_mass, 6),
                "gold_page_recall": round(gold_rec, 6) if gold_rec is not None else None,
                "exact_span_survival_rate": span_surv["exact_span_survival_rate"],
                "all_spans_survived": span_surv["all_spans_survived"],
                "present_gold_spans": span_surv["total_present_spans"],
            }
    return {
        "n_tokens": n_tokens,
        "n_pages": n_pages,
        "subpage_tokens": subpage_tokens,
        "quant_bits": quant_bits,
        "summary_bytes": summary["summary_bytes"],
        "summary_overhead_vs_int8_page_pct": round(
            100.0 * summary["summary_bytes"] / float(max(1, n_tokens * 2176)), 3
        ),
        "tier1_protected_count": len(t1_pages),
        "containment": contain,
        "by_budget": results,
    }


def run_synthetic_smoke(args: argparse.Namespace) -> Dict[str, Any]:
    torch = _require_torch()
    g = torch.Generator().manual_seed(args.seed)
    n_kvh, n_qh, n_tok, hd = 2, 8, 512, 512
    q = torch.randn(n_qh, 16, hd, generator=g) * 0.2
    k = torch.randn(n_kvh, n_tok, hd, generator=g) * 0.2
    # Inject a strong needle at page 5 (tokens 320..324) aligned with query heads 0..3.
    needle = q[:4].mean(dim=1).mean(dim=0) * 6.0
    k[0, 320:324, :] += needle
    # Verify RoPE orthogonality identity q . (R_d k) == (R_d^T q) . k.
    k_rot = inverse_rotate_query_split_half(k, -64.0)
    q_inv = inverse_rotate_query_split_half(q, 64.0)
    lhs = float((q[0, 0] @ k_rot[0, 10]).item())
    rhs = float((q_inv[0, 0] @ k[0, 10]).item())
    rope_err = abs(lhs - rhs)
    assert rope_err < 1e-4, f"RoPE identity violation: {rope_err}"

    token_texts = [" prose"] * n_tok
    token_texts[320] = " [mem:42]"
    token_texts[321] = " COBALT-XR7729"
    rep = evaluate_layer_selection(
        q,
        k,
        subpage_tokens=64,
        quant_bits=8,
        budgets=(0.25, 0.50, 0.75, 1.0),
        token_texts=token_texts,
        gold_pages=[5],
        protected_spans=extract_authorized_literal_spans("COBALT-XR7729"),
        seed=args.seed,
    )
    return {
        "schema": "mindfall.eval_kv_page_selection.v1",
        "mode": "synthetic_smoke",
        "rope_identity_abs_err": rope_err,
        "result": rep,
    }


def run_model_eval(args: argparse.Namespace) -> Dict[str, Any]:
    """Extract real post-RoPE Q & K once per query and evaluate subpage + token-level exact-span survival."""
    import torch
    from peft import PeftModel
    from transformers import AutoModelForImageTextToText, AutoTokenizer
    import approach2_p57_dual_channel as p57
    from approach2_p58_mongrel_kv import SCOPE_LAYERS
    from eval_approach1 import extract_expected_symbols
    from memory_protocol import hf_from_pretrained_attn_kwargs, resolve_hf_attn_implementation

    if args.scope not in SCOPE_LAYERS:
        raise ValueError(f"Unknown scope {args.scope!r}; available: {sorted(SCOPE_LAYERS)}")
    t0 = time.time()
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
    dtype = torch.bfloat16 if args.bf16 else torch.float32
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    base = AutoModelForImageTextToText.from_pretrained(
        args.model, dtype=dtype, **mm_attn_kw
    ).to(device)
    model = (
        PeftModel.from_pretrained(base, args.adapter_path, is_trainable=False)
        .merge_and_unload()
        .eval()
        if args.adapter_path
        else base.eval()
    )
    scope_layers = list(SCOPE_LAYERS[args.scope])
    rows = [json.loads(ln) for ln in Path(args.locked_eval).read_text(encoding="utf-8").splitlines() if ln.strip()]
    if args.max_queries > 0:
        rows = rows[: args.max_queries]

    manifest_by_qid: Optional[Dict[str, Dict[str, Any]]] = None
    if getattr(args, "retrieval_manifest", ""):
        manifest_by_qid = load_manifest_by_query_id(Path(args.retrieval_manifest))

    corpus_by_id: Optional[Dict[str, Dict[str, Any]]] = None
    if getattr(args, "corpus", ""):
        from memory_protocol import iter_jsonl

        corpus_by_id = {str(c.get("id")): c for c in iter_jsonl(Path(args.corpus)) if c.get("id") is not None}

    dec_layers = model.model.language_model.layers
    b_keys = [f"{b:.3f}" if b == 0.125 else f"{b:.2f}" for b in DEFAULT_BUDGETS]
    agg_mass: Dict[int, Dict[str, Dict[str, List[float]]]] = {
        sp: {bk: {p: [] for p in POLICIES} for bk in b_keys} for sp in DEFAULT_SUBPAGE_SIZES
    }
    agg_span_surv: Dict[int, Dict[str, Dict[str, List[float]]]] = {
        sp: {bk: {p: [] for p in POLICIES} for bk in b_keys} for sp in DEFAULT_SUBPAGE_SIZES
    }
    agg_all_surv: Dict[int, Dict[str, Dict[str, List[float]]]] = {
        sp: {bk: {p: [] for p in POLICIES} for bk in b_keys} for sp in DEFAULT_SUBPAGE_SIZES
    }
    contain_ok = {sp: 0 for sp in DEFAULT_SUBPAGE_SIZES}
    contain_tot = {sp: 0 for sp in DEFAULT_SUBPAGE_SIZES}

    # Token-level protected-span eviction baseline (max_span_len=20 vs 12 at budgets 256, 512).
    tok_evict_mass: Dict[str, Dict[str, List[float]]] = {
        str(msl): {str(tb): [] for tb in DEFAULT_TOKEN_EVICTION_BUDGETS} for msl in DEFAULT_MAX_SPAN_LENS
    }
    tok_evict_surv: Dict[str, Dict[str, List[float]]] = {
        str(msl): {str(tb): [] for tb in DEFAULT_TOKEN_EVICTION_BUDGETS} for msl in DEFAULT_MAX_SPAN_LENS
    }
    tok_evict_all: Dict[str, Dict[str, List[float]]] = {
        str(msl): {str(tb): [] for tb in DEFAULT_TOKEN_EVICTION_BUDGETS} for msl in DEFAULT_MAX_SPAN_LENS
    }
    tok_qr_mass: Dict[str, Dict[str, List[float]]] = {
        str(msl): {str(tb): [] for tb in DEFAULT_TOKEN_EVICTION_BUDGETS} for msl in DEFAULT_MAX_SPAN_LENS
    }
    tok_qr_surv: Dict[str, Dict[str, List[float]]] = {
        str(msl): {str(tb): [] for tb in DEFAULT_TOKEN_EVICTION_BUDGETS} for msl in DEFAULT_MAX_SPAN_LENS
    }
    tok_qr_all: Dict[str, Dict[str, List[float]]] = {
        str(msl): {str(tb): [] for tb in DEFAULT_TOKEN_EVICTION_BUDGETS} for msl in DEFAULT_MAX_SPAN_LENS
    }

    auth_hist_bins = {"1..10": 0, "11..20": 0, ">20": 0}
    auth_hist_max = 0
    auth_hist_total = 0
    gold_hist_bins = {"1..10": 0, "11..20": 0, ">20": 0}
    gold_hist_max = 0
    gold_hist_total = 0

    evaluated_queries = 0
    queries_with_gold_spans = 0
    skipped_queries = 0

    for row in rows:
        q_txt = extract_row_query_text(row)
        doc_txt = str(row.get("doc_txt") or row.get("gold_context") or "")
        q_asof = str(row["as_of_ts"]) if row.get("as_of_ts") is not None else None
        q_mode = "as_of" if q_asof is not None else "hybrid"
        if not doc_txt and manifest_by_qid is not None and row.get("query_id") is not None:
            m_entry = manifest_by_qid.get(str(row["query_id"]))
            if m_entry is not None and m_entry.get("hits"):
                packed = p57._pack_evidence_hits_within_budget(
                    list(m_entry["hits"]),
                    tokenizer,
                    mode=q_mode,
                    query=q_txt,
                    max_doc_tokens=args.max_doc_tokens,
                    use_chat_template=True,
                )
                doc_txt = str(packed.get("doc_txt") or "")
        if not doc_txt and corpus_by_id is not None and row.get("gold_ids"):
            gold_hits = [corpus_by_id[str(gid)] for gid in row["gold_ids"] if str(gid) in corpus_by_id]
            if gold_hits:
                packed = p57._pack_evidence_hits_within_budget(
                    gold_hits,
                    tokenizer,
                    mode=q_mode,
                    query=q_txt,
                    max_doc_tokens=args.max_doc_tokens,
                    use_chat_template=True,
                )
                doc_txt = str(packed.get("doc_txt") or "")
        if not doc_txt or not q_txt:
            skipped_queries += 1
            continue

        d_ids, q_ids = p57.build_paired_chat_token_ids(tokenizer, doc_txt, q_txt)
        if len(d_ids) < 64 or not q_ids:
            skipped_queries += 1
            continue
        d_ids = d_ids[: args.max_doc_tokens]
        full_ids = torch.tensor([d_ids + q_ids], dtype=torch.long, device=device)
        captured_qk: Dict[int, Tuple[Any, Any]] = {}
        hooks = []

        for li in scope_layers:
            attn = dec_layers[li].self_attn
            captured_qk[li] = (None, None)

            def _pre_hook(mod, args_t, kwargs_t, _li=li):
                hs = kwargs_t.get("hidden_states", args_t[0] if args_t else None)
                pe = kwargs_t.get("position_embeddings", args_t[1] if len(args_t) > 1 else None)
                if hs is None or pe is None:
                    return
                with torch.no_grad():
                    sh = (*hs.shape[:-1], -1, mod.head_dim)
                    cos, sin = pe
                    q_s = mod.q_norm(mod.q_proj(hs).view(sh))
                    k_s = mod.k_norm(mod.k_proj(hs).view(sh))
                    from transformers.models.gemma4.modeling_gemma4 import apply_rotary_pos_emb

                    q_s = apply_rotary_pos_emb(q_s, cos, sin, unsqueeze_dim=2).transpose(1, 2)
                    k_s = apply_rotary_pos_emb(k_s, cos, sin, unsqueeze_dim=2).transpose(1, 2)
                    captured_qk[_li] = (
                        q_s[0, :, len(d_ids) :, :].detach().cpu(),
                        k_s[0, :, : len(d_ids), :].detach().cpu(),
                    )

            hooks.append(attn.register_forward_pre_hook(_pre_hook, with_kwargs=True))
        try:
            with torch.no_grad():
                model(input_ids=full_ids, use_cache=False)
        finally:
            for h in hooks:
                h.remove()

        doc_tok_strs = [tokenizer.decode([tid]) for tid in d_ids]
        spans = extract_authorized_literal_spans(doc_txt)
        exp_ans = str(row.get("expected_answer") or "")
        raw_gold_syms = list(row.get("expected_symbols") or ())
        if not raw_gold_syms and exp_ans:
            raw_gold_syms = sorted(extract_expected_symbols(exp_ans))
        present_gold_syms = [s for s in raw_gold_syms if s and s in doc_txt]

        auth_intervals = locate_token_spans(doc_tok_strs, spans)
        ah = compute_span_length_histogram(auth_intervals)
        auth_hist_total += ah["count"]
        auth_hist_max = max(auth_hist_max, ah["max_len"])
        for k_b, v_b in ah["bins"].items():
            auth_hist_bins[k_b] += v_b

        gold_intervals = locate_token_spans(doc_tok_strs, present_gold_syms)
        gh = compute_span_length_histogram(gold_intervals)
        gold_hist_total += gh["count"]
        gold_hist_max = max(gold_hist_max, gh["max_len"])
        for k_b, v_b in gh["bins"].items():
            gold_hist_bins[k_b] += v_b
        if gold_intervals:
            queries_with_gold_spans += 1
        evaluated_queries += 1

        for li in scope_layers:
            qt, kt = captured_qk[li]
            if qt is None or kt is None:
                continue
            for sp in DEFAULT_SUBPAGE_SIZES:
                res = evaluate_layer_selection(
                    qt,
                    kt,
                    subpage_tokens=sp,
                    quant_bits=8,
                    budgets=DEFAULT_BUDGETS,
                    token_texts=doc_tok_strs,
                    protected_spans=spans,
                    gold_target_spans=present_gold_syms,
                    seed=args.seed,
                )
                contain_tot[sp] += 1
                if res["containment"]["ok"]:
                    contain_ok[sp] += 1
                for bk, pmap in res["by_budget"].items():
                    for pn, pv in pmap.items():
                        agg_mass[sp][bk][pn].append(pv["attention_mass_retained"])
                        if pv["exact_span_survival_rate"] is not None:
                            agg_span_surv[sp][bk][pn].append(float(pv["exact_span_survival_rate"]))
                        if pv["all_spans_survived"] is not None:
                            agg_all_surv[sp][bk][pn].append(1.0 if pv["all_spans_survived"] else 0.0)

            # Token-level protected-span eviction baseline (original position semantics).
            tok_mass = exact_token_attention_mass(qt, kt)
            for msl in DEFAULT_MAX_SPAN_LENS:
                for tb in DEFAULT_TOKEN_EVICTION_BUDGETS:
                    kept_toks = select_tokens_protected_span_eviction(
                        len(d_ids),
                        doc_tok_strs,
                        tb,
                        protected_spans=spans,
                        max_span_len=msl,
                        token_scores=tok_mass,
                    )
                    kept_set = set(kept_toks)
                    tok_evict_mass[str(msl)][str(tb)].append(sum(tok_mass[t] for t in kept_toks))
                    if gold_intervals:
                        sv = compute_exact_span_survival(gold_intervals, kept_set)
                        if sv["exact_span_survival_rate"] is not None:
                            tok_evict_surv[str(msl)][str(tb)].append(float(sv["exact_span_survival_rate"]))
                        if sv["all_spans_survived"] is not None:
                            tok_evict_all[str(msl)][str(tb)].append(1.0 if sv["all_spans_survived"] else 0.0)

                    kept_qr = select_tokens_query_ranked_dedup_atomic(
                        len(d_ids),
                        doc_tok_strs,
                        tb,
                        q_txt,
                        protected_spans=spans,
                        max_span_len=msl,
                        token_scores=tok_mass,
                    )
                    kept_qr_set = set(kept_qr)
                    tok_qr_mass[str(msl)][str(tb)].append(sum(tok_mass[t] for t in kept_qr))
                    if gold_intervals:
                        sv_qr = compute_exact_span_survival(gold_intervals, kept_qr_set)
                        if sv_qr["exact_span_survival_rate"] is not None:
                            tok_qr_surv[str(msl)][str(tb)].append(float(sv_qr["exact_span_survival_rate"]))
                        if sv_qr["all_spans_survived"] is not None:
                            tok_qr_all[str(msl)][str(tb)].append(1.0 if sv_qr["all_spans_survived"] else 0.0)

    if evaluated_queries == 0:
        raise RuntimeError(f"eval_kv_page_selection produced 0 evaluated queries (skipped={skipped_queries})")

    def _mean(xs: Sequence[float]) -> Optional[float]:
        return round(sum(xs) / len(xs), 5) if xs else None

    per_size: Dict[str, Any] = {}
    for sp in DEFAULT_SUBPAGE_SIZES:
        if contain_ok[sp] != contain_tot[sp]:
            raise RuntimeError(
                f"eval_kv_page_selection containment check failed at subpage_tokens={sp}: {contain_ok[sp]}/{contain_tot[sp]}"
            )
        per_size[str(sp)] = {
            "evaluated_layer_samples": contain_tot[sp],
            "containment_ok": f"{contain_ok[sp]}/{contain_tot[sp]}",
            "mean_attention_mass": {
                bk: {pn: _mean(vals) for pn, vals in pmap.items()}
                for bk, pmap in agg_mass[sp].items()
            },
            "mean_exact_span_survival_rate": {
                bk: {pn: _mean(vals) for pn, vals in pmap.items()}
                for bk, pmap in agg_span_surv[sp].items()
            },
            "mean_all_spans_survived_rate": {
                bk: {pn: _mean(vals) for pn, vals in pmap.items()}
                for bk, pmap in agg_all_surv[sp].items()
            },
        }

    tok_evict_out: Dict[str, Any] = {}
    tok_qr_out: Dict[str, Any] = {}
    for msl in DEFAULT_MAX_SPAN_LENS:
        msl_k = str(msl)
        tok_evict_out[f"max_span_len_{msl}"] = {
            str(tb): {
                "mean_attention_mass": _mean(tok_evict_mass[msl_k][str(tb)]),
                "mean_exact_span_survival_rate": _mean(tok_evict_surv[msl_k][str(tb)]),
                "mean_all_spans_survived_rate": _mean(tok_evict_all[msl_k][str(tb)]),
            }
            for tb in DEFAULT_TOKEN_EVICTION_BUDGETS
        }
        tok_qr_out[f"max_span_len_{msl}"] = {
            str(tb): {
                "mean_attention_mass": _mean(tok_qr_mass[msl_k][str(tb)]),
                "mean_exact_span_survival_rate": _mean(tok_qr_surv[msl_k][str(tb)]),
                "mean_all_spans_survived_rate": _mean(tok_qr_all[msl_k][str(tb)]),
            }
            for tb in DEFAULT_TOKEN_EVICTION_BUDGETS
        }

    return {
        "schema": "mindfall.eval_kv_page_selection.v2",
        "mode": "model",
        "scope": args.scope,
        "evaluated_queries": evaluated_queries,
        "queries_with_gold_spans": queries_with_gold_spans,
        "skipped_queries": skipped_queries,
        "retrieval_manifest": str(args.retrieval_manifest) if getattr(args, "retrieval_manifest", "") else None,
        "elapsed_s": round(time.time() - t0, 2),
        "span_token_length_histogram": {
            "authorized_spans": {"count": auth_hist_total, "max_len": auth_hist_max, "bins": auth_hist_bins},
            "present_gold_spans": {"count": gold_hist_total, "max_len": gold_hist_max, "bins": gold_hist_bins},
        },
        "by_subpage_tokens": per_size,
        "token_level_protected_span_eviction": tok_evict_out,
        "token_level_query_ranked_atomic_eviction": tok_qr_out,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Offline real-Q Tier-2 vs Tier-1 KV page selection eval")
    ap.add_argument("--synthetic-smoke", action="store_true")
    ap.add_argument("--model", default="nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-BF16")
    ap.add_argument(
        "--attn-implementation",
        default="auto",
        choices=("auto", "sdpa", "eager"),
        help="HF attention backend (auto selects sdpa unless output_attentions is needed)",
    )
    ap.add_argument("--adapter-path", default="")
    ap.add_argument("--locked-eval", default="")
    ap.add_argument("--retrieval-manifest", default="", help="Optional Rust retrieval manifest JSONL matched by query_id")
    ap.add_argument("--corpus", default="", help="Optional corpus JSONL fallback when --retrieval-manifest is omitted")
    ap.add_argument("--scope", default="fa_5_11_17_23")
    ap.add_argument("--max-queries", type=int, default=36)
    ap.add_argument("--max-doc-tokens", type=int, default=2048)
    ap.add_argument("--bf16", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rep = run_synthetic_smoke(args) if args.synthetic_smoke else run_model_eval(args)
    (out_dir / "kv_page_selection_report.json").write_text(json.dumps(rep, indent=2) + "\n")
    print(json.dumps(rep, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
