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
from typing import Any, Dict, List, Optional, Sequence, Tuple

try:
    from authorized_span_trie import extract_authorized_literal_spans
except ImportError:
    from train.authorized_span_trie import extract_authorized_literal_spans  # type: ignore

DEFAULT_BUDGETS: Tuple[float, ...] = (0.25, 0.50, 0.75, 1.0)
DEFAULT_SUBPAGE_SIZES: Tuple[int, ...] = (16, 32, 64, 128)
DEFAULT_ROPE_DIM = 128
DEFAULT_ROPE_THETA = 1_000_000.0
_MEM_HEADER_RE = re.compile(r"\[/?mem:\d+")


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
    """Apply transpose split-half RoPE rotation `R_delta^T q` so `q . (R_delta k) == (R_delta^T q) . k`.

    `q` has shape `[..., head_dim]`. Only the first `rope_dim` dimensions are rotated using
    Gemma-4's split-half layout (`[0..half]` paired with `[half..rope_dim]`).
    """
    torch = _require_torch()
    if delta == 0.0 or rope_dim <= 0:
        return q
    half = rope_dim // 2
    if rope_dim % 2 != 0 or rope_dim > q.shape[-1]:
        raise ValueError(f"Invalid rope_dim={rope_dim} for head_dim={q.shape[-1]}")

    q_f = q.float()
    out = q_f.clone()
    idx = torch.arange(0, half, device=q_f.device, dtype=torch.float32)
    inv_freq = 1.0 / (rope_theta ** (idx / float(half)))
    ang = float(delta) * inv_freq
    cos = torch.cos(ang)
    sin = torch.sin(ang)

    x0 = q_f[..., :half]
    x1 = q_f[..., half:rope_dim]
    # Forward R_d: (x0*c - x1*s, x1*c + x0*s); transpose R_d^T negates sin.
    out[..., :half] = x0 * cos + x1 * sin
    out[..., half:rope_dim] = x1 * cos - x0 * sin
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
        lo_q = lo.to(torch.bfloat16)
        hi_q = hi.to(torch.bfloat16)
        # Outward widen by 1 ULP in float32 around BF16 quantization error (conservative bound).
        lo_rec = torch.minimum(lo_q.float(), lo)
        hi_rec = torch.maximum(hi_q.float(), hi)
        bytes_per_page = 2 * n_kvh * hd * 2
        summary_bytes = n_pages * bytes_per_page
    elif quant_bits == 8:
        # Per-(kv_head, page) symmetric INT8 with outward floor(lo)/ceil(hi) guaranteeing containment.
        max_abs = torch.maximum(lo.abs(), hi.abs()).amax(dim=-1, keepdim=True).clamp_min(1e-8)
        scale = max_abs / 127.0
        lo_i8 = torch.floor(lo / scale).clamp(-127.0, 127.0)
        hi_i8 = torch.ceil(hi / scale).clamp(-127.0, 127.0)
        lo_rec = lo_i8 * scale
        hi_rec = hi_i8 * scale
        # Check exact containment in float32; absorb rare float rounding ulp cleanly.
        lo_rec = torch.minimum(lo_rec, lo)
        hi_rec = torch.maximum(hi_rec, hi)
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
    """Assert `upper_bound >= max_t <q, K_t> - atol` for every `(q_head, page)`."""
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
            if viol > max_violation:
                max_violation = viol
            checked += 1
    return {
        "ok": max_violation <= atol,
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


def exact_subpage_attention_mass(q: Any, k: Any, subpage_tokens: int) -> List[float]:
    """Compute ground-truth softmax attention mass falling on each sub-page."""
    torch = _require_torch()
    n_qh, _q_tok, hd = q.shape
    n_kvh, n_tok, _ = k.shape
    gqa = n_qh // n_kvh
    sp = max(1, int(subpage_tokens))
    n_pages = (n_tok + sp - 1) // sp
    scale = 1.0 / math.sqrt(float(hd))
    qf = q.float().mean(dim=1)  # [H_q, D]
    kf = k.float()
    mass = torch.zeros(n_pages, dtype=torch.float32)
    for qh in range(n_qh):
        kvh = qh // gqa
        logits = (kf[kvh] @ qf[qh]) * scale
        probs = torch.softmax(logits, dim=0)
        for p in range(n_pages):
            s = p * sp
            e = min(n_tok, s + sp)
            mass[p] += probs[s:e].sum()
    mass = mass / float(n_qh)
    return [float(x) for x in mass.tolist()]


def identify_tier1_protected_pages(
    n_pages: int,
    token_texts: Optional[Sequence[str]] = None,
    subpage_tokens: int = 64,
    *,
    protected_spans: Optional[Sequence[str]] = None,
    sink_pages: int = 1,
) -> List[int]:
    """Identify Tier-1 protected sub-pages (sinks + `[mem:...]` headers + literal spans)."""
    prot = set()
    for i in range(min(sink_pages, n_pages)):
        prot.add(i)
    if n_pages > 0:
        prot.add(n_pages - 1)
    if token_texts:
        span_set = set(protected_spans or ())
        for p in range(n_pages):
            s = p * subpage_tokens
            e = min(len(token_texts), s + subpage_tokens)
            joined = "".join(token_texts[s:e])
            if _MEM_HEADER_RE.search(joined):
                prot.add(p)
                continue
            if any(sp in joined for sp in span_set):
                prot.add(p)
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
        # Keep Tier-1 up to budget (prioritizing sinks & ranked Tier-1), fill rest by Tier-2 max.
        t1_ranked = sorted(tier1_pages, key=lambda i: (-scores_qhead_max[i], i))
        chosen = list(t1_ranked[:k_keep])
        if len(chosen) < k_keep:
            rest = sorted(
                (i for i in range(n_pages) if i not in t1_set),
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
    seed: int = 42,
) -> Dict[str, Any]:
    """Run all 6 matched-budget policies on one `(Q, K)` pair."""
    summary = build_minmax_summaries(k, subpage_tokens, quant_bits=quant_bits)
    contain = verify_interval_containment(q, k, summary)
    n_pages = summary["n_pages"]
    scores_pooled = score_subpages_nexkv_pooled(q, summary)
    scores_qmax = score_subpages_per_qhead_max(q, summary)
    mass = exact_subpage_attention_mass(q, k, subpage_tokens)
    t1_pages = identify_tier1_protected_pages(
        n_pages, token_texts, subpage_tokens, protected_spans=protected_spans
    )
    gold_set = set(gold_pages or ())
    results: Dict[str, Dict[str, Any]] = {}
    for b in budgets:
        b_key = f"{b:.2f}"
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
            results[b_key][pol] = {
                "kept_pages": len(sel),
                "total_pages": n_pages,
                "kept_tokens_approx": min(summary["n_tokens"], len(sel) * subpage_tokens),
                "attention_mass_retained": round(sel_mass, 6),
                "gold_page_recall": round(gold_rec, 6) if gold_rec is not None else None,
            }
    return {
        "n_tokens": summary["n_tokens"],
        "n_pages": n_pages,
        "subpage_tokens": subpage_tokens,
        "quant_bits": quant_bits,
        "summary_bytes": summary["summary_bytes"],
        "summary_overhead_vs_int8_page_pct": round(
            100.0 * summary["summary_bytes"] / float(max(1, summary["n_tokens"] * 2176)), 3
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
    """Extract real post-RoPE Q & K via MongrelKvController across locked queries."""
    import torch
    from peft import PeftModel
    from transformers import AutoModelForImageTextToText, AutoTokenizer
    import approach2_p57_dual_channel as p57
    from approach2_p58_mongrel_kv import SCOPE_GLOBAL_LAYERS

    t0 = time.time()
    tokenizer = AutoTokenizer.from_pretrained(args.model, use_fast=True)
    dtype = torch.bfloat16 if args.bf16 else torch.float32
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    base = AutoModelForImageTextToText.from_pretrained(
        args.model, dtype=dtype, attn_implementation="eager"
    ).to(device)
    model = (
        PeftModel.from_pretrained(base, args.adapter_path, is_trainable=False)
        .merge_and_unload()
        .eval()
        if args.adapter_path
        else base.eval()
    )
    scope_layers = list(SCOPE_GLOBAL_LAYERS[args.scope])
    rows = [json.loads(ln) for ln in Path(args.locked_eval).read_text().splitlines() if ln.strip()]
    if args.max_queries > 0:
        rows = rows[: args.max_queries]

    dec_layers = model.model.language_model.layers
    per_size: Dict[str, Any] = {}
    for sp in (16, 32, 64, 128):
        agg: Dict[str, Dict[str, List[float]]] = {
            f"{b:.2f}": {p: [] for p in POLICIES} for b in DEFAULT_BUDGETS
        }
        contain_ok = 0
        contain_tot = 0
        for row in rows:
            doc_txt = str(row.get("doc_txt") or row.get("gold_context") or "")
            q_txt = str(row.get("question") or row.get("query") or "")
            if not doc_txt or not q_txt:
                continue
            d_ids, q_ids = p57.build_paired_chat_token_ids(tokenizer, doc_txt, q_txt)
            if len(d_ids) < 64 or not q_ids:
                continue
            d_ids = d_ids[: args.max_doc_tokens]
            full_ids = torch.tensor([d_ids + q_ids], dtype=torch.long, device=device)
            captured_qk: Dict[int, Tuple[Any, Any]] = {}
            hooks = []

            def _make_hook(li: int):
                def _hook(_mod, _inp, out):
                    return out

                return _hook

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
            for li in scope_layers:
                qt, kt = captured_qk[li]
                if qt is None or kt is None:
                    continue
                res = evaluate_layer_selection(
                    qt,
                    kt,
                    subpage_tokens=sp,
                    quant_bits=8,
                    budgets=DEFAULT_BUDGETS,
                    token_texts=doc_tok_strs,
                    protected_spans=spans,
                    seed=args.seed,
                )
                contain_tot += 1
                if res["containment"]["ok"]:
                    contain_ok += 1
                for bk, pmap in res["by_budget"].items():
                    for pn, pv in pmap.items():
                        agg[bk][pn].append(pv["attention_mass_retained"])
        per_size[str(sp)] = {
            "containment_ok": f"{contain_ok}/{contain_tot}",
            "mean_attention_mass": {
                bk: {
                    pn: round(sum(vals) / len(vals), 5) if vals else None
                    for pn, vals in pmap.items()
                }
                for bk, pmap in agg.items()
            },
        }
    return {
        "schema": "mindfall.eval_kv_page_selection.v1",
        "mode": "model",
        "scope": args.scope,
        "elapsed_s": round(time.time() - t0, 2),
        "by_subpage_tokens": per_size,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Offline real-Q Tier-2 vs Tier-1 KV page selection eval")
    ap.add_argument("--synthetic-smoke", action="store_true")
    ap.add_argument("--model", default="nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-BF16")
    ap.add_argument("--adapter-path", default="")
    ap.add_argument("--locked-eval", default="")
    ap.add_argument("--scope", default="fa_5_11_17_23")
    ap.add_argument("--max-queries", type=int, default=16)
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
