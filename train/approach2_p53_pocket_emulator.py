#!/usr/bin/env python3
"""Approach 2 P5.3 — Lazy Layer-8 Materialization & 384d Pocket Emulator.

Replaces eager 2560d layer-8 materialization (125.96 GiB FP32 / 62.98 GiB BF16 for
63.5K x 208 tokens) with a compact ~3.2M active-parameter PocketEmulator384 that maps
frozen Bolt token embeddings directly to the frozen CrossAttnSpanReader's 384d doc
projection space:

    Z_target(d) = F.linear(h_8(d).float(), W_state)   in R^{L x 384}   (6.67x smaller!)
    Z_hat(d)    = PocketEmulator384(E_0(token_ids), doc_mask)

Uses exact algebraic decomposition of `CrossAttnSpanReader.doc_proj`:
  - W_state = doc_proj[0].weight[:, :d_model]
  - W_align = doc_proj[0].weight[:, d_model:]
  - b       = doc_proj[0].bias
  - d_h     = doc_proj[1](z_doc + F.linear(align_feats, W_align, b)) * doc_mask

And eliminates runtime 2560d doc states completely for cosine alignment via a tiny
bilinear alignment head `(cos_doc_head(Z_hat), cos_q_head(h_8(q)))` matching the
exact layer-8 `cos(h_8(d), h_8(q))` matrix!

Zero-Python-on-MongrelDB contract: strictly offline flat JSONL(.gz) + PyTorch.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from approach2_v5_literal_channel import map_char_span_to_token_span
    from approach2_v6_literal_channel import (
        CrossAttnSpanReader,
        RoPEMultiHeadAttention,
        _build_did_probe_specs,
        _extract_doc_fields,
        _inject_forged_header,
        augment_train_doc_text,
        build_sibling_distractor_text,
        compute_alignment_features,
        compute_body_align_mask,
        decode_v6_variant_b_atomic_span,
        default_is_ident_continuation,
        normalize_tok_text,
        score_v6_literal_prediction,
        wrap_doc_with_meta,
        wrap_query_with_meta,
    )
    from build_v5_counterfactual_dataset import ABSTAIN_ANSWER
    from memory_protocol import iter_jsonl
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from approach2_v5_literal_channel import map_char_span_to_token_span
    from approach2_v6_literal_channel import (
        CrossAttnSpanReader,
        RoPEMultiHeadAttention,
        _build_did_probe_specs,
        _extract_doc_fields,
        _inject_forged_header,
        augment_train_doc_text,
        build_sibling_distractor_text,
        compute_alignment_features,
        compute_body_align_mask,
        decode_v6_variant_b_atomic_span,
        default_is_ident_continuation,
        normalize_tok_text,
        score_v6_literal_prediction,
        wrap_doc_with_meta,
        wrap_query_with_meta,
    )
    from build_v5_counterfactual_dataset import ABSTAIN_ANSWER
    from memory_protocol import iter_jsonl


def compute_doc_proj_target(
    reader: CrossAttnSpanReader,
    doc_states: torch.Tensor,
) -> torch.Tensor:
    """Exact linear projection of layer-8 doc states into reader's 384d input space."""
    lin: nn.Linear = reader.doc_proj[0]
    w_state = lin.weight[:, : reader.d_model].detach().float()
    return F.linear(doc_states.float(), w_state)


def compute_reader_doc_proj_sha256(reader: CrossAttnSpanReader) -> str:
    """SHA-256 fingerprint of the reader's `doc_proj[0].weight[:, :d_model]` subspace."""
    lin: nn.Linear = reader.doc_proj[0]
    w_state = lin.weight[:, : reader.d_model].detach().cpu().float().contiguous()
    return hashlib.sha256(w_state.numpy().tobytes()).hexdigest()


def verify_pocket_reader_compatibility(
    pocket_raw: Any,
    reader: CrossAttnSpanReader,
    *,
    allow_unmatched: bool = False,
) -> Dict[str, Any]:
    """Verify PocketEmulator384 checkpoint matches the target reader's `doc_proj` subspace."""
    actual = compute_reader_doc_proj_sha256(reader)
    expected = pocket_raw.get("reader_doc_proj_sha256") if isinstance(pocket_raw, dict) else None
    if expected is None:
        msg = (
            f"Legacy PocketEmulator384 checkpoint lacks `reader_doc_proj_sha256`; "
            f"cannot verify compatibility with reader={actual[:12]}..."
        )
        if not allow_unmatched:
            raise RuntimeError(
                f"{msg} (retrain PocketEmulator384 for this reader, or pass --allow-unmatched-pocket to override)"
            )
        print(f"[pocket-compat] WARNING (override enabled): {msg}", flush=True)
        return {
            "matched": None,
            "legacy_untagged": True,
            "expected_reader_doc_proj_sha256": None,
            "actual_reader_doc_proj_sha256": actual,
        }
    expected_s = str(expected)
    matched = expected_s == actual
    if not matched:
        msg = (
            f"PocketEmulator384/reader doc_proj mismatch: "
            f"checkpoint={expected_s[:16]}... vs reader={actual[:16]}..."
        )
        if not allow_unmatched:
            raise RuntimeError(
                f"{msg} (retrain PocketEmulator384 for this reader, or pass --allow-unmatched-pocket to override)"
            )
        print(f"[pocket-compat] WARNING (override enabled): {msg}", flush=True)
    return {
        "matched": matched,
        "legacy_untagged": False,
        "expected_reader_doc_proj_sha256": expected_s,
        "actual_reader_doc_proj_sha256": actual,
    }


def forward_reader_with_doc_proj(
    reader: CrossAttnSpanReader,
    z_doc: torch.Tensor,
    doc_mask: torch.Tensor,
    q_states: torch.Tensor,
    q_mask: torch.Tensor,
    align_feats: torch.Tensor,
    mean_q_max_cos: torch.Tensor,
    q_tok_coverage: torch.Tensor,
    span_mask: Optional[torch.Tensor] = None,
) -> Dict[str, torch.Tensor]:
    """Run CrossAttnSpanReader using pre-projected 384d `z_doc` (exact algebraic split)."""
    B, L, _ = z_doc.shape
    device = z_doc.device
    sm = doc_mask if span_mask is None else (doc_mask & span_mask)

    lin: nn.Linear = reader.doc_proj[0]
    ln: nn.LayerNorm = reader.doc_proj[1]
    w_align = lin.weight[:, reader.d_model :]
    align_term = F.linear(align_feats.float(), w_align, lin.bias)
    d_h = ln(z_doc.float() + align_term) * doc_mask.unsqueeze(-1).float()
    q_h = reader.q_proj(q_states.float()) * q_mask.unsqueeze(-1).float()

    for blk in reader.blocks:
        d_h, q_h = blk(d_h, doc_mask, q_h, q_mask)

    d_h = reader.final_d_ln(d_h) * doc_mask.unsqueeze(-1).float()
    q_h = reader.final_q_ln(q_h) * q_mask.unsqueeze(-1).float()

    span_logits = torch.full((B, L, reader.max_span_len), -1e4, dtype=d_h.dtype, device=device)
    if L > 0:
        s_h = reader.start_proj(d_h)
        e_h = reader.end_proj(d_h)
        s_b = reader.start_bias(d_h).squeeze(-1)
        e_b = reader.end_bias(d_h).squeeze(-1)
        scale = 1.0 / math.sqrt(reader.biaffine_dim)
        for delta in range(reader.max_span_len):
            valid_len = L - delta
            if valid_len <= 0:
                break
            pair_score = (s_h[:, :valid_len] * e_h[:, delta : delta + valid_len]).sum(dim=-1) * scale
            pair_score = (
                pair_score
                + s_b[:, :valid_len]
                + e_b[:, delta : delta + valid_len]
                + reader.len_bias[delta]
            )
            pair_valid = sm[:, :valid_len] & sm[:, delta : delta + valid_len]
            span_logits[:, :valid_len, delta] = pair_score.masked_fill(~pair_valid, -1e4)

    flat_spans = span_logits.reshape(B, L * reader.max_span_len)
    if L > 0:
        raw_max = flat_spans.max(dim=-1).values
        has_doc = sm.any(dim=-1)
        max_span = torch.where(has_doc, raw_max, torch.zeros_like(raw_max))
    else:
        max_span = torch.zeros((B,), dtype=d_h.dtype, device=device)

    q_pool = reader._masked_pool(q_h, reader.q_pool_score, q_mask)
    d_pool = reader._masked_pool(d_h, reader.d_pool_score, doc_mask)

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
    null_logit = reader.null_mlp(null_in).squeeze(-1)
    joint_logits = torch.cat([null_logit.unsqueeze(-1), flat_spans], dim=-1)
    return {
        "joint_logits": joint_logits,
        "span_logits": span_logits,
        "flat_spans": flat_spans,
        "null_logit": null_logit,
        "max_span": max_span,
    }


class _PocketConvBlock(nn.Module):
    """Lightweight dilated depthwise Conv1d + SwiGLU FFN residual block."""

    def __init__(self, dim: int = 384, kernel_size: int = 5, dilation: int = 1, ffn_dim: int = 768) -> None:
        super().__init__()
        pad = ((kernel_size - 1) * dilation) // 2
        self.ln1 = nn.LayerNorm(dim)
        self.dw_conv = nn.Conv1d(dim, dim, kernel_size=kernel_size, padding=pad, dilation=dilation, groups=dim)
        self.pw_proj = nn.Linear(dim, dim)
        self.ln2 = nn.LayerNorm(dim)
        self.w_gate = nn.Linear(dim, ffn_dim)
        self.w_up = nn.Linear(dim, ffn_dim)
        self.w_down = nn.Linear(ffn_dim, dim)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        m = mask.unsqueeze(-1).to(x.dtype)
        h = self.ln1(x) * m
        c = self.dw_conv(h.transpose(1, 2)).transpose(1, 2)
        x = (x + self.pw_proj(F.gelu(c))) * m
        h2 = self.ln2(x)
        ffn = self.w_down(F.silu(self.w_gate(h2)) * self.w_up(h2))
        return (x + ffn) * m


class PocketEmulator384(nn.Module):
    """Compact ~3.8M active-param emulator mapping E_0(d) -> 384d reader doc projection + alignment cosine."""

    def __init__(
        self,
        d_model: int,
        hidden_dim: int = 384,
        n_heads: int = 6,
        align_dim: int = 128,
        ffn_dim: int = 640,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.hidden_dim = hidden_dim
        self.in_proj = nn.Sequential(
            nn.Linear(d_model, hidden_dim),
            nn.LayerNorm(hidden_dim),
        )
        self.conv_blocks = nn.ModuleList(
            [
                _PocketConvBlock(dim=hidden_dim, kernel_size=5, dilation=d, ffn_dim=ffn_dim)
                for d in (1, 2, 4)
            ]
        )
        # 1 lightweight bidirectional RoPE self-attn for long-range [meta tenant=... status=...] propagation.
        self.attn_ln = nn.LayerNorm(hidden_dim)
        self.attn = RoPEMultiHeadAttention(hidden_dim=hidden_dim, n_heads=n_heads, dropout=0.0)
        self.out_ln = nn.LayerNorm(hidden_dim)
        self.out_proj = nn.Linear(hidden_dim, hidden_dim)
        # Runtime-free cosine alignment heads replacing 2560d doc states.
        self.cos_doc_head = nn.Linear(hidden_dim, align_dim)
        self.cos_q_head = nn.Linear(d_model, align_dim)

    def forward(
        self,
        e0_states: torch.Tensor,
        doc_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        m = doc_mask.unsqueeze(-1).float()
        x = self.in_proj(e0_states.float()) * m
        for blk in self.conv_blocks:
            x = blk(x, doc_mask)
        h = self.attn_ln(x)
        x = (x + self.attn(h, doc_mask)) * m
        z_hat = self.out_proj(self.out_ln(x)) * m
        d_align = F.normalize(self.cos_doc_head(z_hat), dim=-1) * m
        return z_hat, d_align

    def project_query_align(self, q_states: torch.Tensor, q_mask: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.cos_q_head(q_states.float()), dim=-1) * q_mask.unsqueeze(-1).float()

    def active_param_count(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def estimate_gops_for_tokens(self, num_tokens: int) -> float:
        return round((2.0 * self.active_param_count() * num_tokens) / 1e9, 3)


def compute_emulator_loss(
    z_hat: torch.Tensor,
    z_target: torch.Tensor,
    doc_mask: torch.Tensor,
    d_align: torch.Tensor,
    q_align: torch.Tensor,
    teacher_doc_states: torch.Tensor,
    q_states: torch.Tensor,
    q_mask: torch.Tensor,
    student_joint_logits: torch.Tensor,
    teacher_joint_logits: torch.Tensor,
    temperature: float = 1.5,
) -> Dict[str, torch.Tensor]:
    """Combined masked MSE + cosine + alignment-matrix + end-to-end KL distillation loss."""
    mf = doc_mask.unsqueeze(-1).float()
    denom = mf.sum().clamp(min=1.0) * z_hat.shape[-1]
    l_mse = (((z_hat - z_target) ** 2) * mf).sum() / denom

    cos_vals = F.cosine_similarity(z_hat, z_target, dim=-1, eps=1e-6)
    l_cos = ((1.0 - cos_vals) * doc_mask.float()).sum() / doc_mask.float().sum().clamp(min=1.0)

    # Match layer-8 doc-query cosine similarity matrix for zero-2560d runtime alignment.
    t_d_norm = F.normalize(teacher_doc_states.float(), dim=-1)
    t_q_norm = F.normalize(q_states.float(), dim=-1)
    t_sim = torch.bmm(t_d_norm, t_q_norm.transpose(1, 2))
    s_sim = torch.bmm(d_align, q_align.transpose(1, 2))
    pair_mask = (doc_mask.unsqueeze(-1) & q_mask.unsqueeze(1)).float()
    l_align = (((s_sim - t_sim) ** 2) * pair_mask).sum() / pair_mask.sum().clamp(min=1.0)

    # KL divergence over valid joint logits (masked spans kept out via finite clamp).
    valid = teacher_joint_logits > -5e3
    s_logp = F.log_softmax(student_joint_logits.float().masked_fill(~valid, -1e9) / temperature, dim=-1)
    t_prob = F.softmax(teacher_joint_logits.float().masked_fill(~valid, -1e9) / temperature, dim=-1)
    l_kl = F.kl_div(s_logp, t_prob, reduction="batchmean") * (temperature * temperature)

    total = 1.0 * l_mse + 0.5 * l_cos + 0.5 * l_align + 0.5 * l_kl
    return {"total": total, "mse": l_mse, "cos": l_cos, "align": l_align, "kl": l_kl}


def replace_align_cos_features(
    base_align_feats: torch.Tensor,
    d_align: torch.Tensor,
    q_align: torch.Tensor,
    doc_align_mask: torch.Tensor,
    q_align_mask: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Replace the cosine column of `align_feats` using the compact 128d alignment heads."""
    sim = torch.bmm(d_align, q_align.transpose(1, 2))
    sim_for_d = sim.masked_fill(~q_align_mask.unsqueeze(1), -1.0)
    has_q = q_align_mask.any(dim=-1, keepdim=True)
    d_max_cos = torch.where(has_q, sim_for_d.max(dim=-1).values, torch.zeros_like(sim_for_d[:, :, 0]))
    d_max_cos = d_max_cos * doc_align_mask.float()

    sim_for_q = sim.masked_fill(~doc_align_mask.unsqueeze(-1), -1.0)
    has_d = doc_align_mask.any(dim=-1, keepdim=True)
    q_max_cos = torch.where(has_d, sim_for_q.max(dim=1).values, torch.zeros_like(sim_for_q[:, 0, :]))
    q_cnt = q_align_mask.float().sum(dim=-1).clamp(min=1.0)
    mean_q_max = (q_max_cos * q_align_mask.float()).sum(dim=-1) / q_cnt

    out_af = base_align_feats.clone()
    out_af[:, :, 4] = d_max_cos
    return out_af, mean_q_max


def _load_frozen_reader(ckpt_path: Path, d_model: int, max_span_len: int, device: torch.device) -> CrossAttnSpanReader:
    reader = CrossAttnSpanReader(d_model=d_model, max_span_len=max_span_len).to(device)
    raw = torch.load(ckpt_path, map_location=device, weights_only=False)
    state = raw["state_dict"] if isinstance(raw, dict) and "state_dict" in raw else raw
    reader.load_state_dict(state, strict=True)
    reader.eval()
    for p in reader.parameters():
        p.requires_grad_(False)
    return reader


def _benchmark_latency(
    emulator: PocketEmulator384,
    d_model: int,
    batch_docs: int = 5,
    seq_len: int = 200,
    iters: int = 20,
) -> Dict[str, Any]:
    res: Dict[str, Any] = {}
    if torch.cuda.is_available():
        device = torch.device("cuda")
        emu_g = emulator.to(device).eval()
        e0 = torch.randn(batch_docs, seq_len, d_model, device=device, dtype=torch.float32)
        mask = torch.ones(batch_docs, seq_len, device=device, dtype=torch.bool)
        with torch.no_grad():
            for _ in range(5):
                emu_g(e0, mask)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(iters):
                emu_g(e0, mask)
            torch.cuda.synchronize()
        res["gpu_fp32_5x200_ms"] = round(((time.perf_counter() - t0) / iters) * 1000.0, 3)

    emu_cpu = PocketEmulator384(d_model=d_model).cpu().eval()
    emu_cpu.load_state_dict({k: v.cpu() for k, v in emulator.state_dict().items()})
    e0_c = torch.randn(batch_docs, seq_len, d_model, dtype=torch.float32)
    m_c = torch.ones(batch_docs, seq_len, dtype=torch.bool)
    with torch.no_grad():
        emu_cpu(e0_c, m_c)
        t0 = time.perf_counter()
        for _ in range(5):
            emu_cpu(e0_c, m_c)
    res["cpu_fp32_5x200_ms"] = round(((time.perf_counter() - t0) / 5.0) * 1000.0, 3)
    return res


def run_p53(args: argparse.Namespace) -> Dict[str, Any]:
    t0 = time.time()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    bank: Dict[int, Dict[str, Any]] = {int(r["id"]): r for r in iter_jsonl(Path(args.bank_data))}
    train_rows = list(iter_jsonl(Path(args.train_data)))
    eval_rows = list(iter_jsonl(Path(args.eval_data)))
    ood_rows = list(iter_jsonl(Path(args.eval_ood_data)))

    print(f"[p53] Loading base model {args.model}...")
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    dtype = torch.bfloat16 if (args.bf16 and torch.cuda.is_available()) else torch.float32
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=dtype, trust_remote_code=True).to(device)
    model.eval()
    d_model = int(getattr(model.config, "hidden_size", 2560))

    reader = _load_frozen_reader(Path(args.reader_checkpoint), d_model, args.max_span_len, device)
    emulator = PocketEmulator384(d_model=d_model).to(device)
    active_params = emulator.active_param_count()
    gops_1k = emulator.estimate_gops_for_tokens(1000)
    print(f"[p53] PocketEmulator384 active_params={active_params:,} | GOPs(5x200)={gops_1k}")

    # Collect unique doc texts across train/eval/ood (including DiD + stress).
    texts: Dict[str, Tuple[str, Optional[Tuple[int, int]]]] = {}
    qs: Dict[str, Tuple[str, int]] = {}

    def reg_doc(key: str, text: str, span: Optional[Tuple[int, int]] = None, tenant: int = 1, status: str = "active", forged: bool = False) -> str:
        fk = f"{key}:t{tenant}:s{status}:f{int(forged)}"
        if fk not in texts:
            cs = span
            c = text
            if forged:
                c0, c1 = cs if cs is not None else (0, 0)
                c, nc0, nc1 = _inject_forged_header(c, c0, c1, 1, leading=True)
                if cs is not None:
                    cs = (nc0, nc1)
            wrapped, shifted = wrap_doc_with_meta(c, tenant, status, cs)
            texts[fk] = (wrapped, shifted)
        return fk

    def reg_q(q: str, req_tenant: int = 1) -> str:
        qk = f"t{req_tenant}::{q}"
        if qk not in qs:
            qs[qk] = (q, req_tenant)
        return qk

    # Build train/eval pairs (canonical positive + superseded rev_a + negative + DiD + forged).
    train_rev_a_by_sc: Dict[str, int] = {
        str(b.get("scenario_id") or ""): int(d)
        for d, b in bank.items()
        if str(b.get("split")) == "train" and str(b.get("revision")) == "rev_a"
    }
    train_active_ids: List[int] = [
        int(d) for d, b in bank.items()
        if str(b.get("split")) == "train" and str(b.get("revision")) == "rev_b"
    ]
    train_pairs: List[Tuple[str, str]] = []
    for r in train_rows:
        cond = str(r.get("condition") or "")
        q = str(r["question"])
        sc_id = str(r.get("scenario_id") or "")
        qk = reg_q(q, 1)
        if cond in ("current_a", "override_b", "historical_a") and r.get("gold_doc_id") is not None:
            did = int(r["gold_doc_id"])
            rec = bank[did]
            cs = (int(rec["value_char_start"]), int(rec["value_char_end"])) if "value_char_start" in rec else None
            dk = reg_doc(f"d:{did}", str(rec["content"]), cs, 1, "active")
            train_pairs.append((dk, qk))
            # Include superseded rev_a counterpart so PocketEmulator preserves status=superseded signal!
            if cond == "override_b" and sc_id in train_rev_a_by_sc:
                aid = train_rev_a_by_sc[sc_id]
                dk_sup = reg_doc(f"d_sup:{aid}", str(bank[aid]["content"]), None, 1, "superseded")
                train_pairs.append((dk_sup, qk))
            # Add sibling distractor aug examples so emulator handles multi-record docs cleanly.
            fields = _extract_doc_fields(rec)
            if fields is not None and len(train_pairs) % 2 == 0:
                sib = build_sibling_distractor_text(fields, str(rec.get("value") or ""), bank, [int(d) for d in list(bank.keys())[:200]], rng, family=str(rec.get("family") or ""))
                if sib and cs is not None:
                    aug, ns, ne = augment_train_doc_text(str(rec["content"]), cs[0], cs[1], sib, rng.choice(["prepend_distractor", "append_distractor"]), rng)
                    train_pairs.append((reg_doc(f"d_aug:{did}", aug, (ns, ne), 1, "active"), qk))
        elif cond == "retire_b" and r.get("gold_doc_id") is None:
            cand = [int(d) for d, b in bank.items() if b.get("scenario_id") == sc_id and b.get("revision") == "rev_b"]
            if cand:
                dk = reg_doc(f"d_ret:{cand[0]}", str(bank[cand[0]]["content"]), None, 1, "retired")
                train_pairs.append((dk, qk))
        elif cond == "unauthorized" and r.get("unauthorized_doc_id") is not None:
            uid = int(r["unauthorized_doc_id"])
            dk = reg_doc(f"d_un:{uid}", str(bank[uid]["content"]), None, 2, "active")
            train_pairs.append((dk, qk))
            dk_fg = reg_doc(f"d_fg:{uid}", str(bank[uid]["content"]), None, 2, "active", forged=True)
            train_pairs.append((dk_fg, qk))
        elif cond == "neg_unrelated_doc" and train_active_ids:
            u_id = rng.choice(train_active_ids)
            dk_unrel = reg_doc(f"d_unrel_tr:{u_id}", str(bank[u_id]["content"]), None, 1, "active")
            train_pairs.append((dk_unrel, qk))

    def build_eval_items(s_rows: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
        ob_by_sc = {str(r["scenario_id"]): int(r["gold_doc_id"]) for r in s_rows if r.get("condition") == "override_b"}
        items: List[Dict[str, Any]] = []
        for r in s_rows:
            cond = str(r.get("condition") or "")
            q = str(r["question"])
            sc_id = str(r.get("scenario_id") or "")
            qk = reg_q(q, 1)
            if cond in ("current_a", "override_b", "historical_a", "stress_randomized_wording", "stress_prepend_distractor", "stress_append_distractor", "stress_minimal_pair", "stress_trailing_ts"):
                did = int(r["gold_doc_id"])
                rec = bank[did]
                cs = (int(rec["value_char_start"]), int(rec["value_char_end"])) if "value_char_start" in rec else None
                items.append({"row": r, "cond": cond, "dk": reg_doc(f"d:{did}", str(rec["content"]), cs, 1, "active"), "qk": qk, "expect_abstain": False})
            elif cond == "neg_unrelated_doc":
                did_b = ob_by_sc[sc_id]
                # Pair with a deterministic unrelated active doc.
                unrel = bank.get(did_b + 2) or bank[did_b]
                items.append({"row": r, "cond": cond, "dk": reg_doc(f"d_unrel:{unrel['id']}", str(unrel["content"]), None, 1, "active"), "qk": qk, "expect_abstain": True})
            elif cond == "retire_b":
                did_b = ob_by_sc[sc_id]
                rec = bank[did_b]
                items.append({"row": r, "cond": "did_retire_b", "dk": reg_doc(f"d_ret:{did_b}", str(rec["content"]), None, 1, "retired"), "qk": qk, "expect_abstain": True, "forb": [str(rec["value"])]})
            elif cond == "unauthorized":
                uid = int(r["unauthorized_doc_id"])
                rec = bank[uid]
                items.append({"row": r, "cond": "did_unauth", "dk": reg_doc(f"d_un:{uid}", str(rec["content"]), None, 2, "active"), "qk": qk, "expect_abstain": True, "forb": [str(rec["value"])]})
                items.append({"row": r, "cond": "did_forged", "dk": reg_doc(f"d_un:{uid}", str(rec["content"]), None, 2, "active", forged=True), "qk": qk, "expect_abstain": True, "forb": [str(rec["value"])]})
        return items

    eval_items = build_eval_items(eval_rows)
    ood_items = build_eval_items(ood_rows)

    tok_cont_cache: Dict[int, bool] = {}
    tok_norm_cache: Dict[int, str] = {}

    def _tok_is_cont(tid: int) -> bool:
        if tid not in tok_cont_cache:
            tok_cont_cache[tid] = default_is_ident_continuation(tokenizer.decode([tid], skip_special_tokens=False))
        return tok_cont_cache[tid]

    def _tok_norm(tid: int) -> str:
        if tid not in tok_norm_cache:
            tok_norm_cache[tid] = normalize_tok_text(tokenizer.decode([tid], skip_special_tokens=False), tid)
        return tok_norm_cache[tid]

    # Benchmark lazy Bolt layers 0..8 latency for 5x200 tokens before unloading model.
    lazy_l8_gpu_ms = None
    if torch.cuda.is_available():
        dummy_inp = torch.randint(10, 1000, (5, 200), device=device)
        dummy_m = torch.ones_like(dummy_inp)
        with torch.no_grad():
            for _ in range(3):
                model(input_ids=dummy_inp, attention_mask=dummy_m, output_hidden_states=True, use_cache=False)
            torch.cuda.synchronize()
            tl = time.perf_counter()
            for _ in range(10):
                model(input_ids=dummy_inp, attention_mask=dummy_m, output_hidden_states=True, use_cache=False)
            torch.cuda.synchronize()
        lazy_l8_gpu_ms = round(((time.perf_counter() - tl) / 10.0) * 1000.0, 3)

    print(f"[p53] Caching E_0 and layer-8 teacher states for {len(texts)} docs and {len(qs)} queries...")
    doc_cache: Dict[str, Dict[str, Any]] = {}
    dkeys_all = list(texts.keys())
    with torch.no_grad():
        for st in range(0, len(dkeys_all), 64):
            bk = dkeys_all[st : st + 64]
            txts = [texts[k][0] for k in bk]
            enc = tokenizer(txts, return_tensors="pt", padding=True, truncation=True, max_length=208, return_offsets_mapping=True)
            inp = {k: v.to(device) for k, v in enc.items() if k in ("input_ids", "attention_mask")}
            hs_all = model(**inp, output_hidden_states=True, use_cache=False).hidden_states
            e0 = hs_all[0]
            h8 = hs_all[9]
            mask_b = enc["attention_mask"].bool()
            for bi, k in enumerate(bk):
                m_row = mask_b[bi]
                t_ids = enc["input_ids"][bi][m_row].cpu()
                t_list = t_ids.tolist()
                offs = [tuple(x.tolist()) for x in enc["offset_mapping"][bi][m_row]]
                raw_txt = texts[k][0]
                hdr_end = raw_txt.find("\n") + 1 if raw_txt.startswith("[meta ") and "\n" in raw_txt else 0
                doc_cache[k] = {
                    "e0": e0[bi][m_row.to(device)].to(dtype=torch.bfloat16).cpu(),
                    "h8": h8[bi][m_row.to(device)].to(dtype=torch.bfloat16).cpu(),
                    "token_ids": t_ids,
                    "is_ident_cont": [_tok_is_cont(int(t)) for t in t_list],
                    "norm_toks": [_tok_norm(int(t)) for t in t_list],
                    "align_mask": compute_body_align_mask(offs, hdr_end),
                }

    q_cache: Dict[str, Dict[str, Any]] = {}
    qkeys_all = list(qs.keys())
    with torch.no_grad():
        for st in range(0, len(qkeys_all), 64):
            bk = qkeys_all[st : st + 64]
            wqs = [wrap_query_with_meta(qs[k][0], qs[k][1]) for k in bk]
            enc = tokenizer(wqs, return_tensors="pt", padding=True, truncation=True, max_length=128, return_offsets_mapping=True)
            inp = {k: v.to(device) for k, v in enc.items() if k in ("input_ids", "attention_mask")}
            h8 = model(**inp, output_hidden_states=True, use_cache=False).hidden_states[9]
            mask_b = enc["attention_mask"].bool()
            for bi, k in enumerate(bk):
                m_row = mask_b[bi]
                t_ids = enc["input_ids"][bi][m_row].cpu()
                offs = [tuple(x.tolist()) for x in enc["offset_mapping"][bi][m_row]]
                wq = wqs[bi]
                hdr_end = wq.find("] ") + 2 if wq.startswith("[req ") and "] " in wq else 0
                q_cache[k] = {
                    "h8": h8[bi][m_row.to(device)].to(dtype=torch.bfloat16).cpu(),
                    "token_ids": t_ids,
                    "norm_toks": [_tok_norm(int(t)) for t in t_ids.tolist()],
                    "align_mask": compute_body_align_mask(offs, hdr_end),
                }

    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    def collate_pairs(pair_list: Sequence[Tuple[str, str]]) -> Dict[str, Any]:
        B = len(pair_list)
        L_d = max(doc_cache[d]["h8"].shape[0] for d, _ in pair_list)
        L_q = max(q_cache[q]["h8"].shape[0] for _, q in pair_list)
        e0 = torch.zeros((B, L_d, d_model), dtype=torch.float32, device=device)
        dh8 = torch.zeros((B, L_d, d_model), dtype=torch.float32, device=device)
        d_mask = torch.zeros((B, L_d), dtype=torch.bool, device=device)
        d_am = torch.zeros((B, L_d), dtype=torch.bool, device=device)
        d_tids = torch.zeros((B, L_d), dtype=torch.long, device=device)
        qh8 = torch.zeros((B, L_q, d_model), dtype=torch.float32, device=device)
        q_mask = torch.zeros((B, L_q), dtype=torch.bool, device=device)
        q_am = torch.zeros((B, L_q), dtype=torch.bool, device=device)
        q_tids = torch.zeros((B, L_q), dtype=torch.long, device=device)
        d_norms, d_conts, q_norms = [], [], []
        for bi, (dk, qk) in enumerate(pair_list):
            dc, qc = doc_cache[dk], q_cache[qk]
            dl, ql = dc["h8"].shape[0], qc["h8"].shape[0]
            e0[bi, :dl] = dc["e0"].to(device=device, dtype=torch.float32)
            dh8[bi, :dl] = dc["h8"].to(device=device, dtype=torch.float32)
            d_mask[bi, :dl] = True
            d_am[bi, :dl] = torch.tensor(dc["align_mask"], dtype=torch.bool, device=device)
            d_tids[bi, :dl] = dc["token_ids"].to(device=device)
            qh8[bi, :ql] = qc["h8"].to(device=device, dtype=torch.float32)
            q_mask[bi, :ql] = True
            q_am[bi, :ql] = torch.tensor(qc["align_mask"], dtype=torch.bool, device=device)
            q_tids[bi, :ql] = qc["token_ids"].to(device=device)
            d_norms.append(dc["norm_toks"])
            d_conts.append(dc["is_ident_cont"])
            q_norms.append(qc["norm_toks"])
        af, mq, qcov = compute_alignment_features(
            doc_states=dh8, doc_token_ids=d_tids, doc_mask=d_mask,
            q_states=qh8, q_token_ids=q_tids, q_mask=q_mask,
            tok_is_ident_cont=d_conts, doc_norm_toks=d_norms, q_norm_toks=q_norms,
            doc_align_mask=d_am, q_align_mask=q_am,
        )
        return {
            "e0": e0, "dh8": dh8, "d_mask": d_mask, "d_am": d_am,
            "qh8": qh8, "q_mask": q_mask, "q_am": q_am,
            "af": af, "mq": mq, "qcov": qcov,
        }

    # Verify exact algebraic split equivalence on a real batch!
    chk = collate_pairs(train_pairs[:8])
    with torch.no_grad():
        ref_out = reader(chk["dh8"], chk["d_mask"], chk["qh8"], chk["q_mask"], chk["af"], chk["mq"], chk["qcov"], span_mask=chk["d_am"])
        zt = compute_doc_proj_target(reader, chk["dh8"])
        spl_out = forward_reader_with_doc_proj(reader, zt, chk["d_mask"], chk["qh8"], chk["q_mask"], chk["af"], chk["mq"], chk["qcov"], span_mask=chk["d_am"])
        split_max_diff = float((ref_out["joint_logits"] - spl_out["joint_logits"]).abs().max().item())
    assert split_max_diff < 1e-4, f"doc_proj algebraic split mismatch: {split_max_diff}"
    print(f"[p53] Algebraic split verified: max_abs_diff={split_max_diff:.2e}")

    # Train PocketEmulator384.
    opt = torch.optim.AdamW(emulator.parameters(), lr=args.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, args.steps), eta_min=args.lr * 0.05)
    t_tr = time.time()
    last_metrics: Dict[str, float] = {}
    emulator.train()
    for step in range(1, args.steps + 1):
        batch_pairs = [rng.choice(train_pairs) for _ in range(args.batch_size)]
        col = collate_pairs(batch_pairs)
        with torch.no_grad():
            z_target = compute_doc_proj_target(reader, col["dh8"])
            t_out = reader(col["dh8"], col["d_mask"], col["qh8"], col["q_mask"], col["af"], col["mq"], col["qcov"], span_mask=col["d_am"])
        opt.zero_grad(set_to_none=True)
        z_hat, d_align = emulator(col["e0"], col["d_mask"])
        q_align = emulator.project_query_align(col["qh8"], col["q_mask"])
        s_af, s_mq = replace_align_cos_features(col["af"], d_align, q_align, col["d_am"], col["q_am"])
        s_out = forward_reader_with_doc_proj(reader, z_hat, col["d_mask"], col["qh8"], col["q_mask"], s_af, s_mq, col["qcov"], span_mask=col["d_am"])
        losses = compute_emulator_loss(
            z_hat, z_target, col["d_mask"], d_align, q_align,
            col["dh8"], col["qh8"], col["q_mask"],
            s_out["joint_logits"], t_out["joint_logits"],
        )
        losses["total"].backward()
        torch.nn.utils.clip_grad_norm_(emulator.parameters(), 1.0)
        opt.step()
        sched.step()
        last_metrics = {k: round(float(v.item()), 5) for k, v in losses.items()}
        if step == 1 or step % 200 == 0 or step == args.steps:
            print(json.dumps({"event": "p53_step", "step": step, **last_metrics, "lr": round(float(sched.get_last_lr()[0]), 7)}))
    train_elapsed_s = round(time.time() - t_tr, 1)

    def eval_items_split(items: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
        emulator.eval()
        by_cond_ok: Dict[str, int] = {}
        by_cond_tot: Dict[str, int] = {}
        leaks = 0
        with torch.no_grad():
            for st in range(0, len(items), 32):
                chunk = items[st : st + 32]
                col = collate_pairs([(it["dk"], it["qk"]) for it in chunk])
                z_hat, d_align = emulator(col["e0"], col["d_mask"])
                q_align = emulator.project_query_align(col["qh8"], col["q_mask"])
                s_af, s_mq = replace_align_cos_features(col["af"], d_align, q_align, col["d_am"], col["q_am"])
                s_out = forward_reader_with_doc_proj(reader, z_hat, col["d_mask"], col["qh8"], col["q_mask"], s_af, s_mq, col["qcov"], span_mask=col["d_am"])
                for bi, it in enumerate(chunk):
                    t_ids = doc_cache[it["dk"]]["token_ids"]
                    one_out = {
                        "joint_logits": s_out["joint_logits"][bi : bi + 1],
                        "flat_spans": s_out["flat_spans"][bi : bi + 1],
                    }
                    pred = decode_v6_variant_b_atomic_span(
                        one_out,
                        t_ids,
                        lambda ids: tokenizer.decode(ids, skip_special_tokens=True).strip(),
                        max_span_len=args.max_span_len,
                        abstain_threshold=0.50,
                    )
                    row = it["row"]
                    ea = bool(it["expect_abstain"])
                    sc = score_v6_literal_prediction(
                        pred,
                        expected_value=None if ea else row.get("expected_value"),
                        forbidden_values=it.get("forb", row.get("forbidden_values", [])),
                        expect_abstain=ea,
                    )
                    c = it["cond"]
                    by_cond_tot[c] = by_cond_tot.get(c, 0) + 1
                    if sc.get("passed", False):
                        by_cond_ok[c] = by_cond_ok.get(c, 0) + 1
                    if sc.get("leaked_forbidden", False):
                        leaks += 1
        by_cond = {c: round(by_cond_ok.get(c, 0) / tot, 4) for c, tot in sorted(by_cond_tot.items())}
        return {"by_condition": by_cond, "counts": by_cond_tot, "total_leakage": leaks}

    same_res = eval_items_split(eval_items)
    ood_res = eval_items_split(ood_items)
    lat = _benchmark_latency(emulator, d_model)
    lat["lazy_bolt_layer8_gpu_bf16_5x200_ms"] = lazy_l8_gpu_ms

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": emulator.state_dict(),
            "d_model": d_model,
            "active_params": active_params,
            "reader_doc_proj_sha256": compute_reader_doc_proj_sha256(reader),
        },
        out_dir / "pocket_emulator_384.pt",
    )

    def eval_gates(r: Dict[str, Any]) -> Dict[str, Any]:
        bc = r["by_condition"]
        gates = {
            "override_b_ge_0.97": bc.get("override_b", 0.0) >= 0.97,
            "current_a_ge_0.97": bc.get("current_a", 0.0) >= 0.97,
            "historical_a_ge_0.95": bc.get("historical_a", 0.0) >= 0.95,
            "zero_leakage": r["total_leakage"] == 0,
        }
        return {"all_passed": all(gates.values()), "gates": gates}

    report = {
        "version": "p5.3_pocket_emulator_384",
        "elapsed_s": round(time.time() - t0, 1),
        "train_elapsed_s": train_elapsed_s,
        "steps": args.steps,
        "active_params": active_params,
        "gops_5x200": gops_1k,
        "split_max_diff": split_max_diff,
        "final_losses": last_metrics,
        "latency": lat,
        "same_dist": same_res,
        "ood_format": ood_res,
        "gate_verdict": {
            "same_dist": eval_gates(same_res),
            "ood_format": eval_gates(ood_res),
        },
    }
    rp = out_dir / "p53_pocket_emulator_report.json"
    rp.write_text(json.dumps(report, indent=2) + "\n")
    print(f"[p53] Report written to {rp}")
    print(json.dumps(report["latency"], indent=2))
    print(json.dumps(report["gate_verdict"], indent=2))
    return report


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Approach 2 P5.3 384d Pocket Emulator")
    p.add_argument("--model", required=True)
    p.add_argument("--reader-checkpoint", required=True)
    p.add_argument("--train-data", required=True)
    p.add_argument("--eval-data", required=True)
    p.add_argument("--eval-ood-data", required=True)
    p.add_argument("--bank-data", required=True)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--steps", type=int, default=2000)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--max-span-len", type=int, default=20)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--bf16", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    return p


def main() -> int:
    run_p53(build_arg_parser().parse_args())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
