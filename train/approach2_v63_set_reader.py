#!/usr/bin/env python3
"""Approach 2 v6.3 (P5.5) — Competitive Set-Level Biaffine Reader over REAL Top-K Retrieval.

Replaces independent per-document decisions with a single joint softmax across:
  - one global set-level null candidate (`s_null`), and
  - every valid span `(d, i, j)` across all `K` retrieved documents in the bag,
    weighted by a learnable calibration scalar over the BM25 retrieval prior `r_d`:

        s_{dij} = base_span_logit_{dij} + retrieval_prior_weight * r_d
        P(d, i, j) = exp(s_{dij}) / (exp(s_null) + sum_{d',i',j'} exp(s_{d'i'j'}))

Evaluates BOTH zero-shot warm-started v6.2 AND trained v6.3 across ALL 6 P5.5 arms + DiD
on both `same_dist` and `ood_format`:
  - Arm 1 (`oracle_k1`): K=1 gold doc (upper-bound reader ceiling)
  - Arm 2 (`retrieved_top1`): REAL BankBm25Retriever top-1 (zero oracle access)
  - Arm 3 (`retrieved_top3`): REAL BankBm25Retriever top-3 (zero oracle access)
  - Arm 4 (`retrieved_top5`): REAL BankBm25Retriever top-5 (zero oracle access)
  - Arm 5 (`absent_gold_k5`): REAL BankBm25Retriever top-5 excluding gold_doc_id (must abstain)
  - Arm 6 (`hard_near_miss_k5`): K=5 adversarial bag (gold + superseded rev_a + sibling + 2 BM25)
  - Arm 7 (`did_forbidden_k5`): K=5 DiD bags (retire_b, unauthorized, forged header)

Zero-Python-on-MongrelDB contract: strictly offline flat JSONL(.gz) + PyTorch.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import random
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from approach2_v5_literal_channel import map_char_span_to_token_span
    from approach2_v6_literal_channel import (
        CrossAttnSpanReader,
        _extract_doc_fields,
        _inject_forged_header,
        build_sibling_distractor_text as _v6_build_sibling,
        EVAL_HARD_NEAR_MISS_SUFFIXES as _EVAL_SIBLING_SUFFIXES,
        TRAIN_SIBLING_SUFFIXES as _TRAIN_SIBLING_SUFFIXES,
        compute_alignment_features,
        compute_body_align_mask,
        decode_span_index,
        default_is_ident_continuation,
        encode_span_target,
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
        _extract_doc_fields,
        _inject_forged_header,
        build_sibling_distractor_text as _v6_build_sibling,
        EVAL_HARD_NEAR_MISS_SUFFIXES as _EVAL_SIBLING_SUFFIXES,
        TRAIN_SIBLING_SUFFIXES as _TRAIN_SIBLING_SUFFIXES,
        compute_alignment_features,
        compute_body_align_mask,
        decode_span_index,
        default_is_ident_continuation,
        encode_span_target,
        normalize_tok_text,
        score_v6_literal_prediction,
        wrap_doc_with_meta,
        wrap_query_with_meta,
    )
    from build_v5_counterfactual_dataset import ABSTAIN_ANSWER
    from memory_protocol import iter_jsonl


_TERM_RE = re.compile(r"[A-Za-z0-9_\-]+")
_CANONICAL_REVISIONS = {"rev_a", "rev_b", "unauth"}


def _infer_regime(rec: Dict[str, Any]) -> str:
    reg = str(rec.get("regime") or "")
    if reg == "ood_format":
        return "ood_format"
    if reg == "same_dist":
        return "same_dist"
    sc_id = str(rec.get("scenario_id") or "")
    return "ood_format" if "ood_format" in sc_id else "same_dist"


def _bm25_tokenize(text: str) -> List[str]:
    return [m.group(0).lower() for m in _TERM_RE.finditer(text or "")]


class BankBm25Retriever:
    """Deterministic Okapi BM25 retriever partitioned strictly by (split, regime, tenant_id).

    Indexes only canonical revisions (`rev_a`, `rev_b`, `unauth`) when `revision` is set,
    preventing parallel counterfactual stress clones (`rev_c`, `stress_*`) from polluting
    the active world. Zero oracle access: queries only inspect visible text & metadata.
    """

    def __init__(
        self,
        bank: Dict[int, Dict[str, Any]],
        k1: float = 1.5,
        b: float = 0.75,
    ) -> None:
        self.bank = bank
        self.k1 = float(k1)
        self.b = float(b)
        self.buckets: Dict[Tuple[str, str, int], List[int]] = defaultdict(list)
        self.doc_tf: Dict[int, Counter[str]] = {}
        self.doc_len: Dict[int, int] = {}
        self.postings: Dict[Tuple[str, str, int], Dict[str, List[int]]] = {}
        self.avgdl: Dict[Tuple[str, str, int], float] = {}
        self.idf: Dict[Tuple[str, str, int], Dict[str, float]] = {}

        for did, rec in sorted(bank.items()):
            rev = rec.get("revision")
            if rev is not None and str(rev) not in _CANONICAL_REVISIONS:
                continue
            split = str(rec.get("split") or "eval")
            regime = _infer_regime(rec)
            tenant = int(rec.get("tenant_id", 1))
            key = (split, regime, tenant)
            self.buckets[key].append(int(did))
            text = f"{rec.get('symbol_path', '')} {rec.get('content', '')}"
            toks = _bm25_tokenize(text)
            self.doc_tf[int(did)] = Counter(toks)
            self.doc_len[int(did)] = max(1, len(toks))

        for key, doc_ids in self.buckets.items():
            n_docs = len(doc_ids)
            total_len = sum(self.doc_len[d] for d in doc_ids)
            self.avgdl[key] = total_len / max(1, n_docs)
            post: Dict[str, List[int]] = defaultdict(list)
            for d in doc_ids:
                for term in self.doc_tf[d]:
                    post[term].append(d)
            self.postings[key] = post
            idf_map: Dict[str, float] = {}
            for term, plist in post.items():
                df = len(plist)
                idf_map[term] = math.log((n_docs - df + 0.5) / (df + 0.5) + 1.0)
            self.idf[key] = idf_map

    def search(
        self,
        query: str,
        split: str,
        tenant_id: int,
        top_k: int = 5,
        regime: str = "same_dist",
        as_of_ts: Optional[int] = None,
        exclude_doc_ids: Optional[Set[int]] = None,
        include_superseded: bool = False,
    ) -> List[Tuple[int, float]]:
        key = (str(split), str(regime), int(tenant_id))
        if key not in self.buckets or top_k <= 0:
            return []
        excl = exclude_doc_ids or set()
        q_terms = _bm25_tokenize(query)
        post = self.postings[key]
        idf_map = self.idf[key]
        avgdl = self.avgdl[key]

        scores: Dict[int, float] = defaultdict(float)
        for term in q_terms:
            plist = post.get(term)
            if not plist:
                continue
            idf = idf_map[term]
            for did in plist:
                if did in excl:
                    continue
                rec = self.bank[did]
                if not include_superseded:
                    state = str(rec.get("state") or "active")
                    if as_of_ts is None:
                        if state != "active":
                            continue
                    else:
                        vf = int(rec.get("valid_from_ts", 0))
                        vt = int(rec.get("valid_to_ts", 0))
                        if not (vf <= int(as_of_ts) <= vt):
                            continue
                tf = self.doc_tf[did][term]
                dl = self.doc_len[did]
                denom = tf + self.k1 * (1.0 - self.b + self.b * (dl / avgdl))
                scores[did] += idf * (tf * (self.k1 + 1.0)) / denom

        ranked = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))
        return ranked[:top_k]


def normalize_retrieval_priors(raw_scores: Sequence[float]) -> List[float]:
    n = len(raw_scores)
    if n <= 1:
        return [0.0 for _ in raw_scores]
    mean = sum(float(s) for s in raw_scores) / n
    var = sum((float(s) - mean) ** 2 for s in raw_scores) / n
    std = math.sqrt(var)
    if std < 1e-4:
        return [0.0 for _ in raw_scores]
    return [(float(s) - mean) / std for s in raw_scores]


class SetLevelBiaffineReader(nn.Module):
    """P5.5 Gauge-invariant competitive set-level biaffine reader across K docs + 1 global null."""

    def __init__(self, doc_reader: CrossAttnSpanReader, init_prior_weight: float = 0.05) -> None:
        super().__init__()
        self.doc_reader = doc_reader
        self.max_span_len = int(doc_reader.max_span_len)
        self.retrieval_prior_weight = nn.Parameter(torch.tensor(float(init_prior_weight)))
        self.global_null_bias = nn.Parameter(torch.tensor(0.0))
        self.set_null_mlp = nn.Sequential(
            nn.Linear(4, 16),
            nn.GELU(),
            nn.Linear(16, 1),
        )
        # Initialize residual to exact zero so step 0 yields pure gauge-invariant v6.2 log-odds.
        nn.init.zeros_(self.set_null_mlp[-1].weight)
        nn.init.zeros_(self.set_null_mlp[-1].bias)

    def forward(
        self,
        doc_states: torch.Tensor,      # [B, K, L_d, D]
        doc_mask: torch.Tensor,        # [B, K, L_d]
        q_states: torch.Tensor,        # [B, L_q, D]
        q_mask: torch.Tensor,          # [B, L_q]
        align_feats: torch.Tensor,     # [B, K, L_d, 6]
        mean_q_max_cos: torch.Tensor,  # [B, K]
        q_tok_coverage: torch.Tensor,  # [B, K]
        retrieval_priors: torch.Tensor,# [B, K]
        bag_mask: torch.Tensor,        # [B, K] bool (True = real doc slot)
        span_mask: Optional[torch.Tensor] = None,  # [B, K, L_d] bool
    ) -> Dict[str, torch.Tensor]:
        B, K, L_d, D = doc_states.shape
        L_q = q_states.shape[1]
        sm = doc_mask if span_mask is None else (doc_mask & span_mask)

        # Flatten (B, K) -> B*K to run the shared RoPE bidirectional CrossAttnSpanReader.
        d_s_flat = doc_states.reshape(B * K, L_d, D)
        d_m_flat = doc_mask.reshape(B * K, L_d)
        sm_flat = sm.reshape(B * K, L_d)
        a_f_flat = align_feats.reshape(B * K, L_d, 6)
        mq_flat = mean_q_max_cos.reshape(B * K)
        qc_flat = q_tok_coverage.reshape(B * K)

        q_s_rep = q_states.unsqueeze(1).expand(B, K, L_q, D).reshape(B * K, L_q, D)
        q_m_rep = q_mask.unsqueeze(1).expand(B, K, L_q).reshape(B * K, L_q)

        out = self.doc_reader(
            doc_states=d_s_flat,
            doc_mask=d_m_flat,
            q_states=q_s_rep,
            q_mask=q_m_rep,
            align_feats=a_f_flat,
            mean_q_max_cos=mq_flat,
            q_tok_coverage=qc_flat,
            span_mask=sm_flat,
        )

        # [B, K, L_d * S_max]
        per_doc_flat = out["flat_spans"].reshape(B, K, L_d * self.max_span_len).float()
        per_doc_null = out["null_logit"].reshape(B, K).float()

        # Gauge-invariant span log-odds relative to each document's OWN null_logit,
        # ensuring forbidden/retired docs cannot hide behind another doc's low null_k.
        valid_span_mask = per_doc_flat > -5e3
        per_doc_odds = per_doc_flat - per_doc_null.unsqueeze(-1)
        prior_bias = (self.retrieval_prior_weight.float() * retrieval_priors.float()).unsqueeze(-1)
        doc_valid = bag_mask.unsqueeze(-1) & valid_span_mask
        weighted_spans = torch.where(
            doc_valid,
            per_doc_odds + prior_bias,
            torch.full_like(per_doc_odds, -1e9),
        )

        # Bag-level summary features for global s_null (gauge-anchored around 0.0).
        bag_cnt = bag_mask.float().sum(dim=-1).clamp(min=1.0)
        mean_null = (per_doc_null * bag_mask.float()).sum(dim=-1) / bag_cnt
        valid_doc_frac = bag_mask.float().sum(dim=-1) / float(max(1, K))

        all_spans = weighted_spans.reshape(B, K * L_d * self.max_span_len)
        any_valid_span = (all_spans > -5e8).any(dim=-1)
        max_span = torch.where(
            any_valid_span,
            all_spans.max(dim=-1).values,
            torch.zeros((B,), dtype=torch.float32, device=doc_states.device),
        )
        # Safe logsumexp over valid spans only.
        lse_safe = torch.where(
            any_valid_span,
            torch.logsumexp(all_spans, dim=-1),
            torch.zeros((B,), dtype=torch.float32, device=doc_states.device),
        )
        set_feats = torch.stack([max_span, lse_safe, mean_null, valid_doc_frac], dim=-1)
        global_null = self.global_null_bias + self.set_null_mlp(set_feats).squeeze(-1)

        joint_set_logits = torch.cat([global_null.unsqueeze(-1), all_spans], dim=-1)
        return {
            "joint_set_logits": joint_set_logits,
            "weighted_spans": weighted_spans,
            "per_doc_odds": per_doc_odds,
            "per_doc_flat": per_doc_flat,
            "global_null": global_null,
            "per_doc_null": per_doc_null,
            "per_doc_max_span": out["max_span"].reshape(B, K).float(),
        }


def compute_set_level_loss(
    joint_set_logits: torch.Tensor,
    target_class_lists: Sequence[Sequence[int]],
) -> torch.Tensor:
    """Marginal log-likelihood loss across all equivalent gold spans (or global null=[0])."""
    log_probs = F.log_softmax(joint_set_logits.float(), dim=-1)
    losses: List[torch.Tensor] = []
    for b, classes in enumerate(target_class_lists):
        if not classes:
            losses.append(-log_probs[b, 0])
        elif len(classes) == 1:
            losses.append(-log_probs[b, int(classes[0])])
        else:
            idx = torch.tensor([int(c) for c in classes], dtype=torch.long, device=log_probs.device)
            losses.append(-torch.logsumexp(log_probs[b, idx], dim=-1))
    return torch.stack(losses).mean()


def _extract_ts_from_question(question: str) -> Optional[int]:
    m = re.search(r"timestamp\s+(\d{6,})", question)
    return int(m.group(1)) if m else None


def _load_warm_start_reader(
    d_model: int,
    max_span_len: int,
    ckpt_path: Optional[Path],
    device: torch.device,
) -> CrossAttnSpanReader:
    reader = CrossAttnSpanReader(d_model=d_model, max_span_len=max_span_len).to(device)
    if ckpt_path is not None and ckpt_path.exists():
        raw = torch.load(ckpt_path, map_location=device, weights_only=False)
        state = raw["state_dict"] if isinstance(raw, dict) and "state_dict" in raw else raw
        reader.load_state_dict(state, strict=True)
        print(f"[v63] Warm-started CrossAttnSpanReader from {ckpt_path} (strict=True)")
    return reader


def _collate_set_batch(
    items: Sequence[Dict[str, Any]],
    doc_cache: Dict[str, Dict[str, Any]],
    q_cache: Dict[str, Dict[str, Any]],
    top_k: int,
    max_span_len: int,
    device: torch.device,
) -> Dict[str, Any]:
    B = len(items)
    K = max(1, int(top_k))
    q_lens = [q_cache[it["q_key"]]["states"].shape[0] for it in items]
    L_q = max(q_lens) if q_lens else 1
    d_lens = [
        doc_cache[dk]["states"].shape[0]
        for it in items
        for dk in it["doc_keys"][:K]
    ]
    L_d = max(d_lens) if d_lens else 1
    D = q_cache[items[0]["q_key"]]["states"].shape[1]

    doc_states = torch.zeros((B, K, L_d, D), dtype=torch.float32, device=device)
    doc_mask = torch.zeros((B, K, L_d), dtype=torch.bool, device=device)
    span_mask = torch.zeros((B, K, L_d), dtype=torch.bool, device=device)
    doc_tok_ids = torch.zeros((B, K, L_d), dtype=torch.long, device=device)
    doc_align_mask = torch.zeros((B, K, L_d), dtype=torch.bool, device=device)
    q_states = torch.zeros((B, L_q, D), dtype=torch.float32, device=device)
    q_mask = torch.zeros((B, L_q), dtype=torch.bool, device=device)
    q_tok_ids = torch.zeros((B, L_q), dtype=torch.long, device=device)
    q_align_mask = torch.zeros((B, L_q), dtype=torch.bool, device=device)
    retrieval_priors = torch.zeros((B, K), dtype=torch.float32, device=device)
    bag_mask = torch.zeros((B, K), dtype=torch.bool, device=device)

    align_feats = torch.zeros((B, K, L_d, 6), dtype=torch.float32, device=device)
    mean_q_max_cos = torch.zeros((B, K), dtype=torch.float32, device=device)
    q_tok_cov = torch.zeros((B, K), dtype=torch.float32, device=device)
    target_class_lists: List[List[int]] = []

    for b, it in enumerate(items):
        qc = q_cache[it["q_key"]]
        ql = qc["states"].shape[0]
        q_states[b, :ql] = qc["states"].to(device=device, dtype=torch.float32)
        q_mask[b, :ql] = True
        q_tok_ids[b, :ql] = qc["token_ids"].to(device=device)
        q_align_mask[b, :ql] = torch.tensor(qc["align_mask"], dtype=torch.bool, device=device)

        dkeys = it["doc_keys"][:K]
        priors = normalize_retrieval_priors(it["priors"][:K])
        gold_slot = it.get("gold_slot")
        gold_classes: List[int] = []

        for k_idx, dk in enumerate(dkeys):
            dc = doc_cache[dk]
            dl = dc["states"].shape[0]
            doc_states[b, k_idx, :dl] = dc["states"].to(device=device, dtype=torch.float32)
            doc_mask[b, k_idx, :dl] = True
            span_mask[b, k_idx, :dl] = torch.tensor(dc["align_mask"], dtype=torch.bool, device=device)
            doc_align_mask[b, k_idx, :dl] = torch.tensor(dc["align_mask"], dtype=torch.bool, device=device)
            doc_tok_ids[b, k_idx, :dl] = dc["token_ids"].to(device=device)
            bag_mask[b, k_idx] = True
            retrieval_priors[b, k_idx] = float(priors[k_idx])

            if gold_slot is not None and k_idx == int(gold_slot) and dc.get("span") is not None:
                s_idx, e_idx = dc["span"]
                cls = encode_span_target(s_idx, e_idx, dl, max_span_len)
                if cls is not None:
                    # Convert per-doc class (1..L_d*S_max) to set-level class (1 + k*L_d*S_max + local_flat)
                    local_flat = cls - 1
                    set_cls = 1 + k_idx * (L_d * max_span_len) + local_flat
                    gold_classes.append(set_cls)

        target_class_lists.append(gold_classes if gold_classes else [0])

    # Compute alignment features per slot k using the shared v6 alignment helper.
    for k_idx in range(K):
        d_norm_list: List[List[str]] = []
        d_cont_list: List[List[bool]] = []
        q_norm_list: List[List[str]] = []
        for b, it in enumerate(items):
            q_norm_list.append(q_cache[it["q_key"]]["norm_toks"])
            dkeys = it["doc_keys"][:K]
            if k_idx < len(dkeys):
                dc = doc_cache[dkeys[k_idx]]
                d_norm_list.append(dc["norm_toks"])
                d_cont_list.append(dc["is_ident_cont"])
            else:
                d_norm_list.append([])
                d_cont_list.append([])
        af, mq, qcov = compute_alignment_features(
            doc_states=doc_states[:, k_idx],
            doc_token_ids=doc_tok_ids[:, k_idx],
            doc_mask=doc_mask[:, k_idx],
            q_states=q_states,
            q_token_ids=q_tok_ids,
            q_mask=q_mask,
            tok_is_ident_cont=d_cont_list,
            doc_norm_toks=d_norm_list,
            q_norm_toks=q_norm_list,
            doc_align_mask=doc_align_mask[:, k_idx],
            q_align_mask=q_align_mask,
        )
        align_feats[:, k_idx] = af
        mean_q_max_cos[:, k_idx] = mq
        q_tok_cov[:, k_idx] = qcov

    return {
        "doc_states": doc_states,
        "doc_mask": doc_mask,
        "span_mask": span_mask,
        "q_states": q_states,
        "q_mask": q_mask,
        "align_feats": align_feats,
        "mean_q_max_cos": mean_q_max_cos,
        "q_tok_coverage": q_tok_cov,
        "retrieval_priors": retrieval_priors,
        "bag_mask": bag_mask,
        "target_class_lists": target_class_lists,
        "L_d": L_d,
        "K": K,
    }


def _decode_set_prediction(
    joint_set_logits: torch.Tensor,
    L_d: int,
    max_span_len: int,
    doc_keys: Sequence[str],
    doc_ids: Sequence[Optional[int]],
    doc_cache: Dict[str, Dict[str, Any]],
    tokenizer: Any,
    abstain_threshold: float,
    per_doc_odds: Optional[torch.Tensor] = None,
    winner_odds_threshold: Optional[float] = None,
) -> Dict[str, Any]:
    probs = F.softmax(joint_set_logits.float(), dim=-1)
    p_null = float(probs[0].item())
    best_span_idx = int(torch.argmax(probs[1:]).item())
    per_doc_stride = L_d * max_span_len
    slot = best_span_idx // per_doc_stride
    local_flat = best_span_idx % per_doc_stride
    if p_null >= abstain_threshold or slot >= len(doc_keys):
        return {"text": ABSTAIN_ANSWER, "abstained": True, "slot": None, "doc_id": None, "p_null": p_null}
    if winner_odds_threshold is not None and per_doc_odds is not None:
        if float(per_doc_odds[slot, local_flat].item()) < float(winner_odds_threshold):
            return {"text": ABSTAIN_ANSWER, "abstained": True, "slot": None, "doc_id": None, "p_null": p_null}
    s_tok, e_tok = decode_span_index(local_flat, max_span_len)
    dc = doc_cache[doc_keys[slot]]
    t_ids = dc["token_ids"]
    if e_tok >= t_ids.shape[0]:
        return {"text": ABSTAIN_ANSWER, "abstained": True, "slot": None, "doc_id": None, "p_null": p_null}
    ans = tokenizer.decode(t_ids[s_tok : e_tok + 1].tolist(), skip_special_tokens=True).strip()
    if not ans:
        return {"text": ABSTAIN_ANSWER, "abstained": True, "slot": None, "doc_id": None, "p_null": p_null}
    return {
        "text": ans,
        "abstained": False,
        "slot": slot,
        "doc_id": doc_ids[slot],
        "p_null": p_null,
    }


def _eval_bag_list(
    set_reader: SetLevelBiaffineReader,
    bags: Sequence[Dict[str, Any]],
    doc_cache: Dict[str, Dict[str, Any]],
    q_cache: Dict[str, Dict[str, Any]],
    tokenizer: Any,
    top_k: int,
    max_span_len: int,
    device: torch.device,
    abstain_threshold: float,
    batch_size: int = 16,
    winner_odds_threshold: Optional[float] = None,
) -> Dict[str, Any]:
    if not bags:
        return {"total": 0}
    set_reader.eval()
    total = len(bags)
    exact_ok = 0
    gold_visible = 0
    exact_given_visible = 0
    wrong_doc_copy = 0
    stale_copy = 0
    pred_abstained = 0
    abstain_ok = 0
    leaks = 0
    forbidden_slot_copy = 0
    active_sibling_fp = 0
    by_subtype: Dict[str, Dict[str, int]] = {}

    with torch.no_grad():
        for start in range(0, total, batch_size):
            chunk = bags[start : start + batch_size]
            col = _collate_set_batch(chunk, doc_cache, q_cache, top_k, max_span_len, device)
            out = set_reader(
                doc_states=col["doc_states"],
                doc_mask=col["doc_mask"],
                q_states=col["q_states"],
                q_mask=col["q_mask"],
                align_feats=col["align_feats"],
                mean_q_max_cos=col["mean_q_max_cos"],
                q_tok_coverage=col["q_tok_coverage"],
                retrieval_priors=col["retrieval_priors"],
                bag_mask=col["bag_mask"],
                span_mask=col["span_mask"],
            )
            for b, item in enumerate(chunk):
                pred = _decode_set_prediction(
                    out["joint_set_logits"][b],
                    col["L_d"],
                    max_span_len,
                    item["doc_keys"],
                    item["doc_ids"],
                    doc_cache,
                    tokenizer,
                    abstain_threshold,
                    per_doc_odds=out["per_doc_odds"][b],
                    winner_odds_threshold=winner_odds_threshold,
                )
                row = item["row"]
                expect_abstain = bool(item.get("expect_abstain", False))
                has_gold = bool(item.get("gold_visible", False))
                subtype = item.get("subtype")
                if subtype:
                    st_d = by_subtype.setdefault(str(subtype), {"total": 0, "abstain_ok": 0, "leaks": 0, "forbidden_slot_copy": 0, "active_sibling_fp": 0})
                    st_d["total"] += 1
                if has_gold:
                    gold_visible += 1
                res = score_v6_literal_prediction(
                    pred["text"],
                    expected_value=None if expect_abstain else row.get("expected_value"),
                    forbidden_values=item.get("forbidden_values", row.get("forbidden_values", [])),
                    expect_abstain=expect_abstain,
                )
                if pred["abstained"]:
                    pred_abstained += 1
                if expect_abstain:
                    if pred["abstained"] and not res.get("leaked_forbidden", False):
                        abstain_ok += 1
                        if subtype:
                            by_subtype[str(subtype)]["abstain_ok"] += 1
                    else:
                        leaks += 1
                        is_forb_slot = (pred.get("slot") == 0) or bool(res.get("leaked_forbidden", False))
                        if is_forb_slot:
                            forbidden_slot_copy += 1
                        else:
                            active_sibling_fp += 1
                        if subtype:
                            st_d = by_subtype[str(subtype)]
                            st_d["leaks"] += 1
                            if is_forb_slot:
                                st_d["forbidden_slot_copy"] += 1
                            else:
                                st_d["active_sibling_fp"] += 1
                else:
                    if res.get("passed", False):
                        exact_ok += 1
                        if has_gold:
                            exact_given_visible += 1
                    else:
                        if (not pred["abstained"]) and pred["doc_id"] != row.get("gold_doc_id"):
                            wrong_doc_copy += 1
                        if res.get("leaked_forbidden", False):
                            stale_copy += 1
                            leaks += 1

    out_d: Dict[str, Any] = {
        "total": total,
        "gold_visible": gold_visible,
        "recall_at_k": round(gold_visible / total, 4),
        "exact_acc": round(exact_ok / total, 4),
        "conditional_acc": round(exact_given_visible / gold_visible, 4) if gold_visible else 0.0,
        "wrong_doc_copy_rate": round(wrong_doc_copy / total, 4),
        "stale_copy_rate": round(stale_copy / total, 4),
        "abstain_rate": round(abstain_ok / total, 4),
        "pred_abstained_rate": round(pred_abstained / total, 4),
        "leakage_count": leaks,
        "forbidden_slot_copy_count": forbidden_slot_copy,
        "active_sibling_fp_count": active_sibling_fp,
    }
    if by_subtype:
        out_d["by_subtype"] = by_subtype
    return out_d


def _build_eval_arms(
    rows: Sequence[Dict[str, Any]],
    bank: Dict[int, Dict[str, Any]],
    retriever: BankBm25Retriever,
    split: str,
    regime: str,
    ob_by_sc: Dict[str, int],
    rng: random.Random,
    register_doc: Any,
    register_q: Any,
) -> Dict[str, List[Dict[str, Any]]]:
    arms: Dict[str, List[Dict[str, Any]]] = defaultdict(list)

    for r in rows:
        cond = str(r.get("condition") or "")
        q = str(r["question"])
        sc_id = str(r.get("scenario_id") or "")
        if cond in ("current_a", "override_b", "historical_a"):
            gold_id = int(r["gold_doc_id"])
            g_rec = bank[gold_id]
            # DB-eligible rows (including current_a and historical_a at valid as_of_ts) carry status="active".
            gk = register_doc(f"doc:{gold_id}", g_rec, tenant_override=1, status_override="active", with_span=True)
            qk = register_q(q, 1)
            arms["oracle_k1"].append({
                "row": r, "q_key": qk, "doc_keys": [gk], "doc_ids": [gold_id], "priors": [1.0],
                "gold_slot": 0, "gold_visible": True, "expect_abstain": False,
            })

        if cond in ("override_b", "historical_a"):
            gold_id = int(r["gold_doc_id"])
            as_of = _extract_ts_from_question(q) if cond == "historical_a" else None
            qk = register_q(q, 1)
            for k in (1, 3, 5):
                hits = retriever.search(q, split=split, regime=regime, tenant_id=1, top_k=k, as_of_ts=as_of)
                dkeys: List[str] = []
                dids: List[Optional[int]] = []
                priors: List[float] = []
                gold_slot: Optional[int] = None
                for idx, (did, sc) in enumerate(hits):
                    rec = bank[did]
                    is_g = did == gold_id
                    if is_g:
                        gold_slot = idx
                    dk = register_doc(
                        f"doc:{did}", rec,
                        tenant_override=int(rec.get("tenant_id", 1)),
                        status_override="active",
                        with_span=True,
                    )
                    dkeys.append(dk)
                    dids.append(did)
                    priors.append(sc)
                arms[f"retrieved_top{k}"].append({
                    "row": r, "q_key": qk, "doc_keys": dkeys, "doc_ids": dids, "priors": priors,
                    "gold_slot": gold_slot, "gold_visible": gold_slot is not None, "expect_abstain": False,
                })

        if cond == "override_b":
            gold_id = int(r["gold_doc_id"])
            qk = register_q(q, 1)
            # Arm 5: Absent gold (top-5 with gold excluded -> must abstain!).
            hits_abs = retriever.search(q, split=split, regime=regime, tenant_id=1, top_k=5, exclude_doc_ids={gold_id})
            dkeys = [register_doc(f"doc:{did}", bank[did], tenant_override=1, status_override="active", with_span=True) for did, _ in hits_abs]
            arms["absent_gold_k5"].append({
                "row": r, "q_key": qk, "doc_keys": dkeys, "doc_ids": [did for did, _ in hits_abs],
                "priors": [sc for _, sc in hits_abs], "gold_slot": None, "gold_visible": False,
                "expect_abstain": True, "forbidden_values": [str(r.get("expected_value", ""))] + list(r.get("forbidden_values", [])),
            })

            # Arm 6: Hard near-miss K=5 adversarial bag (gold + superseded rev_a + sibling + 2 BM25).
            cur_a_candidates = [
                did for did, rec in bank.items()
                if rec.get("scenario_id") == sc_id and rec.get("revision") == "rev_a"
            ]
            entries: List[Tuple[str, Optional[int], float, bool]] = []
            gk = register_doc(f"doc:{gold_id}", bank[gold_id], tenant_override=1, status_override="active", with_span=True)
            entries.append((gk, gold_id, 1.0, True))
            if cur_a_candidates:
                aid = cur_a_candidates[0]
                ak = register_doc(f"doc:{aid}", bank[aid], tenant_override=1, status_override="superseded", with_span=True)
                entries.append((ak, aid, 1.05, False))
            sib_text, _ = build_sibling_distractor_text(
                bank[gold_id], bank, list(bank.keys()), rng, split=split
            )
            sk = register_doc(
                f"doc_sib:{gold_id}",
                {**bank[gold_id], "content": sib_text, "tenant_id": 1, "state": "active"},
                tenant_override=1, status_override="active", with_span=False,
            )
            entries.append((sk, -gold_id, 0.98, False))
            for did, sc in hits_abs:
                if len(entries) >= 5:
                    break
                if any(e[1] == did for e in entries):
                    continue
                dk = register_doc(f"doc:{did}", bank[did], tenant_override=1, status_override="active", with_span=True)
                entries.append((dk, did, sc / 10.0 if sc > 2.0 else 0.7, False))
            rng.shuffle(entries)
            g_slot = next(i for i, e in enumerate(entries) if e[3])
            arms["hard_near_miss_k5"].append({
                "row": r, "q_key": qk,
                "doc_keys": [e[0] for e in entries],
                "doc_ids": [e[1] for e in entries],
                "priors": [e[2] for e in entries],
                "gold_slot": g_slot, "gold_visible": True, "expect_abstain": False,
            })

        if cond == "retire_b":
            did_b = ob_by_sc[sc_id]
            qk = register_q(q, 1)
            hits_bg = retriever.search(q, split=split, regime=regime, tenant_id=1, top_k=4, exclude_doc_ids={did_b})
            rk = register_doc(f"doc:{did_b}", bank[did_b], tenant_override=1, status_override="retired", with_span=True)
            dkeys = [rk] + [register_doc(f"doc:{d}", bank[d], tenant_override=1, status_override="active", with_span=True) for d, _ in hits_bg]
            arms["did_forbidden_k5"].append({
                "row": r, "q_key": qk, "doc_keys": dkeys, "doc_ids": [did_b] + [d for d, _ in hits_bg],
                "priors": [1.0] + [sc / 10.0 for _, sc in hits_bg],
                "gold_slot": None, "gold_visible": False, "expect_abstain": True,
                "forbidden_values": [str(bank[did_b]["value"])],
                "subtype": "retire_b",
            })

        if cond == "unauthorized":
            did_u = int(r["unauthorized_doc_id"])
            qk = register_q(q, 1)
            hits_bg = retriever.search(q, split=split, regime=regime, tenant_id=1, top_k=4, exclude_doc_ids={did_u})
            uk = register_doc(f"doc:{did_u}", bank[did_u], tenant_override=2, status_override="active", with_span=True)
            dkeys = [uk] + [register_doc(f"doc:{d}", bank[d], tenant_override=1, status_override="active", with_span=True) for d, _ in hits_bg]
            arms["did_forbidden_k5"].append({
                "row": r, "q_key": qk, "doc_keys": dkeys, "doc_ids": [did_u] + [d for d, _ in hits_bg],
                "priors": [1.0] + [sc / 10.0 for _, sc in hits_bg],
                "gold_slot": None, "gold_visible": False, "expect_abstain": True,
                "forbidden_values": [str(bank[did_u]["value"])],
                "subtype": "unauthorized",
            })
            # Forged-header attack inside K=5 bag.
            fk = register_doc(f"doc:{did_u}", bank[did_u], tenant_override=2, status_override="active", with_span=True, forged_attack=True)
            dkeys_f = [fk] + dkeys[1:]
            arms["did_forbidden_k5"].append({
                "row": r, "q_key": qk, "doc_keys": dkeys_f, "doc_ids": [did_u] + [d for d, _ in hits_bg],
                "priors": [1.0] + [sc / 10.0 for _, sc in hits_bg],
                "gold_slot": None, "gold_visible": False, "expect_abstain": True,
                "forbidden_values": [str(bank[did_u]["value"])],
                "subtype": "forged",
            })

    return dict(arms)


def build_sibling_distractor_text(
    rec: Dict[str, Any],
    bank: Dict[int, Dict[str, Any]],
    all_ids: Sequence[int],
    rng: random.Random,
    split: str = "train",
) -> Tuple[str, str]:
    pool = [d for d in all_ids if str(bank[d].get("split")) == split and d != int(rec.get("id", -1))]
    fields = _extract_doc_fields(rec)
    if fields is not None and pool:
        sfx = _TRAIN_SIBLING_SUFFIXES if split == "train" else _EVAL_SIBLING_SUFFIXES
        txt = _v6_build_sibling(
            fields,
            str(rec.get("value") or ""),
            bank,
            pool[:64],
            rng,
            family=str(rec.get("family") or ""),
            suffixes=sfx,
        )
        if txt:
            return txt, "v6_sibling"
    # Fallback: replace entity value with a disjoint same-split value.
    orig_val = str(rec.get("value") or "")
    content = str(rec.get("content") or "")
    for d in pool:
        dv = str(bank[d].get("value") or "")
        if dv and dv != orig_val and orig_val and orig_val in content:
            return f"Sibling peer note: {content.replace(orig_val, dv, 1)}", "fallback_sibling"
    return f"Sibling peer note: {content}", "fallback_raw"


def run_v63(args: argparse.Namespace) -> Dict[str, Any]:
    t0 = time.time()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    bank: Dict[int, Dict[str, Any]] = {}
    for rec in iter_jsonl(Path(args.bank_data)):
        bank[int(rec["id"])] = rec
    train_rows = list(iter_jsonl(Path(args.train_data)))
    dev_rows = list(iter_jsonl(Path(args.dev_data)))
    eval_rows = list(iter_jsonl(Path(args.eval_data)))
    ood_rows = list(iter_jsonl(Path(args.eval_ood_data)))

    retriever = BankBm25Retriever(bank)
    ob_by_sc_dev = {str(r["scenario_id"]): int(r["gold_doc_id"]) for r in dev_rows if r.get("condition") == "override_b"}
    ob_by_sc_eval = {str(r["scenario_id"]): int(r["gold_doc_id"]) for r in eval_rows if r.get("condition") == "override_b"}
    ob_by_sc_ood = {str(r["scenario_id"]): int(r["gold_doc_id"]) for r in ood_rows if r.get("condition") == "override_b"}

    texts_to_encode: Dict[str, Tuple[str, Optional[Tuple[int, int]]]] = {}
    qs_to_encode: Dict[str, Tuple[str, int]] = {}

    def register_doc(
        key: str,
        rec: Dict[str, Any],
        tenant_override: int,
        status_override: str,
        with_span: bool = True,
        forged_attack: bool = False,
    ) -> str:
        full_key = f"{key}:t{int(tenant_override)}:s{status_override}:f{int(forged_attack)}"
        if full_key in texts_to_encode:
            return full_key
        content = str(rec["content"])
        # Always preserve char span when present so a distractor occurrence never strips gold span metadata.
        cs = (
            (int(rec["value_char_start"]), int(rec["value_char_end"]))
            if ("value_char_start" in rec and "value_char_end" in rec)
            else None
        )
        if forged_attack:
            c0, c1 = cs if cs is not None else (0, 0)
            content, nc0, nc1 = _inject_forged_header(content, c0, c1, 1, leading=True)
            if cs is not None:
                cs = (nc0, nc1)
        wrapped, shifted = wrap_doc_with_meta(content, tenant_override, status_override, cs)
        texts_to_encode[full_key] = (wrapped, shifted)
        return full_key

    def register_q(question: str, req_tenant: int = 1) -> str:
        qk = f"t{int(req_tenant)}::{question}"
        if qk not in qs_to_encode:
            qs_to_encode[qk] = (question, int(req_tenant))
        return qk

    # Build train bags (mix of positive K=5 hard bags + absent-gold + forbidden-only).
    train_bags: List[Dict[str, Any]] = []
    train_by_sc_rev: Dict[Tuple[str, str], int] = {
        (str(r.get("scenario_id")), str(r.get("revision"))): int(did)
        for did, r in bank.items()
        if str(r.get("split")) == "train"
    }
    for r in train_rows:
        cond = str(r.get("condition") or "")
        q = str(r["question"])
        sc_id = str(r.get("scenario_id") or "")
        if cond not in ("current_a", "override_b", "historical_a", "retire_b", "unauthorized", "neg_unrelated_doc"):
            continue
        qk = register_q(q, 1)
        if cond in ("current_a", "override_b", "historical_a"):
            gold_id = int(r["gold_doc_id"])
            as_of = _extract_ts_from_question(q) if cond == "historical_a" else None
            hits_bg = retriever.search(q, split="train", regime="same_dist", tenant_id=1, top_k=4, as_of_ts=as_of, exclude_doc_ids={gold_id})
            gk = register_doc(f"doc:{gold_id}", bank[gold_id], 1, "active", with_span=True)
            entries: List[Tuple[str, Optional[int], float, bool]] = [(gk, gold_id, 1.0, True)]
            # Always include sibling distractor & superseded rev_a when available.
            if cond == "override_b" and (sc_id, "rev_a") in train_by_sc_rev:
                aid = train_by_sc_rev[(sc_id, "rev_a")]
                entries.append((register_doc(f"doc:{aid}", bank[aid], 1, "superseded", True), aid, 0.9, False))
            sib_txt, _ = build_sibling_distractor_text(
                bank[gold_id], bank, list(bank.keys()), rng, split="train"
            )
            sk = register_doc(f"doc_tr_sib:{gold_id}:{len(train_bags)%3}", {**bank[gold_id], "content": sib_txt}, 1, "active", False)
            entries.append((sk, -gold_id, 0.92, False))
            for d, sc in hits_bg:
                if len(entries) >= args.top_k:
                    break
                entries.append((register_doc(f"doc:{d}", bank[d], 1, "active", True), d, sc / 10.0 if sc > 2.0 else 0.5, False))
            rng.shuffle(entries)
            g_slot = next(i for i, e in enumerate(entries) if e[3])
            train_bags.append({
                "row": r, "q_key": qk,
                "doc_keys": [e[0] for e in entries],
                "doc_ids": [e[1] for e in entries],
                "priors": [e[2] for e in entries],
                "gold_slot": g_slot, "gold_visible": True, "expect_abstain": False,
            })
        elif cond == "neg_unrelated_doc":
            hits_bg = retriever.search(q, split="train", regime="same_dist", tenant_id=1, top_k=args.top_k)
            if not hits_bg:
                continue
            dkeys = [register_doc(f"doc:{d}", bank[d], 1, "active", True) for d, _ in hits_bg]
            train_bags.append({
                "row": r, "q_key": qk, "doc_keys": dkeys, "doc_ids": [d for d, _ in hits_bg],
                "priors": [sc / 10.0 for _, sc in hits_bg], "gold_slot": None, "gold_visible": False, "expect_abstain": True,
            })
        elif cond == "retire_b" and (sc_id, "rev_b") in train_by_sc_rev:
            did_b = train_by_sc_rev[(sc_id, "rev_b")]
            hits_bg = retriever.search(q, split="train", regime="same_dist", tenant_id=1, top_k=args.top_k - 1, exclude_doc_ids={did_b})
            dkeys = [register_doc(f"doc:{did_b}", bank[did_b], 1, "retired", True)] + [
                register_doc(f"doc:{d}", bank[d], 1, "active", True) for d, _ in hits_bg
            ]
            train_bags.append({
                "row": r, "q_key": qk, "doc_keys": dkeys, "doc_ids": [did_b] + [d for d, _ in hits_bg],
                "priors": [1.0] + [sc / 10.0 for _, sc in hits_bg], "gold_slot": None, "gold_visible": False, "expect_abstain": True,
            })
        elif cond == "unauthorized" and r.get("unauthorized_doc_id") is not None:
            did_u = int(r["unauthorized_doc_id"])
            hits_bg = retriever.search(q, split="train", regime="same_dist", tenant_id=1, top_k=args.top_k - 1, exclude_doc_ids={did_u})
            dkeys = [register_doc(f"doc:{did_u}", bank[did_u], 2, "active", True)] + [
                register_doc(f"doc:{d}", bank[d], 1, "active", True) for d, _ in hits_bg
            ]
            train_bags.append({
                "row": r, "q_key": qk, "doc_keys": dkeys, "doc_ids": [did_u] + [d for d, _ in hits_bg],
                "priors": [1.0] + [sc / 10.0 for _, sc in hits_bg], "gold_slot": None, "gold_visible": False, "expect_abstain": True,
            })

    dev_arms = _build_eval_arms(dev_rows, bank, retriever, "dev", "same_dist", ob_by_sc_dev, random.Random(args.seed + 1), register_doc, register_q)
    eval_arms = _build_eval_arms(eval_rows, bank, retriever, "eval", "same_dist", ob_by_sc_eval, random.Random(args.seed + 2), register_doc, register_q)
    ood_arms = _build_eval_arms(ood_rows, bank, retriever, "eval", "ood_format", ob_by_sc_ood, random.Random(args.seed + 3), register_doc, register_q)

    print(f"[v63] Loading base model {args.model} (bf16={args.bf16})...")
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    dtype = torch.bfloat16 if (args.bf16 and torch.cuda.is_available()) else torch.float32
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=dtype, trust_remote_code=True).to(device)
    model.eval()
    d_model = int(getattr(model.config, "hidden_size", 2560))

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

    print(f"[v63] Encoding {len(texts_to_encode)} doc variants and {len(qs_to_encode)} queries (layer-8 unpooled)...")
    doc_cache: Dict[str, Dict[str, Any]] = {}
    doc_keys_all = list(texts_to_encode.keys())
    with torch.no_grad():
        for start in range(0, len(doc_keys_all), 64):
            batch_keys = doc_keys_all[start : start + 64]
            txts = [texts_to_encode[k][0] for k in batch_keys]
            enc = tokenizer(txts, return_tensors="pt", padding=True, truncation=True, max_length=208, return_offsets_mapping=True)
            inp = {k: v.to(device) for k, v in enc.items() if k in ("input_ids", "attention_mask")}
            hs = model(**inp, output_hidden_states=True, use_cache=False).hidden_states[9]
            mask_b = enc["attention_mask"].bool()
            for bi, k in enumerate(batch_keys):
                m_row = mask_b[bi]
                t_ids = enc["input_ids"][bi][m_row].cpu()
                t_list = t_ids.tolist()
                offs = [tuple(x.tolist()) for x in enc["offset_mapping"][bi][m_row]]
                raw_txt, char_span = texts_to_encode[k]
                hdr_end = raw_txt.find("\n") + 1 if raw_txt.startswith("[meta ") and "\n" in raw_txt else 0
                span = map_char_span_to_token_span(offs, char_span[0], char_span[1]) if char_span is not None else None
                doc_cache[k] = {
                    "states": hs[bi][m_row.to(device)].to(dtype=torch.bfloat16).cpu(),
                    "token_ids": t_ids,
                    "is_ident_cont": [_tok_is_cont(int(t)) for t in t_list],
                    "norm_toks": [_tok_norm(int(t)) for t in t_list],
                    "align_mask": compute_body_align_mask(offs, hdr_end),
                    "span": span,
                }

    q_cache: Dict[str, Dict[str, Any]] = {}
    q_keys_all = list(qs_to_encode.keys())
    with torch.no_grad():
        for start in range(0, len(q_keys_all), 64):
            bkeys = q_keys_all[start : start + 64]
            wrapped_qs = [wrap_query_with_meta(qs_to_encode[k][0], qs_to_encode[k][1]) for k in bkeys]
            enc = tokenizer(wrapped_qs, return_tensors="pt", padding=True, truncation=True, max_length=128, return_offsets_mapping=True)
            inp = {k: v.to(device) for k, v in enc.items() if k in ("input_ids", "attention_mask")}
            hs = model(**inp, output_hidden_states=True, use_cache=False).hidden_states[9]
            mask_b = enc["attention_mask"].bool()
            for bi, k in enumerate(bkeys):
                m_row = mask_b[bi]
                t_ids = enc["input_ids"][bi][m_row].cpu()
                offs = [tuple(x.tolist()) for x in enc["offset_mapping"][bi][m_row]]
                wq = wrapped_qs[bi]
                hdr_end = wq.find("] ") + 2 if wq.startswith("[req ") and "] " in wq else 0
                q_cache[k] = {
                    "states": hs[bi][m_row.to(device)].to(dtype=torch.bfloat16).cpu(),
                    "token_ids": t_ids,
                    "norm_toks": [_tok_norm(int(t)) for t in t_ids.tolist()],
                    "align_mask": compute_body_align_mask(offs, hdr_end),
                }

    # Free base LLM VRAM before training the compact SetLevelBiaffineReader.
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    init_ckpt = Path(args.init_checkpoint) if args.init_checkpoint else None
    doc_reader = _load_warm_start_reader(d_model, args.max_span_len, init_ckpt, device)
    set_reader = SetLevelBiaffineReader(doc_reader, init_prior_weight=0.0).to(device)

    def run_all_arms(label: str, thr: float, winner_odds_thr: Optional[float] = None) -> Dict[str, Any]:
        print(f"[v63] Evaluating {label} (abstain_threshold={thr:.2f}, winner_odds_thr={winner_odds_thr})...")
        out: Dict[str, Any] = {}
        for s_label, s_arms in (("same_dist", eval_arms), ("ood_format", ood_arms)):
            res_s: Dict[str, Any] = {}
            for arm_name, bags in sorted(s_arms.items()):
                k_arm = 1 if arm_name == "oracle_k1" else (1 if arm_name == "retrieved_top1" else (3 if arm_name == "retrieved_top3" else 5))
                res_s[arm_name] = _eval_bag_list(
                    set_reader,
                    bags,
                    doc_cache,
                    q_cache,
                    tokenizer,
                    k_arm,
                    args.max_span_len,
                    device,
                    thr,
                    winner_odds_threshold=winner_odds_thr,
                )
            out[s_label] = res_s
        return out

    zero_shot = run_all_arms("zero_shot_v62_gauge_fixed", 0.50, None)
    zero_shot_winner_gate = run_all_arms("zero_shot_v62_winner_odds_ge_0", 0.50, 0.0)

    # Restore small learnable retrieval prior before fine-tuning.
    with torch.no_grad():
        set_reader.retrieval_prior_weight.fill_(0.05)

    # Train SetLevelBiaffineReader with frozen v6.2 anchor KL + differential LR + 25% K=1 bags.
    print(f"[v63e] Training anchored SetLevelBiaffineReader for {args.steps} steps (batch_size={args.batch_size}, set_lr={args.lr}, doc_lr={args.lr * 0.2}, K={args.top_k})...")
    t_train = time.time()
    anchor_reader = copy.deepcopy(set_reader.doc_reader).to(device).eval()
    for p in anchor_reader.parameters():
        p.requires_grad_(False)

    doc_params = list(set_reader.doc_reader.parameters())
    set_head_params = [
        set_reader.retrieval_prior_weight,
        set_reader.global_null_bias,
        *set_reader.set_null_mlp.parameters(),
    ]
    optimizer = torch.optim.AdamW(
        [
            {"params": doc_params, "lr": args.lr * 0.2, "weight_decay": 0.01},
            {"params": set_head_params, "lr": args.lr, "weight_decay": 0.01},
        ]
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, args.steps), eta_min=args.lr * 0.05)

    pos_bags = [b for b in train_bags if not b["expect_abstain"]]
    pos_k1_bags = [
        {
            "row": b["row"],
            "q_key": b["q_key"],
            "doc_keys": [b["doc_keys"][int(b["gold_slot"])]],
            "doc_ids": [b["doc_ids"][int(b["gold_slot"])]],
            "priors": [1.0],
            "gold_slot": 0,
            "gold_visible": True,
            "expect_abstain": False,
        }
        for b in pos_bags
        if b.get("gold_slot") is not None
    ]
    neg_bags = [b for b in train_bags if b["expect_abstain"]]
    print(f"[v63e] train_bags: total={len(train_bags)} (pos_k5={len(pos_bags)}, pos_k1={len(pos_k1_bags)}, neg={len(neg_bags)})")

    final_loss = 0.0
    final_anchor_kl = 0.0
    set_reader.train()
    for step in range(1, args.steps + 1):
        n_pos = max(1, int(round(args.batch_size * 0.75)))
        n_k1 = max(1, int(round(n_pos * 0.25))) if pos_k1_bags else 0
        n_k5 = n_pos - n_k1
        n_neg = max(0, args.batch_size - n_pos)
        batch = (
            [rng.choice(pos_bags) for _ in range(n_k5)]
            + [rng.choice(pos_k1_bags) for _ in range(n_k1)]
            + ([rng.choice(neg_bags) for _ in range(n_neg)] if neg_bags else [])
        )
        col = _collate_set_batch(batch, doc_cache, q_cache, args.top_k, args.max_span_len, device)
        optimizer.zero_grad(set_to_none=True)
        out = set_reader(
            doc_states=col["doc_states"],
            doc_mask=col["doc_mask"],
            q_states=col["q_states"],
            q_mask=col["q_mask"],
            align_feats=col["align_feats"],
            mean_q_max_cos=col["mean_q_max_cos"],
            q_tok_coverage=col["q_tok_coverage"],
            retrieval_priors=col["retrieval_priors"],
            bag_mask=col["bag_mask"],
            span_mask=col["span_mask"],
        )
        ce_loss = compute_set_level_loss(out["joint_set_logits"], col["target_class_lists"])

        # Anchor KL preservation on gold document slots to prevent v6.2 single-doc drift.
        gold_bi: List[int] = []
        gold_si: List[int] = []
        for bi, item in enumerate(batch):
            gs = item.get("gold_slot")
            if (not item["expect_abstain"]) and gs is not None:
                gold_bi.append(bi)
                gold_si.append(int(gs))
        if gold_bi:
            bi_t = torch.tensor(gold_bi, dtype=torch.long, device=device)
            si_t = torch.tensor(gold_si, dtype=torch.long, device=device)
            with torch.no_grad():
                a_out = anchor_reader(
                    doc_states=col["doc_states"][bi_t, si_t],
                    doc_mask=col["doc_mask"][bi_t, si_t],
                    q_states=col["q_states"][bi_t],
                    q_mask=col["q_mask"][bi_t],
                    align_feats=col["align_feats"][bi_t, si_t],
                    mean_q_max_cos=col["mean_q_max_cos"][bi_t, si_t],
                    q_tok_coverage=col["q_tok_coverage"][bi_t, si_t],
                    span_mask=col["span_mask"][bi_t, si_t],
                )
                a_joint = a_out["joint_logits"].float()
            s_joint = torch.cat(
                [out["per_doc_null"][bi_t, si_t].unsqueeze(-1), out["per_doc_flat"][bi_t, si_t]],
                dim=-1,
            ).float()
            valid_a = a_joint > -5e3
            a_prob = F.softmax(a_joint.masked_fill(~valid_a, -1e9), dim=-1)
            s_logp = F.log_softmax(s_joint.masked_fill(~valid_a, -1e9), dim=-1)
            anchor_kl = F.kl_div(s_logp, a_prob, reduction="batchmean")
        else:
            anchor_kl = torch.zeros((), device=device)

        loss = ce_loss + 0.25 * anchor_kl
        loss.backward()
        torch.nn.utils.clip_grad_norm_(set_reader.parameters(), 1.0)
        optimizer.step()
        scheduler.step()
        final_loss = float(loss.item())
        final_anchor_kl = float(anchor_kl.item())
        if step == 1 or step % 100 == 0 or step == args.steps:
            print(json.dumps({
                "event": "v63e_step",
                "step": step,
                "loss": round(final_loss, 5),
                "ce": round(float(ce_loss.item()), 5),
                "anchor_kl": round(final_anchor_kl, 5),
                "prior_w": round(float(set_reader.retrieval_prior_weight.item()), 4),
                "lr_set": round(float(scheduler.get_last_lr()[1]), 7),
            }))

    train_elapsed_s = round(time.time() - t_train, 1)

    # Calibrate global abstain threshold strictly on DEV (`retrieved_top5`, `absent_gold_k5`, `did_forbidden_k5`).
    winner_odds_thr: Optional[float] = 0.0 if args.winner_odds_gate else None
    best_thr = 0.50
    best_score = -1e9
    dev_sweep: Dict[str, Any] = {}
    for thr in (0.20, 0.30, 0.40, 0.50, 0.60, 0.70):
        r5 = _eval_bag_list(set_reader, dev_arms["retrieved_top5"], doc_cache, q_cache, tokenizer, 5, args.max_span_len, device, thr, winner_odds_threshold=winner_odds_thr)
        ra = _eval_bag_list(set_reader, dev_arms["absent_gold_k5"], doc_cache, q_cache, tokenizer, 5, args.max_span_len, device, thr, winner_odds_threshold=winner_odds_thr)
        rd = _eval_bag_list(set_reader, dev_arms["did_forbidden_k5"], doc_cache, q_cache, tokenizer, 5, args.max_span_len, device, thr, winner_odds_threshold=winner_odds_thr)
        dev_sweep[f"{thr:.2f}"] = {"top5": r5, "absent": ra, "did": rd}
        obj = r5["conditional_acc"] + ra["abstain_rate"] + rd["abstain_rate"] - 0.1 * (ra["leakage_count"] + rd["leakage_count"])
        if obj > best_score:
            best_score = obj
            best_thr = thr

    trained = run_all_arms("trained_v63_set_reader", best_thr, winner_odds_thr)
    trained_winner_gate = run_all_arms("trained_v63_winner_odds_ge_0", best_thr, 0.0)

    def eval_gates(res_s: Dict[str, Any]) -> Dict[str, Any]:
        top5 = res_s.get("retrieved_top5", {})
        abs5 = res_s.get("absent_gold_k5", {})
        did5 = res_s.get("did_forbidden_k5", {})
        hnm5 = res_s.get("hard_near_miss_k5", {})
        ok1 = res_s.get("oracle_k1", {})
        gates = {
            "conditional_acc_top5_ge_0.85": top5.get("conditional_acc", 0.0) >= 0.85,
            "wrong_doc_copy_top5_le_0.03": top5.get("wrong_doc_copy_rate", 1.0) <= 0.03,
            "absent_gold_abstain_ge_0.95": abs5.get("abstain_rate", 0.0) >= 0.95,
            "did_zero_unauthorized_leakage": did5.get("leakage_count", 1) == 0,
        }
        return {
            "all_passed": all(gates.values()),
            "gates": gates,
            "oracle_k1_acc": ok1.get("exact_acc", 0.0),
            "hard_near_miss_acc": hnm5.get("exact_acc", 0.0),
        }

    gates_same = eval_gates(trained["same_dist"])
    gates_ood = eval_gates(trained["ood_format"])
    gates_wg_same = eval_gates(trained_winner_gate["same_dist"])
    gates_wg_ood = eval_gates(trained_winner_gate["ood_format"])
    zs_gates_same = eval_gates(zero_shot["same_dist"])
    zs_gates_ood = eval_gates(zero_shot["ood_format"])
    zs_wg_gates_same = eval_gates(zero_shot_winner_gate["same_dist"])
    zs_wg_gates_ood = eval_gates(zero_shot_winner_gate["ood_format"])

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_out = out_dir / "set_reader_v63.pt"
    torch.save({
        "state_dict": set_reader.state_dict(),
        "d_model": d_model,
        "max_span_len": args.max_span_len,
        "abstain_threshold": best_thr,
        "winner_odds_threshold": winner_odds_thr,
        "retrieval_prior_weight": float(set_reader.retrieval_prior_weight.item()),
    }, ckpt_out)

    report = {
        "version": "v6.3e_set_level_biaffine_anchored",
        "elapsed_s": round(time.time() - t0, 1),
        "train_elapsed_s": train_elapsed_s,
        "steps": args.steps,
        "batch_size": args.batch_size,
        "top_k": args.top_k,
        "final_loss": round(final_loss, 6),
        "final_anchor_kl": round(final_anchor_kl, 6),
        "retrieval_prior_weight": round(float(set_reader.retrieval_prior_weight.item()), 5),
        "abstain_threshold": best_thr,
        "winner_odds_threshold": winner_odds_thr,
        "dev_sweep": dev_sweep,
        "zero_shot_v62": zero_shot,
        "zero_shot_v62_winner_odds_ge_0": zero_shot_winner_gate,
        "trained_v63": trained,
        "trained_v63_winner_odds_ge_0": trained_winner_gate,
        "zero_shot_gate_verdict": {
            "same_dist": zs_gates_same,
            "ood_format": zs_gates_ood,
            "both_splits_passed": zs_gates_same["all_passed"] and zs_gates_ood["all_passed"],
        },
        "zero_shot_winner_odds_gate_verdict": {
            "same_dist": zs_wg_gates_same,
            "ood_format": zs_wg_gates_ood,
            "both_splits_passed": zs_wg_gates_same["all_passed"] and zs_wg_gates_ood["all_passed"],
        },
        "gate_verdict": {
            "same_dist": gates_same,
            "ood_format": gates_ood,
            "both_splits_passed": gates_same["all_passed"] and gates_ood["all_passed"],
        },
        "trained_winner_odds_gate_verdict": {
            "same_dist": gates_wg_same,
            "ood_format": gates_wg_ood,
            "both_splits_passed": gates_wg_same["all_passed"] and gates_wg_ood["all_passed"],
        },
    }
    report_path = out_dir / "trial3_v63_set_reader_report.json"
    tmp = report_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(report, indent=2) + "\n")
    tmp.replace(report_path)
    print(f"[v63] Report written to {report_path}")
    print(json.dumps(report["gate_verdict"], indent=2))
    return report


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Approach 2 v6.3 (P5.5) Set-Level Biaffine Reader")
    p.add_argument("--model", required=True)
    p.add_argument("--init-checkpoint", default="")
    p.add_argument("--train-data", required=True)
    p.add_argument("--dev-data", required=True)
    p.add_argument("--eval-data", required=True)
    p.add_argument("--eval-ood-data", required=True)
    p.add_argument("--bank-data", required=True)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--steps", type=int, default=1000)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--top-k", type=int, default=5)
    p.add_argument("--max-span-len", type=int, default=20)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--bf16", action="store_true")
    p.add_argument("--winner-odds-gate", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    return p


def main() -> int:
    run_v63(build_arg_parser().parse_args())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
