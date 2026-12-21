#!/usr/bin/env python3
"""Approach 2 P5.2 — Zero-Token Dual-Modality Query Emitter (Arms A / E / F).

Compares four early-layer pooling strategies over frozen Bolt layer-8 hidden states
of the user question ONLY (zero generated query tokens, zero separate query-encoder
calls at inference) against the frozen P2c 768d retriever over all 63,508 locked
corpus chunks:

  - Arm A_dense:       Frozen P2c 768d query embedding (baseline)
  - Arm A_hybrid:      Frozen P2c 768d + deterministic code-aware BM25 + RRF (k=60)
  - Arm E_dense_*:     ZeroTokenQueryEmitter (last_token, masked_mean, attention_pool,
                       multi_query M=4) on frozen Bolt layer-8 hidden states
  - Arm F_hybrid_det:  Best Arm E (selected on dev_eval) + deterministic prompt BM25 + RRF
  - Arm F_hybrid_sp:   Best Arm E + deterministic prompt BM25 + LowRankSparseEmitter (r=32) + RRF

Strict zero-leakage & alignment contract:
  1. Trains ONLY on `train.jsonl.gz` (extracting user prompt + explicit <mem_query>).
  2. Selects best pooling mode & hyperparams ONLY on `dev_eval.jsonl`.
  3. Verifies cosine similarity >= 0.99 between freshly encoded chunks [0..8] and
     `eval_corpus_emb_768.f32` rows [0..8] (fails closed if misaligned).
  4. Evaluates ONCE on locked `queries_eval.jsonl` over ALL 63,508 chunks under
     identical authorization (`repo_id` + point-in-time `as_of_ts` / `state=="active"`),
     reporting both `no_prefix_strict` (production parity) and `scoped_prefix`.
  5. Sparse vocabulary is explicitly mapped from training-set deterministic code-aware
     terms (NEVER equating Bolt vocabulary IDs with sparse term IDs), collision_count == 0.

Zero-Python-on-MongrelDB contract: flat JSONL(.gz) + .f32 + safetensors + PyTorch.
"""

from __future__ import annotations

import argparse
import collections
import json
import math
import random
import re
import sys
import time
from pathlib import Path
from typing import Any, Counter, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from memory_protocol import iter_jsonl, parse_mem_queries, read_f32_matrix
    from train_retriever_150m import build_torch_components
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from memory_protocol import iter_jsonl, parse_mem_queries, read_f32_matrix
    from train_retriever_150m import build_torch_components

POOLING_MODES: Tuple[str, ...] = ("last_token", "masked_mean", "attention_pool", "multi_query")

_IDENT_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_.:/\-]{1,63}|[0-9]{2,}")
_STOPWORDS = frozenset({
    "the", "and", "for", "that", "this", "with", "from", "are", "was", "were",
    "have", "has", "had", "not", "but", "what", "which", "who", "when", "where",
    "how", "why", "can", "could", "would", "should", "does", "did", "will",
    "into", "about", "after", "before", "between", "over", "under", "then",
    "than", "also", "just", "very", "more", "most", "some", "any", "all",
    "your", "you", "our", "its", "their", "them", "they", "there", "here",
    "please", "tell", "show", "give", "find", "list", "explain", "describe",
})


def code_aware_tokenize(text: str) -> List[str]:
    """Deterministic code-aware tokenizer preserving identifiers + camel/snake subtokens."""
    if not text:
        return []
    out: List[str] = []
    for tok in _IDENT_RE.findall(text):
        low = tok.lower()
        if low in _STOPWORDS or len(low) < 2:
            continue
        out.append(low)
        if "_" in low or "/" in low or "." in low or ":" in low or "-" in low:
            for part in re.split(r"[_/.:\-]+", low):
                if len(part) >= 2 and part not in _STOPWORDS and part != low:
                    out.append(part)
        # Split camelCase tokens.
        if any(c.isupper() for c in tok) and any(c.islower() for c in tok):
            for part in re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", tok).lower().split():
                if len(part) >= 2 and part not in _STOPWORDS and part != low:
                    out.append(part)
    return out


class FastCorpusBm25:
    """Inverted-index BM25 over flat corpus chunks with strict pre-filter authorization."""

    def __init__(self, chunks: Sequence[Dict[str, Any]], k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = float(k1)
        self.b = float(b)
        self.n_docs = len(chunks)
        self.doc_lens = np.zeros(self.n_docs, dtype=np.float32)
        self.postings: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
        tmp_postings: Dict[str, Tuple[List[int], List[int]]] = {}
        df: Counter[str] = collections.Counter()

        total_len = 0
        for idx, ch in enumerate(chunks):
            txt = f"{ch.get('symbol_path', '')} {ch.get('content', '')}"
            toks = code_aware_tokenize(txt)
            self.doc_lens[idx] = float(len(toks))
            total_len += len(toks)
            tf = collections.Counter(toks)
            for term, cnt in tf.items():
                df[term] += 1
                entry = tmp_postings.get(term)
                if entry is None:
                    tmp_postings[term] = ([idx], [cnt])
                else:
                    entry[0].append(idx)
                    entry[1].append(cnt)

        self.avgdl = float(total_len) / float(max(1, self.n_docs))
        self.idf: Dict[str, float] = {}
        for term, freq in df.items():
            self.idf[term] = math.log(1.0 + (self.n_docs - freq + 0.5) / (freq + 0.5))
            d_ids, tfs = tmp_postings[term]
            self.postings[term] = (
                np.asarray(d_ids, dtype=np.int32),
                np.asarray(tfs, dtype=np.float32),
            )

    def score_terms(
        self,
        term_weights: Dict[str, float],
        allowed_mask: np.ndarray,
        top_k: int = 100,
    ) -> List[Tuple[int, float]]:
        if not term_weights or self.n_docs == 0:
            return []
        scores = np.zeros(self.n_docs, dtype=np.float32)
        touched = False
        for term, qw in term_weights.items():
            p = self.postings.get(term)
            if p is None or qw <= 0.0:
                continue
            d_ids, tfs = p
            m = allowed_mask[d_ids]
            if not np.any(m):
                continue
            d_sel = d_ids[m]
            tf_sel = tfs[m]
            denom = tf_sel + self.k1 * (1.0 - self.b + self.b * (self.doc_lens[d_sel] / max(1e-6, self.avgdl)))
            scores[d_sel] += float(qw) * self.idf[term] * ((tf_sel * (self.k1 + 1.0)) / denom)
            touched = True
        if not touched:
            return []
        nz = np.flatnonzero(scores > 0.0)
        if nz.size == 0:
            return []
        if nz.size > top_k:
            sub = scores[nz]
            top_local = np.argpartition(-sub, top_k)[:top_k]
            cand = nz[top_local]
        else:
            cand = nz
        order = np.argsort(-scores[cand])
        return [(int(cand[i]), float(scores[cand[i]])) for i in order]


def rrf_fuse_rankings(
    rankings: Sequence[Sequence[Tuple[int, float]]],
    weights: Optional[Sequence[float]] = None,
    k: int = 60,
    top_n: int = 20,
) -> List[int]:
    """Reciprocal Rank Fusion over integer corpus indices."""
    fused: Dict[int, float] = {}
    ws = list(weights) if weights is not None else [1.0] * len(rankings)
    for rank_list, w in zip(rankings, ws):
        if w <= 0.0:
            continue
        for pos, (doc_idx, _) in enumerate(rank_list, start=1):
            fused[doc_idx] = fused.get(doc_idx, 0.0) + w / float(k + pos)
    if not fused:
        return []
    items = sorted(fused.items(), key=lambda kv: (-kv[1], kv[0]))
    return [doc_idx for doc_idx, _ in items[:top_n]]


class ZeroTokenQueryEmitter(nn.Module):
    """Maps frozen Bolt early-layer question hidden states -> L2-normalized 768d query vector(s)."""

    def __init__(
        self,
        d_model: int = 2560,
        out_dim: int = 768,
        pooling_mode: str = "attention_pool",
        num_queries: int = 4,
        hidden_dim: int = 1024,
        dropout: float = 0.05,
    ) -> None:
        super().__init__()
        if pooling_mode not in POOLING_MODES:
            raise ValueError(f"Unsupported pooling_mode={pooling_mode!r}; expected {POOLING_MODES}")
        self.d_model = int(d_model)
        self.out_dim = int(out_dim)
        self.pooling_mode = pooling_mode
        self.num_queries = int(num_queries) if pooling_mode == "multi_query" else 1
        self.in_ln = nn.LayerNorm(self.d_model)

        if pooling_mode == "attention_pool":
            self.pool_score = nn.Linear(self.d_model, 1)
        elif pooling_mode == "multi_query":
            self.probe_queries = nn.Parameter(torch.randn(self.num_queries, self.d_model) * 0.02)
            self.key_proj = nn.Linear(self.d_model, self.d_model, bias=False)

        self.proj = nn.Sequential(
            nn.Linear(self.d_model, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, self.out_dim),
        )

    def forward(self, h: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Returns [B, out_dim] for single-vector modes or [B, M, out_dim] for multi_query."""
        x = self.in_ln(h.float())
        mb = mask.bool()
        if self.pooling_mode == "last_token":
            lengths = mb.long().sum(dim=-1).clamp(min=1) - 1
            b_idx = torch.arange(x.size(0), device=x.device)
            pooled = x[b_idx, lengths]
            return F.normalize(self.proj(pooled), p=2, dim=-1, eps=1e-6)
        if self.pooling_mode == "masked_mean":
            mf = mb.unsqueeze(-1).float()
            pooled = (x * mf).sum(dim=1) / mf.sum(dim=1).clamp(min=1.0)
            return F.normalize(self.proj(pooled), p=2, dim=-1, eps=1e-6)
        if self.pooling_mode == "attention_pool":
            scores = self.pool_score(x).squeeze(-1).masked_fill(~mb, -1e4)
            w = F.softmax(scores, dim=-1).unsqueeze(-1)
            pooled = (x * w).sum(dim=1)
            return F.normalize(self.proj(pooled), p=2, dim=-1, eps=1e-6)
        # multi_query: M learnable attention probes over token states.
        keys = self.key_proj(x)
        scale = 1.0 / math.sqrt(self.d_model)
        attn = torch.einsum("md,bld->bml", self.probe_queries, keys) * scale
        attn = attn.masked_fill(~mb.unsqueeze(1), -1e4)
        w = F.softmax(attn, dim=-1)
        pooled = torch.einsum("bml,bld->bmd", w, x)
        return F.normalize(self.proj(pooled), p=2, dim=-1, eps=1e-6)


class LowRankSparseEmitter(nn.Module):
    """Rank-32 factorized sparse term head aligned explicitly to a Mindfall BM25 vocabulary.

    For d_model=2560, rank=32, vocab_size=32768:
      params = 2560*32 + 32*32768 + bias = 1,130,496 (+ optional LayerNorm/bias)
    vs 83,886,080 for a dense head (74x smaller).
    """

    def __init__(self, d_model: int = 2560, rank: int = 32, vocab_size: int = 32768) -> None:
        super().__init__()
        if vocab_size <= 0 or vocab_size > 32768:
            raise ValueError(f"vocab_size must be in [1, 32768], got {vocab_size}")
        self.d_model = int(d_model)
        self.rank = int(rank)
        self.vocab_size = int(vocab_size)
        self.ln = nn.LayerNorm(self.d_model)
        self.down = nn.Linear(self.d_model, self.rank, bias=False)
        self.up = nn.Linear(self.rank, self.vocab_size, bias=True)

    def forward(self, h: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        mf = mask.bool().unsqueeze(-1).float()
        pooled = (self.ln(h.float()) * mf).sum(dim=1) / mf.sum(dim=1).clamp(min=1.0)
        return self.up(self.down(pooled))

    def active_param_count(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def factorized_matmul_params(self) -> int:
        return self.d_model * self.rank + self.rank * self.vocab_size


def compute_emitter_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    temperature: float = 0.07,
) -> Dict[str, torch.Tensor]:
    """Cosine + in-batch InfoNCE loss for single-vector or multi-query emitters."""
    tgt = F.normalize(target.float(), p=2, dim=-1, eps=1e-6)
    B = tgt.size(0)
    labels = torch.arange(B, device=tgt.device, dtype=torch.long)

    if pred.dim() == 2:
        p = F.normalize(pred.float(), p=2, dim=-1, eps=1e-6)
        l_cos = (1.0 - (p * tgt).sum(dim=-1)).mean()
        sim = torch.matmul(p, tgt.transpose(0, 1)) / temperature
        l_nce = F.cross_entropy(sim, labels)
        total = l_cos + 0.5 * l_nce
        return {"total": total, "cos": l_cos, "nce": l_nce}

    # multi_query: [B, M, D] -> mean probe cosine + max-sim InfoNCE + mild diversity penalty.
    p = F.normalize(pred.float(), p=2, dim=-1, eps=1e-6)
    pair_sims = torch.einsum("bmd,cd->bmc", p, tgt)  # [B, M, B]
    max_sim = pair_sims.max(dim=1).values  # [B, B]
    pos_cos = torch.diagonal(max_sim, 0)
    l_cos = (1.0 - pos_cos).mean()
    l_nce = F.cross_entropy(max_sim / temperature, labels)
    # Keep probes complementary rather than identical clones.
    gram = torch.bmm(p, p.transpose(1, 2))
    eye = torch.eye(p.size(1), device=p.device).unsqueeze(0)
    off = (gram - eye).pow(2).sum(dim=(1, 2)) / max(1.0, float(p.size(1) * (p.size(1) - 1)))
    l_div = off.mean()
    total = l_cos + 0.5 * l_nce + 0.05 * l_div
    return {"total": total, "cos": l_cos, "nce": l_nce, "div": l_div}


def build_explicit_sparse_vocab(
    records: Sequence[Dict[str, Any]],
    max_vocab: int = 32768,
) -> Tuple[List[str], Dict[str, int], int]:
    """Build deterministic training-only sparse term vocabulary with explicit mapping.

    Returns (id_to_term, term_to_id, collision_count). Never uses LLM vocab IDs.
    """
    cnt: Counter[str] = collections.Counter()
    for r in records:
        for t in code_aware_tokenize(r["target_query"]):
            cnt[t] += 1
        for t in code_aware_tokenize(r["user_prompt"]):
            cnt[t] += 1
    most_common = [term for term, _ in cnt.most_common(max_vocab)]
    id_to_term = list(most_common)
    term_to_id: Dict[str, int] = {}
    collisions = 0
    for idx, term in enumerate(id_to_term):
        if term in term_to_id:
            collisions += 1
        term_to_id[term] = idx
    return id_to_term, term_to_id, collisions


def extract_sft_query_pairs(path: Path) -> List[Dict[str, str]]:
    """Extract (user_prompt, target_query) from SFT train/dev JSONL(.gz)."""
    out: List[Dict[str, str]] = []
    for row in iter_jsonl(path):
        msgs = row.get("messages") or []
        user_txt = ""
        assistant_txt = ""
        for m in msgs:
            role = m.get("role")
            content = str(m.get("content") or "").strip()
            if role == "user" and not user_txt and content:
                user_txt = content
            elif role == "assistant" and content:
                assistant_txt += "\n" + content
        if not user_txt:
            continue
        parsed = parse_mem_queries(assistant_txt) if assistant_txt else []
        target_q = parsed[0].body.strip() if (parsed and parsed[0].body.strip()) else user_txt
        out.append({
            "id": str(row.get("id", "")),
            "domain": str(row.get("domain", "unknown")),
            "user_prompt": user_txt,
            "target_query": target_q,
            "has_explicit_mem_query": "1" if parsed else "0",
        })
    return out


def _load_p2c_retriever(retriever_dir: Path, device: torch.device, bf16: bool) -> Tuple[Any, Any, int]:
    from safetensors.torch import load_file
    from transformers import AutoModel, AutoTokenizer

    cfg = json.loads((retriever_dir / "mindfall_retriever_config.json").read_text())
    model_name = str(cfg["config"]["model_name"])
    pooling = str(cfg.get("pooling", "cls"))
    embed_dim = int(cfg.get("embed_dim", 768))
    max_seq_len = int(cfg["config"].get("max_seq_len", 384))

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    backbone = AutoModel.from_pretrained(
        model_name,
        dtype=torch.bfloat16 if bf16 else torch.float32,
    )
    hidden_size = int(backbone.config.hidden_size)
    _, _, _, _, MindfallBiEncoder, _ = build_torch_components()
    bienc = MindfallBiEncoder(backbone=backbone, hidden_size=hidden_size, embed_dim=embed_dim, pooling=pooling)
    sd = load_file(str(retriever_dir / "model.safetensors"))
    bienc.load_state_dict(sd, strict=True)
    bienc.to(device).eval()
    return bienc, tokenizer, max_seq_len


def _encode_texts_p2c(
    bienc: Any,
    tokenizer: Any,
    texts: Sequence[str],
    max_seq_len: int,
    device: torch.device,
    batch_size: int = 128,
) -> np.ndarray:
    chunks_out: List[np.ndarray] = []
    with torch.no_grad():
        for st in range(0, len(texts), batch_size):
            batch = list(texts[st : st + batch_size])
            enc = tokenizer(
                batch,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=max_seq_len,
            )
            inp = enc["input_ids"].to(device)
            am = enc["attention_mask"].to(device)
            vec = bienc(inp, am).cpu().float().numpy()
            chunks_out.append(vec)
    return np.concatenate(chunks_out, axis=0) if chunks_out else np.zeros((0, 768), dtype=np.float32)


def _compute_retrieval_metrics(
    ranked_indices: Sequence[int],
    gold_indices: Sequence[int],
    k_hit: int = 10,
    k_rec: int = 5,
    total_gold_count: Optional[int] = None,
) -> Tuple[float, float, float]:
    if not gold_indices:
        return 0.0, 0.0, 0.0
    gset = set(gold_indices)
    denom = max(len(gset), int(total_gold_count)) if total_gold_count is not None else len(gset)
    hit10 = 1.0 if any(i in gset for i in ranked_indices[:k_hit]) else 0.0
    rec5 = float(sum(1 for i in ranked_indices[:k_rec] if i in gset)) / float(max(1, denom))
    rr = 0.0
    for pos, idx in enumerate(ranked_indices[:k_hit], start=1):
        if idx in gset:
            rr = 1.0 / float(pos)
            break
    return hit10, rec5, rr


def _build_allowed_mask(
    repo_ids: np.ndarray,
    valid_from: np.ndarray,
    valid_to: np.ndarray,
    is_active: np.ndarray,
    symbol_paths: Sequence[str],
    q_repo_id: Optional[int],
    q_as_of_ts: Optional[int],
    q_prefix: Optional[str],
    tenant_ids: Optional[np.ndarray] = None,
    q_tenant_id: Optional[int] = None,
) -> np.ndarray:
    if q_as_of_ts is not None:
        m = (valid_from <= q_as_of_ts) & (valid_to >= q_as_of_ts)
    else:
        m = is_active.copy()
    if q_tenant_id is not None:
        if tenant_ids is None:
            raise ValueError("tenant_ids array is required when q_tenant_id is specified")
        m = m & (tenant_ids == int(q_tenant_id))
    if q_repo_id is not None:
        m = m & (repo_ids == int(q_repo_id))
    if q_prefix:
        pref_mask = np.fromiter((sp.startswith(q_prefix) for sp in symbol_paths), dtype=bool, count=len(symbol_paths))
        m = m & pref_mask
    return m


def _dense_topk(
    q_vecs: np.ndarray,  # [D] or [M, D]
    corpus_emb: np.ndarray,  # [N, D]
    allowed_mask: np.ndarray,
    top_k: int = 100,
) -> List[Tuple[int, float]]:
    if q_vecs.ndim == 1:
        scores = corpus_emb @ q_vecs
    else:
        scores = (corpus_emb @ q_vecs.T).max(axis=1)
    scores = np.where(allowed_mask, scores, -1e9)
    n_valid = int(np.count_nonzero(allowed_mask))
    if n_valid == 0:
        return []
    k_use = min(top_k, n_valid)
    idx = np.argpartition(-scores, k_use - 1)[:k_use]
    idx = idx[np.argsort(-scores[idx])]
    return [(int(i), float(scores[i])) for i in idx if scores[i] > -1e8]


def _eval_arm_summary(
    name: str,
    per_q_results: Sequence[Tuple[str, float, float, float]],
) -> Dict[str, Any]:
    n = len(per_q_results)
    if n == 0:
        return {"arm": name, "n": 0, "hit_at_10": 0.0, "recall_at_5": 0.0, "mrr_at_10": 0.0, "by_domain": {}}
    hit10 = sum(x[1] for x in per_q_results) / n
    rec5 = sum(x[2] for x in per_q_results) / n
    mrr10 = sum(x[3] for x in per_q_results) / n
    by_dom: Dict[str, List[Tuple[float, float, float]]] = {}
    for dom, h, r, m in per_q_results:
        by_dom.setdefault(dom, []).append((h, r, m))
    dom_out = {
        d: {
            "n": len(vs),
            "hit_at_10": round(sum(v[0] for v in vs) / len(vs), 4),
            "recall_at_5": round(sum(v[1] for v in vs) / len(vs), 4),
            "mrr_at_10": round(sum(v[2] for v in vs) / len(vs), 4),
        }
        for d, vs in sorted(by_dom.items())
    }
    return {
        "arm": name,
        "n": n,
        "hit_at_10": round(hit10, 4),
        "recall_at_5": round(rec5, 4),
        "mrr_at_10": round(mrr10, 4),
        "by_domain": dom_out,
    }


def _cache_bolt_l8_states(
    model: Any,
    tokenizer: Any,
    texts: Sequence[str],
    device: torch.device,
    max_len: int = 128,
    batch_size: int = 64,
) -> List[torch.Tensor]:
    """Return list of bf16 CPU tensors [L_i, d_model] from Bolt hidden_states[9]."""
    out: List[torch.Tensor] = []
    with torch.no_grad():
        for st in range(0, len(texts), batch_size):
            batch = list(texts[st : st + batch_size])
            enc = tokenizer(batch, return_tensors="pt", padding=True, truncation=True, max_length=max_len)
            inp = {k: v.to(device) for k, v in enc.items() if k in ("input_ids", "attention_mask")}
            hs = model(**inp, output_hidden_states=True, use_cache=False).hidden_states[9]
            mb = enc["attention_mask"].bool()
            for bi in range(len(batch)):
                m_row = mb[bi].to(device)
                out.append(hs[bi][m_row].to(dtype=torch.bfloat16).cpu())
    return out


def _collate_h(states: Sequence[torch.Tensor], d_model: int, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
    B = len(states)
    L = max(int(s.shape[0]) for s in states)
    h = torch.zeros((B, L, d_model), dtype=torch.float32, device=device)
    m = torch.zeros((B, L), dtype=torch.bool, device=device)
    for bi, s in enumerate(states):
        sl = int(s.shape[0])
        h[bi, :sl] = s.to(device=device, dtype=torch.float32)
        m[bi, :sl] = True
    return h, m


def _bench_emitter_ms(emitter: nn.Module, d_model: int, seq_len: int = 48, iters: int = 30) -> Dict[str, float]:
    out: Dict[str, float] = {}
    for dev_name in (["cuda", "cpu"] if torch.cuda.is_available() else ["cpu"]):
        dev = torch.device(dev_name)
        m_copy = type(emitter)(
            d_model=d_model,
            out_dim=emitter.out_dim,
            pooling_mode=emitter.pooling_mode,
            num_queries=emitter.num_queries,
        ).to(dev).eval()
        m_copy.load_state_dict(emitter.state_dict())
        h = torch.randn((1, seq_len, d_model), device=dev)
        mk = torch.ones((1, seq_len), dtype=torch.bool, device=dev)
        with torch.no_grad():
            for _ in range(5):
                m_copy(h, mk)
            if dev_name == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(iters):
                m_copy(h, mk)
            if dev_name == "cuda":
                torch.cuda.synchronize()
            out[f"emitter_{dev_name}_ms"] = round(((time.perf_counter() - t0) / iters) * 1000.0, 4)
    return out


def run_p52(args: argparse.Namespace) -> Dict[str, Any]:
    t0 = time.time()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"[p52] Loading corpus & embeddings from {args.corpus} / {args.corpus_emb}...")
    corpus = list(iter_jsonl(Path(args.corpus)))
    n_corpus = len(corpus)
    corpus_emb = read_f32_matrix(Path(args.corpus_emb), dim=768, expected_rows=n_corpus)
    # Ensure unit-normalized for cosine dot product.
    norms = np.linalg.norm(corpus_emb, axis=1, keepdims=True)
    corpus_emb = corpus_emb / np.maximum(norms, 1e-6)
    id_to_idx = {int(c["id"]): idx for idx, c in enumerate(corpus)}
    tenant_ids = np.asarray(
        [int(c["tenant_id"]) if c.get("tenant_id") is not None else -1 for c in corpus],
        dtype=np.int64,
    )
    repo_ids = np.asarray([int(c.get("repo_id", -1)) for c in corpus], dtype=np.int64)
    valid_from = np.asarray([int(c.get("valid_from_ts", 0)) for c in corpus], dtype=np.int64)
    valid_to = np.asarray([int(c.get("valid_to_ts", (1 << 62))) for c in corpus], dtype=np.int64)
    is_active = np.asarray([str(c.get("state", "active")) == "active" for c in corpus], dtype=bool)
    symbol_paths = [str(c.get("symbol_path", "")) for c in corpus]
    print(f"[p52] Loaded {n_corpus} corpus chunks ({int(is_active.sum())} active)")

    print("[p52] Building deterministic code-aware BM25 index over all corpus chunks...")
    t_bm = time.time()
    bm25 = FastCorpusBm25(corpus)
    print(f"[p52] BM25 index built in {time.time() - t_bm:.1f}s (vocab={len(bm25.postings)}, avgdl={bm25.avgdl:.1f})")

    # Load frozen P2c retriever & run mandatory alignment sanity check on chunks [0..8].
    print(f"[p52] Loading frozen P2c retriever from {args.retriever_dir}...")
    bienc, ret_tok, ret_max_len = _load_p2c_retriever(Path(args.retriever_dir), device, bf16=args.bf16)
    check_texts = [f"{corpus[i].get('symbol_path', '')}\n{corpus[i].get('content', '')}" for i in range(8)]
    check_vecs = _encode_texts_p2c(bienc, ret_tok, check_texts, ret_max_len, device, batch_size=8)
    align_cos = [float(np.dot(check_vecs[i], corpus_emb[i])) for i in range(8)]
    min_align_cos = min(align_cos)
    print(f"[p52] Alignment sanity check (chunks 0..8): min_cos={min_align_cos:.5f}, all={[round(c, 5) for c in align_cos]}")
    if min_align_cos < 0.99:
        raise RuntimeError(
            f"Corpus embedding alignment sanity check FAILED (min_cos={min_align_cos:.5f} < 0.99): "
            f"cosines={[round(c, 5) for c in align_cos]}"
        )

    # Load train/dev/eval sets strictly separated.
    train_rows = extract_sft_query_pairs(Path(args.train_data))
    dev_rows = extract_sft_query_pairs(Path(args.dev_data))
    locked_raw = list(iter_jsonl(Path(args.eval_queries)))
    eval_rows = [
        q for q in locked_raw
        if (not bool(q.get("abstain", False))) and len(q.get("gold_ids") or []) > 0
    ]
    print(f"[p52] Splits: train={len(train_rows)}, dev={len(dev_rows)}, locked_pos_eval={len(eval_rows)} / {len(locked_raw)}")

    # Compute P2c target embeddings for train/dev/eval.
    print("[p52] Encoding P2c target embeddings (explicit <mem_query> for train/dev, user query for eval)...")
    t_enc = time.time()
    train_tgt = _encode_texts_p2c(bienc, ret_tok, [r["target_query"] for r in train_rows], ret_max_len, device)
    dev_tgt = _encode_texts_p2c(bienc, ret_tok, [r["target_query"] for r in dev_rows], ret_max_len, device)
    eval_q_texts = [str(q.get("query_text", "")) for q in eval_rows]
    # Measure P2c single-query latency.
    t_ret_lat = time.perf_counter()
    for i in range(min(30, len(eval_q_texts))):
        _encode_texts_p2c(bienc, ret_tok, [eval_q_texts[i]], ret_max_len, device, batch_size=1)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    p2c_gpu_ms = round(((time.perf_counter() - t_ret_lat) / max(1, min(30, len(eval_q_texts)))) * 1000.0, 4)
    eval_p2c_vecs = _encode_texts_p2c(bienc, ret_tok, eval_q_texts, ret_max_len, device)
    print(f"[p52] P2c encoding done in {time.time() - t_enc:.1f}s (single-query GPU={p2c_gpu_ms} ms)")

    del bienc
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # Load frozen Bolt & cache layer-8 hidden states for train/dev/eval user prompts ONLY (0 generated tokens).
    print(f"[p52] Loading frozen Bolt {args.model} to cache layer-8 question states...")
    from transformers import AutoModelForCausalLM, AutoTokenizer

    bolt_tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    if bolt_tok.pad_token is None:
        bolt_tok.pad_token = bolt_tok.eos_token
    bolt_model = AutoModelForCausalLM.from_pretrained(
        args.model,
        dtype=torch.bfloat16 if args.bf16 else torch.float32,
        trust_remote_code=True,
    ).to(device).eval()
    d_model = int(getattr(bolt_model.config, "hidden_size", 2560))

    t_b = time.time()
    train_h = _cache_bolt_l8_states(bolt_model, bolt_tok, [r["user_prompt"] for r in train_rows], device)
    dev_h = _cache_bolt_l8_states(bolt_model, bolt_tok, [r["user_prompt"] for r in dev_rows], device)
    eval_h = _cache_bolt_l8_states(bolt_model, bolt_tok, eval_q_texts, device)
    print(f"[p52] Cached Bolt layer-8 states (d_model={d_model}) in {time.time() - t_b:.1f}s")

    del bolt_model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # Convert targets to GPU tensors.
    train_tgt_t = torch.from_numpy(train_tgt).to(device)
    dev_tgt_t = torch.from_numpy(dev_tgt).to(device)

    # Train all 4 pooling modes and pick the best strictly on dev_eval cosine similarity!
    emitters: Dict[str, ZeroTokenQueryEmitter] = {}
    dev_scores: Dict[str, float] = {}
    train_logs: Dict[str, Dict[str, float]] = {}
    best_mode = "attention_pool"
    best_dev_cos = -1.0

    n_train = len(train_rows)
    for mode in POOLING_MODES:
        print(f"[p52] Training ZeroTokenQueryEmitter mode={mode} ({args.steps} steps, bs={args.batch_size})...")
        emitter = ZeroTokenQueryEmitter(d_model=d_model, out_dim=768, pooling_mode=mode, num_queries=4).to(device)
        opt = torch.optim.AdamW(emitter.parameters(), lr=args.lr, weight_decay=0.01)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, args.steps), eta_min=args.lr * 0.05)
        emitter.train()
        last_l: Dict[str, float] = {}
        for step in range(1, args.steps + 1):
            idxs = [random.randrange(n_train) for _ in range(args.batch_size)]
            bh, bm = _collate_h([train_h[i] for i in idxs], d_model, device)
            bt = train_tgt_t[idxs]
            opt.zero_grad(set_to_none=True)
            pred = emitter(bh, bm)
            losses = compute_emitter_loss(pred, bt)
            losses["total"].backward()
            torch.nn.utils.clip_grad_norm_(emitter.parameters(), 1.0)
            opt.step()
            sched.step()
            last_l = {k: round(float(v.item()), 5) for k, v in losses.items()}
        emitter.eval()
        cos_sum = 0.0
        with torch.no_grad():
            for st in range(0, len(dev_h), 64):
                bh, bm = _collate_h(dev_h[st : st + 64], d_model, device)
                bt = dev_tgt_t[st : st + 64]
                pred = emitter(bh, bm)
                if pred.dim() == 2:
                    c = (pred * bt).sum(dim=-1)
                else:
                    c = torch.einsum("bmd,bd->bm", pred, bt).max(dim=-1).values
                cos_sum += float(c.sum().item())
        dev_cos = cos_sum / max(1, len(dev_h))
        emitters[mode] = emitter
        dev_scores[mode] = round(dev_cos, 5)
        train_logs[mode] = last_l
        print(f"[p52]   mode={mode} dev_mean_cos={dev_cos:.5f} final_loss={last_l}")
        if dev_cos > best_dev_cos:
            best_dev_cos = dev_cos
            best_mode = mode

    print(f"[p52] Selected best pooling mode on dev_eval: {best_mode} (cos={best_dev_cos:.5f})")

    # Build explicit training-only sparse vocabulary & train LowRankSparseEmitter (r=32).
    id_to_term, term_to_id, vocab_collisions = build_explicit_sparse_vocab(train_rows, max_vocab=32768)
    assert vocab_collisions == 0, f"Sparse vocab collision detected: {vocab_collisions}"
    v_size = len(id_to_term)
    sparse_emitter = LowRankSparseEmitter(d_model=d_model, rank=32, vocab_size=v_size).to(device)
    sp_params = sparse_emitter.active_param_count()
    sp_fac = sparse_emitter.factorized_matmul_params()
    print(f"[p52] Training LowRankSparseEmitter (rank=32, vocab={v_size}, collisions=0, params={sp_params}, factorized={sp_fac})...")
    train_sp_targets: List[List[int]] = []
    for r in train_rows:
        toks = set(code_aware_tokenize(r["target_query"]))
        train_sp_targets.append([term_to_id[t] for t in toks if t in term_to_id])
    sp_opt = torch.optim.AdamW(sparse_emitter.parameters(), lr=args.lr * 2.0, weight_decay=0.01)
    sp_sched = torch.optim.lr_scheduler.CosineAnnealingLR(sp_opt, T_max=max(1, args.steps), eta_min=args.lr * 0.1)
    sparse_emitter.train()
    sp_last_loss = 0.0
    pos_weight = torch.tensor(20.0, device=device)
    for step in range(1, args.steps + 1):
        idxs = [random.randrange(n_train) for _ in range(args.batch_size)]
        bh, bm = _collate_h([train_h[i] for i in idxs], d_model, device)
        tgt = torch.zeros((len(idxs), v_size), dtype=torch.float32, device=device)
        for bi, ri in enumerate(idxs):
            for tid in train_sp_targets[ri]:
                tgt[bi, tid] = 1.0
        sp_opt.zero_grad(set_to_none=True)
        logits = sparse_emitter(bh, bm)
        loss = F.binary_cross_entropy_with_logits(logits, tgt, pos_weight=pos_weight)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(sparse_emitter.parameters(), 1.0)
        sp_opt.step()
        sp_sched.step()
        sp_last_loss = float(loss.item())
    sparse_emitter.eval()
    print(f"[p52] LowRankSparseEmitter final_bce={sp_last_loss:.5f}")

    # Precompute eval predicted vectors for all 4 pooling modes + sparse top-16 expansions.
    eval_e_vecs: Dict[str, np.ndarray] = {}
    with torch.no_grad():
        for mode, em in emitters.items():
            preds = []
            for st in range(0, len(eval_h), 64):
                bh, bm = _collate_h(eval_h[st : st + 64], d_model, device)
                preds.append(em(bh, bm).cpu().numpy())
            eval_e_vecs[mode] = np.concatenate(preds, axis=0)

        sp_expansions: List[Dict[str, float]] = []
        for st in range(0, len(eval_h), 64):
            bh, bm = _collate_h(eval_h[st : st + 64], d_model, device)
            probs = torch.sigmoid(sparse_emitter(bh, bm))
            topv, topi = torch.topk(probs, k=min(16, v_size), dim=-1)
            for bi in range(probs.size(0)):
                d: Dict[str, float] = {}
                for w_val, t_idx in zip(topv[bi].tolist(), topi[bi].tolist()):
                    if w_val >= 0.15:
                        d[id_to_term[int(t_idx)]] = float(w_val) * 0.5
                sp_expansions.append(d)

    # Evaluate matched arms on BOTH `no_prefix_strict` and `scoped_prefix`.
    eval_results: Dict[str, Dict[str, Any]] = {}
    for scope_mode in ("no_prefix_strict", "scoped_prefix"):
        print(f"[p52] Evaluating locked {len(eval_rows)} queries over {n_corpus} chunks ({scope_mode})...")
        per_arm: Dict[str, List[Tuple[str, float, float, float]]] = {
            "A_dense": [],
            "A_hybrid": [],
            **{f"E_dense_{m}": [] for m in POOLING_MODES},
            "F_hybrid_det": [],
            "F_hybrid_sparse": [],
        }
        for qi, q in enumerate(eval_rows):
            dom = str(q.get("domain", "unknown"))
            gold_idxs = [id_to_idx[int(g)] for g in q["gold_ids"] if int(g) in id_to_idx]
            if not gold_idxs:
                continue
            q_repo = int(q["repo_id"]) if q.get("repo_id") is not None else None
            q_asof = int(q["as_of_ts"]) if q.get("as_of_ts") is not None else None
            q_tenant = int(q["tenant_id"]) if q.get("tenant_id") is not None else None
            q_pref = str(q.get("symbol_prefix") or "") if scope_mode == "scoped_prefix" else None
            allowed = _build_allowed_mask(repo_ids, valid_from, valid_to, is_active, symbol_paths, q_repo, q_asof, q_pref, tenant_ids=tenant_ids, q_tenant_id=q_tenant)

            # Deterministic code-aware BM25 term weights from user query.
            det_terms: Dict[str, float] = {}
            for t in code_aware_tokenize(eval_q_texts[qi]):
                det_terms[t] = det_terms.get(t, 0.0) + 1.0
            bm_det = bm25.score_terms(det_terms, allowed, top_k=100)

            sp_terms = dict(det_terms)
            for t, w in sp_expansions[qi].items():
                sp_terms[t] = sp_terms.get(t, 0.0) + w
            bm_sp = bm25.score_terms(sp_terms, allowed, top_k=100)

            # Arm A
            a_d = _dense_topk(eval_p2c_vecs[qi], corpus_emb, allowed, top_k=100)
            per_arm["A_dense"].append((dom, *_compute_retrieval_metrics([i for i, _ in a_d], gold_idxs)))
            a_h = rrf_fuse_rankings([a_d, bm_det], weights=[1.0, 1.0], k=60, top_n=20)
            per_arm["A_hybrid"].append((dom, *_compute_retrieval_metrics(a_h, gold_idxs)))

            # Arm E (all 4 pooling modes)
            best_e_rank: List[Tuple[int, float]] = []
            for m in POOLING_MODES:
                e_d = _dense_topk(eval_e_vecs[m][qi], corpus_emb, allowed, top_k=100)
                per_arm[f"E_dense_{m}"].append((dom, *_compute_retrieval_metrics([i for i, _ in e_d], gold_idxs)))
                if m == best_mode:
                    best_e_rank = e_d

            # Arm F (best E + deterministic BM25, and + rank-32 learned sparse)
            f_det = rrf_fuse_rankings([best_e_rank, bm_det], weights=[1.0, 1.0], k=60, top_n=20)
            per_arm["F_hybrid_det"].append((dom, *_compute_retrieval_metrics(f_det, gold_idxs)))
            f_sp = rrf_fuse_rankings([best_e_rank, bm_sp], weights=[1.0, 1.0], k=60, top_n=20)
            per_arm["F_hybrid_sparse"].append((dom, *_compute_retrieval_metrics(f_sp, gold_idxs)))

        eval_results[scope_mode] = {arm: _eval_arm_summary(arm, vals) for arm, vals in per_arm.items()}

    # Compute P5.2 pass gate strictly on `no_prefix_strict` (>= 90% of matched Arm A on BOTH Hit@10 and Recall@5).
    strict = eval_results["no_prefix_strict"]
    a_d_res = strict["A_dense"]
    a_h_res = strict["A_hybrid"]
    e_best_res = strict[f"E_dense_{best_mode}"]
    f_det_res = strict["F_hybrid_det"]
    f_sp_res = strict["F_hybrid_sparse"]

    def ratio(num: float, den: float) -> float:
        return round(num / max(1e-9, den), 4)

    e_vs_ad = {
        "hit_at_10_ratio": ratio(e_best_res["hit_at_10"], a_d_res["hit_at_10"]),
        "recall_at_5_ratio": ratio(e_best_res["recall_at_5"], a_d_res["recall_at_5"]),
    }
    f_det_vs_ah = {
        "hit_at_10_ratio": ratio(f_det_res["hit_at_10"], a_h_res["hit_at_10"]),
        "recall_at_5_ratio": ratio(f_det_res["recall_at_5"], a_h_res["recall_at_5"]),
    }
    f_sp_vs_ah = {
        "hit_at_10_ratio": ratio(f_sp_res["hit_at_10"], a_h_res["hit_at_10"]),
        "recall_at_5_ratio": ratio(f_sp_res["recall_at_5"], a_h_res["recall_at_5"]),
    }
    gate_e_pass = e_vs_ad["hit_at_10_ratio"] >= 0.90 and e_vs_ad["recall_at_5_ratio"] >= 0.90
    gate_f_det_pass = f_det_vs_ah["hit_at_10_ratio"] >= 0.90 and f_det_vs_ah["recall_at_5_ratio"] >= 0.90
    gate_f_sp_pass = f_sp_vs_ah["hit_at_10_ratio"] >= 0.90 and f_sp_vs_ah["recall_at_5_ratio"] >= 0.90

    lat = _bench_emitter_ms(emitters[best_mode], d_model)
    lat["p2c_single_query_gpu_ms"] = p2c_gpu_ms

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save({
        "state_dict": emitters[best_mode].state_dict(),
        "d_model": d_model,
        "out_dim": 768,
        "pooling_mode": best_mode,
        "num_queries": 4 if best_mode == "multi_query" else 1,
    }, out_dir / "best_query_emitter.pt")
    torch.save({
        "state_dict": sparse_emitter.state_dict(),
        "d_model": d_model,
        "rank": 32,
        "vocab_size": v_size,
        "collision_count": vocab_collisions,
    }, out_dir / "sparse_emitter_rank32.pt")

    report = {
        "version": "p5.2_zero_token_query_emitter",
        "elapsed_s": round(time.time() - t0, 1),
        "corpus_chunks": n_corpus,
        "eval_queries": len(eval_rows),
        "alignment_check": {
            "min_cosine": round(min_align_cos, 6),
            "cosines": [round(c, 6) for c in align_cos],
            "passed": min_align_cos >= 0.99,
        },
        "d_model": d_model,
        "dev_mean_cos_by_pooling": dev_scores,
        "selected_pooling_mode": best_mode,
        "train_final_losses": train_logs,
        "sparse_emitter": {
            "rank": 32,
            "vocab_size": v_size,
            "collision_count": vocab_collisions,
            "active_params": sp_params,
            "factorized_matmul_params": sp_fac,
            "final_bce": round(sp_last_loss, 5),
        },
        "latency": lat,
        "eval": eval_results,
        "gate_verdict": {
            "scope": "no_prefix_strict",
            "threshold_ratio": 0.90,
            "E_vs_A_dense": {**e_vs_ad, "passed": gate_e_pass},
            "F_det_vs_A_hybrid": {**f_det_vs_ah, "passed": gate_f_det_pass},
            "F_sparse_vs_A_hybrid": {**f_sp_vs_ah, "passed": gate_f_sp_pass},
            "any_passed": gate_e_pass or gate_f_det_pass or gate_f_sp_pass,
        },
    }
    rp = out_dir / "p52_query_emitter_report.json"
    rp.write_text(json.dumps(report, indent=2) + "\n")
    print(f"[p52] Report written to {rp}")
    print(json.dumps(report["gate_verdict"], indent=2))
    return report


class MultiLayerQueryEmitter(nn.Module):
    """Per-layer LayerNorm + learnable softmax fusion + attention pool + 2-layer residual MLP."""

    def __init__(
        self,
        d_model: int = 2560,
        num_layers: int = 3,
        out_dim: int = 768,
        hidden_dim: int = 1536,
        dropout: float = 0.05,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.num_layers = int(num_layers)
        self.out_dim = int(out_dim)
        self.layer_norms = nn.ModuleList([nn.LayerNorm(self.d_model) for _ in range(self.num_layers)])
        self.layer_logits = nn.Parameter(torch.zeros(self.num_layers))
        self.pool_score = nn.Linear(self.d_model, 1)
        self.in_proj = nn.Linear(self.d_model, hidden_dim)
        self.res_block = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.out_proj = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, self.out_dim),
        )

    def forward(self, h_layers: Sequence[torch.Tensor], mask: torch.Tensor) -> torch.Tensor:
        if len(h_layers) != self.num_layers:
            raise ValueError(f"Expected {self.num_layers} layers, got {len(h_layers)}")
        weights = F.softmax(self.layer_logits.float(), dim=0)
        fused = None
        for idx, (ln, h) in enumerate(zip(self.layer_norms, h_layers)):
            term = weights[idx] * ln(h.float())
            fused = term if fused is None else (fused + term)
        mb = mask.bool()
        scores = self.pool_score(fused).squeeze(-1).masked_fill(~mb, -1e4)
        w = F.softmax(scores, dim=-1).unsqueeze(-1)
        pooled = (fused * w).sum(dim=1)
        z = self.in_proj(pooled)
        z = z + self.res_block(z)
        return F.normalize(self.out_proj(z), p=2, dim=-1, eps=1e-6)


def compute_multilayer_emitter_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    temperature: float = 0.07,
) -> Dict[str, torch.Tensor]:
    """L_cos + 2.0 * L_mse + 0.5 * L_nce for universal Bolt->P2c alignment."""
    p = F.normalize(pred.float(), p=2, dim=-1, eps=1e-6)
    tgt = F.normalize(target.float(), p=2, dim=-1, eps=1e-6)
    l_cos = (1.0 - (p * tgt).sum(dim=-1)).mean()
    l_mse = F.mse_loss(p, tgt)
    labels = torch.arange(tgt.size(0), device=tgt.device, dtype=torch.long)
    sim = torch.matmul(p, tgt.transpose(0, 1)) / temperature
    l_nce = F.cross_entropy(sim, labels)
    total = l_cos + 2.0 * l_mse + 0.5 * l_nce
    return {"total": total, "cos": l_cos, "mse": l_mse, "nce": l_nce}


def _cache_bolt_multilayer_states(
    model: Any,
    tokenizer: Any,
    texts: Sequence[str],
    device: torch.device,
    layer_indices: Sequence[int] = (9, 17, 24),
    max_len: int = 128,
    batch_size: int = 64,
) -> List[List[torch.Tensor]]:
    """Return [num_layers][N] lists of bf16 CPU tensors [L_i, d_model] in ONE forward pass."""
    out: List[List[torch.Tensor]] = [[] for _ in layer_indices]
    with torch.no_grad():
        for st in range(0, len(texts), batch_size):
            batch = list(texts[st : st + batch_size])
            enc = tokenizer(batch, return_tensors="pt", padding=True, truncation=True, max_length=max_len)
            inp = {k: v.to(device) for k, v in enc.items() if k in ("input_ids", "attention_mask")}
            hs_all = model(**inp, output_hidden_states=True, use_cache=False).hidden_states
            mb = enc["attention_mask"].bool()
            for bi in range(len(batch)):
                m_row = mb[bi].to(device)
                for li, h_idx in enumerate(layer_indices):
                    out[li].append(hs_all[h_idx][bi][m_row].to(dtype=torch.bfloat16).cpu())
    return out


def run_p52b(args: argparse.Namespace) -> Dict[str, Any]:
    t0 = time.time()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    layer_nums = (8, 16, 23)
    hs_indices = (9, 17, 24)

    print(f"[p52b] Loading corpus & embeddings from {args.corpus} / {args.corpus_emb}...")
    corpus = list(iter_jsonl(Path(args.corpus)))
    n_corpus = len(corpus)
    corpus_emb = read_f32_matrix(Path(args.corpus_emb), dim=768, expected_rows=n_corpus)
    corpus_emb = corpus_emb / np.maximum(np.linalg.norm(corpus_emb, axis=1, keepdims=True), 1e-6)
    id_to_idx = {int(c["id"]): idx for idx, c in enumerate(corpus)}
    tenant_ids = np.asarray(
        [int(c["tenant_id"]) if c.get("tenant_id") is not None else -1 for c in corpus],
        dtype=np.int64,
    )
    repo_ids = np.asarray([int(c.get("repo_id", -1)) for c in corpus], dtype=np.int64)
    valid_from = np.asarray([int(c.get("valid_from_ts", 0)) for c in corpus], dtype=np.int64)
    valid_to = np.asarray([int(c.get("valid_to_ts", (1 << 62))) for c in corpus], dtype=np.int64)
    is_active = np.asarray([str(c.get("state", "active")) == "active" for c in corpus], dtype=bool)
    symbol_paths = [str(c.get("symbol_path", "")) for c in corpus]

    print("[p52b] Building deterministic code-aware BM25 index...")
    bm25 = FastCorpusBm25(corpus)

    print(f"[p52b] Loading frozen P2c retriever from {args.retriever_dir}...")
    bienc, ret_tok, ret_max_len = _load_p2c_retriever(Path(args.retriever_dir), device, bf16=args.bf16)
    check_texts = [f"{corpus[i].get('symbol_path', '')}\n{corpus[i].get('content', '')}" for i in range(8)]
    check_vecs = _encode_texts_p2c(bienc, ret_tok, check_texts, ret_max_len, device, batch_size=8)
    align_cos = [float(np.dot(check_vecs[i], corpus_emb[i])) for i in range(8)]
    min_align_cos = min(align_cos)
    print(f"[p52b] Alignment check: min_cos={min_align_cos:.5f}")
    if min_align_cos < 0.99:
        raise RuntimeError(f"Alignment check FAILED (min_cos={min_align_cos:.5f} < 0.99)")

    # Build strict train-only universal + explicit-query pairs (NO dev/locked leakage).
    train_raw = extract_sft_query_pairs(Path(args.train_data))
    dev_rows = extract_sft_query_pairs(Path(args.dev_data))
    locked_raw = list(iter_jsonl(Path(args.eval_queries)))
    eval_rows = [
        q for q in locked_raw
        if (not bool(q.get("abstain", False))) and len(q.get("gold_ids") or []) > 0
    ]
    eval_q_texts = [str(q.get("query_text", "")) for q in eval_rows]

    train_user_texts = [r["user_prompt"] for r in train_raw]
    train_target_query_texts = [r["target_query"] for r in train_raw]
    has_exp = [r["has_explicit_mem_query"] == "1" and r["target_query"] != r["user_prompt"] for r in train_raw]
    print(f"[p52b] Splits: train_rows={len(train_raw)} (explicit_mem_query={sum(has_exp)}), dev={len(dev_rows)}, locked_pos={len(eval_rows)}")

    # Encode P2c target vectors: BOTH user_prompt (universal encoder) AND target_query!
    train_user_tgt = _encode_texts_p2c(bienc, ret_tok, train_user_texts, ret_max_len, device)
    train_exp_idxs = [i for i, flag in enumerate(has_exp) if flag]
    train_exp_tgt = _encode_texts_p2c(bienc, ret_tok, [train_target_query_texts[i] for i in train_exp_idxs], ret_max_len, device)
    dev_user_tgt = _encode_texts_p2c(bienc, ret_tok, [r["user_prompt"] for r in dev_rows], ret_max_len, device)
    eval_p2c_vecs = _encode_texts_p2c(bienc, ret_tok, eval_q_texts, ret_max_len, device)
    t_lat = time.perf_counter()
    for i in range(min(30, len(eval_q_texts))):
        _encode_texts_p2c(bienc, ret_tok, [eval_q_texts[i]], ret_max_len, device, batch_size=1)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    p2c_gpu_ms = round(((time.perf_counter() - t_lat) / max(1, min(30, len(eval_q_texts)))) * 1000.0, 4)

    del bienc
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # Build unified training pair index list: (train_user_idx, target_tensor_row_idx).
    # Stack all target vectors into one GPU tensor for fast indexing.
    all_tgt_np = np.concatenate([train_user_tgt, train_exp_tgt], axis=0)
    all_tgt_t = torch.from_numpy(all_tgt_np).to(device)
    dev_tgt_t = torch.from_numpy(dev_user_tgt).to(device)
    train_pair_index: List[Tuple[int, int]] = [(i, i) for i in range(len(train_raw))]
    for offset, orig_i in enumerate(train_exp_idxs):
        train_pair_index.append((orig_i, len(train_raw) + offset))
    print(f"[p52b] Total universal+rewrite training pairs: {len(train_pair_index)}")

    print(f"[p52b] Caching Bolt layers {layer_nums} (hs={hs_indices}) in ONE pass...")
    from transformers import AutoModelForCausalLM, AutoTokenizer

    bolt_tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    if bolt_tok.pad_token is None:
        bolt_tok.pad_token = bolt_tok.eos_token
    bolt_model = AutoModelForCausalLM.from_pretrained(
        args.model,
        dtype=torch.bfloat16 if args.bf16 else torch.float32,
        trust_remote_code=True,
    ).to(device).eval()
    d_model = int(getattr(bolt_model.config, "hidden_size", 2560))

    t_b = time.time()
    train_h_ml = _cache_bolt_multilayer_states(bolt_model, bolt_tok, train_user_texts, device, layer_indices=hs_indices)
    dev_h_ml = _cache_bolt_multilayer_states(bolt_model, bolt_tok, [r["user_prompt"] for r in dev_rows], device, layer_indices=hs_indices)
    eval_h_ml = _cache_bolt_multilayer_states(bolt_model, bolt_tok, eval_q_texts, device, layer_indices=hs_indices)
    print(f"[p52b] Cached 3 layers (d_model={d_model}) in {time.time() - t_b:.1f}s")

    del bolt_model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    n_pairs = len(train_pair_index)
    single_emitters: Dict[str, ZeroTokenQueryEmitter] = {}
    dev_cos_map: Dict[str, float] = {}
    train_logs: Dict[str, Dict[str, float]] = {}

    # Train single-layer attention_pool emitters at layers 8, 16, 23.
    for li, lnum in enumerate(layer_nums):
        name = f"E_dense_layer{lnum}"
        print(f"[p52b] Training {name} ({args.steps} steps, bs={args.batch_size}, lr={args.lr})...")
        em = ZeroTokenQueryEmitter(d_model=d_model, out_dim=768, pooling_mode="attention_pool", hidden_dim=1536).to(device)
        opt = torch.optim.AdamW(em.parameters(), lr=args.lr, weight_decay=0.01)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, args.steps), eta_min=args.lr * 0.05)
        em.train()
        last_l: Dict[str, float] = {}
        for step in range(1, args.steps + 1):
            sel = [train_pair_index[random.randrange(n_pairs)] for _ in range(args.batch_size)]
            bh, bm = _collate_h([train_h_ml[li][u] for u, _ in sel], d_model, device)
            bt = all_tgt_t[[ti for _, ti in sel]]
            opt.zero_grad(set_to_none=True)
            pred = em(bh, bm)
            losses = compute_multilayer_emitter_loss(pred, bt)
            losses["total"].backward()
            torch.nn.utils.clip_grad_norm_(em.parameters(), 1.0)
            opt.step()
            sched.step()
            last_l = {k: round(float(v.item()), 5) for k, v in losses.items()}
        em.eval()
        cs = 0.0
        with torch.no_grad():
            for st in range(0, len(dev_rows), 64):
                bh, bm = _collate_h(dev_h_ml[li][st : st + 64], d_model, device)
                bt = dev_tgt_t[st : st + 64]
                cs += float((em(bh, bm) * bt).sum(dim=-1).sum().item())
        dc = cs / max(1, len(dev_rows))
        single_emitters[name] = em
        dev_cos_map[name] = round(dc, 5)
        train_logs[name] = last_l
        print(f"[p52b]   {name} dev_mean_cos={dc:.5f} loss={last_l}")

    # Train fused MultiLayerQueryEmitter (layers 8, 16, 23).
    fused_name = "E_dense_fused_8_16_23"
    print(f"[p52b] Training {fused_name} ({args.steps} steps, bs={args.batch_size}, lr={args.lr})...")
    fused_em = MultiLayerQueryEmitter(d_model=d_model, num_layers=3, out_dim=768, hidden_dim=1536).to(device)
    f_opt = torch.optim.AdamW(fused_em.parameters(), lr=args.lr, weight_decay=0.01)
    f_sched = torch.optim.lr_scheduler.CosineAnnealingLR(f_opt, T_max=max(1, args.steps), eta_min=args.lr * 0.05)
    fused_em.train()
    f_last_l: Dict[str, float] = {}
    for step in range(1, args.steps + 1):
        sel = [train_pair_index[random.randrange(n_pairs)] for _ in range(args.batch_size)]
        hs_b = []
        bm_b = None
        for li in range(3):
            bh_l, bm_l = _collate_h([train_h_ml[li][u] for u, _ in sel], d_model, device)
            hs_b.append(bh_l)
            bm_b = bm_l
        assert bm_b is not None
        bt = all_tgt_t[[ti for _, ti in sel]]
        f_opt.zero_grad(set_to_none=True)
        pred = fused_em(hs_b, bm_b)
        losses = compute_multilayer_emitter_loss(pred, bt)
        losses["total"].backward()
        torch.nn.utils.clip_grad_norm_(fused_em.parameters(), 1.0)
        f_opt.step()
        f_sched.step()
        f_last_l = {k: round(float(v.item()), 5) for k, v in losses.items()}
    fused_em.eval()
    cs = 0.0
    with torch.no_grad():
        for st in range(0, len(dev_rows), 64):
            hs_b = []
            bm_b = None
            for li in range(3):
                bh_l, bm_l = _collate_h(dev_h_ml[li][st : st + 64], d_model, device)
                hs_b.append(bh_l)
                bm_b = bm_l
            assert bm_b is not None
            bt = dev_tgt_t[st : st + 64]
            cs += float((fused_em(hs_b, bm_b) * bt).sum(dim=-1).sum().item())
    f_dc = cs / max(1, len(dev_rows))
    dev_cos_map[fused_name] = round(f_dc, 5)
    train_logs[fused_name] = f_last_l
    layer_weights = [round(float(x), 4) for x in F.softmax(fused_em.layer_logits.detach().float(), dim=0).cpu().tolist()]
    print(f"[p52b]   {fused_name} dev_mean_cos={f_dc:.5f} layer_weights={layer_weights} loss={f_last_l}")

    best_name = max(dev_cos_map.items(), key=lambda kv: kv[1])[0]
    print(f"[p52b] Selected best emitter on dev_eval: {best_name} (cos={dev_cos_map[best_name]:.5f})")

    # Precompute locked eval vectors for all 4 candidates.
    eval_vecs: Dict[str, np.ndarray] = {}
    with torch.no_grad():
        for li, lnum in enumerate(layer_nums):
            name = f"E_dense_layer{lnum}"
            em = single_emitters[name]
            parts = []
            for st in range(0, len(eval_rows), 64):
                bh, bm = _collate_h(eval_h_ml[li][st : st + 64], d_model, device)
                parts.append(em(bh, bm).cpu().numpy())
            eval_vecs[name] = np.concatenate(parts, axis=0)
        parts = []
        for st in range(0, len(eval_rows), 64):
            hs_b = []
            bm_b = None
            for li in range(3):
                bh_l, bm_l = _collate_h(eval_h_ml[li][st : st + 64], d_model, device)
                hs_b.append(bh_l)
                bm_b = bm_l
            assert bm_b is not None
            parts.append(fused_em(hs_b, bm_b).cpu().numpy())
        eval_vecs[fused_name] = np.concatenate(parts, axis=0)

    eval_results: Dict[str, Dict[str, Any]] = {}
    arm_names = ("A_dense", "A_hybrid", "E_dense_layer8", "E_dense_layer16", "E_dense_layer23", fused_name, "F_hybrid_det")
    for scope_mode in ("no_prefix_strict", "scoped_prefix"):
        print(f"[p52b] Evaluating locked {len(eval_rows)} queries over {n_corpus} chunks ({scope_mode})...")
        per_arm: Dict[str, List[Tuple[str, float, float, float]]] = {a: [] for a in arm_names}
        for qi, q in enumerate(eval_rows):
            dom = str(q.get("domain", "unknown"))
            gold_idxs = [id_to_idx[int(g)] for g in q["gold_ids"] if int(g) in id_to_idx]
            if not gold_idxs:
                continue
            q_repo = int(q["repo_id"]) if q.get("repo_id") is not None else None
            q_asof = int(q["as_of_ts"]) if q.get("as_of_ts") is not None else None
            q_tenant = int(q["tenant_id"]) if q.get("tenant_id") is not None else None
            q_pref = str(q.get("symbol_prefix") or "") if scope_mode == "scoped_prefix" else None
            allowed = _build_allowed_mask(repo_ids, valid_from, valid_to, is_active, symbol_paths, q_repo, q_asof, q_pref, tenant_ids=tenant_ids, q_tenant_id=q_tenant)

            det_terms: Dict[str, float] = {}
            for t in code_aware_tokenize(eval_q_texts[qi]):
                det_terms[t] = det_terms.get(t, 0.0) + 1.0
            bm_det = bm25.score_terms(det_terms, allowed, top_k=100)

            a_d = _dense_topk(eval_p2c_vecs[qi], corpus_emb, allowed, top_k=100)
            per_arm["A_dense"].append((dom, *_compute_retrieval_metrics([i for i, _ in a_d], gold_idxs)))
            a_h = rrf_fuse_rankings([a_d, bm_det], weights=[1.0, 1.0], k=60, top_n=20)
            per_arm["A_hybrid"].append((dom, *_compute_retrieval_metrics(a_h, gold_idxs)))

            best_e_rank: List[Tuple[int, float]] = []
            for cname in ("E_dense_layer8", "E_dense_layer16", "E_dense_layer23", fused_name):
                ed = _dense_topk(eval_vecs[cname][qi], corpus_emb, allowed, top_k=100)
                per_arm[cname].append((dom, *_compute_retrieval_metrics([i for i, _ in ed], gold_idxs)))
                if cname == best_name:
                    best_e_rank = ed
            f_det = rrf_fuse_rankings([best_e_rank, bm_det], weights=[1.0, 1.0], k=60, top_n=20)
            per_arm["F_hybrid_det"].append((dom, *_compute_retrieval_metrics(f_det, gold_idxs)))
        eval_results[scope_mode] = {arm: _eval_arm_summary(arm, vals) for arm, vals in per_arm.items()}

    strict = eval_results["no_prefix_strict"]
    a_d_r, a_h_r = strict["A_dense"], strict["A_hybrid"]
    e_b_r, f_d_r = strict[best_name], strict["F_hybrid_det"]

    def ratio(n_v: float, d_v: float) -> float:
        return round(n_v / max(1e-9, d_v), 4)

    e_vs_ad = {"hit_at_10_ratio": ratio(e_b_r["hit_at_10"], a_d_r["hit_at_10"]), "recall_at_5_ratio": ratio(e_b_r["recall_at_5"], a_d_r["recall_at_5"])}
    f_vs_ah = {"hit_at_10_ratio": ratio(f_d_r["hit_at_10"], a_h_r["hit_at_10"]), "recall_at_5_ratio": ratio(f_d_r["recall_at_5"], a_h_r["recall_at_5"])}
    e_pass = e_vs_ad["hit_at_10_ratio"] >= 0.90 and e_vs_ad["recall_at_5_ratio"] >= 0.90
    f_pass = f_vs_ah["hit_at_10_ratio"] >= 0.90 and f_vs_ah["recall_at_5_ratio"] >= 0.90

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save({
        "state_dict": fused_em.state_dict(),
        "d_model": d_model,
        "layer_nums": layer_nums,
        "layer_weights": layer_weights,
        "out_dim": 768,
    }, out_dir / "multilayer_emitter_8_16_23.pt")

    report = {
        "version": "p5.2b_multilayer_universal_emitter",
        "elapsed_s": round(time.time() - t0, 1),
        "corpus_chunks": n_corpus,
        "eval_queries": len(eval_rows),
        "train_rows": len(train_raw),
        "train_pairs_total": len(train_pair_index),
        "alignment_check": {"min_cosine": round(min_align_cos, 6), "passed": min_align_cos >= 0.99},
        "dev_mean_cos": dev_cos_map,
        "selected_emitter": best_name,
        "fused_layer_weights": dict(zip([f"L{x}" for x in layer_nums], layer_weights)),
        "train_final_losses": train_logs,
        "latency": {"p2c_single_query_gpu_ms": p2c_gpu_ms},
        "eval": eval_results,
        "gate_verdict": {
            "scope": "no_prefix_strict",
            "threshold_ratio": 0.90,
            "E_best_vs_A_dense": {**e_vs_ad, "passed": e_pass},
            "F_det_vs_A_hybrid": {**f_vs_ah, "passed": f_pass},
            "any_passed": e_pass or f_pass,
        },
    }
    rp = out_dir / "p52b_multilayer_emitter_report.json"
    rp.write_text(json.dumps(report, indent=2) + "\n")
    print(f"[p52b] Report written to {rp}")
    print(json.dumps(report["gate_verdict"], indent=2))
    return report


_LEAK_PUNCT_RE = re.compile(r"[^a-z0-9]+")


def normalize_query_for_leak_check(text: str) -> str:
    """Normalize query text strictly for anti-leakage deduplication against locked eval."""
    return _LEAK_PUNCT_RE.sub(" ", str(text).lower()).strip()


def filter_locked_query_overlap(
    candidates: Sequence[str],
    locked_queries: Sequence[str],
) -> Tuple[List[str], int]:
    """Drop any candidate whose normalized text matches any locked query."""
    forbidden = {normalize_query_for_leak_check(q) for q in locked_queries if q}
    forbidden.discard("")
    kept: List[str] = []
    dropped = 0
    seen: set[str] = set()
    for c in candidates:
        s = str(c).strip()
        if not s:
            continue
        norm = normalize_query_for_leak_check(s)
        if not norm:
            continue
        if norm in forbidden:
            dropped += 1
            continue
        if norm in seen:
            continue
        seen.add(norm)
        kept.append(s)
    return kept, dropped


class BidirectionalQueryEmitter(nn.Module):
    """Causal-to-bidirectional 2-layer Transformer over Bolt layer-8 states -> 768d P2c."""

    def __init__(
        self,
        d_model: int = 2560,
        hidden_dim: int = 768,
        num_layers: int = 2,
        n_heads: int = 8,
        ffn_dim: int = 1536,
        out_dim: int = 768,
        dropout: float = 0.05,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.hidden_dim = int(hidden_dim)
        self.out_dim = int(out_dim)
        self.in_ln = nn.LayerNorm(self.d_model)
        self.in_proj = nn.Linear(self.d_model, self.hidden_dim)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=self.hidden_dim,
            nhead=int(n_heads),
            dim_feedforward=int(ffn_dim),
            dropout=float(dropout),
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=int(num_layers), enable_nested_tensor=False)
        self.pool_score = nn.Linear(self.hidden_dim, 1)
        self.out_ln = nn.LayerNorm(self.hidden_dim)
        self.out_proj = nn.Linear(self.hidden_dim, self.out_dim)

    def forward(self, h: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        mb = mask.bool()
        x = self.in_proj(self.in_ln(h.float()))
        # Causal->bidirectional mixing over valid tokens only.
        x = self.encoder(x, src_key_padding_mask=~mb)
        scores = self.pool_score(x).squeeze(-1).masked_fill(~mb, -1e4)
        w = F.softmax(scores, dim=-1).unsqueeze(-1)
        pooled = (x * w).sum(dim=1)
        return F.normalize(self.out_proj(self.out_ln(pooled)), p=2, dim=-1, eps=1e-6)

    def active_param_count(self) -> int:
        return sum(p.numel() for p in self.parameters())


_TRAIN_IDENT_RE = re.compile(r"\b[A-Za-z_][A-Za-z0-9_]{3,36}\b")
_TRAIN_PATH_RE = re.compile(r"[A-Za-z0-9_.\-]+(?:/[A-Za-z0-9_.\-]+){1,5}")

_GENERIC_TECH_QUERY_TEMPLATES: Tuple[str, ...] = (
    "Formalization or definition of `{sym}` in `{pkg}` ({path})",
    "Implementation of `{sym}` in {path}",
    "Commit history and changes for `{sym}`",
    "Definition and usage of `{sym}` inside `{pkg}`",
    "Where is `{sym}` declared in {path}?",
    "Theorem or lemma `{sym}` in `{pkg}` ({path})",
)


def build_sft_multi_style_queries(
    train_pairs: Sequence[Dict[str, str]],
    *,
    max_synth: int = 2500,
    seed: int = 42,
) -> Tuple[List[str], Dict[str, int]]:
    """Collect conversational user prompts, explicit train <mem_query> strings, and
    training-only synthetic technical/code/theorem lookup queries.

    Strictly uses only `train_pairs` (zero locked-eval access). Returned queries must
    still pass through `filter_locked_query_overlap` before training.
    """
    rng = random.Random(seed)
    prompts: List[str] = []
    mem_queries: List[str] = []
    syms: List[str] = []
    pkgs: List[str] = []
    paths: List[str] = []
    seen_sym: set[str] = set()
    seen_pkg: set[str] = set()
    seen_path: set[str] = set()

    for r in train_pairs:
        up = str(r.get("user_prompt") or "").strip()
        if up:
            prompts.append(up)
        tq = str(r.get("target_query") or "").strip()
        has_mq = str(r.get("has_explicit_mem_query") or "0") == "1"
        if has_mq and tq and tq != up and 4 <= len(tq) <= 400:
            mem_queries.append(tq)
            for tok in _TRAIN_IDENT_RE.findall(tq):
                low = tok.lower()
                if low not in _STOPWORDS and len(tok) >= 4 and tok not in seen_sym:
                    if "_" in tok or any(c.isupper() for c in tok[1:]) or any(c.isdigit() for c in tok):
                        seen_sym.add(tok)
                        syms.append(tok)
                    elif len(tok) >= 5 and len(seen_pkg) < 4000 and low not in seen_pkg:
                        seen_pkg.add(low)
                        pkgs.append(low)
            for pth in _TRAIN_PATH_RE.findall(tq):
                if len(pth) >= 6 and pth not in seen_path and not pth.startswith("http"):
                    seen_path.add(pth)
                    paths.append(pth)

    synth: List[str] = []
    if max_synth > 0 and syms:
        pkg_pool = pkgs if pkgs else ["core", "lib", "module", "repo"]
        path_pool = paths if paths else ["src/main.rs", "lib/core.py", "docs/spec.md"]
        for _ in range(int(max_synth)):
            tmpl = rng.choice(_GENERIC_TECH_QUERY_TEMPLATES)
            sym = rng.choice(syms)
            pkg = rng.choice(pkg_pool)
            path = rng.choice(path_pool)
            synth.append(tmpl.format(sym=sym, pkg=pkg, path=path))

    combined = prompts + mem_queries + synth
    stats = {
        "user_prompts": len(prompts),
        "explicit_mem_queries": len(mem_queries),
        "synthetic_tech_queries": len(synth),
        "train_unique_syms": len(syms),
        "train_unique_paths": len(paths),
    }
    return combined, stats


COMMERCIAL_CLEAN_LICENSES: frozenset[str] = frozenset({
    "MIT",
    "Apache-2.0",
    "BSD-2-Clause",
    "BSD-3-Clause",
    "CC0-1.0",
    "CC-BY-2.0",
    "CC-BY-4.0",
})


def validate_commercial_clean_license(license_str: str) -> None:
    """Fail closed on ShareAlike (`SA`), NonCommercial (`NC`), or non-allowlisted licenses."""
    lic = str(license_str or "").strip()
    if lic not in COMMERCIAL_CLEAN_LICENSES:
        raise ValueError(
            f"Dataset license {lic!r} is not in COMMERCIAL_CLEAN_LICENSES "
            "(ShareAlike/NC sources are excluded from commercial training artifacts)."
        )


def is_allowed_row_license(
    row_lic: Any,
    *,
    required: bool = False,
    exact_license: Optional[str] = None,
) -> bool:
    """Validate per-row license metadata against `COMMERCIAL_CLEAN_LICENSES`."""
    lic = str(row_lic or "").strip()
    if not lic:
        return not required
    if exact_license is not None:
        return lic.lower() == exact_license.strip().lower()
    allowed_upper = {x.upper() for x in COMMERCIAL_CLEAN_LICENSES}
    return lic.upper() in allowed_upper


_BOXED_BOILERPLATE_RE = re.compile(
    r"(?:solve the following problem\.\s*)?"
    r"(?:make sure to\s+)?put (?:the|your) (?:final\s+)?answer(?:\s*\(and only answer\))?\s+"
    r"(?:inside|in)\s+\\boxed\{\}\.?",
    re.IGNORECASE,
)


def _extract_clean_scientific_question(text: str, max_chars: int = 800) -> str:
    """Strip boxed/answer boilerplate, preserve multiline structure, and cap stem length."""
    cleaned = _BOXED_BOILERPLATE_RE.sub("", str(text or ""))
    lines = [re.sub(r"[ \t]+", " ", ln).strip() for ln in cleaned.splitlines()]
    cleaned = "\n".join(ln for ln in lines if ln).strip()
    if len(cleaned) < 8 or len(cleaned) > max_chars:
        return ""
    return cleaned


def _load_commercial_clean_external_questions(
    max_total: int = 36000,
    seed: int = 42,
) -> Tuple[List[str], Dict[str, Dict[str, Any]]]:
    """Load external QA prompts gated by `COMMERCIAL_CLEAN_LICENSES` allowlist.

    Excludes Wikipedia-derived ShareAlike datasets (`natural_questions`, `squad`, `hotpotqa`),
    `mteb/scidocs` (`CC-BY-SA-4.0`), and `mteb/scifact` (`CC-BY-NC`). Enforces explicit
    per-row license metadata checks across every source (never silently allowing disallowed
    or missing licenses on mixed-license feeds).
    """
    from datasets import load_dataset

    rng = random.Random(seed)
    specs = [
        ("allenai/qasper", None, "train", "refs/convert/parquet", "CC-BY-4.0", 4000, "qasper"),
        ("qiaojin/PubMedQA", "pqa_artificial", "train", None, "MIT", 6000, "pubmedqa"),
        ("nvidia/OpenCodeInstruct", None, "train", None, "CC-BY-4.0", 6000, "opencodeinstruct"),
        ("nvidia/Nemotron-Science-v1", None, "RQA", None, "CC-BY-4.0", 6000, "nemotron_science_rqa"),
        ("nvidia/Nemotron-Science-v1", None, "MCQ", None, "CC-BY-4.0", 6000, "nemotron_science_mcq"),
    ]
    for _ds_name, _cfg, _split, _rev, lic, _cap, _key in specs:
        validate_commercial_clean_license(lic)
    all_qs: List[str] = []
    meta: Dict[str, Dict[str, Any]] = {}
    ok_sources = 0

    for ds_name, cfg, split, rev, lic, cap, key in specs:
        loaded: List[str] = []
        skipped_row_lic = 0
        rejected_length = 0
        try:
            load_kw: Dict[str, Any] = {"split": split, "streaming": True}
            if rev is not None:
                load_kw["revision"] = rev
            ds = load_dataset(ds_name, cfg, **load_kw) if cfg else load_dataset(ds_name, **load_kw)
            for row in ds:
                if key == "qasper":
                    if "license" in row and not is_allowed_row_license(row.get("license"), required=False):
                        skipped_row_lic += 1
                        continue
                    qas = row.get("qas") or {}
                    qs_list = qas.get("question") if isinstance(qas, dict) else []
                    for q in qs_list or []:
                        if len(loaded) >= cap:
                            break
                        qs = _extract_clean_scientific_question(q, max_chars=800)
                        if qs:
                            loaded.append(qs)
                        else:
                            rejected_length += 1
                elif key == "pubmedqa":
                    if "license" in row and not is_allowed_row_license(row.get("license"), required=False):
                        skipped_row_lic += 1
                        continue
                    qs = str(row.get("question") or "").strip()
                    if 8 <= len(qs) <= 400:
                        loaded.append(qs)
                    else:
                        rejected_length += 1
                elif key == "opencodeinstruct":
                    if "license" in row and not is_allowed_row_license(row.get("license"), required=True):
                        skipped_row_lic += 1
                        continue
                    qs = str(row.get("input") or row.get("question") or row.get("prompt") or "").strip()
                    if 8 <= len(qs) <= 400:
                        loaded.append(qs)
                    else:
                        rejected_length += 1
                elif key in ("nemotron_science_rqa", "nemotron_science_mcq"):
                    if not is_allowed_row_license(row.get("license"), required=True, exact_license="cc-by-4.0"):
                        skipped_row_lic += 1
                        continue
                    msgs = row.get("messages") or []
                    user_msg = ""
                    if isinstance(msgs, list):
                        for m in msgs:
                            if isinstance(m, dict) and m.get("role") == "user":
                                user_msg = str(m.get("content") or "").strip()
                                break
                    cleaned_q = _extract_clean_scientific_question(user_msg, max_chars=800)
                    if cleaned_q:
                        loaded.append(cleaned_q)
                    else:
                        rejected_length += 1
                if len(loaded) >= cap:
                    break
            if loaded:
                ok_sources += 1
            meta[key] = {
                "dataset": ds_name,
                "config": cfg,
                "split": split,
                "revision": rev,
                "license": lic,
                "count": len(loaded),
                "skipped_non_ccby4_rows": skipped_row_lic,
                "rejected_length": rejected_length,
                "status": "ok",
            }
            all_qs.extend(loaded)
            print(
                f"[p52e] Loaded {len(loaded)} commercial-clean questions from {ds_name} "
                f"({split}, {lic}, rev={rev or 'main'}, skip_lic={skipped_row_lic}, rej_len={rejected_length})"
            )
        except Exception as exc:
            meta[key] = {
                "dataset": ds_name,
                "config": cfg,
                "split": split,
                "revision": rev,
                "license": lic,
                "count": 0,
                "skipped_non_ccby4_rows": skipped_row_lic,
                "rejected_length": rejected_length,
                "status": f"error: {exc}",
            }
            print(f"[p52e] WARN: failed loading {ds_name} ({split}): {exc}")

    min_req = min(12000, max_total)
    if ok_sources < 2 or len(all_qs) < min_req:
        raise RuntimeError(
            f"Commercial-clean external QA fetch insufficient: ok_sources={ok_sources} (<2) or count={len(all_qs)} (<{min_req}): {meta}"
        )
    rng.shuffle(all_qs)
    return all_qs[:max_total], meta


def _bench_bidir_emitter_ms(emitter: BidirectionalQueryEmitter, d_model: int, seq_len: int = 48, iters: int = 30) -> Dict[str, float]:
    out: Dict[str, float] = {}
    for dev_name in (["cuda", "cpu"] if torch.cuda.is_available() else ["cpu"]):
        dev = torch.device(dev_name)
        m_c = BidirectionalQueryEmitter(d_model=d_model, hidden_dim=emitter.hidden_dim, out_dim=emitter.out_dim).to(dev).eval()
        m_c.load_state_dict(emitter.state_dict())
        h = torch.randn((1, seq_len, d_model), device=dev)
        mk = torch.ones((1, seq_len), dtype=torch.bool, device=dev)
        with torch.no_grad():
            for _ in range(5):
                m_c(h, mk)
            if dev_name == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(iters):
                m_c(h, mk)
            if dev_name == "cuda":
                torch.cuda.synchronize()
            out[f"bidir_emitter_{dev_name}_ms"] = round(((time.perf_counter() - t0) / iters) * 1000.0, 4)
    return out


def run_p52c(args: argparse.Namespace) -> Dict[str, Any]:
    t0 = time.time()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"[p52c] Loading corpus & embeddings from {args.corpus} / {args.corpus_emb}...")
    corpus = list(iter_jsonl(Path(args.corpus)))
    n_corpus = len(corpus)
    corpus_emb = read_f32_matrix(Path(args.corpus_emb), dim=768, expected_rows=n_corpus)
    corpus_emb = corpus_emb / np.maximum(np.linalg.norm(corpus_emb, axis=1, keepdims=True), 1e-6)
    id_to_idx = {int(c["id"]): idx for idx, c in enumerate(corpus)}
    tenant_ids = np.asarray(
        [int(c["tenant_id"]) if c.get("tenant_id") is not None else -1 for c in corpus],
        dtype=np.int64,
    )
    repo_ids = np.asarray([int(c.get("repo_id", -1)) for c in corpus], dtype=np.int64)
    valid_from = np.asarray([int(c.get("valid_from_ts", 0)) for c in corpus], dtype=np.int64)
    valid_to = np.asarray([int(c.get("valid_to_ts", (1 << 62))) for c in corpus], dtype=np.int64)
    is_active = np.asarray([str(c.get("state", "active")) == "active" for c in corpus], dtype=bool)
    symbol_paths = [str(c.get("symbol_path", "")) for c in corpus]
    bm25 = FastCorpusBm25(corpus)

    bienc, ret_tok, ret_max_len = _load_p2c_retriever(Path(args.retriever_dir), device, bf16=args.bf16)
    check_texts = [f"{corpus[i].get('symbol_path', '')}\n{corpus[i].get('content', '')}" for i in range(8)]
    check_vecs = _encode_texts_p2c(bienc, ret_tok, check_texts, ret_max_len, device, batch_size=8)
    min_align_cos = min(float(np.dot(check_vecs[i], corpus_emb[i])) for i in range(8))
    if min_align_cos < 0.99:
        raise RuntimeError(f"Alignment check FAILED: {min_align_cos:.5f} < 0.99")

    # Assemble strictly commercial-clean, zero-leakage multi-domain training questions.
    sft_train_pairs = extract_sft_query_pairs(Path(args.train_data))
    sft_train_qs, sft_style_stats = build_sft_multi_style_queries(sft_train_pairs, max_synth=2500, seed=args.seed)
    ext_qs, ext_meta = _load_commercial_clean_external_questions(max_total=36000, seed=args.seed)
    dev_rows = extract_sft_query_pairs(Path(args.dev_data))
    dev_qs = [r["user_prompt"] for r in dev_rows]
    locked_raw = list(iter_jsonl(Path(args.eval_queries)))
    locked_all_texts = [str(q.get("query_text", "")) for q in locked_raw]
    eval_rows = [q for q in locked_raw if (not bool(q.get("abstain", False))) and len(q.get("gold_ids") or []) > 0]
    eval_q_texts = [str(q.get("query_text", "")) for q in eval_rows]

    train_qs, dropped_overlap = filter_locked_query_overlap(sft_train_qs + ext_qs, locked_all_texts)
    locked_norm_set = {normalize_query_for_leak_check(q) for q in locked_all_texts if q}
    residual_overlap = sum(1 for q in train_qs if normalize_query_for_leak_check(q) in locked_norm_set)
    assert residual_overlap == 0, f"Anti-leakage check FAILED: {residual_overlap}"
    print(f"[p52c] Train pool: sft_multi={len(sft_train_qs)} ({sft_style_stats}), ext={len(ext_qs)}, dedup_filtered={len(train_qs)}, dropped_locked_overlap={dropped_overlap}, residual_overlap=0")

    # Encode universal P2c(q) targets.
    t_enc = time.time()
    train_tgt = _encode_texts_p2c(bienc, ret_tok, train_qs, ret_max_len, device, batch_size=256)
    dev_tgt = _encode_texts_p2c(bienc, ret_tok, dev_qs, ret_max_len, device, batch_size=256)
    eval_p2c_vecs = _encode_texts_p2c(bienc, ret_tok, eval_q_texts, ret_max_len, device, batch_size=128)
    t_lat = time.perf_counter()
    for i in range(min(30, len(eval_q_texts))):
        _encode_texts_p2c(bienc, ret_tok, [eval_q_texts[i]], ret_max_len, device, batch_size=1)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    p2c_gpu_ms = round(((time.perf_counter() - t_lat) / max(1, min(30, len(eval_q_texts)))) * 1000.0, 4)
    print(f"[p52c] P2c targets encoded in {time.time() - t_enc:.1f}s (single-query GPU={p2c_gpu_ms} ms)")

    del bienc
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    print(f"[p52c] Caching Bolt layer-8 states for {len(train_qs)} train + {len(dev_qs)} dev + {len(eval_q_texts)} eval queries...")
    from transformers import AutoModelForCausalLM, AutoTokenizer

    bolt_tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    if bolt_tok.pad_token is None:
        bolt_tok.pad_token = bolt_tok.eos_token
    bolt_model = AutoModelForCausalLM.from_pretrained(
        args.model,
        dtype=torch.bfloat16 if args.bf16 else torch.float32,
        trust_remote_code=True,
    ).to(device).eval()
    d_model = int(getattr(bolt_model.config, "hidden_size", 2560))

    t_b = time.time()
    train_h = _cache_bolt_l8_states(bolt_model, bolt_tok, train_qs, device, max_len=128, batch_size=128)
    dev_h = _cache_bolt_l8_states(bolt_model, bolt_tok, dev_qs, device, max_len=128, batch_size=128)
    eval_h = _cache_bolt_l8_states(bolt_model, bolt_tok, eval_q_texts, device, max_len=128, batch_size=128)
    print(f"[p52c] Cached Bolt layer-8 states in {time.time() - t_b:.1f}s")

    del bolt_model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    train_tgt_t = torch.from_numpy(train_tgt).to(device)
    dev_tgt_t = torch.from_numpy(dev_tgt).to(device)

    emitter = BidirectionalQueryEmitter(d_model=d_model, hidden_dim=768, num_layers=2, n_heads=8, ffn_dim=1536, out_dim=768).to(device)
    n_params = emitter.active_param_count()
    print(f"[p52c] Training BidirectionalQueryEmitter ({n_params} params, steps={args.steps}, bs={args.batch_size}, lr={args.lr})...")
    opt = torch.optim.AdamW(emitter.parameters(), lr=args.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, args.steps), eta_min=args.lr * 0.05)

    n_train = len(train_qs)
    t_tr = time.time()
    last_l: Dict[str, float] = {}
    emitter.train()
    for step in range(1, args.steps + 1):
        idxs = [random.randrange(n_train) for _ in range(args.batch_size)]
        bh, bm = _collate_h([train_h[i] for i in idxs], d_model, device)
        bt = train_tgt_t[idxs]
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=(args.bf16 and torch.cuda.is_available())):
            pred = emitter(bh, bm)
        losses = compute_multilayer_emitter_loss(pred, bt)
        losses["total"].backward()
        torch.nn.utils.clip_grad_norm_(emitter.parameters(), 1.0)
        opt.step()
        sched.step()
        last_l = {k: round(float(v.item()), 5) for k, v in losses.items()}
        if step == 1 or step % 500 == 0 or step == args.steps:
            print(json.dumps({"event": "p52c_step", "step": step, **last_l, "lr": round(float(sched.get_last_lr()[0]), 7)}))
    train_elapsed_s = round(time.time() - t_tr, 1)

    emitter.eval()
    dev_cos_sum = 0.0
    eval_e_parts = []
    with torch.no_grad():
        for st in range(0, len(dev_h), 64):
            bh, bm = _collate_h(dev_h[st : st + 64], d_model, device)
            bt = dev_tgt_t[st : st + 64]
            dev_cos_sum += float((emitter(bh, bm) * bt).sum(dim=-1).sum().item())
        for st in range(0, len(eval_h), 64):
            bh, bm = _collate_h(eval_h[st : st + 64], d_model, device)
            eval_e_parts.append(emitter(bh, bm).cpu().numpy())
    dev_mean_cos = round(dev_cos_sum / max(1, len(dev_h)), 5)
    eval_e_vecs = np.concatenate(eval_e_parts, axis=0)
    print(f"[p52c] dev_mean_cos={dev_mean_cos:.5f} train_elapsed_s={train_elapsed_s}s")

    eval_results: Dict[str, Dict[str, Any]] = {}
    skipped_missing_gold_queries: Dict[str, int] = {}
    partial_missing_gold_ids: Dict[str, int] = {}
    allow_missing_gold = bool(getattr(args, "allow_missing_eval_gold", False))
    for scope_mode in ("no_prefix_strict", "scoped_prefix"):
        per_arm: Dict[str, List[Tuple[str, float, float, float]]] = {
            "A_dense": [],
            "A_hybrid": [],
            "E_dense_bidir_l8": [],
            "F_hybrid_det": [],
        }
        skipped_q = 0
        partial_missing = 0
        for qi, q in enumerate(eval_rows):
            dom = str(q.get("domain", "unknown"))
            raw_gold = [int(g) for g in q["gold_ids"]]
            gold_idxs = [id_to_idx[g] for g in raw_gold if g in id_to_idx]
            missing_cnt = len(raw_gold) - len(gold_idxs)
            if missing_cnt > 0:
                partial_missing += missing_cnt
                if not allow_missing_gold:
                    raise RuntimeError(
                        f"Eval query {q.get('id', qi)} has {missing_cnt}/{len(raw_gold)} gold_ids missing from corpus. "
                        "Pass --allow-missing-eval-gold to allow explicitly (denominator stays full len(raw_gold))."
                    )
            if not gold_idxs:
                skipped_q += 1
                continue
            full_gold_n = len(set(raw_gold))
            q_repo = int(q["repo_id"]) if q.get("repo_id") is not None else None
            q_asof = int(q["as_of_ts"]) if q.get("as_of_ts") is not None else None
            q_tenant = int(q["tenant_id"]) if q.get("tenant_id") is not None else None
            q_pref = str(q.get("symbol_prefix") or "") if scope_mode == "scoped_prefix" else None
            allowed = _build_allowed_mask(repo_ids, valid_from, valid_to, is_active, symbol_paths, q_repo, q_asof, q_pref, tenant_ids=tenant_ids, q_tenant_id=q_tenant)

            det_terms: Dict[str, float] = {}
            for t in code_aware_tokenize(eval_q_texts[qi]):
                det_terms[t] = det_terms.get(t, 0.0) + 1.0
            bm_det = bm25.score_terms(det_terms, allowed, top_k=100)

            a_d = _dense_topk(eval_p2c_vecs[qi], corpus_emb, allowed, top_k=100)
            per_arm["A_dense"].append((dom, *_compute_retrieval_metrics([i for i, _ in a_d], gold_idxs, total_gold_count=full_gold_n)))
            a_h = rrf_fuse_rankings([a_d, bm_det], weights=[1.0, 1.0], k=60, top_n=20)
            per_arm["A_hybrid"].append((dom, *_compute_retrieval_metrics(a_h, gold_idxs, total_gold_count=full_gold_n)))

            e_d = _dense_topk(eval_e_vecs[qi], corpus_emb, allowed, top_k=100)
            per_arm["E_dense_bidir_l8"].append((dom, *_compute_retrieval_metrics([i for i, _ in e_d], gold_idxs, total_gold_count=full_gold_n)))
            f_det = rrf_fuse_rankings([e_d, bm_det], weights=[1.0, 1.0], k=60, top_n=20)
            per_arm["F_hybrid_det"].append((dom, *_compute_retrieval_metrics(f_det, gold_idxs, total_gold_count=full_gold_n)))
        skipped_missing_gold_queries[scope_mode] = skipped_q
        partial_missing_gold_ids[scope_mode] = partial_missing
        eval_results[scope_mode] = {arm: _eval_arm_summary(arm, vals) for arm, vals in per_arm.items()}

    strict = eval_results["no_prefix_strict"]
    a_d_r, a_h_r = strict["A_dense"], strict["A_hybrid"]
    e_r, f_r = strict["E_dense_bidir_l8"], strict["F_hybrid_det"]

    def ratio(n_v: float, d_v: float) -> float:
        return round(n_v / max(1e-9, d_v), 4)

    e_vs_ad = {"hit_at_10_ratio": ratio(e_r["hit_at_10"], a_d_r["hit_at_10"]), "recall_at_5_ratio": ratio(e_r["recall_at_5"], a_d_r["recall_at_5"])}
    f_vs_ah = {"hit_at_10_ratio": ratio(f_r["hit_at_10"], a_h_r["hit_at_10"]), "recall_at_5_ratio": ratio(f_r["recall_at_5"], a_h_r["recall_at_5"])}
    e_pass = e_vs_ad["hit_at_10_ratio"] >= 0.90 and e_vs_ad["recall_at_5_ratio"] >= 0.90
    f_pass = f_vs_ah["hit_at_10_ratio"] >= 0.90 and f_vs_ah["recall_at_5_ratio"] >= 0.90

    lat = _bench_bidir_emitter_ms(emitter, d_model)
    lat["p2c_single_query_gpu_ms"] = p2c_gpu_ms

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save({
        "state_dict": emitter.state_dict(),
        "d_model": d_model,
        "hidden_dim": 768,
        "num_layers": 2,
        "out_dim": 768,
        "active_params": n_params,
        "license_audit": "commercial_clean_only",
        "excluded_licenses": ["CC-BY-SA", "CC-BY-NC"],
    }, out_dir / "bidirectional_emitter_l8.pt")

    report = {
        "version": str(args.version_tag),
        "license_audit": "commercial_clean_only",
        "excluded_licenses": ["CC-BY-SA", "CC-BY-NC"],
        "skipped_missing_gold_queries": skipped_missing_gold_queries,
        "partial_missing_gold_ids": partial_missing_gold_ids,
        "elapsed_s": round(time.time() - t0, 1),
        "train_elapsed_s": train_elapsed_s,
        "active_params": n_params,
        "corpus_chunks": n_corpus,
        "eval_queries": len(eval_rows),
        "train_pool": {
            "sft_count": len(sft_train_qs),
            "sft_style_stats": sft_style_stats,
            "external_count": len(ext_qs),
            "dedup_filtered": len(train_qs),
            "dropped_locked_overlap": dropped_overlap,
            "residual_overlap": residual_overlap,
            "external_sources": ext_meta,
        },
        "alignment_check": {"min_cosine": round(min_align_cos, 6), "passed": min_align_cos >= 0.99},
        "dev_mean_cos": dev_mean_cos,
        "train_final_losses": last_l,
        "latency": lat,
        "eval": eval_results,
        "gate_verdict": {
            "scope": "no_prefix_strict",
            "threshold_ratio": 0.90,
            "E_bidir_vs_A_dense": {**e_vs_ad, "passed": e_pass},
            "F_det_vs_A_hybrid": {**f_vs_ah, "passed": f_pass},
            "any_passed": e_pass or f_pass,
        },
    }
    rp = out_dir / str(args.report_name)
    rp.write_text(json.dumps(report, indent=2) + "\n")
    print(f"[p52c] Report written to {rp}")
    print(json.dumps(report["gate_verdict"], indent=2))
    return report


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Approach 2 P5.2 Zero-Token Dual-Modality Query Emitter")
    p.add_argument("--model", required=True)
    p.add_argument("--retriever-dir", required=True)
    p.add_argument("--corpus", required=True)
    p.add_argument("--corpus-emb", required=True)
    p.add_argument("--train-data", required=True)
    p.add_argument("--dev-data", required=True)
    p.add_argument("--eval-queries", required=True)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--steps", type=int, default=1200)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--bf16", action="store_true")
    p.add_argument("--multilayer", action="store_true")
    p.add_argument("--bidirectional-distill", action="store_true")
    p.add_argument("--report-name", default="p52c_bidirectional_emitter_report.json")
    p.add_argument("--version-tag", default="p5.2c_bidirectional_l8_universal_emitter")
    p.add_argument("--allow-missing-eval-gold", action="store_true", help="Explicitly skip eval queries missing all gold_ids in corpus")
    p.add_argument("--seed", type=int, default=42)
    return p


def main() -> int:
    args = build_arg_parser().parse_args()
    if args.bidirectional_distill:
        run_p52c(args)
    elif args.multilayer:
        run_p52b(args)
    else:
        run_p52(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
