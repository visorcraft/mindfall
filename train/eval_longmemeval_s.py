#!/usr/bin/env python3
"""Deterministic-Proxy Evaluator on Unmodified Public LongMemEval-S (n=500).

Evaluates Approach 2 MongrelKV (`l23q8_restq4`, `bf16`, optional `fa_plus_22`),
Prompt-Text RAG, shared-prefix Block-Attention, Oracle CacheBlend-HKVD upper bound,
and Memory-Off directly on the unmodified public `xiaowu0162/longmemeval-cleaned`
(`longmemeval_s_cleaned.json`, n=500) dataset across all 6 official question types
plus official `_abs` abstention items.

Important methodology disclosure:
- Dataset: unmodified public `longmemeval_s_cleaned.json` (`n=500`).
- Scoring: deterministic proxy QA & abstention metrics (`non_abs_ans_f1`,
  `non_abs_contains_gold`, `non_abs_em`, `abs_recall`, `false_abstain_rate`), NOT
  the official GPT-4 LLM judge. Do not equate proxy F1 directly to published
  LLM-judge accuracy without running the official judge.

Design guarantees:
- **Zero silent truncation (`corpus_v2`):** Long sessions are split cleanly into
  overlapping continuation windows (`max_chars=1800, char_overlap=200`), never
  dropped via `[:1800]`.
- **Anti-leakage:** Strips `has_answer` from every turn before indexing/packing
  and restricts retrieval strictly to each question's own haystack sessions.
- **Fairness & synchronized latency:** CUDA-synchronized `retrieval_ms`,
  `kv_build_ms`, `decode_ms` (warm-page), and `total_cold_ms` (`kv_build_ms + decode_ms`)
  reported separately so KV extraction is never hidden from cold latency.
- **Config-fingerprinted resumability:** Every trace row records `run_config_sha256`
  (dataset, model, adapter, scope, pack order, budgets, retriever, cacheblend ratio,
  seed). Resume fails closed on config mismatch and backfills any newly requested arms
  per `(question_id, arm)` without creating unequal-`n` arm sets.
- **Statistical rigor:** `question_type`-stratified paired bootstrap with finite-sample
  p-value correction `2 * (min(n_ge, n_le) + 1) / (n_boot + 1)`, explicit `n_paired`,
  and standalone cross-adapter trace comparison (`--compare-traces-a` vs `--compare-traces-b`).
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import math
import random
import re
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

_WORD_RE = re.compile(r"[a-z0-9]+")
_ARTICLES_RE = re.compile(r"\b(?:a|an|the)\b")
# Tightened abstention detector: avoid firing on bare "unknown" / "not specified" / "no record"
# that can appear inside legitimate factual answers.
_ABSTAIN_RE = re.compile(
    r"(?i)\b(?:cannot determine|can't determine|not enough information|insufficient information|"
    r"no information provided|no relevant information|not mentioned in|does not mention|"
    r"doesn't mention|not provided in|cannot answer|can't answer|unable to determine|"
    r"not specified in the|i don't know|do not have enough information|don't have enough information)\b|"
    r"\[mem:none\]"
)

VALID_ARMS: Tuple[str, ...] = (
    "mem_off",
    "prompt_text_rag",
    "mongrel_kv_bf16",
    "mongrel_kv_l23q8_restq4",
    "mongrel_kv_fa_plus_22_bf16",
    "block_attention_full_0_23",
    "oracle_cacheblend_full_0_23",
    "cacheblend_r15_full_0_23",  # backward-compatible alias -> oracle_cacheblend_full_0_23
)

DEFAULT_ARMS: Tuple[str, ...] = (
    "prompt_text_rag",
    "mongrel_kv_bf16",
    "mongrel_kv_l23q8_restq4",
)


def normalize_qa_text(text: str) -> str:
    """Standard SQuAD/LongMemEval text normalizer (lowercase, strip citations/articles/punct)."""
    s = re.sub(r"\[mem:(?:\d+|none)\]", " ", str(text or ""))
    s = s.lower()
    s = _ARTICLES_RE.sub(" ", s)
    tokens = _WORD_RE.findall(s)
    return " ".join(tokens)


def token_f1(pred: str, gold: str) -> float:
    p_toks = normalize_qa_text(pred).split()
    g_toks = normalize_qa_text(gold).split()
    if not p_toks and not g_toks:
        return 1.0
    if not p_toks or not g_toks:
        return 0.0
    common = collections.Counter(p_toks) & collections.Counter(g_toks)
    n_same = sum(common.values())
    if n_same == 0:
        return 0.0
    prec = n_same / float(len(p_toks))
    rec = n_same / float(len(g_toks))
    return (2.0 * prec * rec) / (prec + rec)


def is_abstention_prediction(pred: str) -> bool:
    s = str(pred or "").strip()
    if not s:
        return True
    return bool(_ABSTAIN_RE.search(s))


def score_longmemeval_prediction(
    pred: str,
    gold_answer: str,
    *,
    is_abstention_item: bool,
    raw_pred: Optional[str] = None,
) -> Dict[str, Any]:
    """Deterministic-proxy LongMemEval-S QA & abstention metrics.

    Keeps `_abs` abstention recall strictly separate from non-abstention QA metrics
    (`ans_f1`, `em`, `contains_gold`, `false_abstain`). For `_abs` items, QA fields
    are explicitly `None` so binary abstention is never conflated into QA F1.
    Evaluates abstention against `raw_pred` (when provided) BEFORE post-hoc citation
    stripping so stripping an invalid citation to `""` never earns free abstention credit.
    """
    abstain_source = pred if raw_pred is None else raw_pred
    pred_abstained = is_abstention_prediction(abstain_source)
    if is_abstention_item:
        correct = 1.0 if pred_abstained else 0.0
        return {
            "is_abstention": True,
            "pred_abstained": bool(pred_abstained),
            "abstain_recall": float(correct),
            "false_abstain": None,
            "abstain_correct": float(correct),
            "ans_f1": None,
            "em": None,
            "contains_gold": None,
        }
    p_norm = normalize_qa_text(pred)
    g_norm = normalize_qa_text(gold_answer)
    f1 = token_f1(pred, gold_answer)
    em = 1.0 if (g_norm and p_norm == g_norm) else 0.0
    # Word-boundary containment (avoids substring false positives like "2" inside "2024")
    if g_norm:
        contains = 1.0 if re.search(rf"(?:^|\s){re.escape(g_norm)}(?:\s|$)", p_norm) else 0.0
    else:
        contains = 0.0
    return {
        "is_abstention": False,
        "pred_abstained": bool(pred_abstained),
        "abstain_recall": None,
        "false_abstain": 1.0 if pred_abstained else 0.0,
        "abstain_correct": 0.0 if pred_abstained else 1.0,
        "ans_f1": round(float(f1), 6),
        "em": float(em),
        "contains_gold": float(contains),
    }


def split_overflow_non_truncating(
    text: str,
    *,
    max_chars: int = 1800,
    char_overlap: int = 200,
) -> List[str]:
    """Split text into overlapping windows <= max_chars without ever dropping content."""
    s = str(text or "").strip()
    if not s:
        return []
    if max_chars <= 0 or len(s) <= max_chars:
        return [s]
    step = max(1, int(max_chars) - max(0, min(int(char_overlap), int(max_chars) - 1)))
    parts: List[str] = []
    start = 0
    n = len(s)
    while start < n:
        end = min(n, start + max_chars)
        if end < n:
            ws_nl = s.rfind("\n", start + step // 2, end)
            ws_sp = s.rfind(" ", start + step // 2, end)
            cut = ws_nl if ws_nl > start else (ws_sp if ws_sp > start else end)
            if cut > start:
                end = cut
        chunk = s[start:end].strip()
        if chunk:
            parts.append(chunk)
        if end >= n:
            break
        next_start = max(start + 1, end - char_overlap)
        start = next_start
    return parts


def build_question_haystack_chunks(
    item: Dict[str, Any],
    *,
    win_lines: int = 45,
    overlap_lines: int = 8,
    max_chars: int = 1800,
    char_overlap: int = 200,
) -> Tuple[List[Dict[str, Any]], int]:
    """Convert one unmodified LongMemEval-S item's haystack into non-truncated corpus_v2 chunks.

    Strictly strips `has_answer` from every turn and returns `(chunks, stripped_count)`.
    """
    sess_ids = item.get("haystack_session_ids") or []
    sess_dates = item.get("haystack_dates") or []
    sess_list = item.get("haystack_sessions") or []
    if not (len(sess_ids) == len(sess_dates) == len(sess_list)):
        raise ValueError(
            f"Malformed LongMemEval item {item.get('question_id')!r}: "
            f"mismatched haystack lengths ids={len(sess_ids)}, dates={len(sess_dates)}, sessions={len(sess_list)}"
        )
    ans_sids = {str(x) for x in (item.get("answer_session_ids") or [])}

    chunks: List[Dict[str, Any]] = []
    stripped_has_answer = 0
    cid = 1
    body_win_lines = max(1, int(win_lines) - 1)
    for s_idx, (sid, sdate, turns) in enumerate(zip(sess_ids, sess_dates, sess_list)):
        header = f"Session {sid} ({sdate}):"
        turn_lines: List[str] = []
        for turn in turns:
            if isinstance(turn, dict):
                if "has_answer" in turn:
                    stripped_has_answer += 1
                role = str(turn.get("role") or "user")
                content = str(turn.get("content") or "").strip()
            else:
                role = "user"
                content = str(turn).strip()
            if content:
                turn_lines.append(f"{role}: {content}")
        if not turn_lines:
            continue
        step = max(1, body_win_lines - max(0, min(int(overlap_lines), body_win_lines - 1)))
        body_max_chars = max(64, int(max_chars) - len(header) - 1) if int(max_chars) > 0 else 0
        n_lines = len(turn_lines)
        for start in range(0, n_lines, step):
            end = min(n_lines, start + body_win_lines)
            win_body = "\n".join(turn_lines[start:end])
            for p_idx, part_txt in enumerate(
                split_overflow_non_truncating(
                    win_body, max_chars=body_max_chars, char_overlap=char_overlap
                )
            ):
                chunks.append({
                    "id": cid,
                    "session_id": str(sid),
                    "session_date": str(sdate),
                    "session_idx": s_idx,
                    "part_idx": p_idx,
                    "is_answer_session": str(sid) in ans_sids,
                    "tenant_id": 1,
                    "repo_id": 101,
                    "state": "active",
                    "symbol_path": f"lme/{sid}:L{start}-{end}#p{p_idx}",
                    "content": f"{header}\n{part_txt}",
                })
                cid += 1
            if end >= n_lines:
                break
    return chunks, stripped_has_answer


def retrieve_top_k_bm25_rrf(
    query: str,
    chunks: Sequence[Dict[str, Any]],
    *,
    top_k: int = 8,
    dense_embed_fn: Optional[Callable[[Sequence[str]], Any]] = None,
    k1: float = 1.5,
    b: float = 0.75,
) -> List[Dict[str, Any]]:
    """Retrieve top-K chunks strictly from this question's haystack (BM25 or BM25+Dense RRF)."""
    if not chunks:
        return []
    q_toks = _WORD_RE.findall(str(query or "").lower())
    doc_toks_list = [_WORD_RE.findall(str(c.get("content") or "").lower()) for c in chunks]
    n_docs = len(chunks)
    avg_dl = sum(len(d) for d in doc_toks_list) / max(1.0, float(n_docs))

    df: Dict[str, int] = collections.Counter()
    doc_tfs: List[Dict[str, int]] = []
    for d_toks in doc_toks_list:
        tf = collections.Counter(d_toks)
        doc_tfs.append(tf)
        for tok in tf:
            df[tok] += 1

    bm25_scores: List[float] = []
    for idx, tf in enumerate(doc_tfs):
        dl = float(len(doc_toks_list[idx]))
        score = 0.0
        for qt in q_toks:
            f = tf.get(qt, 0)
            if f == 0:
                continue
            df_t = df.get(qt, 0)
            idf = math.log(1.0 + (n_docs - df_t + 0.5) / (df_t + 0.5))
            denom = f + k1 * (1.0 - b + b * (dl / max(1.0, avg_dl)))
            score += idf * (f * (k1 + 1.0)) / max(1e-9, denom)
        bm25_scores.append(score)

    bm25_order = sorted(range(n_docs), key=lambda i: (-bm25_scores[i], i))
    if dense_embed_fn is None:
        selected = bm25_order[:top_k]
        out = []
        for rank, i in enumerate(selected):
            rec = dict(chunks[i])
            rec["score"] = round(float(bm25_scores[i]), 6)
            rec["rank"] = rank
            out.append(rec)
        return out

    texts = [str(c.get("content") or "") for c in chunks]
    vecs = dense_embed_fn([str(query or "")] + texts)
    q_vec = vecs[0]
    d_vecs = vecs[1:]
    dense_scores = [float(sum(a * b_v for a, b_v in zip(q_vec, dv))) for dv in d_vecs]
    dense_order = sorted(range(n_docs), key=lambda i: (-dense_scores[i], i))

    rrf: Dict[int, float] = collections.defaultdict(float)
    for rank, i in enumerate(bm25_order):
        rrf[i] += 1.0 / (60.0 + rank + 1.0)
    for rank, i in enumerate(dense_order):
        rrf[i] += 1.0 / (60.0 + rank + 1.0)
    fused_order = sorted(range(n_docs), key=lambda i: (-rrf[i], -bm25_scores[i], i))[:top_k]
    out = []
    for rank, i in enumerate(fused_order):
        rec = dict(chunks[i])
        rec["score"] = round(float(rrf[i]), 6)
        rec["bm25_score"] = round(float(bm25_scores[i]), 6)
        rec["dense_score"] = round(float(dense_scores[i]), 6)
        rec["rank"] = rank
        out.append(rec)
    return out


def select_stratified_subset(
    items: Sequence[Dict[str, Any]],
    max_examples: int,
    *,
    seed: int = 42,
) -> List[Dict[str, Any]]:
    """Deterministically select a question_type-stratified subset when max_examples > 0."""
    n_req = int(max_examples)
    if n_req <= 0 or n_req >= len(items):
        return list(items)
    by_qt: Dict[str, List[Dict[str, Any]]] = collections.defaultdict(list)
    for it in items:
        by_qt[str(it.get("question_type") or "unknown")].append(it)
    rng = random.Random(int(seed))
    qtypes = sorted(by_qt.keys())
    for qt in qtypes:
        rng.shuffle(by_qt[qt])
    # Round-robin proportional allocation across question types so partial runs stay balanced.
    selected: List[Dict[str, Any]] = []
    cursors = {qt: 0 for qt in qtypes}
    while len(selected) < n_req:
        progressed = False
        for qt in qtypes:
            if len(selected) >= n_req:
                break
            c = cursors[qt]
            if c < len(by_qt[qt]):
                selected.append(by_qt[qt][c])
                cursors[qt] = c + 1
                progressed = True
        if not progressed:
            break
    return selected


def compute_run_config_sha256(cfg: Dict[str, Any]) -> str:
    """Deterministic fingerprint of all evaluation parameters affecting per-question outputs."""
    payload = json.dumps(cfg, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def compute_stratified_paired_bootstrap(
    rows: Sequence[Dict[str, Any]],
    arm_a: str,
    arm_b: str,
    metric: str,
    *,
    n_boot: int = 10000,
    seed: int = 42,
    filter_abstention: Optional[bool] = None,
) -> Dict[str, Any]:
    """Question-type-stratified paired bootstrap 95% CI & finite-sample-corrected p-value."""
    if int(n_boot) < 1:
        raise ValueError(f"n_boot must be >= 1, got {n_boot}")
    by_qtype: Dict[str, List[Tuple[float, float]]] = collections.defaultdict(list)
    for r in rows:
        is_abs = bool(r.get("is_abstention", False))
        if filter_abstention is not None and is_abs != bool(filter_abstention):
            continue
        arms = r.get("arms") or {}
        if arm_a not in arms or arm_b not in arms:
            continue
        va_raw = arms[arm_a]["score"].get(metric)
        vb_raw = arms[arm_b]["score"].get(metric)
        if va_raw is None or vb_raw is None:
            continue
        qt = str(r.get("question_type") or "unknown")
        by_qtype[qt].append((float(va_raw), float(vb_raw)))

    strata = [by_qtype[k] for k in sorted(by_qtype.keys()) if by_qtype[k]]
    n_total = sum(len(s) for s in strata)
    p_res = round(1.0 / float(int(n_boot) + 1), 6)
    if n_total == 0:
        return {
            "n_paired": 0,
            "mean_a": 0.0,
            "mean_b": 0.0,
            "delta": 0.0,
            "ci95": [0.0, 0.0],
            "p_two_sided": 1.0,
            "p_resolution": p_res,
        }

    mean_a = sum(va for s in strata for va, _ in s) / float(n_total)
    mean_b = sum(vb for s in strata for _, vb in s) / float(n_total)
    obs_delta = mean_a - mean_b

    rng = random.Random(int(seed))
    deltas: List[float] = []
    n_ge_zero = 0
    n_le_zero = 0
    nb = int(n_boot)
    for _ in range(nb):
        acc = 0.0
        for s in strata:
            m = len(s)
            for _j in range(m):
                va, vb = s[rng.randrange(m)]
                acc += va - vb
        d = acc / float(n_total)
        deltas.append(d)
        if d >= 0.0:
            n_ge_zero += 1
        if d <= 0.0:
            n_le_zero += 1

    deltas.sort()
    lo = deltas[int(0.025 * nb)]
    hi = deltas[min(nb - 1, int(0.975 * nb))]
    # Conservative finite-sample Monte Carlo correction: never reports exact 0.0
    p_two = min(1.0, 2.0 * (min(n_ge_zero, n_le_zero) + 1.0) / float(nb + 1))
    return {
        "n_paired": n_total,
        "mean_a": round(mean_a, 4),
        "mean_b": round(mean_b, 4),
        "delta": round(obs_delta, 4),
        "ci95": [round(lo, 4), round(hi, 4)],
        "p_two_sided": round(p_two, 6),
        "p_resolution": p_res,
    }


def compare_cross_adapter_traces(
    traces_a_path: Path,
    arm_a: str,
    traces_b_path: Path,
    arm_b: str,
    *,
    n_boot: int = 10000,
    seed: int = 42,
) -> Dict[str, Any]:
    """Compute stratified paired bootstrap comparing arm_a from run A against arm_b from run B."""
    def _load(p: Path) -> Dict[str, Dict[str, Any]]:
        out: Dict[str, Dict[str, Any]] = {}
        for line in p.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            out[str(r["question_id"])] = r
        return out

    map_a = _load(traces_a_path)
    map_b = _load(traces_b_path)
    common_qids = sorted(set(map_a.keys()) & set(map_b.keys()))
    merged: List[Dict[str, Any]] = []
    for qid in common_qids:
        ra = map_a[qid]
        rb = map_b[qid]
        aa = (ra.get("arms") or {}).get(arm_a)
        ab = (rb.get("arms") or {}).get(arm_b)
        if aa is None or ab is None:
            continue
        merged.append({
            "question_id": qid,
            "question_type": ra.get("question_type", "unknown"),
            "is_abstention": bool(ra.get("is_abstention", False)),
            "arms": {"__a__": aa, "__b__": ab},
        })
    return {
        "traces_a": str(traces_a_path),
        "arm_a": arm_a,
        "traces_b": str(traces_b_path),
        "arm_b": arm_b,
        "n_common_qids": len(common_qids),
        "n_paired_total": len(merged),
        "non_abs_ans_f1": compute_stratified_paired_bootstrap(
            merged, "__a__", "__b__", "ans_f1", n_boot=n_boot, seed=seed, filter_abstention=False
        ),
        "non_abs_contains_gold": compute_stratified_paired_bootstrap(
            merged, "__a__", "__b__", "contains_gold", n_boot=n_boot, seed=seed, filter_abstention=False
        ),
        "non_abs_em": compute_stratified_paired_bootstrap(
            merged, "__a__", "__b__", "em", n_boot=n_boot, seed=seed, filter_abstention=False
        ),
        "false_abstain_rate": compute_stratified_paired_bootstrap(
            merged, "__a__", "__b__", "false_abstain", n_boot=n_boot, seed=seed, filter_abstention=False
        ),
        "abs_recall": compute_stratified_paired_bootstrap(
            merged, "__a__", "__b__", "abstain_recall", n_boot=n_boot, seed=seed, filter_abstention=True
        ),
    }


def summarize_longmemeval_traces(
    rows: Sequence[Dict[str, Any]],
    arms: Sequence[str],
    *,
    n_boot: int = 10000,
    seed: int = 42,
) -> Dict[str, Any]:
    """Aggregate non-abstention QA, separate abstention recall/false-abstain, latency, and CIs."""
    n = len(rows)
    non_abs_all = [r for r in rows if not r.get("is_abstention")]
    ret_hits = sum(1 for r in non_abs_all if r.get("retrieval_answer_session_hit"))
    packed_hit_rows = [r for r in non_abs_all if "packed_answer_session_hit" in r]
    packed_hits = sum(1 for r in packed_hit_rows if r.get("packed_answer_session_hit"))
    summary: Dict[str, Any] = {
        "scoring_protocol": "deterministic_proxy_qa_and_abstention_not_official_llm_judge",
        "n_evaluated": n,
        "n_non_abstention": len(non_abs_all),
        "retrieval_answer_session_hit_rate": round(
            ret_hits / float(max(1, len(non_abs_all))), 4
        ) if non_abs_all else None,
        "packed_answer_session_hit_rate": round(
            packed_hits / float(max(1, len(packed_hit_rows))), 4
        ) if packed_hit_rows else None,
        "arms": {},
        "paired_bootstrap_vs_rag": {},
    }
    qtypes = sorted({str(r.get("question_type") or "unknown") for r in rows})
    for arm in arms:
        arm_rows = [r for r in rows if arm in (r.get("arms") or {})]
        m = len(arm_rows)
        if m == 0:
            continue
        non_abs = [r for r in arm_rows if not r.get("is_abstention")]
        abs_rows = [r for r in arm_rows if r.get("is_abstention")]
        by_qt: Dict[str, Dict[str, Any]] = {}
        for qt in qtypes:
            sub = [r for r in arm_rows if str(r.get("question_type") or "unknown") == qt]
            if not sub:
                continue
            sub_non_abs = [r for r in sub if not r.get("is_abstention")]
            sub_abs = [r for r in sub if r.get("is_abstention")]
            by_qt[qt] = {
                "n": len(sub),
                "non_abs_n": len(sub_non_abs),
                "non_abs_ans_f1": round(
                    sum(float(r["arms"][arm]["score"]["ans_f1"]) for r in sub_non_abs) / max(1, len(sub_non_abs)), 4
                ) if sub_non_abs else None,
                "non_abs_em": round(
                    sum(float(r["arms"][arm]["score"]["em"]) for r in sub_non_abs) / max(1, len(sub_non_abs)), 4
                ) if sub_non_abs else None,
                "non_abs_contains_gold": round(
                    sum(float(r["arms"][arm]["score"]["contains_gold"]) for r in sub_non_abs) / max(1, len(sub_non_abs)), 4
                ) if sub_non_abs else None,
                "false_abstain_rate": round(
                    sum(float(r["arms"][arm]["score"]["false_abstain"]) for r in sub_non_abs) / max(1, len(sub_non_abs)), 4
                ) if sub_non_abs else None,
                "abs_n": len(sub_abs),
                "abs_recall": round(
                    sum(float(r["arms"][arm]["score"]["abstain_recall"]) for r in sub_abs) / max(1, len(sub_abs)), 4
                ) if sub_abs else None,
            }

        mean_kv_ms = sum(float(r["arms"][arm].get("kv_build_ms", 0.0) or 0.0) for r in arm_rows) / m
        mean_dec_ms = sum(float(r["arms"][arm].get("decode_ms", r["arms"][arm].get("wall_ms", 0.0)) or 0.0) for r in arm_rows) / m
        mean_cold_ms = sum(
            float(r["arms"][arm].get("total_cold_ms", float(r["arms"][arm].get("kv_build_ms", 0.0) or 0.0) + float(r["arms"][arm].get("decode_ms", r["arms"][arm].get("wall_ms", 0.0)) or 0.0)))
            for r in arm_rows
        ) / m

        summary["arms"][arm] = {
            "n": m,
            "non_abs_n": len(non_abs),
            "non_abs_ans_f1": round(
                sum(float(r["arms"][arm]["score"]["ans_f1"]) for r in non_abs) / max(1, len(non_abs)), 4
            ) if non_abs else None,
            "non_abs_em": round(
                sum(float(r["arms"][arm]["score"]["em"]) for r in non_abs) / max(1, len(non_abs)), 4
            ) if non_abs else None,
            "non_abs_contains_gold": round(
                sum(float(r["arms"][arm]["score"]["contains_gold"]) for r in non_abs) / max(1, len(non_abs)), 4
            ) if non_abs else None,
            "false_abstain_rate": round(
                sum(float(r["arms"][arm]["score"]["false_abstain"]) for r in non_abs) / max(1, len(non_abs)), 4
            ) if non_abs else None,
            "abs_only_n": len(abs_rows),
            "abs_recall": round(
                sum(float(r["arms"][arm]["score"]["abstain_recall"]) for r in abs_rows) / max(1, len(abs_rows)), 4
            ) if abs_rows else None,
            "mean_kv_build_ms": round(mean_kv_ms, 2),
            "mean_warm_decode_ms": round(mean_dec_ms, 2),
            "mean_total_cold_ms": round(mean_cold_ms, 2),
            "by_question_type": by_qt,
        }

    if "prompt_text_rag" in arms and n >= 2:
        for arm in arms:
            if arm == "prompt_text_rag":
                continue
            summary["paired_bootstrap_vs_rag"][arm] = {
                "non_abs_ans_f1": compute_stratified_paired_bootstrap(
                    rows, arm, "prompt_text_rag", "ans_f1", n_boot=n_boot, seed=seed, filter_abstention=False
                ),
                "non_abs_contains_gold": compute_stratified_paired_bootstrap(
                    rows, arm, "prompt_text_rag", "contains_gold", n_boot=n_boot, seed=seed, filter_abstention=False
                ),
                "false_abstain_rate": compute_stratified_paired_bootstrap(
                    rows, arm, "prompt_text_rag", "false_abstain", n_boot=n_boot, seed=seed, filter_abstention=False
                ),
                "abs_recall": compute_stratified_paired_bootstrap(
                    rows, arm, "prompt_text_rag", "abstain_recall", n_boot=n_boot, seed=seed, filter_abstention=True
                ),
            }
    return summary


def resolve_longmemeval_dataset(dataset_path: str) -> Path:
    """Return local path to `longmemeval_s_cleaned.json`, downloading via HF Hub if needed."""
    if dataset_path:
        p = Path(dataset_path)
        if p.is_file():
            return p
        raise FileNotFoundError(f"--dataset-path not found: {dataset_path}")
    from huggingface_hub import hf_hub_download

    downloaded = hf_hub_download(
        repo_id="xiaowu0162/longmemeval-cleaned",
        filename="longmemeval_s_cleaned.json",
        repo_type="dataset",
    )
    return Path(downloaded)


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Deterministic-Proxy Evaluator on Unmodified Public LongMemEval-S (n=500)"
    )
    p.add_argument("--model", default="nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-BF16")
    p.add_argument("--adapter-path", default="", help="Optional LoRA adapter dir (empty = frozen base Bolt)")
    p.add_argument("--adapter-scale", type=float, default=1.0)
    p.add_argument("--dataset-path", default="", help="Path to longmemeval_s_cleaned.json (auto-downloads from HF if empty)")
    p.add_argument("--retriever-dir", default="", help="Optional dense P2c embedder dir for hybrid BM25+Dense RRF")
    p.add_argument("--output-dir", default="")
    p.add_argument(
        "--arms",
        default=",".join(DEFAULT_ARMS),
        help=f"Comma-separated arms from: {','.join(VALID_ARMS)}",
    )
    p.add_argument("--scope", default="fa_5_11_17_23", choices=["fa_5_11_17_23", "fa_plus_22", "full_0_23"])
    p.add_argument("--pack-order", default="u_shape", choices=["forward", "boundary_last", "u_shape", "auto_syntax"])
    p.add_argument("--top-k", type=int, default=8)
    p.add_argument("--max-doc-tokens", type=int, default=2048)
    p.add_argument("--max-new-tokens", type=int, default=128)
    p.add_argument("--cacheblend-ratio", type=float, default=0.15)
    p.add_argument("--max-examples", type=int, default=0, help="0 = all 500 unmodified LongMemEval-S questions; >0 uses question_type-stratified subset")
    p.add_argument("--checkpoint-every", type=int, default=25)
    p.add_argument("--n-boot", type=int, default=10000)
    p.add_argument("--bf16", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--no-resume", action="store_true")
    # Standalone cross-adapter comparison mode (e.g., W13A MongrelKV vs W16 TextRAG-only RAG)
    p.add_argument("--compare-traces-a", default="", help="Trace JSONL path for run A (cross-adapter bootstrap mode)")
    p.add_argument("--compare-arm-a", default="mongrel_kv_l23q8_restq4")
    p.add_argument("--compare-traces-b", default="", help="Trace JSONL path for run B (cross-adapter bootstrap mode)")
    p.add_argument("--compare-arm-b", default="prompt_text_rag")
    return p


def _parse_arms(raw: str) -> List[str]:
    arms = [a.strip() for a in str(raw or "").split(",") if a.strip()]
    if not arms:
        raise ValueError("--arms must specify at least one arm")
    invalid = [a for a in arms if a not in VALID_ARMS]
    if invalid:
        raise ValueError(f"Unsupported arms {invalid}; valid={list(VALID_ARMS)}")
    dedup: List[str] = []
    for a in arms:
        canon = "oracle_cacheblend_full_0_23" if a == "cacheblend_r15_full_0_23" else a
        if canon not in dedup:
            dedup.append(canon)
    return dedup


def _sync_cuda_if_needed(dev: Any) -> None:
    import torch

    if getattr(dev, "type", None) == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize(dev)


def compute_retriever_fingerprint(retriever_dir: str) -> Optional[str]:
    """Deterministic SHA-256 fingerprint of a dense retriever checkpoint (or HF model ID)."""
    spec = str(retriever_dir or "").strip()
    if not spec:
        return None
    rdir = Path(spec)
    h = hashlib.sha256()
    if not rdir.is_dir():
        h.update(b"hf_id:")
        h.update(spec.encode("utf-8"))
        return h.hexdigest()
    key_files = (
        "mindfall_retriever_config.json",
        "config.json",
        "modules.json",
        "tokenizer.json",
        "model.safetensors",
        "pytorch_model.bin",
    )
    hashed_any = False
    for fname in key_files:
        fp = rdir / fname
        if not fp.is_file():
            continue
        hashed_any = True
        h.update(fname.encode("utf-8"))
        h.update(b"\x00")
        with fp.open("rb") as fh:
            while True:
                buf = fh.read(4 * 1024 * 1024)
                if not buf:
                    break
                h.update(buf)
        h.update(b"\x00")
    if not hashed_any:
        h.update(b"dir:")
        h.update(str(rdir.resolve()).encode("utf-8"))
    return h.hexdigest()


def _rewrite_traces_atomic(trace_path: Path, ordered_rows: Sequence[Dict[str, Any]]) -> None:
    tmp = trace_path.with_suffix(".jsonl.tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        for r in ordered_rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    tmp.replace(trace_path)


def _strip_retriever_state_dict_prefixes(sd: Dict[str, Any]) -> Tuple[Dict[str, Any], Optional[Any]]:
    """Strip train_retriever_150m.py backbone prefixes and extract optional projection weight."""
    cleaned: Dict[str, Any] = {}
    proj_weight = None
    for k, v in sd.items():
        if k == "projection.weight":
            proj_weight = v
            continue
        nk = k
        for pfx in ("backbone.", "encoder.", "bert."):
            if nk.startswith(pfx):
                nk = nk[len(pfx) :]
                break
        cleaned[nk] = v
    return cleaned, proj_weight


def _is_mindfall_custom_retriever_dir(rdir: Path) -> bool:
    """Return True when `rdir` is a Mindfall custom retriever checkpoint (no ST modules.json)."""
    if not rdir.is_dir():
        return False
    has_mf_cfg = (rdir / "mindfall_retriever_config.json").is_file()
    has_st_modules = (rdir / "modules.json").is_file()
    has_hf_cfg = (rdir / "config.json").is_file()
    has_st_weights = (rdir / "model.safetensors").is_file()
    if has_mf_cfg and not has_st_modules:
        return True
    if has_st_weights and not has_hf_cfg and not has_st_modules:
        return True
    return False


def build_dense_batch_embedder(
    retriever_dir: str,
    device: Any,
    *,
    max_seq_len: int = 384,
    batch_size: int = 64,
) -> Callable[[Sequence[str]], Any]:
    """Load either a native Mindfall `mindfall_retriever_config.json` checkpoint or SentenceTransformer.

    Natively supports checkpoints exported by `train/train_retriever_150m.py`
    (`model.safetensors` + `tokenizer.json` + `mindfall_retriever_config.json`, without
    HF `config.json` or SentenceTransformer `modules.json`) with exact FP32 parity against
    `eval_approach1.build_retriever_embedder` and Rust `CandleBertEmbeddingProvider`.
    """
    rdir = Path(retriever_dir)
    if not _is_mindfall_custom_retriever_dir(rdir):
        from sentence_transformers import SentenceTransformer

        st_model = SentenceTransformer(str(retriever_dir), device=str(device))

        def _embed_st(texts: Sequence[str]):
            if not texts:
                return []
            return st_model.encode(
                list(texts),
                normalize_embeddings=True,
                batch_size=max(1, int(batch_size)),
                show_progress_bar=False,
            )

        return _embed_st

    import numpy as np
    import torch
    from safetensors.torch import load_file
    from transformers import AutoModel, AutoTokenizer

    cfg_path = rdir / "mindfall_retriever_config.json"
    base_name = "BAAI/bge-base-en-v1.5"
    pooling = "cls"
    expected_embed_dim: Optional[int] = None
    eff_max_seq_len = max(1, int(max_seq_len))
    if cfg_path.is_file():
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        inner = cfg.get("config") or {}
        if isinstance(inner, dict):
            base_name = str(inner.get("model_name") or base_name)
            if inner.get("max_seq_len") is not None:
                eff_max_seq_len = max(1, int(inner["max_seq_len"]))
        pooling = str(cfg.get("pooling") or pooling).strip().lower()
        if cfg.get("embed_dim") is not None:
            expected_embed_dim = int(cfg["embed_dim"])

    if pooling not in ("cls", "mean"):
        raise ValueError(
            f"Unsupported Mindfall retriever pooling {pooling!r} in {cfg_path}; expected 'cls' or 'mean'"
        )

    weights_path = rdir / "model.safetensors"
    tok = AutoTokenizer.from_pretrained(str(rdir), use_fast=True)
    proj_weight = None

    if (rdir / "config.json").is_file():
        enc, loading_info = AutoModel.from_pretrained(str(rdir), output_loading_info=True)
        missing = list((loading_info or {}).get("missing_keys") or [])
        unexpected = list((loading_info or {}).get("unexpected_keys") or [])
        if len(missing) > 5:
            if not weights_path.is_file():
                raise FileNotFoundError(
                    f"Mindfall retriever checkpoint {rdir} missing weights after HF load: {missing[:5]}"
                )
            enc = AutoModel.from_pretrained(base_name)
            sd = load_file(str(weights_path))
            cleaned, proj_weight = _strip_retriever_state_dict_prefixes(sd)
            incompatible = enc.load_state_dict(cleaned, strict=False)
            if len(incompatible.missing_keys) > 5:
                raise RuntimeError(
                    f"Mindfall retriever weight load mismatch after prefix stripping: "
                    f"missing={incompatible.missing_keys[:5]}"
                )
        elif "projection.weight" in unexpected and weights_path.is_file():
            sd = load_file(str(weights_path))
            proj_weight = sd.get("projection.weight")
    else:
        if not weights_path.is_file():
            raise FileNotFoundError(
                f"Mindfall retriever checkpoint {rdir} is missing required {weights_path.name}"
            )
        enc = AutoModel.from_pretrained(base_name)
        sd = load_file(str(weights_path))
        cleaned, proj_weight = _strip_retriever_state_dict_prefixes(sd)
        incompatible = enc.load_state_dict(cleaned, strict=False)
        if len(incompatible.missing_keys) > 5:
            raise RuntimeError(
                f"Mindfall retriever weight load mismatch: missing={incompatible.missing_keys[:5]}"
            )

    enc = enc.to(device).eval()
    hidden_size = int(getattr(getattr(enc, "config", None), "hidden_size", 768))
    if proj_weight is not None:
        if proj_weight.ndim != 2 or int(proj_weight.shape[1]) != hidden_size:
            raise RuntimeError(
                f"Mindfall retriever projection.weight shape {tuple(proj_weight.shape)} "
                f"does not match hidden_size={hidden_size}"
            )
        proj_weight = proj_weight.to(device=device, dtype=torch.float32)
        out_dim = int(proj_weight.shape[0])
    else:
        out_dim = hidden_size
    if expected_embed_dim is not None and out_dim != expected_embed_dim:
        raise RuntimeError(
            f"Mindfall retriever embed_dim mismatch for {rdir}: "
            f"config expects {expected_embed_dim}, loaded model produces {out_dim}"
        )
    bs = max(1, int(batch_size))

    def _embed_mindfall(texts: Sequence[str]) -> np.ndarray:
        text_list = [str(t) for t in texts]
        if not text_list:
            return np.zeros((0, out_dim), dtype=np.float32)
        chunks_out: List[np.ndarray] = []
        with torch.inference_mode():
            for start in range(0, len(text_list), bs):
                batch_texts = text_list[start : start + bs]
                inputs = tok(
                    batch_texts,
                    padding=True,
                    truncation=True,
                    max_length=eff_max_seq_len,
                    return_tensors="pt",
                )
                inputs = {k: v.to(device) for k, v in inputs.items()}
                out = enc(**inputs)
                hidden = out.last_hidden_state.float()
                if pooling == "mean":
                    mask = inputs["attention_mask"].unsqueeze(-1).float()
                    vec = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-6)
                else:
                    vec = hidden[:, 0, :]
                if proj_weight is not None:
                    vec = torch.nn.functional.linear(vec, proj_weight)
                vec = torch.nn.functional.normalize(vec, p=2, dim=-1)
                chunks_out.append(vec.cpu().numpy().astype(np.float32, copy=False))
        return np.concatenate(chunks_out, axis=0)

    return _embed_mindfall


def run_eval(args: argparse.Namespace) -> Dict[str, Any]:
    if args.compare_traces_a and args.compare_traces_b:
        cmp_res = compare_cross_adapter_traces(
            Path(args.compare_traces_a),
            str(args.compare_arm_a),
            Path(args.compare_traces_b),
            str(args.compare_arm_b),
            n_boot=int(args.n_boot),
            seed=int(args.seed),
        )
        if args.output_dir:
            out_dir = Path(args.output_dir)
            out_dir.mkdir(parents=True, exist_ok=True)
            (out_dir / "cross_adapter_comparison.json").write_text(
                json.dumps(cmp_res, indent=2) + "\n", encoding="utf-8"
            )
        print(json.dumps(cmp_res, indent=2), flush=True)
        return cmp_res

    if not args.output_dir:
        raise ValueError("--output-dir is required unless running --compare-traces-a/--compare-traces-b")

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from approach2_p57_dual_channel import (
        _generate_with_scope_kv,
        _pack_evidence_hits_within_budget,
        build_paired_chat_token_ids,
        constrain_and_normalize_citations,
        split_doc_ids_with_chunk_metadata,
    )
    from approach2_p58_mongrel_kv import (
        SCOPE_LAYERS,
        MongrelKvController,
        blend_cacheblend_kv_pages,
        extract_block_attention_kv_pages,
        extract_doc_kv_pages_from_ids,
        greedy_generate_with_mongrel_kv,
    )

    arms = _parse_arms(args.arms)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    trace_path = out_dir / "longmemeval_s_traces.jsonl"
    report_path = out_dir / "longmemeval_s_report.json"

    ds_path = resolve_longmemeval_dataset(args.dataset_path)
    ds_bytes = ds_path.read_bytes()
    ds_sha256 = hashlib.sha256(ds_bytes).hexdigest()
    all_items = json.loads(ds_bytes.decode("utf-8"))
    items = select_stratified_subset(all_items, int(args.max_examples), seed=int(args.seed))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if (args.bf16 and device.type == "cuda") else torch.float32
    adapter_sha256: Optional[str] = None
    if args.adapter_path:
        st = Path(args.adapter_path) / "adapter_model.safetensors"
        if st.is_file():
            adapter_sha256 = hashlib.sha256(st.read_bytes()).hexdigest()

    retriever_sha256 = compute_retriever_fingerprint(args.retriever_dir) if args.retriever_dir else None
    run_cfg = {
        "dataset_sha256": ds_sha256,
        "n_items": len(items),
        "max_examples": int(args.max_examples),
        "model": str(args.model),
        "adapter_sha256": adapter_sha256,
        "adapter_scale": round(float(args.adapter_scale), 6),
        "scope": str(args.scope),
        "pack_order": str(args.pack_order),
        "top_k": int(args.top_k),
        "max_doc_tokens": int(args.max_doc_tokens),
        "max_new_tokens": int(args.max_new_tokens),
        "retriever_mode": "bm25_dense_rrf" if args.retriever_dir else "bm25_haystack",
        "cacheblend_ratio": round(float(args.cacheblend_ratio), 4),
        "dtype": str(dtype),
        "seed": int(args.seed),
    }
    if retriever_sha256 is not None:
        run_cfg["retriever_sha256"] = retriever_sha256
    run_config_sha256 = compute_run_config_sha256(run_cfg)

    done_by_qid: Dict[str, Dict[str, Any]] = {}
    if not args.no_resume and trace_path.is_file():
        for line in trace_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            row_cfg_sha = row.get("run_config_sha256")
            if row_cfg_sha != run_config_sha256:
                raise RuntimeError(
                    f"Refusing to resume incompatible trace file {trace_path}: "
                    f"row run_config_sha256={row_cfg_sha!r} != current {run_config_sha256!r}. "
                    "Pass --no-resume or use a fresh --output-dir."
                )
            done_by_qid[str(row["question_id"])] = row
        fully_done = sum(
            1 for r in done_by_qid.values() if all(a in (r.get("arms") or {}) for a in arms)
        )
        print(
            f"[lme500] Resuming with {fully_done}/{len(items)} questions complete for all {len(arms)} requested arms",
            flush=True,
        )
    elif args.no_resume and trace_path.is_file():
        trace_path.unlink()

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    base_model = AutoModelForCausalLM.from_pretrained(args.model, dtype=dtype).to(device)
    if args.adapter_path:
        from peft import PeftModel

        base_model = PeftModel.from_pretrained(base_model, str(Path(args.adapter_path)))
        if abs(float(args.adapter_scale) - 1.0) > 1e-6:
            for mod in base_model.modules():
                if hasattr(mod, "scaling") and isinstance(mod.scaling, dict):
                    for k in list(mod.scaling.keys()):
                        mod.scaling[k] = float(mod.scaling[k]) * float(args.adapter_scale)
        base_model = base_model.merge_and_unload()
    base_model.eval()

    text_model = getattr(getattr(base_model, "model", base_model), "language_model", None) or getattr(
        base_model, "model", base_model
    )
    layers = text_model.layers
    import transformers.models.gemma4.modeling_gemma4 as g4_mod

    controller = MongrelKvController(
        layers=layers,
        apply_rotary_fn=g4_mod.apply_rotary_pos_emb,
        attention_fn=g4_mod.eager_attention_forward,
    )
    controller.install()

    dense_embed_fn = None
    if args.retriever_dir:
        dense_embed_fn = build_dense_batch_embedder(args.retriever_dir, device)

    l23q8_map = {23: 8, 5: 4, 11: 4, 17: 4}
    primary_scope_layers = SCOPE_LAYERS[str(args.scope)]
    fa4_layers = SCOPE_LAYERS["fa_5_11_17_23"]
    fa5_layers = SCOPE_LAYERS["fa_plus_22"]
    full_layers = SCOPE_LAYERS["full_0_23"]

    t_start = time.time()
    total_stripped = 0
    needs_rewrite = False

    def _ordered_rows() -> List[Dict[str, Any]]:
        return [done_by_qid[str(it["question_id"])] for it in items if str(it["question_id"]) in done_by_qid]

    def _write_report(final: bool) -> Dict[str, Any]:
        ordered = _ordered_rows()
        summary = summarize_longmemeval_traces(
            ordered,
            arms,
            n_boot=int(args.n_boot) if final else min(1000, int(args.n_boot)),
            seed=int(args.seed),
        )
        rep = {
            "benchmark": "LongMemEval-S (unmodified dataset; deterministic-proxy QA/abstention scoring, not official LLM judge)",
            "status": "final" if final else "partial",
            "run_config_sha256": run_config_sha256,
            "run_config": run_cfg,
            "dataset_path": str(ds_path),
            "dataset_sha256": ds_sha256,
            "n_total": len(items),
            "arms_requested": list(arms),
            "model": args.model,
            "adapter_path": args.adapter_path or None,
            "adapter_sha256": adapter_sha256,
            "scope": str(args.scope),
            "pack_order": args.pack_order,
            "top_k": int(args.top_k),
            "max_doc_tokens": int(args.max_doc_tokens),
            "max_new_tokens": int(args.max_new_tokens),
            "cacheblend_ratio": float(args.cacheblend_ratio),
            "retriever_mode": "bm25_dense_rrf" if dense_embed_fn is not None else "bm25_haystack",
            "stripped_has_answer_turns_seen": total_stripped,
            "elapsed_s": round(time.time() - t_start, 1),
            "summary": summary,
        }
        tmp = report_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
        tmp.replace(report_path)
        return rep

    try:
        for idx, item in enumerate(items):
            qid = str(item["question_id"])
            existing = done_by_qid.get(qid)
            existing_arms = dict((existing or {}).get("arms") or {})
            missing_arms = [a for a in arms if a not in existing_arms]
            if existing is not None and not missing_arms:
                continue

            q_date = str(item.get("question_date") or "").strip()
            raw_q = str(item.get("question") or "").strip()
            q_txt = f"[Current date: {q_date}] {raw_q}" if q_date else raw_q
            raw_gold_ans = item.get("answer")
            gold_ans = "" if raw_gold_ans is None else str(raw_gold_ans).strip()
            q_type = str(item.get("question_type") or "unknown")
            is_abs = qid.endswith("_abs")

            t_ret0 = time.perf_counter()
            chunks, stripped_n = build_question_haystack_chunks(item)
            total_stripped += stripped_n
            hits = retrieve_top_k_bm25_rrf(q_txt, chunks, top_k=int(args.top_k), dense_embed_fn=dense_embed_fn)
            ans_hit = any(bool(h.get("is_answer_session")) for h in hits)
            packed = _pack_evidence_hits_within_budget(
                hits,
                tokenizer,
                mode="hybrid",
                query=q_txt,
                max_doc_tokens=int(args.max_doc_tokens),
                use_chat_template=True,
                pack_order=args.pack_order,
            )
            ret_ms = (time.perf_counter() - t_ret0) * 1000.0
            doc_txt = packed["doc_txt"]
            retained_ids = packed["retained_hit_ids"]
            retained_id_set = set(retained_ids)
            packed_ans_hit = any(
                bool(h.get("is_answer_session")) and h.get("id") in retained_id_set for h in hits
            )
            empty_retrieval = not bool(doc_txt.strip())

            paired_d_ids: List[int] = []
            paired_q_ids: List[int] = []
            d_len = 0
            if not empty_retrieval:
                paired_d_ids, paired_q_ids = build_paired_chat_token_ids(tokenizer, doc_txt, q_txt)
                d_len = len(paired_d_ids)
            packed_d_ids_sha256 = hashlib.sha256(
                json.dumps(paired_d_ids, separators=(",", ":")).encode("utf-8")
            ).hexdigest()
            if existing is not None:
                prev_d_sha = existing.get("packed_d_ids_sha256")
                if prev_d_sha is not None and prev_d_sha != packed_d_ids_sha256:
                    raise RuntimeError(
                        f"Refusing to backfill question {qid!r}: packed_d_ids_sha256 drifted "
                        f"({prev_d_sha!r} != {packed_d_ids_sha256!r}). Pass --no-resume or use a fresh --output-dir."
                    )

            # Synchronized KV builds for only the scopes required by missing_arms
            primary_pages = None
            primary_kv_ms = 0.0
            fa4_pages = None
            fa4_kv_ms = 0.0
            fa5_pages = None
            fa5_kv_ms = 0.0
            blk_pages = None
            blk_kv_ms = 0.0
            joint_full_pages = None
            joint_full_kv_ms = 0.0
            blk_spans: List[Tuple[int, int]] = []
            blk_chunk_seg_indices: List[int] = []

            if not empty_retrieval:
                if "mongrel_kv_bf16" in missing_arms:
                    _sync_cuda_if_needed(device)
                    t_k0 = time.perf_counter()
                    primary_pages, d_len = extract_doc_kv_pages_from_ids(
                        base_model, controller, paired_d_ids, str(device), primary_scope_layers
                    )
                    _sync_cuda_if_needed(device)
                    primary_kv_ms = (time.perf_counter() - t_k0) * 1000.0
                if "mongrel_kv_l23q8_restq4" in missing_arms:
                    if primary_pages is not None and str(args.scope) == "fa_5_11_17_23":
                        fa4_pages = primary_pages
                        fa4_kv_ms = primary_kv_ms
                    else:
                        _sync_cuda_if_needed(device)
                        t_k0 = time.perf_counter()
                        fa4_pages, d_len = extract_doc_kv_pages_from_ids(
                            base_model, controller, paired_d_ids, str(device), fa4_layers
                        )
                        _sync_cuda_if_needed(device)
                        fa4_kv_ms = (time.perf_counter() - t_k0) * 1000.0
                if "mongrel_kv_fa_plus_22_bf16" in missing_arms:
                    if primary_pages is not None and str(args.scope) == "fa_plus_22":
                        fa5_pages = primary_pages
                        fa5_kv_ms = primary_kv_ms
                    else:
                        _sync_cuda_if_needed(device)
                        t_k0 = time.perf_counter()
                        fa5_pages, d_len = extract_doc_kv_pages_from_ids(
                            base_model, controller, paired_d_ids, str(device), fa5_layers
                        )
                        _sync_cuda_if_needed(device)
                        fa5_kv_ms = (time.perf_counter() - t_k0) * 1000.0
                if any(a in ("block_attention_full_0_23", "oracle_cacheblend_full_0_23") for a in missing_arms):
                    segs, blk_chunk_seg_indices, _ = split_doc_ids_with_chunk_metadata(
                        tokenizer, doc_txt, q_txt, paired_d_ids, use_chat_template=True
                    )
                    _sync_cuda_if_needed(device)
                    t_b0 = time.perf_counter()
                    blk_pages, _, blk_spans = extract_block_attention_kv_pages(
                        base_model, controller, segs, str(device), full_layers, prepend_shared_prefix=True
                    )
                    _sync_cuda_if_needed(device)
                    blk_kv_ms = (time.perf_counter() - t_b0) * 1000.0
                    if "oracle_cacheblend_full_0_23" in missing_arms:
                        _sync_cuda_if_needed(device)
                        t_j0 = time.perf_counter()
                        joint_full_pages, _ = extract_doc_kv_pages_from_ids(
                            base_model, controller, paired_d_ids, str(device), full_layers
                        )
                        _sync_cuda_if_needed(device)
                        joint_full_kv_ms = (time.perf_counter() - t_j0) * 1000.0

            arm_results = dict(existing_arms)
            for arm in missing_arms:
                kv_ms = 0.0
                extra_meta: Dict[str, Any] = {}
                _sync_cuda_if_needed(device)
                t0 = time.perf_counter()
                if arm == "mem_off" or empty_retrieval:
                    controller.set_off()
                    _, raw_q_ids = build_paired_chat_token_ids(tokenizer, "", q_txt)
                    p_ids = torch.tensor([raw_q_ids], dtype=torch.long, device=device)
                    pred, _ = greedy_generate_with_mongrel_kv(
                        base_model, tokenizer, p_ids, pos_offset=0, max_new_tokens=int(args.max_new_tokens)
                    )
                    if empty_retrieval and arm != "mem_off":
                        extra_meta["empty_retrieval_fallback"] = True
                elif arm == "prompt_text_rag":
                    controller.set_off()
                    p_ids = torch.tensor([paired_d_ids + paired_q_ids], dtype=torch.long, device=device)
                    pred, _ = greedy_generate_with_mongrel_kv(
                        base_model, tokenizer, p_ids, pos_offset=0, max_new_tokens=int(args.max_new_tokens)
                    )
                elif arm == "mongrel_kv_bf16":
                    kv_ms = primary_kv_ms
                    pred = _generate_with_scope_kv(
                        base_model=base_model,
                        controller=controller,
                        tokenizer=tokenizer,
                        pages_raw=primary_pages,
                        doc_len=d_len,
                        q_ids=paired_q_ids,
                        scope_layers=primary_scope_layers,
                        quant_bits=16,
                        device=device,
                        max_new_tokens=int(args.max_new_tokens),
                    )
                elif arm == "mongrel_kv_l23q8_restq4":
                    kv_ms = fa4_kv_ms
                    pred = _generate_with_scope_kv(
                        base_model=base_model,
                        controller=controller,
                        tokenizer=tokenizer,
                        pages_raw=fa4_pages,
                        doc_len=d_len,
                        q_ids=paired_q_ids,
                        scope_layers=fa4_layers,
                        quant_bits=8,
                        layer_bits_override=l23q8_map,
                        device=device,
                        max_new_tokens=int(args.max_new_tokens),
                    )
                elif arm == "mongrel_kv_fa_plus_22_bf16":
                    kv_ms = fa5_kv_ms
                    pred = _generate_with_scope_kv(
                        base_model=base_model,
                        controller=controller,
                        tokenizer=tokenizer,
                        pages_raw=fa5_pages,
                        doc_len=d_len,
                        q_ids=paired_q_ids,
                        scope_layers=fa5_layers,
                        quant_bits=16,
                        device=device,
                        max_new_tokens=int(args.max_new_tokens),
                    )
                elif arm == "block_attention_full_0_23":
                    kv_ms = blk_kv_ms
                    pred = _generate_with_scope_kv(
                        base_model=base_model,
                        controller=controller,
                        tokenizer=tokenizer,
                        pages_raw=blk_pages,
                        doc_len=d_len,
                        q_ids=paired_q_ids,
                        scope_layers=full_layers,
                        quant_bits=16,
                        device=device,
                        max_new_tokens=int(args.max_new_tokens),
                    )
                elif arm == "oracle_cacheblend_full_0_23":
                    _sync_cuda_if_needed(device)
                    t_cb0 = time.perf_counter()
                    cb_pages, cb_diag = blend_cacheblend_kv_pages(
                        blk_pages,
                        joint_full_pages,
                        blk_spans,
                        full_layers,
                        recompute_ratio=float(args.cacheblend_ratio),
                        check_layer=1,
                        chunk_seg_indices=blk_chunk_seg_indices,
                    )
                    _sync_cuda_if_needed(device)
                    cb_blend_ms = (time.perf_counter() - t_cb0) * 1000.0
                    # Record true oracle KV cost (measured) and analytical selective estimate separately.
                    kv_ms = blk_kv_ms + joint_full_kv_ms + cb_blend_ms
                    extra_meta["oracle_cacheblend_diag"] = cb_diag
                    extra_meta["kv_ms_analytical_estimate"] = round(
                        blk_kv_ms + (joint_full_kv_ms / 24.0) + float(cb_diag["effective_recompute_ratio"]) * joint_full_kv_ms + cb_blend_ms,
                        2,
                    )
                    # Reset decode timer AFTER blending so cb_blend_ms is not double-counted in decode_ms.
                    t0 = time.perf_counter()
                    pred = _generate_with_scope_kv(
                        base_model=base_model,
                        controller=controller,
                        tokenizer=tokenizer,
                        pages_raw=cb_pages,
                        doc_len=d_len,
                        q_ids=paired_q_ids,
                        scope_layers=full_layers,
                        quant_bits=16,
                        device=device,
                        max_new_tokens=int(args.max_new_tokens),
                    )
                else:
                    raise ValueError(f"Unknown arm {arm!r}")

                _sync_cuda_if_needed(device)
                decode_ms = (time.perf_counter() - t0) * 1000.0
                pred_clean, _ = constrain_and_normalize_citations(pred, retained_ids)
                sc = score_longmemeval_prediction(
                    pred_clean, gold_ans, is_abstention_item=is_abs, raw_pred=pred
                )
                arm_rec: Dict[str, Any] = {
                    "pred": pred_clean,
                    "raw_pred": pred,
                    "kv_build_ms": round(kv_ms, 2),
                    "decode_ms": round(decode_ms, 2),
                    "total_cold_ms": round(kv_ms + decode_ms, 2),
                    "score": sc,
                }
                if extra_meta:
                    arm_rec["meta"] = extra_meta
                arm_results[arm] = arm_rec

            row = {
                "idx": idx,
                "run_config_sha256": run_config_sha256,
                "packed_d_ids_sha256": packed_d_ids_sha256,
                "question_id": qid,
                "question_type": q_type,
                "is_abstention": is_abs,
                "gold_answer": gold_ans,
                "n_haystack_chunks": len(chunks),
                "doc_tokens": d_len,
                "empty_retrieval": empty_retrieval,
                "retrieval_ms": round(ret_ms, 2),
                "retrieval_answer_session_hit": ans_hit,
                "packed_answer_session_hit": packed_ans_hit,
                "arms": arm_results,
            }
            if existing is not None:
                needs_rewrite = True
            done_by_qid[qid] = row
            if needs_rewrite:
                _rewrite_traces_atomic(trace_path, _ordered_rows())
                needs_rewrite = False
            else:
                with trace_path.open("a", encoding="utf-8") as tfh:
                    tfh.write(json.dumps(row, ensure_ascii=False) + "\n")
                    tfh.flush()

            done_n = sum(
                1 for r in done_by_qid.values() if all(a in (r.get("arms") or {}) for a in arms)
            )
            if args.checkpoint_every > 0 and (done_n % int(args.checkpoint_every) == 0 or done_n == len(items)):
                rep = _write_report(final=(done_n == len(items)))
                parts = []
                for a in arms:
                    am = rep["summary"]["arms"][a]
                    f1_s = f"{am['non_abs_ans_f1']:.4f}" if am["non_abs_ans_f1"] is not None else "n/a"
                    hit_s = f"{am['non_abs_contains_gold']:.4f}" if am["non_abs_contains_gold"] is not None else "n/a"
                    abs_s = f"{am['abs_recall']:.4f}" if am["abs_recall"] is not None else "n/a"
                    fa_s = f"{am['false_abstain_rate']:.4f}" if am["false_abstain_rate"] is not None else "n/a"
                    parts.append(f"{a}:f1={f1_s},hit={hit_s},abs_rec={abs_s},fa={fa_s}")
                print(
                    f"[lme500] checkpoint {done_n}/{len(items)} "
                    f"ret_hit={rep['summary']['retrieval_answer_session_hit_rate']:.4f} | "
                    + " | ".join(parts),
                    flush=True,
                )
        final_rep = _write_report(final=True)
        print(f"[lme500] FINAL report written to {report_path}", flush=True)
        return final_rep
    finally:
        controller.uninstall()


def main() -> int:
    args = build_arg_parser().parse_args()
    run_eval(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
