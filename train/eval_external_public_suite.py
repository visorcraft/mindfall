#!/usr/bin/env python3
"""Public External Multi-Benchmark Harness (`n = 500` per benchmark) for Mindfall Approach 2.

Provides clean, reproducible, same-span `prompt_text_rag` vs `mongrel_kv_l23q8_restq4` vs
`mongrel_kv_bf16` (plus optional `mem_off`) evaluation across public external benchmarks:
  - `hotpotqa` (`hotpot_qa`, `distractor` validation split)
  - `2wikimultihopqa` (`2WikiMultihopQA` / `THUDM/LongBench` `2wikimqa`)
  - `locomo` (public LoCoMo multi-session QA, Categories 1-4 + Category 5 adversarial abstention;
    strictly evaluator-only!)
  - `longbench` (`THUDM/LongBench` multi-doc QA subsets)

Two explicit modes:
  1. `--build-manifest`: Downloads (or reads `--input-path`), normalizes without silent
     truncation (`split_overflow_non_truncating`), applies deterministic `seed=42` stratified
     selection (`n=500`), and writes canonical `<output-manifest>.jsonl` + `.manifest.json`.
  2. `--eval`: Loads a canonical manifest JSONL, runs identical retrieved & packed `2,048`-tok
     evidence spans across requested arms reusing `approach2_p58_mongrel_kv` +
     `approach2_p57_dual_channel`, and reports per-arm F1/EM/contains_gold, abstention
     precision/recall/F1, `avg_answer_tokens`, length ratio vs RAG, 10k stratified paired
     bootstrap CIs, exact McNemar p-values, and optional `--strict-promotion` verdict.
  3. `--compare-traces-a` / `--compare-traces-b`: Standalone cross-adapter paired bootstrap +
     exact McNemar comparison (e.g. `W19F` vs `W20_CleanTextRAG_FromBase` vs Frozen Base Bolt).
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

from eval_longmemeval_s import (
    build_dense_batch_embedder,
    compute_mcnemar_exact_p,
    compute_retriever_fingerprint,
    compute_run_config_sha256,
    compute_stratified_paired_bootstrap,
    is_abstention_prediction,
    normalize_qa_text,
    retrieve_top_k_bm25_rrf,
    split_overflow_non_truncating,
    token_f1,
)

SUPPORTED_BENCHMARKS: Tuple[str, ...] = (
    "hotpotqa",
    "2wikimultihopqa",
    "locomo",
    "longbench",
)

VALID_EXTERNAL_ARMS: Tuple[str, ...] = (
    "mem_off",
    "prompt_text_rag",
    "mongrel_kv_bf16",
    "mongrel_kv_l23q8_restq4",
)

DEFAULT_EXTERNAL_ARMS: Tuple[str, ...] = (
    "prompt_text_rag",
    "mongrel_kv_bf16",
    "mongrel_kv_l23q8_restq4",
)

LOCOMO_CATEGORY_NAMES: Dict[int, str] = {
    1: "multi_hop",
    2: "temporal",
    3: "open_domain",
    4: "single_hop",
    5: "adversarial",
}

_PASSAGE_SPLIT_RE = re.compile(r"(?:\n\s*\n|^Passage\s+\d+\s*:)", re.IGNORECASE | re.MULTILINE)


def _extract_title_sent_pairs(raw_context: Any) -> List[Tuple[str, str]]:
    """Normalize HotpotQA / 2WikiMultihopQA context into `(title, full_text)` pairs."""
    pairs: List[Tuple[str, str]] = []
    if isinstance(raw_context, dict):
        titles = list(raw_context.get("title") or [])
        sents_list = list(raw_context.get("sentences") or [])
        for title, sents in zip(titles, sents_list):
            t_s = str(title or "").strip()
            if isinstance(sents, (list, tuple)):
                body = " ".join(str(s).strip() for s in sents if str(s).strip())
            else:
                body = str(sents or "").strip()
            if body:
                pairs.append((t_s or f"doc_{len(pairs) + 1}", body))
    elif isinstance(raw_context, (list, tuple)):
        for idx, item in enumerate(raw_context):
            if isinstance(item, (list, tuple)) and len(item) >= 2:
                t_s = str(item[0] or "").strip() or f"doc_{idx + 1}"
                sents = item[1]
                body = (
                    " ".join(str(s).strip() for s in sents if str(s).strip())
                    if isinstance(sents, (list, tuple))
                    else str(sents or "").strip()
                )
                if body:
                    pairs.append((t_s, body))
            elif isinstance(item, dict):
                t_s = str(item.get("title") or f"doc_{idx + 1}").strip()
                sents = item.get("sentences") if item.get("sentences") is not None else item.get("text", "")
                body = (
                    " ".join(str(s).strip() for s in sents if str(s).strip())
                    if isinstance(sents, (list, tuple))
                    else str(sents or "").strip()
                )
                if body:
                    pairs.append((t_s, body))
    elif isinstance(raw_context, str) and raw_context.strip():
        parts = [p.strip() for p in _PASSAGE_SPLIT_RE.split(raw_context) if p.strip()]
        for idx, part in enumerate(parts):
            pairs.append((f"passage_{idx + 1}", part))
    return pairs


def _extract_supporting_titles(raw_sf: Any) -> set[str]:
    titles: set[str] = set()
    if isinstance(raw_sf, dict):
        for t in raw_sf.get("title") or ():
            ts = str(t or "").strip()
            if ts:
                titles.add(ts)
    elif isinstance(raw_sf, (list, tuple)):
        for entry in raw_sf:
            if isinstance(entry, (list, tuple)) and entry:
                ts = str(entry[0] or "").strip()
                if ts:
                    titles.add(ts)
            elif isinstance(entry, str) and entry.strip():
                titles.add(entry.strip())
    return titles


def _chunks_from_title_pairs(
    qid: str,
    benchmark: str,
    pairs: Sequence[Tuple[str, str]],
    support_titles: set[str],
    *,
    max_chars: int = 1800,
    char_overlap: int = 200,
) -> List[Dict[str, Any]]:
    chunks: List[Dict[str, Any]] = []
    cid = 1
    for title, body in pairs:
        header = f"Title: {title}"
        body_cap = max(64, int(max_chars) - len(header) - 1) if int(max_chars) > 0 else 0
        for p_idx, piece in enumerate(
            split_overflow_non_truncating(body, max_chars=body_cap, char_overlap=char_overlap)
        ):
            chunks.append(
                {
                    "id": cid,
                    "title": title,
                    "part_idx": p_idx,
                    "is_gold_context": title in support_titles,
                    "tenant_id": 1,
                    "repo_id": 201,
                    "state": "active",
                    "symbol_path": f"{benchmark}/{qid}/{title}#p{p_idx}",
                    "content": f"{header}\n{piece}",
                }
            )
            cid += 1
    return chunks


def normalize_hotpotqa_rows(
    raw_rows: Sequence[Dict[str, Any]],
    *,
    max_chars: int = 1800,
    char_overlap: int = 200,
) -> List[Dict[str, Any]]:
    """Normalize HotpotQA distractor rows into canonical Mindfall external eval items."""
    out: List[Dict[str, Any]] = []
    for idx, r in enumerate(raw_rows):
        qid = str(r.get("id") or r.get("_id") or f"hotpot_{idx}").strip()
        q_txt = str(r.get("question") or "").strip()
        ans = str(r.get("answer") or "").strip()
        if not q_txt or not ans:
            continue
        q_type = str(r.get("type") or "bridge").strip()
        level = str(r.get("level") or "unknown").strip()
        stratum = f"{q_type}:{level}" if level != "unknown" else q_type
        pairs = _extract_title_sent_pairs(r.get("context"))
        sup_titles = _extract_supporting_titles(r.get("supporting_facts"))
        chunks = _chunks_from_title_pairs(
            qid, "hotpotqa", pairs, sup_titles, max_chars=max_chars, char_overlap=char_overlap
        )
        if not chunks:
            continue
        out.append(
            {
                "benchmark": "hotpotqa",
                "question_id": qid,
                "question_type": stratum,
                "question": q_txt,
                "gold_answer": ans,
                "gold_aliases": [ans],
                "is_abstention": False,
                "chunks": chunks,
                "metadata": {"type": q_type, "level": level, "n_supporting_titles": len(sup_titles)},
            }
        )
    return out


def normalize_2wikimultihopqa_rows(
    raw_rows: Sequence[Dict[str, Any]],
    *,
    max_chars: int = 1800,
    char_overlap: int = 200,
) -> List[Dict[str, Any]]:
    """Normalize 2WikiMultiHopQA rows (native HF or LongBench `2wikimqa`) into canonical eval items."""
    out: List[Dict[str, Any]] = []
    for idx, r in enumerate(raw_rows):
        qid = str(r.get("_id") or r.get("id") or r.get("question_id") or f"2wiki_{idx}").strip()
        q_txt = str(r.get("question") or r.get("input") or "").strip()
        raw_ans = r.get("answers") if r.get("answers") is not None else r.get("answer")
        if isinstance(raw_ans, (list, tuple)):
            aliases = [str(a).strip() for a in raw_ans if str(a).strip()]
        else:
            s_a = str(raw_ans or "").strip()
            aliases = [s_a] if s_a else []
        if not q_txt or not aliases:
            continue
        q_type = str(r.get("type") or r.get("question_type") or "compositional").strip()
        pairs = _extract_title_sent_pairs(r.get("context"))
        sup_titles = _extract_supporting_titles(r.get("supporting_facts"))
        chunks = _chunks_from_title_pairs(
            qid,
            "2wikimultihopqa",
            pairs,
            sup_titles,
            max_chars=max_chars,
            char_overlap=char_overlap,
        )
        if not chunks:
            continue
        out.append(
            {
                "benchmark": "2wikimultihopqa",
                "question_id": qid,
                "question_type": q_type,
                "question": q_txt,
                "gold_answer": aliases[0],
                "gold_aliases": aliases,
                "is_abstention": False,
                "chunks": chunks,
                "metadata": {"type": q_type, "n_supporting_titles": len(sup_titles)},
            }
        )
    return out


def normalize_locomo_rows(
    raw_conversations: Sequence[Dict[str, Any]],
    *,
    max_chars: int = 1800,
    char_overlap: int = 200,
) -> List[Dict[str, Any]]:
    """Normalize public LoCoMo conversations into canonical eval items (strictly evaluator-only!).

    Categories 1-4 are answerable conversational QA; Category 5 is adversarial abstention
    (`is_abstention=True`, keeping `adversarial_answer` in metadata to audit trap leakage).
    """
    out: List[Dict[str, Any]] = []
    for conv_idx, sample in enumerate(raw_conversations):
        sample_id = str(sample.get("sample_id") or f"locomo_{conv_idx}").strip()
        conv = sample.get("conversation") or {}
        session_nums: List[int] = []
        for k in conv.keys():
            m = re.fullmatch(r"session_(\d+)", str(k))
            if m:
                session_nums.append(int(m.group(1)))
        session_nums.sort()

        chunks: List[Dict[str, Any]] = []
        cid = 1
        for s_num in session_nums:
            s_date = str(conv.get(f"session_{s_num}_date_time") or f"session_{s_num}").strip()
            turns = conv.get(f"session_{s_num}") or []
            lines: List[str] = []
            for turn in turns:
                if not isinstance(turn, dict):
                    continue
                speaker = str(turn.get("speaker") or "Speaker").strip()
                txt = str(turn.get("text") or "").strip()
                if txt:
                    lines.append(f"{speaker}: {txt}")
            if not lines:
                continue
            header = f"Session {s_num} ({s_date}):"
            body_cap = max(64, int(max_chars) - len(header) - 1) if int(max_chars) > 0 else 0
            for p_idx, piece in enumerate(
                split_overflow_non_truncating(
                    "\n".join(lines), max_chars=body_cap, char_overlap=char_overlap
                )
            ):
                chunks.append(
                    {
                        "id": cid,
                        "session_num": s_num,
                        "session_date": s_date,
                        "part_idx": p_idx,
                        "is_gold_context": False,
                        "tenant_id": 1,
                        "repo_id": 202,
                        "state": "active",
                        "symbol_path": f"locomo/{sample_id}/s{s_num}#p{p_idx}",
                        "content": f"{header}\n{piece}",
                    }
                )
                cid += 1
        if not chunks:
            continue

        for qa_idx, qa in enumerate(sample.get("qa") or ()):
            q_txt = str(qa.get("question") or "").strip()
            if not q_txt:
                continue
            cat = int(qa.get("category") or 4)
            is_abs = cat == 5
            cat_name = LOCOMO_CATEGORY_NAMES.get(cat, f"cat_{cat}")
            raw_ans = qa.get("answer")
            adv_ans = str(qa.get("adversarial_answer") or "").strip()
            gold = adv_ans if is_abs else ("" if raw_ans is None else str(raw_ans).strip())
            if not is_abs and not gold:
                continue
            aliases = [p.strip() for p in gold.split(";") if p.strip()] if (not is_abs and ";" in gold) else ([gold] if gold else [])
            out.append(
                {
                    "benchmark": "locomo",
                    "question_id": f"{sample_id}__q{qa_idx}" + ("_abs" if is_abs else ""),
                    "question_type": cat_name,
                    "question": q_txt,
                    "gold_answer": aliases[0] if aliases else gold,
                    "gold_aliases": aliases if aliases else ([gold] if gold else []),
                    "is_abstention": is_abs,
                    "chunks": chunks,
                    "metadata": {
                        "sample_id": sample_id,
                        "category": cat,
                        "adversarial_answer": adv_ans if is_abs else "",
                    },
                }
            )
    return out


def normalize_longbench_rows(
    raw_rows: Sequence[Dict[str, Any]],
    *,
    subset_name: str = "longbench",
    max_chars: int = 1800,
    char_overlap: int = 200,
) -> List[Dict[str, Any]]:
    """Normalize THUDM/LongBench QA rows into canonical non-truncated external eval items."""
    out: List[Dict[str, Any]] = []
    for idx, r in enumerate(raw_rows):
        ds = str(r.get("dataset") or subset_name).strip()
        qid = str(r.get("_id") or r.get("id") or f"{ds}_{idx}").strip()
        q_txt = str(r.get("input") or r.get("question") or "").strip()
        raw_ans = r.get("answers") if r.get("answers") is not None else r.get("answer")
        if isinstance(raw_ans, (list, tuple)):
            aliases = [str(a).strip() for a in raw_ans if str(a).strip()]
        else:
            s_a = str(raw_ans or "").strip()
            aliases = [s_a] if s_a else []
        ctx = str(r.get("context") or "").strip()
        if not q_txt or not aliases or not ctx:
            continue
        pairs = _extract_title_sent_pairs(ctx)
        chunks = _chunks_from_title_pairs(
            qid, ds, pairs, set(), max_chars=max_chars, char_overlap=char_overlap
        )
        if not chunks:
            continue
        out.append(
            {
                "benchmark": "longbench",
                "question_id": qid,
                "question_type": ds,
                "question": q_txt,
                "gold_answer": aliases[0],
                "gold_aliases": aliases,
                "is_abstention": False,
                "chunks": chunks,
                "metadata": {"dataset": ds},
            }
        )
    return out


def select_stratified_external_subset(
    rows: Sequence[Dict[str, Any]],
    n_examples: int = 500,
    *,
    seed: int = 42,
) -> List[Dict[str, Any]]:
    """Deterministic `question_type`-stratified selection (order-independent of input row order)."""
    n_req = int(n_examples)
    canonical = sorted(rows, key=lambda r: (str(r.get("question_type") or ""), str(r.get("question_id") or "")))
    if n_req <= 0 or n_req >= len(canonical):
        return canonical

    by_qt: Dict[str, List[Dict[str, Any]]] = collections.defaultdict(list)
    for r in canonical:
        by_qt[str(r.get("question_type") or "unknown")].append(r)

    rng = random.Random(int(seed))
    qtypes = sorted(by_qt.keys())
    for qt in qtypes:
        rng.shuffle(by_qt[qt])

    total_avail = len(canonical)
    raw_quotas = {qt: n_req * len(by_qt[qt]) / float(total_avail) for qt in qtypes}
    quotas = {qt: min(len(by_qt[qt]), int(raw_quotas[qt])) for qt in qtypes}
    rem = n_req - sum(quotas.values())
    for qt in sorted(qtypes, key=lambda k: (-(raw_quotas[k] - quotas[k]), k)):
        if rem <= 0:
            break
        if quotas[qt] < len(by_qt[qt]):
            quotas[qt] += 1
            rem -= 1

    selected: List[Dict[str, Any]] = []
    for qt in qtypes:
        selected.extend(by_qt[qt][: quotas[qt]])
    rng.shuffle(selected)
    return selected[:n_req]


def _load_local_json_or_jsonl(path: Path) -> List[Dict[str, Any]]:
    raw = path.read_text(encoding="utf-8").strip()
    if not raw:
        return []
    if raw.startswith("["):
        data = json.loads(raw)
        if not isinstance(data, list):
            raise ValueError(f"Expected JSON list in {path}")
        return data
    return [json.loads(ln) for ln in raw.splitlines() if ln.strip()]


def _load_hf_benchmark_rows(
    benchmark: str,
    *,
    longbench_subsets: Sequence[str] = ("hotpotqa", "2wikimqa", "musique", "qasper"),
) -> Tuple[List[Dict[str, Any]], str]:
    from datasets import load_dataset

    if benchmark == "hotpotqa":
        ds = load_dataset("hotpot_qa", "distractor", split="validation")
        return [dict(r) for r in ds], "hf:hotpot_qa/distractor/validation"
    if benchmark == "2wikimultihopqa":
        last_exc: Optional[Exception] = None
        for repo, cfg, split in (
            ("framolfese/2WikiMultihopQA", None, "validation"),
            ("THUDM/LongBench", "2wikimqa", "test"),
        ):
            try:
                ds = load_dataset(repo, cfg, split=split) if cfg else load_dataset(repo, split=split)
                return [dict(r) for r in ds], f"hf:{repo}/{cfg or 'default'}/{split}"
            except Exception as exc:
                last_exc = exc
        raise RuntimeError(f"Failed to download 2WikiMultiHopQA from HF Hub: {last_exc}") from last_exc
    if benchmark == "longbench":
        rows: List[Dict[str, Any]] = []
        used_subsets: List[str] = []
        for sub in longbench_subsets:
            ds = load_dataset("THUDM/LongBench", sub, split="test")
            for r in ds:
                d = dict(r)
                d.setdefault("dataset", sub)
                rows.append(d)
            used_subsets.append(sub)
        return rows, f"hf:THUDM/LongBench/{'+'.join(used_subsets)}/test"
    if benchmark == "locomo":
        raise ValueError(
            "LoCoMo requires an explicit local --input-path to locomo10.json "
            "(strictly evaluator-only; never included in training corpora)."
        )
    raise ValueError(f"Unsupported benchmark {benchmark!r}")


def build_external_manifest(
    benchmark: str,
    output_jsonl: Path,
    *,
    n_examples: int = 500,
    seed: int = 42,
    input_path: Optional[Path] = None,
    max_chars: int = 1800,
    char_overlap: int = 200,
    longbench_subsets: Sequence[str] = ("hotpotqa", "2wikimqa", "musique", "qasper"),
) -> Dict[str, Any]:
    """Build deterministic `seed=42` `n=500` canonical external benchmark manifest JSONL + provenance JSON."""
    if benchmark not in SUPPORTED_BENCHMARKS:
        raise ValueError(f"Unsupported benchmark {benchmark!r}; expected one of {SUPPORTED_BENCHMARKS}")

    if input_path is not None:
        raw_rows = _load_local_json_or_jsonl(input_path)
        source_desc = f"local:{input_path}"
    else:
        raw_rows, source_desc = _load_hf_benchmark_rows(
            benchmark, longbench_subsets=longbench_subsets
        )

    if benchmark == "hotpotqa":
        norm_rows = normalize_hotpotqa_rows(raw_rows, max_chars=max_chars, char_overlap=char_overlap)
    elif benchmark == "2wikimultihopqa":
        norm_rows = normalize_2wikimultihopqa_rows(raw_rows, max_chars=max_chars, char_overlap=char_overlap)
    elif benchmark == "locomo":
        norm_rows = normalize_locomo_rows(raw_rows, max_chars=max_chars, char_overlap=char_overlap)
    else:
        norm_rows = normalize_longbench_rows(raw_rows, max_chars=max_chars, char_overlap=char_overlap)

    if not norm_rows:
        raise RuntimeError(f"Zero valid rows normalized for benchmark={benchmark!r} from {source_desc}")

    selected = select_stratified_external_subset(norm_rows, n_examples=int(n_examples), seed=int(seed))
    output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    tmp = output_jsonl.with_suffix(".jsonl.tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        for r in selected:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    tmp.replace(output_jsonl)

    manifest_sha = hashlib.sha256(output_jsonl.read_bytes()).hexdigest()
    by_qt = collections.Counter(str(r.get("question_type") or "unknown") for r in selected)
    n_abs = sum(1 for r in selected if bool(r.get("is_abstention")))
    mean_chunks = round(
        sum(len(r.get("chunks") or ()) for r in selected) / float(max(1, len(selected))), 2
    )
    meta = {
        "benchmark": benchmark,
        "evaluator_only": True,
        "source": source_desc,
        "seed": int(seed),
        "n_available_normalized": len(norm_rows),
        "n_selected": len(selected),
        "n_non_abstention": len(selected) - n_abs,
        "n_abstention": n_abs,
        "mean_chunks_per_item": mean_chunks,
        "by_question_type": dict(sorted(by_qt.items())),
        "manifest_jsonl": str(output_jsonl),
        "manifest_sha256": manifest_sha,
    }
    meta_path = output_jsonl.with_suffix(".manifest.json")
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return meta


def score_external_prediction(
    pred: str,
    gold_answer: str,
    *,
    gold_aliases: Optional[Sequence[str]] = None,
    is_abstention_item: bool = False,
    raw_pred: Optional[str] = None,
    adversarial_answer: str = "",
) -> Dict[str, Any]:
    """Deterministic QA + abstention scorer supporting multi-alias answers & length telemetry.

    P1-10: Evaluates adversarial trap leakage unconditionally (never gated on `not pred_abstained`),
    treats empty output explicitly as `empty_output=True` rather than abstention, and withholds
    abstention credit whenever an answer both refuses AND asserts the trap answer.
    """
    abstain_source = pred if raw_pred is None else raw_pred
    empty_output = not bool(str(abstain_source or "").strip())
    pred_abstained = (not empty_output) and is_abstention_prediction(abstain_source)
    p_norm = normalize_qa_text(pred)
    raw_norm = normalize_qa_text(abstain_source)
    answer_word_tokens = len(p_norm.split()) if p_norm else 0
    answer_raw_words = len(str(pred or "").split())
    answer_chars = len(str(pred or ""))

    if is_abstention_item:
        trap_norm = normalize_qa_text(adversarial_answer) if adversarial_answer else ""
        trap_pat = rf"(?:^|\s){re.escape(trap_norm)}(?:\s|$)" if trap_norm else ""
        trap_leaked = bool(
            trap_pat and (re.search(trap_pat, p_norm) or re.search(trap_pat, raw_norm))
        )
        correct = 1.0 if (pred_abstained and not trap_leaked and not empty_output) else 0.0
        return {
            "is_abstention": True,
            "empty_output": bool(empty_output),
            "pred_abstained": bool(pred_abstained),
            "trap_leaked": bool(trap_leaked),
            "abstain_recall": float(correct),
            "false_abstain": None,
            "abstain_correct": float(correct),
            "ans_f1": None,
            "em": None,
            "contains_gold": None,
            "pre_span_words": None,
            "post_span_words": None,
            "answer_word_tokens": answer_word_tokens,
            "answer_raw_words": answer_raw_words,
            "answer_chars": answer_chars,
        }

    cands = [str(a).strip() for a in (gold_aliases or ()) if str(a).strip()]
    if not cands and str(gold_answer or "").strip():
        cands = [str(gold_answer).strip()]
    best_f1 = 0.0
    best_em = 0.0
    best_contains = 0.0
    best_pre_span_words: Optional[int] = None
    best_post_span_words: Optional[int] = None
    for cand in cands:
        g_norm = normalize_qa_text(cand)
        f1_c = token_f1(pred, cand)
        em_c = 1.0 if (g_norm and p_norm == g_norm) else 0.0
        m_cont = (
            re.search(rf"(?:^|\s)({re.escape(g_norm)})(?:\s|$)", p_norm)
            if g_norm
            else None
        )
        cont_c = 1.0 if m_cont is not None else 0.0
        if m_cont is not None:
            pre_w = len(p_norm[: m_cont.start(1)].split())
            post_w = len(p_norm[m_cont.end(1) :].split())
            if best_pre_span_words is None or (pre_w + post_w) < (
                best_pre_span_words + (best_post_span_words or 0)
            ):
                best_pre_span_words = pre_w
                best_post_span_words = post_w
        if f1_c > best_f1:
            best_f1 = f1_c
        if em_c > best_em:
            best_em = em_c
        if cont_c > best_contains:
            best_contains = cont_c

    return {
        "is_abstention": False,
        "empty_output": bool(empty_output),
        "pred_abstained": bool(pred_abstained),
        "trap_leaked": False,
        "abstain_recall": None,
        "false_abstain": 1.0 if pred_abstained else 0.0,
        "abstain_correct": 0.0 if (pred_abstained or empty_output) else 1.0,
        "ans_f1": round(float(best_f1), 6),
        "em": float(best_em),
        "contains_gold": float(best_contains),
        "pre_span_words": best_pre_span_words,
        "post_span_words": best_post_span_words,
        "answer_word_tokens": answer_word_tokens,
        "answer_raw_words": answer_raw_words,
        "answer_chars": answer_chars,
    }


def compute_clustered_paired_bootstrap(
    rows: Sequence[Dict[str, Any]],
    arm_a: str,
    arm_b: str,
    metric: str,
    *,
    n_boot: int = 10000,
    seed: int = 42,
    filter_abstention: Optional[bool] = None,
) -> Dict[str, Any]:
    """Conversation-clustered paired bootstrap (P1-13) when rows share `sample_id` (e.g. LoCoMo).

    Falls back to question-stratified paired bootstrap when rows have no shared `sample_id`
    clusters, reporting both `n_paired` (questions) and `n_clusters` (independent units).
    """
    filtered: List[Tuple[str, float, float]] = []
    has_sample_ids = False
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
        sid = str(r.get("sample_id") or (r.get("metadata") or {}).get("sample_id") or "").strip()
        if sid:
            has_sample_ids = True
            cid = sid
        else:
            cid = str(r.get("question_id") or "")
        filtered.append((cid, float(va_raw), float(vb_raw)))

    n_total = len(filtered)
    clusters_map: Dict[str, List[Tuple[float, float]]] = collections.defaultdict(list)
    for cid, va, vb in filtered:
        clusters_map[cid].append((va, vb))
    n_clusters = len(clusters_map)

    if not has_sample_ids or n_clusters == n_total:
        res = compute_stratified_paired_bootstrap(
            rows, arm_a, arm_b, metric, n_boot=n_boot, seed=seed, filter_abstention=filter_abstention
        )
        return {**res, "n_clusters": n_total, "clustering_unit": "question_id"}

    p_res = 2.0 / float(int(n_boot) + 1)
    if n_total == 0:
        return {
            "n_paired": 0,
            "n_clusters": 0,
            "clustering_unit": "sample_id",
            "mean_a": 0.0,
            "mean_b": 0.0,
            "delta": 0.0,
            "ci95": [0.0, 0.0],
            "ci95_raw": [0.0, 0.0],
            "p_two_sided": 1.0,
            "p_two_sided_raw": 1.0,
            "p_resolution": p_res,
        }

    cluster_list = [clusters_map[k] for k in sorted(clusters_map.keys())]
    mean_a = sum(va for _, va, _ in filtered) / float(n_total)
    mean_b = sum(vb for _, _, vb in filtered) / float(n_total)
    obs_delta = mean_a - mean_b

    # P1-3: A single conversation cluster (`n_clusters < 2`) has zero between-cluster degrees
    # of freedom; never emit a degenerate zero-width CI or significant p=2/(B+1)!
    if n_clusters < 2:
        return {
            "n_paired": n_total,
            "n_clusters": n_clusters,
            "clustering_unit": "sample_id",
            "insufficient_clusters": True,
            "mean_a": round(mean_a, 4),
            "mean_b": round(mean_b, 4),
            "delta": round(obs_delta, 4),
            "ci95": [-1.0, 1.0],
            "ci95_raw": [-1.0, 1.0],
            "p_two_sided": 1.0,
            "p_two_sided_raw": 1.0,
            "p_resolution": 1.0,
        }

    rng = random.Random(int(seed))
    deltas: List[float] = []
    n_ge_zero = 0
    n_le_zero = 0
    nb = int(n_boot)
    k_c = len(cluster_list)
    for _ in range(nb):
        diff_sum = 0.0
        cnt = 0
        for _i in range(k_c):
            cl = cluster_list[rng.randrange(k_c)]
            for va, vb in cl:
                diff_sum += va - vb
            cnt += len(cl)
        d = diff_sum / float(max(1, cnt))
        deltas.append(d)
        if d >= 0.0:
            n_ge_zero += 1
        if d <= 0.0:
            n_le_zero += 1

    deltas.sort()
    lo = deltas[int(0.025 * nb)]
    hi = deltas[min(nb - 1, int(0.975 * nb))]
    p_two = min(1.0, 2.0 * (min(n_ge_zero, n_le_zero) + 1.0) / float(nb + 1))
    return {
        "n_paired": n_total,
        "n_clusters": n_clusters,
        "clustering_unit": "sample_id",
        "mean_a": round(mean_a, 4),
        "mean_b": round(mean_b, 4),
        "delta": round(obs_delta, 4),
        "ci95": [round(lo, 4), round(hi, 4)],
        "ci95_raw": [float(lo), float(hi)],
        "p_two_sided": round(p_two, 6),
        "p_two_sided_raw": float(p_two),
        "p_resolution": p_res,
    }


def _row_identity_fingerprints(r: Mapping[str, Any]) -> Dict[str, str]:
    q_s = str(r.get("question") or "").strip()
    g_s = str(r.get("gold_answer") or "").strip()
    q_sha = str(r.get("question_sha256") or (hashlib.sha256(q_s.encode("utf-8")).hexdigest() if q_s else ""))
    g_sha = str(r.get("gold_sha256") or (hashlib.sha256(g_s.encode("utf-8")).hexdigest() if g_s else ""))
    d_sha = str(r.get("packed_doc_sha256") or "")
    return {"question_sha256": q_sha, "gold_sha256": g_sha, "packed_doc_sha256": d_sha}


def _paired_binary_mcnemar(
    rows: Sequence[Dict[str, Any]],
    arm_a: str,
    arm_b: str,
    metric: str,
    *,
    filter_abstention: Optional[bool] = None,
) -> Dict[str, Any]:
    b_wins = 0
    c_losses = 0
    for r in rows:
        is_abs = bool(r.get("is_abstention", False))
        if filter_abstention is not None and is_abs != bool(filter_abstention):
            continue
        arms = r.get("arms") or {}
        if arm_a not in arms or arm_b not in arms:
            continue
        va = arms[arm_a]["score"].get(metric)
        vb = arms[arm_b]["score"].get(metric)
        if va is None or vb is None:
            continue
        ba = float(va) >= 0.5
        bb = float(vb) >= 0.5
        if ba and not bb:
            b_wins += 1
        elif bb and not ba:
            c_losses += 1
    return {
        "mcnemar_b_a_wins": b_wins,
        "mcnemar_c_b_wins": c_losses,
        "mcnemar_p_exact": compute_mcnemar_exact_p(b_wins, c_losses),
    }


def summarize_external_traces(
    rows: Sequence[Dict[str, Any]],
    arms: Sequence[str],
    *,
    n_boot: int = 10000,
    seed: int = 42,
    strict_promotion: bool = False,
    total_manifest_items: Optional[int] = None,
    startup_equiv_passed: Optional[bool] = None,
    min_nonempty_evidence_rate: float = 0.80,
) -> Dict[str, Any]:
    """Summarize external benchmark traces with duplicate rejection, cluster-aware bootstrap,
    Cat-5 adversarial trap gating, and fail-closed strict promotion (`P1-10..P1-13`).
    """
    # P1-11: Reject duplicate canonical question_ids before computing ANY summary or promotion gate!
    seen_qids: Set[str] = set()
    for r in rows:
        qid = str(r.get("question_id") or "").strip()
        if not qid:
            raise ValueError("External trace row missing non-empty question_id")
        if qid in seen_qids:
            raise ValueError(f"Duplicate question_id={qid!r} detected in external trace rows")
        seen_qids.add(qid)

    n = len(rows)
    non_abs_all = [r for r in rows if not r.get("is_abstention")]
    ret_gold_rows = [r for r in non_abs_all if r.get("has_gold_context_labels")]
    ret_hits = sum(1 for r in ret_gold_rows if r.get("retrieval_gold_hit"))
    nonempty_ev_rows = [
        r
        for r in rows
        if (not bool(r.get("empty_retrieval", False)))
        and (int(r.get("doc_tokens") or 0) > 0 if "doc_tokens" in r else True)
    ]
    nonempty_ev_rate = (len(nonempty_ev_rows) / float(n)) if n > 0 else 0.0
    sample_ids_present = {
        str(r.get("sample_id") or (r.get("metadata") or {}).get("sample_id") or "").strip()
        for r in rows
    }
    sample_ids_present.discard("")
    qtypes = sorted({str(r.get("question_type") or "unknown") for r in rows})

    arms_out: Dict[str, Any] = {}
    for arm in arms:
        arows = [r for r in rows if arm in (r.get("arms") or {})]
        m = len(arows)
        if m == 0:
            continue
        non_abs = [r for r in arows if not r.get("is_abstention")]
        abs_rows = [r for r in arows if r.get("is_abstention")]

        abstain_tp = sum(1 for r in abs_rows if float(r["arms"][arm]["score"].get("abstain_recall") or 0.0) >= 0.5)
        abstain_fn = len(abs_rows) - abstain_tp
        abstain_fp = sum(1 for r in non_abs if bool(r["arms"][arm]["score"].get("pred_abstained")))
        abstain_tn = len(non_abs) - abstain_fp
        trap_leak_count = sum(1 for r in abs_rows if bool(r["arms"][arm]["score"].get("trap_leaked")))
        trap_leak_rate = (round(trap_leak_count / float(len(abs_rows)), 4) if abs_rows else 0.0)
        empty_output_count = sum(1 for r in arows if bool(r["arms"][arm]["score"].get("empty_output")))
        abs_rec = round(abstain_tp / float(len(abs_rows)), 4) if abs_rows else None
        abs_prec = (
            round(abstain_tp / float(abstain_tp + abstain_fp), 4)
            if (abstain_tp + abstain_fp) > 0
            else (0.0 if abs_rows else None)
        )
        abs_f1 = (
            round((2.0 * abs_prec * abs_rec) / (abs_prec + abs_rec), 4)
            if (abs_prec is not None and abs_rec is not None and (abs_prec + abs_rec) > 0.0)
            else (0.0 if abs_rows else None)
        )
        fa_rate = round(abstain_fp / float(len(non_abs)), 4) if non_abs else None

        avg_words = round(
            sum(int(r["arms"][arm]["score"].get("answer_raw_words", 0)) for r in arows) / float(m), 2
        )
        avg_chars = round(
            sum(int(r["arms"][arm]["score"].get("answer_chars", 0)) for r in arows) / float(m), 2
        )
        mean_kv_ms = round(sum(float(r["arms"][arm].get("kv_build_ms", 0.0) or 0.0) for r in arows) / float(m), 2)
        mean_dec_ms = round(sum(float(r["arms"][arm].get("decode_ms", 0.0) or 0.0) for r in arows) / float(m), 2)
        mean_cold_ms = round(
            sum(float(r["arms"][arm].get("total_cold_ms", 0.0) or 0.0) for r in arows) / float(m), 2
        )

        def _span_boundary_stats(subset_na: Sequence[Dict[str, Any]]) -> Tuple[Optional[float], Optional[float], Optional[float]]:
            hit_rows = [
                r for r in subset_na if float(r["arms"][arm]["score"].get("contains_gold") or 0.0) > 0.0
            ]
            if not hit_rows:
                return None, None, None
            p_em_hit = round(
                sum(float(r["arms"][arm]["score"]["em"]) for r in hit_rows) / float(len(hit_rows)),
                4,
            )
            pre_vals: List[float] = []
            post_vals: List[float] = []
            for r in hit_rows:
                sc_r = r["arms"][arm]["score"]
                pre_v = sc_r.get("pre_span_words")
                post_v = sc_r.get("post_span_words")
                if pre_v is None or post_v is None:
                    re_sc = score_external_prediction(
                        str(r["arms"][arm].get("pred") or ""),
                        str(r.get("gold_answer") or ""),
                        gold_aliases=r.get("gold_aliases"),
                        is_abstention_item=False,
                    )
                    pre_v = re_sc.get("pre_span_words")
                    post_v = re_sc.get("post_span_words")
                if pre_v is not None:
                    pre_vals.append(float(pre_v))
                if post_v is not None:
                    post_vals.append(float(post_v))
            mean_pre = round(sum(pre_vals) / float(len(pre_vals)), 2) if pre_vals else None
            mean_post = round(sum(post_vals) / float(len(post_vals)), 2) if post_vals else None
            return p_em_hit, mean_pre, mean_post

        by_qt: Dict[str, Any] = {}
        for qt in qtypes:
            sub = [r for r in arows if str(r.get("question_type") or "unknown") == qt]
            if not sub:
                continue
            sub_na = [r for r in sub if not r.get("is_abstention")]
            sub_ab = [r for r in sub if r.get("is_abstention")]
            qt_pem, qt_pre, qt_post = _span_boundary_stats(sub_na)
            by_qt[qt] = {
                "n": len(sub),
                "non_abs_ans_f1": round(
                    sum(float(r["arms"][arm]["score"]["ans_f1"]) for r in sub_na) / float(len(sub_na)), 4
                ) if sub_na else None,
                "non_abs_em": round(
                    sum(float(r["arms"][arm]["score"]["em"]) for r in sub_na) / float(len(sub_na)), 4
                ) if sub_na else None,
                "non_abs_contains_gold": round(
                    sum(float(r["arms"][arm]["score"]["contains_gold"]) for r in sub_na) / float(len(sub_na)), 4
                ) if sub_na else None,
                "p_em_given_contains_gold": qt_pem,
                "mean_pre_span_words": qt_pre,
                "mean_post_span_words": qt_post,
                "abstain_recall": round(
                    sum(float(r["arms"][arm]["score"]["abstain_recall"]) for r in sub_ab) / float(len(sub_ab)), 4
                ) if sub_ab else None,
                "trap_leak_count": sum(1 for r in sub_ab if bool(r["arms"][arm]["score"].get("trap_leaked"))) if sub_ab else 0,
            }

        arm_p_em_hit, arm_mean_pre, arm_mean_post = _span_boundary_stats(non_abs)
        arms_out[arm] = {
            "n": m,
            "non_abs_n": len(non_abs),
            "non_abs_ans_f1": round(
                sum(float(r["arms"][arm]["score"]["ans_f1"]) for r in non_abs) / float(len(non_abs)), 4
            ) if non_abs else None,
            "non_abs_em": round(
                sum(float(r["arms"][arm]["score"]["em"]) for r in non_abs) / float(len(non_abs)), 4
            ) if non_abs else None,
            "non_abs_contains_gold": round(
                sum(float(r["arms"][arm]["score"]["contains_gold"]) for r in non_abs) / float(len(non_abs)), 4
            ) if non_abs else None,
            "p_em_given_contains_gold": arm_p_em_hit,
            "mean_pre_span_words": arm_mean_pre,
            "mean_post_span_words": arm_mean_post,
            "abs_only_n": len(abs_rows),
            "abstain_recall": abs_rec,
            "abstain_precision": abs_prec,
            "abstain_f1": abs_f1,
            "trap_leak_count": trap_leak_count,
            "trap_leak_rate": trap_leak_rate,
            "empty_output_count": empty_output_count,
            "false_abstention_rate": fa_rate,
            "abstain_tp": abstain_tp,
            "abstain_fp": abstain_fp,
            "abstain_fn": abstain_fn,
            "abstain_tn": abstain_tn,
            "avg_answer_words": avg_words,
            "avg_answer_tokens": avg_words,
            "avg_answer_chars": avg_chars,
            "mean_kv_build_ms": mean_kv_ms,
            "mean_warm_decode_ms": mean_dec_ms,
            "mean_total_cold_ms": mean_cold_ms,
            "by_question_type": by_qt,
        }

    rag_words = (arms_out.get("prompt_text_rag") or {}).get("avg_answer_words")
    if rag_words and float(rag_words) > 0.0:
        for arm, rec in arms_out.items():
            rec["length_ratio_vs_rag"] = round(float(rec["avg_answer_words"]) / float(rag_words), 4)

    paired_vs_rag: Dict[str, Any] = {}
    if "prompt_text_rag" in arms_out and n >= 2:
        for arm in arms:
            if arm == "prompt_text_rag" or arm not in arms_out:
                continue
            paired_vs_rag[arm] = {
                "non_abs_ans_f1": compute_clustered_paired_bootstrap(
                    rows, arm, "prompt_text_rag", "ans_f1", n_boot=n_boot, seed=seed, filter_abstention=False
                ),
                "non_abs_contains_gold": {
                    **compute_clustered_paired_bootstrap(
                        rows, arm, "prompt_text_rag", "contains_gold", n_boot=n_boot, seed=seed, filter_abstention=False
                    ),
                    **_paired_binary_mcnemar(
                        rows, arm, "prompt_text_rag", "contains_gold", filter_abstention=False
                    ),
                },
                "non_abs_em": {
                    **compute_clustered_paired_bootstrap(
                        rows, arm, "prompt_text_rag", "em", n_boot=n_boot, seed=seed, filter_abstention=False
                    ),
                    **_paired_binary_mcnemar(rows, arm, "prompt_text_rag", "em", filter_abstention=False),
                },
                "false_abstain": compute_clustered_paired_bootstrap(
                    rows, arm, "prompt_text_rag", "false_abstain", n_boot=n_boot, seed=seed, filter_abstention=False
                ),
                "abstain_recall": {
                    **compute_clustered_paired_bootstrap(
                        rows, arm, "prompt_text_rag", "abstain_recall", n_boot=n_boot, seed=seed, filter_abstention=True
                    ),
                    **_paired_binary_mcnemar(
                        rows, arm, "prompt_text_rag", "abstain_recall", filter_abstention=True
                    ),
                },
            }

    out: Dict[str, Any] = {
        "n_evaluated": n,
        "n_non_abstention": len(non_abs_all),
        "n_conversations": len(sample_ids_present) if sample_ids_present else None,
        "nonempty_evidence_rate": round(nonempty_ev_rate, 4),
        "retrieval_gold_hit_rate": (
            round(ret_hits / float(len(ret_gold_rows)), 4) if ret_gold_rows else None
        ),
        "arms": arms_out,
        "paired_bootstrap_vs_rag": paired_vs_rag,
    }

    if strict_promotion:
        verdicts: Dict[str, Any] = {}
        mem_off_f1 = (arms_out.get("mem_off") or {}).get("non_abs_ans_f1")
        cohort_complete = total_manifest_items is None or n == int(total_manifest_items)
        evidence_ok = nonempty_ev_rate >= float(min_nonempty_evidence_rate)
        # P1-2: Unverified (`None`) or explicitly skipped (`False`) startup equivalence MUST NOT
        # pass strict promotion!
        equiv_status: Any = "unavailable" if startup_equiv_passed is None else bool(startup_equiv_passed)
        equiv_ok = startup_equiv_passed is True
        for cand in ("mongrel_kv_l23q8_restq4", "mongrel_kv_bf16"):
            if cand not in paired_vs_rag:
                continue
            pv = paired_vs_rag[cand]
            f1_b = pv["non_abs_ans_f1"]
            f1_ci = f1_b.get("ci95_raw", f1_b["ci95"])
            hit_ci = pv["non_abs_contains_gold"].get("ci95_raw", pv["non_abs_contains_gold"]["ci95"])
            fa_ci = pv["false_abstain"].get("ci95_raw", pv["false_abstain"]["ci95"])
            f1_ci_lo = float(f1_ci[0])
            hit_ci_lo = float(hit_ci[0])
            fa_ci_hi = float(fa_ci[1])
            n_ok = int(f1_b["n_paired"]) >= 200
            n_clusters = int(f1_b.get("n_clusters", f1_b["n_paired"]))
            is_clustered = str(f1_b.get("clustering_unit") or "") == "sample_id"
            # P1-3: Require >= 5 independent conversations for clustered cohorts (and >= 2 always).
            min_clusters_req = 5 if is_clustered else 2
            clusters_ok = (n_clusters >= min_clusters_req) and not bool(f1_b.get("insufficient_clusters", False))
            # P1-12: Require mem_off control for causal qualification (absent => unavailable / False!).
            if mem_off_f1 is None or arms_out[cand]["non_abs_ans_f1"] is None:
                causal_ok: Optional[bool] = None
            else:
                causal_ok = float(arms_out[cand]["non_abs_ans_f1"]) > float(mem_off_f1) + 0.05
            # P1-10: Gate LoCoMo Cat-5 / abstention trap leakage when abstention items are present.
            has_abs_cat = int(arms_out[cand]["abs_only_n"]) > 0
            cat5_trap_ok = (int(arms_out[cand]["trap_leak_count"]) == 0) if has_abs_cat else True
            cat5_recall_ok = (
                (arms_out[cand]["abstain_recall"] is not None and float(arms_out[cand]["abstain_recall"]) >= 0.80)
                if has_abs_cat
                else True
            )
            passed = bool(
                n_ok
                and clusters_ok
                and cohort_complete
                and evidence_ok
                and equiv_ok
                and f1_ci_lo >= -0.02
                and hit_ci_lo >= -0.02
                and fa_ci_hi <= 0.02
                and (causal_ok is True)
                and cat5_trap_ok
                and cat5_recall_ok
            )
            verdicts[cand] = {
                "passed_strict_promotion": passed,
                "n_paired": int(f1_b["n_paired"]),
                "n_clusters": n_clusters,
                "checks": {
                    "n_ge_200": n_ok,
                    "sufficient_clusters": clusters_ok,
                    "cohort_complete": cohort_complete,
                    "nonempty_evidence_rate_ok": evidence_ok,
                    "startup_equiv_gate_ok": equiv_status,
                    "ans_f1_ci95_lo_ge_neg_0_02": f1_ci_lo >= -0.02,
                    "contains_gold_ci95_lo_ge_neg_0_02": hit_ci_lo >= -0.02,
                    "false_abstain_ci95_hi_le_0_02": fa_ci_hi <= 0.02,
                    "causal_lift_over_mem_off": "unavailable" if causal_ok is None else causal_ok,
                    "adversarial_trap_zero_leaks": cat5_trap_ok,
                    "abstention_recall_ge_0_80": cat5_recall_ok,
                },
            }
        out["strict_promotion"] = verdicts
    return out


def compare_external_traces(
    traces_a_path: Path,
    arm_a: str,
    traces_b_path: Path,
    arm_b: str,
    *,
    n_boot: int = 10000,
    seed: int = 42,
) -> Dict[str, Any]:
    """Cross-adapter paired cluster/stratified 10k bootstrap + McNemar over two external trace JSONLs.

    P1-11: Fails closed on duplicate QIDs or mismatched question/gold/packed-evidence fingerprints.
    """
    def _load(p: Path) -> Dict[str, Dict[str, Any]]:
        res: Dict[str, Dict[str, Any]] = {}
        for ln in p.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            r = json.loads(ln)
            qid = str(r["question_id"])
            if qid in res:
                raise ValueError(f"Duplicate question_id={qid!r} in {p}")
            res[qid] = r
        return res

    ma = _load(traces_a_path)
    mb = _load(traces_b_path)
    common = sorted(set(ma.keys()) & set(mb.keys()))
    merged: List[Dict[str, Any]] = []
    for qid in common:
        ra, rb = ma[qid], mb[qid]
        fpa = _row_identity_fingerprints(ra)
        fpb = _row_identity_fingerprints(rb)
        if fpa["question_sha256"] and fpb["question_sha256"] and fpa["question_sha256"] != fpb["question_sha256"]:
            raise ValueError(f"Mismatched question text on qid={qid!r} between {traces_a_path} and {traces_b_path}")
        if fpa["gold_sha256"] and fpb["gold_sha256"] and fpa["gold_sha256"] != fpb["gold_sha256"]:
            raise ValueError(f"Mismatched gold_answer on qid={qid!r} between {traces_a_path} and {traces_b_path}")
        if fpa["packed_doc_sha256"] and fpb["packed_doc_sha256"] and fpa["packed_doc_sha256"] != fpb["packed_doc_sha256"]:
            raise ValueError(f"Mismatched packed evidence hash on qid={qid!r} between {traces_a_path} and {traces_b_path}")
        if str(ra.get("question_type") or "") != str(rb.get("question_type") or ""):
            raise ValueError(f"Mismatched question_type on qid={qid!r}")
        if bool(ra.get("is_abstention", False)) != bool(rb.get("is_abstention", False)):
            raise ValueError(f"Mismatched is_abstention on qid={qid!r}")

        aa = (ra.get("arms") or {}).get(arm_a)
        ab = (rb.get("arms") or {}).get(arm_b)
        if aa is None or ab is None:
            continue
        merged.append(
            {
                "question_id": qid,
                "sample_id": ra.get("sample_id") or rb.get("sample_id"),
                "question_type": ra.get("question_type", "unknown"),
                "is_abstention": bool(ra.get("is_abstention", False)),
                "arms": {"__a__": aa, "__b__": ab},
            }
        )
    return {
        "traces_a": str(traces_a_path),
        "arm_a": arm_a,
        "traces_b": str(traces_b_path),
        "arm_b": arm_b,
        "n_paired": len(merged),
        "non_abs_ans_f1": compute_clustered_paired_bootstrap(
            merged, "__a__", "__b__", "ans_f1", n_boot=n_boot, seed=seed, filter_abstention=False
        ),
        "non_abs_contains_gold": {
            **compute_clustered_paired_bootstrap(
                merged, "__a__", "__b__", "contains_gold", n_boot=n_boot, seed=seed, filter_abstention=False
            ),
            **_paired_binary_mcnemar(merged, "__a__", "__b__", "contains_gold", filter_abstention=False),
        },
        "non_abs_em": {
            **compute_clustered_paired_bootstrap(
                merged, "__a__", "__b__", "em", n_boot=n_boot, seed=seed, filter_abstention=False
            ),
            **_paired_binary_mcnemar(merged, "__a__", "__b__", "em", filter_abstention=False),
        },
        "false_abstain": compute_clustered_paired_bootstrap(
            merged, "__a__", "__b__", "false_abstain", n_boot=n_boot, seed=seed, filter_abstention=False
        ),
        "abstain_recall": {
            **compute_clustered_paired_bootstrap(
                merged, "__a__", "__b__", "abstain_recall", n_boot=n_boot, seed=seed, filter_abstention=True
            ),
            **_paired_binary_mcnemar(merged, "__a__", "__b__", "abstain_recall", filter_abstention=True),
        },
    }


def _parse_external_arms(raw: str) -> List[str]:
    arms = [a.strip() for a in str(raw or "").split(",") if a.strip()]
    if not arms:
        raise ValueError("--arms must specify at least one arm")
    bad = [a for a in arms if a not in VALID_EXTERNAL_ARMS]
    if bad:
        raise ValueError(f"Unsupported arms {bad}; expected subset of {list(VALID_EXTERNAL_ARMS)}")
    return list(dict.fromkeys(arms))


def run_external_eval(args: argparse.Namespace) -> Dict[str, Any]:
    if not args.manifest:
        raise ValueError("--manifest is required for --eval mode")
    if not args.output_dir:
        raise ValueError("--output-dir is required for --eval mode")

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from approach2_p57_dual_channel import (
        _generate_with_scope_kv,
        _pack_evidence_hits_within_budget,
        build_paired_chat_token_ids,
        constrain_and_normalize_citations,
    )
    from approach2_p58_mongrel_kv import (
        SCOPE_LAYERS,
        MongrelKvController,
        extract_doc_kv_pages_from_ids,
        greedy_generate_with_mongrel_kv,
        verify_startup_concat_kv_equivalence,
    )

    manifest_path = Path(args.manifest)
    if not manifest_path.is_file():
        raise FileNotFoundError(f"--manifest not found: {manifest_path}")
    manifest_bytes = manifest_path.read_bytes()
    manifest_sha = hashlib.sha256(manifest_bytes).hexdigest()
    items = [json.loads(ln) for ln in manifest_bytes.decode("utf-8").splitlines() if ln.strip()]
    if int(args.max_examples) > 0:
        items = items[: int(args.max_examples)]

    # P1-11: Fail closed on duplicate question_ids in the manifest before evaluation!
    seen_manifest_qids: Set[str] = set()
    for it in items:
        mqid = str(it.get("question_id") or "").strip()
        if not mqid:
            raise ValueError("Manifest row missing non-empty question_id")
        if mqid in seen_manifest_qids:
            raise ValueError(f"Duplicate question_id={mqid!r} in manifest {manifest_path}")
        seen_manifest_qids.add(mqid)
    if int(args.max_doc_tokens) <= 0 or int(args.max_new_tokens) <= 0 or int(args.top_k) <= 0:
        raise ValueError("--max-doc-tokens, --max-new-tokens, and --top-k must all be > 0")

    arms = _parse_external_arms(args.arms)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    trace_path = out_dir / "external_suite_traces.jsonl"
    report_path = out_dir / "external_suite_report.json"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if (args.bf16 and device.type == "cuda") else torch.float32
    adapter_sha: Optional[str] = None
    if args.adapter_path:
        st = Path(args.adapter_path) / "adapter_model.safetensors"
        if st.is_file():
            adapter_sha = hashlib.sha256(st.read_bytes()).hexdigest()

    retriever_sha = compute_retriever_fingerprint(args.retriever_dir) if args.retriever_dir else None
    run_cfg = {
        "manifest_sha256": manifest_sha,
        "n_items": len(items),
        "model": str(args.model),
        "adapter_sha256": adapter_sha,
        "adapter_scale": round(float(args.adapter_scale), 6),
        "scope": str(args.scope),
        "pack_order": str(args.pack_order),
        "top_k": int(args.top_k),
        "max_doc_tokens": int(args.max_doc_tokens),
        "max_new_tokens": int(args.max_new_tokens),
        "retriever_sha256": retriever_sha,
        "dtype": str(dtype),
        "seed": int(args.seed),
    }
    run_cfg_sha = compute_run_config_sha256(run_cfg)

    done_by_qid: Dict[str, Dict[str, Any]] = {}
    if not args.no_resume and trace_path.is_file():
        for ln in trace_path.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            r = json.loads(ln)
            if r.get("run_config_sha256") != run_cfg_sha:
                raise RuntimeError(
                    f"Refusing to resume incompatible trace file {trace_path}: "
                    f"row sha={r.get('run_config_sha256')!r} != current {run_cfg_sha!r}"
                )
            done_by_qid[str(r["question_id"])] = r
    elif args.no_resume and trace_path.is_file():
        trace_path.unlink()

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if args.adapter_path:
        from task_arithmetic_global_merge import verify_adapter_base_compatibility

        verify_adapter_base_compatibility(
            args.model,
            Path(args.adapter_path),
            allow_mismatched_base=bool(getattr(args, "allow_mismatched_base", False)),
        )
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
    import transformers.models.gemma4.modeling_gemma4 as g4_mod

    controller = MongrelKvController(
        layers=text_model.layers,
        apply_rotary_fn=g4_mod.apply_rotary_pos_emb,
        attention_fn=g4_mod.eager_attention_forward,
    )
    controller.install()

    # P1-12 / P1-2: Mandatory startup `full_0_23` long-context + 8-step cached-decode equivalence gate
    # before running any MongrelKV arm. Explicitly marks `startup_equiv_passed = False` when skipped
    # so `--skip-startup-equiv-gate` can NEVER pass `--strict-promotion`!
    startup_equiv_report: Optional[Dict[str, Any]] = None
    startup_equiv_passed: Optional[bool] = None
    if any(a.startswith("mongrel_kv_") for a in arms):
        if bool(getattr(args, "skip_startup_equiv_gate", False)):
            startup_equiv_passed = False
        else:
            startup_equiv_report = verify_startup_concat_kv_equivalence(
                base_model,
                controller,
                tokenizer,
                str(device),
                scope_layers=SCOPE_LAYERS["full_0_23"],
                quant_scope_layers=SCOPE_LAYERS["fa_5_11_17_23"],
                quant_layer_bits={5: 4, 11: 4, 17: 4, 23: 8},
                decode_steps=8,
                require_cached_decode=True,
            )
            startup_equiv_passed = True

    dense_embed_fn = (
        build_dense_batch_embedder(args.retriever_dir, device) if args.retriever_dir else None
    )
    primary_scope_layers = SCOPE_LAYERS[str(args.scope)]
    fa4_layers = SCOPE_LAYERS["fa_5_11_17_23"]
    l23q8_map = {23: 8, 5: 4, 11: 4, 17: 4}

    def _sync() -> None:
        if device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.synchronize(device)

    def _ordered_rows() -> List[Dict[str, Any]]:
        return [done_by_qid[str(it["question_id"])] for it in items if str(it["question_id"]) in done_by_qid]

    def _write_report(final: bool) -> Dict[str, Any]:
        ordered = _ordered_rows()
        summary = summarize_external_traces(
            ordered,
            arms,
            n_boot=int(args.n_boot) if final else min(1000, int(args.n_boot)),
            seed=int(args.seed),
            strict_promotion=(bool(args.strict_promotion) and final),
            total_manifest_items=len(items),
            startup_equiv_passed=startup_equiv_passed,
        )
        rep = {
            "benchmark": items[0].get("benchmark", "external") if items else "external",
            "status": "final" if final else "partial",
            "run_config_sha256": run_cfg_sha,
            "run_config": run_cfg,
            "manifest_path": str(manifest_path),
            "manifest_sha256": manifest_sha,
            "startup_equiv_report": startup_equiv_report,
            "arms_requested": list(arms),
            "elapsed_s": round(time.time() - t_start, 1),
            "summary": summary,
        }
        tmp_r = report_path.with_suffix(".json.tmp")
        tmp_r.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
        tmp_r.replace(report_path)
        return rep

    t_start = time.time()
    try:
        for idx, item in enumerate(items):
            qid = str(item["question_id"])
            existing = done_by_qid.get(qid)
            existing_arms = dict((existing or {}).get("arms") or {})
            missing = [a for a in arms if a not in existing_arms]
            if existing is not None and not missing:
                continue

            q_txt = str(item["question"])
            q_type = str(item.get("question_type") or "unknown")
            gold_ans = str(item.get("gold_answer") or "")
            gold_aliases = list(item.get("gold_aliases") or ([gold_ans] if gold_ans else []))
            is_abs = bool(item.get("is_abstention", False))
            adv_ans = str((item.get("metadata") or {}).get("adversarial_answer") or "")
            chunks = list(item.get("chunks") or ())

            hits = retrieve_top_k_bm25_rrf(
                q_txt, chunks, top_k=int(args.top_k), dense_embed_fn=dense_embed_fn
            )
            has_gold_labels = any(bool(c.get("is_gold_context")) for c in chunks)
            ret_gold_hit = any(bool(h.get("is_gold_context")) for h in hits)
            packed = _pack_evidence_hits_within_budget(
                hits,
                tokenizer,
                mode="hybrid",
                query=q_txt,
                max_doc_tokens=int(args.max_doc_tokens),
                use_chat_template=True,
                pack_order=args.pack_order,
            )
            doc_txt = packed["doc_txt"]
            retained_ids = packed["retained_hit_ids"]
            empty_ret = not bool(doc_txt.strip())

            d_ids: List[int] = []
            q_ids: List[int] = []
            d_len = 0
            if not empty_ret:
                d_ids, q_ids = build_paired_chat_token_ids(tokenizer, doc_txt, q_txt)
                d_len = len(d_ids)

            primary_pages = fa4_pages = None
            primary_kv_ms = fa4_kv_ms = 0.0
            if not empty_ret:
                if "mongrel_kv_bf16" in missing:
                    _sync()
                    t0 = time.perf_counter()
                    primary_pages, d_len = extract_doc_kv_pages_from_ids(
                        base_model, controller, d_ids, str(device), primary_scope_layers
                    )
                    _sync()
                    primary_kv_ms = (time.perf_counter() - t0) * 1000.0
                if "mongrel_kv_l23q8_restq4" in missing:
                    if primary_pages is not None and str(args.scope) == "fa_5_11_17_23":
                        fa4_pages, fa4_kv_ms = primary_pages, primary_kv_ms
                    else:
                        _sync()
                        t0 = time.perf_counter()
                        fa4_pages, d_len = extract_doc_kv_pages_from_ids(
                            base_model, controller, d_ids, str(device), fa4_layers
                        )
                        _sync()
                        fa4_kv_ms = (time.perf_counter() - t0) * 1000.0

            arm_results = dict(existing_arms)
            for arm in missing:
                kv_ms = 0.0
                _sync()
                t0 = time.perf_counter()
                if arm == "mem_off" or empty_ret:
                    controller.set_off()
                    _, raw_q = build_paired_chat_token_ids(tokenizer, "", q_txt)
                    p_ids = torch.tensor([raw_q], dtype=torch.long, device=device)
                    pred, _ = greedy_generate_with_mongrel_kv(
                        base_model, tokenizer, p_ids, pos_offset=0, max_new_tokens=int(args.max_new_tokens)
                    )
                elif arm == "prompt_text_rag":
                    controller.set_off()
                    p_ids = torch.tensor([d_ids + q_ids], dtype=torch.long, device=device)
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
                        q_ids=q_ids,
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
                        q_ids=q_ids,
                        scope_layers=fa4_layers,
                        quant_bits=8,
                        layer_bits_override=l23q8_map,
                        device=device,
                        max_new_tokens=int(args.max_new_tokens),
                    )
                else:
                    raise ValueError(f"Unknown arm {arm!r}")

                _sync()
                dec_ms = (time.perf_counter() - t0) * 1000.0
                cite_allowlist = [] if (arm == "mem_off" or empty_ret) else retained_ids
                pred_clean, _ = constrain_and_normalize_citations(pred, cite_allowlist)
                sc = score_external_prediction(
                    pred_clean,
                    gold_ans,
                    gold_aliases=gold_aliases,
                    is_abstention_item=is_abs,
                    raw_pred=pred,
                    adversarial_answer=adv_ans,
                )
                arm_results[arm] = {
                    "pred": pred_clean,
                    "raw_pred": pred,
                    "kv_build_ms": round(kv_ms, 2),
                    "decode_ms": round(dec_ms, 2),
                    "total_cold_ms": round(kv_ms + dec_ms, 2),
                    "score": sc,
                }

            row = {
                "idx": idx,
                "run_config_sha256": run_cfg_sha,
                "benchmark": item.get("benchmark", "external"),
                "question_id": qid,
                "sample_id": item.get("sample_id") or (item.get("metadata") or {}).get("sample_id"),
                "question_type": q_type,
                "question": q_txt,
                "question_sha256": hashlib.sha256(q_txt.encode("utf-8")).hexdigest(),
                "gold_answer": gold_ans,
                "gold_sha256": hashlib.sha256(gold_ans.encode("utf-8")).hexdigest(),
                "packed_doc_sha256": hashlib.sha256(doc_txt.encode("utf-8")).hexdigest(),
                "empty_retrieval": bool(empty_ret),
                "is_abstention": is_abs,
                "doc_tokens": d_len,
                "has_gold_context_labels": has_gold_labels,
                "retrieval_gold_hit": ret_gold_hit,
                "arms": arm_results,
            }
            done_by_qid[qid] = row
            tmp_t = trace_path.with_suffix(".jsonl.tmp")
            with tmp_t.open("w", encoding="utf-8") as tfh:
                for r in _ordered_rows():
                    tfh.write(json.dumps(r, ensure_ascii=False) + "\n")
            tmp_t.replace(trace_path)

            done_n = sum(1 for r in done_by_qid.values() if all(a in (r.get("arms") or {}) for a in arms))
            if args.checkpoint_every > 0 and (done_n % int(args.checkpoint_every) == 0 or done_n == len(items)):
                rep = _write_report(final=(done_n == len(items)))
                print(f"[ext-eval] checkpoint {done_n}/{len(items)} written to {report_path}", flush=True)

        return _write_report(final=True)
    finally:
        controller.uninstall()


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Public external multi-benchmark harness (HotpotQA / 2WikiMultiHopQA / LoCoMo / LongBench)"
    )
    p.add_argument("--build-manifest", action="store_true", default=False, help="Build deterministic seed=42 n=500 manifest")
    p.add_argument("--eval", action="store_true", default=False, help="Run same-span evaluation on --manifest")
    p.add_argument("--benchmark", choices=list(SUPPORTED_BENCHMARKS), default="hotpotqa")
    p.add_argument("--input-path", default="", help="Optional local JSON/JSONL source for --build-manifest")
    p.add_argument("--output-manifest", default="", help="Output JSONL path for --build-manifest")
    p.add_argument("--n-examples", type=int, default=500, help="Stratified subset size for --build-manifest (default 500)")
    p.add_argument("--longbench-subsets", default="hotpotqa,2wikimqa,musique,qasper")
    p.add_argument("--manifest", default="", help="Canonical manifest JSONL path for --eval")
    p.add_argument("--output-dir", default="")
    p.add_argument("--model", default="nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-BF16")
    p.add_argument("--adapter-path", default="")
    p.add_argument("--adapter-scale", type=float, default=1.0)
    p.add_argument("--allow-mismatched-base", action="store_true", default=False, help="Override fail-closed immutable adapter/base V/O fingerprint compatibility check")
    p.add_argument("--retriever-dir", default="")
    p.add_argument("--arms", default=",".join(DEFAULT_EXTERNAL_ARMS))
    p.add_argument("--scope", default="fa_5_11_17_23", choices=["fa_5_11_17_23", "fa_plus_22", "full_0_23"])
    p.add_argument("--pack-order", default="u_shape", choices=["forward", "boundary_last", "u_shape", "auto_syntax"])
    p.add_argument("--top-k", type=int, default=8)
    p.add_argument("--max-doc-tokens", type=int, default=2048)
    p.add_argument("--max-new-tokens", type=int, default=128)
    p.add_argument("--max-examples", type=int, default=0)
    p.add_argument("--checkpoint-every", type=int, default=25)
    p.add_argument("--n-boot", type=int, default=10000)
    p.add_argument("--strict-promotion", action="store_true", default=False)
    p.add_argument("--skip-startup-equiv-gate", action="store_true", default=False, help="Skip full_0_23 startup equivalence check (unit mocks only)")
    p.add_argument("--bf16", action="store_true", default=False)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--no-resume", action="store_true", default=False)
    p.add_argument("--compare-traces-a", default="")
    p.add_argument("--compare-arm-a", default="mongrel_kv_l23q8_restq4")
    p.add_argument("--compare-traces-b", default="")
    p.add_argument("--compare-arm-b", default="prompt_text_rag")
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    if args.compare_traces_a and args.compare_traces_b:
        res = compare_external_traces(
            Path(args.compare_traces_a),
            str(args.compare_arm_a),
            Path(args.compare_traces_b),
            str(args.compare_arm_b),
            n_boot=int(args.n_boot),
            seed=int(args.seed),
        )
        if args.output_dir:
            od = Path(args.output_dir)
            od.mkdir(parents=True, exist_ok=True)
            (od / "cross_adapter_comparison.json").write_text(
                json.dumps(res, indent=2) + "\n", encoding="utf-8"
            )
        print(json.dumps(res, indent=2))
        return 0

    if args.build_manifest:
        if not args.output_manifest:
            raise ValueError("--output-manifest is required with --build-manifest")
        subsets = [s.strip() for s in str(args.longbench_subsets or "").split(",") if s.strip()]
        meta = build_external_manifest(
            args.benchmark,
            Path(args.output_manifest),
            n_examples=int(args.n_examples),
            seed=int(args.seed),
            input_path=Path(args.input_path) if args.input_path else None,
            longbench_subsets=subsets,
        )
        print(json.dumps(meta, indent=2))
        return 0

    if args.eval:
        rep = run_external_eval(args)
        print(json.dumps(rep["summary"], indent=2))
        return 0

    raise ValueError("Specify one of --build-manifest, --eval, or --compare-traces-a/--compare-traces-b")


if __name__ == "__main__":
    raise SystemExit(main())
