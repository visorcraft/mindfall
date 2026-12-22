#!/usr/bin/env python3
"""Mindfall Approach 1 v4 — Online Live-Retriever RPO (Strictly Offline Flat Bank).

Generates live on-policy closed-loop rollouts from `adapter_sft` against a
train-only `FlatFileMemoryBank` encoded with `Mindfall-P2c-768d`, scores
candidates with a deterministic verifiable reward (exact-symbol copying,
grounded citations, lazy-pointer elimination, abstention, action discipline,
temporal `as_of`, query conciseness, and zero memorized `repo`/`prefix`), and
optimizes LoRA with a frozen post-SFT reference adapter + NLL anchor (RPO).

Zero-Python-on-MongrelDB contract: operates strictly on flat JSONL(.gz) / f32 /
safetensors files built from `p2_approach1_sft_v1/train.jsonl.gz` ONLY.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import re
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

try:
    from build_v2_grounded_datasets import encode_texts_p2c
    from build_v4_approach1_datasets import (
        FILE_EXT_SLASH_RE,
        FORBIDDEN_PREFIX_HEADS,
        FORBIDDEN_REPO_NAMES,
        LAZY_POINTER_RE,
        MAX_QUERY_WORDS,
        _extract_verbatim_excerpt,
        _format_query_tag,
        distill_query_body,
        is_grounded_numeric_repo,
    )
    from eval_approach1 import (
        DEFAULT_MINDFALL_SYSTEM_PROMPT,
        DEFAULT_PRIMARY_MODEL,
        FlatFileMemoryBank,
        RepoScopeError,
        _exact_symbol_present,
        _extract_citations_with_offsets,
        build_retriever_embedder,
        compute_exact_symbol_metrics,
        extract_expected_symbols,
        extract_final_answer_text,
        run_closed_loop_single,
    )
    from memory_protocol import (
        MEM_RESULT_FULL_RE,
        MEM_SUPERSEDE_FULL_RE,
        MEM_WRITE_FULL_RE,
        detect_abstention,
        extract_result_memory_ids,
        find_mem_result_char_spans,
        format_mem_result,
        iter_jsonl,
        mask_mem_result_spans_preserve_offsets,
        parse_mem_queries,
        parse_mem_retires,
        parse_mem_supersedes,
        parse_mem_writes,
        read_f32_matrix,
        write_f32_matrix,
    )
    from train_approach1_lora import (
        assert_multimodal_towers_frozen,
        freeze_multimodal_towers,
        render_sft_example,
        tokenize_and_mask_example,
    )
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from build_v2_grounded_datasets import encode_texts_p2c
    from build_v4_approach1_datasets import (
        FILE_EXT_SLASH_RE,
        FORBIDDEN_PREFIX_HEADS,
        FORBIDDEN_REPO_NAMES,
        LAZY_POINTER_RE,
        MAX_QUERY_WORDS,
        _extract_verbatim_excerpt,
        _format_query_tag,
        distill_query_body,
        is_grounded_numeric_repo,
    )
    from eval_approach1 import (
        DEFAULT_MINDFALL_SYSTEM_PROMPT,
        DEFAULT_PRIMARY_MODEL,
        FlatFileMemoryBank,
        RepoScopeError,
        _exact_symbol_present,
        _extract_citations_with_offsets,
        build_retriever_embedder,
        compute_exact_symbol_metrics,
        extract_expected_symbols,
        extract_final_answer_text,
        run_closed_loop_single,
    )
    from memory_protocol import (
        MEM_RESULT_FULL_RE,
        MEM_SUPERSEDE_FULL_RE,
        MEM_WRITE_FULL_RE,
        detect_abstention,
        extract_result_memory_ids,
        find_mem_result_char_spans,
        format_mem_result,
        iter_jsonl,
        mask_mem_result_spans_preserve_offsets,
        parse_mem_queries,
        parse_mem_retires,
        parse_mem_supersedes,
        parse_mem_writes,
        read_f32_matrix,
        write_f32_matrix,
    )
    from train_approach1_lora import (
        assert_multimodal_towers_frozen,
        freeze_multimodal_towers,
        render_sft_example,
        tokenize_and_mask_example,
    )


REWARD_VERSION = "p3.3_symf1_grounded_sup_v2"

_SUPERSEDE_STOP_WORDS = frozenset({
    "the", "and", "for", "with", "from", "that", "this", "was", "are", "not",
    "has", "have", "into", "were", "been", "commit", "updated", "file",
})
_SUPERSEDE_PLACEHOLDERS = frozenset({
    "updated fact", "updated value", "placeholder", "...", "n/a", "todo", "tbd",
})


_SUP_NEG_PREFIX_RE = re.compile(
    r"(?:\b(?:instead\s+of|rather\s+than|not|no\s+longer|was|formerly|deprecated|old\s*(?:=|:)?)\s*|(?<![a-z0-9_])-)$",
    re.IGNORECASE,
)


def _supersede_body_matches(pred_body: str, expected_body: str) -> bool:
    """Verify `<mem_supersede>` body is non-placeholder, preserves exact literals, and matches `expected_body`."""
    pred = (pred_body or "").strip()
    if len(pred) < 3 or pred.lower() in _SUPERSEDE_PLACEHOLDERS:
        return False
    exp = (expected_body or "").strip()
    if not exp:
        return False
    pred_low = pred.lower()
    exp_low = exp.lower()
    # Exact normalized match (stripping trailing sentence punctuation only).
    if pred_low.rstrip(".,;:!") == exp_low.rstrip(".,;:!"):
        return True
    # Every standalone numeric/version/unit literal in `expected_body` must match positively
    # with exact sign, unit, and non-negated context in `pred_body`.
    exp_nums = re.findall(r"(?<![a-z0-9_])-?\d+(?:\.\d+)*(?:[a-z]+)?(?![a-z0-9_])", exp_low)
    for num in exp_nums:
        # Match boundedly and check that the match isn't negated or sign-flipped.
        matches = list(
            re.finditer(rf"(?<![a-z0-9_])(?<!\d\.){re.escape(num)}(?!\.\d)(?![a-z0-9_])", pred_low)
        )
        if not matches:
            return False
        for m in matches:
            prefix = pred_low[max(0, m.start() - 24) : m.start()]
            if not num.startswith("-") and _SUP_NEG_PREFIX_RE.search(prefix):
                return False
    # Every extracted code/identifier symbol in `expected_body` must appear bounded in `pred_body`.
    for sym in extract_expected_symbols(exp):
        sym_low = sym.lower()
        if not re.search(rf"(?<![a-z0-9_]){re.escape(sym_low)}(?![a-z0-9_])", pred_low):
            return False
    tok_re = re.compile(r"[a-z0-9_./:-]{3,}")
    pred_tokens = {
        t.rstrip(".,;:!") for t in tok_re.findall(pred_low) if t.rstrip(".,;:!") and t.rstrip(".,;:!") not in _SUPERSEDE_STOP_WORDS
    }
    exp_tokens = {
        t.rstrip(".,;:!") for t in tok_re.findall(exp_low) if t.rstrip(".,;:!") and t.rstrip(".,;:!") not in _SUPERSEDE_STOP_WORDS
    }
    if not exp_tokens:
        return False
    overlap = len(pred_tokens & exp_tokens)
    return overlap >= max(1, min(3, len(exp_tokens))) and (
        overlap / max(1, min(len(exp_tokens), 6)) >= 0.25
    )


def score_online_rollout(
    prompt_rec: Dict[str, Any],
    trace_text: str,
    retrieved_ids: Optional[Sequence[str]] = None,
    retrieved_texts: Optional[Sequence[str]] = None,
    injection_events: Optional[Sequence[Tuple[int, Sequence[str]]]] = None,
    *,
    strict_numeric_repo: bool = False,
) -> Tuple[float, Dict[str, Any]]:
    """Deterministic verifiable reward for an Approach 1 online rollout."""
    user_q = str(prompt_rec.get("query_text") or "")
    user_low = user_q.lower()
    exp_mode = str(prompt_rec.get("expected_mode") or "hybrid").lower()
    exp_as_of = prompt_rec.get("as_of_ts")
    gold_ids = {str(x) for x in (prompt_rec.get("gold_ids") or [])}
    exp_symbols = set(prompt_rec.get("expected_symbols") or [])
    if not exp_symbols and prompt_rec.get("expected_answer"):
        exp_symbols = extract_expected_symbols(str(prompt_rec["expected_answer"]))
    should_abstain = bool(prompt_rec.get("abstain", False))
    allow_write = bool(prompt_rec.get("allow_write", False))
    exp_sup_ids = {str(x) for x in (prompt_rec.get("expected_supersede_ids") or [])}

    # Build chronological injection events: prefer authoritative runtime injection_events
    # so model-fabricated <mem_result> blocks can NEVER earn grounding rewards!
    events: List[Tuple[int, Set[str]]] = []
    all_injected_ids: Set[str] = set()
    injected_text_parts: List[str] = []
    if injection_events is not None:
        for ev_end, ids in injection_events:
            id_set = {str(x) for x in ids}
            events.append((int(ev_end), id_set))
            all_injected_ids.update(id_set)
    else:
        for m in MEM_RESULT_FULL_RE.finditer(trace_text):
            ids = set(extract_result_memory_ids(m.group(0)))
            events.append((m.end(), ids))
            all_injected_ids.update(ids)
            injected_text_parts.append(m.group(0))
    if retrieved_ids is not None:
        all_injected_ids.update(str(x) for x in retrieved_ids)
    joined_evidence = "\n".join(retrieved_texts) if retrieved_texts is not None else "\n".join(injected_text_parts)

    reward = 0.0
    details: Dict[str, Any] = {}

    # Penalize model-fabricated <mem_result> blocks (including truncated openings)
    # when authoritative injection_events are tracked.
    if injection_events is not None:
        raw_res_count = len(find_mem_result_char_spans(trace_text))
        if raw_res_count > len(injection_events):
            reward -= 3.0
            details["fabricated_mem_result"] = True

    # Parse actions, queries, and abstention strictly from model-generated spans
    # (never from complete, self-closing, or unclosed <mem_result> blocks).
    model_only = mask_mem_result_spans_preserve_offsets(trace_text)

    # 1. Query quality (syntax, conciseness, no memorized repo/prefix, mode & temporal as_of)
    queries = parse_mem_queries(model_only)
    if exp_mode == "none":
        if not queries:
            reward += 1.0
        else:
            reward -= 1.0
    else:
        if not queries:
            reward -= 2.0
            details["missing_query"] = True
        else:
            all_valid = all(q.valid for q in queries)
            if not all_valid:
                reward -= 2.0
                details["invalid_query"] = True
            else:
                reward += 0.5
            if any(len(q.body.split()) > MAX_QUERY_WORDS for q in queries):
                reward -= 2.0
                details["overlong_query"] = True
            leaked_scope = False
            for q in queries:
                if "repo" in q.attrs and not q.attrs["repo"].strip():
                    reward -= 2.0
                    details["invalid_query"] = True
                if q.repo and (
                    q.repo.lower() in FORBIDDEN_REPO_NAMES
                    or q.repo.lower() not in user_low
                    or (strict_numeric_repo and not is_grounded_numeric_repo(q.repo, user_q))
                ):
                    leaked_scope = True
                if q.prefix and (
                    any(q.prefix.lower().startswith(h) for h in FORBIDDEN_PREFIX_HEADS)
                    or FILE_EXT_SLASH_RE.search(q.prefix)
                    or q.prefix.lower() not in user_low
                ):
                    leaked_scope = True
            if leaked_scope:
                reward -= 2.0
                details["leaked_scope"] = True
            if any(q.valid and q.mode == exp_mode for q in queries):
                reward += 0.5
            else:
                details["wrong_mode"] = True
            if exp_as_of is not None:
                matched_as_of = any(
                    q.valid and q.mode == "as_of" and q.as_of and q.as_of.strip() == str(exp_as_of)
                    for q in queries
                )
                if matched_as_of:
                    reward += 1.5
                    details["as_of_exact"] = True
                else:
                    reward -= 1.5
                    details["as_of_exact"] = False

    # 2. Citation grounding (strictly chronological)
    cites_with_off = _extract_citations_with_offsets(trace_text)
    grounded_cites: List[str] = []
    hallucinated_cites: List[str] = []
    for pos, cid in cites_with_off:
        if any(ev_end <= pos and cid in ev_ids for ev_end, ev_ids in events):
            grounded_cites.append(cid)
        else:
            hallucinated_cites.append(cid)

    if hallucinated_cites:
        reward -= 3.0
        details["hallucinated_cites"] = hallucinated_cites

    gold_retrieved = bool(gold_ids & all_injected_ids)
    retrieval_miss = (not should_abstain) and bool(gold_ids) and (not gold_retrieved)
    details["retrieval_miss"] = retrieval_miss

    if not should_abstain and not retrieval_miss:
        if grounded_cites and not hallucinated_cites:
            if not gold_ids or any(c in gold_ids for c in grounded_cites):
                reward += 2.0
                details["grounded_gold_cite"] = True
            else:
                reward += 0.3
        elif gold_ids and not detect_abstention(model_only):
            # Penalize omitting grounded gold citations when evidence was retrieved.
            reward -= 0.5
            details["missing_gold_cite"] = True

    # 3. Answer extraction: exact-symbol F1 (precision + recall) & lazy-pointer check
    answer_prose = extract_final_answer_text(model_only).strip()
    if LAZY_POINTER_RE.search(answer_prose):
        reward -= 2.0
        details["lazy_pointer"] = True

    if not should_abstain and not retrieval_miss and exp_symbols:
        visible_syms = {s for s in exp_symbols if _exact_symbol_present(s, joined_evidence)}
        if visible_syms:
            copy_rec, copy_prec, copy_f1 = compute_exact_symbol_metrics(visible_syms, answer_prose)
            reward += 2.5 * copy_f1
            details["visible_symbol_copy_recall"] = round(copy_rec, 4)
            details["visible_symbol_copy_precision"] = round(copy_prec, 4)
            details["visible_symbol_copy_f1"] = round(copy_f1, 4)

    # 4. Abstention calibration: ONLY reward abstention on genuine gold abstains.
    # On answerable retrieval misses, reward 2-hop refinement instead of abstention.
    pred_abstain = detect_abstention(model_only)
    if should_abstain:
        if pred_abstain and not hallucinated_cites:
            reward += 1.5
            details["abstain_correct"] = True
        else:
            reward -= 2.0
            details["abstain_correct"] = False
    elif retrieval_miss:
        distinct_valid_bodies = {q.body.strip().lower() for q in queries if q.valid and q.body.strip()}
        if len(distinct_valid_bodies) >= 2:
            reward += 0.5
            details["refinement_hop"] = True
    else:
        if pred_abstain:
            reward -= 1.5
            details["false_abstention"] = True

    # 5. Action discipline (<mem_write>, <mem_supersede>, and <mem_retire>)
    writes = parse_mem_writes(model_only)
    supersedes = parse_mem_supersedes(model_only)
    retires = parse_mem_retires(model_only)
    allow_retire = bool(prompt_rec.get("allow_retire", False))
    if writes and not allow_write:
        reward -= 2.5
        details["unsolicited_write"] = True
    if retires and not allow_retire:
        reward -= 2.5
        details["unsolicited_retire"] = True
    if supersedes:
        valid_sup_ids = {s.target_id for s in supersedes if s.valid and s.target_id}
        extra_sup_ids = valid_sup_ids - exp_sup_ids
        exp_sup_body = str(prompt_rec.get("expected_supersede_body") or "")
        exp_sup_bodies = prompt_rec.get("expected_supersede_bodies")
        all_valid = all(s.valid for s in supersedes)
        no_dupes = len(supersedes) == len(valid_sup_ids) == len(exp_sup_ids)
        has_authoritative_retrieval = (injection_events is not None) or (retrieved_ids is not None)
        targets_retrieved = has_authoritative_retrieval and (not retrieval_miss) and exp_sup_ids.issubset(all_injected_ids)
        if isinstance(exp_sup_bodies, dict) and exp_sup_bodies:
            bodies_ok = all(
                _supersede_body_matches(s.body, str(exp_sup_bodies.get(str(s.target_id), "")))
                for s in supersedes
            )
        else:
            bodies_ok = all(_supersede_body_matches(s.body, exp_sup_body) for s in supersedes)
        if not exp_sup_ids:
            reward -= 3.0
            details["unsolicited_supersede"] = True
        elif extra_sup_ids:
            reward -= 2.0
            details["unauthorized_extra_supersede"] = sorted(extra_sup_ids)
        elif all_valid and no_dupes and valid_sup_ids == exp_sup_ids and targets_retrieved and bodies_ok:
            reward += 2.5
            details["valid_supersede"] = True
        else:
            reward -= 1.5
            details["invalid_or_ungrounded_supersede"] = True
    elif exp_sup_ids and not should_abstain and not retrieval_miss:
        reward -= 1.0
        details["missed_supersede"] = True

    return round(reward, 4), details


def build_grounded_reference_tail(
    prompt_rec: Dict[str, Any],
    evidence_block: str,
    retrieved_records: Sequence[Dict[str, Any]],
) -> Optional[str]:
    """Build a deterministic grounded post-`<mem_result>` reference continuation.

    Returns `None` on answerable retrieval misses (never synthesizing a fake
    abstention template when gold evidence simply wasn't retrieved).
    """
    gold_ids = {str(x) for x in (prompt_rec.get("gold_ids") or [])}
    should_abstain = bool(prompt_rec.get("abstain", False))
    exp_sup_ids = {str(x) for x in (prompt_rec.get("expected_supersede_ids") or [])}

    if should_abstain:
        return (
            "I cannot determine the answer from the retrieved memories because no matching evidence was found.\n"
            "<mem_noop/>"
        )

    matching_rec = next(
        (r for r in retrieved_records if str(r.get("id", "")) in gold_ids),
        None,
    )
    if matching_rec is None:
        return None

    gid = str(matching_rec["id"])
    sym_path = str(matching_rec.get("symbol_path") or "")
    content = str(matching_rec.get("content") or "")
    exp_syms = list(prompt_rec.get("expected_symbols") or [])
    target_sym = exp_syms[0] if exp_syms else ""
    excerpt = _extract_verbatim_excerpt(content, target_symbol=target_sym, max_chars=500)
    loc = f" (`{sym_path}`)" if sym_path else ""
    if exp_sup_ids and gid in exp_sup_ids:
        sup_body = str(prompt_rec.get("expected_supersede_body") or "").strip()
        if not sup_body:
            return None
        op = f'<mem_supersede id="{gid}">{sup_body}</mem_supersede>'
    else:
        op = "<mem_noop/>"
    return f"From [mem:{gid}]{loc}:\n```\n{excerpt}\n```\n{op}"


def select_best_pair_from_candidates(
    prompt_rec: Dict[str, Any],
    candidates: Sequence[str],
    retrieved_ids: Optional[Sequence[str]],
    retrieved_texts: Optional[Sequence[str]],
    min_margin: float = 1.0,
    require_identical_evidence: bool = True,
    injection_events: Optional[Sequence[Tuple[int, Sequence[str]]]] = None,
    *,
    strict_numeric_repo: bool = False,
) -> Optional[Dict[str, Any]]:
    """Select the highest-margin (chosen, rejected) pair from scored rollout candidates."""
    scored: List[Tuple[float, str, Dict[str, Any]]] = []
    seen: Set[str] = set()
    for cand in candidates:
        dedup_key = cand.strip()
        if not dedup_key or dedup_key in seen:
            continue
        seen.add(dedup_key)
        r, det = score_online_rollout(
            prompt_rec,
            cand,
            retrieved_ids=retrieved_ids,
            retrieved_texts=retrieved_texts,
            injection_events=injection_events,
            strict_numeric_repo=strict_numeric_repo,
        )
        scored.append((r, dedup_key, det))
    if len(scored) < 2:
        return None
    scored.sort(key=lambda x: x[0], reverse=True)
    best_r, best_txt, best_det = scored[0]
    worst_r, worst_txt, worst_det = scored[-1]
    if best_r - worst_r < min_margin:
        return None
    if strict_numeric_repo and (
        best_det.get("leaked_scope")
        or best_det.get("invalid_query")
        or best_det.get("fabricated_mem_result")
    ):
        return None

    if require_identical_evidence:
        c_blocks = [m.group(0) for m in MEM_RESULT_FULL_RE.finditer(best_txt)]
        r_blocks = [m.group(0) for m in MEM_RESULT_FULL_RE.finditer(worst_txt)]
        if c_blocks != r_blocks:
            return None

    return {
        "id": prompt_rec.get("id"),
        "domain": prompt_rec.get("domain"),
        "pair_type": "answer_extraction" if require_identical_evidence else "query_routing",
        "system": DEFAULT_MINDFALL_SYSTEM_PROMPT,
        "prompt": str(prompt_rec.get("query_text") or ""),
        "chosen": best_txt,
        "rejected": worst_txt,
        "chosen_reward": best_r,
        "rejected_reward": worst_r,
        "reward_margin": round(best_r - worst_r, 4),
        "chosen_details": best_det,
        "rejected_details": worst_det,
    }


def build_type_b_routing_pair(
    prompt_rec: Dict[str, Any],
    ref_full: str,
    ref_hits: Sequence[Dict[str, Any]],
    ref_end: int,
    greedy_trace: str,
    greedy_r: float,
    greedy_det: Dict[str, Any],
    min_margin: float = 1.0,
    *,
    strict_numeric_repo: bool = False,
) -> Optional[Dict[str, Any]]:
    """Build a strictly non-inverted Type B query-routing preference pair.

    Scores `ref_full` against its own authoritative `injection_events`, drops
    answerable reference misses when `gold_ids` exist, and guarantees
    `chosen == ref_full.strip()` (never inverting `greedy_trace` into `chosen`).
    """
    ref_ids = [str(h.get("id", "")) for h in ref_hits]
    ref_texts = [str(h.get("content", "")) for h in ref_hits]
    gold_ids = {str(x) for x in (prompt_rec.get("gold_ids") or [])}
    should_abstain = bool(prompt_rec.get("abstain", False))
    if gold_ids and not should_abstain and not (set(ref_ids) & gold_ids):
        return None

    ref_r, ref_det = score_online_rollout(
        prompt_rec,
        ref_full,
        retrieved_ids=ref_ids,
        retrieved_texts=ref_texts,
        injection_events=[(ref_end, ref_ids)],
        strict_numeric_repo=strict_numeric_repo,
    )
    if strict_numeric_repo and ref_det.get("leaked_scope"):
        return None
    if not (ref_r > greedy_r and (ref_r - greedy_r) >= min_margin):
        return None

    return {
        "id": prompt_rec.get("id"),
        "domain": prompt_rec.get("domain"),
        "pair_type": "query_routing",
        "system": DEFAULT_MINDFALL_SYSTEM_PROMPT,
        "prompt": str(prompt_rec.get("query_text") or ""),
        "chosen": ref_full.strip(),
        "rejected": greedy_trace.strip(),
        "chosen_reward": ref_r,
        "rejected_reward": greedy_r,
        "reward_margin": round(ref_r - greedy_r, 4),
        "chosen_details": ref_det,
        "rejected_details": greedy_det,
    }


def validate_rpo_pairs_integrity(
    pairs: Sequence[Dict[str, Any]],
    *,
    strict_numeric_repo: bool = False,
) -> None:
    """Fail-closed integrity check for reloaded `--pairs-jsonl` preference pairs."""
    for idx, p in enumerate(pairs):
        pid = p.get("id", f"idx_{idx}")
        if "chosen_reward" not in p or p["chosen_reward"] is None:
            raise RuntimeError(f"Invalid RPO pair {pid}: missing chosen_reward")
        if "rejected_reward" not in p or p["rejected_reward"] is None:
            raise RuntimeError(f"Invalid RPO pair {pid}: missing rejected_reward")
        try:
            cr = float(p["chosen_reward"])
            rr = float(p["rejected_reward"])
        except (TypeError, ValueError) as exc:
            raise RuntimeError(f"Invalid RPO pair {pid}: non-numeric reward ({exc})") from exc
        if not (math.isfinite(cr) and math.isfinite(rr)):
            raise RuntimeError(f"Invalid RPO pair {pid}: non-finite reward (chosen={cr}, rejected={rr})")
        if not (cr > rr):
            raise RuntimeError(
                f"Invalid RPO pair {pid}: chosen_reward ({cr}) must exceed rejected_reward ({rr})"
            )
        chosen_model_only = mask_mem_result_spans_preserve_offsets(str(p.get("chosen", "")))
        prompt_text = str(p.get("prompt", ""))
        for q in parse_mem_queries(chosen_model_only):
            if "repo" in q.attrs and not q.attrs["repo"].strip():
                raise RuntimeError(f"Invalid RPO pair {pid}: chosen has empty repo attribute")
            if strict_numeric_repo and q.repo:
                if not prompt_text.strip():
                    raise RuntimeError(
                        f"Invalid RPO pair {pid}: missing prompt grounding for repo={q.repo!r} under --strict-numeric-repo"
                    )
                if not is_grounded_numeric_repo(q.repo, prompt_text):
                    raise RuntimeError(
                        f"Invalid RPO pair {pid}: chosen has non-numeric or ungrounded repo={q.repo!r} under --strict-numeric-repo"
                    )
        if p.get("pair_type") == "query_routing":
            c_det = p.get("chosen_details") or {}
            r_det = p.get("rejected_details") or {}
            if _has_query_routing_defect(c_det):
                raise RuntimeError(f"Inverted Type B RPO pair {pid}: chosen has query defect {c_det}")
            if not _has_query_routing_defect(r_det):
                raise RuntimeError(f"Invalid Type B RPO pair {pid}: rejected lacks query defect {r_det}")


def _has_query_routing_defect(details: Dict[str, Any]) -> bool:
    """Shared predicate for Type B query-routing defects (construction & integrity check)."""
    return bool(
        details.get("invalid_query")
        or details.get("overlong_query")
        or details.get("leaked_scope")
        or (details.get("as_of_exact") is False)
        or details.get("missing_query")
        or details.get("wrong_mode")
    )


def _bank_embedding_fingerprint(
    bank_records: Sequence[Dict[str, Any]], retriever_dir: str
) -> Dict[str, Any]:
    h = hashlib.sha256()
    for r in bank_records:
        h.update(str(r.get("id", "")).encode("utf-8"))
        h.update(b"\x00")
        h.update(str(r.get("symbol_path", "")).encode("utf-8"))
        h.update(b"\x00")
        h.update(str(r.get("content", "")).encode("utf-8"))
        h.update(b"\n")
    return {
        "rows": len(bank_records),
        "retriever_dir": str(Path(retriever_dir).resolve()),
        "bank_sha256": h.hexdigest(),
    }


def _build_reference_query_tag(prompt_rec: Dict[str, Any]) -> str:
    user_q = str(prompt_rec.get("query_text") or "")
    exp_mode = str(prompt_rec.get("expected_mode") or "hybrid").lower()
    attrs: Dict[str, str] = {"mode": exp_mode if exp_mode in {"hybrid", "exact", "as_of"} else "hybrid"}
    if attrs["mode"] == "as_of" and prompt_rec.get("as_of_ts") is not None:
        attrs["as_of"] = str(prompt_rec["as_of_ts"])
    body = distill_query_body(user_q, user_q, max_words=MAX_QUERY_WORDS)
    return _format_query_tag(attrs, body)


def run_online_rpo(args: argparse.Namespace) -> Dict[str, Any]:
    import torch
    import torch.nn.functional as F

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    # 1. Load train-only retrieval bank & encode with Mindfall-P2c-768d (skipped on --pairs-jsonl reload)
    if args.pairs_jsonl:
        prompts = []
        bank = None
        bank_by_id = {}
        embed_query_fn = None
    else:
        bank_records = list(iter_jsonl(Path(args.train_bank)))
        bank_by_id = {str(r.get("id", "")): r for r in bank_records}
        emb_cache = out_dir / "p4_train_bank_emb_768.f32"
        emb_meta = out_dir / "p4_train_bank_emb_768.f32.meta.json"
        if args.retriever_dir and not args.synthetic_smoke:
            expected_fp = _bank_embedding_fingerprint(bank_records, str(args.retriever_dir))
            cache_ok = False
            if emb_cache.exists() and emb_meta.exists():
                try:
                    cached_fp = json.loads(emb_meta.read_text(encoding="utf-8"))
                    cache_ok = cached_fp == expected_fp
                except (OSError, ValueError):
                    cache_ok = False
            if cache_ok:
                bank_emb = read_f32_matrix(emb_cache, dim=768, expected_rows=len(bank_records))
            else:
                texts = [
                    f"{r.get('symbol_path', '')}\n{r.get('content', '')}".strip()
                    for r in bank_records
                ]
                print(f"[online_rpo] Encoding {len(texts)} train-only bank chunks...", flush=True)
                bank_emb = encode_texts_p2c(texts, Path(args.retriever_dir))
                write_f32_matrix(emb_cache, bank_emb)
                emb_meta.write_text(json.dumps(expected_fp, indent=2), encoding="utf-8")
            embed_query_fn = build_retriever_embedder(args.retriever_dir)
        else:
            bank_emb = None
            embed_query_fn = None

        bank = FlatFileMemoryBank(bank_records, embeddings=bank_emb)
        prompts = list(iter_jsonl(Path(args.rpo_prompts)))
        rng.shuffle(prompts)
        prompts = prompts[: args.num_prompts]

    if args.synthetic_smoke:
        # Pure-CPU smoke test verifying rollout scoring + pair building
        pairs: List[Dict[str, Any]] = []
        for rec in prompts[:8]:
            ref_q = _build_reference_query_tag(rec)
            hits = bank.search(rec.get("query_text", ""), top_k=3)
            hit_ids = [str(h.get("id", "")) for h in hits]
            hit_texts = [str(h.get("content", "")) for h in hits]
            prefix = f"{ref_q}\n" + format_mem_result(hits, mode="hybrid", query=rec.get("query_text", "")) + "\n"
            ref_tail = build_grounded_reference_tail(rec, prefix, hits)
            if ref_tail is None:
                continue
            good = prefix + ref_tail
            bad = prefix + "The answer is shown in the retrieved snippet [mem:999999].\n<mem_write kind=\"note\" symbol=\"x\">bad</mem_write>"
            pair = select_best_pair_from_candidates(rec, [good, bad], hit_ids, hit_texts, min_margin=1.0, require_identical_evidence=True)
            if pair is not None:
                pairs.append(pair)
        summary = {"status": "ok", "synthetic_smoke": True, "pairs_built": len(pairs)}
        (out_dir / "online_rpo_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        return summary

    # 2. Load base model + adapter_sft (with frozen ref_sft adapter)
    from peft import PeftModel
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if (args.bf16 and device == "cuda") else torch.float32
    tokenizer = AutoTokenizer.from_pretrained(args.adapter_sft, use_fast=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    cfg = AutoConfig.from_pretrained(args.model)
    arch_list = getattr(cfg, "architectures", None) or []
    if any("ConditionalGeneration" in a for a in arch_list):
        from transformers import AutoModelForImageTextToText

        base_model = AutoModelForImageTextToText.from_pretrained(
            args.model, torch_dtype=dtype, attn_implementation="eager"
        )
    else:
        base_model = AutoModelForCausalLM.from_pretrained(
            args.model, torch_dtype=dtype, attn_implementation="sdpa"
        )
    if hasattr(base_model, "gradient_checkpointing_enable"):
        try:
            base_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        except TypeError:
            base_model.gradient_checkpointing_enable()
    freeze_multimodal_towers(base_model)

    model = PeftModel.from_pretrained(base_model, args.adapter_sft, adapter_name="default", is_trainable=True)
    model.load_adapter(args.adapter_sft, adapter_name="ref_sft", is_trainable=False)
    for n, p in model.named_parameters():
        if ".ref_sft." in n:
            p.requires_grad = False
    model.set_adapter("default")
    freeze_multimodal_towers(model)
    assert_multimodal_towers_frozen(model)
    model = model.to(device)

    def _format_prompt(user_q: str) -> str:
        msgs = [
            {"role": "system", "content": DEFAULT_MINDFALL_SYSTEM_PROMPT},
            {"role": "user", "content": user_q},
        ]
        try:
            return str(
                tokenizer.apply_chat_template(
                    msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
                )
            )
        except TypeError:
            return str(tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))

    def _generate_chunk(prompt_text: str, do_sample: bool = False, max_new: int = 220, stop_on_query: bool = True) -> str:
        inputs = tokenizer(prompt_text, return_tensors="pt", truncation=True, max_length=args.max_seq_len - max_new).to(device)
        gen_kwargs: Dict[str, Any] = {
            "max_new_tokens": max_new,
            "do_sample": do_sample,
            "pad_token_id": tokenizer.eos_token_id,
        }
        if do_sample:
            gen_kwargs["temperature"] = args.temperature
            gen_kwargs["top_p"] = 0.9
        with torch.no_grad():
            try:
                if stop_on_query:
                    out = model.generate(**inputs, stop_strings=["</mem_query>"], tokenizer=tokenizer, **gen_kwargs)
                else:
                    out = model.generate(**inputs, **gen_kwargs)
            except TypeError:
                out = model.generate(**inputs, **gen_kwargs)
        new_toks = out[0, inputs["input_ids"].shape[1] :]
        txt = tokenizer.decode(new_toks, skip_special_tokens=False)
        if stop_on_query:
            idx = txt.find("</mem_query>")
            if idx != -1:
                return txt[: idx + len("</mem_query>")]
        return txt

    # 3. Phase A: Generate live closed-loop rollouts & build online RPO pairs (or reload filtered --pairs-jsonl)
    t0 = time.time()
    online_pairs: List[Dict[str, Any]] = []
    type_a_count = 0
    type_b_count = 0
    skipped_retrieval_miss_type_a = 0

    if args.pairs_jsonl:
        pairs_path = Path(args.pairs_jsonl)
        online_pairs = list(iter_jsonl(pairs_path))
        validate_rpo_pairs_integrity(online_pairs, strict_numeric_repo=bool(args.strict_numeric_repo))
        type_a_count = sum(1 for p in online_pairs if p.get("pair_type") == "answer_extraction")
        type_b_count = sum(1 for p in online_pairs if p.get("pair_type") == "query_routing")
        print(
            f"[online_rpo] Reloaded and validated {len(online_pairs)} pairs from {pairs_path} (type_a={type_a_count}, type_b={type_b_count})",
            flush=True,
        )
    else:
        model.eval()
        model.config.use_cache = True
        for p_idx, rec in enumerate(prompts):
            user_q = str(rec.get("query_text") or "")
            chat_prompt = _format_prompt(user_q)
            def_repo = str(rec["default_repo"]) if rec.get("default_repo") else None
            rec_tenant = str(rec["tenant_id"]) if rec.get("tenant_id") is not None else None

            greedy_trace, _, ret_ids, inj_events = run_closed_loop_single(
                chat_prompt,
                bank,
                lambda txt: _generate_chunk(txt, do_sample=False, max_new=220, stop_on_query=True),
                max_hops=3,
                top_k=args.top_k,
                embed_query_fn=embed_query_fn,
                default_repo=def_repo,
                tenant_id=rec_tenant,
            )
            ret_recs = [bank_by_id[rid] for rid in ret_ids if rid in bank_by_id]
            ret_texts = [str(r.get("content", "")) for r in ret_recs]

            # Type A: Answer/action extraction candidates sharing 100% byte-identical <mem_result> prefix.
            # Exclude answerable retrieval misses so RPO never trains over-abstention on bank misses.
            res_matches = list(MEM_RESULT_FULL_RE.finditer(greedy_trace))
            rec_gold_ids = {str(x) for x in (rec.get("gold_ids") or [])}
            rec_should_abstain = bool(rec.get("abstain", False))
            is_answerable_miss = (
                (not rec_should_abstain)
                and bool(rec_gold_ids)
                and not (set(ret_ids) & rec_gold_ids)
            )
            if res_matches and inj_events:
                if is_answerable_miss:
                    skipped_retrieval_miss_type_a += 1
                else:
                    last_res = res_matches[-1]
                    prefix = greedy_trace[: last_res.end()] + "\n"
                    cands = [greedy_trace]
                    for _ in range(args.num_answer_samples):
                        tail = _generate_chunk(chat_prompt + prefix, do_sample=True, max_new=200, stop_on_query=False)
                        cands.append(prefix + tail)
                    ref_tail = build_grounded_reference_tail(rec, last_res.group(0), ret_recs)
                    if ref_tail is not None:
                        cands.append(prefix + ref_tail)
                    pair_a = select_best_pair_from_candidates(
                        rec,
                        cands,
                        ret_ids,
                        ret_texts,
                        min_margin=args.min_margin,
                        require_identical_evidence=True,
                        injection_events=inj_events,
                        strict_numeric_repo=bool(args.strict_numeric_repo),
                    )
                    if pair_a is not None:
                        online_pairs.append(pair_a)
                        type_a_count += 1

            # Type B: Query routing & conciseness pair if greedy query had a defect
            greedy_r, greedy_det = score_online_rollout(
                rec,
                greedy_trace,
                retrieved_ids=ret_ids,
                retrieved_texts=ret_texts,
                injection_events=inj_events,
                strict_numeric_repo=bool(args.strict_numeric_repo),
            )
            has_q_defect = _has_query_routing_defect(greedy_det)
            if has_q_defect:
                ref_q = _build_reference_query_tag(rec)
                # Execute reference query on live train-only bank
                q_list = parse_mem_queries(ref_q)
                try:
                    ref_hits = (
                        bank.search(
                            query_text=q_list[0].body,
                            mode=q_list[0].mode or "hybrid",
                            as_of=q_list[0].as_of,
                            query_vec=embed_query_fn(q_list[0].body) if embed_query_fn else None,
                            top_k=args.top_k,
                            default_repo=def_repo,
                            tenant_id=rec_tenant,
                        )
                        if q_list and q_list[0].valid
                        else []
                    )
                except RepoScopeError:
                    ref_hits = []
                ref_mode = q_list[0].mode if q_list and q_list[0].mode else "hybrid"
                ref_q_body = q_list[0].body if q_list else ""
                ref_res_xml = format_mem_result(
                    ref_hits,
                    mode=ref_mode,
                    query=ref_q_body,
                    low_confidence=False,
                )
                ref_tail = build_grounded_reference_tail(rec, ref_res_xml, ref_hits)
                if ref_tail is not None:
                    ref_prefix = f"{ref_q}\n{ref_res_xml}\n"
                    ref_full = f"{ref_prefix}{ref_tail}"
                    pair_b = build_type_b_routing_pair(
                        rec,
                        ref_full,
                        ref_hits,
                        len(ref_prefix),
                        greedy_trace,
                        greedy_r,
                        greedy_det,
                        min_margin=args.min_margin,
                        strict_numeric_repo=bool(args.strict_numeric_repo),
                    )
                    if pair_b is not None:
                        online_pairs.append(pair_b)
                        type_b_count += 1

            if (p_idx + 1) % 50 == 0 or (p_idx + 1) == len(prompts):
                print(
                    json.dumps(
                        {
                            "event": "online_rollout_progress",
                            "prompts_done": p_idx + 1,
                            "prompts_total": len(prompts),
                            "pairs_built": len(online_pairs),
                            "type_a": type_a_count,
                            "type_b": type_b_count,
                            "elapsed_s": round(time.time() - t0, 1),
                        }
                    ),
                    flush=True,
                )

        validate_rpo_pairs_integrity(
            online_pairs, strict_numeric_repo=bool(args.strict_numeric_repo)
        )
        pairs_path = out_dir / "online_rpo_pairs.jsonl"
        with open(pairs_path, "w", encoding="utf-8") as fh:
            for p in online_pairs:
                fh.write(json.dumps(p) + "\n")

    if not online_pairs:
        raise RuntimeError("Online RPO generated 0 qualifying preference pairs!")

    # 4. Phase B: Frozen-SFT-Ref RPO optimization
    model.config.use_cache = False
    model.set_adapter("default")
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=args.rpo_lr, weight_decay=0.01)
    optimizer.zero_grad(set_to_none=True)

    def _seq_logp_from_item(
        item: Dict[str, Any], min_label_pos: int = 0
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return (sum_logp, mean_logp) computed strictly over supervised (!= -100) positions >= min_label_pos."""
        ids = torch.tensor([item["input_ids"]], dtype=torch.long, device=device)
        mask = torch.tensor([item["attention_mask"]], dtype=torch.long, device=device)
        lbl = torch.tensor([item["labels"]], dtype=torch.long, device=device)
        if min_label_pos > 0:
            lbl[:, :min_label_pos] = -100
        if args.bf16 and device == "cuda":
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                logits = model(input_ids=ids, attention_mask=mask).logits
        else:
            logits = model(input_ids=ids, attention_mask=mask).logits
        shift_logits = logits[:, :-1, :]
        shift_labels = lbl[:, 1:]
        valid = shift_labels != -100
        # Materialize FP32 log_softmax ONLY on supervised positions to minimize peak VRAM!
        sup_logits = shift_logits[valid].float()
        sup_labels = shift_labels[valid]
        if sup_labels.numel() == 0:
            zero = logits.sum() * 0.0
            return zero, zero
        sup_lp = F.log_softmax(sup_logits, dim=-1).gather(-1, sup_labels.unsqueeze(-1)).squeeze(-1)
        return sup_lp.sum(), sup_lp.mean()

    rng.shuffle(online_pairs)
    rpo_step = 0
    accum = 0
    skipped_truncated = 0
    rpo_losses: List[float] = []
    rpo_margins: List[float] = []
    ga = max(1, args.rpo_grad_accum)

    def _flush_step() -> None:
        nonlocal rpo_step, accum
        gnorm = torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
        if not math.isfinite(float(gnorm)):
            optimizer.zero_grad(set_to_none=True)
            accum = 0
            return
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        accum = 0
        rpo_step += 1

    for pair in online_pairs:
        if args.rpo_steps > 0 and rpo_step >= args.rpo_steps:
            break
        sys_p = str(pair.get("system") or DEFAULT_MINDFALL_SYSTEM_PROMPT)
        user_p = str(pair.get("prompt") or "")
        c_rec = {
            "messages": [
                {"role": "system", "content": sys_p},
                {"role": "user", "content": user_p},
                {"role": "assistant", "content": str(pair["chosen"])},
            ]
        }
        r_rec = {
            "messages": [
                {"role": "system", "content": sys_p},
                {"role": "user", "content": user_p},
                {"role": "assistant", "content": str(pair["rejected"])},
            ]
        }
        c_text, c_pe = render_sft_example(c_rec, tokenizer=tokenizer, enable_thinking=False)
        r_text, r_pe = render_sft_example(r_rec, tokenizer=tokenizer, enable_thinking=False)
        c_item, c_st = tokenize_and_mask_example(
            text=c_text, prompt_end_char=c_pe, tokenizer=tokenizer, max_seq_len=args.max_seq_len
        )
        r_item, r_st = tokenize_and_mask_example(
            text=r_text, prompt_end_char=r_pe, tokenizer=tokenizer, max_seq_len=args.max_seq_len
        )
        # Reject pairs where truncation removed all supervised differences
        if c_st.supervised_tokens < 4 or r_st.supervised_tokens < 4 or c_item["labels"] == r_item["labels"]:
            skipped_truncated += 1
            continue

        # Compute first diverging label index so length-normalized margins cancel any
        # shared supervised prefix (e.g. identical <mem_query> + <mem_result>) exactly.
        c_lbls = c_item["labels"]
        r_lbls = r_item["labels"]
        div_pos = 0
        for a_tok, b_tok in zip(c_lbls, r_lbls):
            if a_tok != b_tok:
                break
            div_pos += 1
        has_div_sup = any(t != -100 for t in c_lbls[div_pos:]) and any(
            t != -100 for t in r_lbls[div_pos:]
        )
        margin_start = div_pos if (args.length_normalize_margin and has_div_sup) else 0

        # 1. Compute deterministic frozen reference log-probs FIRST in eval() mode (zero graph!)
        model.eval()
        model.set_adapter("ref_sft")
        with torch.no_grad():
            ref_c_sum, ref_c_mean = _seq_logp_from_item(c_item, min_label_pos=margin_start)
            ref_r_sum, ref_r_mean = _seq_logp_from_item(r_item, min_label_pos=margin_start)

        # 2. Compute policy log-probs in train() mode on active "default" adapter
        model.train()
        model.set_adapter("default")
        pi_c_sum, pi_c_mean = _seq_logp_from_item(c_item, min_label_pos=margin_start)
        pi_r_sum, pi_r_mean = _seq_logp_from_item(r_item, min_label_pos=margin_start)

        # Length-normalized DPO preference margin (default) avoids favoring short abstentions;
        # summed margin remains available via --no-length-normalize-margin.
        if args.length_normalize_margin:
            margin = (pi_c_mean - ref_c_mean) - (pi_r_mean - ref_r_mean)
        else:
            margin = (pi_c_sum - ref_c_sum) - (pi_r_sum - ref_r_sum)
        loss = -F.logsigmoid(args.rpo_beta * margin) + args.rpo_alpha * (-pi_c_mean)
        if not torch.isfinite(loss):
            continue
        (loss / ga).backward()
        accum += 1
        last_loss_val = float(loss.item())
        last_margin_val = float(margin.item())
        if accum >= ga:
            prev_step = rpo_step
            _flush_step()
            if rpo_step > prev_step:
                rpo_losses.append(last_loss_val)
                rpo_margins.append(last_margin_val)
                if rpo_step % 10 == 0 or rpo_step == 1:
                    print(
                        json.dumps(
                            {
                                "event": "online_rpo_step",
                                "step": rpo_step,
                                "loss": round(rpo_losses[-1], 6),
                                "margin": round(rpo_margins[-1], 6),
                            }
                        ),
                        flush=True,
                    )

    if accum > 0 and (args.rpo_steps <= 0 or rpo_step < args.rpo_steps):
        prev_step = rpo_step
        _flush_step()
        if rpo_step > prev_step:
            rpo_losses.append(last_loss_val)
            rpo_margins.append(last_margin_val)

    if rpo_step == 0:
        raise RuntimeError(
            f"Online RPO completed 0 optimizer steps (pairs={len(online_pairs)}, skipped_truncated={skipped_truncated})"
        )

    model.set_adapter("default")
    if hasattr(model, "delete_adapter"):
        model.delete_adapter("ref_sft")
    rpo_adapter_dir = out_dir / "adapter_rpo"
    rpo_adapter_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(rpo_adapter_dir)
    tokenizer.save_pretrained(rpo_adapter_dir)

    type_a_pairs = [p for p in online_pairs if p.get("pair_type") == "answer_extraction"]
    type_a_chosen_abs = sum(
        1 for p in type_a_pairs if detect_abstention(MEM_RESULT_FULL_RE.sub(" ", str(p.get("chosen", ""))))
    )
    type_a_mean_c_chars = (
        round(sum(len(str(p.get("chosen", ""))) for p in type_a_pairs) / len(type_a_pairs), 1)
        if type_a_pairs
        else None
    )
    type_a_mean_r_chars = (
        round(sum(len(str(p.get("rejected", ""))) for p in type_a_pairs) / len(type_a_pairs), 1)
        if type_a_pairs
        else None
    )
    summary = {
        "status": "ok",
        "reward_version": REWARD_VERSION,
        "prompts_evaluated": len(prompts) if not args.pairs_jsonl else len({str(p.get("id")) for p in online_pairs}),
        "reloaded_from_pairs_jsonl": bool(args.pairs_jsonl),
        "pairs_built": len(online_pairs),
        "type_a_pairs": type_a_count,
        "type_b_pairs": type_b_count,
        "skipped_retrieval_miss_type_a": skipped_retrieval_miss_type_a,
        "type_a_chosen_abstention_count": type_a_chosen_abs,
        "type_a_chosen_abstention_rate": round(type_a_chosen_abs / len(type_a_pairs), 4) if type_a_pairs else None,
        "type_a_mean_chosen_chars": type_a_mean_c_chars,
        "type_a_mean_rejected_chars": type_a_mean_r_chars,
        "length_normalize_margin": bool(args.length_normalize_margin),
        "rpo_steps": rpo_step,
        "rpo_beta": args.rpo_beta,
        "rpo_alpha": args.rpo_alpha,
        "rpo_lr": args.rpo_lr,
        "final_loss": rpo_losses[-1] if rpo_losses else None,
        "mean_margin": round(sum(rpo_margins) / max(1, len(rpo_margins)), 6) if rpo_margins else None,
        "adapter_rpo_dir": str(rpo_adapter_dir),
        "pairs_path": str(pairs_path),
        "elapsed_s": round(time.time() - t0, 1),
    }
    (out_dir / "online_rpo_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)
    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Mindfall Approach 1 v4 Online Live-Retriever RPO")
    p.add_argument("--model", type=str, default=DEFAULT_PRIMARY_MODEL)
    p.add_argument("--adapter-sft", type=str, required=True)
    p.add_argument("--train-bank", type=str, required=True)
    p.add_argument("--rpo-prompts", type=str, required=True)
    p.add_argument("--retriever-dir", type=str, default=None)
    p.add_argument("--output-dir", type=str, required=True)
    p.add_argument("--num-prompts", type=int, default=600)
    p.add_argument("--num-answer-samples", type=int, default=3)
    p.add_argument("--top-k", type=int, default=5)
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--min-margin", type=float, default=1.0)
    p.add_argument("--max-seq-len", type=int, default=2048)
    p.add_argument("--rpo-steps", type=int, default=120)
    p.add_argument("--rpo-beta", type=float, default=0.1)
    p.add_argument("--rpo-alpha", type=float, default=0.15)
    p.add_argument("--rpo-lr", type=float, default=3e-6)
    p.add_argument("--rpo-grad-accum", type=int, default=8)
    p.add_argument("--bf16", action="store_true", default=True)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument(
        "--length-normalize-margin",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use mean per-token log-prob margins in DPO/RPO (default: True) to avoid favoring short abstentions",
    )
    p.add_argument("--pairs-jsonl", type=str, default=None, help="Reload pre-built/filtered online_rpo_pairs.jsonl and skip Phase A")
    p.add_argument(
        "--strict-numeric-repo",
        action="store_true",
        default=False,
        help="Penalize any non-numeric repo=\"...\" attribute in query scoring (Approach 1 v4.1)",
    )
    p.add_argument("--synthetic-smoke", action="store_true")
    return p


def main() -> int:
    args = build_arg_parser().parse_args()
    run_online_rpo(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
