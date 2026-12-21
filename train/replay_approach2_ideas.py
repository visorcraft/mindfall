#!/usr/bin/env python3
"""Offline Approach 2 Breakthrough Replay Suite (zero-Torch, pure stdlib).

Replays `suite2_traces.jsonl` logs produced by `approach2_p57_dual_channel.py`
to quantify three concrete architectural proposals on real Wave traces:

  (a) Codex Idea #2 — Constrained citation-trie repair:
      Expands comma/semicolon/and-grouped `[mem:...]` brackets into canonical
      `[mem:<id>]` tokens filtered against each row's `retained_hit_ids`
      allowlist, reporting `repair_only` (grouping expansion + allowlist filter
      on expanded spans) and `trie_constrained` (all citations constrained to
      the allowlist + truncated `[mem:` tail removal) before/after rates for
      `malformed_citation_rate`, `invalid_citation_rate`,
      `repeated_citation_rate`, and (when `--locked-eval` is supplied) exact
      `ansF1` and `symF1`.

  (b) Codex Idea #4 — Exact-prefix reuse key hit rates & deduped KV savings:
      Measures ordered exact-prefix hit rates, unordered set hit rates, per-doc
      ID reuse across queries, estimated deduplicated tokens saved, and Bolt E4B
      KV memory savings in MiB across `fa_plus_22` and `fa_5_11_17_23`
      (`bf16`, `int8_g32`, `l23q8_restq4`, `int4_g32`).

  (c) Codex Idea #7 — Token-class divergence analysis:
      Compares `arm1_prompt_text_rag` (reference) vs each MongrelKV arm vs
      `arm0_mem_off`, breaking differing tokens down into `citation`,
      `identifier`, `number`, and ordinary `prose` (both bag-of-tokens symmetric
      difference and directional missed-vs-extra fractions).
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

try:
    from eval_approach1 import (
        _strip_all_control_spans_for_answer,
        compute_answer_token_f1,
        compute_exact_symbol_metrics,
        extract_expected_symbols,
    )
    from memory_protocol import detect_abstention, iter_jsonl
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from eval_approach1 import (
        _strip_all_control_spans_for_answer,
        compute_answer_token_f1,
        compute_exact_symbol_metrics,
        extract_expected_symbols,
    )
    from memory_protocol import detect_abstention, iter_jsonl


_COMPLETE_MEM_CITE_RE = re.compile(r"\[mem:(\d+)\]")
_ANY_MEM_BRACKET_RE = re.compile(r"\[mem:([^\]]*)\]")
_TRUNCATED_MEM_TAIL_RE = re.compile(r"\[mem:[^\]]*$")
_DIGITS_RE = re.compile(r"\d+")
_WORD_RE = re.compile(r"\w+")

# Tokenizer for Idea #7 token-class divergence analysis.
_DIV_TOKEN_RE = re.compile(
    r"\[mem:[^\]]*\]?"
    r"|`[^`\n]+`"
    r"|0x[0-9a-fA-F]+"
    r"|[A-Za-z_][A-Za-z0-9_]*(?:(?:::[A-Za-z0-9_]+)|(?:\.[A-Za-z0-9_]+)|(?:/[A-Za-z0-9_.-]+))+"
    r"|[A-Za-z_][A-Za-z0-9_]*-[A-Za-z0-9_-]+"
    r"|[A-Za-z_][A-Za-z0-9_]*"
    r"|\d+(?:\.\d+)+[A-Za-z]*"
    r"|\d+[A-Za-z]+"
    r"|\d+"
)
_CAMEL_OR_UPPER_RE = re.compile(r"(?:[a-z][A-Z]|[A-Z]{2,})")

# Bolt E4B KV bytes per token (2 KV heads, group_size=32; matches MKKV v1/v2).
BOLT_KV_BYTES_PER_TOKEN: Dict[str, float] = {
    "fa_plus_22_bf16": 18432.0,
    "fa_plus_22_int8_g32": 9792.0,
    "fa_plus_22_l23q8_restq4": 6208.0,
    "fa_plus_22_int4_g32": 5184.0,
    "fa_5_11_17_23_bf16": 16384.0,
    "fa_5_11_17_23_int8_g32": 8704.0,
    "fa_5_11_17_23_l23q8_restq4": 5632.0,
    "fa_5_11_17_23_int4_g32": 4608.0,
}


def compute_citation_diagnostics(pred: str, retained_hit_ids: Sequence[Any]) -> Dict[str, Any]:
    """Match `approach2_p57_dual_channel.compute_prediction_diagnostics` without importing torch."""
    valid_ids = {str(x) for x in retained_hit_ids if x is not None}
    mem_cite_count = pred.count("[mem:")
    complete_matches = list(_COMPLETE_MEM_CITE_RE.finditer(pred))
    complete_ids = [m.group(1) for m in complete_matches]
    id_counts = Counter(complete_ids)
    repeated_citation = any(cnt >= 3 for cnt in id_counts.values())
    invalid_citation = any(cid not in valid_ids for cid in complete_ids)
    malformed_citation = mem_cite_count > len(complete_matches)
    words = [w.lower() for w in _WORD_RE.findall(pred)]
    low_diversity = len(pred) > 100 and len(words) > 0 and (len(set(words)) / len(words)) < 0.55
    return {
        "mem_cite_count": mem_cite_count,
        "complete_cite_count": len(complete_matches),
        "repeated_citation": repeated_citation,
        "invalid_citation": invalid_citation,
        "malformed_citation": malformed_citation,
        "low_diversity": low_diversity,
    }


def _repair_citations(
    pred: str,
    retained_hit_ids: Sequence[Any],
    *,
    constrain_all: bool,
) -> Tuple[str, Dict[str, int]]:
    """Repair grouped/malformed `[mem:...]` citations against `retained_hit_ids`.

    When `constrain_all=False` (`repair_only`), well-formed `[mem:<digits>]` tags
    are left untouched and only malformed/grouped brackets (e.g. `[mem:12, 34]`,
    `[mem:12, mem:34]`, `[mem: 12]`) are rewritten using authorized IDs.
    When `constrain_all=True` (`trie_constrained`), unauthorized well-formed tags
    and truncated unclosed `[mem:...` tails are also dropped.
    """
    valid_ids = {str(x) for x in retained_hit_ids if x is not None}
    stats = {
        "brackets_expanded": 0,
        "attr_headers_dropped": 0,
        "ids_kept": 0,
        "ids_dropped_unauthorized": 0,
        "truncated_tails_dropped": 0,
        "modified": 0,
    }
    touched = False

    def _replace_bracket(match: re.Match[str]) -> str:
        nonlocal touched
        inner = match.group(1)
        is_canonical = inner.isdigit()
        if is_canonical and (not constrain_all or inner in valid_ids):
            return match.group(0)
        if is_canonical and constrain_all and inner not in valid_ids:
            stats["ids_dropped_unauthorized"] += 1
            touched = True
            return ""
        # Grouped / spaced / decorated `[mem:...]` span: extract candidate numeric IDs.
        # Only rewrite when inner looks like a list of mem IDs (digits, mem:, separators, 'and'/'or').
        cleaned = re.sub(r"\b(?:mem:|and|or)\b", " ", inner, flags=re.IGNORECASE)
        if not re.fullmatch(r"[\d\s,;/|]+", cleaned):
            if constrain_all:
                stats["attr_headers_dropped"] += 1
                touched = True
                return ""
            return match.group(0)
        raw_ids = _DIGITS_RE.findall(cleaned)
        if not raw_ids:
            if constrain_all:
                stats["truncated_tails_dropped"] += 1
                touched = True
                return ""
            return match.group(0)
        stats["brackets_expanded"] += 1
        touched = True
        kept: List[str] = []
        seen_local: Set[str] = set()
        for cid in raw_ids:
            if cid in valid_ids:
                if cid not in seen_local:
                    kept.append(f"[mem:{cid}]")
                    seen_local.add(cid)
                    stats["ids_kept"] += 1
            else:
                stats["ids_dropped_unauthorized"] += 1
        return " ".join(kept)

    out = _ANY_MEM_BRACKET_RE.sub(_replace_bracket, pred)
    if constrain_all:
        out, n_trunc = _TRUNCATED_MEM_TAIL_RE.subn("", out)
        if n_trunc:
            stats["truncated_tails_dropped"] += n_trunc
            touched = True
    if touched:
        # Collapse double spaces introduced by removed tags without breaking newlines.
        out = re.sub(r"[ \t]{2,}", " ", out)
        out = re.sub(r"[ \t]+([.,;:!?])", r"\1", out).strip()
        if out != pred.strip():
            stats["modified"] = 1
    return out, stats


def _score_with_gold(gold: Dict[str, Any], pred: str) -> Dict[str, Optional[float]]:
    answer_only = _strip_all_control_spans_for_answer(pred)
    exp_ans = str(gold.get("expected_answer") or "")
    explicit_syms = gold.get("expected_symbols")
    exp_syms = (
        set(explicit_syms)
        if explicit_syms
        else (extract_expected_symbols(exp_ans) if exp_ans else set())
    )
    ans_f1 = compute_answer_token_f1(answer_only, exp_ans) if exp_ans else None
    sym_f1: Optional[float] = None
    if exp_syms:
        _r, _p, sym_f1 = compute_exact_symbol_metrics(exp_syms, answer_only)
    should_abs = bool(gold.get("abstain", False))
    pred_abs = bool(detect_abstention(answer_only))
    abs_ok = float(pred_abs == should_abs)
    return {"ans_f1": ans_f1, "sym_f1": sym_f1, "abstain_correct": abs_ok}


def _mean_opt(vals: Sequence[Optional[float]]) -> Optional[float]:
    xs = [float(v) for v in vals if v is not None]
    return round(sum(xs) / len(xs), 4) if xs else None


def analyze_idea2_citation_repair(
    by_arm: Dict[str, List[Dict[str, Any]]],
    gold_by_id: Optional[Dict[str, Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """(a) Replay Codex Idea #2 constrained citation-trie repair per arm."""
    arms_out: Dict[str, Any] = {}
    for arm_name in sorted(by_arm):
        rows = by_arm[arm_name]
        if not rows:
            continue
        is_mem_off = "mem_off" in arm_name
        before_diags: List[Dict[str, Any]] = []
        rep_diags: List[Dict[str, Any]] = []
        trie_diags: List[Dict[str, Any]] = []

        ans_before: List[Optional[float]] = []
        sym_before: List[Optional[float]] = []
        ans_rep: List[Optional[float]] = []
        sym_rep: List[Optional[float]] = []
        ans_trie: List[Optional[float]] = []
        sym_trie: List[Optional[float]] = []

        rep_totals: Counter[str] = Counter()
        trie_totals: Counter[str] = Counter()
        examples: List[Dict[str, Any]] = []

        for r in rows:
            pred = str(r.get("prediction") or "")
            allowlist = [] if is_mem_off else list(r.get("retained_hit_ids") or [])
            d0 = compute_citation_diagnostics(pred, allowlist)
            before_diags.append(d0)

            pred_rep, st_rep = _repair_citations(pred, allowlist, constrain_all=False)
            rep_diags.append(compute_citation_diagnostics(pred_rep, allowlist))
            rep_totals.update(st_rep)

            pred_trie, st_trie = _repair_citations(pred, allowlist, constrain_all=True)
            trie_diags.append(compute_citation_diagnostics(pred_trie, allowlist))
            trie_totals.update(st_trie)

            if st_trie["modified"] and len(examples) < 3:
                examples.append({
                    "id": r.get("id"),
                    "retained_hit_ids": allowlist,
                    "before_excerpt": pred[:220],
                    "trie_after_excerpt": pred_trie[:220],
                })

            sc_trace = r.get("score") or {}
            rid_key = str(r.get("id"))
            gold = gold_by_id.get(rid_key) if gold_by_id else None
            if gold is not None:
                s0 = _score_with_gold(gold, pred)
                sr = _score_with_gold(gold, pred_rep)
                st = _score_with_gold(gold, pred_trie)
                ans_before.append(s0["ans_f1"])
                sym_before.append(s0["sym_f1"])
                ans_rep.append(sr["ans_f1"])
                sym_rep.append(sr["sym_f1"])
                ans_trie.append(st["ans_f1"])
                sym_trie.append(st["sym_f1"])
            else:
                ans_before.append(sc_trace.get("ans_f1"))
                sym_before.append(sc_trace.get("sym_f1"))

        n = len(rows)

        def _rate(ds: Sequence[Dict[str, Any]], key: str) -> float:
            return round(sum(1 for d in ds if d.get(key)) / max(1, len(ds)), 4)

        arms_out[arm_name] = {
            "n_queries": n,
            "rescore_mode": "exact_gold" if gold_by_id else "trace_only_no_gold",
            "before": {
                "malformed_citation_rate": _rate(before_diags, "malformed_citation"),
                "invalid_citation_rate": _rate(before_diags, "invalid_citation"),
                "repeated_citation_rate": _rate(before_diags, "repeated_citation"),
                "ans_f1": _mean_opt(ans_before),
                "sym_f1": _mean_opt(sym_before),
            },
            "after_repair_only": {
                "malformed_citation_rate": _rate(rep_diags, "malformed_citation"),
                "invalid_citation_rate": _rate(rep_diags, "invalid_citation"),
                "repeated_citation_rate": _rate(rep_diags, "repeated_citation"),
                "ans_f1": _mean_opt(ans_rep) if gold_by_id else None,
                "sym_f1": _mean_opt(sym_rep) if gold_by_id else None,
                "n_modified": int(rep_totals["modified"]),
                "brackets_expanded": int(rep_totals["brackets_expanded"]),
                "ids_kept": int(rep_totals["ids_kept"]),
                "ids_dropped_unauthorized": int(rep_totals["ids_dropped_unauthorized"]),
            },
            "after_trie_constrained": {
                "malformed_citation_rate": _rate(trie_diags, "malformed_citation"),
                "invalid_citation_rate": _rate(trie_diags, "invalid_citation"),
                "repeated_citation_rate": _rate(trie_diags, "repeated_citation"),
                "ans_f1": _mean_opt(ans_trie) if gold_by_id else None,
                "sym_f1": _mean_opt(sym_trie) if gold_by_id else None,
                "n_modified": int(trie_totals["modified"]),
                "brackets_expanded": int(trie_totals["brackets_expanded"]),
                "attr_headers_dropped": int(trie_totals["attr_headers_dropped"]),
                "ids_kept": int(trie_totals["ids_kept"]),
                "ids_dropped_unauthorized": int(trie_totals["ids_dropped_unauthorized"]),
                "truncated_tails_dropped": int(trie_totals["truncated_tails_dropped"]),
            },
            "delta_trie_minus_before": {
                "malformed_citation_rate": round(
                    _rate(trie_diags, "malformed_citation") - _rate(before_diags, "malformed_citation"),
                    4,
                ),
                "invalid_citation_rate": round(
                    _rate(trie_diags, "invalid_citation") - _rate(before_diags, "invalid_citation"),
                    4,
                ),
                "ans_f1": (
                    round((_mean_opt(ans_trie) or 0.0) - (_mean_opt(ans_before) or 0.0), 4)
                    if gold_by_id and _mean_opt(ans_before) is not None and _mean_opt(ans_trie) is not None
                    else None
                ),
                "sym_f1": (
                    round((_mean_opt(sym_trie) or 0.0) - (_mean_opt(sym_before) or 0.0), 4)
                    if gold_by_id and _mean_opt(sym_before) is not None and _mean_opt(sym_trie) is not None
                    else None
                ),
            },
            "sample_repairs": examples,
        }
    return arms_out


def analyze_idea4_prefix_reuse(by_arm: Dict[str, List[Dict[str, Any]]]) -> Dict[str, Any]:
    """(b) Replay Codex Idea #4 exact-prefix reuse key hit rates & deduped KV memory savings."""
    if not by_arm:
        return {"error": "no_arms"}
    # Pick a representative RAG/MongrelKV arm so every query is counted exactly once.
    pref_order = sorted(
        by_arm.keys(),
        key=lambda a: (0 if "prompt_text_rag" in a else (1 if "mongrel_kv" in a else 2), a),
    )
    rep_arm = pref_order[0]
    rows = by_arm[rep_arm]

    seen_docs: Set[str] = set()
    seen_prefixes: Set[Tuple[str, ...]] = set()
    seen_full_ordered: Set[Tuple[str, ...]] = set()
    seen_full_unordered: Set[frozenset[str]] = set()

    n_queries = 0
    n_queries_nonempty = 0
    total_doc_slots = 0
    reused_doc_slots = 0
    queries_with_any_doc_hit = 0
    full_ordered_hits = 0
    full_unordered_hits = 0
    top1_prefix_hits = 0
    longest_prefix_sum = 0

    naive_tokens = 0.0
    doc_dedup_saved_tokens = 0.0
    prefix_dedup_saved_tokens = 0.0

    for r in rows:
        n_queries += 1
        ids = [str(x) for x in (r.get("retained_hit_ids") or r.get("hit_ids") or []) if x is not None]
        if not ids:
            continue
        n_queries_nonempty += 1
        doc_toks = float(r.get("retained_doc_tokens") or r.get("original_doc_tokens") or 0.0)
        tok_per_slot = doc_toks / float(len(ids))
        naive_tokens += doc_toks

        # Per-doc independent reuse.
        any_doc_hit = False
        for d in ids:
            total_doc_slots += 1
            if d in seen_docs:
                reused_doc_slots += 1
                doc_dedup_saved_tokens += tok_per_slot
                any_doc_hit = True
            else:
                seen_docs.add(d)
        if any_doc_hit:
            queries_with_any_doc_hit += 1

        # Exact ordered prefix reuse (contiguous prefix matching PrefixKvCacheIndex).
        tup = tuple(ids)
        longest_k = 0
        for k in range(1, len(tup) + 1):
            if tup[:k] in seen_prefixes:
                longest_k = k
            else:
                break
        if longest_k >= 1:
            top1_prefix_hits += 1
        longest_prefix_sum += longest_k
        prefix_dedup_saved_tokens += float(longest_k) * tok_per_slot
        if tup in seen_full_ordered:
            full_ordered_hits += 1
        fset = frozenset(ids)
        if fset in seen_full_unordered:
            full_unordered_hits += 1

        for k in range(1, len(tup) + 1):
            seen_prefixes.add(tup[:k])
        seen_full_ordered.add(tup)
        seen_full_unordered.add(fset)

    denom_q = max(1, n_queries_nonempty)
    denom_t = max(1e-9, naive_tokens)
    mib = float(1024 * 1024)
    kv_savings_mib: Dict[str, Dict[str, float]] = {}
    for key, bpt in BOLT_KV_BYTES_PER_TOKEN.items():
        kv_savings_mib[key] = {
            "naive_total_mib": round(naive_tokens * bpt / mib, 2),
            "exact_prefix_saved_mib": round(prefix_dedup_saved_tokens * bpt / mib, 2),
            "per_doc_dedup_saved_mib": round(doc_dedup_saved_tokens * bpt / mib, 2),
        }

    return {
        "representative_arm": rep_arm,
        "n_queries": n_queries,
        "n_queries_with_retained_docs": n_queries_nonempty,
        "total_doc_slots": total_doc_slots,
        "unique_doc_ids": len(seen_docs),
        "reused_doc_slots": reused_doc_slots,
        "doc_slot_reuse_rate": round(reused_doc_slots / max(1, total_doc_slots), 4),
        "queries_with_any_doc_hit_rate": round(queries_with_any_doc_hit / denom_q, 4),
        "exact_prefix1_hit_rate": round(top1_prefix_hits / denom_q, 4),
        "exact_full_ordered_hit_rate": round(full_ordered_hits / denom_q, 4),
        "exact_full_unordered_hit_rate": round(full_unordered_hits / denom_q, 4),
        "mean_longest_prefix_hits_reused": round(longest_prefix_sum / denom_q, 4),
        "naive_retained_tokens": round(naive_tokens, 1),
        "exact_prefix_saved_tokens": round(prefix_dedup_saved_tokens, 1),
        "exact_prefix_savings_pct": round(100.0 * prefix_dedup_saved_tokens / denom_t, 2),
        "per_doc_dedup_saved_tokens": round(doc_dedup_saved_tokens, 1),
        "per_doc_dedup_savings_pct": round(100.0 * doc_dedup_saved_tokens / denom_t, 2),
        "kv_memory_savings_mib": kv_savings_mib,
    }


def _classify_divergence_token(tok: str) -> str:
    if tok.startswith("[mem:"):
        return "citation"
    if tok.startswith("`") and tok.endswith("`"):
        return "identifier"
    if tok.startswith("0x") or re.fullmatch(r"\d+(?:\.\d+)+[A-Za-z]*|\d+[A-Za-z]*", tok):
        return "number"
    if "::" in tok or "." in tok or "/" in tok or "_" in tok or "-" in tok:
        return "identifier"
    if _CAMEL_OR_UPPER_RE.search(tok):
        return "identifier"
    return "prose"


def _tokenize_classified(text: str) -> Counter[Tuple[str, str]]:
    counts: Counter[Tuple[str, str]] = Counter()
    for tok in _DIV_TOKEN_RE.findall(text or ""):
        cls = _classify_divergence_token(tok)
        counts[(cls, tok.lower() if cls == "prose" else tok)] += 1
    return counts


def _summarize_token_diff(
    ref_rows: Dict[str, Dict[str, Any]],
    cand_rows: Dict[str, Dict[str, Any]],
) -> Dict[str, Any]:
    shared_ids = sorted(set(ref_rows.keys()) & set(cand_rows.keys()))
    missed_by_cls: Counter[str] = Counter()
    extra_by_cls: Counter[str] = Counter()
    exact_match_q = 0

    for qid in shared_ids:
        r_pred = str(ref_rows[qid].get("prediction") or "")
        c_pred = str(cand_rows[qid].get("prediction") or "")
        if r_pred.strip() == c_pred.strip():
            exact_match_q += 1
            continue
        rc = _tokenize_classified(r_pred)
        cc = _tokenize_classified(c_pred)
        for (cls, _tok), cnt in (rc - cc).items():
            missed_by_cls[cls] += cnt
        for (cls, _tok), cnt in (cc - rc).items():
            extra_by_cls[cls] += cnt

    total_by_cls = missed_by_cls + extra_by_cls

    def _fracs(cnts: Counter[str]) -> Dict[str, Any]:
        tot = sum(cnts.values())
        if tot == 0:
            return {
                "total": 0,
                "citation": 0.0,
                "identifier": 0.0,
                "number": 0.0,
                "symbol_like": 0.0,
                "prose": 0.0,
            }
        sym = cnts["citation"] + cnts["identifier"] + cnts["number"]
        return {
            "total": int(tot),
            "citation": round(cnts["citation"] / tot, 4),
            "identifier": round(cnts["identifier"] / tot, 4),
            "number": round(cnts["number"] / tot, 4),
            "symbol_like": round(sym / tot, 4),
            "prose": round(cnts["prose"] / tot, 4),
        }

    return {
        "n_shared_queries": len(shared_ids),
        "n_exact_text_match": exact_match_q,
        "all_differing_tokens": _fracs(total_by_cls),
        "missed_from_ref": _fracs(missed_by_cls),
        "extra_in_cand": _fracs(extra_by_cls),
    }


def analyze_idea7_token_divergence(by_arm: Dict[str, List[Dict[str, Any]]]) -> Dict[str, Any]:
    """(c) Replay Codex Idea #7 token-class divergence across RAG, MongrelKV, and mem_off."""
    indexed: Dict[str, Dict[str, Dict[str, Any]]] = {
        arm: {str(r.get("id")): r for r in rows} for arm, rows in by_arm.items()
    }
    rag_arms = [a for a in sorted(indexed) if "prompt_text_rag" in a]
    off_arms = [a for a in sorted(indexed) if "mem_off" in a]
    mkv_arms = [a for a in sorted(indexed) if "mongrel_kv" in a or "dual_channel" in a]

    ref_arm = rag_arms[0] if rag_arms else None
    off_arm = off_arms[0] if off_arms else None
    comparisons: Dict[str, Any] = {}

    if ref_arm is not None:
        for mkv in mkv_arms:
            comparisons[f"{ref_arm}__vs__{mkv}"] = _summarize_token_diff(indexed[ref_arm], indexed[mkv])
        if off_arm is not None:
            comparisons[f"{ref_arm}__vs__{off_arm}"] = _summarize_token_diff(indexed[ref_arm], indexed[off_arm])
    if off_arm is not None:
        for mkv in mkv_arms:
            comparisons[f"{mkv}__vs__{off_arm}"] = _summarize_token_diff(indexed[mkv], indexed[off_arm])

    return {
        "rag_reference_arm": ref_arm,
        "mem_off_arm": off_arm,
        "mongrel_kv_arms": mkv_arms,
        "comparisons": comparisons,
    }


def replay_trace_file(
    trace_path: Path,
    *,
    locked_eval_path: Optional[Path] = None,
) -> Dict[str, Any]:
    by_arm: Dict[str, List[Dict[str, Any]]] = {}
    total_rows = 0
    for rec in iter_jsonl(trace_path):
        arm = str(rec.get("arm") or "unknown")
        by_arm.setdefault(arm, []).append(rec)
        total_rows += 1

    gold_by_id: Optional[Dict[str, Dict[str, Any]]] = None
    if locked_eval_path is not None:
        gold_by_id = {str(r.get("id")): r for r in iter_jsonl(locked_eval_path)}

    return {
        "trace_path": str(trace_path),
        "locked_eval_path": str(locked_eval_path) if locked_eval_path else None,
        "total_trace_rows": total_rows,
        "arms": sorted(by_arm.keys()),
        "idea2_citation_trie_repair": analyze_idea2_citation_repair(by_arm, gold_by_id=gold_by_id),
        "idea4_exact_prefix_reuse": analyze_idea4_prefix_reuse(by_arm),
        "idea7_token_class_divergence": analyze_idea7_token_divergence(by_arm),
    }


def format_markdown_summary(report: Dict[str, Any]) -> str:
    lines = [
        f"# Approach 2 Breakthrough Replay: `{Path(report['trace_path']).name}`",
        "",
        f"- Total trace rows: `{report['total_trace_rows']}` across `{len(report['arms'])}` arms",
        f"- Gold eval rescoring: `{report['locked_eval_path'] or 'none (trace-only)'}`",
        "",
        "## Idea #2: Constrained Citation-Trie Repair",
        "| Arm | n | Malformed (before -> trie) | Invalid (before -> trie) | ansF1 (before -> trie) | symF1 (before -> trie) | Modified |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for arm, d in report["idea2_citation_trie_repair"].items():
        b = d["before"]
        t = d["after_trie_constrained"]
        af = f"{b['ans_f1']} -> {t['ans_f1']}" if t["ans_f1"] is not None else f"{b['ans_f1']} -> n/a"
        sf = f"{b['sym_f1']} -> {t['sym_f1']}" if t["sym_f1"] is not None else f"{b['sym_f1']} -> n/a"
        lines.append(
            f"| `{arm}` | {d['n_queries']} | {b['malformed_citation_rate']:.4f} -> {t['malformed_citation_rate']:.4f} "
            f"| {b['invalid_citation_rate']:.4f} -> {t['invalid_citation_rate']:.4f} | {af} | {sf} | {t['n_modified']} |"
        )

    i4 = report["idea4_exact_prefix_reuse"]
    if "representative_arm" in i4:
        lines.extend([
            "",
            f"## Idea #4: Exact-Prefix Reuse (`{i4['representative_arm']}`)",
            f"- Queries with docs: `{i4['n_queries_with_retained_docs']}` (`{i4['unique_doc_ids']}` unique docs / `{i4['total_doc_slots']}` total slots)",
            f"- Doc-slot reuse rate: `{i4['doc_slot_reuse_rate']:.4f}` ({i4['per_doc_dedup_savings_pct']}% tokens)",
            f"- Exact prefix-1 hit rate: `{i4['exact_prefix1_hit_rate']:.4f}` | Full ordered hit rate: `{i4['exact_full_ordered_hit_rate']:.4f}` | Full unordered hit rate: `{i4['exact_full_unordered_hit_rate']:.4f}`",
            f"- Exact prefix token savings: `{i4['exact_prefix_saved_tokens']}` / `{i4['naive_retained_tokens']}` (`{i4['exact_prefix_savings_pct']}%`)",
            f"- `fa_5_11_17_23` `l23q8_restq4` saved: `{i4['kv_memory_savings_mib']['fa_5_11_17_23_l23q8_restq4']['exact_prefix_saved_mib']} MiB` (per-doc: `{i4['kv_memory_savings_mib']['fa_5_11_17_23_l23q8_restq4']['per_doc_dedup_saved_mib']} MiB`)",
        ])

    lines.extend([
        "",
        "## Idea #7: Token-Class Divergence",
        "| Comparison | Shared Q | Diff toks | Citation | Identifier | Number | Symbol-like | Prose |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for name, c in report["idea7_token_class_divergence"]["comparisons"].items():
        ad = c["all_differing_tokens"]
        lines.append(
            f"| `{name}` | {c['n_shared_queries']} | {ad['total']} | {ad['citation']:.4f} "
            f"| {ad['identifier']:.4f} | {ad['number']:.4f} | {ad['symbol_like']:.4f} | {ad['prose']:.4f} |"
        )
    return "\n".join(lines) + "\n"


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Offline Approach 2 Breakthrough Replay Suite (Ideas #2, #4, #7).")
    p.add_argument("--traces", required=True, help="Path to suite2_traces.jsonl")
    p.add_argument("--locked-eval", default="", help="Optional locked eval JSONL(.gz) for exact before/after ansF1 & symF1")
    p.add_argument("--output-json", default="", help="Optional output path for JSON report")
    p.add_argument("--output-md", default="", help="Optional output path for Markdown summary")
    return p


def main() -> int:
    args = build_arg_parser().parse_args()
    locked_p = Path(args.locked_eval) if args.locked_eval else None
    rep = replay_trace_file(Path(args.traces), locked_eval_path=locked_p)
    if args.output_json:
        out_j = Path(args.output_json)
        out_j.parent.mkdir(parents=True, exist_ok=True)
        out_j.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    md = format_markdown_summary(rep)
    if args.output_md:
        out_m = Path(args.output_md)
        out_m.parent.mkdir(parents=True, exist_ok=True)
        out_m.write_text(md, encoding="utf-8")
    print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
