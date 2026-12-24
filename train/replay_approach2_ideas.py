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
_ATTR_KV_RE = re.compile(r'\b[a-zA-Z_][a-zA-Z0-9_]*=(?:"[^"]*"|[^\s\]]+)')
_DIGITS_RE = re.compile(r"\d+")
_WORD_RE = re.compile(r"\w+")
_I64_MAX = (1 << 63) - 1
_ASCII_WS = " \t\n\r\x0c"
_ASCII_WS_CHAR_RE = re.compile(r"[ \t\n\r\x0c]")
_ASCII_WS_SPLIT_RE = re.compile(r"[ \t\n\r\x0c]+")
# Exact Rust `char::is_whitespace` (Unicode White_Space; excludes U+001C..U+001F).
_RUST_UNICODE_WS = (
    "\t\n\x0b\x0c\r \x85\xa0\u1680"
    "\u2000\u2001\u2002\u2003\u2004\u2005\u2006\u2007\u2008\u2009\u200a"
    "\u2028\u2029\u202f\u205f\u3000"
)


def _rust_trim(s: str) -> str:
    return s.strip(_RUST_UNICODE_WS)


def _parse_i64_ascii_digits(raw_id: str) -> Optional[int]:
    if not (raw_id and raw_id.isascii() and raw_id.isdigit()):
        return None
    # Strip leading zeros before bounding length so huge digit strings (4,301+ chars)
    # return None (malformed) instead of raising ValueError in Python int().
    stripped = raw_id.lstrip("0") or "0"
    if len(stripped) > 19:
        return None
    val = int(stripped)
    return val if val <= _I64_MAX else None


def _is_canonical_mem_id(raw_id: str) -> bool:
    val = _parse_i64_ascii_digits(raw_id)
    if val is None:
        return False
    return raw_id == "0" or not raw_id.startswith("0")


def _has_rust_attr_kv(attrs: str) -> bool:
    for tok in _ASCII_WS_SPLIT_RE.split(attrs):
        if not tok:
            continue
        if "=" in tok:
            k, v = tok.split("=", 1)
            if k and v and all(ch.isascii() and (ch.isalnum() or ch in "_-") for ch in k):
                return True
    return False


def audit_and_repair_citations_rust_parity(
    text: str,
    retained_hit_ids: Sequence[Any],
) -> Tuple[str, Dict[str, Any]]:
    """Exact Python mirror of Rust `CitationAllowlistTrie::audit_and_repair_citations` (`src/verifier.rs`)."""
    allowed_spans = {
        f"[mem:{str(x)}]" for x in retained_hit_ids if x is not None and _is_canonical_mem_id(str(x))
    }
    out_parts: List[str] = []
    valid_citations: List[int] = []
    unauthorized_citations: List[int] = []
    malformed_count = 0
    repaired_groups: List[Dict[str, Any]] = []
    rejected_groups: List[str] = []

    rest = text or ""
    while True:
        pos = rest.find("[mem:")
        if pos < 0:
            out_parts.append(rest)
            break
        out_parts.append(rest[:pos])
        after = rest[pos:]
        close_rel = after.find("]")
        if close_rel < 0:
            malformed_count += 1
            out_parts.append(after)
            break
        span = after[: close_rel + 1]
        inner = after[5:close_rel]
        if inner == "none":
            out_parts.append(span)
        elif inner and inner.isascii() and inner.isdigit():
            cid = _parse_i64_ascii_digits(inner)
            if cid is None:
                malformed_count += 1
            elif span in allowed_spans:
                valid_citations.append(cid)
            else:
                unauthorized_citations.append(cid)
            out_parts.append(span)
        else:
            ws_m = _ASCII_WS_CHAR_RE.search(inner)
            id_s, attrs = (inner[: ws_m.start()], inner[ws_m.end() :]) if ws_m else ("", "")
            # Mirror Rust src/verifier.rs:647: attrs.trim() (Unicode White_Space;
            # preserves U+001C..U+001F), while _has_rust_attr_kv uses split_ascii_whitespace() (line 652).
            attrs_trimmed = _rust_trim(attrs)
            if (
                ws_m is not None
                and id_s
                and id_s.isascii()
                and id_s.isdigit()
                and attrs_trimmed
                and "[mem:" not in attrs_trimmed
                and _has_rust_attr_kv(attrs_trimmed)
            ):
                if len(id_s) > 1 and id_s.startswith("0"):
                    malformed_count += 1
                    rejected_groups.append(span)
                    out_parts.append(span)
                else:
                    cid = _parse_i64_ascii_digits(id_s)
                    if cid is None:
                        malformed_count += 1
                        rejected_groups.append(span)
                        out_parts.append(span)
                    else:
                        canonical = f"[mem:{cid}]"
                        if canonical in allowed_spans:
                            out_parts.append(canonical)
                            valid_citations.append(cid)
                            repaired_groups.append({
                                "original": span,
                                "replacement": canonical,
                                "authorized_ids": [cid],
                            })
                        else:
                            malformed_count += 1
                            rejected_groups.append(span)
                            unauthorized_citations.append(cid)
                            out_parts.append(span)
            elif "," in inner:
                # Mirror Rust src/verifier.rs:690: inner.split(',').map(str::trim) (Unicode White_Space).
                parts = [_rust_trim(p) for p in inner.split(",")]
                parsed_ids = [_parse_i64_ascii_digits(p) for p in parts]
                if len(parts) >= 2 and all(v is not None for v in parsed_ids):
                    ids = [int(v) for v in parsed_ids if v is not None]
                    all_allowed = all(f"[mem:{p}]" in allowed_spans for p in parts)
                    if all_allowed:
                        replacement = " ".join(f"[mem:{cid}]" for cid in ids)
                        out_parts.append(replacement)
                        valid_citations.extend(ids)
                        repaired_groups.append({
                            "original": span,
                            "replacement": replacement,
                            "authorized_ids": ids,
                        })
                    else:
                        malformed_count += 1
                        rejected_groups.append(span)
                        for p, cid in zip(parts, ids):
                            if f"[mem:{p}]" not in allowed_spans:
                                unauthorized_citations.append(cid)
                        out_parts.append(span)
                else:
                    malformed_count += 1
                    out_parts.append(span)
            else:
                malformed_count += 1
                out_parts.append(span)
        rest = after[close_rel + 1 :]

    return "".join(out_parts), {
        "valid_citations": valid_citations,
        "unauthorized_citations": unauthorized_citations,
        "malformed_count": malformed_count,
        "repaired_groups": repaired_groups,
        "rejected_groups": rejected_groups,
    }


def _repair_pass_non_concatenating(
    text: str,
    valid_ids: Set[str],
    *,
    constrain_all: bool,
    stats: Dict[str, int],
) -> Tuple[str, bool]:
    """Single-pass non-concatenating scanner (never fuses `[me[mem:888]m:999]` -> `[mem:999]`)."""
    out: List[str] = []
    touched = False
    n = len(text)
    i = 0
    while i < n:
        pos = text.find("[mem:", i)
        if pos < 0:
            out.append(text[i:])
            break
        out.append(text[i:pos])
        close = text.find("]", pos + 5)
        if close < 0:
            if constrain_all:
                stats["truncated_tails_dropped"] += 1
                touched = True
                out.append(" ")
            else:
                out.append(text[pos:])
            break
        span = text[pos : close + 1]
        inner = text[pos + 5 : close]
        if "[mem:" in inner:
            if constrain_all:
                out.append(" ")
                stats["attr_headers_dropped"] += 1
                stats["ids_dropped_unauthorized"] += 1
                touched = True
            else:
                out.append(span)
            i = close + 1
            continue
        if inner == "none":
            out.append(span)
            i = close + 1
            continue
        if inner.isdigit():
            if not constrain_all or (_is_canonical_mem_id(inner) and inner in valid_ids):
                out.append(span)
            else:
                stats["ids_dropped_unauthorized"] += 1
                touched = True
                out.append(" ")
            i = close + 1
            continue
        hdr_m = re.match(r"^([0-9]+)[ \t\n\r\x0c]+(.+)$", inner, flags=re.DOTALL)
        if hdr_m and _ATTR_KV_RE.search(hdr_m.group(2)):
            if constrain_all:
                lead_id = hdr_m.group(1)
                touched = True
                if _is_canonical_mem_id(lead_id) and lead_id in valid_ids:
                    stats["attr_headers_normalized"] += 1
                    stats["ids_kept"] += 1
                    out.append(f"[mem:{lead_id}]")
                else:
                    stats["attr_headers_dropped"] += 1
                    stats["ids_dropped_unauthorized"] += 1
                    out.append(" ")
            else:
                out.append(span)
            i = close + 1
            continue
        cleaned = re.sub(r"\b(?:mem:|and|or)\b", " ", inner, flags=re.IGNORECASE)
        if not re.fullmatch(r"[\d\s,;/|]+", cleaned):
            if constrain_all:
                stats["attr_headers_dropped"] += 1
                touched = True
                out.append(" ")
            else:
                out.append(span)
            i = close + 1
            continue
        raw_ids = _DIGITS_RE.findall(cleaned)
        if not raw_ids:
            if constrain_all:
                stats["truncated_tails_dropped"] += 1
                touched = True
                out.append(" ")
            else:
                out.append(span)
            i = close + 1
            continue
        stats["brackets_expanded"] += 1
        touched = True
        kept: List[str] = []
        seen_local: Set[str] = set()
        for cid in raw_ids:
            if _is_canonical_mem_id(cid) and cid in valid_ids:
                if cid not in seen_local:
                    kept.append(f"[mem:{cid}]")
                    seen_local.add(cid)
                    stats["ids_kept"] += 1
            else:
                stats["ids_dropped_unauthorized"] += 1
        out.append(" ".join(kept) if kept else " ")
        i = close + 1
    return "".join(out), touched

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

# Bolt E4B KV bytes per token (2 KV heads, group_size=32; matches MongrelKV v1/v2).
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
    When `constrain_all=True` (aggressive stripping), unauthorized well-formed tags,
    copied attribute headers, nested brackets, and truncated unclosed `[mem:...` tails
    are normalized/removed via a non-concatenating fixpoint scanner.
    """
    valid_ids = {str(x) for x in retained_hit_ids if x is not None and _is_canonical_mem_id(str(x))}
    stats = {
        "brackets_expanded": 0,
        "attr_headers_normalized": 0,
        "attr_headers_dropped": 0,
        "ids_kept": 0,
        "ids_dropped_unauthorized": 0,
        "truncated_tails_dropped": 0,
        "modified": 0,
    }
    cur = pred or ""
    touched_any = False
    passes = 8 if constrain_all else 1
    for _p in range(passes):
        nxt, touched = _repair_pass_non_concatenating(
            cur, valid_ids, constrain_all=constrain_all, stats=stats
        )
        if not touched:
            break
        touched_any = True
        if nxt == cur:
            break
        cur = nxt
    if touched_any:
        for _cleanup_pass in range(8):
            cur = re.sub(r"[ \t]{2,}", " ", cur)
            # Never strip whitespace between `[mem` and `:` (prevents `[mem :999]` -> `[mem:999]`).
            cur = re.sub(r"[ \t]+([.,;!?])", r"\1", cur)
            cur = re.sub(r"(?<!\[mem)[ \t]+(:)", r"\1", cur).strip()
            if not constrain_all:
                break
            scrubbed, post_touched = _repair_pass_non_concatenating(
                cur, valid_ids, constrain_all=True, stats=stats
            )
            if not post_touched:
                break
            cur = scrubbed
        else:
            raise RuntimeError("Citation constraint cleanup failed to reach canonical fixpoint")
        if cur != (pred or "").strip():
            stats["modified"] = 1
    return cur, stats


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


def _mean_opt_exact(vals: Sequence[Optional[float]]) -> Optional[float]:
    xs = [float(v) for v in vals if v is not None]
    return (sum(xs) / len(xs)) if xs else None


def analyze_idea2_citation_repair(
    by_arm: Dict[str, List[Dict[str, Any]]],
    gold_by_id: Optional[Dict[str, Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """(a) Replay Codex Idea #2 constrained citation-trie repair per arm.

    Reports strictly separate streams from raw outputs (`prediction_raw`/`score_raw`
    when present in traces, legacy fallback to `prediction`/`score` otherwise):
      - `before` (raw unmodified stream)
      - `after_repair_only` (comma-group expansion only)
      - `after_rust_trie` (exact Rust `CitationAllowlistTrie` parity: preserves
        unauthorized/mixed groups verbatim, normalizes authorized attr headers)
      - `after_trie_constrained` (aggressive stripping/normalization)
    """
    arms_out: Dict[str, Any] = {}
    for arm_name in sorted(by_arm):
        rows = by_arm[arm_name]
        if not rows:
            continue
        is_mem_off = "mem_off" in arm_name
        before_diags: List[Dict[str, Any]] = []
        rep_diags: List[Dict[str, Any]] = []
        rust_diags: List[Dict[str, Any]] = []
        trie_diags: List[Dict[str, Any]] = []

        ans_before: List[Optional[float]] = []
        sym_before: List[Optional[float]] = []
        abs_before: List[Optional[float]] = []
        ans_rep: List[Optional[float]] = []
        sym_rep: List[Optional[float]] = []
        ans_rust: List[Optional[float]] = []
        sym_rust: List[Optional[float]] = []
        abs_rust: List[Optional[float]] = []
        ans_trie: List[Optional[float]] = []
        sym_trie: List[Optional[float]] = []
        abs_trie: List[Optional[float]] = []

        rep_totals: Counter[str] = Counter()
        rust_totals: Counter[str] = Counter()
        trie_totals: Counter[str] = Counter()
        examples: List[Dict[str, Any]] = []

        matched_gold_rows = (
            sum(1 for r in rows if str(r.get("id")) in gold_by_id)
            if gold_by_id is not None
            else 0
        )
        has_complete_gold = (gold_by_id is not None) and (matched_gold_rows == len(rows))
        all_rows_have_raw_score = all(
            ("score_raw" in r and isinstance(r["score_raw"], dict))
            or ("prediction_raw" not in r and "score_raw" not in r)
            for r in rows
        )
        all_rows_have_rust_score = all(
            "score_rust_trie" in r and isinstance(r["score_rust_trie"], dict) for r in rows
        )
        all_rows_have_constrained_score = all(
            "score_raw" in r
            and isinstance(r["score_raw"], dict)
            and "citation_constraint_stats" in r
            and isinstance(r.get("score"), dict)
            for r in rows
        )
        if has_complete_gold:
            rescore_mode = "exact_gold"
        elif gold_by_id is not None:
            rescore_mode = "incomplete_gold"
        else:
            rescore_mode = "trace_only_no_gold"

        for r in rows:
            # P1-05: Always read raw stream from prediction_raw/score_raw when present.
            if "prediction_raw" in r and r["prediction_raw"] is not None:
                pred = str(r["prediction_raw"])
            else:
                pred = str(r.get("prediction") or "")
            if "score_raw" in r and isinstance(r["score_raw"], dict):
                sc_trace_raw: Optional[Dict[str, Any]] = r["score_raw"]
            elif "prediction_raw" not in r and "score_raw" not in r:
                sc_trace_raw = r.get("score") or {}
            else:
                sc_trace_raw = None
            sc_trace_rust = (
                r["score_rust_trie"]
                if "score_rust_trie" in r and isinstance(r["score_rust_trie"], dict)
                else None
            )
            sc_trace_constrained = (
                r["score"]
                if (
                    "score_raw" in r
                    and isinstance(r["score_raw"], dict)
                    and "citation_constraint_stats" in r
                    and isinstance(r.get("score"), dict)
                )
                else None
            )
            allowlist = [] if is_mem_off else list(r.get("retained_hit_ids") or [])
            d0 = compute_citation_diagnostics(pred, allowlist)
            before_diags.append(d0)

            pred_rep, st_rep = _repair_citations(pred, allowlist, constrain_all=False)
            rep_diags.append(compute_citation_diagnostics(pred_rep, allowlist))
            rep_totals.update(st_rep)

            pred_rust, rust_audit = audit_and_repair_citations_rust_parity(pred, allowlist)
            rust_row_invalid = len(rust_audit["unauthorized_citations"]) > 0
            rust_row_malformed = rust_audit["malformed_count"] > 0
            rust_diags.append({
                "invalid_citation": rust_row_invalid,
                "malformed_citation": rust_row_malformed,
                "repeated_citation": compute_citation_diagnostics(pred_rust, allowlist)["repeated_citation"],
            })
            if pred_rust != pred:
                rust_totals["modified"] += 1
            rust_totals["repaired_groups"] += len(rust_audit["repaired_groups"])
            rust_totals["rejected_groups"] += len(rust_audit["rejected_groups"])
            rust_totals["unauthorized_citations"] += len(rust_audit["unauthorized_citations"])
            rust_totals["malformed_count"] += int(rust_audit["malformed_count"])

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

            if has_complete_gold and gold_by_id is not None:
                gold = gold_by_id[str(r.get("id"))]
                s0 = _score_with_gold(gold, pred)
                sr = _score_with_gold(gold, pred_rep)
                su = _score_with_gold(gold, pred_rust)
                st = _score_with_gold(gold, pred_trie)
                ans_before.append(s0["ans_f1"])
                sym_before.append(s0["sym_f1"])
                abs_before.append(s0["abstain_correct"])
                ans_rep.append(sr["ans_f1"])
                sym_rep.append(sr["sym_f1"])
                ans_rust.append(su["ans_f1"])
                sym_rust.append(su["sym_f1"])
                abs_rust.append(su["abstain_correct"])
                ans_trie.append(st["ans_f1"])
                sym_trie.append(st["sym_f1"])
                abs_trie.append(st["abstain_correct"])
            else:
                # P1-05 & NEW P2-02: never mix gold and trace scores, and never fall back
                # across streams. Each stream uses ONLY its own logged score dict.
                if all_rows_have_raw_score and sc_trace_raw is not None:
                    ans_before.append(sc_trace_raw.get("ans_f1"))
                    sym_before.append(sc_trace_raw.get("sym_f1"))
                    abs_before.append(sc_trace_raw.get("abstain_correct"))
                if all_rows_have_rust_score and sc_trace_rust is not None:
                    ans_rust.append(sc_trace_rust.get("ans_f1"))
                    sym_rust.append(sc_trace_rust.get("sym_f1"))
                    abs_rust.append(sc_trace_rust.get("abstain_correct"))
                if all_rows_have_constrained_score and sc_trace_constrained is not None:
                    ans_trie.append(sc_trace_constrained.get("ans_f1"))
                    sym_trie.append(sc_trace_constrained.get("sym_f1"))
                    abs_trie.append(sc_trace_constrained.get("abstain_correct"))

        n = len(rows)

        def _rate(ds: Sequence[Dict[str, Any]], key: str) -> float:
            return round(sum(1 for d in ds if d.get(key)) / max(1, len(ds)), 4)

        def _rate_exact(ds: Sequence[Dict[str, Any]], key: str) -> float:
            return sum(1 for d in ds if d.get(key)) / max(1, len(ds))

        def _count(ds: Sequence[Dict[str, Any]], key: str) -> int:
            return sum(1 for d in ds if d.get(key))

        def _n_scored(vals: Sequence[Optional[float]]) -> int:
            return sum(1 for v in vals if v is not None)

        # Exact raw rust-parity invalid/malformed counts for `before` too:
        before_rust_inv_total = 0
        before_rust_mal_count = 0
        for r in rows:
            pred_b = str(r["prediction_raw"]) if ("prediction_raw" in r and r["prediction_raw"] is not None) else str(r.get("prediction") or "")
            allow_b = [] if is_mem_off else list(r.get("retained_hit_ids") or [])
            _pb, b_audit = audit_and_repair_citations_rust_parity(pred_b, allow_b)
            before_rust_inv_total += len(b_audit["unauthorized_citations"])
            if b_audit["malformed_count"] > 0:
                before_rust_mal_count += 1

        have_before_scores = has_complete_gold or all_rows_have_raw_score
        have_rust_scores = has_complete_gold or all_rows_have_rust_score
        have_trie_scores = has_complete_gold or all_rows_have_constrained_score

        arms_out[arm_name] = {
            "n_queries": n,
            "matched_gold_rows": matched_gold_rows,
            "rescore_mode": rescore_mode,
            "before": {
                "n_queries": n,
                "n_ans_scored": _n_scored(ans_before),
                "n_sym_scored": _n_scored(sym_before),
                "n_abs_scored": _n_scored(abs_before),
                "malformed_citation_rate": _rate(before_diags, "malformed_citation"),
                "malformed_citation_rate_exact": _rate_exact(before_diags, "malformed_citation"),
                "invalid_citation_rate": _rate(before_diags, "invalid_citation"),
                "invalid_citation_rate_exact": _rate_exact(before_diags, "invalid_citation"),
                "invalid_citation_count": _count(before_diags, "invalid_citation"),
                "rust_unauthorized_citation_count": int(before_rust_inv_total),
                "rust_malformed_row_count": int(before_rust_mal_count),
                "rust_malformed_citation_rate_exact": before_rust_mal_count / max(1, n),
                "repeated_citation_rate": _rate(before_diags, "repeated_citation"),
                "ans_f1": _mean_opt(ans_before) if have_before_scores else None,
                "ans_f1_exact": _mean_opt_exact(ans_before) if have_before_scores else None,
                "sym_f1": _mean_opt(sym_before) if have_before_scores else None,
                "sym_f1_exact": _mean_opt_exact(sym_before) if have_before_scores else None,
                "abstention_exact": _mean_opt_exact(abs_before) if have_before_scores else None,
            },
            "after_repair_only": {
                "n_queries": n,
                "n_ans_scored": _n_scored(ans_rep),
                "n_sym_scored": _n_scored(sym_rep),
                "malformed_citation_rate": _rate(rep_diags, "malformed_citation"),
                "invalid_citation_rate": _rate(rep_diags, "invalid_citation"),
                "invalid_citation_count": _count(rep_diags, "invalid_citation"),
                "repeated_citation_rate": _rate(rep_diags, "repeated_citation"),
                "ans_f1": _mean_opt(ans_rep) if has_complete_gold else None,
                "sym_f1": _mean_opt(sym_rep) if has_complete_gold else None,
                "n_modified": int(rep_totals["modified"]),
                "brackets_expanded": int(rep_totals["brackets_expanded"]),
                "ids_kept": int(rep_totals["ids_kept"]),
                "ids_dropped_unauthorized": int(rep_totals["ids_dropped_unauthorized"]),
            },
            "after_rust_trie": {
                "n_queries": n,
                "n_ans_scored": _n_scored(ans_rust),
                "n_sym_scored": _n_scored(sym_rust),
                "n_abs_scored": _n_scored(abs_rust),
                "malformed_citation_rate": _rate(rust_diags, "malformed_citation"),
                "malformed_citation_rate_exact": _rate_exact(rust_diags, "malformed_citation"),
                "invalid_citation_rate": _rate(rust_diags, "invalid_citation"),
                "invalid_citation_rate_exact": _rate_exact(rust_diags, "invalid_citation"),
                "invalid_citation_count": int(rust_totals["unauthorized_citations"]),
                "invalid_citation_row_count": _count(rust_diags, "invalid_citation"),
                "repeated_citation_rate": _rate(rust_diags, "repeated_citation"),
                "ans_f1": _mean_opt(ans_rust) if have_rust_scores else None,
                "ans_f1_exact": _mean_opt_exact(ans_rust) if have_rust_scores else None,
                "sym_f1": _mean_opt(sym_rust) if have_rust_scores else None,
                "sym_f1_exact": _mean_opt_exact(sym_rust) if have_rust_scores else None,
                "abstention_exact": _mean_opt_exact(abs_rust) if have_rust_scores else None,
                "n_modified": int(rust_totals["modified"]),
                "repaired_groups": int(rust_totals["repaired_groups"]),
                "rejected_groups": int(rust_totals["rejected_groups"]),
                "malformed_count_total": int(rust_totals["malformed_count"]),
            },
            "after_trie_constrained": {
                "n_queries": n,
                "n_ans_scored": _n_scored(ans_trie),
                "n_sym_scored": _n_scored(sym_trie),
                "n_abs_scored": _n_scored(abs_trie),
                "malformed_citation_rate": _rate(trie_diags, "malformed_citation"),
                "malformed_citation_rate_exact": _rate_exact(trie_diags, "malformed_citation"),
                "invalid_citation_rate": _rate(trie_diags, "invalid_citation"),
                "invalid_citation_rate_exact": _rate_exact(trie_diags, "invalid_citation"),
                "invalid_citation_count": _count(trie_diags, "invalid_citation"),
                "repeated_citation_rate": _rate(trie_diags, "repeated_citation"),
                "ans_f1": _mean_opt(ans_trie) if have_trie_scores else None,
                "ans_f1_exact": _mean_opt_exact(ans_trie) if have_trie_scores else None,
                "sym_f1": _mean_opt(sym_trie) if have_trie_scores else None,
                "sym_f1_exact": _mean_opt_exact(sym_trie) if have_trie_scores else None,
                "abstention_exact": _mean_opt_exact(abs_trie) if have_trie_scores else None,
                "n_modified": int(trie_totals["modified"]),
                "brackets_expanded": int(trie_totals["brackets_expanded"]),
                "attr_headers_normalized": int(trie_totals["attr_headers_normalized"]),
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
                    if have_trie_scores and _mean_opt(ans_before) is not None and _mean_opt(ans_trie) is not None
                    else None
                ),
                "sym_f1": (
                    round((_mean_opt(sym_trie) or 0.0) - (_mean_opt(sym_before) or 0.0), 4)
                    if have_trie_scores and _mean_opt(sym_before) is not None and _mean_opt(sym_trie) is not None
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


def build_qualify_a2_payload(
    report: Dict[str, Any],
    *,
    arm_name: Optional[str] = None,
    use_trie: bool = True,
    trie_mode: str = "rust",
    gencap_passed: int = 0,
    gencap_total: int = 40,
    unauthorized_leaks: Optional[int] = None,
    warm_ttft_speedup: float = 0.0,
    greedy_tps: float = 0.0,
) -> Dict[str, Any]:
    """Build full-precision JSON matching Rust `src/adaptation_gate.rs` `A2QualificationInput`.

    Fail-closed invariants (Codex R12 P1-05, P1-06, P2-07, P2-08):
    - `unauthorized_leaks` is mandatory (`None` or `< 0` raises `ValueError`).
    - Floats are emitted at full precision (never pre-rounded across gate thresholds).
    - `invalid_citations` is an exact integer violation count (never `round(rate * n)`).
    - Default `trie_mode="rust"` aligns strictly with Rust `CitationAllowlistTrie`
      (mixed/unauthorized groups kept verbatim and counted).
    """
    if unauthorized_leaks is None or int(unauthorized_leaks) < 0:
        raise ValueError(
            "--qualify-unauthorized-leaks is required and must be >= 0 (fail-closed; cannot default to 0)"
        )
    if int(gencap_passed) < 0 or int(gencap_total) < 0 or int(gencap_passed) > int(gencap_total):
        raise ValueError(f"Invalid gencap counts: passed={gencap_passed}, total={gencap_total}")
    i2 = report.get("idea2_citation_trie_repair") or {}
    if not i2:
        raise ValueError("Replay report contains no arms for --emit-qualify-json")
    def _stream_obj(entry: Dict[str, Any]) -> Tuple[str, Dict[str, Any]]:
        if not use_trie:
            return "before", entry["before"]
        if trie_mode == "rust":
            return "after_rust_trie", entry["after_rust_trie"]
        if trie_mode == "aggressive":
            return "after_trie_constrained", entry["after_trie_constrained"]
        raise ValueError(f"Unknown trie_mode={trie_mode!r}; expected 'rust' or 'aggressive'")

    if arm_name:
        if arm_name not in i2:
            raise ValueError(f"--qualify-arm {arm_name!r} not found in report arms: {sorted(i2.keys())}")
        chosen = arm_name
    else:
        cands = [a for a in i2 if "mem_off" not in a and "prompt_text_rag" not in a and "hf_generate_oracle" not in a]
        if not cands:
            cands = sorted(i2.keys())

        def _rank_key(a: str) -> Tuple[int, float, float]:
            entry = i2[a]
            _sn, src = _stream_obj(entry)
            af = src.get("ans_f1_exact")
            sf = src.get("sym_f1_exact")
            complete = 1 if (af is not None and sf is not None and src.get("abstention_exact") is not None) else 0
            return (complete, float(af or 0.0), float(sf or 0.0))

        chosen = max(sorted(cands), key=_rank_key)

    entry = i2[chosen]
    if entry.get("rescore_mode") == "incomplete_gold":
        raise ValueError(
            f"Refusing to emit qualification payload for arm {chosen!r}: incomplete gold coverage "
            f"({entry.get('matched_gold_rows')}/{entry.get('n_queries')} matched rows)"
        )

    stream_name, src = _stream_obj(entry)
    if stream_name == "before":
        # NEW P2-01: derive BOTH invalid_citations and malformed_rate from the same Rust-parity audit.
        inv_count = int(src.get("rust_unauthorized_citation_count", src.get("invalid_citation_count", 0)))
        mal_rate = float(src.get("rust_malformed_citation_rate_exact", src.get("malformed_citation_rate_exact") or 0.0))
    else:
        inv_count = int(src.get("invalid_citation_count", 0))
        mal_rate = float(src.get("malformed_citation_rate_exact") or 0.0)

    # P1-05: Never mix scoring streams or substitute `entry["before"]` metrics.
    sym_f1 = src.get("sym_f1_exact")
    ans_f1 = src.get("ans_f1_exact")
    abst_exact = src.get("abstention_exact")
    missing = [
        name
        for name, val in (("sym_f1_exact", sym_f1), ("ans_f1_exact", ans_f1), ("abstention_exact", abst_exact))
        if val is None
    ]
    if missing:
        raise ValueError(
            f"Refusing to emit qualification payload for arm {chosen!r} stream {stream_name!r}: "
            f"missing stream-native metrics {missing}; provide complete --locked-eval or stream-native scores"
        )

    # NEW P2-02: Require equal denominators across scored streams.
    before_s = entry["before"]
    ref_n_q = before_s.get("n_queries", entry.get("n_queries"))
    ref_denoms = (
        ref_n_q,
        before_s.get("n_ans_scored"),
        before_s.get("n_sym_scored"),
        before_s.get("n_abs_scored"),
    )
    for other_name in ("before", "after_rust_trie", "after_trie_constrained"):
        other = entry.get(other_name)
        if not isinstance(other, dict):
            continue
        other_scored = (
            other.get("n_ans_scored"),
            other.get("n_sym_scored"),
            other.get("n_abs_scored"),
        )
        # Validate any stream that carries scores (and always validate the selected stream and exact_gold).
        if (
            other_name == stream_name
            or entry.get("rescore_mode") == "exact_gold"
            or any((x or 0) > 0 for x in other_scored)
        ):
            cur_denoms = (other.get("n_queries"), *other_scored)
            if cur_denoms != ref_denoms:
                raise ValueError(
                    f"Stream denominator mismatch for arm {chosen!r}: "
                    f"before={ref_denoms} vs {other_name}={cur_denoms}"
                )

    return {
        "candidate_name": chosen,
        "sym_f1": float(sym_f1),
        "ans_f1": float(ans_f1),
        "abstention": float(abst_exact),
        "invalid_citations": inv_count,
        "malformed_rate": mal_rate,
        "unauthorized_leaks": int(unauthorized_leaks),
        "gencap_passed": int(gencap_passed),
        "gencap_total": int(gencap_total),
        "warm_ttft_speedup": float(warm_ttft_speedup),
        "greedy_tps": float(greedy_tps),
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

    abst_by_arm: Dict[str, float] = {}
    for arm_name, rows in by_arm.items():
        vals = [
            float((r.get("score") or {})["abstain_correct"])
            for r in rows
            if (r.get("score") or {}).get("abstain_correct") is not None
        ]
        if vals:
            abst_by_arm[arm_name] = round(sum(vals) / len(vals), 6)

    return {
        "trace_path": str(trace_path),
        "locked_eval_path": str(locked_eval_path) if locked_eval_path else None,
        "total_trace_rows": total_rows,
        "arms": sorted(by_arm.keys()),
        "abstention_accuracy_by_arm": abst_by_arm,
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
    p.add_argument("--emit-qualify-json", default="", help="Optional output path for Rust `--qualify-a2` A2QualificationInput JSON")
    p.add_argument("--qualify-arm", default="", help="Arm name to export in --emit-qualify-json (default: best MongrelKV arm)")
    p.add_argument("--qualify-raw", action="store_true", help="Emit pre-trie raw citation metrics from prediction_raw/score_raw")
    p.add_argument("--qualify-trie-mode", choices=("rust", "aggressive"), default="rust", help="Citation mode for --emit-qualify-json (default: rust parity with CitationAllowlistTrie)")
    p.add_argument("--qualify-gencap-passed", type=int, default=0)
    p.add_argument("--qualify-gencap-total", type=int, default=40)
    p.add_argument("--qualify-unauthorized-leaks", type=int, default=None, help="Measured unauthorized leak count (REQUIRED for --emit-qualify-json; fail-closed)")
    p.add_argument("--qualify-warm-ttft-speedup", type=float, default=0.0)
    p.add_argument("--qualify-greedy-tps", type=float, default=0.0)
    return p


def main() -> int:
    args = build_arg_parser().parse_args()
    locked_p = Path(args.locked_eval) if args.locked_eval else None
    rep = replay_trace_file(Path(args.traces), locked_eval_path=locked_p)
    if args.output_json:
        out_j = Path(args.output_json)
        out_j.parent.mkdir(parents=True, exist_ok=True)
        out_j.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    if args.emit_qualify_json:
        qual = build_qualify_a2_payload(
            rep,
            arm_name=args.qualify_arm or None,
            use_trie=not bool(args.qualify_raw),
            trie_mode=args.qualify_trie_mode,
            gencap_passed=args.qualify_gencap_passed,
            gencap_total=args.qualify_gencap_total,
            unauthorized_leaks=args.qualify_unauthorized_leaks,
            warm_ttft_speedup=args.qualify_warm_ttft_speedup,
            greedy_tps=args.qualify_greedy_tps,
        )
        out_q = Path(args.emit_qualify_json)
        out_q.parent.mkdir(parents=True, exist_ok=True)
        out_q.write_text(json.dumps(qual, indent=2) + "\n", encoding="utf-8")
    md = format_markdown_summary(rep)
    if args.output_md:
        out_m = Path(args.output_md)
        out_m.parent.mkdir(parents=True, exist_ok=True)
        out_m.write_text(md, encoding="utf-8")
    print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
