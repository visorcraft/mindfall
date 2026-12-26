#!/usr/bin/env python3
"""Overlap-aware 6-bucket + residual Suite 2 loss analyzer with optional
shadow Rust-sanitizer parity reporting (mirrors `src/literal_handoff.rs:
sanitize_kv_turn_output` without ever altering primary gate scores).
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple


_BARE_CITE_RE = re.compile(r"^\s*(?:\[mem:\d+\]\s*)+$")
_MEM_CITE_RE = re.compile(r"\[mem:(\d+)\]")
_ABSTAIN_RE = re.compile(
    r"\b(?:cannot determine|insufficient evidence|not found in|no information)\b", re.I
)
_WORD_RE = re.compile(r"[A-Za-z0-9_]+")
_FALLBACK_SYMBOL_RE = re.compile(
    r"(?:[A-Za-z0-9_.-]+/)+[A-Za-z0-9_.-]+"
    r"|\b[A-Za-z_][A-Za-z0-9_]*::[A-Za-z0-9_:]+"
    r"|\b[A-Za-z_][A-Za-z0-9_]*_[A-Za-z0-9_]+\b"
    r"|\b[a-z]+[A-Z][A-Za-z0-9]*\b"
    r"|\b[0-9a-f]{7,40}\b"
)
_MIN_LOOPED_REGION_BYTES = 48

FLAG_NAMES = (
    "gold_missing",
    "gold_retained_span_invisible",
    "gold_in_hits_2_to_8",
    "cap_hit_256",
    "bare_cite",
    "wrong_session",
    "residual",
)

U_SHAPE_SLOT_BUCKETS = (
    "tail_rank0_slot_last",
    "head_rank1_slot0",
    "middle_slots_1_to_n_minus_2",
    "not_retained",
)

TWO_HOP_BUCKET_NAMES = (
    "bucket_1_correct_already",
    "bucket_2_incorrect_right_cite_omitted",
    "bucket_3_incorrect_wrong_cite",
    "bucket_4_incorrect_gold_absent",
    "bucket_5_incorrect_full_info_visible",
)


def reorder_ids_u_shape(ids: Sequence[str]) -> List[str]:
    """Bit-exact `u_shape` physical slot permutation matching `approach2_p57_dual_channel._reorder_packed_hits`.

    For `n=8` retrieval ranks `[0, 1, 2, 3, 4, 5, 6, 7]`:
      physical slots `[0..7]` = `[rank 1, rank 3, rank 5, rank 7, rank 6, rank 4, rank 2, rank 0]`
    so Rank 0 lands at the last physical slot (`Slot n-1`, adjacent to `Question:`) and Rank 1
    lands at `Slot 0` (left edge).
    """
    items = [str(x) for x in ids]
    if len(items) <= 1:
        return items
    out: List[str] = []
    idx = 1
    while idx < len(items):
        out.append(items[idx])
        idx += 2
    even_idx = len(items) - 2 if (len(items) % 2 == 0) else len(items) - 1
    while even_idx >= 0:
        out.append(items[even_idx])
        even_idx -= 2
    return out


def extract_mem_citations(text: str) -> List[str]:
    """Extract deduplicated `[mem:<id>]` numeric IDs in first-seen order."""
    seen: Set[str] = set()
    out: List[str] = []
    for m in _MEM_CITE_RE.finditer(text or ""):
        cid = str(m.group(1))
        if cid not in seen:
            seen.add(cid)
            out.append(cid)
    return out


def _resolve_expected_symbols(locked_row: Dict[str, Any]) -> List[str]:
    explicit = locked_row.get("expected_symbols")
    if explicit:
        return [str(s) for s in explicit if str(s)]
    exp_ans = str(locked_row.get("expected_answer") or "")
    if not exp_ans:
        return []
    try:
        this_dir = str(Path(__file__).resolve().parent)
        if this_dir not in sys.path:
            sys.path.insert(0, this_dir)
        from eval_approach1 import extract_expected_symbols  # type: ignore

        return sorted(str(s) for s in extract_expected_symbols(exp_ans) if str(s))
    except Exception:
        return sorted(set(_FALLBACK_SYMBOL_RE.findall(exp_ans)))


def _slot_bucket_for_index(phys_idx: Optional[int], n_slots: int) -> str:
    if phys_idx is None or n_slots <= 0:
        return "not_retained"
    if phys_idx == n_slots - 1:
        return "tail_rank0_slot_last"
    if phys_idx == 0:
        return "head_rank1_slot0"
    return "middle_slots_1_to_n_minus_2"


def _resolve_rank_and_physical_orders(
    tr: Dict[str, Any],
    manifest_hits: Optional[Sequence[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Separate retrieval rank order (`hit_ids`) from packed physical order (`retained_hit_ids`).

    In `approach2_p57_dual_channel.py`, `hit_ids` preserves retrieval rank order `[rank 0, rank 1, ...]`,
    whereas `retained_hit_ids` records the packed physical order AFTER `u_shape` / `boundary_last`
    reordering. Separating them prevents misclassifying Rank 0 (Slot 7) as rank 8 on `u_shape` traces.
    """
    raw_hit_ids = [str(x) for x in (tr.get("hit_ids") or tr.get("original_hit_ids") or [])]
    if not raw_hit_ids and manifest_hits:
        raw_hit_ids = [str(h.get("doc_id", h.get("id", ""))) for h in manifest_hits if h.get("doc_id", h.get("id", "")) != ""]
    # P2-08: Preserve explicit empty `retained_hit_ids=[]` (do NOT fall back to manifest_hits!).
    has_explicit_retained = ("retained_hit_ids" in tr and tr["retained_hit_ids"] is not None) or (
        "retained_ids" in tr and tr["retained_ids"] is not None
    )
    if has_explicit_retained:
        raw_ret = tr["retained_hit_ids"] if ("retained_hit_ids" in tr and tr["retained_hit_ids"] is not None) else tr["retained_ids"]
        retained_phys = [str(x) for x in raw_ret]
    else:
        retained_phys = (
            [str(h.get("doc_id", h.get("id", ""))) for h in manifest_hits if h.get("doc_id", h.get("id", "")) != ""]
            if manifest_hits
            else []
        )

    if not raw_hit_ids:
        raw_hit_ids = list(retained_phys)

    retained_set = set(retained_phys)
    if raw_hit_ids and retained_phys:
        retained_rank: List[str] = [hid for hid in raw_hit_ids if hid in retained_set]
        seen_r = set(retained_rank)
        for rid in retained_phys:
            if rid not in seen_r:
                retained_rank.append(rid)
                seen_r.add(rid)
    else:
        retained_rank = list(retained_phys)

    u_shape_order = reorder_ids_u_shape(retained_rank)
    explicit_order = str(tr.get("effective_pack_order") or tr.get("pack_order") or "").strip()
    if explicit_order:
        inferred_order = explicit_order
    elif len(retained_rank) >= 2 and retained_phys == u_shape_order:
        inferred_order = "u_shape"
    elif len(retained_rank) >= 3 and retained_phys == list(reversed(retained_rank)):
        inferred_order = "boundary_last"
    elif retained_phys == retained_rank:
        inferred_order = "forward"
    else:
        inferred_order = "custom"

    return {
        "original_hit_ids": raw_hit_ids,
        "retained_rank_ids": retained_rank,
        "retained_physical_ids": retained_phys,
        "u_shape_order": u_shape_order,
        "inferred_pack_order": inferred_order,
    }


def _strip_leading_xml_envelope(text: str) -> Tuple[str, bool]:
    rest = text.lstrip()
    changed = False
    while rest:
        rlow = rest.lower()
        if rlow.startswith("<mem_result") or rlow.startswith("<mem_query"):
            gt = rest.find(">")
            if gt >= 0:
                rest = rest[gt + 1 :].lstrip()
                changed = True
                continue
            return "", True
        if rlow.startswith("</mem_result>"):
            rest = rest[len("</mem_result>") :].lstrip()
            changed = True
            continue
        if rlow.startswith("</mem_query>"):
            rest = rest[len("</mem_query>") :].lstrip()
            changed = True
            continue
        break
    out = rest
    for tag in ("</mem_result>", "</mem_query>"):
        t = out.rstrip()
        if t.lower().endswith(tag):
            out = t[: -len(tag)].rstrip()
            changed = True
    return out, changed


def _collapse_trailing_semicolon_repeats(text: str) -> Tuple[str, bool]:
    if ";" not in text:
        return text, False
    raw_parts = text.split(";")
    if len(raw_parts) < 2 or not raw_parts[-1].strip():
        return text, False
    keep_end = len(raw_parts)
    embedded_long_repeat = False
    while keep_end >= 2:
        prev = raw_parts[keep_end - 2].strip()
        curr = raw_parts[keep_end - 1].strip()
        if prev == curr:
            keep_end -= 1
        elif (
            keep_end == len(raw_parts)
            and len(curr) >= 4
            and len(prev) > len(curr)
            and prev.lower().startswith(curr.lower())
        ):
            keep_end -= 1
        elif len(curr) >= 6 and len(prev) > len(curr) and prev.endswith(curr):
            prefix = prev[: len(prev) - len(curr)]
            if prefix and (prefix[-1].isspace() or prefix[-1] in ":,-([\"'"):
                keep_end -= 1
                if len(curr) >= 12:
                    embedded_long_repeat = True
            break
        else:
            break
    removed = len(raw_parts) - keep_end
    if removed == 0 or (removed < 2 and not embedded_long_repeat):
        return text, False
    return ";".join(raw_parts[:keep_end]).rstrip(), True


def _collapse_periodic_tail_loop(text: str) -> Tuple[str, bool]:
    b = text.encode("utf-8")
    total = len(b)
    if total < 12 + _MIN_LOOPED_REGION_BYTES:
        return text, False
    max_period = min(160, total // 3)
    best: Optional[Tuple[int, int, int]] = None  # (cut_end, reps, period)
    for period in range(4, max_period + 1):
        max_rem = min(period, max(0, total - 3 * period))
        for rem in range(0, max_rem + 1):
            aligned_end = total - rem
            if aligned_end < 3 * period:
                break
            unit = b[aligned_end - period : aligned_end]
            has_alnum = any((48 <= x <= 57) or (65 <= x <= 90) or (97 <= x <= 122) for x in unit)
            has_sep = any(
                x in (9, 10, 11, 12, 13, 32)
                or ((33 <= x <= 47 or 58 <= x <= 64 or 91 <= x <= 96 or 123 <= x <= 126) and x != 95)
                for x in unit
            )
            if not has_alnum or not has_sep:
                continue
            if rem > 0 and b[aligned_end:total] != unit[:rem]:
                continue
            # Ensure UTF-8 boundary validity matching Rust is_char_boundary
            try:
                b[:aligned_end].decode("utf-8")
                b[: aligned_end - period].decode("utf-8")
            except UnicodeDecodeError:
                continue
            reps = 1
            pos = aligned_end - period
            while pos >= period and b[pos - period : pos] == unit:
                pos -= period
                reps += 1
            if reps >= 3:
                cut_end = pos + period
                if total - cut_end < _MIN_LOOPED_REGION_BYTES:
                    continue
                try:
                    b[:cut_end].decode("utf-8")
                except UnicodeDecodeError:
                    continue
                if best is None or cut_end < best[0] or (cut_end == best[0] and reps > best[1]):
                    best = (cut_end, reps, period)
    if best is None:
        return text, False
    cut_end, _, period = best
    if cut_end < total and b[cut_end : cut_end + 1] == b"`":
        cut_end += 1
    elif cut_end < total and chr(b[cut_end - 1]).isalnum() and chr(b[cut_end]).isalnum():
        while cut_end < total and (chr(b[cut_end]).isalnum() or b[cut_end : cut_end + 1] == b"_"):
            cut_end += 1
        if cut_end < total and b[cut_end : cut_end + 1] == b"`":
            cut_end += 1
    head_s = b[:cut_end].decode("utf-8", errors="ignore")
    ends_clean = head_s.endswith(("\n", ".", "!", "?", "`")) or (
        len(head_s) >= 2 and head_s[-1] in "\"'" and head_s[-2] in ".!?"
    )
    if not ends_clean and cut_end < total:
        scan_limit = min(total, cut_end + period)
        tail_s = b[cut_end:scan_limit].decode("utf-8", errors="ignore")
        offset = cut_end
        for ch in tail_s:
            offset += len(ch.encode("utf-8"))
            if ch in "\n.!?":
                if ch != "\n" and offset < total and b[offset : offset + 1] in (b'"', b"'"):
                    offset += 1
                cut_end = offset
                break
    cleaned = b[:cut_end].decode("utf-8", errors="ignore").rstrip(" \t\r\n,")
    return cleaned, True


def sanitize_kv_turn_output_py(text: str) -> Tuple[str, Dict[str, Any]]:
    """Python mirror of Rust `src/literal_handoff.rs::sanitize_kv_turn_output`."""
    orig_bytes = len(text.encode("utf-8"))
    after_echo, stripped_protocol_echo = _strip_leading_xml_envelope(text)
    after_semi, trimmed_semicolon_repeat = _collapse_trailing_semicolon_repeats(after_echo)
    after_loop, trimmed_tail_loop = _collapse_periodic_tail_loop(after_semi)
    return after_loop, {
        "stripped_protocol_echo": stripped_protocol_echo,
        "trimmed_semicolon_repeat": trimmed_semicolon_repeat,
        "trimmed_tail_loop": trimmed_tail_loop,
        "original_bytes": orig_bytes,
        "sanitized_bytes": len(after_loop.encode("utf-8")),
    }


def _token_f1_simple(pred: str, gold: str) -> float:
    p_toks = [t.lower() for t in _WORD_RE.findall(pred or "")]
    g_toks = [t.lower() for t in _WORD_RE.findall(gold or "")]
    if not g_toks:
        return 1.0 if not p_toks else 0.0
    if not p_toks:
        return 0.0
    pc = Counter(p_toks)
    gc = Counter(g_toks)
    overlap = sum(min(pc[k], gc[k]) for k in pc)
    if overlap == 0:
        return 0.0
    return 2.0 * overlap / float(len(p_toks) + len(g_toks))


def _extract_gold_tokens(expected_answer: str) -> List[str]:
    stop = {
        "the", "and", "for", "that", "with", "this", "from", "are", "was", "were",
        "have", "has", "had", "not", "but", "you", "your", "can", "will", "into",
    }
    toks = [t.lower() for t in re.findall(r"[A-Za-z0-9_]{3,}", expected_answer or "")]
    toks.extend(re.findall(r"(?<![A-Za-z0-9_])\d[\d.,:/-]*(?![A-Za-z0-9_])", expected_answer or ""))
    return [t for t in dict.fromkeys(toks) if t not in stop]


def _span_visible(text: str, expected_answer: str, expected_symbols: Sequence[str]) -> bool:
    if not text:
        return False
    if expected_symbols:
        return all(s in text for s in expected_symbols)
    toks = _extract_gold_tokens(expected_answer)
    if not toks:
        return True
    low = text.lower()
    hits = sum(1 for t in toks if t in low)
    return hits >= max(1, int(round(0.5 * len(toks))))


def _hit_is_truncated(hit: Dict[str, Any]) -> bool:
    if bool(hit.get("truncated")):
        return True
    if int(hit.get("omitted_bytes") or 0) > 0:
        return True
    content = str(hit.get("content") or "")
    full_bytes = int(hit.get("full_content_bytes") or 0)
    if full_bytes > 0 and len(content.encode("utf-8")) < full_bytes:
        return True
    stripped = content.rstrip()
    if stripped.endswith(("...", "[truncated]", "[omitted]")):
        return True
    if len(content) >= 1790:
        return True
    return False


def classify_trace_row(
    tr: Dict[str, Any],
    locked_row: Dict[str, Any],
    manifest_hits: Optional[Sequence[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    pred = str(tr.get("prediction") or tr.get("prediction_raw") or "")
    sc = tr.get("score") or {}
    diag = tr.get("diagnostics") or {}

    ans_f1 = float(sc.get("ans_f1", sc.get("answer_token_f1", tr.get("ans_f1", 0.0))) or 0.0)
    is_gold_abstain = bool(locked_row.get("abstain", sc.get("abstain", False)))
    if "abstain_fp" in sc:
        is_fp_refusal = bool(int(sc.get("abstain_fp", 0) or 0) > 0)
    else:
        pred_abstain = bool(sc.get("predicted_abstain", False)) or bool(_ABSTAIN_RE.search(pred))
        is_fp_refusal = (not is_gold_abstain) and pred_abstain

    gold_ids = {str(x) for x in (locked_row.get("gold_ids") or [])}
    order_info = _resolve_rank_and_physical_orders(tr, manifest_hits)
    retained_rank_ids = order_info["retained_rank_ids"]

    gold_rank: Optional[int] = None
    for idx, rid in enumerate(retained_rank_ids, start=1):
        if rid in gold_ids:
            gold_rank = idx
            break

    joined_doc = ""
    if manifest_hits:
        ret_set = set(retained_rank_ids)
        used_hits = (
            [h for h in manifest_hits if str(h.get("doc_id", h.get("id", ""))) in ret_set]
            if ret_set
            else list(manifest_hits)
        )
        joined_doc = "\n".join(str(h.get("content") or "") for h in used_hits)
    elif tr.get("doc_txt"):
        joined_doc = str(tr["doc_txt"])

    exp_ans = str(locked_row.get("expected_answer") or "")
    exp_syms = _resolve_expected_symbols(locked_row)
    gen_toks = int(diag.get("generated_token_count", tr.get("gen_tokens", 0)) or 0)
    max_tok_reached = bool(diag.get("max_tokens_reached", False)) or (
        str(diag.get("stop_reason") or "") == "max_new_tokens"
    )
    low_div = bool(diag.get("low_diversity", tr.get("low_diversity_loop", False)))
    is_bare_cite = bool(_BARE_CITE_RE.match(pred))

    flags: Dict[str, bool] = {k: False for k in FLAG_NAMES}
    if not is_gold_abstain:
        if gold_ids and gold_rank is None:
            flags["gold_missing"] = True
        if gold_rank is not None and joined_doc and not _span_visible(joined_doc, exp_ans, exp_syms):
            flags["gold_retained_span_invisible"] = True
        if gold_rank is not None and 2 <= gold_rank <= 8:
            flags["gold_in_hits_2_to_8"] = True
        if max_tok_reached or gen_toks >= 250 or low_div:
            flags["cap_hit_256"] = True
        if is_bare_cite:
            flags["bare_cite"] = True
        is_failure = is_fp_refusal or ans_f1 < 0.50
        if (
            is_failure
            and gold_rank == 1
            and not flags["gold_retained_span_invisible"]
            and not flags["cap_hit_256"]
            and not flags["bare_cite"]
        ):
            flags["wrong_session"] = True
        if is_failure and not any(flags[k] for k in FLAG_NAMES[:-1]):
            flags["residual"] = True

    active = [k for k in FLAG_NAMES if flags[k]]
    primary = "gold_abstain_row" if is_gold_abstain else (active[0] if active else "clean_pass")

    return {
        "flags": flags,
        "active_flags": active,
        "primary_bucket": primary,
        "ans_f1": ans_f1,
        "ans_loss": max(0.0, 1.0 - ans_f1),
        "fp_refusal": is_fp_refusal,
        "gold_abstain": is_gold_abstain,
        "gold_rank": gold_rank,
    }


def classify_cmi_pathway_row(
    tr: Dict[str, Any],
    locked_row: Dict[str, Any],
    manifest_hits: Optional[Sequence[Dict[str, Any]]] = None,
    *,
    ans_success_threshold: float = 0.50,
) -> Dict[str, Any]:
    """Compute CMI (`arXiv:2608.07622v4` §3.3, `#534` P2) `(T, C, CE, PO, P(A|T,C))` row metrics
    stratified by `u_shape` physical slot placement.
    """
    pred = str(tr.get("prediction") or tr.get("prediction_raw") or "")
    sc = tr.get("score") or {}
    ans_f1 = float(sc.get("ans_f1", sc.get("answer_token_f1", tr.get("ans_f1", 0.0))) or 0.0)
    sym_raw = sc.get("sym_f1")
    sym_f1: Optional[float] = float(sym_raw) if sym_raw is not None else None
    is_gold_abstain = bool(locked_row.get("abstain", sc.get("abstain", False)))
    if "abstain_fp" in sc:
        is_fp_refusal = bool(int(sc.get("abstain_fp", 0) or 0) > 0)
    else:
        pred_abstain = bool(sc.get("predicted_abstain", False)) or bool(_ABSTAIN_RE.search(pred))
        is_fp_refusal = (not is_gold_abstain) and pred_abstain

    gold_ids = {str(x) for x in (locked_row.get("gold_ids") or [])}
    stale_ids = {str(x) for x in (locked_row.get("stale_ids") or [])} - gold_ids
    order_info = _resolve_rank_and_physical_orders(tr, manifest_hits)
    retained_rank = order_info["retained_rank_ids"]
    retained_phys = order_info["retained_physical_ids"]
    u_shape_order = order_info["u_shape_order"]

    r_plus: Optional[int] = None
    best_gold_id: Optional[str] = None
    r_c: Optional[int] = None
    r_c_stale: Optional[int] = None
    for idx, rid in enumerate(retained_rank, start=1):
        if rid in gold_ids:
            if r_plus is None:
                r_plus = idx
                best_gold_id = rid
        else:
            if r_c is None:
                r_c = idx
            if rid in stale_ids and r_c_stale is None:
                r_c_stale = idx

    T = 1 if r_plus is not None else 0
    C = 1 if r_c is not None else 0
    CE = T * C
    PO = 1 if (T == 1 and (C == 0 or (r_plus is not None and r_c is not None and r_plus < r_c))) else 0

    has_explicit_stale = bool(stale_ids)
    C_stale = 1 if r_c_stale is not None else 0
    CE_stale = T * C_stale
    PO_stale = (
        1
        if (
            T == 1
            and (C_stale == 0 or (r_plus is not None and r_c_stale is not None and r_plus < r_c_stale))
        )
        else 0
    )

    n_slots = len(u_shape_order)
    u_slot_idx: Optional[int] = (
        u_shape_order.index(best_gold_id) if (best_gold_id is not None and best_gold_id in u_shape_order) else None
    )
    u_slot_bucket = _slot_bucket_for_index(u_slot_idx, n_slots)

    actual_slot_idx: Optional[int] = (
        retained_phys.index(best_gold_id)
        if (best_gold_id is not None and best_gold_id in retained_phys)
        else None
    )
    actual_slot_bucket = _slot_bucket_for_index(actual_slot_idx, len(retained_phys))

    A = 1 if ((not is_fp_refusal) and ans_f1 >= float(ans_success_threshold)) else 0

    return {
        "domain": str(locked_row.get("domain", sc.get("domain", "unknown"))),
        "gold_abstain": is_gold_abstain,
        "T": T,
        "C": C,
        "CE": CE,
        "PO": PO,
        "r_plus": r_plus,
        "r_c": r_c,
        "has_explicit_stale": has_explicit_stale,
        "C_stale": C_stale,
        "CE_stale": CE_stale,
        "PO_stale": PO_stale,
        "A": A,
        "ans_f1": ans_f1,
        "sym_f1": sym_f1,
        "fp_refusal": is_fp_refusal,
        "u_shape_slot_idx": u_slot_idx,
        "u_shape_n_slots": n_slots,
        "u_shape_slot_bucket": u_slot_bucket,
        "actual_physical_slot_idx": actual_slot_idx,
        "actual_physical_slot_bucket": actual_slot_bucket,
        "inferred_pack_order": order_info["inferred_pack_order"],
    }


def _mean_opt(vals: Sequence[float]) -> Optional[float]:
    if not vals:
        return None
    return round(sum(vals) / float(len(vals)), 5)


def _summarize_cmi_subset(items: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    ans_items = [it for it in items if not it["gold_abstain"]]
    n_abs = len(items) - len(ans_items)
    n = len(ans_items)
    if n == 0:
        return {
            "n_answerable": 0,
            "n_gold_abstain": n_abs,
            "P_T": None,
            "P_C": None,
            "CE": None,
            "PO": None,
            "PO_given_T": None,
            "P_A": None,
            "P_A_given_T": None,
            "P_A_given_T_C": None,
            "P_A_given_T_PO1": None,
            "P_A_given_T_PO0": None,
            "mean_ans_f1": None,
            "mean_ans_f1_given_T": None,
            "mean_ans_f1_given_T_C": None,
            "mean_ans_f1_given_T_PO1": None,
            "mean_ans_f1_given_T_PO0": None,
            "mean_sym_f1_given_T_PO1": None,
            "mean_sym_f1_given_T_PO0": None,
            "fp_refusal_rate_given_T_PO1": None,
            "fp_refusal_rate_given_T_PO0": None,
            "by_u_shape_slot": {},
            "by_u_shape_physical_slot_index": {},
            "pack_order_counts": {},
            "explicit_stale_subset": {"n": 0},
        }

    t_rows = [it for it in ans_items if it["T"] == 1]
    tc_rows = [it for it in ans_items if it["CE"] == 1]
    t_po1_rows = [it for it in t_rows if it["PO"] == 1]
    t_po0_rows = [it for it in t_rows if it["PO"] == 0]

    by_slot: Dict[str, Any] = {}
    for bucket in U_SHAPE_SLOT_BUCKETS:
        sub = [it for it in ans_items if it["u_shape_slot_bucket"] == bucket]
        if not sub:
            continue
        sym_vals = [it["sym_f1"] for it in sub if it["sym_f1"] is not None]
        by_slot[bucket] = {
            "n": len(sub),
            "share": round(len(sub) / float(n), 5),
            "PO_rate": _mean_opt([float(it["PO"]) for it in sub]),
            "P_A": _mean_opt([float(it["A"]) for it in sub]),
            "mean_ans_f1": _mean_opt([float(it["ans_f1"]) for it in sub]),
            "mean_sym_f1": _mean_opt([float(v) for v in sym_vals]),
            "fp_refusal_rate": _mean_opt([1.0 if it["fp_refusal"] else 0.0 for it in sub]),
        }

    by_phys_idx: Dict[str, Any] = {}
    phys_groups: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for it in ans_items:
        k = (
            f"slot_{it['u_shape_slot_idx']}"
            if it["u_shape_slot_idx"] is not None
            else "not_retained"
        )
        phys_groups[k].append(it)
    for k in sorted(phys_groups.keys()):
        sub = phys_groups[k]
        sym_vals = [it["sym_f1"] for it in sub if it["sym_f1"] is not None]
        by_phys_idx[k] = {
            "n": len(sub),
            "PO_rate": _mean_opt([float(it["PO"]) for it in sub]),
            "P_A": _mean_opt([float(it["A"]) for it in sub]),
            "mean_ans_f1": _mean_opt([float(it["ans_f1"]) for it in sub]),
            "mean_sym_f1": _mean_opt([float(v) for v in sym_vals]),
        }

    stale_rows = [it for it in ans_items if it["has_explicit_stale"]]
    if stale_rows:
        st_t = [it for it in stale_rows if it["T"] == 1]
        st_tc = [it for it in stale_rows if it["CE_stale"] == 1]
        st_po1 = [it for it in st_t if it["PO_stale"] == 1]
        st_po0 = [it for it in st_t if it["PO_stale"] == 0]
        stale_summary: Dict[str, Any] = {
            "n": len(stale_rows),
            "P_T": _mean_opt([float(it["T"]) for it in stale_rows]),
            "P_C_stale": _mean_opt([float(it["C_stale"]) for it in stale_rows]),
            "CE_stale": _mean_opt([float(it["CE_stale"]) for it in stale_rows]),
            "PO_stale": _mean_opt([float(it["PO_stale"]) for it in stale_rows]),
            "P_A_given_T_C_stale": _mean_opt([float(it["A"]) for it in st_tc]),
            "P_A_given_T_PO_stale_1": _mean_opt([float(it["A"]) for it in st_po1]),
            "P_A_given_T_PO_stale_0": _mean_opt([float(it["A"]) for it in st_po0]),
            "mean_ans_f1_given_T_C_stale": _mean_opt([float(it["ans_f1"]) for it in st_tc]),
        }
    else:
        stale_summary = {"n": 0}

    return {
        "n_answerable": n,
        "n_gold_abstain": n_abs,
        "P_T": _mean_opt([float(it["T"]) for it in ans_items]),
        "P_C": _mean_opt([float(it["C"]) for it in ans_items]),
        "CE": _mean_opt([float(it["CE"]) for it in ans_items]),
        "PO": _mean_opt([float(it["PO"]) for it in ans_items]),
        "PO_given_T": _mean_opt([float(it["PO"]) for it in t_rows]),
        "P_A": _mean_opt([float(it["A"]) for it in ans_items]),
        "P_A_given_T": _mean_opt([float(it["A"]) for it in t_rows]),
        "P_A_given_T_C": _mean_opt([float(it["A"]) for it in tc_rows]),
        "P_A_given_T_PO1": _mean_opt([float(it["A"]) for it in t_po1_rows]),
        "P_A_given_T_PO0": _mean_opt([float(it["A"]) for it in t_po0_rows]),
        "n_T": len(t_rows),
        "n_T_C": len(tc_rows),
        "n_T_PO1": len(t_po1_rows),
        "n_T_PO0": len(t_po0_rows),
        "mean_ans_f1": _mean_opt([float(it["ans_f1"]) for it in ans_items]),
        "mean_ans_f1_given_T": _mean_opt([float(it["ans_f1"]) for it in t_rows]),
        "mean_ans_f1_given_T_C": _mean_opt([float(it["ans_f1"]) for it in tc_rows]),
        "mean_ans_f1_given_T_PO1": _mean_opt([float(it["ans_f1"]) for it in t_po1_rows]),
        "mean_ans_f1_given_T_PO0": _mean_opt([float(it["ans_f1"]) for it in t_po0_rows]),
        "mean_sym_f1_given_T_PO1": _mean_opt(
            [float(it["sym_f1"]) for it in t_po1_rows if it["sym_f1"] is not None]
        ),
        "mean_sym_f1_given_T_PO0": _mean_opt(
            [float(it["sym_f1"]) for it in t_po0_rows if it["sym_f1"] is not None]
        ),
        "fp_refusal_rate_given_T_PO1": _mean_opt(
            [1.0 if it["fp_refusal"] else 0.0 for it in t_po1_rows]
        ),
        "fp_refusal_rate_given_T_PO0": _mean_opt(
            [1.0 if it["fp_refusal"] else 0.0 for it in t_po0_rows]
        ),
        "by_u_shape_slot": by_slot,
        "by_u_shape_physical_slot_index": by_phys_idx,
        "pack_order_counts": dict(Counter(it["inferred_pack_order"] for it in ans_items)),
        "explicit_stale_subset": stale_summary,
    }


def summarize_cmi_pathway(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    out = _summarize_cmi_subset(rows)
    by_dom: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for it in rows:
        by_dom[str(it.get("domain", "unknown"))].append(it)
    out["by_domain"] = {
        dom: _summarize_cmi_subset(sub) for dom, sub in sorted(by_dom.items())
    }
    return out


def classify_two_hop_recoverability_row(
    tr: Dict[str, Any],
    locked_row: Dict[str, Any],
    manifest_hits: Optional[Sequence[Dict[str, Any]]] = None,
    *,
    ans_success_threshold: float = 0.50,
    sym_success_threshold: float = 0.50,
    require_sym_for_correct: bool = True,
) -> Dict[str, Any]:
    """Offline MECE 5-bucket `[mem:<id>]` 2-hop recoverability audit (`#542` Finding 2 + `#557` §4).

    Partitions answerable rows strictly into:
      1. `bucket_1_correct_already`
      2. `bucket_2_incorrect_right_cite_omitted` (exact 2-hop recoverable ceiling `T ∩ C ∩ U`)
      3. `bucket_3_incorrect_wrong_cite` (gold retained, wrong/missing `[mem:<id>]` citation)
      4. `bucket_4_incorrect_gold_absent` (gold absent from retained pack: never retrieved vs budget-dropped)
      5. `bucket_5_incorrect_full_info_visible` (gold cited, full relevant span already visible)

    Always reported strictly separately from 1-shot 9/9 qualification gates.
    """
    pred = str(tr.get("prediction") or tr.get("prediction_raw") or "")
    sc = tr.get("score") or {}
    ans_f1 = float(sc.get("ans_f1", sc.get("answer_token_f1", tr.get("ans_f1", 0.0))) or 0.0)
    sym_raw = sc.get("sym_f1")
    sym_f1: Optional[float] = float(sym_raw) if sym_raw is not None else None
    is_gold_abstain = bool(locked_row.get("abstain", sc.get("abstain", False)))
    if "abstain_fp" in sc:
        is_fp_refusal = bool(int(sc.get("abstain_fp", 0) or 0) > 0)
    else:
        pred_abstain = bool(sc.get("predicted_abstain", False)) or bool(_ABSTAIN_RE.search(pred))
        is_fp_refusal = (not is_gold_abstain) and pred_abstain

    exp_ans = str(locked_row.get("expected_answer") or "")
    exp_syms = _resolve_expected_symbols(locked_row)
    has_expected_symbols = bool(exp_syms) or (sym_f1 is not None)
    eff_sym = 0.0 if sym_f1 is None else sym_f1
    is_correct = (
        (not is_fp_refusal)
        and ans_f1 >= float(ans_success_threshold)
        and ((not (require_sym_for_correct and has_expected_symbols)) or eff_sym >= float(sym_success_threshold))
    )

    gold_ids = {str(x) for x in (locked_row.get("gold_ids") or [])}
    order_info = _resolve_rank_and_physical_orders(tr, manifest_hits)
    orig_hit_set = set(order_info["original_hit_ids"])
    retained_ids = order_info["retained_rank_ids"]
    retained_set = set(retained_ids)

    gold_in_retained = bool(gold_ids & retained_set) if gold_ids else False
    gold_in_original = bool(gold_ids & orig_hit_set) if gold_ids else False
    gold_dropped_by_budget = (not gold_in_retained) and gold_in_original

    cited_ids = extract_mem_citations(pred)
    valid_cited_ids = [cid for cid in cited_ids if cid in retained_set]
    cited_gold_ids = [cid for cid in valid_cited_ids if cid in gold_ids]
    cited_gold = bool(cited_gold_ids)

    orig_toks = int(tr.get("original_doc_tokens") or 0)
    ret_toks = int(tr.get("retained_doc_tokens") or 0)
    pack_was_truncated = bool(tr.get("was_truncated")) or (orig_toks > ret_toks > 0)

    hits_by_id: Dict[str, Dict[str, Any]] = {}
    for h in (manifest_hits or ()):
        hid = str(h.get("doc_id", h.get("id", "")))
        if hid:
            hits_by_id[hid] = h

    any_cited_hit_truncated = any(
        _hit_is_truncated(hits_by_id[cid]) for cid in valid_cited_ids if cid in hits_by_id
    )
    would_trigger_2hop = bool(valid_cited_ids) and (pack_was_truncated or any_cited_hit_truncated)

    manifest_available = False
    manifest_span_omitted = False
    if cited_gold:
        cited_gold_texts = [
            str(hits_by_id[cid].get("content") or "")
            for cid in cited_gold_ids
            if cid in hits_by_id
        ]
        if cited_gold_texts:
            manifest_available = True
            joined_cited_gold = "\n".join(cited_gold_texts)
            manifest_span_omitted = not _span_visible(joined_cited_gold, exp_ans, exp_syms)
        elif tr.get("doc_txt"):
            manifest_available = True
            manifest_span_omitted = not _span_visible(str(tr["doc_txt"]), exp_ans, exp_syms)

    # Decisive omission: confirmed span absence in manifest hit OR budget compaction truncated the pack.
    decisive_info_omitted = bool(manifest_span_omitted or pack_was_truncated)

    bucket: str
    sub_reason: str
    if is_gold_abstain:
        bucket = "gold_abstain_row"
        sub_reason = "gold_abstain"
    elif is_correct:
        bucket = "bucket_1_correct_already"
        sub_reason = "redundant_trigger_risk" if would_trigger_2hop else "no_trigger"
    elif gold_ids and not gold_in_retained:
        bucket = "bucket_4_incorrect_gold_absent"
        sub_reason = "dropped_by_pack_budget" if gold_dropped_by_budget else "never_retrieved"
    elif cited_gold and decisive_info_omitted:
        bucket = "bucket_2_incorrect_right_cite_omitted"
        if manifest_span_omitted:
            sub_reason = "manifest_span_omitted"
        elif manifest_available:
            sub_reason = "pack_truncated_only"
        else:
            sub_reason = "pack_truncated_no_manifest"
    elif not cited_gold:
        bucket = "bucket_3_incorrect_wrong_cite"
        sub_reason = "cited_wrong_id" if valid_cited_ids else "no_valid_cite_emitted"
    else:
        bucket = "bucket_5_incorrect_full_info_visible"
        sub_reason = "full_info_visible_reading_miss"

    return {
        "domain": str(locked_row.get("domain", sc.get("domain", "unknown"))),
        "gold_abstain": is_gold_abstain,
        "bucket": bucket,
        "sub_reason": sub_reason,
        "is_correct": is_correct,
        "has_expected_symbols": has_expected_symbols,
        "ans_f1": ans_f1,
        "sym_f1": sym_f1,
        "fp_refusal": is_fp_refusal,
        "gold_in_retained": gold_in_retained,
        "gold_dropped_by_budget": gold_dropped_by_budget,
        "cited_ids": cited_ids,
        "valid_cited_ids": valid_cited_ids,
        "cited_gold_ids": cited_gold_ids,
        "pack_was_truncated": pack_was_truncated,
        "any_cited_hit_truncated": any_cited_hit_truncated,
        "would_trigger_2hop": would_trigger_2hop,
        "manifest_available": manifest_available,
        "manifest_span_omitted": manifest_span_omitted,
    }


def _summarize_two_hop_subset(items: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    ans_items = [it for it in items if not it["gold_abstain"]]
    n_abs = len(items) - len(ans_items)
    n = len(ans_items)
    if n == 0:
        return {
            "n_answerable": 0,
            "n_gold_abstain": n_abs,
            "separate_from_1shot_9_of_9": True,
            "buckets": {b: {"count": 0, "rate": None} for b in TWO_HOP_BUCKET_NAMES},
        }

    bucket_counts = Counter(it["bucket"] for it in ans_items)
    buckets_out: Dict[str, Any] = {}
    for b in TWO_HOP_BUCKET_NAMES:
        cnt = int(bucket_counts.get(b, 0))
        buckets_out[b] = {
            "count": cnt,
            "rate": round(cnt / float(n), 5),
        }

    b1 = [it for it in ans_items if it["bucket"] == "bucket_1_correct_already"]
    b2 = [it for it in ans_items if it["bucket"] == "bucket_2_incorrect_right_cite_omitted"]
    b3 = [it for it in ans_items if it["bucket"] == "bucket_3_incorrect_wrong_cite"]
    b4 = [it for it in ans_items if it["bucket"] == "bucket_4_incorrect_gold_absent"]
    b5 = [it for it in ans_items if it["bucket"] == "bucket_5_incorrect_full_info_visible"]

    b1_trig = sum(1 for it in b1 if it["would_trigger_2hop"])
    b2_manifest_omitted = sum(1 for it in b2 if it["sub_reason"] == "manifest_span_omitted")
    b2_pack_trunc_only = sum(1 for it in b2 if it["sub_reason"] != "manifest_span_omitted")
    b2_trig = sum(1 for it in b2 if it["would_trigger_2hop"])
    b3_wrong_id = sum(1 for it in b3 if it["sub_reason"] == "cited_wrong_id")
    b3_no_cite = sum(1 for it in b3 if it["sub_reason"] == "no_valid_cite_emitted")
    b3_trig = sum(1 for it in b3 if it["would_trigger_2hop"])
    b4_never = sum(1 for it in b4 if it["sub_reason"] == "never_retrieved")
    b4_budget = sum(1 for it in b4 if it["sub_reason"] == "dropped_by_pack_budget")
    b5_trig = sum(1 for it in b5 if it["would_trigger_2hop"])
    total_trig = b1_trig + b2_trig + b3_trig + b5_trig + sum(1 for it in b4 if it["would_trigger_2hop"])

    cur_ans = sum(float(it["ans_f1"]) for it in ans_items) / float(n)
    ub_ans = (
        sum(1.0 if it["bucket"] == "bucket_2_incorrect_right_cite_omitted" else float(it["ans_f1"]) for it in ans_items)
        / float(n)
    )
    ub_ans_trig_eligible = (
        sum(
            1.0
            if (it["bucket"] == "bucket_2_incorrect_right_cite_omitted" and it["would_trigger_2hop"])
            else float(it["ans_f1"])
            for it in ans_items
        )
        / float(n)
    )
    sym_items = [it for it in ans_items if it["sym_f1"] is not None]
    if sym_items:
        cur_sym: Optional[float] = round(
            sum(float(it["sym_f1"]) for it in sym_items) / float(len(sym_items)), 5
        )
        ub_sym: Optional[float] = round(
            sum(
                1.0 if it["bucket"] == "bucket_2_incorrect_right_cite_omitted" else float(it["sym_f1"])
                for it in sym_items
            )
            / float(len(sym_items)),
            5,
        )
        ub_sym_trig_eligible: Optional[float] = round(
            sum(
                1.0
                if (it["bucket"] == "bucket_2_incorrect_right_cite_omitted" and it["would_trigger_2hop"])
                else float(it["sym_f1"])
                for it in sym_items
            )
            / float(len(sym_items)),
            5,
        )
        delta_sym: Optional[float] = round(ub_sym - cur_sym, 5)
    else:
        cur_sym = ub_sym = ub_sym_trig_eligible = delta_sym = None

    trunc_miss_trig = b2_trig + b3_trig
    cite_prec_trunc_miss = (
        round(b2_trig / float(trunc_miss_trig), 5) if trunc_miss_trig > 0 else None
    )

    return {
        "n_answerable": n,
        "n_gold_abstain": n_abs,
        "separate_from_1shot_9_of_9": True,
        "buckets": buckets_out,
        "trigger_eligible_2hop_ceiling": {
            "b2_trigger_eligible_count": b2_trig,
            "ans_f1_upper_bound": round(ub_ans_trig_eligible, 5),
            "sym_f1_upper_bound": ub_sym_trig_eligible,
        },
        "sub_breakdowns": {
            "bucket_1_redundant_trigger_risk": b1_trig,
            "bucket_2_manifest_span_omitted": b2_manifest_omitted,
            "bucket_2_pack_truncated_only": b2_pack_trunc_only,
            "bucket_3_cited_wrong_id": b3_wrong_id,
            "bucket_3_no_valid_cite_emitted": b3_no_cite,
            "bucket_3_wrong_cite_would_trigger": b3_trig,
            "bucket_4_never_retrieved": b4_never,
            "bucket_4_dropped_by_pack_budget": b4_budget,
            "bucket_5_would_trigger": b5_trig,
        },
        "ceiling_metrics": {
            "recoverable_ceiling_count": len(b2),
            "recoverable_ceiling_rate": round(len(b2) / float(n), 5),
            "strict_manifest_omitted_ceiling_count": b2_manifest_omitted,
            "strict_manifest_omitted_ceiling_rate": round(b2_manifest_omitted / float(n), 5),
            "trigger_rate_if_any_cited_truncated": round(total_trig / float(n), 5),
            "redundant_trigger_rate_on_correct": round(b1_trig / float(n), 5),
            "wrong_cite_trigger_rate": round(b3_trig / float(n), 5),
            "citation_precision_on_truncated_misses": cite_prec_trunc_miss,
            "current_mean_ans_f1": round(cur_ans, 5),
            "upper_bound_2hop_ans_f1": round(ub_ans, 5),
            "delta_ans_f1_upper_bound": round(ub_ans - cur_ans, 5),
            "n_symbol_rows": len(sym_items),
            "current_mean_sym_f1": cur_sym,
            "upper_bound_2hop_sym_f1": ub_sym,
            "delta_sym_f1_upper_bound": delta_sym,
        },
    }


def summarize_two_hop_recoverability(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    out = _summarize_two_hop_subset(rows)
    by_dom: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for it in rows:
        by_dom[str(it.get("domain", "unknown"))].append(it)
    out["by_domain"] = {
        dom: _summarize_two_hop_subset(sub) for dom, sub in sorted(by_dom.items())
    }
    return out


def analyze_traces(
    traces_path: Path,
    locked_eval_path: Path,
    manifest_path: Optional[Path] = None,
    check_rust_sanitizer_parity: bool = False,
    *,
    include_cmi_pathway: bool = False,
    include_two_hop_audit: bool = False,
    ans_success_threshold: float = 0.50,
    sym_success_threshold: float = 0.50,
) -> Dict[str, Any]:
    locked_rows: List[Dict[str, Any]] = []
    locked_by_id: Dict[str, Dict[str, Any]] = {}
    for ln in locked_eval_path.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        r = json.loads(ln)
        locked_rows.append(r)
        qid_k = r.get("query_id") if r.get("query_id") is not None else r.get("id")
        if qid_k is not None:
            locked_by_id[str(qid_k)] = r

    manifest_by_id: Dict[str, List[Dict[str, Any]]] = {}
    if manifest_path is not None and manifest_path.is_file():
        for ln in manifest_path.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            r = json.loads(ln)
            manifest_by_id[str(r["query_id"])] = list(r.get("hits") or [])

    by_arm: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    cmi_by_arm: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    two_hop_by_arm: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    sanitizer_by_arm: Dict[str, Dict[str, Any]] = defaultdict(
        lambda: {
            "rows_modified": 0,
            "stripped_protocol_echo": 0,
            "trimmed_semicolon_repeat": 0,
            "trimmed_tail_loop": 0,
            "raw_f1_sum": 0.0,
            "sanitized_f1_sum": 0.0,
            "n": 0,
        }
    )
    for ln in traces_path.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        tr = json.loads(ln)
        arm = str(tr.get("arm") or tr.get("arm_name") or "default")
        lrow: Dict[str, Any] = {}
        tr_domain = str((tr.get("score") or {}).get("domain") or tr.get("domain") or "")
        if tr.get("query_id") is not None and str(tr["query_id"]) in locked_by_id:
            lrow = locked_by_id[str(tr["query_id"])]
        elif tr.get("id") is not None:
            by_idx = (
                locked_rows[int(tr["id"])]
                if isinstance(tr.get("id"), int) and 0 <= int(tr["id"]) < len(locked_rows)
                else None
            )
            by_qid = locked_by_id.get(str(tr["id"]))
            if tr_domain and by_idx is not None and str(by_idx.get("domain") or "") == tr_domain:
                lrow = by_idx
            elif tr_domain and by_qid is not None and str(by_qid.get("domain") or "") == tr_domain:
                lrow = by_qid
            elif by_qid is not None:
                lrow = by_qid
            elif by_idx is not None:
                lrow = by_idx
        qid = str(lrow.get("query_id", tr.get("query_id", tr.get("id", ""))))
        m_hits = manifest_by_id.get(qid)
        cls = classify_trace_row(tr, lrow, m_hits)
        cls["domain"] = str(lrow.get("domain", (tr.get("score") or {}).get("domain", "unknown")))
        by_arm[arm].append(cls)

        if include_cmi_pathway:
            cmi_by_arm[arm].append(
                classify_cmi_pathway_row(
                    tr, lrow, m_hits, ans_success_threshold=ans_success_threshold
                )
            )
        if include_two_hop_audit:
            two_hop_by_arm[arm].append(
                classify_two_hop_recoverability_row(
                    tr,
                    lrow,
                    m_hits,
                    ans_success_threshold=ans_success_threshold,
                    sym_success_threshold=sym_success_threshold,
                )
            )

        if check_rust_sanitizer_parity:
            pred = str(tr.get("prediction") or tr.get("prediction_raw") or "")
            exp_ans = str(lrow.get("expected_answer") or "")
            san_pred, srep = sanitize_kv_turn_output_py(pred)
            sb = sanitizer_by_arm[arm]
            sb["n"] += 1
            if srep["stripped_protocol_echo"] or srep["trimmed_semicolon_repeat"] or srep["trimmed_tail_loop"]:
                sb["rows_modified"] += 1
            sb["stripped_protocol_echo"] += int(srep["stripped_protocol_echo"])
            sb["trimmed_semicolon_repeat"] += int(srep["trimmed_semicolon_repeat"])
            sb["trimmed_tail_loop"] += int(srep["trimmed_tail_loop"])
            sb["raw_f1_sum"] += _token_f1_simple(pred, exp_ans)
            sb["sanitized_f1_sum"] += _token_f1_simple(san_pred, exp_ans)

    summary: Dict[str, Any] = {"traces": str(traces_path), "arms": {}}
    for arm, items in sorted(by_arm.items()):
        n = max(1, len(items))
        total_loss = sum(it["ans_loss"] for it in items)
        flag_stats: Dict[str, Any] = {}
        for fn in FLAG_NAMES:
            sub = [it for it in items if it["flags"][fn]]
            if not sub:
                continue
            flag_stats[fn] = {
                "count": len(sub),
                "fp_refusals": sum(1 for it in sub if it["fp_refusal"]),
                "mean_ans_f1": round(sum(it["ans_f1"] for it in sub) / len(sub), 5),
                "ans_loss_sum": round(sum(it["ans_loss"] for it in sub), 4),
                "share_of_total_ans_loss": round(
                    sum(it["ans_loss"] for it in sub) / max(1e-9, total_loss), 4
                ),
            }
        fp_intersections: Counter[str] = Counter()
        for it in items:
            if it["fp_refusal"]:
                key = "+".join(it["active_flags"]) if it["active_flags"] else "unflagged"
                fp_intersections[key] += 1
        arm_obj: Dict[str, Any] = {
            "n": len(items),
            "mean_ans_f1": round(sum(it["ans_f1"] for it in items) / n, 5),
            "total_fp_refusals": sum(1 for it in items if it["fp_refusal"]),
            "overlap_flags": flag_stats,
            "fp_refusal_intersections": dict(fp_intersections.most_common()),
        }
        if include_cmi_pathway:
            arm_obj["cmi_pathway"] = summarize_cmi_pathway(cmi_by_arm[arm])
        if include_two_hop_audit:
            arm_obj["two_hop_recoverability"] = summarize_two_hop_recoverability(
                two_hop_by_arm[arm]
            )
        if check_rust_sanitizer_parity:
            sb = sanitizer_by_arm[arm]
            sn = max(1, sb["n"])
            raw_m = sb["raw_f1_sum"] / sn
            san_m = sb["sanitized_f1_sum"] / sn
            arm_obj["rust_sanitizer_shadow"] = {
                "rows_modified": sb["rows_modified"],
                "stripped_protocol_echo": sb["stripped_protocol_echo"],
                "trimmed_semicolon_repeat": sb["trimmed_semicolon_repeat"],
                "trimmed_tail_loop": sb["trimmed_tail_loop"],
                "shadow_raw_simple_f1": round(raw_m, 5),
                "shadow_sanitized_simple_f1": round(san_m, 5),
                "shadow_delta": round(san_m - raw_m, 5),
            }
        summary["arms"][arm] = arm_obj
    return summary


def main() -> int:
    ap = argparse.ArgumentParser(description="Overlap-aware 6-bucket + residual Suite 2 analyzer")
    ap.add_argument("--traces", required=True)
    ap.add_argument("--locked-eval", required=True)
    ap.add_argument("--manifest", default="")
    ap.add_argument("--check-rust-sanitizer-parity", action="store_true", default=False)
    ap.add_argument(
        "--cmi-pathway",
        action="store_true",
        default=False,
        help="Include CMI (T, C, CE, PO, P(A|T,C)) decomposition stratified by u_shape physical slot",
    )
    ap.add_argument(
        "--two-hop-audit",
        action="store_true",
        default=False,
        help="Include offline MECE 5-bucket [mem:<id>] 2-hop recoverability audit (reported separately from 1-shot 9/9)",
    )
    ap.add_argument("--ans-success-threshold", type=float, default=0.50)
    ap.add_argument("--sym-success-threshold", type=float, default=0.50)
    ap.add_argument("--output-json", default="")
    args = ap.parse_args()

    mp = Path(args.manifest) if args.manifest else None
    rep = analyze_traces(
        Path(args.traces),
        Path(args.locked_eval),
        mp,
        check_rust_sanitizer_parity=args.check_rust_sanitizer_parity,
        include_cmi_pathway=args.cmi_pathway,
        include_two_hop_audit=args.two_hop_audit,
        ans_success_threshold=args.ans_success_threshold,
        sym_success_threshold=args.sym_success_threshold,
    )
    out_s = json.dumps(rep, indent=2)
    if args.output_json:
        p = Path(args.output_json)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(out_s + "\n", encoding="utf-8")
    print(out_s)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
