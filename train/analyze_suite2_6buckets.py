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
from typing import Any, Dict, List, Optional, Sequence, Tuple


_BARE_CITE_RE = re.compile(r"^\s*(?:\[mem:\d+\]\s*)+$")
_ABSTAIN_RE = re.compile(
    r"\b(?:cannot determine|insufficient evidence|not found in|no information)\b", re.I
)
_WORD_RE = re.compile(r"[A-Za-z0-9_]+")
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
    retained_ids = [str(x) for x in (tr.get("retained_hit_ids") or tr.get("retained_ids") or [])]
    if not retained_ids and manifest_hits:
        retained_ids = [str(h.get("doc_id", h.get("id", ""))) for h in manifest_hits]

    gold_rank: Optional[int] = None
    for idx, rid in enumerate(retained_ids, start=1):
        if rid in gold_ids:
            gold_rank = idx
            break

    joined_doc = ""
    if manifest_hits:
        ret_set = set(retained_ids)
        used_hits = (
            [h for h in manifest_hits if str(h.get("doc_id", h.get("id", ""))) in ret_set]
            if ret_set
            else list(manifest_hits)
        )
        joined_doc = "\n".join(str(h.get("content") or "") for h in used_hits)
    elif tr.get("doc_txt"):
        joined_doc = str(tr["doc_txt"])

    exp_ans = str(locked_row.get("expected_answer") or "")
    exp_syms = list(locked_row.get("expected_symbols") or ())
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


def analyze_traces(
    traces_path: Path,
    locked_eval_path: Path,
    manifest_path: Optional[Path] = None,
    check_rust_sanitizer_parity: bool = False,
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
        if tr.get("query_id") is not None and str(tr["query_id"]) in locked_by_id:
            lrow = locked_by_id[str(tr["query_id"])]
        elif tr.get("id") is not None and str(tr["id"]) in locked_by_id:
            lrow = locked_by_id[str(tr["id"])]
        elif isinstance(tr.get("id"), int) and 0 <= int(tr["id"]) < len(locked_rows):
            lrow = locked_rows[int(tr["id"])]
        qid = str(lrow.get("query_id", tr.get("query_id", tr.get("id", ""))))
        cls = classify_trace_row(tr, lrow, manifest_by_id.get(qid))
        cls["domain"] = str(lrow.get("domain", (tr.get("score") or {}).get("domain", "unknown")))
        by_arm[arm].append(cls)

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
    ap.add_argument("--output-json", default="")
    args = ap.parse_args()

    mp = Path(args.manifest) if args.manifest else None
    rep = analyze_traces(
        Path(args.traces),
        Path(args.locked_eval),
        mp,
        check_rust_sanitizer_parity=args.check_rust_sanitizer_parity,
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
