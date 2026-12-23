#!/usr/bin/env python3
"""Offline failure-attribution breakdown for Mindfall Approach 1 closed-loop traces.

Strictly offline: operates ONLY on flat JSON/JSONL files and NEVER imports or
connects to MongrelDB.

Joins `eval_approach1_results.json` and `closed_loop_traces.jsonl` to separate:
  1. Retrieval misses (`zero_gold_hit_rate`, `any_gold_hit_rate`, `mean_gold_recall`)
  2. Evidence visibility (`expected_symbols_visible_in_mem_result`)
  3. Reader copying conditional on visibility (`symbol_copy_rate_given_visible` vs invisible)
  4. Grounding & gold citation rate conditional on retrieving a gold ID
  5. Mean memory hops per example, overall and per domain.
"""

from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Set

MEM_RESULT_RE = re.compile(r"<mem_result\b[^>]*>(.*?)</mem_result>", re.DOTALL)
MEM_HEADER_ID_RE = re.compile(r"\[mem:(\d+)\b")
MEM_QUERY_RE = re.compile(r"<mem_query\b[^>]*>.*?</mem_query>", re.DOTALL)
MEM_SUPERSEDE_RE = re.compile(
    r"<mem_supersede\b([^>]*)>(.*?)</mem_supersede>", re.DOTALL
)
MEM_WRITE_RE = re.compile(r"<mem_write\b[^>]*>.*?</mem_write>", re.DOTALL)
MEM_RETIRE_RE = re.compile(r"<mem_retire\b[^>]*(?:/>|>.*?</mem_retire>)", re.DOTALL)
ATTR_ID_RE = re.compile(r'\bid\s*=\s*"([^"]*)"')
CITE_ID_RE = re.compile(r"(?:\[mem:(\d+)\]|\[id=(\d+)\]|<cite\s+id=\"(\d+)\"\s*/>)")
APPROX_SUBWORD_RE = re.compile(r"[A-Za-z]+|[0-9]+|[^\sA-Za-z0-9]")
ABSTAIN_HINT_RE = re.compile(
    r"\b(?:cannot determine|not found in memory|no relevant memory|insufficient evidence|unable to confirm|do not have|don't have)\b",
    re.IGNORECASE,
)

FUNNEL_STAGES = (
    "E1_gold_exists",
    "E2_gold_retrieved",
    "E3_survives_formatting",
    "E4_literal_visible",
    "E5_span_selected",
    "E6_span_emitted",
    "E7_citation_attached",
)


def estimate_literal_tokens(text: str) -> int:
    """Conservative code-aware subword proxy (never claimed as Bolt tokenizer exact)."""
    if not text:
        return 0
    count = 0
    for tok in APPROX_SUBWORD_RE.findall(text):
        # Split long ASCII identifiers into ~4-char chunks as a conservative subword estimate.
        if tok.isascii() and tok.isalpha() and len(tok) > 6:
            count += (len(tok) + 3) // 4
        else:
            count += 1
    return max(1, count)


def _extract_gold_supersede_ids(gold_row: Dict[str, Any], tr: Dict[str, Any]) -> Set[int]:
    ids: Set[int] = set()
    for src in (gold_row, tr):
        for x in src.get("expected_supersede_ids", []) or []:
            s = str(x).strip()
            if s.isdigit():
                ids.add(int(s))
        for act in src.get("expected_actions", []) or []:
            if isinstance(act, dict) and act.get("type") == "mem_supersede":
                raw = str(act.get("id", "")).strip()
                if raw.isdigit():
                    ids.add(int(raw))
            elif isinstance(act, str) and "mem_supersede" in act and "<mem_supersede" in act:
                ids.update(_extract_emitted_supersede_ids(act))
    # Fallback matching eval_approach1._extract_expected_supersede_ids: scan reference assistant messages.
    if not ids:
        for msg in gold_row.get("messages", []) or []:
            if isinstance(msg, dict) and msg.get("role") == "assistant":
                ids.update(_extract_emitted_supersede_ids(str(msg.get("content", ""))))
    return ids


def _extract_emitted_supersede_ids(text: str) -> Set[int]:
    ids: Set[int] = set()
    for m in MEM_SUPERSEDE_RE.finditer(text or ""):
        attrs = m.group(1) or ""
        am = ATTR_ID_RE.search(attrs)
        if am and am.group(1).strip().isdigit():
            ids.add(int(am.group(1).strip()))
    return ids


def _bucket_token_len(n: int) -> str:
    if n <= 5:
        return "1_5"
    if n <= 10:
        return "6_10"
    if n <= 20:
        return "11_20"
    if n <= 50:
        return "21_50"
    if n <= 208:
        return "51_208"
    return "gt_208"
SYMBOL_TOKEN_RE = re.compile(
    r"\b(?:[A-Za-z_][A-Za-z0-9_]*(?:::[A-Za-z_][A-Za-z0-9_]*)+|"
    r"[a-z]+[A-Z][A-Za-z0-9_]*|"
    r"[A-Za-z_][A-Za-z0-9_]*_[A-Za-z0-9_]+|"
    # Keep identical to eval_approach1.SYMBOL_TOKEN_RE: hashes need at least one hex letter.
    r"(?=[0-9a-f]*[a-f])[0-9a-f]{7,40})\b"
)
CONTROL_SPAN_RE = re.compile(
    r"<mem_(?:query|result|write|supersede)\b[^>]*>.*?</mem_(?:query|result|write|supersede)>"
    r"|<mem_(?:result|noop)\b[^>]*/\s*>",
    re.DOTALL,
)


def extract_answer_only(transcript: str) -> str:
    return CONTROL_SPAN_RE.sub("", transcript or "").strip()


def extract_cited_ids(text: str) -> Set[int]:
    out: Set[int] = set()
    for m in CITE_ID_RE.finditer(text or ""):
        for g in m.groups():
            if g is not None:
                out.add(int(g))
    return out


def extract_expected_symbols(gold_row: Dict[str, Any], tr: Dict[str, Any]) -> List[str]:
    explicit = tr.get("expected_symbols") or gold_row.get("expected_symbols")
    if explicit:
        return [str(s) for s in explicit if str(s).strip()]
    gold_ans = str(
        gold_row.get("expected_answer")
        or gold_row.get("gold_answer")
        or gold_row.get("answer")
        or ""
    )
    if not gold_ans:
        return []
    seen: Set[str] = set()
    syms: List[str] = []
    for s in SYMBOL_TOKEN_RE.findall(gold_ans):
        if s not in seen:
            seen.add(s)
            syms.append(s)
    return syms


def extract_retrieved_blocks(trace_text: str) -> List[str]:
    return MEM_RESULT_RE.findall(trace_text or "")


def extract_retrieved_ids(trace_text: str) -> Set[int]:
    ids: Set[int] = set()
    for blk in extract_retrieved_blocks(trace_text):
        for m in MEM_HEADER_ID_RE.findall(blk):
            ids.add(int(m))
    return ids


def symbol_present_with_boundary(symbol: str, text: str) -> bool:
    if not symbol or not text:
        return False
    pattern = r"(?<![A-Za-z0-9_])" + re.escape(symbol) + r"(?![A-Za-z0-9_])"
    return re.search(pattern, text) is not None


def analyze_eval_dir(eval_dir: Path, gold_eval_path: Path | None = None) -> Dict[str, Any]:
    results_path = eval_dir / "eval_approach1_results.json"
    traces_path = eval_dir / "closed_loop_traces.jsonl"

    results = json.loads(results_path.read_text(encoding="utf-8"))
    per_ex = {str(row["id"]): row for row in results.get("per_example", [])}

    gold_by_id: Dict[str, Dict[str, Any]] = {}
    if gold_eval_path is not None and gold_eval_path.is_file():
        with gold_eval_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line:
                    row = json.loads(line)
                    gid = str(row.get("id", row.get("query_id", "")))
                    if gid:
                        gold_by_id[gid] = row

    traces: List[Dict[str, Any]] = []
    with traces_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                traces.append(json.loads(line))

    def new_bucket() -> Dict[str, Any]:
        return {
            "n_examples": 0,
            "n_with_gold_ids": 0,
            "any_gold_hit": 0,
            "zero_gold_hit": 0,
            "gold_recall_sum": 0.0,
            "gold_cite_given_hit_num": 0,
            "gold_cite_given_hit_den": 0,
            "gold_ids_retrieved_total": 0,
            "gold_ids_cited_among_retrieved": 0,
            "citations_total": 0,
            "citations_grounded": 0,
            "hops_sum": 0,
            "n_symbol_examples": 0,
            "expected_symbols_total": 0,
            "expected_symbols_visible": 0,
            "copied_given_visible": 0,
            "copied_given_invisible": 0,
            "invisible_symbols_total": 0,
        }

    overall = new_bucket()
    by_domain: Dict[str, Dict[str, Any]] = defaultdict(new_bucket)

    # Track nested per-example conditional probabilities P(E_i | E_{i-1} pass & E_i observed).
    cond_num: Dict[str, int] = {s: 0 for s in FUNNEL_STAGES}
    cond_den: Dict[str, int] = {s: 0 for s in FUNNEL_STAGES}
    # Track supersede misses (e.g., dev_120 0/5/14).
    funnel_stage_counts: Dict[str, Dict[str, int]] = {
        s: {"pass": 0, "fail": 0, "unknown": 0} for s in FUNNEL_STAGES
    }
    first_failure_counts: Dict[str, int] = defaultdict(int)
    supersede_diag_counts: Dict[str, int] = defaultdict(int)
    supersede_diag_examples: List[Dict[str, Any]] = []
    lit_vis = {
        "length_unit": "approx_subword_tokens",
        "total_literals": 0,
        "gt_20_tokens": 0,
        "gt_208_tokens": 0,
        "max_estimated_tokens": 0,
        "visible_in_mem_result": 0,
        "invisible_in_mem_result": 0,
        "len_buckets": {
            "1_5": 0,
            "6_10": 0,
            "11_20": 0,
            "21_50": 0,
            "51_208": 0,
            "gt_208": 0,
        },
    }

    for tr in traces:
        ex_id = str(tr.get("id", tr.get("example_id", "")))
        ex = per_ex.get(ex_id, {})
        gold_row = gold_by_id.get(ex_id, {})
        domain = str(tr.get("domain", ex.get("domain", gold_row.get("domain", "unknown"))))
        transcript = str(
            tr.get("transcript")
            or tr.get("full_transcript")
            or tr.get("generated_trace")
            or tr.get("prediction")
            or tr.get("generated")
            or ""
        )
        answer = str(tr.get("final_answer") or tr.get("answer") or extract_answer_only(transcript))
        blocks = extract_retrieved_blocks(transcript)
        visible_text = "\n".join(blocks)
        retrieved_ids = set(int(x) for x in tr.get("retrieved_ids", [])) or extract_retrieved_ids(transcript)
        raw_retrieved_raw = tr.get("raw_retrieved_ids")
        raw_retrieved_ids = (
            {int(x) for x in raw_retrieved_raw} if isinstance(raw_retrieved_raw, list) else None
        )
        gold_ids = set(
            int(x)
            for x in (
                tr.get("gold_ids")
                or tr.get("gold_memory_ids")
                or gold_row.get("gold_ids")
                or gold_row.get("gold_memory_ids")
                or []
            )
        )
        expected_symbols = extract_expected_symbols(gold_row, tr)
        cited_ids = extract_cited_ids(answer)
        hops = int(ex.get("total_queries", len(MEM_QUERY_RE.findall(transcript))))

        # Evaluate P0.3 seven-stage nested funnel per example.
        e1 = "pass" if (gold_ids or expected_symbols) else "fail"
        if gold_ids:
            e2 = "pass" if bool(gold_ids & retrieved_ids) else "fail"
        else:
            e2 = "unknown"
        if gold_ids and raw_retrieved_ids is not None:
            e3 = "pass" if bool(gold_ids & retrieved_ids) else (
                "fail" if bool(gold_ids & raw_retrieved_ids) else "unknown"
            )
        else:
            e3 = "unknown"
        if expected_symbols:
            vis_flags = [symbol_present_with_boundary(sym, visible_text) for sym in expected_symbols]
            copy_flags = [symbol_present_with_boundary(sym, answer) for sym in expected_symbols]
            e4 = "pass" if all(vis_flags) else "fail"
            e6 = "pass" if all(copy_flags) else "fail"
        else:
            e4 = "unknown"
            e6 = "unknown"
        if "span_selected" in tr:
            e5 = "pass" if bool(tr["span_selected"]) else "fail"
        else:
            e5 = "unknown"
        if gold_ids:
            e7 = "pass" if bool(gold_ids & cited_ids) else "fail"
        else:
            e7 = "unknown"

        stage_map = {
            "E1_gold_exists": e1,
            "E2_gold_retrieved": e2,
            "E3_survives_formatting": e3,
            "E4_literal_visible": e4,
            "E5_span_selected": e5,
            "E6_span_emitted": e6,
            "E7_citation_attached": e7,
        }
        first_fail: str | None = None
        last_observed_pass: bool | None = None
        for st_name in FUNNEL_STAGES:
            status = stage_map[st_name]
            funnel_stage_counts[st_name][status] += 1
            if status != "unknown":
                if last_observed_pass is None or last_observed_pass is True:
                    cond_den[st_name] += 1
                    if status == "pass":
                        cond_num[st_name] += 1
                last_observed_pass = status == "pass"
            if first_fail is None and status == "fail":
                first_fail = st_name
        if first_fail is not None:
            first_failure_counts[first_fail] += 1
        elif any(stage_map[s] == "unknown" for s in FUNNEL_STAGES):
            first_failure_counts["all_observed_pass_some_unknown"] += 1
        else:
            first_failure_counts["all_pass"] += 1

        # Classify supersede misses (e.g., dev_120 0/5/14).
        gold_sup_ids = _extract_gold_supersede_ids(gold_row, tr)
        if gold_sup_ids:
            emitted_sup_ids = _extract_emitted_supersede_ids(transcript)
            has_write = bool(MEM_WRITE_RE.search(transcript))
            has_retire = bool(MEM_RETIRE_RE.search(transcript))
            is_abstain = bool(ABSTAIN_HINT_RE.search(answer))
            for gid in sorted(gold_sup_ids):
                if gid in emitted_sup_ids:
                    cat = "tp"
                elif emitted_sup_ids:
                    cat = "fn_wrong_target"
                elif gid not in retrieved_ids:
                    cat = "fn_no_query_or_retrieval_miss"
                elif has_write:
                    cat = "fn_emitted_write_instead"
                elif has_retire:
                    cat = "fn_emitted_retire_instead"
                elif is_abstain:
                    cat = "fn_abstained"
                else:
                    cat = "fn_retrieved_no_supersede"
                supersede_diag_counts[cat] += 1
                supersede_diag_examples.append(
                    {
                        "id": ex_id,
                        "gold_supersede_id": gid,
                        "classification": cat,
                        "target_retrieved": gid in retrieved_ids,
                        "emitted_supersede_ids": sorted(emitted_sup_ids),
                    }
                )

        # P0.6 literal length & visibility histogram.
        for sym in expected_symbols:
            est_len = estimate_literal_tokens(sym)
            lit_vis["total_literals"] += 1
            if est_len > 20:
                lit_vis["gt_20_tokens"] += 1
            if est_len > 208:
                lit_vis["gt_208_tokens"] += 1
            if est_len > lit_vis["max_estimated_tokens"]:
                lit_vis["max_estimated_tokens"] = est_len
            lit_vis["len_buckets"][_bucket_token_len(est_len)] += 1
            if symbol_present_with_boundary(sym, visible_text):
                lit_vis["visible_in_mem_result"] += 1
            else:
                lit_vis["invisible_in_mem_result"] += 1

        for bucket in (overall, by_domain[domain]):
            bucket["n_examples"] += 1
            bucket["hops_sum"] += hops
            bucket["citations_total"] += int(ex.get("citations_total", 0))
            bucket["citations_grounded"] += int(ex.get("citations_grounded", 0))

            if gold_ids:
                bucket["n_with_gold_ids"] += 1
                overlap = gold_ids & retrieved_ids
                if overlap:
                    bucket["any_gold_hit"] += 1
                    bucket["gold_cite_given_hit_den"] += 1
                    bucket["gold_ids_retrieved_total"] += len(overlap)
                    bucket["gold_ids_cited_among_retrieved"] += len(overlap & cited_ids)
                    if float(ex.get("gold_citation_recall") or 0.0) > 0.0:
                        bucket["gold_cite_given_hit_num"] += 1
                else:
                    bucket["zero_gold_hit"] += 1
                bucket["gold_recall_sum"] += len(overlap) / len(gold_ids)

            if expected_symbols:
                bucket["n_symbol_examples"] += 1
                for sym in expected_symbols:
                    bucket["expected_symbols_total"] += 1
                    is_vis = symbol_present_with_boundary(sym, visible_text)
                    is_copied = symbol_present_with_boundary(sym, answer)
                    if is_vis:
                        bucket["expected_symbols_visible"] += 1
                        if is_copied:
                            bucket["copied_given_visible"] += 1
                    else:
                        bucket["invisible_symbols_total"] += 1
                        if is_copied:
                            bucket["copied_given_invisible"] += 1

    def finalize(b: Dict[str, Any]) -> Dict[str, Any]:
        n = max(1, b["n_examples"])
        ng = b["n_with_gold_ids"]
        ns = b["expected_symbols_total"]
        nvis = b["expected_symbols_visible"]
        ninv = b["invisible_symbols_total"]
        nc = b["citations_total"]
        nhit = b["gold_cite_given_hit_den"]
        return {
            "n_examples": b["n_examples"],
            "n_with_gold_ids": ng,
            "any_gold_hit_rate": round(b["any_gold_hit"] / ng, 4) if ng else None,
            "zero_gold_hit_rate": round(b["zero_gold_hit"] / ng, 4) if ng else None,
            "mean_gold_recall": round(b["gold_recall_sum"] / ng, 4) if ng else None,
            "gold_citation_rate_given_retrieved_gold": (
                round(b["gold_cite_given_hit_num"] / nhit, 4) if nhit else None
            ),
            "gold_ids_retrieved_total": b["gold_ids_retrieved_total"],
            "gold_ids_cited_among_retrieved": b["gold_ids_cited_among_retrieved"],
            "gold_id_citation_conversion_rate": (
                round(
                    b["gold_ids_cited_among_retrieved"] / b["gold_ids_retrieved_total"], 4
                )
                if b["gold_ids_retrieved_total"]
                else None
            ),
            "grounded_citation_rate": round(b["citations_grounded"] / nc, 4) if nc else None,
            "citations_grounded": b["citations_grounded"],
            "citations_total": nc,
            "mean_hops": round(b["hops_sum"] / n, 3),
            "n_symbol_examples": b["n_symbol_examples"],
            "expected_symbols_total": ns,
            "expected_symbols_visible": nvis,
            "expected_symbol_visibility_rate": round(nvis / ns, 4) if ns else None,
            "symbol_copy_rate_given_visible": (
                round(b["copied_given_visible"] / nvis, 4) if nvis else None
            ),
            "symbol_copy_rate_given_invisible": (
                round(b["copied_given_invisible"] / ninv, 4) if ninv else None
            ),
        }

    conditional_rates: Dict[str, float | None] = {
        st_name: (round(cond_num[st_name] / cond_den[st_name], 4) if cond_den[st_name] else None)
        for st_name in FUNNEL_STAGES
    }

    return {
        "eval_dir": str(eval_dir),
        "overall": finalize(overall),
        "by_domain": {k: finalize(v) for k, v in sorted(by_domain.items())},
        "seven_stage_funnel": {
            "stages": list(FUNNEL_STAGES),
            "stage_counts": funnel_stage_counts,
            "conditional_rates": conditional_rates,
            "conditional_numerators": cond_num,
            "conditional_denominators": cond_den,
            "first_failure_stage_counts": dict(sorted(first_failure_counts.items())),
        },
        "supersede_miss_breakdown": {
            "counts": dict(sorted(supersede_diag_counts.items())),
            "examples": supersede_diag_examples,
        },
        "literal_visibility_audit": lit_vis,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Offline Mindfall Approach 1 failure attribution")
    ap.add_argument("--eval-dir", type=Path, required=True)
    ap.add_argument("--gold-eval", type=Path, default=None)
    ap.add_argument("--out-json", type=Path, default=None)
    args = ap.parse_args()
    report = analyze_eval_dir(args.eval_dir, gold_eval_path=args.gold_eval)
    text = json.dumps(report, indent=2)
    if args.out_json is not None:
        args.out_json.write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
