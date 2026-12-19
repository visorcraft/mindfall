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
CITE_ID_RE = re.compile(r"(?:\[mem:(\d+)\]|\[id=(\d+)\]|<cite\s+id=\"(\d+)\"\s*/>)")
SYMBOL_TOKEN_RE = re.compile(
    r"\b(?:[A-Za-z_][A-Za-z0-9_]*(?:::[A-Za-z_][A-Za-z0-9_]*)+|"
    r"[a-z]+[A-Z][A-Za-z0-9_]*|"
    r"[A-Za-z_][A-Za-z0-9_]*_[A-Za-z0-9_]+|"
    r"[0-9a-f]{7,40})\b"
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

    for tr in traces:
        ex_id = str(tr.get("id", tr.get("example_id", "")))
        ex = per_ex.get(ex_id, {})
        gold_row = gold_by_id.get(ex_id, {})
        domain = str(tr.get("domain", ex.get("domain", gold_row.get("domain", "unknown"))))
        transcript = str(
            tr.get("transcript")
            or tr.get("full_transcript")
            or tr.get("prediction")
            or tr.get("generated")
            or ""
        )
        answer = str(tr.get("final_answer") or tr.get("answer") or extract_answer_only(transcript))
        blocks = extract_retrieved_blocks(transcript)
        visible_text = "\n".join(blocks)
        retrieved_ids = set(int(x) for x in tr.get("retrieved_ids", [])) or extract_retrieved_ids(transcript)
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

    return {
        "eval_dir": str(eval_dir),
        "overall": finalize(overall),
        "by_domain": {k: finalize(v) for k, v in sorted(by_domain.items())},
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
