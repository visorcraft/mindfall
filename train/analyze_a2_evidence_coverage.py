#!/usr/bin/env python3
"""Zero-GPU, pure-stdlib evidence-coverage and failure-attribution analyzer.

Separates missed symbols/answers in saved Suite 2 traces or JSONL archives into:
- retrieval_miss: target symbol/value absent from retrieved docs
- copy_or_selection_miss: target symbol/value present in retrieved docs but omitted in prediction
- abstention_fp: answerable question incorrectly abstained
- abstention_fn: unanswerable question failed to abstain
- full_symbol_hit: all expected symbols matched in prediction
"""

from __future__ import annotations

import argparse
import json
import re
import tarfile
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

_ABSTAIN_PATTERNS = (
    "insufficient evidence",
    "not found in",
    "cannot determine",
    "not present in",
    "no evidence",
    "does not contain",
    "abstain",
    "i cannot answer",
)
_SYM_RE = re.compile(r"(?<![A-Za-z0-9_])([A-Za-z_][A-Za-z0-9_]{3,}|[A-Za-z_][A-Za-z0-9_]*::[A-Za-z0-9_]+)(?![A-Za-z0-9_])")
_STOP = {"this", "that", "with", "from", "have", "were", "will", "would", "could", "should", "there", "their", "which", "about", "using", "into", "when", "what", "where", "does", "also", "more", "than", "then", "only", "used", "uses"}


def _detect_abstention(text: str) -> bool:
    low = (text or "").strip().lower()
    if not low:
        return True
    return any(p in low for p in _ABSTAIN_PATTERNS)


def _extract_symbols(text: str) -> Set[str]:
    out: Set[str] = set()
    for m in _SYM_RE.findall(text or ""):
        if m.lower() in _STOP:
            continue
        if "_" in m or "::" in m or any(c.isupper() for c in m[1:]) or any(c.isdigit() for c in m):
            out.add(m)
    return out


def _symbol_recall(expected: Set[str], pred: str) -> float:
    if not expected:
        return 0.0
    p_low = pred or ""
    hits = 0
    for s in expected:
        pat = re.compile(rf"(?<![A-Za-z0-9_]){re.escape(s)}(?![A-Za-z0-9_])")
        if pat.search(p_low):
            hits += 1
    return hits / len(expected)


def _iter_records_from_path(path: Path) -> Iterable[Dict[str, Any]]:
    if path.suffix == ".jsonl":
        with path.open("r", encoding="utf-8") as fh:
            for line in fh:
                s = line.strip()
                if s:
                    yield json.loads(s)
    elif path.name.endswith(".tar.gz") or path.suffix == ".tgz":
        with tarfile.open(path, "r:gz") as tf:
            for member in tf.getmembers():
                if member.isfile() and member.name.endswith(".jsonl"):
                    f = tf.extractfile(member)
                    if f is None:
                        continue
                    for raw in f:
                        s = raw.decode("utf-8", errors="replace").strip()
                        if s:
                            yield json.loads(s)


def analyze_predictions(records: Iterable[Dict[str, Any]]) -> Dict[str, Any]:
    counts: Counter[str] = Counter()
    by_arm: Dict[str, Counter[str]] = {}
    total = 0
    sym_present_in_doc = 0
    sym_total = 0
    sym_hit_in_pred = 0

    for rec in records:
        total += 1
        arm = str(rec.get("arm") or "default")
        ac = by_arm.setdefault(arm, Counter())
        pred = str(rec.get("prediction") or rec.get("pred") or rec.get("answer") or "")
        exp_ans = str(rec.get("expected_answer") or "")
        doc_txt = str(rec.get("doc_txt") or rec.get("context") or "")
        should_abs = bool(rec.get("abstain", False))
        pred_abs = bool(_detect_abstention(pred))

        if should_abs:
            bucket = "abstain_tp" if pred_abs else "abstain_fn"
            counts[bucket] += 1
            ac[bucket] += 1
            continue
        if pred_abs:
            counts["abstain_fp"] += 1
            ac["abstain_fp"] += 1
            continue

        exp_syms = rec.get("expected_symbols")
        syms = set(exp_syms) if exp_syms else (_extract_symbols(exp_ans) if exp_ans else set())
        if not syms:
            counts["no_symbol_ref"] += 1
            ac["no_symbol_ref"] += 1
            continue

        doc_low = doc_txt.lower()
        sym_total += len(syms)
        in_doc = {s for s in syms if doc_low and s.lower() in doc_low}
        sym_present_in_doc += len(in_doc)
        rec_val = _symbol_recall(syms, pred)
        if rec_val >= 0.999:
            counts["full_symbol_hit"] += 1
            ac["full_symbol_hit"] += 1
            sym_hit_in_pred += len(syms)
        elif doc_txt and not in_doc:
            counts["retrieval_miss"] += 1
            ac["retrieval_miss"] += 1
        elif in_doc:
            counts["copy_or_selection_miss"] += 1
            ac["copy_or_selection_miss"] += 1
            for s in syms:
                if s.lower() in pred.lower():
                    sym_hit_in_pred += 1
        else:
            counts["miss_no_doc_context"] += 1
            ac["miss_no_doc_context"] += 1

    return {
        "total_records": total,
        "counts": dict(counts),
        "symbol_oracle_in_doc_rate": round(sym_present_in_doc / max(1, sym_total), 4) if sym_total else None,
        "symbol_pred_hit_rate": round(sym_hit_in_pred / max(1, sym_total), 4) if sym_total else None,
        "by_arm": {k: dict(v) for k, v in sorted(by_arm.items())},
    }


def main(argv: Optional[List[str]] = None) -> int:
    p = argparse.ArgumentParser(description="Analyze Approach 2 Suite 2 evidence coverage.")
    p.add_argument("inputs", nargs="+", help="JSONL or .tar.gz archives containing prediction rows")
    p.add_argument("--out", default="", help="Optional JSON output path")
    args = p.parse_args(argv)
    all_rows: List[Dict[str, Any]] = []
    for raw in args.inputs:
        all_rows.extend(_iter_records_from_path(Path(raw)))
    summary = analyze_predictions(all_rows)
    text = json.dumps(summary, indent=2) + "\n"
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")
    print(text, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
