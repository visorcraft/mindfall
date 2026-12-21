#!/usr/bin/env python3
"""Offline SCIP-Guided Evidence Compression Evaluator (Codex Idea #6, zero-Torch).

Compares `512`-token symbol/declaration-prioritized compact evidence against
`2,048`-token raw evidence on `suite2_traces.jsonl` (with optional `--corpus`
and `--locked-eval` for exact chunk reconstruction and ground-truth
expected-symbol visibility retention).

When `--corpus` is omitted (e.g., running locally over downloaded A100 trace
logs), reports exact trace-measured token-budget reduction ratios and explicit
distribution stats (`mode="trace_only_no_corpus"`) without fabricating corpus
visibility scores.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

try:
    from eval_approach1 import extract_expected_symbols
    from memory_protocol import iter_jsonl
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from eval_approach1 import extract_expected_symbols
    from memory_protocol import iter_jsonl


_WORD_TOK_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*|\d+|[^\sA-Za-z0-9_]")
_QUERY_TERM_RE = re.compile(r"[A-Za-z0-9_::./-]{3,}")
_DECL_LINE_RE = re.compile(
    r"^\s*(?:pub(?:\([^)]*\))?\s+)?(?:async\s+)?(?:unsafe\s+)?(?:private\s+)?"
    r"(?:fn|struct|enum|trait|impl|type|const|static|mod|class|def|function|interface|"
    r"theorem|lemma|corollary|proposition|definition|def|example|axiom|structure|inductive)\b"
)
_SYMBOL_LITERAL_RE = re.compile(r"(?:::|->|\b[A-Z][a-z]+[A-Z][A-Za-z0-9]*\b|\b[a-z]+_[a-z0-9_]+\b|\b0x[0-9a-fA-F]+\b|\b\d{2,}\b)")
_BOLT_FA4_L23Q8_RESTQ4_BPT = 5632.0
_BOLT_FA5_BF16_BPT = 18432.0


def approx_token_count(text: str) -> int:
    """Deterministic tokenizer-free word/symbol token estimate."""
    if not text:
        return 0
    return len(_WORD_TOK_RE.findall(text))


def _score_line_priority(line: str, query_terms: Set[str]) -> Tuple[int, int]:
    """Return `(priority_tier, term_hits)` for SCIP-guided line selection.

    Higher is kept first:
      3 = declaration / theorem / fn / struct signature
      2 = exact query-term hit + symbol/literal line
      1 = exact query-term hit OR symbol/literal line
      0 = ordinary prose/context line
    """
    low = line.lower()
    term_hits = sum(1 for t in query_terms if t in low)
    is_decl = bool(_DECL_LINE_RE.match(line))
    has_sym = bool(_SYMBOL_LITERAL_RE.search(line))
    if is_decl:
        return (3, term_hits)
    if term_hits > 0 and has_sym:
        return (2, term_hits)
    if term_hits > 0 or has_sym:
        return (1, term_hits)
    return (0, 0)


def compile_compact_evidence_text(
    chunks: Sequence[Dict[str, Any]],
    query_text: str,
    *,
    budget_tokens: int = 512,
) -> Tuple[str, int, List[str]]:
    """Deterministically pack symbol/declaration-prioritized lines within `budget_tokens`.

    Preserves deterministic sort order `(repo_id, symbol_path, valid_from_ts, memory_id)`
    matching Rust `compile_evidence_bundle` (`src/explore.rs`).
    """
    if budget_tokens <= 0 or not chunks:
        return "", 0, []
    q_terms = {t.lower() for t in _QUERY_TERM_RE.findall(query_text or "")}
    ordered = sorted(
        chunks,
        key=lambda c: (
            str(c.get("repo_id") or ""),
            str(c.get("symbol_path") or ""),
            int(c.get("valid_from_ts") or 0),
            str(c.get("id") or ""),
        ),
    )

    # First reserve compact `[mem:ID symbol="..."]` headers, then greedily pack scored body lines.
    candidates: List[Tuple[int, int, int, int, str]] = []
    for c_idx, ch in enumerate(ordered):
        mid = str(ch.get("id") or "")
        sym = str(ch.get("symbol_path") or "")
        header = f"[mem:{mid} {sym}]".strip()
        candidates.append((4, 0, c_idx, -1, header))
        body = str(ch.get("content") or "")
        for l_idx, line in enumerate(body.splitlines()):
            s = line.strip()
            if not s:
                continue
            tier, hits = _score_line_priority(s, q_terms)
            candidates.append((tier, hits, c_idx, l_idx, s))

    # Pick highest-priority lines up to budget_tokens, then emit in deterministic doc/line order.
    candidates_ranked = sorted(candidates, key=lambda x: (-x[0], -x[1], x[2], x[3]))
    picked: List[Tuple[int, int, str]] = []
    used = 0
    kept_ids_set: Set[str] = set()
    for _tier, _hits, c_idx, l_idx, text in candidates_ranked:
        t_len = approx_token_count(text)
        if t_len == 0:
            continue
        if used + t_len > budget_tokens:
            continue
        picked.append((c_idx, l_idx, text))
        used += t_len
        kept_ids_set.add(str(ordered[c_idx].get("id") or ""))

    picked.sort(key=lambda x: (x[0], x[1]))
    out_text = "\n".join(x[2] for x in picked)
    kept_ids = [cid for cid in (str(c.get("id") or "") for c in ordered) if cid in kept_ids_set]
    return out_text, used, kept_ids


def _symbol_visibility(text: str, exp_syms: Set[str]) -> Tuple[int, int]:
    if not exp_syms:
        return 0, 0
    hits = sum(1 for s in exp_syms if s in text)
    return hits, len(exp_syms)


def evaluate_scip_compression(
    traces_path: Path,
    *,
    corpus_path: Optional[Path] = None,
    locked_eval_path: Optional[Path] = None,
    budget_tokens: int = 512,
    raw_budget_tokens: int = 2048,
) -> Dict[str, Any]:
    if budget_tokens <= 0 or raw_budget_tokens <= 0:
        raise ValueError("budget_tokens and raw_budget_tokens must be positive")
    by_arm: Dict[str, List[Dict[str, Any]]] = {}
    for rec in iter_jsonl(traces_path):
        by_arm.setdefault(str(rec.get("arm") or "unknown"), []).append(rec)
    if not by_arm:
        raise ValueError(f"Trace file {traces_path} contained zero rows")

    # Select one reference RAG/MongrelKV arm so each query is counted once.
    pref = sorted(
        by_arm.keys(),
        key=lambda a: (0 if "prompt_text_rag" in a else (1 if "mongrel_kv" in a else 2), a),
    )
    rep_arm = pref[0]
    rows = by_arm[rep_arm]

    gold_by_id: Dict[str, Dict[str, Any]] = {}
    if locked_eval_path is not None:
        gold_by_id = {str(r.get("id")): r for r in iter_jsonl(locked_eval_path)}

    corpus_by_id: Dict[str, Dict[str, Any]] = {}
    if corpus_path is not None:
        needed_ids = set()
        for r in rows:
            raw_hids = (
                r["retained_hit_ids"]
                if ("retained_hit_ids" in r and r["retained_hit_ids"] is not None)
                else (r["hit_ids"] if ("hit_ids" in r and r["hit_ids"] is not None) else [])
            )
            for hid in raw_hids:
                if hid is not None:
                    needed_ids.add(str(hid))
        for rec in iter_jsonl(corpus_path):
            rid = str(rec.get("id") or "")
            if rid in needed_ids:
                corpus_by_id[rid] = rec

    raw_tokens_total = 0
    orig_tokens_total = 0
    compact_tokens_total = 0
    n_queries = 0
    n_exceed_compact = 0
    n_exceed_1024 = 0
    n_exceed_raw_budget = 0
    raw_vis_hits = 0
    compact_vis_hits = 0
    exp_sym_total = 0
    n_sym_queries = 0
    n_partial_corpus_ineligible = 0
    raw_sym_retention_all = 0
    compact_sym_retention_all = 0
    per_doc_hit_counts: List[int] = []

    for r in rows:
        n_queries += 1
        # P2-09: explicit key/None checks so `retained_hit_ids: []` and `retained_doc_tokens: 0` are preserved.
        raw_hids = (
            r["retained_hit_ids"]
            if ("retained_hit_ids" in r and r["retained_hit_ids"] is not None)
            else (r["hit_ids"] if ("hit_ids" in r and r["hit_ids"] is not None) else [])
        )
        hit_ids = [str(x) for x in raw_hids if x is not None]
        per_doc_hit_counts.append(len(hit_ids))
        has_ret_tok = "retained_doc_tokens" in r and r["retained_doc_tokens"] is not None
        doc_tok_opt = int(r["doc_tokens"]) if ("doc_tokens" in r and r["doc_tokens"] is not None) else None
        orig_tok = int(r["original_doc_tokens"]) if ("original_doc_tokens" in r and r["original_doc_tokens"] is not None) else 0
        ret_tok = int(r["retained_doc_tokens"]) if has_ret_tok else orig_tok
        orig_tokens_total += orig_tok
        if ret_tok > budget_tokens:
            n_exceed_compact += 1
        if ret_tok > 1024:
            n_exceed_1024 += 1
        if ret_tok >= raw_budget_tokens:
            n_exceed_raw_budget += 1

        gold = gold_by_id.get(str(r.get("id")))
        q_txt = str((gold or {}).get("query_text") or "")
        exp_syms: Set[str] = set()
        if gold is not None:
            explicit = gold.get("expected_symbols")
            if explicit:
                exp_syms = set(explicit)
            elif gold.get("expected_answer"):
                exp_syms = set(extract_expected_symbols(str(gold["expected_answer"])))

        if corpus_by_id and hit_ids:
            chunks = [corpus_by_id[h] for h in hit_ids if h in corpus_by_id]
            all_chunks_present = len(chunks) == len(hit_ids)
            raw_joined = "\n\n".join(str(c.get("content") or "") for c in chunks)
            raw_tok_matches = list(_WORD_TOK_RE.finditer(raw_joined))
            full_chunk_tokens = len(raw_tok_matches)
            # P2-09: Exclude truncated rows directly from trace metadata (never compare
            # model token count against regex word-token count).
            is_truncated_partial = (r.get("was_truncated") is True) or (
                doc_tok_opt is not None and has_ret_tok and ret_tok < doc_tok_opt
            )
            raw_tok_est = min(full_chunk_tokens, raw_budget_tokens)
            # Clip raw text at the exact character boundary of raw_budget_tokens so `::`/`.` formatting stays intact.
            if full_chunk_tokens > raw_budget_tokens:
                raw_clipped = raw_joined[: raw_tok_matches[raw_budget_tokens - 1].end()]
            else:
                raw_clipped = raw_joined
            compact_txt, compact_tok, _kept = compile_compact_evidence_text(
                chunks, q_txt, budget_tokens=budget_tokens
            )
            raw_tokens_total += raw_tok_est
            compact_tokens_total += compact_tok
            if exp_syms:
                if not all_chunks_present or is_truncated_partial:
                    n_partial_corpus_ineligible += 1
                else:
                    n_sym_queries += 1
                    rv, tot = _symbol_visibility(raw_clipped, exp_syms)
                    cv, _ = _symbol_visibility(compact_txt, exp_syms)
                    raw_vis_hits += rv
                    compact_vis_hits += cv
                    exp_sym_total += tot
                    if rv == tot:
                        raw_sym_retention_all += 1
                    if cv == tot:
                        compact_sym_retention_all += 1
        else:
            if corpus_path is not None and hit_ids and exp_syms:
                n_partial_corpus_ineligible += 1
            raw_tokens_total += min(ret_tok, raw_budget_tokens) if ret_tok > 0 else 0
            compact_tokens_total += min(ret_tok, budget_tokens) if ret_tok > 0 else 0

    denom_raw = max(1, raw_tokens_total)
    reduction_ratio = round(compact_tokens_total / denom_raw, 4)
    savings_pct = round(100.0 * (1.0 - compact_tokens_total / denom_raw), 2)
    mib = float(1024 * 1024)
    mode = "exact_corpus_and_gold" if (corpus_by_id and gold_by_id) else (
        "exact_corpus_no_gold" if corpus_by_id else "trace_only_no_corpus"
    )
    out: Dict[str, Any] = {
        "mode": mode,
        "traces_path": str(traces_path),
        "corpus_path": str(corpus_path) if corpus_path else None,
        "locked_eval_path": str(locked_eval_path) if locked_eval_path else None,
        "representative_arm": rep_arm,
        "n_queries": n_queries,
        "budget_tokens": budget_tokens,
        "raw_budget_tokens": raw_budget_tokens,
        "mean_retained_hits": round(sum(per_doc_hit_counts) / max(1, len(per_doc_hit_counts)), 2),
        "mean_original_doc_tokens": round(orig_tokens_total / max(1, n_queries), 1),
        "mean_raw_tokens": round(raw_tokens_total / max(1, n_queries), 1),
        "mean_compact_tokens": round(compact_tokens_total / max(1, n_queries), 1),
        "raw_tokens_total": raw_tokens_total,
        "compact_tokens_total": compact_tokens_total,
        "token_reduction_ratio": reduction_ratio,
        "token_savings_pct": savings_pct,
        "queries_exceeding_compact_budget": n_exceed_compact,
        "queries_exceeding_compact_budget_pct": round(100.0 * n_exceed_compact / max(1, n_queries), 2),
        "queries_exceeding_1024_pct": round(100.0 * n_exceed_1024 / max(1, n_queries), 2),
        "queries_at_or_above_raw_budget_pct": round(100.0 * n_exceed_raw_budget / max(1, n_queries), 2),
        "kv_mib_raw_fa4_l23q8_restq4": round(raw_tokens_total * _BOLT_FA4_L23Q8_RESTQ4_BPT / mib, 2),
        "kv_mib_compact_fa4_l23q8_restq4": round(compact_tokens_total * _BOLT_FA4_L23Q8_RESTQ4_BPT / mib, 2),
        "kv_mib_saved_fa4_l23q8_restq4": round((raw_tokens_total - compact_tokens_total) * _BOLT_FA4_L23Q8_RESTQ4_BPT / mib, 2),
        "kv_mib_saved_fa5_bf16": round((raw_tokens_total - compact_tokens_total) * _BOLT_FA5_BF16_BPT / mib, 2),
    }
    if corpus_by_id and gold_by_id:
        out["expected_symbol_visibility"] = {
            "n_symbol_queries": n_sym_queries,
            "ineligible_partial_corpus_queries": n_partial_corpus_ineligible,
            "expected_symbols_total": exp_sym_total,
            "raw_visible_count": raw_vis_hits,
            "compact_visible_count": compact_vis_hits,
            "raw_visibility_rate": round(raw_vis_hits / max(1, exp_sym_total), 4),
            "compact_visibility_rate": round(compact_vis_hits / max(1, exp_sym_total), 4),
            "retention_vs_raw": round(compact_vis_hits / max(1, raw_vis_hits), 4) if raw_vis_hits > 0 else None,
            "raw_all_symbols_visible_queries": raw_sym_retention_all,
            "compact_all_symbols_visible_queries": compact_sym_retention_all,
        }
    else:
        out["expected_symbol_visibility"] = None
    return out


def format_markdown_summary(res: Dict[str, Any]) -> str:
    lines = [
        f"# SCIP Evidence Compression Report: `{Path(res['traces_path']).name}`",
        "",
        f"- Mode: `{res['mode']}` (arm: `{res['representative_arm']}`, `n={res['n_queries']}`)",
        f"- Budgets: compact `{res['budget_tokens']}` tok vs raw `{res['raw_budget_tokens']}` tok",
        f"- Mean tokens: orig `{res['mean_original_doc_tokens']}` | raw `{res['mean_raw_tokens']}` | compact `{res['mean_compact_tokens']}`",
        f"- Token reduction ratio: **`{res['token_reduction_ratio']}`** (`{res['token_savings_pct']}%` saved)",
        f"- Queries > `{res['budget_tokens']}` tok: `{res['queries_exceeding_compact_budget']}/{res['n_queries']}` (`{res['queries_exceeding_compact_budget_pct']}%`)",
        f"- KV saved (`fa_5_11_17_23 l23q8_restq4`): **`{res['kv_mib_saved_fa4_l23q8_restq4']} MiB`** (`{res['kv_mib_raw_fa4_l23q8_restq4']} -> {res['kv_mib_compact_fa4_l23q8_restq4']} MiB`)",
    ]
    vis = res.get("expected_symbol_visibility")
    if vis is not None:
        lines.append(
            f"- Symbol visibility: raw `{vis['raw_visibility_rate']}` vs compact `{vis['compact_visibility_rate']}` "
            f"(retention vs raw: **`{vis['retention_vs_raw']}`**, `n_sym_queries={vis['n_symbol_queries']}`)"
        )
    else:
        lines.append("- Symbol visibility: `n/a` (pass `--corpus` and `--locked-eval` for exact chunk/gold visibility)")
    return "\n".join(lines) + "\n"


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Evaluate 512-tok SCIP-guided compact evidence vs 2048-tok raw evidence.")
    p.add_argument("--traces", required=True, help="Path to suite2_traces.jsonl")
    p.add_argument("--corpus", default="", help="Optional corpus JSONL(.gz) for exact chunk reconstruction")
    p.add_argument("--locked-eval", default="", help="Optional locked eval JSONL(.gz) for expected-symbol visibility")
    p.add_argument("--budget-tokens", type=int, default=512)
    p.add_argument("--raw-budget-tokens", type=int, default=2048)
    p.add_argument("--output-json", default="")
    p.add_argument("--output-md", default="")
    return p


def main() -> int:
    args = build_arg_parser().parse_args()
    res = evaluate_scip_compression(
        Path(args.traces),
        corpus_path=Path(args.corpus) if args.corpus else None,
        locked_eval_path=Path(args.locked_eval) if args.locked_eval else None,
        budget_tokens=args.budget_tokens,
        raw_budget_tokens=args.raw_budget_tokens,
    )
    if args.output_json:
        out_j = Path(args.output_json)
        out_j.parent.mkdir(parents=True, exist_ok=True)
        out_j.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    md = format_markdown_summary(res)
    if args.output_md:
        out_m = Path(args.output_md)
        out_m.parent.mkdir(parents=True, exist_ok=True)
        out_m.write_text(md, encoding="utf-8")
    print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
