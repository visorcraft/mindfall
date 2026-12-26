#!/usr/bin/env python3
"""Strictly held-out 3x expanded locked evaluation split builder (`locked_360+`).

Constructs a canonical `locked_120_chat.jsonl`-compatible expanded evaluation split
(default `380` rows across all 6 domains targeting `>= 180` symbol-bearing rows) strictly
from verified evaluator-only source queries (e.g., `p2_locked_eval_v1/queries_eval.jsonl`),
NEVER fabricating synthetic noise, and runs fail-closed anti-leakage verification against
ALL supplied training JSONL / `.jsonl.gz` files:
  1. SHA-256 normalized query text disjointness (`zero_query_sha256_overlap`)
  2. Exact `(domain, query_id)` disjointness (`zero_query_id_overlap`)
  3. Exact entity identifier disjointness (`instance_id`, `persona_id`, `commit`,
     `question_id` when present in training metadata)
  4. Long normalized prompt substring containment (`>= 48` chars) against training user turns
"""

from __future__ import annotations

import argparse
import collections
import gzip
import hashlib
import json
import random
import re
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

try:
    from eval_approach1 import extract_expected_symbols
except ImportError:
    _FALLBACK_SYM_RE = re.compile(
        r"(?:[A-Za-z0-9_.-]+/)+[A-Za-z0-9_.-]+"
        r"|\b[A-Za-z_][A-Za-z0-9_]*::[A-Za-z0-9_:]+"
        r"|\b[A-Za-z_][A-Za-z0-9_]*_[A-Za-z0-9_]+\b"
        r"|\b[0-9a-f]{7,40}\b"
    )

    def extract_expected_symbols(text: str) -> Set[str]:
        return set(_FALLBACK_SYM_RE.findall(text or ""))


DEFAULT_DOMAIN_QUOTAS: Dict[str, int] = {
    "formal_papers_2023_locked_eval": 50,
    "git_evolution_locked_eval": 70,
    "swe_locked_eval": 80,
    "longmemeval_s_locked_test": 60,
    "memoryagentbench_locked_eval": 60,
    "personamem_locked_eval": 60,
}

_WS_RE = re.compile(r"\s+")
_QUESTION_SPLIT_RE = re.compile(r"(?:^|\n)Question:\s*\n", re.IGNORECASE)


def normalize_overlap_text(text: str) -> str:
    """Canonical lowercase whitespace-collapsed normalization for SHA-256 & substring checks."""
    s = str(text or "").strip().lower()
    s = re.sub(r"\[current date:[^\]]*\]", " ", s)
    s = _WS_RE.sub(" ", s).strip()
    return s


def text_sha256(norm_text: str) -> str:
    return hashlib.sha256(norm_text.encode("utf-8")).hexdigest()


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            buf = fh.read(4 * 1024 * 1024)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def _iter_jsonl_any(path: Path) -> Iterable[Dict[str, Any]]:
    opener = gzip.open if path.name.endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8") as fh:
        for ln in fh:
            if ln.strip():
                yield json.loads(ln)


def _extract_training_question_texts(row: Dict[str, Any]) -> List[str]:
    """Extract all candidate query/user-prompt texts from SFT/CF/chat training rows."""
    out: List[str] = []
    for k in ("query_text", "question", "query", "prompt"):
        v = row.get(k)
        if isinstance(v, str) and v.strip():
            out.append(v.strip())
    msgs = row.get("messages")
    if isinstance(msgs, list):
        for m in msgs:
            if not isinstance(m, dict):
                continue
            if str(m.get("role") or "").lower() != "user":
                continue
            content = str(m.get("content") or "").strip()
            if not content:
                continue
            parts = _QUESTION_SPLIT_RE.split(content)
            if len(parts) > 1 and parts[-1].strip():
                out.append(parts[-1].strip())
            else:
                out.append(content)
    return out


def _extract_entity_keys(row: Dict[str, Any]) -> Set[Tuple[str, str]]:
    """Extract domain-specific entity IDs (`instance_id`, `persona_id`, `commit`, `lme_qid`)."""
    keys: Set[Tuple[str, str]] = set()
    meta = row.get("metadata") if isinstance(row.get("metadata"), dict) else {}
    for src in (row, meta):
        for field, tag in (
            ("instance_id", "swe_instance_id"),
            ("swe_instance_id", "swe_instance_id"),
            ("persona_id", "persona_id"),
            ("commit_sha", "git_commit"),
            ("commit", "git_commit"),
            ("lme_question_id", "lme_qid"),
        ):
            val = src.get(field)
            if val is not None and str(val).strip():
                keys.add((tag, str(val).strip()))
    return keys


def _interior_long_tokens(norm_text: str) -> List[str]:
    """Return unique `>= 6`-char tokens strictly interior to `norm_text` (not touching index 0 or end).

    Any interior token of a string `A` MUST appear verbatim as a whole `[a-z0-9_]{6,}` token
    in any superstring `B` containing `A`, guaranteeing zero false-negative pruning.
    """
    n = len(norm_text)
    out: Set[str] = set()
    for m in re.finditer(r"[a-z0-9_]{6,}", norm_text):
        if m.start() > 0 and m.end() < n:
            out.add(m.group(0))
    return sorted(out)


def build_training_disjointness_index(
    train_paths: Sequence[Path],
    *,
    min_substring_chars: int = 48,
) -> Dict[str, Any]:
    """Index SHA-256 query hashes, `(domain, query_id)` keys, entity IDs, and normalized user texts.

    Maintains BOTH forward `token_postings` (`norm in long_train_texts[ti]`) AND exact
    `reverse_postings` + `short_token_train_texts` (`long_train_texts[ti] in norm`) so
    substring containment has zero false negatives even when an eval candidate adds rarer
    extra tokens or consists solely of short (`< 6`-char) words.
    """
    query_hashes: Set[str] = set()
    domain_qids: Set[Tuple[str, str]] = set()
    entity_keys: Set[Tuple[str, str]] = set()
    long_train_texts: List[str] = []
    seen_norm_texts: Set[str] = set()
    token_postings: Dict[str, List[int]] = collections.defaultdict(list)
    files_meta: List[Dict[str, Any]] = []

    for tp in train_paths:
        fp = Path(tp)
        if not fp.is_file():
            raise FileNotFoundError(f"--train-jsonl file not found: {fp}")
        f_sha = _file_sha256(fp)
        n_rows = 0
        for row in _iter_jsonl_any(fp):
            n_rows += 1
            dom = str(row.get("domain") or "").strip()
            qid = row.get("query_id")
            if dom and qid is not None:
                domain_qids.add((dom, str(qid)))
            entity_keys.update(_extract_entity_keys(row))
            for q_raw in _extract_training_question_texts(row):
                norm = normalize_overlap_text(q_raw)
                if not norm:
                    continue
                query_hashes.add(text_sha256(norm))
                if len(norm) >= int(min_substring_chars) and norm not in seen_norm_texts:
                    seen_norm_texts.add(norm)
                    idx_t = len(long_train_texts)
                    long_train_texts.append(norm)
                    for tok in set(re.findall(r"[a-z0-9_]{6,}", norm)):
                        token_postings[tok].append(idx_t)
        files_meta.append({"path": str(fp), "sha256": f_sha, "rows_scanned": n_rows})

    # Index each training text under its OWN rarest interior >=6-char token for zero-FN reverse checks.
    reverse_postings: Dict[str, List[int]] = collections.defaultdict(list)
    short_token_train_texts: List[int] = []
    for idx_t, t_norm in enumerate(long_train_texts):
        inter = _interior_long_tokens(t_norm)
        if not inter:
            short_token_train_texts.append(idx_t)
        else:
            rarest_tok = min(inter, key=lambda t: (len(token_postings[t]), t))
            reverse_postings[rarest_tok].append(idx_t)

    return {
        "files": files_meta,
        "query_hashes": query_hashes,
        "domain_qids": domain_qids,
        "entity_keys": entity_keys,
        "long_train_texts": long_train_texts,
        "token_postings": token_postings,
        "reverse_postings": reverse_postings,
        "short_token_train_texts": short_token_train_texts,
        "min_substring_chars": int(min_substring_chars),
    }


def find_training_overlaps(
    candidates: Sequence[Dict[str, Any]],
    train_index: Dict[str, Any],
) -> List[Dict[str, Any]]:
    """Return every leakage collision between `candidates` and `train_index` (zero false negatives)."""
    q_hashes: Set[str] = train_index["query_hashes"]
    dom_qids: Set[Tuple[str, str]] = train_index["domain_qids"]
    ent_keys: Set[Tuple[str, str]] = train_index["entity_keys"]
    long_texts: List[str] = train_index["long_train_texts"]
    postings: Dict[str, List[int]] = train_index["token_postings"]
    rev_postings: Dict[str, List[int]] = train_index.get("reverse_postings") or {}
    short_train_idxs: List[int] = train_index.get("short_token_train_texts") or []
    min_sub = int(train_index.get("min_substring_chars", 48))

    overlaps: List[Dict[str, Any]] = []
    for r in candidates:
        qid = str(r.get("query_id", r.get("id", "")))
        dom = str(r.get("domain") or "")
        q_raw = str(r.get("query_text") or r.get("question") or "")
        norm = normalize_overlap_text(q_raw)
        q_sha = text_sha256(norm) if norm else ""

        if dom and qid and (dom, qid) in dom_qids:
            overlaps.append({"query_id": qid, "domain": dom, "kind": "exact_domain_query_id"})
            continue
        if q_sha and q_sha in q_hashes:
            overlaps.append({"query_id": qid, "domain": dom, "kind": "exact_query_sha256", "sha256": q_sha})
            continue
        row_ents = _extract_entity_keys(r)
        hit_ents = row_ents & ent_keys
        if hit_ents:
            overlaps.append(
                {
                    "query_id": qid,
                    "domain": dom,
                    "kind": "entity_id_overlap",
                    "entities": sorted(f"{k}={v}" for k, v in hit_ents),
                }
            )
            continue
        if len(norm) >= min_sub and long_texts:
            matched_sub = False
            # 1. Forward containment (`norm in long_texts[ti]`):
            #    Any interior >=6-char token of `norm` MUST appear in `long_texts[ti]`.
            inter_q = _interior_long_tokens(norm)
            if inter_q:
                if all(t in postings for t in inter_q):
                    rarest_q = min(inter_q, key=lambda t: (len(postings[t]), t))
                    if any(norm in long_texts[ti] for ti in postings[rarest_q]):
                        matched_sub = True
            else:
                if any(norm in t_norm for t_norm in long_texts):
                    matched_sub = True

            # 2. Reverse containment (`long_texts[ti] in norm`):
            #    Check EVERY >=6-char token in `norm` against `reverse_postings` + all short-token train texts.
            if not matched_sub:
                all_q_toks = set(re.findall(r"[a-z0-9_]{6,}", norm))
                checked_rev: Set[int] = set()
                for tok in all_q_toks:
                    for ti in rev_postings.get(tok, ()):
                        if ti in checked_rev:
                            continue
                        checked_rev.add(ti)
                        if long_texts[ti] in norm:
                            matched_sub = True
                            break
                    if matched_sub:
                        break
            if not matched_sub and short_train_idxs:
                if any(long_texts[ti] in norm for ti in short_train_idxs):
                    matched_sub = True

            if matched_sub:
                overlaps.append(
                    {
                        "query_id": qid,
                        "domain": dom,
                        "kind": "substring_text_overlap",
                        "preview": norm[:96],
                    }
                )
    return overlaps


def row_has_expected_symbols(row: Dict[str, Any]) -> bool:
    explicit = row.get("expected_symbols")
    if explicit:
        return True
    return bool(extract_expected_symbols(str(row.get("expected_answer") or "")))


def _parse_domain_quotas(raw: str) -> Dict[str, int]:
    if not str(raw or "").strip():
        return dict(DEFAULT_DOMAIN_QUOTAS)
    s = str(raw).strip()
    if s.startswith("{"):
        parsed = json.loads(s)
        return {str(k): int(v) for k, v in parsed.items()}
    out: Dict[str, int] = {}
    for part in s.split(","):
        part = part.strip()
        if not part:
            continue
        if "=" not in part:
            raise ValueError(f"Invalid --domain-quotas entry {part!r}; expected domain=count")
        k, v = part.split("=", 1)
        out[k.strip()] = int(v.strip())
    return out


def select_expanded_locked_eval(
    source_rows: Sequence[Dict[str, Any]],
    *,
    domain_quotas: Dict[str, int],
    locked_120_qids: Optional[Set[str]] = None,
    superset_locked_120: bool = True,
    disjoint_from_locked_120: bool = False,
    min_symbol_rows: int = 180,
    seed: int = 42,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Deterministically select a stratified expanded held-out split targeting `>= 180` symbol rows."""
    if superset_locked_120 and disjoint_from_locked_120:
        raise ValueError("Cannot set both superset_locked_120=True and disjoint_from_locked_120=True")

    l120 = set(locked_120_qids or ())
    by_dom: Dict[str, List[Dict[str, Any]]] = collections.defaultdict(list)
    seen_qids: Set[str] = set()
    for r in sorted(source_rows, key=lambda x: (str(x.get("domain") or ""), int(x["query_id"]) if str(x.get("query_id", "")).isdigit() else str(x.get("query_id", "")))):
        qid = str(r.get("query_id"))
        if qid in seen_qids:
            continue
        seen_qids.add(qid)
        if disjoint_from_locked_120 and qid in l120:
            continue
        by_dom[str(r.get("domain") or "unknown")].append(r)

    rng = random.Random(int(seed))
    selected: List[Dict[str, Any]] = []
    available_report: Dict[str, Any] = {}
    selected_report: Dict[str, Any] = {}

    for dom in sorted(set(by_dom.keys()) | set(domain_quotas.keys())):
        pool = list(by_dom.get(dom, []))
        avail_sym = sum(1 for r in pool if row_has_expected_symbols(r))
        avail_abs = sum(1 for r in pool if bool(r.get("abstain")))
        available_report[dom] = {
            "total": len(pool),
            "symbol_bearing": avail_sym,
            "abstain": avail_abs,
        }
        quota = int(domain_quotas.get(dom, 0))
        if quota <= 0 or not pool:
            continue

        picked: List[Dict[str, Any]] = []
        picked_ids: Set[str] = set()

        # 1. If supersetting locked_120, include existing locked_120 rows first for exact traceability.
        if superset_locked_120 and l120:
            for r in pool:
                qid = str(r.get("query_id"))
                if qid in l120 and len(picked) < quota:
                    picked.append(r)
                    picked_ids.add(qid)

        # 2. Fill remaining quota stratified by (symbol_bearing, abstain, question_type) deterministically.
        rem_pool = [r for r in pool if str(r.get("query_id")) not in picked_ids]
        need = max(0, min(quota, len(pool)) - len(picked))
        if need > 0 and rem_pool:
            strata: Dict[Tuple[bool, bool, str], List[Dict[str, Any]]] = collections.defaultdict(list)
            for r in rem_pool:
                sk = (
                    row_has_expected_symbols(r),
                    bool(r.get("abstain")),
                    str(r.get("question_type") or "unknown"),
                )
                strata[sk].append(r)
            s_keys = sorted(strata.keys())
            for sk in s_keys:
                rng.shuffle(strata[sk])
            # Proportional stratified allocation across strata within the domain
            raw_q = {sk: need * len(strata[sk]) / float(len(rem_pool)) for sk in s_keys}
            alloc = {sk: min(len(strata[sk]), int(raw_q[sk])) for sk in s_keys}
            left = need - sum(alloc.values())
            for sk in sorted(s_keys, key=lambda k: (-(raw_q[k] - alloc[k]), k)):
                if left <= 0:
                    break
                if alloc[sk] < len(strata[sk]):
                    alloc[sk] += 1
                    left -= 1
            for sk in s_keys:
                for r in strata[sk][: alloc[sk]]:
                    picked.append(r)
                    picked_ids.add(str(r.get("query_id")))

        # Preserve canonical deterministic ordering within each domain
        picked.sort(key=lambda x: int(x["query_id"]) if str(x.get("query_id", "")).isdigit() else str(x.get("query_id", "")))
        selected.extend(picked)
        selected_report[dom] = {
            "quota_requested": quota,
            "selected": len(picked),
            "symbol_bearing": sum(1 for r in picked if row_has_expected_symbols(r)),
            "abstain": sum(1 for r in picked if bool(r.get("abstain"))),
            "in_locked_120": sum(1 for r in picked if str(r.get("query_id")) in l120),
            "new_vs_locked_120": sum(1 for r in picked if str(r.get("query_id")) not in l120),
        }

    total_sym = sum(1 for r in selected if row_has_expected_symbols(r))
    # If slightly under min_symbol_rows due to random stratum rounding in a mixed domain (e.g. git),
    # deterministically swap non-symbol non-locked_120 rows within git_evolution for held-out symbol rows.
    if total_sym < int(min_symbol_rows):
        picked_id_set = {str(r.get("query_id")) for r in selected}
        for dom in ("git_evolution_locked_eval", "swe_locked_eval", "formal_papers_2023_locked_eval"):
            if total_sym >= int(min_symbol_rows):
                break
            unused_syms = [
                r
                for r in by_dom.get(dom, [])
                if str(r.get("query_id")) not in picked_id_set and row_has_expected_symbols(r)
            ]
            rng.shuffle(unused_syms)
            swappable_indices = [
                i
                for i, r in enumerate(selected)
                if str(r.get("domain")) == dom
                and not row_has_expected_symbols(r)
                and (not superset_locked_120 or str(r.get("query_id")) not in l120)
            ]
            for idx_swap, sym_row in zip(swappable_indices, unused_syms):
                if total_sym >= int(min_symbol_rows):
                    break
                old_qid = str(selected[idx_swap].get("query_id"))
                picked_id_set.discard(old_qid)
                selected[idx_swap] = sym_row
                picked_id_set.add(str(sym_row.get("query_id")))
                total_sym += 1
            if dom in selected_report:
                dom_rows = [r for r in selected if str(r.get("domain")) == dom]
                selected_report[dom]["symbol_bearing"] = sum(
                    1 for r in dom_rows if row_has_expected_symbols(r)
                )

    stats = {
        "available_pool_by_domain": available_report,
        "selected_by_domain": selected_report,
        "total_available": sum(v["total"] for v in available_report.values()),
        "total_available_symbol_bearing": sum(v["symbol_bearing"] for v in available_report.values()),
        "total_selected": len(selected),
        "total_symbol_bearing": sum(1 for r in selected if row_has_expected_symbols(r)),
        "total_abstain": sum(1 for r in selected if bool(r.get("abstain"))),
        "total_in_locked_120": sum(1 for r in selected if str(r.get("query_id")) in l120),
        "total_new_vs_locked_120": sum(1 for r in selected if str(r.get("query_id")) not in l120),
    }
    return selected, stats


def build_locked_expanded_split(
    source_queries_path: Path,
    output_jsonl_path: Path,
    *,
    train_paths: Sequence[Path],
    locked_120_path: Optional[Path] = None,
    domain_quotas: Optional[Dict[str, int]] = None,
    superset_locked_120: bool = True,
    disjoint_from_locked_120: bool = False,
    min_total_rows: int = 360,
    min_symbol_rows: int = 180,
    fail_on_shortfall: bool = False,
    filter_overlapping_candidates: bool = False,
    seed: int = 42,
) -> Dict[str, Any]:
    """Build strictly held-out expanded eval JSONL + fail-closed anti-leakage manifest."""
    if not source_queries_path.is_file():
        raise FileNotFoundError(f"--source-queries not found: {source_queries_path}")
    if not train_paths:
        raise ValueError("At least one --train-jsonl path is required for fail-closed disjointness verification")

    source_rows = list(_iter_jsonl_any(source_queries_path))
    source_sha = _file_sha256(source_queries_path)
    train_index = build_training_disjointness_index(train_paths)

    locked_120_qids: Set[str] = set()
    if locked_120_path is not None:
        if not locked_120_path.is_file():
            raise FileNotFoundError(f"--locked-120 not found: {locked_120_path}")
        for r in _iter_jsonl_any(locked_120_path):
            qid = r.get("query_id") if r.get("query_id") is not None else r.get("id")
            if qid is not None:
                locked_120_qids.add(str(qid))

    # Optionally pre-filter any overlapping rows from source pool ONLY if explicitly requested;
    # otherwise fail closed immediately on any overlap in the selected split!
    candidate_pool = source_rows
    pre_filtered_overlaps: List[Dict[str, Any]] = []
    if filter_overlapping_candidates:
        pre_filtered_overlaps = find_training_overlaps(source_rows, train_index)
        bad_keys = {(str(o.get("domain") or ""), str(o.get("query_id") or "")) for o in pre_filtered_overlaps}
        candidate_pool = [
            r for r in source_rows if (str(r.get("domain") or ""), str(r.get("query_id"))) not in bad_keys
        ]

    quotas = dict(DEFAULT_DOMAIN_QUOTAS if domain_quotas is None else domain_quotas)
    selected, stats = select_expanded_locked_eval(
        candidate_pool,
        domain_quotas=quotas,
        locked_120_qids=locked_120_qids,
        superset_locked_120=superset_locked_120,
        disjoint_from_locked_120=disjoint_from_locked_120,
        min_symbol_rows=int(min_symbol_rows),
        seed=int(seed),
    )

    # Mandatory fail-closed verification on the final selected split!
    final_overlaps = find_training_overlaps(selected, train_index)
    if final_overlaps:
        raise RuntimeError(
            f"FAIL-CLOSED ANTI-LEAKAGE VIOLATION: {len(final_overlaps)} selected eval row(s) "
            f"overlap with training data! First 3: {final_overlaps[:3]}"
        )

    meets_total = stats["total_selected"] >= int(min_total_rows)
    meets_symbols = stats["total_symbol_bearing"] >= int(min_symbol_rows)
    if fail_on_shortfall and (not meets_total or not meets_symbols):
        raise RuntimeError(
            f"Expanded split shortfall: selected={stats['total_selected']} (min {min_total_rows}), "
            f"symbol_bearing={stats['total_symbol_bearing']} (min {min_symbol_rows})"
        )

    output_jsonl_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = output_jsonl_path.with_suffix(".jsonl.tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        for r in selected:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    tmp.replace(output_jsonl_path)
    out_sha = _file_sha256(output_jsonl_path)

    manifest = {
        "evaluator_only": True,
        "seed": int(seed),
        "source_queries_path": str(source_queries_path),
        "source_queries_sha256": source_sha,
        "output_jsonl_path": str(output_jsonl_path),
        "output_jsonl_sha256": out_sha,
        "locked_120_path": str(locked_120_path) if locked_120_path else None,
        "superset_locked_120": bool(superset_locked_120),
        "disjoint_from_locked_120": bool(disjoint_from_locked_120),
        "train_files_audited": train_index["files"],
        "disjointness_verified": True,
        "final_overlap_count": 0,
        "pre_filtered_overlap_count": len(pre_filtered_overlaps),
        "meets_min_total_rows": meets_total,
        "meets_min_symbol_rows": meets_symbols,
        "min_total_rows": int(min_total_rows),
        "min_symbol_rows": int(min_symbol_rows),
        **stats,
    }
    manifest_path = output_jsonl_path.with_suffix(".manifest.json")
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Build strictly held-out 3x expanded locked evaluation split (locked_360+)"
    )
    p.add_argument("--source-queries", required=True, help="Full held-out queries_eval.jsonl path")
    p.add_argument("--output-jsonl", required=True, help="Output expanded locked eval JSONL path")
    p.add_argument(
        "--train-jsonl",
        action="append",
        required=True,
        help="Training JSONL / JSONL.GZ path(s) for fail-closed disjointness verification (repeatable)",
    )
    p.add_argument("--locked-120", default="", help="Optional locked_120_chat.jsonl for superset/disjoint selection")
    p.add_argument("--disjoint-from-locked-120", action="store_true", default=False, help="Exclude locked_120 rows instead of supersetting them")
    p.add_argument("--domain-quotas", default="", help="Optional domain=count comma list or JSON object")
    p.add_argument("--min-total-rows", type=int, default=360)
    p.add_argument("--min-symbol-rows", type=int, default=180)
    p.add_argument("--fail-on-shortfall", action="store_true", default=False)
    p.add_argument("--filter-overlapping-candidates", action="store_true", default=False)
    p.add_argument("--seed", type=int, default=42)
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    quotas = _parse_domain_quotas(args.domain_quotas)
    manifest = build_locked_expanded_split(
        Path(args.source_queries),
        Path(args.output_jsonl),
        train_paths=[Path(p) for p in args.train_jsonl],
        locked_120_path=Path(args.locked_120) if args.locked_120 else None,
        domain_quotas=quotas,
        superset_locked_120=not bool(args.disjoint_from_locked_120),
        disjoint_from_locked_120=bool(args.disjoint_from_locked_120),
        min_total_rows=int(args.min_total_rows),
        min_symbol_rows=int(args.min_symbol_rows),
        fail_on_shortfall=bool(args.fail_on_shortfall),
        filter_overlapping_candidates=bool(args.filter_overlapping_candidates),
        seed=int(args.seed),
    )
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
