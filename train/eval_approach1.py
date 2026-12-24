#!/usr/bin/env python3
"""Mindfall P2d — Approach 1 Closed-Loop & Offline Evaluator.

Measures:
  1. <mem_query> syntax validity rate
  2. Mode routing accuracy (hybrid / exact / as_of / none)
  3. Temporal routing accuracy (as_of mode + timestamp specification)
  4. <mem_supersede> precision, recall, F1
  5. Citation grounding rate & hallucinated-citation rate
  6. Abstention rate, precision, recall, and accuracy
  7. Exact-symbol fidelity (exact code identifier / commit SHA preservation)

Supports both:
  - --mode offline: scores pre-generated trajectories JSONL on CPU
  - --mode closed-loop: runs a HF causal LM (or --synthetic-smoke mock) against
    a flat-file corpus (JSONL/JSONL.GZ + optional flat f32 embeddings + BM25
    fallback) with mid-stream <mem_query> interception and <mem_result> injection.

Zero-Python-on-MongrelDB contract:
Operates strictly on flat JSONL / JSONL.GZ / f32 files. Never imports or
connects to MongrelDB.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import string
import sys
import time
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

try:
    from memory_protocol import (
        CITATION_PATTERNS,
        MEM_NOOP_RE,
        MEM_QUERY_FULL_RE,
        MEM_RESULT_FULL_RE,
        MEM_RETIRE_FULL_RE,
        MEM_SUPERSEDE_FULL_RE,
        MEM_WRITE_FULL_RE,
        detect_abstention,
        extract_citations,
        extract_result_memory_ids,
        find_mem_result_char_spans,
        format_error_result,
        format_mem_result,
        iter_jsonl,
        mask_control_and_result_spans_preserve_offsets,
        mask_mem_result_spans_preserve_offsets,
        parse_mem_queries,
        parse_mem_retires,
        parse_mem_supersedes,
        read_f32_matrix,
    )
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from memory_protocol import (
        CITATION_PATTERNS,
        MEM_NOOP_RE,
        MEM_QUERY_FULL_RE,
        MEM_RESULT_FULL_RE,
        MEM_RETIRE_FULL_RE,
        MEM_SUPERSEDE_FULL_RE,
        MEM_WRITE_FULL_RE,
        detect_abstention,
        extract_citations,
        extract_result_memory_ids,
        find_mem_result_char_spans,
        format_error_result,
        format_mem_result,
        iter_jsonl,
        mask_control_and_result_spans_preserve_offsets,
        mask_mem_result_spans_preserve_offsets,
        parse_mem_queries,
        parse_mem_retires,
        parse_mem_supersedes,
        read_f32_matrix,
    )

SYMBOL_TOKEN_RE = re.compile(
    r"\b(?:[A-Za-z_][A-Za-z0-9_]*(?:::[A-Za-z_][A-Za-z0-9_]*)+|"
    r"[a-z]+[A-Z][A-Za-z0-9_]*|"
    r"[A-Za-z_][A-Za-z0-9_]*_[A-Za-z0-9_]+|"
    # Commit-like hashes must contain at least one hex letter so pure-digit runs
    # (timestamps, null OIDs like 0000000) are never scored as symbols.
    r"(?=[0-9a-f]*[a-f])[0-9a-f]{7,40})\b"
)


class RepoScopeError(ValueError):
    """Fail-closed repository resolution / authorization error matching Rust ProtocolContext."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


def resolve_repo(
    raw_repo: Optional[str],
    default_repo: Optional[str] = None,
    repo_map: Optional[Dict[str, str]] = None,
    allowed_repos: Optional[Set[str]] = None,
    repo_aliases: Optional[Dict[str, str]] = None,
) -> Optional[str]:
    """Strictly resolve and authorize a repository identifier (1:1 with Rust resolve_repo)."""
    if raw_repo is None:
        resolved = str(default_repo) if default_repo is not None else None
    elif str(raw_repo).strip() == "":
        raise RepoScopeError("protocol_error", "repo attribute must not be empty")
    else:
        raw_s = str(raw_repo).strip()
        raw_low = raw_s.lower()
        aliases_low = (
            {str(k).strip().lower(): str(v).strip() for k, v in repo_aliases.items()}
            if repo_aliases
            else {}
        )
        if repo_map and raw_s in repo_map:
            resolved = str(repo_map[raw_s])
        elif aliases_low and raw_low in aliases_low:
            resolved = str(aliases_low[raw_low])
        elif bool(re.fullmatch(r"-?[0-9]+", raw_s)):
            resolved = raw_s
        else:
            raise RepoScopeError("protocol_error", f"unknown repository identifier '{raw_s}'")

    if resolved is None:
        return None
    if allowed_repos is not None:
        if resolved not in {str(r) for r in allowed_repos}:
            raise RepoScopeError(
                "authorization_error",
                f"repository {resolved} is not authorized in this context",
            )
    elif default_repo is not None and resolved != str(default_repo):
        raise RepoScopeError(
            "authorization_error",
            f"repository {resolved} is not authorized in this context",
        )
    return resolved


def _is_ascii_word_byte(b: int) -> bool:
    return (48 <= b <= 57) or (65 <= b <= 90) or (97 <= b <= 122) or b == 95


def _is_quote_left_boundary(data: bytes, idx: int) -> bool:
    if idx == 0:
        return True
    b = data[idx - 1]
    return b in (9, 10, 11, 12, 13, 32, 40, 91, 58, 44, 61)


def _is_quote_right_boundary(data: bytes, idx: int) -> bool:
    if idx >= len(data):
        return True
    b = data[idx]
    return b in (9, 10, 11, 12, 13, 32, 41, 93, 44, 59, 46, 58, 33, 63)


def _is_camel_or_pascal_ident(tok: str) -> bool:
    if len(tok) < 2:
        return False
    b = tok.encode("utf-8")
    if not ((65 <= b[0] <= 90) or (97 <= b[0] <= 122)):
        return False
    if not all((48 <= c <= 57) or (65 <= c <= 90) or (97 <= c <= 122) for c in b):
        return False
    has_l2u = any(97 <= b[i] <= 122 and 65 <= b[i + 1] <= 90 for i in range(len(b) - 1))
    has_u2l = any(
        65 <= b[i] <= 90 and 65 <= b[i + 1] <= 90 and 97 <= b[i + 2] <= 122
        for i in range(len(b) - 2)
    )
    return has_l2u or has_u2l


def _is_hex_hash_token(tok: str) -> bool:
    n = len(tok)
    if not (7 <= n <= 40):
        return False
    b = tok.encode("utf-8")
    if not all((48 <= c <= 57) or (65 <= c <= 70) or (97 <= c <= 102) for c in b):
        return False
    return n >= 16 or any(48 <= c <= 57 for c in b)


def _is_snake_or_underscore_ident(tok: str) -> bool:
    if "_" not in tok:
        return False
    parts = tok.split("_")
    b = tok.encode("utf-8")
    return sum(1 for p in parts if p) >= 2 and all(_is_ascii_word_byte(c) for c in b)


def _is_dotted_ident_or_file(tok: str) -> bool:
    if "." not in tok:
        return False
    parts = tok.split(".")
    if len(parts) < 2:
        return False
    for p in parts:
        if not p or not all(_is_ascii_word_byte(c) for c in p.encode("utf-8")):
            return False
    return len(parts) >= 3 or len(parts[-1]) >= 2


def _classify_unquoted_token(raw: str) -> Optional[str]:
    if not raw:
        return None
    if "::" in raw:
        parts = raw.split("::")
        if len(parts) >= 2 and all(parts):
            return "qualified_ident"
    if "/" in raw and "://" not in raw:
        trimmed = raw.lstrip("./")
        if (
            "/" in trimmed
            or (raw.startswith("./") and bool(trimmed))
            or (raw.startswith("/") and len(trimmed) >= 1 and len(raw) >= 2)
        ):
            if sum(1 for p in raw.split("/") if p) >= 2 or raw.startswith("./"):
                return "path"
    if _is_snake_or_underscore_ident(raw):
        return "identifier"
    if _is_dotted_ident_or_file(raw):
        return "path"
    if _is_hex_hash_token(raw):
        return "hex_hash"
    if _is_camel_or_pascal_ident(raw):
        return "identifier"
    return None


def extract_exact_atoms(
    query: str, symbols: Optional[Sequence[str]] = None
) -> List[Tuple[str, str]]:
    """Mirror of Rust `mindfall::protocol::extract_exact_atoms` (P0.4)."""
    atoms: List[Tuple[str, str]] = []
    seen: Set[str] = set()

    def _push(kind: str, text: str) -> None:
        if text and text not in seen:
            seen.add(text)
            atoms.append((kind, text))

    data = query.encode("utf-8")
    masked = bytearray(data)
    i = 0
    while i < len(data):
        qch = data[i]
        is_delim = qch in (34, 96) or (qch == 39 and _is_quote_left_boundary(data, i))
        if is_delim:
            j = i + 1
            found_end = None
            while j < len(data):
                if data[j] == 10 and qch == 39:
                    break
                if data[j] == qch:
                    if qch != 39 or _is_quote_right_boundary(data, j + 1):
                        found_end = j
                        break
                j += 1
            if found_end is not None and found_end > i + 1:
                inner = data[i + 1 : found_end].decode("utf-8", errors="ignore")
                _push("quoted_literal", inner)
                for slot in range(i, found_end + 1):
                    masked[slot] = 32
                i = found_end + 1
                continue
        i += 1

    unquoted = bytes(masked).decode("utf-8", errors="replace")
    for ws_tok in unquoted.split():
        trimmed = ws_tok.lstrip("([<{").rstrip(".,;:!?)]}>")
        kind = _classify_unquoted_token(trimmed)
        if kind is not None:
            _push(kind, trimmed)

    for sym in symbols or ():
        s = str(sym).strip()
        if not s:
            continue
        kind = _classify_unquoted_token(s) or "identifier"
        _push(kind, s)

    if not atoms:
        raw = query.strip()
        if raw:
            _push("raw_phrase", raw)
    return atoms


def count_exact_atom_matches(atom: Tuple[str, str], haystack: str) -> int:
    """Mirror of Rust `mindfall::protocol::count_exact_atom_matches` (P0.4)."""
    kind, text = atom
    if not text:
        return 0
    needle = text.encode("utf-8")
    hay = haystack.encode("utf-8")
    nlen = len(needle)
    if nlen > len(hay):
        return 0
    check_boundary = kind not in ("quoted_literal", "raw_phrase")
    count = 0
    pos = 0
    limit = len(hay) - nlen
    while pos <= limit:
        if hay[pos : pos + nlen] == needle:
            left_ok = (not check_boundary) or pos == 0 or not _is_ascii_word_byte(hay[pos - 1])
            right_idx = pos + nlen
            right_ok = (
                (not check_boundary)
                or right_idx == len(hay)
                or not _is_ascii_word_byte(hay[right_idx])
            )
            if left_ok and right_ok:
                count += 1
                pos += nlen
                continue
        pos += 1
    return count


def exact_atom_matches(atom: Tuple[str, str], haystack: str) -> bool:
    return count_exact_atom_matches(atom, haystack) > 0


class FlatFileMemoryBank:
    """In-memory flat-file retrieval bank (JSONL + optional f32 embeddings).

    Strictly offline/Python-only for evaluation; never talks to MongrelDB.
    Honors repo_id, state='active', and bi-temporal [valid_from_ts, valid_to_ts]
    as_of filtering so closed-loop evals mirror MongrelDB semantics.
    """

    def __init__(
        self,
        corpus_records: Sequence[Dict[str, Any]],
        embeddings: Optional[np.ndarray] = None,
        repo_aliases: Optional[Dict[str, str]] = None,
    ) -> None:
        self.records = list(corpus_records)
        self._distinct_tenants: Set[str] = {
            str(r.get("tenant_id"))
            for r in self.records
            if r.get("tenant_id") is not None and str(r.get("tenant_id")) != ""
        }
        self.embeddings = embeddings
        self.repo_aliases: Dict[str, str] = (
            {str(k).strip().lower(): str(v).strip() for k, v in repo_aliases.items()}
            if repo_aliases
            else {}
        )
        if self.embeddings is not None:
            norms = np.clip(
                np.linalg.norm(self.embeddings, axis=1, keepdims=True), 1e-12, None
            )
            self.norm_embeddings = self.embeddings / norms
        else:
            self.norm_embeddings = None

        # Pre-tokenize docs only; BM25 df/avgdl are computed strictly per eligible
        # (repo, tenant, as_of, prefix) scope to prevent future-revision IDF leakage.
        self.doc_tokens: List[Counter] = []
        self.doc_lengths: List[int] = []
        self._scope_stats_cache: Dict[
            Tuple[Optional[str], Optional[str], Optional[int], Optional[str]],
            Tuple[List[int], Counter, float],
        ] = {}
        for rec in self.records:
            toks = self._tokenize(
                f"{rec.get('symbol_path', '')} {rec.get('content', '')}"
            )
            cnt = Counter(toks)
            self.doc_tokens.append(cnt)
            self.doc_lengths.append(sum(cnt.values()))

    @staticmethod
    def _tokenize(text: str) -> List[str]:
        raw = re.findall(r"[A-Za-z0-9_::/.-]+", text)
        out: List[str] = []
        for tok in raw:
            low = tok.lower()
            out.append(low)
            if "::" in low:
                out.extend(p for p in low.split("::") if p)
            if "_" in low:
                out.extend(p for p in low.split("_") if p)
        return out

    def _is_eligible(
        self,
        rec: Dict[str, Any],
        repo: Optional[str],
        tenant_id: Optional[str],
        as_of_ts: Optional[int],
        prefix: Optional[str],
    ) -> bool:
        if tenant_id is not None and tenant_id != "":
            if str(rec.get("tenant_id", "")) != str(tenant_id):
                return False
        if repo is not None and repo != "":
            rec_repo = str(rec.get("repo_id", ""))
            if str(repo) != rec_repo:
                return False
        if prefix:
            sym = str(rec.get("symbol_path", ""))
            if not sym.startswith(prefix):
                return False
        if as_of_ts is not None:
            vf = int(rec.get("valid_from_ts", 0))
            vt = int(rec.get("valid_to_ts", (1 << 63) - 1))
            if not (vf <= as_of_ts <= vt):
                return False
        else:
            if rec.get("state") != "active":
                return False
            if int(rec.get("valid_to_ts", (1 << 63) - 1)) != (1 << 63) - 1:
                return False
        return True

    def _scope_bm25_stats(
        self,
        repo: Optional[str],
        tenant_id: Optional[str],
        as_of_ts: Optional[int],
        prefix: Optional[str],
    ) -> Tuple[List[int], Counter, float]:
        key = (repo, tenant_id, as_of_ts, prefix)
        cached = self._scope_stats_cache.get(key)
        if cached is not None:
            return cached
        elig_idxs: List[int] = []
        df: Counter = Counter()
        total_len = 0
        for idx, rec in enumerate(self.records):
            if not self._is_eligible(
                rec,
                repo=repo,
                tenant_id=tenant_id,
                as_of_ts=as_of_ts,
                prefix=prefix,
            ):
                continue
            elig_idxs.append(idx)
            cnt = self.doc_tokens[idx]
            total_len += self.doc_lengths[idx]
            for t in cnt:
                df[t] += 1
        avgdl = total_len / max(1, len(elig_idxs))
        res = (elig_idxs, df, avgdl)
        self._scope_stats_cache[key] = res
        return res

    def search(
        self,
        query_text: str,
        mode: str = "hybrid",
        repo: Optional[str] = None,
        as_of: Optional[str] = None,
        prefix: Optional[str] = None,
        query_vec: Optional[np.ndarray] = None,
        top_k: int = 5,
        default_repo: Optional[str] = None,
        repo_map: Optional[Dict[str, str]] = None,
        allowed_repos: Optional[Set[str]] = None,
        tenant_id: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        as_of_ts: Optional[int] = None
        if mode == "as_of":
            if as_of is None or str(as_of).strip() == "":
                raise RepoScopeError("protocol_error", "mode='as_of' requires integer as_of timestamp")
            try:
                as_of_ts = int(str(as_of).strip())
            except ValueError as exc:
                raise RepoScopeError(
                    "protocol_error", f"invalid non-integer as_of timestamp '{as_of}'"
                ) from exc

        resolved_repo = resolve_repo(
            repo,
            default_repo=default_repo,
            repo_map=repo_map,
            allowed_repos=allowed_repos,
            repo_aliases=self.repo_aliases,
        )
        tenant_s = str(tenant_id).strip() if tenant_id is not None else None
        if tenant_s == "":
            tenant_s = None
        if tenant_s is None and len(self._distinct_tenants) > 1:
            raise RepoScopeError(
                "authorization_error",
                "ambiguous multi-tenant bank requires explicit tenant_id",
            )
        elig_idxs, scope_df, scope_avgdl = self._scope_bm25_stats(
            resolved_repo, tenant_s, as_of_ts, prefix
        )

        q_toks = self._tokenize(query_text)
        n_docs = max(1, len(elig_idxs))
        k1, b = 1.5, 0.75

        dense_scores: Optional[np.ndarray] = None
        if self.norm_embeddings is not None and query_vec is not None:
            qv = query_vec / max(1e-12, float(np.linalg.norm(query_vec)))
            dense_scores = self.norm_embeddings @ qv

        if mode == "exact":
            atoms = extract_exact_atoms(query_text)
            if not atoms:
                return []
            exact_ranked: List[Tuple[int, int, int, int]] = []
            for idx in elig_idxs:
                rec = self.records[idx]
                sym_path = str(rec.get("symbol_path", ""))
                content = str(rec.get("content", ""))
                hay = f"{sym_path}\n{content}"
                if not all(exact_atom_matches(a, hay) for a in atoms):
                    continue
                sym_hits = sum(1 for a in atoms if exact_atom_matches(a, sym_path))
                total_occ = sum(count_exact_atom_matches(a, hay) for a in atoms)
                rec_id = int(rec.get("id", 0) or 0)
                exact_ranked.append((sym_hits, total_occ, -rec_id, idx))
            exact_ranked.sort(reverse=True)
            out: List[Dict[str, Any]] = []
            for sym_hits, total_occ, _, idx in exact_ranked[:top_k]:
                copy = dict(self.records[idx])
                copy["_score"] = round(float(sym_hits * 10 + total_occ), 6)
                out.append(copy)
            return out

        # Single strict filter pass over the authorized, temporally eligible subset.
        scored: List[Tuple[float, Optional[float], int]] = []
        for idx in elig_idxs:
            rec = self.records[idx]
            cnt = self.doc_tokens[idx]
            dl = self.doc_lengths[idx]
            bm25 = 0.0
            for qt in q_toks:
                tf = cnt.get(qt, 0)
                if tf == 0:
                    continue
                df_val = scope_df[qt]
                idf = math.log(1.0 + (n_docs - df_val + 0.5) / (df_val + 0.5))
                bm25 += (
                    idf
                    * (tf * (k1 + 1.0))
                    / (tf + k1 * (1.0 - b + b * dl / max(1e-9, scope_avgdl)))
                )

            d_score = float(dense_scores[idx]) if dense_scores is not None else None
            if d_score is not None:
                score = 0.5 * bm25 + 6.0 * d_score
            else:
                score = bm25

            if score > 0.0 or dense_scores is not None:
                scored.append((score, d_score, idx))

        scored.sort(key=lambda pair: (pair[0], -int(self.records[pair[2]].get("id", 0) or 0)), reverse=True)
        out: List[Dict[str, Any]] = []
        for score, d_score, idx in scored[:top_k]:
            copy = dict(self.records[idx])
            copy["_score"] = round(float(score), 6)
            if d_score is not None:
                copy["_dense_score"] = round(float(d_score), 6)
            out.append(copy)
        return out


def extract_expected_symbols(text: str) -> Set[str]:
    """Extract code symbols, scoped identifiers, and commit-like hashes from text."""
    return set(SYMBOL_TOKEN_RE.findall(text))


def _extract_expected_supersede_ids(gold: Dict[str, Any]) -> Set[str]:
    ids: Set[str] = set()
    for x in gold.get("expected_supersede_ids", []) or []:
        ids.add(str(x))
    for act in gold.get("expected_actions", []) or []:
        if isinstance(act, dict) and act.get("type") == "mem_supersede" and act.get("id") is not None:
            ids.add(str(act["id"]))
        elif isinstance(act, str) and "mem_supersede" in act:
            for sup in parse_mem_supersedes(act):
                if sup.target_id:
                    ids.add(sup.target_id)
    # Fallback: if messages contains a reference assistant trajectory with <mem_supersede>
    for msg in gold.get("messages", []) or []:
        if msg.get("role") == "assistant":
            for sup in parse_mem_supersedes(str(msg.get("content", ""))):
                if sup.valid and sup.target_id:
                    ids.add(sup.target_id)
    return ids


def _strip_mem_result_opaque(text: str) -> str:
    """Strip complete, self-closing, AND unclosed trailing `<mem_result` spans."""
    return mask_mem_result_spans_preserve_offsets(text)


def extract_final_answer_text(text: str) -> str:
    """Return strictly the model's answer prose with all control & result spans removed."""
    s = _strip_mem_result_opaque(text)
    s = MEM_QUERY_FULL_RE.sub(" ", s)
    s = MEM_WRITE_FULL_RE.sub(" ", s)
    s = MEM_SUPERSEDE_FULL_RE.sub(" ", s)
    s = MEM_RETIRE_FULL_RE.sub(" ", s)
    s = MEM_NOOP_RE.sub(" ", s)
    return s


_strip_all_control_spans_for_answer = extract_final_answer_text


def _symbol_present_exact(symbol: str, text: str) -> bool:
    """Exact code-token boundary check so 'Foo' does NOT match 'FooBar'."""
    pat = re.compile(rf"(?<![A-Za-z0-9_]){re.escape(symbol)}(?![A-Za-z0-9_])")
    return bool(pat.search(text))


_exact_symbol_present = _symbol_present_exact


def _extract_citations_with_offsets(text: str) -> List[Tuple[int, str]]:
    """Extract (char_offset, cited_id) strictly from answer prose outside all result & control spans."""
    masked = mask_control_and_result_spans_preserve_offsets(text)
    found: List[Tuple[int, str]] = []
    for pat in CITATION_PATTERNS:
        for m in pat.finditer(masked):
            found.append((m.start(), m.group(1)))
    found.sort(key=lambda pair: pair[0])
    # Deduplicate keeping earliest occurrence per ID
    seen: Set[str] = set()
    out: List[Tuple[int, str]] = []
    for off, cid in found:
        if cid not in seen:
            seen.add(cid)
            out.append((off, cid))
    return out


_PUNCT_TABLE = str.maketrans(string.punctuation, " " * len(string.punctuation))
_SPECIAL_TOK_RE = re.compile(r"<turn\|>|<eos>|<\|im_end\|>|<\|eot_id\|>")


def compute_exact_symbol_metrics(
    expected_symbols: Set[str], answer_only: str
) -> Tuple[float, float, float]:
    """Compute consistent (recall, precision, f1) over a unified symbol universe.

    Both matched expected symbols (via exact boundary matcher, covering PascalCase
    and constants) and unmatched predicted code tokens (via `SYMBOL_TOKEN_RE`)
    contribute to `pred_symbols`, eliminating the numerator/denominator universe
    mismatch where adding a wrong token could raise precision from 0.0 to 1.0.
    """
    cleaned = _SPECIAL_TOK_RE.sub(" ", str(answer_only))
    for pat in CITATION_PATTERNS:
        cleaned = pat.sub(" ", cleaned)

    matched_expected: Set[str] = set()
    matched_spans: List[Tuple[int, int]] = []
    for sym in expected_symbols:
        pat = re.compile(rf"(?<![A-Za-z0-9_]){re.escape(sym)}(?![A-Za-z0-9_])")
        found_any = False
        for m in pat.finditer(cleaned):
            matched_spans.append((m.start(), m.end()))
            found_any = True
        if found_any:
            matched_expected.add(sym)

    unmatched_pred: Set[str] = set()
    for m in SYMBOL_TOKEN_RE.finditer(cleaned):
        ptok = m.group(0)
        if ptok in matched_expected:
            continue
        ps, pe = m.start(), m.end()
        if any(not (pe <= ms or ps >= me) for ms, me in matched_spans):
            if ptok in expected_symbols:
                unmatched_pred.add(ptok)
            continue
        unmatched_pred.add(ptok)

    pred_symbols = matched_expected | unmatched_pred
    recall = len(matched_expected) / len(expected_symbols)
    precision = (len(matched_expected) / len(pred_symbols)) if pred_symbols else 0.0
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0.0 else 0.0
    return recall, precision, f1


def compute_answer_token_f1(pred_answer: str, expected_answer: str) -> Optional[float]:
    """Normalized token-bag F1 between model answer prose and expected answer.

    Strips required citation markers ([mem:id], [id=id], <cite .../>) and chat
    special tokens before computing overlap so grounding does not penalize F1.
    """
    def _toks(s: str) -> List[str]:
        cleaned = _SPECIAL_TOK_RE.sub(" ", str(s))
        for pat in CITATION_PATTERNS:
            cleaned = pat.sub(" ", cleaned)
        cleaned = cleaned.lower().translate(_PUNCT_TABLE)
        return [t for t in cleaned.split() if t]

    exp_toks = _toks(expected_answer)
    if not exp_toks:
        return None
    pred_toks = _toks(pred_answer)
    if not pred_toks:
        return 0.0
    common = Counter(pred_toks) & Counter(exp_toks)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0
    prec = num_same / len(pred_toks)
    rec = num_same / len(exp_toks)
    return 2.0 * prec * rec / (prec + rec)


def score_single_prediction(
    gold: Dict[str, Any],
    prediction_text: str,
    injection_events: Optional[Sequence[Tuple[int, Sequence[str]]]] = None,
    model_generated_text: Optional[str] = None,
) -> Dict[str, Any]:
    """Score one Approach 1 prediction trajectory against a gold eval record.

    Uses chronological event-based citation grounding: a citation at char offset `pos`
    is grounded ONLY if its ID was injected at an earlier offset `< pos` (rejecting
    premature citations and LLM-hallucinated <mem_result> blocks in closed-loop mode).
    Queries, supersedes, and abstention are parsed STRICTLY from model-generated text
    (never from injected <mem_result> bodies).
    """
    model_only = (
        model_generated_text
        if model_generated_text is not None
        else mask_mem_result_spans_preserve_offsets(prediction_text)
    )
    queries = parse_mem_queries(model_only)
    supersedes = parse_mem_supersedes(model_only)
    cited_with_offsets = _extract_citations_with_offsets(prediction_text)
    cited_ids = [cid for _, cid in cited_with_offsets]

    # Build chronological injection events: prefer runtime-recorded events; in offline
    # mode fall back to <mem_result> block end offsets in the trace.
    events: List[Tuple[int, Set[str]]] = []
    if injection_events is not None:
        for end_off, ids in injection_events:
            events.append((int(end_off), {str(x) for x in ids}))
    else:
        for m in MEM_RESULT_FULL_RE.finditer(prediction_text):
            events.append((m.end(), set(extract_result_memory_ids(m.group(0)))))

    def _is_grounded_at(pos: int, cid: str) -> bool:
        for ev_end, ev_ids in events:
            if ev_end <= pos and cid in ev_ids:
                return True
        return False

    # 1. Mode routing expected mode (needed before syntax validity default)
    expected_mode = gold.get("expected_mode")
    if expected_mode is None:
        if gold.get("as_of_ts") is not None:
            expected_mode = "as_of"
        elif gold.get("symbol_prefix"):
            expected_mode = "exact"
        else:
            expected_mode = "hybrid"
    expected_mode = str(expected_mode).strip().lower()

    # 2. <mem_query> syntax validity (missing query fails when expected_mode != "none")
    total_q = len(queries)
    valid_q = sum(1 for q in queries if q.valid)
    query_syntax_valid = (valid_q == total_q) if total_q > 0 else (expected_mode == "none")

    if expected_mode == "none":
        mode_correct = (total_q == 0)
    else:
        mode_correct = any(q.valid and q.mode == expected_mode for q in queries)

    # 3. Temporal routing accuracy (exact integer nanosecond equality — never substring!)
    is_temporal = expected_mode == "as_of" or gold.get("as_of_ts") is not None
    temporal_correct: Optional[bool] = None
    if is_temporal:
        expected_as_of = gold.get("as_of_ts")
        matched = False
        for q in queries:
            if q.valid and q.mode == "as_of" and q.as_of is not None:
                if expected_as_of is None:
                    matched = True
                    break
                try:
                    if int(str(q.as_of).strip()) == int(str(expected_as_of).strip()):
                        matched = True
                        break
                except ValueError:
                    pass
        temporal_correct = matched

    # 4. <mem_supersede> precision / recall + <mem_retire> visibility
    pred_sup_ids = {s.target_id for s in supersedes if s.valid and s.target_id}
    gold_sup_ids = _extract_expected_supersede_ids(gold)
    sup_tp = len(pred_sup_ids & gold_sup_ids)
    sup_fp = len(pred_sup_ids - gold_sup_ids)
    sup_fn = len(gold_sup_ids - pred_sup_ids)
    retires = parse_mem_retires(model_only)
    retire_total = len(retires)
    retire_valid = sum(1 for r in retires if r.valid)

    # 5. Chronological event-based citation grounding
    gold_ids = {str(x) for x in (gold.get("gold_ids") or [])}
    grounded_cites = [cid for pos, cid in cited_with_offsets if _is_grounded_at(pos, cid)]
    hallucinated_cites = [cid for pos, cid in cited_with_offsets if not _is_grounded_at(pos, cid)]
    gold_hit_cites = [cid for cid in grounded_cites if cid in gold_ids]

    citation_grounding = (
        len(grounded_cites) / len(cited_ids) if cited_ids else None
    )
    hallucinated_cite_rate = (
        len(hallucinated_cites) / len(cited_ids) if cited_ids else 0.0
    )
    gold_citation_recall = (
        len(set(gold_hit_cites)) / len(gold_ids) if gold_ids else None
    )

    # 6. Abstention
    pred_abstain = detect_abstention(model_only)
    gold_abstain = bool(gold.get("abstain", False))
    abstain_correct = (pred_abstain == gold_abstain)

    # 7. Exact-symbol fidelity (recall), precision, F1 & Answer Token F1 on answer prose
    expected_answer = str(gold.get("expected_answer", "") or "")
    expected_symbols = set(gold.get("expected_symbols", []) or [])
    if not expected_symbols and expected_answer:
        expected_symbols = extract_expected_symbols(expected_answer)
    answer_only = _strip_all_control_spans_for_answer(model_only)
    answer_token_f1 = compute_answer_token_f1(answer_only, expected_answer)
    symbol_fidelity: Optional[float] = None
    symbol_precision: Optional[float] = None
    symbol_f1: Optional[float] = None
    if expected_symbols:
        symbol_fidelity, symbol_precision, symbol_f1 = compute_exact_symbol_metrics(
            expected_symbols, answer_only
        )

    return {
        "id": gold.get("id", gold.get("query_id")),
        "domain": gold.get("domain", "unknown"),
        "total_queries": total_q,
        "valid_queries": valid_q,
        "two_hop": total_q >= 2,
        "query_syntax_valid": query_syntax_valid,
        "expected_mode": expected_mode,
        "mode_correct": mode_correct,
        "is_temporal": is_temporal,
        "temporal_correct": temporal_correct,
        "sup_tp": sup_tp,
        "sup_fp": sup_fp,
        "sup_fn": sup_fn,
        "retire_total": retire_total,
        "retire_valid": retire_valid,
        "citations_total": len(cited_ids),
        "citations_grounded": len(grounded_cites),
        "citations_hallucinated": len(hallucinated_cites),
        "citation_grounding": citation_grounding,
        "hallucinated_cite_rate": hallucinated_cite_rate,
        "gold_citation_recall": gold_citation_recall,
        "pred_abstain": pred_abstain,
        "gold_abstain": gold_abstain,
        "abstain_correct": abstain_correct,
        "symbol_fidelity": symbol_fidelity,
        "symbol_precision": symbol_precision,
        "symbol_f1": symbol_f1,
        "answer_token_f1": answer_token_f1,
    }


def bootstrap_ci(
    values: Sequence[float], n_boot: int = 1000, seed: int = 42
) -> Dict[str, Optional[float]]:
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return {"mean": None, "ci95_low": None, "ci95_high": None, "n": 0}
    mean = float(arr.mean())
    if arr.size == 1:
        return {"mean": mean, "ci95_low": mean, "ci95_high": mean, "n": 1}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_boot, arr.size))
    means = arr[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {
        "mean": round(mean, 6),
        "ci95_low": round(float(lo), 6),
        "ci95_high": round(float(hi), 6),
        "n": int(arr.size),
    }


def aggregate_metrics(per_example: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    total_q = sum(r["total_queries"] for r in per_example)
    valid_q = sum(r["valid_queries"] for r in per_example)
    queries_present_n = sum(1 for r in per_example if r["total_queries"] > 0)
    two_hop_n = sum(1 for r in per_example if r.get("two_hop"))

    sup_tp = sum(r["sup_tp"] for r in per_example)
    sup_fp = sum(r["sup_fp"] for r in per_example)
    sup_fn = sum(r["sup_fn"] for r in per_example)
    sup_prec: Optional[float] = (
        sup_tp / (sup_tp + sup_fp) if (sup_tp + sup_fp) > 0 else None
    )
    sup_rec: Optional[float] = (
        sup_tp / (sup_tp + sup_fn) if (sup_tp + sup_fn) > 0 else None
    )
    if sup_prec is not None and sup_rec is not None and (sup_prec + sup_rec) > 0:
        sup_f1: Optional[float] = 2.0 * sup_prec * sup_rec / (sup_prec + sup_rec)
    elif (sup_tp + sup_fp + sup_fn) > 0:
        sup_f1 = 0.0
    else:
        sup_f1 = None

    cites_total = sum(r["citations_total"] for r in per_example)
    cites_grounded = sum(r["citations_grounded"] for r in per_example)
    cites_hallucinated = sum(r["citations_hallucinated"] for r in per_example)
    cites_present_n = sum(1 for r in per_example if r["citations_total"] > 0)

    abs_tp = sum(1 for r in per_example if r["pred_abstain"] and r["gold_abstain"])
    abs_fp = sum(1 for r in per_example if r["pred_abstain"] and not r["gold_abstain"])
    abs_fn = sum(1 for r in per_example if not r["pred_abstain"] and r["gold_abstain"])
    abs_tn = sum(1 for r in per_example if not r["pred_abstain"] and not r["gold_abstain"])
    abs_prec: Optional[float] = (
        abs_tp / (abs_tp + abs_fp) if (abs_tp + abs_fp) > 0 else None
    )
    abs_rec: Optional[float] = (
        abs_tp / (abs_tp + abs_fn) if (abs_tp + abs_fn) > 0 else None
    )

    return {
        "scorer_version": "v2_consistent_symbols_and_answer_cites",
        "examples": len(per_example),
        "domain_counts": dict(sorted(Counter(str(r.get("domain", "unknown")) for r in per_example).items())),
        "mem_query_total": total_q,
        "queries_present_examples": queries_present_n,
        "two_hop_examples": two_hop_n,
        "mem_retire_total": sum(r.get("retire_total", 0) for r in per_example),
        "mem_retire_valid": sum(r.get("retire_valid", 0) for r in per_example),
        "mem_query_syntax_validity_micro": round(valid_q / total_q, 6) if total_q else None,
        "mem_query_syntax_validity_example": bootstrap_ci(
            [1.0 if r["query_syntax_valid"] else 0.0 for r in per_example]
        ),
        "mode_routing_accuracy": bootstrap_ci(
            [1.0 if r["mode_correct"] else 0.0 for r in per_example]
        ),
        "temporal_routing_accuracy": bootstrap_ci(
            [1.0 if r["temporal_correct"] else 0.0 for r in per_example if r["is_temporal"]]
        ),
        "mem_supersede": {
            "tp": sup_tp,
            "fp": sup_fp,
            "fn": sup_fn,
            "precision": round(sup_prec, 6) if sup_prec is not None else None,
            "recall": round(sup_rec, 6) if sup_rec is not None else None,
            "f1": round(sup_f1, 6) if sup_f1 is not None else None,
        },
        "citation_grounding": {
            "citations_present_examples": cites_present_n,
            "total_citations": cites_total,
            "grounded_citations": cites_grounded,
            "hallucinated_citations": cites_hallucinated,
            "grounding_rate_micro": round(cites_grounded / cites_total, 6) if cites_total else None,
            "hallucinated_rate_micro": round(cites_hallucinated / cites_total, 6) if cites_total else None,
            "grounding_rate_macro": bootstrap_ci(
                [r["citation_grounding"] for r in per_example if r["citation_grounding"] is not None]
            ),
            "gold_citation_recall": bootstrap_ci(
                [r["gold_citation_recall"] for r in per_example if r["gold_citation_recall"] is not None]
            ),
        },
        "abstention": {
            "tp": abs_tp,
            "fp": abs_fp,
            "fn": abs_fn,
            "tn": abs_tn,
            "predicted_abstention_rate": bootstrap_ci(
                [1.0 if r["pred_abstain"] else 0.0 for r in per_example]
            ),
            "abstention_accuracy": bootstrap_ci(
                [1.0 if r["abstain_correct"] else 0.0 for r in per_example]
            ),
            "precision": round(abs_prec, 6) if abs_prec is not None else None,
            "recall": round(abs_rec, 6) if abs_rec is not None else None,
        },
        "exact_symbol_fidelity": bootstrap_ci(
            [r["symbol_fidelity"] for r in per_example if r["symbol_fidelity"] is not None]
        ),
        "exact_symbol_precision": bootstrap_ci(
            [r["symbol_precision"] for r in per_example if r.get("symbol_precision") is not None]
        ),
        "exact_symbol_f1": bootstrap_ci(
            [r["symbol_f1"] for r in per_example if r.get("symbol_f1") is not None]
        ),
        "answer_token_f1": bootstrap_ci(
            [r["answer_token_f1"] for r in per_example if r.get("answer_token_f1") is not None]
        ),
    }


def _compute_low_confidence(
    hits: Sequence[Dict[str, Any]],
    q_symbols: Sequence[str],
    has_dense: bool,
    remaining_hops: int,
) -> bool:
    """Compute 2-hop refinement signal matching Rust protocol.rs:1119-1135."""
    if remaining_hops < 1:
        return False
    if not hits:
        return True
    if q_symbols:
        found_any = False
        for sym in q_symbols:
            for h in hits:
                hay = f"{h.get('symbol_path', '')} {h.get('content', '')}"
                if _exact_symbol_present(sym, hay):
                    found_any = True
                    break
            if found_any:
                break
        if not found_any:
            return True
    if has_dense:
        top_dense = max(float(h.get("_dense_score", 0.0)) for h in hits)
        if top_dense <= 0.35 + 1e-9:
            return True
    return False


def run_closed_loop_single_detailed(
    prompt: str,
    bank: FlatFileMemoryBank,
    generate_fn: Callable[[str], str],
    max_hops: int = 3,
    top_k: int = 5,
    embed_query_fn: Optional[Callable[[str], np.ndarray]] = None,
    default_repo: Optional[str] = None,
    repo_map: Optional[Dict[str, str]] = None,
    allowed_repos: Optional[Set[str]] = None,
    compact_tokens: int = 0,
    tenant_id: Optional[str] = None,
) -> Dict[str, Any]:
    """Execute one closed-loop generation with strict generated-vs-injected separation.

    NEVER scans injected `<mem_result>` bodies for `<mem_query>` tags, NEVER injects
    a gold `symbol_prefix`, and fails closed with `<mem_result op="error" .../>` on
    unregistered repository aliases or unauthorized explicit repo IDs.
    """
    t0 = time.perf_counter()
    transcript = prompt
    generated_trace = ""
    model_generated_parts: List[str] = []
    sanitized_model_parts: List[str] = []
    fabricated_mem_result_count = 0
    retrieved_ids: List[str] = []
    injection_events: List[Tuple[int, List[str]]] = []
    low_confidence_hops = 0
    repo_scope_errors = 0
    num_hops = 0
    ended_after_injection = False

    for hop in range(max_hops):
        chunk = generate_fn(transcript)
        transcript += chunk
        generated_trace += chunk
        model_generated_parts.append(chunk)
        # Scan STRICTLY model-generated text outside complete, self-closing, and truncated <mem_result> blocks!
        if find_mem_result_char_spans(chunk):
            fabricated_mem_result_count += 1
        chunk_model_only = mask_mem_result_spans_preserve_offsets(chunk)
        sanitized_model_parts.append(chunk_model_only)
        chunk_queries = parse_mem_queries(chunk_model_only)
        if not chunk_queries:
            ended_after_injection = False
            break
        latest = chunk_queries[-1]
        num_hops += 1
        step_ids: List[str] = []
        if not latest.valid:
            injection = "\n" + format_error_result("protocol_error", "invalid query syntax") + "\n"
        else:
            q_vec = embed_query_fn(latest.body) if embed_query_fn is not None else None
            eff_top_k = max(1, min(50, latest.limit)) if latest.limit is not None else top_k
            try:
                hits = bank.search(
                    query_text=latest.body,
                    mode=latest.mode or "hybrid",
                    repo=latest.repo,
                    as_of=latest.as_of,
                    prefix=latest.prefix,
                    query_vec=q_vec,
                    top_k=eff_top_k,
                    default_repo=default_repo,
                    repo_map=repo_map,
                    allowed_repos=allowed_repos,
                    tenant_id=tenant_id,
                )
            except RepoScopeError as err:
                repo_scope_errors += 1
                injection = "\n" + format_error_result(err.code, err.message) + "\n"
            else:
                for h in hits:
                    hid = str(h.get("id", ""))
                    if hid:
                        step_ids.append(hid)
                        if hid not in retrieved_ids:
                            retrieved_ids.append(hid)
                q_syms = sorted(extract_expected_symbols(latest.body) | set(latest.symbols))
                remaining_hops = max_hops - (hop + 1)
                low_conf = _compute_low_confidence(
                    hits,
                    q_symbols=q_syms,
                    has_dense=(q_vec is not None and bank.norm_embeddings is not None),
                    remaining_hops=remaining_hops,
                )
                if low_conf:
                    low_confidence_hops += 1
                injection = (
                    "\n"
                    + format_mem_result(
                        hits,
                        mode=latest.mode or "hybrid",
                        query=latest.body,
                        symbols=q_syms,
                        compact_tokens=compact_tokens,
                        low_confidence=low_conf,
                    )
                    + "\n"
                )
        transcript += injection
        generated_trace += injection
        injection_events.append((len(generated_trace), step_ids))
        ended_after_injection = True

    # If the final permitted retrieval hop injected evidence, run one closing
    # generation pass so the model can emit its final answer grounded in it.
    if ended_after_injection:
        final_chunk = generate_fn(transcript)
        transcript += final_chunk
        generated_trace += final_chunk
        model_generated_parts.append(final_chunk)
        if find_mem_result_char_spans(final_chunk):
            fabricated_mem_result_count += 1
        sanitized_model_parts.append(mask_mem_result_spans_preserve_offsets(final_chunk))

    latency_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "generated_trace": generated_trace,
        "model_generated_text": "".join(model_generated_parts),
        "sanitized_model_text": "".join(sanitized_model_parts),
        "fabricated_mem_result_count": fabricated_mem_result_count,
        "latency_ms": latency_ms,
        "retrieved_ids": retrieved_ids,
        "injection_events": injection_events,
        "num_hops": num_hops,
        "low_confidence_hops": low_confidence_hops,
        "repo_scope_errors": repo_scope_errors,
    }


def run_closed_loop_single(
    prompt: str,
    bank: FlatFileMemoryBank,
    generate_fn: Callable[[str], str],
    max_hops: int = 3,
    top_k: int = 5,
    embed_query_fn: Optional[Callable[[str], np.ndarray]] = None,
    default_repo: Optional[str] = None,
    repo_map: Optional[Dict[str, str]] = None,
    allowed_repos: Optional[Set[str]] = None,
    compact_tokens: int = 0,
    tenant_id: Optional[str] = None,
) -> Tuple[str, float, List[str], List[Tuple[int, List[str]]]]:
    """Backward-compatible wrapper returning (generated_trace, latency_ms, retrieved_ids, injection_events)."""
    res = run_closed_loop_single_detailed(
        prompt,
        bank,
        generate_fn,
        max_hops=max_hops,
        top_k=top_k,
        embed_query_fn=embed_query_fn,
        default_repo=default_repo,
        repo_map=repo_map,
        allowed_repos=allowed_repos,
        compact_tokens=compact_tokens,
        tenant_id=tenant_id,
    )
    return (
        res["generated_trace"],
        res["latency_ms"],
        res["retrieved_ids"],
        res["injection_events"],
    )


def run_external_rag_single(
    q_text: str,
    bank: FlatFileMemoryBank,
    generate_fn: Callable[[str], str],
    format_prompt_fn: Callable[[str, Optional[str]], str],
    *,
    top_k: int = 5,
    embed_query_fn: Optional[Callable[[str], np.ndarray]] = None,
    default_repo: Optional[str] = None,
    compact_tokens: int = 0,
    tenant_id: Optional[str] = None,
) -> Dict[str, Any]:
    """Non-Mindfall baseline: external top-k RAG using the exact same frozen bank."""
    t0 = time.perf_counter()
    q_vec = embed_query_fn(q_text) if embed_query_fn is not None else None
    hits = bank.search(
        query_text=q_text,
        mode="hybrid",
        query_vec=q_vec,
        top_k=top_k,
        default_repo=default_repo,
        tenant_id=tenant_id,
    )
    ret_ids = [str(h.get("id", "")) for h in hits if h.get("id") is not None]
    evidence = format_mem_result(
        hits,
        mode="hybrid",
        query=q_text,
        compact_tokens=compact_tokens,
        low_confidence=False,
    )
    rag_sys = (
        "You are a helpful coding and reasoning assistant. Answer the user's question "
        "using only the provided context snippets and cite supporting IDs as [mem:<id>]. "
        "If the context does not contain enough information, state that you cannot determine the answer."
    )
    rag_user = f"Context:\n{evidence}\n\nQuestion:\n{q_text}"
    prompt = format_prompt_fn(rag_user, rag_sys)
    answer = generate_fn(prompt)
    latency_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "prediction": answer,
        "model_generated_text": answer,
        "retrieved_ids": ret_ids,
        "injection_events": [(0, ret_ids)],
        "latency_ms": latency_ms,
    }


def run_no_memory_single(
    q_text: str,
    generate_fn: Callable[[str], str],
    format_prompt_fn: Callable[[str, Optional[str]], str],
) -> Dict[str, Any]:
    """Non-Mindfall baseline: plain model without any retrieved context."""
    t0 = time.perf_counter()
    plain_sys = (
        "You are a helpful coding and reasoning assistant. If you do not have enough "
        "information to answer accurately, state that you cannot determine the answer."
    )
    prompt = format_prompt_fn(q_text, plain_sys)
    answer = generate_fn(prompt)
    latency_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "prediction": answer,
        "model_generated_text": answer,
        "retrieved_ids": [],
        "injection_events": [],
        "latency_ms": latency_ms,
    }


def build_retriever_embedder(retriever_dir: str, max_seq_len: int = 384) -> Callable[[str], np.ndarray]:
    """Load Mindfall-P2c-768d (safetensors + tokenizer) for live closed-loop dense retrieval."""
    import torch
    from transformers import AutoModel, AutoTokenizer

    rdir = Path(retriever_dir)
    cfg_path = rdir / "mindfall_retriever_config.json"
    base_name = "BAAI/bge-base-en-v1.5"
    pooling = "cls"
    if cfg_path.exists():
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        base_name = cfg.get("config", {}).get("model_name", base_name)
        pooling = cfg.get("pooling", pooling)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(str(rdir), use_fast=True)
    if (rdir / "config.json").exists():
        enc, loading_info = AutoModel.from_pretrained(str(rdir), output_loading_info=True)
        missing = list((loading_info or {}).get("missing_keys") or [])
        if len(missing) > 5 and (rdir / "model.safetensors").exists():
            from safetensors.torch import load_file

            enc = AutoModel.from_pretrained(base_name)
            sd = load_file(str(rdir / "model.safetensors"))
            cleaned = {}
            for k, v in sd.items():
                for pfx in ("backbone.", "encoder.", "bert."):
                    if k.startswith(pfx):
                        k = k[len(pfx) :]
                        break
                cleaned[k] = v
            incompatible = enc.load_state_dict(cleaned, strict=False)
            if len(incompatible.missing_keys) > 5:
                raise RuntimeError(
                    f"Retriever weight load mismatch after prefix stripping: missing={incompatible.missing_keys[:5]}"
                )
        enc = enc.to(device).eval()
    else:
        from safetensors.torch import load_file

        enc = AutoModel.from_pretrained(base_name)
        sd = load_file(str(rdir / "model.safetensors"))
        cleaned = {}
        for k, v in sd.items():
            for pfx in ("backbone.", "encoder.", "bert."):
                if k.startswith(pfx):
                    k = k[len(pfx) :]
                    break
            cleaned[k] = v
        incompatible = enc.load_state_dict(cleaned, strict=False)
        if len(incompatible.missing_keys) > 5:
            raise RuntimeError(f"Retriever weight load mismatch: missing={incompatible.missing_keys[:5]}")
        enc = enc.to(device).eval()

    def embed_one(text: str) -> np.ndarray:
        inputs = tok(
            [text],
            padding=True,
            truncation=True,
            max_length=max_seq_len,
            return_tensors="pt",
        ).to(device)
        with torch.no_grad():
            out = enc(**inputs)
            if pooling == "mean":
                mask = inputs["attention_mask"].unsqueeze(-1).float()
                vec = (out.last_hidden_state.float() * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-6)
            else:
                vec = out.last_hidden_state[:, 0, :].float()
            vec = torch.nn.functional.normalize(vec, p=2, dim=-1)
        return vec[0].cpu().numpy().astype(np.float32)

    return embed_one


def format_markdown_report(summary: Dict[str, Any]) -> str:
    lines = [
        "# Mindfall Approach 1 Evaluation Report",
        "",
        f"- **Mode:** `{summary.get('mode')}`",
        f"- **Examples:** `{summary['metrics']['examples']}`",
        "",
        "## Headline Metrics",
        "",
        "| Metric | Value | 95% CI |",
        "|---|---:|---:|",
    ]
    m = summary["metrics"]

    def fmt_ci(d: Dict[str, Any]) -> Tuple[str, str]:
        if d.get("mean") is None:
            return "n/a", "n/a"
        return f"{d['mean']:.4f}", f"[{d['ci95_low']:.4f}, {d['ci95_high']:.4f}]"

    def fmt_opt(val: Optional[float]) -> str:
        return f"{val:.4f}" if val is not None else "n/a"

    v, ci = fmt_ci(m["mem_query_syntax_validity_example"])
    lines.append(f"| `<mem_query>` syntax validity (example) | {v} | {ci} |")
    lines.append(
        f"| `<mem_query>` syntax validity (micro, n={m['mem_query_total']}, 2-hop={m['two_hop_examples']}) | "
        f"{fmt_opt(m['mem_query_syntax_validity_micro'])} | — |"
    )
    v, ci = fmt_ci(m["mode_routing_accuracy"])
    lines.append(f"| Mode routing accuracy | {v} | {ci} |")
    v, ci = fmt_ci(m["temporal_routing_accuracy"])
    lines.append(f"| Temporal routing accuracy (`as_of`) | {v} | {ci} |")
    sup = m["mem_supersede"]
    lines.append(
        f"| `<mem_supersede>` P / R / F1 (TP={sup['tp']}, FP={sup['fp']}, FN={sup['fn']}) | "
        f"{fmt_opt(sup['precision'])} / {fmt_opt(sup['recall'])} / {fmt_opt(sup['f1'])} | — |"
    )
    cg = m["citation_grounding"]
    lines.append(
        f"| Citation grounding rate (micro, ex={cg['citations_present_examples']}, cites={cg['total_citations']}) | "
        f"{fmt_opt(cg['grounding_rate_micro'])} | — |"
    )
    v, ci = fmt_ci(cg["gold_citation_recall"])
    lines.append(f"| Gold citation recall | {v} | {ci} |")
    lines.append(f"| Hallucinated citation rate | {fmt_opt(cg['hallucinated_rate_micro'])} | — |")
    v, ci = fmt_ci(m["abstention"]["abstention_accuracy"])
    lines.append(f"| Abstention accuracy | {v} | {ci} |")
    v, ci = fmt_ci(m["exact_symbol_fidelity"])
    lines.append(f"| Exact-symbol fidelity (recall) | {v} | {ci} |")
    v, ci = fmt_ci(m["exact_symbol_precision"])
    lines.append(f"| Exact-symbol precision | {v} | {ci} |")
    v, ci = fmt_ci(m["exact_symbol_f1"])
    lines.append(f"| Exact-symbol F1 | {v} | {ci} |")
    v, ci = fmt_ci(m["answer_token_f1"])
    lines.append(f"| Answer Token F1 | {v} | {ci} |")
    lines.append("")
    return "\n".join(lines)


DEFAULT_PRIMARY_MODEL = "nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-BF16"

DEFAULT_MINDFALL_SYSTEM_PROMPT = (
    "You are Mindfall, a coding and reasoning assistant coupled directly to an in-process MongrelDB bi-temporal neural memory engine. Use native memory-control spans when needed:\n"
    '- Query memory: <mem_query mode="hybrid|exact|as_of" repo="..." as_of="..." prefix="...">query</mem_query>\n'
    "- Read returned context inside <mem_result>...</mem_result> and ground answers with [mem:<id>] citations.\n"
    '- Persist new durable facts: <mem_write kind="symbol|diff|bug|note|summary" symbol="...">...</mem_write>\n'
    '- Supersede outdated facts: <mem_supersede id="...">...</mem_supersede>\n'
    "- When no memory write is warranted (or information must not be stored), emit <mem_noop/>."
)


EVAL_FAMILY = "bolt"
EVAL_REASONING_EFFORT: Optional[str] = None
EVAL_CONTRACT: Optional[Dict[str, Any]] = None
EVAL_CONTRACT_PATH: Optional[str] = None


def build_hf_generator(
    model_path: str,
    max_new_tokens: int,
    bf16: bool,
    adapter_path: Optional[str] = None,
    family: Optional[str] = None,
    reasoning_effort: Optional[str] = None,
):
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok_src = model_path
    if adapter_path and (
        (Path(adapter_path) / "tokenizer_config.json").exists()
        or (Path(adapter_path) / "tokenizer.json").exists()
    ):
        tok_src = adapter_path
    tokenizer = AutoTokenizer.from_pretrained(tok_src, use_fast=True)
    try:
        from train_approach1_lora import (
            FAIL_CLOSED_THINKING_FAMILIES,
            apply_contract_token_policy,
            contract_fixture_renderer,
            resolve_generation_pad_token_id,
            verify_family_contract_fixtures,
        )
    except ImportError:  # pragma: no cover - path fallback for direct script runs
        import sys as _sys

        _sys.path.insert(0, str(Path(__file__).resolve().parent))
        from train_approach1_lora import (
            FAIL_CLOSED_THINKING_FAMILIES,
            apply_contract_token_policy,
            contract_fixture_renderer,
            resolve_generation_pad_token_id,
            verify_family_contract_fixtures,
        )
    policy = apply_contract_token_policy(tokenizer, EVAL_CONTRACT)
    if EVAL_CONTRACT is not None and EVAL_CONTRACT_PATH is not None:
        verify_family_contract_fixtures(
            EVAL_CONTRACT_PATH,
            contract_fixture_renderer(
                tokenizer,
                family=str(family or EVAL_FAMILY),
                reasoning_effort=EVAL_REASONING_EFFORT,
            ),
        )
    cfg = AutoConfig.from_pretrained(model_path)
    arch_list = getattr(cfg, "architectures", None) or []
    dtype = torch.bfloat16 if (bf16 and device == "cuda") else torch.float32
    if any("ConditionalGeneration" in a for a in arch_list):
        from transformers import AutoModelForImageTextToText

        model = AutoModelForImageTextToText.from_pretrained(
            model_path, torch_dtype=dtype, attn_implementation="eager"
        )
    else:
        model = AutoModelForCausalLM.from_pretrained(
            model_path, torch_dtype=dtype
        )
    if adapter_path:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter_path)
        model = model.merge_and_unload()
    model = model.to(device)
    model.eval()

    def format_prompt(user_query: str, system_prompt: Optional[str] = None) -> str:
        msgs = []
        if system_prompt:
            msgs.append({"role": "system", "content": system_prompt})
        msgs.append({"role": "user", "content": user_query})
        if hasattr(tokenizer, "apply_chat_template") and getattr(tokenizer, "chat_template", None):
            try:
                from train_approach1_lora import apply_chat_template_thinking_off
            except ImportError:  # pragma: no cover - path fallback for direct script runs
                import sys as _sys

                _sys.path.insert(0, str(Path(__file__).resolve().parent))
                from train_approach1_lora import apply_chat_template_thinking_off
            return str(
                apply_chat_template_thinking_off(
                    tokenizer,
                    msgs,
                    add_generation_prompt=True,
                    family=str(family or EVAL_FAMILY),
                    enable_thinking=False,
                    reasoning_effort=(
                        reasoning_effort if reasoning_effort is not None else EVAL_REASONING_EFFORT
                    ),
                )
            )
        if str(family or EVAL_FAMILY) in FAIL_CLOSED_THINKING_FAMILIES:
            raise ValueError(
                f"family '{family or EVAL_FAMILY}' requires a pinned chat template; refusing "
                "to fall back to ChatML (Cascade is tekken, not ChatML)"
            )
        return f"<|im_start|>user\n{user_query}<|im_end|>\n<|im_start|>assistant\n"

    def generate(prompt_text: str) -> str:
        inputs = tokenizer(
            prompt_text,
            return_tensors="pt",
            add_special_tokens=bool(policy["add_special_tokens"]),
        ).to(device)
        gen_kwargs: Dict[str, Any] = {
            "max_new_tokens": max_new_tokens,
            "do_sample": False,
            "pad_token_id": resolve_generation_pad_token_id(tokenizer, policy),
        }
        stop_strings = list((EVAL_CONTRACT or {}).get("stop") or ["</mem_query>"])
        with torch.no_grad():
            try:
                # Stop on the recorded contract stop list (family EOS / turn closer included)
                out = model.generate(
                    **inputs,
                    stop_strings=stop_strings,
                    tokenizer=tokenizer,
                    **gen_kwargs,
                )
            except TypeError:
                out = model.generate(**inputs, **gen_kwargs)
        new_tokens = out[0, inputs["input_ids"].shape[1] :]
        text = tokenizer.decode(new_tokens, skip_special_tokens=False)
        end_tag = "</mem_query>"
        idx = text.find(end_tag)
        if idx != -1:
            return text[: idx + len(end_tag)]
        return text

    return generate, format_prompt


def main() -> None:
    p = argparse.ArgumentParser(description="Mindfall Approach 1 Evaluator")
    p.add_argument(
        "--mode",
        choices=["offline", "closed-loop", "external-rag", "no-memory"],
        default="offline",
    )
    p.add_argument("--eval-data", type=str, required=True, help="Gold eval JSONL(.gz)")
    p.add_argument("--predictions", type=str, default=None, help="Predictions JSONL for offline mode")
    p.add_argument("--corpus", type=str, default=None, help="Flat corpus JSONL(.gz) for closed-loop mode")
    p.add_argument("--corpus-emb", type=str, default=None, help="Optional flat f32 corpus embeddings")
    p.add_argument("--retriever-dir", type=str, default=None, help="Optional Mindfall-P2c-768d dir for live query encoding")
    p.add_argument("--embed-dim", type=int, default=384)
    p.add_argument(
        "--model",
        "--model-path",
        dest="model",
        type=str,
        default=DEFAULT_PRIMARY_MODEL,
        help="HF model ID or local merged dir for closed-loop mode",
    )
    p.add_argument(
        "--adapter-path",
        type=str,
        default=None,
        help="Optional PEFT LoRA adapter dir to merge in-RAM on top of --model",
    )
    p.add_argument("--max-new-tokens", type=int, default=256)
    p.add_argument("--max-hops", type=int, default=3)
    p.add_argument("--top-k", type=int, default=5)
    p.add_argument(
        "--compact-tokens",
        type=int,
        default=0,
        help="Optional match-centered excerpt token budget per hit (0 = Full default)",
    )
    p.add_argument(
        "--repo-aliases-json",
        type=str,
        default=None,
        help="Optional JSON dict mapping registered lowercase repo alias names -> integer repo_id",
    )
    p.add_argument(
        "--allow-incomplete-predictions",
        action="store_true",
        default=False,
        help="Offline mode only: allow duplicate or missing prediction IDs instead of failing closed",
    )
    p.add_argument("--bf16", action="store_true", default=True)
    p.add_argument(
        "--synthetic-smoke",
        action="store_true",
        help="Skip live tokenizer / contract-fixture verification (offline smoke runs)",
    )
    p.add_argument("--out-dir", type=str, required=True)
    p.add_argument(
        "--model-preset",
        type=str,
        default=None,
        help="Explicit model preset (cascade-3-30b-a3b / qwen4-35b-a3b must be explicit)",
    )
    p.add_argument(
        "--family-contract",
        type=str,
        default=None,
        help="Recorded serving-contract JSON; required for Cascade 3 / Qwen4",
    )
    args = p.parse_args()

    global EVAL_FAMILY, EVAL_REASONING_EFFORT, EVAL_CONTRACT, EVAL_CONTRACT_PATH
    try:
        from train_approach1_lora import (
            FAIL_CLOSED_THINKING_FAMILIES,
            assert_contract_matches_family,
            contract_fixture_renderer,
            detect_model_family,
            load_family_contract,
            preset_family,
            verify_family_contract_fixtures,
        )
    except ImportError:  # pragma: no cover - path fallback for direct script runs
        import sys as _sys

        _sys.path.insert(0, str(Path(__file__).resolve().parent))
        from train_approach1_lora import (
            FAIL_CLOSED_THINKING_FAMILIES,
            assert_contract_matches_family,
            contract_fixture_renderer,
            detect_model_family,
            load_family_contract,
            preset_family,
            verify_family_contract_fixtures,
        )

    if args.model_preset:
        EVAL_FAMILY = str(preset_family(args.model_preset))
    else:
        detected_family = detect_model_family(args.model)
        if detected_family is not None:
            raise ValueError(
                f"--model {args.model!r} targets family '{detected_family}'; pass an explicit "
                "--model-preset (no silent Bolt fall-back)"
            )
        EVAL_FAMILY = "bolt"
    if not args.family_contract:
        if EVAL_FAMILY in FAIL_CLOSED_THINKING_FAMILIES:
            raise ValueError(
                f"--family-contract is required for family '{EVAL_FAMILY}'; "
                "there is no default contract path"
            )
    else:
        EVAL_CONTRACT = load_family_contract(args.family_contract)
        assert_contract_matches_family(EVAL_CONTRACT, EVAL_FAMILY)
        EVAL_CONTRACT_PATH = str(args.family_contract)
        EVAL_REASONING_EFFORT = EVAL_CONTRACT.get("reasoning_effort")
        if not args.synthetic_smoke:
            from transformers import AutoTokenizer

            _tok = AutoTokenizer.from_pretrained(args.model, use_fast=True)
            verify_family_contract_fixtures(
                args.family_contract,
                contract_fixture_renderer(
                    _tok, family=EVAL_FAMILY, reasoning_effort=EVAL_REASONING_EFFORT
                ),
            )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    gold_records = list(iter_jsonl(Path(args.eval_data)))

    per_example: List[Dict[str, Any]] = []
    latencies: List[float] = []

    if args.mode == "offline":
        if not args.predictions:
            raise ValueError("--predictions is required in --mode offline")
        preds_by_id: Dict[str, Dict[str, Any]] = {}
        dup_ids: List[str] = []
        pred_list = list(iter_jsonl(Path(args.predictions)))
        for idx, rec in enumerate(pred_list):
            key = str(rec.get("id", rec.get("query_id", idx)))
            if key in preds_by_id:
                dup_ids.append(key)
            preds_by_id[key] = rec
        if dup_ids and not args.allow_incomplete_predictions:
            raise ValueError(
                f"Duplicate prediction IDs in offline eval ({len(dup_ids)}): {dup_ids[:10]}"
            )

        missing_ids: List[str] = []
        for idx, gold in enumerate(gold_records):
            key = str(gold.get("id", gold.get("query_id", idx)))
            if key not in preds_by_id:
                missing_ids.append(key)
        if missing_ids and not args.allow_incomplete_predictions:
            raise ValueError(
                f"Missing prediction IDs in offline eval ({len(missing_ids)}/{len(gold_records)}): {missing_ids[:10]}"
            )

        for idx, gold in enumerate(gold_records):
            key = str(gold.get("id", gold.get("query_id", idx)))
            rec = preds_by_id.get(key) or {}
            pred_text = str(rec.get("prediction") or rec.get("output") or rec.get("text") or "")
            saved_events = rec.get("injection_events")
            saved_model_text = rec.get("model_generated_text")
            per_example.append(
                score_single_prediction(
                    gold,
                    pred_text,
                    injection_events=saved_events,
                    model_generated_text=saved_model_text,
                )
            )
    elif args.mode in ("external-rag", "no-memory"):
        if not args.model:
            raise ValueError(f"--model is required in --mode {args.mode}")
        bank = None
        embed_query_fn = None
        if args.mode == "external-rag":
            if not args.corpus:
                raise ValueError("--corpus is required in --mode external-rag")
            corpus_recs = list(iter_jsonl(Path(args.corpus)))
            emb = (
                read_f32_matrix(Path(args.corpus_emb), dim=args.embed_dim, expected_rows=len(corpus_recs))
                if args.corpus_emb
                else None
            )
            bank = FlatFileMemoryBank(corpus_recs, embeddings=emb)
            embed_query_fn = (
                build_retriever_embedder(args.retriever_dir)
                if args.retriever_dir
                else None
            )
        gen_fn, format_prompt = build_hf_generator(
            args.model,
            args.max_new_tokens,
            args.bf16,
            adapter_path=args.adapter_path,
        )
        trace_name = "external_rag_traces.jsonl" if args.mode == "external-rag" else "no_memory_traces.jsonl"
        with open(out_dir / trace_name, "w", encoding="utf-8") as tfh:
            for gold in gold_records:
                q_text = str(gold.get("query_text") or "")
                if not q_text and gold.get("messages"):
                    for m in gold["messages"]:
                        if m.get("role") == "user":
                            q_text = str(m.get("content", ""))
                            break
                def_repo = str(gold["repo_id"]) if gold.get("repo_id") is not None else None
                if args.mode == "external-rag":
                    assert bank is not None
                    res = run_external_rag_single(
                        q_text,
                        bank,
                        gen_fn,
                        format_prompt,
                        top_k=args.top_k,
                        embed_query_fn=embed_query_fn,
                        default_repo=def_repo,
                        compact_tokens=args.compact_tokens,
                        tenant_id=(str(gold["tenant_id"]) if gold.get("tenant_id") is not None else None),
                    )
                else:
                    res = run_no_memory_single(q_text, gen_fn, format_prompt)
                latencies.append(res["latency_ms"])
                score = score_single_prediction(
                    gold,
                    res["prediction"],
                    injection_events=res["injection_events"],
                    model_generated_text=res["model_generated_text"],
                )
                per_example.append(score)
                tfh.write(
                    json.dumps(
                        {
                            "id": score["id"],
                            "prediction": res["prediction"],
                            "model_generated_text": res["model_generated_text"],
                            "retrieved_ids": res["retrieved_ids"],
                            "injection_events": res["injection_events"],
                            "latency_ms": round(res["latency_ms"], 3),
                        }
                    )
                    + "\n"
                )
    else:
        if not args.corpus or not args.model:
            raise ValueError("--corpus and --model are required in --mode closed-loop")
        corpus_recs = list(iter_jsonl(Path(args.corpus)))
        emb = (
            read_f32_matrix(Path(args.corpus_emb), dim=args.embed_dim, expected_rows=len(corpus_recs))
            if args.corpus_emb
            else None
        )
        repo_aliases = (
            json.loads(Path(args.repo_aliases_json).read_text(encoding="utf-8"))
            if args.repo_aliases_json
            else None
        )
        bank = FlatFileMemoryBank(corpus_recs, embeddings=emb, repo_aliases=repo_aliases)
        embed_query_fn = (
            build_retriever_embedder(args.retriever_dir)
            if args.retriever_dir
            else None
        )
        gen_fn, format_prompt = build_hf_generator(
            args.model,
            args.max_new_tokens,
            args.bf16,
            adapter_path=args.adapter_path,
        )

        traces_path = out_dir / "closed_loop_traces.jsonl"
        with open(traces_path, "w", encoding="utf-8") as tfh:
            for gold in gold_records:
                q_text = str(gold.get("query_text") or "")
                sys_prompt = None
                if not q_text and gold.get("messages"):
                    for m in gold["messages"]:
                        if m.get("role") == "system":
                            sys_prompt = str(m.get("content", ""))
                        elif m.get("role") == "user":
                            q_text = str(m.get("content", ""))
                            break
                elif gold.get("messages"):
                    for m in gold["messages"]:
                        if m.get("role") == "system":
                            sys_prompt = str(m.get("content", ""))
                            break
                if sys_prompt is None:
                    sys_prompt = DEFAULT_MINDFALL_SYSTEM_PROMPT
                prompt = format_prompt(q_text, sys_prompt)
                def_repo = str(gold["repo_id"]) if gold.get("repo_id") is not None else None
                res = run_closed_loop_single_detailed(
                    prompt,
                    bank,
                    gen_fn,
                    max_hops=args.max_hops,
                    top_k=args.top_k,
                    embed_query_fn=embed_query_fn,
                    default_repo=def_repo,
                    compact_tokens=args.compact_tokens,
                    tenant_id=(str(gold["tenant_id"]) if gold.get("tenant_id") is not None else None),
                )
                latencies.append(res["latency_ms"])
                score = score_single_prediction(
                    gold,
                    res["generated_trace"],
                    injection_events=res["injection_events"],
                    model_generated_text=res["model_generated_text"],
                )
                per_example.append(score)
                tfh.write(
                    json.dumps(
                        {
                            "id": score["id"],
                            "prediction": res["generated_trace"],
                            "model_generated_text": res["model_generated_text"],
                            "retrieved_ids": res["retrieved_ids"],
                            "injection_events": res["injection_events"],
                            "num_hops": res["num_hops"],
                            "low_confidence_hops": res["low_confidence_hops"],
                            "repo_scope_errors": res["repo_scope_errors"],
                            "latency_ms": round(res["latency_ms"], 3),
                        }
                    )
                    + "\n"
                )

    metrics = aggregate_metrics(per_example)
    summary: Dict[str, Any] = {
        "mode": args.mode,
        "metrics": metrics,
        "latency_ms": {
            "p50": round(float(np.percentile(latencies, 50)), 3) if latencies else None,
            "p95": round(float(np.percentile(latencies, 95)), 3) if latencies else None,
        },
        "per_example": per_example,
    }
    (out_dir / "eval_approach1_results.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    (out_dir / "eval_approach1_report.md").write_text(
        format_markdown_report(summary), encoding="utf-8"
    )
    print(json.dumps({"status": "ok", "metrics": metrics}, indent=2))


def run_multi_turn_session(
    turns: Sequence[Dict[str, Any]],
    bank: FlatFileMemoryBank,
    generate_fn: Callable[[str], str],
    *,
    allow_mutations: bool = True,
    allow_retire: bool = False,
    max_retires_per_turn: int = 2,
    default_repo: str = "1",
    tenant_id: str = "1",
    top_k: int = 5,
    max_hops: int = 3,
    embed_query_fn: Optional[Callable[[str], np.ndarray]] = None,
    format_prompt: Optional[Callable[[str, Optional[str]], str]] = None,
    system_prompt: Optional[str] = None,
) -> Dict[str, Any]:
    """Stateful multi-turn closed-loop evaluation harness mirroring Rust REPL provenance.

    Supports `<mem_query>`, `<mem_write>`, `<mem_supersede>`, `<mem_retire>`, and `<mem_noop/>`
    with strict evidence sanitization, fail-closed `allow_retire`, per-turn cap, and compact
    `[turn_provenance ...]` trailers across turns (without replaying bloated raw `<mem_result>` XML).
    """
    from memory_protocol import (
        find_mem_result_char_spans,
        format_error_result,
        parse_mem_retires,
        parse_mem_supersedes,
        parse_mem_writes,
    )

    next_id = max(
        (int(r["id"]) for r in bank.records if str(r.get("id", "")).isdigit()),
        default=0,
    ) + 1
    history_parts: List[str] = []
    turn_results: List[Dict[str, Any]] = []
    now_ns = (
        max(
            (
                int(r.get("valid_from_ts", 0))
                for r in bank.records
                if re.fullmatch(r"-?[0-9]+", str(r.get("valid_from_ts", "")))
            ),
            default=1_000,
        )
        + 100
    )

    for t_idx, turn in enumerate(turns):
        now_ns += 100
        user_msg = str(turn.get("user") or "")
        history_parts.append(f"User: {user_msg}")
        if format_prompt is not None and t_idx == 0 and len(turns) == 1:
            prompt = format_prompt(user_msg, system_prompt)
        else:
            prompt = "\n".join(history_parts) + "\nAssistant:\n"

        # 1. Run query hops (strictly separating evidence visible at generation start
        #    from evidence retrieved during the current hop!).
        retrieved_ids: List[str] = []
        active_retrieved_ids: List[str] = []
        visible_retrieved_ids: Set[str] = set()
        visible_active_ids: Set[str] = set()
        written_ids: List[str] = []
        superseded_pairs: List[str] = []
        retired_ids: List[str] = []
        errors: List[str] = []
        hop_events: List[Dict[str, Any]] = []
        hop_records: List[Dict[str, Any]] = []
        injection_events: List[Tuple[int, List[str]]] = []
        generated_trace_parts: List[str] = []
        trace_len = 0
        fabricated_mem_result_count = 0
        retires_this_turn = 0
        running_prompt = prompt
        model_gen_parts: List[str] = []
        raw_out = ""
        open_end_ts = (1 << 63) - 1

        for _hop in range(max_hops):
            raw_out = str(generate_fn(running_prompt))
            if find_mem_result_char_spans(raw_out):
                fabricated_mem_result_count += 1
            clean_hop = _strip_mem_result_opaque(raw_out)
            model_gen_parts.append(clean_hop)
            generated_trace_parts.append(clean_hop)
            trace_len += len(clean_hop)

            hop_prose = extract_final_answer_text(clean_hop).strip()
            hop_grounded_cites = [
                c for c in extract_citations(hop_prose) if c in visible_retrieved_ids
            ]
            hop_records.append(
                {
                    "hop": _hop,
                    "clean_hop": clean_hop,
                    "answer_prose": hop_prose,
                    "visible_retrieved_ids": sorted(visible_retrieved_ids),
                    "grounded_cited_ids": hop_grounded_cites,
                }
            )

            qs = parse_mem_queries(clean_hop)
            ws = parse_mem_writes(clean_hop)
            sups = parse_mem_supersedes(clean_hop)
            rets = parse_mem_retires(clean_hop)
            hop_ops: List[Tuple[int, str, Any]] = []
            for q_op in qs:
                hop_ops.append((q_op.start, "query", q_op))
            for w_op in ws:
                hop_ops.append((w_op.start, "write", w_op))
            for s_op in sups:
                hop_ops.append((s_op.start, "supersede", s_op))
            for r_op in rets:
                hop_ops.append((r_op.start, "retire", r_op))
            hop_ops.sort(key=lambda item: item[0])

            hop_feedback: List[str] = []
            hop_hit_ids: List[str] = []
            hop_active_hit_ids: List[str] = []
            saw_query = False
            saw_actionable_error = False
            for _, kind, op in hop_ops:
                if kind == "write":
                    if not allow_mutations:
                        err_xml = format_error_result("unauthorized", "read-only mode")
                        errors.append(err_xml)
                        hop_feedback.append(err_xml)
                        hop_events.append({"hop": _hop, "kind": "write", "ok": False, "code": "unauthorized"})
                        continue
                    if not op.valid:
                        err_xml = format_error_result("protocol_error", "; ".join(op.errors))
                        errors.append(err_xml)
                        hop_feedback.append(err_xml)
                        saw_actionable_error = True
                        hop_events.append({"hop": _hop, "kind": "write", "ok": False, "code": "protocol_error"})
                        continue
                    try:
                        resolved_repo = resolve_repo(
                            op.attrs.get("repo"),
                            default_repo=default_repo,
                            repo_aliases=bank.repo_aliases,
                        )
                    except RepoScopeError as exc:
                        err_xml = format_error_result(exc.code, exc.message)
                        errors.append(err_xml)
                        hop_feedback.append(err_xml)
                        hop_events.append({"hop": _hop, "kind": "write", "ok": False, "code": exc.code})
                        if exc.code != "authorization_error":
                            saw_actionable_error = True
                        continue
                    now_ns += 1
                    rec_id = next_id
                    next_id += 1
                    repo_val = (
                        int(resolved_repo)
                        if resolved_repo is not None and re.fullmatch(r"-?[0-9]+", str(resolved_repo))
                        else resolved_repo
                    )
                    new_rec = {
                        "id": rec_id,
                        "tenant_id": int(tenant_id) if re.fullmatch(r"-?[0-9]+", str(tenant_id)) else tenant_id,
                        "repo_id": repo_val,
                        "state": "active",
                        "memory_kind": op.attrs.get("kind", "note"),
                        "symbol_path": op.attrs.get("symbol", ""),
                        "content": op.body,
                        "valid_from_ts": now_ns,
                        "valid_to_ts": open_end_ts,
                    }
                    bank.records.append(new_rec)
                    bank._distinct_tenants.add(str(tenant_id))
                    bank.norm_embeddings = None
                    toks = bank._tokenize(f"{new_rec['symbol_path']} {new_rec['content']}")
                    cnt = Counter(toks)
                    bank.doc_tokens.append(cnt)
                    bank.doc_lengths.append(sum(cnt.values()))
                    bank._scope_stats_cache.clear()
                    written_ids.append(str(rec_id))
                    hop_events.append({"hop": _hop, "kind": "write", "id": str(rec_id), "ok": True})
                elif kind == "supersede":
                    if not allow_mutations:
                        err_xml = format_error_result("unauthorized", "read-only mode")
                        errors.append(err_xml)
                        hop_feedback.append(err_xml)
                        hop_events.append({
                            "hop": _hop,
                            "kind": "supersede",
                            "target_id": str(op.target_id or ""),
                            "body": op.body,
                            "ok": False,
                            "code": "unauthorized",
                            "active_retrieved_before": str(op.target_id or "") in visible_active_ids,
                        })
                        continue
                    if not op.valid or not op.target_id:
                        err_xml = format_error_result("protocol_error", "; ".join(op.errors))
                        errors.append(err_xml)
                        hop_feedback.append(err_xml)
                        saw_actionable_error = True
                        hop_events.append({
                            "hop": _hop,
                            "kind": "supersede",
                            "target_id": str(op.target_id or ""),
                            "body": op.body,
                            "ok": False,
                            "code": "protocol_error",
                            "active_retrieved_before": False,
                        })
                        continue
                    old_rec = next((r for r in bank.records if str(r.get("id")) == str(op.target_id)), None)
                    if old_rec is None:
                        err_xml = format_error_result("not_found", f"active memory {op.target_id} not found")
                        errors.append(err_xml)
                        hop_feedback.append(err_xml)
                        hop_events.append({
                            "hop": _hop,
                            "kind": "supersede",
                            "target_id": str(op.target_id),
                            "body": op.body,
                            "ok": False,
                            "code": "not_found",
                            "active_retrieved_before": str(op.target_id) in visible_active_ids,
                        })
                        continue
                    # Fail closed: enforce tenant/repo authorization BEFORE inspecting/reporting state!
                    if str(old_rec.get("tenant_id", "")) != str(tenant_id) or str(old_rec.get("repo_id", "")) != str(default_repo):
                        err_xml = format_error_result("unauthorized", "cross-tenant/repo supersede denied")
                        errors.append(err_xml)
                        hop_feedback.append(err_xml)
                        hop_events.append({
                            "hop": _hop,
                            "kind": "supersede",
                            "target_id": str(op.target_id),
                            "body": op.body,
                            "ok": False,
                            "code": "unauthorized",
                            "active_retrieved_before": False,
                        })
                        continue
                    old_state_raw = old_rec.get("state")
                    if old_state_raw is None or str(old_state_raw) == "":
                        err_xml = format_error_result(
                            "validation_error",
                            f"cannot supersede memory {op.target_id} with missing state",
                        )
                        errors.append(err_xml)
                        hop_feedback.append(err_xml)
                        saw_actionable_error = True
                        hop_events.append({
                            "hop": _hop,
                            "kind": "supersede",
                            "target_id": str(op.target_id),
                            "body": op.body,
                            "ok": False,
                            "code": "validation_error",
                            "active_retrieved_before": str(op.target_id) in visible_active_ids,
                        })
                        continue
                    old_state = str(old_state_raw)
                    old_vt_open = int(old_rec.get("valid_to_ts", open_end_ts)) == open_end_ts
                    if old_state != "active" or not old_vt_open:
                        visited_ids: Set[str] = {str(old_rec.get("id"))}
                        next_sup = old_rec.get("superseded_by")
                        head_id: Optional[str] = None
                        for _ in range(64):
                            if next_sup is None:
                                break
                            ns = str(next_sup)
                            if ns in visited_ids:
                                break
                            visited_ids.add(ns)
                            succ = next((r for r in bank.records if str(r.get("id")) == ns), None)
                            if succ is None:
                                break
                            if (
                                str(succ.get("tenant_id", "")) != str(old_rec.get("tenant_id", ""))
                                or str(succ.get("tenant_id", "")) != str(tenant_id)
                                or str(succ.get("repo_id", "")) != str(old_rec.get("repo_id", ""))
                                or str(succ.get("repo_id", "")) != str(default_repo)
                            ):
                                break
                            s_state_raw = succ.get("state")
                            if s_state_raw is None or str(s_state_raw) == "":
                                break
                            s_state = str(s_state_raw)
                            s_vt_open = int(succ.get("valid_to_ts", open_end_ts)) == open_end_ts
                            if s_state == "active" and s_vt_open:
                                head_id = ns
                                break
                            if s_state != "superseded":
                                break
                            next_sup = succ.get("superseded_by")
                        if head_id is not None:
                            msg = (
                                f"cannot supersede non-active memory {op.target_id} (state='{old_state}'); "
                                f"active head is id={head_id}; verify with <mem_query> before "
                                f'<mem_supersede id="{head_id}">'
                            )
                        else:
                            msg = f"cannot supersede non-active memory {op.target_id} (state='{old_state}')"
                        err_xml = format_error_result("validation_error", msg)
                        errors.append(err_xml)
                        hop_feedback.append(err_xml)
                        saw_actionable_error = True
                        hop_events.append({
                            "hop": _hop,
                            "kind": "supersede",
                            "target_id": str(op.target_id),
                            "body": op.body,
                            "ok": False,
                            "code": "validation_error",
                            "hint_active_head": head_id,
                            "active_retrieved_before": str(op.target_id) in visible_active_ids,
                        })
                        continue
                    was_active_retrieved = str(op.target_id) in visible_active_ids
                    now_ns += 1
                    old_rec["state"] = "superseded"
                    old_rec["valid_to_ts"] = now_ns - 1
                    rec_id = next_id
                    next_id += 1
                    old_rec["superseded_by"] = rec_id
                    new_rec = {
                        "id": rec_id,
                        "tenant_id": old_rec["tenant_id"],
                        "repo_id": old_rec["repo_id"],
                        "state": "active",
                        "memory_kind": op.attrs.get("kind", old_rec.get("memory_kind", "note")),
                        "symbol_path": op.attrs.get("symbol", old_rec.get("symbol_path", "")),
                        "content": op.body,
                        "valid_from_ts": now_ns,
                        "valid_to_ts": open_end_ts,
                    }
                    bank.records.append(new_rec)
                    bank._distinct_tenants.add(str(new_rec["tenant_id"]))
                    bank.norm_embeddings = None
                    toks = bank._tokenize(f"{new_rec['symbol_path']} {new_rec['content']}")
                    cnt = Counter(toks)
                    bank.doc_tokens.append(cnt)
                    bank.doc_lengths.append(sum(cnt.values()))
                    bank._scope_stats_cache.clear()
                    superseded_pairs.append(f"{op.target_id}->{rec_id}")
                    hop_events.append({
                        "hop": _hop,
                        "kind": "supersede",
                        "target_id": str(op.target_id),
                        "new_id": str(rec_id),
                        "body": op.body,
                        "ok": True,
                        "active_retrieved_before": was_active_retrieved,
                    })
                elif kind == "retire":
                    if not allow_mutations or not allow_retire:
                        err_xml = format_error_result("unauthorized", "memory retirement is disabled")
                        errors.append(err_xml)
                        hop_feedback.append(err_xml)
                        hop_events.append({"hop": _hop, "kind": "retire", "target_id": str(op.target_id or ""), "ok": False, "code": "unauthorized"})
                        continue
                    if retires_this_turn >= max_retires_per_turn:
                        err_xml = format_error_result("unauthorized", "exceeded max_retires_per_turn")
                        errors.append(err_xml)
                        hop_feedback.append(err_xml)
                        hop_events.append({"hop": _hop, "kind": "retire", "target_id": str(op.target_id or ""), "ok": False, "code": "unauthorized"})
                        continue
                    if not op.valid or not op.target_id:
                        err_xml = format_error_result("protocol_error", "; ".join(op.errors))
                        errors.append(err_xml)
                        hop_feedback.append(err_xml)
                        saw_actionable_error = True
                        hop_events.append({"hop": _hop, "kind": "retire", "target_id": str(op.target_id or ""), "ok": False, "code": "protocol_error"})
                        continue
                    old_rec = next((r for r in bank.records if str(r.get("id")) == str(op.target_id)), None)
                    if old_rec is None:
                        err_xml = format_error_result("not_found", f"active memory {op.target_id} not found")
                        errors.append(err_xml)
                        hop_feedback.append(err_xml)
                        hop_events.append({"hop": _hop, "kind": "retire", "target_id": str(op.target_id), "ok": False, "code": "not_found"})
                        continue
                    # Enforce tenant/repo authorization BEFORE inspecting/reporting state!
                    if str(old_rec.get("tenant_id", "")) != str(tenant_id) or str(old_rec.get("repo_id", "")) != str(default_repo):
                        err_xml = format_error_result("unauthorized", "cross-tenant/repo retire denied")
                        errors.append(err_xml)
                        hop_feedback.append(err_xml)
                        hop_events.append({"hop": _hop, "kind": "retire", "target_id": str(op.target_id), "ok": False, "code": "unauthorized"})
                        continue
                    r_state_raw = old_rec.get("state")
                    r_vt_open = int(old_rec.get("valid_to_ts", open_end_ts)) == open_end_ts
                    if r_state_raw is None or str(r_state_raw) != "active" or not r_vt_open:
                        err_xml = format_error_result(
                            "validation_error",
                            f"cannot retire non-active memory {op.target_id} (state={r_state_raw!r})",
                        )
                        errors.append(err_xml)
                        hop_feedback.append(err_xml)
                        saw_actionable_error = True
                        hop_events.append({"hop": _hop, "kind": "retire", "target_id": str(op.target_id), "ok": False, "code": "validation_error"})
                        continue
                    now_ns += 1
                    old_rec["state"] = "superseded"
                    old_rec["valid_to_ts"] = now_ns - 1
                    bank._scope_stats_cache.clear()
                    retired_ids.append(str(op.target_id))
                    retires_this_turn += 1
                    hop_events.append({"hop": _hop, "kind": "retire", "target_id": str(op.target_id), "ok": True})
                elif kind == "query":
                    saw_query = True
                    if not op.valid:
                        err_xml = format_error_result("protocol_error", "; ".join(op.errors))
                        errors.append(err_xml)
                        hop_feedback.append(err_xml)
                        saw_actionable_error = True
                        continue
                    try:
                        q_vec = embed_query_fn(op.body) if embed_query_fn is not None else None
                        hits = bank.search(
                            query_text=op.body,
                            mode=op.mode or "hybrid",
                            repo=op.repo,
                            as_of=op.as_of,
                            prefix=op.prefix,
                            query_vec=q_vec,
                            top_k=op.limit or top_k,
                            default_repo=default_repo,
                            tenant_id=tenant_id,
                        )
                    except RepoScopeError as exc:
                        err_xml = format_error_result(exc.code, exc.message)
                        errors.append(err_xml)
                        hop_feedback.append(err_xml)
                        if exc.code != "authorization_error":
                            saw_actionable_error = True
                        continue
                    step_ids: List[str] = []
                    for h in hits:
                        hid = str(h.get("id", ""))
                        if hid:
                            step_ids.append(hid)
                            if hid not in hop_hit_ids:
                                hop_hit_ids.append(hid)
                            if hid not in retrieved_ids:
                                retrieved_ids.append(hid)
                            if (op.mode or "hybrid") in ("hybrid", "exact") and h.get("state") == "active":
                                if hid not in hop_active_hit_ids:
                                    hop_active_hit_ids.append(hid)
                                if hid not in active_retrieved_ids:
                                    active_retrieved_ids.append(hid)
                    res_xml = format_mem_result(hits, mode=op.mode or "hybrid", query=op.body, symbols=op.symbols)
                    hop_feedback.append(res_xml)
                    hop_events.append({
                        "hop": _hop,
                        "kind": "query",
                        "mode": op.mode or "hybrid",
                        "as_of": op.as_of,
                        "hit_ids": step_ids,
                        "ok": True,
                    })

            if hop_feedback:
                joined_fb = "\n" + "\n".join(hop_feedback) + "\n"
                generated_trace_parts.append(joined_fb)
                trace_len += len(joined_fb)
                # Record ONLY IDs retrieved during THIS hop (never inheriting earlier hops on error-only feedback!).
                injection_events.append((trace_len, list(hop_hit_ids)))
            # Expose THIS hop's retrieved IDs strictly to subsequent hops (_hop + 1 ...).
            visible_retrieved_ids.update(hop_hit_ids)
            visible_active_ids.update(hop_active_hit_ids)
            if not (saw_query or saw_actionable_error):
                break
            running_prompt = running_prompt + clean_hop + "\n" + "\n".join(hop_feedback) + "\n"

        model_text = "\n".join(model_gen_parts)
        generated_trace = "".join(generated_trace_parts)
        clean_answer = extract_final_answer_text(_strip_mem_result_opaque(model_text)).strip()
        stripped_eot = re.sub(r"(?:<turn\|>|<end_of_turn>|<\|im_end\|>|</s>|\s)+", "", clean_answer)
        immediate_eos = bool(injection_events) and (len(stripped_eot) == 0)
        cited: List[str] = []
        for hr in hop_records:
            for cid in hr["grounded_cited_ids"]:
                if cid not in cited:
                    cited.append(cid)
        prov_parts: List[str] = []
        if cited:
            prov_parts.append(f"cited={','.join(cited[:16])}")
        if written_ids:
            prov_parts.append(f"written={','.join(written_ids[:16])}")
        if superseded_pairs:
            prov_parts.append(f"superseded={','.join(superseded_pairs[:16])}")
        if retired_ids:
            prov_parts.append(f"retired={','.join(retired_ids[:16])}")
        prov_line = f"[turn_provenance {' '.join(prov_parts)}]" if prov_parts else ""
        history_parts.append(f"Assistant: {clean_answer}" + (f"\n{prov_line}" if prov_line else ""))
        turn_results.append(
            {
                "turn": t_idx,
                "final_answer": clean_answer,
                "immediate_eos": immediate_eos,
                "sanitized_model_text": model_text,
                "generated_trace": generated_trace,
                "fabricated_mem_result_count": fabricated_mem_result_count,
                "injection_events": injection_events,
                "hop_events": hop_events,
                "hop_records": hop_records,
                "provenance": prov_line,
                "retrieved_ids": retrieved_ids,
                "active_retrieved_ids": active_retrieved_ids,
                "cited_ids": cited,
                "written_ids": written_ids,
                "superseded": superseded_pairs,
                "retired_ids": retired_ids,
                "errors": errors,
            }
        )
    return {"turns": turn_results, "history": "\n".join(history_parts)}


if __name__ == "__main__":
    main()
