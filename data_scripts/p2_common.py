#!/usr/bin/env python3
"""Shared commercial-clean & anti-leakage utilities for Mindfall P2 manifests.

Invariants enforced by every P2 builder:
1. Commercial-clean only: NEVER read `restricted_nc` (`locomo`),
   `restricted_sharealike` (`amazon-eks-user-guide`), or `stack-edu` `score3`.
2. Strict `has_answer` stripping on all LongMemEval and MemoryAgentBench data.
3. Strict exclusion of all 400 `longmemeval_locked_test_ids` (by ID and by
   normalized question text) and all `p1_v1` eval queries from training splits.
4. Strict `instance_id` deduplication & disjointness across `SWE-agent`,
   `SWE-Hero`, and `SWE-smith` across train / dev / locked_eval.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import os
import re
from typing import Any, Iterable

VALID_OPEN_END = 9223372036854775807  # i64::MAX
SEED = 20261219

FORBIDDEN_PATH_TOKENS = (
    "restricted_nc",
    "restricted_sharealike",
    "locomo",
    "amazon-eks-user-guide",
    "hydrated_permissive_score3",
)

SKIP_DIRS = {
    ".git",
    "target",
    "node_modules",
    "vendor",
    "dist",
    "build",
    "__pycache__",
    ".next",
    ".turbo",
    "coverage",
}

CODE_EXTS = {
    ".rs",
    ".php",
    ".lean",
    ".md",
    ".toml",
    ".sql",
    ".ts",
    ".tsx",
    ".js",
    ".mjs",
    ".py",
    ".go",
    ".cpp",
    ".c++",
    ".h",
    ".capnp",
    ".tf",
    ".yaml",
    ".yml",
}

_WS_RE = re.compile(r"\s+")
_IDENT_RE = re.compile(
    r"\b(?:pub\s+)?(?:async\s+)?(?:fn|struct|enum|trait|impl|class|def|function|interface|type|theorem|lemma|func)\s+([A-Za-z_][A-Za-z0-9_:]{2,64})"
)


def assert_commercial_clean_path(path: str) -> None:
    low = path.lower()
    for tok in FORBIDDEN_PATH_TOKENS:
        if tok in low:
            raise RuntimeError(
                f"COMMERCIAL-CLEAN VIOLATION: refused to access forbidden path {path!r} (matched {tok!r})"
            )


def normalize_text(s: str) -> str:
    return _WS_RE.sub(" ", (s or "").strip().lower())


def stable_bucket(key: str, mod: int = 100) -> int:
    digest = hashlib.blake2b(key.strip().lower().encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "little") % mod


def classify_swe_instance(instance_id: str, p1_swe_eval_ids: set[str]) -> str:
    """Deterministic, globally consistent train/dev/locked_eval split by instance_id."""
    iid = instance_id.strip()
    if iid in p1_swe_eval_ids:
        return "locked_eval"
    b = stable_bucket(f"swe_v1::{iid}", mod=100)
    if b >= 90:
        return "locked_eval"
    if b >= 85:
        return "dev"
    return "train"


def load_p1_exclusions(
    p1_manifest_path: str,
    p1_queries_path: str,
    lme_s_path: str,
) -> dict[str, Any]:
    """Load all locked IDs and P1 eval queries to prevent any leakage into P2 training."""
    assert_commercial_clean_path(p1_manifest_path)
    assert_commercial_clean_path(p1_queries_path)
    assert_commercial_clean_path(lme_s_path)

    with open(p1_manifest_path, "r", encoding="utf-8") as fh:
        p1_manifest = json.load(fh)

    locked_lme_ids: set[str] = set(p1_manifest["anti_leakage"]["longmemeval_locked_test_ids"])
    assert len(locked_lme_ids) == 400, f"Expected 400 locked LME IDs, got {len(locked_lme_ids)}"

    p1_eval_norm_queries: set[str] = set()
    p1_swe_eval_ids: set[str] = set()
    with open(p1_queries_path, "r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            q = json.loads(line)
            qt = normalize_text(str(q.get("query_text") or ""))
            if qt:
                p1_eval_norm_queries.add(qt)
            if q.get("domain") == "swe_agent":
                pref = str(q.get("symbol_prefix") or "")
                # format: swe/{inst_id}/
                parts = pref.strip("/").split("/")
                if len(parts) >= 2 and parts[0] == "swe":
                    p1_swe_eval_ids.add(parts[1])

    locked_lme_norm_questions: set[str] = set()
    with open(lme_s_path, "r", encoding="utf-8") as fh:
        lme_items = json.load(fh)
    for item in lme_items:
        qid = str(item.get("question_id") or "")
        if qid in locked_lme_ids:
            nq = normalize_text(str(item.get("question") or ""))
            if nq:
                locked_lme_norm_questions.add(nq)

    return {
        "locked_lme_ids": locked_lme_ids,
        "locked_lme_norm_questions": locked_lme_norm_questions,
        "p1_eval_norm_queries": p1_eval_norm_queries,
        "p1_swe_eval_ids": p1_swe_eval_ids,
        "p1_manifest_sha256": sha256_file(p1_manifest_path),
    }


def strip_has_answer_from_turn(turn: dict[str, Any]) -> tuple[dict[str, Any], bool]:
    """Return a clean copy of a dialogue turn with `has_answer` and gold keys stripped."""
    stripped = False
    out = {}
    for k, v in turn.items():
        if k in ("has_answer", "answer_session_ids", "is_gold", "gold"):
            stripped = True
            continue
        out[k] = v
    return out, stripped


def assert_no_has_answer(line: str, context: str = "") -> None:
    if "has_answer" in line:
        raise AssertionError(f"ANTI-LEAKAGE VIOLATION: 'has_answer' found in {context}")


def split_overflow_text(
    body: str,
    max_chars: int = 2000,
    char_overlap: int = 200,
) -> list[str]:
    """Split an overflowing window into overlapping character-bounded chunks.

    Guarantees:
    - Returns `[body]` untouched when `len(body) <= max_chars`.
    - Validates `max_chars >= 1` and `0 <= char_overlap < max_chars`.
    - Prefers newline, then whitespace, boundaries strictly inside `[min_end, max_end)`
      where `min_end = start + max(char_overlap + 1, min(max_chars, max(1, max_chars // 4)))`
      so `next_start = max(start + 1, end - char_overlap)` strictly advances with zero gaps.
    - Preserves every non-empty continuation tail instead of silently dropping short tails.
    """
    if max_chars < 1:
        raise ValueError(f"max_chars must be >= 1, got {max_chars}")
    if char_overlap < 0 or char_overlap >= max_chars:
        raise ValueError(
            f"char_overlap must be in [0, max_chars), got {char_overlap} for max_chars={max_chars}"
        )
    if not body:
        return []
    if len(body) <= max_chars:
        return [body]

    pieces: list[str] = []
    n = len(body)
    start = 0
    min_span = max(char_overlap + 1, min(max_chars, max(1, max_chars // 4)))
    while start < n:
        max_end = min(n, start + max_chars)
        if max_end == n:
            tail = body[start:n]
            if tail.strip():
                pieces.append(tail)
            break
        min_end = min(max_end, start + min_span)
        cut = body.rfind("\n", min_end, max_end)
        if cut < min_end:
            cut = max(
                body.rfind(" ", min_end, max_end),
                body.rfind("\t", min_end, max_end),
            )
        end = (cut + 1) if cut >= min_end else max_end
        piece = body[start:end]
        if piece.strip():
            pieces.append(piece)
        next_start = end - char_overlap
        if next_start <= start:
            next_start = start + 1
        start = next_start
    return pieces


def chunk_lines(
    text: str,
    win: int = 50,
    overlap: int = 10,
    max_chars: int = 2000,
    min_chars: int = 60,
    split_overflow: bool = False,
    char_overlap: int = 200,
) -> list[tuple[int, int, str]]:
    """Chunk text by line windows.

    With the default `split_overflow=False`, behavior is 100% byte-identical to frozen
    `p2_locked_eval_v1` (windows exceeding `max_chars` are truncated via `body[:max_chars]`).
    With `split_overflow=True`, overflowing windows are split via `split_overflow_text`
    keeping the same `(start_line, end_line, body)` return shape.
    """
    lines = text.splitlines()
    if not lines:
        return []
    out: list[tuple[int, int, str]] = []
    step = max(1, win - overlap)
    i = 0
    while i < len(lines):
        j = min(len(lines), i + win)
        body = "\n".join(lines[i:j]).strip()
        if split_overflow and len(body) > max_chars:
            for piece in split_overflow_text(body, max_chars=max_chars, char_overlap=char_overlap):
                if piece.strip():
                    out.append((i + 1, j, piece))
        else:
            if len(body) > max_chars:
                body = body[:max_chars]
            if len(body) >= min_chars:
                out.append((i + 1, j, body))
        if j >= len(lines):
            break
        i += step
    return out


def extract_symbols(text: str, limit: int = 6) -> list[str]:
    seen: list[str] = []
    for m in _IDENT_RE.finditer(text):
        sym = m.group(1)
        if sym not in seen:
            seen.append(sym)
            if len(seen) >= limit:
                break
    return seen


def iter_files(root: str, exts: set[str] | None = None) -> Iterable[tuple[str, str]]:
    assert_commercial_clean_path(root)
    if not os.path.isdir(root):
        return
    use_exts = exts if exts is not None else CODE_EXTS
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if d not in SKIP_DIRS)
        for fn in sorted(filenames):
            _, ext = os.path.splitext(fn)
            if ext.lower() not in use_exts:
                continue
            full = os.path.join(dirpath, fn)
            rel = os.path.relpath(full, root)
            yield rel, full


def safe_read(path: str, max_bytes: int = 350_000) -> str | None:
    assert_commercial_clean_path(path)
    try:
        if os.path.getsize(path) > max_bytes:
            return None
        with open(path, "rb") as fh:
            raw = fh.read()
        if b"\x00" in raw[:4096]:
            return None
        return raw.decode("utf-8", errors="replace")
    except Exception:
        return None


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for blk in iter(lambda: fh.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def write_jsonl_gz(path: str, records: Iterable[dict[str, Any]], check_has_answer: bool = True) -> dict[str, Any]:
    tmp = path + ".tmp"
    count = 0
    with gzip.open(tmp, "wt", encoding="utf-8", compresslevel=5) as fh:
        for rec in records:
            line = json.dumps(rec, ensure_ascii=False)
            if check_has_answer:
                assert_no_has_answer(line, path)
            fh.write(line + "\n")
            count += 1
    os.replace(tmp, path)
    return {"bytes": os.path.getsize(path), "sha256": sha256_file(path), "records": count}


def write_jsonl(path: str, records: Iterable[dict[str, Any]], check_has_answer: bool = True) -> dict[str, Any]:
    tmp = path + ".tmp"
    count = 0
    with open(tmp, "w", encoding="utf-8") as fh:
        for rec in records:
            line = json.dumps(rec, ensure_ascii=False)
            if check_has_answer:
                assert_no_has_answer(line, path)
            fh.write(line + "\n")
            count += 1
    os.replace(tmp, path)
    return {"bytes": os.path.getsize(path), "sha256": sha256_file(path), "records": count}
