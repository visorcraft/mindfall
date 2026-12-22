#!/usr/bin/env python3
"""Build Approach 1 v4 SFT dataset + train-only retrieval bank & Online-RPO prompts.

Addresses all 6 trace-verified Approach 1 v3 failure modes strictly offline on
`p2_approach1_sft_v1/train.jsonl.gz` (ZERO locked-eval or dev-eval leakage,
ZERO Python on MongrelDB):

  1. Strip unprompted memorized `repo="..."` and `prefix="..."` attributes
     (eliminates `repo="memoryagentbench_dev"`, `repo="personamem_dev"`,
     `prefix="mab/..."`, `prefix="persona/..."`, and file-path prefixes).
  2. Distill every `<mem_query>` body to a concise `<= 28`-word search query
     and add ~450 long-prompt -> concise-query SFT rows (eliminates unclosed
     queries and 4/4 hallucinated citations on long narrative prompts).
  3. Rewrite lazy pointer answers ("as shown in the retrieved snippet", etc.)
     into verbatim exact-copy code/symbol answers citing `[mem:<gold_id>]`,
     plus ~400 diverse exact-lookup SFT rows (`formal_papers` / `git_evolution`
     visible-symbol copy cliff fix).
  4. Diversify `mode="as_of"` temporal prompts (including read-only
     "what was the implementation before timestamp T?" with non-borrow and
     borrow-crossing `T - 60_000_000_000` arithmetic, ending in `<mem_noop/>`).
  5. Enforce clean action discipline: stop 3x `<mem_supersede>` upsampling,
     convert read-only `personamem_dev` writes to `<mem_noop/>`, add ~350
     error-recovery / empty-result abstention rows, ~400 irrelevant-distractor
     abstention rows, and ~250 calibrated 2-hop `low_confidence="true"` rows.
  6. Export deduplicated train-only `p4_train_bank_corpus.jsonl.gz` +
     `p4_rpo_prompts.jsonl` for Online Live-Retriever RPO (`run_online_rpo.py`).
"""

from __future__ import annotations

import argparse
import gzip
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

try:
    from build_v2_grounded_datasets import _extract_first_result_body, audit_v2_artifacts
    from build_v3_approach1_datasets import _synthesize_near_miss_distractor
    from eval_approach1 import DEFAULT_MINDFALL_SYSTEM_PROMPT, extract_expected_symbols
    from memory_protocol import (
        MEM_NOOP_RE,
        MEM_QUERY_FULL_RE,
        MEM_RESULT_FULL_RE,
        MEM_SUPERSEDE_FULL_RE,
        MEM_WRITE_FULL_RE,
        extract_citations,
        extract_result_memory_ids,
        iter_jsonl,
        mask_mem_result_spans_preserve_offsets,
        parse_mem_queries,
        parse_mem_supersedes,
        parse_xml_attrs,
        sanitize_evidence_body,
        xml_escape_attr,
    )
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from build_v2_grounded_datasets import _extract_first_result_body, audit_v2_artifacts
    from build_v3_approach1_datasets import _synthesize_near_miss_distractor
    from eval_approach1 import DEFAULT_MINDFALL_SYSTEM_PROMPT, extract_expected_symbols
    from memory_protocol import (
        MEM_NOOP_RE,
        MEM_QUERY_FULL_RE,
        MEM_RESULT_FULL_RE,
        MEM_SUPERSEDE_FULL_RE,
        MEM_WRITE_FULL_RE,
        extract_citations,
        extract_result_memory_ids,
        iter_jsonl,
        mask_mem_result_spans_preserve_offsets,
        parse_mem_queries,
        parse_mem_supersedes,
        parse_xml_attrs,
        sanitize_evidence_body,
        xml_escape_attr,
    )

FORBIDDEN_REPO_NAMES = frozenset(
    {
        "personamem_dev",
        "memoryagentbench_dev",
        "longmemeval_dev",
        "swe_resolution",
        "git_evolution",
        "code_write_noop",
        "science_reasoning",
        "memoryagent",
    }
)

FORBIDDEN_PREFIX_HEADS = ("mab/", "persona/")

FILE_EXT_SLASH_RE = re.compile(
    r"\.(?:py|rs|ts|tsx|js|jsx|php|lean|go|java|cpp|cc|c|h|hpp|md|toml|json|yaml|yml)/$",
    re.IGNORECASE,
)

LAZY_POINTER_RE = re.compile(
    r"(?:as\s+shown\s+in\s+the\s+retrieved\s+snippet|"
    r"is\s+shown\s+in\s+\[mem:|"
    r"formalized\s+as\s+shown|"
    r"implemented\s+as\s+shown)",
    re.IGNORECASE,
)

FIRST_PERSON_FACT_RE = re.compile(
    r"\b(?:i\s+am|i'm|i\s+have|i've|i\s+live|i\s+work|i\s+prefer|i\s+usually|"
    r"my\s+(?:name|job|role|team|family|dog|cat|car|allergy|diet|budget|goal|hobby))\b",
    re.IGNORECASE,
)

MAX_QUERY_WORDS = 28
AUDIT_MAX_QUERY_WORDS = 32
NS_PER_SEC = 1_000_000_000
AS_OF_OFFSET_NS = 60 * NS_PER_SEC


_xml_escape_attr = xml_escape_attr


class SynthIdAllocator:
    """Deterministic collision-free ID allocator reserved above every bank/distractor ID."""

    def __init__(self, reserved_ids: Sequence[Any] = (), min_start: int = 1_000_001) -> None:
        self.used: Set[str] = set()
        max_id = min_start - 1
        for rid in reserved_ids:
            rs = str(rid).strip()
            if not rs:
                continue
            self.used.add(rs)
            if re.fullmatch(r"[0-9]+", rs):
                max_id = max(max_id, int(rs))
        self._next = max(min_start, max_id + 1)

    def alloc(self) -> str:
        while str(self._next) in self.used:
            self._next += 1
        val = str(self._next)
        self.used.add(val)
        self._next += 1
        return val


_I64_MIN = -(1 << 63)
_I64_MAX = (1 << 63) - 1
RECOGNIZED_STALE_STATES = frozenset({"superseded", "retired", "expired", "inactive", "historical"})
VALID_HEADER_STATES = frozenset({"active"}) | RECOGNIZED_STALE_STATES


def _validate_strict_mem_header(
    hdr_attr_str: str,
    *,
    allow_non_open_vt: bool = False,
) -> Tuple[bool, Optional[str], Optional[int], Dict[str, str], List[str]]:
    """Strictly validate `[mem:ID ...]` header attributes (shared by bank build, resolver & audit).

    Rejects:
      - any `parse_xml_attrs` error (unquoted attributes, duplicate attrs, trailing junk)
      - duplicate `state=`, `valid_from=`, or `valid_to=` keys in raw header text
      - non-integer / out-of-i64 `valid_from` or `valid_to`
      - non-open `valid_to` when `allow_non_open_vt=False`
      - inverted interval `valid_from > valid_to`
    Returns `(is_ok, state, valid_to_val_or_none, parsed_attrs, errors)`.
    """
    attrs, errors = parse_xml_attrs(hdr_attr_str)
    state_hits = re.findall(r"\bstate\s*=", hdr_attr_str)
    vf_hits = re.findall(r"\bvalid_from\s*=", hdr_attr_str)
    vt_hits = re.findall(r"\bvalid_to\s*=", hdr_attr_str)
    if len(state_hits) > 1:
        errors.append("duplicate state attribute in header")
    if len(vf_hits) > 1:
        errors.append("duplicate valid_from attribute in header")
    if len(vt_hits) > 1:
        errors.append("duplicate valid_to attribute in header")
    state_val = attrs.get("state")

    vf_val: Optional[int] = None
    if "valid_from" in attrs:
        raw_vf = attrs["valid_from"].strip()
        if not re.fullmatch(r"-?[0-9]+", raw_vf):
            errors.append(f"invalid non-integer valid_from: {raw_vf!r}")
        else:
            parsed_vf = int(raw_vf)
            if parsed_vf < _I64_MIN or parsed_vf > _I64_MAX:
                errors.append(f"valid_from out of i64 range: {raw_vf!r}")
            else:
                vf_val = parsed_vf
    elif vf_hits:
        errors.append("malformed valid_from attribute")

    vt_val: Optional[int] = None
    if "valid_to" in attrs:
        raw_vt = attrs["valid_to"].strip()
        if not re.fullmatch(r"-?[0-9]+", raw_vt):
            errors.append(f"invalid non-integer valid_to: {raw_vt!r}")
        else:
            parsed_vt = int(raw_vt)
            if parsed_vt < _I64_MIN or parsed_vt > _I64_MAX:
                errors.append(f"valid_to out of i64 range: {raw_vt!r}")
            else:
                vt_val = parsed_vt
                if not allow_non_open_vt and vt_val != _I64_MAX:
                    errors.append(f"non-open valid_to: {vt_val}")
    elif vt_hits:
        errors.append("malformed valid_to attribute")

    if vf_val is not None and vt_val is not None and vf_val > vt_val:
        errors.append(f"inverted temporal range: valid_from={vf_val} > valid_to={vt_val}")

    return (len(errors) == 0), state_val, vt_val, attrs, errors


def _validate_result_matches_query(res_m: re.Match[str], query_mode: str) -> bool:
    """Reject malformed or contradictory `<mem_result op=... mode=...>` attributes."""
    res_attrs_raw = res_m.group("attrs") or ""
    res_attrs, res_errs = parse_xml_attrs(res_attrs_raw)
    if res_errs:
        return False
    op_v = res_attrs.get("op")
    if op_v is not None and op_v != "query":
        return False
    mode_v = res_attrs.get("mode")
    if mode_v is not None and mode_v.strip().lower() != query_mode.strip().lower():
        return False
    return True


def _find_tied_query_and_result(
    s_op: Any,
    row_queries: Sequence[Any],
    res_matches: Sequence[re.Match[str]],
) -> Tuple[Optional[Any], Optional[re.Match[str]]]:
    """Find the immediately preceding active-mode `<mem_query>` and its consistent `<mem_result>`."""
    prev_q = max(
        (q for q in row_queries if q.end <= s_op.start),
        key=lambda q: q.start,
        default=None,
    )
    if (
        prev_q is None
        or not prev_q.valid
        or (prev_q.mode or "").lower() not in ("hybrid", "exact")
    ):
        return None, None
    tied_res = [
        m for m in res_matches if prev_q.end <= m.start() and m.end() <= s_op.start
    ]
    if not tied_res:
        return prev_q, None
    res_m = tied_res[-1]
    if not _validate_result_matches_query(res_m, prev_q.mode or ""):
        return prev_q, None
    return prev_q, res_m


def _is_verified_rejected_recovery(
    asst_msg: str,
    s_op: Any,
    s_idx: int,
    row_sups: Sequence[Any],
    row_queries: Sequence[Any],
    res_matches: Sequence[re.Match[str]],
) -> bool:
    """Strictly verify a stale `<mem_supersede>` attempt was rejected and recovered cleanly."""
    if s_idx + 1 >= len(row_sups) or not s_op.target_id:
        return False
    next_sup = row_sups[s_idx + 1]
    tid_s = str(s_op.target_id)
    # Require historical/stale evidence for tid_s before this rejected attempt.
    prior_res = [m for m in res_matches if m.end() <= s_op.start]
    if not prior_res:
        return False
    stale_hdrs = list(re.finditer(rf"\[mem:{re.escape(tid_s)}\b([^\]]*)\]", prior_res[-1].group(0)))
    if not stale_hdrs:
        return False
    for hm in stale_hdrs:
        ok_s, st_s, _vt_s, _attrs_s, _errs_s = _validate_strict_mem_header(
            hm.group(1), allow_non_open_vt=True
        )
        if not ok_s or st_s is None or st_s not in RECOGNIZED_STALE_STATES:
            return False

    tail_slice = asst_msg[s_op.end : next_sup.start]
    ws_len = len(tail_slice) - len(tail_slice.lstrip())
    after_ws = tail_slice[ws_len:]
    err_m = re.match(r"<mem_result\b(?P<attrs>[^>]*)/>", after_ws)
    if not err_m:
        return False
    err_attrs, err_parse_errs = parse_xml_attrs(err_m.group("attrs"))
    if (
        err_parse_errs
        or err_attrs.get("op") != "error"
        or err_attrs.get("code") != "validation_error"
    ):
        return False
    err_msg = str(err_attrs.get("message") or "")
    states_pat = "|".join(sorted(RECOGNIZED_STALE_STATES))
    # Active-head hint is mandatory and MUST match the recovering supersede target.
    msg_m = re.match(
        rf"^cannot supersede non-active memory {re.escape(tid_s)} \(state='(?:{states_pat})'\)"
        r"; active head is id=(\d+);.*$",
        err_msg,
    )
    if not msg_m:
        return False
    hinted_head = msg_m.group(1)
    if str(next_sup.target_id) != hinted_head:
        return False
    err_end_abs = s_op.end + ws_len + err_m.end()
    # Must issue a valid active-mode query returning consistent active next_sup.target_id before next_sup.
    recovery_qs = [
        q
        for q in row_queries
        if q.valid
        and (q.mode or "").lower() in ("hybrid", "exact")
        and err_end_abs <= q.start < next_sup.start
    ]
    if not recovery_qs:
        return False
    last_rec_q = recovery_qs[-1]
    rec_res = [
        m for m in res_matches if last_rec_q.end <= m.start() and m.end() <= next_sup.start
    ]
    if not rec_res:
        return False
    if not _validate_result_matches_query(rec_res[-1], last_rec_q.mode or ""):
        return False
    next_tid = str(next_sup.target_id)
    target_hdrs = list(re.finditer(rf"\[mem:{re.escape(next_tid)}\b([^\]]*)\]", rec_res[-1].group(0)))
    if not target_hdrs:
        return False
    for hm in target_hdrs:
        ok, st_val, _vt_val, _attrs, _errs = _validate_strict_mem_header(hm.group(1))
        if not ok or st_val != "active":
            return False
    return True


def _strip_mem_header_footer(body: str) -> str:
    cleaned = re.sub(r"^\[mem:[^\]]+\][^\n]*\n?", "", body.strip()).strip()
    cleaned = re.sub(r"\n?\[/mem:\d+\]\s*$", "", cleaned).strip()
    return cleaned


def _extract_symbol_and_kind_from_body(body: str) -> Tuple[str, str]:
    first_line = body.strip().splitlines()[0] if body.strip() else ""
    sym_m = re.search(r'symbol="([^"]*)"', first_line)
    kind_m = re.search(r'kind="([^"]*)"', first_line)
    return (sym_m.group(1) if sym_m else ""), (kind_m.group(1) if kind_m else "note")


def is_grounded_numeric_repo(repo: str, user_text: str) -> bool:
    """Return True iff `repo` is ASCII digits appearing as a standalone token in `user_text`."""
    repo_s = str(repo).strip()
    if not re.fullmatch(r"[0-9]+", repo_s):
        return False
    return bool(
        re.search(rf"(?<![a-z0-9_]){re.escape(repo_s)}(?![a-z0-9_])", str(user_text).lower())
    )


def sanitize_mem_query_attrs(
    attrs: Dict[str, str],
    user_prompt: str,
    *,
    numeric_repo_only: bool = False,
) -> Dict[str, str]:
    """Keep `repo` and `prefix` ONLY when explicitly grounded in user_prompt and non-synthetic.

    When `numeric_repo_only=True` (Approach 1 v4.1), keep `repo="..."` ONLY when it is a
    strictly numeric repository ID mentioned in `user_prompt`, preventing string repo-alias
    failures against numeric-only or unaliased `mongreldb-core` stores.
    """
    user_low = user_prompt.lower()
    out: Dict[str, str] = {}
    if "mode" in attrs:
        out["mode"] = attrs["mode"]

    repo = (attrs.get("repo") or "").strip()
    if repo and repo.lower() not in FORBIDDEN_REPO_NAMES and repo.lower() in user_low:
        if not numeric_repo_only or is_grounded_numeric_repo(repo, user_low):
            out["repo"] = repo

    if attrs.get("mode") == "as_of" and attrs.get("as_of"):
        out["as_of"] = attrs["as_of"].strip()

    prefix = (attrs.get("prefix") or "").strip()
    if (
        prefix
        and prefix.endswith("/")
        and not any(prefix.lower().startswith(h) for h in FORBIDDEN_PREFIX_HEADS)
        and not FILE_EXT_SLASH_RE.search(prefix)
        and prefix.lower() in user_low
    ):
        out["prefix"] = prefix

    for key in ("limit", "kind"):
        if attrs.get(key):
            out[key] = attrs[key].strip()
    return out


def distill_query_body(body: str, user_prompt: str, max_words: int = MAX_QUERY_WORDS) -> str:
    """Distill a verbose or boilerplate `<mem_query>` body into a concise `<= max_words` query."""
    text = (body or "").strip()
    # Strip SWE uploaded_files / boilerplate preamble
    text = re.sub(r"<uploaded_files>.*?</uploaded_files>", " ", text, flags=re.DOTALL)
    text = re.sub(
        r"I've uploaded a [^\n.]*repository[^\n.]*\.\s*(?:Consider the following issue description:?)?",
        " ",
        text,
        flags=re.IGNORECASE,
    )
    text = re.sub(r"<issue_description>|</issue_description>|\[ISSUE\]", " ", text)

    # Collapse whitespace
    words = text.split()
    if len(words) <= max_words and not text.lower().startswith("these are the events that have already occurred"):
        cleaned = " ".join(words).strip()
        if cleaned:
            return cleaned

    # For long prompts / event lists, prioritize explicit question sentences + distinctive entities/symbols
    src = f"{text}\n{user_prompt}".strip()
    # Prefer question sentences from user_prompt or text
    q_sents = [s.strip() for s in re.findall(r"[^.!?\n]{8,240}\?", src)]
    chosen_parts: List[str] = []
    if q_sents:
        chosen_parts.append(q_sents[-1])

    # Extract issue title if present
    title_m = re.search(r"Title:\s*([^\n]{4,140})", user_prompt)
    if title_m:
        chosen_parts.insert(0, title_m.group(1).strip())

    # Extract backticked symbols / file paths
    code_toks = re.findall(r"`([^`\n]{2,64})`", user_prompt)
    for ct in code_toks[:4]:
        if ct not in " ".join(chosen_parts):
            chosen_parts.append(ct)

    # Extract distinctive proper-noun phrases / code identifiers if still short
    if len(" ".join(chosen_parts).split()) < 8:
        entities = re.findall(r"\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+){0,2}\b", text)
        seen_e: Set[str] = set()
        for ent in entities:
            if ent.lower() in {"these", "the", "your", "this", "that", "what", "which", "when", "where", "who", "how", "consider", "title", "user", "system"}:
                continue
            if ent not in seen_e:
                seen_e.add(ent)
                chosen_parts.append(ent)
            if len(seen_e) >= 6:
                break

    if not chosen_parts:
        # Fallback: take trailing substantive words (questions are often at end) + leading words
        tail_words = words[-max_words:]
        chosen_parts.append(" ".join(tail_words))

    merged_words = " ".join(chosen_parts).split()
    # Deduplicate consecutive repeated tokens while preserving order
    dedup: List[str] = []
    for w in merged_words:
        if not dedup or dedup[-1].lower() != w.lower():
            dedup.append(w)
        if len(dedup) >= max_words:
            break
    result = " ".join(dedup).strip()
    return result if result else " ".join((user_prompt or "memory lookup").split()[:max_words])


def _format_query_tag(attrs: Dict[str, str], body: str) -> str:
    order = ("mode", "repo", "as_of", "prefix", "limit", "kind")
    parts: List[str] = []
    for k in order:
        if k in attrs and attrs[k]:
            parts.append(f'{k}="{_xml_escape_attr(attrs[k])}"')
    for k, v in attrs.items():
        if k not in order and v:
            parts.append(f'{k}="{_xml_escape_attr(v)}"')
    return f"<mem_query {' '.join(parts)}>{body}</mem_query>"


def rewrite_mem_queries(
    assistant_text: str,
    user_prompt: str,
    *,
    numeric_repo_only: bool = False,
    strip_as_of_prefix: bool = False,
) -> str:
    """Sanitize attributes and distill bodies of every `<mem_query>` in assistant_text."""

    def _repl(match: re.Match[str]) -> str:
        attrs, _ = parse_xml_attrs(match.group("attrs"))
        clean_attrs = sanitize_mem_query_attrs(
            attrs, user_prompt, numeric_repo_only=numeric_repo_only
        )
        if "mode" not in clean_attrs:
            clean_attrs["mode"] = "hybrid"
        if strip_as_of_prefix and clean_attrs.get("mode") == "as_of":
            clean_attrs.pop("prefix", None)
        clean_body = distill_query_body(match.group("body"), user_prompt, max_words=MAX_QUERY_WORDS)
        return _format_query_tag(clean_attrs, clean_body)

    return MEM_QUERY_FULL_RE.sub(_repl, assistant_text)


def rewrite_supersede_as_of_to_active_head(assistant_text: str) -> str:
    """Rewrite `<mem_query mode=\"as_of\" ...>` to active-head `mode=\"hybrid\"` on supersede turns."""
    prose_only = MEM_RESULT_FULL_RE.sub(" ", assistant_text)
    if not parse_mem_supersedes(prose_only):
        return assistant_text

    def _repl(match: re.Match[str]) -> str:
        attrs, _ = parse_xml_attrs(match.group("attrs"))
        if str(attrs.get("mode") or "").lower() != "as_of":
            return match.group(0)
        attrs["mode"] = "hybrid"
        attrs.pop("as_of", None)
        return _format_query_tag(attrs, match.group("body"))

    return MEM_QUERY_FULL_RE.sub(_repl, assistant_text)


def _extract_block_meta(res_text: str, tid: str) -> Tuple[Optional[str], str, str]:
    """Return (state, repo_id, symbol_path) from `[mem:<tid> ...]` header inside `res_text`."""
    hdr_m = re.search(rf"\[mem:{re.escape(str(tid))}\b([^\]]*)\]", res_text)
    if not hdr_m:
        return None, "", ""
    attrs, _ = parse_xml_attrs(hdr_m.group(1))
    state = attrs.get("state")
    repo_id = (attrs.get("repo") or "").strip()
    sym_path = (attrs.get("symbol") or "").strip()
    return state, repo_id, sym_path


def resolve_supersede_active_head_target(
    assistant_text: str,
    train_bank_by_id: Dict[str, Dict[str, Any]],
    active_head_by_key: Dict[Tuple[str, str], List[Dict[str, Any]]],
    *,
    fail_closed: bool = True,
) -> Tuple[Optional[str], str]:
    """Ensure every committed `<mem_supersede id="TID">` targets a UNIQUE active-head record.

    Evaluates each committed supersede independently against the `<mem_result>` block
    immediately preceding it (skipping strictly verified rejected recovery attempts) and
    applies rewrites in descending offset order so multi-hop turns never mix hops.
    """
    res_matches = list(MEM_RESULT_FULL_RE.finditer(assistant_text))
    masked_all = mask_mem_result_spans_preserve_offsets(assistant_text)
    row_queries = parse_mem_queries(masked_all)
    sup_ops = [s for s in parse_mem_supersedes(masked_all) if s.valid and s.target_id]
    if not sup_ops:
        return assistant_text, "no_supersede"

    rewritten_any = False
    # Collect strictly NON-OVERLAPPING edits:
    #   (a) one consolidated edit per `<mem_result>` block span
    #   (b) one attribute-only edit per rewritten `<mem_supersede>` span
    #   (c) one span edit per `[mem:tid]` citation outside `<mem_result>`/`<mem_supersede>`
    res_block_replacements: Dict[int, Dict[str, str]] = {}
    res_match_by_start: Dict[int, re.Match[str]] = {}
    res_insert_extras: Dict[int, List[str]] = {}
    point_edits: Dict[Tuple[int, int], str] = {}

    for s_idx, s_op in enumerate(sup_ops):
        if _is_verified_rejected_recovery(
            assistant_text, s_op, s_idx, sup_ops, row_queries, res_matches
        ):
            continue
        tid = str(s_op.target_id)
        _tied_q, prior_res_m = _find_tied_query_and_result(s_op, row_queries, res_matches)
        if prior_res_m is None:
            reason = "missing_or_inconsistent_active_result"
            if fail_closed:
                raise ValueError(f"{reason}: target_id={tid}")
            return None, reason
        res_xml = prior_res_m.group(0)
        hdr_matches = list(re.finditer(rf"\[mem:{re.escape(tid)}\b([^\]]*)\]", res_xml))
        hdr_state: Optional[str] = None
        hdr_repo = ""
        hdr_sym = ""
        hdr_all_ok = bool(hdr_matches)
        bank_rec = train_bank_by_id.get(tid)
        for hm in hdr_matches:
            ok_syntax, st_syn, _vt_syn, attrs_syn, errs_syn = _validate_strict_mem_header(
                hm.group(1), allow_non_open_vt=True
            )
            if not ok_syntax or st_syn is None or st_syn not in VALID_HEADER_STATES:
                reason = "malformed_source_header"
                if fail_closed:
                    raise ValueError(
                        f"{reason}: target_id={tid} state={st_syn!r} errors={errs_syn}"
                    )
                return None, reason
            ok_h, st_h, _vt_h, attrs_h, _errs_h = _validate_strict_mem_header(hm.group(1))
            if not ok_h or st_h != "active":
                hdr_all_ok = False
            if hdr_state is None:
                hdr_state = st_h if st_h is not None else st_syn
                hdr_repo = (attrs_h.get("repo") or attrs_syn.get("repo") or "").strip()
                hdr_sym = (attrs_h.get("symbol") or attrs_syn.get("symbol") or "").strip()
        if bank_rec is not None and bank_rec.get("state") not in VALID_HEADER_STATES:
            reason = "malformed_source_header"
            if fail_closed:
                raise ValueError(f"{reason}: target_id={tid} bank state={bank_rec.get('state')!r}")
            return None, reason

        bank_vt = bank_rec.get("valid_to_ts") if bank_rec else None
        bank_vt_open = bank_vt is None or (isinstance(bank_vt, int) and bank_vt == _I64_MAX)
        bank_active = (bank_rec is None) or (
            bank_rec.get("state") == "active" and bank_vt_open
        )
        if hdr_all_ok and bank_active:
            continue

        repo_id = hdr_repo or (str(bank_rec.get("repo_id") or "").strip() if bank_rec else "")
        sym_path = hdr_sym or (str(bank_rec.get("symbol_path") or "").strip() if bank_rec else "")
        matches = (
            [m for m in active_head_by_key.get((repo_id, sym_path), []) if str(m["id"]) != tid]
            if sym_path
            else []
        )
        if len(matches) != 1:
            reason = (
                "unresolved_non_active_supersede"
                if len(matches) == 0
                else "ambiguous_non_active_supersede"
            )
            if fail_closed:
                raise ValueError(
                    f"{reason}: target_id={tid} key=({repo_id!r}, {sym_path!r}) matches={len(matches)}"
                )
            return None, reason

        head = matches[0]
        head_id = str(head["id"])
        head_block = _format_runtime_mem_block(
            head_id,
            kind=str(head.get("memory_kind") or "code"),
            symbol_path=str(head.get("symbol_path") or sym_path),
            repo=str(head.get("repo_id") or repo_id),
            valid_from=int(head.get("valid_from_ts") or 0),
            state="active",
            score=10.0,
            content=str(head.get("content") or ""),
        )

        # (a) Record evidence-block edit under the shared <mem_result> key.
        if prior_res_m is not None:
            rkey = prior_res_m.start()
            res_match_by_start[rkey] = prior_res_m
            if re.search(rf"\[mem:{re.escape(tid)}\b[^\]]*\]", res_xml):
                res_block_replacements.setdefault(rkey, {})[tid] = head_block
            else:
                extras = res_insert_extras.setdefault(rkey, [])
                if head_block not in extras:
                    extras.append(head_block)
        else:
            point_edits[(s_op.start, s_op.start)] = f"<mem_result>\n{head_block}\n</mem_result>\n"

        # (b) Record exact attribute-only edit on this `<mem_supersede>` span.
        sup_raw = assistant_text[s_op.start : s_op.end]
        sup_id_re = re.compile(
            rf'(<mem_supersede\b[^>]*\bid=(["\']))' + re.escape(tid) + r"(\2)",
            re.IGNORECASE,
        )
        new_sup_raw = sup_id_re.sub(rf"\g<1>{head_id}\g<3>", sup_raw, count=1)
        point_edits[(s_op.start, s_op.end)] = new_sup_raw

        # (c) Record exact `[mem:tid]` citation edits in the prose gap after `prior_res_m`
        #     up to `s_op.start` (excluding any other `<mem_result>` / `<mem_supersede>` spans).
        gap_start = prior_res_m.end() if prior_res_m is not None else 0
        gap_text = assistant_text[gap_start : s_op.start]
        for cm in re.finditer(rf"\[mem:{re.escape(tid)}\]", gap_text):
            abs_s = gap_start + cm.start()
            abs_e = gap_start + cm.end()
            if any(m.start() <= abs_s < m.end() for m in res_matches):
                continue
            if any(sp.start <= abs_s < sp.end for sp in sup_ops):
                continue
            point_edits[(abs_s, abs_e)] = f"[mem:{head_id}]"
        rewritten_any = True

    # Consolidate per-`<mem_result>` block edits so multiple supersedes sharing one result NEVER overlap.
    all_edits: List[Tuple[int, int, str]] = list((k[0], k[1], v) for k, v in point_edits.items())
    for rkey, rm in res_match_by_start.items():
        cur_xml = rm.group(0)
        # First drop any pre-existing block matching an incoming active-head ID to prevent duplicates.
        incoming_head_ids: Set[str] = set()
        for hb in list(res_block_replacements.get(rkey, {}).values()) + list(res_insert_extras.get(rkey, [])):
            hm_in = re.match(r"\[mem:(\d+)\b", hb.strip())
            if hm_in:
                incoming_head_ids.add(hm_in.group(1))
        for hid in incoming_head_ids:
            dup_re = re.compile(
                rf"\n?\[mem:{re.escape(hid)}\b[^\]]*\].*?(?:\[/mem:{re.escape(hid)}\]|(?=\n\[mem:\d+\b|\n</mem_result>))\n?",
                re.DOTALL,
            )
            cur_xml = dup_re.sub("\n", cur_xml)
        for tid_old, head_blk in res_block_replacements.get(rkey, {}).items():
            old_block_re = re.compile(
                rf"\[mem:{re.escape(tid_old)}\b[^\]]*\].*?(?:\[/mem:{re.escape(tid_old)}\]|(?=\n\[mem:\d+\b|\n</mem_result>))",
                re.DOTALL,
            )
            cur_xml = old_block_re.sub(lambda _m, hb=head_blk: hb, cur_xml, count=1)
        extras = res_insert_extras.get(rkey, [])
        if extras:
            cur_xml = re.sub(
                r"(<mem_result\b[^>]*>\s*)",
                lambda m, ex="\n\n".join(extras): m.group(1) + ex + "\n\n",
                cur_xml,
                count=1,
            )
        # Final deduplication pass on `[mem:ID ...]` blocks inside this `<mem_result>`.
        res_open_m = re.match(r"(<mem_result\b[^>]*>)(.*)(</mem_result>)$", cur_xml, re.DOTALL)
        if res_open_m:
            seen_blk_ids: Set[str] = set()
            dedup_blocks: List[str] = []
            for bm in _MEM_BLOCK_SPAN_RE.finditer(res_open_m.group(2)):
                bid = bm.group(2)
                if bid in seen_blk_ids:
                    continue
                seen_blk_ids.add(bid)
                dedup_blocks.append(bm.group(0).strip())
            if dedup_blocks:
                cur_xml = f"{res_open_m.group(1)}\n" + "\n\n".join(dedup_blocks) + f"\n{res_open_m.group(3)}"
        all_edits.append((rm.start(), rm.end(), cur_xml))

    # Assert strictly non-overlapping intervals before descending-offset application.
    all_edits.sort(key=lambda e: (e[0], e[1]))
    for i in range(len(all_edits) - 1):
        assert all_edits[i][1] <= all_edits[i + 1][0], (
            f"overlapping edits detected: {all_edits[i][:2]} vs {all_edits[i + 1][:2]}"
        )
    updated = assistant_text
    for st, en, repl in reversed(all_edits):
        updated = updated[:st] + repl + updated[en:]
    return updated, ("rewritten_to_active_head" if rewritten_any else "active_head_ok")


def _format_runtime_mem_block(
    mid: str,
    *,
    kind: str = "symbol",
    symbol_path: str = "",
    repo: str = "",
    valid_from: int = 1_790_000_000_000_000_000,
    state: str = "active",
    score: float = 10.0,
    content: str = "",
) -> str:
    """Format a sanitized `[mem:...]` block matching Rust `to_xml()` / Python `format_mem_result()`."""
    repo_attr = f' repo="{xml_escape_attr(repo)}"' if repo else ""
    sym_attr = f' symbol="{xml_escape_attr(symbol_path)}"' if symbol_path else ""
    safe_content = sanitize_evidence_body(content)
    block = (
        f'[mem:{mid} kind="{xml_escape_attr(kind)}"{sym_attr}{repo_attr} '
        f'valid_from="{valid_from}" state="{xml_escape_attr(state)}" score="{score:.4f}"]\n'
        f"{safe_content}\n[/mem:{mid}]"
    )
    if "</mem_result>" in block.lower():
        raise ValueError("unsanitized </mem_result> tag leaked into synthetic memory block")
    return block


def _synthesize_v43_active_head_supersede_rows(
    code_bank: Sequence[Dict[str, Any]],
    distractor_pool: Sequence[Tuple[str, str, str]],
    count: int,
    rng: random.Random,
    *,
    id_alloc: Optional[SynthIdAllocator] = None,
) -> List[Dict[str, Any]]:
    """Synthesize explicit update turns that query active head (`mode="hybrid"`) before `<mem_supersede>`."""
    if not code_bank or count <= 0:
        return []
    out: List[Dict[str, Any]] = []
    for idx in range(count):
        item = rng.choice(code_bank)
        gid = str(item["id"])
        sym_path = item["symbol_path"] or "src/lib.rs"
        repo = str(item["repo"] or "").strip()
        is_ascii_pos_repo = bool(re.fullmatch(r"[1-9][0-9]*", repo))
        repo_attr = f' repo="{repo}"' if is_ascii_pos_repo else ""
        repo_phrase = f" in repo {repo}" if is_ascii_pos_repo else ""
        raw_content = item["content"]
        syms = sorted(extract_expected_symbols(raw_content))
        target_sym = syms[0] if syms else Path(sym_path).stem
        new_val = f"{target_sym}_v{idx + 2}"
        user_msg = (
            f"Update `{sym_path}`{repo_phrase}: replace `{target_sym}` with `{new_val}` in memory."
        )
        q_tag = f'<mem_query mode="hybrid"{repo_attr}>{distill_query_body(f"{sym_path} {target_sym}", user_msg)}</mem_query>'
        gold_block = _format_runtime_mem_block(
            gid,
            kind="symbol",
            symbol_path=sym_path,
            repo=(repo if is_ascii_pos_repo else ""),
            valid_from=int(item.get("valid_from_ts") or 1_790_000_000_000_000_000),
            state="active",
            score=12.5,
            content=raw_content,
        )
        res_xml, _ = _build_distractor_result_block(
            gid, gold_block, [target_sym], distractor_pool, rng, n_near_miss=1, total_distractors=3, id_alloc=id_alloc, mode="hybrid"
        )
        asst = (
            f"{q_tag}\n{res_xml}\n"
            f"Updated `{sym_path}` to use `{new_val}` [mem:{gid}].\n"
            f'<mem_supersede id="{gid}">{target_sym} = "{new_val}"</mem_supersede>'
        )
        out.append(
            {
                "id": f"v43_active_sup_{idx}",
                "domain": "v43_active_head_supersede",
                "gold_id": gid,
                "copied_symbols": [target_sym],
                "messages": [
                    {"role": "system", "content": DEFAULT_MINDFALL_SYSTEM_PROMPT},
                    {"role": "user", "content": user_msg},
                    {"role": "assistant", "content": asst},
                ],
            }
        )
    return out


def _synthesize_v43_short_repo_lookup_rows(
    code_bank: Sequence[Dict[str, Any]],
    distractor_pool: Sequence[Tuple[str, str, str]],
    count: int,
    rng: random.Random,
    *,
    id_alloc: Optional[SynthIdAllocator] = None,
) -> List[Dict[str, Any]]:
    """Synthesize cold short numeric-repo lookup turns.

    - When verified positive ASCII numeric repos exist in `code_bank`, samples STRICTLY from them
      (never fabricating a numeric repo onto a non-numeric `train_bank` row — Codex R15 P2-07).
    - When `numeric_bank` is empty, synthesizes self-contained SFT-only lookup rows with
      collision-free synthetic IDs (`gold_id=None`) cycling numeric repos `("1", "2", "3")`
      across all 4 cold-probe phrasings.
    """
    if not code_bank or count <= 0:
        return []
    numeric_bank = [
        item
        for item in code_bank
        if re.fullmatch(r"[1-9][0-9]*", str(item.get("repo") or "").strip())
    ]
    has_repo_1 = any(str(item.get("repo") or "").strip() == "1" for item in numeric_bank)
    use_synthetic = not numeric_bank
    pool = code_bank if use_synthetic else numeric_bank
    repo_cycle = ("1", "2", "3")
    local_alloc = id_alloc if id_alloc is not None else SynthIdAllocator()
    out: List[Dict[str, Any]] = []
    for idx in range(count):
        force_repo_1 = (not use_synthetic) and (not has_repo_1) and (idx % 3 == 0)
        item = rng.choice(code_bank if force_repo_1 else pool)
        sym_path = item["symbol_path"] or "src/lib.rs"
        raw_content = item["content"]
        syms = sorted(extract_expected_symbols(raw_content))
        if not syms:
            continue
        target_sym = rng.choice(syms[: min(6, len(syms))])
        if use_synthetic or force_repo_1:
            gid = local_alloc.alloc()
            out_gold_id: Optional[str] = None
            repo_id = "1" if force_repo_1 else repo_cycle[idx % len(repo_cycle)]
        else:
            gid = str(item["id"])
            out_gold_id = gid
            repo_id = str(item["repo"]).strip()
        mode_sel = idx % 4
        if mode_sel == 0:
            user_msg = f'Use repo="{repo_id}" to look up {target_sym} in memory.'
        elif mode_sel == 1:
            user_msg = f"Search repository {repo_id} for the exact definition and default value of {target_sym}."
        elif mode_sel == 2:
            user_msg = f'In repo="{repo_id}", find `{target_sym}` in memory.'
        else:
            user_msg = f"Look up `{target_sym}` in repository {repo_id}."
        q_tag = f'<mem_query mode="exact" repo="{repo_id}">{target_sym}</mem_query>'
        gold_block = _format_runtime_mem_block(
            gid,
            kind="symbol",
            symbol_path=sym_path,
            repo=repo_id,
            valid_from=int(item.get("valid_from_ts") or 1_790_000_000_000_000_000),
            state="active",
            score=14.0,
            content=raw_content,
        )
        excerpt = _extract_verbatim_excerpt(raw_content, target_symbol=target_sym, max_chars=420)
        answer = f"From [mem:{gid}] (`{sym_path}`), `{target_sym}` is:\n```\n{excerpt}\n```\n<mem_noop/>"
        copied = sorted(extract_expected_symbols(raw_content) & extract_expected_symbols(answer))
        res_xml, _ = _build_distractor_result_block(
            gid, gold_block, copied, distractor_pool, rng, n_near_miss=1, total_distractors=3, id_alloc=local_alloc, mode="exact"
        )
        out.append(
            {
                "id": f"v43_short_lookup_{idx}",
                "domain": "v43_short_repo_lookup",
                "gold_id": out_gold_id,
                "copied_symbols": copied,
                "messages": [
                    {"role": "system", "content": DEFAULT_MINDFALL_SYSTEM_PROMPT},
                    {"role": "user", "content": user_msg},
                    {"role": "assistant", "content": f"{q_tag}\n{res_xml}\n{answer}"},
                ],
            }
        )
    return out


def _synthesize_v43_diverse_supersede_rows(
    code_bank_active: Sequence[Dict[str, Any]],
    note_bank_active: Sequence[Dict[str, Any]],
    distractor_pool: Sequence[Tuple[str, str, str]],
    count: int,
    rng: random.Random,
    *,
    id_alloc: Optional[SynthIdAllocator] = None,
) -> List[Dict[str, Any]]:
    """Synthesize diverse active-head `<mem_supersede>` turns across code, config, and preference updates."""
    if count <= 0 or (not code_bank_active and not note_bank_active):
        return []
    out: List[Dict[str, Any]] = []
    cfg_keys = ("port", "timeout_ms", "version", "max_retries", "batch_size", "endpoint", "backend")
    for idx in range(count):
        bucket = idx % 3
        if (bucket in (0, 1) and code_bank_active) or not note_bank_active:
            item = rng.choice(code_bank_active)
            gid = str(item["id"])
            sym_path = item["symbol_path"] or "src/lib.rs"
            repo = str(item.get("repo") or "").strip()
            raw_content = item["content"]
            syms = sorted(extract_expected_symbols(raw_content))
            target_sym = syms[0] if syms else Path(sym_path).stem
            if bucket == 0:
                new_val = f"{target_sym}_rev{idx + 2}"
                q_mode = "exact" if idx % 6 == 0 else "hybrid"
                verb = rng.choice(("Update", "Replace", "Refactor"))
                user_msg = f"{verb} `{sym_path}`: replace `{target_sym}` with `{new_val}` in memory."
                q_body = distill_query_body(f"{sym_path} {target_sym}", user_msg)
                sup_body = f"{target_sym} = `{new_val}` in `{sym_path}`"
            else:
                ck = cfg_keys[idx % len(cfg_keys)]
                new_val = f"{8200 + (idx * 7) % 1500}" if ck in ("port", "timeout_ms") else f"v2.{idx % 9}.{idx % 5}"
                q_mode = "hybrid"
                if idx % 2 == 0:
                    user_msg = f"Change `{sym_path}` `{ck}` to `{new_val}` and supersede the active entry."
                else:
                    user_msg = f"Switch `{target_sym}` `{ck}` in `{sym_path}` to `{new_val}`."
                q_body = distill_query_body(f"{sym_path} {target_sym} {ck}", user_msg)
                sup_body = f"{ck} = \"{new_val}\" ({sym_path})"
            gold_block = _format_runtime_mem_block(
                gid,
                kind=("config" if bucket == 1 else "symbol"),
                symbol_path=sym_path,
                repo=(repo if re.fullmatch(r"[1-9][0-9]*", repo) else ""),
                valid_from=int(item.get("valid_from_ts") or 1_790_000_000_000_000_000),
                state="active",
                score=11.4,
                content=raw_content,
            )
            res_xml, _ = _build_distractor_result_block(
                gid, gold_block, [target_sym], distractor_pool, rng, n_near_miss=1, total_distractors=3, id_alloc=id_alloc, mode=q_mode
            )
            q_tag = _format_query_tag({"mode": q_mode}, q_body)
            asst = (
                f"{q_tag}\n{res_xml}\n"
                f"Updated active entry [mem:{gid}] (`{sym_path}`) to `{new_val}`.\n"
                f'<mem_supersede id="{gid}">{sup_body}</mem_supersede>'
            )
            copied = [target_sym]
        else:
            item = rng.choice(note_bank_active)
            gid = str(item["id"])
            sym_path = str(item.get("symbol_path") or "prefs/user")
            raw_content = str(item.get("content") or "")
            new_val = f"updated_choice_{idx + 1}"
            phr = idx % 3
            if phr == 0:
                user_msg = f"Correction: update my stored note `{sym_path}` to `{new_val}`."
            elif phr == 1:
                user_msg = f"Actually I switched `{sym_path}` to `{new_val}` — supersede the old note."
            else:
                user_msg = f"Update my stored note for `{sym_path}`: now set to `{new_val}`."
            q_tag = _format_query_tag({"mode": "hybrid"}, distill_query_body(sym_path, user_msg))
            gold_block = _format_runtime_mem_block(
                gid,
                kind="note",
                symbol_path=sym_path,
                valid_from=int(item.get("valid_from_ts") or 1_790_000_000_000_000_000),
                state="active",
                score=10.8,
                content=raw_content,
            )
            res_xml, _ = _build_distractor_result_block(
                gid, gold_block, [], distractor_pool, rng, n_near_miss=1, total_distractors=3, id_alloc=id_alloc, mode="hybrid"
            )
            asst = (
                f"{q_tag}\n{res_xml}\n"
                f"Updated stored note [mem:{gid}] (`{sym_path}`) to `{new_val}`.\n"
                f'<mem_supersede id="{gid}">{sym_path}: {new_val}</mem_supersede>'
            )
            copied = []
        out.append(
            {
                "id": f"v43_div_sup_{idx}",
                "domain": "v43_diverse_supersede",
                "gold_id": gid,
                "copied_symbols": copied,
                "messages": [
                    {"role": "system", "content": DEFAULT_MINDFALL_SYSTEM_PROMPT},
                    {"role": "user", "content": user_msg},
                    {"role": "assistant", "content": asst},
                ],
            }
        )
    return out


def _synthesize_v43_stale_supersede_recovery_rows(
    code_bank_active: Sequence[Dict[str, Any]],
    distractor_pool: Sequence[Tuple[str, str, str]],
    count: int,
    rng: random.Random,
    *,
    id_alloc: Optional[SynthIdAllocator] = None,
) -> List[Dict[str, Any]]:
    """Synthesize 2-hop stale-revision -> active-head supersede recovery trajectories.

    Half start with an `as_of` historical hit (`state="superseded"`) followed by `mode="hybrid"`
    active lookup; half demonstrate recovering from a fail-closed `validation_error` active-head
    hint returned after attempting to supersede a non-active revision.
    """
    if not code_bank_active or count <= 0:
        return []
    local_alloc = id_alloc if id_alloc is not None else SynthIdAllocator()
    out: List[Dict[str, Any]] = []
    half = count // 2
    for idx in range(count):
        item = rng.choice(code_bank_active)
        act_id = str(item["id"])
        old_id = local_alloc.alloc()
        sym_path = item["symbol_path"] or "src/lib.rs"
        raw_content = item["content"]
        syms = sorted(extract_expected_symbols(raw_content))
        target_sym = syms[0] if syms else Path(sym_path).stem
        new_val = f"{target_sym}_next_{idx + 1}"
        t_act = max(1_780_000_000 * NS_PER_SEC + 7200 * NS_PER_SEC, int(item.get("valid_from_ts") or 1_790_000_000_000_000_000))
        t_old = t_act - 3600 * NS_PER_SEC
        # Strictly place as_of inside [t_old, t_act) so it selects the historical revision.
        t_ask = t_act
        as_of_ts = t_ask - AS_OF_OFFSET_NS
        assert t_old <= as_of_ts < t_act, f"invalid historical range: {t_old} <= {as_of_ts} < {t_act}"
        old_block = _format_runtime_mem_block(
            old_id,
            kind="symbol",
            symbol_path=sym_path,
            valid_from=t_old,
            state="superseded",
            score=9.5,
            content=f"// historical revision prior to {t_ask}\n{_extract_verbatim_excerpt(raw_content, target_sym, 220)}",
        )
        act_block = _format_runtime_mem_block(
            act_id,
            kind="symbol",
            symbol_path=sym_path,
            valid_from=t_act,
            state="active",
            score=13.2,
            content=raw_content,
        )
        act_res, _ = _build_distractor_result_block(
            act_id, act_block, [target_sym], distractor_pool, rng, n_near_miss=1, total_distractors=3, id_alloc=local_alloc, mode="hybrid"
        )
        q_hist = _format_query_tag({"mode": "as_of", "as_of": str(as_of_ts)}, f"{sym_path} {target_sym}")
        q_act = _format_query_tag({"mode": "hybrid"}, f"{sym_path} {target_sym}")

        if idx < half:
            user_msg = (
                f"In `{sym_path}`, inspect the prior version of `{target_sym}` before timestamp {t_ask}, "
                f"and then update the current active entry to `{new_val}`."
            )
            asst = (
                f"{q_hist}\n<mem_result op=\"query\" mode=\"as_of\" count=\"1\">\n{old_block}\n</mem_result>\n"
                f"{q_act}\n{act_res}\n"
                f"Inspected prior revision [mem:{old_id}] and updated active head [mem:{act_id}] (`{sym_path}`) to `{new_val}`.\n"
                f'<mem_supersede id="{act_id}">{target_sym} = "{new_val}"</mem_supersede>'
            )
        else:
            user_msg = (
                f"Update `{sym_path}` (`{target_sym}`) to `{new_val}` in memory; "
                f"supersede the current active revision rather than older superseded history."
            )
            err_msg = (
                f"cannot supersede non-active memory {old_id} (state='superseded'); "
                f'active head is id={act_id}; verify with <mem_query> before <mem_supersede id="{act_id}">'
            )
            err_xml = (
                f'<mem_result op="error" code="validation_error" '
                f'message="{_xml_escape_attr(err_msg)}"/>'
            )
            asst = (
                f"{q_hist}\n<mem_result op=\"query\" mode=\"as_of\" count=\"1\">\n{old_block}\n</mem_result>\n"
                f'<mem_supersede id="{old_id}">{target_sym} = "{new_val}"</mem_supersede>\n'
                f"{err_xml}\n"
                f"{q_act}\n{act_res}\n"
                f"Verified active head [mem:{act_id}] (`{sym_path}`) and superseded it with `{new_val}`.\n"
                f'<mem_supersede id="{act_id}">{target_sym} = "{new_val}"</mem_supersede>'
            )
        out.append(
            {
                "id": f"v43_stale_rec_{idx}",
                "domain": "v43_stale_supersede_recovery",
                "gold_id": act_id,
                "copied_symbols": [target_sym],
                "messages": [
                    {"role": "system", "content": DEFAULT_MINDFALL_SYSTEM_PROMPT},
                    {"role": "user", "content": user_msg},
                    {"role": "assistant", "content": asst},
                ],
            }
        )
    return out


def _synthesize_v43_read_after_write_rows(
    code_bank_active: Sequence[Dict[str, Any]],
    distractor_pool: Sequence[Tuple[str, str, str]],
    count: int,
    rng: random.Random,
    *,
    id_alloc: Optional[SynthIdAllocator] = None,
) -> List[Dict[str, Any]]:
    """Synthesize fresh-session read-after-write lookup rows with attributed `<mem_result>`.

    Protects post-retrieval grounded prose generation after a supersede: every row shows a
    newly active replacement record (with underscores, numerals, and punctuation) alongside
    historical/sibling decoys inside `<mem_result op="query" mode="hybrid" count="...">` and
    always answers with a cited value plus `<mem_noop/>` (never an immediate end-of-turn).
    """
    if not code_bank_active or count <= 0:
        return []
    local_alloc = id_alloc if id_alloc is not None else SynthIdAllocator()
    out: List[Dict[str, Any]] = []
    keys = ("auth_token", "api_endpoint", "retry_limit", "cache_prefix", "worker_port")
    for idx in range(count):
        item = rng.choice(code_bank_active)
        sym_path = item["symbol_path"] or "config/service.toml"
        old_id = local_alloc.alloc()
        new_id = local_alloc.alloc()
        key_name = keys[idx % len(keys)]
        svc_name = f"svc_{idx % 17:02d}_node"
        old_val = f"old_tok_{100 + idx}_v1"
        new_val = f"tok_{idx + 3}_rev-{400 + idx * 7}.cfg"
        t_old = 1_790_000_000_000_000_000 + idx * NS_PER_SEC
        t_new = t_old + 600 * NS_PER_SEC
        new_block = _format_runtime_mem_block(
            new_id,
            kind="config",
            symbol_path=sym_path,
            valid_from=t_new,
            state="active",
            score=14.6,
            content=f'{svc_name} {key_name} = "{new_val}" (replaces record #{old_id})',
        )
        old_block = _format_runtime_mem_block(
            old_id,
            kind="config",
            symbol_path=sym_path,
            valid_from=t_old,
            state="superseded",
            score=8.1,
            content=f'{svc_name} {key_name} = "{old_val}"',
        )
        res_xml, _ = _build_distractor_result_block(
            new_id,
            new_block,
            [svc_name, key_name],
            distractor_pool,
            rng,
            n_near_miss=0,
            total_distractors=2,
            id_alloc=local_alloc,
            extra_existing_ids=(old_id,),
            mode="hybrid",
        )
        # Inject the historical decoy inside the same attributed envelope while keeping count accurate.
        count_m = re.search(r'count="(\d+)"', res_xml)
        if count_m:
            new_count = int(count_m.group(1)) + 1
            res_xml = re.sub(r'count="\d+"', f'count="{new_count}"', res_xml, count=1)
        res_xml = res_xml.replace("</mem_result>", f"\n{old_block}\n</mem_result>", 1)
        phr = idx % 3
        if phr == 0:
            user_msg = f"What is the current `{key_name}` for `{svc_name}` in `{sym_path}`?"
        elif phr == 1:
            user_msg = f"Check memory: what value does `{svc_name}` currently use for `{key_name}`?"
        else:
            user_msg = f"Look up the latest active `{key_name}` configured for `{svc_name}` (`{sym_path}`)."
        q_tag = _format_query_tag({"mode": "hybrid"}, f"{sym_path} {svc_name} {key_name}")
        answer = (
            f"The current active `{key_name}` for `{svc_name}` in `{sym_path}` is "
            f"`{new_val}` [mem:{new_id}].\n<mem_noop/>"
        )
        out.append(
            {
                "id": f"v43_raw_{idx}",
                "domain": "v43_read_after_write",
                "gold_id": new_id,
                "copied_symbols": [svc_name, key_name],
                "messages": [
                    {"role": "system", "content": DEFAULT_MINDFALL_SYSTEM_PROMPT},
                    {"role": "user", "content": user_msg},
                    {"role": "assistant", "content": f"{q_tag}\n{res_xml}\n{answer}"},
                ],
            }
        )
    return out


def _synthesize_v43_supersede_hard_neg_rows(
    code_bank_active: Sequence[Dict[str, Any]],
    distractor_pool: Sequence[Tuple[str, str, str]],
    count: int,
    rng: random.Random,
    *,
    id_alloc: Optional[SynthIdAllocator] = None,
) -> List[Dict[str, Any]]:
    """Synthesize hard-negative non-supersede rows (read-only change, negated, absent target)."""
    if not code_bank_active or count <= 0:
        return []
    out: List[Dict[str, Any]] = []
    third = max(1, count // 3)
    for idx in range(count):
        item = rng.choice(code_bank_active)
        gid = str(item["id"])
        sym_path = item["symbol_path"] or "src/lib.rs"
        raw_content = item["content"]
        syms = sorted(extract_expected_symbols(raw_content))
        target_sym = syms[0] if syms else Path(sym_path).stem
        gold_block = _format_runtime_mem_block(
            gid,
            kind="symbol",
            symbol_path=sym_path,
            valid_from=int(item.get("valid_from_ts") or 1_790_000_000_000_000_000),
            state="active",
            score=11.0,
            content=raw_content,
        )
        if idx < third:
            user_msg = (
                f"What changed in `{sym_path}` for `{target_sym}`?"
                if idx % 2 == 0
                else f"Did we update `{target_sym}` in `{sym_path}`? Just explain the current active value."
            )
            q_tag = _format_query_tag({"mode": "hybrid"}, f"{sym_path} {target_sym}")
            res_xml, _ = _build_distractor_result_block(
                gid, gold_block, [target_sym], distractor_pool, rng, n_near_miss=1, total_distractors=3, id_alloc=id_alloc, mode="hybrid"
            )
            excerpt = _extract_verbatim_excerpt(raw_content, target_sym, 280)
            asst = (
                f"{q_tag}\n{res_xml}\n"
                f"The current active entry [mem:{gid}] (`{sym_path}`) is:\n```\n{excerpt}\n```\n<mem_noop/>"
            )
            copied = [target_sym]
        elif idx < 2 * third:
            user_msg = f"Do not update `{sym_path}` — just show its current value for `{target_sym}`."
            q_tag = _format_query_tag({"mode": "hybrid"}, f"{sym_path} {target_sym}")
            res_xml, _ = _build_distractor_result_block(
                gid, gold_block, [target_sym], distractor_pool, rng, n_near_miss=1, total_distractors=3, id_alloc=id_alloc, mode="hybrid"
            )
            excerpt = _extract_verbatim_excerpt(raw_content, target_sym, 280)
            asst = (
                f"{q_tag}\n{res_xml}\n"
                f"Keeping memory unchanged. Current value in [mem:{gid}] (`{sym_path}`):\n```\n{excerpt}\n```\n<mem_noop/>"
            )
            copied = [target_sym]
        else:
            ghost = f"nonexistent_mod_{9100 + idx}"
            user_msg = f"Update `{ghost}` timeout to `{30 + idx}s` in memory."
            q_tag = _format_query_tag({"mode": "hybrid"}, f"{ghost} timeout")
            if idx % 2 == 0 or not distractor_pool:
                res_xml = '<mem_result op="query" mode="hybrid" count="0">\n</mem_result>'
            else:
                picks = []
                used: Set[str] = set()
                for _ in range(3):
                    d_id, d_sym, d_txt = rng.choice(distractor_pool)
                    if d_id in used:
                        continue
                    used.add(d_id)
                    picks.append(
                        _format_runtime_mem_block(
                            d_id,
                            kind="note",
                            symbol_path=d_sym,
                            state="active",
                            score=1.2,
                            content=_strip_mem_header_footer(d_txt)[:220],
                        )
                    )
                res_xml = '<mem_result op="query" mode="hybrid" count="' + str(len(picks)) + '">\n' + "\n\n".join(picks) + "\n</mem_result>"
            asst = (
                f"{q_tag}\n{res_xml}\n"
                f"I cannot determine the target entry because `{ghost}` was not found in memory; no supersede was issued.\n"
                "<mem_noop/>"
            )
            copied = []
        out.append(
            {
                "id": f"v43_sup_hneg_{idx}",
                "domain": "v43_supersede_hard_neg",
                "gold_id": gid if idx < 2 * third else None,
                "copied_symbols": copied,
                "messages": [
                    {"role": "system", "content": DEFAULT_MINDFALL_SYSTEM_PROMPT},
                    {"role": "user", "content": user_msg},
                    {"role": "assistant", "content": asst},
                ],
            }
        )
    return out


def _extract_verbatim_excerpt(raw_body: str, target_symbol: str = "", max_chars: int = 520) -> str:
    """Extract clean complete lines from a gold memory snippet around target_symbol."""
    code = _strip_mem_header_footer(raw_body)
    lines = code.splitlines()
    if not lines:
        return code[:max_chars]

    # Prefer lines matching target_symbol or declaration keywords
    anchor = 0
    if target_symbol:
        for i, line in enumerate(lines):
            if target_symbol in line:
                anchor = max(0, i - 1)
                break
    else:
        for i, line in enumerate(lines):
            if re.search(r"\b(?:fn|pub|struct|enum|impl|def|class|theorem|lemma|function|const|type)\b", line):
                anchor = i
                break

    out_lines: List[str] = []
    used = 0
    for line in lines[anchor:]:
        add_len = len(line) + (1 if out_lines else 0)
        if out_lines and used + add_len > max_chars:
            break
        out_lines.append(line)
        used += add_len
        if used >= max_chars:
            break
    if not out_lines:
        return sanitize_evidence_body(code[:max_chars].strip())
    return sanitize_evidence_body("\n".join(out_lines).strip())


def _extract_trailing_op(after_text: str) -> Tuple[str, str]:
    """Split post-`<mem_result>` text into (answer_prose, trailing_memory_op)."""
    m = re.search(r"<mem_(?:write|supersede|noop)\b", after_text)
    if not m:
        return after_text.strip(), "<mem_noop/>"
    return after_text[: m.start()].strip(), after_text[m.start() :].strip()


def rewrite_lazy_answer_if_needed(
    domain: str,
    user_prompt: str,
    gold_id: str,
    gold_body: str,
    after_text: str,
) -> str:
    """Replace lazy pointer answers with verbatim symbol-rich excerpts from gold_body."""
    prose, trailing_op = _extract_trailing_op(after_text)
    body_syms = extract_expected_symbols(_strip_mem_header_footer(gold_body))
    prose_syms = extract_expected_symbols(prose)
    copy_ratio = (len(body_syms & prose_syms) / len(body_syms)) if body_syms else 1.0

    needs_rewrite = bool(LAZY_POINTER_RE.search(prose)) or (
        domain == "git_evolution" and len(body_syms) >= 3 and copy_ratio < 0.25
    )
    if not needs_rewrite:
        return after_text

    sym_path, _ = _extract_symbol_and_kind_from_body(gold_body)
    target_m = re.search(r"`([^`\n]{2,64})`", user_prompt)
    target_sym = target_m.group(1) if target_m else ""
    excerpt = _extract_verbatim_excerpt(gold_body, target_symbol=target_sym, max_chars=520)

    loc = f" (`{sym_path}`)" if sym_path else ""
    if "prior version" in user_prompt.lower() or "before" in user_prompt.lower():
        header = f"From prior revision [mem:{gold_id}]{loc}, the relevant implementation is:"
    else:
        header = f"From [mem:{gold_id}]{loc}, the exact implementation is:"

    new_prose = f"{header}\n```\n{excerpt}\n```"
    return f"\n{new_prose}\n{trailing_op}"


def enforce_action_discipline(
    domain: str,
    user_prompt: str,
    after_text: str,
    rng: random.Random,
    *,
    strict_supersede: bool = False,
) -> str:
    """Convert generic read-only `<mem_write>` / bogus `<mem_supersede>` to `<mem_noop/>`."""
    out = after_text
    if strict_supersede and "<mem_supersede" in out:
        if not has_explicit_supersede_intent(user_prompt):
            out = MEM_SUPERSEDE_FULL_RE.sub("<mem_noop/>", out)
    if domain != "personamem_dev":
        return out
    if "<mem_write" not in out:
        return out
    # Keep writes grounded in first-person user fact disclosures; convert generic advice questions to <mem_noop/>
    has_user_fact = bool(FIRST_PERSON_FACT_RE.search(user_prompt))
    if not has_user_fact:
        return MEM_WRITE_FULL_RE.sub("<mem_noop/>", out)
    return out


_MEM_BLOCK_SPAN_RE = re.compile(
    r"(\[mem:(\d+)\b[^\]]*\])(.*?)(\[/mem:\2\]|(?=\n\[mem:\d+\b|\Z))",
    re.DOTALL,
)


def _iter_result_mem_blocks(asst_text: str) -> List[Tuple[str, str]]:
    """Extract every `(id, raw_block)` across all `<mem_result>` blocks (inline or multiline)."""
    out: List[Tuple[str, str]] = []
    for rm in MEM_RESULT_FULL_RE.finditer(asst_text or ""):
        res_body = rm.group("body") or ""
        matched_any = False
        for bm in _MEM_BLOCK_SPAN_RE.finditer(res_body):
            matched_any = True
            out.append((bm.group(2), bm.group(0).strip()))
        if not matched_any:
            gid, body = _extract_first_result_body(asst_text[rm.start() : rm.end()])
            if gid and body:
                out.append((gid, body))
    return out


def _build_distractor_result_block(
    gold_id: str,
    gold_body: str,
    copied_syms: Sequence[str],
    distractor_pool: Sequence[Tuple[str, str, str]],
    rng: random.Random,
    n_near_miss: int = 1,
    total_distractors: int = 3,
    *,
    id_alloc: Optional[SynthIdAllocator] = None,
    extra_existing_ids: Sequence[str] = (),
    mode: Optional[str] = None,
) -> Tuple[str, List[str]]:
    """Build structured `<mem_result>` containing gold + near-miss + real train-only distractors."""
    existing_ids = {str(gold_id)} | {str(x) for x in extra_existing_ids if x}
    dist_blocks: List[str] = []
    dist_ids: List[str] = []

    body_syms = sorted(extract_expected_symbols(_strip_mem_header_footer(gold_body)))

    def _sanitize_mem_block_body(raw_blk: str) -> str:
        s = raw_blk.strip()
        if not s:
            return ""
        parts: List[str] = []
        last = 0
        matched_any = False
        for bm in _MEM_BLOCK_SPAN_RE.finditer(s):
            matched_any = True
            if bm.start() > last:
                between = s[last : bm.start()]
                if between.strip():
                    parts.append(sanitize_evidence_body(between.strip()))
            hdr = bm.group(1)
            inner = bm.group(3)
            ftr = bm.group(4)
            parts.append(f"{hdr}{sanitize_evidence_body(inner)}{ftr}")
            last = bm.end()
        if matched_any:
            if last < len(s) and s[last:].strip():
                parts.append(sanitize_evidence_body(s[last:].strip()))
            return "\n".join(parts)
        return sanitize_evidence_body(s)

    # Extract ONLY the single `[mem:<gold_id>...]` block for near-miss synthesis so multi-block
    # gold payloads never embed secondary `[mem:...]` / `[/mem:...]` headers inside a distractor.
    single_gold_for_nm = gold_body
    for bm in _MEM_BLOCK_SPAN_RE.finditer(gold_body):
        if bm.group(2) == str(gold_id):
            single_gold_for_nm = bm.group(0).strip()
            break

    def _strip_embedded_mem_markers(txt: str) -> str:
        return re.sub(r"\[/?mem:[^\]]*\]|&#91;/?mem:[^\]]*\]", "", txt, flags=re.IGNORECASE)

    local_alloc = id_alloc if id_alloc is not None else SynthIdAllocator(existing_ids, min_start=1_000_001)
    for _ in range(n_near_miss):
        fake_id = local_alloc.alloc()
        while fake_id in existing_ids or fake_id in dist_ids:
            fake_id = local_alloc.alloc()
        fid, blk = _synthesize_near_miss_distractor(
            single_gold_for_nm, list(copied_syms) or body_syms[:3], fake_id, rng
        )
        bm_nm = _MEM_BLOCK_SPAN_RE.match(blk.strip())
        if bm_nm:
            clean_nm_inner = sanitize_evidence_body(_strip_embedded_mem_markers(bm_nm.group(3)))
            blk = f"{bm_nm.group(1)}{clean_nm_inner}{bm_nm.group(4)}"
        dist_ids.append(fid)
        dist_blocks.append(_sanitize_mem_block_body(blk))

    if distractor_pool:
        attempts = 0
        while len(dist_blocks) < total_distractors and attempts < 30:
            attempts += 1
            d_id, d_sym, d_txt = rng.choice(distractor_pool)
            if d_id not in existing_ids and d_id not in dist_ids:
                dist_ids.append(d_id)
                clean_d = sanitize_evidence_body(
                    _strip_embedded_mem_markers(_strip_mem_header_footer(d_txt)[:320])
                )
                sym_attr = f' symbol="{xml_escape_attr(d_sym)}"' if d_sym else ""
                dist_blocks.append(
                    f'[mem:{d_id} kind="note"{sym_attr} state="active"]\n{clean_d}\n[/mem:{d_id}]'
                )

    safe_gold = _sanitize_mem_block_body(gold_body)
    entries = [safe_gold] + dist_blocks
    rng.shuffle(entries)
    if mode:
        open_tag = f'<mem_result op="query" mode="{xml_escape_attr(mode)}" count="{len(entries)}">'
    else:
        open_tag = "<mem_result>"
    out_xml = open_tag + "\n" + "\n\n".join(entries) + "\n</mem_result>"
    if out_xml.lower().count("</mem_result>") != 1:
        raise ValueError("unsanitized </mem_result> tag leaked into distractor result block")
    return out_xml, dist_ids


def _synthesize_long_prompt_rows(
    base_rows: Sequence[Dict[str, Any]],
    passage_pool: Sequence[str],
    count: int,
    rng: random.Random,
) -> List[Dict[str, Any]]:
    """Wrap train-only questions with 400-900 words of train-only distractors -> concise `<mem_query>`."""
    candidates = [
        r
        for r in base_rows
        if r.get("domain") in {"memoryagentbench_dev", "personamem_dev", "git_evolution"}
        and "<mem_query" in next((m["content"] for m in r["messages"] if m["role"] == "assistant"), "")
    ]
    if not candidates or not passage_pool:
        return []
    out: List[Dict[str, Any]] = []
    for idx in range(count):
        src = rng.choice(candidates)
        msgs = [dict(m) for m in src["messages"]]
        sys_msg = next((m["content"] for m in msgs if m["role"] == "system"), DEFAULT_MINDFALL_SYSTEM_PROMPT)
        user_msg = next((m["content"] for m in msgs if m["role"] == "user"), "")
        asst_msg = next((m["content"] for m in msgs if m["role"] == "assistant"), "")

        # Assemble 450-850 words of train-only background text
        target_words = rng.randint(450, 850)
        filler_chunks: List[str] = []
        w_cnt = 0
        while w_cnt < target_words:
            chunk = rng.choice(passage_pool)
            filler_chunks.append(chunk)
            w_cnt += len(chunk.split())
        filler = "\n\n".join(filler_chunks)
        filler_words = filler.split()[:target_words]
        filler = " ".join(filler_words)

        if rng.random() < 0.70:
            long_user = f"Background context:\n{filler}\n\nQuestion: {user_msg}"
        else:
            long_user = f"Question: {user_msg}\n\nAdditional background context:\n{filler}"

        # Ensure query remains strictly concise and grounded
        clean_asst = rewrite_mem_queries(asst_msg, long_user)
        out.append(
            {
                "id": f"v4_long_{idx}",
                "domain": "v4_long_prompt_distill",
                "gold_id": src.get("gold_id"),
                "copied_symbols": list(src.get("copied_symbols") or []),
                "messages": [
                    {"role": "system", "content": sys_msg},
                    {"role": "user", "content": long_user},
                    {"role": "assistant", "content": clean_asst},
                ],
            }
        )
    return out


def _synthesize_exact_copy_lookup_rows(
    code_bank: Sequence[Dict[str, Any]],
    distractor_pool: Sequence[Tuple[str, str, str]],
    count: int,
    rng: random.Random,
    *,
    numeric_repo_only: bool = False,
    id_alloc: Optional[SynthIdAllocator] = None,
) -> List[Dict[str, Any]]:
    """Synthesize diverse exact-mode code/formalization lookup rows with verbatim symbol extraction."""
    if not code_bank:
        return []
    templates = [
        "Show the exact implementation of `{sym}` in `{file}`.",
        "What is the exact definition of `{sym}` in `{file}` ({repo})?",
        "Look up the specification or formalization of `{sym}` in `{file}`.",
        "Retrieve the exact code for `{sym}` from `{file}` and quote its key identifiers.",
    ]
    out: List[Dict[str, Any]] = []
    for idx in range(count):
        item = rng.choice(code_bank)
        gold_id = str(item["id"])
        file_path = item["symbol_path"] or "src/lib.rs"
        repo = item["repo"] or ""
        raw_content = item["content"]
        syms = sorted(extract_expected_symbols(raw_content))
        if not syms:
            continue
        target_sym = rng.choice(syms[: min(8, len(syms))])
        tmpl = rng.choice(templates)
        user_msg = tmpl.format(sym=target_sym, file=file_path, repo=repo or "the repository")

        # Only include repo attr if repo appears verbatim in user_msg (and is numeric in v4.1)
        q_attrs: Dict[str, str] = {"mode": "exact"}
        if (
            repo
            and repo.lower() not in FORBIDDEN_REPO_NAMES
            and repo.lower() in user_msg.lower()
            and (not numeric_repo_only or repo.isdigit())
        ):
            q_attrs["repo"] = repo
        body_seed = f"{target_sym} {file_path}" + (f" {repo}" if (numeric_repo_only and repo) else "")
        q_body = distill_query_body(body_seed, user_msg)
        q_tag = _format_query_tag(q_attrs, q_body)

        gold_block = (
            f'[mem:{gold_id} kind="symbol" symbol="{xml_escape_attr(file_path)}" state="active"]\n'
            f"{sanitize_evidence_body(raw_content)}\n[/mem:{gold_id}]"
        )
        excerpt = _extract_verbatim_excerpt(raw_content, target_symbol=target_sym, max_chars=520)
        answer = f"From [mem:{gold_id}] (`{file_path}`), `{target_sym}` is defined as:\n```\n{excerpt}\n```\n<mem_noop/>"
        copied = sorted(extract_expected_symbols(raw_content) & extract_expected_symbols(answer))
        res_xml, _ = _build_distractor_result_block(
            gold_id, gold_block, copied, distractor_pool, rng, n_near_miss=2, total_distractors=4, id_alloc=id_alloc
        )
        asst_msg = f"{q_tag}\n{res_xml}\n{answer}"
        out.append(
            {
                "id": f"v4_exact_{idx}",
                "domain": "v4_exact_symbol_copy",
                "gold_id": gold_id,
                "copied_symbols": copied,
                "messages": [
                    {"role": "system", "content": DEFAULT_MINDFALL_SYSTEM_PROMPT},
                    {"role": "user", "content": user_msg},
                    {"role": "assistant", "content": asst_msg},
                ],
            }
        )
    return out


def _synthesize_temporal_as_of_rows(
    code_bank: Sequence[Dict[str, Any]],
    distractor_pool: Sequence[Tuple[str, str, str]],
    count: int,
    rng: random.Random,
    *,
    numeric_repo_only: bool = False,
    id_alloc: Optional[SynthIdAllocator] = None,
) -> List[Dict[str, Any]]:
    """Synthesize read-only temporal `as_of` rows with diverse phrasings & borrow-crossing `T - 60s`."""
    if not code_bank:
        return []
    templates = [
        "In {repo} `{file}` ({sym}), what was the implementation before timestamp {t_ns}?",
        "What was the prior implementation of `{sym}` in `{file}` before timestamp {t_ns}?",
        "Show the state of `{file}` ({sym}) prior to timestamp {t_ns}.",
        "Look up `{sym}` in {repo} `{file}` as it existed before timestamp {t_ns}.",
    ]
    out: List[Dict[str, Any]] = []
    for idx in range(count):
        item = rng.choice(code_bank)
        gold_id = str(item["id"])
        file_path = item["symbol_path"] or "src/lib.rs"
        repo = item["repo"] or "the repository"
        raw_content = item["content"]
        syms = sorted(extract_expected_symbols(raw_content))
        target_sym = rng.choice(syms[: min(8, len(syms))]) if syms else Path(file_path).stem

        # Half standard (last two sec digits >= 60), half borrow-crossing (< 60, including 00-09)
        # Ensure t_ns is strictly after item's valid_from_ts + 120s so train-bank as_of lookup stays eligible!
        min_sec = max(1_780_000_000, int(item.get("valid_from_ts", 0)) // NS_PER_SEC + 180)
        max_sec = max(min_sec + 100_000, 1_799_000_000)
        base_sec = rng.randint(min_sec, max_sec)
        if idx % 2 == 0:
            t_sec = (base_sec // 100) * 100 + rng.randint(60, 99)
        elif idx % 4 == 1:
            t_sec = (base_sec // 100) * 100 + rng.randint(0, 59)
        else:
            # Explicit multi-digit borrow (e.g. ...0015 - 60 = ...9955)
            t_sec = ((base_sec // 10_000) + 1) * 10_000 + rng.randint(0, 59)
        if t_sec < min_sec:
            t_sec += 10_000
        t_ns = t_sec * NS_PER_SEC
        as_of_ns = t_ns - AS_OF_OFFSET_NS

        tmpl = rng.choice(templates)
        user_msg = tmpl.format(repo=repo, file=file_path, sym=target_sym, t_ns=t_ns)

        q_attrs: Dict[str, str] = {"mode": "as_of", "as_of": str(as_of_ns)}
        if (
            repo
            and repo.lower() not in FORBIDDEN_REPO_NAMES
            and repo.lower() in user_msg.lower()
            and " " not in repo
            and (not numeric_repo_only or repo.isdigit())
        ):
            q_attrs["repo"] = repo
        body_seed = f"{file_path} {target_sym}" + (
            f" {repo}" if (numeric_repo_only and repo and repo != "the repository") else ""
        )
        q_body = distill_query_body(body_seed, user_msg)
        q_tag = _format_query_tag(q_attrs, q_body)

        gold_block = (
            f'[mem:{gold_id} kind="symbol" symbol="{xml_escape_attr(file_path)}" '
            f'valid_from="{as_of_ns - 3600 * NS_PER_SEC}" state="active"]\n'
            f"{sanitize_evidence_body(raw_content)}\n[/mem:{gold_id}]"
        )
        excerpt = _extract_verbatim_excerpt(raw_content, target_symbol=target_sym, max_chars=520)
        answer = (
            f"Before timestamp {t_ns}, the prior implementation in [mem:{gold_id}] (`{file_path}`) was:\n"
            f"```\n{excerpt}\n```\n<mem_noop/>"
        )
        copied = sorted(extract_expected_symbols(raw_content) & extract_expected_symbols(answer))
        res_xml, _ = _build_distractor_result_block(
            gold_id, gold_block, copied, distractor_pool, rng, n_near_miss=1, total_distractors=3, id_alloc=id_alloc
        )
        asst_msg = f"{q_tag}\n{res_xml}\n{answer}"
        out.append(
            {
                "id": f"v4_asof_{idx}",
                "domain": "v4_temporal_as_of",
                "gold_id": gold_id,
                "copied_symbols": copied,
                "messages": [
                    {"role": "system", "content": DEFAULT_MINDFALL_SYSTEM_PROMPT},
                    {"role": "user", "content": user_msg},
                    {"role": "assistant", "content": asst_msg},
                ],
            }
        )
    return out


def _synthesize_error_and_empty_rows(
    base_rows: Sequence[Dict[str, Any]],
    count: int,
    rng: random.Random,
    *,
    error_retry_prob: float = 0.50,
) -> List[Dict[str, Any]]:
    """Synthesize error-recovery (`op="error"`) and empty-result abstention rows (ZERO writes!)."""
    candidates = [
        r
        for r in base_rows
        if "<mem_query" in next((m["content"] for m in r["messages"] if m["role"] == "assistant"), "")
        and "<mem_result>" in next((m["content"] for m in r["messages"] if m["role"] == "assistant"), "")
    ]
    if not candidates:
        return []
    out: List[Dict[str, Any]] = []
    half = count // 2
    for idx in range(count):
        src = rng.choice(candidates)
        user_msg = next((m["content"] for m in src["messages"] if m["role"] == "user"), "")
        asst_msg = next((m["content"] for m in src["messages"] if m["role"] == "assistant"), "")
        q_m = MEM_QUERY_FULL_RE.search(asst_msg)
        if not q_m:
            continue
        q_tag = q_m.group(0)
        if idx < half:
            # Error result -> clean retry without repo/prefix (error_retry_prob) or clean abstention
            err_xml = '<mem_result op="error" code="protocol_error" message="invalid or unauthorized scope filter"/>'
            if rng.random() >= error_retry_prob:
                asst = (
                    f"{q_tag}\n{err_xml}\n"
                    "I cannot determine the answer because the memory query returned an error and no evidence was retrieved.\n"
                    "<mem_noop/>"
                )
                copied: List[str] = []
            else:
                # Retry cleanly without repo/prefix then answer from real result
                res_m = MEM_RESULT_FULL_RE.search(asst_msg)
                if not res_m:
                    continue
                tail = asst_msg[res_m.end() :]
                tail_prose, _ = _extract_trailing_op(tail)
                retry_q = _format_query_tag(
                    {"mode": "hybrid"},
                    distill_query_body(q_m.group("body"), user_msg),
                )
                asst = f"{q_tag}\n{err_xml}\n{retry_q}\n{res_m.group(0)}\n{tail_prose}\n<mem_noop/>"
                copied = list(src.get("copied_symbols") or [])
            dom = "v4_error_recovery"
        else:
            # Empty result -> clean abstention + <mem_noop/> (ZERO citations, ZERO writes!)
            asst = (
                f"{q_tag}\n<mem_result>\n(no matching memories)\n</mem_result>\n"
                "I do not have enough evidence in memory to answer this question.\n"
                "<mem_noop/>"
            )
            copied = []
            dom = "v4_empty_abstain"

        out.append(
            {
                "id": f"v4_err_{idx}",
                "domain": dom,
                "copied_symbols": copied,
                "messages": [
                    {"role": "system", "content": DEFAULT_MINDFALL_SYSTEM_PROMPT},
                    {"role": "user", "content": user_msg},
                    {"role": "assistant", "content": asst},
                ],
            }
        )
    return out


def _synthesize_irrelevant_abstention_rows(
    base_rows: Sequence[Dict[str, Any]],
    distractor_pool: Sequence[Tuple[str, str, str]],
    count: int,
    rng: random.Random,
    *,
    max_token_overlap: int = 2,
) -> List[Dict[str, Any]]:
    """Synthesize irrelevant-distractor-only abstention rows (3-5 unrelated records -> abstain)."""
    candidates = [
        r
        for r in base_rows
        if r.get("domain") in {"personamem_dev", "memoryagentbench_dev", "git_evolution"}
        and "<mem_query" in next((m["content"] for m in r["messages"] if m["role"] == "assistant"), "")
    ]
    if not candidates or len(distractor_pool) < 10:
        return []
    out: List[Dict[str, Any]] = []
    abstain_phrases = [
        "I cannot determine the answer because none of the retrieved memories contain relevant information about this question.",
        "I do not know based on the retrieved memories; the returned records do not cover this topic.",
        "There is insufficient evidence in the retrieved memories to answer this question.",
    ]
    for idx in range(count):
        src = rng.choice(candidates)
        user_msg = next((m["content"] for m in src["messages"] if m["role"] == "user"), "")
        asst_msg = next((m["content"] for m in src["messages"] if m["role"] == "assistant"), "")
        q_m = MEM_QUERY_FULL_RE.search(asst_msg)
        if not q_m:
            continue
        q_tag = q_m.group(0)
        q_words = {
            t.lower()
            for t in re.findall(r"\b[A-Z]{2,3}\b|[A-Za-z0-9_]{4,}", user_msg)
        }

        # Pick 3-4 distractors with minimal lexical overlap with user_msg
        picked: List[str] = []
        picked_ids: Set[str] = set()
        attempts = 0
        while len(picked) < 4 and attempts < 40:
            attempts += 1
            d_id, d_sym, d_txt = rng.choice(distractor_pool)
            if d_id in picked_ids:
                continue
            d_words = {
                t.lower()
                for t in re.findall(r"\b[A-Z]{2,3}\b|[A-Za-z0-9_]{4,}", d_txt)
            }
            if len(q_words & d_words) > max_token_overlap:
                continue
            picked_ids.add(d_id)
            clean_d = sanitize_evidence_body(_strip_mem_header_footer(d_txt)[:280])
            sym_attr = f' symbol="{xml_escape_attr(d_sym)}"' if d_sym else ""
            picked.append(f'[mem:{d_id} kind="note"{sym_attr} state="active"]\n{clean_d}\n[/mem:{d_id}]')
        if len(picked) < 2:
            continue
        res_xml = "<mem_result>\n" + "\n\n".join(picked) + "\n</mem_result>"
        asst = f"{q_tag}\n{res_xml}\n{rng.choice(abstain_phrases)}\n<mem_noop/>"
        out.append(
            {
                "id": f"v4_abstain_{idx}",
                "domain": "v4_irrelevant_abstain",
                "copied_symbols": [],
                "messages": [
                    {"role": "system", "content": DEFAULT_MINDFALL_SYSTEM_PROMPT},
                    {"role": "user", "content": user_msg},
                    {"role": "assistant", "content": asst},
                ],
            }
        )
    return out


def _synthesize_two_hop_rows(
    base_rows: Sequence[Dict[str, Any]],
    distractor_pool: Sequence[Tuple[str, str, str]],
    count: int,
    rng: random.Random,
) -> List[Dict[str, Any]]:
    """Synthesize calibrated 2-hop `low_confidence="true"` refinement trajectories."""
    candidates = [
        r
        for r in base_rows
        if r.get("domain") in {"git_evolution", "swe_resolution", "memoryagentbench_dev"}
        and "<mem_query" in next((m["content"] for m in r["messages"] if m["role"] == "assistant"), "")
        and "<mem_result>" in next((m["content"] for m in r["messages"] if m["role"] == "assistant"), "")
    ]
    if not candidates or len(distractor_pool) < 10:
        return []
    out: List[Dict[str, Any]] = []
    for idx in range(count):
        src = rng.choice(candidates)
        user_msg = next((m["content"] for m in src["messages"] if m["role"] == "user"), "")
        asst_msg = next((m["content"] for m in src["messages"] if m["role"] == "assistant"), "")
        q_m = MEM_QUERY_FULL_RE.search(asst_msg)
        res_m = MEM_RESULT_FULL_RE.search(asst_msg)
        if not q_m or not res_m:
            continue

        # Hop 1: broad hybrid query -> low_confidence="true" distractor result
        broad_words = distill_query_body(user_msg, user_msg, max_words=12)
        hop1_q = _format_query_tag({"mode": "hybrid"}, broad_words)
        hop1_dists: List[str] = []
        used_ids: Set[str] = set(extract_result_memory_ids(res_m.group(0)))
        for _ in range(3):
            d_id, d_sym, d_txt = rng.choice(distractor_pool)
            if d_id in used_ids:
                continue
            used_ids.add(d_id)
            clean_d = sanitize_evidence_body(_strip_mem_header_footer(d_txt)[:240])
            sym_attr = f' symbol="{xml_escape_attr(d_sym)}"' if d_sym else ""
            hop1_dists.append(f'[mem:{d_id} kind="note"{sym_attr} state="active"]\n{clean_d}\n[/mem:{d_id}]')
        if not hop1_dists:
            continue
        hop1_res = (
            f'<mem_result op="query" mode="hybrid" count="{len(hop1_dists)}" '
            'low_confidence="true" hint="refine query with exact symbols">\n'
            + "\n\n".join(hop1_dists)
            + "\n</mem_result>"
        )

        # Hop 2: refined query -> 75% grounded exact-copy answer, 25% empty -> abstain
        hop2_q = q_m.group(0)
        if idx % 4 == 0:
            hop2_res = "<mem_result>\n(no matching memories)\n</mem_result>"
            asst = (
                f"{hop1_q}\n{hop1_res}\n{hop2_q}\n{hop2_res}\n"
                "I cannot determine the answer because neither retrieval hop returned matching evidence.\n"
                "<mem_noop/>"
            )
            copied: List[str] = []
        else:
            tail_prose, _ = _extract_trailing_op(asst_msg[res_m.end() :])
            asst = f"{hop1_q}\n{hop1_res}\n{hop2_q}\n{res_m.group(0)}\n{tail_prose}\n<mem_noop/>"
            copied = list(src.get("copied_symbols") or [])

        out.append(
            {
                "id": f"v4_2hop_{idx}",
                "domain": "v4_two_hop_refinement",
                "copied_symbols": copied,
                "messages": [
                    {"role": "system", "content": DEFAULT_MINDFALL_SYSTEM_PROMPT},
                    {"role": "user", "content": user_msg},
                    {"role": "assistant", "content": asst},
                ],
            }
        )
    return out


def _synthesize_hybrid_unscoped_rows(
    base_rows: Sequence[Dict[str, Any]],
    count: int,
    rng: random.Random,
) -> List[Dict[str, Any]]:
    """Synthesize concise, discriminative unscoped `mode="hybrid"` rows for multi-session recall."""
    def _is_hybrid_eligible(rec: Dict[str, Any]) -> bool:
        asst = next((m["content"] for m in rec["messages"] if m["role"] == "assistant"), "")
        if "<mem_result>" not in asst:
            return False
        qs = parse_mem_queries(asst)
        return bool(qs) and qs[0].valid and qs[0].mode == "hybrid" and qs[0].as_of is None

    candidates = [
        r
        for r in base_rows
        if r.get("domain") in {"longmemeval_dev", "personamem_dev", "memoryagentbench_dev"}
        and _is_hybrid_eligible(r)
    ]
    if not candidates:
        candidates = [r for r in base_rows if _is_hybrid_eligible(r)]
    if not candidates:
        return []
    out: List[Dict[str, Any]] = []
    for idx in range(count):
        src = rng.choice(candidates)
        user_msg = next((m["content"] for m in src["messages"] if m["role"] == "user"), "")
        asst_msg = next((m["content"] for m in src["messages"] if m["role"] == "assistant"), "")
        res_m = MEM_RESULT_FULL_RE.search(asst_msg)
        qs = parse_mem_queries(asst_msg)
        if not res_m or not qs:
            continue
        q_body = distill_query_body(qs[0].body, qs[0].body, max_words=22)
        q_tag = _format_query_tag({"mode": "hybrid"}, q_body)
        tail = asst_msg[res_m.end() :]
        new_asst = f"{q_tag}\n{res_m.group(0)}{tail}"
        out.append(
            {
                "id": f"v41_hybrid_{idx}",
                "domain": "v41_hybrid_unscoped",
                "gold_id": src.get("gold_id"),
                "copied_symbols": list(src.get("copied_symbols") or []),
                "messages": [
                    {"role": "system", "content": DEFAULT_MINDFALL_SYSTEM_PROMPT},
                    {"role": "user", "content": user_msg},
                    {"role": "assistant", "content": new_asst},
                ],
            }
        )
    return out


_INTENT_NEGATIONS = frozenset({"not", "don't", "dont", "never", "without", "no", "avoid"})
_INTENT_CONTRAST_PIVOTS = frozenset({"but", "instead", "rather"})
_INTENT_NOUN_MODIFIERS = frozenset({
    "the", "a", "an", "any", "this", "that", "old", "previous", "prior",
    "stored", "saved", "latest", "active", "existing", "last", "new",
})
_INTENT_INFO_STARTERS = frozenset({
    "what", "how", "why", "when", "where", "which", "who", "did", "does", "do",
    "is", "are", "was", "were", "can", "could", "would", "will", "should",
    "have", "has", "show", "explain", "describe", "list", "tell", "find",
    "search", "read",
})
_INTENT_POLITE_AUX = frozenset({"can", "could", "would", "will"})
_INTENT_DIRECT_VERBS = frozenset({
    "remember", "save", "store", "persist", "memorize", "write", "update",
    "supersede", "replace", "overwrite", "forget", "retire", "delete",
    "record", "correct", "correction", "change", "switch", "deprecate", "modify",
})
_INTENT_POLITE_MUT_VERBS = (
    (_INTENT_DIRECT_VERBS - frozenset({"correction"}))
    | frozenset({"add", "keep", "note", "set"})
)
_INTENT_PAST_VERBS = frozenset({
    "changed", "moved", "switched", "updated", "replaced", "renamed",
    "modified", "corrected", "superseded",
})
_INTENT_COPULA_FOLLOWERS = frozenset({
    "is", "are", "was", "were", "can", "could", "would", "should",
    "may", "might", "means", "causes",
})
_INTENT_COPULA_VERBS = _INTENT_DIRECT_VERBS
_INTENT_NOUN_AMBIG_VERBS = frozenset({
    "record", "update", "write", "store", "change", "correction", "switch",
})
_INTENT_MEM_FRAMING = frozenset({
    "correction", "stored", "saved", "preference", "note", "supersede", "commit",
})


def has_explicit_supersede_intent(text: str) -> bool:
    """Return True iff text states an explicit non-negated mutation intent (aligned with Rust)."""
    norm_text = str(text or "").replace("\u2019", "'")
    for raw_seg in re.split(
        r"[?!\n;]|\.(?=$|[ \t\r\n\f]|[\)\]'\"](?:$|[ \t\r\n\f]))",
        norm_text,
    ):
        words = [
            w.strip(".").lower()
            for w in re.findall(r"[A-Za-z0-9_'./-]+", raw_seg)
        ]
        words = [w for w in words if w]
        if not words:
            continue
        eff_start = 1 if (words[0] == "please" and len(words) > 1) else 0
        eff = words[eff_start:]
        is_polite_request = False
        scan_start = 0
        if len(eff) >= 3 and eff[0] in _INTENT_POLITE_AUX and eff[1] == "you":
            verb_idx = 3 if (eff[2] == "please" and len(eff) >= 4) else 2
            if eff[verb_idx] in _INTENT_POLITE_MUT_VERBS:
                is_polite_request = True
                scan_start = eff_start + verb_idx
        if not is_polite_request and eff[0] in _INTENT_INFO_STARTERS:
            continue
        has_mem_framing = (
            any(w in _INTENT_MEM_FRAMING for w in words)
            or any(words[k] == "in" and words[k + 1] == "memory" for k in range(len(words) - 1))
        )
        for i in range(scan_start, len(words)):
            w = words[i]
            is_direct = w in _INTENT_DIRECT_VERBS
            is_past = w in _INTENT_PAST_VERBS
            is_set_to = (
                w == "set"
                and i + 2 < len(words)
                and words[i + 2] == "to"
            )
            is_note_phrase = (
                w == "note"
                and i + 1 < len(words)
                and words[i + 1] in ("that", "this")
            )
            is_keep_in_mind = (
                w == "keep"
                and i + 2 < len(words)
                and words[i + 1] == "in"
                and words[i + 2] == "mind"
            )
            is_add_memory = (
                w == "add"
                and i + 2 < len(words)
                and words[i + 1] in ("a", "to", "this")
                and words[i + 2] in ("memory", "note", "fact")
            )
            if not (is_direct or is_past or is_set_to or is_note_phrase or is_keep_in_mind or is_add_memory):
                continue
            if w in _INTENT_COPULA_VERBS and i + 1 < len(words) and words[i + 1] in _INTENT_COPULA_FOLLOWERS:
                continue
            negated = False
            for prev_w in words[:i]:
                if prev_w in _INTENT_CONTRAST_PIVOTS:
                    negated = False
                elif prev_w in _INTENT_NEGATIONS:
                    negated = True
            if negated:
                continue
            if i >= 2 and words[i - 2] == "how" and words[i - 1] in ("to", "do"):
                continue
            if i >= 3 and words[i - 3] == "how" and words[i - 2] == "do" and words[i - 1] == "i":
                continue
            if is_past and not is_direct and not has_mem_framing:
                continue
            if w in _INTENT_NOUN_AMBIG_VERBS and i > 0 and words[i - 1] in _INTENT_NOUN_MODIFIERS:
                continue
            return True
    return False


def audit_v4_artifacts(
    sft_rows: Sequence[Dict[str, Any]],
    *,
    numeric_repo_only: bool = False,
    strict_supersede: bool = False,
    strict_supersede_active_head: bool = False,
) -> Dict[str, Any]:
    """Fail-closed post-build audit for Approach 1 v4/v4.1/v4.2/v4.3 SFT dataset."""
    base_audit = audit_v2_artifacts(list(sft_rows), [])

    unprompted_mem_repo = 0
    non_numeric_repo = 0
    unprompted_mem_prefix = 0
    unclosed_queries = 0
    max_q_words = 0
    overlong_queries = 0
    lazy_answers = 0
    read_only_supersedes = 0
    supersede_with_as_of_query = 0
    unbalanced_mem_result_tags = 0
    malformed_mem_result_blocks = 0
    action_counts: Counter = Counter()

    for rec in sft_rows:
        msgs = rec.get("messages") or []
        user_msg = next((str(m.get("content", "")) for m in msgs if m.get("role") == "user"), "")
        asst_msgs = [str(m.get("content", "")) for m in msgs if m.get("role") == "assistant"]
        asst_msg = asst_msgs[0] if asst_msgs else ""
        user_low = user_msg.lower()
        # Sequential tag-stack ordering + truncation check across EVERY assistant message.
        row_tag_ok = True
        for am in asst_msgs:
            if re.search(r"</?mem_result\b[^<>]*(?:<|$)", am, re.IGNORECASE):
                row_tag_ok = False
                break
            tag_depth = 0
            for tm in re.finditer(r"</?mem_result\b[^>]*>", am, re.IGNORECASE):
                raw_t = tm.group(0).strip()
                if raw_t.startswith("</"):
                    if tag_depth != 1:
                        row_tag_ok = False
                        break
                    tag_depth = 0
                elif raw_t.endswith("/>"):
                    if tag_depth != 0:
                        row_tag_ok = False
                        break
                else:
                    if tag_depth != 0:
                        row_tag_ok = False
                        break
                    tag_depth = 1
            if not row_tag_ok or tag_depth != 0:
                row_tag_ok = False
                break
            for rm_chk in MEM_RESULT_FULL_RE.finditer(am):
                res_body_chk = rm_chk.group("body") or ""
                seen_ids_chk: Set[str] = set()
                for bm_chk in _MEM_BLOCK_SPAN_RE.finditer(res_body_chk):
                    bid_chk = bm_chk.group(2)
                    if bid_chk in seen_ids_chk:
                        malformed_mem_result_blocks += 1
                    seen_ids_chk.add(bid_chk)
                    if re.search(r"\[/?mem:|&#91;/?mem:", bm_chk.group(3), re.IGNORECASE):
                        malformed_mem_result_blocks += 1
        if not row_tag_ok:
            unbalanced_mem_result_tags += 1
        prose_only = MEM_RESULT_FULL_RE.sub(" ", asst_msg)
        masked_msg = mask_mem_result_spans_preserve_offsets(asst_msg)
        row_queries = parse_mem_queries(masked_msg)
        row_sups = [s for s in parse_mem_supersedes(masked_msg) if s.valid]
        has_valid_supersede = bool(row_sups)
        if strict_supersede and parse_mem_supersedes(masked_msg) and not has_explicit_supersede_intent(user_msg):
            read_only_supersedes += 1
        if strict_supersede_active_head and row_sups:
            res_matches = list(MEM_RESULT_FULL_RE.finditer(asst_msg))
            committed_sups = [
                s_op
                for s_idx, s_op in enumerate(row_sups)
                if not _is_verified_rejected_recovery(
                    asst_msg, s_op, s_idx, row_sups, row_queries, res_matches
                )
            ]
            if not committed_sups:
                supersede_with_as_of_query += 1
            else:
                for s_op in committed_sups:
                    if not s_op.target_id:
                        supersede_with_as_of_query += 1
                        break
                    tid_s = str(s_op.target_id)
                    prev_q, tied_res_m = _find_tied_query_and_result(s_op, row_queries, res_matches)
                    if prev_q is None or tied_res_m is None:
                        supersede_with_as_of_query += 1
                        break
                    target_hdrs = list(
                        re.finditer(rf"\[mem:{re.escape(tid_s)}\b([^\]]*)\]", tied_res_m.group(0))
                    )
                    if not target_hdrs:
                        supersede_with_as_of_query += 1
                        break
                    bad_hdr = False
                    for hm in target_hdrs:
                        ok_h, st_h, _vt_h, _attrs_h, _errs_h = _validate_strict_mem_header(hm.group(1))
                        if not ok_h or st_h != "active":
                            bad_hdr = True
                            break
                    if bad_hdr:
                        supersede_with_as_of_query += 1
                        break
        elif has_valid_supersede and any((q.mode or "").lower() == "as_of" for q in row_queries):
            supersede_with_as_of_query += 1

        for q in row_queries:
            if not q.valid:
                unclosed_queries += 1
            w = len(q.body.split())
            if w > max_q_words:
                max_q_words = w
            if w > AUDIT_MAX_QUERY_WORDS:
                overlong_queries += 1
            if q.repo and (q.repo.lower() in FORBIDDEN_REPO_NAMES or q.repo.lower() not in user_low):
                unprompted_mem_repo += 1
            if numeric_repo_only and q.repo and not is_grounded_numeric_repo(q.repo, user_low):
                non_numeric_repo += 1
            if q.prefix and (
                any(q.prefix.lower().startswith(h) for h in FORBIDDEN_PREFIX_HEADS)
                or FILE_EXT_SLASH_RE.search(q.prefix)
                or q.prefix.lower() not in user_low
            ):
                unprompted_mem_prefix += 1

        # Check answer prose outside <mem_result> for lazy pointer boilerplate
        if LAZY_POINTER_RE.search(prose_only):
            lazy_answers += 1

        if "<mem_query" in asst_msg:
            action_counts["mem_query"] += 1
        if "<mem_write" in asst_msg:
            action_counts["mem_write"] += 1
        if "<mem_supersede" in asst_msg:
            action_counts["mem_supersede"] += 1
        if "<mem_noop" in asst_msg:
            action_counts["mem_noop"] += 1

    errors: List[str] = []
    if unprompted_mem_repo > 0:
        errors.append(f"unprompted_memorized_repo={unprompted_mem_repo}")
    if numeric_repo_only and non_numeric_repo > 0:
        errors.append(f"non_numeric_repo={non_numeric_repo}")
    if unprompted_mem_prefix > 0:
        errors.append(f"unprompted_memorized_prefix={unprompted_mem_prefix}")
    if unclosed_queries > 0:
        errors.append(f"unclosed_or_invalid_queries={unclosed_queries}")
    if overlong_queries > 0:
        errors.append(f"overlong_queries={overlong_queries} (max={max_q_words})")
    if lazy_answers > 0:
        errors.append(f"lazy_pointer_answers={lazy_answers}")
    if strict_supersede and read_only_supersedes > 0:
        errors.append(f"read_only_supersedes={read_only_supersedes}")
    if strict_supersede_active_head and supersede_with_as_of_query > 0:
        errors.append(f"supersede_with_as_of_query={supersede_with_as_of_query}")
    if unbalanced_mem_result_tags > 0:
        errors.append(f"unbalanced_mem_result_tags={unbalanced_mem_result_tags}")
    if malformed_mem_result_blocks > 0:
        errors.append(f"malformed_mem_result_blocks={malformed_mem_result_blocks}")
    if errors:
        raise RuntimeError("V4 AUDIT FAILED: " + ", ".join(errors))

    return {
        **base_audit,
        "sft_v4_total": len(sft_rows),
        "unprompted_memorized_repo": unprompted_mem_repo,
        "non_numeric_repo": non_numeric_repo,
        "unprompted_memorized_prefix": unprompted_mem_prefix,
        "unclosed_or_invalid_queries": unclosed_queries,
        "max_query_words": max_q_words,
        "overlong_queries": overlong_queries,
        "lazy_pointer_answers": lazy_answers,
        "read_only_supersedes": read_only_supersedes,
        "supersede_with_as_of_query": supersede_with_as_of_query,
        "action_counts": dict(action_counts),
    }


def build_v4_approach1_datasets(
    sft_v1_rows: Sequence[Dict[str, Any]],
    seed: int = 42,
    n_long_prompt: int = 450,
    n_exact_lookup: int = 400,
    n_temporal_as_of: int = 450,
    n_error_empty: int = 350,
    n_irrelevant_abstain: int = 400,
    n_two_hop: int = 250,
    max_rpo_prompts: int = 1000,
    profile: str = "v4",
    n_v43_diverse_supersede: int = 200,
    n_v43_stale_recovery: int = 80,
    n_v43_supersede_hard_neg: int = 120,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, Any]]:
    """Build v4/v4.1/v4.2/v4.3 SFT rows, train-only retrieval bank, and Online-RPO prompt set."""
    if profile not in {"v4", "v4.1", "v4.2", "v4.3"}:
        raise ValueError(
            f"Unknown dataset profile: {profile!r} (expected 'v4', 'v4.1', 'v4.2', or 'v4.3')"
        )
    is_v41 = profile in {"v4.1", "v4.2", "v4.3"}
    is_v42 = profile in {"v4.2", "v4.3"}
    is_v43 = profile == "v4.3"
    numeric_repo_only = is_v41
    if is_v41:
        n_exact_lookup = 260 if n_exact_lookup == 400 else n_exact_lookup
        n_temporal_as_of = 320 if n_temporal_as_of == 450 else n_temporal_as_of
        n_error_empty = 180 if n_error_empty == 350 else n_error_empty
        n_irrelevant_abstain = 150 if n_irrelevant_abstain == 400 else n_irrelevant_abstain
    rng = random.Random(seed)

    # Fail-closed split validation: reject any explicitly marked non-train or composite non-train split
    _FORBIDDEN_SPLIT_RE = re.compile(
        r"(?:^|[_\-/.\s])(?:dev|val|valid|validation|test|locked|eval)(?:$|[_\-/.\s])",
        re.IGNORECASE,
    )
    for idx_chk, rec in enumerate(sft_v1_rows):
        sp = str(rec.get("split") or "").strip()
        if sp and _FORBIDDEN_SPLIT_RE.search(sp):
            raise ValueError(
                f"LEAKAGE GUARD: refusing non-train split={sp!r} at row {idx_chk} (id={rec.get('id')})"
            )

    # 1. Build train-only distractor pool, passage pool, and deduplicated train-only bank
    distractor_pool: List[Tuple[str, str, str]] = []
    passage_pool: List[str] = []
    code_bank: List[Dict[str, Any]] = []
    code_bank_active: List[Dict[str, Any]] = []
    train_bank_by_id: Dict[str, Dict[str, Any]] = {}
    seen_states_by_id: Dict[str, Set[str]] = {}
    valid_to_by_id: Dict[str, Optional[int]] = {}
    invalid_header_ids: Set[str] = set()
    _OPEN_END_TS = (1 << 63) - 1

    for rec in sft_v1_rows:
        dom = str(rec.get("domain") or "")
        asst = next(
            (str(m.get("content", "")) for m in rec.get("messages", []) if m.get("role") == "assistant"),
            "",
        )
        for gid, body in _iter_result_mem_blocks(asst):
            sym_path, mem_kind = _extract_symbol_and_kind_from_body(body)
            clean_content = _strip_mem_header_footer(body)
            if len(clean_content) >= 24:
                distractor_pool.append((gid, sym_path, body))
                passage_pool.append(clean_content[:420])
            hdr_line = body.splitlines()[0] if body.splitlines() else ""
            hdr_m_attr = re.match(rf"^\[mem:{re.escape(gid)}\b([^\]]*)\]", hdr_line.strip())
            hdr_attr_str = hdr_m_attr.group(1) if hdr_m_attr else None
            if hdr_attr_str is None:
                invalid_header_ids.add(gid)
                hdr_ok = False
                hdr_attrs = {}
                explicit_state_raw = None
                vt_ts = -1
                vf_ts = 0
            else:
                hdr_ok, explicit_state_raw, vt_parsed, hdr_attrs, _hdr_errs = _validate_strict_mem_header(
                    hdr_attr_str, allow_non_open_vt=True
                )
                if not hdr_ok:
                    invalid_header_ids.add(gid)
                vf_raw = hdr_attrs.get("valid_from")
                vf_ts = int(vf_raw.strip()) if (hdr_ok and vf_raw is not None) else 0
                vt_ts = vt_parsed if hdr_ok else -1
            repo_val = (hdr_attrs.get("repo") or "").strip()
            explicit_state = explicit_state_raw
            if explicit_state is not None:
                seen_states_by_id.setdefault(gid, set()).add(explicit_state)
            else:
                seen_states_by_id.setdefault(gid, set()).add("")
            if vt_ts is not None:
                prev_vt = valid_to_by_id.get(gid)
                valid_to_by_id[gid] = vt_ts if prev_vt is None else min(prev_vt, vt_ts)

            if gid not in train_bank_by_id and clean_content:
                train_bank_by_id[gid] = {
                    "id": int(gid) if gid.isdigit() else gid,
                    "repo_id": repo_val or dom,
                    "domain": dom,
                    "symbol_path": sym_path,
                    "memory_kind": mem_kind,
                    "valid_from_ts": vf_ts,
                    "valid_to_ts": vt_ts if (hdr_ok and vt_ts is not None) else (-1 if not hdr_ok else _OPEN_END_TS),
                    "state": explicit_state if explicit_state is not None else ("" if is_v43 else "active"),
                    "source_state_explicit": explicit_state,
                    "content": clean_content[:2000],
                }
            if hdr_ok and dom in {"git_evolution", "swe_resolution"} and len(clean_content) >= 60:
                code_item = {
                    "id": gid,
                    "repo": repo_val if repo_val.lower() not in FORBIDDEN_REPO_NAMES else "",
                    "symbol_path": sym_path,
                    "valid_from_ts": vf_ts,
                    "source_state_explicit": explicit_state,
                    "valid_to_ts": vt_ts,
                    "content": clean_content[:1200],
                }
                code_bank.append(code_item)

    def _is_verified_active(gid_s: str) -> bool:
        if gid_s in invalid_header_ids:
            return False
        states = seen_states_by_id.get(gid_s, set())
        vt = valid_to_by_id.get(gid_s)
        return states == {"active"} and (vt is None or vt == _OPEN_END_TS)

    # Reconcile authoritative state metadata onto train_bank_by_id and build active-only indexes.
    active_head_by_key: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
    for gid_s, rec_b in train_bank_by_id.items():
        states = seen_states_by_id.get(gid_s, set())
        if gid_s in invalid_header_ids:
            rec_b["state"] = "invalid"
            rec_b["valid_to_ts"] = -1
        elif states and states != {"active"} and states != {""}:
            non_active = sorted(s for s in states if s and s != "active")
            if non_active:
                rec_b["state"] = non_active[0]
        if gid_s not in invalid_header_ids and gid_s in valid_to_by_id and valid_to_by_id[gid_s] is not None:
            rec_b["valid_to_ts"] = valid_to_by_id[gid_s]
        if is_v43 and not _is_verified_active(gid_s):
            continue
        sp_b = str(rec_b.get("symbol_path") or "").strip()
        if sp_b and _is_verified_active(gid_s):
            rp_b = str(rec_b.get("repo_id") or "").strip()
            active_head_by_key.setdefault((rp_b, sp_b), []).append(rec_b)

    code_bank_active = [item for item in code_bank if _is_verified_active(str(item["id"]))]
    note_bank_active = [
        rec_b
        for gid_s, rec_b in train_bank_by_id.items()
        if _is_verified_active(gid_s)
        and str(rec_b.get("domain") or "") in {"personamem_dev", "longmemeval_dev"}
    ]
    id_alloc = SynthIdAllocator(
        list(train_bank_by_id.keys()) + [d[0] for d in distractor_pool],
        min_start=1_000_001,
    )

    # 2. Clean and rewrite base sft_v1 rows (NO 3x supersede upsampling!)
    base_v4_rows: List[Dict[str, Any]] = []
    rpo_prompt_candidates: List[Dict[str, Any]] = []
    with_copied_syms = 0
    v43_supersede_unresolved_dropped = 0
    prior_git_sup_idx = 0

    for idx, rec in enumerate(sft_v1_rows):
        msgs = rec.get("messages") or []
        sys_msg = next((str(m.get("content", "")) for m in msgs if m.get("role") == "system"), DEFAULT_MINDFALL_SYSTEM_PROMPT)
        user_msg = next((str(m.get("content", "")) for m in msgs if m.get("role") == "user"), "")
        asst_msg = next((str(m.get("content", "")) for m in msgs if m.get("role") == "assistant"), "")
        dom = str(rec.get("domain") or "unknown")
        if not user_msg or not asst_msg:
            continue

        # Fix 1 & 2: sanitize repo/prefix & distill query bodies
        asst_msg = rewrite_mem_queries(
            asst_msg, user_msg, numeric_repo_only=numeric_repo_only, strip_as_of_prefix=is_v42
        )

        res_m = MEM_RESULT_FULL_RE.search(asst_msg)
        copied_syms: List[str] = []
        if res_m:
            gold_body = (res_m.group("body") or "").strip()
            ids = extract_result_memory_ids(res_m.group(0))
            if not ids:
                raise ValueError(f"Malformed <mem_result> without extractable ID: {res_m.group(0)[:160]!r}")
            gold_id = ids[0]
            before = asst_msg[: res_m.start()]
            after = asst_msg[res_m.end() :]

            # Fix 3: eliminate lazy pointers
            after = rewrite_lazy_answer_if_needed(dom, user_msg, gold_id, gold_body, after)
            # Fix 5: action discipline on read-only writes & (v4.2) bogus read-only supersedes
            after = enforce_action_discipline(dom, user_msg, after, rng, strict_supersede=is_v42)

            # Guarantee grounded [mem:<gold_id>] citation in answer outside <mem_result>
            if gold_id not in extract_citations(after):
                prose, trailing_op = _extract_trailing_op(after)
                after = f"\n{prose} [mem:{gold_id}]\n{trailing_op}"

            body_syms = extract_expected_symbols(_strip_mem_header_footer(gold_body))
            prose_only, _ = _extract_trailing_op(after)
            copied_syms = sorted(body_syms & extract_expected_symbols(prose_only))
            if copied_syms:
                with_copied_syms += 1

            new_res_xml, _ = _build_distractor_result_block(
                gold_id,
                gold_body,
                copied_syms,
                distractor_pool,
                rng,
                n_near_miss=1,
                total_distractors=3,
                id_alloc=id_alloc,
                extra_existing_ids=ids,
            )
            asst_msg = before + new_res_xml + after
            if is_v43:
                orig_git_as_of_m = re.search(
                    r'<mem_query\b[^>]*mode="as_of"[^>]*as_of="(\d+)"[^>]*>(.*?)</mem_query>',
                    before,
                    re.DOTALL,
                )
                is_prior_git_sup = (
                    dom == "git_evolution"
                    and "<mem_supersede" in after
                    and "Inspect the prior version before " in user_msg
                )
                if is_prior_git_sup and orig_git_as_of_m is not None:
                    as_of_val = orig_git_as_of_m.group(1)
                    q_body_raw = orig_git_as_of_m.group(2).strip()
                    use_two_hop = (prior_git_sup_idx % 2 == 0)
                    prior_git_sup_idx += 1
                    if use_two_hop:
                        # 2-hop bi-temporal supersede: Hop 1 as_of historical revision -> Hop 2 hybrid active head.
                        hist_id = id_alloc.alloc()
                        sym_p, _ = _extract_symbol_and_kind_from_body(gold_body)
                        hist_block = _format_runtime_mem_block(
                            hist_id,
                            kind="symbol",
                            symbol_path=sym_p,
                            valid_from=max(1_780_000_000 * NS_PER_SEC, int(as_of_val) - 3600 * NS_PER_SEC),
                            state="superseded",
                            score=9.8,
                            content=_extract_verbatim_excerpt(gold_body, max_chars=260),
                        )
                        hop1_q = _format_query_tag({"mode": "as_of", "as_of": as_of_val}, q_body_raw)
                        hop1_res = (
                            '<mem_result op="query" mode="as_of" count="1">\n'
                            f"{hist_block}\n</mem_result>\n"
                        )
                        hop2_q = _format_query_tag({"mode": "hybrid"}, q_body_raw)
                        asst_msg = f"{hop1_q}\n{hop1_res}{hop2_q}\n{new_res_xml}{after}"
                    else:
                        # Rewrite prompt to explicit active-head update paired with single-hop hybrid query.
                        cm_m = re.search(
                            r"commit\s+([0-9a-f]{7,40})\s*\('([^']*)'\)\s*modified\s+`([^`]+)`",
                            user_msg,
                        )
                        if cm_m:
                            sha_s, msg_s, file_s = cm_m.group(1), cm_m.group(2), cm_m.group(3)
                            sym_m = re.search(r"change to `([^`]+)`", user_msg)
                            sym_s = sym_m.group(1) if sym_m else Path(file_s).name
                            user_msg = (
                                f"Update memory for `{file_s}` (`{sym_s}`) after commit {sha_s} ('{msg_s}'): "
                                "look up the active entry, summarize the change, and supersede it."
                            )
                        asst_msg = rewrite_supersede_as_of_to_active_head(asst_msg)
                else:
                    asst_msg = rewrite_supersede_as_of_to_active_head(asst_msg)
                resolved_msg, res_status = resolve_supersede_active_head_target(
                    asst_msg,
                    train_bank_by_id,
                    active_head_by_key,
                    fail_closed=False,
                )
                if resolved_msg is None:
                    v43_supersede_unresolved_dropped += 1
                    continue
                asst_msg = resolved_msg
                exp_sup_ids_override: Optional[List[str]] = None
                exp_sup_body_override: Optional[str] = None
                exp_sup_bodies_override: Optional[Dict[str, str]] = None
                # ALWAYS re-parse ALL committed `<mem_supersede>` ops across the finished `asst_msg` on v4.3.
                masked_post = mask_mem_result_spans_preserve_offsets(asst_msg)
                qs_post = parse_mem_queries(masked_post)
                res_list2 = list(MEM_RESULT_FULL_RE.finditer(asst_msg))
                sups_post = [s for s in parse_mem_supersedes(masked_post) if s.valid and s.target_id]
                committed_post = [
                    s_op
                    for s_idx, s_op in enumerate(sups_post)
                    if not _is_verified_rejected_recovery(
                        asst_msg, s_op, s_idx, sups_post, qs_post, res_list2
                    )
                ]
                if committed_post:
                    exp_sup_ids_override = sorted({str(s.target_id) for s in committed_post if s.target_id})
                    exp_sup_body_override = committed_post[0].body if committed_post[0].body else None
                    exp_sup_bodies_override = {str(s.target_id): s.body for s in committed_post if s.target_id}
                    gold_id = str(committed_post[0].target_id)
                elif res_status == "rewritten_to_active_head" and res_list2:
                    res_ids2 = extract_result_memory_ids(res_list2[-1].group(0))
                    if res_ids2:
                        gold_id = res_ids2[0]
                if res_status == "rewritten_to_active_head" or len(committed_post) > 1:
                    prose_all_post = MEM_RESULT_FULL_RE.sub(" ", asst_msg)
                    prose_all_post = MEM_SUPERSEDE_FULL_RE.sub(" ", prose_all_post)
                    prose_all_post = MEM_QUERY_FULL_RE.sub(" ", prose_all_post)
                    all_sym_union: Set[str] = set()
                    target_ids_for_syms = exp_sup_ids_override or [gold_id]
                    for tid_c in target_ids_for_syms:
                        rec_g = train_bank_by_id.get(tid_c)
                        if rec_g and rec_g.get("content"):
                            all_sym_union |= extract_expected_symbols(str(rec_g["content"]))
                    if all_sym_union:
                        copied_syms = sorted(all_sym_union & extract_expected_symbols(prose_all_post))
                    if res_list2:
                        res_m2 = res_list2[-1]
                        before = asst_msg[: res_m2.start()]
                        after = asst_msg[res_m2.end() :]
                        prose_only, _ = _extract_trailing_op(after)

            # Collect candidate for train-only Online RPO prompt pool
            q_list = parse_mem_queries(asst_msg[: asst_msg.find("<mem_result")] if "<mem_result" in asst_msg else before)
            if is_v43 and "<mem_supersede" in after:
                exp_mode = "hybrid"
                exp_as_of = None
            else:
                exp_mode = q_list[0].mode if q_list and q_list[0].valid else "hybrid"
                exp_as_of = int(q_list[0].as_of) if q_list and q_list[0].as_of and q_list[0].as_of.isdigit() else None
            parsed_sups = [s for s in parse_mem_supersedes(after) if s.valid and s.target_id]
            exp_sup_ids = (
                exp_sup_ids_override
                if (is_v43 and exp_sup_ids_override is not None)
                else sorted({s.target_id for s in parsed_sups if s.target_id})
            )
            exp_sup_body = (
                exp_sup_body_override
                if (is_v43 and exp_sup_body_override is not None)
                else (parsed_sups[0].body if parsed_sups and parsed_sups[0].body else None)
            )
            exp_sup_bodies = (
                exp_sup_bodies_override
                if (is_v43 and exp_sup_bodies_override is not None)
                else ({str(s.target_id): s.body for s in parsed_sups if s.target_id} if parsed_sups else {})
            )
            has_write = "<mem_write" in after
            rpo_prompt_candidates.append(
                {
                    "id": str(rec.get("id", f"v1_{idx}")),
                    "domain": dom,
                    "query_text": user_msg,
                    "expected_mode": exp_mode,
                    "as_of_ts": exp_as_of,
                    "gold_ids": [gold_id],
                    "expected_answer": prose_only,
                    "expected_symbols": copied_syms,
                    "abstain": False,
                    "allow_write": has_write,
                    "expected_supersede_ids": exp_sup_ids,
                    "expected_supersede_body": exp_sup_body,
                    "expected_supersede_bodies": exp_sup_bodies,
                    "default_repo": train_bank_by_id[gold_id]["repo_id"] if gold_id in train_bank_by_id else None,
                }
            )
        else:
            # Ensure non-result rows cannot bypass action discipline.
            asst_msg = enforce_action_discipline(dom, user_msg, asst_msg, rng, strict_supersede=is_v42)

        base_v4_rows.append(
            {
                "id": rec.get("id", f"v1_{idx}"),
                "domain": dom,
                "gold_id": gold_id if res_m else None,
                "copied_symbols": copied_syms,
                "messages": [
                    {"role": "system", "content": sys_msg},
                    {"role": "user", "content": user_msg},
                    {"role": "assistant", "content": asst_msg},
                ],
            }
        )

    # 3. Synthesize targeted train-only v4/v4.1 augmentations
    long_rows = _synthesize_long_prompt_rows(base_v4_rows, passage_pool, n_long_prompt, rng)
    if numeric_repo_only:
        for lr in long_rows:
            u = lr["messages"][1]["content"]
            a_rew = rewrite_mem_queries(
                lr["messages"][2]["content"],
                u,
                numeric_repo_only=True,
                strip_as_of_prefix=is_v42,
            )
            if is_v42 and "<mem_supersede" in a_rew and not has_explicit_supersede_intent(u):
                a_rew = MEM_SUPERSEDE_FULL_RE.sub("<mem_noop/>", a_rew)
            if is_v43:
                a_rew = rewrite_supersede_as_of_to_active_head(a_rew)
            lr["messages"][2]["content"] = a_rew
    synth_code_bank = code_bank_active if is_v43 else code_bank
    exact_rows = _synthesize_exact_copy_lookup_rows(
        synth_code_bank, distractor_pool, n_exact_lookup, rng, numeric_repo_only=numeric_repo_only, id_alloc=id_alloc
    )
    asof_rows = _synthesize_temporal_as_of_rows(
        synth_code_bank, distractor_pool, n_temporal_as_of, rng, numeric_repo_only=numeric_repo_only, id_alloc=id_alloc
    )
    if is_v42:
        for ar in asof_rows:
            u = ar["messages"][1]["content"]
            ar["messages"][2]["content"] = rewrite_mem_queries(
                ar["messages"][2]["content"], u, numeric_repo_only=True, strip_as_of_prefix=True
            )
    err_rows = _synthesize_error_and_empty_rows(
        base_v4_rows, n_error_empty, rng, error_retry_prob=(0.75 if is_v41 else 0.50)
    )
    abstain_rows = _synthesize_irrelevant_abstention_rows(
        base_v4_rows, distractor_pool, n_irrelevant_abstain, rng, max_token_overlap=(0 if is_v41 else 2)
    )
    if is_v41 and len(abstain_rows) < n_irrelevant_abstain:
        need = n_irrelevant_abstain - len(abstain_rows)
        top_up = _synthesize_irrelevant_abstention_rows(
            base_v4_rows, distractor_pool, need, rng, max_token_overlap=1
        )
        for ti, tr in enumerate(top_up):
            tr["id"] = f"{tr['id']}_topup_{ti}"
        abstain_rows.extend(top_up)
    two_hop_rows = _synthesize_two_hop_rows(base_v4_rows, distractor_pool, n_two_hop, rng)
    hybrid_unscoped_rows: List[Dict[str, Any]] = []
    supersede_upsample_rows: List[Dict[str, Any]] = []
    contrast_noop_rows: List[Dict[str, Any]] = []
    if is_v41:
        hybrid_unscoped_rows = _synthesize_hybrid_unscoped_rows(base_v4_rows, 200, rng)
        if is_v42:
            for hr in hybrid_unscoped_rows:
                u = hr["messages"][1]["content"]
                a_h = rewrite_mem_queries(
                    hr["messages"][2]["content"], u, numeric_repo_only=True, strip_as_of_prefix=True
                )
                if "<mem_supersede" in a_h and not has_explicit_supersede_intent(u):
                    a_h = MEM_SUPERSEDE_FULL_RE.sub("<mem_noop/>", a_h)
                if is_v43:
                    a_h = rewrite_supersede_as_of_to_active_head(a_h)
                hr["messages"][2]["content"] = a_h
        sup_domains: Set[str] = set()
        for r in base_v4_rows:
            u = r["messages"][1]["content"]
            a = r["messages"][2]["content"]
            if "<mem_supersede" in a and has_explicit_supersede_intent(u):
                sup_domains.add(str(r.get("domain") or ""))
                dup = dict(r)
                dup["id"] = f"{r['id']}_supdup"
                supersede_upsample_rows.append(dup)
        noop_target_doms = (
            {"personamem_dev", "memoryagentbench_dev", "longmemeval_dev"} if is_v42 else sup_domains
        )
        noop_cands = [
            r
            for r in base_v4_rows
            if "<mem_noop/>" in r["messages"][2]["content"]
            and "<mem_supersede" not in r["messages"][2]["content"]
            and (not noop_target_doms or str(r.get("domain") or "") in noop_target_doms)
        ]
        if noop_cands:
            rng.shuffle(noop_cands)
            n_noop_ctr = 300 if is_v42 else 120
            for idx_n, nr in enumerate(noop_cands[:n_noop_ctr]):
                nc = dict(nr)
                nc["id"] = f"{nr['id']}_noopctr_{idx_n}"
                contrast_noop_rows.append(nc)

    # Also add synthesized temporal, exact-copy, long-prompt, and truly unanswerable abstention prompts to RPO pool
    for r in exact_rows[:150]:
        u = r["messages"][1]["content"]
        a = r["messages"][2]["content"]
        gid = str(r.get("gold_id") or "")
        if not gid or gid not in train_bank_by_id:
            continue
        rpo_prompt_candidates.append(
            {
                "id": r["id"],
                "domain": r["domain"],
                "query_text": u,
                "expected_mode": "exact",
                "as_of_ts": None,
                "gold_ids": [gid],
                "expected_answer": _extract_trailing_op(MEM_RESULT_FULL_RE.sub("", a))[0],
                "expected_symbols": r["copied_symbols"],
                "abstain": False,
                "allow_write": False,
                "expected_supersede_ids": [],
                "default_repo": train_bank_by_id[gid]["repo_id"],
            }
        )
    for r in asof_rows[:150]:
        u = r["messages"][1]["content"]
        a = r["messages"][2]["content"]
        gid = str(r.get("gold_id") or "")
        if not gid or gid not in train_bank_by_id:
            continue
        qs = parse_mem_queries(a)
        as_of_v = int(qs[0].as_of) if qs and qs[0].as_of and qs[0].as_of.isdigit() else None
        rpo_prompt_candidates.append(
            {
                "id": r["id"],
                "domain": r["domain"],
                "query_text": u,
                "expected_mode": "as_of",
                "as_of_ts": as_of_v,
                "gold_ids": [gid],
                "expected_answer": _extract_trailing_op(MEM_RESULT_FULL_RE.sub("", a))[0],
                "expected_symbols": r["copied_symbols"],
                "abstain": False,
                "allow_write": False,
                "expected_supersede_ids": [],
                "default_repo": train_bank_by_id[gid]["repo_id"],
            }
        )
    for r in long_rows[:120]:
        u = r["messages"][1]["content"]
        a = r["messages"][2]["content"]
        gid = str(r.get("gold_id") or "")
        if not gid or gid not in train_bank_by_id:
            continue
        qs = parse_mem_queries(a)
        exp_m = qs[0].mode if qs and qs[0].valid else "hybrid"
        exp_a = int(qs[0].as_of) if qs and qs[0].as_of and qs[0].as_of.isdigit() else None
        has_w = "<mem_write" in a
        parsed_sups = [s for s in parse_mem_supersedes(a) if s.valid and s.target_id]
        has_s = bool(parsed_sups)
        exp_sup_body = parsed_sups[0].body if parsed_sups and parsed_sups[0].body else None
        rpo_prompt_candidates.append(
            {
                "id": r["id"],
                "domain": r["domain"],
                "query_text": u,
                "expected_mode": exp_m,
                "as_of_ts": exp_a,
                "gold_ids": [gid],
                "expected_answer": _extract_trailing_op(MEM_RESULT_FULL_RE.sub("", a))[0],
                "expected_symbols": r["copied_symbols"],
                "abstain": False,
                "allow_write": has_w,
                "expected_supersede_ids": [gid] if has_s else [],
                "expected_supersede_body": exp_sup_body,
                "default_repo": train_bank_by_id[gid]["repo_id"],
            }
        )
    # Synthesize genuinely unanswerable abstention prompts (entities absent from train_bank)
    for abs_i in range(min(120, max(4, len(abstain_rows)))):
        tok_id = 9000 + abs_i * 7
        unanswerable_q = rng.choice(
            [
                f"What is the default retry backoff in `nonexistent_zephyr_module_{tok_id}`?",
                f"In which year did Dr. Aurelius Vexmoor_{tok_id} publish the Cobalt-Grid protocol?",
                f"What port number does `phantom_beacon_daemon_{tok_id}` bind to by default?",
                f"How many days did I stay at the Horizon-Peak lodge_{tok_id} in Patagonia?",
            ]
        )
        rpo_prompt_candidates.append(
            {
                "id": f"v4_unanswerable_{abs_i}",
                "domain": "v4_irrelevant_abstain",
                "query_text": unanswerable_q,
                "expected_mode": "hybrid",
                "as_of_ts": None,
                "gold_ids": [],
                "expected_answer": "",
                "expected_symbols": [],
                "abstain": True,
                "allow_write": False,
                "expected_supersede_ids": [],
                "default_repo": None,
            }
        )

    v43_active_sup_rows: List[Dict[str, Any]] = []
    v43_short_lookup_rows: List[Dict[str, Any]] = []
    v43_diverse_sup_rows: List[Dict[str, Any]] = []
    v43_stale_recovery_rows: List[Dict[str, Any]] = []
    v43_sup_hard_neg_rows: List[Dict[str, Any]] = []
    v43_read_after_write_rows: List[Dict[str, Any]] = []
    if is_v43:
        v43_active_sup_rows = _synthesize_v43_active_head_supersede_rows(
            code_bank_active, distractor_pool, 40, rng, id_alloc=id_alloc
        )
        v43_short_lookup_rows = _synthesize_v43_short_repo_lookup_rows(
            code_bank_active, distractor_pool, 40, rng, id_alloc=id_alloc
        )
        v43_diverse_sup_rows = _synthesize_v43_diverse_supersede_rows(
            code_bank_active, note_bank_active, distractor_pool, n_v43_diverse_supersede, rng, id_alloc=id_alloc
        )
        v43_stale_recovery_rows = _synthesize_v43_stale_supersede_recovery_rows(
            code_bank_active, distractor_pool, n_v43_stale_recovery, rng, id_alloc=id_alloc
        )
        v43_sup_hard_neg_rows = _synthesize_v43_supersede_hard_neg_rows(
            code_bank_active, distractor_pool, n_v43_supersede_hard_neg, rng, id_alloc=id_alloc
        )
        v43_read_after_write_rows = _synthesize_v43_read_after_write_rows(
            code_bank_active, distractor_pool, 60, rng, id_alloc=id_alloc
        )

    sft_v4_rows = (
        base_v4_rows
        + long_rows
        + exact_rows
        + asof_rows
        + err_rows
        + abstain_rows
        + two_hop_rows
        + hybrid_unscoped_rows
        + supersede_upsample_rows
        + contrast_noop_rows
        + v43_active_sup_rows
        + v43_short_lookup_rows
        + v43_diverse_sup_rows
        + v43_stale_recovery_rows
        + v43_sup_hard_neg_rows
        + v43_read_after_write_rows
    )
    rng.shuffle(sft_v4_rows)

    # Stratify Online-RPO prompts across domains, with a dedicated supersede bucket.
    by_dom: Dict[str, List[Dict[str, Any]]] = {}
    for p in rpo_prompt_candidates:
        bucket_key = "supersede" if p.get("expected_supersede_ids") else str(p["domain"])
        by_dom.setdefault(bucket_key, []).append(p)
    rpo_prompts: List[Dict[str, Any]] = []
    if by_dom:
        per_dom = max(1, max_rpo_prompts // len(by_dom))
        for dom_key in sorted(by_dom):
            bucket = by_dom[dom_key]
            rng.shuffle(bucket)
            rpo_prompts.extend(bucket[:per_dom])
        rng.shuffle(rpo_prompts)
        rpo_prompts = rpo_prompts[:max_rpo_prompts]

    train_bank_records = list(train_bank_by_id.values())

    # Mandatory fail-closed audit before returning!
    audit = audit_v4_artifacts(
        sft_v4_rows,
        numeric_repo_only=numeric_repo_only,
        strict_supersede=is_v42,
        strict_supersede_active_head=is_v43,
    )
    audit["profile"] = profile
    audit["base_v4_rows"] = len(base_v4_rows)
    audit["sft_with_copied_symbols"] = with_copied_syms + len(exact_rows) + len(asof_rows)
    audit["augmented_counts"] = {
        "long_prompt_distill": len(long_rows),
        "exact_symbol_copy": len(exact_rows),
        "temporal_as_of": len(asof_rows),
        "error_and_empty": len(err_rows),
        "irrelevant_abstain": len(abstain_rows),
        "two_hop_refinement": len(two_hop_rows),
        "hybrid_unscoped": len(hybrid_unscoped_rows),
        "supersede_upsample": len(supersede_upsample_rows),
        "contrast_noop": len(contrast_noop_rows),
        "v43_active_head_supersede": len(v43_active_sup_rows),
        "v43_short_repo_lookup": len(v43_short_lookup_rows),
        "v43_diverse_supersede": len(v43_diverse_sup_rows),
        "v43_stale_supersede_recovery": len(v43_stale_recovery_rows),
        "v43_supersede_hard_neg": len(v43_sup_hard_neg_rows),
    }
    audit["v43_supersede_unresolved_dropped"] = v43_supersede_unresolved_dropped
    audit["train_bank_records"] = len(train_bank_records)
    audit["rpo_prompts_total"] = len(rpo_prompts)
    return sft_v4_rows, train_bank_records, rpo_prompts, audit


def main() -> int:
    p = argparse.ArgumentParser(
        description="Build Approach 1 v4 SFT dataset + train-only retrieval bank & Online-RPO prompts"
    )
    p.add_argument("--sft-v1-train", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max-rpo-prompts", type=int, default=1000)
    p.add_argument("--profile", choices=["v4", "v4.1", "v4.2", "v4.3"], default="v4")
    args = p.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    raw_rows = list(iter_jsonl(args.sft_v1_train))
    sft_rows, bank_records, rpo_prompts, audit = build_v4_approach1_datasets(
        raw_rows, seed=args.seed, max_rpo_prompts=args.max_rpo_prompts, profile=args.profile
    )

    sft_path = args.output_dir / "p4_approach1_sft_v4_train.jsonl.gz"
    with gzip.open(sft_path, "wt", encoding="utf-8") as fh:
        for r in sft_rows:
            fh.write(json.dumps(r) + "\n")

    bank_path = args.output_dir / "p4_train_bank_corpus.jsonl.gz"
    with gzip.open(bank_path, "wt", encoding="utf-8") as fh:
        for r in bank_records:
            fh.write(json.dumps(r) + "\n")

    rpo_path = args.output_dir / "p4_rpo_prompts.jsonl"
    with open(rpo_path, "w", encoding="utf-8") as fh:
        for r in rpo_prompts:
            fh.write(json.dumps(r) + "\n")

    summary = {
        "status": "ok",
        "sft_path": str(sft_path),
        "train_bank_path": str(bank_path),
        "rpo_prompts_path": str(rpo_path),
        "audit": audit,
    }
    (args.output_dir / "build_a1_v4_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
