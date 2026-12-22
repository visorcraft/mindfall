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
        parse_mem_queries,
        parse_mem_supersedes,
        parse_xml_attrs,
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
        parse_mem_queries,
        parse_mem_supersedes,
        parse_xml_attrs,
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


def _xml_escape_attr(val: str) -> str:
    return val.replace("&", "&amp;").replace('"', "&quot;").replace("<", "&lt;").replace(">", "&gt;")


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
    """Ensure every `<mem_supersede id="TID">` targets a UNIQUE active-head record.

    - If `TID` already has `state="active"` in `<mem_result>` (and is active in `train_bank_by_id`
      when present), leaves it unchanged.
    - Otherwise looks up `(repo_id, symbol_path)` in `active_head_by_key`. When uniquely
      resolved to `head_id`, rewrites `<mem_supersede>`, updates/inserts the `[mem:head_id ... state="active"]`
      block in `<mem_result>`, and updates `[mem:TID]` references in post-result prose.
    - When 0 or >1 active heads match, fails closed (raises `ValueError` or returns `(None, reason)`).
    """
    res_m = MEM_RESULT_FULL_RE.search(assistant_text)
    before = assistant_text[: res_m.start()] if res_m else ""
    res_xml = res_m.group(0) if res_m else ""
    after = assistant_text[res_m.end() :] if res_m else assistant_text
    sup_ops = [s for s in parse_mem_supersedes(before + "\n" + after) if s.valid and s.target_id]
    if not sup_ops:
        return assistant_text, "no_supersede"

    rewritten_any = False
    _I64_MIN = -(1 << 63)
    _I64_MAX = (1 << 63) - 1

    def _parse_strict_valid_to_from_header(hdr_text: str) -> Tuple[bool, Optional[int]]:
        """Return (is_valid, value_or_none). Rejects unquoted, duplicate, non-int, or i64-overflow values."""
        raw_hits = re.findall(r'\bvalid_to\s*=', hdr_text)
        if not raw_hits:
            return True, None
        quoted_hits = re.findall(r'\bvalid_to="([^"]*)"', hdr_text)
        if len(raw_hits) != 1 or len(quoted_hits) != 1:
            return False, -1
        val = quoted_hits[0]
        if not re.fullmatch(r"-?[0-9]+", val):
            return False, -1
        parsed = int(val)
        if parsed < _I64_MIN or parsed > _I64_MAX:
            return False, -1
        return True, parsed

    for s_op in sup_ops:
        tid = str(s_op.target_id)
        hdr_state, hdr_repo, hdr_sym = _extract_block_meta(res_xml, tid)
        hdr_m_vt = re.search(rf"\[mem:{re.escape(tid)}\b([^\]]*)\]", res_xml)
        hdr_vt_ok, hdr_vt_val = (
            _parse_strict_valid_to_from_header(hdr_m_vt.group(1))
            if hdr_m_vt
            else (True, None)
        )
        hdr_vt_expired = (not hdr_vt_ok) or (hdr_vt_val is not None and hdr_vt_val < _I64_MAX)
        bank_rec = train_bank_by_id.get(tid)
        bank_vt = bank_rec.get("valid_to_ts") if bank_rec else None
        bank_vt_open = bank_vt is None or (isinstance(bank_vt, int) and bank_vt == _I64_MAX)
        bank_active = (bank_rec is None) or (
            str(bank_rec.get("state") or "").lower() == "active" and bank_vt_open
        )
        hdr_active = (
            (hdr_state is not None)
            and (hdr_state.strip().lower() == "active")
            and (not hdr_vt_expired)
        )
        if hdr_active and bank_active:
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
        head_kind = str(head.get("memory_kind") or "code")
        head_repo = str(head.get("repo_id") or repo_id)
        head_sym = str(head.get("symbol_path") or sym_path)
        head_vf = int(head.get("valid_from_ts") or 0)
        head_content = str(head.get("content") or "")
        repo_attr = f' repo="{_xml_escape_attr(head_repo)}"' if head_repo else ""
        sym_attr = f' symbol="{_xml_escape_attr(head_sym)}"' if head_sym else ""
        vf_attr = f' valid_from="{head_vf}"' if head_vf > 0 else ""
        head_block = (
            f'[mem:{head_id} kind="{_xml_escape_attr(head_kind)}"{repo_attr}{sym_attr}{vf_attr} state="active"]\n'
            f"{head_content}\n[/mem:{head_id}]"
        )

        # Rewrite <mem_supersede id="tid"> -> id="head_id" in post-result prose
        sup_id_re = re.compile(
            rf'(<mem_supersede\b[^>]*\bid=(["\']))' + re.escape(tid) + r'(\2)',
            re.IGNORECASE,
        )
        after = sup_id_re.sub(rf"\g<1>{head_id}\g<3>", after)
        # Update [mem:tid] citations in post-result prose
        after = re.sub(rf"\[mem:{re.escape(tid)}\]", f"[mem:{head_id}]", after)

        # Replace existing [mem:tid ...] block in <mem_result> or prepend active head block
        old_block_re = re.compile(
            rf"\[mem:{re.escape(tid)}\b[^\]]*\].*?(?:\[/mem:{re.escape(tid)}\]|(?=\n\[mem:\d+\b|\n</mem_result>))",
            re.DOTALL,
        )
        if res_xml and old_block_re.search(res_xml):
            res_xml = old_block_re.sub(lambda _: head_block, res_xml, count=1)
        elif res_xml:
            res_xml = re.sub(
                r"(<mem_result\b[^>]*>\s*)",
                lambda m: m.group(1) + head_block + "\n\n",
                res_xml,
                count=1,
            )
        else:
            res_xml = f"<mem_result>\n{head_block}\n</mem_result>\n"
        rewritten_any = True

    updated = before + res_xml + after
    return updated, ("rewritten_to_active_head" if rewritten_any else "active_head_ok")


def _synthesize_v43_active_head_supersede_rows(
    code_bank: Sequence[Dict[str, Any]],
    distractor_pool: Sequence[Tuple[str, str, str]],
    count: int,
    rng: random.Random,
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
        gold_block = (
            f'[mem:{gid} kind="symbol"{repo_attr} symbol="{_xml_escape_attr(sym_path)}" state="active"]\n'
            f"{raw_content}\n[/mem:{gid}]"
        )
        res_xml, _ = _build_distractor_result_block(
            gid, gold_block, [target_sym], distractor_pool, rng, n_near_miss=1, total_distractors=3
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
) -> List[Dict[str, Any]]:
    """Synthesize cold short numeric-repo lookup turns (ONLY from verified positive ASCII numeric repos)."""
    if not code_bank or count <= 0:
        return []
    numeric_bank = [
        item
        for item in code_bank
        if re.fullmatch(r"[1-9][0-9]*", str(item.get("repo") or "").strip())
    ]
    if not numeric_bank:
        return []
    out: List[Dict[str, Any]] = []
    for idx in range(count):
        item = rng.choice(numeric_bank)
        gid = str(item["id"])
        sym_path = item["symbol_path"] or "src/lib.rs"
        raw_content = item["content"]
        syms = sorted(extract_expected_symbols(raw_content))
        if not syms:
            continue
        target_sym = rng.choice(syms[: min(6, len(syms))])
        repo_id = str(item["repo"]).strip()
        if idx % 2 == 0:
            user_msg = f'Use repo="{repo_id}" to look up {target_sym} in memory.'
        else:
            user_msg = f'In repo="{repo_id}", find `{target_sym}` in memory.'
        q_tag = f'<mem_query mode="exact" repo="{repo_id}">{target_sym}</mem_query>'
        gold_block = (
            f'[mem:{gid} kind="symbol" repo="{repo_id}" symbol="{_xml_escape_attr(sym_path)}" state="active"]\n'
            f"{raw_content}\n[/mem:{gid}]"
        )
        excerpt = _extract_verbatim_excerpt(raw_content, target_symbol=target_sym, max_chars=420)
        answer = f"From [mem:{gid}] (`{sym_path}`), `{target_sym}` is:\n```\n{excerpt}\n```\n<mem_noop/>"
        copied = sorted(extract_expected_symbols(raw_content) & extract_expected_symbols(answer))
        res_xml, _ = _build_distractor_result_block(
            gid, gold_block, copied, distractor_pool, rng, n_near_miss=1, total_distractors=3
        )
        out.append(
            {
                "id": f"v43_short_lookup_{idx}",
                "domain": "v43_short_repo_lookup",
                "gold_id": gid,
                "copied_symbols": copied,
                "messages": [
                    {"role": "system", "content": DEFAULT_MINDFALL_SYSTEM_PROMPT},
                    {"role": "user", "content": user_msg},
                    {"role": "assistant", "content": f"{q_tag}\n{res_xml}\n{answer}"},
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
        return code[:max_chars].strip()
    return "\n".join(out_lines).strip()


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


def _build_distractor_result_block(
    gold_id: str,
    gold_body: str,
    copied_syms: Sequence[str],
    distractor_pool: Sequence[Tuple[str, str, str]],
    rng: random.Random,
    n_near_miss: int = 1,
    total_distractors: int = 3,
) -> Tuple[str, List[str]]:
    """Build structured `<mem_result>` containing gold + near-miss + real train-only distractors."""
    existing_ids = {gold_id}
    dist_blocks: List[str] = []
    dist_ids: List[str] = []

    body_syms = sorted(extract_expected_symbols(_strip_mem_header_footer(gold_body)))
    for _ in range(n_near_miss):
        fake_id = str(rng.randint(700_000, 989_999))
        while fake_id in existing_ids or fake_id in dist_ids:
            fake_id = str(rng.randint(700_000, 989_999))
        fid, blk = _synthesize_near_miss_distractor(
            gold_body, list(copied_syms) or body_syms[:3], fake_id, rng
        )
        dist_ids.append(fid)
        dist_blocks.append(blk)

    if distractor_pool:
        attempts = 0
        while len(dist_blocks) < total_distractors and attempts < 30:
            attempts += 1
            d_id, d_sym, d_txt = rng.choice(distractor_pool)
            if d_id not in existing_ids and d_id not in dist_ids:
                dist_ids.append(d_id)
                clean_d = _strip_mem_header_footer(d_txt)[:320]
                sym_attr = f' symbol="{_xml_escape_attr(d_sym)}"' if d_sym else ""
                dist_blocks.append(
                    f'[mem:{d_id} kind="note"{sym_attr} state="active"]\n{clean_d}\n[/mem:{d_id}]'
                )

    entries = [gold_body.strip()] + dist_blocks
    rng.shuffle(entries)
    return "<mem_result>\n" + "\n\n".join(entries) + "\n</mem_result>", dist_ids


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
            f'[mem:{gold_id} kind="symbol" symbol="{_xml_escape_attr(file_path)}" state="active"]\n'
            f"{raw_content}\n[/mem:{gold_id}]"
        )
        excerpt = _extract_verbatim_excerpt(raw_content, target_symbol=target_sym, max_chars=520)
        answer = f"From [mem:{gold_id}] (`{file_path}`), `{target_sym}` is defined as:\n```\n{excerpt}\n```\n<mem_noop/>"
        copied = sorted(extract_expected_symbols(raw_content) & extract_expected_symbols(answer))
        res_xml, _ = _build_distractor_result_block(
            gold_id, gold_block, copied, distractor_pool, rng, n_near_miss=2, total_distractors=4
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
            f'[mem:{gold_id} kind="symbol" symbol="{_xml_escape_attr(file_path)}" '
            f'valid_from="{as_of_ns - 3600 * NS_PER_SEC}" state="active"]\n'
            f"{raw_content}\n[/mem:{gold_id}]"
        )
        excerpt = _extract_verbatim_excerpt(raw_content, target_symbol=target_sym, max_chars=520)
        answer = (
            f"Before timestamp {t_ns}, the prior implementation in [mem:{gold_id}] (`{file_path}`) was:\n"
            f"```\n{excerpt}\n```\n<mem_noop/>"
        )
        copied = sorted(extract_expected_symbols(raw_content) & extract_expected_symbols(answer))
        res_xml, _ = _build_distractor_result_block(
            gold_id, gold_block, copied, distractor_pool, rng, n_near_miss=1, total_distractors=3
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
            clean_d = _strip_mem_header_footer(d_txt)[:280]
            sym_attr = f' symbol="{_xml_escape_attr(d_sym)}"' if d_sym else ""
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
            clean_d = _strip_mem_header_footer(d_txt)[:240]
            sym_attr = f' symbol="{_xml_escape_attr(d_sym)}"' if d_sym else ""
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


_READ_ONLY_Q_PREFIX_RE = re.compile(
    r"^\s*(?:what|how|why|when|where|which|who|show|describe|explain|"
    r"tell\s+me|list|can\s+you|could\s+you|would\s+you|will\s+you|"
    r"please\s+(?:explain|describe|show|tell)|"
    r"is|are|was|were|does|did|do\s+you|have\s+you|has)\b",
    re.IGNORECASE,
)

_NEGATED_MUTATION_RE = re.compile(
    r"\b(?:do\s+not|don't|never|avoid|without)\s+"
    r"(?:(?:ever|just|actually|simply)\s+)*"
    r"(?:update|updated|replace|change|correct|supersede|modify|overwrite|edit|write|store|save)\b",
    re.IGNORECASE,
)

EXPLICIT_SUPERSEDE_INTENT_RE = re.compile(
    r"\b(?:update|updated|replace|replaced|change|changed|correct|corrected|"
    r"supersede|superseded|modified|modify|commit|moved\s+to|switched\s+to|renamed|overwrite|deprecate|"
    r"no\s+longer|actually\s+it'?s|i\s+now\s+(?:use|prefer|run|live|work)|"
    r"now\s+(?:is|uses|runs|lives|prefers)|set\s+\S+\s+to)\b",
    re.IGNORECASE,
)


def has_explicit_supersede_intent(text: str) -> bool:
    """Return True iff text states an explicit non-negated mutation intent (excluding questions)."""
    if _READ_ONLY_Q_PREFIX_RE.match(text) or _NEGATED_MUTATION_RE.search(text):
        return False
    return bool(EXPLICIT_SUPERSEDE_INTENT_RE.search(text))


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
    action_counts: Counter = Counter()

    for rec in sft_rows:
        msgs = rec.get("messages") or []
        user_msg = next((str(m.get("content", "")) for m in msgs if m.get("role") == "user"), "")
        asst_msg = next((str(m.get("content", "")) for m in msgs if m.get("role") == "assistant"), "")
        user_low = user_msg.lower()
        prose_only = MEM_RESULT_FULL_RE.sub(" ", asst_msg)
        has_valid_supersede = any(s.valid for s in parse_mem_supersedes(prose_only))
        if strict_supersede and parse_mem_supersedes(prose_only) and not has_explicit_supersede_intent(user_msg):
            read_only_supersedes += 1
        row_queries = parse_mem_queries(asst_msg)
        row_sups = [s for s in parse_mem_supersedes(prose_only) if s.valid]
        if has_valid_supersede and any((q.mode or "").lower() == "as_of" for q in row_queries):
            supersede_with_as_of_query += 1
        if strict_supersede_active_head and row_sups:
            res_m_chk = MEM_RESULT_FULL_RE.search(asst_msg)
            res_chk_text = res_m_chk.group(0) if res_m_chk else ""
            for s_op in row_sups:
                if not s_op.target_id:
                    continue
                hdr_state, _, _ = _extract_block_meta(res_chk_text, str(s_op.target_id))
                if hdr_state is None or hdr_state.strip().lower() != "active":
                    supersede_with_as_of_query += 1
                    break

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
    _OPEN_END_TS = (1 << 63) - 1

    for rec in sft_v1_rows:
        dom = str(rec.get("domain") or "")
        asst = next(
            (str(m.get("content", "")) for m in rec.get("messages", []) if m.get("role") == "assistant"),
            "",
        )
        gid, body = _extract_first_result_body(asst)
        if not gid or not body:
            continue
        sym_path, mem_kind = _extract_symbol_and_kind_from_body(body)
        clean_content = _strip_mem_header_footer(body)
        if len(clean_content) >= 24:
            distractor_pool.append((gid, sym_path, body))
            passage_pool.append(clean_content[:420])
        hdr_line = body.splitlines()[0] if body.splitlines() else ""
        hdr_attrs, _ = parse_xml_attrs(hdr_line)
        repo_val = (hdr_attrs.get("repo") or "").strip()
        vf_raw = hdr_attrs.get("valid_from")
        try:
            vf_ts = int(str(vf_raw).strip()) if vf_raw is not None else 0
        except ValueError:
            vf_ts = 0
        vt_raw_eq = re.findall(r'\bvalid_to\s*=', hdr_line)
        vt_quoted = re.findall(r'\bvalid_to="([^"]*)"', hdr_line)
        if not vt_raw_eq:
            vt_ts = None
        elif len(vt_raw_eq) != 1 or len(vt_quoted) != 1 or not re.fullmatch(r"-?[0-9]+", vt_quoted[0]):
            vt_ts = -1
        else:
            vt_parsed = int(vt_quoted[0])
            vt_ts = vt_parsed if (-(1 << 63) <= vt_parsed <= _OPEN_END_TS) else -1
        explicit_state_raw = hdr_attrs.get("state")
        explicit_state = (
            explicit_state_raw.strip().lower() if explicit_state_raw is not None else None
        )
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
                "valid_to_ts": vt_ts if vt_ts is not None else _OPEN_END_TS,
                "state": explicit_state or "active",
                "source_state_explicit": explicit_state,
                "content": clean_content[:2000],
            }
        if dom in {"git_evolution", "swe_resolution"} and len(clean_content) >= 60:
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
        states = seen_states_by_id.get(gid_s, set())
        vt = valid_to_by_id.get(gid_s)
        return states == {"active"} and (vt is None or vt >= _OPEN_END_TS)

    # Reconcile authoritative state metadata onto train_bank_by_id and build active-only indexes.
    active_head_by_key: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
    for gid_s, rec_b in train_bank_by_id.items():
        states = seen_states_by_id.get(gid_s, set())
        if states and states != {"active"} and states != {""}:
            non_active = sorted(s for s in states if s and s != "active")
            if non_active:
                rec_b["state"] = non_active[0]
        if gid_s in valid_to_by_id and valid_to_by_id[gid_s] is not None:
            rec_b["valid_to_ts"] = valid_to_by_id[gid_s]
        if is_v43 and not _is_verified_active(gid_s):
            continue
        sp_b = str(rec_b.get("symbol_path") or "").strip()
        if sp_b and _is_verified_active(gid_s):
            rp_b = str(rec_b.get("repo_id") or "").strip()
            active_head_by_key.setdefault((rp_b, sp_b), []).append(rec_b)

    code_bank_active = [item for item in code_bank if _is_verified_active(str(item["id"]))]

    # 2. Clean and rewrite base sft_v1 rows (NO 3x supersede upsampling!)
    base_v4_rows: List[Dict[str, Any]] = []
    rpo_prompt_candidates: List[Dict[str, Any]] = []
    with_copied_syms = 0
    v43_supersede_unresolved_dropped = 0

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
                gold_id, gold_body, copied_syms, distractor_pool, rng, n_near_miss=1, total_distractors=3
            )
            asst_msg = before + new_res_xml + after
            if is_v43:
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
                if res_status == "rewritten_to_active_head":
                    # Re-parse resolved result/prose/symbols/supersede targets so SFT and RPO stay consistent (Codex R15 P2-06).
                    res_m2 = MEM_RESULT_FULL_RE.search(asst_msg)
                    if res_m2:
                        before = asst_msg[: res_m2.start()]
                        after = asst_msg[res_m2.end() :]
                        res_ids2 = extract_result_memory_ids(res_m2.group(0))
                        sup_ops2 = [s for s in parse_mem_supersedes(after) if s.valid and s.target_id]
                        gold_id = str(sup_ops2[0].target_id) if sup_ops2 else (res_ids2[0] if res_ids2 else gold_id)
                        prose_only, _ = _extract_trailing_op(after)
                        rec_g = train_bank_by_id.get(gold_id)
                        if rec_g and rec_g.get("content"):
                            copied_syms = sorted(
                                extract_expected_symbols(str(rec_g["content"]))
                                & extract_expected_symbols(prose_only)
                            )

            # Collect candidate for train-only Online RPO prompt pool
            q_list = parse_mem_queries(asst_msg[: asst_msg.find("<mem_result")] if "<mem_result" in asst_msg else before)
            exp_mode = q_list[0].mode if q_list and q_list[0].valid else "hybrid"
            exp_as_of = int(q_list[0].as_of) if q_list and q_list[0].as_of and q_list[0].as_of.isdigit() else None
            parsed_sups = [s for s in parse_mem_supersedes(after) if s.valid and s.target_id]
            exp_sup_ids = sorted({s.target_id for s in parsed_sups if s.target_id})
            exp_sup_body = parsed_sups[0].body if parsed_sups and parsed_sups[0].body else None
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
    exact_rows = _synthesize_exact_copy_lookup_rows(
        code_bank, distractor_pool, n_exact_lookup, rng, numeric_repo_only=numeric_repo_only
    )
    asof_rows = _synthesize_temporal_as_of_rows(
        code_bank, distractor_pool, n_temporal_as_of, rng, numeric_repo_only=numeric_repo_only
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
    if is_v43:
        v43_active_sup_rows = _synthesize_v43_active_head_supersede_rows(
            code_bank_active, distractor_pool, 40, rng
        )
        v43_short_lookup_rows = _synthesize_v43_short_repo_lookup_rows(
            code_bank_active, distractor_pool, 40, rng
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
