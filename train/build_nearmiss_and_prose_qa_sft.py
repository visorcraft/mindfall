#!/usr/bin/env python3
"""Mindfall Batch 8 — Zero-Leakage Near-Miss Abstention Twins + SQuAD v2 Short-Span Prose-QA Builder.

Directly closes the two Batch-7 residual gaps (`#1075`/`#1076`) with 100% eval-disjoint data:
  - **Part A — Minimal-Deletion Near-Miss Abstention Twins from Disjoint `v4_sft`:**
    For multi-chunk positive rows in disjoint `v4_sft` (`personamem_dev` / `memoryagentbench_dev` /
    etc., strictly excluding any row whose metadata contains forbidden eval markers), deletes ONLY
    the cited / gold-answer-bearing chunk(s) while retaining same-topic sibling chunks and padding
    BOTH `D+` and `D-` to an identical chunk count (`chunks_per_row`, default `8`) using
    high-lexical-overlap distractor chunks from other disjoint `v4_sft` rows (verified not to leak
    the gold answer). Emits 1:1 balanced pairs:
      * `source = "nearmiss_pos_twin"` (`is_abstain=False`, concise canonical `[mem:ID] <ans>`)
      * `source = "nearmiss_abs_twin"` (`is_abstain=True`, `CANONICAL_ABSTENTION_TEXT`)
    so MongrelKV learns exact fact-presence discrimination under high topical overlap without
    inflating false abstention (FA)!
  - **Part B — Disjoint `SQuAD v2 train` Multi-Chunk `Title:` Prose-QA + Adversarial Unanswerable:**
    Strictly loads `rajpurkar/squad_v2` `split="train"` ONLY (or an explicit local `--squad2-input`
    verified not to be a dev/val/test split) and packs 8-chunk `Title: <article>` `[mem:ID]`
    contexts (uniformly randomized slot positions to prevent positional shortcuts):
      * `source = "squad2_prose_qa"` (`is_abstain=False`, `1–4w` entity spans, 1 gold + 7 same-title
        / high-overlap distractors).
      * `source = "squad2_nearmiss_abs"` (`is_abstain=True`, `CANONICAL_ABSTENTION_TEXT`, 1 human-
        written adversarial near-miss paragraph + 7 same-title / high-overlap distractors).
  - **Mandatory Fail-Closed Leakage Guard:**
    Cross-checks normalized question SHA-256 AND normalized passage SHA-256 against EVERY
    provided `--eval-manifests` file (`locked_120`, `HotpotQA`, `LongMemEval-S`, `2Wiki`, `LoCoMo`,
    `LongBench`), drops any overlapping candidate pre-selection, and runs a post-build fail-closed
    assertion (`verify_zero_eval_leakage`) + `assert_disjoint_train_row` on every emitted row.
"""

from __future__ import annotations

import argparse
import datetime
import gzip
import hashlib
import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from run_onpolicy_boundary_dpo import (
    CANONICAL_ABSTENTION_TEXT,
    FORBIDDEN_EVAL_ROW_MARKERS,
    _CITE_ID_RE,
    _LEAD_CITES_RE,
    _SYMBOL_RE,
    assert_disjoint_train_row,
    canonicalize_gold_for_boundary,
)

_MEM_BLOCK_RE = re.compile(
    r"\[mem:(\d+)\b([^\]]*)\](.*?)\[/mem:\1\]",
    re.DOTALL | re.IGNORECASE,
)
_MEM_RESULT_ENVELOPE_RE = re.compile(
    r"<mem_result\b([^>]*)>(.*?)</mem_result>",
    re.DOTALL | re.IGNORECASE,
)
_MEM_RESULT_OP_ATTR_RE = re.compile(r'\bop\s*=\s*"([^"]+)"', re.IGNORECASE)
_MUTATION_OP_RE = re.compile(r"<mem_(?:supersede|write|retire)\b", re.IGNORECASE)
_MEM_LINE_OPEN_RE = re.compile(r"^[ \t]*\[mem:(\d+)\b([^\]]*)\](.*)$", re.IGNORECASE)
_MEM_LINE_CLOSE_RE = re.compile(r"^[ \t]*\[/mem:(\d+)\][ \t]*$", re.IGNORECASE)
_MEM_FENCE_RE = re.compile(r"^[ \t]*(`{3,}|~{3,})")
_CONTROL_SPAN_RE = re.compile(
    r"<mem_(?:query|write|supersede|retire|count|result)\b[^>]*>.*?</mem_(?:query|write|supersede|retire|count|result)>"
    r"|<mem_(?:noop|retire|count|result)\b[^>]*/?>",
    re.DOTALL | re.IGNORECASE,
)
_ABSTAIN_HINT_RE = re.compile(
    r"^\s*(?:I\s+(?:cannot|can't|do\s+not|don't)\s+(?:determine|know|have\s+enough|find|answer)"
    r"|There\s+is\s+(?:insufficient|no)\s+(?:evidence|information)"
    r"|Unable\s+to\s+determine)",
    re.IGNORECASE,
)
_WORD_RE = re.compile(r"[a-z0-9]+", re.IGNORECASE)
_STOPWORDS: Set[str] = {
    "a", "an", "the", "and", "or", "but", "if", "in", "on", "at", "to", "for", "of", "by", "with",
    "from", "as", "is", "are", "was", "were", "be", "been", "being", "have", "has", "had", "do",
    "does", "did", "what", "which", "who", "whom", "whose", "where", "when", "why", "how", "that",
    "this", "these", "those", "it", "its", "they", "them", "their", "he", "she", "his", "her",
    "we", "our", "you", "your", "can", "could", "would", "should", "will", "not", "no", "into",
    "about", "after", "before", "during", "between", "under", "over", "than", "then", "also",
    "title", "session", "user", "assistant",
}
_NON_TRAIN_SPLIT_MARKERS: Tuple[str, ...] = ("dev", "val", "valid", "validation", "test", "eval")
LICENSE_TIER_COMMERCIAL_CLEAN = "commercial_clean"
LICENSE_TIER_RESEARCH_ONLY_CC_BY_SA = "research_only_cc_by_sa"
COMMERCIAL_CLEAN_LICENSES: Set[str] = {
    "mit",
    "apache-2.0",
    "apache_2.0",
    "apache 2.0",
    "apache2",
    "bsd-2-clause",
    "bsd-3-clause",
    "cc-by-4.0",
    "cc_by_4.0",
    "cc-by-3.0",
    "cc_by_3.0",
    "cc0-1.0",
    "cc0",
    "public_domain",
    "public-domain",
    "unlicense",
    "proprietary_first_party",
    "commercial_clean",
}
_FORBIDDEN_COMMERCIAL_LICENSE_MARKERS: Tuple[str, ...] = (
    "cc-by-sa",
    "cc_by_sa",
    "sharealike",
    "share-alike",
    "cc-by-nc",
    "cc_by_nc",
    "noncommercial",
    "non-commercial",
    "research_only",
    "research-only",
    "gpl",
    "agpl",
)
_FORBIDDEN_COMMERCIAL_DATASET_MARKERS: Tuple[str, ...] = (
    "squad",
    "hotpot",
    "locomo",
    "longmemeval",
    "memoryagentbench",
    "2wiki",
    "wikimultihop",
    "musique",
)


def assert_commercial_clean_row(
    row: Optional[Mapping[str, Any]] = None,
    *,
    context: str = "",
    path_str: str = "",
    require_explicit_license: bool = False,
) -> None:
    """Batch 9 (`#1143`/`#1148` P0-2): Fail closed on ShareAlike (`CC-BY-SA-4.0`), NC, or
    SQuAD/HotpotQA provenance whenever building commercial-clean slices.
    """
    if path_str:
        p_low = str(path_str).lower()
        for bad in _FORBIDDEN_COMMERCIAL_DATASET_MARKERS + _FORBIDDEN_COMMERCIAL_LICENSE_MARKERS:
            if bad in p_low:
                raise ValueError(
                    f"Commercial-clean guard rejected input path {path_str!r} (matched forbidden marker {bad!r})"
                )
    if row is None:
        return
    meta = row.get("metadata") if isinstance(row.get("metadata"), Mapping) else {}
    lic_fields = [
        str(row.get("license") or "").strip(),
        str(row.get("license_tier") or "").strip(),
        str(meta.get("license") or "").strip(),
        str(meta.get("license_tier") or "").strip(),
    ]
    non_empty_lics = [lf for lf in lic_fields if lf]
    for lf in non_empty_lics:
        low = lf.lower()
        for bad in _FORBIDDEN_COMMERCIAL_LICENSE_MARKERS:
            if bad in low:
                raise ValueError(
                    f"Commercial-clean guard rejected row ({context or row.get('id', '?')}): "
                    f"forbidden license/tier {lf!r}"
                )
        if low not in COMMERCIAL_CLEAN_LICENSES:
            raise ValueError(
                f"Commercial-clean guard rejected row ({context or row.get('id', '?')}): "
                f"license {lf!r} is not in COMMERCIAL_CLEAN_LICENSES"
            )
    if require_explicit_license and not non_empty_lics:
        raise ValueError(
            f"Commercial-clean guard rejected row ({context or row.get('id', '?')}): "
            "missing explicit commercial-clean `license` field"
        )
    ds_fields = [
        str(row.get("source") or ""),
        str(row.get("dataset") or ""),
        str(row.get("domain") or ""),
        str(meta.get("source") or ""),
        str(meta.get("dataset") or ""),
    ]
    joined_ds = " ".join(ds_fields).lower()
    for bad in _FORBIDDEN_COMMERCIAL_DATASET_MARKERS:
        if bad in joined_ds:
            raise ValueError(
                f"Commercial-clean guard rejected row ({context or row.get('id', '?')}): "
                f"forbidden dataset marker {bad!r} in {joined_ds!r}"
            )


def _assign_permuted_mem_ids(
    id_cursor: int,
    count: int,
    rng: random.Random,
) -> Tuple[List[int], int]:
    """Batch 9 (`#1143`/`#1148` P0-1): Allocate `count` fresh numeric IDs and return a uniform
    random permutation so support/gold blocks NEVER correlate with min/max `[mem:ID]`.
    """
    n = int(count)
    if n <= 0:
        return [], int(id_cursor)
    ids = [int(id_cursor) + 1 + j for j in range(n)]
    rng.shuffle(ids)
    return ids, int(id_cursor) + n


def normalize_leakage_text(text: str) -> str:
    """Normalize text for exact question & passage leakage hashing (lowercase alnum words)."""
    s = _CITE_ID_RE.sub(" ", str(text or ""))
    s = re.sub(r"^\s*Title:\s*", "", s, flags=re.IGNORECASE)
    return " ".join(_WORD_RE.findall(s.lower()))


def hash_leakage_text(text: str) -> str:
    norm = normalize_leakage_text(text)
    if not norm:
        return ""
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()


def _content_tokens(text: str) -> Set[str]:
    return {
        w
        for w in _WORD_RE.findall(str(text or "").lower())
        if len(w) >= 3 and w not in _STOPWORDS
    }


def _norm_word_list(text: str) -> List[str]:
    s = _CITE_ID_RE.sub(" ", str(text or ""))
    return _WORD_RE.findall(s.lower())


def _iter_json_or_jsonl(path: Path) -> Iterable[Dict[str, Any]]:
    """Stream JSONL(.gz) in O(1) memory while also supporting JSON arrays and nested JSON docs."""
    opener = gzip.open if path.name.endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8") as fh:
        first_non_ws = ""
        while True:
            ch = fh.read(1)
            if not ch:
                return
            if not ch.isspace():
                first_non_ws = ch
                break
        fh.seek(0)
        if first_non_ws == "[":
            obj = json.load(fh)
            if isinstance(obj, list):
                for item in obj:
                    if isinstance(item, dict):
                        yield item
            return
        # Check whether the first non-empty line is a complete JSON object (JSONL) or multi-line JSON doc.
        first_line = fh.readline()
        while first_line and not first_line.strip():
            first_line = fh.readline()
        if not first_line:
            return
        try:
            first_obj = json.loads(first_line)
        except json.JSONDecodeError:
            fh.seek(0)
            obj = json.load(fh)
            if isinstance(obj, dict):
                yield obj
            elif isinstance(obj, list):
                for item in obj:
                    if isinstance(item, dict):
                        yield item
            return
        if isinstance(first_obj, dict):
            yield first_obj
        for line in fh:
            s = line.strip()
            if not s:
                continue
            row = json.loads(s)
            if isinstance(row, dict):
                yield row


def _body_passage_hashes(body_s: str) -> Set[str]:
    """Canonical passage hash set (full body + post-first-newline stripped body) shared across
    eval-manifest loading, pre-filtering, distractor filtering, and post-build leakage audit.
    """
    s = str(body_s or "").strip()
    if not s:
        return set()
    cands = [s]
    if "\n" in s:
        tail = s.split("\n", 1)[1].strip()
        if tail:
            cands.append(tail)
    out: Set[str] = set()
    for cand in cands:
        norm = normalize_leakage_text(cand)
        if len(norm.split()) >= 8 and len(norm) >= 40:
            out.add(hashlib.sha256(norm.encode("utf-8")).hexdigest())
    return out


def _parse_mem_blocks_with_unclosed(doc_txt: str) -> List[Tuple[str, str, str]]:
    """Parse deduplicated `(bid, attrs, body)` blocks from `doc_txt`.

    Inside closed `<mem_result ...>...</mem_result>` envelopes, parses BOTH paired
    `[mem:ID ...]...[/mem:ID]` blocks (same-line or multi-line) AND unclosed SFT `[mem:ID ...]`
    gold/context blocks outside fenced code blocks (`train_approach2_mongrel_kv_lora.py:820`).
    """
    text = str(doc_txt or "")
    if not text:
        return []
    out: List[Tuple[str, str, str]] = []
    seen_ids: Set[str] = set()

    def _emit(bid: str, attrs: str, body: str) -> None:
        b_clean = str(body or "").strip()
        if bid and b_clean and bid not in seen_ids:
            seen_ids.add(bid)
            out.append((str(bid), str(attrs or "").strip(), b_clean))

    envs = list(_MEM_RESULT_ENVELOPE_RE.finditer(text))
    if not envs:
        for bid, attrs, body in _MEM_BLOCK_RE.findall(text):
            _emit(bid, attrs, body)
        return out

    for env_m in envs:
        inner = env_m.group(2)
        lines = inner.splitlines()
        cur_id: Optional[str] = None
        cur_attrs = ""
        cur_lines: List[str] = []
        fence_char: Optional[str] = None
        fence_len = 0

        def _flush() -> None:
            nonlocal cur_id, cur_attrs, cur_lines
            if cur_id is not None:
                _emit(cur_id, cur_attrs, "\n".join(cur_lines))
                cur_id = None
                cur_attrs = ""
                cur_lines = []

        for ln in lines:
            fm = _MEM_FENCE_RE.match(ln)
            if fm is not None:
                fstr = fm.group(1)
                if fence_char is None:
                    fence_char = fstr[0]
                    fence_len = len(fstr)
                elif fstr[0] == fence_char and len(fstr) >= fence_len:
                    fence_char = None
                    fence_len = 0
                if cur_id is not None:
                    cur_lines.append(ln)
                continue
            if fence_char is not None:
                if cur_id is not None:
                    cur_lines.append(ln)
                continue

            cm = _MEM_LINE_CLOSE_RE.match(ln)
            if cm is not None and cur_id is not None and cm.group(1) == cur_id:
                _flush()
                continue

            om = _MEM_LINE_OPEN_RE.match(ln)
            if om is not None:
                bid = om.group(1)
                attrs = om.group(2)
                rest = om.group(3)
                _flush()
                close_tag = f"[/mem:{bid}]"
                close_idx = rest.lower().find(close_tag.lower())
                if close_idx >= 0:
                    _emit(bid, attrs, rest[:close_idx])
                else:
                    cur_id = bid
                    cur_attrs = attrs
                    cur_lines = [rest] if rest.strip() else []
                continue

            if cur_id is not None:
                close_tag = f"[/mem:{cur_id}]"
                close_idx = ln.lower().find(close_tag.lower())
                if close_idx >= 0:
                    before = ln[:close_idx]
                    if before.strip():
                        cur_lines.append(before)
                    _flush()
                else:
                    cur_lines.append(ln)
        _flush()
    return out


def _extract_passages_from_eval_row(row: Mapping[str, Any]) -> List[str]:
    """Extract passage/chunk texts from any supported eval manifest format."""
    passages: List[str] = []
    # 0. Flat corpus JSONL rows (e.g. `locked_120` corpus `{id, content/text, ...}`)
    for flat_k in ("content", "text"):
        fv = row.get(flat_k)
        if isinstance(fv, str) and fv.strip():
            passages.append(fv.strip())
    # 1. External suite / HotpotQA / 2Wiki / LoCoMo / LongBench manifest (`chunks: [{content, ...}]`)
    raw_chunks = row.get("chunks")
    if isinstance(raw_chunks, list):
        for ch in raw_chunks:
            if isinstance(ch, str):
                passages.append(ch)
            elif isinstance(ch, Mapping):
                txt = str(ch.get("content") or ch.get("text") or "").strip()
                if txt:
                    passages.append(txt)
    # 2. LongMemEval-S (`haystack_sessions: [[{role, content}, ...], ...]`)
    h_sess = row.get("haystack_sessions")
    if isinstance(h_sess, list):
        for sess in h_sess:
            if isinstance(sess, list):
                lines = []
                for turn in sess:
                    if isinstance(turn, Mapping):
                        c = str(turn.get("content") or "").strip()
                        if c:
                            lines.append(c)
                            passages.append(c)
                if lines:
                    passages.append("\n".join(lines))
    # 3. Raw HotpotQA/2Wiki `context: [[title, [sent, ...]], ...]`
    raw_ctx = row.get("context")
    if isinstance(raw_ctx, list):
        for pair in raw_ctx:
            if isinstance(pair, (list, tuple)) and len(pair) >= 2:
                title = str(pair[0] or "").strip()
                sents = pair[1]
                body = (
                    " ".join(str(s).strip() for s in sents if str(s).strip())
                    if isinstance(sents, list)
                    else str(sents or "").strip()
                )
                if body:
                    passages.append(body)
                    if title:
                        passages.append(f"Title: {title}\n{body}")
    # 4. `doc_txt` / `context` / `evidence` strings and chat `messages`
    for k in ("doc_txt", "context", "evidence"):
        val = row.get(k)
        if isinstance(val, str) and val.strip():
            blocks = _parse_mem_blocks_with_unclosed(val)
            if blocks:
                for _, _, b_txt in blocks:
                    passages.append(b_txt)
            else:
                passages.append(val.strip())
    msgs = row.get("messages")
    if isinstance(msgs, list):
        for m in msgs:
            if isinstance(m, Mapping):
                c = str(m.get("content") or "")
                for _, _, b_txt in _parse_mem_blocks_with_unclosed(c):
                    passages.append(b_txt)
    return passages


def load_eval_leakage_hashes(eval_manifest_paths: Sequence[Path]) -> Tuple[Set[str], Set[str], int]:
    """Load `(eval_question_hashes, eval_passage_hashes, n_rows_scanned)` from eval manifests.

    Fails closed (`FileNotFoundError`) if any explicitly provided manifest path does not exist.
    """
    q_hashes: Set[str] = set()
    p_hashes: Set[str] = set()
    n_rows = 0
    for p in eval_manifest_paths:
        if not p.is_file():
            raise FileNotFoundError(f"Eval manifest path does not exist (fail-closed): {p}")
        for row in _iter_json_or_jsonl(p):
            n_rows += 1
            for qk in ("question", "query_text", "query", "input"):
                qv = str(row.get(qk) or "").strip()
                if qv:
                    qh = hash_leakage_text(qv)
                    if qh:
                        q_hashes.add(qh)
            msgs = row.get("messages")
            if isinstance(msgs, list):
                for m in msgs:
                    if isinstance(m, Mapping) and str(m.get("role") or "") == "user":
                        qv = str(m.get("content") or "").strip()
                        if qv:
                            qh = hash_leakage_text(qv)
                            if qh:
                                q_hashes.add(qh)
            for ptxt in _extract_passages_from_eval_row(row):
                p_hashes.update(_body_passage_hashes(ptxt))
    return q_hashes, p_hashes, n_rows


def _row_passage_hashes(doc_txt: str) -> Set[str]:
    hashes: Set[str] = set()
    for _, _, body_s in _parse_mem_blocks_with_unclosed(doc_txt or ""):
        hashes.update(_body_passage_hashes(body_s))
    return hashes


def verify_zero_eval_leakage(
    rows: Sequence[Mapping[str, Any]],
    eval_q_hashes: Set[str],
    eval_p_hashes: Set[str],
    *,
    require_non_empty_eval: bool = False,
) -> None:
    """Fail-closed post-build audit: assert 0 question hashes, 0 passage hashes, and 0 eval markers.

    When `require_non_empty_eval=True` (enforced under `--commercial-clean-only` or whenever
    `--eval-manifests` is passed per `#1189`/`#1190`), fails closed if either `eval_q_hashes`
    or `eval_p_hashes` is empty so a vacuous audit can never pass silently!
    """
    if bool(require_non_empty_eval) and (not eval_q_hashes or not eval_p_hashes):
        raise ValueError(
            f"Fail-closed eval leakage audit requires non-empty eval_q_hashes ({len(eval_q_hashes)}) "
            f"and eval_p_hashes ({len(eval_p_hashes)}); pass real --eval-manifests with both "
            "questions and passages so the audit cannot pass vacuously"
        )
    for idx, row in enumerate(rows):
        assert_disjoint_train_row(row, context=f"emitted_row:{idx}")
        qh = hash_leakage_text(str(row.get("question") or ""))
        if qh and qh in eval_q_hashes:
            raise ValueError(
                f"Leakage guard tripped on emitted row {idx} (id={row.get('id')!r}): "
                f"question hash {qh[:12]} matches eval manifest!"
            )
        p_hs = _row_passage_hashes(str(row.get("doc_txt") or ""))
        hit_p = p_hs & eval_p_hashes
        if hit_p:
            raise ValueError(
                f"Leakage guard tripped on emitted row {idx} (id={row.get('id')!r}): "
                f"passage hash {next(iter(hit_p))[:12]} matches eval manifest!"
            )


def _format_mem_result_blocks(blocks: Sequence[Tuple[int, str, str]]) -> str:
    """Format `(chunk_id, attrs_str, body)` triples into canonical `<mem_result>` XML."""
    lines = [f'<mem_result op="query" mode="hybrid" count="{len(blocks)}">']
    for cid, attrs, body in blocks:
        attr_s = str(attrs or "").strip()
        hdr = f"[mem:{cid} {attr_s}]" if attr_s else f"[mem:{cid}]"
        lines.append(hdr)
        lines.append(str(body or "").strip())
        lines.append(f"[/mem:{cid}]")
    lines.append("</mem_result>")
    return "\n".join(lines)


def _extract_v4_row_fields(row: Mapping[str, Any]) -> Optional[Dict[str, Any]]:
    """Extract `(question, doc_txt, answer, meta)` from a disjoint `v4_sft` chat or standalone row.

    Enforces full `assert_disjoint_train_row` (incl. `question_id`, `sample_id`, nested `metadata`),
    rejects mutation turns (`<mem_supersede>`, `<mem_write>`, `<mem_retire>`), and retains ONLY
    `op="query"` (or bare `<mem_result>`) evidence envelopes.
    """
    try:
        assert_disjoint_train_row(row, context="v4_sft_source")
    except ValueError:
        return None

    user_txt = ""
    asst_txt = ""
    msgs = row.get("messages")
    if isinstance(msgs, list) and msgs:
        for m in msgs:
            if isinstance(m, Mapping):
                role = str(m.get("role") or "")
                content = str(m.get("content") or "")
                if role == "user":
                    user_txt = content.strip()
                elif role == "assistant":
                    asst_txt = content
        if not (user_txt and asst_txt):
            return None
        if _MUTATION_OP_RE.search(asst_txt):
            return None
        query_envs: List[re.Match] = []
        last_env_end = 0
        for m_env in _MEM_RESULT_ENVELOPE_RE.finditer(asst_txt):
            last_env_end = max(last_env_end, m_env.end())
            attrs_str = m_env.group(1) or ""
            op_m = _MEM_RESULT_OP_ATTR_RE.search(attrs_str)
            op_val = op_m.group(1).strip().lower() if op_m is not None else "query"
            if op_val == "query":
                query_envs.append(m_env)
        if not query_envs:
            return None
        doc_txt = "\n".join(m.group(0) for m in query_envs)
        tail = asst_txt[last_env_end:]
        answer = re.sub(r"[ \t]+", " ", _CONTROL_SPAN_RE.sub(" ", tail)).strip()
    else:
        user_txt = str(row.get("question") or row.get("query") or "").strip()
        doc_txt = str(row.get("doc_txt") or "").strip()
        answer = str(row.get("answer") or "").strip()
        if _MUTATION_OP_RE.search(answer):
            return None

    if not (user_txt and doc_txt and answer):
        return None
    is_abs = bool(row.get("abstain") or row.get("is_abstain") or _ABSTAIN_HINT_RE.match(answer))
    if is_abs:
        return None
    return {
        "question": user_txt,
        "doc_txt": doc_txt,
        "answer": answer,
        "source_domain": str(row.get("domain") or row.get("source") or "v4_sft"),
    }


def _block_leaks_answer(body: str, ans_norm: str, ans_symbols: Sequence[str]) -> bool:
    """Conservative check: True if `body` contains the word-bounded gold span (any length >= 1,
    incl. short answers like `"42"` / `"UK"`) or all distinctive gold symbols.
    """
    body_norm = normalize_leakage_text(body)
    if not body_norm:
        return False
    if ans_norm:
        if re.search(rf"(?:^|\s){re.escape(ans_norm)}(?:\s|$)", body_norm):
            return True
    if ans_symbols:
        raw_l = str(body or "").lower()
        if all(
            re.search(rf"(?<![a-z0-9_]){re.escape(sym.lower())}(?![a-z0-9_])", raw_l)
            for sym in ans_symbols
        ):
            return True
    return False


def build_v4_nearmiss_abstention_twins(
    v4_rows: Sequence[Mapping[str, Any]],
    *,
    n_pairs: int = 200,
    chunks_per_row: int = 8,
    max_answer_words: int = 24,
    seed: int = 20261227,
    eval_q_hashes: Optional[Set[str]] = None,
    eval_p_hashes: Optional[Set[str]] = None,
    commercial_clean_only: bool = False,
    allow_first_party_v4_sft: bool = False,
) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    """Part A: Build 1:1 minimal-deletion near-miss `(D+, D-)` twins from disjoint `v4_sft` rows.

    Both `D+` and `D-` have the exact same chunk count (`chunks_per_row`) and share identical
    high-overlap sibling & top-lexical-overlap distractor chunks; ONLY the cited / answer-bearing
    chunk(s) are replaced in `D-` so KV must verify exact fact presence rather than topical overlap!
    When `commercial_clean_only=True` and `allow_first_party_v4_sft=True`, the supplied `v4_sft`
    file MUST be pure first-party (any forbidden benchmark row fails closed).
    """
    if int(n_pairs) <= 0:
        return [], {"v4_twin_pairs": 0, "filtered_eval_q": 0, "filtered_eval_p": 0}
    if int(chunks_per_row) < 2:
        raise ValueError(f"chunks_per_row must be >= 2 (got {chunks_per_row!r})")

    eq_h = eval_q_hashes or set()
    ep_h = eval_p_hashes or set()
    rng = random.Random(int(seed))

    parsed_rows: List[Dict[str, Any]] = []
    # Pool of all disjoint blocks across v4_sft: (row_idx, orig_id_str, attrs, body, content_toks, p_hash, body_p_hashes)
    block_pool: List[Tuple[int, str, str, str, Set[str], str, Set[str]]] = []
    inv_idx: Dict[str, List[int]] = defaultdict(list)
    filtered_q = 0
    filtered_p = 0

    for raw in v4_rows:
        if commercial_clean_only:
            assert_commercial_clean_row(
                raw,
                context="v4_twin",
                require_explicit_license=(not bool(allow_first_party_v4_sft)),
            )
        ex = _extract_v4_row_fields(raw)
        if ex is None:
            continue
        origin_source = str(raw.get("source") or ex.get("source_domain") or "").strip()
        origin_domain = str(raw.get("domain") or ex.get("source_domain") or "").strip()
        qh = hash_leakage_text(ex["question"])
        if qh in eq_h:
            filtered_q += 1
            continue
        raw_blocks = _parse_mem_blocks_with_unclosed(ex["doc_txt"])
        if len(raw_blocks) < 2:
            continue
        cleaned_blocks: List[Tuple[str, str, str, str, Set[str]]] = []
        hit_eval_p = False
        for bid, attrs, body_s in raw_blocks:
            body_hs = _body_passage_hashes(body_s)
            if body_hs & ep_h:
                hit_eval_p = True
                break
            ph = hash_leakage_text(body_s)
            cleaned_blocks.append((str(bid), str(attrs or "").strip(), body_s, ph, body_hs))
        if hit_eval_p:
            filtered_p += 1
            continue
        if len(cleaned_blocks) < 2:
            continue

        canon_ans = canonicalize_gold_for_boundary(ex["answer"])
        if not canon_ans or "```" in canon_ans or "\n@@ " in canon_ans:
            continue
        lead_m = _LEAD_CITES_RE.match(canon_ans)
        ans_body = canon_ans[lead_m.end() :].strip() if lead_m is not None else canon_ans
        if _CITE_ID_RE.search(ans_body):
            continue
        ans_words = _norm_word_list(ans_body)
        if not ans_words or len(ans_words) > int(max_answer_words):
            continue
        ans_norm = normalize_leakage_text(ans_body)
        # Skip degenerate single-letter / stopword-only answers in v4 twins.
        if not ans_norm or (len(ans_norm) < 2 and not ans_norm.isdigit()) or (
            ans_norm in _STOPWORDS and not ans_norm.isdigit()
        ):
            continue
        cited_ids = set(_CITE_ID_RE.findall(canon_ans))
        block_id_set = {b[0] for b in cleaned_blocks}
        if not cited_ids or not cited_ids.issubset(block_id_set):
            continue
        valid_cited = cited_ids

        row_idx = len(parsed_rows)
        parsed_rows.append(
            {
                "row_idx": row_idx,
                "question": ex["question"],
                "answer": canon_ans,
                "ans_norm": ans_norm,
                "ans_symbols": sorted(set(_SYMBOL_RE.findall(ans_body))),
                "cited_ids": sorted(valid_cited),
                "blocks": cleaned_blocks,
                "q_toks": _content_tokens(ex["question"]),
                "source_domain": ex["source_domain"],
                "origin_source": origin_source,
                "origin_domain": origin_domain,
            }
        )
        for bid, attrs, body_s, ph, body_hs in cleaned_blocks:
            toks = _content_tokens(body_s)
            p_idx = len(block_pool)
            block_pool.append((row_idx, bid, attrs, body_s, toks, ph, body_hs))
            for tok in toks:
                if len(inv_idx[tok]) < 256:
                    inv_idx[tok].append(p_idx)

    if not parsed_rows or len(block_pool) < int(chunks_per_row):
        return [], {"v4_twin_pairs": 0, "filtered_eval_q": filtered_q, "filtered_eval_p": filtered_p}

    def _pick_high_overlap_distractors(
        row_idx: int,
        q_toks: Set[str],
        ans_norm: str,
        ans_symbols: Sequence[str],
        need: int,
        used_bodies: Set[str],
    ) -> List[Tuple[str, str]]:
        if need <= 0:
            return []
        cand_scores: Counter = Counter()
        for tok in q_toks:
            for p_idx in inv_idx.get(tok, ()):
                cand_scores[p_idx] += 1
        ranked = [p_idx for p_idx, _ in cand_scores.most_common(max(64, need * 12))]
        picked: List[Tuple[str, str]] = []
        seen_idx: Set[int] = set()
        for p_idx in ranked:
            if len(picked) >= need:
                break
            r_i, _bid, attrs, body_s, _toks, ph, body_hs = block_pool[p_idx]
            if r_i == row_idx or ph in used_bodies or (body_hs & ep_h):
                continue
            if _block_leaks_answer(body_s, ans_norm, ans_symbols):
                continue
            seen_idx.add(p_idx)
            used_bodies.add(ph)
            picked.append((attrs, body_s))
        # Top up with random non-leaking disjoint blocks if inverted index ran short.
        attempts = 0
        while len(picked) < need and attempts < 80:
            attempts += 1
            p_idx = rng.randrange(len(block_pool))
            if p_idx in seen_idx:
                continue
            r_i, _bid, attrs, body_s, _toks, ph, body_hs = block_pool[p_idx]
            if r_i == row_idx or ph in used_bodies or (body_hs & ep_h):
                continue
            if _block_leaks_answer(body_s, ans_norm, ans_symbols):
                continue
            seen_idx.add(p_idx)
            used_bodies.add(ph)
            picked.append((attrs, body_s))
        return picked

    # Shuffle deterministically while balancing across v4 source domains.
    by_dom: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for pr in parsed_rows:
        by_dom[pr["source_domain"]].append(pr)
    for lst in by_dom.values():
        rng.shuffle(lst)
    ordered_cands: List[Dict[str, Any]] = []
    dom_keys = sorted(by_dom.keys())
    rng.shuffle(dom_keys)
    cursors = {k: 0 for k in dom_keys}
    while len(ordered_cands) < len(parsed_rows):
        prog = False
        for k in dom_keys:
            if cursors[k] < len(by_dom[k]):
                ordered_cands.append(by_dom[k][cursors[k]])
                cursors[k] += 1
                prog = True
        if not prog:
            break

    out_rows: List[Dict[str, Any]] = []
    pair_count = 0
    id_cursor = 810_000

    for pr in ordered_cands:
        if pair_count >= int(n_pairs):
            break
        q_toks: Set[str] = pr["q_toks"]
        if not q_toks:
            continue
        cited_set = set(pr["cited_ids"])
        gold_blocks: List[Tuple[str, str, str, str, Set[str]]] = []
        sibling_blocks: List[Tuple[str, str, str, str, Set[str]]] = []
        for blk in pr["blocks"]:
            bid, attrs, body_s, ph, body_hs = blk
            if bid in cited_set or _block_leaks_answer(body_s, pr["ans_norm"], pr["ans_symbols"]):
                gold_blocks.append(blk)
            else:
                sibling_blocks.append(blk)
        if not gold_blocks:
            continue
        # Prioritize highest-question-overlap siblings so D- retains the hardest near-miss context!
        sibling_blocks.sort(
            key=lambda blk: len(q_toks & _content_tokens(blk[2])),
            reverse=True,
        )

        # Target identical chunk count K for both D+ and D-!
        k_chunks = max(len(gold_blocks) + 1, int(chunks_per_row))
        used_bodies_shared = {ph for _, _, _, ph, _ in pr["blocks"]}
        n_shared_fill = max(0, k_chunks - len(gold_blocks) - len(sibling_blocks))
        shared_extra = _pick_high_overlap_distractors(
            pr["row_idx"], q_toks, pr["ans_norm"], pr["ans_symbols"], n_shared_fill, set(used_bodies_shared)
        )
        # Replacement blocks strictly for D- in place of deleted gold_blocks (matching exact count K!).
        used_for_repl = set(used_bodies_shared) | {hash_leakage_text(b) for _, b in shared_extra}
        repl_blocks = _pick_high_overlap_distractors(
            pr["row_idx"], q_toks, pr["ans_norm"], pr["ans_symbols"], len(gold_blocks), used_for_repl
        )
        if len(repl_blocks) < len(gold_blocks):
            continue

        # Build D+ (keeps gold_blocks + sibling_blocks + shared_extra up to k_chunks)
        # and D- (replaces gold_blocks with high-overlap repl_blocks + same sibling_blocks + shared_extra).
        keep_sib_n = max(0, k_chunks - len(gold_blocks) - len(shared_extra))
        kept_siblings = sibling_blocks[:keep_sib_n]
        d_plus_raw: List[Tuple[str, str, str]] = (
            [(bid, attrs, body_s) for bid, attrs, body_s, _, _ in gold_blocks]
            + [(bid, attrs, body_s) for bid, attrs, body_s, _, _ in kept_siblings]
            + [("", attrs, body_s) for attrs, body_s in shared_extra]
        )
        d_minus_raw: List[Tuple[str, str, str]] = (
            [("", attrs, body_s) for attrs, body_s in repl_blocks]
            + [(bid, attrs, body_s) for bid, attrs, body_s, _, _ in kept_siblings]
            + [("", attrs, body_s) for attrs, body_s in shared_extra]
        )
        if len(d_plus_raw) != len(d_minus_raw) or len(d_plus_raw) < 2:
            continue

        # Guarantee D- has genuine lexical overlap with Q (never zero-overlap trivial abstention!)
        max_ov = max(len(q_toks & _content_tokens(body_s)) for _, _, body_s in d_minus_raw)
        if max_ov < 1:
            continue
        # Double-check zero leakage of gold answer in every single D- block!
        if any(_block_leaks_answer(body_s, pr["ans_norm"], pr["ans_symbols"]) for _, _, body_s in d_minus_raw):
            continue

        # Assign fresh deterministic permuted numeric IDs INDEPENDENT of gold/support status
        # AND reuse the EXACT SAME IDs + slot order across D+ and D- (`#1143`/`#1148` P0-1)!
        pair_id = f"nm_v4_{pair_count:04d}"
        k_len = len(d_plus_raw)
        permuted_ids, id_cursor = _assign_permuted_mem_ids(id_cursor, k_len, rng)
        pos_id_map: Dict[str, int] = {}
        d_plus_unshuffled: List[Tuple[int, str, str]] = []
        d_minus_unshuffled: List[Tuple[int, str, str]] = []
        for slot_i in range(k_len):
            assigned_id = permuted_ids[slot_i]
            orig_bid_p, attrs_p, body_p = d_plus_raw[slot_i]
            _orig_bid_m, attrs_m, body_m = d_minus_raw[slot_i]
            if orig_bid_p:
                pos_id_map[orig_bid_p] = assigned_id
            d_plus_unshuffled.append((assigned_id, attrs_p, body_p))
            d_minus_unshuffled.append((assigned_id, attrs_m, body_m))

        # Rewrite `[mem:<old>]` in D+ answer to the assigned permuted numeric IDs AFTER ID assignment.
        def _remap_cite(m: re.Match) -> str:
            old_id = m.group(1)
            new_id = pos_id_map.get(old_id)
            return f"[mem:{new_id}]" if new_id is not None else m.group(0)

        remapped_ans = _CITE_ID_RE.sub(_remap_cite, pr["answer"])
        req_ids_pos = [str(pos_id_map[cid]) for cid in pr["cited_ids"] if cid in pos_id_map]
        if not req_ids_pos:
            continue

        slot_order = list(range(k_len))
        rng.shuffle(slot_order)
        d_plus_blocks = [d_plus_unshuffled[idx] for idx in slot_order]
        d_minus_blocks = [d_minus_unshuffled[idx] for idx in slot_order]

        out_rows.append(
            {
                "id": f"nearmiss_twin_{pair_count:04d}_pos",
                "question": pr["question"],
                "doc_txt": _format_mem_result_blocks(d_plus_blocks),
                "answer": remapped_ans,
                "source": "nearmiss_pos_twin",
                "domain": "nearmiss_v4_twin",
                "license_tier": LICENSE_TIER_COMMERCIAL_CLEAN,
                "metadata": {
                    "origin_source": pr["origin_source"],
                    "origin_domain": pr["origin_domain"],
                },
                "is_abstain": False,
                "abstain": False,
                "required_chunk_ids": req_ids_pos,
                "minimal_pair_id": pair_id,
                "minimal_pair_role": "d_plus",
            }
        )
        out_rows.append(
            {
                "id": f"nearmiss_twin_{pair_count:04d}_abs",
                "question": pr["question"],
                "doc_txt": _format_mem_result_blocks(d_minus_blocks),
                "answer": CANONICAL_ABSTENTION_TEXT,
                "source": "nearmiss_abs_twin",
                "domain": "nearmiss_v4_twin",
                "license_tier": LICENSE_TIER_COMMERCIAL_CLEAN,
                "metadata": {
                    "origin_source": pr["origin_source"],
                    "origin_domain": pr["origin_domain"],
                },
                "is_abstain": True,
                "abstain": True,
                "required_chunk_ids": [],
                "minimal_pair_id": pair_id,
                "minimal_pair_role": "d_minus",
            }
        )
        pair_count += 1

    return out_rows, {
        "v4_twin_pairs": pair_count,
        "v4_twin_rows": len(out_rows),
        "filtered_eval_q": filtered_q,
        "filtered_eval_p": filtered_p,
    }


def _assert_train_only_squad2_input(path: Path) -> None:
    """Fail closed if a local SQuAD v2 file path looks like dev/validation/test."""
    name_low = path.name.lower()
    tokens = set(re.findall(r"[a-z0-9]+", name_low))
    if any(m in tokens for m in _NON_TRAIN_SPLIT_MARKERS):
        raise ValueError(
            f"Refusing non-train SQuAD v2 input file (fail-closed, train split ONLY): {path}"
        )


def load_squad2_train_rows(squad2_input: Optional[Path] = None) -> List[Dict[str, Any]]:
    """Load raw `SQuAD v2` rows strictly from the `train` split (local JSON/JSONL or HF `rajpurkar/squad_v2`)."""
    flat: List[Dict[str, Any]] = []
    if squad2_input is not None:
        if not squad2_input.is_file():
            raise FileNotFoundError(f"--squad2-input file does not exist: {squad2_input}")
        _assert_train_only_squad2_input(squad2_input)
        for obj in _iter_json_or_jsonl(squad2_input):
            split_v = str(obj.get("split") or "train").strip().lower()
            if split_v != "train":
                raise ValueError(f"Refusing non-train SQuAD v2 row (split={split_v!r}) in {squad2_input}")
            if isinstance(obj.get("data"), list):
                # Native SQuAD v2 nested JSON schema
                for art in obj["data"]:
                    title = str(art.get("title") or "").replace("_", " ").strip()
                    for para in art.get("paragraphs") or ():
                        ctx = str(para.get("context") or "").strip()
                        if not ctx:
                            continue
                        for qa in para.get("qas") or ():
                            ans_list = [
                                str(a.get("text") or "").strip()
                                for a in (qa.get("answers") or ())
                                if isinstance(a, Mapping) and str(a.get("text") or "").strip()
                            ]
                            flat.append(
                                {
                                    "id": str(qa.get("id") or ""),
                                    "title": title,
                                    "context": ctx,
                                    "question": str(qa.get("question") or "").strip(),
                                    "answers": ans_list,
                                    "is_impossible": bool(qa.get("is_impossible", not ans_list)),
                                    "split": "train",
                                }
                            )
            else:
                title = str(obj.get("title") or "").replace("_", " ").strip()
                ctx = str(obj.get("context") or "").strip()
                q = str(obj.get("question") or "").strip()
                raw_ans = obj.get("answers")
                ans_list: List[str] = []
                if isinstance(raw_ans, Mapping):
                    texts = raw_ans.get("text") or []
                    ans_list = [str(t).strip() for t in texts if str(t).strip()]
                elif isinstance(raw_ans, list):
                    for a in raw_ans:
                        if isinstance(a, Mapping) and str(a.get("text") or "").strip():
                            ans_list.append(str(a["text"]).strip())
                        elif isinstance(a, str) and a.strip():
                            ans_list.append(a.strip())
                elif isinstance(raw_ans, str) and raw_ans.strip():
                    ans_list = [raw_ans.strip()]
                is_imp = bool(obj.get("is_impossible", len(ans_list) == 0))
                if ctx and q:
                    flat.append(
                        {
                            "id": str(obj.get("id") or ""),
                            "title": title,
                            "context": ctx,
                            "question": q,
                            "answers": ans_list,
                            "is_impossible": is_imp,
                            "split": "train",
                        }
                    )
        return flat

    from datasets import load_dataset

    ds = load_dataset("rajpurkar/squad_v2", split="train")
    for item in ds:
        title = str(item.get("title") or "").replace("_", " ").strip()
        ctx = str(item.get("context") or "").strip()
        q = str(item.get("question") or "").strip()
        raw_ans = item.get("answers") or {}
        ans_list = [str(t).strip() for t in (raw_ans.get("text") or ()) if str(t).strip()]
        if ctx and q:
            flat.append(
                {
                    "id": str(item.get("id") or ""),
                    "title": title,
                    "context": ctx,
                    "question": q,
                    "answers": ans_list,
                    "is_impossible": len(ans_list) == 0,
                    "split": "train",
                }
            )
    return flat


def _select_squad2_answer_span(
    ans_list: Sequence[str],
    ctx: str,
    *,
    max_answer_words: int,
    span_selection: str = "diverse",
) -> Optional[str]:
    """Select an extractive answer span present in `ctx` within `1..=max_answer_words`.

    - `"shortest"`: historical shortest `(len(aw), len(a))` span.
    - `"diverse"` (`#1138` Batch 9): prefers informative multi-word spans (`2..=max_answer_words`)
      over 1-word truncations whenever multiple verified spans exist in `ctx`.
    """
    mode = str(span_selection or "diverse").strip().lower()
    if mode not in ("shortest", "diverse"):
        raise ValueError(f"span_selection must be 'shortest' or 'diverse' (got {span_selection!r})")
    valid: List[Tuple[int, int, str]] = []
    for a in ans_list:
        s = str(a or "").strip()
        if not s or s not in ctx:
            continue
        aw = _norm_word_list(s)
        if 1 <= len(aw) <= int(max_answer_words):
            valid.append((len(aw), len(s), s))
    if not valid:
        return None
    if mode == "shortest":
        valid.sort(key=lambda t: (t[0], t[1], t[2]))
        return valid[0][2]
    # Diverse (`#1138`/`#1190`): prefer informative multi-word spans over single-word fragments,
    # and when multiple distinct multi-word lengths exist, deterministically rotate target length
    # across 2..=max_answer_words by context hash rather than always picking the longest span!
    multi = [t for t in valid if t[0] >= 2]
    if multi:
        uniq_lens = sorted({t[0] for t in multi})
        if len(uniq_lens) >= 2:
            ctx_hash_byte = hashlib.sha256(str(ctx).encode("utf-8")).digest()[0]
            target_len = uniq_lens[ctx_hash_byte % len(uniq_lens)]
            multi.sort(key=lambda t: (abs(t[0] - target_len), -t[1], t[2]))
        else:
            multi.sort(key=lambda t: (-t[0], -t[1], t[2]))
        return multi[0][2]
    valid.sort(key=lambda t: (-t[1], t[2]))
    return valid[0][2]


def _extract_masked_bridge_sentence(bridge_ctx: str, entity: str) -> Optional[str]:
    """Extract the shortest clean sentence in `bridge_ctx` mentioning `entity`, masking `entity` with `____`."""
    pat = re.compile(rf"(?<!\w){re.escape(entity)}(?!\w)", re.IGNORECASE)
    sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", str(bridge_ctx or "").strip()) if s.strip()]
    hits: List[Tuple[int, str]] = []
    for s in sents:
        if 20 <= len(s) <= 240 and pat.search(s):
            masked = pat.sub("____", s, count=1)
            if "____" in masked and not pat.search(masked):
                hits.append((len(masked), masked))
    if not hits:
        return None
    hits.sort(key=lambda t: t[0])
    return hits[0][1]


def build_squad2_prose_qa_and_nearmiss_rows(
    squad_rows: Sequence[Mapping[str, Any]],
    *,
    n_answerable: int = 400,
    n_unanswerable: int = 200,
    n_bridge2hop: int = 0,
    chunks_per_row: int = 8,
    max_answer_words: int = 6,
    span_selection: str = "diverse",
    max_per_title: int = 3,
    seed: int = 20261227,
    eval_q_hashes: Optional[Set[str]] = None,
    eval_p_hashes: Optional[Set[str]] = None,
    license_tier: str = LICENSE_TIER_RESEARCH_ONLY_CC_BY_SA,
    pos_source_name: str = "squad2_prose_qa",
    abs_source_name: str = "squad2_nearmiss_abs",
    bridge_source_name: str = "bridge2hop_prose_qa",
    id_prefix: str = "squad2",
    id_cursor_start: int = 860_000,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Part B & Part C: Build multi-chunk `Title:` prose-QA (`1..max_answer_words` spans),
    adversarial unanswerable near-miss rows, and 2-hop bridge concise prose-QA pairs.

    Enforces `#1143`/`#1148` P0-1 invariants:
      - Uniform random `[mem:ID]` permutation independent of gold/bridge status (`P(min ID is gold) = 1/k`).
      - Matched cross-title distractor rules across pos, abs, and 2-hop (`allow_same_title_siblings=False`,
        unique distractor titles) so repeated `Title:` headers never act as an answerability shortcut.
    """
    span_mode = str(span_selection or "diverse").strip().lower()
    if span_mode not in ("shortest", "diverse"):
        raise ValueError(f"span_selection must be 'shortest' or 'diverse' (got {span_selection!r})")
    if int(n_answerable) <= 0 and int(n_unanswerable) <= 0 and int(n_bridge2hop) <= 0:
        return [], {
            pos_source_name: 0,
            abs_source_name: 0,
            bridge_source_name: 0,
            "filtered_eval_q": 0,
            "filtered_eval_p": 0,
        }
    if int(chunks_per_row) < 2:
        raise ValueError(f"chunks_per_row must be >= 2 (got {chunks_per_row!r})")
    if int(n_bridge2hop) > 0 and int(chunks_per_row) < 3:
        raise ValueError(f"chunks_per_row must be >= 3 when n_bridge2hop > 0 (got {chunks_per_row!r})")

    eq_h = eval_q_hashes or set()
    ep_h = eval_p_hashes or set()
    rng = random.Random(int(seed) + 101)

    # Deduplicate paragraphs into pool while filtering any eval-overlapping passage!
    # para_pool entry: (title, context, content_toks, p_hash, body_p_hashes)
    para_pool: List[Tuple[str, str, Set[str], str, Set[str]]] = []
    para_by_hash: Dict[str, int] = {}
    paras_by_title: Dict[str, List[int]] = defaultdict(list)
    inv_idx: Dict[str, List[int]] = defaultdict(list)

    pos_cands: List[Dict[str, Any]] = []
    abs_cands: List[Dict[str, Any]] = []
    filtered_q = 0
    filtered_p = 0

    for row in squad_rows:
        split_v = str(row.get("split") or "train").strip().lower()
        if split_v != "train":
            raise ValueError(f"Refusing non-train SQuAD v2 row (split={split_v!r})")
        title = str(row.get("title") or "Article").replace("_", " ").strip() or "Article"
        ctx = str(row.get("context") or "").strip()
        q = str(row.get("question") or "").strip()
        if not (ctx and q):
            continue
        qh = hash_leakage_text(q)
        if qh in eq_h:
            filtered_q += 1
            continue
        ph_ctx = hash_leakage_text(ctx)
        body_hs = _body_passage_hashes(f"Title: {title}\n{ctx}")
        if body_hs & ep_h:
            filtered_p += 1
            continue

        p_idx = para_by_hash.get(ph_ctx)
        if p_idx is None:
            p_idx = len(para_pool)
            toks = _content_tokens(f"{title} {ctx}")
            para_pool.append((title, ctx, toks, ph_ctx, body_hs))
            para_by_hash[ph_ctx] = p_idx
            paras_by_title[title].append(p_idx)
            for tok in toks:
                if len(inv_idx[tok]) < 256:
                    inv_idx[tok].append(p_idx)

        raw_ans = row.get("answers") or []
        ans_list = [str(a).strip() for a in raw_ans if str(a).strip()]
        is_imp = bool(row.get("is_impossible", len(ans_list) == 0))
        if is_imp or not ans_list:
            abs_cands.append({"title": title, "p_idx": p_idx, "question": q, "q_toks": _content_tokens(q)})
        else:
            best_ans = _select_squad2_answer_span(
                ans_list,
                ctx,
                max_answer_words=int(max_answer_words),
                span_selection=span_mode,
            )
            if best_ans is None:
                continue
            pos_cands.append(
                {
                    "title": title,
                    "p_idx": p_idx,
                    "question": q,
                    "q_toks": _content_tokens(q),
                    "answer": best_ans,
                    "ans_words": len(_norm_word_list(best_ans)),
                    "ans_norm": normalize_leakage_text(best_ans),
                    "ans_symbols": sorted(set(_SYMBOL_RE.findall(best_ans))),
                }
            )

    if len(para_pool) < int(chunks_per_row):
        return [], {
            pos_source_name: 0,
            abs_source_name: 0,
            bridge_source_name: 0,
            "filtered_eval_q": filtered_q,
            "filtered_eval_p": filtered_p,
        }

    def _select_distractor_para_indices(
        primary_p_idx: int,
        title: str,
        q_toks: Set[str],
        need: int,
        *,
        allow_same_title_siblings: bool = False,
        use_inv_idx_overlap: bool = True,
        max_overlap_distractors: Optional[int] = 2,
        unique_distractor_titles: bool = True,
        forbid_p_indices: Optional[Set[int]] = None,
        forbid_titles: Optional[Set[str]] = None,
        forbid_ans_norm: str = "",
        forbid_ans_syms: Sequence[str] = (),
    ) -> List[int]:
        picked: List[int] = []
        used: Set[int] = {primary_p_idx} | set(forbid_p_indices or ())
        forbid_t_norm: Set[str] = {normalize_leakage_text(title)} | {
            normalize_leakage_text(t) for t in (forbid_titles or ()) if t
        }
        used_titles_norm: Set[str] = set(forbid_t_norm)

        def _ok(pi: int, *, enforce_unique_title: bool = True) -> bool:
            if pi in used:
                return False
            t_i, c_txt, _toks, _ph, b_hs = para_pool[pi]
            t_norm = normalize_leakage_text(t_i)
            if not allow_same_title_siblings and t_norm in forbid_t_norm:
                return False
            if enforce_unique_title and unique_distractor_titles and t_norm in used_titles_norm:
                return False
            if b_hs & ep_h:
                return False
            if forbid_ans_norm and _block_leaks_answer(c_txt, forbid_ans_norm, forbid_ans_syms):
                return False
            return True

        def _accept(pi: int) -> None:
            used.add(pi)
            used_titles_norm.add(normalize_leakage_text(para_pool[pi][0]))
            picked.append(pi)

        # 1. Optional same-title siblings (disabled by default per `#1143`/`#1148` P0-1 so
        #    repeated titles never create a pos-vs-neg answerability shortcut; 495/500 HotpotQA packs have 0 repeats).
        if allow_same_title_siblings:
            sibs = [pi for pi in paras_by_title.get(title, ()) if pi != primary_p_idx]
            rng.shuffle(sibs)
            for pi in sibs:
                if len(picked) >= min(3, need):
                    break
                if _ok(pi, enforce_unique_title=False):
                    _accept(pi)

        # 2. Capped cross-title lexical-overlap distractors (disabled on unanswerable rows so
        #    entity-swapped adversarial questions never pull the swapped entity's real article;
        #    capped to `max_overlap_distractors` on positives to match HotpotQA & avoid overlap shortcuts).
        if use_inv_idx_overlap and len(picked) < need:
            ov_cap = need if max_overlap_distractors is None else min(need, max(0, int(max_overlap_distractors)))
            if ov_cap > 0:
                scores: Counter = Counter()
                for tok in q_toks:
                    for pi in inv_idx.get(tok, ()):
                        if pi not in used:
                            scores[pi] += 1
                for pi, _ in scores.most_common(max(48, ov_cap * 12)):
                    if len(picked) >= ov_cap:
                        break
                    if _ok(pi, enforce_unique_title=True):
                        _accept(pi)

        # 3. For unanswerable rows (use_inv_idx_overlap=False), sample random cross-title paragraphs
        #    strictly preferring ZERO question-token overlap (fallback lowest overlap).
        if not use_inv_idx_overlap and len(picked) < need:
            sample_n = min(len(para_pool), max(64, need * 16))
            cands_pool = rng.sample(range(len(para_pool)), sample_n)
            scored_low: List[Tuple[int, int]] = []
            for pi in cands_pool:
                if _ok(pi, enforce_unique_title=True):
                    ov = len(q_toks & para_pool[pi][2])
                    scored_low.append((ov, pi))
            scored_low.sort(key=lambda t: t[0])
            for _ov, pi in scored_low:
                if len(picked) >= need:
                    break
                if _ok(pi, enforce_unique_title=True):
                    _accept(pi)

        # 4. Random cross-title fill to reach exact `chunks_per_row` (unique titles first, relaxing
        #    only if a tiny synthetic corpus has fewer distinct titles than `chunks_per_row`).
        for enforce_u in (True, False):
            attempts = 0
            while len(picked) < need and attempts < 120:
                attempts += 1
                pi = rng.randrange(len(para_pool))
                if _ok(pi, enforce_unique_title=enforce_u):
                    _accept(pi)
            if len(picked) >= need:
                break
        return picked

    def _diverse_pick(
        cands: List[Dict[str, Any]],
        target: int,
        *,
        stratify_ans_len: bool = False,
    ) -> List[Dict[str, Any]]:
        if target <= 0 or not cands:
            return []
        rng.shuffle(cands)
        if stratify_ans_len:
            # Stratify across answer word-length buckets (1w, 2w, 3w, 4+w) while preserving title diversity!
            by_len: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
            for c in cands:
                lb = min(4, max(1, int(c.get("ans_words") or 1)))
                by_len[lb].append(c)
            len_order = [lb for lb in (2, 3, 4, 1) if lb in by_len]
            # Within each length bucket, reorder by round-robin across titles.
            per_lb_ordered: Dict[int, List[Dict[str, Any]]] = {}
            for lb in len_order:
                by_t_lb: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
                for c in by_len[lb]:
                    by_t_lb[c["title"]].append(c)
                tk_lb = sorted(by_t_lb.keys())
                rng.shuffle(tk_lb)
                cur_t = {tk: 0 for tk in tk_lb}
                rr_lb: List[Dict[str, Any]] = []
                while len(rr_lb) < len(by_len[lb]):
                    prog = False
                    for tk in tk_lb:
                        if cur_t[tk] < len(by_t_lb[tk]):
                            rr_lb.append(by_t_lb[tk][cur_t[tk]])
                            cur_t[tk] += 1
                            prog = True
                    if not prog:
                        break
                per_lb_ordered[lb] = rr_lb
            picked_l: List[Dict[str, Any]] = []
            cur_lb = {lb: 0 for lb in len_order}
            per_t_l: Counter = Counter()
            for pass_cap in (int(max_per_title), 10**9):
                while len(picked_l) < target:
                    prog = False
                    for lb in len_order:
                        if len(picked_l) >= target:
                            break
                        lst = per_lb_ordered[lb]
                        while cur_lb[lb] < len(lst):
                            cand_c = lst[cur_lb[lb]]
                            cur_lb[lb] += 1
                            if per_t_l[cand_c["title"]] < pass_cap:
                                picked_l.append(cand_c)
                                per_t_l[cand_c["title"]] += 1
                                prog = True
                                break
                    if not prog:
                        break
                if len(picked_l) >= target:
                    break
            return picked_l

        by_t: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for c in cands:
            by_t[c["title"]].append(c)
        t_keys = sorted(by_t.keys())
        rng.shuffle(t_keys)
        picked: List[Dict[str, Any]] = []
        per_t: Counter = Counter()
        round_idx = 0
        # First pass enforces max_per_title; fallback allows remaining rows if corpus is small (e.g. unit test).
        while len(picked) < target:
            prog = False
            for tk in t_keys:
                if len(picked) >= target:
                    break
                if per_t[tk] >= int(max_per_title) and round_idx < int(max_per_title):
                    continue
                lst = by_t[tk]
                if per_t[tk] < len(lst):
                    picked.append(lst[per_t[tk]])
                    per_t[tk] += 1
                    prog = True
            round_idx += 1
            if not prog:
                break
        return picked

    out_rows: List[Dict[str, Any]] = []
    id_cursor = int(id_cursor_start)
    n_pos_emitted = 0
    n_abs_emitted = 0
    n_bridge_emitted = 0
    need_dists = int(chunks_per_row) - 1

    for c in _diverse_pick(pos_cands, int(n_answerable), stratify_ans_len=(span_mode == "diverse")):
        dists = _select_distractor_para_indices(
            c["p_idx"],
            c["title"],
            c["q_toks"],
            need_dists,
            allow_same_title_siblings=False,
            use_inv_idx_overlap=True,
            max_overlap_distractors=2,
            unique_distractor_titles=True,
            forbid_ans_norm=c["ans_norm"],
            forbid_ans_syms=c["ans_symbols"],
        )
        if len(dists) < need_dists:
            continue
        # `#1143`/`#1148` P0-1: Permute all `k` IDs BEFORE assigning gold_id so P(gold == min ID) = 1/k!
        row_ids, id_cursor = _assign_permuted_mem_ids(id_cursor, 1 + len(dists), rng)
        gold_id = row_ids[0]
        g_title, g_ctx, _, _, _ = para_pool[c["p_idx"]]
        blocks: List[Tuple[int, str, str]] = [
            (gold_id, 'kind="passage" state="active"', f"Title: {g_title}\n{g_ctx}")
        ]
        for dpi, did in zip(dists, row_ids[1:]):
            d_title, d_ctx, _, _, _ = para_pool[dpi]
            blocks.append((did, 'kind="passage" state="active"', f"Title: {d_title}\n{d_ctx}"))
        rng.shuffle(blocks)
        out_rows.append(
            {
                "id": f"{id_prefix}_qa_{n_pos_emitted:04d}",
                "question": c["question"],
                "doc_txt": _format_mem_result_blocks(blocks),
                "answer": f"[mem:{gold_id}] {c['answer']}",
                "source": pos_source_name,
                "domain": pos_source_name,
                "license_tier": license_tier,
                "is_abstain": False,
                "abstain": False,
                "required_chunk_ids": [str(gold_id)],
            }
        )
        n_pos_emitted += 1

    for c in _diverse_pick(abs_cands, int(n_unanswerable)):
        dists = _select_distractor_para_indices(
            c["p_idx"],
            c["title"],
            c["q_toks"],
            need_dists,
            allow_same_title_siblings=False,
            use_inv_idx_overlap=False,
            unique_distractor_titles=True,
        )
        if len(dists) < need_dists:
            continue
        row_ids, id_cursor = _assign_permuted_mem_ids(id_cursor, 1 + len(dists), rng)
        adv_id = row_ids[0]
        a_title, a_ctx, _, _, _ = para_pool[c["p_idx"]]
        blocks = [(adv_id, 'kind="passage" state="active"', f"Title: {a_title}\n{a_ctx}")]
        for dpi, did in zip(dists, row_ids[1:]):
            d_title, d_ctx, _, _, _ = para_pool[dpi]
            blocks.append((did, 'kind="passage" state="active"', f"Title: {d_title}\n{d_ctx}"))
        rng.shuffle(blocks)
        out_rows.append(
            {
                "id": f"{id_prefix}_abs_{n_abs_emitted:04d}",
                "question": c["question"],
                "doc_txt": _format_mem_result_blocks(blocks),
                "answer": CANONICAL_ABSTENTION_TEXT,
                "source": abs_source_name,
                "domain": abs_source_name,
                "license_tier": license_tier,
                "is_abstain": True,
                "abstain": True,
                "required_chunk_ids": [],
            }
        )
        n_abs_emitted += 1

    # Part C (`#1138` Batch 9): Strictly HotpotQA-free 2-hop bridge concise prose-QA pairs
    # constructed ONLY from disjoint `SQuAD v2 train` paragraphs!
    if int(n_bridge2hop) > 0:
        # Index hop-2 candidates where the article title `E` appears cleanly inside `question`
        # (and `E` is distinct from the answer span `A`).
        hop2_by_norm_title: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for c in pos_cands:
            e_title = str(c["title"] or "").strip()
            e_norm = normalize_leakage_text(e_title)
            e_words = _norm_word_list(e_title)
            if (
                len(e_title) < 4
                or not (1 <= len(e_words) <= 5)
                or e_norm in _STOPWORDS
                or e_norm == c["ans_norm"]
            ):
                continue
            if re.search(rf"(?<!\w){re.escape(e_title)}(?!\w)", c["question"], flags=re.IGNORECASE):
                hop2_by_norm_title[e_norm].append(c)

        # Pattern 1 (highest quality): Hop-1 SQuAD v2 question whose ANSWER equals hop-2 title `E`!
        bridge_pairs_cands: List[Dict[str, Any]] = []
        seen_bridge_keys: Set[Tuple[int, int, str]] = set()
        for h1 in pos_cands:
            e_norm = h1["ans_norm"]
            if e_norm not in hop2_by_norm_title:
                continue
            b_title, b_ctx, _, _, _ = para_pool[h1["p_idx"]]
            h1_q = str(h1["question"]).strip()
            if not h1_q:
                continue
            ref_phrase = "the person" if h1_q.lower().startswith("who ") else "the entity"
            for h2 in hop2_by_norm_title[e_norm]:
                if h2["p_idx"] == h1["p_idx"] or normalize_leakage_text(h2["title"]) == normalize_leakage_text(b_title):
                    continue
                if _block_leaks_answer(b_ctx, h2["ans_norm"], h2["ans_symbols"]) or _block_leaks_answer(
                    b_title, h2["ans_norm"], h2["ans_symbols"]
                ):
                    continue
                e_title = h2["title"]
                e_pat = re.compile(rf"(?<!\w){re.escape(e_title)}(?!\w)", re.IGNORECASE)
                # Ensure hop-1 question neither reveals the bridge entity E nor leaks hop-2 answer A!
                if e_pat.search(h1_q) or _block_leaks_answer(h1_q, h2["ans_norm"], h2["ans_symbols"]):
                    continue
                rewritten_h2 = e_pat.sub(ref_phrase, h2["question"], count=1)
                if rewritten_h2 == h2["question"] or e_pat.search(rewritten_h2):
                    continue
                q_2hop = f"Regarding {ref_phrase} referenced by '{h1_q}' — {rewritten_h2}"
                if hash_leakage_text(q_2hop) in eq_h:
                    filtered_q += 1
                    continue
                bkey = (h1["p_idx"], h2["p_idx"], h2["ans_norm"])
                if bkey in seen_bridge_keys:
                    continue
                seen_bridge_keys.add(bkey)
                bridge_pairs_cands.append(
                    {
                        "title": h2["title"],
                        "bridge_p_idx": h1["p_idx"],
                        "ans_p_idx": h2["p_idx"],
                        "question": q_2hop,
                        "q_toks": _content_tokens(q_2hop),
                        "answer": h2["answer"],
                        "ans_words": h2["ans_words"],
                        "ans_norm": h2["ans_norm"],
                        "ans_symbols": h2["ans_symbols"],
                        "pattern": "qa_answer_bridge",
                    }
                )
                break  # 1 clean hop-2 per hop-1 question to preserve diversity

        # Pattern 2 (fallback sentence-mention bridge when Pattern 1 yields fewer than target)
        if len(bridge_pairs_cands) < int(n_bridge2hop):
            h2_norm_titles = list(hop2_by_norm_title.keys())
            rng.shuffle(h2_norm_titles)
            for e_norm in h2_norm_titles:
                if len(bridge_pairs_cands) >= int(n_bridge2hop) * 3:
                    break
                h2_list = hop2_by_norm_title[e_norm]
                e_title = h2_list[0]["title"]
                e_toks = _content_tokens(e_title)
                if not e_toks:
                    continue
                cand_pi_sets = [set(inv_idx.get(t, ())) for t in e_toks if t in inv_idx]
                if not cand_pi_sets:
                    continue
                cand_pis = sorted(set.intersection(*cand_pi_sets))
                rng.shuffle(cand_pis)
                e_pat = re.compile(rf"(?<!\w){re.escape(e_title)}(?!\w)", re.IGNORECASE)
                for b_pi in cand_pis[:16]:
                    b_title, b_ctx, _, _, _ = para_pool[b_pi]
                    if normalize_leakage_text(b_title) == e_norm or e_pat.search(b_title):
                        continue
                    clue_sent = _extract_masked_bridge_sentence(b_ctx, e_title)
                    if clue_sent is None:
                        continue
                    for h2 in h2_list:
                        if h2["p_idx"] == b_pi or normalize_leakage_text(h2["title"]) == normalize_leakage_text(b_title):
                            continue
                        if _block_leaks_answer(b_ctx, h2["ans_norm"], h2["ans_symbols"]) or _block_leaks_answer(
                            b_title, h2["ans_norm"], h2["ans_symbols"]
                        ):
                            continue
                        rewritten_h2 = e_pat.sub("that subject", h2["question"], count=1)
                        if rewritten_h2 == h2["question"] or e_pat.search(rewritten_h2):
                            continue
                        q_2hop = (
                            f"Using the context for {b_title} (where '{clue_sent}' names the subject) — "
                            f"{rewritten_h2}"
                        )
                        if hash_leakage_text(q_2hop) in eq_h:
                            filtered_q += 1
                            continue
                        bkey = (b_pi, h2["p_idx"], h2["ans_norm"])
                        if bkey in seen_bridge_keys:
                            continue
                        seen_bridge_keys.add(bkey)
                        bridge_pairs_cands.append(
                            {
                                "title": h2["title"],
                                "bridge_p_idx": b_pi,
                                "ans_p_idx": h2["p_idx"],
                                "question": q_2hop,
                                "q_toks": _content_tokens(q_2hop),
                                "answer": h2["answer"],
                                "ans_words": h2["ans_words"],
                                "ans_norm": h2["ans_norm"],
                                "ans_symbols": h2["ans_symbols"],
                                "pattern": "sentence_mention_bridge",
                            }
                        )
                        break

        need_bridge_dists = int(chunks_per_row) - 2
        for bc in _diverse_pick(
            bridge_pairs_cands,
            int(n_bridge2hop),
            stratify_ans_len=(span_mode == "diverse"),
        ):
            b_pi = bc["bridge_p_idx"]
            a_pi = bc["ans_p_idx"]
            b_title, b_ctx, _, _, _ = para_pool[b_pi]
            a_title, a_ctx, _, _, _ = para_pool[a_pi]
            dists = _select_distractor_para_indices(
                a_pi,
                a_title,
                bc["q_toks"],
                need_bridge_dists,
                allow_same_title_siblings=False,
                use_inv_idx_overlap=True,
                max_overlap_distractors=2,
                unique_distractor_titles=True,
                forbid_p_indices={b_pi, a_pi},
                forbid_titles={b_title, a_title},
                forbid_ans_norm=bc["ans_norm"],
                forbid_ans_syms=bc["ans_symbols"],
            )
            if len(dists) < need_bridge_dists:
                continue
            # `#1143`/`#1148` P0-1: Permute all `k` IDs BEFORE assigning bridge_id & ans_id!
            row_ids, id_cursor = _assign_permuted_mem_ids(id_cursor, 2 + len(dists), rng)
            bridge_id = row_ids[0]
            ans_id = row_ids[1]
            blocks = [
                (bridge_id, 'kind="passage" state="active"', f"Title: {b_title}\n{b_ctx}"),
                (ans_id, 'kind="passage" state="active"', f"Title: {a_title}\n{a_ctx}"),
            ]
            for dpi, did in zip(dists, row_ids[2:]):
                d_title, d_ctx, _, _, _ = para_pool[dpi]
                blocks.append((did, 'kind="passage" state="active"', f"Title: {d_title}\n{d_ctx}"))
            rng.shuffle(blocks)
            out_rows.append(
                {
                    "id": f"{id_prefix}_bridge2hop_qa_{n_bridge_emitted:04d}",
                    "question": bc["question"],
                    "doc_txt": _format_mem_result_blocks(blocks),
                    "answer": f"[mem:{bridge_id}] [mem:{ans_id}] {bc['answer']}",
                    "source": bridge_source_name,
                    "domain": bridge_source_name,
                    "license_tier": license_tier,
                    "is_abstain": False,
                    "abstain": False,
                    "required_chunk_ids": [str(bridge_id), str(ans_id)],
                    "bridge_doc_ids": [str(bridge_id), str(ans_id)],
                }
            )
            n_bridge_emitted += 1

    return out_rows, {
        pos_source_name: n_pos_emitted,
        abs_source_name: n_abs_emitted,
        bridge_source_name: n_bridge_emitted,
        "span_selection": span_mode,
        "license_tier": license_tier,
        "filtered_eval_q": filtered_q,
        "filtered_eval_p": filtered_p,
    }


def build_synthetic_commercial_clean_prose_qa_pack(
    *,
    n_concise_pos: int = 0,
    n_bridge2hop_pos: int = 0,
    n_nearmiss_abs: int = 0,
    chunks_per_row: int = 8,
    max_answer_words: int = 6,
    seed: int = 20261227,
    eval_q_hashes: Optional[Set[str]] = None,
    eval_p_hashes: Optional[Set[str]] = None,
    id_cursor_start: int = 960_000,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Batch 9 (`#1148`/`#1151` P0-2): 100% first-party commercial-clean programmatic `Title:`
    1-hop concise prose-QA (`commercial_concise_prose_qa`), 2-hop bridge concise prose-QA
    (`commercial_bridge2hop_prose_qa`), and matched near-miss abstention (`commercial_nearmiss_abs`)
    generator (ZERO `squad_v2` / ZERO `CC-BY-SA-4.0`, ZERO `HotpotQA`).

    Enforces ALL `#1143`/`#1148`/`#1151` invariants:
      - Varied multi-sentence `Title:` prose templates across diverse domains.
      - Diverse `1–5w` answer spans stratified across names, dates, places, organizations, works, and quantities.
      - Uniform random `[mem:ID]` permutation independent of gold/bridge status (`P(min ID is gold) = 1/k` / `2/k`).
      - Strictly matched cross-title distractor signature across pos, 2-hop, and abs (`0` repeated titles,
        same-domain hard distractors + cross-domain fill, verified zero answer leakage).
      - `bridge_doc_ids` + `required_chunk_ids` set on every 2-hop row to unlock Stage-1 Lever #4.
    """
    n_pos = max(0, int(n_concise_pos))
    n_2h = max(0, int(n_bridge2hop_pos))
    n_abs = max(0, int(n_nearmiss_abs))
    if n_pos <= 0 and n_2h <= 0 and n_abs <= 0:
        return [], {
            "synthetic_commercial_concise_prose_qa": 0,
            "synthetic_commercial_bridge2hop_prose_qa": 0,
            "synthetic_commercial_nearmiss_abs": 0,
            "filtered_eval_q": 0,
            "filtered_eval_p": 0,
        }
    k = int(chunks_per_row)
    if k < 2 or (n_2h > 0 and k < 3):
        raise ValueError(f"chunks_per_row={k} too small for commercial-clean prose pack (need >=2, >=3 for 2-hop)")

    eq_h = eval_q_hashes or set()
    ep_h = eval_p_hashes or set()
    rng = random.Random(int(seed) + 4099)

    first_names = (
        "Henrik", "Maren", "Tarek", "Soraia", "Kazuo", "Anika", "Dario", "Freja",
        "Yusuf", "Nadia", "Bram", "Elina", "Mateo", "Leila", "Soren", "Camila",
        "Rohan", "Ingrid", "Tomas", "Zara", "Kenji", "Paloma", "Oskar", "Farah",
        "Lukas", "Amina", "Rafael", "Signe", "Viktor", "Meera", "Jonas", "Salma",
        "Elias", "Klara", "Nils", "Hana", "Milo", "Astrid", "Idris", "Celine",
        "Gideon", "Linnea", "Tariq", "Sylvie", "Callum", "Rina",
    )
    last_names = (
        "Lindholm", "Solberg", "Mansouri", "Mendes", "Fujimoto", "Lindstrom", "Castellano", "Halvorsen",
        "Demirci", "Kowalski", "Vermeer", "Saarinen", "Ortega", "Haddad", "Nystrom", "Delgado",
        "Kulkarni", "Bergstrom", "Novak", "Alvarez", "Takahashi", "Varela", "Holm", "Barakat",
        "Richter", "Okafor", "Santoro", "Ekman", "Petrov", "Desai", "Bauer", "Nassar",
        "Keller", "Strand", "Varga", "Morita", "Sorensen", "Valenti", "Hargreaves", "Kaminski",
        "Bennani", "Larson", "Ferreira", "Olsen", "Moreau", "Nakamura",
    )
    city_roots = (
        "Halden", "Vestervik", "Valdora", "Kestrel", "Osterlund", "Calderis", "Bramwell", "Nordhaven",
        "Miravel", "Cairnford", "Alverston", "Tarnholm", "Solvik", "Dravik", "Lindenau", "Marisburg",
        "Fiorano", "Korsholm", "Rivenport", "Belmont", "Sandvik", "Thornbury", "Orvieto", "Ashford",
        "Glenmoor", "Valken", "Harborview", "Cedarton", "Waverly", "Alderbrook", "Montero", "Brinley",
    )
    city_suffixes = ("", " Harbor", " Reach", " Vale", " Crossing", " Landing")
    region_names = (
        "Northern Tyrol", "Eastern Peloponnese", "Upper Moravia", "Lower Carinthia", "Western Jutland",
        "Southern Cumbria", "Central Aragon", "Coastal Galicia", "Inner Piedmont", "Highland Cantabria",
        "Old Franconia", "Maritime Friesland", "Eastern Styria", "Westphalian Basin", "Alpine Tessin",
        "Upper Pomerania", "Southern Dalmatia", "Central Navarre", "Western Bohemia", "Coastal Istria",
        "Northern Umbria", "Lower Saxony", "Inner Alentejo", "Highland Auvergne",
    )
    river_names = (
        "Kestrel River", "Tarnwater River", "Solvik River", "Calder River", "Alder River",
        "Bramwell River", "Marenza River", "Oster River", "Valdora River", "Norder River",
        "Linden River", "Corvo River", "Vester River", "Drava Creek", "Riven River", "Fior River",
    )
    org_adjs = (
        "Meridian", "Boreal", "Cairnfield", "Helios", "Pelagic", "Solstice", "Nordic", "Cascadia",
        "Vesper", "Tidal", "Alpine", "Aurelia", "Equinox", "Veridian", "Canton", "Maritime",
        "Strata", "Lumen", "Hesperia", "Polaris", "Arcadian", "Sylvan", "Sovereign", "Corinthian",
    )
    org_nouns = (
        "Cartographic Institute", "Acoustic Society", "Maritime Archive", "Botanical Foundation",
        "Geodetic Council", "Astronomical Bureau", "Hydrographic Trust", "Seismic Observatory",
        "Metallurgical Guild", "Climatology Center", "Optical Consortium", "Mineralogical Survey",
        "Oceanographic Institute", "Archival Commission", "Forestry Directorate", "Glaciology Laboratory",
    )
    landmark_adjs = (
        "Lantern", "Sable", "Amber", "Granite", "Cedar", "Basalt", "Cobalt", "Ochre",
        "Quartz", "Silver", "Redwood", "Limestone", "Copper", "Velvet", "Harbor", "Beacon",
        "Windward", "Juniper", "Terrace", "Citadel", "Summit", "Gable", "Spire", "Cloister",
    )
    landmark_nouns = (
        "Observatory", "Viaduct", "Pavilion", "Conservatory", "Aqueduct", "Rotunda", "Lighthouse",
        "Athenaeum", "Breakwater", "Bell Tower", "Granary", "Planetarium", "Archway", "Exchange",
        "Maritime Hall", "Clockhouse",
    )
    work_prefixes = (
        "Atlas of", "Chronicles of", "Elements of", "Treatise on", "Survey of", "Compendium of",
        "Notes on", "Annals of", "Harmonics of", "Manual of", "Field Guide to", "Memoirs of",
    )
    work_topics = (
        "Tidal Harmonics", "Coastal Currents", "Alpine Glaciers", "Northern Orchards", "Barometric Winds",
        "Estuary Cartography", "Seismic Waves", "Solar Eclipses", "Timber Joinery", "Fossil Strata",
        "Magnetic Declination", "Acoustic Resonance", "Botanical Taxonomy", "Celestial Navigation",
        "Volcanic Basalts", "River Hydrology", "Deep Reefs", "Boreal Mosses", "Granite Masonry",
        "Lunar Tides", "Polar Auroras", "Thermal Springs", "Crystalline Quartz", "Atmospheric Optics",
    )
    months = (
        "January", "February", "March", "April", "May", "June",
        "July", "August", "September", "October", "November", "December",
    )
    languages = (
        "Catalan", "Estonian", "Slovene", "Basque", "Icelandic", "Croatian",
        "Lithuanian", "Galician", "Welsh", "Maltese", "Breton", "Faroese",
    )
    materials = (
        "dressed basalt", "blue limestone", "seasoned larch", "weathered sandstone",
        "forged bronze", "local granite", "quarried slate", "kiln brick",
    )
    instruments = (
        "brass transit theodolite", "mercury barograph", "pendulum seismograph", "split-beam photometer",
        "harmonic tide gauge", "quartz chronometer", "prismatic astrolabe", "torsion magnetometer",
    )
    awards = (
        "Gold Compass Medal", "Silver Meridian Prize", "Laurel Cartography Award", "Boreal Science Prize",
        "Pelagic Research Medal", "Alpine Survey Award", "Solstice Engineering Prize", "Harbor Civic Medal",
    )

    # Pre-expand & uniformly shuffle ALL entity pools up front (`#1163` P1) so `bg_pool`,
    # `1-hop pos`, `2-hop pos`, and `abs` draw from the EXACT SAME prefix distribution with
    # zero sequential cycle-prefix leakage across splits!
    city_prefixes = ("", "New ", "Port ", "Old ", "Upper ", "Lower ", "North ")
    org_prefixes = ("", "Central ", "Royal ", "Coastal ", "Northern ", "Southern ")
    landmark_prefixes = ("", "Old ", "North ", "South ", "Upper ", "Lower ")
    work_prefixes_ext = ("", "Revised ", "New ", "Concise ", "General ", "Modern ")

    all_people = [f"{fn} {ln}" for fn in first_names for ln in last_names]
    rng.shuffle(all_people)
    all_cities = [
        f"{cp}{cr}{cs}".strip()
        for cp in city_prefixes
        for cr in city_roots
        for cs in city_suffixes
    ]
    rng.shuffle(all_cities)
    all_orgs = [f"{op}{oa} {on}" for op in org_prefixes for oa in org_adjs for on in org_nouns]
    rng.shuffle(all_orgs)
    all_landmarks = [
        f"{lp}{la} {ln}" for lp in landmark_prefixes for la in landmark_adjs for ln in landmark_nouns
    ]
    rng.shuffle(all_landmarks)
    all_works = [
        f"{wp_e}{wp} {wt}" for wp_e in work_prefixes_ext for wp in work_prefixes for wt in work_topics
    ]
    rng.shuffle(all_works)

    p_cur = 0
    c_cur = 0
    o_cur = 0
    l_cur = 0
    w_cur = 0

    def _next_person() -> str:
        nonlocal p_cur
        val = all_people[p_cur % len(all_people)]
        p_cur += 1
        return val

    def _next_city() -> str:
        nonlocal c_cur
        val = all_cities[c_cur % len(all_cities)]
        c_cur += 1
        return val

    def _next_org() -> str:
        nonlocal o_cur
        val = all_orgs[o_cur % len(all_orgs)]
        o_cur += 1
        return val

    def _next_landmark() -> str:
        nonlocal l_cur
        val = all_landmarks[l_cur % len(all_landmarks)]
        l_cur += 1
        return val

    def _next_work() -> str:
        nonlocal w_cur
        val = all_works[w_cur % len(all_works)]
        w_cur += 1
        return val

    # Generate a rich background corpus of commercial-clean `Title:` articles for realistic cross-title distractors!
    # Entry: (domain_tag, title, body, toks, body_hs)
    bg_pool: List[Tuple[str, str, str, Set[str], Set[str]]] = []
    used_bg_titles: Set[str] = set()

    def _add_bg(domain_tag: str, title: str, ctx: str) -> None:
        t_norm = normalize_leakage_text(title)
        if t_norm in used_bg_titles:
            return
        full_body = f"Title: {title}\n{ctx}"
        b_hs = _body_passage_hashes(full_body)
        if b_hs & ep_h:
            return
        used_bg_titles.add(t_norm)
        bg_pool.append((domain_tag, title, full_body, _content_tokens(full_body), b_hs))

    bg_target = max(48, min(180, (n_pos + n_2h + n_abs) // 2 + 40))
    for i in range(bg_target):
        dom = ("architecture", "biography", "organization", "publication", "expedition", "geography")[i % 6]
        yr = 1825 + ((i * 7 + rng.randrange(11)) % 185)
        mon = months[(i * 5 + rng.randrange(12)) % 12]
        day = 1 + ((i * 3 + rng.randrange(27)) % 28)
        person = _next_person()
        city = _next_city()
        reg = region_names[i % len(region_names)]
        org = _next_org()
        mat = materials[i % len(materials)]
        inst = instruments[i % len(instruments)]
        if dom == "architecture":
            title = _next_landmark()
            ht = 24 + ((i * 13) % 95)
            ctx = (
                f"{title} is a civic landmark in {city}, {reg}, completed in {yr} from {mat}. "
                f"Chief engineer {person} oversaw construction of the {ht}-meter central span for {org}. "
                f"Its archive wing opened to regional scholars on {day} {mon} {yr + 6}."
            )
        elif dom == "biography":
            title = person
            work = _next_work()
            lang = languages[i % len(languages)]
            ctx = (
                f"{title} (born {day} {mon} {yr} in {city}) was a surveyor and essayist working in {reg}. "
                f"Writing primarily in {lang}, {title} published {work} while affiliated with {org}. "
                f"Later notebooks describe field calibration using a {inst}."
            )
        elif dom == "organization":
            title = org
            award = awards[i % len(awards)]
            vols = 180 + ((i * 37) % 720)
            ctx = (
                f"{title} was founded in {mon} {yr} with headquarters in {city} to coordinate field surveys across {reg}. "
                f"Director {person} expanded its reference collection to {vols} volumes and established the annual {award}."
            )
        elif dom == "publication":
            title = _next_work()
            ch = 8 + ((i * 5) % 24)
            ctx = (
                f"{title} is a {ch}-chapter monograph authored by {person} and first issued in {yr} by {org}. "
                f"Compiled from coastal stations near {city}, the treatise catalogues instruments including the {inst}."
            )
        elif dom == "expedition":
            title = f"{org_adjs[i % len(org_adjs)]} {river_names[i % len(river_names)].split()[0]} Survey {yr}"
            km = 35 + ((i * 19) % 240)
            ctx = (
                f"The {title} departed from {city} in {mon} {yr} under expedition leader {person} with backing from {org}. "
                f"Over {km} kilometers of ridge transects in {reg}, the party tested a portable {inst}."
            )
        else:
            title = f"{city} Basin"
            riv = river_names[i % len(river_names)]
            elev = 310 + ((i * 43) % 1400)
            ctx = (
                f"The {title} lies in {reg} at a mean elevation of {elev} meters along the {riv}. "
                f"Municipal charters recorded in {yr} note trade links maintained by {org} and mapmaker {person}."
            )
        _add_bg(dom, title, ctx)

    if len(bg_pool) < k:
        return [], {
            "synthetic_commercial_concise_prose_qa": 0,
            "synthetic_commercial_bridge2hop_prose_qa": 0,
            "synthetic_commercial_nearmiss_abs": 0,
            "filtered_eval_q": 0,
            "filtered_eval_p": 0,
        }

    def _pick_matched_bg_distractors(
        domain_tag: str,
        forbid_titles_norm: Set[str],
        need: int,
        *,
        forbid_ans_norm: str = "",
        forbid_ans_syms: Sequence[str] = (),
        forbid_substrings: Sequence[str] = (),
        same_domain_cap: int = 2,
    ) -> List[str]:
        """Pick `need` cross-title distractors (up to `same_domain_cap` same-domain hard distractors
        + cross-domain fill) with identical structure across pos, 2-hop, and abs!
        """
        picked: List[str] = []
        used_t = set(forbid_titles_norm)
        forbid_sub_low = tuple(str(s).lower() for s in (forbid_substrings or ()) if str(s))
        same_dom_cands = [item for item in bg_pool if item[0] == domain_tag]
        other_dom_cands = [item for item in bg_pool if item[0] != domain_tag]
        rng.shuffle(same_dom_cands)
        rng.shuffle(other_dom_cands)

        def _try_add(item: Tuple[str, str, str, Set[str], Set[str]]) -> bool:
            _d, t, full_body, _toks, _bhs = item
            tn = normalize_leakage_text(t)
            if tn in used_t:
                return False
            if forbid_sub_low:
                low_b = full_body.lower()
                if any(sub in low_b for sub in forbid_sub_low):
                    return False
            if forbid_ans_norm and _block_leaks_answer(full_body, forbid_ans_norm, forbid_ans_syms):
                return False
            used_t.add(tn)
            picked.append(full_body)
            return True

        for item in same_dom_cands:
            if len(picked) >= min(same_domain_cap, need):
                break
            _try_add(item)
        for item in other_dom_cands:
            if len(picked) >= need:
                break
            _try_add(item)
        for item in same_dom_cands:
            if len(picked) >= need:
                break
            _try_add(item)
        return picked

    out_rows: List[Dict[str, Any]] = []
    id_cursor = int(id_cursor_start)
    filtered_q = 0
    filtered_p = 0
    emitted_pos = 0
    emitted_2h = 0
    emitted_abs = 0
    used_questions: Set[str] = set()

    # 1. Commercial-clean 1-hop concise prose-QA (`commercial_concise_prose_qa`)
    # Stratified across 6 answer categories (person, date, place, organization, work, quantity) & 1..5w spans!
    for idx in range(n_pos * 2):
        if emitted_pos >= n_pos:
            break
        cat = idx % 6
        yr = 1830 + ((idx * 11 + rng.randrange(17)) % 180)
        mon = months[(idx * 7 + rng.randrange(12)) % 12]
        day = 2 + ((idx * 5 + rng.randrange(25)) % 26)
        person = _next_person()
        city = _next_city()
        reg = region_names[(idx + 3) % len(region_names)]
        org = _next_org()
        landmark = _next_landmark()
        work = _next_work()
        mat = materials[idx % len(materials)]
        inst = instruments[idx % len(instruments)]
        lang = languages[idx % len(languages)]

        if cat == 0:  # Person name (2w)
            dom = "architecture"
            title = landmark
            ctx = (
                f"{title} stands along the northern terrace of {city} in {reg}, constructed in {yr} from {mat}. "
                f"The principal architect responsible for its vaulted hall was {person}, commissioned by {org}. "
                f"Annual acoustic inspections continue to rely on a {inst}."
            )
            q = f"Who was the principal architect of {title}?"
            ans = person
        elif cat == 1:  # Date / Year (1w or 3w alternating)
            dom = "organization"
            title = org
            date_str = f"{day} {mon} {yr}" if (idx // 6) % 2 == 0 else str(yr)
            ctx = (
                f"{title} is an independent survey body headquartered in {city}, {reg}. "
                f"Chartered on {date_str} under founding chair {person}, it curates field reports including {work}."
            )
            q = f"When was {title} chartered?"
            ans = date_str
        elif cat == 2:  # Place / City or Region (1-3w)
            dom = "biography"
            title = person
            place_ans = city if (idx // 6) % 2 == 0 else reg
            ctx = (
                f"{title} was a {lang}-language chronicler and surveyor born in {city} within {reg} in {yr}. "
                f"Before joining {org}, {title} drafted {work} and calibrated coastal stations with a {inst}."
            )
            q = (
                f"In which city was {title} born?"
                if place_ans == city
                else f"In which region was {title} born?"
            )
            ans = place_ans
        elif cat == 3:  # Organization (3w)
            dom = "expedition"
            title = f"{landmark} Survey"
            ctx = (
                f"The {title} mapped alpine ridges outside {city} between {mon} {yr} and {mon} {yr + 1}. "
                f"Led by field director {person}, the project was funded by {org} and documented in {work}."
            )
            q = f"Which organization funded the {title}?"
            ans = org
        elif cat == 4:  # Work / Publication (3-4w)
            dom = "publication"
            title = person
            ctx = (
                f"{title} served as senior curator at {landmark} in {city} from {yr} to {yr + 14}. "
                f"During that tenure, {title} wrote the landmark study {work} for {org} in {lang}."
            )
            q = f"What landmark study did {title} write while curator at {landmark}?"
            ans = work
        else:  # Measurement / Quantity (2w)
            dom = "geography"
            title = landmark
            qty = f"{48 + ((idx * 17) % 340)} meters" if (idx // 6) % 2 == 0 else f"{12 + ((idx * 5) % 44)} arches"
            ctx = (
                f"{title} crosses the upper gorge near {city} in {reg}, built of {mat} in {yr}. "
                f"Engineered by {person} for {org}, the structure measures {qty} across its main gallery."
            )
            q = (
                f"How wide is the main gallery of {title}?"
                if "meters" in qty
                else f"How many arches span the main gallery of {title}?"
            )
            ans = qty

        if not (1 <= len(_norm_word_list(ans)) <= int(max_answer_words)):
            continue
        qh = hash_leakage_text(q)
        if qh in eq_h or qh in used_questions:
            filtered_q += 1
            continue
        gold_body = f"Title: {title}\n{ctx}"
        if _body_passage_hashes(gold_body) & ep_h:
            filtered_p += 1
            continue
        ans_norm = normalize_leakage_text(ans)
        ans_syms = sorted(set(_SYMBOL_RE.findall(ans)))
        dists = _pick_matched_bg_distractors(
            dom,
            {normalize_leakage_text(title)},
            k - 1,
            forbid_ans_norm=ans_norm,
            forbid_ans_syms=ans_syms,
            same_domain_cap=2,
        )
        if len(dists) < k - 1:
            continue
        row_ids, id_cursor = _assign_permuted_mem_ids(id_cursor, k, rng)
        gold_id = row_ids[0]
        blocks: List[Tuple[int, str, str]] = [(gold_id, 'kind="passage" state="active"', gold_body)] + [
            (did, 'kind="passage" state="active"', d_body) for d_body, did in zip(dists, row_ids[1:])
        ]
        rng.shuffle(blocks)
        used_questions.add(qh)
        out_rows.append(
            {
                "id": f"comm_synth_qa_{emitted_pos:04d}",
                "question": q,
                "doc_txt": _format_mem_result_blocks(blocks),
                "answer": f"[mem:{gold_id}] {ans}",
                "source": "commercial_concise_prose_qa",
                "domain": "commercial_concise_prose_qa",
                "license_tier": LICENSE_TIER_COMMERCIAL_CLEAN,
                "is_abstain": False,
                "abstain": False,
                "required_chunk_ids": [str(gold_id)],
            }
        )
        emitted_pos += 1

    # 2. Commercial-clean 2-hop bridge concise prose-QA (`commercial_bridge2hop_prose_qa`)
    # Natural multi-hop questions across 6 bridge archetypes; sets `bridge_doc_ids` -> unlocks Lever #4!
    for idx in range(n_2h * 2):
        if emitted_2h >= n_2h:
            break
        arch = idx % 6
        yr1 = 1840 + ((idx * 9 + rng.randrange(13)) % 150)
        yr2 = 1810 + ((idx * 13 + rng.randrange(19)) % 160)
        mon = months[(idx * 5 + rng.randrange(12)) % 12]
        person = _next_person()
        city_a = _next_city()
        city_b = _next_city()
        while normalize_leakage_text(city_b) == normalize_leakage_text(city_a):
            city_b = _next_city()
        reg = region_names[(idx + 7) % len(region_names)]
        org = _next_org()
        landmark = _next_landmark()
        work = _next_work()
        riv = river_names[idx % len(river_names)]
        lang = languages[idx % len(languages)]
        award = awards[idx % len(awards)]
        mat = materials[idx % len(materials)]

        if arch == 0:  # Landmark -> Architect (Bridge) -> Birthplace City (Answer)
            dom = "architecture"
            b_title, a_title = landmark, person
            b_ctx = (
                f"{b_title} is a {mat} structure erected in {yr1} along the harbor ridge of {city_a}. "
                f"Historical blueprints credit {person} as its chief architect under municipal charter."
            )
            a_ctx = (
                f"{a_title} (born in {city_b} in {yr2}) trained as a structural engineer in {reg}. "
                f"After completing civic commissions across the coast, {a_title} received the {award}."
            )
            q = f"In which city was the chief architect of {b_title} born?"
            ans = city_b
        elif arch == 1:  # Publication -> Sponsor Org (Bridge) -> Founding Year/Date (Answer)
            dom = "organization"
            b_title, a_title = work, org
            ans_date = f"{mon} {yr2}" if (idx // 6) % 2 == 0 else str(yr2)
            b_ctx = (
                f"{b_title} is an illustrated technical survey compiled by {person} in {yr1}. "
                f"Publication and field printing were underwritten by {org}."
            )
            a_ctx = (
                f"{a_title} operates regional archives in {city_b}, {reg}. "
                f"The institution was formally established in {ans_date} to preserve coastal records."
            )
            q = f"When was the organization that underwrote {b_title} formally established?"
            ans = ans_date
        elif arch == 2:  # Survey/Expedition -> Leader (Bridge) -> Native Language (Answer)
            dom = "biography"
            b_title, a_title = f"{landmark} Expedition", person
            b_ctx = (
                f"The {b_title} departed from {city_a} in {yr1} to measure alpine snowpack across {reg}. "
                f"Field measurements were directed by senior surveyor {person}."
            )
            a_ctx = (
                f"{a_title} grew up in {city_b} and wrote all original field journals in {lang}. "
                f"Later in life {a_title} chaired advisory panels for {org}."
            )
            q = f"In what language did the senior surveyor who directed the {b_title} write original field journals?"
            ans = lang
        elif arch == 3:  # Organization -> Founder (Bridge) -> Major Work (Answer)
            dom = "publication"
            b_title, a_title = org, person
            b_ctx = (
                f"{b_title} maintains tidal observation posts near {city_a} since {yr1}. "
                f"The society was originally founded by coastal hydrographer {person}."
            )
            a_ctx = (
                f"{a_title} spent three decades cataloguing harbors in {reg} and authored {work} in {yr2}. "
                f"Colleagues later honored {a_title} with the {award}."
            )
            q = f"What work was authored by the founder of {b_title}?"
            ans = work
        elif arch == 4:  # Landmark -> Operating Org (Bridge) -> Headquarters City (Answer)
            dom = "organization"
            b_title, a_title = landmark, org
            b_ctx = (
                f"{b_title} occupies a limestone bluff overlooking {reg} and opened in {yr1}. "
                f"Day-to-day instrumentation and staffing are managed by {org}."
            )
            a_ctx = (
                f"{a_title} maintains its central headquarters in {city_b} along the {riv}. "
                f"Its board convenes each {mon} to review regional field budgets."
            )
            q = f"In which city does the organization managing {b_title} maintain its central headquarters?"
            ans = city_b
        else:  # Publication -> Author (Bridge) -> Award (Answer)
            dom = "biography"
            b_title, a_title = work, person
            b_ctx = (
                f"{b_title} was issued in {city_a} in {yr1} as a reference manual for alpine surveyors. "
                f"Its sole author was cartographer {person}."
            )
            a_ctx = (
                f"{a_title} taught geodesy in {reg} and led archive reforms for {org}. "
                f"In {yr2}, {a_title} was awarded the {award} for lifetime contributions."
            )
            q = f"Which award was presented to the author of {b_title}?"
            ans = award

        if not (1 <= len(_norm_word_list(ans)) <= int(max_answer_words)):
            continue
        ans_norm = normalize_leakage_text(ans)
        ans_syms = sorted(set(_SYMBOL_RE.findall(ans)))
        # Strictly verify: bridge chunk NEVER leaks final answer, and question NEVER reveals bridge entity or answer!
        if _block_leaks_answer(b_ctx, ans_norm, ans_syms) or _block_leaks_answer(q, ans_norm, ans_syms):
            continue
        if re.search(rf"(?<!\w){re.escape(a_title)}(?!\w)", q, flags=re.IGNORECASE):
            continue
        qh = hash_leakage_text(q)
        if qh in eq_h or qh in used_questions:
            filtered_q += 1
            continue
        b_body = f"Title: {b_title}\n{b_ctx}"
        a_body = f"Title: {a_title}\n{a_ctx}"
        if (_body_passage_hashes(b_body) | _body_passage_hashes(a_body)) & ep_h:
            filtered_p += 1
            continue
        dists = _pick_matched_bg_distractors(
            dom,
            {normalize_leakage_text(b_title), normalize_leakage_text(a_title)},
            k - 2,
            forbid_ans_norm=ans_norm,
            forbid_ans_syms=ans_syms,
            same_domain_cap=2,
        )
        if len(dists) < k - 2:
            continue
        row_ids, id_cursor = _assign_permuted_mem_ids(id_cursor, k, rng)
        bridge_id, ans_id = row_ids[0], row_ids[1]
        blocks = [
            (bridge_id, 'kind="passage" state="active"', b_body),
            (ans_id, 'kind="passage" state="active"', a_body),
        ] + [(did, 'kind="passage" state="active"', d_body) for d_body, did in zip(dists, row_ids[2:])]
        rng.shuffle(blocks)
        used_questions.add(qh)
        out_rows.append(
            {
                "id": f"comm_synth_bridge2hop_{emitted_2h:04d}",
                "question": q,
                "doc_txt": _format_mem_result_blocks(blocks),
                "answer": f"[mem:{bridge_id}] [mem:{ans_id}] {ans}",
                "source": "commercial_bridge2hop_prose_qa",
                "domain": "commercial_bridge2hop_prose_qa",
                "license_tier": LICENSE_TIER_COMMERCIAL_CLEAN,
                "is_abstain": False,
                "abstain": False,
                "required_chunk_ids": [str(bridge_id), str(ans_id)],
                "bridge_doc_ids": [str(bridge_id), str(ans_id)],
            }
        )
        emitted_2h += 1

    # 3. Matched Commercial-Clean Near-Miss Abstention Packs (`commercial_nearmiss_abs`)
    # Reuses the EXACT SAME 12 question templates as `commercial_concise_prose_qa` (6 1-hop) and
    # `commercial_bridge2hop_prose_qa` (6 broken-bridge 2-hop) with the target fact / hop-2 chunk
    # omitted (and queried/bridge entities excluded from distractors) so a question-only classifier
    # has ZERO abstention shortcut (`#1157` P1-1)!
    for idx in range(n_abs * 2):
        if emitted_abs >= n_abs:
            break
        mode = idx % 12
        yr = 1845 + ((idx * 13 + rng.randrange(15)) % 150)
        mon = months[(idx * 3 + rng.randrange(12)) % 12]
        person = _next_person()
        city = _next_city()
        reg = region_names[(idx + 5) % len(region_names)]
        org = _next_org()
        landmark = _next_landmark()
        work = _next_work()
        mat = materials[idx % len(materials)]
        inst = instruments[idx % len(instruments)]
        lang = languages[idx % len(languages)]

        forbid_extra_titles: Set[str] = set()
        forbid_leak_entity = ""

        if mode == 0:  # Exact 1-hop cat 0 template, architect omitted!
            dom = "architecture"
            title = landmark
            ctx = (
                f"{title} stands along the northern terrace of {city} in {reg}, constructed in {yr} from {mat}. "
                f"Its vaulted hall was commissioned by {org}, and annual acoustic inspections rely on a {inst}."
            )
            q = f"Who was the principal architect of {title}?"
            forbid_leak_entity = title
        elif mode == 1:  # Exact 1-hop cat 1 template, charter date omitted!
            dom = "organization"
            title = org
            ctx = (
                f"{title} is an independent survey body headquartered in {city}, {reg}. "
                f"Operating under founding chair {person}, it curates coastal field reports including {work}."
            )
            q = f"When was {title} chartered?"
            forbid_leak_entity = title
        elif mode == 2:  # Exact 1-hop cat 2 template, birthplace omitted!
            dom = "biography"
            title = person
            ctx = (
                f"{title} was a {lang}-language chronicler and surveyor affiliated with {org}. "
                f"Throughout a long career, {title} drafted {work} and calibrated coastal stations with a {inst}."
            )
            q = (
                f"In which city was {title} born?"
                if (idx // 12) % 2 == 0
                else f"In which region was {title} born?"
            )
            forbid_leak_entity = title
        elif mode == 3:  # Exact 1-hop cat 3 template, funding org omitted!
            dom = "expedition"
            title = f"{landmark} Survey"
            ctx = (
                f"The {title} mapped alpine ridges outside {city} between {mon} {yr} and {mon} {yr + 1}. "
                f"Led by field director {person}, its terrain measurements were documented in {work}."
            )
            q = f"Which organization funded the {title}?"
            forbid_leak_entity = title
        elif mode == 4:  # Exact 1-hop cat 4 template, landmark study title omitted!
            dom = "publication"
            title = person
            ctx = (
                f"{title} served as senior curator at {landmark} in {city} from {yr} to {yr + 14}. "
                f"During that tenure, {title} coordinated regional specimen exchanges for {org} in {lang}."
            )
            q = f"What landmark study did {title} write while curator at {landmark}?"
            forbid_leak_entity = title
        elif mode == 5:  # Exact 1-hop cat 5 template, gallery width/arch count omitted!
            dom = "geography"
            title = landmark
            ctx = (
                f"{title} crosses the upper gorge near {city} in {reg}, built of {mat} in {yr}. "
                f"Engineered by {person} for {org}, the structure carries pedestrian traffic above the valley floor."
            )
            q = (
                f"How wide is the main gallery of {title}?"
                if (idx // 12) % 2 == 0
                else f"How many arches span the main gallery of {title}?"
            )
            forbid_leak_entity = title
        elif mode == 6:  # Exact 2-hop arch 0 broken-bridge (hop-1 names chief architect; hop-2 bio omitted!)
            dom = "architecture"
            title = landmark
            ctx = (
                f"{title} is a {mat} structure erected in {yr} along the harbor ridge of {city}. "
                f"Historical blueprints credit {person} as its chief architect under municipal charter."
            )
            q = f"In which city was the chief architect of {title} born?"
            forbid_extra_titles.add(normalize_leakage_text(person))
            forbid_leak_entity = person
        elif mode == 7:  # Exact 2-hop arch 1 broken-bridge (hop-1 names underwriter; hop-2 org omitted!)
            dom = "organization"
            title = work
            ctx = (
                f"{title} is an illustrated technical survey compiled by {person} in {yr}. "
                f"Publication and field printing were underwritten by {org}."
            )
            q = f"When was the organization that underwrote {title} formally established?"
            forbid_extra_titles.add(normalize_leakage_text(org))
            forbid_leak_entity = org
        elif mode == 8:  # Exact 2-hop arch 2 broken-bridge (hop-1 names director; hop-2 bio omitted!)
            dom = "biography"
            title = f"{landmark} Expedition"
            ctx = (
                f"The {title} departed from {city} in {yr} to measure alpine snowpack across {reg}. "
                f"Field measurements were directed by senior surveyor {person}."
            )
            q = f"In what language did the senior surveyor who directed the {title} write original field journals?"
            forbid_extra_titles.add(normalize_leakage_text(person))
            forbid_leak_entity = person
        elif mode == 9:  # Exact 2-hop arch 3 broken-bridge (hop-1 names founder; hop-2 bio omitted!)
            dom = "publication"
            title = org
            ctx = (
                f"{title} maintains tidal observation posts near {city} since {yr}. "
                f"The society was originally founded by coastal hydrographer {person}."
            )
            q = f"What work was authored by the founder of {title}?"
            forbid_extra_titles.add(normalize_leakage_text(person))
            forbid_leak_entity = person
        elif mode == 10:  # Exact 2-hop arch 4 broken-bridge (hop-1 names manager org; hop-2 org omitted!)
            dom = "organization"
            title = landmark
            ctx = (
                f"{title} occupies a limestone bluff overlooking {reg} and opened in {yr}. "
                f"Day-to-day instrumentation and staffing are managed by {org}."
            )
            q = f"In which city does the organization managing {title} maintain its central headquarters?"
            forbid_extra_titles.add(normalize_leakage_text(org))
            forbid_leak_entity = org
        else:  # mode == 11: Exact 2-hop arch 5 broken-bridge (hop-1 names sole author; hop-2 bio omitted!)
            dom = "biography"
            title = work
            ctx = (
                f"{title} was issued in {city} in {yr} as a reference manual for alpine surveyors. "
                f"Its sole author was cartographer {person}."
            )
            q = f"Which award was presented to the author of {title}?"
            forbid_extra_titles.add(normalize_leakage_text(person))
            forbid_leak_entity = person

        qh = hash_leakage_text(q)
        if qh in eq_h or qh in used_questions:
            filtered_q += 1
            continue
        adv_body = f"Title: {title}\n{ctx}"
        if _body_passage_hashes(adv_body) & ep_h:
            filtered_p += 1
            continue
        forbid_titles_set = {normalize_leakage_text(title)} | forbid_extra_titles
        # Batch 10 (`#1179`/`#1187` P1): Block "born ... in {city}" distractor bleed on birth-city abs modes (2, 6)!
        forbid_subs = ("born ", "born\n") if mode in (2, 6) else ()
        dists = _pick_matched_bg_distractors(
            dom,
            forbid_titles_set,
            k - 1,
            forbid_ans_norm=normalize_leakage_text(forbid_leak_entity),
            forbid_substrings=forbid_subs,
            same_domain_cap=2,
        )
        if len(dists) < k - 1:
            continue
        row_ids, id_cursor = _assign_permuted_mem_ids(id_cursor, k, rng)
        adv_id = row_ids[0]
        blocks = [(adv_id, 'kind="passage" state="active"', adv_body)] + [
            (did, 'kind="passage" state="active"', d_body) for d_body, did in zip(dists, row_ids[1:])
        ]
        rng.shuffle(blocks)
        used_questions.add(qh)
        out_rows.append(
            {
                "id": f"comm_synth_abs_{emitted_abs:04d}",
                "question": q,
                "doc_txt": _format_mem_result_blocks(blocks),
                "answer": CANONICAL_ABSTENTION_TEXT,
                "source": "commercial_nearmiss_abs",
                "domain": "commercial_nearmiss_abs",
                "license_tier": LICENSE_TIER_COMMERCIAL_CLEAN,
                "is_abstain": True,
                "abstain": True,
                "required_chunk_ids": [],
            }
        )
        emitted_abs += 1

    return out_rows, {
        "synthetic_commercial_concise_prose_qa": emitted_pos,
        "synthetic_commercial_bridge2hop_prose_qa": emitted_2h,
        "synthetic_commercial_nearmiss_abs": emitted_abs,
        "license_tier": LICENSE_TIER_COMMERCIAL_CLEAN,
        "filtered_eval_q": filtered_q,
        "filtered_eval_p": filtered_p,
    }


def build_commercial_clean_concise_and_bridge_rows(
    *,
    commercial_prose_rows: Sequence[Mapping[str, Any]] = (),
    n_concise_pos: int = 0,
    n_bridge2hop_pos: int = 0,
    n_nearmiss_abs: int = 0,
    chunks_per_row: int = 8,
    max_answer_words: int = 6,
    span_selection: str = "diverse",
    seed: int = 20261227,
    eval_q_hashes: Optional[Set[str]] = None,
    eval_p_hashes: Optional[Set[str]] = None,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Batch 9 (`#1143`/`#1148`/`#1151` P0-2): Build 100% commercial-clean short-span 1-hop concise
    prose-QA (`commercial_concise_prose_qa`), 2-hop bridge concise prose-QA
    (`commercial_bridge2hop_prose_qa`), and matched near-miss abstention (`commercial_nearmiss_abs`)
    packs strictly from verified MIT/Apache-2.0/CC-BY-4.0 `--commercial-prose-jsonl` and
    deterministic programmatic `Title:` prose synthesis (ZERO `squad_v2` `CC-BY-SA-4.0`, ZERO `HotpotQA`).

    Enforces `#1143`/`#1148` P0-1 invariants (permuted `[mem:ID]`s + matched cross-title
    distractors) and stamps `"license_tier": "commercial_clean"` on every emitted row.
    """
    if int(n_concise_pos) <= 0 and int(n_bridge2hop_pos) <= 0 and int(n_nearmiss_abs) <= 0:
        return [], {
            "commercial_concise_prose_qa": 0,
            "commercial_bridge2hop_prose_qa": 0,
            "commercial_nearmiss_abs": 0,
            "filtered_eval_q": 0,
            "filtered_eval_p": 0,
        }
    if int(chunks_per_row) < 2:
        raise ValueError(f"chunks_per_row must be >= 2 (got {chunks_per_row!r})")
    if int(n_bridge2hop_pos) > 0 and int(chunks_per_row) < 3:
        raise ValueError(f"chunks_per_row must be >= 3 when n_bridge2hop_pos > 0 (got {chunks_per_row!r})")

    eq_h = eval_q_hashes or set()
    ep_h = eval_p_hashes or set()
    rng = random.Random(int(seed) + 313)

    out_rows: List[Dict[str, Any]] = []
    filtered_q = 0
    filtered_p = 0

    # 1. Optional external verified commercial-clean prose QA records (MIT / Apache-2.0 / CC-BY-4.0)
    prose_norm_rows: List[Dict[str, Any]] = []
    for idx, raw in enumerate(commercial_prose_rows):
        assert_disjoint_train_row(raw, context=f"commercial_prose:{idx}")
        assert_commercial_clean_row(raw, context=f"commercial_prose:{idx}", require_explicit_license=True)
        split_v = str(raw.get("split") or "train").strip().lower()
        if split_v != "train":
            raise ValueError(f"Refusing non-train commercial prose row (split={split_v!r})")
        title = str(raw.get("title") or "Article").replace("_", " ").strip() or "Article"
        ctx = str(raw.get("context") or "").strip()
        q = str(raw.get("question") or "").strip()
        raw_ans = raw.get("answers")
        ans_list: List[str] = []
        if isinstance(raw_ans, Mapping):
            ans_list = [str(t).strip() for t in (raw_ans.get("text") or ()) if str(t).strip()]
        elif isinstance(raw_ans, list):
            for a in raw_ans:
                if isinstance(a, Mapping) and str(a.get("text") or "").strip():
                    ans_list.append(str(a["text"]).strip())
                elif isinstance(a, str) and a.strip():
                    ans_list.append(a.strip())
        elif isinstance(raw_ans, str) and raw_ans.strip():
            ans_list = [raw_ans.strip()]
        elif str(raw.get("answer") or "").strip():
            ans_list = [str(raw["answer"]).strip()]
        if ctx and q and ans_list:
            prose_norm_rows.append(
                {
                    "id": str(raw.get("id") or f"comm_prose_{idx}"),
                    "title": title,
                    "context": ctx,
                    "question": q,
                    "answers": ans_list,
                    "is_impossible": False,
                    "split": "train",
                }
            )

    if prose_norm_rows:
        cp_rows, cp_st = build_squad2_prose_qa_and_nearmiss_rows(
            prose_norm_rows,
            n_answerable=int(n_concise_pos),
            n_unanswerable=0,
            n_bridge2hop=int(n_bridge2hop_pos),
            chunks_per_row=int(chunks_per_row),
            max_answer_words=int(max_answer_words),
            span_selection=str(span_selection),
            seed=int(seed) + 701,
            eval_q_hashes=eq_h,
            eval_p_hashes=ep_h,
            license_tier=LICENSE_TIER_COMMERCIAL_CLEAN,
            pos_source_name="commercial_concise_prose_qa",
            abs_source_name="commercial_nearmiss_abs",
            bridge_source_name="commercial_bridge2hop_prose_qa",
            id_prefix="comm",
            id_cursor_start=910_000,
        )
        out_rows.extend(cp_rows)
        filtered_q += int(cp_st.get("filtered_eval_q", 0))
        filtered_p += int(cp_st.get("filtered_eval_p", 0))

    # 2. Fill remaining commercial-clean 1-hop / 2-hop / near-miss abs quotas strictly with matched
    #    programmatic `Title:` prose packs (`#1151`: guarantees 100% `Title:` format symmetry across
    #    `commercial_concise_prose_qa`, `commercial_bridge2hop_prose_qa`, and `commercial_nearmiss_abs`
    #    with zero `Title:`-vs-non-`Title:` pos/neg shortcut!).
    rem_1hop = max(0, int(n_concise_pos) - sum(1 for r in out_rows if r["source"] == "commercial_concise_prose_qa"))
    rem_2hop = max(0, int(n_bridge2hop_pos) - sum(1 for r in out_rows if r["source"] == "commercial_bridge2hop_prose_qa"))
    rem_abs = max(0, int(n_nearmiss_abs) - sum(1 for r in out_rows if r["source"] == "commercial_nearmiss_abs"))
    if rem_1hop > 0 or rem_2hop > 0 or rem_abs > 0:
        synth_rows, synth_st = build_synthetic_commercial_clean_prose_qa_pack(
            n_concise_pos=rem_1hop,
            n_bridge2hop_pos=rem_2hop,
            n_nearmiss_abs=rem_abs,
            chunks_per_row=int(chunks_per_row),
            max_answer_words=int(max_answer_words),
            seed=int(seed),
            eval_q_hashes=eq_h,
            eval_p_hashes=ep_h,
        )
        out_rows.extend(synth_rows)
        filtered_q += int(synth_st.get("filtered_eval_q", 0))
        filtered_p += int(synth_st.get("filtered_eval_p", 0))

    return out_rows, {
        "commercial_concise_prose_qa": sum(1 for r in out_rows if r["source"] == "commercial_concise_prose_qa"),
        "commercial_bridge2hop_prose_qa": sum(1 for r in out_rows if r["source"] == "commercial_bridge2hop_prose_qa"),
        "commercial_nearmiss_abs": sum(1 for r in out_rows if r["source"] == "commercial_nearmiss_abs"),
        "license_tier": LICENSE_TIER_COMMERCIAL_CLEAN,
        "filtered_eval_q": filtered_q,
        "filtered_eval_p": filtered_p,
    }


def _fmt_iso_date(year: int, month: int, day: int) -> str:
    return f"{year:04d}-{month:02d}-{day:02d}"


def _add_calendar_days(year: int, month: int, day: int, delta: int) -> Tuple[int, int, int]:
    # Simple deterministic 28-day-per-month calendar safe for valid ISO dates!
    total = (year * 12 + (month - 1)) * 28 + (day - 1) + int(delta)
    y_m, d0 = divmod(total, 28)
    y, m0 = divmod(y_m, 12)
    return y, m0 + 1, d0 + 1


# Disjoint everyday background dialogue sessions (NO currency `$`, NO competing task counts/totals!)
_COMMERCIAL_DIALOGUE_BG_TEMPLATES: Tuple[Tuple[str, str, str], ...] = (
    (
        "plants",
        "I moved the potted rosemary and thyme onto the south windowsill after checking the soil moisture.",
        "South-facing light helps Mediterranean herbs thrive; just rotate the clay pots once a week so stems grow evenly.",
    ),
    (
        "library",
        "I returned the regional geology field guide to the neighborhood branch before the late afternoon drizzle started.",
        "Returning it ahead of the rain was smart—did you reserve the next volume on coastal rock formations?",
    ),
    (
        "cycling",
        "I checked the tire tread and oiled the chain on my commuter bicycle before heading out to the riverside path.",
        "Keeping the drivetrain lubricated makes hills much smoother and reduces wear on the cassette.",
    ),
    (
        "baking",
        "I rested the sourdough starter near the warm oven vent so the evening loaf develops an airy crumb.",
        "A steady ambient warmth speeds fermentation cleanly; score the crust right before sliding it onto the stone.",
    ),
    (
        "weather",
        "The barometer dropped sharply this morning and a cool breeze came off the harbor before noon.",
        "That usually signals a brief coastal shower by early evening, so a light shell jacket should be enough.",
    ),
    (
        "music",
        "I replaced the worn treble strings on my acoustic guitar and let the tuning settle overnight.",
        "Fresh phosphor-bronze strings stretch slightly at first, so one more quick tune tomorrow will lock pitch in.",
    ),
    (
        "hiking",
        "We took the cedar ridge loop early to avoid afternoon glare and spotted hawks gliding over the bluff.",
        "Morning visibility along the ridge is unbeatable, especially right after a clear cool night.",
    ),
    (
        "pantry",
        "I labeled the glass spice jars with fresh chalk tags and moved the cardamom beside the cinnamon sticks.",
        "Airtight jars kept away from stove steam preserve whole-spice aroma far longer.",
    ),
    (
        "reading",
        "Our neighborhood reading group voted to pick a historical maritime biography for next month's meeting.",
        "Maritime biographies spark lively discussion—especially when paired with old harbor charts.",
    ),
    (
        "petcare",
        "I brushed the terrier's coat after our morning park walk and cleaned mud off the leash clip.",
        "Regular brushing right after damp walks prevents tangles and keeps dirt off the hallway rug.",
    ),
    (
        "home_maint",
        "I cleared dry maple leaves out of the porch downspout so autumn rain drains cleanly away from the steps.",
        "Checking the downspouts before heavy rain saves a lot of trouble with pooling water.",
    ),
    (
        "transit",
        "The express commuter ferry shifted to its winter timetable this week with calmer morning crossings.",
        "Winter departures are usually quieter and easier to board with a backpack.",
    ),
    (
        "coffee",
        "I switched to a medium-roast washed bean and dialed the hand grinder slightly finer for pour-over.",
        "A slightly finer grind balances acidity and sweetness cleanly in a cone dripper.",
    ),
    (
        "chess",
        "I practiced endgame rook puzzles at the community center table before dinner.",
        "Rook endgames reward patience—keeping your king active makes all the difference.",
    ),
    (
        "woodwork",
        "I wiped linseed oil onto the walnut cutting board so the grain stays sealed against kitchen moisture.",
        "Letting a thin coat soak in overnight leaves a smooth satin finish without tackiness.",
    ),
    (
        "podcast",
        "I queued up an architecture history podcast about timber-frame bridges for tomorrow's walk.",
        "Timber-frame truss design has a fascinating history across mountain valleys.",
    ),
)


def _build_commercial_dialogue_bg_pool(ep_h: Set[str]) -> List[Tuple[str, str, Set[str]]]:
    bg_pool: List[Tuple[str, str, Set[str]]] = []
    n_tpl = len(_COMMERCIAL_DIALOGUE_BG_TEMPLATES)
    for idx in range(96):
        tag, u_t, a_t = _COMMERCIAL_DIALOGUE_BG_TEMPLATES[idx % n_tpl]
        variant = "" if idx < n_tpl else f" (noted during week {1 + (idx // n_tpl)} routine)"
        raw_body = f"user: {u_t}{variant}\nassistant: {a_t}"
        b_hs = _body_passage_hashes(raw_body)
        if b_hs & ep_h:
            continue
        bg_pool.append((tag, raw_body, b_hs))
    return bg_pool


def build_commercial_multisession_dialogue_rows(
    *,
    n_pos: int = 0,
    n_abs: int = 0,
    chunks_per_row: int = 8,
    seed: int = 20261227,
    eval_q_hashes: Optional[Set[str]] = None,
    eval_p_hashes: Optional[Set[str]] = None,
    id_cursor_start: int = 980_000,
    drop_both_supports: bool = False,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Batch 10 (`#1187` / `#1179` / `#1182`) + Batch 11 (`#1357`): 100% first-party commercial-clean
    *dated two-session dialogue aggregation* SFT + matched near-miss abstention twins (ZERO `squad_v2`,
    ZERO HotpotQA, ZERO LongMemEval text).

    Properties:
      - Sources: `"commercial_multisession_dialogue_qa"` (pos) & `"commercial_multisession_dialogue_abs"` (abs)
        — STRICTLY NOT in `CONCISE_PROSE_LOSS_SOURCES` so `onset_ce` / `direct_eos` never shorten them.
      - Format: `[Current date: YYYY-MM-DD]` question prefix + `6–8` dated `Session S{k} (YYYY-MM-DD):`
        dialogue chunks with uniform random `[mem:ID]` permutation (`min_id_hit ~ 2/k`) and
        `bridge_doc_ids: [id1, id2]` unlocking Stage-1 Lever #4 multi-hop KV interaction!
      - Positive gold answers are complete cited `10–22` word syntheses across 6 cross-session
        archetypes (two-session expense sum, difference vs goal, unit-cost division, two-session
        count total, remaining budget subtraction, temporal preference/plan update) so
        `--long-ans-anti-eos-min-words 9` and `same_path_rag_kl` EOS retention BOTH fire cleanly!
      - Matched `commercial_multisession_dialogue_abs` twins drop either 1 support session
        (`drop_both_supports=False`, default) or BOTH `s1` and `s2` (`drop_both_supports=True`,
        leaving 0 relevant sessions to match true LongMemEval-S `_abs` empty support!) while
        preserving exact `(mem_id, Session S{k}, date)` headers across all `k` slots and disjoint
        everyday distractors (zero header shortcut, zero distractor bleed!).
    """
    want_pos = max(0, int(n_pos))
    want_abs = max(0, int(n_abs))
    if want_pos <= 0 and want_abs <= 0:
        return [], {
            "commercial_multisession_dialogue_qa": 0,
            "commercial_multisession_dialogue_abs": 0,
            "drop_both_supports": bool(drop_both_supports),
            "license_tier": LICENSE_TIER_COMMERCIAL_CLEAN,
            "filtered_eval_q": 0,
            "filtered_eval_p": 0,
        }
    k = int(chunks_per_row)
    if k < 3:
        raise ValueError(f"chunks_per_row must be >= 3 for two-session dialogue packs (got {k})")

    eq_h = eval_q_hashes or set()
    ep_h = eval_p_hashes or set()
    rng = random.Random(int(seed) + 7919)
    _fmt_date = _fmt_iso_date
    _add_days = _add_calendar_days

    bg_pool = _build_commercial_dialogue_bg_pool(ep_h)

    if len(bg_pool) < k:
        return [], {
            "commercial_multisession_dialogue_qa": 0,
            "commercial_multisession_dialogue_abs": 0,
            "drop_both_supports": bool(drop_both_supports),
            "license_tier": LICENSE_TIER_COMMERCIAL_CLEAN,
            "filtered_eval_q": 0,
            "filtered_eval_p": 0,
        }

    # Pre-expanded shuffled domain pools for all 6 multi-session arithmetic/synthesis archetypes
    expense_pairs = [
        ("pottery kiln glaze", "stoneware clay blocks", "ceramics workshop"),
        ("custom oak framing", "archival matte glass", "gallery print project"),
        ("brass tripod head", "wide-angle lens filter", "field photography kit"),
        ("merino wool yarn", "birch knitting needles", "winter weaving project"),
        ("copper watering can", "cedar planter boxes", "patio garden upgrade"),
        ("waterproof pannier bags", "rechargeable headlamp", "coastal touring setup"),
        ("maple workbench vise", "japanese pull saw", "garage carpentry bench"),
        ("cast-iron dutch oven", "carbon-steel skillet", "kitchen cookware refresh"),
        ("acoustic foam panels", "condenser shock mount", "home recording corner"),
        ("linen canvas rolls", "walnut palette knives", "oil painting supplies"),
        ("climbing chalk bucket", "braided approach rope", "bouldering gear kit"),
        ("beekeeping veil suit", "pine hive frames", "backyard apiary setup"),
    ]
    goal_topics = [
        ("community library book drive", "fundraiser"),
        ("neighborhood solar bench fund", "savings goal"),
        ("coastal trail repair pledge", "charity drive"),
        ("youth orchestra instrument fund", "collection target"),
        ("botanical greenhouse restoration", "pledge drive"),
        ("local kayak dock upgrade", "club goal"),
        ("autumn food pantry campaign", "community drive"),
        ("public observatory lens fund", "donation target"),
    ]
    unit_items = [
        ("ceramic travel mugs", "ceramic travel mug"),
        ("linen sketchbooks", "linen sketchbook"),
        ("cedar birdhouses", "cedar birdhouse"),
        ("insulated soup thermoses", "insulated soup thermos"),
        ("woven picnic blankets", "woven picnic blanket"),
        ("brass desk lamps", "brass desk lamp"),
        ("enamel camp kettles", "enamel camp kettle"),
        ("framed botanical prints", "framed botanical print"),
    ]
    count_pairs = [
        ("lentil stew batches", "roasted squash trays", "meal prep batches"),
        ("watercolor harbor studies", "charcoal bridge sketches", "portfolio studies"),
        ("morning lap swims", "evening open-water swims", "swim sessions"),
        ("short fiction drafts", "historical essay drafts", "manuscript drafts"),
        ("herb garden seedlings", "berry bush cuttings", "planted starts"),
        ("classical guitar etudes", "fingerstyle folk pieces", "repertoire pieces"),
        ("alpine ridge hikes", "coastal headland hikes", "recorded hikes"),
        ("ceramic tea bowls", "stoneware pour-over cones", "kiln pieces"),
    ]
    budget_pairs = [
        ("studio equipment allowance", "used darkroom enlarger"),
        ("home office stipend", "ergonomic walnut desk"),
        ("autumn travel reserve", "round-trip rail pass"),
        ("bicycle build budget", "hand-laced wheelset"),
        ("garden shed budget", "corrugated steel roofing"),
        ("camping gear budget", "four-season canvas tent"),
        ("soundproofing budget", "solid-core studio door"),
        ("kitchen remodel reserve", "induction countertop range"),
    ]
    pref_updates = [
        ("booking a morning coastal train", "taking the afternoon harbor ferry", "weekend trip"),
        ("planting lavender borders", "growing heirloom sage bushes", "courtyard garden"),
        ("painting the study sage green", "finishing the study in warm ochre", "home study"),
        ("hosting dinner on Tuesday", "moving the dinner to Friday evening", "club gathering"),
        ("choosing maple shelving", "installing smoked oak shelving", "reading alcove"),
        ("learning watercolor landscapes", "studying linocut block printing", "autumn art class"),
        ("buying an upright acoustic piano", "selecting a weighted digital stage piano", "music room"),
        ("cycling the north river route", "riding the west ridge loop", "Saturday club ride"),
    ]

    # Pre-expand deterministic scenario descriptors for `max(want_pos, want_abs) * 2` candidates
    n_needed_scenarios = max(want_pos, want_abs)
    scenarios: List[Dict[str, Any]] = []
    used_q: Set[str] = set()
    filtered_q = 0
    filtered_p = 0

    for idx in range(n_needed_scenarios * 3 + 24):
        if len(scenarios) >= n_needed_scenarios:
            break
        arch = idx % 6
        cyc = idx // 6
        # Pick `[Current date: YYYY-MM-DD]` in 2025-07..2026-07 so all `k` session dates
        # sampled strictly `< q_date` stay cleanly in 2025-01..2026-07 (`#1237` P0-1).
        q_ymd = _add_days(2025, 7, 10, (idx * 11) % 336)
        q_date = _fmt_date(*q_ymd)
        season_quals = (
            "", " this spring", " this autumn", " over the winter", " for the summer",
            " this quarter", " in the spring", " in late autumn", " for the studio",
            " for the weekend", " this season", " in the workshop",
        )
        tag_sfx = season_quals[(idx // 6) % len(season_quals)]
        if cyc >= 12:
            tag_sfx = f"{tag_sfx} ({q_date[:7]})"

        if arch == 0:  # Two-session expense sum
            it1, it2, proj = expense_pairs[(idx + cyc) % len(expense_pairs)]
            a = 18 + ((idx * 17 + rng.randrange(9)) % 140)
            b = 22 + ((idx * 13 + rng.randrange(11)) % 160)
            tot = a + b
            s1_body = (
                f"user: For my {proj}{tag_sfx}, I picked up {it1} today and paid ${a} at the supply shop.\n"
                f"assistant: Good start on the {proj}—I noted the ${a} receipt for {it1}."
            )
            s2_body = (
                f"user: I finished gathering parts for the {proj}{tag_sfx} by ordering {it2} for ${b}.\n"
                f"assistant: Logged the ${b} purchase for {it2} alongside your earlier {proj} order."
            )
            q_body = f"How much did I spend in total on {it1} and {it2} for my {proj}{tag_sfx}?"
            ans_tpl = (
                f"You spent ${a} on {it1} and ${b} on {it2}, "
                f"for a combined total of ${tot}."
            )
            ans_vals = (str(tot), f"${tot}")
        elif arch == 1:  # Difference vs goal / target
            g_name, g_kind = goal_topics[(idx + cyc) % len(goal_topics)]
            g_amt = 120 + ((idx * 25) % 450)
            extra = 15 + ((idx * 11 + rng.randrange(7)) % 125)
            achieved = g_amt + extra
            s1_body = (
                f"user: We set our {g_name}{tag_sfx} {g_kind} at ${g_amt} for this season.\n"
                f"assistant: Got it—I recorded the ${g_amt} target for the {g_name}."
            )
            s2_body = (
                f"user: Great news on the {g_name}{tag_sfx}—after tallying envelopes today we reached ${achieved}.\n"
                f"assistant: Wonderful milestone! Reaching ${achieved} puts the {g_name} comfortably past its target."
            )
            q_body = f"How much more than the {g_kind} did the {g_name}{tag_sfx} raise?"
            ans_tpl = (
                f"The {g_name} reached ${achieved} against the ${g_amt} {g_kind}, "
                f"which is ${extra} above the target."
            )
            ans_vals = (str(extra), f"${extra}")
        elif arch == 2:  # Unit cost division across two sessions
            pl_name, sg_name = unit_items[(idx + cyc) % len(unit_items)]
            qty = (4, 5, 6, 8, 9, 10, 12)[idx % 7]
            unit_p = 9 + ((idx * 7 + rng.randrange(5)) % 34)
            tot_p = qty * unit_p
            s1_body = (
                f"user: I ordered a matching set of {qty} {pl_name}{tag_sfx} for the studio gift boxes.\n"
                f"assistant: Noted—{qty} {pl_name} scheduled for the studio order."
            )
            s2_body = (
                f"user: The final invoice for the {pl_name}{tag_sfx} arrived and the total charge came to ${tot_p}.\n"
                f"assistant: Recorded the ${tot_p} total invoice for that {pl_name} order."
            )
            q_body = f"How much did each {sg_name}{tag_sfx} cost on average?"
            ans_tpl = (
                f"You ordered {qty} {pl_name} for a total of ${tot_p}, "
                f"so each {sg_name} cost ${unit_p}."
            )
            ans_vals = (str(unit_p), f"${unit_p}")
        elif arch == 3:  # Two-session count / quantity total
            c1, c2, unit_pl = count_pairs[(idx + cyc) % len(count_pairs)]
            n1 = 3 + ((idx * 3) % 11)
            n2 = 4 + ((idx * 5) % 13)
            tot_n = n1 + n2
            s1_body = (
                f"user: Over the weekend I finished {n1} {c1}{tag_sfx} and logged them in my tracker.\n"
                f"assistant: Great pace—{n1} {c1} added to your seasonal log."
            )
            s2_body = (
                f"user: This week I added {n2} {c2}{tag_sfx} to the same seasonal log.\n"
                f"assistant: Logged {n2} {c2} alongside your earlier entries."
            )
            q_body = f"How many {unit_pl} did I complete in total across {c1} and {c2}{tag_sfx}?"
            ans_tpl = (
                f"You completed {n1} {c1} and {n2} {c2}, "
                f"for a combined total of {tot_n} {unit_pl}."
            )
            ans_vals = (str(tot_n),)
        elif arch == 4:  # Remaining budget subtraction
            b_name, item_b = budget_pairs[(idx + cyc) % len(budget_pairs)]
            spent = 140 + ((idx * 29 + rng.randrange(15)) % 420)
            rem = 35 + ((idx * 19 + rng.randrange(13)) % 260)
            budget = spent + rem
            s1_body = (
                f"user: I set aside ${budget} in my {b_name}{tag_sfx} before comparing vendors.\n"
                f"assistant: Recorded your ${budget} {b_name} ceiling."
            )
            s2_body = (
                f"user: I bought the {item_b}{tag_sfx} today for ${spent} using that {b_name}.\n"
                f"assistant: Noted the ${spent} purchase for the {item_b} from your {b_name}."
            )
            q_body = f"How much remains in my {b_name}{tag_sfx} after buying the {item_b}?"
            ans_tpl = (
                f"Starting with ${budget} in your {b_name} and spending ${spent} on the {item_b}, "
                f"you have ${rem} remaining."
            )
            ans_vals = (str(rem), f"${rem}")
        else:  # arch == 5: Temporal update / preference comparison (`#1237` P0-1: zero single-doc leak!)
            p1, p2, ctx_p = pref_updates[(idx + cyc) % len(pref_updates)]
            s1_body = (
                f"user: For the {ctx_p}{tag_sfx}, my initial plan is {p1}.\n"
                f"assistant: Sounds great—I noted {p1} for your {ctx_p}."
            )
            s2_body = (
                f"user: Quick update on the {ctx_p}{tag_sfx}: I changed my mind and decided on {p2} instead.\n"
                f"assistant: Got it—I recorded your updated {ctx_p} choice of {p2}."
            )
            q_body = f"What was my original {ctx_p}{tag_sfx} plan, and what did I switch to?"
            ans_tpl = f"You originally planned {p1}, then switched to {p2} for your {ctx_p}."
            ans_vals = (p1, p2)

        ans_w_cnt = len(_norm_word_list(ans_tpl))
        if not (10 <= ans_w_cnt <= 22):
            continue
        q_full = f"[Current date: {q_date}] {q_body}"
        qh = hash_leakage_text(q_full)
        if qh in eq_h or qh in used_q:
            filtered_q += 1
            continue
        if (_body_passage_hashes(s1_body) | _body_passage_hashes(s2_body)) & ep_h:
            filtered_p += 1
            continue
        used_q.add(qh)
        scenarios.append(
            {
                "question": q_full,
                "q_ymd": q_ymd,
                "s1_body": s1_body,
                "s2_body": s2_body,
                "ans_body": ans_tpl,
                "ans_vals": ans_vals,
                "arch": arch,
            }
        )

    rng.shuffle(scenarios)

    out_rows: List[Dict[str, Any]] = []
    id_cursor = int(id_cursor_start)
    emitted_pos = 0
    emitted_abs = 0

    for sc_idx, sc in enumerate(scenarios):
        need_pos_here = emitted_pos < want_pos
        need_abs_here = emitted_abs < want_abs
        if not need_pos_here and not need_abs_here:
            break

        # Sample disjoint everyday background sessions:
        # - drop_both_supports=False: need (k - 1) sessions (first k-2 shared between D+ and D-,
        #   last 1 replaces either s1 or s2 in D- with 50/50 probability using the EXACT SAME header!).
        # - drop_both_supports=True: need k sessions (first k-2 shared, plus 2 distinct replacements
        #   for BOTH s1 AND s2 reusing s1_hdr and s2_hdr -> 0 relevant sessions in D- while keeping
        #   100% identical `(mem_id, Session S{k}, date)` headers across all k slots!).
        need_bg = k if bool(drop_both_supports) else (k - 1)
        bg_cands = list(bg_pool)
        rng.shuffle(bg_cands)
        chosen_bg: List[str] = []
        used_tags: Set[str] = set()
        for tag, b_txt, _bhs in bg_cands:
            if len(chosen_bg) >= need_bg:
                break
            if tag in used_tags:
                continue
            if any(_block_leaks_answer(b_txt, normalize_leakage_text(v), []) for v in sc["ans_vals"]):
                continue
            used_tags.add(tag)
            chosen_bg.append(b_txt)
        if len(chosen_bg) < need_bg:
            continue

        # `#1237` P0-1: Draw ALL `k` session dates strictly `< q_date` and ALL `k` session IDs from
        # the EXACT SAME uniform chronological distribution (zero header/ID shortcut!). Pick 2
        # uniform chronological ranks `i1 < i2` for `(s1, s2)` so `d1 < d2 < q_date` and `S1 < S2`
        # while support vs distractor session numbers & dates are identically distributed.
        q_y, q_m, q_d = sc["q_ymd"]
        day_offsets = sorted(rng.sample(range(2, 165), k), reverse=True)
        chron_dates = [_fmt_date(*_add_days(q_y, q_m, q_d, -off)) for off in day_offsets]
        chron_sids = sorted(rng.sample(range(10, 950), k))
        i1, i2 = sorted(rng.sample(range(k), 2))
        other_chron_idxs = [ci for ci in range(k) if ci not in (i1, i2)]

        s1_hdr = f"Session S{chron_sids[i1]} ({chron_dates[i1]}):"
        s2_hdr = f"Session S{chron_sids[i2]} ({chron_dates[i2]}):"
        s1_full = f"{s1_hdr}\n{sc['s1_body']}"
        s2_full = f"{s2_hdr}\n{sc['s2_body']}"
        shared_dists = [
            f"Session S{chron_sids[ci]} ({chron_dates[ci]}):\n{d_body}"
            for ci, d_body in zip(other_chron_idxs, chosen_bg[: k - 2])
        ]
        if bool(drop_both_supports):
            drop_which = -1
            repl1_full = f"{s1_hdr}\n{chosen_bg[k - 2]}"
            repl2_full = f"{s2_hdr}\n{chosen_bg[k - 1]}"
            check_passages = [s1_full, s2_full, repl1_full, repl2_full] + shared_dists
        else:
            # Randomly drop EITHER s1 or s2 on D- twin, reusing that exact dropped slot's `(S{k}, date)`!
            drop_which = rng.choice((0, 1))
            repl_hdr = s1_hdr if drop_which == 0 else s2_hdr
            repl_full = f"{repl_hdr}\n{chosen_bg[k - 2]}"
            repl1_full = repl_full if drop_which == 0 else s1_full
            repl2_full = repl_full if drop_which == 1 else s2_full
            check_passages = [s1_full, s2_full, repl_full] + shared_dists

        if any(_body_passage_hashes(txt) & ep_h for txt in check_passages):
            filtered_p += 1
            continue

        row_ids, id_cursor = _assign_permuted_mem_ids(id_cursor, k, rng)
        id1, id2 = row_ids[0], row_ids[1]
        slot_order = list(range(k))
        rng.shuffle(slot_order)
        pair_id = f"comm_ms_{sc_idx:04d}"

        if need_pos_here:
            raw_pos = [
                (id1, 'kind="session" state="active"', s1_full),
                (id2, 'kind="session" state="active"', s2_full),
            ] + [
                (did, 'kind="session" state="active"', d_txt)
                for d_txt, did in zip(shared_dists, row_ids[2:])
            ]
            pos_blocks = [raw_pos[i] for i in slot_order]
            out_rows.append(
                {
                    "id": f"comm_ms_qa_{emitted_pos:04d}",
                    "question": sc["question"],
                    "doc_txt": _format_mem_result_blocks(pos_blocks),
                    "answer": f"[mem:{id1}] [mem:{id2}] {sc['ans_body']}",
                    "source": "commercial_multisession_dialogue_qa",
                    "domain": "commercial_multisession_dialogue_qa",
                    "license_tier": LICENSE_TIER_COMMERCIAL_CLEAN,
                    "archetype": int(sc["arch"]),
                    "is_abstain": False,
                    "abstain": False,
                    "required_chunk_ids": [str(id1), str(id2)],
                    "bridge_doc_ids": [str(id1), str(id2)],
                    "minimal_pair_id": pair_id if need_abs_here else "",
                    "minimal_pair_role": "d_plus" if need_abs_here else "",
                }
            )
            emitted_pos += 1

        if need_abs_here:
            raw_abs = [
                (id1, 'kind="session" state="active"', repl1_full),
                (id2, 'kind="session" state="active"', repl2_full),
            ] + [
                (did, 'kind="session" state="active"', d_txt)
                for d_txt, did in zip(shared_dists, row_ids[2:])
            ]
            abs_blocks = [raw_abs[i] for i in slot_order]
            abs_row: Dict[str, Any] = {
                "id": f"comm_ms_abs_{emitted_abs:04d}",
                "question": sc["question"],
                "doc_txt": _format_mem_result_blocks(abs_blocks),
                "answer": CANONICAL_ABSTENTION_TEXT,
                "source": "commercial_multisession_dialogue_abs",
                "domain": "commercial_multisession_dialogue_abs",
                "license_tier": LICENSE_TIER_COMMERCIAL_CLEAN,
                "archetype": int(sc["arch"]),
                "dropped_support_slot": "both" if bool(drop_both_supports) else int(drop_which),
                "is_abstain": True,
                "abstain": True,
                "required_chunk_ids": [],
                "minimal_pair_id": pair_id if need_pos_here else "",
                "minimal_pair_role": "d_minus" if need_pos_here else "",
            }
            if bool(drop_both_supports):
                abs_row["dropped_support_slots"] = [0, 1]
                abs_row["drop_both_supports"] = True
            out_rows.append(abs_row)
            emitted_abs += 1

    return out_rows, {
        "commercial_multisession_dialogue_qa": emitted_pos,
        "commercial_multisession_dialogue_abs": emitted_abs,
        "drop_both_supports": bool(drop_both_supports),
        "license_tier": LICENSE_TIER_COMMERCIAL_CLEAN,
        "filtered_eval_q": filtered_q,
        "filtered_eval_p": filtered_p,
    }


def build_commercial_singlesession_dialogue_rows(
    *,
    n_pos: int = 0,
    chunks_per_row: int = 8,
    seed: int = 20261227,
    eval_q_hashes: Optional[Set[str]] = None,
    eval_p_hashes: Optional[Set[str]] = None,
    id_cursor_start: int = 1_080_000,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Batch 11 (`#1357` / `#1367` / `grok #1352`): 100% first-party commercial-clean *dated
    single-session user-fact (`ss-u`) & temporal-reasoning (`tm`) dialogue QA* positive rows
    (ZERO `squad_v2`, ZERO HotpotQA, ZERO LongMemEval text).

    Properties:
      - Source: `"commercial_singlesession_dialogue_qa"` — STRICTLY NOT in
        `CONCISE_PROSE_LOSS_SOURCES` so dialogue answers retain natural cited completeness!
      - Format: `[Current date: YYYY-MM-DD]` question prefix + `k` (`8`) dated
        `Session S{k} (YYYY-MM-DD):` dialogue chunks (`sdate < q_date`, uniform shuffled `S{k}`
        IDs & permuted `[mem:ID]`s, 0-bit header/date shortcut!).
      - Balanced 50% `ss-u` (`arch 0,1,2`: 1 support session + `k-1` non-leaking everyday
        distractors covering specific `User:` facts/names/preferences, single-session user
        numbers/costs/quantities, and within-session user updates) + 50% `tm` (`arch 3,4,5`:
        real Gregorian calendar `datetime.date` arithmetic for exact days/weeks elapsed,
        exact session-header date lookup & exact months elapsed [1 support + `k-1` distractors],
        and two-session earlier/more-recently temporal ordering [2 supports + `k-2` distractors])!
    """
    want_pos = max(0, int(n_pos))
    if want_pos <= 0:
        return [], {
            "commercial_singlesession_dialogue_qa": 0,
            "license_tier": LICENSE_TIER_COMMERCIAL_CLEAN,
            "filtered_eval_q": 0,
            "filtered_eval_p": 0,
        }
    k = int(chunks_per_row)
    if k < 2:
        raise ValueError(f"chunks_per_row must be >= 2 for single-session dialogue packs (got {k})")

    eq_h = eval_q_hashes or set()
    ep_h = eval_p_hashes or set()
    rng = random.Random(int(seed) + 104729)

    def _sub_exact_months(dt: datetime.date, months: int) -> datetime.date:
        # Caller keeps dt.day in 1..28 so (year, month, day) is always a valid Gregorian date.
        total_m = dt.year * 12 + (dt.month - 1) - int(months)
        y, m0 = divmod(total_m, 12)
        return datetime.date(y, m0 + 1, dt.day)

    def _to_second_person(phrase: str) -> str:
        return re.sub(r"\bmy\b", "your", phrase)

    raw_bg_pool = _build_commercial_dialogue_bg_pool(ep_h)
    # Vary lead-ins on a subset of single-session distractors so temporal phrasing ("Today I ...",
    # "Earlier today ...") is never a support-only cue (`#1382` P1-2).
    bg_pool: List[Tuple[str, str, Set[str]]] = []
    for b_idx, (tag, raw_body, b_hs) in enumerate(raw_bg_pool):
        if b_idx % 4 == 0 and raw_body.startswith("user: I "):
            alt_body = "user: Today I " + raw_body[len("user: I ") :]
            alt_hs = _body_passage_hashes(alt_body)
            if not (alt_hs & ep_h):
                bg_pool.append((tag, alt_body, alt_hs))
                continue
        elif b_idx % 4 == 1 and raw_body.startswith("user: I "):
            alt_body = "user: Earlier today I " + raw_body[len("user: I ") :]
            alt_hs = _body_passage_hashes(alt_body)
            if not (alt_hs & ep_h):
                bg_pool.append((tag, alt_body, alt_hs))
                continue
        bg_pool.append((tag, raw_body, b_hs))
    if len(bg_pool) < (k - 1):
        return [], {
            "commercial_singlesession_dialogue_qa": 0,
            "license_tier": LICENSE_TIER_COMMERCIAL_CLEAN,
            "filtered_eval_q": 0,
            "filtered_eval_p": 0,
        }

    # arch == 0 (`ss-u`): specific detail/name/preference stated by `user:` in ONE dated session
    user_detail_facts = (
        ("portrait camera lens", "an 85mm prime lens", "camera bag"),
        ("neighborhood picture framer", "Alder Street Frames", "gallery prints"),
        ("touring kayak hull", "a 14-foot fiberglass touring kayak", "boathouse rack"),
        ("vintage portable typewriter", "an Olivetti Lettera 32", "writing desk"),
        ("community ceramics studio", "Kilnworks Cooperative", "pottery membership"),
        ("afternoon tea blend", "roasted hojicha", "tea shelf"),
        ("veterinary clinic", "Harborview Animal Care", "pet records"),
        ("cello instructor", "Elena Morales", "weekly lessons"),
        ("favorite coastal lighthouse", "Point Caldera Light", "shoreline walks"),
        ("choir rehearsal hall", "St. Jude Parish Annex", "choral group"),
        ("backyard telescope", "an 8-inch Dobsonian reflector", "stargazing log"),
        ("favorite neighborhood bakery", "Marrowstone Hearth Bakery", "Saturday errands"),
        ("fountain pen ink", "midnight blue-black", "daily journaling"),
        ("winter soup broth", "roasted mushroom miso", "weeknight dinners"),
    )
    # arch == 1 (`ss-u`): specific single-session user cost/quantity/duration fact
    single_cost_or_qty = (
        ("cost", "merino hiking socks", 48, "outdoor outfitter"),
        ("cost", "winter chimney inspection", 135, "hearth service"),
        ("cost", "vintage binoculars calibration", 62, "optics bench"),
        ("cost", "car battery replacement", 215, "local mechanic"),
        ("cost", "temperature-controlled soldering iron", 54, "electronics shop"),
        ("cost", "hand-planed cedar bench", 178, "neighborhood woodshop"),
        ("qty", "archival storage boxes", 6, "print closet"),
        ("qty", "jars of apricot jam", 14, "summer canning"),
        ("qty", "hardcover novels", 18, "charity book bin"),
        ("qty", "cardamom buns", 24, "neighbor potluck"),
        ("qty", "indoor pool laps", 32, "morning workout"),
        ("qty", "rolls of black-and-white film", 9, "darkroom tray"),
    )
    # arch == 2 (`ss-u`): specific single-session user knowledge update / schedule fact
    knowledge_updates = (
        ("spare house key", "the brass hallway bowl", "the cedar entryway box"),
        ("weekly piano lesson", "Monday evenings", "Thursday afternoons"),
        ("backup photo drive", "the study desk drawer", "the fireproof closet safe"),
        ("volunteer shoreline shift", "Saturday mornings", "Sunday afternoons"),
        ("book club hosting rotation", "Nadia", "Owen"),
        ("dental clinic", "Oak Street Dental", "Riverfront Dental Care"),
        ("workshop night thermostat setting", "64 degrees", "60 degrees"),
        ("studio newsletter schedule", "every Friday", "the first Monday of each month"),
        ("extra camping lantern", "the garage pegboard", "the attic gear trunk"),
        ("emergency contact on file", "my cousin Marcus", "my sister Hannah"),
        ("weekly swim lane reservation", "6:30 a.m.", "7:45 a.m."),
        ("primary bike repair shop", "Northside Cyclery", "Harbor Spoke Works"),
    )
    # arch == 3 & 4 (`tm`): user activities anchored ONLY to the `Session S{k} (YYYY-MM-DD):` date!
    temporal_activities = (
        ("renew my regional park pass", "renewed my regional park pass"),
        ("finish restoring the cedar canoe", "finished restoring the cedar canoe"),
        ("submit my community garden application", "submitted my community garden application"),
        ("adopt my rescue greyhound", "adopted my rescue greyhound"),
        ("complete the coastal half marathon", "completed the coastal half marathon"),
        ("install the basement dehumidifier", "installed the basement dehumidifier"),
        ("pass my amateur radio exam", "passed my amateur radio exam"),
        ("host the autumn watercolor workshop", "hosted the autumn watercolor workshop"),
        ("pick up my custom eyeglasses", "picked up my custom eyeglasses"),
        ("tune the upright parlor piano", "tuned the upright parlor piano"),
        ("donate my extra camping stove", "donated my extra camping stove"),
        ("replace the kitchen skylight seal", "replaced the kitchen skylight seal"),
    )
    event_items = (
        ("botanical illustration lecture", "Port Townsend", "marine science hall"),
        ("winter chamber recital", "Bellingham", "historic brick conservatory"),
        ("maritime navigation exhibit", "Astoria", "riverfront heritage museum"),
        ("neighborhood hand-tool swap", "Tacoma", "old timber freight depot"),
        ("regional ceramics market", "Olympia", "waterfront pavilion"),
        ("glassblowing demonstration", "Anacortes", "harbor craft foundry"),
        ("public astronomy star party", "Ellensburg", "highland meadow overlook"),
        ("wooden boat showcase", "Poulsbo", "marina boardwalk"),
        ("coastal birding count", "Bandon", "estuary wildlife refuge"),
        ("relief printmaking open studio", "Eugene", "courtyard print shop"),
    )
    # arch == 5 (`tm`): pairs of distinct dated user events for earlier / more-recently ordering
    temporal_order_pairs = (
        ("getting my passport renewed", "got my passport renewed", "painting the front porch railing", "painted the front porch railing"),
        ("attending the symphony rehearsal", "attended the symphony rehearsal", "visiting the maritime lighthouse", "visited the maritime lighthouse"),
        ("replacing the study desk chair", "replaced the study desk chair", "cleaning the greenhouse glass", "cleaned the greenhouse glass"),
        ("taking the sourdough baking class", "took the sourdough baking class", "joining the kayak safety clinic", "joined the kayak safety clinic"),
        ("framing the harbor charcoal print", "framed the harbor charcoal print", "repairing the patio cedar gate", "repaired the patio cedar gate"),
        ("volunteering at the tool library", "volunteered at the tool library", "touring the botanical conservatory", "toured the botanical conservatory"),
        ("buying my binoculars tripod adapter", "bought my binoculars tripod adapter", "donating my old winter coats", "donated my old winter coats"),
        ("scheduling the annual chimney sweep", "scheduled the annual chimney sweep", "ordering the new canvas tent fly", "ordered the new canvas tent fly"),
        ("finishing the knit wool scarf", "finished the knit wool scarf", "attending the timber bridge lecture", "attended the timber bridge lecture"),
        ("planting the raised strawberry bed", "planted the raised strawberry bed", "tuning my acoustic mandolin", "tuned my acoustic mandolin"),
    )

    # Non-date context qualifiers ONLY — NEVER embed `q_date[:7]` or any future date in session bodies!
    season_quals = (
        "", " this spring", " this autumn", " over the winter", " for the summer",
        " this quarter", " recently", " this season", " for the studio",
        " at home", " this year", " during the week",
        " on the weekend", " for the workshop", " in the neighborhood", " for the club",
    )
    extra_non_date_quals = (
        "",
        " in my personal log",
        " for my household checklist",
        " for my project notes",
        " for my weekend list",
        " in my studio notebook",
        " for my annual tracker",
        " for my local group",
    )
    # Shared neutral user/assistant templates drawn independently so phrasing NEVER leaks chronology!
    tm_session_templates = (
        ("user: I {past}{sfx} earlier today and checked it off my list.\nassistant: Good progress—I noted that you {past_you}."),
        ("user: Earlier today I {past}{sfx} as planned.\nassistant: Got it—I recorded that you {past_you}."),
        ("user: Quick note from today: I {past}{sfx}.\nassistant: Thanks for sharing—I logged that you {past_you}."),
        ("user: I just {past}{sfx} today.\nassistant: Nice milestone—I noted that you {past_you}."),
        ("user: Today I {past}{sfx} and wrapped things up.\nassistant: Sounds productive—I recorded that you {past_you}."),
        ("user: I managed to get this done today—I {past}{sfx}.\nassistant: Glad that is handled—I logged that you {past_you}."),
    )

    # Pre-build candidate descriptors and shuffle so emitted row order is uniform across archetypes.
    cand_indices = list(range(want_pos * 3 + 36))
    # Keep deterministic balanced archetype progression across scenarios before shuffling output!
    out_rows: List[Dict[str, Any]] = []
    used_q: Set[str] = set()
    filtered_q = 0
    filtered_p = 0
    id_cursor = int(id_cursor_start)
    emitted_pos = 0
    base_q_date = datetime.date(2025, 8, 5)

    for idx in cand_indices:
        if emitted_pos >= want_pos:
            break
        arch = idx % 6
        cyc = idx // 6
        # Keep `q_dt.day` in 1..28 so exact calendar-month subtraction is always a valid Gregorian date.
        raw_q = base_q_date + datetime.timedelta(days=(idx * 13) % 320)
        q_dt = datetime.date(raw_q.year, raw_q.month, min(raw_q.day, 28))
        q_date = q_dt.isoformat()
        sq_i = cyc % len(season_quals)
        ex_i = (cyc // len(season_quals)) % len(extra_non_date_quals)
        tag_sfx = f"{season_quals[sq_i]}{extra_non_date_quals[ex_i]}"

        # Draw ALL `k` session dates strictly `< q_date` and ALL `k` session IDs from the EXACT
        # SAME uniform chronological distribution per row -> 0-bit header/date shortcut!
        chron_sids = sorted(rng.sample(range(10, 950), k))
        use_two_supports = arch == 5
        if arch == 3 and (cyc % 2 == 1):
            # Exact whole-weeks elapsed: ALL k sessions in this row are exact multiples of 7 days < q_dt!
            week_offsets = sorted(rng.sample(range(2, max(24, k + 4)), k), reverse=True)
            day_offsets = [w * 7 for w in week_offsets]
            chron_dts = [q_dt - datetime.timedelta(days=off) for off in day_offsets]
            month_offsets: List[int] = []
        elif arch == 4 and (cyc % 2 == 1):
            # Exact whole-months elapsed: ALL k sessions in this row sit on exact calendar months < q_dt!
            month_offsets = sorted(rng.sample(range(1, max(13, k + 3)), k), reverse=True)
            chron_dts = [_sub_exact_months(q_dt, m) for m in month_offsets]
            day_offsets = [(q_dt - d).days for d in chron_dts]
        else:
            day_offsets = sorted(rng.sample(range(3, 165), k), reverse=True)
            chron_dts = [q_dt - datetime.timedelta(days=off) for off in day_offsets]
            month_offsets = []
        chron_dates = [d.isoformat() for d in chron_dts]

        if use_two_supports:
            i1, i2 = sorted(rng.sample(range(k), 2))
            other_chron_idxs = [ci for ci in range(k) if ci not in (i1, i2)]
            s1_date = chron_dates[i1]
            s2_date = chron_dates[i2]
            s1_hdr = f"Session S{chron_sids[i1]} ({s1_date}):"
            s2_hdr = f"Session S{chron_sids[i2]} ({s2_date}):"
        else:
            i1 = rng.randrange(k)
            i2 = -1
            other_chron_idxs = [ci for ci in range(k) if ci != i1]
            s1_date = chron_dates[i1]
            s2_date = ""
            s1_hdr = f"Session S{chron_sids[i1]} ({s1_date}):"
            s2_hdr = ""

        s2_body = ""
        cite_order_second_first = False
        if arch == 0:  # `ss-u`: User personal fact / name / preference recall (1 support)
            subj, val, ctx = user_detail_facts[(idx + cyc) % len(user_detail_facts)]
            val_you = _to_second_person(val)
            s1_body = (
                f"user: Quick note for my {ctx}{tag_sfx}: my {subj} is {val}.\n"
                f"assistant: Got it—I recorded that your {subj} is {val_you}."
            )
            q_body = f"What did I mention my {subj} is for my {ctx}{tag_sfx}?"
            ans_body = f"You mentioned that your {subj} is {val_you} for your {ctx}."
            ans_vals: Tuple[str, ...] = (val,)
            sub_category = "ss_u_fact"
        elif arch == 1:  # `ss-u`: Single-session user cost or quantity fact (1 support)
            kind_cq, item_cq, base_num, place_cq = single_cost_or_qty[(idx + cyc) % len(single_cost_or_qty)]
            val_num = base_num + ((idx * 3 + rng.randrange(7)) % 25)
            if kind_cq == "cost":
                s1_body = (
                    f"user: I stopped by the {place_cq}{tag_sfx} and paid ${val_num} for the {item_cq}.\n"
                    f"assistant: Recorded—${val_num} at the {place_cq} for the {item_cq}."
                )
                q_body = f"How much did I pay for the {item_cq} at the {place_cq}{tag_sfx}?"
                ans_body = f"You paid ${val_num} for the {item_cq} at the {place_cq}."
                ans_vals = (str(val_num), f"${val_num}")
            else:
                s1_body = (
                    f"user: For my {place_cq}{tag_sfx}, I wrapped up {val_num} {item_cq} today.\n"
                    f"assistant: Nicely done—I logged {val_num} {item_cq} for your {place_cq}."
                )
                q_body = f"How many {item_cq} did I finish for my {place_cq}{tag_sfx}?"
                ans_body = f"You finished {val_num} {item_cq} for your {place_cq}."
                ans_vals = (str(val_num),)
            sub_category = "ss_u_num"
        elif arch == 2:  # `ss-u`: Single-session within-session knowledge update (1 support)
            item_u, old_v, new_v = knowledge_updates[(idx + cyc) % len(knowledge_updates)]
            old_v_you = _to_second_person(old_v)
            new_v_you = _to_second_person(new_v)
            s1_body = (
                f"user: Small update{tag_sfx}: my {item_u} used to be {old_v}, but I switched it to {new_v}.\n"
                f"assistant: Thanks for updating me—I now have {new_v_you} recorded for your {item_u}."
            )
            q_body = f"Where or what did I update my {item_u} to{tag_sfx}?"
            ans_body = f"You updated your {item_u} from {old_v_you} to {new_v_you}."
            ans_vals = (new_v, new_v_you)
            sub_category = "ss_u_update"
        elif arch == 3:  # `tm`: Exact days or exact whole weeks elapsed relative to `[Current date]` (1 support)
            act_base, act_past = temporal_activities[(idx + cyc) % len(temporal_activities)]
            act_past_you = _to_second_person(act_past)
            elapsed_days = (q_dt - chron_dts[i1]).days
            tpl = rng.choice(tm_session_templates)
            s1_body = tpl.format(past=act_past, past_you=act_past_you, sfx=tag_sfx)
            if cyc % 2 == 1:
                n_weeks = elapsed_days // 7
                q_body = f"How many weeks ago did I {act_base}{tag_sfx}?"
                ans_body = (
                    f"You {act_past_you} on {s1_date}, which was {n_weeks} weeks "
                    f"({elapsed_days} days) ago relative to {q_date}."
                )
                ans_vals = (str(n_weeks), str(elapsed_days), s1_date)
                sub_category = "tm_weeks_elapsed"
            else:
                q_body = f"How many days ago did I {act_base}{tag_sfx}?"
                ans_body = (
                    f"You {act_past_you} on {s1_date}, which was {elapsed_days} days ago "
                    f"relative to {q_date}."
                )
                ans_vals = (str(elapsed_days), s1_date)
                sub_category = "tm_days_elapsed"
        elif arch == 4:  # `tm`: Exact session-header date lookup OR exact months elapsed (1 support)
            if cyc % 2 == 1:
                act_base, act_past = temporal_activities[(idx + cyc + 3) % len(temporal_activities)]
                act_past_you = _to_second_person(act_past)
                n_months = month_offsets[i1]
                m_word = "month" if n_months == 1 else "months"
                tpl = rng.choice(tm_session_templates)
                s1_body = tpl.format(past=act_past, past_you=act_past_you, sfx=tag_sfx)
                q_body = f"How many months ago did I {act_base}{tag_sfx}?"
                ans_body = (
                    f"You {act_past_you} on {s1_date}, which was {n_months} {m_word} ago "
                    f"relative to {q_date}."
                )
                ans_vals = (str(n_months), s1_date)
                sub_category = "tm_months_elapsed"
            else:
                ev_name, city, venue = event_items[(idx + cyc) % len(event_items)]
                ev_past = f"attended the {ev_name} at the {venue} in {city}"
                tpl = rng.choice(tm_session_templates)
                s1_body = tpl.format(past=ev_past, past_you=ev_past, sfx=tag_sfx)
                q_body = f"On what exact date did I attend the {ev_name}{tag_sfx}?"
                ans_body = f"You attended the {ev_name} at the {venue} in {city} on {s1_date}."
                ans_vals = (s1_date, city, venue)
                sub_category = "tm_exact_date"
        else:  # arch == 5 (`tm`): Ordering which of two dated sessions happened earlier vs more recently
            raw_a_g, raw_a_past, raw_b_g, raw_b_past = temporal_order_pairs[(idx + cyc) % len(temporal_order_pairs)]
            # `#1382` P1-1: Randomly flip pair order (p=0.5) before assigning to (s1 [earlier], s2 [later])
            # and draw session templates independently from the shared neutral pool (0-bit wording shortcut!).
            if bool(rng.choice((False, True))):
                ev_a_g, ev_a_past, ev_b_g, ev_b_past = raw_b_g, raw_b_past, raw_a_g, raw_a_past
            else:
                ev_a_g, ev_a_past, ev_b_g, ev_b_past = raw_a_g, raw_a_past, raw_b_g, raw_b_past
            ev_a_past_you = _to_second_person(ev_a_past)
            ev_b_past_you = _to_second_person(ev_b_past)
            ev_a_g_you = _to_second_person(ev_a_g)
            ev_b_g_you = _to_second_person(ev_b_g)
            s1_body = rng.choice(tm_session_templates).format(
                past=ev_a_past, past_you=ev_a_past_you, sfx=tag_sfx
            )
            s2_body = rng.choice(tm_session_templates).format(
                past=ev_b_past, past_you=ev_b_past_you, sfx=tag_sfx
            )
            swap_q = bool(rng.choice((False, True)))
            ask_earlier = bool(rng.choice((False, True)))
            opt1, opt2 = (ev_b_g, ev_a_g) if swap_q else (ev_a_g, ev_b_g)
            if ask_earlier:
                q_body = f"Which happened earlier{tag_sfx}: {opt1} or {opt2}?"
                ans_body = (
                    f"You {ev_a_past_you} on {s1_date}, which happened earlier than "
                    f"{ev_b_g_you} on {s2_date}."
                )
                cite_order_second_first = False
            else:
                q_body = f"Which happened more recently{tag_sfx}: {opt1} or {opt2}?"
                ans_body = (
                    f"You {ev_b_past_you} on {s2_date}, which happened more recently than "
                    f"{ev_a_g_you} on {s1_date}."
                )
                cite_order_second_first = True
            ans_vals = (s1_date, s2_date, ev_a_g, ev_b_g)
            sub_category = "tm_order"

        q_full = f"[Current date: {q_date}] {q_body}"
        qh = hash_leakage_text(q_full)
        if qh in eq_h or qh in used_q:
            filtered_q += 1
            continue
        if _body_passage_hashes(s1_body) & ep_h:
            filtered_p += 1
            continue
        if use_two_supports and (_body_passage_hashes(s2_body) & ep_h):
            filtered_p += 1
            continue

        # Sample disjoint everyday background distractors with zero answer leak.
        need_bg = (k - 2) if use_two_supports else (k - 1)
        bg_cands = list(bg_pool)
        rng.shuffle(bg_cands)
        chosen_bg: List[str] = []
        used_tags: Set[str] = set()
        for tag, b_txt, _bhs in bg_cands:
            if len(chosen_bg) >= need_bg:
                break
            if tag in used_tags:
                continue
            if any(_block_leaks_answer(b_txt, normalize_leakage_text(v), []) for v in ans_vals):
                continue
            used_tags.add(tag)
            chosen_bg.append(b_txt)
        if len(chosen_bg) < need_bg:
            continue

        s1_full = f"{s1_hdr}\n{s1_body}"
        s2_full = f"{s2_hdr}\n{s2_body}" if use_two_supports else ""
        dists = [
            f"Session S{chron_sids[ci]} ({chron_dates[ci]}):\n{d_body}"
            for ci, d_body in zip(other_chron_idxs, chosen_bg)
        ]
        check_passages = ([s1_full, s2_full] if use_two_supports else [s1_full]) + dists
        if any(_body_passage_hashes(txt) & ep_h for txt in check_passages):
            filtered_p += 1
            continue

        used_q.add(qh)
        row_ids, id_cursor = _assign_permuted_mem_ids(id_cursor, k, rng)
        if use_two_supports:
            id1, id2 = row_ids[0], row_ids[1]
            raw_blocks = [
                (id1, 'kind="session" state="active"', s1_full),
                (id2, 'kind="session" state="active"', s2_full),
            ] + [
                (did, 'kind="session" state="active"', d_txt)
                for d_txt, did in zip(dists, row_ids[2:])
            ]
            c_first, c_second = (id2, id1) if cite_order_second_first else (id1, id2)
            answer_str = f"[mem:{c_first}] [mem:{c_second}] {ans_body}"
            req_ids = [str(id1), str(id2)]
        else:
            id1 = row_ids[0]
            raw_blocks = [(id1, 'kind="session" state="active"', s1_full)] + [
                (did, 'kind="session" state="active"', d_txt)
                for d_txt, did in zip(dists, row_ids[1:])
            ]
            answer_str = f"[mem:{id1}] {ans_body}"
            req_ids = [str(id1)]

        slot_order = list(range(k))
        rng.shuffle(slot_order)
        packed_blocks = [raw_blocks[i] for i in slot_order]

        row_dict: Dict[str, Any] = {
            "id": f"comm_ss_qa_{emitted_pos:04d}",
            "question": q_full,
            "doc_txt": _format_mem_result_blocks(packed_blocks),
            "answer": answer_str,
            "source": "commercial_singlesession_dialogue_qa",
            "domain": "commercial_singlesession_dialogue_qa",
            "license_tier": LICENSE_TIER_COMMERCIAL_CLEAN,
            "archetype": int(arch),
            "sub_category": sub_category,
            "is_abstain": False,
            "abstain": False,
            "required_chunk_ids": req_ids,
        }
        if use_two_supports:
            row_dict["bridge_doc_ids"] = list(req_ids)
        out_rows.append(row_dict)
        emitted_pos += 1

    rng.shuffle(out_rows)
    return out_rows, {
        "commercial_singlesession_dialogue_qa": emitted_pos,
        "license_tier": LICENSE_TIER_COMMERCIAL_CLEAN,
        "filtered_eval_q": filtered_q,
        "filtered_eval_p": filtered_p,
    }


def build_nearmiss_and_prose_qa_dataset(
    *,
    output_path: Path,
    v4_sft_paths: Sequence[Path] = (),
    commercial_prose_paths: Sequence[Path] = (),
    squad2_input: Optional[Path] = None,
    include_squad2: bool = True,
    commercial_clean_only: bool = False,
    allow_first_party_v4_sft: bool = False,
    eval_manifest_paths: Sequence[Path] = (),
    n_v4_twin_pairs: int = 200,
    n_squad2_answerable: int = 400,
    n_squad2_unanswerable: int = 200,
    n_bridge2hop: int = 0,
    n_commercial_concise: int = 0,
    n_commercial_bridge2hop: int = 0,
    n_commercial_nearmiss_abs: int = 0,
    n_commercial_multisession_dialogue_pos: int = 0,
    n_commercial_multisession_dialogue_abs: int = 0,
    commercial_multisession_abs_drop_both: bool = False,
    n_commercial_singlesession_dialogue_pos: int = 0,
    chunks_per_row: int = 8,
    max_squad_answer_words: int = 6,
    span_selection: str = "diverse",
    max_v4_answer_words: int = 24,
    seed: int = 20261227,
) -> Dict[str, Any]:
    """End-to-end deterministic builder + fail-closed commercial-clean & zero-eval-leakage audits."""
    want_squad2 = bool(include_squad2) and (
        int(n_squad2_answerable) > 0 or int(n_squad2_unanswerable) > 0 or int(n_bridge2hop) > 0
    )
    if bool(commercial_clean_only):
        if squad2_input is not None or want_squad2:
            raise ValueError(
                "--commercial-clean-only forbids SQuAD v2 (CC-BY-SA-4.0 ShareAlike); pass --no-squad2 "
                "or --squad2-max-pos 0 --squad2-max-abs 0 --bridge2hop-max-pos 0 without --squad2-input"
            )
        for vp in v4_sft_paths:
            assert_commercial_clean_row(path_str=str(vp))
        for cp in commercial_prose_paths:
            assert_commercial_clean_row(path_str=str(cp))

    eval_q_hashes, eval_p_hashes, n_eval_rows = load_eval_leakage_hashes(eval_manifest_paths)

    v4_raw: List[Dict[str, Any]] = []
    if v4_sft_paths and int(n_v4_twin_pairs) > 0:
        for p in v4_sft_paths:
            if not p.is_file():
                raise FileNotFoundError(f"--v4-sft file does not exist: {p}")
            v4_raw.extend(_iter_json_or_jsonl(p))

    all_rows: List[Dict[str, Any]] = []
    v4_stats: Dict[str, int] = {"v4_twin_pairs": 0, "v4_twin_rows": 0, "filtered_eval_q": 0, "filtered_eval_p": 0}
    if v4_raw and int(n_v4_twin_pairs) > 0:
        v4_rows, v4_stats = build_v4_nearmiss_abstention_twins(
            v4_raw,
            n_pairs=int(n_v4_twin_pairs),
            chunks_per_row=int(chunks_per_row),
            max_answer_words=int(max_v4_answer_words),
            seed=int(seed),
            eval_q_hashes=eval_q_hashes,
            eval_p_hashes=eval_p_hashes,
            commercial_clean_only=bool(commercial_clean_only),
            allow_first_party_v4_sft=bool(allow_first_party_v4_sft),
        )
        all_rows.extend(v4_rows)

    comm_stats: Dict[str, Any] = {
        "commercial_concise_prose_qa": 0,
        "commercial_bridge2hop_prose_qa": 0,
        "commercial_nearmiss_abs": 0,
        "license_tier": LICENSE_TIER_COMMERCIAL_CLEAN,
        "filtered_eval_q": 0,
        "filtered_eval_p": 0,
    }
    if int(n_commercial_concise) > 0 or int(n_commercial_bridge2hop) > 0 or int(n_commercial_nearmiss_abs) > 0:
        comm_prose_raw: List[Dict[str, Any]] = []
        for cp in commercial_prose_paths:
            if not cp.is_file():
                raise FileNotFoundError(f"--commercial-prose-jsonl file does not exist: {cp}")
            assert_commercial_clean_row(path_str=str(cp))
            comm_prose_raw.extend(_iter_json_or_jsonl(cp))
        comm_rows, comm_stats = build_commercial_clean_concise_and_bridge_rows(
            commercial_prose_rows=comm_prose_raw,
            n_concise_pos=int(n_commercial_concise),
            n_bridge2hop_pos=int(n_commercial_bridge2hop),
            n_nearmiss_abs=int(n_commercial_nearmiss_abs),
            chunks_per_row=int(chunks_per_row),
            max_answer_words=int(max_squad_answer_words),
            span_selection=str(span_selection),
            seed=int(seed),
            eval_q_hashes=eval_q_hashes,
            eval_p_hashes=eval_p_hashes,
        )
        all_rows.extend(comm_rows)

    ms_stats: Dict[str, Any] = {
        "commercial_multisession_dialogue_qa": 0,
        "commercial_multisession_dialogue_abs": 0,
        "drop_both_supports": bool(commercial_multisession_abs_drop_both),
        "license_tier": LICENSE_TIER_COMMERCIAL_CLEAN,
        "filtered_eval_q": 0,
        "filtered_eval_p": 0,
    }
    if int(n_commercial_multisession_dialogue_pos) > 0 or int(n_commercial_multisession_dialogue_abs) > 0:
        ms_rows, ms_stats = build_commercial_multisession_dialogue_rows(
            n_pos=int(n_commercial_multisession_dialogue_pos),
            n_abs=int(n_commercial_multisession_dialogue_abs),
            chunks_per_row=int(chunks_per_row),
            seed=int(seed),
            eval_q_hashes=eval_q_hashes,
            eval_p_hashes=eval_p_hashes,
            drop_both_supports=bool(commercial_multisession_abs_drop_both),
        )
        all_rows.extend(ms_rows)

    ss_stats: Dict[str, Any] = {
        "commercial_singlesession_dialogue_qa": 0,
        "license_tier": LICENSE_TIER_COMMERCIAL_CLEAN,
        "filtered_eval_q": 0,
        "filtered_eval_p": 0,
    }
    if int(n_commercial_singlesession_dialogue_pos) > 0:
        ss_rows, ss_stats = build_commercial_singlesession_dialogue_rows(
            n_pos=int(n_commercial_singlesession_dialogue_pos),
            chunks_per_row=int(chunks_per_row),
            seed=int(seed),
            eval_q_hashes=eval_q_hashes,
            eval_p_hashes=eval_p_hashes,
        )
        all_rows.extend(ss_rows)

    sq_stats: Dict[str, Any] = {
        "squad2_prose_qa": 0,
        "squad2_nearmiss_abs": 0,
        "bridge2hop_prose_qa": 0,
        "span_selection": str(span_selection),
        "license_tier": LICENSE_TIER_RESEARCH_ONLY_CC_BY_SA,
        "filtered_eval_q": 0,
        "filtered_eval_p": 0,
    }
    if want_squad2:
        sq_raw = load_squad2_train_rows(squad2_input=squad2_input)
        sq_rows, sq_stats = build_squad2_prose_qa_and_nearmiss_rows(
            sq_raw,
            n_answerable=int(n_squad2_answerable),
            n_unanswerable=int(n_squad2_unanswerable),
            n_bridge2hop=int(n_bridge2hop),
            chunks_per_row=int(chunks_per_row),
            max_answer_words=int(max_squad_answer_words),
            span_selection=str(span_selection),
            seed=int(seed),
            eval_q_hashes=eval_q_hashes,
            eval_p_hashes=eval_p_hashes,
            license_tier=LICENSE_TIER_RESEARCH_ONLY_CC_BY_SA,
        )
        all_rows.extend(sq_rows)

    if not all_rows:
        raise RuntimeError("Builder produced 0 rows; check --v4-sft / --commercial-prose-jsonl / --squad2-input inputs and counts.")

    if bool(commercial_clean_only):
        for r in all_rows:
            if r.get("license_tier") != LICENSE_TIER_COMMERCIAL_CLEAN:
                raise ValueError(
                    f"--commercial-clean-only post-audit failed: row {r.get('id')!r} has license_tier={r.get('license_tier')!r}"
                )

    rng = random.Random(int(seed) + 999)
    rng.shuffle(all_rows)

    # Mandatory fail-closed zero-leakage post-audit across EVERY emitted row!
    # Fail closed on empty eval hash sets whenever `--commercial-clean-only` or `--eval-manifests` is active (`#1190`).
    verify_zero_eval_leakage(
        all_rows,
        eval_q_hashes,
        eval_p_hashes,
        require_non_empty_eval=(bool(commercial_clean_only) or bool(eval_manifest_paths)),
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = output_path.with_suffix(output_path.suffix + ".tmp")
    with tmp_path.open("w", encoding="utf-8") as fh:
        for row in all_rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    tmp_path.replace(output_path)

    out_sha = hashlib.sha256(output_path.read_bytes()).hexdigest()
    by_src = Counter(str(r.get("source") or "unknown") for r in all_rows)
    by_lic = Counter(str(r.get("license_tier") or "unknown") for r in all_rows)
    overall_lic = (
        LICENSE_TIER_COMMERCIAL_CLEAN
        if set(by_lic.keys()) == {LICENSE_TIER_COMMERCIAL_CLEAN}
        else LICENSE_TIER_RESEARCH_ONLY_CC_BY_SA
    )
    n_abs = sum(1 for r in all_rows if bool(r.get("is_abstain")))
    manifest = {
        "schema": "mindfall_nearmiss_and_prose_qa_sft_v2",
        "split": "train",
        "commercial_clean_only": bool(commercial_clean_only),
        "license_tier": overall_lic,
        "counts_by_license_tier": dict(sorted(by_lic.items())),
        "output_path": str(output_path),
        "output_sha256": out_sha,
        "seed": int(seed),
        "chunks_per_row": int(chunks_per_row),
        "n_total": len(all_rows),
        "n_positive": len(all_rows) - n_abs,
        "n_abstain": n_abs,
        "counts_by_source": dict(sorted(by_src.items())),
        "v4_twin_stats": v4_stats,
        "commercial_stats": comm_stats,
        "commercial_multisession_stats": ms_stats,
        "commercial_singlesession_stats": ss_stats,
        "squad2_stats": sq_stats,
        "eval_manifests_checked": [str(p) for p in eval_manifest_paths],
        "eval_rows_scanned": n_eval_rows,
        "eval_question_hashes_checked": len(eval_q_hashes),
        "eval_passage_hashes_checked": len(eval_p_hashes),
    }
    manifest_path = output_path.with_suffix(".manifest.json")
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Build zero-leakage v4_sft minimal-deletion near-miss twins + commercial-clean / research-only prose-QA & 2-hop bridge slices."
    )
    p.add_argument("--out", required=True, help="Output JSONL path")
    p.add_argument(
        "--v4-sft",
        nargs="*",
        default=[],
        help="Disjoint commercial-clean v4_sft / multidoc_conflict_sft JSONL(.gz) files for Part A twins and commercial-clean 1-hop/2-hop builders",
    )
    p.add_argument(
        "--commercial-prose-jsonl",
        nargs="*",
        default=[],
        help="Batch 9 (#1148 P0-2): optional verified commercial-clean (MIT/Apache-2.0/CC-BY-4.0) prose QA JSONL files for commercial_concise_prose_qa & commercial_bridge2hop_prose_qa",
    )
    p.add_argument(
        "--commercial-clean-only",
        action="store_true",
        default=False,
        help="Batch 9 (#1148 P0-2): fail closed if any CC-BY-SA-4.0 (SQuAD v2) / ShareAlike / NC source is requested; guarantees 100%% commercial_clean rows",
    )
    p.add_argument(
        "--allow-first-party-v4-sft",
        action="store_true",
        default=False,
        help="Batch 10 (#1190): allow first-party --v4-sft rows without an explicit per-row 'license' key under --commercial-clean-only (still enforces forbidden license & dataset-marker checks and preserves metadata.origin_source)",
    )
    p.add_argument(
        "--squad2-input",
        default="",
        help="Optional local SQuAD v2 train JSON/JSONL file (RESEARCH-ONLY CC-BY-SA-4.0; defaults to HF rajpurkar/squad_v2 split='train')",
    )
    p.add_argument(
        "--no-squad2",
        action="store_true",
        default=False,
        help="Skip Part B/C SQuAD v2 train rows (emit commercial-clean v4_sft twins / commercial prose-QA only)",
    )
    p.add_argument(
        "--eval-manifests",
        nargs="*",
        default=[],
        help="Eval manifest JSON/JSONL(.gz) files (locked_120, HotpotQA, LongMemEval-S, 2Wiki, LoCoMo, LongBench) for mandatory fail-closed question+passage leakage check",
    )
    p.add_argument("--n-v4-twin-pairs", type=int, default=200, help="Number of 1:1 (D+, D-) v4_sft near-miss twin pairs (default 200 = 400 rows)")
    p.add_argument(
        "--n-squad2-answerable",
        "--squad2-max-pos",
        dest="n_squad2_answerable",
        type=int,
        default=400,
        help="Number of SQuAD v2 train prose-QA rows (RESEARCH-ONLY CC-BY-SA-4.0; default 400; pass 0 with --commercial-clean-only)",
    )
    p.add_argument(
        "--n-squad2-unanswerable",
        "--squad2-max-abs",
        dest="n_squad2_unanswerable",
        type=int,
        default=200,
        help="Number of SQuAD v2 train adversarial near-miss abstention rows (RESEARCH-ONLY CC-BY-SA-4.0; default 200; pass 0 with --commercial-clean-only)",
    )
    p.add_argument("--bridge2hop-max-pos", type=int, default=0, help="Batch 9 (#1138): number of HotpotQA-free 2-hop bridge concise prose-QA rows built from SQuAD v2 train (RESEARCH-ONLY CC-BY-SA-4.0; default 0)")
    p.add_argument("--commercial-concise-max-pos", type=int, default=0, help="Batch 9 (#1148/#1151 P0-2): number of 100%% commercial-clean short-span 1-hop concise Title: prose-QA rows (default 0; e.g. 400)")
    p.add_argument("--commercial-bridge2hop-max-pos", type=int, default=0, help="Batch 9 (#1148/#1151 P0-2): number of 100%% commercial-clean 2-hop bridge concise Title: prose-QA rows with bridge_doc_ids (default 0; e.g. 300)")
    p.add_argument("--commercial-nearmiss-max-abs", type=int, default=0, help="Batch 9 (#1151 P0-2): number of 100%% commercial-clean matched Title: near-miss abstention rows (default 0; e.g. 200)")
    p.add_argument("--n-commercial-multisession-dialogue-pos", type=int, default=0, help="Batch 10 (#1187): number of 100%% commercial-clean dated 2-session dialogue aggregation rows (10-22w cited gold, bridge_doc_ids for Lever #4, excluded from CONCISE_PROSE_LOSS_SOURCES; default 0)")
    p.add_argument("--n-commercial-multisession-dialogue-abs", type=int, default=0, help="Batch 10 (#1187): number of matched commercial-clean dated 2-session dialogue near-miss abstention twins (default 0)")
    p.add_argument("--commercial-multisession-abs-drop-both", action="store_true", default=False, help="Batch 11 (#1357): replace BOTH support sessions (s1 AND s2) with non-leaking distractors on commercial_multisession_dialogue_abs while keeping exact (mem_id, Session S{k}, date) headers (0 relevant sessions; default False)")
    p.add_argument("--n-commercial-singlesession-dialogue-pos", type=int, default=0, help="Batch 11 (#1357): number of 100%% commercial-clean dated single-session dialogue QA rows (1 relevant session + k-1 distractors -> concise cited answer, excluded from CONCISE_PROSE_LOSS_SOURCES; default 0)")
    p.add_argument("--span-selection", choices=("shortest", "diverse"), default="diverse", help="Batch 9 (#1138): answer span selection mode ('diverse' prefers informative multi-word spans within 1..max_squad_answer_words and stratifies length buckets; default 'diverse')")
    p.add_argument("--chunks-per-row", type=int, default=8, help="Uniform chunks per packed row (default 8)")
    p.add_argument("--max-squad-answer-words", type=int, default=6, help="Max answer words for concise prose-QA & 2-hop bridge rows (default 6)")
    p.add_argument("--max-v4-answer-words", type=int, default=24, help="Max answer words for v4_sft twin rows (default 24)")
    p.add_argument("--seed", type=int, default=20261227)
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    manifest = build_nearmiss_and_prose_qa_dataset(
        output_path=Path(args.out),
        v4_sft_paths=[Path(p) for p in (args.v4_sft or []) if str(p).strip()],
        commercial_prose_paths=[Path(p) for p in (args.commercial_prose_jsonl or []) if str(p).strip()],
        squad2_input=Path(args.squad2_input) if str(args.squad2_input or "").strip() else None,
        include_squad2=not bool(args.no_squad2),
        commercial_clean_only=bool(args.commercial_clean_only),
        allow_first_party_v4_sft=bool(args.allow_first_party_v4_sft),
        eval_manifest_paths=[Path(p) for p in (args.eval_manifests or []) if str(p).strip()],
        n_v4_twin_pairs=int(args.n_v4_twin_pairs),
        n_squad2_answerable=int(args.n_squad2_answerable),
        n_squad2_unanswerable=int(args.n_squad2_unanswerable),
        n_bridge2hop=int(args.bridge2hop_max_pos),
        n_commercial_concise=int(args.commercial_concise_max_pos),
        n_commercial_bridge2hop=int(args.commercial_bridge2hop_max_pos),
        n_commercial_nearmiss_abs=int(args.commercial_nearmiss_max_abs),
        n_commercial_multisession_dialogue_pos=int(args.n_commercial_multisession_dialogue_pos),
        n_commercial_multisession_dialogue_abs=int(args.n_commercial_multisession_dialogue_abs),
        commercial_multisession_abs_drop_both=bool(args.commercial_multisession_abs_drop_both),
        n_commercial_singlesession_dialogue_pos=int(args.n_commercial_singlesession_dialogue_pos),
        chunks_per_row=int(args.chunks_per_row),
        max_squad_answer_words=int(args.max_squad_answer_words),
        span_selection=str(args.span_selection),
        max_v4_answer_words=int(args.max_v4_answer_words),
        seed=int(args.seed),
    )
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
