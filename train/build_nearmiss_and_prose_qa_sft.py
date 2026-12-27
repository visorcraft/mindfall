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
) -> None:
    """Fail-closed post-build audit: assert 0 question hashes, 0 passage hashes, and 0 eval markers."""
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
) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    """Part A: Build 1:1 minimal-deletion near-miss `(D+, D-)` twins from disjoint `v4_sft` rows.

    Both `D+` and `D-` have the exact same chunk count (`chunks_per_row`) and share identical
    high-overlap sibling & top-lexical-overlap distractor chunks; ONLY the cited / answer-bearing
    chunk(s) are replaced in `D-` so KV must verify exact fact presence rather than topical overlap!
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
        ex = _extract_v4_row_fields(raw)
        if ex is None:
            continue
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

        # Assign fresh deterministic numeric IDs so D+ and D- have identical ID distributions
        # and rewrite D+ gold citation IDs cleanly to match!
        pair_id = f"nm_v4_{pair_count:04d}"
        pos_id_map: Dict[str, int] = {}
        d_plus_blocks: List[Tuple[int, str, str]] = []
        for orig_bid, attrs, body_s in d_plus_raw:
            id_cursor += 1
            if orig_bid:
                pos_id_map[orig_bid] = id_cursor
            d_plus_blocks.append((id_cursor, attrs, body_s))
        d_minus_blocks: List[Tuple[int, str, str]] = []
        for _orig_bid, attrs, body_s in d_minus_raw:
            id_cursor += 1
            d_minus_blocks.append((id_cursor, attrs, body_s))

        # Rewrite `[mem:<old>]` in D+ answer to the assigned fresh numeric IDs.
        def _remap_cite(m: re.Match) -> str:
            old_id = m.group(1)
            new_id = pos_id_map.get(old_id)
            return f"[mem:{new_id}]" if new_id is not None else m.group(0)

        remapped_ans = _CITE_ID_RE.sub(_remap_cite, pr["answer"])
        req_ids_pos = [str(pos_id_map[cid]) for cid in pr["cited_ids"] if cid in pos_id_map]
        if not req_ids_pos:
            continue

        rng.shuffle(d_plus_blocks)
        rng.shuffle(d_minus_blocks)

        out_rows.append(
            {
                "id": f"nearmiss_twin_{pair_count:04d}_pos",
                "question": pr["question"],
                "doc_txt": _format_mem_result_blocks(d_plus_blocks),
                "answer": remapped_ans,
                "source": "nearmiss_pos_twin",
                "domain": "nearmiss_v4_twin",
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


def build_squad2_prose_qa_and_nearmiss_rows(
    squad_rows: Sequence[Mapping[str, Any]],
    *,
    n_answerable: int = 400,
    n_unanswerable: int = 200,
    chunks_per_row: int = 8,
    max_answer_words: int = 4,
    max_per_title: int = 3,
    seed: int = 20261227,
    eval_q_hashes: Optional[Set[str]] = None,
    eval_p_hashes: Optional[Set[str]] = None,
) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    """Part B: Build multi-chunk `Title:` `squad2_prose_qa` (`1–4w` entity spans) +
    `squad2_nearmiss_abs` (human-written adversarial unanswerable paragraphs) strictly from
    `SQuAD v2 train`.
    """
    if int(n_answerable) <= 0 and int(n_unanswerable) <= 0:
        return [], {
            "squad2_prose_qa": 0,
            "squad2_nearmiss_abs": 0,
            "filtered_eval_q": 0,
            "filtered_eval_p": 0,
        }
    if int(chunks_per_row) < 2:
        raise ValueError(f"chunks_per_row must be >= 2 (got {chunks_per_row!r})")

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
            # Pick shortest clean extractive span present in context within 1..=max_answer_words.
            short_cands = []
            for a in ans_list:
                aw = _norm_word_list(a)
                if 1 <= len(aw) <= int(max_answer_words) and a in ctx:
                    short_cands.append((len(aw), len(a), a))
            if not short_cands:
                continue
            short_cands.sort()
            best_ans = short_cands[0][2]
            pos_cands.append(
                {
                    "title": title,
                    "p_idx": p_idx,
                    "question": q,
                    "q_toks": _content_tokens(q),
                    "answer": best_ans,
                    "ans_norm": normalize_leakage_text(best_ans),
                    "ans_symbols": sorted(set(_SYMBOL_RE.findall(best_ans))),
                }
            )

    if len(para_pool) < int(chunks_per_row):
        return [], {
            "squad2_prose_qa": 0,
            "squad2_nearmiss_abs": 0,
            "filtered_eval_q": filtered_q,
            "filtered_eval_p": filtered_p,
        }

    def _select_distractor_para_indices(
        primary_p_idx: int,
        title: str,
        q_toks: Set[str],
        need: int,
        *,
        allow_same_title_siblings: bool = True,
        use_inv_idx_overlap: bool = True,
        forbid_ans_norm: str = "",
        forbid_ans_syms: Sequence[str] = (),
    ) -> List[int]:
        picked: List[int] = []
        used: Set[int] = {primary_p_idx}

        def _ok(pi: int) -> bool:
            if pi in used:
                return False
            t_i, c_txt, _toks, _ph, b_hs = para_pool[pi]
            if not allow_same_title_siblings and t_i == title:
                return False
            if b_hs & ep_h:
                return False
            if forbid_ans_norm and _block_leaks_answer(c_txt, forbid_ans_norm, forbid_ans_syms):
                return False
            return True

        # 1. Up to 3 sibling paragraphs from the SAME Wikipedia article (answerable rows only;
        #    for unanswerable rows, avoid other same-article paragraphs that might answer the question!)
        if allow_same_title_siblings:
            sibs = [pi for pi in paras_by_title.get(title, ()) if pi != primary_p_idx]
            rng.shuffle(sibs)
            for pi in sibs:
                if len(picked) >= min(3, need):
                    break
                if _ok(pi):
                    used.add(pi)
                    picked.append(pi)

        # 2. High-lexical-overlap paragraphs (answerable rows ONLY — disabled on squad2_nearmiss_abs
        #    so entity-swapped adversarial questions never pull the swapped entity's real article!)
        if use_inv_idx_overlap and len(picked) < need:
            scores: Counter = Counter()
            for tok in q_toks:
                for pi in inv_idx.get(tok, ()):
                    if pi not in used:
                        scores[pi] += 1
            for pi, _ in scores.most_common(max(48, need * 8)):
                if len(picked) >= need:
                    break
                if _ok(pi):
                    used.add(pi)
                    picked.append(pi)

        # 3. For unanswerable rows (use_inv_idx_overlap=False), sample random cross-article paragraphs
        #    strictly preferring ZERO question-token overlap (fallback lowest overlap).
        if not use_inv_idx_overlap and len(picked) < need:
            sample_n = min(len(para_pool), max(64, need * 16))
            cands_pool = rng.sample(range(len(para_pool)), sample_n)
            scored_low: List[Tuple[int, int]] = []
            for pi in cands_pool:
                if _ok(pi):
                    ov = len(q_toks & para_pool[pi][2])
                    scored_low.append((ov, pi))
            scored_low.sort(key=lambda t: t[0])
            for _ov, pi in scored_low:
                if len(picked) >= need:
                    break
                if pi not in used:
                    used.add(pi)
                    picked.append(pi)

        # 4. Random non-colliding fallback to reach exact `chunks_per_row`
        attempts = 0
        while len(picked) < need and attempts < 80:
            attempts += 1
            pi = rng.randrange(len(para_pool))
            if _ok(pi):
                used.add(pi)
                picked.append(pi)
        return picked

    def _diverse_pick(cands: List[Dict[str, Any]], target: int) -> List[Dict[str, Any]]:
        if target <= 0 or not cands:
            return []
        rng.shuffle(cands)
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
    id_cursor = 860_000
    n_pos_emitted = 0
    n_abs_emitted = 0
    need_dists = int(chunks_per_row) - 1

    for c in _diverse_pick(pos_cands, int(n_answerable)):
        dists = _select_distractor_para_indices(
            c["p_idx"],
            c["title"],
            c["q_toks"],
            need_dists,
            forbid_ans_norm=c["ans_norm"],
            forbid_ans_syms=c["ans_symbols"],
        )
        if len(dists) < need_dists:
            continue
        id_cursor += 1
        gold_id = id_cursor
        g_title, g_ctx, _, _, _ = para_pool[c["p_idx"]]
        blocks: List[Tuple[int, str, str]] = [(gold_id, 'kind="passage" state="active"', f"Title: {g_title}\n{g_ctx}")]
        for dpi in dists:
            id_cursor += 1
            d_title, d_ctx, _, _, _ = para_pool[dpi]
            blocks.append((id_cursor, 'kind="passage" state="active"', f"Title: {d_title}\n{d_ctx}"))
        rng.shuffle(blocks)
        out_rows.append(
            {
                "id": f"squad2_qa_{n_pos_emitted:04d}",
                "question": c["question"],
                "doc_txt": _format_mem_result_blocks(blocks),
                "answer": f"[mem:{gold_id}] {c['answer']}",
                "source": "squad2_prose_qa",
                "domain": "squad2_prose_qa",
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
        )
        if len(dists) < need_dists:
            continue
        id_cursor += 1
        adv_id = id_cursor
        a_title, a_ctx, _, _, _ = para_pool[c["p_idx"]]
        blocks = [(adv_id, 'kind="passage" state="active"', f"Title: {a_title}\n{a_ctx}")]
        for dpi in dists:
            id_cursor += 1
            d_title, d_ctx, _, _, _ = para_pool[dpi]
            blocks.append((id_cursor, 'kind="passage" state="active"', f"Title: {d_title}\n{d_ctx}"))
        rng.shuffle(blocks)
        out_rows.append(
            {
                "id": f"squad2_abs_{n_abs_emitted:04d}",
                "question": c["question"],
                "doc_txt": _format_mem_result_blocks(blocks),
                "answer": CANONICAL_ABSTENTION_TEXT,
                "source": "squad2_nearmiss_abs",
                "domain": "squad2_nearmiss_abs",
                "is_abstain": True,
                "abstain": True,
                "required_chunk_ids": [],
            }
        )
        n_abs_emitted += 1

    return out_rows, {
        "squad2_prose_qa": n_pos_emitted,
        "squad2_nearmiss_abs": n_abs_emitted,
        "filtered_eval_q": filtered_q,
        "filtered_eval_p": filtered_p,
    }


def build_nearmiss_and_prose_qa_dataset(
    *,
    output_path: Path,
    v4_sft_paths: Sequence[Path] = (),
    squad2_input: Optional[Path] = None,
    include_squad2: bool = True,
    eval_manifest_paths: Sequence[Path] = (),
    n_v4_twin_pairs: int = 200,
    n_squad2_answerable: int = 400,
    n_squad2_unanswerable: int = 200,
    chunks_per_row: int = 8,
    max_squad_answer_words: int = 4,
    max_v4_answer_words: int = 24,
    seed: int = 20261227,
) -> Dict[str, Any]:
    """End-to-end deterministic builder + fail-closed zero-eval-leakage audit."""
    eval_q_hashes, eval_p_hashes, n_eval_rows = load_eval_leakage_hashes(eval_manifest_paths)

    all_rows: List[Dict[str, Any]] = []
    v4_stats: Dict[str, int] = {"v4_twin_pairs": 0, "v4_twin_rows": 0, "filtered_eval_q": 0, "filtered_eval_p": 0}
    if v4_sft_paths and int(n_v4_twin_pairs) > 0:
        v4_raw: List[Dict[str, Any]] = []
        for p in v4_sft_paths:
            if not p.is_file():
                raise FileNotFoundError(f"--v4-sft file does not exist: {p}")
            v4_raw.extend(_iter_json_or_jsonl(p))
        v4_rows, v4_stats = build_v4_nearmiss_abstention_twins(
            v4_raw,
            n_pairs=int(n_v4_twin_pairs),
            chunks_per_row=int(chunks_per_row),
            max_answer_words=int(max_v4_answer_words),
            seed=int(seed),
            eval_q_hashes=eval_q_hashes,
            eval_p_hashes=eval_p_hashes,
        )
        all_rows.extend(v4_rows)

    sq_stats: Dict[str, int] = {
        "squad2_prose_qa": 0,
        "squad2_nearmiss_abs": 0,
        "filtered_eval_q": 0,
        "filtered_eval_p": 0,
    }
    if include_squad2 and (int(n_squad2_answerable) > 0 or int(n_squad2_unanswerable) > 0):
        sq_raw = load_squad2_train_rows(squad2_input=squad2_input)
        sq_rows, sq_stats = build_squad2_prose_qa_and_nearmiss_rows(
            sq_raw,
            n_answerable=int(n_squad2_answerable),
            n_unanswerable=int(n_squad2_unanswerable),
            chunks_per_row=int(chunks_per_row),
            max_answer_words=int(max_squad_answer_words),
            seed=int(seed),
            eval_q_hashes=eval_q_hashes,
            eval_p_hashes=eval_p_hashes,
        )
        all_rows.extend(sq_rows)

    if not all_rows:
        raise RuntimeError("Builder produced 0 rows; check --v4-sft / --squad2-input inputs and counts.")

    rng = random.Random(int(seed) + 999)
    rng.shuffle(all_rows)

    # Mandatory fail-closed zero-leakage post-audit across EVERY emitted row!
    verify_zero_eval_leakage(all_rows, eval_q_hashes, eval_p_hashes)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = output_path.with_suffix(output_path.suffix + ".tmp")
    with tmp_path.open("w", encoding="utf-8") as fh:
        for row in all_rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    tmp_path.replace(output_path)

    out_sha = hashlib.sha256(output_path.read_bytes()).hexdigest()
    by_src = Counter(str(r.get("source") or "unknown") for r in all_rows)
    n_abs = sum(1 for r in all_rows if bool(r.get("is_abstain")))
    manifest = {
        "schema": "mindfall_nearmiss_and_prose_qa_sft_v1",
        "split": "train",
        "output_path": str(output_path),
        "output_sha256": out_sha,
        "seed": int(seed),
        "chunks_per_row": int(chunks_per_row),
        "n_total": len(all_rows),
        "n_positive": len(all_rows) - n_abs,
        "n_abstain": n_abs,
        "counts_by_source": dict(sorted(by_src.items())),
        "v4_twin_stats": v4_stats,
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
        description="Build zero-leakage v4_sft minimal-deletion near-miss twins + SQuAD v2 train prose-QA/unanswerable slice."
    )
    p.add_argument("--out", required=True, help="Output JSONL path")
    p.add_argument(
        "--v4-sft",
        nargs="*",
        default=[],
        help="Disjoint v4_sft JSONL(.gz) files for Part A minimal-deletion near-miss twins",
    )
    p.add_argument(
        "--squad2-input",
        default="",
        help="Optional local SQuAD v2 train JSON/JSONL file (defaults to HF rajpurkar/squad_v2 split='train')",
    )
    p.add_argument(
        "--no-squad2",
        action="store_true",
        default=False,
        help="Skip Part B SQuAD v2 train rows (emit Part A v4_sft twins only)",
    )
    p.add_argument(
        "--eval-manifests",
        nargs="*",
        default=[],
        help="Eval manifest JSON/JSONL(.gz) files (locked_120, HotpotQA, LongMemEval-S, 2Wiki, LoCoMo, LongBench) for mandatory fail-closed question+passage leakage check",
    )
    p.add_argument("--n-v4-twin-pairs", type=int, default=200, help="Number of 1:1 (D+, D-) v4_sft near-miss twin pairs (default 200 = 400 rows)")
    p.add_argument("--n-squad2-answerable", type=int, default=400, help="Number of SQuAD v2 train 1-4w prose-QA rows (default 400)")
    p.add_argument("--n-squad2-unanswerable", type=int, default=200, help="Number of SQuAD v2 train adversarial near-miss abstention rows (default 200)")
    p.add_argument("--chunks-per-row", type=int, default=8, help="Uniform chunks per packed row (default 8)")
    p.add_argument("--max-squad-answer-words", type=int, default=4, help="Max answer words for squad2_prose_qa (default 4)")
    p.add_argument("--max-v4-answer-words", type=int, default=24, help="Max answer words for v4_sft twin rows (default 24)")
    p.add_argument("--seed", type=int, default=20261227)
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    manifest = build_nearmiss_and_prose_qa_dataset(
        output_path=Path(args.out),
        v4_sft_paths=[Path(p) for p in (args.v4_sft or []) if str(p).strip()],
        squad2_input=Path(args.squad2_input) if str(args.squad2_input or "").strip() else None,
        include_squad2=not bool(args.no_squad2),
        eval_manifest_paths=[Path(p) for p in (args.eval_manifests or []) if str(p).strip()],
        n_v4_twin_pairs=int(args.n_v4_twin_pairs),
        n_squad2_answerable=int(args.n_squad2_answerable),
        n_squad2_unanswerable=int(args.n_squad2_unanswerable),
        chunks_per_row=int(args.chunks_per_row),
        max_squad_answer_words=int(args.max_squad_answer_words),
        max_v4_answer_words=int(args.max_v4_answer_words),
        seed=int(args.seed),
    )
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
