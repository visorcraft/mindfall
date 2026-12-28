"""Shared Mindfall Approach 1 memory-control protocol utilities.

Zero-Python-on-MongrelDB contract:
This module operates purely on text spans, JSONL records, and flat f32/numpy
arrays. It never imports or connects to MongrelDB.
"""

from __future__ import annotations

import gzip
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Optional, Sequence, Tuple

import numpy as np

# Valid routing modes for <mem_query mode="...">
VALID_QUERY_MODES = frozenset({"hybrid", "exact", "as_of"})
MAX_QUERY_LIMIT = 50
_I64_MIN = -(1 << 63)
_I64_MAX = (1 << 63) - 1
_UNCLOSED_MEM_RESULT_RE = re.compile(r"<mem_result(?=[\s/>]|$)", re.DOTALL)
_UNCLOSED_MEM_CONTROL_RE = re.compile(
    r'<mem_(?:query|write|supersede|retire)(?=[\s/>]|$)(?:"[^"]*"|[^">])*>.*$',
    re.DOTALL,
)

# Special memory-control tags used by Approach 1
MEM_QUERY_OPEN_RE = re.compile(
    r'<mem_query(?=\s|/?>)(?P<attrs>(?:"[^"]*"|[^">])*)>', re.DOTALL
)
MEM_QUERY_FULL_RE = re.compile(
    r'<mem_query(?=\s|/?>)(?P<attrs>(?:"[^"]*"|[^">])*)>(?P<body>.*?)</mem_query>',
    re.DOTALL,
)
MEM_RESULT_FULL_RE = re.compile(
    r'<mem_result(?=\s|/?>)(?P<attrs>(?:"[^"]*"|[^">])*?)(?:/>|>(?P<body>.*?)</mem_result>)',
    re.DOTALL,
)
MEM_WRITE_FULL_RE = re.compile(
    r'<mem_write(?=\s|/?>)(?P<attrs>(?:"[^"]*"|[^">])*)>(?P<body>.*?)</mem_write>',
    re.DOTALL,
)
MEM_SUPERSEDE_FULL_RE = re.compile(
    r'<mem_supersede(?=\s|/?>)(?P<attrs>(?:"[^"]*"|[^">])*?)(?:/>|>(?P<body>.*?)</mem_supersede>)',
    re.DOTALL,
)
MEM_RETIRE_FULL_RE = re.compile(
    r'<mem_retire(?=\s|/?>)(?P<attrs>(?:"[^"]*"|[^">])*?)(?:/>|>(?P<body>.*?)</mem_retire>)',
    re.DOTALL,
)
MEM_RETIRE_OPEN_RE = re.compile(
    r'<mem_retire(?=\s|/?>)(?P<attrs>(?:"[^"]*"|[^">])*)>',
    re.DOTALL,
)
MEM_NOOP_RE = re.compile(r"<mem_noop\s*/>")
_VALID_KIND_RE = re.compile(r"^[A-Za-z0-9_-]+$")

# Attribute parser: key="value" (strict double-quoted attributes)
ATTR_RE = re.compile(r'([a-zA-Z_][a-zA-Z0-9_-]*)\s*=\s*"([^"]*)"')

# Citation patterns inside grounded model outputs: [mem:123], [id=123], <cite id="123"/>
CITATION_PATTERNS = (
    re.compile(r"\[mem:(\d+)\]"),
    re.compile(r"\[id=(\d+)\]"),
    re.compile(r'<cite\s+id="(\d+)"\s*/>'),
)

# Structured memory result header id pattern inside <mem_result> blocks ONLY.
# Intentionally excludes loose body patterns like `id="77"` or `id=77` so ordinary
# source code/HTML inside a result body cannot spoof a memory identifier.
RESULT_ID_PATTERNS = (
    re.compile(r"\[mem:(\d+)(?:\s+[^\]]*)?\]"),
)

# Common abstention markers
ABSTENTION_RE = re.compile(
    r"\b("
    r"i\s+don't\s+know|"
    r"i\s+do\s+not\s+know|"
    r"cannot\s+determine|"
    r"can't\s+determine|"
    r"insufficient\s+(?:evidence|information|context)|"
    r"no\s+(?:relevant\s+)?(?:memory|memories|evidence|record|records)\s+found|"
    r"not\s+(?:present|found)\s+in\s+(?:memory|the\s+retrieved)|"
    r"unable\s+to\s+(?:verify|confirm|answer)"
    r")\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class ParsedMemQuery:
    raw: str
    start: int
    end: int
    attrs: Dict[str, str]
    body: str
    valid: bool
    errors: Tuple[str, ...] = ()

    @property
    def mode(self) -> Optional[str]:
        return self.attrs.get("mode")

    @property
    def repo(self) -> Optional[str]:
        return self.attrs.get("repo")

    @property
    def as_of(self) -> Optional[str]:
        return self.attrs.get("as_of")

    @property
    def prefix(self) -> Optional[str]:
        return self.attrs.get("prefix")

    @property
    def symbols(self) -> Tuple[str, ...]:
        raw = self.attrs.get("symbols", "").strip()
        if not raw:
            return ()
        return tuple(s.strip() for s in raw.split(",") if s.strip())

    @property
    def limit(self) -> Optional[int]:
        raw = self.attrs.get("limit", "").strip()
        if not raw:
            return None
        try:
            val = int(raw)
        except ValueError:
            return None
        return val if val > 0 else None


@dataclass(frozen=True)
class ParsedMemSupersede:
    raw: str
    start: int
    end: int
    attrs: Dict[str, str]
    body: str
    target_id: Optional[str]
    valid: bool
    errors: Tuple[str, ...] = ()


@dataclass(frozen=True)
class ParsedMemRetire:
    raw: str
    start: int
    end: int
    attrs: Dict[str, str]
    target_id: Optional[str]
    reason: str
    valid: bool
    errors: Tuple[str, ...] = ()


@dataclass(frozen=True)
class ParsedMemWrite:
    raw: str
    start: int
    end: int
    attrs: Dict[str, str]
    body: str
    valid: bool
    errors: Tuple[str, ...] = ()


@dataclass
class MaskingStats:
    total_tokens: int = 0
    supervised_tokens: int = 0
    mem_result_spans: int = 0
    mem_result_tokens_masked: int = 0
    prompt_tokens_masked: int = 0


_XML_ENTITY_MAP = {
    "amp": "&",
    "lt": "<",
    "gt": ">",
    "quot": '"',
    "apos": "'",
    "#10": "\n",
    "#13": "\r",
}
_XML_ENTITY_RE = re.compile(r"&(amp|lt|gt|quot|apos|#10|#13);")


def _xml_unescape_attr(val: str) -> str:
    if "&" not in val:
        return val
    return _XML_ENTITY_RE.sub(lambda m: _XML_ENTITY_MAP[m.group(1)], val)


def parse_xml_attrs(attr_str: str) -> Tuple[Dict[str, str], List[str]]:
    """Parse strict double-quoted XML-style attributes and flag malformed leftovers."""
    attrs: Dict[str, str] = {}
    errors: List[str] = []
    pos = 0
    s = attr_str.strip()
    if not s:
        return attrs, errors
    for match in ATTR_RE.finditer(s):
        gap = s[pos : match.start()].strip()
        if gap:
            errors.append(f"malformed attribute fragment: {gap!r}")
        key, val = match.group(1), _xml_unescape_attr(match.group(2))
        if key in attrs:
            errors.append(f"duplicate attribute: {key}")
        attrs[key] = val
        pos = match.end()
    tail = s[pos:].strip()
    if tail:
        errors.append(f"malformed trailing attribute fragment: {tail!r}")
    return attrs, errors


def parse_mem_queries(text: str) -> List[ParsedMemQuery]:
    """Extract and validate all <mem_query ...>...</mem_query> spans."""
    results: List[ParsedMemQuery] = []
    matched_starts = set()

    for m in MEM_QUERY_FULL_RE.finditer(text):
        matched_starts.add(m.start())
        attrs, errors = parse_xml_attrs(m.group("attrs"))
        body = m.group("body").strip()
        mode = attrs.get("mode")
        if mode is None:
            errors.append("missing required attribute: mode")
        elif mode not in VALID_QUERY_MODES:
            errors.append(f"invalid mode: {mode!r}")
        if mode == "as_of":
            as_of = attrs.get("as_of", "").strip()
            if not as_of:
                errors.append("mode='as_of' requires non-empty as_of attribute")
            else:
                try:
                    ts_val = int(as_of)
                    if not (_I64_MIN <= ts_val <= _I64_MAX):
                        errors.append(f"as_of timestamp out of i64 range: {as_of!r}")
                except ValueError:
                    errors.append(f"mode='as_of' requires integer as_of, got {as_of!r}")
        elif "as_of" in attrs:
            as_of = attrs["as_of"].strip()
            try:
                ts_val = int(as_of)
                if not (_I64_MIN <= ts_val <= _I64_MAX):
                    errors.append(f"as_of timestamp out of i64 range: {as_of!r}")
            except ValueError:
                errors.append(f"invalid as_of timestamp: {as_of!r}")
        if "repo" in attrs and not attrs["repo"].strip():
            errors.append("repo attribute must not be empty")
        if "limit" in attrs:
            lim_raw = attrs["limit"].strip()
            try:
                lim_val = int(lim_raw)
                if lim_val <= 0 or lim_val > MAX_QUERY_LIMIT:
                    errors.append(
                        f"limit {lim_val} out of range 1..={MAX_QUERY_LIMIT}"
                    )
            except ValueError:
                errors.append(f"invalid limit attribute: {lim_raw!r}")
        if "symbols" in attrs:
            sym_items = [s.strip() for s in attrs["symbols"].split(",") if s.strip()]
            if not sym_items:
                errors.append("mem_query symbols attribute must not be empty")
        allowed_keys = {"mode", "repo", "as_of", "prefix", "limit", "symbols"}
        for k in attrs:
            if k not in allowed_keys:
                errors.append(f"unknown attribute: {k}")
        if not body:
            errors.append("empty query body")
        results.append(
            ParsedMemQuery(
                raw=m.group(0),
                start=m.start(),
                end=m.end(),
                attrs=attrs,
                body=body,
                valid=(len(errors) == 0),
                errors=tuple(errors),
            )
        )

    # Detect unclosed <mem_query ...> tags as invalid queries
    for m in MEM_QUERY_OPEN_RE.finditer(text):
        if m.start() not in matched_starts:
            attrs, errors = parse_xml_attrs(m.group("attrs"))
            errors.append("unclosed <mem_query> tag")
            results.append(
                ParsedMemQuery(
                    raw=m.group(0),
                    start=m.start(),
                    end=m.end(),
                    attrs=attrs,
                    body="",
                    valid=False,
                    errors=tuple(errors),
                )
            )

    results.sort(key=lambda q: q.start)
    return results


def parse_mem_supersedes(text: str) -> List[ParsedMemSupersede]:
    """Extract and validate <mem_supersede id="...">...</mem_supersede> spans (1:1 with Rust)."""
    results: List[ParsedMemSupersede] = []
    allowed_keys = {"id", "kind", "symbol"}
    for m in MEM_SUPERSEDE_FULL_RE.finditer(text):
        attrs, errors = parse_xml_attrs(m.group("attrs"))
        for k in attrs:
            if k not in allowed_keys:
                errors.append(f"unknown attribute: {k}")
        body = (m.group("body") or "").strip()
        if m.group(0).rstrip().endswith("/>"):
            errors.append("<mem_supersede> must not be self-closing")
        elif not body:
            errors.append("empty <mem_supersede> body")
        target_id = attrs.get("id")
        if not target_id or not target_id.strip():
            errors.append("missing required attribute: id")
            target_id = None
        else:
            raw_id = target_id.strip()
            try:
                int(raw_id)
                target_id = raw_id
            except ValueError:
                errors.append(f"invalid id attribute: {raw_id!r}")
                target_id = None
        if "kind" in attrs and not _VALID_KIND_RE.match(attrs["kind"].strip()):
            errors.append(f"invalid mem_supersede kind: {attrs['kind']!r}")
        results.append(
            ParsedMemSupersede(
                raw=m.group(0),
                start=m.start(),
                end=m.end(),
                attrs=attrs,
                body=body,
                target_id=target_id,
                valid=(len(errors) == 0),
                errors=tuple(errors),
            )
        )
    return results


def parse_mem_retires(text: str) -> List[ParsedMemRetire]:
    """Extract and validate <mem_retire id="..." reason="..."/> or paired <mem_retire> spans."""
    results: List[ParsedMemRetire] = []
    matched_starts = set()
    for m in MEM_RETIRE_FULL_RE.finditer(text):
        matched_starts.add(m.start())
        attrs, errors = parse_xml_attrs(m.group("attrs"))
        for k in attrs:
            if k not in {"id", "reason"}:
                errors.append(f"unknown attribute: {k}")
        raw_id = (attrs.get("id") or "").strip()
        target_id: Optional[str] = None
        if not raw_id:
            errors.append("missing required attribute: id")
        else:
            try:
                iv = int(raw_id)
                if iv <= 0:
                    errors.append(f"id must be positive integer, got {raw_id!r}")
                else:
                    target_id = str(iv)
            except ValueError:
                errors.append(f"invalid id attribute: {raw_id!r}")
        body = (m.group("body") or "").strip()
        if "reason" in attrs and not attrs["reason"].strip():
            errors.append("reason attribute must not be empty")
            reason = ""
        else:
            reason = (attrs.get("reason") or "").strip() or body
            if not reason:
                errors.append("missing non-empty reason attribute or body")
        results.append(
            ParsedMemRetire(
                raw=m.group(0),
                start=m.start(),
                end=m.end(),
                attrs=attrs,
                target_id=target_id,
                reason=reason,
                valid=(len(errors) == 0),
                errors=tuple(errors),
            )
        )

    for m in MEM_RETIRE_OPEN_RE.finditer(text):
        if m.start() not in matched_starts:
            attrs, errors = parse_xml_attrs(m.group("attrs"))
            errors.append("unclosed <mem_retire> tag")
            results.append(
                ParsedMemRetire(
                    raw=m.group(0),
                    start=m.start(),
                    end=m.end(),
                    attrs=attrs,
                    target_id=attrs.get("id"),
                    reason=(attrs.get("reason") or "").strip(),
                    valid=False,
                    errors=tuple(errors),
                )
            )
    results.sort(key=lambda r: r.start)
    return results


def parse_mem_writes(text: str) -> List[ParsedMemWrite]:
    """Extract and validate <mem_write kind="..." symbol="...">...</mem_write> spans (1:1 with Rust)."""
    results: List[ParsedMemWrite] = []
    allowed_keys = {"kind", "symbol", "repo", "lineage"}
    for m in MEM_WRITE_FULL_RE.finditer(text):
        attrs, errors = parse_xml_attrs(m.group("attrs"))
        for k in attrs:
            if k not in allowed_keys:
                errors.append(f"unknown attribute: {k}")
        kind = (attrs.get("kind") or "").strip()
        if not kind:
            errors.append("missing required attribute: kind")
        elif not _VALID_KIND_RE.match(kind):
            errors.append(f"invalid mem_write kind: {kind!r}")
        if "repo" in attrs and not attrs["repo"].strip():
            errors.append("repo attribute must not be empty")
        if "lineage" in attrs:
            raw_lin = attrs["lineage"].strip()
            try:
                int(raw_lin)
            except ValueError:
                errors.append(f"invalid lineage attribute: {raw_lin!r}")
        body = m.group("body").strip()
        if not body:
            errors.append("empty <mem_write> body")
        results.append(
            ParsedMemWrite(
                raw=m.group(0),
                start=m.start(),
                end=m.end(),
                attrs=attrs,
                body=body,
                valid=(len(errors) == 0),
                errors=tuple(errors),
            )
        )
    return results


def find_mem_result_char_spans(text: str) -> List[Tuple[int, int]]:
    """Return exact (start, end) character spans for every <mem_result>...</mem_result> block.

    Also covers an unclosed trailing <mem_result...> if one occurs in truncated text
    so truncated DB payloads are never supervised.
    """
    spans: List[Tuple[int, int]] = []
    last_end = 0
    for m in MEM_RESULT_FULL_RE.finditer(text):
        spans.append((m.start(), m.end()))
        last_end = m.end()

    # Guard against truncated trailing <mem_result...> without closing tag (with tag boundary)
    open_m = _UNCLOSED_MEM_RESULT_RE.search(text, last_end)
    if open_m is not None:
        spans.append((open_m.start(), len(text)))

    return spans


def mask_mem_result_spans_preserve_offsets(text: str) -> str:
    """Replace complete, self-closing, and unclosed `<mem_result` spans with spaces.

    Preserves exact string length and character offsets so downstream citation
    offset checks remain exact while preventing any smuggled control tag or
    citation inside truncated fabricated `<mem_result` blocks from being parsed.
    """
    spans = find_mem_result_char_spans(text)
    if not spans:
        return text
    parts: List[str] = []
    cursor = 0
    for s, e in spans:
        if s > cursor:
            parts.append(text[cursor:s])
        parts.append(" " * (e - s))
        cursor = e
    if cursor < len(text):
        parts.append(text[cursor:])
    return "".join(parts)


def mask_control_and_result_spans_preserve_offsets(text: str) -> str:
    """Replace all `<mem_result>` and memory-control spans with spaces, preserving offsets."""
    masked = mask_mem_result_spans_preserve_offsets(text)
    for pat in (
        MEM_QUERY_FULL_RE,
        MEM_WRITE_FULL_RE,
        MEM_SUPERSEDE_FULL_RE,
        MEM_RETIRE_FULL_RE,
        MEM_NOOP_RE,
    ):
        masked = pat.sub(lambda m: " " * (m.end() - m.start()), masked)
    masked = _UNCLOSED_MEM_CONTROL_RE.sub(lambda m: " " * (m.end() - m.start()), masked)
    return masked


def mask_labels_for_char_spans(
    input_ids: Sequence[int],
    offset_mapping: Sequence[Tuple[int, int]],
    masked_char_spans: Sequence[Tuple[int, int]],
    prompt_end_char: int = 0,
    ignore_index: int = -100,
) -> Tuple[List[int], MaskingStats]:
    """Build SFT labels masking prompt tokens and any token overlapping <mem_result>.

    A token with char span (t_start, t_end) is masked if:
    - t_end <= prompt_end_char (part of prompt / user context), OR
    - it has any non-empty overlap with a <mem_result>...</mem_result> span.
    Special zero-width tokens (t_start == t_end) that fall strictly inside a
    <mem_result> span are also masked.
    """
    if len(input_ids) != len(offset_mapping):
        raise ValueError(
            f"input_ids length ({len(input_ids)}) != offset_mapping length ({len(offset_mapping)})"
        )

    labels = list(input_ids)
    stats = MaskingStats(
        total_tokens=len(input_ids),
        mem_result_spans=len(masked_char_spans),
    )

    for idx, (t_start, t_end) in enumerate(offset_mapping):
        is_prompt = t_end <= prompt_end_char and (t_start < prompt_end_char or (t_start == 0 and t_end == 0 and prompt_end_char > 0))
        if is_prompt:
            labels[idx] = ignore_index
            stats.prompt_tokens_masked += 1
            continue

        overlaps_result = False
        for s_start, s_end in masked_char_spans:
            if t_start == t_end:
                if s_start < t_start < s_end:
                    overlaps_result = True
                    break
            else:
                if t_start < s_end and t_end > s_start:
                    overlaps_result = True
                    break

        if overlaps_result:
            labels[idx] = ignore_index
            stats.mem_result_tokens_masked += 1
        else:
            stats.supervised_tokens += 1

    return labels, stats


def extract_citations(text: str) -> List[str]:
    """Extract cited memory IDs from model output outside <mem_result> blocks."""
    cleaned = mask_mem_result_spans_preserve_offsets(text)
    found: List[str] = []
    seen = set()
    for pat in CITATION_PATTERNS:
        for m in pat.finditer(cleaned):
            cid = m.group(1)
            if cid not in seen:
                seen.add(cid)
                found.append(cid)
    return found


def extract_result_memory_ids(text: str) -> List[str]:
    """Extract memory IDs that appeared inside injected <mem_result> blocks."""
    found: List[str] = []
    seen = set()
    for m in MEM_RESULT_FULL_RE.finditer(text):
        block = m.group(0)
        for pat in RESULT_ID_PATTERNS:
            for id_m in pat.finditer(block):
                mid = id_m.group(1)
                if mid not in seen:
                    seen.add(mid)
                    found.append(mid)
    return found


def detect_abstention(text: str) -> bool:
    """Detect whether the final answer (outside memory tags) expresses abstention."""
    cleaned = mask_mem_result_spans_preserve_offsets(text)
    cleaned = MEM_QUERY_FULL_RE.sub(" ", cleaned)
    cleaned = MEM_WRITE_FULL_RE.sub(" ", cleaned)
    cleaned = MEM_SUPERSEDE_FULL_RE.sub(" ", cleaned)
    cleaned = MEM_RETIRE_FULL_RE.sub(" ", cleaned)
    cleaned = MEM_NOOP_RE.sub(" ", cleaned)
    return bool(ABSTENTION_RE.search(cleaned))


def format_match_centered_excerpt(
    content: str,
    query: str,
    symbols: Sequence[str] = (),
    max_tokens: int = 120,
    preserve_diff_header: bool = False,
) -> str:
    """Deterministic match-centered excerpt matching Rust `format_match_centered_excerpt`.

    Preserves any leading `file:` header (and optional diff headers when
    `preserve_diff_header=True`), complete UTF-8/identifier boundaries,
    centers on the highest-density query/symbol line (centering oversized lines
    around the matched token), and falls back to a deterministic leading excerpt
    when no term matches.
    """
    if max_tokens <= 0 or not content:
        return ""
    lines = content.splitlines()
    if not lines:
        return ""
    header_lines: List[str] = []
    if lines[0].startswith("file:"):
        header_lines.append(lines[0])
        body_lines = lines[1:]
    elif preserve_diff_header:
        idx_h = 0
        while idx_h < min(5, len(lines)):
            ln_s = lines[idx_h]
            if ln_s.startswith(("diff --git ", "index ", "--- ", "+++ ", "@@ ")):
                header_lines.append(ln_s)
                idx_h += 1
            else:
                break
        body_lines = lines[idx_h:]
    else:
        body_lines = lines
    header_toks = sum(max(1, len(hl.split())) for hl in header_lines)
    body_budget = max(1, max_tokens - header_toks)
    line_counts = [max(1, len(l.split())) for l in body_lines]
    if not body_lines or sum(line_counts) <= body_budget:
        return content

    tok_re = re.compile(r"[A-Za-z0-9_.:/-]+")
    needles = {t.lower() for t in tok_re.findall(query or "") if len(t) >= 2}
    for s in symbols:
        if s:
            needles.add(str(s).lower())

    best_idx: Optional[int] = None
    best_hits = 0
    for idx, line in enumerate(body_lines):
        ltoks = {t.lower() for t in tok_re.findall(line)}
        hits = sum(1 for n in needles if n in ltoks)
        if hits > best_hits:
            best_hits = hits
            best_idx = idx

    out_lines: List[str] = list(header_lines)
    if best_idx is not None:
        lo = hi = best_idx
        used = line_counts[best_idx]
        while used < body_budget:
            can_l = lo > 0 and used + line_counts[lo - 1] <= body_budget
            can_r = hi + 1 < len(body_lines) and used + line_counts[hi + 1] <= body_budget
            if not can_l and not can_r:
                break
            if can_l:
                lo -= 1
                used += line_counts[lo]
            if can_r and used + line_counts[hi + 1] <= body_budget:
                hi += 1
                used += line_counts[hi]
        start_l, end_l = lo, hi
    else:
        hi = 0
        used = 0
        for idx, cnt in enumerate(line_counts):
            if idx > 0 and used + cnt > body_budget:
                break
            used += cnt
            hi = idx
        start_l, end_l = 0, hi

    if start_l > 0:
        out_lines.append("...")
    remaining = body_budget
    for line in body_lines[start_l : end_l + 1]:
        words = line.split()
        if len(words) <= remaining:
            out_lines.append(line)
            remaining = max(0, remaining - max(1, len(words)))
        else:
            take = min(len(words), max(1, remaining))
            match_w = next(
                (
                    i
                    for i, w in enumerate(words)
                    if any(n in {t.lower() for t in tok_re.findall(w)} for n in needles)
                ),
                None,
            )
            if match_w is not None:
                sw = min(max(0, match_w - take // 2), max(0, len(words) - take))
            else:
                sw = 0
            ew = min(len(words), sw + take)
            pfx = "... " if sw > 0 else ""
            sfx = " ..." if ew < len(words) else ""
            out_lines.append(f"{pfx}{' '.join(words[sw:ew])}{sfx}")
            break
    if end_l + 1 < len(body_lines):
        out_lines.append("...")
    return "\n".join(out_lines)


_HOSTILE_TAG_RE = re.compile(
    r"<(/?mem_(?:query|write|supersede|retire|result|noop))", re.IGNORECASE
)
_HOSTILE_CITE_HDR_RE = re.compile(r"\[(/?mem:|turn_provenance)", re.IGNORECASE)


def xml_escape_attr(value: Any) -> str:
    """Escape XML attribute value matching Rust protocol::xml_escape_attr."""
    return (
        str(value)
        .replace("&", "&amp;")
        .replace('"', "&quot;")
        .replace("'", "&apos;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace("\n", "&#10;")
        .replace("\r", "&#13;")
    )


def sanitize_evidence_body(text: str) -> str:
    """Neutralize reserved protocol tags and [mem:/[/mem:/[turn_provenance headers inside memory bodies."""
    out = _HOSTILE_TAG_RE.sub(r"&lt;\1", str(text))
    return _HOSTILE_CITE_HDR_RE.sub(r"&#91;\1", out)


def format_error_result(code: str, message: str) -> str:
    """Format an execution or scope error as a deterministic <mem_result> block."""
    return (
        f'<mem_result op="error" code="{xml_escape_attr(code)}" '
        f'message="{xml_escape_attr(message)}"/>'
    )


def format_mem_result(
    items: Sequence[Dict[str, Any]],
    *,
    mode: str = "hybrid",
    query: str = "",
    symbols: Sequence[str] = (),
    compact_tokens: int = 0,
    compact_tokens_per_item: Optional[Sequence[int]] = None,
    preserve_diff_header: bool = False,
    low_confidence: bool = False,
) -> str:
    """Format retrieved memory items into a deterministic <mem_result> block matching Rust to_xml()."""
    if low_confidence:
        open_tag = (
            f'<mem_result op="query" mode="{xml_escape_attr(mode)}" count="{len(items)}" '
            'low_confidence="true" hint="refine query with exact symbols">'
        )
    else:
        open_tag = (
            f'<mem_result op="query" mode="{xml_escape_attr(mode)}" count="{len(items)}">'
        )
    lines = [open_tag]
    for i_idx, item in enumerate(items):
        mid = item.get("id", "")
        symbol = xml_escape_attr(item.get("symbol_path", ""))
        kind = xml_escape_attr(item.get("memory_kind", ""))
        repo = xml_escape_attr(item.get("repo_id", ""))
        valid_from = xml_escape_attr(item.get("valid_from_ts", 0))
        if "state" not in item or item["state"] is None:
            raw_state = ""
        else:
            raw_state = str(item["state"])
        state = xml_escape_attr(raw_state)
        score = float(item.get("_score", item.get("score", 0.0)))
        raw_content = str(item.get("content", ""))
        content_nl = raw_content.strip("\r\n")
        content = content_nl if "\n" in content_nl else raw_content.strip()
        item_budget = (
            int(compact_tokens_per_item[i_idx])
            if (compact_tokens_per_item is not None and i_idx < len(compact_tokens_per_item))
            else int(compact_tokens)
        )
        if item_budget > 0:
            content = format_match_centered_excerpt(
                content,
                query=query,
                symbols=symbols,
                max_tokens=item_budget,
                preserve_diff_header=preserve_diff_header,
            )
        content = sanitize_evidence_body(content)
        header = (
            f'[mem:{mid} kind="{kind}" symbol="{symbol}" '
            f'repo="{repo}" valid_from="{valid_from}" state="{state}" score="{score:.4f}"]'
        )
        lines.append(f"{header}\n{content}\n[/mem:{mid}]")
    lines.append("</mem_result>")
    return "\n".join(lines)


def iter_jsonl(path: Path) -> Iterator[Dict[str, Any]]:
    """Stream records from a .jsonl or .jsonl.gz file."""
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON on line {line_no} of {path}: {exc}") from exc


def write_f32_matrix(path: Path, array: np.ndarray) -> None:
    """Write a 2D float32 little-endian matrix matching Rust p1_ladder::read_f32_matrix."""
    arr = np.asarray(array, dtype="<f4")
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D array for f32 matrix, got shape {arr.shape}")
    if not np.isfinite(arr).all():
        raise ValueError(f"Non-finite values detected before writing {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    arr.tofile(tmp_path)
    tmp_path.replace(path)


def read_f32_matrix(path: Path, dim: int, expected_rows: Optional[int] = None) -> np.ndarray:
    """Read a flat little-endian float32 matrix and validate finiteness and shape."""
    raw = np.fromfile(path, dtype="<f4")
    if raw.size % dim != 0:
        raise ValueError(
            f"File {path} has {raw.size} float32 values, not divisible by dim={dim}"
        )
    rows = raw.size // dim
    if expected_rows is not None and rows != expected_rows:
        raise ValueError(
            f"Expected {expected_rows} rows in {path}, found {rows}"
        )
    mat = raw.reshape(rows, dim)
    if not np.isfinite(mat).all():
        raise ValueError(f"Non-finite values found in {path}")
    return mat


VALID_ATTN_IMPLEMENTATIONS: Tuple[str, ...] = ("auto", "sdpa", "eager")


def resolve_hf_attn_implementation(
    requested: str = "auto",
    *,
    needs_output_attentions: bool = False,
) -> str:
    """Resolve HuggingFace `attn_implementation` for Bolt/Gemma-4 model loaders.

    Under `requested="auto"`, defaults to `"sdpa"` (matching `MongrelKvController`'s
    `F.scaled_dot_product_attention` path and avoiding the `transformers 5.27.1`
    eager `use_cache=False` vs `use_cache=True` drift) unless `needs_output_attentions`
    is True, in which case `"eager"` is selected. Fails closed on invalid values or
    explicit `"sdpa"` combined with `needs_output_attentions=True`.
    """
    norm = str(requested if requested is not None else "auto").strip().lower()
    if norm not in VALID_ATTN_IMPLEMENTATIONS:
        raise ValueError(
            f"Unsupported --attn-implementation {requested!r}; expected one of {VALID_ATTN_IMPLEMENTATIONS}"
        )
    if norm == "auto":
        return "eager" if needs_output_attentions else "sdpa"
    if norm == "sdpa" and needs_output_attentions:
        raise ValueError(
            "attn_implementation='sdpa' cannot be combined with output_attentions=True; use 'auto' or 'eager'"
        )
    return norm


def hf_from_pretrained_attn_kwargs(
    requested: str = "auto",
    *,
    needs_output_attentions: bool = False,
    is_multimodal_conditional_gen: bool = False,
) -> Dict[str, str]:
    """Return `from_pretrained` kwargs for `attn_implementation` safely across multimodal HF 5.27+.

    On `AutoModelForImageTextToText` (e.g. Bolt E4B / `Gemma4ForConditionalGeneration`),
    passing explicit `attn_implementation="sdpa"` raises `ValueError: Gemma4AudioModel does
    not support an attention implementation through torch.nn.functional.scaled_dot_product_attention
    yet` in `transformers 5.27+`. Omitting `attn_implementation` lets HF assign `"sdpa"` to
    `Gemma4TextModel` and `"eager"` to `Gemma4AudioModel` automatically, while explicit
    `"eager"` (or `needs_output_attentions=True`) still passes `attn_implementation="eager"`.
    """
    resolved = resolve_hf_attn_implementation(
        requested,
        needs_output_attentions=needs_output_attentions,
    )
    if is_multimodal_conditional_gen and resolved == "sdpa":
        return {}
    return {"attn_implementation": resolved}
