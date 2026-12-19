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

# Special memory-control tags used by Approach 1
MEM_QUERY_OPEN_RE = re.compile(r"<mem_query(?P<attrs>[^>]*)>", re.DOTALL)
MEM_QUERY_FULL_RE = re.compile(
    r"<mem_query(?P<attrs>[^>]*)>(?P<body>.*?)</mem_query>", re.DOTALL
)
MEM_RESULT_FULL_RE = re.compile(
    r'<mem_result(?P<attrs>(?:"[^"]*"|[^>])*?)(?:/>|>(?P<body>.*?)</mem_result>)',
    re.DOTALL,
)
MEM_WRITE_FULL_RE = re.compile(
    r"<mem_write(?P<attrs>[^>]*)>(?P<body>.*?)</mem_write>", re.DOTALL
)
MEM_SUPERSEDE_FULL_RE = re.compile(
    r"<mem_supersede(?P<attrs>[^>/]*)(?:/>|>(?P<body>.*?)</mem_supersede>)",
    re.DOTALL,
)
MEM_NOOP_RE = re.compile(r"<mem_noop\s*/>")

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
        key, val = match.group(1), match.group(2)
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
        allowed_keys = {"mode", "repo", "as_of", "prefix", "limit", "kind"}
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
    """Extract and validate <mem_supersede id="...">...</mem_supersede> spans."""
    results: List[ParsedMemSupersede] = []
    for m in MEM_SUPERSEDE_FULL_RE.finditer(text):
        attrs, errors = parse_xml_attrs(m.group("attrs"))
        body = (m.group("body") or "").strip()
        target_id = attrs.get("id")
        if not target_id or not target_id.strip():
            errors.append("missing required attribute: id")
            target_id = None
        else:
            target_id = target_id.strip()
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


def parse_mem_writes(text: str) -> List[ParsedMemWrite]:
    """Extract and validate <mem_write kind="..." symbol="...">...</mem_write> spans."""
    results: List[ParsedMemWrite] = []
    for m in MEM_WRITE_FULL_RE.finditer(text):
        attrs, errors = parse_xml_attrs(m.group("attrs"))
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

    # Guard against truncated trailing <mem_result> without closing tag
    open_idx = text.find("<mem_result", last_end)
    if open_idx != -1:
        spans.append((open_idx, len(text)))

    return spans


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
    cleaned = MEM_RESULT_FULL_RE.sub(" ", text)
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
    cleaned = MEM_RESULT_FULL_RE.sub(" ", text)
    cleaned = MEM_QUERY_FULL_RE.sub(" ", cleaned)
    cleaned = MEM_WRITE_FULL_RE.sub(" ", cleaned)
    cleaned = MEM_SUPERSEDE_FULL_RE.sub(" ", cleaned)
    cleaned = MEM_NOOP_RE.sub(" ", cleaned)
    return bool(ABSTENTION_RE.search(cleaned))


def format_mem_result(items: Sequence[Dict[str, Any]]) -> str:
    """Format retrieved memory items into a deterministic <mem_result> block."""
    if not items:
        return "<mem_result>\n(no matching memories)\n</mem_result>"
    lines = ["<mem_result>"]
    for item in items:
        mid = item.get("id", "")
        symbol = item.get("symbol_path", "")
        kind = item.get("memory_kind", "")
        state = item.get("state", "active")
        content = str(item.get("content", "")).strip()
        header = f'[mem:{mid}] kind="{kind}" state="{state}"'
        if symbol:
            header += f' symbol="{symbol}"'
        lines.append(f"{header}\n{content}")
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
