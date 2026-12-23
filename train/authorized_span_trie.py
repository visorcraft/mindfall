#!/usr/bin/env python3
"""Pure-stdlib AuthorizedSpanTrie for conditional next-token literal-copy biasing.

Implements Codex Round-30 Wave 7 #2 without adding ANY textual manifest to the prompt:
1. Extracts high-signal literals (identifiers, qualified symbols, paths, versions, numbers)
   strictly from the tenant/repo-authorized retained document text.
2. Tokenizes each span (plain and leading-space variants) into a compact token-ID trie.
3. During greedy decoding, returns sparse `{tok_id: bias}` ONLY when a non-empty suffix of
   recently generated token IDs matches an active trie node inside a multi-token literal.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

_LITERAL_SPAN_RE = re.compile(
    r"(?<![A-Za-z0-9_./:-])("
    r"[A-Za-z0-9_.-]+(?:/[A-Za-z0-9_.-]+){1,}"
    r"|[A-Za-z_][A-Za-z0-9_]*(?:::[A-Za-z0-9_]+){1,}"
    r"|[A-Z][A-Z0-9_]*(?:-[A-Z0-9_]+)+"
    r"|[A-Za-z_][A-Za-z0-9_]*(?:-[A-Za-z0-9_]*\d[A-Za-z0-9_]*)+"
    r"|[A-Za-z_][A-Za-z0-9_]*_[A-Za-z0-9_]+"
    r"|\d+(?:\.\d+){1,}"
    r"|\d{3,}"
    r"|[A-Z][A-Z0-9_]{2,}"
    r"|[a-z]+[A-Z][A-Za-z0-9]*"
    r")(?![A-Za-z0-9_./:-])"
)


def extract_authorized_literal_spans(doc_txt: str, *, max_spans: int = 256) -> List[str]:
    """Extract deduplicated high-signal literal spans strictly from authorized `doc_txt`."""
    if not doc_txt:
        return []
    seen: Set[str] = set()
    out: List[str] = []
    for m in _LITERAL_SPAN_RE.finditer(doc_txt):
        s = m.group(1)
        if len(s) < 3 or len(s) > 128 or s in seen:
            continue
        seen.add(s)
        out.append(s)
        if len(out) >= max_spans:
            break
    return out


class AuthorizedSpanTrie:
    """Compact token-ID prefix trie for bounded conditional logit biasing."""

    def __init__(self, *, max_depth: int = 16) -> None:
        self._root: Dict[int, Dict[str, Any]] = {}
        self.max_depth = max(1, int(max_depth))
        self.n_spans = 0

    def insert_ids(self, tok_ids: Sequence[int]) -> None:
        ids = [int(t) for t in tok_ids][: self.max_depth]
        if len(ids) < 2:
            return
        node = self._root
        for tid in ids:
            nxt = node.get(tid)
            if nxt is None:
                nxt = {"children": {}, "end": False}
                node[tid] = nxt
            node = nxt["children"]
        self.n_spans += 1

    @classmethod
    def from_authorized_doc(
        cls,
        doc_txt: str,
        tokenizer: Any,
        *,
        max_spans: int = 256,
        max_depth: int = 16,
    ) -> "AuthorizedSpanTrie":
        trie = cls(max_depth=max_depth)
        spans = extract_authorized_literal_spans(doc_txt, max_spans=max_spans)
        for sp in spans:
            for variant in (sp, f" {sp}"):
                enc = tokenizer(variant, add_special_tokens=False)
                ids = enc["input_ids"] if isinstance(enc, dict) else enc.input_ids
                if ids and len(ids) >= 2:
                    trie.insert_ids(ids)
        return trie

    def next_token_biases(
        self,
        recent_ids: Sequence[int],
        *,
        gate_strength: float = 1.25,
        max_bias: float = 2.0,
    ) -> Dict[int, float]:
        """Return sparse `{tok_id: bias}` only when a suffix of `recent_ids` sits inside the trie."""
        if not self._root or not recent_ids:
            return {}
        bias = min(float(max_bias), max(0.0, float(gate_strength)))
        if bias <= 0.0:
            return {}
        tail = [int(x) for x in recent_ids[-self.max_depth :]]
        # Prefer the longest matching suffix inside an active multi-token literal;
        # require at least 2 matched tokens so a lone prose token never fires the bias.
        for start in range(len(tail) - 1):
            suffix = tail[start:]
            node = self._root
            matched = True
            for tid in suffix:
                entry = node.get(tid)
                if entry is None:
                    matched = False
                    break
                node = entry["children"]
            if matched and node:
                # Avoid over-biasing highly ambiguous nodes with too many branches.
                if len(node) <= 8:
                    return {int(tok_id): bias for tok_id in node.keys()}
        return {}


def apply_sparse_logit_bias(logits_row: Any, biases: Dict[int, float]) -> None:
    """In-place add sparse `{tok_id: bias}` onto a 1D `[vocab]` logit tensor."""
    if not biases:
        return
    vocab = int(logits_row.shape[-1])
    for tok_id, val in biases.items():
        if 0 <= int(tok_id) < vocab:
            logits_row[int(tok_id)] = logits_row[int(tok_id)] + float(val)
