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
import unicodedata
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
_PUNCT_STRIP_RE = re.compile(r"[^\w\s]+", re.UNICODE)
_QUESTION_SPLIT_RE = re.compile(r"(?:^|\n)Question:\s*\n", re.IGNORECASE)
_MEM_TAG_WRAPPER_RE = re.compile(r"</?(?:mem_query|mem_result)[^>]*>", re.IGNORECASE)
# Fixed public benchmark task-harness framing phrases stripped ONLY before interior-passage
# shingling (never before exact/punct-stripped SHA-256, entity-ID, or gold-doc checks) so
# distinct SWE-bench / MemoryAgentBench tasks do not collide solely on identical harness framing
# while genuine shared issue bodies / book events / user questions still trigger fail-closed.
_BENCHMARK_WRAPPER_BOILERPLATE_RES = (
    re.compile(
        r"we're currently solving the following issue within our repository\.\s*"
        r"here's the issue text:\s*(?:issue:\s*)?",
        re.IGNORECASE,
    ),
    re.compile(
        r"instructions:\s*now,\s*you're going to solve this issue on your own\."
        r"\s*your terminal session has started.*",
        re.IGNORECASE | re.DOTALL,
    ),
    re.compile(
        r"<uploaded_files>.*?</uploaded_files>\s*"
        r"i've uploaded a python code repository in the directory\s+\S+\.\s*"
        r"consider the following (?:pr|issue) description:\s*(?:<(?:pr|issue)_description>)?\s*",
        re.IGNORECASE | re.DOTALL,
    ),
    re.compile(
        r"</(?:pr|issue)_description>\s*can you help me implement the necessary changes.*",
        re.IGNORECASE | re.DOTALL,
    ),
    re.compile(r"these are the events that have already occurred:\s*", re.IGNORECASE),
    re.compile(r"below is a list of possible subsequent events:\s*", re.IGNORECASE),
    re.compile(
        r"your task is to choose from the above events which event happens next "
        r"based on the book excerpt\.\s*in your response to me,?\s*only include.*",
        re.IGNORECASE | re.DOTALL,
    ),
)


def _strip_benchmark_wrapper_boilerplate(norm_text: str) -> str:
    """Strip fixed public benchmark harness framing before interior-passage shingling."""
    out = norm_text
    for pat in _BENCHMARK_WRAPPER_BOILERPLATE_RES:
        out = pat.sub(" ", out)
    return _WS_RE.sub(" ", out).strip()


def normalize_overlap_text(text: str) -> str:
    """Canonical NFKC lowercase whitespace-collapsed normalization for SHA-256 & substring checks."""
    s = unicodedata.normalize("NFKC", str(text or "")).strip().lower()
    s = re.sub(r"\[current date:[^\]]*\]", " ", s)
    s = _MEM_TAG_WRAPPER_RE.sub(" ", s)
    s = _WS_RE.sub(" ", s).strip()
    return s


def normalize_punctuation_stripped_text(text: str) -> str:
    """Punctuation-stripped canonical normalization catching short punctuation-trimmed duplicates."""
    s = _PUNCT_STRIP_RE.sub(" ", normalize_overlap_text(text))
    return _WS_RE.sub(" ", s).strip()


def _canonical_qid_key(row: Dict[str, Any]) -> Tuple[str, str]:
    dom = str(row.get("domain") or "unknown").strip()
    qid_raw = row.get("query_id") if row.get("query_id") is not None else row.get("id")
    return (dom, str(qid_raw if qid_raw is not None else "").strip())


def _canonical_row_content_sha256(row: Dict[str, Any]) -> str:
    q_norm = normalize_overlap_text(str(row.get("query_text") or row.get("question") or ""))
    a_norm = normalize_overlap_text(str(row.get("expected_answer") or ""))
    abs_flag = "1" if bool(row.get("abstain")) else "0"
    gids = ",".join(sorted(str(x) for x in (row.get("gold_ids") or ())))
    return hashlib.sha256(f"{q_norm}\x00{a_norm}\x00{abs_flag}\x00{gids}".encode("utf-8")).hexdigest()


def _uniform_qid_sort_key(row: Dict[str, Any]) -> Tuple[str, int, int, str]:
    dom, qid = _canonical_qid_key(row)
    if qid.isdigit():
        return (dom, 0, int(qid), qid)
    return (dom, 1, 0, qid)


def validate_p57_eval_row_schema(row: Dict[str, Any], *, idx: int = 0) -> None:
    """Validate that an expanded eval row satisfies `approach2_p57_dual_channel.py` locked-eval schema."""
    if not isinstance(row, dict):
        raise ValueError(f"Eval row {idx} is not a JSON object")
    dom = str(row.get("domain") or "").strip()
    if not dom:
        raise ValueError(f"Eval row {idx} missing non-empty 'domain'")
    qid = row.get("query_id") if row.get("query_id") is not None else row.get("id")
    if qid is None or not str(qid).strip():
        raise ValueError(f"Eval row {idx} (domain={dom!r}) missing non-empty 'query_id'/'id'")
    q_txt = str(row.get("query_text") or row.get("question") or "").strip()
    if not q_txt:
        raise ValueError(f"Eval row {idx} (domain={dom!r}, qid={qid!r}) missing non-empty 'query_text'/'question'")
    is_abs = bool(row.get("abstain", False))
    exp_ans = row.get("expected_answer")
    if not is_abs and (not isinstance(exp_ans, str) or not exp_ans.strip()):
        raise ValueError(
            f"Eval row {idx} (domain={dom!r}, qid={qid!r}) non-abstain row missing non-empty 'expected_answer'"
        )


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
    """Extract all candidate query/user-prompt texts from SFT/CF/chat training rows (incl. `user`)."""
    out: List[str] = []
    for k in ("query_text", "question", "query", "prompt", "user"):
        v = row.get(k)
        if isinstance(v, str) and v.strip():
            s = v.strip()
            parts = _QUESTION_SPLIT_RE.split(s)
            if len(parts) > 1 and parts[-1].strip():
                out.append(parts[-1].strip())
            out.append(s)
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
            out.append(content)
    return out


def _extract_entity_keys(row: Dict[str, Any]) -> Set[Tuple[str, str]]:
    """Extract domain-specific entity IDs (`instance_id`, `persona_id`, `commit`, `lme_qid`, `question_id`)."""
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
            ("question_id", "question_id"),
        ):
            val = src.get(field)
            if val is not None and str(val).strip():
                keys.add((tag, str(val).strip()))
    return keys


def _extract_gold_doc_keys(row: Dict[str, Any]) -> Tuple[Set[str], Set[str]]:
    """Extract normalized gold document IDs and gold document text SHA-256s if present."""
    gold_ids: Set[str] = set()
    gold_doc_hashes: Set[str] = set()
    meta = row.get("metadata") if isinstance(row.get("metadata"), dict) else {}
    for src in (row, meta):
        for id_field in ("gold_ids", "gold_doc_ids", "gold_chunk_ids"):
            vals = src.get(id_field)
            if isinstance(vals, (list, tuple)):
                for v in vals:
                    sv = str(v).strip()
                    if sv:
                        gold_ids.add(sv)
        single_gid = src.get("gold_doc_id")
        if single_gid is not None and str(single_gid).strip():
            gold_ids.add(str(single_gid).strip())
        for txt_field in ("gold_doc_texts", "gold_texts"):
            tvals = src.get(txt_field)
            if isinstance(tvals, (list, tuple)):
                for tv in tvals:
                    nt = normalize_overlap_text(str(tv or ""))
                    if len(nt) >= 32:
                        gold_doc_hashes.add(text_sha256(nt))
        for st_field in ("gold_doc_text", "gold_text"):
            tv = src.get(st_field)
            if isinstance(tv, str):
                nt = normalize_overlap_text(tv)
                if len(nt) >= 32:
                    gold_doc_hashes.add(text_sha256(nt))
    return gold_ids, gold_doc_hashes


def _common_substring_len_at(a: str, a_pos: int, b: str, b_pos: int, seed_len: int) -> int:
    """Expand an exact seed match `a[a_pos:a_pos+seed_len] == b[b_pos:b_pos+seed_len]` left & right."""
    left = 0
    while a_pos - left - 1 >= 0 and b_pos - left - 1 >= 0 and a[a_pos - left - 1] == b[b_pos - left - 1]:
        left += 1
    right = seed_len
    la, lb = len(a), len(b)
    while a_pos + right < la and b_pos + right < lb and a[a_pos + right] == b[b_pos + right]:
        right += 1
    return left + right


def build_training_disjointness_index(
    train_paths: Sequence[Path],
    *,
    min_substring_chars: int = 48,
    strict_train_schema: bool = True,
) -> Dict[str, Any]:
    """Index SHA-256 query hashes (exact + punct-stripped), `(domain, query_id)`, entity IDs,
    gold-doc IDs/hashes, and exact pigeonhole 32-char shingled interior-passage windows.

    Pigeonhole guarantee (`min_substring_chars=L >= 48`, `shingle_len=S=32`, `stride=P=L-S+1=17`):
    ANY shared contiguous substring of length `>= L` between two texts `T` and `Q` MUST
    contain at least one `S`-char anchored shingle `T[k*P : k*P + S]` — giving ZERO false
    negatives for BOTH full containment AND shared interior passages across different wrappers!
    """
    min_sub = max(16, int(min_substring_chars))
    shingle_len = min(32, max(8, (min_sub * 2) // 3))
    shingle_stride = max(1, min_sub - shingle_len + 1)

    query_hashes: Set[str] = set()
    punct_stripped_hashes: Set[str] = set()
    domain_qids: Set[Tuple[str, str]] = set()
    entity_keys: Set[Tuple[str, str]] = set()
    gold_doc_ids: Set[str] = set()
    gold_doc_hashes: Set[str] = set()
    long_train_texts: List[str] = []
    seen_norm_texts: Set[str] = set()
    shingle_postings: Dict[str, List[Tuple[int, int]]] = collections.defaultdict(list)
    files_meta: List[Dict[str, Any]] = []

    for tp in train_paths:
        fp = Path(tp)
        if not fp.is_file():
            raise FileNotFoundError(f"--train-jsonl file not found: {fp}")
        f_sha = _file_sha256(fp)
        n_rows = 0
        for row_idx, row in enumerate(_iter_jsonl_any(fp)):
            if not isinstance(row, dict):
                raise ValueError(f"Uninspectable non-object training row {row_idx} in {fp}")
            n_rows += 1
            dom = str(row.get("domain") or "").strip()
            qid = row.get("query_id")
            if dom and qid is not None:
                domain_qids.add((dom, str(qid)))
            row_ents = _extract_entity_keys(row)
            entity_keys.update(row_ents)
            g_ids, g_hashes = _extract_gold_doc_keys(row)
            gold_doc_ids.update(g_ids)
            gold_doc_hashes.update(g_hashes)
            q_texts = _extract_training_question_texts(row)
            if strict_train_schema and not q_texts and not row_ents and not (dom and qid is not None):
                raise ValueError(
                    f"Unsupported/uninspectable training row {row_idx} in {fp}: "
                    f"no extractable question/user text or query/entity ID (keys={sorted(row.keys())})"
                )
            for q_raw in q_texts:
                norm = normalize_overlap_text(q_raw)
                if not norm:
                    continue
                query_hashes.add(text_sha256(norm))
                pnorm = normalize_punctuation_stripped_text(q_raw)
                if pnorm:
                    punct_stripped_hashes.add(text_sha256(pnorm))
                sh_norm = _strip_benchmark_wrapper_boilerplate(norm)
                if len(sh_norm) >= min_sub and sh_norm not in seen_norm_texts:
                    seen_norm_texts.add(sh_norm)
                    idx_t = len(long_train_texts)
                    long_train_texts.append(sh_norm)
                    for pos in range(0, len(sh_norm) - shingle_len + 1, shingle_stride):
                        sh = sh_norm[pos : pos + shingle_len]
                        shingle_postings[sh].append((idx_t, pos))
        files_meta.append({"path": str(fp), "sha256": f_sha, "rows_scanned": n_rows})

    return {
        "files": files_meta,
        "query_hashes": query_hashes,
        "punct_stripped_hashes": punct_stripped_hashes,
        "domain_qids": domain_qids,
        "entity_keys": entity_keys,
        "gold_doc_ids": gold_doc_ids,
        "gold_doc_hashes": gold_doc_hashes,
        "long_train_texts": long_train_texts,
        "shingle_postings": shingle_postings,
        "shingle_len": shingle_len,
        "shingle_stride": shingle_stride,
        "min_substring_chars": min_sub,
    }


def find_training_overlaps(
    candidates: Sequence[Dict[str, Any]],
    train_index: Dict[str, Any],
) -> List[Dict[str, Any]]:
    """Return every leakage collision between `candidates` and `train_index` (zero false negatives)."""
    q_hashes: Set[str] = train_index["query_hashes"]
    p_hashes: Set[str] = train_index.get("punct_stripped_hashes") or set()
    dom_qids: Set[Tuple[str, str]] = train_index["domain_qids"]
    ent_keys: Set[Tuple[str, str]] = train_index["entity_keys"]
    train_gold_ids: Set[str] = train_index.get("gold_doc_ids") or set()
    train_gold_hashes: Set[str] = train_index.get("gold_doc_hashes") or set()
    long_texts: List[str] = train_index["long_train_texts"]
    shingle_postings: Dict[str, List[Tuple[int, int]]] = train_index.get("shingle_postings") or {}
    shingle_len = int(train_index.get("shingle_len", 32))
    min_sub = int(train_index.get("min_substring_chars", 48))

    overlaps: List[Dict[str, Any]] = []
    for r in candidates:
        dom, qid = _canonical_qid_key(r)
        raw_dom = str(r.get("domain") or "").strip()
        q_raw = str(r.get("query_text") or r.get("question") or "")
        norm = normalize_overlap_text(q_raw)
        pnorm = normalize_punctuation_stripped_text(q_raw)
        q_sha = text_sha256(norm) if norm else ""
        p_sha = text_sha256(pnorm) if pnorm else ""

        if raw_dom and qid and (raw_dom, qid) in dom_qids:
            overlaps.append({"query_id": qid, "domain": dom, "kind": "exact_domain_query_id"})
            continue
        if q_sha and q_sha in q_hashes:
            overlaps.append({"query_id": qid, "domain": dom, "kind": "exact_query_sha256", "sha256": q_sha})
            continue
        if p_sha and p_sha in p_hashes:
            overlaps.append({"query_id": qid, "domain": dom, "kind": "punct_stripped_query_sha256", "sha256": p_sha})
            continue
        row_ents = _extract_entity_keys(r)
        if qid:
            row_ents.add(("question_id", qid))
            row_ents.add(("lme_qid", qid))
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
        cand_gids, cand_ghashes = _extract_gold_doc_keys(r)
        hit_gids = cand_gids & train_gold_ids
        if hit_gids:
            overlaps.append(
                {
                    "query_id": qid,
                    "domain": dom,
                    "kind": "gold_doc_id_overlap",
                    "gold_ids": sorted(hit_gids)[:5],
                }
            )
            continue
        hit_ghashes = cand_ghashes & train_gold_hashes
        if hit_ghashes:
            overlaps.append(
                {
                    "query_id": qid,
                    "domain": dom,
                    "kind": "gold_doc_content_overlap",
                    "hashes": sorted(hit_ghashes)[:3],
                }
            )
            continue
        sh_norm = _strip_benchmark_wrapper_boilerplate(norm)
        if len(sh_norm) >= min_sub and long_texts and shingle_postings:
            matched_sub = False
            for q_pos in range(0, len(sh_norm) - shingle_len + 1):
                sh = sh_norm[q_pos : q_pos + shingle_len]
                hits_sh = shingle_postings.get(sh)
                if not hits_sh:
                    continue
                for ti, t_pos in hits_sh:
                    if _common_substring_len_at(sh_norm, q_pos, long_texts[ti], t_pos, shingle_len) >= min_sub:
                        matched_sub = True
                        break
                if matched_sub:
                    break
            if matched_sub:
                overlaps.append(
                    {
                        "query_id": qid,
                        "domain": dom,
                        "kind": "substring_text_overlap",
                        "preview": sh_norm[:96],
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
    locked_120_qids: Optional[Set[Any]] = None,
    locked_120_content_hashes: Optional[Dict[Tuple[str, str], str]] = None,
    superset_locked_120: bool = True,
    disjoint_from_locked_120: bool = False,
    min_symbol_rows: int = 180,
    seed: int = 42,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Deterministically select a stratified expanded held-out split targeting `>= 180` symbol rows.

    P1-09 + P2-15: Keys rows strictly by canonical `(domain, query_id)`, uses uniform typed sort
    keys, enforces exact inclusion/disjointness and content-hash preservation against `locked_120`,
    and recomputes all final stratification counts from the final selected cohort.
    """
    if superset_locked_120 and disjoint_from_locked_120:
        raise ValueError("Cannot set both superset_locked_120=True and disjoint_from_locked_120=True")

    l120_keys: Set[Tuple[str, str]] = set()
    l120_bare: Set[str] = set()
    for item in (locked_120_qids or ()):
        if isinstance(item, tuple) and len(item) == 2:
            l120_keys.add((str(item[0]).strip(), str(item[1]).strip()))
        else:
            l120_bare.add(str(item).strip())
    if locked_120_content_hashes:
        l120_keys.update(locked_120_content_hashes.keys())

    def _is_in_locked(r: Dict[str, Any]) -> bool:
        k = _canonical_qid_key(r)
        return (k in l120_keys) or (bool(l120_bare) and k[1] in l120_bare)

    by_dom: Dict[str, List[Dict[str, Any]]] = collections.defaultdict(list)
    seen_keys: Set[Tuple[str, str]] = set()
    for r in sorted(source_rows, key=_uniform_qid_sort_key):
        ck = _canonical_qid_key(r)
        if ck in seen_keys:
            continue
        seen_keys.add(ck)
        if disjoint_from_locked_120 and _is_in_locked(r):
            continue
        by_dom[ck[0]].append(r)

    rng = random.Random(int(seed))
    selected: List[Dict[str, Any]] = []
    available_report: Dict[str, Any] = {}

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
        picked_keys: Set[Tuple[str, str]] = set()

        # 1. If supersetting locked_120, include existing locked_120 rows first for exact traceability.
        if superset_locked_120 and (l120_keys or l120_bare):
            for r in pool:
                ck = _canonical_qid_key(r)
                if _is_in_locked(r) and len(picked) < quota:
                    picked.append(r)
                    picked_keys.add(ck)

        # 2. Fill remaining quota stratified by (symbol_bearing, abstain, question_type) deterministically.
        rem_pool = [r for r in pool if _canonical_qid_key(r) not in picked_keys]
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
                    picked_keys.add(_canonical_qid_key(r))

        picked.sort(key=_uniform_qid_sort_key)
        selected.extend(picked)

    total_sym = sum(1 for r in selected if row_has_expected_symbols(r))
    if total_sym < int(min_symbol_rows):
        picked_key_set = {_canonical_qid_key(r) for r in selected}
        for dom in ("git_evolution_locked_eval", "swe_locked_eval", "formal_papers_2023_locked_eval"):
            if total_sym >= int(min_symbol_rows):
                break
            unused_syms = [
                r
                for r in by_dom.get(dom, [])
                if _canonical_qid_key(r) not in picked_key_set and row_has_expected_symbols(r)
            ]
            rng.shuffle(unused_syms)
            swappable_indices = [
                i
                for i, r in enumerate(selected)
                if str(r.get("domain")) == dom
                and not row_has_expected_symbols(r)
                and (not superset_locked_120 or not _is_in_locked(r))
            ]
            for idx_swap, sym_row in zip(swappable_indices, unused_syms):
                if total_sym >= int(min_symbol_rows):
                    break
                old_ck = _canonical_qid_key(selected[idx_swap])
                picked_key_set.discard(old_ck)
                selected[idx_swap] = sym_row
                picked_key_set.add(_canonical_qid_key(sym_row))
                total_sym += 1

    selected.sort(key=_uniform_qid_sort_key)

    # P1-09: Post-selection exact inclusion / disjointness + content-hash preservation assertions!
    selected_by_ck = {_canonical_qid_key(r): r for r in selected}
    if superset_locked_120:
        missing_l120 = sorted(k for k in l120_keys if k not in selected_by_ck)
        if missing_l120:
            raise RuntimeError(
                f"FAIL-CLOSED SUPERSET VIOLATION: {len(missing_l120)} locked_120 row(s) missing from "
                f"selected split! First 5: {missing_l120[:5]}"
            )
        if l120_bare:
            sel_bare = {k[1] for k in selected_by_ck.keys()}
            missing_bare = sorted(q for q in l120_bare if q not in sel_bare)
            if missing_bare:
                raise RuntimeError(
                    f"FAIL-CLOSED SUPERSET VIOLATION: {len(missing_bare)} locked_120 qid(s) missing: {missing_bare[:5]}"
                )
        if locked_120_content_hashes:
            for ck, expected_h in sorted(locked_120_content_hashes.items()):
                actual_h = _canonical_row_content_sha256(selected_by_ck[ck])
                if actual_h != expected_h:
                    raise RuntimeError(
                        f"FAIL-CLOSED SUPERSET CONTENT DRIFT on {ck}: selected hash {actual_h[:12]} != locked_120 {expected_h[:12]}"
                    )
    elif disjoint_from_locked_120:
        overlap_l120 = [ck for ck in selected_by_ck if (ck in l120_keys or (bool(l120_bare) and ck[1] in l120_bare))]
        if overlap_l120:
            raise RuntimeError(
                f"FAIL-CLOSED DISJOINT VIOLATION: {len(overlap_l120)} locked_120 row(s) leaked into disjoint split"
            )

    # P2-15: Regenerate ALL final stratification counts cleanly from the final selected list.
    selected_report: Dict[str, Any] = {}
    for dom in sorted(set(by_dom.keys()) | set(domain_quotas.keys())):
        dom_rows = [r for r in selected if _canonical_qid_key(r)[0] == dom]
        if not dom_rows and int(domain_quotas.get(dom, 0)) <= 0:
            continue
        selected_report[dom] = {
            "quota_requested": int(domain_quotas.get(dom, 0)),
            "selected": len(dom_rows),
            "symbol_bearing": sum(1 for r in dom_rows if row_has_expected_symbols(r)),
            "abstain": sum(1 for r in dom_rows if bool(r.get("abstain"))),
            "in_locked_120": sum(1 for r in dom_rows if _is_in_locked(r)),
            "new_vs_locked_120": sum(1 for r in dom_rows if not _is_in_locked(r)),
        }

    stats = {
        "available_pool_by_domain": available_report,
        "selected_by_domain": selected_report,
        "total_available": sum(v["total"] for v in available_report.values()),
        "total_available_symbol_bearing": sum(v["symbol_bearing"] for v in available_report.values()),
        "total_selected": len(selected),
        "total_symbol_bearing": sum(1 for r in selected if row_has_expected_symbols(r)),
        "total_abstain": sum(1 for r in selected if bool(r.get("abstain"))),
        "total_in_locked_120": sum(1 for r in selected if _is_in_locked(r)),
        "total_new_vs_locked_120": sum(1 for r in selected if not _is_in_locked(r)),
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
    if (superset_locked_120 or disjoint_from_locked_120) and locked_120_path is None:
        raise ValueError(
            "--locked-120 reference path is required whenever asserting superset_locked_120 or disjoint_from_locked_120"
        )

    source_rows = list(_iter_jsonl_any(source_queries_path))
    source_sha = _file_sha256(source_queries_path)
    train_index = build_training_disjointness_index(train_paths)

    locked_120_keys: Set[Tuple[str, str]] = set()
    locked_120_hashes: Dict[Tuple[str, str], str] = {}
    if locked_120_path is not None:
        if not locked_120_path.is_file():
            raise FileNotFoundError(f"--locked-120 not found: {locked_120_path}")
        for idx_l, r in enumerate(_iter_jsonl_any(locked_120_path)):
            validate_p57_eval_row_schema(r, idx=idx_l)
            ck = _canonical_qid_key(r)
            if ck in locked_120_keys:
                raise ValueError(f"Duplicate canonical (domain, query_id) {ck} in --locked-120")
            locked_120_keys.add(ck)
            locked_120_hashes[ck] = _canonical_row_content_sha256(r)

    candidate_pool = source_rows
    pre_filtered_overlaps: List[Dict[str, Any]] = []
    if filter_overlapping_candidates:
        pre_filtered_overlaps = find_training_overlaps(source_rows, train_index)
        bad_keys = {(str(o.get("domain") or ""), str(o.get("query_id") or "")) for o in pre_filtered_overlaps}
        candidate_pool = [
            r for r in source_rows if _canonical_qid_key(r) not in bad_keys
        ]

    quotas = dict(DEFAULT_DOMAIN_QUOTAS if domain_quotas is None else domain_quotas)
    selected, stats = select_expanded_locked_eval(
        candidate_pool,
        domain_quotas=quotas,
        locked_120_qids=locked_120_keys,
        locked_120_content_hashes=locked_120_hashes if locked_120_path is not None else None,
        superset_locked_120=superset_locked_120,
        disjoint_from_locked_120=disjoint_from_locked_120,
        min_symbol_rows=int(min_symbol_rows),
        seed=int(seed),
    )

    for idx_s, r in enumerate(selected):
        validate_p57_eval_row_schema(r, idx=idx_s)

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
        "p57_schema_verified": True,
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
    has_l120 = bool(str(args.locked_120 or "").strip())
    manifest = build_locked_expanded_split(
        Path(args.source_queries),
        Path(args.output_jsonl),
        train_paths=[Path(p) for p in args.train_jsonl],
        locked_120_path=Path(args.locked_120) if has_l120 else None,
        domain_quotas=quotas,
        superset_locked_120=(has_l120 and not bool(args.disjoint_from_locked_120)),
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
