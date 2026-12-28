#!/usr/bin/env python3
"""Mindfall Batch 3 — On-Policy Answer-Boundary Preference Optimization + Direct EOS Margin.

Addresses the W20C / W20G verbosity smoking gun (`contains_gold` parity vs RAG while losing
F1/EM strictly to rambling preambles / post-answer tails, and `#781`'s `111x` weak `short_eos`):

  - **Phase A (On-policy rollout mining):** Runs strictly on disjoint training data under
    deployed quantized `MongrelKV` (`l23q8_restq4`, `u_shape`, pure weights with `p10b` OFF!),
    generating greedy + low-temperature sampled rollouts and applying a deterministic verifier
    (`verify_and_build_boundary_pair`) to construct `(y+, y-)` preference pairs:
      * `boundary_verbose`: grounded rollout containing gold + exact symbols with excess
        preamble/tail words -> minimal canonical span `y+` (preserving rollout's grounded
        leading `[mem:ID]` citation when valid so gradients focus directly on the stop boundary!)
        vs verbose rollout `y-`.
      * `factual_repair`: wrong/ungrounded/false-abstention rollout -> canonical gold `y+` vs `y-`.
      * `abstention_anchor`: leaking rollout on abstention/CF row -> canonical abstention `y+` vs `y-`.
  - **Phase B (Ref-anchored beta-DPO + Direct Stop-vs-Continue EOS Margin + CE/KL preservation):**
      L = ce_w * L_CE(y+) + eos_w * L_boundary(y+) + dpo_w * L_DPO(y+, y-; pi_ref) + kl_w * L_ref_KL(y+)
    where `L_boundary` applies `softplus(gamma - m)` at the exact stop position (`L_stop`)
    and `softplus(gamma + m)` on interior factual body tokens (`L_continue`) with
    `m = LSE_{e in eos}(z_e) - LSE_{i not in eos}(z_i)`.

Zero-eval-leakage contract: fails closed on any eval-named input path and verifies immutable
adapter/base V/O basis compatibility (`mindfall_base_fingerprint.json`) before attaching LoRA.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import random
import re
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

FORBIDDEN_EVAL_PATH_MARKERS: Tuple[str, ...] = (
    "locked_120",
    "locked_372",
    "locked_eval",
    "longmemeval",
    "hotpotqa_500",
    "2wikimqa_500",
    "longbench_500",
    "locomo_500",
    "eval_same_dist",
    "eval_ood_format",
    "gencap",
)

FORBIDDEN_EVAL_ROW_MARKERS: Tuple[str, ...] = (
    "longmemeval",
    "hotpotqa",
    "2wiki",
    "longbench",
    "locomo",
    "locked_eval",
    "locked_120",
    "locked_372",
    "gencap",
)

_ROW_LEAKAGE_KEYS: Tuple[str, ...] = (
    "source",
    "domain",
    "id",
    "question_id",
    "sample_id",
    "dataset",
    "benchmark",
)

_CITE_ID_RE = re.compile(r"\[mem:(\d+)\]")
_LEAD_CITES_RE = re.compile(r"^(?:\s*\[mem:(\d+)\])+")
# Preserve comparison operators (`<=`, `>=`, `!=`, `==`, `<`, `>`) and dotted numbers/versions
# (`3.5`, `-3.5`, `v2.5`, `1.2.3`) as atomic tokens so `"3.5"` never matches `"3"` and `">="` never matches `"<="`.
_NORM_TOK_RE = re.compile(
    r"(?:<=|>=|!=|==|<|>|(?<![\w.])[+-]?\w+(?:\.\d+)+(?:[+#]+)?|(?<!\w)[+-]?\w+(?:[+#]+)?)",
    re.UNICODE,
)
_LEADING_ARTICLES: Set[str] = {"a", "an", "the"}
_NEGATION_POLARITY_RE = re.compile(
    r"\b(?:not|never|no\s+longer|isn't|aren't|wasn't|weren't|didn't|doesn't|don't|"
    r"cannot|can't|won't|neither|nor|none\s+of)\b",
    re.IGNORECASE,
)
_HEDGING_DISJUNCTION_RE = re.compile(
    r"\b(?:or|either|maybe|perhaps|possibly)\b",
    re.IGNORECASE,
)
_FORMAL_PAPER_TEXT_RE = re.compile(
    r"\b(?:Lean4?|theorem|lemma|corollary|proposition)\b|"
    r"\.lean\b|"
    r":=|⊢|∀|∃|"
    r"\\begin\{|\\(?:theorem|lemma|corollary|proposition|frac|sum|int|mathbb|mathcal)\b",
    re.IGNORECASE,
)
_FORMAL_PAPER_META_MARKERS: Tuple[str, ...] = (
    "formal_papers",
    "formal_math",
    "lean4",
    "arxiv",
)
_PRIVACY_DISCLAIMER_RE = re.compile(
    r"(?i)\b(?:"
    r"i\s+(?:do\s+not|don't)\s+have\s+access\s+to\b|"
    r"as\s+an\s+ai\b|"
    r"(?:cannot|can't)\s+access\s+(?:your|this\s+user'?s|the\s+user'?s|personal|private)\b|"
    r"(?:no|not\s+have)\s+access\s+to\s+(?:this\s+user'?s|the\s+user'?s|your|personal|private)\s+(?:information|data|records|details|memories)\b"
    r")"
)
_ABSTAIN_RE = re.compile(
    r"(?i)\b(?:i\s+don't\s+know|i\s+do\s+not\s+know|do\s+not\s+know|don't\s+know|"
    r"cannot\s+determine|can't\s+determine|cannot\s+answer|can't\s+answer|"
    r"unable\s+to\s+(?:verify|confirm|determine|answer)|"
    r"not\s+enough\s+information|insufficient\s+(?:evidence|information|context)|"
    r"no\s+evidence|no\s+information\s+(?:provided|about)|no\s+relevant\s+information|"
    r"no\s+mention\s+of|there\s+is\s+no\s+(?:mention|information)|"
    r"not\s+mentioned\s+in|was\s+not\s+mentioned|wasn't\s+mentioned|is\s+not\s+mentioned|isn't\s+mentioned|"
    r"never\s+mentioned|does\s+not\s+mention|doesn't\s+mention|did\s+not\s+mention|didn't\s+mention|"
    r"not\s+provided\s+in|not\s+specified\s+in\s+the|did\s+not\s+specify|didn't\s+specify|"
    r"not\s+stated\s+in|not\s+discussed\s+in|cannot\s+find|can't\s+find|could\s+not\s+find|couldn't\s+find|"
    r"not\s+available\s+in\s+the|does\s+not\s+contain\s+(?:any\s+)?(?:information|details)|"
    r"doesn't\s+contain\s+(?:any\s+)?(?:information|details)|"
    r"do\s+not\s+have\s+(?:any\s+|enough\s+)?information|don't\s+have\s+(?:any\s+|enough\s+)?information|"
    r"no\s+(?:relevant\s+)?(?:memory|memories|evidence|record|records)\s+found|"
    r"not\s+(?:present|found)\s+in\s+(?:memory|the\s+retrieved)|unanswerable)\b|"
    r"\[mem:none\]"
)
_SYMBOL_RE = re.compile(
    r"\b(?:[A-Za-z_][A-Za-z0-9_]*(?:::[A-Za-z_][A-Za-z0-9_]*)+|"
    r"[a-z]+[A-Z][A-Za-z0-9_]*|"
    r"[A-Za-z_][A-Za-z0-9_]*_[A-Za-z0-9_]+|"
    r"(?=[0-9a-f]*[a-f])[0-9a-f]{7,40})\b"
)
CANONICAL_ABSTENTION_TEXT = "I cannot determine the answer from the available memory records."


def assert_disjoint_train_path(path_str: str) -> None:
    """Fail closed if a training data path matches any known held-out eval benchmark."""
    low = str(path_str or "").lower()
    for marker in FORBIDDEN_EVAL_PATH_MARKERS:
        if marker in low:
            raise ValueError(
                f"Refusing eval-contaminated path {path_str!r} (matched forbidden marker {marker!r}); "
                "on-policy boundary DPO MUST run strictly on disjoint training data."
            )


def assert_disjoint_train_row(row: Mapping[str, Any], *, context: str = "") -> None:
    """Fail closed if a training row's source/id/dataset metadata matches any held-out eval benchmark."""
    scopes: List[Mapping[str, Any]] = [row]
    meta = row.get("metadata")
    if isinstance(meta, Mapping):
        scopes.append(meta)
    for scope in scopes:
        for key in _ROW_LEAKAGE_KEYS:
            val = scope.get(key)
            if val is None:
                continue
            low = str(val).lower()
            if not low:
                continue
            for marker in FORBIDDEN_EVAL_ROW_MARKERS:
                if marker in low:
                    loc = f" in {context}" if context else ""
                    raise ValueError(
                        f"Refusing eval-contaminated training row{loc}: {key}={val!r} "
                        f"matched forbidden marker {marker!r}."
                    )


def assert_disjoint_train_jsonl_rows(path_str: str) -> None:
    """Validate path name AND scan all rows in an existing JSONL(.gz) file for eval leakage."""
    assert_disjoint_train_path(path_str)
    p = Path(path_str)
    if not p.is_file():
        return
    opener = gzip.open if p.name.endswith(".gz") else open
    with opener(p, "rt", encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, start=1):
            s = line.strip()
            if not s:
                continue
            row = json.loads(s)
            if isinstance(row, Mapping):
                assert_disjoint_train_row(row, context=f"{path_str}:{lineno}")


_CONCISE_PREAMBLE_RE_LIST: Tuple[re.Pattern, ...] = (
    re.compile(
        r"^\s*According to (\[mem:\d+\])(?:\s*\([^)]{1,160}\))?,\s*the answer is(?::\s*|\s+)(.+)$",
        re.S | re.I,
    ),
    re.compile(
        r"^\s*Resolving conflicting facts from (\[mem:\d+\]),\s*the latest valid answer is(?::\s*|\s+)(.+)$",
        re.S | re.I,
    ),
    re.compile(
        r"^\s*According to (\[mem:\d+\]),\s*the latest valid answer is(?::\s*|\s+)(.+)$",
        re.S | re.I,
    ),
    re.compile(
        r"^\s*(?:Based on|From)\s+(\[mem:\d+\])(?:\s*\([^)]{1,160}\))?,\s*(?:the\s+(?:latest\s+valid\s+)?answer\s+is(?::\s*|\s+))(.+)$",
        re.S | re.I,
    ),
)


_V5_CF_WRAPPER_RE = re.compile(
    r"^\s*((?:\[mem:\d+\]\s*)+)?The\s+(?:current|latest|active|updated)\s+[^.\n]+?\bis\s+([^.\n]+?)\.?\s*$",
    re.I,
)

ALL_PAIR_KINDS: Tuple[str, ...] = (
    "boundary_verbose",
    "factual_repair",
    "false_abstain_repair",
    "abstention_anchor",
    "long_code_anchor",
    "correct_retention",
)

EXTRA_NEARMISS_PROSE_SOURCES: Tuple[str, ...] = (
    "nearmiss_pos_twin",
    "nearmiss_abs_twin",
    "commercial_concise_prose_qa",
    "commercial_nearmiss_abs",
)
NEARMISS_ABSTAIN_SOURCES: Set[str] = {"nearmiss_abs_twin", "commercial_nearmiss_abs"}


def parse_allowed_pair_kinds(spec: str) -> Set[str]:
    raw = str(spec or "").strip().lower()
    if not raw or raw == "all":
        return set(ALL_PAIR_KINDS)
    out = {tok.strip() for tok in raw.split(",") if tok.strip()}
    bad = out - set(ALL_PAIR_KINDS)
    if bad:
        raise ValueError(f"Unknown --allowed-pair-kinds entries {sorted(bad)!r}; expected subset of {ALL_PAIR_KINDS}")
    if not out:
        raise ValueError("--allowed-pair-kinds must select at least one pair kind")
    return out


def format_pair_counts_all_kinds(counts: Mapping[str, int]) -> Dict[str, int]:
    """Return deterministic count dict covering all canonical pair kinds."""
    return {k: int(counts.get(k, 0)) for k in ALL_PAIR_KINDS}


def cap_boundary_verbose_pairs(
    pairs: Sequence[Dict[str, Any]],
    *,
    max_fraction: Optional[float],
    rng: Optional[random.Random] = None,
) -> Tuple[List[Dict[str, Any]], int]:
    """Cap `boundary_verbose` share of non-anchor preference pairs to at most `max_fraction`.

    Returns `(filtered_pairs, n_dropped)`. Preserves `long_code_anchor` and `correct_retention` untouched.
    """
    if max_fraction is None:
        return [dict(p) for p in pairs], 0
    frac = float(max_fraction)
    if not math.isfinite(frac) or frac < 0.0 or frac > 1.0:
        raise ValueError(f"--max-boundary-verbose-fraction must be in [0.0, 1.0] (got {max_fraction!r})")
    bv: List[Dict[str, Any]] = []
    other_pref: List[Dict[str, Any]] = []
    anchors: List[Dict[str, Any]] = []
    for p in pairs:
        pk = str(p.get("pair_kind") or "")
        if pk == "boundary_verbose":
            bv.append(dict(p))
        elif pk in ("long_code_anchor", "correct_retention"):
            anchors.append(dict(p))
        else:
            other_pref.append(dict(p))
    if frac == 1.0 or not bv:
        return [dict(p) for p in pairs], 0
    if frac == 0.0:
        return other_pref + anchors, len(bv)
    if not other_pref:
        # Cap boundary_verbose even when no non-boundary preference pairs exist (`#864` P1-3).
        max_bv = int(math.floor(float(len(bv)) * frac))
        if len(bv) <= max_bv:
            return bv + anchors, 0
        r = rng if rng is not None else random.Random(42)
        r.shuffle(bv)
        kept_bv = bv[:max_bv]
        return kept_bv + anchors, len(bv) - len(kept_bv)
    max_bv = int(math.floor(float(len(other_pref)) * frac / (1.0 - frac)))
    if len(bv) <= max_bv:
        return other_pref + bv + anchors, 0
    r = rng if rng is not None else random.Random(42)
    r.shuffle(bv)
    kept_bv = bv[:max_bv]
    dropped = len(bv) - len(kept_bv)
    return other_pref + kept_bv + anchors, dropped


def compute_phase_b_loss_weights(
    pair_kind: str,
    *,
    ce_weight: float,
    dpo_weight: float,
    eos_margin_weight: float,
    ref_kl_weight: float,
    factual_repair_sft_weight: float = 0.0,
    long_code_anti_eos_weight: float = 0.20,
    has_y_neg: bool = True,
    abstention_sft_weight: Optional[float] = None,
    rpo_only: bool = False,
    bv_dpo_weight: float = 0.0,
) -> Dict[str, Any]:
    """Determine exact Phase B loss weights per pair kind (`#855`, Batch 5, Batch 6 `#1000`).

    Invariants:
    - `L_stop` (`eos_stop_weight`) is applied ONLY on `boundary_verbose` — NEVER on
      `factual_repair`, `false_abstain_repair`, `abstention_anchor`, `long_code_anchor`, or `correct_retention`!
    - `factual_repair_sft_weight` adds an explicit RPO bonus (`ce_weight + factual_repair_sft_weight`)
      on `factual_repair`, `false_abstain_repair`, and leaking (`has_y_neg=True`) `abstention_anchor` rows.
    - Clean positive-only `abstention_anchor` (`has_y_neg=False`) defaults to clean `ce_weight` (NO asymmetric
      refusal stacking!) unless `--abstention-sft-weight` is explicitly specified.
    - `correct_retention` runs pure positive CE + ref-KL retention (ZERO DPO, ZERO `L_stop`).
    - `long_code_anchor` runs ONLY `y_pos` CE + ref-KL + interior-body `L_continue` (ZERO DPO, ZERO `L_stop`).
    - `rpo_only=True` forces `dpo_weight = 0.0` & `use_dpo = False` on repair/abstention rows,
      while optional `bv_dpo_weight > 0` enables Hybrid `bv`-only DPO strictly on `boundary_verbose`
      pairs (`#1000` Batch 6) to directly penalize verbose pre-span preamble rollouts!
    """
    pk = str(pair_kind or "")
    ce_w = float(ce_weight)
    dpo_w = 0.0 if bool(rpo_only) else float(dpo_weight)
    bv_dpo_w = float(bv_dpo_weight)
    eos_w = float(eos_margin_weight)
    kl_w = float(ref_kl_weight)
    rpo_w = float(factual_repair_sft_weight)
    lc_eos_w = float(long_code_anti_eos_weight)

    if pk == "long_code_anchor":
        return {
            "ce_weight": ce_w,
            "dpo_weight": 0.0,
            "eos_stop_weight": 0.0,
            "long_anti_eos_weight": lc_eos_w,
            "ref_kl_weight": kl_w,
            "use_dpo": False,
            "use_l_stop": False,
            "use_l_continue_only": lc_eos_w > 0.0,
        }
    if pk == "correct_retention":
        return {
            "ce_weight": ce_w,
            "dpo_weight": 0.0,
            "eos_stop_weight": 0.0,
            "long_anti_eos_weight": 0.0,
            "ref_kl_weight": kl_w,
            "use_dpo": False,
            "use_l_stop": False,
            "use_l_continue_only": False,
        }
    if pk == "boundary_verbose":
        eff_bv_dpo = (bv_dpo_w if bv_dpo_w > 0.0 else dpo_w) if has_y_neg else 0.0
        return {
            "ce_weight": ce_w,
            "dpo_weight": eff_bv_dpo,
            "eos_stop_weight": eos_w,
            "long_anti_eos_weight": 0.0,
            "ref_kl_weight": kl_w,
            "use_dpo": bool(has_y_neg and eff_bv_dpo > 0.0),
            "use_l_stop": eos_w > 0.0,
            "use_l_continue_only": False,
        }
    if pk in ("factual_repair", "false_abstain_repair"):
        return {
            "ce_weight": ce_w + rpo_w,
            "dpo_weight": dpo_w if has_y_neg else 0.0,
            "eos_stop_weight": 0.0,
            "long_anti_eos_weight": 0.0,
            "ref_kl_weight": kl_w,
            "use_dpo": bool(has_y_neg and dpo_w > 0.0),
            "use_l_stop": False,
            "use_l_continue_only": False,
        }
    if pk == "abstention_anchor":
        if abstention_sft_weight is not None:
            abs_ce = float(abstention_sft_weight)
        elif has_y_neg:
            abs_ce = ce_w + rpo_w
        else:
            # Batch 5 (#933/#934): clean positive-only abstention anchors stay at ce_weight (no asymmetric boost!).
            abs_ce = ce_w
        return {
            "ce_weight": abs_ce,
            "dpo_weight": dpo_w if has_y_neg else 0.0,
            "eos_stop_weight": 0.0,
            "long_anti_eos_weight": 0.0,
            "ref_kl_weight": kl_w,
            "use_dpo": bool(has_y_neg and dpo_w > 0.0),
            "use_l_stop": False,
            "use_l_continue_only": False,
        }
    raise ValueError(f"Unsupported Phase B pair_kind: {pair_kind!r}")


def compute_ref_kl_slice_bounds(
    q_len: int,
    qa_len: int,
    pi_seq_len: int,
    ref_seq_len: int,
    *,
    exclude_eos: bool = False,
) -> Tuple[int, int]:
    """Return `(start_pos, end_pos)` for Phase B `ref_kl`, optionally excluding `eos_pred_pos = qa_len - 2`
    so the verbose reference never anchors low-EOS right against `L_stop` (`#997`/`#1000`).
    """
    st_p = int(q_len) - 1
    en_p = min(int(qa_len) - 1, int(pi_seq_len), int(ref_seq_len))
    if bool(exclude_eos):
        en_p = min(en_p, int(qa_len) - 2)
    return st_p, en_p


def compute_warmup_lr_scale(step: int, warmup_steps: int) -> float:
    """Linear LR warmup factor in `(0, 1]` for `step >= 1`."""
    ws = int(warmup_steps)
    if ws <= 0:
        return 1.0
    return min(1.0, float(max(1, int(step))) / float(ws))


def build_neg_response_ids(
    tok_ids: Sequence[int],
    eos_primary: int,
    *,
    y_neg_hit_eos: bool = True,
) -> List[int]:
    """Append `[eos_primary]` ONLY when the negative rollout actually terminated with EOS (`#933` 1A).

    Cap-terminated rollouts (`len >= max_new_tokens`, `y_neg_hit_eos=False`) MUST NOT get a
    synthetic EOS appended (which would falsely penalize EOS probability in DPO!).
    """
    out = [int(x) for x in tok_ids]
    if bool(y_neg_hit_eos):
        out.append(int(eos_primary))
    return out


def canonicalize_gold_for_boundary(answer: str) -> str:
    """Normalize verbose SFT & v5_cf answer preambles into canonical `[mem:ID] <span...>` form."""
    s = str(answer or "").strip()
    if not s:
        return ""
    for pat in _CONCISE_PREAMBLE_RE_LIST:
        m = pat.match(s)
        if m is not None:
            cite = m.group(1)
            rest = m.group(2).strip()
            if rest:
                s = f"{cite} {rest}"
                break
    m_cf = _V5_CF_WRAPPER_RE.match(s)
    if m_cf is not None:
        cites = re.sub(r"\s+", " ", str(m_cf.group(1) or "")).strip()
        val = str(m_cf.group(2) or "").strip()
        if val:
            return f"{cites} {val}".strip() if cites else val
    return s


def is_eligible_boundary_mining_example(
    gold_answer: str,
    *,
    is_abstain: bool,
    max_gold_words: int = 24,
) -> bool:
    """Keep all abstention rows and concise short-QA targets; filter long prose/diff/inline-cite reports."""
    if is_abstain:
        return True
    canon = canonicalize_gold_for_boundary(gold_answer)
    if not canon:
        return False
    if "```" in canon or "\n@@ " in canon:
        return False
    if int(max_gold_words) > 0:
        lead_m = _LEAD_CITES_RE.match(canon)
        body = canon[lead_m.end():].strip() if lead_m is not None else canon
        # Reject prose reports that still embed inline [mem:ID] citations mid-sentence.
        if _CITE_ID_RE.search(body):
            return False
        n_words = len(_norm_words(body))
        if n_words == 0 or n_words > int(max_gold_words):
            return False
    return True


def _matches_sft_concise_preamble(answer: str) -> bool:
    s = str(answer or "").strip()
    return any(pat.match(s) is not None for pat in _CONCISE_PREAMBLE_RE_LIST)


def _example_source_bucket(ex: Mapping[str, Any]) -> str:
    """Group examples by logical source/domain so no dataset can starve another (`P0-4`)."""
    dom = str(ex.get("domain") or "").strip()
    if dom:
        return dom
    src = str(ex.get("source") or "").strip()
    if src.startswith("synthetic_tms:"):
        return "synthetic_temporal_multisession"
    if src.startswith("cf:"):
        return "cf"
    if src.startswith(("multidoc_conflict", "multidoc_twin")):
        return "multidoc_conflict"
    if src and src not in ("sft", "extra_sft"):
        return src
    sf = str(ex.get("source_file") or "").strip()
    if sf:
        return f"file:{sf}"
    return "sft"


def _stratified_round_robin_take(
    by_bucket: Mapping[str, List[Dict[str, Any]]],
    limit: int,
    rng: random.Random,
) -> List[Dict[str, Any]]:
    """Draw up to `limit` items evenly across non-empty buckets preserving within-bucket priority."""
    n_want = int(limit)
    if n_want <= 0:
        return []
    keys = [k for k, lst in by_bucket.items() if lst]
    if not keys:
        return []
    keys.sort()
    rng.shuffle(keys)
    cursors = {k: 0 for k in keys}
    out: List[Dict[str, Any]] = []
    while len(out) < n_want:
        progressed = False
        for k in keys:
            if len(out) >= n_want:
                break
            c = cursors[k]
            lst = by_bucket[k]
            if c < len(lst):
                out.append(lst[c])
                cursors[k] = c + 1
                progressed = True
        if not progressed:
            break
    return out


def select_boundary_mining_examples(
    examples: Sequence[Dict[str, Any]],
    *,
    is_abstain_fn: Any,
    mine_examples: int,
    max_gold_words: int = 24,
    prefer_concise_sft: bool = True,
    extra_sft_quota_fraction: float = 0.0,
    rng: Optional[random.Random] = None,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Filter and prioritize short-QA canonicalized SFT + abstention rows with per-source
    stratified quotas (`P0-4`) so verbose Tier-0 `v4_sft` rows NEVER starve concise
    `synthetic_temporal_multisession` or `multidoc_conflict` positives to 0!

    When `extra_sft_quota_fraction > 0.0` (`#1076` Batch 8), reserves that exact fraction of
    `mine_examples` for `--extra-sft-jsonl` (and `EXTRA_NEARMISS_PROSE_SOURCES`) rows —
    preserving their proportional positive vs near-miss abstention mix across buckets so
    short-entity prose-QA & high-overlap near-miss abstentions are never drowned out by
    technical/code `v4_sft` buckets.
    """
    extra_frac = float(extra_sft_quota_fraction)
    if not math.isfinite(extra_frac) or extra_frac < 0.0 or extra_frac > 1.0:
        raise ValueError(
            f"extra_sft_quota_fraction must be in [0.0, 1.0] (got {extra_sft_quota_fraction!r})"
        )
    r = rng if rng is not None else random.Random(42)
    extra_src_set = set(EXTRA_NEARMISS_PROSE_SOURCES)

    def _partition_pool(
        pool_rows: Sequence[Dict[str, Any]],
    ) -> Tuple[Dict[str, List[Dict[str, Any]]], Dict[str, List[Dict[str, Any]]], int, int, int, int, int]:
        pos_t0_sft_by_b: Dict[str, List[Dict[str, Any]]] = {}
        pos_t0_cf_by_b: Dict[str, List[Dict[str, Any]]] = {}
        pos_t1_by_b: Dict[str, List[Dict[str, Any]]] = {}
        abs_by_b: Dict[str, List[Dict[str, Any]]] = {}
        n_t0_sft = 0
        n_t0_cf = 0
        n_t0_abs = 0
        n_t1 = 0
        skipped = 0
        for ex in pool_rows:
            raw_ans = str(ex.get("answer") or "").strip()
            is_abs = bool(is_abstain_fn(ex))
            if not is_eligible_boundary_mining_example(
                raw_ans, is_abstain=is_abs, max_gold_words=max_gold_words
            ):
                skipped += 1
                continue
            ex_copy = dict(ex)
            bkey = _example_source_bucket(ex_copy)
            if is_abs:
                abs_by_b.setdefault(bkey, []).append(ex_copy)
                n_t0_abs += 1
                continue
            canon = canonicalize_gold_for_boundary(raw_ans)
            ex_copy["answer"] = canon
            if prefer_concise_sft and _matches_sft_concise_preamble(raw_ans):
                pos_t0_sft_by_b.setdefault(bkey, []).append(ex_copy)
                n_t0_sft += 1
            elif prefer_concise_sft and canon != raw_ans:
                pos_t0_cf_by_b.setdefault(bkey, []).append(ex_copy)
                n_t0_cf += 1
            else:
                pos_t1_by_b.setdefault(bkey, []).append(ex_copy)
                n_t1 += 1

        all_pos_buckets = sorted(set(pos_t0_sft_by_b) | set(pos_t0_cf_by_b) | set(pos_t1_by_b))
        pos_ordered_by_b: Dict[str, List[Dict[str, Any]]] = {}
        for bkey in all_pos_buckets:
            t0s = list(pos_t0_sft_by_b.get(bkey, ()))
            t0c = list(pos_t0_cf_by_b.get(bkey, ()))
            t1 = list(pos_t1_by_b.get(bkey, ()))
            r.shuffle(t0s)
            r.shuffle(t0c)
            r.shuffle(t1)
            if prefer_concise_sft:
                pos_ordered_by_b[bkey] = t0s + t0c + t1
            else:
                comb = t0s + t0c + t1
                r.shuffle(comb)
                pos_ordered_by_b[bkey] = comb
        for bkey in sorted(abs_by_b):
            r.shuffle(abs_by_b[bkey])
        return pos_ordered_by_b, abs_by_b, n_t0_sft, n_t0_cf, n_t0_abs, n_t1, skipped

    def _select_from_partition(
        pos_by_b: Mapping[str, List[Dict[str, Any]]],
        abs_by_b: Mapping[str, List[Dict[str, Any]]],
        lim: int,
        *,
        proportional_abs: bool = False,
    ) -> List[Dict[str, Any]]:
        total_p = sum(len(v) for v in pos_by_b.values())
        total_a = sum(len(v) for v in abs_by_b.values())
        if lim <= 0 or (total_p + total_a) == 0:
            return []
        if prefer_concise_sft:
            if total_a > 0:
                if proportional_abs and total_p > 0:
                    abs_q = min(total_a, max(1, int(round(lim * float(total_a) / float(total_p + total_a)))))
                else:
                    abs_q = min(total_a, max(1, lim // 5))
            else:
                abs_q = 0
            pos_q = max(0, lim - abs_q)
            sel_p = _stratified_round_robin_take(pos_by_b, pos_q, r)
            sel_a = _stratified_round_robin_take(abs_by_b, abs_q, r)
            sel = sel_p + sel_a
            if len(sel) < lim:
                used_ids = {id(x) for x in sel}
                rem_p = {bk: [x for x in lst if id(x) not in used_ids] for bk, lst in pos_by_b.items()}
                sel.extend(_stratified_round_robin_take(rem_p, lim - len(sel), r))
            if len(sel) < lim:
                used_ids = {id(x) for x in sel}
                rem_a = {bk: [x for x in lst if id(x) not in used_ids] for bk, lst in abs_by_b.items()}
                sel.extend(_stratified_round_robin_take(rem_a, lim - len(sel), r))
            return sel
        comb_by_b: Dict[str, List[Dict[str, Any]]] = {}
        for bkey in sorted(set(pos_by_b) | set(abs_by_b)):
            lst = list(pos_by_b.get(bkey, ())) + list(abs_by_b.get(bkey, ()))
            r.shuffle(lst)
            comb_by_b[bkey] = lst
        return _stratified_round_robin_take(comb_by_b, lim, r)

    def _is_extra_row(ex: Mapping[str, Any]) -> bool:
        return bool(ex.get("_is_extra_sft")) or (str(ex.get("source") or "").strip() in extra_src_set)

    if extra_frac > 0.0:
        extra_in = [ex for ex in examples if _is_extra_row(ex)]
        base_in = [ex for ex in examples if not _is_extra_row(ex)]
    else:
        extra_in = []
        base_in = list(examples)

    if extra_frac > 0.0 and extra_in:
        b_pos, b_abs, b_t0s, b_t0c, b_t0a, b_t1, b_sk = _partition_pool(base_in)
        e_pos, e_abs, e_t0s, e_t0c, e_t0a, e_t1, e_sk = _partition_pool(extra_in)
        n_t0_sft = b_t0s + e_t0s
        n_t0_cf = b_t0c + e_t0c
        n_t0_abs = b_t0a + e_t0a
        n_t1 = b_t1 + e_t1
        skipped = b_sk + e_sk
        total_base = sum(len(v) for v in b_pos.values()) + sum(len(v) for v in b_abs.values())
        total_extra = sum(len(v) for v in e_pos.values()) + sum(len(v) for v in e_abs.values())
        total_elig = total_base + total_extra
        limit = int(mine_examples) if int(mine_examples) > 0 else total_elig
        extra_target = min(total_extra, max(1, int(round(limit * extra_frac)))) if (limit > 0 and total_extra > 0) else 0
        base_target = max(0, limit - extra_target)
        sel_extra = _select_from_partition(e_pos, e_abs, extra_target, proportional_abs=True)
        sel_base = _select_from_partition(b_pos, b_abs, base_target, proportional_abs=False)
        selected = sel_base + sel_extra
        # Backfill cleanly if either pool ran short of its target.
        if len(selected) < limit:
            used_ids = {id(x) for x in selected}
            rem_b_pos = {bk: [x for x in lst if id(x) not in used_ids] for bk, lst in b_pos.items()}
            rem_b_abs = {bk: [x for x in lst if id(x) not in used_ids] for bk, lst in b_abs.items()}
            selected.extend(_select_from_partition(rem_b_pos, rem_b_abs, limit - len(selected), proportional_abs=False))
        if len(selected) < limit:
            used_ids = {id(x) for x in selected}
            rem_e_pos = {bk: [x for x in lst if id(x) not in used_ids] for bk, lst in e_pos.items()}
            rem_e_abs = {bk: [x for x in lst if id(x) not in used_ids] for bk, lst in e_abs.items()}
            selected.extend(_select_from_partition(rem_e_pos, rem_e_abs, limit - len(selected), proportional_abs=True))
        r.shuffle(selected)
    else:
        pos_ordered_by_b, abs_by_b, n_t0_sft, n_t0_cf, n_t0_abs, n_t1, skipped = _partition_pool(examples)
        total_elig = sum(len(v) for v in pos_ordered_by_b.values()) + sum(len(v) for v in abs_by_b.values())
        limit = int(mine_examples) if int(mine_examples) > 0 else total_elig
        selected = _select_from_partition(pos_ordered_by_b, abs_by_b, limit, proportional_abs=False)
        r.shuffle(selected)

    sel_pos_by_source: Dict[str, int] = {}
    sel_abs_by_source: Dict[str, int] = {}
    n_sel_extra = 0
    for ex in selected:
        if _is_extra_row(ex):
            n_sel_extra += 1
        bk = _example_source_bucket(ex)
        if bool(is_abstain_fn(ex)):
            sel_abs_by_source[bk] = sel_abs_by_source.get(bk, 0) + 1
        else:
            sel_pos_by_source[bk] = sel_pos_by_source.get(bk, 0) + 1

    stats: Dict[str, Any] = {
        "selected": len(selected),
        "selected_extra_sft": n_sel_extra,
        "extra_sft_quota_fraction": extra_frac,
        "tier0_concise_qa": n_t0_sft,
        "tier0_cf_qa": n_t0_cf,
        "tier0_abstain": n_t0_abs,
        "tier1_short_qa": n_t1,
        "skipped_long_or_prose": skipped,
        "selected_pos_by_source": sel_pos_by_source,
        "selected_abs_by_source": sel_abs_by_source,
    }
    return selected, stats


def is_long_code_anchor_example(
    gold_answer: str,
    *,
    is_abstain: bool,
    max_gold_words: int = 24,
) -> bool:
    """Identify long-code / diff / formal-paper technical positive rows for Phase B CE + L_continue anchoring."""
    if is_abstain:
        return False
    raw = str(gold_answer or "").strip()
    if not raw:
        return False
    if "```" in raw or "\n@@ " in raw:
        return True
    thresh = max(1, int(max_gold_words))
    return len(_norm_words(raw)) > thresh


def classify_long_anchor_category(ex: Mapping[str, Any]) -> str:
    """Classify a technical preservation anchor into `formal_papers`, `git_diff`, `fenced_code`, or `other_long`."""
    ans = str(ex.get("answer") or "")
    q = str(ex.get("question") or "")
    meta_low = " ".join(
        str(ex.get(k) or "") for k in ("domain", "source", "family", "subkind", "id")
    ).lower()
    if any(m in meta_low for m in _FORMAL_PAPER_META_MARKERS):
        return "formal_papers"
    if "```diff" in ans or "\n@@ " in ans:
        return "git_diff"
    if "```" in ans:
        return "fenced_code"
    if _FORMAL_PAPER_TEXT_RE.search(q) or _FORMAL_PAPER_TEXT_RE.search(ans):
        return "formal_papers"
    return "other_long"


def select_long_code_anchor_examples(
    examples: Sequence[Dict[str, Any]],
    *,
    is_abstain_fn: Any,
    target_count: int,
    max_gold_words: int = 24,
    rng: Optional[random.Random] = None,
) -> List[Dict[str, Any]]:
    """Select disjoint long-code / SWE / git / formal-paper positive rows with balanced technical
    round-robin quotas (`git_diff`, `formal_papers`, `fenced_code`) so diffs never starve formal papers!
    """
    n_want = int(target_count)
    if n_want <= 0:
        return []
    r = rng if rng is not None else random.Random(42)
    tech_buckets: Dict[str, List[Dict[str, Any]]] = {
        "git_diff": [],
        "formal_papers": [],
        "fenced_code": [],
    }
    other_sym: List[Dict[str, Any]] = []
    other_prose: List[Dict[str, Any]] = []
    for ex in examples:
        raw_ans = str(ex.get("answer") or "").strip()
        is_abs = bool(is_abstain_fn(ex))
        if not is_long_code_anchor_example(raw_ans, is_abstain=is_abs, max_gold_words=max_gold_words):
            continue
        doc_raw = str(ex.get("doc_txt") or "")
        q_raw = str(ex.get("question") or "").strip()
        if not doc_raw or not q_raw:
            continue
        ex_copy = dict(ex)
        ex_copy["answer"] = raw_ans  # preserve full original gold_answer with citations
        cat = classify_long_anchor_category(ex_copy)
        ex_copy["anchor_category"] = cat
        if cat in tech_buckets:
            tech_buckets[cat].append(ex_copy)
        elif _SYMBOL_RE.search(raw_ans):
            other_sym.append(ex_copy)
        else:
            other_prose.append(ex_copy)

    for cat in ("git_diff", "formal_papers", "fenced_code"):
        r.shuffle(tech_buckets[cat])
    r.shuffle(other_sym)
    r.shuffle(other_prose)

    ordered: List[Dict[str, Any]] = []
    cursors = {cat: 0 for cat in ("git_diff", "formal_papers", "fenced_code")}
    while len(ordered) < n_want:
        progressed = False
        for cat in ("git_diff", "formal_papers", "fenced_code"):
            if len(ordered) >= n_want:
                break
            c = cursors[cat]
            if c < len(tech_buckets[cat]):
                ordered.append(tech_buckets[cat][c])
                cursors[cat] = c + 1
                progressed = True
        if not progressed:
            break
    if len(ordered) < n_want:
        ordered.extend((other_sym + other_prose)[: n_want - len(ordered)])
    return ordered[:n_want]


QUOTA_MICROBATCH_SLOTS: Tuple[str, ...] = (
    "repair",
    "tech_anchor",
    "tms_pos",
    "tms_abs",
    "correct_retention",
)
# Codex #933 default 8-row step: 2 repair + 2 tech_anchor + 1 tms_pos + 1 tms_abs + 2 correct_retention
DEFAULT_QUOTA_SLOT_WEIGHTS: Dict[str, int] = {
    "repair": 2,
    "tech_anchor": 2,
    "tms_pos": 1,
    "tms_abs": 1,
    "correct_retention": 2,
}


def classify_quota_microbatch_slot(rec: Mapping[str, Any]) -> str:
    """Assign a Phase B record to one of the 5 balanced-quota microbatch buckets (`#933`/`#934`).

    High-overlap near-miss abstentions (`nearmiss_abs_twin`, `commercial_nearmiss_abs`) route to
    the dedicated `tms_abs` abstention slot so they receive guaranteed per-step representation
    even when `ZERO syn_tms` is active (`#1076` Batch 8).
    """
    pk = str(rec.get("pair_kind") or "")
    if pk == "long_code_anchor":
        return "tech_anchor"
    dom = str(rec.get("domain") or "")
    src = str(rec.get("source") or "")
    is_tms = (dom == "synthetic_temporal_multisession") or src.startswith("synthetic_tms:")
    is_abs = bool(rec.get("is_abstain")) or pk == "abstention_anchor"
    if is_tms:
        return "tms_abs" if is_abs else "tms_pos"
    if is_abs and src in NEARMISS_ABSTAIN_SOURCES:
        return "tms_abs"
    if pk == "correct_retention":
        return "correct_retention"
    return "repair"


def _allocate_step_slot_quotas(
    grad_accum_steps: int,
    available_slots: Sequence[str],
    weights: Mapping[str, int] = DEFAULT_QUOTA_SLOT_WEIGHTS,
) -> Dict[str, int]:
    """Compute exact per-step integer slot quotas summing to `grad_accum_steps` over non-empty buckets."""
    n_mb = max(1, int(grad_accum_steps))
    avail = [s for s in QUOTA_MICROBATCH_SLOTS if s in set(available_slots)]
    if not avail:
        return {}
    total_w = sum(max(1, int(weights.get(s, 1))) for s in avail)
    exact = {s: float(n_mb) * float(max(1, int(weights.get(s, 1)))) / float(total_w) for s in avail}
    quotas = {s: int(math.floor(exact[s])) for s in avail}
    rem = n_mb - sum(quotas.values())
    order = sorted(avail, key=lambda s: (exact[s] - quotas[s], weights.get(s, 1)), reverse=True)
    for i in range(rem):
        quotas[order[i % len(order)]] += 1
    return quotas


def build_quota_balanced_schedule(
    pairs: Sequence[Dict[str, Any]],
    *,
    max_steps: int,
    grad_accum_steps: int = 8,
    bv_quota_slots: int = 0,
    rng: Optional[random.Random] = None,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Construct a deterministic quota-balanced microbatch schedule (`2 repair + 2 tech_anchor +
    1 tms_pos + 1 tms_abs + 2 correct_retention` per 8-row step; preserves round-robin tech_anchor
    category diversity across `formal_papers`, `git_diff`, `fenced_code`).

    When `bv_quota_slots > 0` (`#1025` P1-2), `boundary_verbose` rows are partitioned into a
    dedicated `"bv"` pool (NEVER pooled with `fr+fa+abs` inside `"repair"`), strictly reserving
    `bv_quota_slots` per step for `boundary_verbose` whenever `bv` pairs exist and allocating
    the remaining `grad_accum_steps - eff_bv` slots across the other non-empty buckets.
    """
    n_mb = max(1, int(grad_accum_steps))
    bv_q = int(bv_quota_slots)
    if bv_q < 0 or bv_q > n_mb:
        raise ValueError(f"bv_quota_slots must be in [0, grad_accum_steps={n_mb}] (got {bv_quota_slots!r})")

    r = rng if rng is not None else random.Random(42)
    slot_order: Tuple[str, ...] = (("bv",) + QUOTA_MICROBATCH_SLOTS) if bv_q > 0 else QUOTA_MICROBATCH_SLOTS
    pools: Dict[str, List[Dict[str, Any]]] = {s: [] for s in slot_order}
    for p in pairs:
        if bv_q > 0 and str(p.get("pair_kind") or "") == "boundary_verbose":
            pools["bv"].append(dict(p))
        else:
            slot = classify_quota_microbatch_slot(p)
            pools[slot].append(dict(p))

    # Shuffle non-tech pools; for tech_anchor interleave categories round-robin so every 2-slot draw
    # hits distinct technical categories (e.g. 1 formal_papers + 1 git_diff/fenced_code).
    for s in slot_order:
        if s == "tech_anchor" and pools[s]:
            by_cat: Dict[str, List[Dict[str, Any]]] = {}
            for item in pools[s]:
                cat = str(item.get("anchor_category") or classify_long_anchor_category(item))
                by_cat.setdefault(cat, []).append(item)
            cat_order = [c for c in ("formal_papers", "git_diff", "fenced_code", "other_long") if c in by_cat]
            for c in sorted(by_cat):
                if c not in cat_order:
                    cat_order.append(c)
            for c in cat_order:
                r.shuffle(by_cat[c])
            rr: List[Dict[str, Any]] = []
            ci = {c: 0 for c in cat_order}
            while len(rr) < len(pools[s]):
                for c in cat_order:
                    if ci[c] < len(by_cat[c]):
                        rr.append(by_cat[c][ci[c]])
                        ci[c] += 1
            pools[s] = rr
        else:
            r.shuffle(pools[s])

    avail_other = [s for s in QUOTA_MICROBATCH_SLOTS if pools[s]]
    step_quotas: Dict[str, int] = {}
    if bv_q > 0 and pools["bv"]:
        eff_bv = n_mb if not avail_other else min(bv_q, n_mb)
        step_quotas["bv"] = eff_bv
        rem_mb = n_mb - eff_bv
        if rem_mb > 0 and avail_other:
            step_quotas.update(_allocate_step_slot_quotas(rem_mb, avail_other))
    else:
        step_quotas = _allocate_step_slot_quotas(n_mb, avail_other)

    avail = [s for s in slot_order if pools[s]]
    cursors = {s: 0 for s in avail}

    def _draw(slot: str) -> Dict[str, Any]:
        pool = pools[slot]
        c = cursors[slot]
        if c >= len(pool):
            if slot != "tech_anchor":
                r.shuffle(pool)
            c = 0
        item = pool[c]
        cursors[slot] = c + 1
        return item

    schedule: List[Dict[str, Any]] = []
    for _step in range(max(1, int(max_steps))):
        for slot in slot_order:
            for _ in range(step_quotas.get(slot, 0)):
                schedule.append(_draw(slot))

    stats = {
        "pool_sizes": {s: len(pools[s]) for s in slot_order},
        "step_quotas": {s: int(step_quotas.get(s, 0)) for s in slot_order},
        "empty_slots": [s for s in slot_order if not pools[s]],
        "total_scheduled": len(schedule),
    }
    return schedule, stats


def build_bv_reserved_schedule(
    pairs: Sequence[Dict[str, Any]],
    *,
    max_steps: int,
    grad_accum_steps: int = 8,
    bv_quota_slots: int = 2,
    shuffle_other: bool = True,
    rng: Optional[random.Random] = None,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Reserve `bv_quota_slots` per step strictly for `boundary_verbose` even when
    `--balanced-quota-microbatch` is disabled (`#1025` P1-2).
    """
    n_mb = max(1, int(grad_accum_steps))
    bv_q = int(bv_quota_slots)
    if bv_q < 0 or bv_q > n_mb:
        raise ValueError(f"bv_quota_slots must be in [0, grad_accum_steps={n_mb}] (got {bv_quota_slots!r})")
    r = rng if rng is not None else random.Random(42)
    bv_pool = [dict(p) for p in pairs if str(p.get("pair_kind") or "") == "boundary_verbose"]
    other_pool = [dict(p) for p in pairs if str(p.get("pair_kind") or "") != "boundary_verbose"]
    r.shuffle(bv_pool)
    if shuffle_other:
        r.shuffle(other_pool)

    eff_bv = (n_mb if not other_pool else min(bv_q, n_mb)) if (bv_q > 0 and bv_pool) else 0
    eff_other = (n_mb - eff_bv) if other_pool else 0
    c_bv = 0
    c_other = 0
    schedule: List[Dict[str, Any]] = []
    for _step in range(max(1, int(max_steps))):
        for _ in range(eff_bv):
            if c_bv >= len(bv_pool):
                r.shuffle(bv_pool)
                c_bv = 0
            schedule.append(bv_pool[c_bv])
            c_bv += 1
        for _ in range(eff_other):
            if c_other >= len(other_pool):
                if shuffle_other:
                    r.shuffle(other_pool)
                c_other = 0
            schedule.append(other_pool[c_other])
            c_other += 1
    stats = {
        "pool_sizes": {"bv": len(bv_pool), "other": len(other_pool)},
        "step_quotas": {"bv": eff_bv, "other": eff_other},
        "empty_slots": [k for k, v in (("bv", bv_pool), ("other", other_pool)) if not v],
        "total_scheduled": len(schedule),
    }
    return schedule, stats


def resolve_balanced_quota_effective_flags(
    *,
    balanced_quota_microbatch: bool,
    long_code_anchor_ratio: float,
    keep_correct_retention: bool,
    allowed_kinds: Set[str],
) -> Tuple[float, bool]:
    """Resolve effective `(long_code_anchor_ratio, keep_correct_retention)` when
    `--balanced-quota-microbatch` is enabled (`#941` P1-1):
    - Defaults `long_code_anchor_ratio` from `0.0` to `0.25` (`2/8` tech_anchor quota)
      so formal-paper/git/swe anchors are never silently empty.
    - Defaults `keep_correct_retention=True` whenever `correct_retention` is allowed so
      the `2/8` existing-correct retention slot is populated automatically.
    """
    eff_lc_ratio = float(long_code_anchor_ratio)
    eff_keep_ret = bool(keep_correct_retention)
    if bool(balanced_quota_microbatch):
        if eff_lc_ratio <= 0.0:
            eff_lc_ratio = 0.25
        if "correct_retention" in allowed_kinds:
            eff_keep_ret = True
    return eff_lc_ratio, eff_keep_ret


def should_reuse_cached_anchors_without_train_data(
    *,
    reuse_cached_pairs: bool,
    has_train_data: bool,
    n_existing_anchors: int,
    n_target_anchors: int,
) -> bool:
    """When reusing a self-contained `--mine-only` `--pairs-jsonl` without `--train-data`,
    reuse its cached `long_code_anchor` rows cleanly even if token-cap filtering trimmed a few
    below `n_target_anchors` (`#941` P1-1).
    """
    return bool(
        reuse_cached_pairs
        and not has_train_data
        and int(n_existing_anchors) > 0
        and int(n_existing_anchors) < int(n_target_anchors)
    )


def compute_long_code_anchor_target_count(n_dpo_pairs: int, ratio: float) -> int:
    """Compute anchor count `k` so `k / (n_dpo_pairs + k) ≈ ratio` for `0 <= ratio < 1`."""
    r = float(ratio)
    if not math.isfinite(r) or r < 0.0 or r >= 1.0:
        raise ValueError(f"--long-code-anchor-ratio must be in [0.0, 1.0) (got {ratio!r})")
    if r == 0.0 or int(n_dpo_pairs) <= 0:
        return 0
    return max(1, int(round(float(n_dpo_pairs) * r / (1.0 - r))))


def interleave_long_code_anchors(
    dpo_pairs: Sequence[Dict[str, Any]],
    anchor_records: Sequence[Dict[str, Any]],
    *,
    ratio: float,
    rng: Optional[random.Random] = None,
) -> List[Dict[str, Any]]:
    """Interleave `long_code_anchor` records into DPO pairs deterministically at `ratio`."""
    base = [dict(p) for p in dpo_pairs]
    n_want = compute_long_code_anchor_target_count(len(base), ratio)
    if n_want <= 0 or not anchor_records:
        return base
    r = rng if rng is not None else random.Random(42)
    pool = [dict(a) for a in anchor_records]
    r.shuffle(pool)
    chosen = pool[:n_want]
    # Evenly space anchors through the shuffled DPO pairs so every grad-accum step sees a balanced mix.
    r.shuffle(base)
    out: List[Dict[str, Any]] = []
    total = len(base) + len(chosen)
    d_idx = 0
    a_idx = 0
    for i in range(total):
        want_a = int(round((i + 1) * len(chosen) / float(total)))
        if a_idx < want_a and a_idx < len(chosen):
            out.append(chosen[a_idx])
            a_idx += 1
        elif d_idx < len(base):
            out.append(base[d_idx])
            d_idx += 1
        elif a_idx < len(chosen):
            out.append(chosen[a_idx])
            a_idx += 1
    return out


def _strip_citations(text: str) -> str:
    return re.sub(r"\s+", " ", _CITE_ID_RE.sub(" ", str(text or ""))).strip()


def _norm_words(text: str) -> List[str]:
    """Normalize answer tokens preserving attached unary signs (`-5`) and operator suffixes (`C++`, `C#`)."""
    body = _strip_citations(text).lower()
    return [m.group(0) for m in _NORM_TOK_RE.finditer(body) if m.group(0)]


def _strip_leading_articles(words: Sequence[str]) -> List[str]:
    out = list(words)
    while len(out) > 1 and out[0] in _LEADING_ARTICLES:
        out.pop(0)
    return out


def _has_negation_polarity_mismatch(candidate_text: str, gold_cand: str) -> bool:
    """Reject answers that introduce negation (`not`, `never`, `no longer`, ...) absent from gold."""
    gold_body = _strip_citations(gold_cand)
    cand_body = _strip_citations(candidate_text)
    if _NEGATION_POLARITY_RE.search(gold_body):
        return False
    return bool(_NEGATION_POLARITY_RE.search(cand_body))


def _has_hedging_disjunction_mismatch(candidate_text: str, gold_cand: str) -> bool:
    """Reject hedged disjunctions (`"Sat or Sun"`, `"3 or 4"`, `"either A or B"`) when gold has none."""
    gold_body = _strip_citations(gold_cand)
    cand_body = _strip_citations(candidate_text)
    if _HEDGING_DISJUNCTION_RE.search(gold_body):
        return False
    return bool(_HEDGING_DISJUNCTION_RE.search(cand_body))


def _match_gold_candidate(
    text: str,
    cands: Sequence[str],
) -> Tuple[Optional[str], Optional[int]]:
    """Return `(matched_cand, extra_words)` if `text` contains a gold candidate with matching polarity.

    Preserves decimals (`3.5` != `3`), comparison operators (`<=` != `>=`), signs/operators
    (`C++` != `C`, `-5` != `5`), allows leading-article equivalence (`"Beatles"` == `"The Beatles"`),
    and rejects polarity-inverted (`"not Paris"`) or hedged disjunction (`"Sat or Sun"`) answers.
    """
    pred_words = _norm_words(text)
    if not pred_words:
        return None, None
    pred_variants = [pred_words]
    pred_no_art = _strip_leading_articles(pred_words)
    if pred_no_art != pred_words:
        pred_variants.append(pred_no_art)

    matched_cand: Optional[str] = None
    best_extra: Optional[int] = None
    for cand in cands:
        c_words = _norm_words(cand)
        if not c_words:
            continue
        if _has_negation_polarity_mismatch(text, cand):
            continue
        if _has_hedging_disjunction_mismatch(text, cand):
            continue
        c_variants = [c_words]
        c_no_art = _strip_leading_articles(c_words)
        if c_no_art != c_words:
            c_variants.append(c_no_art)
        for pw in pred_variants:
            p_str = " ".join(pw)
            for cw in c_variants:
                c_str = " ".join(cw)
                if re.search(rf"(?:^|\s){re.escape(c_str)}(?:\s|$)", p_str):
                    extra = max(0, len(pw) - len(cw))
                    if best_extra is None or extra < best_extra:
                        best_extra = extra
                        matched_cand = cand
    return matched_cand, best_extra


def _extract_leading_valid_citations(text: str, valid_set: Set[str]) -> List[str]:
    cites: List[str] = []
    pos = 0
    s = str(text or "")
    while pos < len(s):
        m = re.match(r"\s*\[mem:(\d+)\]", s[pos:])
        if m is None or m.group(1) not in valid_set:
            break
        cid = m.group(1)
        if cid not in cites:
            cites.append(cid)
        pos += m.end()
    return cites


def _exact_symbol_present(sym: str, text: str) -> bool:
    pat = re.compile(rf"(?<![A-Za-z0-9_]){re.escape(sym)}(?![A-Za-z0-9_])")
    return bool(pat.search(text))


def build_minimal_preferred_answer(
    gold_answer: str,
    *,
    rollout_text: str = "",
    valid_chunk_ids: Sequence[str] = (),
    gold_cite_ids: Sequence[str] = (),
) -> str:
    """Build canonical minimal span `y+`, preferring rollout's own grounded leading `[mem:ID]` prefix
    when valid so DPO + direct EOS margin concentrate directly at the exact post-answer stop boundary.
    """
    valid_set = {str(c) for c in valid_chunk_ids if str(c)}
    canon_gold = canonicalize_gold_for_boundary(gold_answer)
    # Strip only leading `[mem:ID]` tokens when extracting the answer body so arbitrary inline
    # prose citations are never punched into broken double-space holes.
    lead_m = _LEAD_CITES_RE.match(canon_gold)
    gold_body = canon_gold[lead_m.end():].strip() if lead_m is not None else canon_gold
    if not _CITE_ID_RE.search(gold_body):
        gold_clean = re.sub(r"\s+", " ", gold_body).strip()
    else:
        gold_clean = gold_body
    lead_cites = _extract_leading_valid_citations(rollout_text, valid_set)
    if not lead_cites:
        lead_cites = [str(c) for c in _CITE_ID_RE.findall(canon_gold) if str(c) in valid_set]
    if not lead_cites:
        lead_cites = [str(c) for c in gold_cite_ids if str(c) in valid_set]
    if not lead_cites and rollout_text:
        lead_cites = [str(c) for c in _CITE_ID_RE.findall(str(rollout_text)) if str(c) in valid_set]
    # Deduplicate preserving order and NEVER duplicate a [mem:ID] already present inside gold_clean!
    dedup_cites: List[str] = []
    for c in lead_cites:
        if c not in dedup_cites and f"[mem:{c}]" not in gold_clean:
            dedup_cites.append(c)
    cite_prefix = " ".join(f"[mem:{c}]" for c in dedup_cites)
    if cite_prefix and gold_clean:
        return f"{cite_prefix} {gold_clean}"
    return gold_clean or cite_prefix


def _select_repair_chosen_answer(
    teacher_rag_answer: Optional[str],
    cands: Sequence[str],
    req_syms: Sequence[str],
    valid_chunk_ids: Sequence[str],
    eff_gold_cites: Sequence[str],
    *,
    required_chunk_ids: Optional[Sequence[str]] = None,
    max_words: int = 24,
) -> Tuple[str, str]:
    """Select verified concise Text-RAG teacher answer if BOTH raw AND final canonicalized `chosen_t`
    satisfy contains_gold + polarity + no hedging + exact symbols + grounded & required cites, else canonical gold.
    """
    valid_set = {str(c) for c in valid_chunk_ids if str(c)}
    req_cite_set = {str(c).strip() for c in (required_chunk_ids or ()) if str(c).strip()}
    if valid_set and req_cite_set:
        req_cite_set = {c for c in req_cite_set if c in valid_set}

    t_raw = str(teacher_rag_answer or "").strip()
    if t_raw and not _ABSTAIN_RE.search(t_raw):
        t_cites = _CITE_ID_RE.findall(t_raw)
        t_cites_grounded = (not valid_set) or all(cid in valid_set for cid in t_cites)
        t_req_cites_ok = (not req_cite_set) or req_cite_set.issubset(set(t_cites))
        t_matched, _ = _match_gold_candidate(t_raw, cands)
        t_body = _strip_citations(t_raw)
        t_syms_ok = all(_exact_symbol_present(s, t_body) for s in req_syms)
        if t_cites_grounded and t_req_cites_ok and t_matched is not None and t_syms_ok:
            canon_t = canonicalize_gold_for_boundary(t_raw)
            t_lead_ok = (not req_cite_set) or req_cite_set.issubset(
                set(_extract_leading_valid_citations(t_raw, valid_set))
            )
            chosen_t = build_minimal_preferred_answer(
                canon_t,
                rollout_text=t_raw if t_lead_ok else "",
                valid_chunk_ids=valid_chunk_ids,
                gold_cite_ids=eff_gold_cites,
            )
            chosen_cites = _CITE_ID_RE.findall(chosen_t)
            chosen_cites_ok = (not valid_set) or all(cid in valid_set for cid in chosen_cites)
            chosen_req_ok = (not req_cite_set) or req_cite_set.issubset(set(chosen_cites))
            chosen_matched, _ = _match_gold_candidate(chosen_t, cands) if chosen_t else (None, None)
            chosen_body = _strip_citations(chosen_t)
            chosen_syms_ok = all(_exact_symbol_present(s, chosen_body) for s in req_syms)
            if (
                chosen_t
                and not _ABSTAIN_RE.search(chosen_t)
                and chosen_cites_ok
                and chosen_req_ok
                and chosen_matched is not None
                and chosen_syms_ok
                and len(_norm_words(chosen_t)) <= max(1, int(max_words))
            ):
                return chosen_t, "teacher_rag"
    fallback = build_minimal_preferred_answer(
        cands[0],
        rollout_text="",
        valid_chunk_ids=valid_chunk_ids,
        gold_cite_ids=eff_gold_cites,
    )
    return fallback, "canonical_gold"


def _select_bv_teacher_rag_chosen_answer(
    teacher_rag_answer: Optional[str],
    *,
    raw_out: str,
    pred_words_len: int,
    cands: Sequence[str],
    req_syms: Sequence[str],
    valid_set: Set[str],
    req_cite_set: Set[str],
    bv_teacher_max_extra_words: int = 4,
) -> Optional[str]:
    """AI Guru Point 2 (`--bv-use-teacher-rag-ypos`, `#1025`, decoupled in `#1076` Batch 8):
    accept the exact on-policy Text-RAG rollout as `y_pos` for `boundary_verbose` iff it is
    non-abstaining, grounded in `valid_set` (non-empty valid `[mem:ID]` whenever `valid_set` is
    non-empty), covers `req_cite_set`, matches gold with clean polarity/no hedging/exact symbols,
    has `extra_words <= bv_teacher_max_extra_words` (default `4`, decoupled from
    `--max-concise-extra-words`), and is strictly shorter than `y_neg` by at least 2 words
    (`len(t_words) <= pred_words_len - 2`).
    """
    t_raw = str(teacher_rag_answer or "").strip()
    if not t_raw or t_raw == raw_out:
        return None
    if _ABSTAIN_RE.search(t_raw) or _PRIVACY_DISCLAIMER_RE.search(t_raw):
        return None
    t_cites = _CITE_ID_RE.findall(t_raw)
    if valid_set and (not t_cites or any(cid not in valid_set for cid in t_cites)):
        return None
    if req_cite_set and not req_cite_set.issubset(set(t_cites)):
        return None
    t_matched, t_extra = _match_gold_candidate(t_raw, cands)
    if t_matched is None or t_extra is None or int(t_extra) > max(0, int(bv_teacher_max_extra_words)):
        return None
    t_body = _strip_citations(t_raw)
    if not all(_exact_symbol_present(s, t_body) for s in req_syms):
        return None
    if len(_norm_words(t_raw)) > int(pred_words_len) - 2:
        return None
    return t_raw


def verify_and_build_boundary_pair(
    rollout_text: str,
    gold_answer: str,
    *,
    valid_chunk_ids: Sequence[str],
    gold_aliases: Optional[Sequence[str]] = None,
    gold_cite_ids: Sequence[str] = (),
    required_chunk_ids: Optional[Sequence[str]] = None,
    is_abstain: bool = False,
    forbidden_values: Optional[Sequence[str]] = None,
    required_symbols: Optional[Sequence[str]] = None,
    max_concise_extra_words: int = 2,
    allowed_pair_kinds: Optional[Set[str]] = None,
    allow_longer_y_pos: bool = False,
    teacher_rag_answer: Optional[str] = None,
    keep_clean_abstention_sft: bool = False,
    keep_correct_retention: bool = False,
    include_uncited_bv_stop: bool = False,
    bv_use_teacher_rag_ypos: bool = False,
    bv_teacher_max_extra_words: int = 4,
    canonicalize_abstain_ypos: bool = False,
    max_repair_pos_words: int = 24,
) -> Optional[Dict[str, Any]]:
    """Deterministic on-policy verifier building a `(y_pos, y_neg)` preference pair, positive
    `correct_retention` / clean `abstention_anchor` record, or `None` if concise-correct.
    """
    raw_out = str(rollout_text or "").strip()
    if not raw_out:
        return None
    valid_set = {str(c) for c in valid_chunk_ids if str(c)}

    if is_abstain:
        if allowed_pair_kinds is not None and "abstention_anchor" not in allowed_pair_kinds:
            return None
        # Batch 6 (#1000): Generic Bolt privacy disclaimers ("I do not have access to...") fail
        # Wu 2025 judge & _ABSTAIN_RE — treat them as rejected y_neg paired against canonical y_pos!
        is_privacy_disclaimer = bool(_PRIVACY_DISCLAIMER_RE.search(raw_out))
        abstained = bool(_ABSTAIN_RE.search(raw_out)) and not is_privacy_disclaimer
        leaked_forbidden = any(
            str(fv).strip() and str(fv).strip().lower() in raw_out.lower()
            for fv in (forbidden_values or ())
        )
        if bool(canonicalize_abstain_ypos):
            y_pos = CANONICAL_ABSTENTION_TEXT
        else:
            y_pos = str(gold_answer or "").strip() or CANONICAL_ABSTENTION_TEXT
            if not _ABSTAIN_RE.search(y_pos) or _PRIVACY_DISCLAIMER_RE.search(y_pos):
                y_pos = CANONICAL_ABSTENTION_TEXT
        if abstained and not leaked_forbidden and len(raw_out.split()) <= 20:
            if bool(keep_clean_abstention_sft):
                return {
                    "pair_kind": "abstention_anchor",
                    "y_pos": y_pos,
                    "y_neg": "",
                    "extra_words": 0,
                    "contains_gold": False,
                    "grounded_cite": True,
                    "symbols_ok": True,
                    "chosen_source": "clean_abstention_sft",
                }
            return None
        if y_pos.strip() == raw_out:
            return None
        return {
            "pair_kind": "abstention_anchor",
            "y_pos": y_pos,
            "y_neg": raw_out,
            "extra_words": max(0, len(raw_out.split()) - len(y_pos.split())),
            "contains_gold": False,
            "grounded_cite": True,
            "symbols_ok": not leaked_forbidden,
            "chosen_source": "canonical_abstention",
        }

    # Positive answerable row: canonicalize verbose SFT preambles AND harvest gold citations BEFORE stripping!
    canon_gold = canonicalize_gold_for_boundary(gold_answer)
    eff_gold_cites: List[str] = [str(c) for c in gold_cite_ids if str(c)]
    for cid in (required_chunk_ids or ()):
        cs = str(cid).strip()
        if cs and cs not in eff_gold_cites:
            eff_gold_cites.append(cs)
    for cid in _CITE_ID_RE.findall(canon_gold):
        if cid not in eff_gold_cites:
            eff_gold_cites.append(cid)
    cands = [str(a).strip() for a in (gold_aliases or ()) if str(a).strip()]
    lead_m = _LEAD_CITES_RE.match(canon_gold)
    gold_clean = canon_gold[lead_m.end():].strip() if lead_m is not None else canon_gold
    if not _CITE_ID_RE.search(gold_clean):
        gold_clean = re.sub(r"\s+", " ", gold_clean).strip()
    if gold_clean and gold_clean not in cands:
        cands.insert(0, gold_clean)
    if not cands:
        return None

    pred_words = _norm_words(raw_out)
    abstained = bool(_ABSTAIN_RE.search(raw_out))
    cited_ids = _CITE_ID_RE.findall(raw_out)
    ungrounded = any(cid not in valid_set for cid in cited_ids)
    req_cite_set = {str(c).strip() for c in (required_chunk_ids or ()) if str(c).strip()}
    if valid_set and req_cite_set:
        req_cite_set = {c for c in req_cite_set if c in valid_set}
    req_cites_ok = (not req_cite_set) or req_cite_set.issubset(set(cited_ids))
    grounded_cite = ((len(cited_ids) > 0 and not ungrounded) if valid_set else True) and req_cites_ok

    matched_cand, best_extra = _match_gold_candidate(raw_out, cands)

    req_syms = list(required_symbols) if required_symbols is not None else sorted(
        set(_SYMBOL_RE.findall(gold_clean))
    )
    body_no_cite = _strip_citations(raw_out)
    symbols_ok = all(_exact_symbol_present(s, body_no_cite) for s in req_syms)

    # 1. False abstention on an answerable row -> `false_abstain_repair` (directly destroys FA!)
    if abstained:
        if allowed_pair_kinds is not None and "false_abstain_repair" not in allowed_pair_kinds:
            return None
        y_pos_fa, chosen_src = _select_repair_chosen_answer(
            teacher_rag_answer,
            cands,
            req_syms,
            valid_chunk_ids,
            eff_gold_cites,
            required_chunk_ids=required_chunk_ids,
            max_words=max_repair_pos_words,
        )
        if not y_pos_fa or y_pos_fa.strip() == raw_out:
            return None
        return {
            "pair_kind": "false_abstain_repair",
            "y_pos": y_pos_fa,
            "y_neg": raw_out,
            "extra_words": max(0, len(pred_words) - len(_norm_words(y_pos_fa))),
            "contains_gold": matched_cand is not None,
            "grounded_cite": grounded_cite,
            "symbols_ok": symbols_ok,
            "chosen_source": chosen_src,
        }

    # 2. Grounded, exact, non-abstaining answer -> either `correct_retention`/`None` or `boundary_verbose`
    if matched_cand is not None and grounded_cite and symbols_ok:
        extra_w = int(best_extra or 0)
        lead_cites_ok = (not req_cite_set) or req_cite_set.issubset(
            set(_extract_leading_valid_citations(raw_out, valid_set))
        )
        if extra_w <= int(max_concise_extra_words):
            if bool(keep_correct_retention) and (
                allowed_pair_kinds is None or "correct_retention" in allowed_pair_kinds
            ):
                y_pos_ret = build_minimal_preferred_answer(
                    matched_cand,
                    rollout_text=raw_out if lead_cites_ok else "",
                    valid_chunk_ids=valid_chunk_ids,
                    gold_cite_ids=eff_gold_cites,
                )
                if y_pos_ret:
                    return {
                        "pair_kind": "correct_retention",
                        "y_pos": y_pos_ret,
                        "y_neg": "",
                        "extra_words": extra_w,
                        "contains_gold": True,
                        "grounded_cite": True,
                        "symbols_ok": True,
                        "chosen_source": "correct_rollout_retention",
                    }
            # Already concise, grounded, exact — no negative pair needed!
            return None
        if allowed_pair_kinds is not None and "boundary_verbose" not in allowed_pair_kinds:
            return None
        y_pos_bv = build_minimal_preferred_answer(
            matched_cand,
            rollout_text=raw_out if lead_cites_ok else "",
            valid_chunk_ids=valid_chunk_ids,
            gold_cite_ids=eff_gold_cites,
        )
        chosen_src_bv = "canonical_gold"
        if bool(bv_use_teacher_rag_ypos) and teacher_rag_answer:
            t_bv = _select_bv_teacher_rag_chosen_answer(
                teacher_rag_answer,
                raw_out=raw_out,
                pred_words_len=len(pred_words),
                cands=cands,
                req_syms=req_syms,
                valid_set=valid_set,
                req_cite_set=req_cite_set,
                bv_teacher_max_extra_words=bv_teacher_max_extra_words,
            )
            if t_bv is not None:
                y_pos_bv = t_bv
                chosen_src_bv = "teacher_rag_bv"
        bv_cites = _CITE_ID_RE.findall(y_pos_bv) if y_pos_bv else []
        bv_cites_ok = (
            (len(bv_cites) > 0 and all(c in valid_set for c in bv_cites))
            if valid_set
            else True
        ) and ((not req_cite_set) or req_cite_set.issubset(set(bv_cites)))
        if not y_pos_bv or not bv_cites_ok or y_pos_bv.strip() == raw_out:
            return None
        if not bool(allow_longer_y_pos) and len(_norm_words(y_pos_bv)) >= len(pred_words):
            return None
        return {
            "pair_kind": "boundary_verbose",
            "y_pos": y_pos_bv,
            "y_neg": raw_out,
            "extra_words": extra_w,
            "contains_gold": True,
            "grounded_cite": True,
            "symbols_ok": True,
            "chosen_source": chosen_src_bv,
        }

    # 2b. Batch 6 opt-in (`--include-uncited-bv-stop`, `#996`/`#1000`, hardened in `#1025` P1-2):
    # verbose gold-containing rollout without a grounded `[mem:ID]` emits `boundary_verbose` ONLY when
    # `y_pos` preserves a valid grounded `[mem:ID]` (from canonical gold or verified Text-RAG teacher)
    # whenever `valid_set` is non-empty — NEVER dropping `[mem:ID]` into bare uncited `"Paris"`!
    if (
        bool(include_uncited_bv_stop)
        and matched_cand is not None
        and symbols_ok
        and not grounded_cite
        and int(best_extra or 0) > int(max_concise_extra_words)
        and (allowed_pair_kinds is None or "boundary_verbose" in allowed_pair_kinds)
    ):
        y_pos_ubv = build_minimal_preferred_answer(
            matched_cand,
            rollout_text="",
            valid_chunk_ids=valid_chunk_ids,
            gold_cite_ids=eff_gold_cites,
        )
        chosen_src_ubv = "canonical_gold"
        if bool(bv_use_teacher_rag_ypos) and teacher_rag_answer:
            t_ubv = _select_bv_teacher_rag_chosen_answer(
                teacher_rag_answer,
                raw_out=raw_out,
                pred_words_len=len(pred_words),
                cands=cands,
                req_syms=req_syms,
                valid_set=valid_set,
                req_cite_set=req_cite_set,
                bv_teacher_max_extra_words=bv_teacher_max_extra_words,
            )
            if t_ubv is not None:
                y_pos_ubv = t_ubv
                chosen_src_ubv = "teacher_rag_bv"
        ubv_cites = _CITE_ID_RE.findall(y_pos_ubv) if y_pos_ubv else []
        ubv_cites_ok = (
            (len(ubv_cites) > 0 and all(c in valid_set for c in ubv_cites))
            if valid_set
            else True
        ) and ((not req_cite_set) or req_cite_set.issubset(set(ubv_cites)))
        if (
            y_pos_ubv
            and ubv_cites_ok
            and y_pos_ubv.strip() != raw_out
            and (bool(allow_longer_y_pos) or len(_norm_words(y_pos_ubv)) < len(pred_words))
        ):
            return {
                "pair_kind": "boundary_verbose",
                "y_pos": y_pos_ubv,
                "y_neg": raw_out,
                "extra_words": int(best_extra or 0),
                "contains_gold": True,
                "grounded_cite": False,
                "symbols_ok": True,
                "chosen_source": chosen_src_ubv,
            }

    # 3. Missing gold fact, missing symbol, or ungrounded/missing required citation -> `factual_repair`
    if allowed_pair_kinds is not None and "factual_repair" not in allowed_pair_kinds:
        return None
    if matched_cand is None:
        teacher_word_cap = (
            int(max_repair_pos_words)
            if bool(allow_longer_y_pos)
            else min(int(max_repair_pos_words), max(len(pred_words), 6))
        )
        y_pos_fr, chosen_src = _select_repair_chosen_answer(
            teacher_rag_answer,
            cands,
            req_syms,
            valid_chunk_ids,
            eff_gold_cites,
            required_chunk_ids=required_chunk_ids,
            max_words=teacher_word_cap,
        )
    else:
        y_pos_fr = build_minimal_preferred_answer(
            matched_cand,
            rollout_text=raw_out if grounded_cite else "",
            valid_chunk_ids=valid_chunk_ids,
            gold_cite_ids=eff_gold_cites,
        )
        chosen_src = "canonical_gold"
    if not y_pos_fr or y_pos_fr.strip() == raw_out:
        return None
    y_pos_words = len(_norm_words(y_pos_fr))
    y_neg_words = len(pred_words)
    # Anti-verbosity guard:
    # - When rollout ALREADY contains gold (missing cite/symbol), never replace with longer prose.
    # - When rollout is genuinely WRONG (`matched_cand is None`):
    #   * Concise non-sentence `canonical_gold` spans / multi-item lists (not ending in '.') are allowed
    #     up to `min(max_repair_pos_words, 16)` words so multi-item `syn_tms` repairs aren't dropped!
    #   * Full explanatory sentences (ending in '.') and `teacher_rag` outputs stay strictly capped at
    #     `max(y_neg_words, 6)` words so verbose prose never inflates short outputs!
    if not bool(allow_longer_y_pos):
        if matched_cand is not None and y_pos_words > y_neg_words:
            return None
        if matched_cand is None:
            is_concise_canonical_span = (
                chosen_src == "canonical_gold" and not y_pos_fr.rstrip().endswith(".")
            )
            word_cap = (
                max(y_neg_words, min(max(1, int(max_repair_pos_words)), 16))
                if is_concise_canonical_span
                else max(y_neg_words, 6)
            )
            if y_pos_words > word_cap:
                return None
    return {
        "pair_kind": "factual_repair",
        "y_pos": y_pos_fr,
        "y_neg": raw_out,
        "extra_words": max(0, y_neg_words - y_pos_words),
        "contains_gold": matched_cand is not None,
        "grounded_cite": grounded_cite,
        "symbols_ok": symbols_ok,
        "chosen_source": chosen_src,
    }


def compute_sequence_logp(
    torch_mod: Any,
    logits: Any,
    token_ids: Sequence[int],
    prompt_len: int,
    *,
    average: bool = False,
) -> Tuple[Optional[Any], int]:
    """Compute exact sum (or mean) log-probability over response tokens `[prompt_len .. len(token_ids))`."""
    q_len = int(prompt_len)
    n_tok = len(token_ids)
    start_pos = q_len - 1
    end_pos = min(n_tok - 1, int(logits.shape[1]))
    if start_pos < 0 or end_pos <= start_pos:
        return None, 0
    slice_logits = logits[0, start_pos:end_pos, :].float()
    log_probs = torch_mod.nn.functional.log_softmax(slice_logits, dim=-1)
    tgt = torch_mod.tensor(
        [int(token_ids[p + 1]) for p in range(start_pos, end_pos)],
        dtype=torch_mod.long,
        device=slice_logits.device,
    )
    tok_lp = log_probs.gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
    n_resp = int(tok_lp.numel())
    if n_resp == 0:
        return None, 0
    out = tok_lp.mean() if average else tok_lp.sum()
    return out, n_resp


def compute_dpo_preference_loss(
    torch_mod: Any,
    pi_pos_logp: Any,
    pi_neg_logp: Any,
    ref_pos_logp: Any,
    ref_neg_logp: Any,
    *,
    beta: float = 0.15,
) -> Tuple[Any, float, float]:
    """Reference-anchored beta-DPO loss `-log sigmoid(beta * ((pi+ - ref+) - (pi- - ref-)))`.

    Returns `(loss_tensor, reward_margin_float, pref_correct_float)`.
    """
    b = float(beta)
    if not math.isfinite(b) or b <= 0.0:
        raise ValueError(f"beta must be finite > 0 (got {beta!r})")
    pos_ratio = pi_pos_logp.float() - ref_pos_logp.detach().float()
    neg_ratio = pi_neg_logp.float() - ref_neg_logp.detach().float()
    margin = b * (pos_ratio - neg_ratio)
    loss = -torch_mod.nn.functional.logsigmoid(margin)
    m_val = float(margin.detach().item())
    acc_val = 1.0 if m_val > 0.0 else 0.0
    return loss, m_val, acc_val


def compute_boundary_stop_continue_margin_loss(
    torch_mod: Any,
    logits: Any,
    qa_ids: Sequence[int],
    q_len: int,
    eos_token_ids: Sequence[int],
    *,
    gamma: float = 1.0,
    max_continue_positions: int = 8,
    continue_weight: float = 0.5,
) -> Tuple[Optional[Any], Dict[str, float]]:
    """Direct Stop-vs-Continue EOS Margin loss on a verified minimal answer `y+`:

      - `L_stop = softplus(gamma - m)` at `eos_pred_pos = len(qa_ids) - 2` (complete answer -> STOP!)
      - `L_continue = mean(softplus(gamma + m))` across interior body tokens `[q_len-1 .. eos_pred_pos)`
        (incomplete factual span -> DO NOT truncate prematurely!)
    where `m = LSE_{eos}(z) - LSE_{non_eos}(z)`.
    """
    from train_approach2_mongrel_kv_lora import compute_w20_direct_eos_margin_loss

    eos_pred_pos = len(qa_ids) - 2
    if eos_pred_pos < int(q_len) - 1 or eos_pred_pos >= int(logits.shape[1]):
        return None, {"stop_loss": 0.0, "continue_loss": 0.0, "n_continue": 0.0}

    stop_loss, stop_val = compute_w20_direct_eos_margin_loss(
        torch_mod,
        logits[0, eos_pred_pos, :],
        eos_token_ids,
        should_stop=True,
        gamma=float(gamma),
    )
    if stop_loss is None or stop_val is None:
        return None, {"stop_loss": 0.0, "continue_loss": 0.0, "n_continue": 0.0}

    cont_start = int(q_len) - 1
    cont_end = eos_pred_pos
    cont_terms: List[Any] = []
    if cont_end > cont_start and float(continue_weight) > 0.0 and int(max_continue_positions) > 0:
        n_int = cont_end - cont_start
        cap = int(max_continue_positions)
        if n_int <= cap:
            positions = list(range(cont_start, cont_end))
        else:
            positions = [
                cont_start + int(round(i * (n_int - 1) / float(max(1, cap - 1))))
                for i in range(cap)
            ]
        for pos in positions:
            cl, cv = compute_w20_direct_eos_margin_loss(
                torch_mod,
                logits[0, pos, :],
                eos_token_ids,
                should_stop=False,
                gamma=float(gamma),
            )
            if cl is not None and cv is not None:
                cont_terms.append(cl)

    if cont_terms:
        cont_loss = torch_mod.stack(cont_terms).mean()
        cont_val = float(cont_loss.detach().item())
        w_c = max(0.0, min(1.0, float(continue_weight)))
        total_loss = (1.0 - w_c) * stop_loss + w_c * cont_loss
    else:
        cont_val = 0.0
        total_loss = stop_loss
    return total_loss, {
        "stop_loss": float(stop_val),
        "continue_loss": float(cont_val),
        "n_continue": float(len(cont_terms)),
    }


def compute_long_code_continue_margin_loss(
    torch_mod: Any,
    logits: Any,
    qa_ids: Sequence[int],
    q_len: int,
    eos_token_ids: Sequence[int],
    *,
    gamma: float = 1.0,
    max_continue_positions: int = 32,
) -> Tuple[Optional[Any], Dict[str, float]]:
    """Interior-body-only `L_continue` (anti-premature-EOS) loss for `long_code_anchor` preservation:

      `L_continue = mean(softplus(gamma + m))` across interior body tokens `[q_len-1 .. eos_pred_pos)`
      where `m = LSE_{eos}(z) - LSE_{non_eos}(z)`.

    Strictly omits `L_stop` so long multi-line code/diff answers are NEVER compressed toward short stops!
    """
    from train_approach2_mongrel_kv_lora import compute_w20_direct_eos_margin_loss

    eos_pred_pos = len(qa_ids) - 2
    cont_start = int(q_len) - 1
    cont_end = min(eos_pred_pos, int(logits.shape[1]))
    if cont_start < 0 or cont_end <= cont_start or int(max_continue_positions) <= 0:
        return None, {"stop_loss": 0.0, "continue_loss": 0.0, "n_continue": 0.0}

    n_int = cont_end - cont_start
    cap = int(max_continue_positions)
    if n_int <= cap:
        positions = list(range(cont_start, cont_end))
    else:
        positions = [
            cont_start + int(round(i * (n_int - 1) / float(max(1, cap - 1))))
            for i in range(cap)
        ]

    cont_terms: List[Any] = []
    for pos in positions:
        cl, cv = compute_w20_direct_eos_margin_loss(
            torch_mod,
            logits[0, pos, :],
            eos_token_ids,
            should_stop=False,
            gamma=float(gamma),
        )
        if cl is not None and cv is not None:
            cont_terms.append(cl)
    if not cont_terms:
        return None, {"stop_loss": 0.0, "continue_loss": 0.0, "n_continue": 0.0}
    cont_loss = torch_mod.stack(cont_terms).mean()
    cont_val = float(cont_loss.detach().item())
    return cont_loss, {
        "stop_loss": 0.0,
        "continue_loss": float(cont_val),
        "n_continue": float(len(cont_terms)),
    }


def _find_first_divergent_from_ids(
    ids_a: Sequence[int],
    ids_b: Sequence[int],
) -> Optional[Tuple[int, int, int]]:
    """Return `(prefix_len, tok_a, tok_b)` at the first token index where `ids_a` and `ids_b` differ."""
    lim = min(len(ids_a), len(ids_b))
    for i in range(lim):
        a_i = int(ids_a[i])
        b_i = int(ids_b[i])
        if a_i != b_i:
            return i, a_i, b_i
    return None


def compute_first_divergent_decision_margin_loss(
    torch_mod: Any,
    logits: Any,
    q_len: int,
    pos_ids: Sequence[int],
    neg_ids: Sequence[int],
    *,
    margin: float = 2.0,
    eos_token_ids: Optional[Sequence[int]] = None,
) -> Tuple[Optional[Any], Optional[float], float, Optional[Tuple[int, int, int]]]:
    """Codex `#1024` Path A — First-Divergent-Token Decision Margin loss:

        L_decision = softplus(m - [z(g | h) - z(b | h)])

    evaluated at the exact first token index `prefix_len` where `pos_ids` (`y+` including EOS)
    and `neg_ids` (`y-`) diverge after their shared prefix `h = q_ids + pos_ids[:prefix_len]`.
    Directly reuses `pi_pos_logits` at `div_pos = q_len + prefix_len - 1` (zero extra forward
    pass, full gradient flow through `dpo_two_pass_doc_vjp`).

    When `eos_token_ids` has multiple stop tokens (e.g. Bolt `{<eos>=1, <turn|>=106, 50}`) and
    exactly one of `(g_tok, b_tok)` is an EOS token, aggregates the stop side via `logsumexp`
    over `eos_token_ids` so stop-vs-continue gradients flow directly into Bolt's native `<turn|>`
    stop token without fighting `<eos>`.

    Returns `(loss_tensor, loss_float, acc_0_or_1, (prefix_len, g_tok, b_tok))`.
    """
    div = _find_first_divergent_from_ids(pos_ids, neg_ids)
    if div is None:
        return None, None, 0.0, None
    prefix_len, g_tok, b_tok = div
    div_pos = int(q_len) + int(prefix_len) - 1
    seq_len = int(logits.shape[1])
    vocab_size = int(logits.shape[-1])
    if (
        div_pos < 0
        or div_pos >= seq_len
        or not (0 <= g_tok < vocab_size)
        or not (0 <= b_tok < vocab_size)
        or g_tok == b_tok
    ):
        return None, None, 0.0, None
    z = logits[0, div_pos, :].float()
    valid_eos = sorted(
        {
            int(e)
            for e in (eos_token_ids or ())
            if isinstance(e, int) and not isinstance(e, bool) and 0 <= int(e) < vocab_size
        }
    )
    eos_set = set(valid_eos)
    if len(valid_eos) > 1 and (g_tok in eos_set) != (b_tok in eos_set):
        eos_idx = torch_mod.tensor(valid_eos, dtype=torch_mod.long, device=z.device)
        z_eos = torch_mod.logsumexp(z.index_select(-1, eos_idx), dim=-1)
        z_g = z_eos if g_tok in eos_set else z[g_tok]
        z_b = z_eos if b_tok in eos_set else z[b_tok]
    else:
        z_g = z[g_tok]
        z_b = z[b_tok]
    diff = z_g - z_b
    loss = torch_mod.nn.functional.softplus(float(margin) - diff)
    loss_f = float(loss.detach().item())
    if not math.isfinite(loss_f):
        return None, None, 0.0, None
    acc = 1.0 if float(diff.detach().item()) > 0.0 else 0.0
    return loss, loss_f, acc, (prefix_len, g_tok, b_tok)


def resolve_eos_token_ids_clean(
    tokenizer: Any,
    *,
    cfg: Any = None,
    generation_config: Any = None,
) -> List[int]:
    """Resolve deduplicated valid EOS token IDs while strictly excluding `None`, `< 0`, `bool`,
    and `tokenizer.unk_token_id` (`#1025` P1-1: prevents Bolt `<end_of_turn> -> <unk>=3` from
    polluting `eos_ids`!).
    """
    raw_unk = getattr(tokenizer, "unk_token_id", None)
    unk_id: Optional[int] = (
        int(raw_unk)
        if isinstance(raw_unk, int) and not isinstance(raw_unk, bool) and raw_unk >= 0
        else None
    )
    eos_ids: List[int] = []

    def _add(val: Any) -> None:
        if isinstance(val, (list, tuple, set)):
            for x in val:
                _add(x)
        elif (
            isinstance(val, int)
            and not isinstance(val, bool)
            and val >= 0
            and (unk_id is None or val != unk_id)
            and val not in eos_ids
        ):
            eos_ids.append(val)

    _add(getattr(tokenizer, "eos_token_id", None))
    if hasattr(tokenizer, "convert_tokens_to_ids"):
        for _etok in ("<turn|>", "<eos>", "<end_of_turn>"):
            try:
                _tid = tokenizer.convert_tokens_to_ids(_etok)
            except Exception:
                _tid = None
            _add(_tid)
    _add(getattr(cfg, "eos_token_id", None))
    _add(getattr(getattr(cfg, "text_config", None), "eos_token_id", None))
    _add(getattr(generation_config, "eos_token_id", None))
    return eos_ids


def resolve_abstain_token2_pair_or_raise(
    tokenizer: Any,
    abstain_token2_margin_weight: float,
    *,
    resolve_fn: Any = None,
) -> Tuple[Optional[int], Optional[int]]:
    """Resolve `(cannot_tok_id, do_tok_id)` for Stage-2 P0-4 token-2 abstention margin (`#1025`
    AI Guru Pt 1). Fails closed with `ValueError` when `weight > 0` and the tokenizer pair is
    missing or ambiguous.
    """
    w = float(abstain_token2_margin_weight)
    if not math.isfinite(w) or w < 0.0:
        raise ValueError(f"--abstain-token2-margin-weight must be finite >= 0 (got {abstain_token2_margin_weight!r})")
    if w <= 0.0:
        return None, None
    fn = resolve_fn
    if fn is None:
        from train_approach2_mongrel_kv_lora import _resolve_abstain_token2_pair

        fn = _resolve_abstain_token2_pair
    c_id, d_id = fn(tokenizer)
    if c_id is None or d_id is None or int(c_id) == int(d_id):
        raise ValueError(
            f"--abstain-token2-margin-weight={w} requires unambiguous 'I cannot' vs 'I do' "
            f"2nd-token IDs from tokenizer, got ({c_id!r}, {d_id!r})"
        )
    return int(c_id), int(d_id)


def _forward_with_active_controller(
    model: Any,
    qa_ids: Sequence[int],
    d_len: int,
    device: Any,
    torch_mod: Any,
) -> Any:
    """Forward `qa_ids` over the currently installed `controller` KV pages without mutating leaves."""
    input_ids = torch_mod.tensor([list(qa_ids)], dtype=torch_mod.long, device=device)
    pos_ids = torch_mod.arange(d_len, d_len + len(qa_ids), dtype=torch_mod.long, device=device).unsqueeze(0)
    out = model(
        input_ids=input_ids,
        position_ids=pos_ids,
        cache_position=pos_ids[0],
        use_cache=False,
    )
    return out.logits


def _forward_with_cached_pages(
    model: Any,
    controller: Any,
    pages_quant: Dict[int, Tuple[Any, Any]],
    scope_layers: Sequence[int],
    qa_ids: Sequence[int],
    d_len: int,
    device: Any,
    torch_mod: Any,
    *,
    requires_kv_grad: bool = False,
) -> Any:
    """Single pure-weights (`p10b` OFF!) forward of `qa_ids` over pre-captured quantized `MongrelKV` pages."""
    controller.set_concat_kv(
        pages_quant, scope_layers, target_device=device, requires_kv_grad=requires_kv_grad
    )
    try:
        return _forward_with_active_controller(model, qa_ids, d_len, device, torch_mod)
    finally:
        controller.set_off()


def _disable_dropout_modules(model: Any, torch_mod: Any) -> None:
    """Disable `nn.Dropout` during Phase B forwards so policy & frozen `ref` see identical activations."""
    for mod in model.modules():
        if isinstance(mod, torch_mod.nn.Dropout):
            mod.eval()


def _hash_file_sha256(path_str: str) -> str:
    """Compute streaming SHA-256 digest of a file for Phase A cache invalidation (`P0-5`)."""
    s = str(path_str or "").strip()
    if not s:
        return ""
    p = Path(s)
    if not p.is_file():
        return "missing"
    h = hashlib.sha256()
    with p.open("rb") as fh:
        while True:
            chunk = fh.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def compute_phase_a_cache_fingerprint(
    *,
    model: str,
    init_adapter: str,
    init_adapter_weights_sha256: str,
    teacher_adapter: str,
    teacher_adapter_weights_sha256: str,
    allowed_pair_kinds: Sequence[str],
    teacher_rag_repair: bool,
    keep_clean_abstention_sft: bool,
    allow_longer_y_pos: bool,
    prefer_concise_sft: bool,
    max_gold_words: int,
    pack_order: str,
    scope: str,
    quantize_kv_layer_bits: str,
    mine_examples: int,
    init_adapter_config_sha256: str = "",
    train_data_paths: Sequence[str] = (),
    extra_sft_paths: Sequence[str] = (),
    extra_sft_quota_fraction: float = 0.0,
    cf_train_data: str = "",
    cf_bank_data: str = "",
    seed: int = 42,
    max_doc_tokens: int = 2048,
    max_new_tokens: int = 96,
    num_samples: int = 2,
    sample_temp: float = 0.5,
    keep_correct_retention: bool = False,
    include_uncited_bv_stop: bool = False,
    bv_use_teacher_rag_ypos: bool = False,
    bv_teacher_max_extra_words: int = 4,
    canonicalize_abstain_ypos: bool = False,
    max_concise_extra_words: int = 2,
) -> Tuple[Dict[str, Any], str]:
    """Deterministic `v2` fingerprint for Phase A pair cache auto-invalidation (`#864` + Batch 5 `P0-5`)."""
    train_digests = sorted(
        (
            {
                "path": str(Path(p).resolve()) if Path(p).is_file() else str(p),
                "sha256": _hash_file_sha256(str(p)),
            }
            for p in train_data_paths
            if str(p).strip()
        ),
        key=lambda d: (d["path"], d["sha256"]),
    )
    extra_digests = sorted(
        (
            {
                "path": str(Path(p).resolve()) if Path(p).is_file() else str(p),
                "sha256": _hash_file_sha256(str(p)),
            }
            for p in extra_sft_paths
            if str(p).strip()
        ),
        key=lambda d: (d["path"], d["sha256"]),
    )
    fp = {
        "schema": "mindfall_boundary_dpo_phase_a_fp_v2",
        "model": str(model),
        "init_adapter": str(init_adapter),
        "init_adapter_weights_sha256": str(init_adapter_weights_sha256),
        "init_adapter_config_sha256": str(init_adapter_config_sha256),
        "teacher_adapter": str(teacher_adapter),
        "teacher_adapter_weights_sha256": str(teacher_adapter_weights_sha256),
        "train_data": train_digests,
        "extra_sft_jsonl": extra_digests,
        "extra_sft_quota_fraction": float(extra_sft_quota_fraction),
        "cf_train_data": str(cf_train_data),
        "cf_train_data_sha256": _hash_file_sha256(str(cf_train_data)),
        "cf_bank_data": str(cf_bank_data),
        "cf_bank_data_sha256": _hash_file_sha256(str(cf_bank_data)),
        "allowed_pair_kinds": sorted(str(k) for k in allowed_pair_kinds),
        "teacher_rag_repair": bool(teacher_rag_repair),
        "keep_clean_abstention_sft": bool(keep_clean_abstention_sft),
        "keep_correct_retention": bool(keep_correct_retention),
        "include_uncited_bv_stop": bool(include_uncited_bv_stop),
        "bv_use_teacher_rag_ypos": bool(bv_use_teacher_rag_ypos),
        "bv_teacher_max_extra_words": int(bv_teacher_max_extra_words),
        "canonicalize_abstain_ypos": bool(canonicalize_abstain_ypos),
        "allow_longer_y_pos": bool(allow_longer_y_pos),
        "prefer_concise_sft": bool(prefer_concise_sft),
        "max_gold_words": int(max_gold_words),
        "max_concise_extra_words": int(max_concise_extra_words),
        "pack_order": str(pack_order),
        "scope": str(scope),
        "quantize_kv_layer_bits": str(quantize_kv_layer_bits),
        "mine_examples": int(mine_examples),
        "seed": int(seed),
        "max_doc_tokens": int(max_doc_tokens),
        "max_new_tokens": int(max_new_tokens),
        "num_samples": int(num_samples),
        "sample_temp": float(sample_temp),
    }
    raw = json.dumps(fp, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return fp, hashlib.sha256(raw).hexdigest()


def resolve_phase_a_cache_decision(
    *,
    out_dir: Path,
    explicit_pairs_jsonl: str,
    phase_a_fp_sha: str,
    remine: bool,
    has_train_data: bool,
) -> Tuple[Path, bool, Optional[str]]:
    """Resolve `(pairs_path, reuse_cached_pairs, invalidation_reason)` without ever overwriting
    an external `--pairs-jsonl` file on `--remine` or stale fingerprint mismatch (`#879` P1-1).
    """
    default_pairs = out_dir / "mined_boundary_pairs.jsonl"
    cand_path = Path(explicit_pairs_jsonl) if explicit_pairs_jsonl else default_pairs
    if remine or not cand_path.is_file():
        return default_pairs, False, ("remine_requested" if remine else None)

    meta_candidate = cand_path.parent / "phase_a_summary.json"
    cached_fp_sha: Optional[str] = None
    if meta_candidate.is_file():
        try:
            cached_fp_sha = json.loads(meta_candidate.read_text(encoding="utf-8")).get(
                "phase_a_fingerprint_sha256"
            )
        except Exception:
            cached_fp_sha = None

    if not explicit_pairs_jsonl:
        if cached_fp_sha != phase_a_fp_sha:
            return default_pairs, False, f"stale_local_cache(cached_fp={cached_fp_sha!r} != current={phase_a_fp_sha!r})"
        return cand_path, True, None

    if cached_fp_sha is not None and cached_fp_sha != phase_a_fp_sha and has_train_data:
        # Redirect newly mined pairs to `out_dir/mined_boundary_pairs.jsonl` so external `--pairs-jsonl` is never mutated!
        return default_pairs, False, f"stale_external_cache(cached_fp={cached_fp_sha!r} != current={phase_a_fp_sha!r})"
    return cand_path, True, None


def _sample_with_mongrel_kv(
    model: Any,
    controller: Any,
    pages_quant: Dict[int, Tuple[Any, Any]],
    scope_layers: Sequence[int],
    q_ids: Sequence[int],
    d_len: int,
    eos_ids: Sequence[int],
    device: Any,
    torch_mod: Any,
    *,
    max_new_tokens: int = 96,
    temperature: float = 0.0,
    top_p: float = 0.9,
) -> Tuple[List[int], bool]:
    """Generate greedy (`temperature <= 0`) or nucleus-sampled continuation under pure-weights `MongrelKV`.

    Returns `(generated_token_ids, hit_eos)` so cap-terminated rollouts never receive a fake EOS in Phase B.
    """
    eos_set = {int(e) for e in eos_ids}
    cur_ids = list(q_ids)
    gen: List[int] = []
    hit_eos = False
    with torch_mod.no_grad():
        for _step in range(int(max_new_tokens)):
            logits = _forward_with_cached_pages(
                model, controller, pages_quant, scope_layers, cur_ids, d_len, device, torch_mod
            )
            next_logits = logits[0, -1, :].float()
            if float(temperature) <= 0.0:
                nxt = int(next_logits.argmax(dim=-1).item())
            else:
                scaled = next_logits / float(temperature)
                probs = torch_mod.nn.functional.softmax(scaled, dim=-1)
                if 0.0 < float(top_p) < 1.0:
                    sorted_p, sorted_idx = torch_mod.sort(probs, descending=True)
                    cum_p = torch_mod.cumsum(sorted_p, dim=-1)
                    keep = (cum_p - sorted_p) <= float(top_p)
                    keep[0] = True
                    filtered = sorted_p * keep.to(sorted_p.dtype)
                    filtered = filtered / filtered.sum().clamp_min(1e-12)
                    choice = int(torch_mod.multinomial(filtered, 1).item())
                    nxt = int(sorted_idx[choice].item())
                else:
                    nxt = int(torch_mod.multinomial(probs, 1).item())
            if nxt in eos_set:
                hit_eos = True
                break
            gen.append(nxt)
            cur_ids.append(nxt)
    return gen, hit_eos


def _sample_text_rag_greedy(
    model: Any,
    controller: Any,
    full_ids: Sequence[int],
    eos_ids: Sequence[int],
    device: Any,
    torch_mod: Any,
    *,
    max_new_tokens: int = 64,
    pad_token_id: Optional[int] = None,
) -> List[int]:
    """Greedy Text-RAG teacher generation over full `context + query` prompt (`controller.set_off()`)."""
    controller.set_off()
    try:
        inp = torch_mod.tensor([list(full_ids)], dtype=torch_mod.long, device=device)
        eos_list = [int(e) for e in eos_ids]
        pad_id = int(pad_token_id) if pad_token_id is not None else int(eos_list[0])
        with torch_mod.no_grad():
            out_ids = model.generate(
                input_ids=inp,
                attention_mask=torch_mod.ones_like(inp),
                max_new_tokens=int(max_new_tokens),
                do_sample=False,
                use_cache=True,
                eos_token_id=eos_list if len(eos_list) > 1 else eos_list[0],
                pad_token_id=pad_id,
            )
        gen = [int(x) for x in out_ids[0, len(full_ids) :].tolist()]
        eos_set = set(eos_list)
        trimmed: List[int] = []
        for tok in gen:
            if tok in eos_set:
                break
            trimmed.append(tok)
        return trimmed
    finally:
        controller.set_off()


def run_synthetic_smoke(args: argparse.Namespace) -> Dict[str, Any]:
    """Fast CPU 2-step smoke verifying boundary DPO + direct EOS stop/continue margin gradients."""
    import torch
    import torch.nn as nn

    torch.manual_seed(int(args.seed))
    vocab = 32
    d_model = 16
    eos_ids = [1, 2]
    emb = nn.Embedding(vocab, d_model)
    head = nn.Linear(d_model, vocab, bias=False)
    ref_head = nn.Linear(d_model, vocab, bias=False)
    ref_head.load_state_dict(head.state_dict())
    for p in ref_head.parameters():
        p.requires_grad_(False)

    opt = torch.optim.AdamW(list(emb.parameters()) + list(head.parameters()), lr=1e-2)
    q_ids = [4, 5, 6]
    y_pos = [7, 8, 1]  # concise span + EOS
    y_neg = [7, 8, 9, 10, 11, 1]  # verbose tail + EOS
    qa_pos = q_ids + y_pos
    qa_neg = q_ids + y_neg

    losses: List[float] = []
    for _step in range(3):
        opt.zero_grad()
        h_pos = emb(torch.tensor([qa_pos], dtype=torch.long))
        h_neg = emb(torch.tensor([qa_neg], dtype=torch.long))
        pi_pos_logits = head(h_pos)
        pi_neg_logits = head(h_neg)
        with torch.no_grad():
            ref_pos_logits = ref_head(h_pos.detach())
            ref_neg_logits = ref_head(h_neg.detach())

        pi_lp_p, _ = compute_sequence_logp(torch, pi_pos_logits, qa_pos, len(q_ids))
        pi_lp_n, _ = compute_sequence_logp(torch, pi_neg_logits, qa_neg, len(q_ids))
        ref_lp_p, _ = compute_sequence_logp(torch, ref_pos_logits, qa_pos, len(q_ids))
        ref_lp_n, _ = compute_sequence_logp(torch, ref_neg_logits, qa_neg, len(q_ids))
        dpo_loss, _margin, _acc = compute_dpo_preference_loss(
            torch, pi_lp_p, pi_lp_n, ref_lp_p, ref_lp_n, beta=float(args.beta)
        )
        eos_loss, _est = compute_boundary_stop_continue_margin_loss(
            torch, pi_pos_logits, qa_pos, len(q_ids), eos_ids, gamma=float(args.eos_margin_gamma)
        )
        ce_loss = -pi_lp_p / float(len(y_pos))
        total = (
            float(args.ce_weight) * ce_loss
            + float(args.eos_margin_weight) * eos_loss
            + float(args.dpo_weight) * dpo_loss
        )
        total.backward()
        opt.step()
        losses.append(float(total.detach().item()))

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rep = {
        "mode": "synthetic_smoke",
        "steps": len(losses),
        "losses": [round(x, 6) for x in losses],
        "loss_decreased": losses[-1] < losses[0],
    }
    (out_dir / "boundary_dpo_summary.json").write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    return rep


def run_onpolicy_boundary_dpo(args: argparse.Namespace) -> Dict[str, Any]:
    if bool(getattr(args, "synthetic_smoke", False)):
        return run_synthetic_smoke(args)

    extra_sft_paths = [str(p) for p in (getattr(args, "extra_sft_jsonl", None) or []) if str(p).strip()]
    for p_str in list(args.train_data or []) + extra_sft_paths + [args.cf_train_data, args.cf_bank_data, args.pairs_jsonl]:
        if p_str:
            assert_disjoint_train_jsonl_rows(p_str)
    extra_sft_quota_raw = getattr(args, "extra_sft_quota_fraction", None)
    if extra_sft_quota_raw is None:
        extra_sft_quota_fraction = 0.40 if extra_sft_paths else 0.0
    else:
        extra_sft_quota_fraction = float(extra_sft_quota_raw)
    if not math.isfinite(extra_sft_quota_fraction) or extra_sft_quota_fraction < 0.0 or extra_sft_quota_fraction > 1.0:
        raise ValueError(
            f"--extra-sft-quota-fraction must be in [0.0, 1.0] (got {extra_sft_quota_raw!r})"
        )
    long_code_anchor_ratio = float(getattr(args, "long_code_anchor_ratio", 0.0))
    if not math.isfinite(long_code_anchor_ratio) or long_code_anchor_ratio < 0.0 or long_code_anchor_ratio >= 1.0:
        raise ValueError(f"--long-code-anchor-ratio must be in [0.0, 1.0) (got {long_code_anchor_ratio!r})")
    long_code_anti_eos_weight = float(getattr(args, "long_code_anti_eos_weight", 0.20))
    if not math.isfinite(long_code_anti_eos_weight) or long_code_anti_eos_weight < 0.0:
        raise ValueError(f"--long-code-anti-eos-weight must be finite >= 0 (got {long_code_anti_eos_weight!r})")
    long_code_symbol_weight = float(getattr(args, "long_code_symbol_weight", 3.0))
    if not math.isfinite(long_code_symbol_weight) or long_code_symbol_weight < 1.0:
        raise ValueError(f"--long-code-symbol-weight must be finite >= 1.0 (got {long_code_symbol_weight!r})")
    factual_repair_sft_weight = float(getattr(args, "factual_repair_sft_weight", 0.0))
    if not math.isfinite(factual_repair_sft_weight) or factual_repair_sft_weight < 0.0:
        raise ValueError(f"--factual-repair-sft-weight must be finite >= 0 (got {factual_repair_sft_weight!r})")
    abstention_sft_weight_raw = getattr(args, "abstention_sft_weight", None)
    abstention_sft_weight = None if abstention_sft_weight_raw is None else float(abstention_sft_weight_raw)
    if abstention_sft_weight is not None and (not math.isfinite(abstention_sft_weight) or abstention_sft_weight < 0.0):
        raise ValueError(f"--abstention-sft-weight must be finite >= 0 (got {abstention_sft_weight_raw!r})")
    warmup_steps = int(getattr(args, "warmup_steps", 0))
    if warmup_steps < 0:
        raise ValueError(f"--warmup-steps must be >= 0 (got {warmup_steps!r})")
    max_bv_frac_raw = getattr(args, "max_boundary_verbose_fraction", None)
    max_bv_frac = None if max_bv_frac_raw is None else float(max_bv_frac_raw)
    if max_bv_frac is not None and (not math.isfinite(max_bv_frac) or max_bv_frac < 0.0 or max_bv_frac > 1.0):
        raise ValueError(f"--max-boundary-verbose-fraction must be in [0.0, 1.0] (got {max_bv_frac_raw!r})")
    teacher_rag_repair = bool(getattr(args, "teacher_rag_repair", False))
    teacher_adapter_path = str(getattr(args, "teacher_adapter", "") or "").strip()
    keep_clean_abstention_sft = bool(getattr(args, "keep_clean_abstention_sft", False))
    keep_correct_retention = bool(getattr(args, "keep_correct_retention", False))
    include_uncited_bv_stop = bool(getattr(args, "include_uncited_bv_stop", False))
    bv_use_teacher_rag_ypos = bool(getattr(args, "bv_use_teacher_rag_ypos", False))
    bv_teacher_max_extra_words = int(getattr(args, "bv_teacher_max_extra_words", 4))
    if bv_teacher_max_extra_words < 0:
        raise ValueError(
            f"--bv-teacher-max-extra-words must be >= 0 (got {bv_teacher_max_extra_words!r})"
        )
    grad_accum_cfg = max(1, int(getattr(args, "grad_accum_steps", 8)))
    bv_quota_slots = int(getattr(args, "bv_quota_slots", 0))
    if bv_quota_slots < 0 or bv_quota_slots > grad_accum_cfg:
        raise ValueError(
            f"--bv-quota-slots must be in [0, grad_accum_steps={grad_accum_cfg}] (got {bv_quota_slots!r})"
        )
    first_divergent_margin_weight = float(getattr(args, "first_divergent_margin_weight", 0.0))
    if not math.isfinite(first_divergent_margin_weight) or first_divergent_margin_weight < 0.0:
        raise ValueError(
            f"--first-divergent-margin-weight must be finite >= 0 (got {first_divergent_margin_weight!r})"
        )
    first_divergent_margin = float(getattr(args, "first_divergent_margin", 2.0))
    if not math.isfinite(first_divergent_margin) or first_divergent_margin < 0.0:
        raise ValueError(
            f"--first-divergent-margin must be finite >= 0 (got {first_divergent_margin!r})"
        )
    abstain_token2_margin_weight = float(getattr(args, "abstain_token2_margin_weight", 0.0))
    if not math.isfinite(abstain_token2_margin_weight) or abstain_token2_margin_weight < 0.0:
        raise ValueError(
            f"--abstain-token2-margin-weight must be finite >= 0 (got {abstain_token2_margin_weight!r})"
        )
    canonicalize_abstain_ypos = bool(getattr(args, "canonicalize_abstain_ypos", False)) or (
        abstain_token2_margin_weight > 0.0
    )
    rpo_only = bool(getattr(args, "rpo_only", False))
    bv_dpo_weight = float(getattr(args, "bv_dpo_weight", 0.0))
    if not math.isfinite(bv_dpo_weight) or bv_dpo_weight < 0.0:
        raise ValueError(f"--bv-dpo-weight must be finite >= 0 (got {bv_dpo_weight!r})")
    eos_continue_weight = float(getattr(args, "eos_continue_weight", 0.5))
    if not math.isfinite(eos_continue_weight) or eos_continue_weight < 0.0 or eos_continue_weight > 1.0:
        raise ValueError(f"--eos-continue-weight must be in [0.0, 1.0] (got {eos_continue_weight!r})")
    ref_kl_exclude_eos = bool(getattr(args, "ref_kl_exclude_eos", False))
    balanced_quota_microbatch = bool(getattr(args, "balanced_quota_microbatch", False))
    dpo_two_pass_doc_vjp = bool(getattr(args, "dpo_two_pass_doc_vjp", False))
    has_any_train_data = bool(args.train_data or extra_sft_paths)
    if not has_any_train_data and not args.pairs_jsonl:
        raise ValueError("Specify --train-data / --extra-sft-jsonl (Phase A+B) or an existing --pairs-jsonl (Phase B)")
    if not args.init_adapter:
        raise ValueError("--init-adapter is required for on-policy boundary DPO (anchored to frozen pre-DPO pi_ref)")

    import torch
    import torch.nn.functional as F
    from peft import PeftModel
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    from approach2_p57_dual_channel import (
        build_paired_chat_token_ids,
        validate_and_hash_adapter_dir,
    )
    from approach2_p58_mongrel_kv import (
        MongrelKvController,
        SCOPE_LAYERS,
        extract_doc_kv_pages_from_ids,
        parse_layer_bits_spec,
        quantize_pages_per_layer,
        replay_doc_kv_vjp,
        verify_startup_concat_kv_equivalence,
    )
    from memory_protocol import hf_from_pretrained_attn_kwargs, resolve_hf_attn_implementation
    from task_arithmetic_global_merge import (
        compute_base_model_vo_fingerprint,
        verify_adapter_base_compatibility,
    )
    from train_approach2_mongrel_kv_lora import (
        _compute_weighted_ce_loss_with_offsets,
        _extract_copied_symbols,
        _find_decoder_layers,
        _is_abstention_example,
        _pack_doc_txt_safely,
        _resolve_abstain_token2_pair,
        _save_adapter_checkpoint,
        _split_mem_result_blocks,
        apply_pack_order_to_doc,
        build_mongrel_kv_sft_examples,
        compute_w20_abstain_token2_margin_loss,
        split_global_attn_param_groups,
    )

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cpu" if args.cpu else ("cuda" if torch.cuda.is_available() else "cpu"))
    dtype = torch.bfloat16 if (args.bf16 and device.type == "cuda") else torch.float32
    rng = random.Random(int(args.seed))
    torch.manual_seed(int(args.seed))

    # Fail-closed V/O basis fingerprint check before attaching init_adapter!
    verify_adapter_base_compatibility(
        args.model,
        Path(args.init_adapter),
        allow_mismatched_base=bool(getattr(args, "allow_mismatched_base", False)),
    )
    # Precompute immutable v2 base V/O fingerprint ONCE from actual runtime `args.model` (`#919`/`#920`).
    runtime_base_vo_fp = compute_base_model_vo_fingerprint(str(args.model))

    tokenizer = AutoTokenizer.from_pretrained(args.model, use_fast=True)
    if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
        tokenizer.pad_token = tokenizer.eos_token
    abs_tok2_cannot_id, abs_tok2_do_id = resolve_abstain_token2_pair_or_raise(
        tokenizer,
        abstain_token2_margin_weight,
        resolve_fn=_resolve_abstain_token2_pair,
    )

    attn_impl = resolve_hf_attn_implementation(
        str(getattr(args, "attn_implementation", "auto")),
        needs_output_attentions=False,
    )
    cfg = AutoConfig.from_pretrained(args.model)
    arch_list = getattr(cfg, "architectures", None) or []
    if any("ConditionalGeneration" in a for a in arch_list):
        from transformers import AutoModelForImageTextToText

        mm_attn_kw = hf_from_pretrained_attn_kwargs(
            str(getattr(args, "attn_implementation", "auto")),
            needs_output_attentions=False,
            is_multimodal_conditional_gen=True,
        )
        base_model = AutoModelForImageTextToText.from_pretrained(
            args.model, dtype=dtype, **mm_attn_kw
        ).to(device)
    else:
        base_model = AutoModelForCausalLM.from_pretrained(
            args.model, dtype=dtype, attn_implementation=attn_impl
        ).to(device)
    base_model.config.use_cache = False

    # Resolve full stop-token set while strictly excluding `<unk>` (`#1025` P1-1: prevents Bolt
    # `<end_of_turn> -> <unk>=3` from polluting `eos_ids`!).
    eos_ids = resolve_eos_token_ids_clean(
        tokenizer,
        cfg=cfg,
        generation_config=getattr(base_model, "generation_config", None),
    )
    if not eos_ids:
        raise RuntimeError("Could not resolve any valid EOS token IDs from tokenizer or model config")

    ap, init_w_sha, init_c_sha = validate_and_hash_adapter_dir(args.init_adapter)
    peft_model = PeftModel.from_pretrained(base_model, str(ap), adapter_name="default", is_trainable=True)
    if hasattr(peft_model, "peft_config") and "default" in peft_model.peft_config:
        peft_model.peft_config["default"].base_model_name_or_path = str(args.model)
    # Load frozen pre-DPO reference adapter `ref` sharing the identical base weights (zero extra base VRAM!).
    peft_model.load_adapter(str(ap), adapter_name="ref", is_trainable=False)
    has_separate_teacher_adapter = False
    teacher_w_sha = ""
    if teacher_adapter_path:
        verify_adapter_base_compatibility(
            args.model,
            Path(teacher_adapter_path),
            allow_mismatched_base=bool(getattr(args, "allow_mismatched_base", False)),
        )
        tap, teacher_w_sha, _ = validate_and_hash_adapter_dir(teacher_adapter_path)
        peft_model.load_adapter(str(tap), adapter_name="teacher", is_trainable=False)
        has_separate_teacher_adapter = True
    peft_model.set_adapter("default")

    scope_layers = list(SCOPE_LAYERS[str(args.scope)])
    q_layer_bits = parse_layer_bits_spec(
        str(args.quantize_kv_layer_bits), allowed_layers=scope_layers, require_all_layers=True
    )
    layers = _find_decoder_layers(peft_model)
    import transformers.models.gemma4.modeling_gemma4 as g4_mod

    controller = MongrelKvController(
        layers=layers,
        apply_rotary_fn=g4_mod.apply_rotary_pos_emb,
        attention_fn=g4_mod.eager_attention_forward,
        sliding_window=512,
    )
    controller.install()

    try:
        if not bool(args.skip_startup_equiv_gate):
            peft_model.eval()
            verify_startup_concat_kv_equivalence(
                peft_model,
                controller,
                tokenizer,
                str(device),
                scope_layers=SCOPE_LAYERS["full_0_23"],
                quant_scope_layers=scope_layers,
                quant_layer_bits=q_layer_bits,
                decode_steps=8,
            )

        pairs: List[Dict[str, Any]] = []
        pair_counts: Counter = Counter()
        allowed_kinds = parse_allowed_pair_kinds(str(getattr(args, "allowed_pair_kinds", "boundary_verbose,abstention_anchor")))
        long_code_anchor_ratio, keep_correct_retention = resolve_balanced_quota_effective_flags(
            balanced_quota_microbatch=balanced_quota_microbatch,
            long_code_anchor_ratio=long_code_anchor_ratio,
            keep_correct_retention=keep_correct_retention,
            allowed_kinds=allowed_kinds,
        )
        allow_longer_y_pos = bool(getattr(args, "allow_longer_y_pos", False))
        max_gold_words = int(getattr(args, "max_gold_words", 24))
        prefer_concise_sft = bool(getattr(args, "prefer_concise_sft", True))
        raw_train_examples: Optional[List[Dict[str, Any]]] = None
        teacher_rag_used = 0
        teacher_rag_bv_used = 0
        teacher_rag_fallback_gold = 0

        phase_a_fp, phase_a_fp_sha = compute_phase_a_cache_fingerprint(
            model=str(args.model),
            init_adapter=str(ap),
            init_adapter_weights_sha256=init_w_sha,
            init_adapter_config_sha256=init_c_sha,
            teacher_adapter=teacher_adapter_path,
            teacher_adapter_weights_sha256=teacher_w_sha,
            train_data_paths=list(args.train_data or []),
            extra_sft_paths=extra_sft_paths,
            extra_sft_quota_fraction=extra_sft_quota_fraction,
            cf_train_data=str(args.cf_train_data or ""),
            cf_bank_data=str(args.cf_bank_data or ""),
            allowed_pair_kinds=sorted(allowed_kinds),
            teacher_rag_repair=teacher_rag_repair,
            keep_clean_abstention_sft=keep_clean_abstention_sft,
            keep_correct_retention=keep_correct_retention,
            include_uncited_bv_stop=include_uncited_bv_stop,
            bv_use_teacher_rag_ypos=bv_use_teacher_rag_ypos,
            bv_teacher_max_extra_words=bv_teacher_max_extra_words,
            canonicalize_abstain_ypos=canonicalize_abstain_ypos,
            allow_longer_y_pos=allow_longer_y_pos,
            prefer_concise_sft=prefer_concise_sft,
            max_gold_words=max_gold_words,
            max_concise_extra_words=int(args.max_concise_extra_words),
            pack_order=str(args.pack_order),
            scope=str(args.scope),
            quantize_kv_layer_bits=str(args.quantize_kv_layer_bits),
            mine_examples=int(args.mine_examples),
            seed=int(args.seed),
            max_doc_tokens=int(args.max_doc_tokens),
            max_new_tokens=int(args.max_new_tokens),
            num_samples=int(args.num_samples),
            sample_temp=float(args.sample_temp),
        )
        pairs_path, reuse_cached_pairs, inv_reason = resolve_phase_a_cache_decision(
            out_dir=out_dir,
            explicit_pairs_jsonl=str(args.pairs_jsonl or ""),
            phase_a_fp_sha=phase_a_fp_sha,
            remine=bool(args.remine),
            has_train_data=has_any_train_data,
        )
        if not reuse_cached_pairs and inv_reason:
            print(
                f"[boundary-dpo] Remining Phase A pairs into {pairs_path} ({inv_reason})",
                flush=True,
            )

        # Phase A: Mine live on-policy quantized MongrelKV rollouts (pure weights, p10b OFF!)
        if reuse_cached_pairs:
            dropped_cached = 0
            for ln in pairs_path.read_text(encoding="utf-8").splitlines():
                if ln.strip():
                    rec = json.loads(ln)
                    assert_disjoint_train_row(rec, context=str(pairs_path))
                    pkind = str(rec.get("pair_kind") or "unknown")
                    if pkind == "long_code_anchor":
                        if (long_code_anchor_ratio > 0.0 or balanced_quota_microbatch) and str(
                            rec.get("y_pos") or ""
                        ).strip():
                            pairs.append(rec)
                            pair_counts[pkind] += 1
                        else:
                            dropped_cached += 1
                        continue
                    if pkind not in allowed_kinds:
                        dropped_cached += 1
                        continue
                    if pkind == "abstention_anchor" and canonicalize_abstain_ypos:
                        rec["y_pos"] = CANONICAL_ABSTENTION_TEXT
                        if str(rec.get("y_neg") or "").strip() == CANONICAL_ABSTENTION_TEXT:
                            dropped_cached += 1
                            continue
                    y_pos_s = str(rec.get("y_pos") or "")
                    y_neg_s = str(rec.get("y_neg") or "").strip()
                    if (
                        pkind == "boundary_verbose"
                        and not allow_longer_y_pos
                        and len(_norm_words(y_pos_s)) >= len(_norm_words(y_neg_s))
                    ):
                        dropped_cached += 1
                        continue
                    if (
                        pkind == "factual_repair"
                        and not allow_longer_y_pos
                        and y_neg_s
                    ):
                        is_concise_canon = (
                            str(rec.get("chosen_source") or "canonical_gold") == "canonical_gold"
                            and not y_pos_s.rstrip().endswith(".")
                        )
                        fr_cap = (
                            max(len(_norm_words(y_neg_s)), min(max(1, max_gold_words), 16))
                            if is_concise_canon
                            else max(len(_norm_words(y_neg_s)), 6)
                        )
                        if len(_norm_words(y_pos_s)) > fr_cap:
                            dropped_cached += 1
                            continue
                    pairs.append(rec)
                    pair_counts[pkind] += 1
            print(
                f"[boundary-dpo] Loaded {len(pairs)} cached pairs from {pairs_path} "
                f"({format_pair_counts_all_kinds(pair_counts)}, filtered_out={dropped_cached})",
                flush=True,
            )
        else:
            raw_train_examples = []
            if args.train_data or args.cf_train_data or args.cf_bank_data:
                raw_train_examples.extend(
                    build_mongrel_kv_sft_examples(
                        sft_paths=[Path(p) for p in (args.train_data or [])],
                        cf_train_path=Path(args.cf_train_data) if args.cf_train_data else None,
                        cf_bank_path=Path(args.cf_bank_data) if args.cf_bank_data else None,
                        concise_answer_targets=False,  # preserve pre-canonicalization signal for Tier-0 prioritization
                        max_examples=None,
                        seed=int(args.seed),
                    )
                )
            if extra_sft_paths:
                extra_loaded_rows = build_mongrel_kv_sft_examples(
                    sft_paths=[Path(p) for p in extra_sft_paths],
                    cf_train_path=None,
                    cf_bank_path=None,
                    concise_answer_targets=False,
                    max_examples=None,
                    seed=int(args.seed) + 17,
                )
                for _er in extra_loaded_rows:
                    _er["_is_extra_sft"] = True
                raw_train_examples.extend(extra_loaded_rows)
            for _ex_chk in raw_train_examples:
                assert_disjoint_train_row(_ex_chk, context="loaded_train_examples")
            peft_model.eval()
            max_gold_words = int(getattr(args, "max_gold_words", 24))
            prefer_concise_sft = bool(getattr(args, "prefer_concise_sft", True))
            eligible_examples, sel_stats = select_boundary_mining_examples(
                raw_train_examples,
                is_abstain_fn=_is_abstention_example,
                mine_examples=int(args.mine_examples),
                max_gold_words=max_gold_words,
                prefer_concise_sft=prefer_concise_sft,
                extra_sft_quota_fraction=extra_sft_quota_fraction,
                rng=rng,
            )
            print(
                f"[boundary-dpo] Selected {sel_stats['selected']} mining rows "
                f"(extra_sft={sel_stats['selected_extra_sft']}, extra_quota={extra_sft_quota_fraction:.2f}, "
                f"tier0_concise_qa={sel_stats['tier0_concise_qa']}, tier0_abstain={sel_stats['tier0_abstain']}, "
                f"tier1_short_qa={sel_stats['tier1_short_qa']}, skipped={sel_stats['skipped_long_or_prose']}, "
                f"pos_by_source={sel_stats['selected_pos_by_source']}, "
                f"abs_by_source={sel_stats['selected_abs_by_source']}, "
                f"prefer_concise_sft={prefer_concise_sft}, allowed_kinds={sorted(allowed_kinds)})",
                flush=True,
            )
            with pairs_path.open("w", encoding="utf-8") as pfh:
                for idx, ex in enumerate(eligible_examples):
                    doc_raw = str(ex.get("doc_txt") or "")
                    if not doc_raw:
                        continue
                    safe_doc = _pack_doc_txt_safely(
                        tokenizer,
                        doc_raw,
                        int(args.max_doc_tokens),
                        answer=str(ex.get("answer") or ""),
                        use_eval_packer=True,
                        question=str(ex.get("question") or ""),
                    )
                    if not safe_doc:
                        continue
                    safe_doc, _did_reorder = apply_pack_order_to_doc(
                        safe_doc, str(args.pack_order), rng=rng
                    )
                    d_ids, q_ids = build_paired_chat_token_ids(tokenizer, safe_doc, str(ex["question"]))
                    if not d_ids or not q_ids:
                        continue
                    valid_cids = [str(mid) for mid, _ in _split_mem_result_blocks(safe_doc)]
                    raw_req_cids = ex.get("required_chunk_ids")
                    ex_req_cids: List[str] = (
                        [str(c).strip() for c in raw_req_cids if str(c).strip()]
                        if isinstance(raw_req_cids, (list, tuple))
                        else []
                    )
                    if not ex_req_cids:
                        ex_req_cids = [str(c) for c in _CITE_ID_RE.findall(str(ex.get("answer") or ""))]
                    is_abs = _is_abstention_example(ex)
                    cached_teacher_rag_txt: Optional[str] = None
                    teacher_rag_computed = False
                    with torch.no_grad():
                        raw_pages, _ = extract_doc_kv_pages_from_ids(
                            peft_model, controller, d_ids, str(device), scope_layers
                        )
                        q_pages = quantize_pages_per_layer(
                            raw_pages, scope_layers, default_bits=8, layer_bits_override=q_layer_bits
                        )
                        temps = [0.0] + [float(args.sample_temp)] * int(args.num_samples)
                        seen_outs: Set[str] = set()
                        for t_val in temps:
                            gen_ids, gen_hit_eos = _sample_with_mongrel_kv(
                                peft_model,
                                controller,
                                q_pages,
                                scope_layers,
                                q_ids,
                                len(d_ids),
                                eos_ids,
                                device,
                                torch,
                                max_new_tokens=int(args.max_new_tokens),
                                temperature=t_val,
                            )
                            out_txt = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
                            if not out_txt or out_txt in seen_outs:
                                continue
                            seen_outs.add(out_txt)
                            # Probe without teacher first so we only pay Text-RAG teacher generation when repairing a miss/FA!
                            probe_pair = verify_and_build_boundary_pair(
                                out_txt,
                                str(ex.get("answer") or ""),
                                valid_chunk_ids=valid_cids,
                                required_chunk_ids=ex_req_cids,
                                is_abstain=is_abs,
                                max_concise_extra_words=int(args.max_concise_extra_words),
                                allowed_pair_kinds=allowed_kinds,
                                allow_longer_y_pos=allow_longer_y_pos,
                                keep_clean_abstention_sft=keep_clean_abstention_sft,
                                keep_correct_retention=keep_correct_retention,
                                include_uncited_bv_stop=include_uncited_bv_stop,
                                bv_use_teacher_rag_ypos=bv_use_teacher_rag_ypos,
                                bv_teacher_max_extra_words=bv_teacher_max_extra_words,
                                canonicalize_abstain_ypos=canonicalize_abstain_ypos,
                                max_repair_pos_words=max_gold_words,
                            )
                            pair = probe_pair
                            need_teacher_for_repair = (
                                teacher_rag_repair
                                and not is_abs
                                and probe_pair is not None
                                and (
                                    str(probe_pair.get("pair_kind")) == "false_abstain_repair"
                                    or (
                                        str(probe_pair.get("pair_kind")) == "factual_repair"
                                        and not bool(probe_pair.get("contains_gold"))
                                    )
                                )
                            )
                            need_teacher_for_bv = (
                                bv_use_teacher_rag_ypos
                                and not is_abs
                                and probe_pair is not None
                                and str(probe_pair.get("pair_kind")) == "boundary_verbose"
                            )
                            if need_teacher_for_repair or need_teacher_for_bv:
                                if not teacher_rag_computed:
                                    teacher_rag_computed = True
                                    t_adp = "teacher" if has_separate_teacher_adapter else "ref"
                                    peft_model.set_adapter(t_adp)
                                    peft_model.eval()
                                    try:
                                        t_gen = _sample_text_rag_greedy(
                                            peft_model,
                                            controller,
                                            list(d_ids) + list(q_ids),
                                            eos_ids,
                                            device,
                                            torch,
                                            max_new_tokens=min(64, int(args.max_new_tokens)),
                                            pad_token_id=tokenizer.pad_token_id,
                                        )
                                        cached_teacher_rag_txt = tokenizer.decode(
                                            t_gen, skip_special_tokens=True
                                        ).strip()
                                    finally:
                                        peft_model.set_adapter("default")
                                pair = verify_and_build_boundary_pair(
                                    out_txt,
                                    str(ex.get("answer") or ""),
                                    valid_chunk_ids=valid_cids,
                                    required_chunk_ids=ex_req_cids,
                                    is_abstain=is_abs,
                                    max_concise_extra_words=int(args.max_concise_extra_words),
                                    allowed_pair_kinds=allowed_kinds,
                                    allow_longer_y_pos=allow_longer_y_pos,
                                    teacher_rag_answer=cached_teacher_rag_txt,
                                    keep_clean_abstention_sft=keep_clean_abstention_sft,
                                    keep_correct_retention=keep_correct_retention,
                                    include_uncited_bv_stop=include_uncited_bv_stop,
                                    bv_use_teacher_rag_ypos=bv_use_teacher_rag_ypos,
                                    bv_teacher_max_extra_words=bv_teacher_max_extra_words,
                                    canonicalize_abstain_ypos=canonicalize_abstain_ypos,
                                    max_repair_pos_words=max_gold_words,
                                )
                                if pair is not None:
                                    if pair.get("chosen_source") in ("teacher_rag", "teacher_rag_bv"):
                                        teacher_rag_used += 1
                                        if pair.get("chosen_source") == "teacher_rag_bv":
                                            teacher_rag_bv_used += 1
                                    else:
                                        teacher_rag_fallback_gold += 1
                            if pair is not None:
                                rec: Dict[str, Any] = {
                                    "idx": idx,
                                    "question": str(ex["question"]),
                                    "safe_doc": safe_doc,
                                    "is_abstain": is_abs,
                                    "temperature": t_val,
                                    "y_neg_hit_eos": bool(gen_hit_eos),
                                    **pair,
                                }
                                for mkey in (
                                    "source",
                                    "domain",
                                    "family",
                                    "subkind",
                                    "minimal_pair_id",
                                    "minimal_pair_role",
                                ):
                                    if ex.get(mkey):
                                        rec[mkey] = ex[mkey]
                                if ex_req_cids:
                                    rec["required_chunk_ids"] = list(ex_req_cids)
                                pairs.append(rec)
                                pair_counts[str(pair["pair_kind"])] += 1
                                pfh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                                pfh.flush()
                                break  # 1 highest-signal pair per example
                    if (idx + 1) % 25 == 0:
                        print(
                            f"[boundary-dpo] mined {idx + 1}/{len(eligible_examples)} "
                            f"-> {len(pairs)} pairs ({format_pair_counts_all_kinds(pair_counts)})",
                            flush=True,
                        )
            print(
                f"[boundary-dpo] Phase A complete: {len(pairs)} pairs ({format_pair_counts_all_kinds(pair_counts)}) "
                f"teacher_rag_used={teacher_rag_used} teacher_rag_bv_used={teacher_rag_bv_used} "
                f"fallback_gold={teacher_rag_fallback_gold}",
                flush=True,
            )

        # Optional cap on `boundary_verbose` share so brevity NEVER drowns out factual/FA/abstention repair (#855).
        bv_capped_dropped = 0
        if max_bv_frac is not None:
            pairs, bv_capped_dropped = cap_boundary_verbose_pairs(
                pairs, max_fraction=max_bv_frac, rng=rng
            )
            pair_counts = Counter(str(r.get("pair_kind") or "unknown") for r in pairs)
            print(
                f"[boundary-dpo] Applied --max-boundary-verbose-fraction={max_bv_frac:.3f}: "
                f"dropped={bv_capped_dropped}, remaining={len(pairs)} ({format_pair_counts_all_kinds(pair_counts)})",
                flush=True,
            )

        # Optional long-code / SWE / git / formal-paper CE + L_continue preservation anchors (#829).
        if long_code_anchor_ratio > 0.0:
            existing_anchors = [r for r in pairs if str(r.get("pair_kind")) == "long_code_anchor"]
            dpo_only_pairs = [r for r in pairs if str(r.get("pair_kind")) != "long_code_anchor"]
            if not dpo_only_pairs:
                raise RuntimeError("No DPO preference pairs available to interleave with long_code_anchor rows")
            n_target_anchors = compute_long_code_anchor_target_count(len(dpo_only_pairs), long_code_anchor_ratio)
            if len(existing_anchors) < n_target_anchors:
                if should_reuse_cached_anchors_without_train_data(
                    reuse_cached_pairs=reuse_cached_pairs,
                    has_train_data=bool(args.train_data),
                    n_existing_anchors=len(existing_anchors),
                    n_target_anchors=n_target_anchors,
                ):
                    print(
                        f"[boundary-dpo] Reusing {len(existing_anchors)} cached long_code_anchor rows from "
                        f"{pairs_path} (target={n_target_anchors}, no --train-data provided)",
                        flush=True,
                    )
                    all_anchors = existing_anchors
                else:
                    if raw_train_examples is None:
                        if not args.train_data:
                            raise ValueError(
                                "--long-code-anchor-ratio > 0 requires --train-data (strictly disjoint train SFT) "
                                "when cached --pairs-jsonl does not already contain long_code_anchor records"
                            )
                        raw_train_examples = build_mongrel_kv_sft_examples(
                            sft_paths=[Path(p) for p in args.train_data],
                            cf_train_path=None,
                            cf_bank_path=None,
                            concise_answer_targets=False,
                            max_examples=None,
                            seed=int(args.seed),
                        )
                    max_gold_words_lc = int(getattr(args, "max_gold_words", 24))
                    # Oversample candidates 3x to account for doc/QA token length filtering.
                    cand_anchors = select_long_code_anchor_examples(
                        raw_train_examples,
                        is_abstain_fn=_is_abstention_example,
                        target_count=(n_target_anchors - len(existing_anchors)) * 3,
                        max_gold_words=max_gold_words_lc,
                        rng=rng,
                    )
                    max_lc_qa = max(int(args.max_qa_tokens), int(getattr(args, "max_long_anchor_qa_tokens", 1024)))
                    new_anchors: List[Dict[str, Any]] = []
                    for a_idx, ex_lc in enumerate(cand_anchors):
                        if len(existing_anchors) + len(new_anchors) >= n_target_anchors:
                            break
                        doc_raw = str(ex_lc.get("doc_txt") or "")
                        ans_full = str(ex_lc.get("answer") or "").strip()
                        if not doc_raw or not ans_full:
                            continue
                        safe_doc = _pack_doc_txt_safely(
                            tokenizer,
                            doc_raw,
                            int(args.max_doc_tokens),
                            answer=ans_full,
                            use_eval_packer=True,
                            question=str(ex_lc.get("question") or ""),
                        )
                        if not safe_doc:
                            continue
                        safe_doc, _did_reorder = apply_pack_order_to_doc(
                            safe_doc, str(args.pack_order), rng=rng
                        )
                        d_ids_lc, q_ids_lc = build_paired_chat_token_ids(tokenizer, safe_doc, str(ex_lc["question"]))
                        pos_ids_lc = list(tokenizer(ans_full, add_special_tokens=False).input_ids) + [int(eos_ids[0])]
                        if not d_ids_lc or not q_ids_lc or (len(q_ids_lc) + len(pos_ids_lc)) > max_lc_qa:
                            continue
                        new_anchors.append(
                            {
                                "idx": -1 - a_idx,
                                "pair_kind": "long_code_anchor",
                                "anchor_category": str(ex_lc.get("anchor_category") or classify_long_anchor_category(ex_lc)),
                                "domain": str(ex_lc.get("domain") or ""),
                                "source": str(ex_lc.get("source") or ""),
                                "question": str(ex_lc["question"]),
                                "safe_doc": safe_doc,
                                "is_abstain": False,
                                "temperature": 0.0,
                                "y_pos": ans_full,
                                "y_neg": "",
                                "extra_words": 0,
                                "contains_gold": True,
                                "grounded_cite": True,
                                "symbols_ok": True,
                            }
                        )
                    if not reuse_cached_pairs and new_anchors:
                        # Persist newly selected technical anchors into our freshly mined local artifact
                        # so `--mine-only` produces a 100% self-contained artifact for 2x2 `--pairs-jsonl` runs.
                        with pairs_path.open("a", encoding="utf-8") as pfh_anc:
                            for anc_rec in new_anchors:
                                pfh_anc.write(json.dumps(anc_rec, ensure_ascii=False) + "\n")
                    all_anchors = existing_anchors + new_anchors
            else:
                all_anchors = existing_anchors
            anchor_cat_counts = Counter(
                str(a.get("anchor_category") or classify_long_anchor_category(a)) for a in all_anchors
            )
            pairs = interleave_long_code_anchors(
                dpo_only_pairs,
                all_anchors,
                ratio=long_code_anchor_ratio,
                rng=rng,
            )
            pair_counts = Counter(str(r.get("pair_kind") or "unknown") for r in pairs)
            print(
                f"[boundary-dpo] Interleaved long_code_anchor rows (ratio={long_code_anchor_ratio:.2f}): "
                f"total={len(pairs)} counts={dict(pair_counts)} anchor_categories={dict(anchor_cat_counts)}",
                flush=True,
            )

        if not pairs:
            raise RuntimeError("Phase A mined 0 preference pairs; check training data or verifier settings")
        n_reversed = sum(
            1
            for _pr in pairs
            if str(_pr.get("pair_kind")) == "boundary_verbose"
            and len(_norm_words(str(_pr.get("y_pos") or ""))) >= len(_norm_words(str(_pr.get("y_neg") or "")))
        )
        full_pair_counts = format_pair_counts_all_kinds(pair_counts)
        phase_a_summary = {
            "pairs_path": str(pairs_path),
            "phase_a_fingerprint": phase_a_fp,
            "phase_a_fingerprint_sha256": phase_a_fp_sha,
            "n_pairs": len(pairs),
            "pair_counts": full_pair_counts,
            "n_reversed_len": n_reversed,
            "boundary_verbose_capped_dropped": bv_capped_dropped,
            "max_boundary_verbose_fraction": max_bv_frac,
            "teacher_rag_repair": teacher_rag_repair,
            "bv_use_teacher_rag_ypos": bv_use_teacher_rag_ypos,
            "bv_teacher_max_extra_words": bv_teacher_max_extra_words,
            "canonicalize_abstain_ypos": canonicalize_abstain_ypos,
            "extra_sft_jsonl": extra_sft_paths,
            "extra_sft_quota_fraction": extra_sft_quota_fraction,
            "teacher_rag_used": teacher_rag_used,
            "teacher_rag_bv_used": teacher_rag_bv_used,
            "teacher_rag_fallback_gold": teacher_rag_fallback_gold,
            "keep_clean_abstention_sft": keep_clean_abstention_sft,
            "long_code_anchor_ratio": long_code_anchor_ratio,
        }
        (out_dir / "phase_a_summary.json").write_text(
            json.dumps(phase_a_summary, indent=2) + "\n", encoding="utf-8"
        )
        print(
            f"[boundary-dpo] Pair audit: n={len(pairs)} counts={full_pair_counts} n_reversed_len={n_reversed}",
            flush=True,
        )
        # Print 3-sample preview of mined/loaded (pair_kind, y_pos, y_neg) so every run self-verifies clean pairs!
        for _pi, _pr in enumerate(pairs[:3]):
            print(
                f"[boundary-dpo] sample[{_pi}] kind={_pr.get('pair_kind')!r} "
                f"src={_pr.get('chosen_source', 'gold')!r} "
                f"y_pos={str(_pr.get('y_pos') or '')[:120]!r} | "
                f"y_neg={str(_pr.get('y_neg') or '')[:120]!r}",
                flush=True,
            )
        if bool(args.mine_only):
            return {"mode": "mine_only", **phase_a_summary}

        # Phase B: Ref-anchored beta-DPO + RPO (`y+` NLL) + Targeted `L_stop` (boundary_verbose ONLY!) + Long-Code Anchors
        peft_model.set_adapter("default")
        peft_model.train()
        _disable_dropout_modules(peft_model, torch)
        named_trainable = [(n, p) for n, p in peft_model.named_parameters() if p.requires_grad]
        trainable_params = [p for _, p in named_trainable]
        global_attn_layers = controller.resolve_global_attention_layers(scope_layers)
        param_groups, n_global_params, n_other_params = split_global_attn_param_groups(
            named_trainable,
            global_attn_layers,
            base_lr=float(args.lr),
            global_attn_lr_mult=float(args.global_attn_lr_mult),
            weight_decay=float(args.weight_decay),
            l23_kv_lr_scale=float(args.l23_kv_lr_scale),
        )
        pg_stats = {
            "n_global_params": int(n_global_params),
            "n_other_params": int(n_other_params),
            "global_attn_layers": [int(x) for x in global_attn_layers],
        }
        optimizer = torch.optim.AdamW(param_groups)
        base_group_lrs = [float(pg["lr"]) for pg in optimizer.param_groups]
        max_steps = int(args.max_steps)
        grad_accum = max(1, int(args.grad_accum_steps))
        eos_primary = int(eos_ids[0])
        max_lc_qa_cap = max(int(args.max_qa_tokens), int(getattr(args, "max_long_anchor_qa_tokens", 1024)))
        t0 = time.time()
        step_metrics: List[Dict[str, Any]] = []
        total_vjp_replayed = 0
        quota_schedule_stats: Optional[Dict[str, Any]] = None
        if balanced_quota_microbatch:
            scheduled_pairs, quota_schedule_stats = build_quota_balanced_schedule(
                pairs,
                max_steps=max_steps,
                grad_accum_steps=grad_accum,
                bv_quota_slots=bv_quota_slots,
                rng=rng,
            )
            print(
                f"[boundary-dpo] Balanced-quota microbatch enabled (bv_quota_slots={bv_quota_slots}): "
                f"pools={quota_schedule_stats['pool_sizes']} "
                f"step_quotas={quota_schedule_stats['step_quotas']} "
                f"empty_slots={quota_schedule_stats['empty_slots']}",
                flush=True,
            )
        elif bv_quota_slots > 0:
            scheduled_pairs, quota_schedule_stats = build_bv_reserved_schedule(
                pairs,
                max_steps=max_steps,
                grad_accum_steps=grad_accum,
                bv_quota_slots=bv_quota_slots,
                shuffle_other=(long_code_anchor_ratio <= 0.0),
                rng=rng,
            )
            print(
                f"[boundary-dpo] Dedicated bv-quota microbatch enabled (bv_quota_slots={bv_quota_slots}): "
                f"pools={quota_schedule_stats['pool_sizes']} "
                f"step_quotas={quota_schedule_stats['step_quotas']}",
                flush=True,
            )
        else:
            scheduled_pairs = list(pairs)
            if long_code_anchor_ratio <= 0.0:
                rng.shuffle(scheduled_pairs)
        cursor = 0

        for step in range(1, max_steps + 1):
            lr_scale = compute_warmup_lr_scale(step, warmup_steps)
            for pg, base_pg_lr in zip(optimizer.param_groups, base_group_lrs):
                pg["lr"] = base_pg_lr * lr_scale
            peft_model.set_adapter("default")
            optimizer.zero_grad()
            valid_mb = 0
            dpo_mb = 0
            anchor_mb = 0
            fdiv_mb = 0
            abs_tok2_mb = 0
            step_vjp_replayed = 0
            step_kind_counts: Counter = Counter()
            step_kind_loss_sum: Dict[str, float] = {}
            acc_loss = 0.0
            acc_ce = 0.0
            acc_dpo = 0.0
            acc_eos = 0.0
            acc_pref = 0.0
            acc_fdiv = 0.0
            acc_fdiv_acc = 0.0
            acc_abs_tok2 = 0.0
            for _mb in range(grad_accum):
                if cursor >= len(scheduled_pairs):
                    if balanced_quota_microbatch:
                        scheduled_pairs, _ = build_quota_balanced_schedule(
                            pairs,
                            max_steps=max_steps,
                            grad_accum_steps=grad_accum,
                            bv_quota_slots=bv_quota_slots,
                            rng=rng,
                        )
                    elif bv_quota_slots > 0:
                        scheduled_pairs, _ = build_bv_reserved_schedule(
                            pairs,
                            max_steps=max_steps,
                            grad_accum_steps=grad_accum,
                            bv_quota_slots=bv_quota_slots,
                            shuffle_other=(long_code_anchor_ratio <= 0.0),
                            rng=rng,
                        )
                    elif long_code_anchor_ratio > 0.0:
                        dpo_sub = [p for p in pairs if str(p.get("pair_kind")) != "long_code_anchor"]
                        anc_sub = [p for p in pairs if str(p.get("pair_kind")) == "long_code_anchor"]
                        scheduled_pairs = interleave_long_code_anchors(
                            dpo_sub, anc_sub, ratio=long_code_anchor_ratio, rng=rng
                        )
                    else:
                        rng.shuffle(scheduled_pairs)
                    cursor = 0
                rec = scheduled_pairs[cursor]
                cursor += 1
                pkind = str(rec.get("pair_kind") or "boundary_verbose")
                y_neg_txt = str(rec.get("y_neg") or "").strip()
                has_y_neg = bool(y_neg_txt) and pkind not in ("long_code_anchor", "correct_retention")
                lw = compute_phase_b_loss_weights(
                    pkind,
                    ce_weight=float(args.ce_weight),
                    dpo_weight=float(args.dpo_weight),
                    eos_margin_weight=float(args.eos_margin_weight),
                    ref_kl_weight=float(args.ref_kl_weight),
                    factual_repair_sft_weight=factual_repair_sft_weight,
                    long_code_anti_eos_weight=long_code_anti_eos_weight,
                    has_y_neg=has_y_neg,
                    abstention_sft_weight=abstention_sft_weight,
                    rpo_only=rpo_only,
                    bv_dpo_weight=bv_dpo_weight,
                )
                d_ids, q_ids = build_paired_chat_token_ids(tokenizer, rec["safe_doc"], rec["question"])
                pos_offsets: List[Tuple[int, int]] = []
                if pkind == "long_code_anchor" and long_code_symbol_weight > 1.0:
                    try:
                        pos_enc = tokenizer(
                            rec["y_pos"], add_special_tokens=False, return_offsets_mapping=True
                        )
                        pos_body_ids = [int(x) for x in pos_enc["input_ids"]]
                        pos_offsets = [(int(a), int(b)) for a, b in pos_enc.get("offset_mapping", [])]
                    except (NotImplementedError, TypeError):
                        pos_body_ids = list(tokenizer(rec["y_pos"], add_special_tokens=False).input_ids)
                else:
                    pos_body_ids = list(tokenizer(rec["y_pos"], add_special_tokens=False).input_ids)
                pos_ids = pos_body_ids + [eos_primary]
                qa_pos = q_ids + pos_ids

                if not has_y_neg:
                    # Positive-only anchor (`long_code_anchor`, `correct_retention`, or clean `abstention_anchor` SFT):
                    # NO DPO, NO `qa_neg`, NO `L_stop`!
                    tok_cap = max_lc_qa_cap if pkind == "long_code_anchor" else int(args.max_qa_tokens)
                    if not d_ids or len(qa_pos) > tok_cap:
                        continue
                    ref_pos_logits = None
                    if lw["ref_kl_weight"] > 0.0:
                        peft_model.set_adapter("ref")
                        peft_model.eval()
                        with torch.no_grad():
                            ref_pages_raw, _ = extract_doc_kv_pages_from_ids(
                                peft_model, controller, d_ids, str(device), scope_layers
                            )
                            ref_pages_q = quantize_pages_per_layer(
                                ref_pages_raw, scope_layers, default_bits=8, layer_bits_override=q_layer_bits
                            )
                            ref_pos_logits = _forward_with_cached_pages(
                                peft_model, controller, ref_pages_q, scope_layers, qa_pos, len(d_ids), device, torch
                            )
                    peft_model.set_adapter("default")
                    peft_model.eval()
                    with torch.no_grad():
                        pi_pages_raw, _ = extract_doc_kv_pages_from_ids(
                            peft_model, controller, d_ids, str(device), scope_layers
                        )
                        pi_pages_q = quantize_pages_per_layer(
                            pi_pages_raw, scope_layers, default_bits=8, layer_bits_override=q_layer_bits
                        )
                    peft_model.train()
                    _disable_dropout_modules(peft_model, torch)
                    controller.set_concat_kv(
                        pi_pages_q,
                        scope_layers,
                        target_device=device,
                        requires_kv_grad=dpo_two_pass_doc_vjp,
                    )
                    try:
                        pi_pos_logits = _forward_with_active_controller(
                            peft_model, qa_pos, len(d_ids), device, torch
                        )
                        ce_loss = None
                        if (
                            pkind == "long_code_anchor"
                            and long_code_symbol_weight > 1.0
                            and pos_offsets
                            and len(pos_offsets) == len(pos_body_ids)
                        ):
                            copied_syms_lc = _extract_copied_symbols(rec["safe_doc"], rec["y_pos"])
                            if copied_syms_lc:
                                ce_loss, _ = _compute_weighted_ce_loss_with_offsets(
                                    torch,
                                    pi_pos_logits,
                                    qa_pos,
                                    rec["y_pos"],
                                    pos_offsets,
                                    len(q_ids),
                                    copied_syms_lc,
                                    long_code_symbol_weight,
                                )
                        if ce_loss is None:
                            pi_lp_pos, n_pos = compute_sequence_logp(torch, pi_pos_logits, qa_pos, len(q_ids))
                            if pi_lp_pos is None or n_pos == 0:
                                continue
                            ce_loss = -pi_lp_pos / float(n_pos)
                        loss = lw["ce_weight"] * ce_loss
                        cont_loss = None
                        if lw["use_l_continue_only"]:
                            cont_loss, _cont_st = compute_long_code_continue_margin_loss(
                                torch,
                                pi_pos_logits,
                                qa_pos,
                                len(q_ids),
                                eos_ids,
                                gamma=float(args.eos_margin_gamma),
                            )
                            if cont_loss is not None and lw["long_anti_eos_weight"] > 0.0:
                                loss = loss + lw["long_anti_eos_weight"] * cont_loss
                        abs_tok2_loss_pos = None
                        if pkind == "abstention_anchor" and abstain_token2_margin_weight > 0.0:
                            abs_tok2_loss_pos, _at2_v, _at2_st = compute_w20_abstain_token2_margin_loss(
                                torch,
                                pi_pos_logits,
                                len(q_ids),
                                qa_pos,
                                answer_text=str(rec.get("y_pos") or ""),
                                cannot_token_id=abs_tok2_cannot_id,
                                do_token_id=abs_tok2_do_id,
                                gamma=1.0,
                            )
                            if abs_tok2_loss_pos is not None:
                                loss = loss + abstain_token2_margin_weight * abs_tok2_loss_pos
                        if lw["ref_kl_weight"] > 0.0 and ref_pos_logits is not None:
                            st_p = len(q_ids) - 1
                            en_p = min(len(qa_pos) - 1, int(pi_pos_logits.shape[1]), int(ref_pos_logits.shape[1]))
                            if en_p > st_p:
                                s_lp = F.log_softmax(pi_pos_logits[0, st_p:en_p, :].float(), dim=-1)
                                r_p = F.softmax(ref_pos_logits[0, st_p:en_p, :].detach().float(), dim=-1)
                                kl_ref = F.kl_div(s_lp, r_p, reduction="none").sum(dim=-1).mean()
                                loss = loss + lw["ref_kl_weight"] * kl_ref

                        (loss / float(grad_accum)).backward()
                        if dpo_two_pass_doc_vjp:
                            vjp_grads = controller.consume_doc_kv_grads()
                            controller.set_off()
                            n_rep = replay_doc_kv_vjp(
                                peft_model, controller, d_ids, str(device), scope_layers, vjp_grads
                            )
                            if n_rep > 0:
                                step_vjp_replayed += 1
                                total_vjp_replayed += 1
                    finally:
                        controller.set_off()
                    loss_f = float(loss.detach().item())
                    valid_mb += 1
                    anchor_mb += 1
                    if abs_tok2_loss_pos is not None:
                        abs_tok2_mb += 1
                        acc_abs_tok2 += float(abs_tok2_loss_pos.detach().item())
                    step_kind_counts[pkind] += 1
                    step_kind_loss_sum[pkind] = step_kind_loss_sum.get(pkind, 0.0) + loss_f
                    acc_loss += loss_f
                    acc_ce += float(ce_loss.detach().item())
                    acc_eos += float(cont_loss.detach().item()) if cont_loss is not None else 0.0
                    continue

                neg_raw_ids = list(tokenizer(y_neg_txt, add_special_tokens=False).input_ids)
                neg_ids = build_neg_response_ids(
                    neg_raw_ids,
                    eos_primary,
                    y_neg_hit_eos=bool(rec.get("y_neg_hit_eos", True)),
                )
                qa_neg = q_ids + neg_ids
                if not d_ids or len(qa_pos) > int(args.max_qa_tokens) or len(qa_neg) > int(args.max_qa_tokens):
                    continue

                # Frozen pre-DPO reference log-probs under identical quantized MongrelKV pages
                need_ref_pos = bool(lw["use_dpo"] or lw["ref_kl_weight"] > 0.0)
                ref_pos_logits = None
                ref_lp_pos = None
                ref_lp_neg = None
                n_pos = len(pos_ids)
                n_neg = len(neg_ids)
                if need_ref_pos:
                    peft_model.set_adapter("ref")
                    peft_model.eval()
                    with torch.no_grad():
                        ref_pages_raw, _ = extract_doc_kv_pages_from_ids(
                            peft_model, controller, d_ids, str(device), scope_layers
                        )
                        ref_pages_q = quantize_pages_per_layer(
                            ref_pages_raw, scope_layers, default_bits=8, layer_bits_override=q_layer_bits
                        )
                        ref_pos_logits = _forward_with_cached_pages(
                            peft_model, controller, ref_pages_q, scope_layers, qa_pos, len(d_ids), device, torch
                        )
                        if lw["use_dpo"]:
                            ref_neg_logits = _forward_with_cached_pages(
                                peft_model, controller, ref_pages_q, scope_layers, qa_neg, len(d_ids), device, torch
                            )
                            ref_lp_pos, n_pos = compute_sequence_logp(torch, ref_pos_logits, qa_pos, len(q_ids))
                            ref_lp_neg, n_neg = compute_sequence_logp(torch, ref_neg_logits, qa_neg, len(q_ids))

                # Always restore trainable `default` adapter immediately after `ref` forward.
                peft_model.set_adapter("default")
                if lw["use_dpo"] and (ref_lp_pos is None or ref_lp_neg is None or n_pos == 0 or n_neg == 0):
                    continue

                # Capture student doc KV pages cleanly in eval() (zero dropout noise), then run `qa_pos`
                # (and `qa_neg` when `use_dpo`) over the SAME differentiable KV leaves (`#864` Two-Pass VJP!).
                peft_model.eval()
                with torch.no_grad():
                    pi_pages_raw, _ = extract_doc_kv_pages_from_ids(
                        peft_model, controller, d_ids, str(device), scope_layers
                    )
                    pi_pages_q = quantize_pages_per_layer(
                        pi_pages_raw, scope_layers, default_bits=8, layer_bits_override=q_layer_bits
                    )
                peft_model.train()
                _disable_dropout_modules(peft_model, torch)
                controller.set_concat_kv(
                    pi_pages_q,
                    scope_layers,
                    target_device=device,
                    requires_kv_grad=dpo_two_pass_doc_vjp,
                )
                try:
                    pi_pos_logits = _forward_with_active_controller(
                        peft_model, qa_pos, len(d_ids), device, torch
                    )
                    pi_lp_pos, n_pos_pi = compute_sequence_logp(torch, pi_pos_logits, qa_pos, len(q_ids))
                    if pi_lp_pos is None or n_pos_pi == 0:
                        continue
                    ce_loss = -pi_lp_pos / float(n_pos_pi)
                    loss = lw["ce_weight"] * ce_loss

                    dpo_loss = None
                    pref_ok = 0.0
                    if lw["use_dpo"]:
                        pi_neg_logits = _forward_with_active_controller(
                            peft_model, qa_neg, len(d_ids), device, torch
                        )
                        pi_lp_neg, _ = compute_sequence_logp(torch, pi_neg_logits, qa_neg, len(q_ids))
                        if pi_lp_neg is None:
                            continue
                        dpo_loss, _margin_v, pref_ok = compute_dpo_preference_loss(
                            torch, pi_lp_pos, pi_lp_neg, ref_lp_pos, ref_lp_neg, beta=float(args.beta)
                        )
                        loss = loss + lw["dpo_weight"] * dpo_loss

                    eos_loss = None
                    # CRITICAL GUARD (#855): Apply L_stop ONLY on `boundary_verbose` — NEVER on factual_repair,
                    # false_abstain_repair, abstention_anchor, long_code_anchor, or correct_retention!
                    if lw["use_l_stop"] and lw["eos_stop_weight"] > 0.0:
                        eos_loss, _eos_st = compute_boundary_stop_continue_margin_loss(
                            torch,
                            pi_pos_logits,
                            qa_pos,
                            len(q_ids),
                            eos_ids,
                            gamma=float(args.eos_margin_gamma),
                            continue_weight=eos_continue_weight,
                        )
                        if eos_loss is not None:
                            loss = loss + lw["eos_stop_weight"] * eos_loss

                    # Codex #1024 Path A: First-Divergent-Token Decision Margin on paired rows
                    # directly over `pi_pos_logits` (zero extra forward pass, full doc-VJP flow!).
                    fdiv_loss = None
                    fdiv_acc = 0.0
                    if first_divergent_margin_weight > 0.0 and pkind in (
                        "boundary_verbose",
                        "factual_repair",
                        "false_abstain_repair",
                        "abstention_anchor",
                    ):
                        fdiv_loss, _fdiv_v, fdiv_acc, _fdiv_tup = compute_first_divergent_decision_margin_loss(
                            torch,
                            pi_pos_logits,
                            len(q_ids),
                            pos_ids,
                            neg_ids,
                            margin=first_divergent_margin,
                            eos_token_ids=eos_ids,
                        )
                        if fdiv_loss is not None:
                            loss = loss + first_divergent_margin_weight * fdiv_loss

                    # AI Guru Point 1: Stage-2 P0-4 2nd-token abstention margin (`" cannot"` vs `" do"`).
                    abs_tok2_loss_pair = None
                    if pkind == "abstention_anchor" and abstain_token2_margin_weight > 0.0:
                        abs_tok2_loss_pair, _at2p_v, _at2p_st = compute_w20_abstain_token2_margin_loss(
                            torch,
                            pi_pos_logits,
                            len(q_ids),
                            qa_pos,
                            answer_text=str(rec.get("y_pos") or ""),
                            cannot_token_id=abs_tok2_cannot_id,
                            do_token_id=abs_tok2_do_id,
                            gamma=1.0,
                        )
                        if abs_tok2_loss_pair is not None:
                            loss = loss + abstain_token2_margin_weight * abs_tok2_loss_pair

                    if lw["ref_kl_weight"] > 0.0 and ref_pos_logits is not None:
                        st_p, en_p = compute_ref_kl_slice_bounds(
                            len(q_ids),
                            len(qa_pos),
                            int(pi_pos_logits.shape[1]),
                            int(ref_pos_logits.shape[1]),
                            exclude_eos=bool(ref_kl_exclude_eos and pkind == "boundary_verbose"),
                        )
                        if en_p > st_p:
                            s_lp = F.log_softmax(pi_pos_logits[0, st_p:en_p, :].float(), dim=-1)
                            r_p = F.softmax(ref_pos_logits[0, st_p:en_p, :].detach().float(), dim=-1)
                            kl_ref = F.kl_div(s_lp, r_p, reduction="none").sum(dim=-1).mean()
                            loss = loss + lw["ref_kl_weight"] * kl_ref

                    (loss / float(grad_accum)).backward()
                    if dpo_two_pass_doc_vjp:
                        # Autograd has already summed dL/dK and dL/dV from `qa_pos` (and `qa_neg` if DPO)
                        # onto the shared leaves in `controller.doc_kv_leaves`. Replay once per pair!
                        vjp_grads = controller.consume_doc_kv_grads()
                        controller.set_off()
                        n_rep = replay_doc_kv_vjp(
                            peft_model, controller, d_ids, str(device), scope_layers, vjp_grads
                        )
                        if n_rep > 0:
                            step_vjp_replayed += 1
                            total_vjp_replayed += 1
                finally:
                    controller.set_off()

                loss_f = float(loss.detach().item())
                valid_mb += 1
                if dpo_loss is not None:
                    dpo_mb += 1
                    acc_dpo += float(dpo_loss.detach().item())
                    acc_pref += pref_ok
                if fdiv_loss is not None:
                    fdiv_mb += 1
                    acc_fdiv += float(fdiv_loss.detach().item())
                    acc_fdiv_acc += fdiv_acc
                if abs_tok2_loss_pair is not None:
                    abs_tok2_mb += 1
                    acc_abs_tok2 += float(abs_tok2_loss_pair.detach().item())
                step_kind_counts[pkind] += 1
                step_kind_loss_sum[pkind] = step_kind_loss_sum.get(pkind, 0.0) + loss_f
                acc_loss += loss_f
                acc_ce += float(ce_loss.detach().item())
                acc_eos += float(eos_loss.detach().item()) if eos_loss is not None else 0.0

            if valid_mb == 0:
                continue
            peft_model.set_adapter("default")
            # Normalize accumulated gradients by actual valid microbatches when any row was skipped (`#864` P1-1).
            if valid_mb < grad_accum:
                norm_scale = float(grad_accum) / float(valid_mb)
                for _p in trainable_params:
                    if _p.grad is not None:
                        _p.grad.mul_(norm_scale)
            grad_norm_t = torch.nn.utils.clip_grad_norm_(
                trainable_params, float(args.grad_clip), error_if_nonfinite=True
            )
            grad_norm_val = float(grad_norm_t.item()) if hasattr(grad_norm_t, "item") else float(grad_norm_t)
            optimizer.step()
            kind_mean_loss = {
                k: round(step_kind_loss_sum[k] / float(step_kind_counts[k]), 4)
                for k in ALL_PAIR_KINDS
                if step_kind_counts.get(k, 0) > 0
            }
            rec_s = {
                "step": step,
                "lr_scale": round(lr_scale, 4),
                "loss": round(acc_loss / float(valid_mb), 4),
                "ce": round(acc_ce / float(valid_mb), 4),
                "dpo": round(acc_dpo / float(max(1, dpo_mb)), 4) if dpo_mb > 0 else 0.0,
                "eos": round(acc_eos / float(valid_mb), 4),
                "fdiv_loss": round(acc_fdiv / float(max(1, fdiv_mb)), 4) if fdiv_mb > 0 else 0.0,
                "fdiv_acc": round(acc_fdiv_acc / float(max(1, fdiv_mb)), 4) if fdiv_mb > 0 else 0.0,
                "fdiv_mb": fdiv_mb,
                "abs_tok2_loss": round(acc_abs_tok2 / float(max(1, abs_tok2_mb)), 4) if abs_tok2_mb > 0 else 0.0,
                "abs_tok2_mb": abs_tok2_mb,
                "pref_acc": round(acc_pref / float(max(1, dpo_mb)), 4) if dpo_mb > 0 else 0.0,
                "grad_norm": round(grad_norm_val, 4),
                "valid_mb": valid_mb,
                "anchor_mb": anchor_mb,
                "vjp_replayed": step_vjp_replayed,
                "kind_counts": format_pair_counts_all_kinds(step_kind_counts),
                "kind_mean_loss": kind_mean_loss,
            }
            step_metrics.append(rec_s)
            if step % max(1, int(args.log_steps)) == 0 or step == 1 or step == max_steps:
                kc = rec_s["kind_counts"]
                print(
                    f"[boundary-dpo] step {step}/{max_steps} lr_s={lr_scale:.2f} loss={rec_s['loss']:.4f} "
                    f"ce={rec_s['ce']:.4f} dpo={rec_s['dpo']:.4f} eos={rec_s['eos']:.4f} "
                    f"fdiv={rec_s['fdiv_loss']:.4f} fdiv_acc={rec_s['fdiv_acc']:.3f} "
                    f"pref_acc={rec_s['pref_acc']:.3f} gnorm={rec_s['grad_norm']:.3f} "
                    f"vjp={step_vjp_replayed}/{valid_mb} "
                    f"kinds={{fr:{kc['factual_repair']},fa:{kc['false_abstain_repair']},"
                    f"abs:{kc['abstention_anchor']},bv:{kc['boundary_verbose']},"
                    f"lc:{kc['long_code_anchor']},ret:{kc['correct_retention']}}} "
                    f"elapsed={time.time() - t0:.1f}s",
                    flush=True,
                )
            if int(args.save_steps) > 0 and step % int(args.save_steps) == 0 and step < max_steps:
                peft_model.set_adapter("default")
                ckpt_dir = out_dir / f"checkpoint-{step}"
                _save_adapter_checkpoint(
                    peft_model,
                    tokenizer,
                    ckpt_dir,
                    {
                        "model": str(args.model),
                        "base_vo_fingerprint": runtime_base_vo_fp,
                        "step": step,
                        "init_adapter": str(ap),
                        "pair_counts": full_pair_counts,
                    },
                    ckpt_dir / "checkpoint_summary.json",
                )

        peft_model.set_adapter("default")
        final_dir = out_dir / "adapter_final"
        summary = _save_adapter_checkpoint(
            peft_model,
            tokenizer,
            final_dir,
            {
                "mode": "onpolicy_boundary_dpo",
                "model": str(args.model),
                "base_vo_fingerprint": runtime_base_vo_fp,
                "init_adapter": str(ap),
                "init_adapter_weights_sha256": init_w_sha,
                "init_adapter_config_sha256": init_c_sha,
                "scope": str(args.scope),
                "quantize_kv_layer_bits": str(args.quantize_kv_layer_bits),
                "dpo_two_pass_doc_vjp": dpo_two_pass_doc_vjp,
                "rpo_only": rpo_only,
                "bv_dpo_weight": bv_dpo_weight,
                "eos_continue_weight": eos_continue_weight,
                "ref_kl_exclude_eos": ref_kl_exclude_eos,
                "include_uncited_bv_stop": include_uncited_bv_stop,
                "bv_use_teacher_rag_ypos": bv_use_teacher_rag_ypos,
                "bv_teacher_max_extra_words": bv_teacher_max_extra_words,
                "canonicalize_abstain_ypos": canonicalize_abstain_ypos,
                "extra_sft_jsonl": extra_sft_paths,
                "extra_sft_quota_fraction": extra_sft_quota_fraction,
                "bv_quota_slots": bv_quota_slots,
                "first_divergent_margin_weight": first_divergent_margin_weight,
                "first_divergent_margin": first_divergent_margin,
                "abstain_token2_margin_weight": abstain_token2_margin_weight,
                "eos_ids": [int(x) for x in eos_ids],
                "balanced_quota_microbatch": balanced_quota_microbatch,
                "quota_schedule_stats": quota_schedule_stats,
                "warmup_steps": warmup_steps,
                "long_code_symbol_weight": long_code_symbol_weight,
                "abstention_sft_weight": abstention_sft_weight,
                "total_vjp_replayed": total_vjp_replayed,
                "n_pairs": len(pairs),
                "pair_counts": full_pair_counts,
                "phase_a_summary": phase_a_summary,
                "factual_repair_sft_weight": factual_repair_sft_weight,
                "steps_completed": len(step_metrics),
                "param_groups": pg_stats,
                "step_metrics": step_metrics,
            },
            out_dir / "boundary_dpo_summary.json",
        )
        return summary
    finally:
        controller.uninstall()


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="On-Policy Answer-Boundary Preference Optimization + Direct Stop-vs-Continue EOS Margin."
    )
    p.add_argument("--model", default="nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-BF16")
    p.add_argument("--init-adapter", default="", help="Post-W20_OMEGA LoRA adapter to optimize & anchor pi_ref")
    p.add_argument("--allow-mismatched-base", action="store_true", default=False)
    p.add_argument("--attn-implementation", default="auto", choices=("auto", "sdpa", "eager"))
    p.add_argument("--train-data", nargs="*", default=[], help="Strictly disjoint train-only SFT JSONL(.gz) files")
    p.add_argument(
        "--extra-sft-jsonl",
        nargs="*",
        default=[],
        help="Batch 8: optional extra disjoint SFT JSONL(.gz) files (e.g. build_nearmiss_and_prose_qa_sft.py output) with dedicated Phase A mining quota",
    )
    p.add_argument(
        "--extra-sft-quota-fraction",
        type=float,
        default=None,
        help="Batch 8: fraction in [0.0, 1.0] of Phase A mined examples reserved for --extra-sft-jsonl (default None -> 0.40 when --extra-sft-jsonl is passed, else 0.0)",
    )
    p.add_argument("--cf-train-data", default="", help="Optional disjoint v5 counterfactual train JSONL")
    p.add_argument("--cf-bank-data", default="", help="Optional disjoint v5 counterfactual bank JSONL(.gz)")
    p.add_argument("--pairs-jsonl", default="", help="Optional cached Phase-A mined pairs JSONL")
    p.add_argument("--remine", action="store_true", default=False)
    p.add_argument("--mine-only", action="store_true", default=False)
    p.add_argument("--mine-examples", type=int, default=512)
    p.add_argument("--max-gold-words", type=int, default=24, help="Filter positive gold answers longer than N words or containing code diffs (default 24; 0 disables)")
    p.add_argument(
        "--allowed-pair-kinds",
        default="boundary_verbose,abstention_anchor",
        help=(
            "Comma-separated allowed pair kinds "
            "(factual_repair,false_abstain_repair,abstention_anchor,boundary_verbose,long_code_anchor,correct_retention or 'all'; "
            "default 'boundary_verbose,abstention_anchor')"
        ),
    )
    p.add_argument(
        "--max-boundary-verbose-fraction",
        type=float,
        default=None,
        help="Optional cap in [0.0, 1.0] on boundary_verbose share of preference pairs (e.g. 0.25)",
    )
    p.add_argument(
        "--factual-repair-sft-weight",
        type=float,
        default=0.0,
        help="Explicit RPO bonus added to ce_weight (ce_weight + factual_repair_sft_weight) on factual_repair, false_abstain_repair, and leaking abstention_anchor rows (never stacked onto clean positive-only abstentions; default 0.0)",
    )
    p.add_argument(
        "--abstention-sft-weight",
        type=float,
        default=None,
        help="Optional explicit total CE weight for abstention_anchor rows (default None: clean positive-only abstentions use ce_weight without asymmetric refusal boost)",
    )
    p.add_argument(
        "--teacher-rag-repair",
        action="store_true",
        default=False,
        help="Generate greedy Text-RAG teacher answers on failed/false-abstain rollouts and use them as y_chosen when verified contains_gold",
    )
    p.add_argument(
        "--teacher-adapter",
        default="",
        help="Optional separate read-only Text-RAG teacher LoRA adapter path for --teacher-rag-repair (defaults to frozen ref adapter)",
    )
    p.add_argument(
        "--keep-clean-abstention-sft",
        action="store_true",
        default=False,
        help="Retain already-clean abstention rows as positive-only abstention_anchor SFT/KL anchors to lift _abs recall",
    )
    p.add_argument(
        "--keep-correct-retention",
        action="store_true",
        default=False,
        help="Retain already-correct concise positive rollouts as positive-only correct_retention CE/KL anchors to prevent zero-shot accuracy erosion",
    )
    p.add_argument(
        "--rpo-only",
        action="store_true",
        default=False,
        help="Disable DPO margin loss (effective dpo_weight=0) on repair/abstention rows while keeping positive CE/RPO + ref_kl + optional --dpo-two-pass-doc-vjp (and optional --bv-dpo-weight on boundary_verbose only)",
    )
    p.add_argument(
        "--bv-dpo-weight",
        type=float,
        default=0.0,
        help="Batch 6 Hybrid bv-only DPO weight applied strictly on boundary_verbose pairs even when --rpo-only is set (default 0.0)",
    )
    p.add_argument(
        "--include-uncited-bv-stop",
        action="store_true",
        default=False,
        help="Batch 6 opt-in: route verbose gold-containing rollouts without a grounded [mem:ID] to boundary_verbose (only when y_pos has a valid grounded [mem:ID]) so they receive L_stop + bv DPO (default False)",
    )
    p.add_argument(
        "--bv-quota-slots",
        type=int,
        default=0,
        help="Batch 7 P1-2: dedicated per-step microbatch slots strictly reserved for boundary_verbose pairs (never pooled with fr+fa+abs; 0 = legacy default)",
    )
    p.add_argument(
        "--bv-use-teacher-rag-ypos",
        action="store_true",
        default=False,
        help="Batch 7 AI Guru Pt 2: during Phase A bv mining, use verified concise shorter on-policy Text-RAG rollout as y_pos (chosen_source=teacher_rag_bv), falling back to canonical gold",
    )
    p.add_argument(
        "--bv-teacher-max-extra-words",
        type=int,
        default=4,
        help="Batch 8: max extra words allowed for verified Text-RAG bv y_pos (decoupled from --max-concise-extra-words; also requires len(t_words) <= len(y_neg_words) - 2; default 4)",
    )
    p.add_argument(
        "--canonicalize-abstain-ypos",
        action="store_true",
        default=False,
        help="Batch 8: canonicalize all is_abstain=True y_pos targets to CANONICAL_ABSTENTION_TEXT ('I cannot determine...') so 100%% of abs rows fire tok2m (auto-enabled when --abstain-token2-margin-weight > 0)",
    )
    p.add_argument(
        "--first-divergent-margin-weight",
        type=float,
        default=0.0,
        help="Batch 7 Codex #1024 Path A: weight on first-divergent-token decision margin L_decision = softplus(m - [z(g|h) - z(b|h)]) across paired rows (default 0.0)",
    )
    p.add_argument(
        "--first-divergent-margin",
        type=float,
        default=2.0,
        help="Batch 7 Codex #1024 Path A: target logit margin m for first-divergent-token decision loss (default 2.0)",
    )
    p.add_argument(
        "--abstain-token2-margin-weight",
        type=float,
        default=0.0,
        help="Batch 7 AI Guru Pt 1: Stage-2 P0-4 2nd-token abstention margin weight softplus(1.0 - (z_cannot - z_do)) on canonical 'I cannot' abstention_anchor rows (clean & paired; fails closed on ambiguous tokenizer; default 0.0)",
    )
    p.add_argument(
        "--balanced-quota-microbatch",
        action="store_true",
        default=False,
        help="Build deterministic quota-balanced microbatches (2 repair + 2 tech_anchor + 1 tms_pos + 1 tms_abs + 2 correct_retention per 8-row step)",
    )
    p.add_argument(
        "--allow-longer-y-pos",
        action="store_true",
        default=False,
        help="Allow non-abstention pairs where len(y_pos) > len(y_neg) (default False: strictly forbid reversed verbosity!)",
    )
    p.add_argument(
        "--prefer-concise-sft",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Prioritize canonicalizable short-QA SFT + abstention rows in Phase A mining (default True)",
    )
    p.add_argument("--num-samples", type=int, default=2, help="Number of sampled rollouts in addition to greedy (default 2)")
    p.add_argument("--sample-temp", type=float, default=0.5)
    p.add_argument("--max-concise-extra-words", type=int, default=2)
    p.add_argument("--scope", default="fa_5_11_17_23", choices=("fa_5_11_17_23", "fa_plus_22"))
    p.add_argument("--quantize-kv-layer-bits", default="23:8,5:4,11:4,17:4")
    p.add_argument("--pack-order", default="u_shape", choices=("forward", "u_shape"))
    p.add_argument("--max-doc-tokens", type=int, default=2048)
    p.add_argument("--max-qa-tokens", type=int, default=512)
    p.add_argument("--max-new-tokens", type=int, default=96)
    p.add_argument(
        "--dpo-two-pass-doc-vjp",
        action="store_true",
        default=False,
        help="Enable Two-Pass Full-Document VJP Replay in DPO Phase B (`#864` P1-1): share differentiable K/V leaves across qa_pos+qa_neg and replay doc-writer gradients once per pair (default False)",
    )
    p.add_argument("--beta", type=float, default=0.15, help="Reference-anchored DPO temperature beta (default 0.15)")
    p.add_argument("--ce-weight", type=float, default=1.0)
    p.add_argument("--eos-margin-weight", type=float, default=0.25)
    p.add_argument("--eos-margin-gamma", type=float, default=1.0)
    p.add_argument(
        "--eos-continue-weight",
        type=float,
        default=0.5,
        help="Relative interior L_continue weight inside compute_boundary_stop_continue_margin_loss (0.0..=1.0, default 0.5; e.g. 0.25 strengthens L_stop)",
    )
    p.add_argument("--dpo-weight", type=float, default=0.10)
    p.add_argument("--ref-kl-weight", type=float, default=0.05)
    p.add_argument(
        "--ref-kl-exclude-eos",
        action="store_true",
        default=False,
        help="Batch 6 opt-in: exclude eos_pred_pos from ref_kl on boundary_verbose rows so the verbose reference does not fight L_stop (default False)",
    )
    p.add_argument(
        "--long-code-anchor-ratio",
        type=float,
        default=0.0,
        help="Opt-in fraction in [0, 1) of Phase B items drawn from disjoint long-code/SWE/git/formal-paper CE + L_continue anchors (default 0.0)",
    )
    p.add_argument(
        "--long-code-anti-eos-weight",
        type=float,
        default=0.20,
        help="Interior-body L_continue (anti-premature-EOS) weight on long_code_anchor rows (default 0.20)",
    )
    p.add_argument(
        "--long-code-symbol-weight",
        type=float,
        default=3.0,
        help="Copied-symbol CE weight multiplier on long_code_anchor technical preservation rows (default 3.0; 1.0 disables)",
    )
    p.add_argument(
        "--max-long-anchor-qa-tokens",
        type=int,
        default=1024,
        help="Max QA token length for long_code_anchor rows (default 1024)",
    )
    p.add_argument("--lr", type=float, default=2e-6)
    p.add_argument("--warmup-steps", type=int, default=0, help="Linear LR warmup steps in Phase B (default 0)")
    p.add_argument("--global-attn-lr-mult", type=float, default=10.0)
    p.add_argument("--l23-kv-lr-scale", type=float, default=0.25)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--max-steps", type=int, default=60)
    p.add_argument("--grad-accum-steps", type=int, default=8)
    p.add_argument("--save-steps", type=int, default=30)
    p.add_argument("--log-steps", type=int, default=5)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--bf16", action="store_true", default=False)
    p.add_argument("--cpu", action="store_true", default=False)
    p.add_argument("--skip-startup-equiv-gate", action="store_true", default=False)
    p.add_argument("--synthetic-smoke", action="store_true", default=False)
    p.add_argument("--output-dir", required=True)
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    summary = run_onpolicy_boundary_dpo(args)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
