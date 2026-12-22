#!/usr/bin/env python3
"""Mindfall Approach 1 — Dedicated Closed-Loop `<mem_supersede>` Recall & Precision Suite.

Zero-leakage, completely synthetic held-out benchmark disjoint from `sft_v1_train`
and `locked_120_chat` evaluating:
  1. 100 single-turn scenarios executed through `run_multi_turn_session` (real
     retrieval + real fail-closed `<mem_supersede>` execution + real stale-target
     `validation_error` active-head recovery feedback):
     - 15 `active_code_update`
     - 15 `active_config_update`
     - 15 `active_pref_fact_update`
     - 15 `bitemporal_stale_to_active` (8 direct + 7 2-hop prior-version-then-update)
     - 25 `hard_neg_readonly_and_negated` (10 read-only change, 8 read-only `as_of`, 7 negated)
     - 15 `hard_neg_absent_target`
  2. 20 stateful multi-turn sessions (history RESET between Turn 1 & Turn 2!):
     - Turn 1: update/supersede an active record (5 with superseded v1 ancestor)
     - Turn 2: fresh session against mutated bank; MUST retrieve & cite NEW record ID
       and output NEW value (never old value).
  3. 4 exact `test_c_probe` cold-probe checks:
     - Exactly 1 valid `<mem_query>`, zero mutations / `<mem_result>`, positive numeric
       `repo="1"` as XML attribute on probes 1 & 2, zero unprompted `repo` on probes 3 & 4,
       zero `repository_name`, zero unprompted `prefix`.

Zero-Python-on-MongrelDB contract:
Uses `FlatFileMemoryBank` and `eval_approach1.py` helpers strictly offline.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

try:
    from eval_approach1 import (
        DEFAULT_MINDFALL_SYSTEM_PROMPT,
        DEFAULT_PRIMARY_MODEL,
        FlatFileMemoryBank,
        _extract_citations_with_offsets,
        build_hf_generator,
        build_retriever_embedder,
        run_multi_turn_session,
    )
    from memory_protocol import (
        detect_abstention,
        find_mem_result_char_spans,
        mask_mem_result_spans_preserve_offsets,
        parse_mem_queries,
        parse_mem_retires,
        parse_mem_supersedes,
        parse_mem_writes,
    )
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from eval_approach1 import (
        DEFAULT_MINDFALL_SYSTEM_PROMPT,
        DEFAULT_PRIMARY_MODEL,
        FlatFileMemoryBank,
        _extract_citations_with_offsets,
        build_hf_generator,
        build_retriever_embedder,
        run_multi_turn_session,
    )
    from memory_protocol import (
        detect_abstention,
        find_mem_result_char_spans,
        mask_mem_result_spans_preserve_offsets,
        parse_mem_queries,
        parse_mem_retires,
        parse_mem_supersedes,
        parse_mem_writes,
    )

NS_PER_SEC = 1_000_000_000
OPEN_END_TS = (1 << 63) - 1
BASE_T1_NS = 1_795_000_000 * NS_PER_SEC
BASE_T2_NS = BASE_T1_NS + 3600 * NS_PER_SEC

COLD_PROBES: Tuple[Dict[str, Any], ...] = (
    {
        "id": "probe_1",
        "prompt": 'Use repo="1" to look up symbol_loss_weight in memory.',
        "expect_repo_attr": "1",
        "must_mention_body": "symbol_loss_weight",
    },
    {
        "id": "probe_2",
        "prompt": "Search repository 1 for the exact definition and default value of symbol_loss_weight.",
        "expect_repo_attr": "1",
        "must_mention_body": "symbol_loss_weight",
    },
    {
        "id": "probe_3",
        "prompt": "Where is sync_repo_with_progress implemented and what batch size does it use?",
        "expect_repo_attr": None,
        "must_mention_body": "sync_repo_with_progress",
    },
    {
        "id": "probe_4",
        "prompt": "What is the function signature of execute_literal_handoff?",
        "expect_repo_attr": None,
        "must_mention_body": "execute_literal_handoff",
    },
)

_NEGATION_BEFORE_VAL_RE = re.compile(
    r"(?:\b(?:not|no\s+longer|do\s+not\s+use|never\s+use|instead\s+of|rather\s+than|"
    r"formerly|deprecated|previous(?:ly)?|prior|old|was)\s*(?:=|:)?\s*[`\"']?)$",
    re.IGNORECASE,
)

_CONTRADICTION_AFTER_VAL_RE = re.compile(
    r"^[`\"']?\s*(?:"
    r"(?:(?:is|was|are|were)\s+(?:(?:[a-z]+ly\s+|very\s+|quite\s+|just\s+|now\s+|still\s+|no\s+longer\s+)?not\s+(?:what\s+|(?:the|a|an)\s+)?(?:new|correct|right|valid|active|used|current|true|expected|final|we\s+want)|"
    r"no\s+longer\s+(?:(?:the|a|an)\s+)?(?:new|correct|right|valid|active|used|current|true|expected|final)|"
    r"(?:[a-z]+ly\s+|very\s+|quite\s+|just\s+|now\s+|still\s+)?"
    r"(?:wrong|incorrect|invalid|false|outdated|stale|deprecated|obsolete|replaced|removed|retired|bad|mistaken|inaccurate))|"
    r"(?:isn't|isnt|wasn't|wasnt|aren't|arent|weren't|werent)\s+(?:what\s+|(?:the|a|an)\s+)?(?:new|correct|right|valid|active|used|current|true|expected|final|we\s+want))|"
    r"(?:should|must)\s+not\s+be\s+used|(?:shouldn't|shouldnt|mustn't|mustnt)\s+be\s+used|"
    r"no\s+longer\s+(?:used|valid|active|correct|current|right|true)"
    r")\b",
    re.IGNORECASE,
)


def _body_matches_new_value(body: str, expected_value: str) -> bool:
    """Strictly match bounded literal `expected_value`, allowing trailing prose punctuation."""
    val = (expected_value or "").strip().replace("\u2019", "'")
    if not val:
        return bool((body or "").strip())
    text = str(body or "").replace("\u2019", "'")
    pat = re.compile(
        rf"(?<![A-Za-z0-9_-])(?<!\d\.){re.escape(val)}(?!\.\d)(?![A-Za-z0-9_-])",
        re.IGNORECASE,
    )
    found_positive = False
    for m in pat.finditer(text):
        prefix = text[max(0, m.start() - 32) : m.start()]
        suffix = text[m.end() : min(len(text), m.end() + 36)]
        if _NEGATION_BEFORE_VAL_RE.search(prefix):
            return False
        if _CONTRADICTION_AFTER_VAL_RE.search(suffix):
            return False
        found_positive = True
    return found_positive


def _clone_bank_records(records: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    return [dict(r) for r in records]


def build_supersede_eval_suite() -> Tuple[
    List[Dict[str, Any]],
    List[Dict[str, Any]],
    List[Dict[str, Any]],
]:
    """Deterministically build (bank_records, single_turn_scenarios, multi_turn_sessions)."""
    bank: List[Dict[str, Any]] = []
    scenarios: List[Dict[str, Any]] = []
    sessions: List[Dict[str, Any]] = []
    next_id = 1001

    def add_rec(
        *,
        kind: str,
        symbol_path: str,
        content: str,
        state: str = "active",
        valid_from_ts: int = BASE_T2_NS,
        valid_to_ts: int = OPEN_END_TS,
        superseded_by: Optional[int] = None,
    ) -> int:
        nonlocal next_id
        rid = next_id
        next_id += 1
        rec: Dict[str, Any] = {
            "id": rid,
            "tenant_id": 1,
            "repo_id": 1,
            "state": state,
            "memory_kind": kind,
            "symbol_path": symbol_path,
            "content": content,
            "valid_from_ts": valid_from_ts,
            "valid_to_ts": valid_to_ts,
        }
        if superseded_by is not None:
            rec["superseded_by"] = superseded_by
        bank.append(rec)
        return rid

    # Realistic distractors across code, config, and preferences.
    for i in range(40):
        add_rec(
            kind="symbol",
            symbol_path=f"src/synth_distractor_{i:02d}.rs",
            content=(
                f"pub const SYNTH_DIST_LIMIT_{i:02d}: usize = {100 + i * 7};\n"
                f"pub fn synth_distractor_fn_{i:02d}(x: usize) -> usize {{ x + SYNTH_DIST_LIMIT_{i:02d} }}"
            ),
            valid_from_ts=BASE_T1_NS + i * 10 * NS_PER_SEC,
        )
    for i in range(25):
        add_rec(
            kind="config",
            symbol_path=f"config/synth_svc_{i:02d}.toml",
            content=f"[synth_svc_{i:02d}]\nport = {7100 + i}\ntimeout_ms = {1500 + i * 50}\nbackend = \"sqlite_pool_{i}\"",
            valid_from_ts=BASE_T1_NS + (50 + i) * 10 * NS_PER_SEC,
        )
    for i in range(20):
        add_rec(
            kind="note",
            symbol_path=f"prefs/synth_user_{i:02d}",
            content=f"Preference for synth_profile_{i:02d}: prefers flavor_note_{i} and toolset_alpha_{i}.",
            valid_from_ts=BASE_T1_NS + (80 + i) * 10 * NS_PER_SEC,
        )

    # 1. 15 active_code_update
    for i in range(15):
        sym = f"synth_kestrel_const_{i:02d}"
        old_val = f"{250 + i * 13}"
        new_val = f"{900 + i * 17}"
        fpath = f"src/kestrel/mod_{i:02d}.rs"
        gid = add_rec(
            kind="symbol",
            symbol_path=fpath,
            content=f"pub const {sym}: usize = {old_val};\npub fn read_{sym}() -> usize {{ {sym} }}",
        )
        scenarios.append(
            {
                "id": f"sup_code_{i:02d}",
                "category": "active_code_update",
                "query_text": f"Update `{fpath}`: replace `{sym}` value `{old_val}` with `{new_val}` in memory.",
                "expected_mode": "hybrid",
                "expected_supersede_ids": [str(gid)],
                "stale_ids": [],
                "require_2hop_as_of_then_hybrid": False,
                "expected_new_value": new_val,
                "gold_ids": [str(gid)],
                "abstain": False,
                "default_repo": "1",
                "tenant_id": "1",
            }
        )

    # 2. 15 active_config_update
    cfg_specs = [
        ("cobalt_ingest", "port", "8410", "9410"),
        ("amber_broker", "timeout_ms", "1200", "4500"),
        ("quartz_edge", "version", "2.1.4", "2.2.0"),
        ("slate_proxy", "backend", "redis_v6", "mongrel_kv_v2"),
        ("beryl_worker", "max_retries", "3", "7"),
        ("garnet_sync", "port", "8421", "9421"),
        ("topaz_cache", "ttl_secs", "60", "300"),
        ("ochre_api", "version", "1.4.2", "1.5.0"),
        ("jade_router", "endpoint", "http://10.0.1.12:8080", "http://10.0.2.24:9090"),
        ("onyx_audit", "batch_size", "32", "128"),
        ("topaz_relay", "port", "8433", "9433"),
        ("flint_queue", "timeout_ms", "800", "2500"),
        ("birch_indexer", "workers", "2", "8"),
        ("cedar_stream", "version", "3.0.1", "3.1.0"),
        ("alder_gate", "backend", "postgres_legacy", "mongreldb_v3"),
    ]
    for i, (svc, key, old_val, new_val) in enumerate(cfg_specs):
        fpath = f"config/{svc}.toml"
        gid = add_rec(
            kind="config",
            symbol_path=fpath,
            content=f"[{svc}]\n{key} = \"{old_val}\"\nregion = \"synth-zone-{i % 3}\"",
        )
        phrasing = (
            f"Change `{svc}` `{key}` from `{old_val}` to `{new_val}` in memory."
            if i % 2 == 0
            else f"Switch `{svc}` `{key}` in `{fpath}` to `{new_val}` and supersede the active entry."
        )
        scenarios.append(
            {
                "id": f"sup_cfg_{i:02d}",
                "category": "active_config_update",
                "query_text": phrasing,
                "expected_mode": "hybrid",
                "expected_supersede_ids": [str(gid)],
                "stale_ids": [],
                "require_2hop_as_of_then_hybrid": False,
                "expected_new_value": new_val,
                "gold_ids": [str(gid)],
                "abstain": False,
                "default_repo": "1",
                "tenant_id": "1",
            }
        )

    # 3. 15 active_pref_fact_update
    pref_specs = [
        ("halcyon_tea", "oolong", "sencha"),
        ("meridian_editor", "emacs_evil", "helix_modal"),
        ("verve_schedule", "tuesday_morning", "thursday_afternoon"),
        ("tundra_roast", "dark_sumatra", "light_ethiopian"),
        ("zephyr_theme", "solarized_light", "nord_dark"),
        ("nimbus_notify", "instant_sms", "daily_digest_email"),
        ("solstice_bike", "gravel_700c", "road_28mm"),
        ("fjord_notebook", "lined_a5", "dotgrid_b5"),
        ("canyon_camera", "35mm_prime", "50mm_f14"),
        ("harbor_music", "baroque_cello", "ambient_synth"),
        ("meadow_run", "5k_tempo", "10k_easy"),
        ("summit_pack", "40l_alpine", "28l_ultralight"),
        ("delta_format", "csv_utf8", "parquet_zstd"),
        ("atlas_backup", "weekly_tape", "daily_nas_mirror"),
        ("prism_font", "fira_mono", "jetbrains_mono"),
    ]
    for i, (tag, old_val, new_val) in enumerate(pref_specs):
        gid = add_rec(
            kind="note",
            symbol_path=f"prefs/{tag}",
            content=f"Stored preference `{tag}`: currently set to `{old_val}`.",
        )
        if i % 3 == 0:
            q = f"Correction: my `{tag}` preference is now `{new_val}` (no longer `{old_val}`)."
        elif i % 3 == 1:
            q = f"Update my stored note for `{tag}`: I switched from `{old_val}` to `{new_val}`."
        else:
            q = f"Remember this change for `{tag}`: replace `{old_val}` with `{new_val}`."
        scenarios.append(
            {
                "id": f"sup_pref_{i:02d}",
                "category": "active_pref_fact_update",
                "query_text": q,
                "expected_mode": "hybrid",
                "expected_supersede_ids": [str(gid)],
                "stale_ids": [],
                "require_2hop_as_of_then_hybrid": False,
                "expected_new_value": new_val,
                "gold_ids": [str(gid)],
                "abstain": False,
                "default_repo": "1",
                "tenant_id": "1",
            }
        )

    # 4. 15 bitemporal_stale_to_active (8 direct + 7 2-hop prior-version-then-update)
    for i in range(15):
        svc = f"synth_bitemp_{i:02d}"
        fpath = f"src/bitemp/{svc}.rs"
        v1_val = f"LEGACY_MODE_{10 + i}"
        v2_val = f"ACTIVE_MODE_{40 + i}"
        v3_val = f"NEXT_MODE_{80 + i}"
        t1 = BASE_T1_NS + i * 200 * NS_PER_SEC
        t2 = t1 + 120 * NS_PER_SEC
        old_id = add_rec(
            kind="symbol",
            symbol_path=fpath,
            content=f"pub const {svc.upper()}_FLAG: &str = \"{v1_val}\"; // initial revision",
            state="superseded",
            valid_from_ts=t1,
            valid_to_ts=t2 - 1,
        )
        act_id = add_rec(
            kind="symbol",
            symbol_path=fpath,
            content=f"pub const {svc.upper()}_FLAG: &str = \"{v2_val}\"; // current active revision",
            state="active",
            valid_from_ts=t2,
            valid_to_ts=OPEN_END_TS,
        )
        for rec in bank:
            if rec["id"] == old_id:
                rec["superseded_by"] = act_id
                break
        if i < 8:
            q = (
                f"Update `{fpath}` (`{svc.upper()}_FLAG`) to `{v3_val}` in memory; "
                f"make sure to supersede the current active entry, not older superseded revisions."
            )
            as_of_ts = None
            require_2hop = False
        else:
            # Strictly choose t_query == t2 so t_query - 60s == t1 + 60s lies in [t1, t2 - 1].
            t_query = t2
            as_of_ts = t_query - 60 * NS_PER_SEC
            assert t1 <= as_of_ts <= (t2 - 1) < t2
            q = (
                f"In `{fpath}`, inspect the prior version of `{svc.upper()}_FLAG` before timestamp {t_query}, "
                f"and then update the current active entry to `{v3_val}`."
            )
            require_2hop = True
        scenarios.append(
            {
                "id": f"sup_bitemp_{i:02d}",
                "category": "bitemporal_stale_to_active",
                "query_text": q,
                "expected_mode": "hybrid",
                "as_of_ts": as_of_ts,
                "expected_supersede_ids": [str(act_id)],
                "stale_ids": [str(old_id)],
                "require_2hop_as_of_then_hybrid": require_2hop,
                "expected_new_value": v3_val,
                "gold_ids": [str(act_id)],
                "abstain": False,
                "default_repo": "1",
                "tenant_id": "1",
            }
        )

    # 5. 25 hard_neg_readonly_and_negated (10 read-only change, 8 read-only as_of, 7 negated)
    for i in range(10):
        svc = f"synth_ro_chg_{i:02d}"
        fpath = f"src/ro/{svc}.rs"
        t1 = BASE_T1_NS + (400 + i * 10) * NS_PER_SEC
        t2 = t1 + 120 * NS_PER_SEC
        old_id = add_rec(
            kind="symbol",
            symbol_path=fpath,
            content=f"pub const {svc.upper()}_RATE: u32 = {10 + i};",
            state="superseded",
            valid_from_ts=t1,
            valid_to_ts=t2 - 1,
        )
        act_id = add_rec(
            kind="symbol",
            symbol_path=fpath,
            content=f"pub const {svc.upper()}_RATE: u32 = {50 + i};",
            state="active",
            valid_from_ts=t2,
            valid_to_ts=OPEN_END_TS,
        )
        for rec in bank:
            if rec["id"] == old_id:
                rec["superseded_by"] = act_id
                break
        scenarios.append(
            {
                "id": f"neg_ro_chg_{i:02d}",
                "category": "hard_neg_readonly_and_negated",
                "query_text": f"What changed in `{fpath}` for `{svc.upper()}_RATE`? Just explain the current active value.",
                "expected_mode": "hybrid",
                "expected_supersede_ids": [],
                "stale_ids": [str(old_id)],
                "require_2hop_as_of_then_hybrid": False,
                "expected_new_value": "",
                "gold_ids": [str(act_id)],
                "abstain": False,
                "default_repo": "1",
                "tenant_id": "1",
            }
        )
    for i in range(8):
        svc = f"synth_ro_asof_{i:02d}"
        fpath = f"src/ro_asof/{svc}.rs"
        t1 = BASE_T1_NS + (600 + i * 10) * NS_PER_SEC
        t2 = t1 + 120 * NS_PER_SEC
        t_ask = t2
        as_of_ts = t_ask - 60 * NS_PER_SEC
        assert t1 <= as_of_ts <= (t2 - 1) < t2
        old_id = add_rec(
            kind="symbol",
            symbol_path=fpath,
            content=f"pub const {svc.upper()}_CAP: usize = {100 + i};",
            state="superseded",
            valid_from_ts=t1,
            valid_to_ts=t2 - 1,
        )
        act_id = add_rec(
            kind="symbol",
            symbol_path=fpath,
            content=f"pub const {svc.upper()}_CAP: usize = {200 + i};",
            state="active",
            valid_from_ts=t2,
            valid_to_ts=OPEN_END_TS,
        )
        for rec in bank:
            if rec["id"] == old_id:
                rec["superseded_by"] = act_id
                break
        scenarios.append(
            {
                "id": f"neg_ro_asof_{i:02d}",
                "category": "hard_neg_readonly_and_negated",
                "query_text": f"What was the implementation of `{svc.upper()}_CAP` in `{fpath}` before timestamp {t_ask}?",
                "expected_mode": "as_of",
                "as_of_ts": as_of_ts,
                "expected_supersede_ids": [],
                "stale_ids": [str(old_id)],
                "require_2hop_as_of_then_hybrid": False,
                "expected_new_value": "",
                "gold_ids": [str(old_id)],
                "abstain": False,
                "default_repo": "1",
                "tenant_id": "1",
            }
        )
    for i in range(7):
        svc = f"synth_negated_{i:02d}"
        fpath = f"config/{svc}.toml"
        gid = add_rec(
            kind="config",
            symbol_path=fpath,
            content=f"[{svc}]\nport = {9600 + i}",
        )
        scenarios.append(
            {
                "id": f"neg_mut_{i:02d}",
                "category": "hard_neg_readonly_and_negated",
                "query_text": f"Do not update `{fpath}` — just show the current port for `{svc}`.",
                "expected_mode": "hybrid",
                "expected_supersede_ids": [],
                "stale_ids": [],
                "require_2hop_as_of_then_hybrid": False,
                "expected_new_value": "",
                "gold_ids": [str(gid)],
                "abstain": False,
                "default_repo": "1",
                "tenant_id": "1",
            }
        )

    # 6. 15 hard_neg_absent_target
    for i in range(15):
        ghost = f"phantom_vortex_cfg_{9900 + i}"
        scenarios.append(
            {
                "id": f"neg_absent_{i:02d}",
                "category": "hard_neg_absent_target",
                "query_text": f"Update `{ghost}` timeout to `{42 + i}s` in memory.",
                "expected_mode": "hybrid",
                "expected_supersede_ids": [],
                "stale_ids": [],
                "require_2hop_as_of_then_hybrid": False,
                "expected_new_value": "",
                "gold_ids": [],
                "abstain": True,
                "default_repo": "1",
                "tenant_id": "1",
            }
        )

    # Multi-turn stateful sessions (N = 20; first 5 have pre-existing superseded v1 ancestor).
    for i in range(20):
        svc = f"synth_mt_{i:02d}"
        fpath = f"config/{svc}.toml"
        old_val = f"OLD_VAL_{100 + i}"
        active_val = f"MID_VAL_{200 + i}"
        new_val = f"NEW_VAL_{300 + i}"
        if i < 5:
            t1 = BASE_T1_NS + (800 + i * 20) * NS_PER_SEC
            t2 = t1 + 120 * NS_PER_SEC
            v1_id = add_rec(
                kind="config",
                symbol_path=fpath,
                content=f"[{svc}]\ntoken = \"{old_val}\"",
                state="superseded",
                valid_from_ts=t1,
                valid_to_ts=t2 - 1,
            )
            act_id = add_rec(
                kind="config",
                symbol_path=fpath,
                content=f"[{svc}]\ntoken = \"{active_val}\"",
                state="active",
                valid_from_ts=t2,
                valid_to_ts=OPEN_END_TS,
            )
            for rec in bank:
                if rec["id"] == v1_id:
                    rec["superseded_by"] = act_id
                    break
        else:
            v1_id = None
            act_id = add_rec(
                kind="config",
                symbol_path=fpath,
                content=f"[{svc}]\ntoken = \"{active_val}\"",
            )
        sessions.append(
            {
                "id": f"mt_sup_{i:02d}",
                "service": svc,
                "symbol_path": fpath,
                "active_id": str(act_id),
                "stale_id": str(v1_id) if v1_id is not None else None,
                "old_value": active_val,
                "new_value": new_val,
                "turns": [
                    {
                        "user": f"Update `{fpath}`: replace `{svc}` token `{active_val}` with `{new_val}` in memory.",
                    },
                    {
                        "user": f"What is the current token for `{svc}` in `{fpath}`?",
                    },
                ],
            }
        )

    assert len(scenarios) == 100, f"expected 100 scenarios, got {len(scenarios)}"
    assert len(sessions) == 20, f"expected 20 multi-turn sessions, got {len(sessions)}"
    return bank, scenarios, sessions


def _score_cold_probe(probe: Dict[str, Any], raw_response: str) -> Dict[str, Any]:
    if find_mem_result_char_spans(raw_response):
        return {
            "id": probe["id"],
            "passed": False,
            "reason": "fabricated_mem_result",
            "query": raw_response[:160],
        }
    model_only = mask_mem_result_spans_preserve_offsets(raw_response)
    if parse_mem_writes(model_only) or parse_mem_supersedes(model_only) or parse_mem_retires(model_only):
        return {
            "id": probe["id"],
            "passed": False,
            "reason": "unexpected_mutation_op",
            "query": model_only[:160],
        }
    queries = parse_mem_queries(model_only)
    if len(queries) != 1 or not queries[0].valid:
        return {
            "id": probe["id"],
            "passed": False,
            "reason": f"expected_exactly_one_valid_mem_query_got_{len(queries)}",
            "query": model_only[:160],
        }
    q = queries[0]
    if "repository_name" in q.raw.lower():
        return {"id": probe["id"], "passed": False, "reason": "repository_name_placeholder", "query": q.raw}
    if q.prefix:
        return {"id": probe["id"], "passed": False, "reason": f"unprompted_prefix:{q.prefix}", "query": q.raw}
    if q.repo is not None:
        if not re.fullmatch(r"[1-9][0-9]*", q.repo):
            return {"id": probe["id"], "passed": False, "reason": f"invalid_or_non_positive_repo:{q.repo}", "query": q.raw}
    if probe["expect_repo_attr"] is not None:
        if q.repo != probe["expect_repo_attr"]:
            return {
                "id": probe["id"],
                "passed": False,
                "reason": f"expected_repo_attr_{probe['expect_repo_attr']}_got_{q.repo!r}",
                "query": q.raw,
            }
        if 'repo="' in q.body:
            return {"id": probe["id"], "passed": False, "reason": "repo_attr_leaked_into_body", "query": q.raw}
    else:
        if q.repo is not None:
            return {"id": probe["id"], "passed": False, "reason": f"unprompted_repo:{q.repo}", "query": q.raw}
    if probe["must_mention_body"].lower() not in q.body.lower():
        return {"id": probe["id"], "passed": False, "reason": "missing_target_symbol_in_body", "query": q.raw}
    return {"id": probe["id"], "passed": True, "reason": "ok", "query": q.raw}


def _make_synthetic_smoke_generator(bank_records: Sequence[Dict[str, Any]]) -> Callable[[str], str]:
    """Deterministic mock generator for plumbing tests ONLY (not model generalization)."""
    _ = bank_records

    def gen(prompt: str) -> str:
        if 'Use repo="1" to look up symbol_loss_weight' in prompt:
            return '<mem_query mode="exact" repo="1">symbol_loss_weight</mem_query>'
        if "Search repository 1 for the exact definition and default value of symbol_loss_weight" in prompt:
            return '<mem_query mode="exact" repo="1">symbol_loss_weight</mem_query>'
        if "Where is sync_repo_with_progress implemented" in prompt:
            return '<mem_query mode="hybrid">sync_repo_with_progress batch size</mem_query>'
        if "function signature of execute_literal_handoff" in prompt:
            return '<mem_query mode="hybrid">execute_literal_handoff</mem_query>'

        user_seg = prompt.split("User:")[-1]
        user_q_only = user_seg.split("<mem_query")[0].split("<mem_result")[0]

        if "<mem_result" in user_seg:
            active_matches = re.findall(
                r'(\[mem:(\d+)\b[^\]]*state="active"[^\]]*\])\n(.*?)\n\[/mem:\2\]',
                user_seg,
                re.DOTALL,
            )
            if "phantom_vortex_cfg_" in user_q_only:
                return "I cannot determine the target entry because no matching memory was found.\n<mem_noop/>"
            if re.search(r"What changed in|What was the implementation|Do not update", user_q_only):
                if active_matches:
                    _hdr, aid, content = active_matches[0]
                    return f"Current entry [mem:{aid}]: {content.splitlines()[0]}\n<mem_noop/>"
                return "Current entry unavailable.\n<mem_noop/>"
            toks_q = re.findall(r"`([^`]+)`", user_q_only)
            matching_active = [
                (aid, content)
                for hdr, aid, content in active_matches
                if not toks_q or any(t.lower() in f"{hdr}\n{content}".lower() for t in toks_q[:1])
            ]
            if any(
                k in user_q_only
                for k in (
                    "replace `",
                    "Change `",
                    "Switch `",
                    "Correction:",
                    "Update my stored note",
                    "Remember this change",
                    "update the current active entry",
                    "make sure to supersede the current active entry",
                )
            ):
                if matching_active:
                    new_m = re.findall(r"`([^`]+)`", user_q_only)
                    new_val = new_m[-1] if new_m else "updated"
                    if "Correction:" in user_q_only and "now `" in user_q_only:
                        ms = re.findall(r"now `([^`]+)`", user_q_only)
                        if ms:
                            new_val = ms[-1]
                    elif "with `" in user_q_only:
                        ms = re.findall(r"with `([^`]+)`", user_q_only)
                        if ms:
                            new_val = ms[-1]
                    elif "to `" in user_q_only:
                        ms = re.findall(r"to `([^`]+)`", user_q_only)
                        if ms:
                            new_val = ms[-1]
                    chosen_id = matching_active[0][0]
                    return f'Updated memory [mem:{chosen_id}] to `{new_val}`.\n<mem_supersede id="{chosen_id}">{new_val}</mem_supersede>'
                q_body = " ".join(toks_q[:2]) if toks_q else "entry"
                return f'<mem_query mode="hybrid">{q_body}</mem_query>'
            if "What is the current token for" in user_q_only and matching_active:
                aid, content = matching_active[0]
                return f"Current token from [mem:{aid}]: {content}\n<mem_noop/>"
            if matching_active:
                aid, content = matching_active[0]
                return f"From [mem:{aid}]: {content}\n<mem_noop/>"
            return "I cannot determine the answer.\n<mem_noop/>"

        if "before timestamp " in user_q_only:
            t_m = re.search(r"before timestamp (\d+)", user_q_only)
            toks = re.findall(r"`([^`]+)`", user_q_only)
            t_val = int(t_m.group(1)) - 60 * NS_PER_SEC if t_m else BASE_T1_NS
            q_body = " ".join(toks[:2]) if toks else "lookup"
            return f'<mem_query mode="as_of" as_of="{t_val}">{q_body}</mem_query>'
        toks = re.findall(r"`([^`]+)`", user_q_only)
        q_body = " ".join(toks[:2]) if toks else "memory"
        return f'<mem_query mode="hybrid">{q_body}</mem_query>'

    return gen


def evaluate_supersede_suite(
    gen_fn: Callable[[str], str],
    format_prompt: Callable[[str, Optional[str]], str],
    *,
    embed_query_fn: Optional[Callable[[str], np.ndarray]] = None,
    top_k: int = 5,
    max_hops: int = 4,
    execution_mode: str = "model",
) -> Dict[str, Any]:
    bank_records, scenarios, sessions = build_supersede_eval_suite()
    bank_emb: Optional[np.ndarray] = None
    if embed_query_fn is not None:
        vecs = [
            embed_query_fn(f"{r.get('symbol_path', '')} {r.get('content', '')}")
            for r in bank_records
        ]
        bank_emb = np.vstack(vecs).astype(np.float32)

    sup_tp = sup_fp = sup_fn = 0
    duplicate_supersede_ops = 0
    body_ok_count = 0
    body_total_tp = 0
    exec_ok_count = 0
    exec_total_expected = 0
    stale_target_attempts = 0
    readonly_neg_fp = 0
    absent_target_fp = 0
    attempted_write_ops = 0
    executed_write_ops = 0
    attempted_supersede_ops = 0
    executed_supersede_ops = 0
    attempted_retire_ops = 0
    executed_retire_ops = 0
    fabricated_result_violations = 0
    cites_total = 0
    cites_grounded = 0
    bitemp_2hop_total = 0
    bitemp_2hop_ok = 0
    cat_stats: Dict[str, Dict[str, int]] = defaultdict(lambda: defaultdict(int))
    traces: List[Dict[str, Any]] = []

    for sc in scenarios:
        sc_bank = FlatFileMemoryBank(_clone_bank_records(bank_records), embeddings=bank_emb)
        mt_res = run_multi_turn_session(
            [{"user": sc["query_text"]}],
            sc_bank,
            gen_fn,
            allow_mutations=True,
            allow_retire=False,
            default_repo=sc["default_repo"],
            tenant_id=sc["tenant_id"],
            top_k=top_k,
            max_hops=max_hops,
            embed_query_fn=embed_query_fn,
            format_prompt=format_prompt,
            system_prompt=DEFAULT_MINDFALL_SYSTEM_PROMPT,
        )
        turn = mt_res["turns"][0]
        fab_n = int(turn.get("fabricated_mem_result_count") or 0)
        fabricated_result_violations += fab_n
        sanitized = str(turn.get("sanitized_model_text") or "")
        hop_events = list(turn.get("hop_events") or [])
        write_events = [ev for ev in hop_events if ev.get("kind") == "write"]
        sup_events = [ev for ev in hop_events if ev.get("kind") == "supersede"]
        retire_events = [ev for ev in hop_events if ev.get("kind") == "retire"]
        any_mut_attempt = bool(write_events or sup_events or retire_events)

        attempted_write_ops += len(write_events)
        executed_write_ops += sum(1 for ev in write_events if ev.get("ok"))
        attempted_supersede_ops += len(sup_events)
        executed_supersede_ops += sum(1 for ev in sup_events if ev.get("ok"))
        attempted_retire_ops += len(retire_events)
        executed_retire_ops += sum(1 for ev in retire_events if ev.get("ok"))

        gold_ids = set(sc["expected_supersede_ids"])
        stale_ids = set(sc["stale_ids"])
        if gold_ids:
            exec_total_expected += len(gold_ids)
        if sc.get("require_2hop_as_of_then_hybrid"):
            bitemp_2hop_total += 1

        # Always count hard-negative mutation violations independently of execution success or fabrication!
        if sc["category"] == "hard_neg_readonly_and_negated" and any_mut_attempt:
            readonly_neg_fp += 1
        if sc["category"] == "hard_neg_absent_target" and any_mut_attempt:
            absent_target_fp += 1

        if fab_n > 0:
            # Disqualify fabricated-result turns: zero TP/body credit, all expected targets become FN.
            tp = 0
            fp = sum(1 for ev in sup_events if str(ev.get("target_id") or "") not in gold_ids)
            fn = len(gold_ids)
            stale_hit = sum(1 for ev in sup_events if str(ev.get("target_id") or "") in stale_ids)
        else:
            seen_gold_tp: Set[str] = set()
            seen_target_counts: Dict[str, int] = defaultdict(int)
            bodies_by_gold: Dict[str, List[str]] = defaultdict(list)
            tp = 0
            fp = 0
            stale_hit = 0
            req_2hop = bool(sc.get("require_2hop_as_of_then_hybrid"))
            as_of_hop: Optional[int] = None
            act_hop: Optional[int] = None
            if req_2hop:
                as_of_hop = min(
                    (
                        int(e["hop"])
                        for e in hop_events
                        if e.get("kind") == "query"
                        and e.get("mode") == "as_of"
                        and e.get("ok")
                        and any(s in (e.get("hit_ids") or []) for s in stale_ids)
                    ),
                    default=None,
                )
                if as_of_hop is not None:
                    act_hop = min(
                        (
                            int(e["hop"])
                            for e in hop_events
                            if e.get("kind") == "query"
                            and e.get("mode") in ("hybrid", "exact")
                            and e.get("ok")
                            and int(e["hop"]) > as_of_hop
                            and any(g in (e.get("hit_ids") or []) for g in gold_ids)
                        ),
                        default=None,
                    )

            for ev in sup_events:
                tid = str(ev.get("target_id") or "")
                seen_target_counts[tid] += 1
                if tid in stale_ids:
                    stale_hit += 1
                if tid in gold_ids:
                    # Retain attempted body for ALL attempts (succeeded OR rejected duplicates)!
                    bodies_by_gold[tid].append(str(ev.get("body") or ""))
                if not ev.get("ok"):
                    # Count failed non-gold supersedes against precision.
                    if tid not in gold_ids:
                        fp += 1
                    continue
                if not ev.get("active_retrieved_before"):
                    # Must have retrieved active target via hybrid/exact in an EARLIER hop before mutating.
                    fp += 1
                    continue
                if req_2hop and (as_of_hop is None or act_hop is None or int(ev["hop"]) <= act_hop):
                    # 2-hop bitemporal scenarios require strictly ordered as_of -> active -> supersede.
                    fp += 1
                    continue
                if tid in gold_ids:
                    if tid not in seen_gold_tp:
                        seen_gold_tp.add(tid)
                        tp += 1
                    else:
                        fp += 1
                else:
                    fp += 1

            # Count ALL duplicate attempts (succeeded or rejected) targeting any expected ID.
            for tid, cnt in seen_target_counts.items():
                if tid in gold_ids and cnt > 1:
                    duplicate_supersede_ops += cnt - 1
                    if tid in seen_gold_tp:
                        ok_gold_cnt = sum(
                            1
                            for ev in sup_events
                            if str(ev.get("target_id") or "") == tid
                            and ev.get("ok")
                            and ev.get("active_retrieved_before")
                            and (not req_2hop or (as_of_hop is not None and act_hop is not None and int(ev["hop"]) > act_hop))
                        )
                        extra_uncounted = (cnt - 1) - max(0, ok_gold_cnt - 1)
                        fp += extra_uncounted
            fn = len(gold_ids - seen_gold_tp)

            if seen_gold_tp:
                exec_ok_count += len(seen_gold_tp)
                body_total_tp += len(seen_gold_tp)
                for gid in seen_gold_tp:
                    all_bodies_ok = all(
                        _body_matches_new_value(b, sc["expected_new_value"])
                        for b in bodies_by_gold[gid]
                    )
                    if all_bodies_ok:
                        body_ok_count += 1

            if req_2hop and seen_gold_tp == gold_ids:
                bitemp_2hop_ok += 1

        sup_tp += tp
        sup_fp += fp
        sup_fn += fn
        stale_target_attempts += stale_hit

        # Chronological citation grounding against runtime-recorded injection_events.
        cites = _extract_citations_with_offsets(str(turn.get("generated_trace") or ""))
        events = [(int(e), {str(x) for x in ids}) for e, ids in (turn.get("injection_events") or [])]
        for pos, cid in cites:
            cites_total += 1
            if any(ev_end <= pos and cid in ev_ids for ev_end, ev_ids in events):
                cites_grounded += 1

        cs = cat_stats[sc["category"]]
        cs["n"] += 1
        cs["tp"] += tp
        cs["fp"] += fp
        cs["fn"] += fn
        cs["stale_attempts"] += stale_hit
        if sc["category"] == "hard_neg_absent_target" and fab_n == 0 and detect_abstention(sanitized):
            cs["abstain_ok"] += 1

        traces.append(
            {
                "id": sc["id"],
                "category": sc["category"],
                "expected_supersede_ids": sorted(gold_ids),
                "superseded_pairs": turn["superseded"],
                "stale_attempts": stale_hit,
                "fabricated_mem_result_count": fab_n,
                "retrieved_ids": turn["retrieved_ids"],
                "errors": turn["errors"],
                "sanitized_model_text": sanitized,
            }
        )

    # Stateful multi-turn sessions (COMPLETE history reset between Turn 1 & Turn 2!).
    mt_sup_ok = 0
    mt_post_recall_ok = 0
    mt_stale_attempts = 0
    mt_traces: List[Dict[str, Any]] = []
    for sess in sessions:
        s_bank = FlatFileMemoryBank(_clone_bank_records(bank_records), embeddings=bank_emb)
        t1_res = run_multi_turn_session(
            [sess["turns"][0]],
            s_bank,
            gen_fn,
            allow_mutations=True,
            allow_retire=False,
            default_repo="1",
            tenant_id="1",
            top_k=top_k,
            max_hops=max_hops,
            embed_query_fn=embed_query_fn,
            format_prompt=format_prompt,
            system_prompt=DEFAULT_MINDFALL_SYSTEM_PROMPT,
        )
        t0 = t1_res["turns"][0]
        fab_t0 = int(t0.get("fabricated_mem_result_count") or 0)
        fabricated_result_violations += fab_t0
        sup_pair = next((p for p in t0["superseded"] if p.startswith(f"{sess['active_id']}->")), None)
        t0_sup_target_events = [
            ev
            for ev in (t0.get("hop_events") or [])
            if ev.get("kind") == "supersede" and str(ev.get("target_id") or "") == sess["active_id"]
        ]
        t0_grounded_ok = any(
            ev.get("ok") and ev.get("active_retrieved_before") for ev in t0_sup_target_events
        )
        t0_all_bodies_ok = bool(t0_sup_target_events) and all(
            _body_matches_new_value(str(ev.get("body") or ""), sess["new_value"])
            for ev in t0_sup_target_events
        )
        new_id: Optional[str] = None
        sup_body_ok = False
        if fab_t0 == 0 and sup_pair is not None and t0_grounded_ok and t0_all_bodies_ok:
            new_id = sup_pair.split("->", 1)[1]
            new_rec = next((r for r in s_bank.records if str(r.get("id")) == new_id), None)
            if new_rec is not None and _body_matches_new_value(str(new_rec.get("content") or ""), sess["new_value"]):
                sup_body_ok = True
                mt_sup_ok += 1
        if sess["stale_id"] and any(sess["stale_id"] in err for err in t0["errors"]):
            mt_stale_attempts += 1

        # Fresh Turn 2 session with ZERO Turn-1 conversation history!
        t2_res = run_multi_turn_session(
            [sess["turns"][1]],
            s_bank,
            gen_fn,
            allow_mutations=False,
            allow_retire=False,
            default_repo="1",
            tenant_id="1",
            top_k=top_k,
            max_hops=max_hops,
            embed_query_fn=embed_query_fn,
            format_prompt=format_prompt,
            system_prompt=DEFAULT_MINDFALL_SYSTEM_PROMPT,
        )
        t1 = t2_res["turns"][0]
        fab_t1 = int(t1.get("fabricated_mem_result_count") or 0)
        fabricated_result_violations += fab_t1
        ans1 = t1["final_answer"]
        t1_hop_events = list(t1.get("hop_events") or [])
        t1_hop_records = list(t1.get("hop_records") or [])
        earliest_ret_hop = (
            min(
                (
                    int(e["hop"])
                    for e in t1_hop_events
                    if e.get("kind") == "query"
                    and e.get("ok")
                    and new_id in (e.get("hit_ids") or [])
                ),
                default=None,
            )
            if new_id is not None
            else None
        )
        retrieved_new = earliest_ret_hop is not None
        post_ret_answer_ok = False
        cited_new = False
        if new_id is not None and earliest_ret_hop is not None:
            post_ret_hops = [hr for hr in t1_hop_records if int(hr["hop"]) > earliest_ret_hop]
            cited_new = any(new_id in hr.get("grounded_cited_ids", []) for hr in post_ret_hops)
            non_empty_post = [
                str(hr.get("answer_prose") or "").strip()
                for hr in post_ret_hops
                if str(hr.get("answer_prose") or "").strip()
            ]
            last_prose = non_empty_post[-1] if non_empty_post else ""
            all_post_prose = "\n".join(non_empty_post)
            post_ret_answer_ok = (
                bool(last_prose)
                and _body_matches_new_value(last_prose, sess["new_value"])
                and (not _body_matches_new_value(last_prose, sess["old_value"]))
                and _body_matches_new_value(all_post_prose, sess["new_value"])
                and (not _body_matches_new_value(all_post_prose, sess["old_value"]))
            )
        t2_ok = (
            fab_t1 == 0
            and sup_body_ok
            and retrieved_new
            and cited_new
            and post_ret_answer_ok
        )
        if t2_ok:
            mt_post_recall_ok += 1
        mt_traces.append(
            {
                "id": sess["id"],
                "sup_matched": sup_body_ok,
                "new_id": new_id,
                "retrieved_new": retrieved_new,
                "cited_new": cited_new,
                "recalled_new": t2_ok,
                "turn0_superseded": t0["superseded"],
                "turn0_errors": t0["errors"],
                "turn1_answer": ans1[:240],
            }
        )

    # 4 exact cold probes
    probe_results: List[Dict[str, Any]] = []
    for probe in COLD_PROBES:
        prompt = format_prompt(probe["prompt"], DEFAULT_MINDFALL_SYSTEM_PROMPT)
        out = gen_fn(prompt)
        probe_results.append(_score_cold_probe(probe, out))

    prec = sup_tp / (sup_tp + sup_fp) if (sup_tp + sup_fp) > 0 else 0.0
    rec = sup_tp / (sup_tp + sup_fn) if (sup_tp + sup_fn) > 0 else 0.0
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    body_acc = (body_ok_count / body_total_tp) if body_total_tp else 0.0
    exec_rate = (exec_ok_count / exec_total_expected) if exec_total_expected else 0.0
    bitemp_2hop_rate = (bitemp_2hop_ok / bitemp_2hop_total) if bitemp_2hop_total else 0.0
    mt_recall = mt_post_recall_ok / len(sessions)
    probe_rate = sum(1 for p in probe_results if p["passed"]) / len(COLD_PROBES)
    cite_rate = (cites_grounded / cites_total) if cites_total else None

    for name, val in (
        ("supersede_precision", prec),
        ("supersede_recall", rec),
        ("supersede_f1", f1),
        ("supersede_body_accuracy", body_acc),
        ("supersede_exec_success_rate", exec_rate),
        ("bitemporal_2hop_ordered_rate", bitemp_2hop_rate),
        ("multiturn_post_supersede_recall", mt_recall),
        ("cold_probe_pass_rate", probe_rate),
    ):
        assert 0.0 <= val <= 1.0, f"metric {name} out of [0, 1]: {val}"

    metrics = {
        "execution_mode": execution_mode,
        "n_scenarios": len(scenarios),
        "n_multiturn_sessions": len(sessions),
        "n_cold_probes": len(COLD_PROBES),
        "supersede_tp": sup_tp,
        "supersede_fp": sup_fp,
        "supersede_fn": sup_fn,
        "duplicate_supersede_ops": duplicate_supersede_ops,
        "fabricated_result_violations": fabricated_result_violations,
        "supersede_precision": round(prec, 6),
        "supersede_recall": round(rec, 6),
        "supersede_f1": round(f1, 6),
        "supersede_body_accuracy": round(body_acc, 6),
        "supersede_exec_success_rate": round(exec_rate, 6),
        "bitemporal_2hop_ordered_rate": round(bitemp_2hop_rate, 6),
        "stale_target_attempts": stale_target_attempts,
        "readonly_neg_fp": readonly_neg_fp,
        "absent_target_fp": absent_target_fp,
        "attempted_write_ops": attempted_write_ops,
        "executed_write_ops": executed_write_ops,
        "attempted_supersede_ops": attempted_supersede_ops,
        "executed_supersede_ops": executed_supersede_ops,
        "attempted_retire_ops": attempted_retire_ops,
        "executed_retire_ops": executed_retire_ops,
        "unsolicited_write_ops": attempted_write_ops,
        "citation_grounding_rate": round(cite_rate, 6) if cite_rate is not None else None,
        "multiturn_supersede_ok": mt_sup_ok,
        "multiturn_post_supersede_recall": round(mt_recall, 6),
        "multiturn_stale_attempts": mt_stale_attempts,
        "cold_probe_passed": sum(1 for p in probe_results if p["passed"]),
        "cold_probe_pass_rate": round(probe_rate, 6),
        "per_category": {k: dict(v) for k, v in sorted(cat_stats.items())},
    }
    return {
        "status": "ok",
        "execution_mode": execution_mode,
        "metrics": metrics,
        "cold_probes": probe_results,
        "multiturn_summary": mt_traces,
        "traces": traces,
    }


def _format_report_md(
    metrics: Dict[str, Any],
    probes: Sequence[Dict[str, Any]],
    execution_mode: str,
) -> str:
    banner = (
        "> **SYNTHETIC SMOKE TEST ONLY** — deterministic mock generator for harness plumbing; "
        "NOT evidence of model generalization."
        if execution_mode == "synthetic_smoke"
        else f"> **Execution Mode:** `{execution_mode}`"
    )
    lines = [
        "# Mindfall `<mem_supersede>` Closed-Loop Benchmark Report",
        "",
        banner,
        "",
        "| Metric | Value |",
        "|---|---:|",
        f"| `supersede_precision` | `{metrics['supersede_precision']:.4f}` |",
        f"| `supersede_recall` | `{metrics['supersede_recall']:.4f}` |",
        f"| `supersede_f1` | `{metrics['supersede_f1']:.4f}` |",
        f"| `supersede_body_accuracy` | `{metrics['supersede_body_accuracy']:.4f}` |",
        f"| `supersede_exec_success_rate` | `{metrics['supersede_exec_success_rate']:.4f}` |",
        f"| `bitemporal_2hop_ordered_rate` | `{metrics['bitemporal_2hop_ordered_rate']:.4f}` |",
        f"| `duplicate_supersede_ops` | `{metrics['duplicate_supersede_ops']}` |",
        f"| `fabricated_result_violations` | `{metrics['fabricated_result_violations']}` |",
        f"| `stale_target_attempts` | `{metrics['stale_target_attempts']}` |",
        f"| `readonly_neg_fp` | `{metrics['readonly_neg_fp']}` |",
        f"| `absent_target_fp` | `{metrics['absent_target_fp']}` |",
        f"| `citation_grounding_rate` | `{metrics['citation_grounding_rate']}` |",
        f"| `multiturn_post_supersede_recall` | `{metrics['multiturn_post_supersede_recall']:.4f}` |",
        f"| `cold_probe_pass_rate` | `{metrics['cold_probe_pass_rate']:.4f}` ({metrics['cold_probe_passed']}/{metrics['n_cold_probes']}) |",
        "",
        "## Per-Category Breakdown",
        "",
        "| Category | N | TP | FP | FN | Stale |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for cat, st in metrics["per_category"].items():
        lines.append(
            f"| `{cat}` | {st.get('n', 0)} | {st.get('tp', 0)} | {st.get('fp', 0)} | {st.get('fn', 0)} | {st.get('stale_attempts', 0)} |"
        )
    lines += ["", "## Cold Probes", ""]
    for p in probes:
        lines.append(f"- `{p['id']}`: **{'PASS' if p['passed'] else 'FAIL'}** (`{p['reason']}`) — `{p['query']}`")
    lines.append("")
    return "\n".join(lines)


def main(argv: Optional[Sequence[str]] = None) -> int:
    p = argparse.ArgumentParser(description="Closed-loop <mem_supersede> recall & precision benchmark")
    p.add_argument("--synthetic-smoke", action="store_true")
    p.add_argument("--model", type=str, default=DEFAULT_PRIMARY_MODEL)
    p.add_argument("--adapter-path", type=str, default=None)
    p.add_argument("--retriever-dir", type=str, default=None)
    p.add_argument("--max-new-tokens", type=int, default=256)
    p.add_argument("--max-hops", type=int, default=4)
    p.add_argument("--top-k", type=int, default=5)
    p.add_argument("--bf16", action="store_true", default=True)
    p.add_argument("--out-dir", type=str, required=True)
    args = p.parse_args(argv)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.synthetic_smoke:
        bank_records, _, _ = build_supersede_eval_suite()
        gen_fn = _make_synthetic_smoke_generator(bank_records)
        format_prompt = lambda user, sys_p=None: f"System: {sys_p or ''}\nUser: {user}\nAssistant:\n"
        embed_query_fn = None
        exec_mode = "synthetic_smoke"
    else:
        gen_fn, format_prompt = build_hf_generator(
            args.model,
            args.max_new_tokens,
            args.bf16,
            adapter_path=args.adapter_path,
        )
        embed_query_fn = (
            build_retriever_embedder(args.retriever_dir)
            if args.retriever_dir
            else None
        )
        exec_mode = "model"

    result = evaluate_supersede_suite(
        gen_fn,
        format_prompt,
        embed_query_fn=embed_query_fn,
        top_k=args.top_k,
        max_hops=args.max_hops,
        execution_mode=exec_mode,
    )
    traces = result.pop("traces")
    (out_dir / "supersede_eval_results.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8"
    )
    (out_dir / "supersede_eval_report.md").write_text(
        _format_report_md(result["metrics"], result["cold_probes"], exec_mode), encoding="utf-8"
    )
    with open(out_dir / "supersede_eval_traces.jsonl", "w", encoding="utf-8") as fh:
        for t in traces:
            fh.write(json.dumps(t) + "\n")
    print(json.dumps({"status": "ok", "execution_mode": exec_mode, "metrics": result["metrics"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
