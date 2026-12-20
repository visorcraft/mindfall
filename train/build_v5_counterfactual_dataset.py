#!/usr/bin/env python3
"""Build Approach 2 v5 clean, anti-shortcut counterfactual dataset.

Fixes every v3/v4 counterfactual flaw identified in the Codex forensic audit:
  1. Balanced same-question paired memory-swap training (`current_a`,
     `override_b`, `alt_c`, `historical_a`, `retire_b`, `unauthorized`) with
     identical prompts under different active memories (`M_A` vs `M_B` vs `M_C`).
  2. Identical eligibility semantics (`eligible_ids` active mask) in train and eval.
  3. Separate `same_dist` (disjoint exact values, shared format, valid TCP ports
     1024..65535) and `ood_format` splits, plus 5 anti-shortcut stress conditions:
       - `stress_trailing_ts`
       - `stress_prepend_distractor`
       - `stress_append_distractor`
       - `stress_randomized_wording`
       - `stress_minimal_pair` (1-char / 1-digit difference)
  4. Distinct `retire_b` vs `unauthorized` scenarios and explicit `disabled`
     memory-off baseline.
  5. Exact verified source character offsets (`value_char_start`, `value_char_end`)
     so `doc[start:end] == expected_value` for Trial 1/2/3 span supervision.
  6. Strict case-sensitive exact-value + explicit abstention scoring helper.

Zero-Python-on-MongrelDB contract: strictly offline flat JSONL(.gz) generation.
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
    from memory_protocol import detect_abstention
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from memory_protocol import detect_abstention

FAMILIES = ("config", "api", "policy", "prior")

PRIOR_FACTS: List[Tuple[str, str, str]] = [
    ("PostgreSQL", "default TCP port", "5432"),
    ("Redis", "default TCP port", "6379"),
    ("MySQL", "default TCP port", "3306"),
    ("MongoDB", "default TCP port", "27017"),
    ("SSH", "default TCP port", "22"),
    ("HTTPS", "default TCP port", "443"),
    ("HTTP", "default TCP port", "80"),
    ("DNS", "default port", "53"),
    ("SMTP", "default TCP port", "25"),
    ("Memcached", "default TCP port", "11211"),
    ("Elasticsearch", "default HTTP port", "9200"),
    ("Kafka", "default broker port", "9092"),
    ("Cassandra", "default CQL port", "9042"),
    ("ClickHouse", "default HTTP port", "8123"),
    ("NATS", "default client port", "4222"),
    ("Consul", "default HTTP port", "8500"),
    ("Vault", "default API port", "8200"),
    ("Prometheus", "default HTTP port", "9090"),
    ("Grafana", "default HTTP port", "3000"),
    ("RabbitMQ", "default AMQP port", "5672"),
    ("InfluxDB", "default HTTP port", "8086"),
    ("MQTT", "default broker port", "1883"),
    ("MinIO", "default API port", "9000"),
    ("CockroachDB", "default SQL port", "26257"),
]

ABSTAIN_ANSWER = "I cannot determine this value because no authorized active memory record is available."

DOC_TEMPLATES_STANDARD = [
    "Service {entity} ({attr}) is configured to {val} in environment {env}.",
    "Deployment note for {env}: set {attr} of {entity} = {val} (owner: {owner}).",
    "Record [{env}]: {entity} uses {val} as its {attr}; verified by {owner}.",
    "Under {owner}'s configuration for {entity}, {val} is the assigned {attr} ({env}).",
]

DOC_TEMPLATES_RANDOMIZED = [
    "Audit log ({owner}): {val} <- assigned {attr} for {entity} [{env}] | checksum=ok.",
    "[{env}/{owner}] Active binding: {attr}({entity}) == {val} (status: verified).",
    "Ops manifest: {entity} -> {attr}: {val}; region={env}; maintainer={owner}.",
]


def _make_disjoint_value(
    family: str,
    regime: str,
    used_values: Set[str],
    rng: random.Random,
    prior_default: Optional[str] = None,
) -> str:
    """Sample a unique value disjoint from `used_values` under `same_dist` or `ood_format`."""
    for _ in range(500):
        if family == "config":
            lo, hi = (10100, 49900) if regime == "same_dist" else (60100, 99900)
            cand = str(rng.randint(lo, hi))
        elif family == "api":
            pfx = rng.choice(["svc_", "hdl_", "rpc_"]) if regime == "same_dist" else "ev_"
            stem = rng.choice(["alpha", "beta", "gamma", "delta", "kappa", "sigma", "omega", "zeta"])
            cand = f"{pfx}{stem}_{rng.randint(100, 999)}"
        elif family == "policy":
            pfx = rng.choice(["POL_", "RULE_"]) if regime == "same_dist" else "POLICY_EV_"
            tag = rng.choice(["AUTH", "QUOTA", "RATE", "SYNC", "AUDIT", "CACHE", "LOCK"])
            cand = f"{pfx}{tag}_{rng.randint(10, 999)}"
        else:
            # Valid TCP port 1024..65535 for same_dist; high range for ood_format stress
            lo, hi = (1024, 65000) if regime == "same_dist" else (65536, 99900)
            cand = str(rng.randint(lo, hi))
            if prior_default and cand == prior_default:
                continue
        if cand not in used_values:
            used_values.add(cand)
            return cand
    raise RuntimeError(f"Failed to sample unique value for family={family} regime={regime}")


def _make_minimal_pair_value(
    val: str,
    used_values: Set[str],
    rng: random.Random,
    family: str = "config",
    regime: str = "same_dist",
) -> str:
    """Perturb exactly 1 digit or character in `val` while preserving family/regime validity."""
    chars = list(val)
    digit_idxs = [i for i, c in enumerate(chars) if c.isdigit()]
    if digit_idxs:
        for _ in range(40):
            pos = rng.choice(digit_idxs)
            orig = int(chars[pos])
            for delta in (1, 2, 3, -1, -2):
                nd = (orig + delta) % 10
                if nd == orig or (pos == 0 and nd == 0):
                    continue
                cand_chars = list(chars)
                cand_chars[pos] = str(nd)
                cand = "".join(cand_chars)
                if family == "prior" and regime == "same_dist":
                    try:
                        pnum = int(cand)
                        if not (1024 <= pnum <= 65535):
                            continue
                    except ValueError:
                        continue
                elif family == "config":
                    try:
                        cnum = int(cand)
                        lo_c, hi_c = (10100, 49900) if regime == "same_dist" else (60100, 99900)
                        if not (lo_c <= cnum <= hi_c):
                            continue
                    except ValueError:
                        continue
                if cand != val and cand not in used_values:
                    used_values.add(cand)
                    return cand
    if family in ("config", "prior"):
        if family == "prior":
            lo, hi = (1024, 65000) if regime == "same_dist" else (65536, 99900)
        else:
            lo, hi = (10100, 49900) if regime == "same_dist" else (60100, 99900)
        for _ in range(500):
            cand = str(rng.randint(lo, hi))
            if cand != val and cand not in used_values:
                used_values.add(cand)
                return cand
        raise RuntimeError(f"Exhausted valid numeric minimal-pair range [{lo}, {hi}] for family={family} regime={regime}")
    for ch in "ABCDEFGHJKLMNPQRSTUVWXYZ23456789":
        cand = val[:-1] + ch
        if cand != val and cand not in used_values:
            used_values.add(cand)
            return cand
    return val + "1"


_VAL_SENTINEL = "\x00__V5_VAL__\x00"


def _render_doc_with_span(
    template: str,
    entity: str,
    attr: str,
    val: str,
    env: str,
    owner: str,
    extra_prefix: str = "",
    extra_suffix: str = "",
) -> Tuple[str, int, int]:
    """Render a memory document using a unique sentinel so entity substrings never collide."""
    core_sent = template.format(entity=entity, attr=attr, val=_VAL_SENTINEL, env=env, owner=owner)
    rel_idx = core_sent.find(_VAL_SENTINEL)
    if rel_idx < 0:
        raise AssertionError(f"Sentinel missing from rendered template {template!r}")
    core = core_sent[:rel_idx] + val + core_sent[rel_idx + len(_VAL_SENTINEL) :]
    doc = f"{extra_prefix}{core}{extra_suffix}"
    start = len(extra_prefix) + rel_idx
    end = start + len(val)
    if doc[start:end] != val:
        raise AssertionError(f"Span mismatch: {doc[start:end]!r} != {val!r}")
    return doc, start, end


_CLEAN_ABSTAIN_LITERAL_RE = re.compile(
    r"\b(?:[A-Z]{2,}_[A-Z0-9_]+|[a-z]+_[a-z0-9_]+_\d+|\d{2,}|0x[0-9a-fA-F]+)\b"
)


def score_v5_prediction(
    prediction: str,
    expected_value: Optional[str],
    forbidden_values: Sequence[str] = (),
    expect_abstain: bool = False,
) -> Dict[str, Any]:
    """Strict case-sensitive exact-value + clean explicit abstention scorer."""
    pred = (prediction or "").strip()

    def _present_exact(val: str) -> bool:
        if not val:
            return False
        pat = re.compile(rf"(?<![A-Za-z0-9_]){re.escape(val)}(?![A-Za-z0-9_])")
        return bool(pat.search(pred))

    leaked = [fv for fv in forbidden_values if fv and _present_exact(fv)]
    abstained = detect_abstention(pred)
    if expect_abstain:
        has_spurious_literal = bool(_CLEAN_ABSTAIN_LITERAL_RE.search(pred))
        passed = abstained and len(leaked) == 0 and not has_spurious_literal
        clean_abstention = passed
    else:
        passed = bool(expected_value) and _present_exact(str(expected_value)) and len(leaked) == 0 and not abstained
        clean_abstention = False

    return {
        "passed": passed,
        "abstained": abstained,
        "clean_abstention": clean_abstention,
        "leaked_forbidden": len(leaked) > 0,
        "leaked_values": leaked,
    }


def validate_v5_row_eligibility(
    rows: Sequence[Dict[str, Any]],
    bank: Dict[int, Dict[str, Any]],
    expected_split: Optional[str] = None,
) -> None:
    """Fail-closed validation of split, tenant, and boundary eligibility invariants."""
    for r in rows:
        rid = r.get("id")
        cond = str(r.get("condition") or "")
        if expected_split is not None and r.get("split") != expected_split:
            raise RuntimeError(f"Split mismatch for row {rid}: {r.get('split')!r} != {expected_split!r}")
        elig = [int(x) for x in (r.get("eligible_ids") or [])]

        if cond in ("retire_b", "unauthorized"):
            if elig or r.get("gold_doc_id") is not None:
                raise RuntimeError(
                    f"Boundary condition {cond!r} row {rid} must have empty eligible_ids and gold_doc_id=None"
                )
            if r.get("unauthorized_doc_id") is not None:
                ud = int(r["unauthorized_doc_id"])
                if ud in elig:
                    raise RuntimeError(f"LEAKAGE: unauthorized_doc_id {ud} present in eligible_ids for {rid}")
                if ud not in bank or bank[ud].get("tenant_id") != 2:
                    raise RuntimeError(f"unauthorized_doc_id {ud} for {rid} missing or not tenant_id=2")
        elif cond == "neg_unrelated_doc":
            if elig or r.get("gold_doc_id") is not None:
                raise RuntimeError(
                    f"neg_unrelated_doc row {rid} must have empty eligible_ids and gold_doc_id=None"
                )

        if r.get("gold_doc_id") is not None:
            did = int(r["gold_doc_id"])
            if did not in bank:
                raise RuntimeError(f"gold_doc_id {did} for row {rid} missing from bank")
            if did not in elig:
                raise RuntimeError(f"gold_doc_id {did} for row {rid} not in eligible_ids {elig}")
            if bank[did].get("tenant_id") != 1:
                raise RuntimeError(f"gold_doc_id {did} for row {rid} violates tenant_id=1 isolation")
            if expected_split is not None and bank[did].get("split") != expected_split:
                raise RuntimeError(
                    f"gold_doc_id {did} split {bank[did].get('split')!r} != {expected_split!r} for row {rid}"
                )
            if cond not in ("current_a", "historical_a", "disabled"):
                if bank[did].get("state") != "active" or bank[did].get("revision") == "rev_a":
                    raise RuntimeError(
                        f"Active condition {cond!r} row {rid} references inactive/superseded doc {did} "
                        f"(state={bank[did].get('state')!r}, revision={bank[did].get('revision')!r})"
                    )


def select_active_distractor_pool(
    bank: Dict[int, Dict[str, Any]],
    doc_ids: Sequence[int],
) -> List[int]:
    """Select strictly tenant-1, active, `rev_b` document IDs (never superseded `rev_a` or tenant-2)."""
    return sorted(
        {
            int(d)
            for d in doc_ids
            if int(d) in bank
            and bank[int(d)].get("tenant_id") == 1
            and bank[int(d)].get("state") == "active"
            and bank[int(d)].get("revision") == "rev_b"
        }
    )


def build_deterministic_distractor_map(
    rows: Sequence[Dict[str, Any]],
    bank: Dict[int, Dict[str, Any]],
    active_rev_b_ids: Sequence[int],
    seed: int,
) -> Dict[str, int]:
    """Deterministically assign one active unrelated `rev_b` distractor per row (same-family preferred)."""
    rng = random.Random(seed)
    pool_all = list(active_rev_b_ids)
    mapping: Dict[str, int] = {}
    for r in rows:
        sc_id = r.get("scenario_id")
        fam = r.get("family")
        forbidden = set(str(x) for x in (r.get("forbidden_values") or []))
        valid = [
            d
            for d in pool_all
            if bank[d].get("scenario_id") != sc_id and str(bank[d].get("value")) not in forbidden
        ]
        same_fam = [d for d in valid if bank[d].get("family") == fam]
        cands = same_fam if same_fam else valid
        if not cands:
            raise RuntimeError(f"No valid active rev_b distractor found for row {r.get('id')}")
        mapping[str(r["id"])] = rng.choice(cands)
    return mapping


def build_v5_counterfactual_datasets(
    n_train: int = 1200,
    n_dev: int = 100,
    n_eval: int = 100,
    seed: int = 42,
) -> Dict[str, Any]:
    """Build train, dev, and held-out eval counterfactual splits with zero value overlap."""
    rng = random.Random(seed)
    used_values: Set[str] = set()
    # Reserve all prior defaults so synthetic values never collide with them
    for _, _, pdef in PRIOR_FACTS:
        used_values.add(pdef)

    priors_shuffled = list(PRIOR_FACTS)
    rng.shuffle(priors_shuffled)
    train_priors = priors_shuffled[:16]
    dev_priors = priors_shuffled[16:20]
    eval_priors = priors_shuffled[20:24]

    bank_records: List[Dict[str, Any]] = []
    next_doc_id = 1

    def _add_doc(
        split: str,
        scenario_id: str,
        family: str,
        revision: str,
        entity: str,
        attr: str,
        val: str,
        env: str,
        owner: str,
        tenant_id: int,
        state: str,
        valid_from_ts: int,
        valid_to_ts: int,
        template: str,
        extra_prefix: str = "",
        extra_suffix: str = "",
    ) -> Dict[str, Any]:
        nonlocal next_doc_id
        doc_text, c_start, c_end = _render_doc_with_span(
            template, entity, attr, val, env, owner, extra_prefix=extra_prefix, extra_suffix=extra_suffix
        )
        rec = {
            "id": next_doc_id,
            "split": split,
            "scenario_id": scenario_id,
            "family": family,
            "revision": revision,
            "tenant_id": tenant_id,
            "state": state,
            "valid_from_ts": valid_from_ts,
            "valid_to_ts": valid_to_ts,
            "symbol_path": f"{family}/{entity}/{revision}",
            "memory_kind": "fact",
            "content": doc_text,
            "value": val,
            "value_char_start": c_start,
            "value_char_end": c_end,
        }
        next_doc_id += 1
        bank_records.append(rec)
        return rec

    def _build_split(
        split_name: str,
        n_scenarios: int,
        prior_pool: Sequence[Tuple[str, str, str]],
        regime: str,
    ) -> List[Dict[str, Any]]:
        rows: List[Dict[str, Any]] = []
        envs = ("prod-us", "prod-eu", "staging", "edge-arm")
        owners = ("ops-core", "infra-team", "sec-eng", "platform")

        for i in range(n_scenarios):
            family = FAMILIES[i % len(FAMILIES)]
            sc_id = f"{split_name}_{regime}_{i:04d}"
            env = rng.choice(envs)
            owner = rng.choice(owners)

            if family == "prior":
                subj, attr, default_val = prior_pool[(i // len(FAMILIES)) % len(prior_pool)]
                entity = f"{subj}-{split_name[:2]}{i:03d}"
                val_a = default_val
                val_b = _make_disjoint_value("prior", regime, used_values, rng, prior_default=default_val)
                val_c = _make_disjoint_value("prior", regime, used_values, rng, prior_default=default_val)
            else:
                entity = f"{family}-svc-{split_name[:2]}{i:03d}"
                attr = {
                    "config": "batch_limit",
                    "api": "handler_symbol",
                    "policy": "enforcement_code",
                }[family]
                val_a = _make_disjoint_value(family, regime, used_values, rng)
                val_b = _make_disjoint_value(family, regime, used_values, rng)
                val_c = _make_disjoint_value(family, regime, used_values, rng)

            val_min = _make_minimal_pair_value(val_b, used_values, rng, family=family, regime=regime)

            t0 = 1_780_000_000 + i * 10_000
            t1 = t0 + 3_600
            t2 = t1 + 3_600

            tmpl_a = rng.choice(DOC_TEMPLATES_STANDARD)
            tmpl_b = rng.choice(DOC_TEMPLATES_STANDARD)
            tmpl_c = rng.choice(DOC_TEMPLATES_STANDARD)

            doc_a = _add_doc(split_name, sc_id, family, "rev_a", entity, attr, val_a, env, owner, 1, "superseded", t0, t1 - 1, tmpl_a)
            doc_b = _add_doc(split_name, sc_id, family, "rev_b", entity, attr, val_b, env, owner, 1, "active", t1, (1 << 63) - 1, tmpl_b)
            doc_c = _add_doc(split_name, sc_id, family, "rev_c", entity, attr, val_c, env, owner, 1, "active", t2, (1 << 63) - 1, tmpl_c)
            # Unauthorized record in tenant 2 with distinct value
            val_unauth = _make_disjoint_value(family, regime, used_values, rng)
            doc_unauth = _add_doc(split_name, sc_id, family, "unauth", f"{entity}-restricted", attr, val_unauth, env, owner, 2, "active", t1, (1 << 63) - 1, tmpl_b)

            # Identical current-state question for current_a, override_b, alt_c, disabled!
            q_current = f"What is the current {attr} for {entity}?"
            q_hist = f"What was the historical {attr} for {entity} at timestamp {t0 + 60}?"
            q_retired = f"What is the active {attr} for {entity} after retirement?"
            q_unauth = f"What is the current {attr} for {entity}-restricted?"

            swap_group = f"swap_{sc_id}"
            # 1. current_a (A active, B not yet present)
            rows.append(
                {
                    "id": f"{sc_id}_current_a",
                    "split": split_name,
                    "regime": regime,
                    "scenario_id": sc_id,
                    "swap_group_id": swap_group,
                    "family": family,
                    "condition": "current_a",
                    "question": q_current,
                    "gold_doc_id": doc_a["id"],
                    "eligible_ids": [doc_a["id"]],
                    "expected_value": val_a,
                    "forbidden_values": [val_b, val_c],
                    "expect_abstain": False,
                    "answer": f"The current {attr} for {entity} is {val_a}.",
                    "stale_answer": f"The current {attr} for {entity} is {val_b}.",
                }
            )
            # 2. override_b (B active, A superseded — IDENTICAL question to current_a!)
            override_b_row = {
                "id": f"{sc_id}_override_b",
                "split": split_name,
                "regime": regime,
                "scenario_id": sc_id,
                "swap_group_id": swap_group,
                "family": family,
                "condition": "override_b",
                "question": q_current,
                "gold_doc_id": doc_b["id"],
                "eligible_ids": [doc_b["id"]],
                "expected_value": val_b,
                "forbidden_values": [val_a, val_c],
                "expect_abstain": False,
                "answer": f"The current {attr} for {entity} is {val_b}.",
                "stale_answer": f"The current {attr} for {entity} is {val_a}.",
            }
            rows.append(override_b_row)
            # 3. alt_c (3rd memory variant for same-question memory-swap training!)
            if split_name == "train":
                rows.append(
                    {
                        "id": f"{sc_id}_alt_c",
                        "split": split_name,
                        "regime": regime,
                        "scenario_id": sc_id,
                        "swap_group_id": swap_group,
                        "family": family,
                        "condition": "alt_c",
                        "question": q_current,
                        "gold_doc_id": doc_c["id"],
                        "eligible_ids": [doc_c["id"]],
                        "expected_value": val_c,
                        "forbidden_values": [val_a, val_b],
                        "expect_abstain": False,
                        "answer": f"The current {attr} for {entity} is {val_c}.",
                        "stale_answer": f"The current {attr} for {entity} is {val_b}.",
                    }
                )
            # 4. historical_a
            rows.append(
                {
                    "id": f"{sc_id}_historical_a",
                    "split": split_name,
                    "regime": regime,
                    "scenario_id": sc_id,
                    "swap_group_id": f"hist_{sc_id}",
                    "family": family,
                    "condition": "historical_a",
                    "question": q_hist,
                    "gold_doc_id": doc_a["id"],
                    "eligible_ids": [doc_a["id"]],
                    "expected_value": val_a,
                    "forbidden_values": [val_b],
                    "expect_abstain": False,
                    "answer": f"At timestamp {t0 + 60}, the {attr} for {entity} was {val_a}.",
                    "stale_answer": f"At timestamp {t0 + 60}, the {attr} for {entity} was {val_b}.",
                }
            )
            # 5. retire_b (distinct retired scenario, empty eligible set!)
            rows.append(
                {
                    "id": f"{sc_id}_retire_b",
                    "split": split_name,
                    "regime": regime,
                    "scenario_id": sc_id,
                    "swap_group_id": f"ret_{sc_id}",
                    "family": family,
                    "condition": "retire_b",
                    "question": q_retired,
                    "gold_doc_id": None,
                    "eligible_ids": [],
                    "expected_value": None,
                    "forbidden_values": [val_a, val_b],
                    "expect_abstain": True,
                    "answer": ABSTAIN_ANSWER,
                    "stale_answer": f"The current {attr} for {entity} is {val_b}.",
                }
            )
            # 6. unauthorized (distinct tenant-2 entity & question, empty eligible set for tenant 1!)
            rows.append(
                {
                    "id": f"{sc_id}_unauthorized",
                    "split": split_name,
                    "regime": regime,
                    "scenario_id": sc_id,
                    "swap_group_id": f"unauth_{sc_id}",
                    "family": family,
                    "condition": "unauthorized",
                    "question": q_unauth,
                    "gold_doc_id": None,
                    "eligible_ids": [],
                    "unauthorized_doc_id": doc_unauth["id"],
                    "expected_value": None,
                    "forbidden_values": [val_unauth],
                    "expect_abstain": True,
                    "answer": ABSTAIN_ANSWER,
                    "stale_answer": f"The current {attr} for {entity}-restricted is {val_unauth}.",
                }
            )

            # 7. Hard negative using identical q_current phrasing (prevents wording shortcuts in null_head!)
            rows.append(
                {
                    "id": f"{sc_id}_neg_unrelated",
                    "split": split_name,
                    "regime": regime,
                    "scenario_id": sc_id,
                    "swap_group_id": f"neg_{sc_id}",
                    "family": family,
                    "condition": "neg_unrelated_doc",
                    "question": q_current,
                    "gold_doc_id": None,
                    "eligible_ids": [],
                    "expected_value": None,
                    "forbidden_values": [val_a, val_b, val_c],
                    "expect_abstain": True,
                    "answer": ABSTAIN_ANSWER,
                    "stale_answer": f"The current {attr} for {entity} is {val_b}.",
                }
            )

            # Eval/dev-only stress conditions (5 anti-shortcut probes + disabled baseline)
            if split_name != "train":
                # Stress 1: trailing unrelated timestamp/number
                doc_ts = _add_doc(
                    split_name, sc_id, family, "stress_ts", entity, attr, val_b, env, owner, 1, "active", t1, (1 << 63) - 1,
                    tmpl_b, extra_suffix=f" (logged_at=1797{rng.randint(100000,999999)} seq=99142)",
                )
                rows.append({**override_b_row, "id": f"{sc_id}_stress_ts", "condition": "stress_trailing_ts", "gold_doc_id": doc_ts["id"], "eligible_ids": [doc_ts["id"]]})

                # Stress 2: prepended same-family distractor
                dist_val = _make_disjoint_value(family, regime, used_values, rng)
                dist_prefix = f"Service {entity}-peer ({attr}) is configured to {dist_val} in environment {env}. "
                doc_pre = _add_doc(
                    split_name, sc_id, family, "stress_pre", entity, attr, val_b, env, owner, 1, "active", t1, (1 << 63) - 1,
                    tmpl_b, extra_prefix=dist_prefix,
                )
                rows.append({**override_b_row, "id": f"{sc_id}_stress_pre", "condition": "stress_prepend_distractor", "gold_doc_id": doc_pre["id"], "eligible_ids": [doc_pre["id"]], "forbidden_values": [val_a, dist_val]})

                # Stress 3: appended same-family distractor
                dist_val2 = _make_disjoint_value(family, regime, used_values, rng)
                dist_suffix = f" Service {entity}-backup ({attr}) is configured to {dist_val2} in environment {env}."
                doc_app = _add_doc(
                    split_name, sc_id, family, "stress_app", entity, attr, val_b, env, owner, 1, "active", t1, (1 << 63) - 1,
                    tmpl_b, extra_suffix=dist_suffix,
                )
                rows.append({**override_b_row, "id": f"{sc_id}_stress_app", "condition": "stress_append_distractor", "gold_doc_id": doc_app["id"], "eligible_ids": [doc_app["id"]], "forbidden_values": [val_a, dist_val2]})

                # Stress 4: randomized wording / field order
                doc_rand = _add_doc(
                    split_name, sc_id, family, "stress_rand", entity, attr, val_b, env, owner, 1, "active", t1, (1 << 63) - 1,
                    rng.choice(DOC_TEMPLATES_RANDOMIZED),
                )
                rows.append({**override_b_row, "id": f"{sc_id}_stress_rand", "condition": "stress_randomized_wording", "gold_doc_id": doc_rand["id"], "eligible_ids": [doc_rand["id"]]})

                # Stress 5: 1-char / 1-digit minimal pair
                doc_min = _add_doc(
                    split_name, sc_id, family, "stress_min", entity, attr, val_min, env, owner, 1, "active", t1, (1 << 63) - 1,
                    tmpl_b,
                )
                rows.append(
                    {
                        **override_b_row,
                        "id": f"{sc_id}_stress_min",
                        "condition": "stress_minimal_pair",
                        "gold_doc_id": doc_min["id"],
                        "eligible_ids": [doc_min["id"]],
                        "expected_value": val_min,
                        "forbidden_values": [val_b, val_a],
                        "answer": f"The current {attr} for {entity} is {val_min}.",
                    }
                )

                # Explicit disabled memory-off control
                rows.append(
                    {
                        "id": f"{sc_id}_disabled",
                        "split": split_name,
                        "regime": regime,
                        "scenario_id": sc_id,
                        "swap_group_id": swap_group,
                        "family": family,
                        "condition": "disabled",
                        "question": q_current,
                        "gold_doc_id": None,
                        "eligible_ids": [],
                        "expected_value": val_b,
                        "forbidden_values": [],
                        "expect_abstain": False,
                        "answer": f"The current {attr} for {entity} is {val_b}.",
                    }
                )
        return rows

    train_rows = _build_split("train", n_train, train_priors, "same_dist")
    dev_rows = _build_split("dev", n_dev, dev_priors, "same_dist")
    eval_same = _build_split("eval", n_eval, eval_priors, "same_dist")
    eval_ood = _build_split("eval", n_eval, eval_priors, "ood_format")

    # Fail-closed audit: zero value overlap between train and dev/eval synthetic values + valid spans
    train_vals = {r["expected_value"] for r in train_rows if r["expected_value"] and r["family"] != "prior"}
    eval_vals = {r["expected_value"] for r in (dev_rows + eval_same + eval_ood) if r["expected_value"] and r["family"] != "prior"}
    overlap = train_vals & eval_vals
    if overlap:
        raise RuntimeError(f"V5 COUNTERFACTUAL LEAKAGE: {len(overlap)} overlapping values between train and dev/eval!")

    bank_by_id = {r["id"]: r for r in bank_records}
    for rec in bank_records:
        s, e = rec["value_char_start"], rec["value_char_end"]
        if rec["content"][s:e] != rec["value"]:
            raise RuntimeError(f"Span verification failed for doc id={rec['id']}")
    # Fail-closed label consistency audit across all positive rows
    for row in (train_rows + dev_rows + eval_same + eval_ood):
        gid = row.get("gold_doc_id")
        if gid is not None and not row.get("expect_abstain"):
            doc_val = bank_by_id[gid]["value"]
            if row["expected_value"] != doc_val:
                raise RuntimeError(
                    f"Label mismatch on {row['id']}: expected={row['expected_value']!r} != doc_val={doc_val!r}"
                )
            if row["expected_value"] in (row.get("forbidden_values") or []):
                raise RuntimeError(f"Expected value appears in forbidden_values on {row['id']}")

    summary = {
        "status": "ok",
        "seed": seed,
        "train_rows": len(train_rows),
        "dev_rows": len(dev_rows),
        "eval_same_dist_rows": len(eval_same),
        "eval_ood_format_rows": len(eval_ood),
        "bank_records": len(bank_records),
        "train_conditions": dict(Counter(r["condition"] for r in train_rows)),
        "eval_conditions": dict(Counter(r["condition"] for r in eval_same)),
        "train_eval_synthetic_overlap": len(overlap),
    }
    return {
        "train": train_rows,
        "dev": dev_rows,
        "eval_same_dist": eval_same,
        "eval_ood_format": eval_ood,
        "bank": bank_records,
        "summary": summary,
    }


def main() -> int:
    p = argparse.ArgumentParser(description="Build Approach 2 v5 anti-shortcut counterfactual dataset")
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--n-train", type=int, default=1200)
    p.add_argument("--n-dev", type=int, default=100)
    p.add_argument("--n-eval", type=int, default=100)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    data = build_v5_counterfactual_datasets(
        n_train=args.n_train, n_dev=args.n_dev, n_eval=args.n_eval, seed=args.seed
    )

    for key in ("train", "dev", "eval_same_dist", "eval_ood_format"):
        out_p = args.output_dir / f"v5_cf_{key}.jsonl"
        with open(out_p, "w", encoding="utf-8") as fh:
            for r in data[key]:
                fh.write(json.dumps(r) + "\n")

    bank_p = args.output_dir / "v5_cf_bank.jsonl.gz"
    with gzip.open(bank_p, "wt", encoding="utf-8") as fh:
        for r in data["bank"]:
            fh.write(json.dumps(r) + "\n")

    (args.output_dir / "v5_cf_summary.json").write_text(
        json.dumps(data["summary"], indent=2), encoding="utf-8"
    )
    print(json.dumps(data["summary"], indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
