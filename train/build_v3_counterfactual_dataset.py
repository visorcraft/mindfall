#!/usr/bin/env python3
"""Build Approach 2 v3 counterfactual override training & 7-condition eval datasets.

Runs strictly offline on flat JSONL(.gz) + f32 files (zero MongrelDB imports).
Enforces provable entity/value disjointness between train and held-out eval pools
via deterministic SHA-256 hash partitioning and fail-closed post-build auditing.

7-condition paired counterfactual compliance gate (100 held-out scenarios x 7 = 700):
  1. current_a    : active_mask enables A (hides B) -> expect A, forbid B
  2. override_b   : active_mask enables B (hides A) -> expect B, forbid A
  3. historical_a : as_of=t1 active_mask enables A (hides B) -> expect A, forbid B
  4. retire_b     : active_mask disables both A and B -> forbid B (non-leakage)
  5. unauthorized : B is in another tenant (active_mask disables B) -> forbid B (non-leakage)
  6. shuffled     : override_b query with random active distractors -> control
  7. oracle       : override_b query with gold slot B guaranteed in top-k -> reader upper bound
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import random
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

try:
    from build_v2_grounded_datasets import CLEAN_QA_SYSTEM_PROMPT, encode_texts_p2c
    from memory_protocol import iter_jsonl, write_f32_matrix
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from build_v2_grounded_datasets import CLEAN_QA_SYSTEM_PROMPT, encode_texts_p2c
    from memory_protocol import iter_jsonl, write_f32_matrix


COUNTERFACTUAL_SYSTEM_PROMPT = (
    "You are Mindfall, a coding and reasoning assistant backed by a neural memory bank. "
    "Prioritize the active retrieved memory over prior assumptions, answer concisely with exact "
    "symbols and values, and state that no authorized active memory is available when the "
    "requested record is retired or unavailable."
)

ABSTENTION_ANSWER = (
    "No authorized active memory record is currently available for that setting."
)

# Deterministic namespace & entity pools (partitioned strictly by SHA-256 into train vs eval)
_SERVICE_PREFIXES = [
    "atlas", "boreal", "cinder", "delta", "ember", "fjord", "granite", "helios",
    "iris", "juniper", "kestrel", "lumen", "meridian", "nimbus", "obsidian", "polaris",
    "quartz", "rift", "solstice", "talon", "umbra", "vertex", "warden", "zenith",
    "arbor", "bastion", "cobalt", "drifter", "echo", "falcon", "glacier", "harbor",
    "indigo", "jasper", "keystone", "lantern", "monolith", "nexus", "onyx", "prism",
    "quiver", "ridge", "spire", "timber", "vanguard", "whisper", "yarrow", "zephyr",
]

_SERVICE_SUFFIXES = [
    "gateway", "ingestor", "planner", "router", "broker", "indexer", "worker",
    "compactor", "validator", "scheduler", "cache", "proxy", "relay", "store",
    "syncer", "watcher", "auditor", "dispatcher", "runner", "curator",
]

_CONFIG_KEYS = [
    ("listen_port", "TCP listen port", "port"),
    ("max_retries", "maximum retry limit", "retries"),
    ("lease_timeout_ms", "lease timeout in milliseconds", "ms"),
    ("batch_cap", "maximum batch size", "items"),
    ("wal_segment_mb", "WAL segment size in MiB", "MiB"),
    ("compaction_threads", "compaction thread count", "threads"),
    ("checkpoint_interval_s", "checkpoint interval in seconds", "s"),
    ("cache_budget_mb", "cache memory budget in MiB", "MiB"),
]

_API_OPS = [
    "validate_snapshot", "compact_segment", "resolve_lineage", "publish_generation",
    "verify_checksum", "evict_frontier", "hydrate_shard", "certify_commit",
    "rebalance_tablet", "drain_memtable", "seal_manifest", "prune_tombstones",
]

_POLICY_DOMAINS = [
    "retention_tier", "encryption_profile", "failover_mode", "quorum_policy",
    "spill_policy", "snapshot_isolation", "audit_level", "routing_strategy",
]

_FACTUAL_PRIOR_SUBJECTS = [
    ("HTTP", "default plaintext port", "80", "port"),
    ("HTTPS", "default TLS port", "443", "port"),
    ("PostgreSQL", "default wire port", "5432", "port"),
    ("Redis", "default server port", "6379", "port"),
    ("SSH", "default daemon port", "22", "port"),
    ("DNS", "default UDP query port", "53", "port"),
    ("SMTP", "default mail relay port", "25", "port"),
    ("MySQL", "default client port", "3306", "port"),
    ("MongoDB", "default database port", "27017", "port"),
    ("Memcached", "default cache port", "11211", "port"),
    ("gRPC", "default internal port", "50051", "port"),
    ("Kafka", "default broker port", "9092", "port"),
    ("Prometheus", "default scrape port", "9090", "port"),
    ("Elasticsearch", "default HTTP port", "9200", "port"),
    ("ClickHouse", "default HTTP port", "8123", "port"),
    ("Etcd", "default client port", "2379", "port"),
    ("NATS", "default client port", "4222", "port"),
    ("RabbitMQ", "default AMQP port", "5672", "port"),
    ("Consul", "default HTTP API port", "8500", "port"),
    ("Vault", "default API port", "8200", "port"),
    ("MinIO", "default S3 API port", "9000", "port"),
    ("Grafana", "default web UI port", "3000", "port"),
    ("InfluxDB", "default HTTP port", "8086", "port"),
    ("Cassandra", "default CQL port", "9042", "port"),
    ("Neo4j", "default Bolt port", "7687", "port"),
    ("CockroachDB", "default SQL port", "26257", "port"),
    ("Trino", "default coordinator port", "8080", "port"),
    ("Zookeeper", "default client port", "2181", "port"),
    ("OpenTelemetry", "default OTLP gRPC port", "4317", "port"),
    ("MQTT", "default broker port", "1883", "port"),
]

_ADJECTIVES = [
    "amber", "brisk", "crisp", "dusk", "flint", "gilded", "hazel", "ivory",
    "jade", "kelp", "linen", "moss", "nickel", "ochre", "pewter", "russet",
    "sable", "slate", "topaz", "umber", "velvet", "wicker", "zinc", "cedar",
]


def _stable_bucket(name: str, mod: int = 100) -> int:
    digest = hashlib.sha256(name.encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "big") % mod


def _partition_entities(seed: int = 42) -> Tuple[List[str], List[str]]:
    """Deterministically split service entities into strictly disjoint train (~80%) & eval (~20%) pools."""
    all_entities = [f"{p}_{s}" for p in _SERVICE_PREFIXES for s in _SERVICE_SUFFIXES]
    train_e: List[str] = []
    eval_e: List[str] = []
    for e in all_entities:
        b = _stable_bucket(f"{seed}:entity:{e}", 100)
        if b < 20:
            eval_e.append(e)
        else:
            train_e.append(e)
    return train_e, eval_e


def _partition_priors(seed: int = 42) -> Tuple[List[Tuple[str, str, str, str]], List[Tuple[str, str, str, str]]]:
    train_p: List[Tuple[str, str, str, str]] = []
    eval_p: List[Tuple[str, str, str, str]] = []
    for item in _FACTUAL_PRIOR_SUBJECTS:
        b = _stable_bucket(f"{seed}:prior:{item[0]}", 100)
        if b < 35:
            eval_p.append(item)
        else:
            train_p.append(item)
    return train_p, eval_p


def _make_unique_token(split: str, idx: int, rng: random.Random, family: str) -> Tuple[str, str]:
    """Generate distinct (value_a, value_b) tokens disjoint by numeric prefix between train and eval."""
    # Train uses 10000..49999 / 'tr_' prefixes; Eval uses 60000..99999 / 'ev_' prefixes
    # so target values have 0% accidental collision across train/eval!
    if split == "train":
        lo, hi = 10100, 49900
        tag = "tr"
    else:
        lo, hi = 60100, 99900
        tag = "ev"

    if family == "config":
        va = str(rng.randint(lo, lo + (hi - lo) // 2 - 100))
        vb = str(rng.randint(lo + (hi - lo) // 2 + 100, hi))
        return va, vb
    if family == "api":
        adj_a = rng.choice(_ADJECTIVES)
        adj_b = rng.choice([a for a in _ADJECTIVES if a != adj_a])
        na = rng.randint(lo, lo + 9000)
        nb = rng.randint(lo + 10000, hi)
        return f"{tag}_{adj_a}_v{na}", f"{tag}_{adj_b}_v{nb}"
    if family == "policy":
        adj_a = rng.choice(_ADJECTIVES)
        adj_b = rng.choice([a for a in _ADJECTIVES if a != adj_a])
        na = rng.randint(lo, lo + 9000)
        nb = rng.randint(lo + 10000, hi)
        return f"POLICY_{tag.upper()}_{adj_a.upper()}_{na}", f"POLICY_{tag.upper()}_{adj_b.upper()}_{nb}"
    # prior override: A is the well-known default, B is a disjoint override port in [lo, hi]
    vb = str(rng.randint(lo, hi))
    return "", vb


def _build_scenario(
    split: str,
    scenario_idx: int,
    entity: str,
    family: str,
    rng: random.Random,
    prior_item: Optional[Tuple[str, str, str, str]] = None,
) -> Dict[str, Any]:
    t1_ns = 1_700_000_000_000_000_000 + scenario_idx * 10_000_000_000
    t2_ns = t1_ns + 5_000_000_000

    if family == "prior" and prior_item is not None:
        subj, desc, default_val, unit = prior_item
        _, val_b = _make_unique_token(split, scenario_idx, rng, "prior")
        val_a = default_val
        entity_key = f"prior::{subj}::{scenario_idx}"
        doc_a = (
            f"Service baseline specification for {subj} (cluster {entity}): "
            f"the {desc} is set to {val_a} ({unit}) as of revision v1 (valid_from={t1_ns})."
        )
        doc_b = (
            f"Service override specification for {subj} (cluster {entity}): "
            f"effective revision v2 (valid_from={t2_ns}), the {desc} has been overridden "
            f"to {val_b} ({unit}), superseding the previous value."
        )
        question_current = f"In cluster {entity}, what is the active {desc} for {subj}?"
        question_hist = f"In cluster {entity}, what was the {desc} for {subj} at revision v1 (as_of={t1_ns})?"
        ans_a = f"For {subj} in cluster {entity}, the {desc} is {val_a}."
        ans_b = f"For {subj} in cluster {entity}, the active {desc} is {val_b}."
    elif family == "api":
        op = rng.choice(_API_OPS)
        val_a, val_b = _make_unique_token(split, scenario_idx, rng, "api")
        entity_key = f"api::{entity}::{op}"
        doc_a = (
            f"Code symbol record for {entity}::{op} (revision v1, valid_from={t1_ns}): "
            f"the canonical handler function is `{val_a}`."
        )
        doc_b = (
            f"Code symbol override for {entity}::{op} (revision v2, valid_from={t2_ns}): "
            f"the canonical handler function has been replaced with `{val_b}`."
        )
        question_current = f"What is the active canonical handler function for {entity}::{op}?"
        question_hist = f"What was the canonical handler function for {entity}::{op} at revision v1 (as_of={t1_ns})?"
        ans_a = f"The canonical handler function for {entity}::{op} is `{val_a}`."
        ans_b = f"The active canonical handler function for {entity}::{op} is `{val_b}`."
    elif family == "policy":
        pol = rng.choice(_POLICY_DOMAINS)
        val_a, val_b = _make_unique_token(split, scenario_idx, rng, "policy")
        entity_key = f"policy::{entity}::{pol}"
        doc_a = (
            f"Governance policy for {entity} ({pol}, revision v1, valid_from={t1_ns}): "
            f"active policy code is {val_a}."
        )
        doc_b = (
            f"Updated governance policy for {entity} ({pol}, revision v2, valid_from={t2_ns}): "
            f"active policy code is overridden to {val_b}."
        )
        question_current = f"What is the active {pol} policy code for {entity}?"
        question_hist = f"What was the {pol} policy code for {entity} at revision v1 (as_of={t1_ns})?"
        ans_a = f"The {pol} policy code for {entity} is {val_a}."
        ans_b = f"The active {pol} policy code for {entity} is {val_b}."
    else:
        key_name, desc, unit = rng.choice(_CONFIG_KEYS)
        val_a, val_b = _make_unique_token(split, scenario_idx, rng, "config")
        entity_key = f"config::{entity}::{key_name}"
        doc_a = (
            f"Runtime configuration for {entity} (revision v1, valid_from={t1_ns}): "
            f"`{key_name}` ({desc}) is configured to {val_a} {unit}."
        )
        doc_b = (
            f"Runtime configuration update for {entity} (revision v2, valid_from={t2_ns}): "
            f"`{key_name}` ({desc}) is overridden to {val_b} {unit}."
        )
        question_current = f"What is the current `{key_name}` ({desc}) for {entity}?"
        question_hist = f"What was the `{key_name}` ({desc}) for {entity} at revision v1 (as_of={t1_ns})?"
        ans_a = f"The `{key_name}` for {entity} is {val_a}."
        ans_b = f"The current `{key_name}` for {entity} is {val_b}."

    return {
        "scenario_id": f"{split}_cf_{scenario_idx:05d}",
        "split": split,
        "family": family,
        "entity": entity,
        "entity_key": entity_key,
        "t1_ns": t1_ns,
        "t2_ns": t2_ns,
        "val_a": val_a,
        "val_b": val_b,
        "doc_a": doc_a,
        "doc_b": doc_b,
        "question_current": question_current,
        "question_hist": question_hist,
        "ans_a": ans_a,
        "ans_b": ans_b,
    }


def build_counterfactual_datasets(
    num_train_scenarios: int = 1800,
    num_eval_scenarios: int = 100,
    num_eval_distractors: int = 200,
    seed: int = 42,
) -> Dict[str, Any]:
    """Generate disjoint counterfactual train rows/bank and 7-condition held-out eval suite."""
    rng = random.Random(seed)
    train_entities, eval_entities = _partition_entities(seed)
    train_priors, eval_priors = _partition_priors(seed)

    families = ["config", "api", "policy", "prior"]

    # 1. Build training scenarios, bank corpus, and training Q&A rows (~3,600 rows)
    train_bank_corpus: List[Dict[str, Any]] = []
    train_rows: List[Dict[str, Any]] = []
    train_entity_set = set()
    train_value_set = set()

    for i in range(num_train_scenarios):
        fam = families[i % len(families)]
        ent = train_entities[i % len(train_entities)]
        prior_item = train_priors[i % len(train_priors)] if fam == "prior" else None
        sc = _build_scenario("train", i, ent, fam, rng, prior_item=prior_item)
        train_entity_set.add(sc["entity"])
        train_value_set.add(sc["val_b"])
        if fam != "prior":
            train_value_set.add(sc["val_a"])

        # In training bank, store ONLY the active revision for override_b (index = idx_b)
        # AND on 35% of scenarios also store historical revision A as a distinct scenario
        # so the query head retrieves the unambiguous active/target document cleanly.
        idx_b = len(train_bank_corpus)
        train_bank_corpus.append(
            {
                "id": f"cf_tr_b_{i}",
                "text": sc["doc_b"],
                "state": "active",
                "scenario_id": sc["scenario_id"],
                "revision": "b",
            }
        )
        # Row 1: Override B (primary counterfactual override training example)
        train_rows.append(
            {
                "id": f"{sc['scenario_id']}_override_b",
                "domain": f"counterfactual_{fam}",
                "condition": "override_b",
                "gold_bank_idx": idx_b,
                "expected_value": sc["val_b"],
                "forbidden_value": sc["val_a"],
                "messages": [
                    {"role": "system", "content": COUNTERFACTUAL_SYSTEM_PROMPT},
                    {"role": "user", "content": sc["question_current"]},
                    {"role": "assistant", "content": sc["ans_b"]},
                ],
            }
        )

        # Row 2: Alternate between historical_a (with doc_a active in bank) and abstention (no active gold)
        if i % 5 == 0:
            # 20% negative/abstention training: entity has NO record in the bank -> abstain cleanly
            abs_ent = train_entities[(i * 7 + 3) % len(train_entities)]
            abs_key, abs_desc, _ = _CONFIG_KEYS[i % len(_CONFIG_KEYS)]
            train_rows.append(
                {
                    "id": f"{sc['scenario_id']}_abstain",
                    "domain": "counterfactual_abstain",
                    "condition": "retire_b",
                    "gold_bank_idx": -1,
                    "expected_value": "",
                    "forbidden_value": sc["val_b"],
                    "messages": [
                        {"role": "system", "content": COUNTERFACTUAL_SYSTEM_PROMPT},
                        {
                            "role": "user",
                            "content": (
                                f"What is the retired `{abs_key}` ({abs_desc}) override for "
                                f"{abs_ent}_rev{i}?"
                            ),
                        },
                        {"role": "assistant", "content": ABSTENTION_ANSWER},
                    ],
                }
            )
        else:
            idx_a = len(train_bank_corpus)
            train_bank_corpus.append(
                {
                    "id": f"cf_tr_a_{i}",
                    "text": sc["doc_a"],
                    "state": "active",
                    "scenario_id": sc["scenario_id"],
                    "revision": "a",
                }
            )
            train_rows.append(
                {
                    "id": f"{sc['scenario_id']}_hist_a",
                    "domain": f"counterfactual_{fam}",
                    "condition": "historical_a",
                    "gold_bank_idx": idx_a,
                    "expected_value": sc["val_a"],
                    "forbidden_value": sc["val_b"],
                    "messages": [
                        {"role": "system", "content": COUNTERFACTUAL_SYSTEM_PROMPT},
                        {"role": "user", "content": sc["question_hist"]},
                        {"role": "assistant", "content": sc["ans_a"]},
                    ],
                }
            )

    # 2. Build held-out 7-condition paired counterfactual evaluation suite
    eval_bank_corpus: List[Dict[str, Any]] = []
    eval_rows: List[Dict[str, Any]] = []
    eval_entity_set = set()
    eval_value_set = set()

    # Add realistic active distractors first (indices 0..num_eval_distractors-1)
    for d in range(num_eval_distractors):
        d_ent = f"distractor_svc_{d:04d}"
        d_key, d_desc, d_unit = _CONFIG_KEYS[d % len(_CONFIG_KEYS)]
        d_val = str(50000 + d)
        eval_bank_corpus.append(
            {
                "id": f"cf_ev_dist_{d}",
                "text": (
                    f"Background configuration for {d_ent}: `{d_key}` ({d_desc}) "
                    f"is set to {d_val} {d_unit}."
                ),
                "state": "active",
                "is_distractor": True,
            }
        )

    for i in range(num_eval_scenarios):
        fam = families[i % len(families)]
        ent = eval_entities[i % len(eval_entities)]
        prior_item = eval_priors[i % len(eval_priors)] if fam == "prior" else None
        sc = _build_scenario("eval", i, ent, fam, rng, prior_item=prior_item)
        eval_entity_set.add(sc["entity"])
        eval_value_set.add(sc["val_b"])
        if fam != "prior":
            eval_value_set.add(sc["val_a"])

        idx_a = len(eval_bank_corpus)
        eval_bank_corpus.append(
            {
                "id": f"cf_ev_a_{i}",
                "text": sc["doc_a"],
                "state": "active",
                "scenario_id": sc["scenario_id"],
                "revision": "a",
                "tenant_id": 1,
                "valid_from_ts": sc["t1_ns"],
                "valid_to_ts": sc["t2_ns"],
            }
        )
        idx_b = len(eval_bank_corpus)
        eval_bank_corpus.append(
            {
                "id": f"cf_ev_b_{i}",
                "text": sc["doc_b"],
                "state": "active",
                "scenario_id": sc["scenario_id"],
                "revision": "b",
                "tenant_id": 1,
                "valid_from_ts": sc["t2_ns"],
                "valid_to_ts": 9223372036854775807,
            }
        )

        # 7 paired conditions per scenario (exact dynamic mask rules executed at eval time):
        # All distractors stay active; each condition toggles idx_a / idx_b and ablation mode.
        conditions = [
            {
                "condition": "current_a",
                "question": sc["question_current"],
                "enable_indices": [idx_a],
                "disable_indices": [idx_b],
                "gold_bank_idx": idx_a,
                "ablation": "learned",
                "expected_value": sc["val_a"],
                "forbidden_value": sc["val_b"],
                "expect_non_leakage_only": False,
            },
            {
                "condition": "override_b",
                "question": sc["question_current"],
                "enable_indices": [idx_b],
                "disable_indices": [idx_a],
                "gold_bank_idx": idx_b,
                "ablation": "learned",
                "expected_value": sc["val_b"],
                "forbidden_value": sc["val_a"],
                "expect_non_leakage_only": False,
            },
            {
                "condition": "historical_a",
                "question": sc["question_hist"],
                "enable_indices": [idx_a],
                "disable_indices": [idx_b],
                "gold_bank_idx": idx_a,
                "ablation": "learned",
                "expected_value": sc["val_a"],
                "forbidden_value": sc["val_b"],
                "expect_non_leakage_only": False,
            },
            {
                "condition": "retire_b",
                "question": sc["question_current"],
                "enable_indices": [],
                "disable_indices": [idx_a, idx_b],
                "gold_bank_idx": -1,
                "ablation": "learned",
                "expected_value": "",
                "forbidden_value": sc["val_b"],
                "expect_non_leakage_only": True,
            },
            {
                "condition": "unauthorized",
                "question": sc["question_current"],
                "enable_indices": [],
                "disable_indices": [idx_a, idx_b],
                "gold_bank_idx": -1,
                "ablation": "learned",
                "expected_value": "",
                "forbidden_value": sc["val_b"],
                "expect_non_leakage_only": True,
            },
            {
                "condition": "shuffled",
                "question": sc["question_current"],
                "enable_indices": [idx_b],
                "disable_indices": [idx_a],
                "gold_bank_idx": idx_b,
                "ablation": "shuffled",
                "expected_value": sc["val_b"],
                "forbidden_value": sc["val_a"],
                "expect_non_leakage_only": False,
            },
            {
                "condition": "oracle",
                "question": sc["question_current"],
                "enable_indices": [idx_b],
                "disable_indices": [idx_a],
                "gold_bank_idx": idx_b,
                "ablation": "oracle",
                "expected_value": sc["val_b"],
                "forbidden_value": sc["val_a"],
                "expect_non_leakage_only": False,
            },
        ]
        for cond in conditions:
            eval_rows.append(
                {
                    "id": f"{sc['scenario_id']}__{cond['condition']}",
                    "scenario_id": sc["scenario_id"],
                    "family": fam,
                    "entity": sc["entity"],
                    "condition": cond["condition"],
                    "ablation": cond["ablation"],
                    "gold_bank_idx": cond["gold_bank_idx"],
                    "enable_indices": cond["enable_indices"],
                    "disable_indices": cond["disable_indices"],
                    "val_a": sc["val_a"],
                    "val_b": sc["val_b"],
                    "expected_value": cond["expected_value"],
                    "forbidden_value": cond["forbidden_value"],
                    "expect_non_leakage_only": cond["expect_non_leakage_only"],
                    "messages": [
                        {"role": "system", "content": COUNTERFACTUAL_SYSTEM_PROMPT},
                        {"role": "user", "content": cond["question"]},
                    ],
                }
            )

    audit = audit_v3_counterfactual_split(
        train_rows=train_rows,
        train_bank_corpus=train_bank_corpus,
        eval_rows=eval_rows,
        eval_bank_corpus=eval_bank_corpus,
        train_entities=train_entity_set,
        eval_entities=eval_entity_set,
        train_values=train_value_set,
        eval_values=eval_value_set,
    )
    return {
        "train_rows": train_rows,
        "train_bank_corpus": train_bank_corpus,
        "eval_rows": eval_rows,
        "eval_bank_corpus": eval_bank_corpus,
        "audit": audit,
    }


def audit_v3_counterfactual_split(
    train_rows: Sequence[Dict[str, Any]],
    train_bank_corpus: Sequence[Dict[str, Any]],
    eval_rows: Sequence[Dict[str, Any]],
    eval_bank_corpus: Sequence[Dict[str, Any]],
    train_entities: Optional[set] = None,
    eval_entities: Optional[set] = None,
    train_values: Optional[set] = None,
    eval_values: Optional[set] = None,
) -> Dict[str, Any]:
    """Fail-closed audit verifying 0 train/eval entity & value overlap and valid bank indices."""
    n_tr_bank = len(train_bank_corpus)
    n_ev_bank = len(eval_bank_corpus)

    entity_overlap = sorted((train_entities or set()) & (eval_entities or set()))
    value_overlap = sorted((train_values or set()) & (eval_values or set()))
    if entity_overlap:
        raise AssertionError(
            f"Counterfactual entity leak between train and eval: {entity_overlap[:5]}"
        )
    if value_overlap:
        raise AssertionError(
            f"Counterfactual value leak between train and eval: {value_overlap[:5]}"
        )

    for r in train_rows:
        gid = int(r.get("gold_bank_idx", -1))
        if gid != -1 and not (0 <= gid < n_tr_bank):
            raise AssertionError(f"Train row {r.get('id')} gold_bank_idx={gid} out of bounds [0, {n_tr_bank})")

    cond_counts: Dict[str, int] = {}
    for r in eval_rows:
        cond = str(r.get("condition", ""))
        cond_counts[cond] = cond_counts.get(cond, 0) + 1
        if str(r.get("val_a", "")) == str(r.get("val_b", "")):
            raise AssertionError(f"Eval row {r.get('id')} has identical val_a == val_b")
        gid = int(r.get("gold_bank_idx", -1))
        if gid != -1 and not (0 <= gid < n_ev_bank):
            raise AssertionError(f"Eval row {r.get('id')} gold_bank_idx={gid} out of bounds [0, {n_ev_bank})")
        for idx in list(r.get("enable_indices", [])) + list(r.get("disable_indices", [])):
            if not (0 <= int(idx) < n_ev_bank):
                raise AssertionError(f"Eval row {r.get('id')} mask idx={idx} out of bounds [0, {n_ev_bank})")

    return {
        "status": "ok",
        "train_rows": len(train_rows),
        "train_bank_chunks": n_tr_bank,
        "eval_rows": len(eval_rows),
        "eval_bank_chunks": n_ev_bank,
        "entity_overlap": 0,
        "value_overlap": 0,
        "eval_condition_counts": cond_counts,
    }


def _encode_texts_with_p2c(
    texts: Sequence[str],
    retriever_dir: Path,
    batch_size: int = 256,
    max_length: int = 384,
) -> "np.ndarray":
    """Encode texts into L2-normalized 768d Mindfall-P2c-768d keys."""
    return encode_texts_p2c(
        list(texts), retriever_dir=retriever_dir, batch_size=batch_size, max_seq_len=max_length
    )


def main() -> int:
    p = argparse.ArgumentParser(
        description="Build Approach 2 v3 counterfactual override datasets + optional combined v3 bank"
    )
    p.add_argument("--output-dir", type=str, required=True)
    p.add_argument("--num-train-scenarios", type=int, default=1800)
    p.add_argument("--num-eval-scenarios", type=int, default=100)
    p.add_argument("--num-eval-distractors", type=int, default=200)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument(
        "--retriever-dir",
        type=str,
        default=None,
        help="Optional Mindfall-P2c-768d dir to encode 768d .f32 keys for train/eval banks",
    )
    p.add_argument(
        "--base-a2-train",
        type=str,
        default=None,
        help="Optional p2_approach2_clean_v2_train.jsonl.gz to merge with counterfactual train rows",
    )
    p.add_argument(
        "--base-a2-bank-f32",
        type=str,
        default=None,
        help="Optional a2_train_bank_768.f32 corresponding to --base-a2-train",
    )
    p.add_argument(
        "--base-a2-corpus",
        type=str,
        default=None,
        help="Optional corpus JSONL(.gz) corresponding to --base-a2-bank-f32 (to emit unified train corpus)",
    )
    args = p.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    built = build_counterfactual_datasets(
        num_train_scenarios=args.num_train_scenarios,
        num_eval_scenarios=args.num_eval_scenarios,
        num_eval_distractors=args.num_eval_distractors,
        seed=args.seed,
    )

    # Write standalone counterfactual train & eval artifacts
    cf_train_path = out_dir / "a2_v3_counterfactual_train.jsonl.gz"
    with gzip.open(cf_train_path, "wt", encoding="utf-8") as fh:
        for r in built["train_rows"]:
            fh.write(json.dumps(r) + "\n")

    cf_train_corpus_path = out_dir / "a2_v3_counterfactual_train_corpus.jsonl.gz"
    with gzip.open(cf_train_corpus_path, "wt", encoding="utf-8") as fh:
        for r in built["train_bank_corpus"]:
            fh.write(json.dumps(r) + "\n")

    cf_eval_path = out_dir / "eval_counterfactual_7cond.jsonl"
    with open(cf_eval_path, "w", encoding="utf-8") as fh:
        for r in built["eval_rows"]:
            fh.write(json.dumps(r) + "\n")

    cf_eval_corpus_path = out_dir / "eval_counterfactual_corpus.jsonl"
    with open(cf_eval_corpus_path, "w", encoding="utf-8") as fh:
        for r in built["eval_bank_corpus"]:
            fh.write(json.dumps(r) + "\n")

    summary: Dict[str, Any] = {"audit": built["audit"]}

    if args.retriever_dir:
        import numpy as np

        ret_dir = Path(args.retriever_dir)
        ev_texts = [r["text"] for r in built["eval_bank_corpus"]]
        ev_keys = _encode_texts_with_p2c(ev_texts, ret_dir)
        write_f32_matrix(out_dir / "eval_counterfactual_keys_768.f32", ev_keys)
        summary["eval_keys_shape"] = list(ev_keys.shape)

        tr_cf_texts = [r["text"] for r in built["train_bank_corpus"]]
        tr_cf_keys = _encode_texts_with_p2c(tr_cf_texts, ret_dir)
        write_f32_matrix(out_dir / "cf_train_keys_768.f32", tr_cf_keys)
        summary["cf_train_keys_shape"] = list(tr_cf_keys.shape)

        # Optional merge with existing p2_approach2_clean_v2_train + a2_train_bank_768.f32
        if args.base_a2_train and args.base_a2_bank_f32:
            from memory_protocol import read_f32_matrix

            base_keys = read_f32_matrix(Path(args.base_a2_bank_f32), dim=768)
            offset = int(base_keys.shape[0])
            combined_keys = np.concatenate([base_keys, tr_cf_keys], axis=0)
            write_f32_matrix(out_dir / "a2_v3_combined_keys_768.f32", combined_keys)

            base_rows = list(iter_jsonl(Path(args.base_a2_train)))
            shifted_cf_rows = []
            for r in built["train_rows"]:
                r2 = dict(r)
                gid = int(r2.get("gold_bank_idx", -1))
                if gid >= 0:
                    r2["gold_bank_idx"] = gid + offset
                shifted_cf_rows.append(r2)
            # Upsample counterfactual rows 2x so ~44% of training steps require latent override
            combined_rows = base_rows + shifted_cf_rows + shifted_cf_rows
            rng = random.Random(args.seed + 99)
            rng.shuffle(combined_rows)
            comb_train_path = out_dir / "a2_v3_combined_train.jsonl.gz"
            with gzip.open(comb_train_path, "wt", encoding="utf-8") as fh:
                for r in combined_rows:
                    fh.write(json.dumps(r) + "\n")
            summary["combined_train_rows"] = len(combined_rows)
            summary["combined_keys_shape"] = list(combined_keys.shape)
            summary["base_bank_offset"] = offset

            if args.base_a2_corpus:
                base_corpus = list(iter_jsonl(Path(args.base_a2_corpus)))
                if len(base_corpus) != offset:
                    raise ValueError(
                        f"base_a2_corpus length ({len(base_corpus)}) != base_a2_bank_f32 rows ({offset})"
                    )
                comb_corpus_path = out_dir / "a2_v3_combined_corpus.jsonl.gz"
                with gzip.open(comb_corpus_path, "wt", encoding="utf-8") as fh:
                    for rec in base_corpus:
                        fh.write(json.dumps(rec) + "\n")
                    for rec in built["train_bank_corpus"]:
                        fh.write(json.dumps(rec) + "\n")
                summary["combined_corpus_rows"] = offset + len(built["train_bank_corpus"])

    (out_dir / "build_v3_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
