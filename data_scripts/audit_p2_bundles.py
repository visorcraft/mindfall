#!/usr/bin/env python3
"""Independent cross-bundle anti-leakage, commercial-clean & SHA-256 auditor for P2 manifests."""

from __future__ import annotations

import gzip
import json
import os
import sys

from p2_common import load_p1_exclusions, normalize_text, sha256_file


def iter_jsonl(path: str):
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                yield line, json.loads(line)


def main() -> None:
    work = os.environ.get("MINDFALL_WORK", "/work")
    mroot = os.path.join(work, "runs/mindfall/manifests")
    p1_manifest = os.path.join(mroot, "p1_v1/p1_manifest.json")
    p1_queries = os.path.join(mroot, "p1_v1/p1_queries_eval.jsonl")
    lme_s_path = os.path.join(work, "datasets/eval_benchmarks/xiaowu0162__longmemeval-cleaned/longmemeval_s_cleaned.json")
    excl = load_p1_exclusions(p1_manifest, p1_queries, lme_s_path)

    locked_lme_ids = excl["locked_lme_ids"]
    locked_lme_norm_q = excl["locked_lme_norm_questions"]
    p1_eval_norm_q = excl["p1_eval_norm_queries"]

    failures: list[str] = []

    # 1. Verify SHA-256 checksums for all 3 bundles
    for bundle in ("p2_contrastive_v1", "p2_approach1_sft_v1", "p2_locked_eval_v1"):
        bdir = os.path.join(mroot, bundle)
        mp = os.path.join(bdir, "manifest.json")
        if not os.path.isfile(mp):
            failures.append(f"Missing manifest: {mp}")
            continue
        with open(mp, "r", encoding="utf-8") as fh:
            man = json.load(fh)
        for fname, finfo in (man.get("files") or {}).items():
            fpath = os.path.join(bdir, fname)
            if not os.path.isfile(fpath):
                failures.append(f"Missing file: {fpath}")
                continue
            actual_sha = sha256_file(fpath)
            if actual_sha != finfo["sha256"]:
                failures.append(f"SHA-256 mismatch for {bundle}/{fname}: expected {finfo['sha256']} got {actual_sha}")

    # 2. Collect SWE instance_ids, PersonaMem persona_ids, and check has_answer & locked LME / P1 overlap
    train_swe_ids: set[str] = set()
    train_persona_ids: set[str] = set()
    locked_swe_ids: set[str] = set()
    locked_persona_ids: set[str] = set()
    locked_eval_lme_ids: set[str] = set()

    # Audit p2_contrastive_v1/train.jsonl.gz
    for raw, rec in iter_jsonl(os.path.join(mroot, "p2_contrastive_v1/train.jsonl.gz")):
        if "has_answer" in raw:
            failures.append("has_answer found in p2_contrastive_v1/train.jsonl.gz")
            break
        nq = normalize_text(rec.get("query", ""))
        if nq in locked_lme_norm_q:
            failures.append(f"Locked LME question leaked into p2_contrastive_v1/train: {nq[:80]}")
        if nq in p1_eval_norm_q:
            failures.append(f"P1 eval query leaked into p2_contrastive_v1/train: {nq[:80]}")
        iid = (rec.get("metadata") or {}).get("instance_id")
        if iid:
            train_swe_ids.add(str(iid))

    # Audit p2_approach1_sft_v1/train.jsonl.gz
    sft_tags = {"mem_query": 0, "mem_result": 0, "mem_write": 0, "mem_supersede": 0, "mem_noop": 0}
    for raw, rec in iter_jsonl(os.path.join(mroot, "p2_approach1_sft_v1/train.jsonl.gz")):
        if "has_answer" in raw:
            failures.append("has_answer found in p2_approach1_sft_v1/train.jsonl.gz")
            break
        msgs = rec.get("messages") or []
        user_txt = next((m["content"] for m in msgs if m["role"] == "user"), "")
        asst_txt = next((m["content"] for m in msgs if m["role"] == "assistant"), "")
        nu = normalize_text(user_txt)
        if nu in locked_lme_norm_q:
            failures.append(f"Locked LME question leaked into p2_approach1_sft_v1/train: {nu[:80]}")
        if nu in p1_eval_norm_q:
            failures.append(f"P1 eval query leaked into p2_approach1_sft_v1/train: {nu[:80]}")
        meta = rec.get("metadata") or {}
        if meta.get("question_id") in locked_lme_ids:
            failures.append(f"Locked LME ID leaked into p2_approach1_sft_v1/train: {meta.get('question_id')}")
        if meta.get("instance_id"):
            train_swe_ids.add(str(meta["instance_id"]))
        if meta.get("persona_id"):
            train_persona_ids.add(str(meta["persona_id"]))
        for tag in sft_tags:
            if f"<{tag}" in asst_txt:
                sft_tags[tag] += 1

    # Audit p2_approach1_sft_v1/dev_eval.jsonl (no locked LME IDs, no has_answer)
    for raw, rec in iter_jsonl(os.path.join(mroot, "p2_approach1_sft_v1/dev_eval.jsonl")):
        if "has_answer" in raw:
            failures.append("has_answer found in p2_approach1_sft_v1/dev_eval.jsonl")
            break
        meta = rec.get("metadata") or {}
        if meta.get("question_id") in locked_lme_ids:
            failures.append(f"Locked LME ID leaked into p2_approach1_sft_v1/dev_eval: {meta.get('question_id')}")

    # Audit p2_locked_eval_v1
    for raw, rec in iter_jsonl(os.path.join(mroot, "p2_locked_eval_v1/corpus.jsonl.gz")):
        if "has_answer" in raw:
            failures.append("has_answer found in p2_locked_eval_v1/corpus.jsonl.gz")
            break
    for raw, rec in iter_jsonl(os.path.join(mroot, "p2_locked_eval_v1/queries_eval.jsonl")):
        if "has_answer" in raw:
            failures.append("has_answer found in p2_locked_eval_v1/queries_eval.jsonl")
            break
        meta = rec.get("metadata") or {}
        if rec.get("domain") == "longmemeval_s_locked_test" and meta.get("question_id"):
            locked_eval_lme_ids.add(str(meta["question_id"]))
        if meta.get("instance_id"):
            locked_swe_ids.add(str(meta["instance_id"]))
        if meta.get("persona_id"):
            locked_persona_ids.add(str(meta["persona_id"]))

    if locked_eval_lme_ids != locked_lme_ids:
        failures.append(f"Locked LME test IDs mismatch: got {len(locked_eval_lme_ids)} vs expected {len(locked_lme_ids)}")

    swe_overlap = train_swe_ids & locked_swe_ids
    if swe_overlap:
        failures.append(f"SWE instance_id overlap between train and locked_eval: {len(swe_overlap)}")

    pm_overlap = train_persona_ids & locked_persona_ids
    if pm_overlap:
        failures.append(f"PersonaMem persona_id overlap between train and locked_eval: {len(pm_overlap)}")

    report = {
        "status": "PASS" if not failures else "FAIL",
        "failures": failures,
        "sft_train_tag_counts": sft_tags,
        "train_swe_unique_instances": len(train_swe_ids),
        "locked_eval_swe_unique_instances": len(locked_swe_ids),
        "swe_train_locked_overlap": len(swe_overlap),
        "train_personamem_personas": len(train_persona_ids),
        "locked_eval_personamem_personas": len(locked_persona_ids),
        "personamem_train_locked_overlap": len(pm_overlap),
        "locked_eval_lme_ids_matched": len(locked_eval_lme_ids),
    }
    print(json.dumps(report, indent=2))
    if failures:
        sys.exit(1)


if __name__ == "__main__":
    main()
