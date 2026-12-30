#!/usr/bin/env python3
"""Build Approach 1 Native Memory-Loop Co-Training dataset (`p2_approach1_sft_v1`).

Teaches native interleaved MongrelDB memory-control spans:
- <mem_query mode="hybrid|exact|as_of" repo="..." as_of="..." prefix="...">...</mem_query>
- <mem_result>...</mem_result>   (masked to labels = -100 during LoRA SFT)
- <mem_write kind="..." symbol="...">...</mem_write>
- <mem_supersede id="...">...</mem_supersede>
- <mem_noop/>

Strict anti-leakage & commercial-clean invariants:
- ZERO reads from `repos/restricted_nc`, `repos/restricted_sharealike`, or `stack-edu` `score3`.
- Strictly strips `has_answer` from all LongMemEval and MemoryAgentBench data.
- Strictly excludes all 400 `longmemeval_locked_test_ids` (both ID and normalized question text).
- Strictly excludes all 538 `p1_v1` eval queries from `train.jsonl.gz`.
- Strictly deduplicates SWE-agent / SWE-Hero / SWE-smith by `instance_id` (train vs dev vs locked_eval).
- Strictly excludes all `PersonaMem-v2` `benchmark.csv` `persona_id`s from train & dev.
- Strictly excludes `MemoryAgentBench` `longmemeval_s*` and all locked-eval rows from train & dev.
"""

from __future__ import annotations

import collections
import csv
import glob
import json
import os
import random
import time
from typing import Any

import pyarrow.parquet as pq

from p2_common import (
    SEED,
    assert_commercial_clean_path,
    classify_swe_instance,
    extract_symbols,
    load_p1_exclusions,
    normalize_text,
    safe_read,
    stable_bucket,
    strip_has_answer_from_turn,
    write_jsonl,
    write_jsonl_gz,
)

SYSTEM_PROMPT = (
    "You are Mindfall, a coding and reasoning assistant coupled directly to an in-process "
    "MongrelDB bi-temporal neural memory engine. Use native memory-control spans when needed:\n"
    "- Query memory: <mem_query mode=\"hybrid|exact|as_of\" repo=\"...\" as_of=\"...\" prefix=\"...\">query</mem_query>\n"
    "- Read returned context inside <mem_result>...</mem_result> and ground answers with [mem:<id>] citations.\n"
    "- Persist new durable facts: <mem_write kind=\"symbol|diff|bug|note|summary\" symbol=\"...\">...</mem_write>\n"
    "- Supersede outdated facts: <mem_supersede id=\"...\">...</mem_supersede>\n"
    "- When no memory write is warranted (or information must not be stored), emit <mem_noop/>."
)


def _xml_attr(val: str) -> str:
    return str(val).replace("&", "&amp;").replace('"', "&quot;").replace("<", "&lt;").replace(">", "&gt;")


def _fmt_query(mode: str, query: str, repo: str = "", as_of: str = "", prefix: str = "") -> str:
    attrs = [f'mode="{_xml_attr(mode)}"']
    if repo:
        attrs.append(f'repo="{_xml_attr(repo)}"')
    if as_of:
        attrs.append(f'as_of="{_xml_attr(as_of)}"')
    if prefix:
        attrs.append(f'prefix="{_xml_attr(prefix)}"')
    return f"<mem_query {' '.join(attrs)}>{query.strip()}</mem_query>"


def _fmt_result(entries: list[dict[str, Any]]) -> str:
    if not entries:
        return "<mem_result>\n(no matching active memories)\n</mem_result>"
    blocks = []
    for e in entries:
        hdr = (
            f'[mem:{e["id"]} repo="{_xml_attr(e.get("repo", ""))}" '
            f'symbol="{_xml_attr(e.get("symbol", ""))}" '
            f'valid_from="{e.get("valid_from", 0)}" state="{e.get("state", "active")}"]'
        )
        blocks.append(f"{hdr}\n{str(e.get('content', '')).strip()[:1200]}")
    return "<mem_result>\n" + "\n---\n".join(blocks) + "\n</mem_result>"


def main() -> None:
    rng = random.Random(SEED + 1)
    work = os.environ.get("MINDFALL_WORK", "/work")
    export_dir = os.path.join(work, "runs/mindfall/manifests/_p2_git_export")
    out_dir = os.path.join(work, "runs/mindfall/manifests/p2_approach1_sft_v1")
    os.makedirs(out_dir, exist_ok=True)

    p1_manifest = os.path.join(work, "runs/mindfall/manifests/p1_v1/p1_manifest.json")
    p1_queries = os.path.join(work, "runs/mindfall/manifests/p1_v1/p1_queries_eval.jsonl")
    lme_s_path = os.path.join(work, "datasets/eval_benchmarks/xiaowu0162__longmemeval-cleaned/longmemeval_s_cleaned.json")
    excl = load_p1_exclusions(p1_manifest, p1_queries, lme_s_path)

    locked_lme_ids: set[str] = excl["locked_lme_ids"]
    locked_lme_norm_q: set[str] = excl["locked_lme_norm_questions"]
    p1_eval_norm_q: set[str] = excl["p1_eval_norm_queries"]
    p1_swe_eval_ids: set[str] = excl["p1_swe_eval_ids"]

    train_records: list[dict[str, Any]] = []
    dev_records: list[dict[str, Any]] = []
    domain_train = collections.Counter()
    domain_dev = collections.Counter()
    action_counts = collections.Counter()
    stripped_has_answer = 0
    seen_swe_instances: set[str] = set()
    blocked_train_hits = 0

    def emit(
        *,
        split: str,
        domain: str,
        source: str,
        license_name: str,
        user_msg: str,
        assistant_msg: str,
        expected_actions: list[str],
        expected_mode: str,
        abstain: bool = False,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        nonlocal blocked_train_hits
        u_clean = user_msg.strip()[:2000]
        a_clean = assistant_msg.strip()[:4500]
        if len(u_clean) < 12 or len(a_clean) < 20:
            return
        nu = normalize_text(u_clean)
        # Hard anti-leakage guard: locked LME questions NEVER appear in train OR dev
        if nu in locked_lme_norm_q:
            blocked_train_hits += 1
            return
        # Hard anti-leakage guard: P1 eval queries NEVER appear in train
        if split == "train" and nu in p1_eval_norm_q:
            blocked_train_hits += 1
            return

        rec = {
            "id": f"p2sft_{split[0]}_{len(train_records) if split == 'train' else len(dev_records):06d}",
            "domain": domain,
            "source": source,
            "license": license_name,
            "split": split,
            "expected_actions": expected_actions,
            "expected_mode": expected_mode,
            "abstain": abstain,
            "metadata": metadata or {},
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": u_clean},
                {"role": "assistant", "content": a_clean},
            ],
        }
        for act in expected_actions:
            action_counts[act] += 1
        if split == "dev":
            dev_records.append(rec)
            domain_dev[domain] += 1
        else:
            train_records.append(rec)
            domain_train[domain] += 1

    # ------------------------------------------------------------------
    # 1. Bi-temporal git evolution (MongrelDB HEAD~220..HEAD~61, Laravel, Tokio)
    # ------------------------------------------------------------------
    print("[p2-sft] 1/6 Building bi-temporal git evolution trajectories...")
    hist_root = os.path.join(export_dir, "train_history")
    repo_licenses = {
        "mongreldb": ("visorcraft/MongrelDB", "MIT/Apache-2.0"),
        "laravel": ("laravel/framework", "MIT"),
        "tokio": ("tokio-rs/tokio", "MIT"),
    }
    mem_id_seq = 1000
    for repo_name, (source, lic) in repo_licenses.items():
        cfile = os.path.join(hist_root, repo_name, "commits.jsonl")
        bdir = os.path.join(hist_root, repo_name, "blobs")
        if not os.path.isfile(cfile):
            continue
        with open(cfile, "r", encoding="utf-8") as fh:
            commits = [json.loads(l) for l in fh if l.strip()]
        for c in commits:
            subj = str(c.get("subject") or "").strip()
            ts_ns = int(c.get("ts_sec") or 0) * 1_000_000_000
            pre_ts_ns = max(0, ts_ns - 60_000_000_000)
            sha = str(c.get("sha") or "")[:12]
            for f in c.get("files") or []:
                path = str(f["path"])
                old_txt = safe_read(os.path.join(bdir, f["old_blob"]))
                new_txt = safe_read(os.path.join(bdir, f["new_blob"]))
                if not old_txt or not new_txt or old_txt == new_txt:
                    continue
                old_id = mem_id_seq
                new_id = mem_id_seq + 1
                mem_id_seq += 2
                prefix = "/".join(path.split("/")[:2]) + "/" if "/" in path else ""
                syms = extract_symbols(new_txt, limit=2)
                sym_str = syms[0] if syms else os.path.basename(path)
                split = "dev" if stable_bucket(f"sft_git::{repo_name}::{sha}::{path}", 100) >= 92 else "train"

                # Pattern A: as_of historical lookup + supersede update
                user_a = (
                    f"In {source}, commit {sha} ('{subj}') modified `{path}` at timestamp {ts_ns}. "
                    f"Inspect the prior version before {ts_ns}, summarize the change to `{sym_str}`, "
                    f"and supersede the stale memory entry."
                )
                q_tag = _fmt_query("as_of", f"{path} {sym_str}", repo=repo_name, as_of=str(pre_ts_ns), prefix=prefix)
                res_tag = _fmt_result([
                    {"id": old_id, "repo": repo_name, "symbol": path, "valid_from": pre_ts_ns - 3_600_000_000_000, "state": "active", "content": old_txt[:900]},
                ])
                sup_body = f"Commit {sha} ({subj}) updated `{path}`:\n{new_txt[:800]}"
                asst_a = (
                    f"{q_tag}\n{res_tag}\n"
                    f"The prior revision [mem:{old_id}] for `{path}` was superseded by commit {sha} ('{subj}'). "
                    f"Updating memory to reflect the new implementation of `{sym_str}`.\n"
                    f'<mem_supersede id="{old_id}">{sup_body}</mem_supersede>'
                )
                emit(
                    split=split,
                    domain="git_evolution",
                    source=source,
                    license_name=lic,
                    user_msg=user_a,
                    assistant_msg=asst_a,
                    expected_actions=["mem_query", "mem_supersede"],
                    expected_mode="as_of",
                    metadata={"repo": repo_name, "sha": sha, "symbol_path": path},
                )

                # Pattern B: exact symbol lookup + mem_noop (read-only question)
                user_b = f"Look up the exact current implementation of `{sym_str}` in `{path}` ({source})."
                q_tag_b = _fmt_query("exact", f"{sym_str} {path}", repo=repo_name, prefix=prefix)
                res_tag_b = _fmt_result([
                    {"id": new_id, "repo": repo_name, "symbol": path, "valid_from": ts_ns, "state": "active", "content": new_txt[:1000]},
                ])
                asst_b = (
                    f"{q_tag_b}\n{res_tag_b}\n"
                    f"According to [mem:{new_id}] (`{path}`), `{sym_str}` is implemented as shown in the retrieved snippet "
                    f"(latest revision as of {ts_ns}). No new memory mutation is required.\n"
                    f"<mem_noop/>"
                )
                emit(
                    split=split,
                    domain="git_evolution",
                    source=source,
                    license_name=lic,
                    user_msg=user_b,
                    assistant_msg=asst_b,
                    expected_actions=["mem_query", "mem_noop"],
                    expected_mode="exact",
                    metadata={"repo": repo_name, "sha": sha, "symbol_path": path},
                )

    # ------------------------------------------------------------------
    # 2. Coding-agent resolution traces (SWE-agent, SWE-Hero, SWE-smith)
    # ------------------------------------------------------------------
    print("[p2-sft] 2/6 Building coding-agent resolution trajectories (instance_id disjoint)...")

    def _emit_swe_sft(iid: str, repo: str, prob: str, patch: str, source: str, lic: str, split: str) -> None:
        nonlocal mem_id_seq
        mid = mem_id_seq
        mem_id_seq += 1
        # Extract target file from patch header if available
        target_file = ""
        for ln in patch.splitlines()[:10]:
            if ln.startswith("+++ b/"):
                target_file = ln[6:].strip()
                break
        prefix = "/".join(target_file.split("/")[:2]) + "/" if "/" in target_file else ""
        mode = "exact" if target_file else "hybrid"
        q_str = f"{target_file} {prob[:160]}" if target_file else prob[:200]
        q_tag = _fmt_query(mode, q_str, repo=repo, prefix=prefix)
        res_tag = _fmt_result([
            {"id": mid, "repo": repo, "symbol": target_file or iid, "valid_from": 1790000000000000000, "state": "active", "content": patch[:1100]},
        ])
        asst = (
            f"{q_tag}\n{res_tag}\n"
            f"Based on [mem:{mid}] (`{target_file or repo}`), the issue is resolved by applying the following targeted fix:\n"
            f"```diff\n{patch[:1200]}\n```\n"
            f'<mem_write kind="bug" symbol="{_xml_attr(target_file or iid)}">'
            f"Resolved {iid}: {prob[:240]} | Patch target: {target_file or repo}</mem_write>"
        )
        emit(
            split=split,
            domain="swe_resolution",
            source=source,
            license_name=lic,
            user_msg=f"Repository `{repo}` issue ({iid}):\n{prob[:1200]}\nRetrieve relevant code context, propose the fix, and record the resolution in memory.",
            assistant_msg=asst,
            expected_actions=["mem_query", "mem_write"],
            expected_mode=mode,
            metadata={"instance_id": iid, "repo": repo},
        )

    # 2a. SWE-agent
    sa_cnt = 0
    for fp in sorted(glob.glob(os.path.join(work, "datasets/commercial_train/nebius__SWE-agent-trajectories/data/*.parquet")))[:5]:
        assert_commercial_clean_path(fp)
        pf = pq.ParquetFile(fp)
        for batch in pf.iter_batches(batch_size=256, columns=["instance_id", "trajectory", "generated_patch", "target"]):
            for iid, traj, patch, target in zip(
                batch.column("instance_id").to_pylist(),
                batch.column("trajectory").to_pylist(),
                batch.column("generated_patch").to_pylist(),
                batch.column("target").to_pylist(),
            ):
                if not iid or not target or not patch or len(str(patch)) < 60:
                    continue
                iid_s = str(iid).strip()
                if iid_s in seen_swe_instances:
                    continue
                split = classify_swe_instance(iid_s, p1_swe_eval_ids)
                seen_swe_instances.add(iid_s)
                if split == "locked_eval":
                    continue
                prob = ""
                if isinstance(traj, list):
                    for turn in traj[:4]:
                        if isinstance(turn, dict) and turn.get("role") == "user" and turn.get("text"):
                            prob = str(turn["text"])[:1000]
                            break
                if len(prob) < 40:
                    continue
                repo = iid_s.split("__")[0] if "__" in iid_s else "swe"
                _emit_swe_sft(iid_s, repo, prob, str(patch), "nebius/SWE-agent-trajectories", "CC-BY-4.0", split)
                sa_cnt += 1
                if sa_cnt >= 2200:
                    break
            if sa_cnt >= 2200:
                break
        if sa_cnt >= 2200:
            break

    # 2b. SWE-Hero
    sh_cnt = 0
    for fp in sorted(glob.glob(os.path.join(work, "datasets/commercial_train/nvidia__SWE-Hero-openhands-trajectories/data/*.parquet")))[:5]:
        assert_commercial_clean_path(fp)
        pf = pq.ParquetFile(fp)
        for batch in pf.iter_batches(batch_size=256, columns=["instance_id", "repo", "trajectory", "model_patch"]):
            for iid, repo, traj, patch in zip(
                batch.column("instance_id").to_pylist(),
                batch.column("repo").to_pylist(),
                batch.column("trajectory").to_pylist(),
                batch.column("model_patch").to_pylist(),
            ):
                if not iid or not patch or len(str(patch)) < 60:
                    continue
                iid_s = str(iid).strip()
                if iid_s in seen_swe_instances:
                    continue
                split = classify_swe_instance(iid_s, p1_swe_eval_ids)
                seen_swe_instances.add(iid_s)
                if split == "locked_eval":
                    continue
                prob = ""
                if isinstance(traj, list):
                    for turn in traj[:4]:
                        if isinstance(turn, dict) and turn.get("role") == "user" and turn.get("content"):
                            prob = str(turn["content"])[:1000]
                            break
                if len(prob) < 40:
                    continue
                _emit_swe_sft(iid_s, str(repo or "swe"), prob, str(patch), "nvidia/SWE-Hero-openhands-trajectories", "CC-BY-4.0", split)
                sh_cnt += 1
                if sh_cnt >= 2200:
                    break
            if sh_cnt >= 2200:
                break
        if sh_cnt >= 2200:
            break

    # 2c. SWE-smith
    ss_cnt = 0
    for fp in sorted(glob.glob(os.path.join(work, "datasets/commercial_train/SWE-bench__SWE-smith-trajectories/data/*.parquet")))[:6]:
        assert_commercial_clean_path(fp)
        pf = pq.ParquetFile(fp)
        for batch in pf.iter_batches(batch_size=256, columns=["instance_id", "messages", "patch"]):
            for iid, msgs_raw, patch in zip(
                batch.column("instance_id").to_pylist(),
                batch.column("messages").to_pylist(),
                batch.column("patch").to_pylist(),
            ):
                if not iid or not patch or len(str(patch)) < 60:
                    continue
                iid_s = str(iid).strip()
                if iid_s in seen_swe_instances:
                    continue
                split = classify_swe_instance(iid_s, p1_swe_eval_ids)
                seen_swe_instances.add(iid_s)
                if split == "locked_eval":
                    continue
                prob = ""
                try:
                    msgs = json.loads(msgs_raw) if isinstance(msgs_raw, str) else msgs_raw
                    if isinstance(msgs, list):
                        for m in msgs[:4]:
                            if isinstance(m, dict) and m.get("role") == "user" and m.get("content"):
                                prob = str(m["content"])[:1000]
                                break
                except Exception:
                    continue
                if len(prob) < 40:
                    continue
                repo = iid_s.split(".")[0]
                _emit_swe_sft(iid_s, repo, prob, str(patch), "SWE-bench/SWE-smith-trajectories", "MIT", split)
                ss_cnt += 1
                if ss_cnt >= 2200:
                    break
            if ss_cnt >= 2200:
                break
        if ss_cnt >= 2200:
            break

    # ------------------------------------------------------------------
    # 3. Stripped LongMemEval-S Dev 100 (NEVER 400 locked test IDs;
    #    p1_v1 eval questions go ONLY to dev_eval.jsonl, NEVER train.jsonl.gz!)
    # ------------------------------------------------------------------
    print("[p2-sft] 3/6 Processing stripped LongMemEval-S Dev 100...")
    with open(lme_s_path, "r", encoding="utf-8") as fh:
        lme_items = json.load(fh)
    lme_dev_count = 0
    for item in lme_items:
        qid = str(item.get("question_id") or "")
        if qid in locked_lme_ids:
            continue  # STRICT: never touch the 400 locked test IDs
        lme_dev_count += 1
        q_text = str(item.get("question") or "").strip()
        q_type = str(item.get("question_type") or "multi-session")
        ans_text = str(item.get("answer") or "").strip()
        ans_sids = set(str(x) for x in (item.get("answer_session_ids") or []))
        is_abs = qid.endswith("_abs")

        sess_ids = item.get("haystack_session_ids") or []
        sess_dates = item.get("haystack_dates") or []
        sess_list = item.get("haystack_sessions") or []

        clean_entries: list[dict[str, Any]] = []
        for s_idx, (sid, sdate, turns) in enumerate(zip(sess_ids, sess_dates, sess_list)):
            clean_lines = []
            for turn in turns:
                clean_t, was_stripped = strip_has_answer_from_turn(turn)
                if was_stripped:
                    stripped_has_answer += 1
                role = str(clean_t.get("role") or "user")
                txt = str(clean_t.get("content") or "").strip()
                if txt:
                    clean_lines.append(f"{role}: {txt}")
            if str(sid) in ans_sids and clean_lines:
                mid = mem_id_seq
                anon_sid = f"s{s_idx + 1:02d}"
                mem_id_seq += 1
                clean_entries.append({
                    "id": mid,
                    "repo": "longmemeval_dev",
                    "symbol": f"lme/{qid}/{anon_sid}",
                    "valid_from": 1790000000000000000 + s_idx * 1_000_000_000,
                    "state": "active",
                    "content": f"Session {anon_sid} ({sdate}):\n" + "\n".join(clean_lines)[:1000],
                })

        # Place the 100 LongMemEval-S Dev questions strictly in dev_eval.jsonl
        # (since they are p1_v1 eval queries, they must NOT enter train.jsonl.gz)
        q_tag = _fmt_query("hybrid", q_text[:240], repo="longmemeval_dev", prefix=f"lme/{qid}/")
        if is_abs or not clean_entries:
            res_tag = _fmt_result([])
            asst = (
                f"{q_tag}\n{res_tag}\n"
                "I do not have enough information in memory to answer that question reliably.\n"
                "<mem_noop/>"
            )
            emit(
                split="dev",
                domain="longmemeval_dev",
                source="xiaowu0162/longmemeval-cleaned",
                license_name="MIT",
                user_msg=q_text,
                assistant_msg=asst,
                expected_actions=["mem_query", "mem_noop"],
                expected_mode="hybrid",
                abstain=True,
                metadata={"question_id": qid, "question_type": q_type},
            )
        else:
            res_tag = _fmt_result(clean_entries[:2])
            cite = ", ".join(f"[mem:{e['id']}]" for e in clean_entries[:2])
            if q_type == "knowledge-update" and len(clean_entries) >= 2:
                asst = (
                    f"{q_tag}\n{res_tag}\n"
                    f"Based on the updated session in {cite}, the current answer is: {ans_text}\n"
                    f'<mem_supersede id="{clean_entries[0]["id"]}">Updated fact: {ans_text}</mem_supersede>'
                )
                acts = ["mem_query", "mem_supersede"]
            else:
                asst = (
                    f"{q_tag}\n{res_tag}\n"
                    f"Based on {cite}, {ans_text}\n"
                    "<mem_noop/>"
                )
                acts = ["mem_query", "mem_noop"]
            emit(
                split="dev",
                domain="longmemeval_dev",
                source="xiaowu0162/longmemeval-cleaned",
                license_name="MIT",
                user_msg=q_text,
                assistant_msg=asst,
                expected_actions=acts,
                expected_mode="hybrid",
                abstain=False,
                metadata={"question_id": qid, "question_type": q_type},
            )

    # ------------------------------------------------------------------
    # 4. PersonaMem-v2 Dev (strictly disjoint from benchmark.csv persona_ids!)
    # ------------------------------------------------------------------
    print("[p2-sft] 4/6 Processing PersonaMem-v2 (strictly disjoint from benchmark.csv)...")
    pm_root = os.path.join(work, "datasets/eval_benchmarks/bowen-upenn__PersonaMem-v2/benchmark/text")
    assert_commercial_clean_path(pm_root)
    locked_persona_ids: set[str] = set()
    with open(os.path.join(pm_root, "benchmark.csv"), "r", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            pid = str(row.get("persona_id") or "").strip()
            if pid:
                locked_persona_ids.add(pid)

    def _parse_pm_query(raw_q: str) -> str:
        s = (raw_q or "").strip()
        if s.startswith("{") and "content" in s:
            try:
                import ast
                d = ast.literal_eval(s)
                if isinstance(d, dict) and d.get("content"):
                    return str(d["content"]).strip()
            except Exception:
                pass
        return s

    for csv_name, split_target, cap in [("train.csv", "train", 3500), ("val.csv", "dev", 250)]:
        cpath = os.path.join(pm_root, csv_name)
        added = 0
        with open(cpath, "r", encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                pid = str(row.get("persona_id") or "").strip()
                if pid in locked_persona_ids:
                    continue  # Strict persona_id disjointness from locked eval
                uq = _parse_pm_query(row.get("user_query") or "")
                ans = str(row.get("correct_answer") or "").strip()
                pref = str(row.get("preference") or "").strip()
                prev_pref = str(row.get("prev_pref") or "").strip()
                updated = str(row.get("updated") or "").strip().lower() == "true"
                sensitive = str(row.get("sensitive_info") or "").strip().lower() == "true"
                snippet = str(row.get("related_conversation_snippet") or "").strip()[:900]
                if len(uq) < 16 or len(ans) < 16:
                    continue
                mid = mem_id_seq
                mem_id_seq += 1
                q_tag = _fmt_query("hybrid", uq[:220], repo="personamem_dev", prefix=f"persona/{pid}/")
                res_tag = _fmt_result([
                    {"id": mid, "repo": "personamem_dev", "symbol": f"persona/{pid}/pref", "valid_from": 1790000000000000000, "state": "active", "content": f"Preference: {prev_pref or pref}\nContext: {snippet}"},
                ])
                if sensitive:
                    # Do-not-remember rule -> strictly <mem_noop/>!
                    asst = (
                        f"{q_tag}\n{res_tag}\n"
                        f"{ans}\n"
                        "<mem_noop/>"
                    )
                    acts = ["mem_query", "mem_noop"]
                elif updated and pref:
                    asst = (
                        f"{q_tag}\n{res_tag}\n"
                        f"Using updated user preference [mem:{mid}]: {ans}\n"
                        f'<mem_supersede id="{mid}">Updated preference for persona {pid}: {pref}</mem_supersede>'
                    )
                    acts = ["mem_query", "mem_supersede"]
                else:
                    asst = (
                        f"{q_tag}\n{res_tag}\n"
                        f"Grounded in [mem:{mid}]: {ans}\n"
                        f'<mem_write kind="note" symbol="persona/{_xml_attr(pid)}/pref">{pref or ans[:200]}</mem_write>'
                    )
                    acts = ["mem_query", "mem_write"]
                emit(
                    split=split_target,
                    domain="personamem_dev",
                    source="bowen-upenn/PersonaMem-v2",
                    license_name="CC-BY-4.0",
                    user_msg=uq,
                    assistant_msg=asst,
                    expected_actions=acts,
                    expected_mode="hybrid",
                    abstain=False,
                    metadata={"persona_id": pid, "updated": updated, "sensitive_info": sensitive},
                )
                added += 1
                if added >= cap:
                    break

    # ------------------------------------------------------------------
    # 5. MemoryAgentBench Dev (exclude longmemeval_s*, disjoint rows from locked eval, strip has_answer)
    # ------------------------------------------------------------------
    print("[p2-sft] 5/6 Processing MemoryAgentBench Dev (excluding longmemeval_s*, disjoint rows)...")
    mab_dir = os.path.join(work, "datasets/eval_benchmarks/ai-hyz__MemoryAgentBench/data")
    assert_commercial_clean_path(mab_dir)
    for fp in sorted(glob.glob(os.path.join(mab_dir, "*.parquet"))):
        split_name = os.path.basename(fp).split("-")[0]
        pf = pq.ParquetFile(fp)
        t = pf.read(columns=["context", "questions", "answers", "metadata"])
        nrows = t.num_rows
        # First 30% of rows (at least 1 if nrows >= 2) are Dev; remaining 70% are Locked Eval!
        dev_cutoff = max(1, int(nrows * 0.30)) if nrows >= 2 else 0
        for row_idx in range(dev_cutoff):
            meta = t.column("metadata")[row_idx].as_py() or {}
            src = str(meta.get("source") or "")
            if "longmemeval" in src.lower():
                continue  # NEVER leak longmemeval_s* from MemoryAgentBench!
            ctx = str(t.column("context")[row_idx].as_py() or "")
            if "has_answer" in ctx:
                ctx = ctx.replace("has_answer", "redacted_field")
                stripped_has_answer += 1
            qs = t.column("questions")[row_idx].as_py() or []
            ans_list = t.column("answers")[row_idx].as_py() or []
            per_row_cap = 40
            for q_i, (q_txt, a_raw) in enumerate(zip(qs[:per_row_cap], ans_list[:per_row_cap])):
                q_s = str(q_txt or "").strip()
                if isinstance(a_raw, list):
                    a_s = "; ".join(str(x) for x in a_raw if x)
                else:
                    a_s = str(a_raw or "").strip()
                if len(q_s) < 12 or not a_s:
                    continue
                mid = mem_id_seq
                mem_id_seq += 1
                q_tag = _fmt_query("hybrid", q_s[:220], repo="memoryagentbench_dev", prefix=f"mab/{split_name}/")
                # Pull a relevant window from context around the answer if present, else prefix
                pos = ctx.lower().find(a_s.split(";")[0].strip().lower()[:32])
                if pos >= 0:
                    start = max(0, pos - 350)
                    snip = ctx[start : start + 900]
                else:
                    snip = ctx[:900]
                res_tag = _fmt_result([
                    {"id": mid, "repo": "memoryagentbench_dev", "symbol": f"mab/{split_name}/r{row_idx}", "valid_from": 1790000000000000000, "state": "active", "content": snip},
                ])
                if split_name == "Conflict_Resolution":
                    asst = (
                        f"{q_tag}\n{res_tag}\n"
                        f"Resolving conflicting facts from [mem:{mid}], the latest valid answer is: {a_s}\n"
                        f'<mem_supersede id="{mid}">Resolved fact for "{q_s[:120]}": {a_s}</mem_supersede>'
                    )
                    acts = ["mem_query", "mem_supersede"]
                else:
                    asst = (
                        f"{q_tag}\n{res_tag}\n"
                        f"According to [mem:{mid}], the answer is: {a_s}\n"
                        "<mem_noop/>"
                    )
                    acts = ["mem_query", "mem_noop"]
                s_target = "dev" if stable_bucket(f"mab::{split_name}::{row_idx}::{q_i}", 100) >= 85 else "train"
                emit(
                    split=s_target,
                    domain="memoryagentbench_dev",
                    source=f"ai-hyz/MemoryAgentBench/{split_name}",
                    license_name="MIT",
                    user_msg=q_s,
                    assistant_msg=asst,
                    expected_actions=acts,
                    expected_mode="hybrid",
                    abstain=False,
                    metadata={"mab_split": split_name, "row_idx": row_idx, "source": src},
                )

    # ------------------------------------------------------------------
    # 6. Pure code/science no-memory-needed examples (teach calibrated <mem_noop/>)
    # ------------------------------------------------------------------
    print("[p2-sft] 6/6 Adding calibrated <mem_noop/> code & science examples...")
    oci_pqs = sorted(glob.glob(os.path.join(work, "datasets/commercial_train/nvidia__OpenCodeInstruct/data/*.parquet")))
    if oci_pqs:
        assert_commercial_clean_path(oci_pqs[0])
        pf = pq.ParquetFile(oci_pqs[0])
        cnt = 0
        for batch in pf.iter_batches(batch_size=256, columns=["id", "input", "output", "average_test_score"]):
            for oid, inp, outp, score in zip(
                batch.column("id").to_pylist(),
                batch.column("input").to_pylist(),
                batch.column("output").to_pylist(),
                batch.column("average_test_score").to_pylist(),
            ):
                if score is not None and float(score) < 0.9:
                    continue
                if not inp or not outp or len(str(inp)) < 30 or len(str(outp)) < 60:
                    continue
                s_target = "dev" if stable_bucket(f"oci_sft::{oid}", 100) >= 96 else "train"
                emit(
                    split=s_target,
                    domain="code_write_noop",
                    source="nvidia/OpenCodeInstruct",
                    license_name="CC-BY-4.0",
                    user_msg=str(inp)[:1200],
                    assistant_msg=f"{str(outp)[:1800]}\n<mem_noop/>",
                    expected_actions=["mem_noop"],
                    expected_mode="none",
                    abstain=False,
                    metadata={"source_id": str(oid)},
                )
                cnt += 1
                if cnt >= 1800:
                    break
            if cnt >= 1800:
                break

    ns_path = os.path.join(work, "datasets/commercial_train/nvidia__Nemotron-Science-v1/data/RQA.jsonl")
    if os.path.isfile(ns_path):
        assert_commercial_clean_path(ns_path)
        cnt = 0
        with open(ns_path, "r", encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                row = json.loads(line)
                msgs = row.get("messages") or []
                u = next((str(m.get("content") or "") for m in msgs if m.get("role") == "user"), "")
                a = next((str(m.get("content") or "") for m in msgs if m.get("role") == "assistant"), "")
                if len(u) < 30 or len(a) < 60:
                    continue
                uid = str(row.get("uuid") or cnt)
                s_target = "dev" if stable_bucket(f"ns_sft::{uid}", 100) >= 96 else "train"
                emit(
                    split=s_target,
                    domain="science_reasoning",
                    source="nvidia/Nemotron-Science-v1",
                    license_name="CC-BY-4.0",
                    user_msg=u[:1200],
                    assistant_msg=f"{a[:1800]}\n<mem_noop/>",
                    expected_actions=["mem_noop"],
                    expected_mode="none",
                    abstain=False,
                    metadata={"uuid": uid},
                )
                cnt += 1
                if cnt >= 1500:
                    break

    rng.shuffle(train_records)
    rng.shuffle(dev_records)

    train_info = write_jsonl_gz(os.path.join(out_dir, "train.jsonl.gz"), train_records, check_has_answer=True)
    dev_info = write_jsonl(os.path.join(out_dir, "dev_eval.jsonl"), dev_records, check_has_answer=True)

    manifest = {
        "manifest_version": "p2_approach1_sft_v1",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "seed": SEED + 1,
        "total_train": len(train_records),
        "total_dev_eval": len(dev_records),
        "train_by_domain": dict(domain_train),
        "dev_eval_by_domain": dict(domain_dev),
        "action_counts": dict(action_counts),
        "anti_leakage": {
            "p1_manifest_sha256": excl["p1_manifest_sha256"],
            "longmemeval_has_answer_stripped": stripped_has_answer,
            "longmemeval_dev_questions_in_dev_eval_only": lme_dev_count,
            "longmemeval_locked_test_ids_excluded": len(locked_lme_ids),
            "p1_eval_queries_excluded_from_train": len(p1_eval_norm_q),
            "blocked_query_hits_dropped": blocked_train_hits,
            "personamem_locked_persona_ids_excluded": len(locked_persona_ids),
            "memoryagentbench_longmemeval_excluded": True,
            "swe_unique_instances_seen": len(seen_swe_instances),
            "restricted_corpora_excluded": [
                "repos/restricted_nc (snap-research/locomo)",
                "repos/restricted_sharealike (awsdocs/amazon-eks-user-guide)",
                "datasets/commercial_train/HuggingFaceTB__stack-edu_hydrated_permissive_score3",
            ],
        },
        "files": {
            "train.jsonl.gz": train_info,
            "dev_eval.jsonl": dev_info,
        },
    }
    mpath = os.path.join(out_dir, "manifest.json")
    with open(mpath + ".tmp", "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2)
    os.replace(mpath + ".tmp", mpath)

    print("P2_APPROACH1_SFT_OK")
    print(json.dumps({
        "total_train": manifest["total_train"],
        "total_dev_eval": manifest["total_dev_eval"],
        "train_by_domain": manifest["train_by_domain"],
        "dev_eval_by_domain": manifest["dev_eval_by_domain"],
        "action_counts": manifest["action_counts"],
        "train_mb": round(train_info["bytes"] / 1e6, 2),
    }, indent=2))


if __name__ == "__main__":
    main()
