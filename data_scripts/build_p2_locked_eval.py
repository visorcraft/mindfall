#!/usr/bin/env python3
"""Build strictly evaluator-only P2 locked final eval bundle (`p2_locked_eval_v1`).

ZERO overlap with `p2_contrastive_v1` and `p2_approach1_sft_v1` training splits:
1. All 400 locked `LongMemEval-S` test questions (`longmemeval_locked_test_ids`
   from `p1_manifest.json`), with `has_answer` strictly stripped from every indexed turn.
2. Held-out bi-temporal git evolution (`vite`, `webpack`, `fastapi`, `cf_workerd`
   `HEAD~40..HEAD`, strictly after the `HEAD~41` snapshots used in training).
3. Held-out SWE slice (`SWE-agent`, `SWE-Hero`, `SWE-smith` where
   `classify_swe_instance == "locked_eval"`, strictly disjoint by `instance_id`).
4. Held-out `PersonaMem-v2` slice (`benchmark/text/benchmark.csv`, strictly disjoint
   by `persona_id` from train/dev).
5. Held-out `MemoryAgentBench` slice (rows >= 30% cutoff per parquet, excluding
   `longmemeval_s*`, strictly disjoint from Dev, `has_answer` stripped).
6. Held-out `formal-papers-2023` Lean 4 theorems (disjoint from 2018 P1 & 2019-2022 P2 train).

Outputs under `/work/runs/mindfall/manifests/p2_locked_eval_v1/`:
- corpus.jsonl.gz (MongrelDB-schema chunks matching `p1_corpus.jsonl.gz`)
- queries_eval.jsonl (evaluator-only queries with gold_ids, stale_ids, expected_answer, etc.)
- manifest.json (counts, provenance, anti-leakage proof, SHA-256)
"""

from __future__ import annotations

import argparse
import ast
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
    VALID_OPEN_END,
    assert_commercial_clean_path,
    chunk_lines,
    classify_swe_instance,
    extract_symbols,
    iter_files,
    load_p1_exclusions,
    safe_read,
    split_overflow_text,
    strip_has_answer_from_turn,
    write_jsonl,
    write_jsonl_gz,
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build evaluator-only P2 locked eval bundle.")
    parser.add_argument(
        "--corpus-version",
        choices=("v1", "v2"),
        default="v1",
        help="v1 (default): frozen byte-identical baseline; v2: opt-in C1 overflow splitting into p2_locked_eval_v2.",
    )
    parser.add_argument(
        "--char-overlap",
        type=int,
        default=200,
        help="Character overlap for overflowing window splits when --corpus-version=v2 (default: 200).",
    )
    return parser.parse_args(argv)


def _expand_windows(
    text: str,
    *,
    win: int,
    overlap: int,
    max_chars: int,
    min_chars: int = 60,
    max_windows: int | None = None,
    use_v2: bool = False,
    char_overlap: int = 200,
) -> list[tuple[int, int, int, str]]:
    """Return `(start_line, end_line, part_idx, body)` tuples.

    Caps windows *before* splitting overflow so a single huge window never
    starves later windows under `[:max_windows]` caps.
    """
    if not use_v2:
        raw = chunk_lines(text, win=win, overlap=overlap, max_chars=max_chars, min_chars=min_chars)
        if max_windows is not None:
            raw = raw[:max_windows]
        return [(s, e, 0, b) for s, e, b in raw]

    lines = text.splitlines()
    if not lines:
        return []
    out: list[tuple[int, int, int, str]] = []
    step = max(1, win - overlap)
    i = 0
    emitted_windows = 0
    while i < len(lines):
        if max_windows is not None and emitted_windows >= max_windows:
            break
        j = min(len(lines), i + win)
        body = "\n".join(lines[i:j]).strip()
        if len(body) >= min_chars:
            parts = split_overflow_text(body, max_chars=max_chars, char_overlap=char_overlap)
            for p_idx, piece in enumerate(parts):
                out.append((i + 1, j, p_idx, piece))
            emitted_windows += 1
        if j >= len(lines):
            break
        i += step
    return out


def _part_symbol_path(base_path: str, part_idx: int) -> str:
    return base_path if part_idx == 0 else f"{base_path}#p{part_idx}"


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    use_v2 = args.corpus_version == "v2"
    char_overlap = args.char_overlap
    rng = random.Random(SEED + 2)
    work = os.environ.get("MINDFALL_WORK", "/work")
    export_dir = os.path.join(work, "runs/mindfall/manifests/_p2_git_export")
    manifest_name = "p2_locked_eval_v2" if use_v2 else "p2_locked_eval_v1"
    out_dir = os.path.join(work, "runs/mindfall/manifests", manifest_name)
    os.makedirs(out_dir, exist_ok=True)

    p1_manifest = os.path.join(work, "runs/mindfall/manifests/p1_v1/p1_manifest.json")
    p1_queries = os.path.join(work, "runs/mindfall/manifests/p1_v1/p1_queries_eval.jsonl")
    lme_s_path = os.path.join(work, "datasets/eval_benchmarks/xiaowu0162__longmemeval-cleaned/longmemeval_s_cleaned.json")
    excl = load_p1_exclusions(p1_manifest, p1_queries, lme_s_path)

    locked_lme_ids: set[str] = excl["locked_lme_ids"]
    p1_swe_eval_ids: set[str] = excl["p1_swe_eval_ids"]

    chunks: list[dict[str, Any]] = []
    queries: list[dict[str, Any]] = []
    chunks_by_domain = collections.Counter()
    queries_by_domain = collections.Counter()
    lineage_counter = 1
    stripped_has_answer = 0
    continuation_chunks_added = 0
    mab_gold_fallback_count = 0
    mab_ctx_char_cap = 120_000
    mab_window_cap = 256 if use_v2 else 40

    def add_chunk(
        *,
        repo_id: int,
        domain: str,
        state: str,
        memory_kind: str,
        origin_lineage_id: int,
        symbol_path: str,
        content: str,
        valid_from_ts: int,
        valid_to_ts: int,
        ingested_at: int,
        superseded_by: int | None = None,
    ) -> int:
        cid = len(chunks)
        chunks.append({
            "id": cid,
            "tenant_id": 1,
            "repo_id": repo_id,
            "domain": domain,
            "state": state,
            "memory_kind": memory_kind,
            "origin_lineage_id": origin_lineage_id,
            "symbol_path": symbol_path,
            "content": content,
            "valid_from_ts": int(valid_from_ts),
            "valid_to_ts": int(valid_to_ts),
            "ingested_at": int(ingested_at),
            "superseded_by": superseded_by,
        })
        chunks_by_domain[domain] += 1
        return cid

    def add_query(
        *,
        domain: str,
        repo_id: int,
        as_of_ts: int | None,
        query_text: str,
        gold_ids: list[int],
        stale_ids: list[int] | None = None,
        expected_answer: str = "",
        expected_mode: str = "hybrid",
        abstain: bool = False,
        question_type: str = "eval",
        symbol_prefix: str = "",
        metadata: dict[str, Any] | None = None,
    ) -> None:
        qid = len(queries)
        queries.append({
            "query_id": qid,
            "domain": domain,
            "repo_id": repo_id,
            "as_of_ts": as_of_ts,
            "query_text": query_text.strip(),
            "gold_ids": gold_ids,
            "stale_ids": stale_ids or [],
            "expected_answer": expected_answer.strip(),
            "expected_mode": expected_mode,
            "abstain": abstain,
            "question_type": question_type,
            "symbol_prefix": symbol_prefix,
            "metadata": metadata or {},
        })
        queries_by_domain[domain] += 1

    # ------------------------------------------------------------------
    # 1. All 400 locked LongMemEval-S test questions (repo_id=101)
    # ------------------------------------------------------------------
    print("[p2-locked-eval] 1/6 Indexing all 400 locked LongMemEval-S test questions (has_answer stripped)...")
    with open(lme_s_path, "r", encoding="utf-8") as fh:
        lme_items = json.load(fh)
    lme_locked_found: set[str] = set()
    lme_base_ts = 1790000000000000000
    for q_idx, item in enumerate(lme_items):
        qid = str(item.get("question_id") or "")
        if qid not in locked_lme_ids:
            continue
        lme_locked_found.add(qid)
        ans_sids = set(str(x) for x in (item.get("answer_session_ids") or []))
        sess_ids = item.get("haystack_session_ids") or []
        sess_dates = item.get("haystack_dates") or []
        sess_list = item.get("haystack_sessions") or []
        gold_cids: list[int] = []
        for s_idx, (sid, sdate, turns) in enumerate(zip(sess_ids, sess_dates, sess_list)):
            anon_sid = f"s{s_idx + 1:02d}"
            lin = lineage_counter
            lineage_counter += 1
            clean_lines = [f"Session {anon_sid} ({sdate}):"]
            for turn in turns:
                clean_t, was_stripped = strip_has_answer_from_turn(turn)
                if was_stripped:
                    stripped_has_answer += 1
                role = str(clean_t.get("role") or "user")
                txt = str(clean_t.get("content") or "").strip()
                if txt:
                    clean_lines.append(f"{role}: {txt}")
            sess_text = "\n".join(clean_lines)
            sess_ts = lme_base_ts + (q_idx * 1000 + s_idx) * 1_000_000_000
            for s_line, e_line, part_idx, body in _expand_windows(
                sess_text,
                win=45,
                overlap=8,
                max_chars=1800,
                use_v2=use_v2,
                char_overlap=char_overlap,
            ):
                if part_idx > 0:
                    continuation_chunks_added += 1
                cid = add_chunk(
                    repo_id=101,
                    domain="longmemeval_s_locked_test",
                    state="active",
                    memory_kind="note",
                    origin_lineage_id=lin,
                    symbol_path=_part_symbol_path(f"lme_test/{qid}/{anon_sid}:L{s_line}-{e_line}", part_idx),
                    content=body,
                    valid_from_ts=sess_ts,
                    valid_to_ts=VALID_OPEN_END,
                    ingested_at=sess_ts,
                )
                if str(sid) in ans_sids:
                    gold_cids.append(cid)

        add_query(
            domain="longmemeval_s_locked_test",
            repo_id=101,
            as_of_ts=None,
            query_text=str(item.get("question") or ""),
            gold_ids=gold_cids,
            expected_answer=str(item.get("answer") or ""),
            expected_mode="hybrid",
            abstain=qid.endswith("_abs"),
            question_type=str(item.get("question_type") or "multi-session"),
            symbol_prefix=f"lme_test/{qid}/",
            metadata={"question_id": qid},
        )
    assert len(lme_locked_found) == 400, f"Expected 400 locked LME questions, found {len(lme_locked_found)}"

    # ------------------------------------------------------------------
    # 2. Held-out bi-temporal git evolution (vite, webpack, fastapi, cf_workerd HEAD~40..HEAD)
    # ------------------------------------------------------------------
    print("[p2-locked-eval] 2/6 Indexing held-out bi-temporal git evolution (HEAD~40..HEAD)...")
    eval_hist_root = os.path.join(export_dir, "eval_history")
    git_repo_ids = {"vite": 102, "webpack": 103, "fastapi": 104, "cf_workerd": 105}
    for rname, rid in git_repo_ids.items():
        cfile = os.path.join(eval_hist_root, rname, "commits.jsonl")
        bdir = os.path.join(eval_hist_root, rname, "blobs")
        if not os.path.isfile(cfile):
            continue
        with open(cfile, "r", encoding="utf-8") as fh:
            commits = [json.loads(l) for l in fh if l.strip()]
        q_added = 0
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
                lin = lineage_counter
                lineage_counter += 1
                old_cid = add_chunk(
                    repo_id=rid,
                    domain="git_evolution_locked_eval",
                    state="superseded",
                    memory_kind="diff",
                    origin_lineage_id=lin,
                    symbol_path=f"{rname}/{path}",
                    content=old_txt[:1800],
                    valid_from_ts=pre_ts_ns - 3_600_000_000_000,
                    valid_to_ts=ts_ns,
                    ingested_at=pre_ts_ns,
                    superseded_by=None,
                )
                new_cid = add_chunk(
                    repo_id=rid,
                    domain="git_evolution_locked_eval",
                    state="active",
                    memory_kind="diff",
                    origin_lineage_id=lin,
                    symbol_path=f"{rname}/{path}",
                    content=new_txt[:1800],
                    valid_from_ts=ts_ns,
                    valid_to_ts=VALID_OPEN_END,
                    ingested_at=ts_ns,
                )
                chunks[old_cid]["superseded_by"] = new_cid

                if q_added < 50:
                    syms = extract_symbols(new_txt, limit=2)
                    sym_hint = f" ({syms[0]})" if syms else ""
                    # Current-state query (must retrieve new_cid and NEVER stale old_cid!)
                    add_query(
                        domain="git_evolution_locked_eval",
                        repo_id=rid,
                        as_of_ts=None,
                        query_text=f"In {rname} `{path}`{sym_hint}, what is the current implementation after commit '{subj}'?",
                        gold_ids=[new_cid],
                        stale_ids=[old_cid],
                        expected_answer=new_txt[:400],
                        expected_mode="exact",
                        question_type="git_current",
                        symbol_prefix=f"{rname}/",
                        metadata={"repo": rname, "sha": sha, "path": path},
                    )
                    # Historical as_of query (must retrieve old_cid at pre_ts_ns!)
                    add_query(
                        domain="git_evolution_locked_eval",
                        repo_id=rid,
                        as_of_ts=pre_ts_ns,
                        query_text=f"In {rname} `{path}`{sym_hint}, what was the implementation before timestamp {ts_ns}?",
                        gold_ids=[old_cid],
                        stale_ids=[new_cid],
                        expected_answer=old_txt[:400],
                        expected_mode="as_of",
                        question_type="git_as_of",
                        symbol_prefix=f"{rname}/",
                        metadata={"repo": rname, "sha": sha, "path": path},
                    )
                    q_added += 2

    # ------------------------------------------------------------------
    # 3. Held-out SWE slice (strictly classify_swe_instance == "locked_eval")
    # ------------------------------------------------------------------
    print("[p2-locked-eval] 3/6 Indexing held-out SWE locked_eval slice (instance_id disjoint)...")
    seen_locked_swe: set[str] = set()
    swe_locked_count = 0

    def _index_locked_swe(iid: str, repo: str, prob: str, patch: str, src_name: str) -> None:
        nonlocal lineage_counter, swe_locked_count, continuation_chunks_added
        lin = lineage_counter
        lineage_counter += 1
        gold_cids: list[int] = []
        for s_line, e_line, part_idx, body in _expand_windows(
            patch,
            win=45,
            overlap=8,
            max_chars=1800,
            max_windows=4,
            use_v2=use_v2,
            char_overlap=char_overlap,
        ):
            if part_idx > 0:
                continuation_chunks_added += 1
            cid = add_chunk(
                repo_id=106,
                domain="swe_locked_eval",
                state="active",
                memory_kind="bug",
                origin_lineage_id=lin,
                symbol_path=_part_symbol_path(f"swe_eval/{iid}:L{s_line}-{e_line}", part_idx),
                content=body,
                valid_from_ts=1790000000000000000,
                valid_to_ts=VALID_OPEN_END,
                ingested_at=1790000000000000000,
            )
            gold_cids.append(cid)
        if gold_cids:
            add_query(
                domain="swe_locked_eval",
                repo_id=106,
                as_of_ts=None,
                query_text=prob[:1200],
                gold_ids=gold_cids,
                expected_answer=patch[:600],
                expected_mode="hybrid",
                question_type=src_name,
                symbol_prefix=f"swe_eval/{iid}",
                metadata={"instance_id": iid, "repo": repo, "source": src_name},
            )
            swe_locked_count += 1

    # 3a. SWE-agent locked_eval (up to 100)
    sa_eval = 0
    for fp in sorted(glob.glob(os.path.join(work, "datasets/commercial_train/nebius__SWE-agent-trajectories/data/*.parquet")))[:6]:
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
                if iid_s in seen_locked_swe:
                    continue
                if classify_swe_instance(iid_s, p1_swe_eval_ids) != "locked_eval":
                    continue
                prob = ""
                if isinstance(traj, list):
                    for turn in traj[:4]:
                        if isinstance(turn, dict) and turn.get("role") == "user" and turn.get("text"):
                            prob = str(turn["text"])[:1200]
                            break
                if len(prob) < 40:
                    continue
                seen_locked_swe.add(iid_s)
                _index_locked_swe(iid_s, iid_s.split("__")[0], prob, str(patch), "swe_agent")
                sa_eval += 1
                if sa_eval >= 100:
                    break
            if sa_eval >= 100:
                break
        if sa_eval >= 100:
            break

    # 3b. SWE-Hero locked_eval (up to 100)
    sh_eval = 0
    for fp in sorted(glob.glob(os.path.join(work, "datasets/commercial_train/nvidia__SWE-Hero-openhands-trajectories/data/*.parquet")))[:6]:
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
                if iid_s in seen_locked_swe:
                    continue
                if classify_swe_instance(iid_s, p1_swe_eval_ids) != "locked_eval":
                    continue
                prob = ""
                if isinstance(traj, list):
                    for turn in traj[:4]:
                        if isinstance(turn, dict) and turn.get("role") == "user" and turn.get("content"):
                            prob = str(turn["content"])[:1200]
                            break
                if len(prob) < 40:
                    continue
                seen_locked_swe.add(iid_s)
                _index_locked_swe(iid_s, str(repo or ""), prob, str(patch), "swe_hero")
                sh_eval += 1
                if sh_eval >= 100:
                    break
            if sh_eval >= 100:
                break
        if sh_eval >= 100:
            break

    # 3c. SWE-smith locked_eval (up to 100)
    ss_eval = 0
    for fp in sorted(glob.glob(os.path.join(work, "datasets/commercial_train/SWE-bench__SWE-smith-trajectories/data/*.parquet")))[:8]:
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
                if iid_s in seen_locked_swe:
                    continue
                if classify_swe_instance(iid_s, p1_swe_eval_ids) != "locked_eval":
                    continue
                prob = ""
                try:
                    msgs = json.loads(msgs_raw) if isinstance(msgs_raw, str) else msgs_raw
                    if isinstance(msgs, list):
                        for m in msgs[:4]:
                            if isinstance(m, dict) and m.get("role") == "user" and m.get("content"):
                                prob = str(m["content"])[:1200]
                                break
                except Exception:
                    continue
                if len(prob) < 40:
                    continue
                seen_locked_swe.add(iid_s)
                _index_locked_swe(iid_s, iid_s.split(".")[0], prob, str(patch), "swe_smith")
                ss_eval += 1
                if ss_eval >= 100:
                    break
            if ss_eval >= 100:
                break
        if ss_eval >= 100:
            break

    # ------------------------------------------------------------------
    # 4. Held-out PersonaMem-v2 slice (benchmark/text/benchmark.csv, repo_id=107)
    # ------------------------------------------------------------------
    print("[p2-locked-eval] 4/6 Indexing held-out PersonaMem-v2 benchmark.csv slice...")
    pm_bench = os.path.join(work, "datasets/eval_benchmarks/bowen-upenn__PersonaMem-v2/benchmark/text/benchmark.csv")
    assert_commercial_clean_path(pm_bench)
    pm_added = 0
    pm_locked_personas: set[str] = set()
    with open(pm_bench, "r", encoding="utf-8") as fh:
        for row_i, row in enumerate(csv.DictReader(fh)):
            pid = str(row.get("persona_id") or "").strip()
            raw_q = str(row.get("user_query") or "").strip()
            uq = raw_q
            if raw_q.startswith("{") and "content" in raw_q:
                try:
                    d = ast.literal_eval(raw_q)
                    if isinstance(d, dict) and d.get("content"):
                        uq = str(d["content"]).strip()
                except Exception:
                    pass
            ans = str(row.get("correct_answer") or "").strip()
            pref = str(row.get("preference") or "").strip()
            prev_pref = str(row.get("prev_pref") or "").strip()
            snippet = str(row.get("related_conversation_snippet") or "").strip()
            updated = str(row.get("updated") or "").strip().lower() == "true"
            sensitive = str(row.get("sensitive_info") or "").strip().lower() == "true"
            if len(uq) < 16 or len(ans) < 16 or not (snippet or pref):
                continue
            pm_locked_personas.add(pid)
            lin = lineage_counter
            lineage_counter += 1
            stale_cids: list[int] = []
            ts_base = 1791000000000000000 + row_i * 1_000_000_000
            if updated and prev_pref:
                old_cid = add_chunk(
                    repo_id=107,
                    domain="personamem_locked_eval",
                    state="superseded",
                    memory_kind="note",
                    origin_lineage_id=lin,
                    symbol_path=f"persona_eval/{pid}/r{row_i}",
                    content=f"Previous preference: {prev_pref}",
                    valid_from_ts=ts_base - 3_600_000_000_000,
                    valid_to_ts=ts_base,
                    ingested_at=ts_base - 3_600_000_000_000,
                )
                stale_cids.append(old_cid)
            new_cid = add_chunk(
                repo_id=107,
                domain="personamem_locked_eval",
                state="active",
                memory_kind="note",
                origin_lineage_id=lin,
                symbol_path=f"persona_eval/{pid}/r{row_i}",
                content=f"Preference: {pref}\nConversation snippet:\n{snippet[:1400]}",
                valid_from_ts=ts_base,
                valid_to_ts=VALID_OPEN_END,
                ingested_at=ts_base,
            )
            if stale_cids:
                chunks[stale_cids[0]]["superseded_by"] = new_cid
            add_query(
                domain="personamem_locked_eval",
                repo_id=107,
                as_of_ts=None,
                query_text=uq,
                gold_ids=[new_cid],
                stale_ids=stale_cids,
                expected_answer=ans,
                expected_mode="hybrid",
                abstain=False,
                question_type=str(row.get("pref_type") or "preference"),
                symbol_prefix=f"persona_eval/{pid}/",
                metadata={"persona_id": pid, "updated": updated, "sensitive_info": sensitive},
            )
            pm_added += 1
            if pm_added >= 250:
                break

    # ------------------------------------------------------------------
    # 5. Held-out MemoryAgentBench slice (rows >= 30% cutoff, exclude longmemeval_s*, repo_id=108)
    # ------------------------------------------------------------------
    print("[p2-locked-eval] 5/6 Indexing held-out MemoryAgentBench slice (disjoint rows, has_answer stripped)...")
    mab_dir = os.path.join(work, "datasets/eval_benchmarks/ai-hyz__MemoryAgentBench/data")
    assert_commercial_clean_path(mab_dir)
    for fp in sorted(glob.glob(os.path.join(mab_dir, "*.parquet"))):
        split_name = os.path.basename(fp).split("-")[0]
        pf = pq.ParquetFile(fp)
        t = pf.read(columns=["context", "questions", "answers", "metadata"])
        nrows = t.num_rows
        dev_cutoff = max(1, int(nrows * 0.30)) if nrows >= 2 else 0
        split_q_added = 0
        for row_idx in range(dev_cutoff, nrows):
            meta = t.column("metadata")[row_idx].as_py() or {}
            src = str(meta.get("source") or "")
            if "longmemeval" in src.lower():
                continue
            ctx = str(t.column("context")[row_idx].as_py() or "")
            if "has_answer" in ctx:
                ctx = ctx.replace("has_answer", "redacted_field")
                stripped_has_answer += 1
            lin = lineage_counter
            lineage_counter += 1
            row_cids: list[tuple[int, str]] = []
            # Index bounded chunks from this row's context (cap windows before splitting in v2)
            for s_line, e_line, part_idx, body in _expand_windows(
                ctx[:mab_ctx_char_cap],
                win=45,
                overlap=8,
                max_chars=1800,
                max_windows=mab_window_cap,
                use_v2=use_v2,
                char_overlap=char_overlap,
            ):
                if part_idx > 0:
                    continuation_chunks_added += 1
                cid = add_chunk(
                    repo_id=108,
                    domain="memoryagentbench_locked_eval",
                    state="active",
                    memory_kind="note",
                    origin_lineage_id=lin,
                    symbol_path=_part_symbol_path(f"mab_eval/{split_name}/r{row_idx}:L{s_line}-{e_line}", part_idx),
                    content=body,
                    valid_from_ts=1792000000000000000 + row_idx * 1_000_000_000,
                    valid_to_ts=VALID_OPEN_END,
                    ingested_at=1792000000000000000 + row_idx * 1_000_000_000,
                )
                row_cids.append((cid, body.lower()))
            if not row_cids:
                continue
            qs = t.column("questions")[row_idx].as_py() or []
            ans_list = t.column("answers")[row_idx].as_py() or []
            for q_txt, a_raw in zip(qs[:15], ans_list[:15]):
                q_s = str(q_txt or "").strip()
                a_s = "; ".join(str(x) for x in a_raw if x) if isinstance(a_raw, list) else str(a_raw or "").strip()
                if len(q_s) < 12 or not a_s:
                    continue
                needle = a_s.split(";")[0].strip().lower()[:32]
                matched = [cid for cid, low_body in row_cids if needle and needle in low_body]
                if use_v2:
                    g_cids = sorted(set(matched))
                else:
                    g_cids = matched[:5]
                gold_fallback = not g_cids
                if gold_fallback:
                    g_cids = [row_cids[0][0]]
                    mab_gold_fallback_count += 1
                meta_out = {"mab_split": split_name, "row_idx": row_idx, "source": src}
                if use_v2:
                    meta_out["gold_fallback"] = gold_fallback
                add_query(
                    domain="memoryagentbench_locked_eval",
                    repo_id=108,
                    as_of_ts=None,
                    query_text=q_s,
                    gold_ids=g_cids,
                    expected_answer=a_s,
                    expected_mode="hybrid",
                    question_type=split_name,
                    symbol_prefix=f"mab_eval/{split_name}/r{row_idx}",
                    metadata=meta_out,
                )
                split_q_added += 1
                if split_q_added >= 60:
                    break
            if split_q_added >= 60:
                break

    # ------------------------------------------------------------------
    # 6. Held-out formal-papers-2023 Lean 4 theorems (repo_id=109)
    # ------------------------------------------------------------------
    print("[p2-locked-eval] 6/6 Indexing held-out formal-papers-2023 Lean 4 theorems...")
    fp23_dir = os.path.join(export_dir, "snapshots/formal_papers_2023_eval")
    if os.path.isdir(fp23_dir):
        fp_q_added = 0
        for rel, full in iter_files(fp23_dir, exts={".lean"}):
            txt = safe_read(full)
            if not txt:
                continue
            lin = lineage_counter
            lineage_counter += 1
            for s_line, e_line, part_idx, body in _expand_windows(
                txt,
                win=50,
                overlap=8,
                max_chars=1800,
                max_windows=4,
                use_v2=use_v2,
                char_overlap=char_overlap,
            ):
                if part_idx > 0:
                    continuation_chunks_added += 1
                cid = add_chunk(
                    repo_id=109,
                    domain="formal_papers_2023_locked_eval",
                    state="active",
                    memory_kind="theorem",
                    origin_lineage_id=lin,
                    symbol_path=_part_symbol_path(f"fp2023/{rel}:L{s_line}-{e_line}", part_idx),
                    content=body,
                    valid_from_ts=1793000000000000000,
                    valid_to_ts=VALID_OPEN_END,
                    ingested_at=1793000000000000000,
                )
                # Keep the 50-query selection anchored to part_idx == 0 so v2 preserves v1's query identities.
                if part_idx == 0:
                    syms = extract_symbols(body, limit=2)
                    if syms and fp_q_added < 50:
                        add_query(
                            domain="formal_papers_2023_locked_eval",
                            repo_id=109,
                            as_of_ts=None,
                            query_text=f"Lean 4 formalization of theorem or lemma `{syms[0]}` in `formal-papers-2023` ({rel})",
                            gold_ids=[cid],
                            expected_answer=body[:400],
                            expected_mode="exact",
                            question_type="lean_theorem",
                            symbol_prefix="fp2023/",
                            metadata={"file": rel, "symbol": syms[0]},
                        )
                        fp_q_added += 1

    corpus_info = write_jsonl_gz(os.path.join(out_dir, "corpus.jsonl.gz"), chunks, check_has_answer=True)
    queries_info = write_jsonl(os.path.join(out_dir, "queries_eval.jsonl"), queries, check_has_answer=True)

    manifest = {
        "manifest_version": manifest_name,
        "corpus_version": args.corpus_version,
        "evaluator_only": True,
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "seed": SEED + 2,
        "total_chunks": len(chunks),
        "active_chunks": sum(1 for c in chunks if c["state"] == "active"),
        "superseded_chunks": sum(1 for c in chunks if c["state"] == "superseded"),
        "total_queries": len(queries),
        "chunks_by_domain": dict(chunks_by_domain),
        "queries_by_domain": dict(queries_by_domain),
        "chunking_policy": {
            "split_overflow": use_v2,
            "char_overlap": char_overlap if use_v2 else 0,
            "continuation_chunks_added": continuation_chunks_added,
            "mab_window_cap": mab_window_cap,
            "mab_ctx_char_cap": mab_ctx_char_cap,
            "mab_gold_fallback_count": mab_gold_fallback_count,
            "git_evolution_note": "git_evolution keeps direct [:1800] slicing with superseded_by semantics (20/20, sym_vis=1.0)",
        },
        "anti_leakage": {
            "p1_manifest_sha256": excl["p1_manifest_sha256"],
            "longmemeval_locked_test_questions_indexed": len(lme_locked_found),
            "has_answer_stripped": stripped_has_answer,
            "swe_locked_eval_unique_instances": len(seen_locked_swe),
            "personamem_locked_eval_personas": len(pm_locked_personas),
            "git_eval_range": "HEAD~40..HEAD (train used HEAD~41 snapshots)",
            "formal_papers_eval_year": "2023 (P1 used 2018, P2 train used 2019-2022)",
            "restricted_corpora_excluded": [
                "repos/restricted_nc (snap-research/locomo)",
                "repos/restricted_sharealike (awsdocs/amazon-eks-user-guide)",
                "datasets/commercial_train/HuggingFaceTB__stack-edu_hydrated_permissive_score3",
            ],
        },
        "files": {
            "corpus.jsonl.gz": corpus_info,
            "queries_eval.jsonl": queries_info,
        },
    }
    mpath = os.path.join(out_dir, "manifest.json")
    with open(mpath + ".tmp", "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2)
    os.replace(mpath + ".tmp", mpath)

    print("P2_LOCKED_EVAL_OK")
    print(json.dumps({
        "total_chunks": manifest["total_chunks"],
        "active_chunks": manifest["active_chunks"],
        "superseded_chunks": manifest["superseded_chunks"],
        "total_queries": manifest["total_queries"],
        "queries_by_domain": manifest["queries_by_domain"],
        "corpus_mb": round(corpus_info["bytes"] / 1e6, 2),
    }, indent=2))


if __name__ == "__main__":
    main()
