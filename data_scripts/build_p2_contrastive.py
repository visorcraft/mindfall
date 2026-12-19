#!/usr/bin/env python3
"""Build commercial-clean P2 contrastive dataset (`p2_contrastive_v1`) for 150M retriever training.

Sources (all commercial-clean, zero restricted_nc / restricted_sharealike / stack-edu score3):
- Commercial git repos: MongrelDB, Laravel, Tokio, Vite, Webpack, FastAPI,
  Cloudflare (6 repos), AWS (SDK, CDK, Terraform), formal-papers (2019-2022)
- HuggingFaceTB/stack-edu_hydrated_permissive_score4 (permissive-only score >= 4)
- nebius/SWE-agent-trajectories, nvidia/SWE-Hero-openhands-trajectories,
  SWE-bench/SWE-smith-trajectories (strictly deduplicated by instance_id;
  train/dev strictly disjoint from locked_eval & p1_v1 SWE eval instances)
- nvidia/OpenCodeInstruct, nvidia/Nemotron-Science-v1, nvidia/OpenScienceReasoning-2

Outputs under `/work/runs/mindfall/manifests/p2_contrastive_v1/`:
- train.jsonl.gz
- dev.jsonl
- manifest.json (with counts, licenses, anti-leakage proof, SHA-256)
"""

from __future__ import annotations

import collections
import glob
import json
import os
import random
import re
import time
from typing import Any

import pyarrow.parquet as pq

from p2_common import (
    SEED,
    assert_commercial_clean_path,
    chunk_lines,
    classify_swe_instance,
    extract_symbols,
    iter_files,
    load_p1_exclusions,
    normalize_text,
    safe_read,
    stable_bucket,
    write_jsonl,
    write_jsonl_gz,
)

REPO_META: dict[str, tuple[str, str, str]] = {
    "mongreldb": ("mongreldb_git", "visorcraft/MongrelDB", "MIT/Apache-2.0"),
    "laravel": ("laravel", "laravel/framework", "MIT"),
    "tokio": ("tokio", "tokio-rs/tokio", "MIT"),
    "vite": ("vite", "vitejs/vite", "MIT"),
    "webpack": ("webpack", "webpack/webpack", "MIT"),
    "fastapi": ("fastapi", "fastapi/fastapi", "MIT"),
    "cf_workers_sdk": ("cloudflare", "cloudflare/workers-sdk", "Apache-2.0"),
    "cf_workerd": ("cloudflare", "cloudflare/workerd", "Apache-2.0"),
    "cf_docs": ("cloudflare", "cloudflare/cloudflare-docs", "CC-BY-4.0"),
    "cf_agents": ("cloudflare", "cloudflare/agents", "MIT"),
    "cf_terraform": ("cloudflare", "cloudflare/terraform-provider-cloudflare", "Apache-2.0"),
    "cf_templates": ("cloudflare", "cloudflare/templates", "MIT"),
    "aws_sdk": ("aws", "awsdocs/aws-doc-sdk-examples", "Apache-2.0"),
    "aws_cdk": ("aws", "aws-samples/aws-cdk-examples", "Apache-2.0"),
    "aws_terraform": ("aws", "hashicorp/terraform-provider-aws", "MPL-2.0"),
    "formal_papers_2019": ("formal_papers", "google-deepmind/formal-papers", "Apache-2.0"),
    "formal_papers_2020": ("formal_papers", "google-deepmind/formal-papers", "Apache-2.0"),
    "formal_papers_2021": ("formal_papers", "google-deepmind/formal-papers", "Apache-2.0"),
    "formal_papers_2022": ("formal_papers", "google-deepmind/formal-papers", "Apache-2.0"),
}


def _first_meaningful_line(text: str) -> str:
    for line in text.splitlines():
        s = line.strip()
        if len(s) >= 16 and not s.startswith(("import ", "use ", "#include", "package ", "from ")):
            return s[:200]
    return text.strip()[:200]


def _pick_hard_negs(pool: list[str], avoid_idx: int, rng: random.Random, k: int = 3) -> list[str]:
    n = len(pool)
    if n <= 1:
        return []
    out: list[str] = []
    seen = {avoid_idx}
    tries = 0
    while len(out) < k and tries < k * 8:
        tries += 1
        j = rng.randrange(n)
        if j in seen:
            continue
        seen.add(j)
        out.append(pool[j])
    return out


def main() -> None:
    rng = random.Random(SEED)
    work = os.environ.get("MINDFALL_WORK", "/work")
    export_dir = os.path.join(work, "runs/mindfall/manifests/_p2_git_export")
    out_dir = os.path.join(work, "runs/mindfall/manifests/p2_contrastive_v1")
    os.makedirs(out_dir, exist_ok=True)

    p1_manifest = os.path.join(work, "runs/mindfall/manifests/p1_v1/p1_manifest.json")
    p1_queries = os.path.join(work, "runs/mindfall/manifests/p1_v1/p1_queries_eval.jsonl")
    lme_s_path = os.path.join(work, "datasets/eval_benchmarks/xiaowu0162__longmemeval-cleaned/longmemeval_s_cleaned.json")
    excl = load_p1_exclusions(p1_manifest, p1_queries, lme_s_path)

    blocked_queries = excl["p1_eval_norm_queries"] | excl["locked_lme_norm_questions"]
    p1_swe_eval_ids: set[str] = excl["p1_swe_eval_ids"]

    train_records: list[dict[str, Any]] = []
    dev_records: list[dict[str, Any]] = []
    domain_train_counts = collections.Counter()
    domain_dev_counts = collections.Counter()
    seen_swe_instances: set[str] = set()
    swe_split_counts = collections.Counter()
    blocked_hits = 0

    def emit(
        *,
        split: str,
        domain: str,
        source: str,
        license_name: str,
        query: str,
        positive: str,
        negatives: list[str],
        metadata: dict[str, Any],
    ) -> None:
        nonlocal blocked_hits
        q_clean = query.strip()[:1200]
        p_clean = positive.strip()[:2200]
        if len(q_clean) < 16 or len(p_clean) < 40:
            return
        nq = normalize_text(q_clean)
        if nq in blocked_queries:
            blocked_hits += 1
            return
        negs = [x.strip()[:1600] for x in negatives if x and x.strip() and x.strip() != p_clean][:4]
        if not negs:
            return
        rec = {
            "id": f"p2c_{split[0]}_{len(train_records) if split == 'train' else len(dev_records):07d}",
            "domain": domain,
            "source": source,
            "license": license_name,
            "query": q_clean,
            "positive": p_clean,
            "negatives": negs,
            "metadata": metadata,
        }
        if split == "dev":
            dev_records.append(rec)
            domain_dev_counts[domain] += 1
        else:
            train_records.append(rec)
            domain_train_counts[domain] += 1

    # ------------------------------------------------------------------
    # 1. Commercial git snapshots (all 15 repos + formal-papers 2019-2022)
    # ------------------------------------------------------------------
    print("[p2-contrastive] 1/6 Processing commercial git snapshots...")
    snap_root = os.path.join(export_dir, "snapshots")
    for snap_name, (domain, source, lic) in REPO_META.items():
        sdir = os.path.join(snap_root, snap_name)
        if not os.path.isdir(sdir):
            continue
        chunks_pool: list[tuple[str, str, list[str]]] = []
        for rel, full in iter_files(sdir):
            txt = safe_read(full)
            if not txt:
                continue
            for s_line, e_line, body in chunk_lines(txt, win=55, overlap=10, max_chars=1800)[:4]:
                syms = extract_symbols(body, limit=4)
                chunks_pool.append((f"{rel}:L{s_line}-{e_line}", body, syms))
        if len(chunks_pool) < 4:
            continue
        bodies = [b for _, b, _ in chunks_pool]
        rng.shuffle(chunks_pool)
        limit = 1200 if domain in ("mongreldb_git", "cloudflare", "aws", "formal_papers") else 900
        for idx, (sym_path, body, syms) in enumerate(chunks_pool[:limit]):
            if syms:
                query = f"In {source} ({sym_path.split(':')[0]}), implementation and usage of {', '.join(syms[:2])}"
            else:
                query = f"In {source} ({sym_path.split(':')[0]}), code or documentation for: {_first_meaningful_line(body)}"
            # Hard negatives from same repo!
            negs = _pick_hard_negs(bodies, idx % len(bodies), rng, k=3)
            split = "dev" if stable_bucket(f"snap::{snap_name}::{sym_path}", 100) >= 97 else "train"
            emit(
                split=split,
                domain=domain,
                source=source,
                license_name=lic,
                query=query,
                positive=body,
                negatives=negs,
                metadata={"repo": snap_name, "symbol_path": sym_path},
            )

    # ------------------------------------------------------------------
    # 2. Bi-temporal git evolution hard negatives (new version = pos, old version = hard neg!)
    # ------------------------------------------------------------------
    print("[p2-contrastive] 2/6 Processing bi-temporal git evolution pairs...")
    hist_root = os.path.join(export_dir, "train_history")
    for repo_name in ("mongreldb", "laravel", "tokio"):
        domain, source, lic = REPO_META[repo_name]
        cfile = os.path.join(hist_root, repo_name, "commits.jsonl")
        bdir = os.path.join(hist_root, repo_name, "blobs")
        if not os.path.isfile(cfile):
            continue
        with open(cfile, "r", encoding="utf-8") as fh:
            commits = [json.loads(l) for l in fh if l.strip()]
        all_new_blobs: list[str] = []
        pairs: list[tuple[str, str, str, str, int, str]] = []
        for c in commits:
            subj = str(c.get("subject") or "").strip()
            ts_sec = int(c.get("ts_sec") or 0)
            sha = str(c.get("sha") or "")[:12]
            for f in c.get("files") or []:
                old_txt = safe_read(os.path.join(bdir, f["old_blob"]))
                new_txt = safe_read(os.path.join(bdir, f["new_blob"]))
                if not old_txt or not new_txt or old_txt == new_txt:
                    continue
                old_snip = old_txt[:1800]
                new_snip = new_txt[:1800]
                all_new_blobs.append(new_snip)
                pairs.append((f["path"], subj, old_snip, new_snip, ts_sec, sha))
        for i, (path, subj, old_snip, new_snip, ts_sec, sha) in enumerate(pairs):
            other_negs = _pick_hard_negs(all_new_blobs, i, rng, k=2)
            negs = [old_snip] + other_negs  # Superseded old revision is hardest negative!
            query = f"In {source} ({path}) after commit '{subj}', what is the updated implementation?"
            split = "dev" if stable_bucket(f"hist::{repo_name}::{sha}::{path}", 100) >= 95 else "train"
            emit(
                split=split,
                domain=domain,
                source=source,
                license_name=lic,
                query=query,
                positive=new_snip,
                negatives=negs,
                metadata={"repo": repo_name, "symbol_path": path, "sha": sha, "as_of_ts": ts_sec * 1_000_000_000},
            )

    # ------------------------------------------------------------------
    # 3. HuggingFaceTB/stack-edu_hydrated_permissive_score4 (NEVER score3!)
    # ------------------------------------------------------------------
    print("[p2-contrastive] 3/6 Processing stack-edu permissive score4...")
    stack_dir = os.path.join(work, "datasets/commercial_train/HuggingFaceTB__stack-edu_hydrated_permissive_score4")
    assert_commercial_clean_path(stack_dir)
    lang_dirs = sorted(d for d in os.listdir(stack_dir) if os.path.isdir(os.path.join(stack_dir, d)))
    per_lang_cap = 1400
    for lang in lang_dirs:
        pqs = sorted(glob.glob(os.path.join(stack_dir, lang, "*.parquet")))
        if not pqs:
            continue
        samples: list[tuple[str, str, str, str]] = []
        pf = pq.ParquetFile(pqs[0])
        for batch in pf.iter_batches(batch_size=512, columns=["repo_name", "path", "text", "license_type"]):
            repos = batch.column("repo_name").to_pylist()
            paths = batch.column("path").to_pylist()
            texts = batch.column("text").to_pylist()
            lics = batch.column("license_type").to_pylist()
            for r, p, t, l in zip(repos, paths, texts, lics):
                if not t or len(t) < 160:
                    continue
                if l and str(l).lower() not in ("permissive", "mit", "apache-2.0", "bsd-3-clause", "bsd-2-clause", "isc"):
                    continue
                samples.append((str(r or ""), str(p or ""), str(t)[:1800], str(l or "permissive")))
                if len(samples) >= per_lang_cap:
                    break
            if len(samples) >= per_lang_cap:
                break
        if len(samples) < 4:
            continue
        texts_pool = [s[2] for s in samples]
        for idx, (r, p, t, l) in enumerate(samples):
            syms = extract_symbols(t, limit=3)
            if syms:
                query = f"{lang} code in {p} defining {', '.join(syms)}: {_first_meaningful_line(t)}"
            else:
                query = f"{lang} source file {p}: {_first_meaningful_line(t)}"
            negs = _pick_hard_negs(texts_pool, idx, rng, k=3)
            split = "dev" if stable_bucket(f"stack4::{lang}::{r}::{p}", 100) >= 98 else "train"
            emit(
                split=split,
                domain="stack_edu_score4",
                source=f"HuggingFaceTB/stack-edu/{lang}",
                license_name=l,
                query=query,
                positive=t,
                negatives=negs,
                metadata={"language": lang, "repo": r, "symbol_path": p},
            )

    # ------------------------------------------------------------------
    # 4. SWE-agent, SWE-Hero, SWE-smith (strictly deduplicated by instance_id)
    # ------------------------------------------------------------------
    print("[p2-contrastive] 4/6 Processing SWE-agent / SWE-Hero / SWE-smith (instance_id disjoint)...")

    def _add_swe_pool(items: list[tuple[str, str, str, str, str]], domain: str, source: str, lic: str) -> None:
        if len(items) < 4:
            return
        patches = [x[2] for x in items]
        for idx, (iid, prob, patch, repo, split) in enumerate(items):
            negs = _pick_hard_negs(patches, idx, rng, k=3)
            emit(
                split=split,
                domain=domain,
                source=source,
                license_name=lic,
                query=prob,
                positive=patch,
                negatives=negs,
                metadata={"instance_id": iid, "repo": repo},
            )

    # 4a. SWE-agent
    swe_agent_items: list[tuple[str, str, str, str, str]] = []
    sa_pqs = sorted(glob.glob(os.path.join(work, "datasets/commercial_train/nebius__SWE-agent-trajectories/data/*.parquet")))
    for fp in sa_pqs[:6]:
        assert_commercial_clean_path(fp)
        pf = pq.ParquetFile(fp)
        for batch in pf.iter_batches(batch_size=512, columns=["instance_id", "trajectory", "generated_patch", "target"]):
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
                swe_split_counts[split] += 1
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
                swe_agent_items.append((iid_s, prob, str(patch)[:2000], repo, split))
                if len(swe_agent_items) >= 4500:
                    break
            if len(swe_agent_items) >= 4500:
                break
        if len(swe_agent_items) >= 4500:
            break
    _add_swe_pool(swe_agent_items, "swe_agent", "nebius/SWE-agent-trajectories", "CC-BY-4.0")

    # 4b. SWE-Hero
    swe_hero_items: list[tuple[str, str, str, str, str]] = []
    sh_pqs = sorted(glob.glob(os.path.join(work, "datasets/commercial_train/nvidia__SWE-Hero-openhands-trajectories/data/*.parquet")))
    for fp in sh_pqs[:6]:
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
                swe_split_counts[split] += 1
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
                swe_hero_items.append((iid_s, prob, str(patch)[:2000], str(repo or ""), split))
                if len(swe_hero_items) >= 4500:
                    break
            if len(swe_hero_items) >= 4500:
                break
        if len(swe_hero_items) >= 4500:
            break
    _add_swe_pool(swe_hero_items, "swe_hero", "nvidia/SWE-Hero-openhands-trajectories", "CC-BY-4.0")

    # 4c. SWE-smith
    swe_smith_items: list[tuple[str, str, str, str, str]] = []
    ss_pqs = sorted(glob.glob(os.path.join(work, "datasets/commercial_train/SWE-bench__SWE-smith-trajectories/data/*.parquet")))
    for fp in ss_pqs[:8]:
        assert_commercial_clean_path(fp)
        pf = pq.ParquetFile(fp)
        for batch in pf.iter_batches(batch_size=256, columns=["instance_id", "messages", "patch", "resolved"]):
            for iid, msgs_raw, patch, resolved in zip(
                batch.column("instance_id").to_pylist(),
                batch.column("messages").to_pylist(),
                batch.column("patch").to_pylist(),
                batch.column("resolved").to_pylist(),
            ):
                if not iid or not patch or len(str(patch)) < 60:
                    continue
                iid_s = str(iid).strip()
                if iid_s in seen_swe_instances:
                    continue
                split = classify_swe_instance(iid_s, p1_swe_eval_ids)
                seen_swe_instances.add(iid_s)
                swe_split_counts[split] += 1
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
                swe_smith_items.append((iid_s, prob, str(patch)[:2000], repo, split))
                if len(swe_smith_items) >= 4500:
                    break
            if len(swe_smith_items) >= 4500:
                break
        if len(swe_smith_items) >= 4500:
            break
    _add_swe_pool(swe_smith_items, "swe_smith", "SWE-bench/SWE-smith-trajectories", "MIT")

    # ------------------------------------------------------------------
    # 5. OpenCodeInstruct
    # ------------------------------------------------------------------
    print("[p2-contrastive] 5/6 Processing OpenCodeInstruct...")
    oci_pqs = sorted(glob.glob(os.path.join(work, "datasets/commercial_train/nvidia__OpenCodeInstruct/data/*.parquet")))
    oci_samples: list[tuple[str, str, str, str]] = []
    for fp in oci_pqs[:3]:
        assert_commercial_clean_path(fp)
        pf = pq.ParquetFile(fp)
        for batch in pf.iter_batches(batch_size=512, columns=["id", "input", "output", "domain", "average_test_score"]):
            for oid, inp, outp, dom, score in zip(
                batch.column("id").to_pylist(),
                batch.column("input").to_pylist(),
                batch.column("output").to_pylist(),
                batch.column("domain").to_pylist(),
                batch.column("average_test_score").to_pylist(),
            ):
                if score is not None and float(score) < 0.8:
                    continue
                if not inp or not outp or len(str(inp)) < 30 or len(str(outp)) < 60:
                    continue
                oci_samples.append((str(oid), str(inp)[:1000], str(outp)[:2000], str(dom or "code")))
                if len(oci_samples) >= 8000:
                    break
            if len(oci_samples) >= 8000:
                break
        if len(oci_samples) >= 8000:
            break
    oci_outs = [x[2] for x in oci_samples]
    for idx, (oid, inp, outp, dom) in enumerate(oci_samples):
        negs = _pick_hard_negs(oci_outs, idx, rng, k=3)
        split = "dev" if stable_bucket(f"oci::{oid}", 100) >= 98 else "train"
        emit(
            split=split,
            domain="opencodeinstruct",
            source="nvidia/OpenCodeInstruct",
            license_name="CC-BY-4.0",
            query=inp,
            positive=outp,
            negatives=negs,
            metadata={"source_id": oid, "subdomain": dom},
        )

    # ------------------------------------------------------------------
    # 6. Nemotron-Science-v1 + OpenScienceReasoning-2
    # ------------------------------------------------------------------
    print("[p2-contrastive] 6/6 Processing Nemotron-Science-v1 & OpenScienceReasoning-2...")
    ns_path = os.path.join(work, "datasets/commercial_train/nvidia__Nemotron-Science-v1/data/RQA.jsonl")
    assert_commercial_clean_path(ns_path)
    ns_samples: list[tuple[str, str, str]] = []
    if os.path.isfile(ns_path):
        with open(ns_path, "r", encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                row = json.loads(line)
                msgs = row.get("messages") or []
                u = next((str(m.get("content") or "") for m in msgs if m.get("role") == "user"), "")
                a = next((str(m.get("content") or "") for m in msgs if m.get("role") == "assistant"), "")
                if len(u) >= 30 and len(a) >= 60:
                    ns_samples.append((str(row.get("uuid") or len(ns_samples)), u[:1000], a[:2000]))
                    if len(ns_samples) >= 6000:
                        break
    ns_outs = [x[2] for x in ns_samples]
    for idx, (uid, u, a) in enumerate(ns_samples):
        negs = _pick_hard_negs(ns_outs, idx, rng, k=3)
        split = "dev" if stable_bucket(f"nemsci::{uid}", 100) >= 98 else "train"
        emit(
            split=split,
            domain="nemotron_science",
            source="nvidia/Nemotron-Science-v1",
            license_name="CC-BY-4.0",
            query=u,
            positive=a,
            negatives=negs,
            metadata={"uuid": uid},
        )

    osr_path = os.path.join(work, "datasets/commercial_train/nvidia__OpenScienceReasoning-2/train/OpenScienceReasoning-2.parquet")
    assert_commercial_clean_path(osr_path)
    osr_samples: list[tuple[str, str, str]] = []
    if os.path.isfile(osr_path):
        pf = pq.ParquetFile(osr_path)
        for batch in pf.iter_batches(batch_size=512, columns=["input", "output", "expected_answer"]):
            for i, (inp, outp, ans) in enumerate(zip(
                batch.column("input").to_pylist(),
                batch.column("output").to_pylist(),
                batch.column("expected_answer").to_pylist(),
            )):
                if not inp or not outp or len(str(inp)) < 30 or len(str(outp)) < 80:
                    continue
                osr_samples.append((f"osr_{len(osr_samples)}", str(inp)[:1000], str(outp)[:2000]))
                if len(osr_samples) >= 6000:
                    break
            if len(osr_samples) >= 6000:
                break
    osr_outs = [x[2] for x in osr_samples]
    for idx, (uid, u, a) in enumerate(osr_samples):
        negs = _pick_hard_negs(osr_outs, idx, rng, k=3)
        split = "dev" if stable_bucket(f"osr::{uid}", 100) >= 98 else "train"
        emit(
            split=split,
            domain="opensciencereasoning",
            source="nvidia/OpenScienceReasoning-2",
            license_name="CC-BY-4.0",
            query=u,
            positive=a,
            negatives=negs,
            metadata={"source_id": uid},
        )

    rng.shuffle(train_records)
    rng.shuffle(dev_records)

    train_info = write_jsonl_gz(os.path.join(out_dir, "train.jsonl.gz"), train_records, check_has_answer=True)
    dev_info = write_jsonl(os.path.join(out_dir, "dev.jsonl"), dev_records, check_has_answer=True)

    manifest = {
        "manifest_version": "p2_contrastive_v1",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "seed": SEED,
        "total_train": len(train_records),
        "total_dev": len(dev_records),
        "train_by_domain": dict(domain_train_counts),
        "dev_by_domain": dict(domain_dev_counts),
        "anti_leakage": {
            "p1_manifest_sha256": excl["p1_manifest_sha256"],
            "longmemeval_locked_test_ids_excluded": len(excl["locked_lme_ids"]),
            "p1_eval_queries_excluded": len(excl["p1_eval_norm_queries"]),
            "blocked_query_hits_dropped": blocked_hits,
            "swe_unique_instances_seen": len(seen_swe_instances),
            "swe_split_counts": dict(swe_split_counts),
            "stack_edu_tier": "hydrated_permissive_score4_only",
            "restricted_corpora_excluded": [
                "repos/restricted_nc (snap-research/locomo)",
                "repos/restricted_sharealike (awsdocs/amazon-eks-user-guide)",
                "datasets/commercial_train/HuggingFaceTB__stack-edu_hydrated_permissive_score3",
            ],
        },
        "files": {
            "train.jsonl.gz": train_info,
            "dev.jsonl": dev_info,
        },
    }
    mpath = os.path.join(out_dir, "manifest.json")
    with open(mpath + ".tmp", "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2)
    os.replace(mpath + ".tmp", mpath)

    print("P2_CONTRASTIVE_OK")
    print(json.dumps({
        "total_train": manifest["total_train"],
        "total_dev": manifest["total_dev"],
        "train_by_domain": manifest["train_by_domain"],
        "train_mb": round(train_info["bytes"] / 1e6, 2),
        "swe_split_counts": dict(swe_split_counts),
    }, indent=2))


if __name__ == "__main__":
    main()
