"""Build the 100% commercial-clean, zero-PII, zero-leakage, trainer-verified `v44_balanced_v2` dataset.

Addresses EVERY P0 and P1 finding from `codex`'s independent audit of `v44_balanced`:
- P0 #1 (Commercial-clean provenance): Excludes ALL `memoryagentbench_dev` rows AND ANY
  archival row mentioning `mab/Accurate_Retrieval` or `mab/Test_Time_Learning` anywhere in
  `doc_txt` (including uncited distractors), removing all 33 ShareAlike (`CC-BY-SA-4.0`) rows
  and unsupported MemoryAgentBench movie-ID rows.
- P0 #2 (Comprehensive PII screening): Screens `question + answer + doc_txt` across EVERY
  row and EVERY source for SSNs, email addresses, telephone numbers, passwords, API keys,
  account numbers, and passports (zero SSN/email/phone leaks).
- P1 #3 (No broken/truncated archival contexts or stripped mutation confirmations):
  - Drops `v43_*_supersede` / `v43_stale_supersede_recovery` / `v43_supersede_hard_neg`
    rows whose `<mem_supersede>` operation was stripped during QA extraction.
  - Keeps ONLY complete, JSON-valid `personamem_dev` rows (reusing `v44_clean`'s verified
    complete PersonaMem rows, excluding all 900-char truncated JSON snippets).
  - Keeps clean read-only `v4_exact_symbol_copy` (filtering unfinished code conditionals),
    `v4_temporal_as_of`, `v43_short_repo_lookup`, `v4_two_hop_refinement`,
    `v41_hybrid_unscoped` (minus any `mab/*` block), and `v4_irrelevant_abstain`.
- Retains ALL verified `w21_2700` rows (2,698), ALL `v44_multisession_personal_sft` rows
  (3,040), ALL 225 verified software/git rows, and `multidoc_conflict_sft_v2.jsonl` (240,
  0 stale, 0 ties).
- Enforces strict 0 exact / 0 QA / 0 8-gram overlap against LongMemEval-S (500) and
  Locked-120 (120), plus real Bolt tokenizer & eval-packer 0.00% skip verification.

Outputs to `$MINDFALL_ROOT/data/v44_balanced_v3/` (never modifying originals).
"""

from __future__ import annotations

import gzip
import hashlib
import json
import os
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_v44_clean_training_data as v44  # noqa: E402
import train_approach2_mongrel_kv_lora as trainer  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

ROOT = Path(os.environ.get("MINDFALL_ROOT", "."))
DATA = ROOT / "data"
OUT = DATA / "v44_balanced_v3"
MAIN_OUT = "p4_approach1_sft_v44_balanced_v3_docs_train.jsonl.gz"
CONFLICT_OUT = "multidoc_conflict_sft_v2.jsonl"
SEED = 44033

ANY_BLOCK_RE = re.compile(
    r"^\[mem:(\d+)([^\]]*)\]\n(.*?)(?=\n(?:\[/?mem:|</mem_result>)|\Z)",
    re.M | re.S,
)
# P0 #1: Reject any MemoryAgentBench / ShareAlike / NC-derived evidence (even as uncited distractors)
PROHIBITED_PROVENANCE_RE = re.compile(
    r"cc-by-sa-4\.0|sharealike|syn_tms|cc-by-nc|\bmab/|memoryagentbench",
    re.I,
)
# P0 #2: Comprehensive PII check across question, answer, and ALL evidence bodies
COMPREHENSIVE_PII_RE = re.compile(
    r"\b\d{3}-\d{2}-\d{4}\b"
    r"|\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"
    r"|(?<!\d)(?:\+?1[-.\s]?)?(?:\(\d{3}\)|\d{3})[-.\s]\d{3}[-.\s]\d{4}(?!\d)"
    r"|\b(?:ssn|social[\s_-]*security|passport(?:[\s_-]*(?:number|num|no))?|account[\s_-]*(?:number|num|no)|api[\s_-]*key|password)\b",
    re.I,
)
# Only read-only archival domains whose QA extraction preserves full grounding
SAFE_READONLY_ARCHIVAL_DOMAINS = {
    "v4_exact_symbol_copy",
    "v4_temporal_as_of",
    "v43_short_repo_lookup",
    "v4_two_hop_refinement",
    "v41_hybrid_unscoped",
    "v4_irrelevant_abstain",
}


def extract_all_blocks(doc_txt: str) -> List[Tuple[str, str, str]]:
    return [(m.group(1), m.group(2), m.group(3).strip()) for m in ANY_BLOCK_RE.finditer(doc_txt or "")]


def normalize_doc_txt(doc_txt: str) -> str:
    blocks = extract_all_blocks(doc_txt)
    if not blocks:
        return ""
    m_open = re.search(r"<mem_result[^>]*>", doc_txt or "")
    open_tag = m_open.group(0) if m_open else '<mem_result op="query" mode="hybrid">'
    parts = [open_tag]
    seen_ids: Set[str] = set()
    for mid, attrs, body in blocks:
        if mid in seen_ids:
            continue
        seen_ids.add(mid)
        parts.append(f"[mem:{mid}{attrs}]\n{body}\n[/mem:{mid}]")
    parts.append("</mem_result>")
    return "\n".join(parts)


def has_truncated_code_tail(answer: str) -> bool:
    """Catch unfinished code snippets inside fenced blocks (e.g. trailing `if ...:` or `else:` or `return`)."""
    if answer.count("```") % 2 != 0 or answer.endswith(("...", "…")):
        return True
    for code in re.findall(r"```[^\n]*\n(.*?)\n```", answer, re.S):
        lines = [ln.rstrip() for ln in code.splitlines() if ln.strip()]
        if not lines:
            return True
        last = lines[-1]
        if last.endswith((":", "\\", ",", "(", "[")):
            return True
        # Balanced parens/brackets sanity for short single-snippet excerpts
        if code.count("(") != code.count(")") or code.count("{") != code.count("}"):
            return True
    return False


def is_clean_text_fields(row: Dict[str, Any]) -> Tuple[bool, str]:
    blob = "\n".join(
        [
            str(row.get("source", "")),
            str(row.get("question", "")),
            str(row.get("answer", "")),
            str(row.get("doc_txt", "")),
        ]
    )
    if PROHIBITED_PROVENANCE_RE.search(blob):
        return False, "prohibited_provenance"
    if COMPREHENSIVE_PII_RE.search(blob):
        return False, "pii"
    # Validate EVERY PersonaMem JSON context block (cited OR uncited distractor!)
    for _, hdr, body in extract_all_blocks(str(row.get("doc_txt", ""))):
        if "Context: [" in body and ("persona/" in hdr or "personamem" in hdr or row.get("source") == "personamem_dev"):
            try:
                json.loads(body.split("Context: ", 1)[1])
            except ValueError:
                return False, "malformed_personamem_json"
    if has_truncated_code_tail(str(row.get("answer", ""))):
        return False, "truncated_code_tail"
    return True, "ok"


def audit_any_block(rows: List[Dict[str, Any]], eval_rows: List[Dict[str, Any]], expected: int):
    index = defaultdict(set)
    questions, pairs = defaultdict(set), defaultdict(set)
    for j, row in enumerate(rows):
        q, a = row["question"], v44.CITE.sub("", row["answer"])
        questions[v44.normalized(q)].add(j)
        pairs[v44.normalized(q), v44.normalized(a)].add(j)
        bodies = [b for _, _, b in extract_all_blocks(row["doc_txt"])]
        for field in [q + " " + a, *bodies]:
            for g in v44.grams(field):
                index[g].add(j)
    exact, qa, overlap = set(), set(), set()
    count = 0
    for count, r in enumerate(eval_rows, 1):
        q = r.get("question") or r.get("query")
        a = r.get("answer", r.get("expected_answer"))
        if not q or a is None:
            raise ValueError(list(r))
        exact.update(questions.get(v44.normalized(q), ()))
        for answer in a if isinstance(a, list) else [a]:
            qa.update(pairs.get((v44.normalized(q), v44.normalized(str(answer))), ()))
        evidence = [turn["content"] for session in r.get("haystack_sessions", []) for turn in session]
        evidence.extend(hit["content"] for hit in r.get("hits", []))
        for field in [q + " " + str(a), *evidence]:
            for g in v44.grams(field):
                overlap.update(index.get(g, ()))
    if count != expected:
        raise ValueError(count)
    return (
        dict(eval_rows=count, exact_question=len(exact), question_answer=len(qa), eight_gram=len(overlap)),
        exact | qa | overlap,
    )


def posthoc_all(rows: List[Dict[str, Any]]):
    reports, bad = {}, set()
    for path, n in [
        (ROOT / "manifests/longmemeval_s_cleaned.json", 500),
        (DATA / "locked_120_rust_tiered_v1.jsonl", 120),
    ]:
        with path.open() as f:
            if n == 500:
                refs = json.load(f)
            else:
                with (DATA / "locked_120_chat.jsonl").open() as labels:
                    lookup = {r["query_id"]: r for r in map(json.loads, labels)}
                refs = []
                for row in map(json.loads, f):
                    label = lookup.pop(row["query_id"])
                    assert label["domain"] == row["domain"]
                    refs.append(dict(row, question=label["query_text"], answer=label["expected_answer"]))
                assert not lookup
            reports[path.name], hits = audit_any_block(rows, refs, n)
        bad.update(hits)
    return reports, bad


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    original = DATA / "v43_fixed/p4_approach1_sft_v4_docs_train.jsonl.gz"
    v44_clean_main = DATA / "v44_clean/p4_approach1_sft_v44_docs_train.jsonl.gz"
    v44_personal = DATA / "v44_clean/v44_multisession_personal_sft.jsonl"
    v44_conflict = DATA / "v44_clean/multidoc_conflict_sft_v2.jsonl"
    w21_2700 = DATA / "w21/w21_reasoning_and_nearmiss_abs_2700.jsonl"

    filter_stats = Counter()

    # 1. Reuse codex's verified rebuilt archival rows (225 sw/git + 36 complete JSON-valid personamem_dev),
    #    re-checked against comprehensive provenance + PII filters.
    v44_arch_rows: List[Dict[str, Any]] = []
    for r in trainer.iter_jsonl(v44_clean_main):
        src = str(r.get("source") or "")
        if src in ("swe_resolution", "git_evolution", "personamem_dev"):
            ok, reason = is_clean_text_fields(r)
            if not ok:
                filter_stats[f"v44_clean_drop_{reason}:{src}"] += 1
                continue
            v44_arch_rows.append(r)
            filter_stats[f"v44_clean_kept:{src}"] += 1

    # 2. Extract clean read-only v4/v41/v43 archival rows (NO memoryagentbench_dev, NO truncated
    #    personamem_dev, NO stripped-mutation v43_supersede rows, NO mab/* distractors, NO PII).
    seen_msgs = set()
    seen_qda = set()
    readonly_arch_rows: List[Dict[str, Any]] = []

    for r in trainer.iter_jsonl(original):
        domain = str(r.get("domain") or "unknown")
        content = tuple((m["role"], m["content"]) for m in r.get("messages", []))
        if content in seen_msgs:
            filter_stats["arch_drop_exact_dup"] += 1
            continue
        seen_msgs.add(content)

        if domain not in SAFE_READONLY_ARCHIVAL_DOMAINS:
            filter_stats[f"arch_skip_domain:{domain}"] += 1
            continue

        ex = trainer._extract_from_sft_row(r)
        if not ex:
            filter_stats["arch_drop_unparseable"] += 1
            continue

        q, doc, a = ex["question"].strip(), ex["doc_txt"], ex["answer"].strip()
        if not q or not a or not doc:
            filter_stats["arch_drop_empty"] += 1
            continue

        norm_doc = normalize_doc_txt(doc)
        blocks = extract_all_blocks(norm_doc)
        if not blocks:
            filter_stats["arch_drop_no_blocks"] += 1
            continue
        block_ids = {mid for mid, _, _ in blocks}
        cites = v44.CITE.findall(a)
        if set(cites) - block_ids or a.count("[mem:") != len(cites):
            filter_stats["arch_drop_broken_cite"] += 1
            continue
        if has_truncated_code_tail(a):
            filter_stats[f"arch_drop_truncated_code:{domain}"] += 1
            continue

        cand = dict(
            question=q,
            answer=a,
            doc_txt=norm_doc,
            source=domain,
            id=str(r.get("id") or f"arch_{len(readonly_arch_rows)}"),
        )
        ok, reason = is_clean_text_fields(cand)
        if not ok:
            filter_stats[f"arch_drop_{reason}:{domain}"] += 1
            continue

        key = (q, norm_doc, a)
        if key in seen_qda:
            filter_stats["arch_drop_qda_dup"] += 1
            continue
        seen_qda.add(key)

        readonly_arch_rows.append(cand)
        filter_stats[f"arch_kept:{domain}"] += 1

    # 3. Load all clean w21_2700 rows (checked for provenance + PII)
    w21_rows: List[Dict[str, Any]] = []
    for r in trainer.iter_jsonl(w21_2700):
        norm_doc = normalize_doc_txt(r["doc_txt"])
        blocks = extract_all_blocks(norm_doc)
        block_ids = {mid for mid, _, _ in blocks}
        a = r["answer"].strip()
        cites = v44.CITE.findall(a)
        assert blocks and set(cites) <= block_ids
        row = dict(
            question=r["question"].strip(),
            answer=a,
            doc_txt=norm_doc,
            source=str(r.get("source") or "w21_2700"),
            id=str(r.get("id") or f"w21_{len(w21_rows)}"),
            is_abstain=bool(r.get("is_abstain", False)),
        )
        if r.get("required_chunk_ids"):
            row["required_chunk_ids"] = list(r["required_chunk_ids"])
        if r.get("fact_spans"):
            row["fact_spans"] = list(r["fact_spans"])
        ok, reason = is_clean_text_fields(row)
        if not ok:
            filter_stats[f"w21_drop_{reason}:{row['source']}"] += 1
            continue
        w21_rows.append(row)

    # 4. Load codex's 3,040 verified multi-session personal rows & 240 conflict v2 rows (re-checked for PII/provenance)
    personal_rows: List[Dict[str, Any]] = []
    for r in trainer.iter_jsonl(v44_personal):
        ok, reason = is_clean_text_fields(r)
        if not ok:
            filter_stats[f"personal_drop_{reason}"] += 1
            continue
        personal_rows.append(r)

    conflict_rows: List[Dict[str, Any]] = []
    for r in trainer.iter_jsonl(v44_conflict):
        ok, reason = is_clean_text_fields(r)
        assert ok, f"Unexpected conflict row issue: {reason}"
        conflict_rows.append(r)

    # 5. Combine & run strict post-hoc 8-gram anti-leakage audit against LongMemEval-S & Locked-120
    candidates = v44_arch_rows + readonly_arch_rows + w21_rows + personal_rows
    initial_audit, bad_idx = posthoc_all(candidates)
    removed_by_source = Counter(candidates[j]["source"] for j in bad_idx)

    final_rows: List[Dict[str, Any]] = []
    seen_final = set()
    for j, r in enumerate(candidates):
        if j in bad_idx:
            continue
        key = (r["question"], r["doc_txt"], r["answer"])
        if key in seen_final:
            continue
        seen_final.add(key)
        final_rows.append(r)

    # 6. Pre-filter through the REAL Bolt tokenizer & eval packer for guaranteed 0.00% skip rate
    tokenizer_dir = ROOT / "adapters/b7_assertive_ckpt5"
    tok = AutoTokenizer.from_pretrained(tokenizer_dir, local_files_only=True)
    kept_packable: List[Dict[str, Any]] = []
    pack_drops = Counter()
    for r in final_rows:
        q, a = r["question"], r["answer"]
        packed = trainer._pack_doc_txt_safely(
            tok,
            r["doc_txt"],
            2048,
            answer=a,
            question=q,
            required_doc_ids=r.get("required_chunk_ids"),
            fact_spans=r.get("fact_spans"),
            use_eval_packer=True,
        )
        if not packed or not trainer._all_cited_ids_retained(packed, a):
            pack_drops[f"missing_evidence:{r['source']}"] += 1
            continue
        d, question_ids = trainer.build_paired_chat_token_ids(tok, packed, q)
        ans_ids = tok(a, add_special_tokens=False).input_ids
        qa_len = len(question_ids) + len(ans_ids) + 1
        if not d or not ans_ids or len(d) > 2048 or len(question_ids) + 17 > 1024 or qa_len > 1024:
            pack_drops[f"over_budget:{r['source']}"] += 1
            continue
        kept_packable.append(r)

    # 7. Hard fail-closed final assertions: ZERO prohibited provenance, ZERO PII, ZERO eval overlap
    for r in kept_packable + conflict_rows:
        ok, reason = is_clean_text_fields(r)
        if not ok:
            raise RuntimeError(f"Final clean check failed ({reason}) on {r.get('id')}")
    final_audit, remaining_bad = posthoc_all(kept_packable + conflict_rows)
    if remaining_bad:
        raise RuntimeError(f"Residual eval overlap: {len(remaining_bad)}")

    random.Random(SEED).shuffle(kept_packable)

    OUT.mkdir(parents=True, exist_ok=True)
    main_path = OUT / MAIN_OUT
    blob = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in kept_packable).encode("utf-8")
    main_path.write_bytes(gzip.compress(blob, mtime=0))

    conflict_path = OUT / CONFLICT_OUT
    conflict_path.write_bytes(v44_conflict.read_bytes())

    dry_main = v44.dry_run(main_path, trainer, tok, len(kept_packable))
    dry_conflict = v44.dry_run(conflict_path, trainer, tok, len(conflict_rows))

    sources = Counter(r["source"] for r in kept_packable)
    n = len(kept_packable)
    sw_n = sources["swe_resolution"] + sources["git_evolution"]
    w21_n = sum(v for k, v in sources.items() if k.startswith("w21_"))
    pers_n = sum(v for k, v in sources.items() if k.startswith("personal_"))
    multi_cite_n = sum(len(set(v44.CITE.findall(r["answer"]))) > 1 for r in kept_packable)
    abstain_n = sum(
        1
        for r in kept_packable
        if r.get("is_abstain") or trainer._is_abstention_example(r)
    )

    manifest = {
        "version": "v44_balanced_v3",
        "seed": SEED,
        "total_rows": n,
        "multi_cite_rows": multi_cite_n,
        "multi_cite_share": round(multi_cite_n / n, 4),
        "software_rows": sw_n,
        "software_share": round(sw_n / n, 4),
        "w21_2700_rows": w21_n,
        "v44_personal_rows": pers_n,
        "real_non_sw_archival_rows": n - sw_n - w21_n - pers_n,
        "abstain_rows": abstain_n,
        "abstain_share": round(abstain_n / n, 4),
        "zero_prohibited_provenance_verified": True,
        "zero_pii_verified": True,
        "sources": dict(sorted(sources.items())),
        "filter_stats": dict(sorted(filter_stats.items())),
        "eval_overlap_removed_by_source": dict(sorted(removed_by_source.items())),
        "pack_budget_drops": dict(sorted(pack_drops.items())),
        "audit_candidates": initial_audit,
        "audit_final": final_audit,
        "trainer_dry_run": {
            MAIN_OUT: dry_main,
            CONFLICT_OUT: dry_conflict,
        },
        "sha256": {
            MAIN_OUT: sha(main_path),
            CONFLICT_OUT: sha(conflict_path),
        },
    }
    manifest_path = OUT / "v44_balanced_v3_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
