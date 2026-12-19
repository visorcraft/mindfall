#!/usr/bin/env python3
"""Build Approach 1 v2 (grounded SFT + DPO) and Approach 2 v2 (clean Q&A + 768d bank) datasets.

Runs strictly offline on flat JSONL(.gz) + safetensors files (zero MongrelDB imports).
Preserves all anti-leakage boundaries from p2_approach1_sft_v1 and p2_locked_eval_v1.
Enforces mandatory post-build audits:
  - Zero fabricated citations (every [mem:<id>] outside <mem_result> must exist inside <mem_result>)
  - 100% identical <mem_result> evidence blocks across chosen/rejected DPO preference pairs
"""

from __future__ import annotations

import argparse
import gzip
import json
import random
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

try:
    from memory_protocol import (
        MEM_NOOP_RE,
        MEM_QUERY_FULL_RE,
        MEM_RESULT_FULL_RE,
        MEM_SUPERSEDE_FULL_RE,
        MEM_WRITE_FULL_RE,
        extract_citations,
        extract_result_memory_ids,
        iter_jsonl,
        write_f32_matrix,
    )
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from memory_protocol import (
        MEM_NOOP_RE,
        MEM_QUERY_FULL_RE,
        MEM_RESULT_FULL_RE,
        MEM_SUPERSEDE_FULL_RE,
        MEM_WRITE_FULL_RE,
        extract_citations,
        extract_result_memory_ids,
        iter_jsonl,
        write_f32_matrix,
    )

CLEAN_QA_SYSTEM_PROMPT = (
    "You are Mindfall, a coding and reasoning assistant backed by a neural memory bank. "
    "Answer the user's question accurately, concisely, and preserve exact code symbols, "
    "file paths, and facts."
)


def _extract_first_result_body(assistant_text: str) -> Tuple[Optional[str], str]:
    m = MEM_RESULT_FULL_RE.search(assistant_text)
    if not m:
        return None, ""
    body = (m.group("body") or "").strip()
    ids = extract_result_memory_ids(m.group(0))
    first_id = ids[0] if ids else None
    return first_id, body


def _strip_all_memory_tags(text: str) -> str:
    s = MEM_RESULT_FULL_RE.sub(" ", text)
    s = MEM_QUERY_FULL_RE.sub(" ", s)
    s = MEM_WRITE_FULL_RE.sub(" ", s)
    s = MEM_SUPERSEDE_FULL_RE.sub(" ", s)
    s = MEM_NOOP_RE.sub(" ", s)
    s = re.sub(r"\[mem:\d+\]", "", s)
    s = re.sub(r"\n{3,}", "\n\n", s)
    return s.strip()


def _augment_result_with_distractors(
    assistant_text: str,
    distractor_pool: List[Tuple[str, str]],
    rng: random.Random,
) -> Tuple[str, Optional[str], List[str]]:
    """Inject 2 distinct train-only distractors (masked to -100) and ensure grounded [mem:<gold_id>].

    FAILS CLOSED if a <mem_result> block has no extractable memory ID (never fabricates random IDs).
    """
    m = MEM_RESULT_FULL_RE.search(assistant_text)
    if not m:
        return assistant_text, None, []

    body = (m.group("body") or "").strip()
    ids = extract_result_memory_ids(m.group(0))
    if not ids:
        raise ValueError(
            f"Malformed <mem_result> without extractable memory ID: {m.group(0)[:160]!r}"
        )
    gold_id = ids[0]
    existing_res_ids = set(ids)

    # Pick 2 distractors with distinct IDs not already present in <mem_result>
    dist_blocks: List[str] = []
    dist_ids: List[str] = []
    if distractor_pool:
        attempts = 0
        while len(dist_blocks) < 2 and attempts < 20:
            attempts += 1
            d_id, d_txt = rng.choice(distractor_pool)
            if d_id not in existing_res_ids and d_id not in dist_ids:
                dist_ids.append(d_id)
                dist_blocks.append(f'[mem:{d_id}] kind="note" state="active"\n{d_txt[:320]}')

    entries = [body] + dist_blocks
    rng.shuffle(entries)
    new_result = "<mem_result>\n" + "\n\n".join(entries) + "\n</mem_result>"

    before = assistant_text[: m.start()]
    after = assistant_text[m.end() :]

    # Guarantee grounded [mem:<gold_id>] citation in the answer outside <mem_result>
    existing_cites = extract_citations(after)
    if gold_id not in existing_cites:
        tag_m = re.search(r"<mem_(?:write|supersede|noop)", after)
        cite_tag = f" [mem:{gold_id}]"
        if tag_m:
            prefix_ans = after[: tag_m.start()].rstrip()
            suffix_ops = after[tag_m.start() :]
            after = f"{prefix_ans}{cite_tag}\n{suffix_ops}"
        else:
            after = after.rstrip() + cite_tag

    return before + new_result + after, gold_id, dist_ids


def _build_dpo_rejected_preserving_evidence(
    chosen_text: str,
    gold_id: str,
    dist_ids: List[str],
    has_sup: bool,
) -> Optional[str]:
    """Mutate ONLY assistant-authored answer/actions after </mem_result>; keep <mem_result> 100% identical."""
    matches = list(MEM_RESULT_FULL_RE.finditer(chosen_text))
    if not matches:
        return None
    last_res = matches[-1]
    prefix_with_evidence = chosen_text[: last_res.end()]
    tail = chosen_text[last_res.end() :]

    if has_sup:
        bad_tail = MEM_SUPERSEDE_FULL_RE.sub("<mem_noop/>", tail)
        bad_tail = re.sub(r"\[mem:\d+\]", "[mem:999999]", bad_tail)
    else:
        bad_id = dist_ids[0] if dist_ids else "999999"
        bad_tail = re.sub(rf"\[mem:{re.escape(gold_id)}\]", f"[mem:{bad_id}]", tail)
        if bad_tail == tail:
            bad_tail = tail.rstrip() + " [mem:999999]"

    rejected = prefix_with_evidence + bad_tail
    if rejected == chosen_text:
        return None
    return rejected


def audit_v2_artifacts(
    sft_rows: List[Dict[str, Any]],
    dpo_rows: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """Mandatory post-build audit: 0 fabricated/premature citations, 100% identical DPO evidence."""
    with_res = 0
    with_distractors = 0
    fabricated = 0
    premature = 0
    for rec in sft_rows:
        asst = next((m["content"] for m in rec.get("messages", []) if m.get("role") == "assistant"), "")
        res_matches = list(MEM_RESULT_FULL_RE.finditer(asst))
        if not res_matches:
            continue
        with_res += 1
        events = [
            (m.end(), set(extract_result_memory_ids(m.group(0))))
            for m in res_matches
        ]
        all_res_ids = set().union(*(ids for _, ids in events)) if events else set()
        if len(all_res_ids) >= 3:
            with_distractors += 1

        # Chronological citation check outside <mem_result> spans
        masked = MEM_RESULT_FULL_RE.sub(lambda m: " " * len(m.group(0)), asst)
        row_bad = False
        row_premature = False
        for m in re.finditer(r"\[mem:(\d+)\]", masked):
            cid = m.group(1)
            pos = m.start()
            grounded_before = any(ev_end <= pos and cid in ev_ids for ev_end, ev_ids in events)
            if not grounded_before:
                row_bad = True
                if cid in all_res_ids:
                    row_premature = True
        if row_bad:
            fabricated += 1
        if row_premature:
            premature += 1

    dpo_evidence_mismatches = 0
    for pair in dpo_rows:
        c_blocks = [m.group(0) for m in MEM_RESULT_FULL_RE.finditer(str(pair["chosen"]))]
        r_blocks = [m.group(0) for m in MEM_RESULT_FULL_RE.finditer(str(pair["rejected"]))]
        if c_blocks != r_blocks:
            dpo_evidence_mismatches += 1

    if fabricated > 0:
        raise RuntimeError(
            f"AUDIT FAILED: found {fabricated} SFT v2 rows with fabricated/premature citations ({premature} premature)!"
        )
    if dpo_evidence_mismatches > 0:
        raise RuntimeError(
            f"AUDIT FAILED: found {dpo_evidence_mismatches} DPO pairs with mismatched <mem_result> evidence!"
        )
    return {
        "sft_with_mem_result": with_res,
        "sft_with_distractors": with_distractors,
        "sft_fabricated_citations": fabricated,
        "sft_premature_citations": premature,
        "dpo_evidence_mismatches": dpo_evidence_mismatches,
    }


def audit_a2_artifacts(
    a2_rows: List[Dict[str, Any]],
    bank_size: int,
) -> Dict[str, Any]:
    """Audit Approach 2 clean Q&A records against bank bounds and XML-free contract."""
    out_of_range = 0
    xml_leak = 0
    empty_qa = 0
    for rec in a2_rows:
        g_idx = rec.get("gold_bank_idx")
        if g_idx is None or not (0 <= int(g_idx) < bank_size):
            out_of_range += 1
        msgs = rec.get("messages", [])
        user_txt = next((str(m.get("content", "")) for m in msgs if m.get("role") == "user"), "").strip()
        asst_txt = next((str(m.get("content", "")) for m in msgs if m.get("role") == "assistant"), "").strip()
        if not user_txt or not asst_txt:
            empty_qa += 1
        if "<mem_result" in asst_txt or "<mem_query" in asst_txt:
            xml_leak += 1
    if out_of_range > 0 or xml_leak > 0 or empty_qa > 0:
        raise RuntimeError(
            f"A2 AUDIT FAILED: out_of_range={out_of_range}, xml_leak={xml_leak}, empty_qa={empty_qa}"
        )
    return {
        "a2_rows": len(a2_rows),
        "a2_bank_size": bank_size,
        "a2_out_of_range": out_of_range,
        "a2_xml_leak": xml_leak,
        "a2_empty_qa": empty_qa,
    }


def encode_texts_p2c(
    texts: List[str],
    retriever_dir: Path,
    batch_size: int = 256,
    max_seq_len: int = 384,
) -> np.ndarray:
    """Encode texts using Mindfall-P2c-768d (safetensors + tokenizer, CLS + L2 norm)."""
    import torch
    from safetensors.torch import load_file
    from transformers import AutoModel, AutoTokenizer

    cfg_path = retriever_dir / "mindfall_retriever_config.json"
    base_name = "BAAI/bge-base-en-v1.5"
    pooling = "cls"
    if cfg_path.exists():
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        base_name = cfg.get("config", {}).get("model_name", base_name)
        pooling = cfg.get("pooling", pooling)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(str(retriever_dir), use_fast=True)
    if (retriever_dir / "config.json").exists():
        enc = AutoModel.from_pretrained(str(retriever_dir))
    else:
        enc = AutoModel.from_pretrained(base_name)
        sd = load_file(str(retriever_dir / "model.safetensors"))
        cleaned = {}
        for k, v in sd.items():
            for pfx in ("backbone.", "encoder.", "bert."):
                if k.startswith(pfx):
                    k = k[len(pfx) :]
                    break
            cleaned[k] = v
        incompatible = enc.load_state_dict(cleaned, strict=False)
        if len(incompatible.missing_keys) > 5:
            raise RuntimeError(
                f"Retriever weight load mismatch: missing={incompatible.missing_keys[:5]}"
            )
    enc = enc.to(device).eval()

    out_chunks: List[np.ndarray] = []
    for start in range(0, len(texts), batch_size):
        batch = texts[start : start + batch_size]
        inputs = tok(
            batch,
            padding=True,
            truncation=True,
            max_length=max_seq_len,
            return_tensors="pt",
        ).to(device)
        with torch.no_grad():
            if device == "cuda":
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    out = enc(**inputs)
            else:
                out = enc(**inputs)
            if pooling == "mean":
                mask = inputs["attention_mask"].unsqueeze(-1).float()
                vecs = (out.last_hidden_state.float() * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-6)
            else:
                vecs = out.last_hidden_state[:, 0, :].float()
            vecs = torch.nn.functional.normalize(vecs, p=2, dim=-1)
        out_chunks.append(vecs.cpu().numpy().astype(np.float32))
    return np.vstack(out_chunks) if out_chunks else np.zeros((0, 768), dtype=np.float32)


def main() -> None:
    p = argparse.ArgumentParser(
        description="Build audited Mindfall v2 grounded SFT, DPO, Clean A2, and Locked 768d embeddings"
    )
    p.add_argument("--sft-v1-train", type=Path, required=True)
    p.add_argument("--sft-v1-dev", type=Path, required=True)
    p.add_argument("--locked-corpus", type=Path, required=True)
    p.add_argument("--retriever-dir", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--dpo-max-pairs", type=int, default=1600)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    rng = random.Random(args.seed)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Encode locked eval corpus (63,508 chunks) with Mindfall-P2c-768d (skip if already present)
    locked_emb_path = args.out_dir / "locked_corpus_emb_mindfall_768.f32"
    locked_texts: List[str] = []
    for rec in iter_jsonl(args.locked_corpus):
        sym = str(rec.get("symbol_path", ""))
        content = str(rec.get("content", ""))
        locked_texts.append(f"{sym}\n{content}".strip())
    if not locked_emb_path.exists():
        print(
            f"[build_v2] Encoding {len(locked_texts)} locked corpus chunks with Mindfall-P2c-768d...",
            flush=True,
        )
        locked_emb = encode_texts_p2c(locked_texts, args.retriever_dir)
        write_f32_matrix(locked_emb_path, locked_emb)
        print(f"[build_v2] Wrote {locked_emb_path} shape={locked_emb.shape}", flush=True)
    else:
        print(f"[build_v2] Reusing existing {locked_emb_path}", flush=True)

    # 2. Load v1 SFT train + dev
    train_v1 = list(iter_jsonl(args.sft_v1_train))
    dev_v1 = list(iter_jsonl(args.sft_v1_dev))

    # Build distractor pool strictly from train_v1 (zero leakage from dev or locked!)
    distractor_pool: List[Tuple[str, str]] = []
    for rec in train_v1:
        asst = next((m["content"] for m in rec.get("messages", []) if m.get("role") == "assistant"), "")
        gid, body = _extract_first_result_body(asst)
        if gid and body:
            lines = body.splitlines()
            snippet = "\n".join(lines[1:]) if len(lines) > 1 else body
            if len(snippet.strip()) > 30:
                distractor_pool.append((gid, snippet.strip()))

    if len(distractor_pool) < 100:
        raise RuntimeError(
            f"Distractor pool unexpectedly tiny ({len(distractor_pool)}); check RESULT_ID_PATTERNS!"
        )

    # 3. Build Approach 1 v2 SFT + DPO + Approach 2 v2 clean Q&A
    sft_v2_train: List[Dict[str, Any]] = []
    dpo_pairs: List[Dict[str, Any]] = []
    a2_clean_train: List[Dict[str, Any]] = []
    a2_bank_texts: List[str] = []

    supersede_count = 0
    for rec in train_v1:
        msgs = [dict(m) for m in rec.get("messages", [])]
        sys_msg = next((m["content"] for m in msgs if m.get("role") == "system"), "")
        user_msg = next((m["content"] for m in msgs if m.get("role") == "user"), "")
        asst_idx = next((i for i, m in enumerate(msgs) if m.get("role") == "assistant"), None)
        if asst_idx is None:
            continue
        orig_asst = str(msgs[asst_idx]["content"])
        new_asst, gold_id, dist_ids = _augment_result_with_distractors(
            orig_asst, distractor_pool, rng
        )
        new_rec = dict(rec)
        msgs[asst_idx]["content"] = new_asst
        new_rec["messages"] = msgs
        sft_v2_train.append(new_rec)

        has_sup = "<mem_supersede" in new_asst
        if has_sup:
            supersede_count += 1
            sft_v2_train.append(new_rec)
            sft_v2_train.append(new_rec)

        if gold_id and len(dpo_pairs) < args.dpo_max_pairs * 2:
            rejected = _build_dpo_rejected_preserving_evidence(
                new_asst, gold_id, dist_ids, has_sup
            )
            if rejected is not None:
                dpo_pairs.append(
                    {
                        "id": rec.get("id"),
                        "domain": rec.get("domain"),
                        "system": sys_msg,
                        "prompt": user_msg,
                        "chosen": new_asst,
                        "rejected": rejected,
                    }
                )

        _, gold_body = _extract_first_result_body(orig_asst)
        clean_ans = _strip_all_memory_tags(orig_asst)
        if gold_body and len(clean_ans) >= 12 and len(user_msg.strip()) >= 8:
            bank_idx = len(a2_bank_texts)
            a2_bank_texts.append(gold_body[:1200])
            a2_clean_train.append(
                {
                    "id": rec.get("id"),
                    "domain": rec.get("domain"),
                    "gold_bank_idx": bank_idx,
                    "messages": [
                        {"role": "system", "content": CLEAN_QA_SYSTEM_PROMPT},
                        {"role": "user", "content": user_msg},
                        {"role": "assistant", "content": clean_ans},
                    ],
                }
            )

    rng.shuffle(sft_v2_train)
    rng.shuffle(dpo_pairs)
    dpo_pairs = dpo_pairs[: args.dpo_max_pairs]

    # Mandatory fail-closed audit before writing!
    audit = audit_v2_artifacts(sft_v2_train, dpo_pairs)
    print(f"[build_v2] AUDIT PASSED: {json.dumps(audit)}", flush=True)

    sft_v2_train_path = args.out_dir / "p2_approach1_sft_v2_train.jsonl.gz"
    with gzip.open(sft_v2_train_path, "wt", encoding="utf-8") as fh:
        for r in sft_v2_train:
            fh.write(json.dumps(r) + "\n")

    dpo_path = args.out_dir / "p2_approach1_dpo_v2.jsonl"
    with open(dpo_path, "w", encoding="utf-8") as fh:
        for r in dpo_pairs:
            fh.write(json.dumps(r) + "\n")

    print(f"[build_v2] Encoding {len(a2_bank_texts)} Approach 2 v2 train bank entries...", flush=True)
    a2_bank_emb = encode_texts_p2c(a2_bank_texts, args.retriever_dir)
    a2_bank_path = args.out_dir / "a2_train_bank_768.f32"
    write_f32_matrix(a2_bank_path, a2_bank_emb)

    a2_train_path = args.out_dir / "p2_approach2_clean_v2_train.jsonl.gz"
    with gzip.open(a2_train_path, "wt", encoding="utf-8") as fh:
        for r in a2_clean_train:
            fh.write(json.dumps(r) + "\n")

    summary = {
        "status": "ok",
        "locked_corpus_chunks": len(locked_texts),
        "distractor_pool_size": len(distractor_pool),
        "sft_v1_train": len(train_v1),
        "sft_v2_train": len(sft_v2_train),
        "sft_v2_supersede_orig": supersede_count,
        "dpo_v2_pairs": len(dpo_pairs),
        "a2_clean_v2_train": len(a2_clean_train),
        "a2_bank_shape": list(a2_bank_emb.shape),
        "dev_v1_count": len(dev_v1),
        "audit": audit,
    }
    (args.out_dir / "build_v2_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
