#!/usr/bin/env python3
"""Build Approach 1 v2 (grounded SFT + DPO) and Approach 2 v2 (clean Q&A + 768d bank) datasets.

Runs strictly offline on flat JSONL(.gz) + safetensors files (zero MongrelDB imports).
Preserves all anti-leakage boundaries from p2_approach1_sft_v1 and p2_locked_eval_v1.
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

RESULT_HEADER_RE = re.compile(r"\[mem:(\d+)[^\]]*\]")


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
    """Canonicalize <mem_result>, inject 2 hard distractors (masked to -100), and ensure grounded [mem:<id>]."""
    m = MEM_RESULT_FULL_RE.search(assistant_text)
    if not m:
        return assistant_text, None, []

    body = (m.group("body") or "").strip()
    ids = extract_result_memory_ids(m.group(0))
    gold_id = ids[0] if ids else str(rng.randint(1000, 99999))

    # Build 2 distractors with distinct IDs
    dist_blocks: List[str] = []
    dist_ids: List[str] = []
    if distractor_pool:
        for _ in range(2):
            d_id, d_txt = rng.choice(distractor_pool)
            if d_id != gold_id and d_id not in dist_ids:
                dist_ids.append(d_id)
                dist_blocks.append(f'[mem:{d_id}] kind="note" state="active"\n{d_txt[:320]}')

    # Interleave gold + distractors in random rank order so model learns to pick the right [mem:<id>]
    entries = [body] + dist_blocks
    rng.shuffle(entries)
    new_result = "<mem_result>\n" + "\n\n".join(entries) + "\n</mem_result>"

    before = assistant_text[: m.start()]
    after = assistant_text[m.end() :]

    # Guarantee grounded [mem:<gold_id>] citation in the answer outside <mem_result>
    existing_cites = extract_citations(after)
    if gold_id not in existing_cites:
        # Insert before trailing <mem_write>/<mem_supersede>/<mem_noop/> if present
        tag_m = re.search(r"<mem_(?:write|supersede|noop)", after)
        cite_tag = f" [mem:{gold_id}]"
        if tag_m:
            prefix_ans = after[: tag_m.start()].rstrip()
            suffix_ops = after[tag_m.start() :]
            after = f"{prefix_ans}{cite_tag}\n{suffix_ops}"
        else:
            after = after.rstrip() + cite_tag

    return before + new_result + after, gold_id, dist_ids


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
            raise RuntimeError(f"Retriever weight load mismatch: missing={incompatible.missing_keys[:5]}")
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
    p = argparse.ArgumentParser(description="Build Mindfall v2 grounded SFT, DPO, Clean A2, and Locked 768d embeddings")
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

    # 1. Encode locked eval corpus (63,508 chunks) with Mindfall-P2c-768d
    locked_texts: List[str] = []
    for rec in iter_jsonl(args.locked_corpus):
        sym = str(rec.get("symbol_path", ""))
        content = str(rec.get("content", ""))
        locked_texts.append(f"{sym}\n{content}".strip())
    print(f"[build_v2] Encoding {len(locked_texts)} locked corpus chunks with Mindfall-P2c-768d...", flush=True)
    locked_emb = encode_texts_p2c(locked_texts, args.retriever_dir)
    locked_emb_path = args.out_dir / "locked_corpus_emb_mindfall_768.f32"
    write_f32_matrix(locked_emb_path, locked_emb)
    print(f"[build_v2] Wrote {locked_emb_path} shape={locked_emb.shape}", flush=True)

    # 2. Load v1 SFT train + dev
    train_v1 = list(iter_jsonl(args.sft_v1_train))
    dev_v1 = list(iter_jsonl(args.sft_v1_dev))

    # Build distractor pool strictly from train_v1 (zero leakage from dev or locked!)
    distractor_pool: List[Tuple[str, str]] = []
    for rec in train_v1:
        asst = next((m["content"] for m in rec.get("messages", []) if m.get("role") == "assistant"), "")
        gid, body = _extract_first_result_body(asst)
        if gid and body:
            # Strip header line from distractor snippet
            lines = body.splitlines()
            snippet = "\n".join(lines[1:]) if len(lines) > 1 else body
            if len(snippet.strip()) > 30:
                distractor_pool.append((gid, snippet.strip()))

    # 3. Build Approach 1 v2 SFT (grounded citations + distractors + 3x supersede upsampling)
    #    + DPO preference pairs + Approach 2 v2 clean Q&A + gold bank texts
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
            # Upsample <mem_supersede> 3x total (2 extra copies) so supersede recall is strong
            sft_v2_train.append(new_rec)
            sft_v2_train.append(new_rec)

        # Build DPO pair contrasting grounded citation/supersede vs hallucinated/ungrounded
        if gold_id and len(dpo_pairs) < args.dpo_max_pairs * 2:
            if has_sup:
                rejected = MEM_SUPERSEDE_FULL_RE.sub("<mem_noop/>", new_asst)
                rejected = re.sub(r"\[mem:\d+\]", "[mem:999999]", rejected)
            else:
                bad_id = dist_ids[0] if dist_ids else "999999"
                rejected = re.sub(rf"\[mem:{re.escape(gold_id)}\]", f"[mem:{bad_id}]", new_asst)
                if rejected == new_asst:
                    rejected = new_asst + " [mem:999999]"
            if rejected != new_asst:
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

        # Build Approach 2 v2 clean Q&A (zero XML tags) + gold evidence bank entry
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

    # Write SFT v2 train
    sft_v2_train_path = args.out_dir / "p2_approach1_sft_v2_train.jsonl.gz"
    with gzip.open(sft_v2_train_path, "wt", encoding="utf-8") as fh:
        for r in sft_v2_train:
            fh.write(json.dumps(r) + "\n")

    # Write DPO v2 pairs
    dpo_path = args.out_dir / "p2_approach1_dpo_v2.jsonl"
    with open(dpo_path, "w", encoding="utf-8") as fh:
        for r in dpo_pairs:
            fh.write(json.dumps(r) + "\n")

    # Encode Approach 2 v2 train gold bank with Mindfall-P2c-768d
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
        "sft_v1_train": len(train_v1),
        "sft_v2_train": len(sft_v2_train),
        "sft_v2_supersede_orig": supersede_count,
        "dpo_v2_pairs": len(dpo_pairs),
        "a2_clean_v2_train": len(a2_clean_train),
        "a2_bank_shape": list(a2_bank_emb.shape),
        "dev_v1_count": len(dev_v1),
    }
    (args.out_dir / "build_v2_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
