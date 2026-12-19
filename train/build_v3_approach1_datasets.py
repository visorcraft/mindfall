#!/usr/bin/env python3
"""Build Approach 1 v3 exact-copy SFT + frozen-SFT-ref RPO preference datasets.

Targets the 0.70 retrieval recall -> 0.24 exact-symbol fidelity extraction cliff:
  1. Clean, structured, non-truncated <mem_result> headers.
  2. 3-4 hard distractors per <mem_result> (mixing real in-domain distractors AND
     synthesized near-miss symbol/number perturbations so the model must copy exact
     identifiers/numbers from the matching record rather than guessing).
  3. Explicit `copied_symbols` list per SFT row for token-level exact-copy loss
     up-weighting (--symbol-loss-weight 2.5) while keeping <mem_result> masked to -100.
  4. ~2,400 RPO/DPO preference pairs with 100% identical <mem_result> evidence:
     - ~50% exact-symbol verbatim copy vs. perturbed/paraphrased symbol or distractor cite
     - ~50% valid <mem_supersede> vs. <mem_noop/> or stale value

Zero-Python-on-MongrelDB contract: operates strictly offline on flat JSONL(.gz) files.
"""

from __future__ import annotations

import argparse
import gzip
import json
import random
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

try:
    from build_v2_grounded_datasets import _extract_first_result_body, audit_v2_artifacts
    from eval_approach1 import extract_expected_symbols
    from memory_protocol import (
        MEM_RESULT_FULL_RE,
        MEM_SUPERSEDE_FULL_RE,
        extract_citations,
        extract_result_memory_ids,
        iter_jsonl,
    )
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from build_v2_grounded_datasets import _extract_first_result_body, audit_v2_artifacts
    from eval_approach1 import extract_expected_symbols
    from memory_protocol import (
        MEM_RESULT_FULL_RE,
        MEM_SUPERSEDE_FULL_RE,
        extract_citations,
        extract_result_memory_ids,
        iter_jsonl,
    )


def _perturb_symbol_near_miss(sym: str, rng: random.Random) -> str:
    """Create a realistic near-miss perturbation of a code symbol, flag, or numeric value."""
    if sym.isdigit():
        val = int(sym)
        delta = rng.choice([-2, -1, 1, 2, 10])
        return str(max(1, val + delta))
    if "_" in sym:
        parts = sym.split("_")
        suffix = rng.choice(["v2", "alt", "legacy", "impl", "ctx"])
        if parts[-1] != suffix:
            return "_".join(parts[:-1] + [suffix])
        return sym + "_alt"
    if "::" in sym:
        head, tail = sym.rsplit("::", 1)
        return f"{head}::{tail}_v2"
    if re.search(r"\d+", sym):
        return re.sub(
            r"\d+",
            lambda m: str(int(m.group(0)) + rng.choice([1, 2])),
            sym,
            count=1,
        )
    return f"{sym}_alt"


def _synthesize_near_miss_distractor(
    gold_body: str,
    gold_syms: Sequence[str],
    fake_id: str,
    rng: random.Random,
) -> Tuple[str, str]:
    """Perturb 1-2 exact symbols/numbers inside a copy of gold_body to build a hard near-miss distractor."""
    mutated = gold_body
    # Strip any leading [mem:...] header from the copied body so we wrap cleanly with fake_id
    mutated = re.sub(r"^\[mem:[^\]]+\][^\n]*\n?", "", mutated).strip()
    mutated = re.sub(r"\n?\[/mem:\d+\]\s*$", "", mutated).strip()
    if gold_syms:
        chosen_syms = rng.sample(list(gold_syms), k=min(2, len(gold_syms)))
        for s in chosen_syms:
            nm = _perturb_symbol_near_miss(s, rng)
            if nm != s:
                mutated = mutated.replace(s, nm, 1)
    snippet = mutated[:360]
    block = f'[mem:{fake_id} kind="note" state="active" source="near_miss"]\n{snippet}\n[/mem:{fake_id}]'
    return fake_id, block


def augment_v3_exact_copy_example(
    assistant_text: str,
    distractor_pool: Sequence[Tuple[str, str]],
    rng: random.Random,
) -> Tuple[str, Optional[str], List[str], List[str]]:
    """Inject 3-4 hard distractors (including 1-2 near-miss symbol perturbations) & extract copied_symbols."""
    m = MEM_RESULT_FULL_RE.search(assistant_text)
    if not m:
        return assistant_text, None, [], []

    body = (m.group("body") or "").strip()
    ids = extract_result_memory_ids(m.group(0))
    if not ids:
        raise ValueError(f"Malformed <mem_result> without extractable ID: {m.group(0)[:160]!r}")
    gold_id = ids[0]
    existing_ids = set(ids)

    before = assistant_text[: m.start()]
    after = assistant_text[m.end() :]

    # Find exact symbols shared between the gold <mem_result> and the assistant's answer
    body_syms = extract_expected_symbols(body)
    after_syms = extract_expected_symbols(after)
    copied_syms = sorted(body_syms & after_syms)

    # 1. Build 1-2 near-miss distractors perturbing copied symbols/numbers
    dist_blocks: List[str] = []
    dist_ids: List[str] = []
    n_near_miss = 2 if copied_syms else 1
    for _ in range(n_near_miss):
        fake_id = str(rng.randint(700_000, 989_999))
        while fake_id in existing_ids or fake_id in dist_ids:
            fake_id = str(rng.randint(700_000, 989_999))
        fid, blk = _synthesize_near_miss_distractor(body, copied_syms or sorted(body_syms)[:3], fake_id, rng)
        dist_ids.append(fid)
        dist_blocks.append(blk)

    # 2. Add 2 real in-domain distractors (total 3-4 hard distractors alongside 1 gold record)
    if distractor_pool:
        attempts = 0
        while len(dist_blocks) < 4 and attempts < 24:
            attempts += 1
            d_id, d_txt = rng.choice(distractor_pool)
            if d_id not in existing_ids and d_id not in dist_ids:
                dist_ids.append(d_id)
                clean_d = re.sub(r"^\[mem:[^\]]+\][^\n]*\n?", "", d_txt).strip()[:320]
                dist_blocks.append(
                    f'[mem:{d_id} kind="note" state="active"]\n{clean_d}\n[/mem:{d_id}]'
                )

    entries = [body] + dist_blocks
    rng.shuffle(entries)
    new_result = "<mem_result>\n" + "\n\n".join(entries) + "\n</mem_result>"

    # Guarantee grounded [mem:<gold_id>] citation in answer outside <mem_result>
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

    return before + new_result + after, gold_id, dist_ids, copied_syms


def build_v3_rpo_rejected(
    chosen_text: str,
    gold_id: str,
    dist_ids: Sequence[str],
    copied_syms: Sequence[str],
    has_sup: bool,
    rng: random.Random,
) -> Optional[Tuple[str, str]]:
    """Build targeted RPO rejected response keeping <mem_result> 100% byte-identical."""
    matches = list(MEM_RESULT_FULL_RE.finditer(chosen_text))
    if not matches:
        return None
    last_res = matches[-1]
    prefix_with_evidence = chosen_text[: last_res.end()]
    tail = chosen_text[last_res.end() :]

    if has_sup:
        bad_tail = MEM_SUPERSEDE_FULL_RE.sub("<mem_noop/>", tail)
        bad_id = dist_ids[0] if dist_ids else "999999"
        bad_tail = re.sub(rf"\[mem:{re.escape(gold_id)}\]", f"[mem:{bad_id}]", bad_tail)
        reason = "dropped_supersede_or_stale_cite"
    elif copied_syms:
        # Perturb 1-2 exact copied symbols in the answer (exact-copy preference pair!)
        bad_tail = tail
        for sym in copied_syms[:2]:
            bad_sym = _perturb_symbol_near_miss(sym, rng)
            if bad_sym != sym and sym in bad_tail:
                bad_tail = bad_tail.replace(sym, bad_sym, 1)
        if bad_tail == tail:
            bad_id = dist_ids[0] if dist_ids else "999999"
            bad_tail = re.sub(rf"\[mem:{re.escape(gold_id)}\]", f"[mem:{bad_id}]", tail)
        reason = "corrupted_exact_symbol"
    else:
        bad_id = dist_ids[0] if dist_ids else "999999"
        bad_tail = re.sub(rf"\[mem:{re.escape(gold_id)}\]", f"[mem:{bad_id}]", tail)
        if bad_tail == tail:
            bad_tail = tail.rstrip() + " [mem:999999]"
        reason = "wrong_citation"

    rejected = prefix_with_evidence + bad_tail
    if rejected == chosen_text:
        return None
    return rejected, reason


def build_v3_approach1_datasets(
    sft_v1_rows: Sequence[Dict[str, Any]],
    max_rpo_pairs: int = 2400,
    seed: int = 42,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, Any]]:
    rng = random.Random(seed)

    # 1. Build train-only distractor pool
    distractor_pool: List[Tuple[str, str]] = []
    for rec in sft_v1_rows:
        asst = next(
            (str(m.get("content", "")) for m in rec.get("messages", []) if m.get("role") == "assistant"),
            "",
        )
        gid, body = _extract_first_result_body(asst)
        if gid and body:
            distractor_pool.append((gid, body))

    sft_v3_rows: List[Dict[str, Any]] = []
    rpo_sup_pairs: List[Dict[str, Any]] = []
    rpo_sym_pairs: List[Dict[str, Any]] = []
    with_copied_syms = 0

    for rec in sft_v1_rows:
        msgs = rec.get("messages") or []
        sys_msg = next((str(m.get("content", "")) for m in msgs if m.get("role") == "system"), "")
        user_msg = next((str(m.get("content", "")) for m in msgs if m.get("role") == "user"), "")
        asst_msg = next((str(m.get("content", "")) for m in msgs if m.get("role") == "assistant"), "")
        if not user_msg or not asst_msg:
            continue

        has_sup = bool(MEM_SUPERSEDE_FULL_RE.search(asst_msg))
        new_asst, gold_id, dist_ids, copied_syms = augment_v3_exact_copy_example(
            asst_msg, distractor_pool, rng
        )
        if copied_syms:
            with_copied_syms += 1

        new_rec = {
            "id": rec.get("id"),
            "domain": rec.get("domain"),
            "copied_symbols": copied_syms,
            "messages": [
                {"role": "system", "content": sys_msg},
                {"role": "user", "content": user_msg},
                {"role": "assistant", "content": new_asst},
            ],
        }
        sft_v3_rows.append(new_rec)
        # 3x upsample <mem_supersede> trajectories
        if has_sup:
            sft_v3_rows.append(dict(new_rec))
            sft_v3_rows.append(dict(new_rec))

        if gold_id is not None:
            rej_res = build_v3_rpo_rejected(new_asst, gold_id, dist_ids, copied_syms, has_sup, rng)
            if rej_res is not None:
                rejected_text, reason = rej_res
                pair = {
                    "id": rec.get("id"),
                    "domain": rec.get("domain"),
                    "reason": reason,
                    "system": sys_msg,
                    "prompt": user_msg,
                    "chosen": new_asst,
                    "rejected": rejected_text,
                }
                if has_sup:
                    rpo_sup_pairs.append(pair)
                else:
                    rpo_sym_pairs.append(pair)

    rng.shuffle(sft_v3_rows)
    rng.shuffle(rpo_sup_pairs)
    rng.shuffle(rpo_sym_pairs)

    half = max_rpo_pairs // 2
    sel_sup = rpo_sup_pairs[:half]
    sel_sym = rpo_sym_pairs[: max_rpo_pairs - len(sel_sup)]
    rpo_pairs = sel_sup + sel_sym
    rng.shuffle(rpo_pairs)

    audit = audit_v2_artifacts(sft_v3_rows, rpo_pairs)
    audit["sft_v3_total"] = len(sft_v3_rows)
    audit["sft_with_copied_symbols"] = with_copied_syms
    audit["rpo_total"] = len(rpo_pairs)
    audit["rpo_supersede_pairs"] = len(sel_sup)
    audit["rpo_exact_symbol_pairs"] = len(sel_sym)
    return sft_v3_rows, rpo_pairs, audit


def main() -> int:
    p = argparse.ArgumentParser(
        description="Build Approach 1 v3 exact-copy SFT + frozen-SFT-ref RPO datasets"
    )
    p.add_argument("--sft-v1-train", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--max-rpo-pairs", type=int, default=2400)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    raw_rows = list(iter_jsonl(args.sft_v1_train))
    sft_rows, rpo_pairs, audit = build_v3_approach1_datasets(
        raw_rows, max_rpo_pairs=args.max_rpo_pairs, seed=args.seed
    )

    sft_path = args.output_dir / "p3_approach1_sft_v3_train.jsonl.gz"
    with gzip.open(sft_path, "wt", encoding="utf-8") as fh:
        for r in sft_rows:
            fh.write(json.dumps(r) + "\n")

    rpo_path = args.output_dir / "p3_approach1_rpo_v3_pairs.jsonl"
    with open(rpo_path, "w", encoding="utf-8") as fh:
        for r in rpo_pairs:
            fh.write(json.dumps(r) + "\n")

    summary = {
        "status": "ok",
        "sft_path": str(sft_path),
        "rpo_path": str(rpo_path),
        "audit": audit,
    }
    (args.output_dir / "build_a1_v3_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
