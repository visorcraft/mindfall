#!/usr/bin/env python3
"""Prefix-logit replay diagnostic for Approach 1 v4.3 Turn-1 `<turn|>` EOS collapse.

Measures `z_EOS - max(z_answer_tokens)` on the exact Turn-1 read-after-write prefixes for
both a baseline adapter (e.g., v4.1) and candidate adapter (e.g., v4.3) under three
conditions recommended by Codex Round-30:
1. exact_eval: attributed `<mem_result op="query" mode="hybrid" count="...">` with decoys
2. bare_train: bare `<mem_result>` envelope with decoys
3. current_only: attributed `<mem_result>` containing only the newly active record
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

DEFAULT_MODEL = "nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-BF16"


def build_replay_conditions() -> List[Dict[str, str]]:
    new_blk = (
        '[mem:1229 kind="config" symbol="config/service.toml" state="active" score="14.20"]\n'
        'service auth token = "tok_new_9182_rev4"\n'
        "[/mem:1229]"
    )
    old_blk = (
        '[mem:1011 kind="config" symbol="config/service.toml" state="superseded" score="8.10"]\n'
        'service auth token = "tok_old_1104_rev1"\n'
        "[/mem:1011]"
    )
    out: List[Dict[str, str]] = []
    for idx in range(10):
        svc = f"svc_{idx:02d}"
        nb = new_blk.replace("service auth", f"{svc} auth").replace("9182", str(9182 + idx * 17))
        ob = old_blk.replace("service auth", f"{svc} auth").replace("1104", str(1104 + idx * 13))
        q = f"What is the current auth token for `{svc}` in `config/service.toml`?"
        mq = f'<mem_query mode="hybrid">config/service.toml {svc} auth token</mem_query>\n'
        out.append(
            {
                "id": f"replay_{idx:02d}_exact_eval",
                "condition": "exact_eval",
                "question": q,
                "assistant_prefix": f'{mq}<mem_result op="query" mode="hybrid" count="2">\n{nb}\n\n{ob}\n</mem_result>\n',
                "answer_hint": f"tok_new_{9182 + idx * 17}_rev4",
            }
        )
        out.append(
            {
                "id": f"replay_{idx:02d}_bare_train",
                "condition": "bare_train",
                "question": q,
                "assistant_prefix": f"{mq}<mem_result>\n{nb}\n\n{ob}\n</mem_result>\n",
                "answer_hint": f"tok_new_{9182 + idx * 17}_rev4",
            }
        )
        out.append(
            {
                "id": f"replay_{idx:02d}_current_only",
                "condition": "current_only",
                "question": q,
                "assistant_prefix": f'{mq}<mem_result op="query" mode="hybrid" count="1">\n{nb}\n</mem_result>\n',
                "answer_hint": f"tok_new_{9182 + idx * 17}_rev4",
            }
        )
    return out


def _score_adapter(
    model_name: str,
    adapter_path: str,
    conditions: List[Dict[str, str]],
    bf16: bool,
) -> Dict[str, Any]:
    import torch
    from peft import PeftModel
    from transformers import AutoModelForImageTextToText, AutoTokenizer

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if bf16 else torch.float32
    tok = AutoTokenizer.from_pretrained(model_name, use_fast=True)
    model = AutoModelForImageTextToText.from_pretrained(
        model_name, dtype=dtype, attn_implementation="eager"
    ).to(device)
    if adapter_path:
        model = PeftModel.from_pretrained(model, adapter_path, is_trainable=False).merge_and_unload()
    model.eval()

    eos_ids = set()
    if tok.eos_token_id is not None:
        eos_ids.add(int(tok.eos_token_id))
    for special in ("<turn|>", "<end_of_turn>", "<|im_end|>"):
        tid = tok.convert_tokens_to_ids(special)
        if isinstance(tid, int) and tid >= 0 and tid != tok.unk_token_id:
            eos_ids.add(int(tid))
    if not eos_ids:
        eos_ids.add(1)

    ans_seed_ids = [
        int(x)
        for x in tok("The current active auth token is `", add_special_tokens=False)["input_ids"]
    ]
    rows: List[Dict[str, Any]] = []
    by_cond: Dict[str, List[float]] = {}
    with torch.no_grad():
        for c in conditions:
            msgs = [
                {"role": "system", "content": "You are Mindfall, a native neural-memory assistant backed by MongrelDB."},
                {"role": "user", "content": c["question"]},
            ]
            prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True) + c["assistant_prefix"]
            ids = tok(prompt, return_tensors="pt", add_special_tokens=True).input_ids.to(device)
            logits = model(input_ids=ids, use_cache=False).logits[0, -1, :].float()
            z_eos = max(float(logits[e].item()) for e in eos_ids)
            hint_ids = tok(c["answer_hint"], add_special_tokens=False)["input_ids"]
            probe_ids = list({ans_seed_ids[0], int(hint_ids[0])}) if (ans_seed_ids and hint_ids) else ans_seed_ids
            z_ans = max(float(logits[a].item()) for a in probe_ids) if probe_ids else 0.0
            top_id = int(logits.argmax().item())
            margin = z_eos - z_ans
            by_cond.setdefault(c["condition"], []).append(margin)
            rows.append(
                {
                    "id": c["id"],
                    "condition": c["condition"],
                    "z_eos": round(z_eos, 4),
                    "z_ans": round(z_ans, 4),
                    "eos_minus_ans": round(margin, 4),
                    "top_is_eos": top_id in eos_ids,
                    "top_token": tok.decode([top_id], skip_special_tokens=False),
                }
            )
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    summary = {
        cond: {
            "mean_eos_minus_ans": round(sum(vals) / len(vals), 4),
            "frac_top_is_eos": round(
                sum(1 for r in rows if r["condition"] == cond and r["top_is_eos"]) / len(vals), 4
            ),
        }
        for cond, vals in sorted(by_cond.items())
    }
    return {"adapter": adapter_path or "base", "summary": summary, "rows": rows}


def main(argv: Optional[List[str]] = None) -> int:
    p = argparse.ArgumentParser(description="Replay Turn-1 EOS vs answer logits across v4.1 and v4.3.")
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--base-adapter", required=True, help="Baseline adapter path (e.g. v4.1)")
    p.add_argument("--cand-adapter", required=True, help="Candidate adapter path (e.g. v4.3)")
    p.add_argument("--bf16", action="store_true", default=False)
    p.add_argument("--out-dir", required=True)
    args = p.parse_args(argv)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    conditions = build_replay_conditions()
    report = {
        "status": "ok",
        "baseline": _score_adapter(args.model, args.base_adapter, conditions, args.bf16),
        "candidate": _score_adapter(args.model, args.cand_adapter, conditions, args.bf16),
    }
    (out_dir / "v43_mt_sup_logit_replay.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps({"status": "ok", "baseline": report["baseline"]["summary"], "candidate": report["candidate"]["summary"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
