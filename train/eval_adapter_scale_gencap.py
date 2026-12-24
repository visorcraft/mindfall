#!/usr/bin/env python3
"""Evaluate memory-conditioned LoRA adapter scaling on general capability.

Tests Codex Round-30 Wave 7 #3 (Memory-Conditioned Adapter Routing) by sweeping LoRA
scales across e.g. `0.0,0.25,0.50,0.75,1.0` using a single base-model load in VRAM.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

DEFAULT_MODEL = "nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-BF16"


def _set_peft_lora_scale(peft_model: Any, scale: float) -> int:
    """Multiply every LoRA module's effective scaling by `scale` (saving originals once)."""
    touched = 0
    for mod in peft_model.modules():
        scaling = getattr(mod, "scaling", None)
        if not isinstance(scaling, dict) or "default" not in scaling:
            continue
        if not hasattr(mod, "_mindfall_orig_scaling"):
            mod._mindfall_orig_scaling = float(scaling["default"])
        scaling["default"] = float(mod._mindfall_orig_scaling) * float(scale)
        touched += 1
    return touched


def _extract_pass_rate(scored: Dict[str, Any]) -> float:
    """Resolve scalar pass rate from `score_outputs()` (`overall['mean']` or `passed/total`)."""
    ov = scored.get("overall")
    if isinstance(ov, dict) and ov.get("mean") is not None:
        return float(ov["mean"])
    total = int(scored.get("total", 0) or 0)
    return float(int(scored.get("passed", 0) or 0)) / float(total) if total > 0 else 0.0


def main(argv: Optional[List[str]] = None) -> int:
    p = argparse.ArgumentParser(description="Sweep LoRA adapter scale on general capability.")
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--adapter-path", required=True)
    p.add_argument("--scales", default="0.0,0.25,0.50,0.75,1.0")
    p.add_argument("--bf16", action="store_true", default=False)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--max-new-tokens", type=int, default=192, help="Generation budget; matches eval_general_capability.py default (192)")
    p.add_argument("--model-preset", default=None, help="Explicit model preset (cascade-3-30b-a3b / qwen4-35b-a3b must be explicit)")
    p.add_argument("--family-contract", default=None, help="Recorded serving-contract JSON; required for Cascade 3 / Qwen4")
    args = p.parse_args(argv)

    import torch
    from peft import PeftModel
    from transformers import (
        AutoConfig,
        AutoModelForCausalLM,
        AutoModelForImageTextToText,
        AutoTokenizer,
    )

    try:
        from eval_general_capability import (
            build_benchmark_items,
            enforce_family_contract,
            render_gencap_prompt,
            resolve_eval_family,
            score_outputs,
        )
    except ImportError:
        import sys

        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from eval_general_capability import (
            build_benchmark_items,
            enforce_family_contract,
            render_gencap_prompt,
            resolve_eval_family,
            score_outputs,
        )

    try:
        from train_approach1_lora import (
            apply_contract_token_policy,
            resolve_generation_pad_token_id,
        )
    except ImportError:
        import sys

        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from train_approach1_lora import (
            apply_contract_token_policy,
            resolve_generation_pad_token_id,
        )

    family = resolve_eval_family(args)
    contract = enforce_family_contract(args, family, tokenizer=None)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    scales = [float(x.strip()) for x in args.scales.split(",") if x.strip()]
    items = build_benchmark_items()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if args.bf16 else torch.float32
    tok = AutoTokenizer.from_pretrained(args.model, use_fast=True)
    # S2: re-verify the prompt-byte fixtures against the tokenizer actually used.
    contract = enforce_family_contract(args, family, tokenizer=tok)
    token_policy = apply_contract_token_policy(tok, contract)
    cfg = AutoConfig.from_pretrained(args.model)
    arch_list = getattr(cfg, "architectures", None) or []
    if any("ConditionalGeneration" in a for a in arch_list):
        base = AutoModelForImageTextToText.from_pretrained(
            args.model, torch_dtype=dtype, attn_implementation="eager"
        ).to(device)
    else:
        base = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=dtype).to(device)
    model = PeftModel.from_pretrained(base, args.adapter_path, is_trainable=False)
    model.eval()

    results: List[Dict[str, Any]] = []
    for sc in scales:
        n_mod = _set_peft_lora_scale(model, sc)
        outputs_by_id: Dict[str, str] = {}
        with torch.no_grad():
            for item in items:
                # Identical prompt rendering and token budget to the official gencap evaluation.
                prompt = render_gencap_prompt(
                    tok,
                    item["prompt"],
                    family=family,
                    reasoning_effort=(contract or {}).get("reasoning_effort"),
                )
                enc = tok(
                    prompt,
                    return_tensors="pt",
                    add_special_tokens=bool(token_policy["add_special_tokens"]),
                ).to(device)
                gen = model.generate(
                    **enc,
                    max_new_tokens=int(args.max_new_tokens),
                    do_sample=False,
                    pad_token_id=resolve_generation_pad_token_id(tok, token_policy),
                )
                outputs_by_id[str(item["id"])] = tok.decode(
                    gen[0, enc.input_ids.shape[1] :], skip_special_tokens=True
                )
        scored = score_outputs(items, outputs_by_id)
        entry = {
            "scale": sc,
            "modules_scaled": n_mod,
            "passed": int(scored["passed"]),
            "total": int(scored["total"]),
            "pass_rate": _extract_pass_rate(scored),
            "by_category": scored.get("by_category"),
        }
        results.append(entry)
        print(
            f"[adapter-scale] scale={sc:.2f} passed={entry['passed']}/{entry['total']} (modules={n_mod})",
            flush=True,
        )

    report = {
        "status": "ok",
        "model": args.model,
        "adapter_path": args.adapter_path,
        "family": family,
        "family_contract": args.family_contract,
        "generation": {"max_new_tokens": int(args.max_new_tokens), "enable_thinking": False, "do_sample": False},
        "results": results,
    }
    (out_dir / "adapter_scale_gencap.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
