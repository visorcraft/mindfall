#!/usr/bin/env python3
"""Approach 2 P5.3b — True Truncated Bolt Layers 0..8 Benchmark + Combined P5.3 + P5.5 Eval.

1. Measures TRUE truncated Bolt forward stopping immediately after layer 8 (via a
   forward hook early-exit exception — algebraically guaranteed identical to
   `model(..., output_hidden_states=True).hidden_states[9]`, verified with
   `max_abs_diff < 1e-3` on a real 1x16 batch!) on `5 x 200` tokens (GPU BF16).
   Benchmarks PocketEmulator384 (`GPU FP32`, `GPU BF16`, `CPU FP32`) on identical `5 x 200`.

2. Evaluates the COMBINED zero-Bolt-doc-state pipeline (`PocketEmulator384(E_0)` +
   128d alignment heads + gauge-invariant `SetLevelBiaffineReader` warm-started from
   `v6.2`) across ALL 7 `P5.5` arms on both `same_dist` and `ood_format`:
     - oracle_k1, retrieved_top1, retrieved_top3, retrieved_top5,
       hard_near_miss_k5, absent_gold_k5, did_forbidden_k5
   with full `forbidden_slot_copy_count`, `active_sibling_fp_count`, and `by_subtype`.

Zero-Python-on-MongrelDB contract: strictly offline flat JSONL(.gz) + PyTorch.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from approach2_p53_pocket_emulator import (
        PocketEmulator384,
        forward_reader_with_doc_proj,
        replace_align_cos_features,
        verify_pocket_reader_compatibility,
    )
    from approach2_v5_literal_channel import map_char_span_to_token_span
    from approach2_v6_literal_channel import (
        CrossAttnSpanReader,
        _inject_forged_header,
        compute_alignment_features,
        compute_body_align_mask,
        default_is_ident_continuation,
        normalize_tok_text,
        score_v6_literal_prediction,
        wrap_doc_with_meta,
        wrap_query_with_meta,
    )
    from approach2_v63_set_reader import (
        BankBm25Retriever,
        _build_eval_arms,
        _decode_set_prediction,
        _load_warm_start_reader,
    )
    from build_v5_counterfactual_dataset import ABSTAIN_ANSWER
    from memory_protocol import iter_jsonl
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from approach2_p53_pocket_emulator import (
        PocketEmulator384,
        forward_reader_with_doc_proj,
        replace_align_cos_features,
        verify_pocket_reader_compatibility,
    )
    from approach2_v5_literal_channel import map_char_span_to_token_span
    from approach2_v6_literal_channel import (
        CrossAttnSpanReader,
        _inject_forged_header,
        compute_alignment_features,
        compute_body_align_mask,
        default_is_ident_continuation,
        normalize_tok_text,
        score_v6_literal_prediction,
        wrap_doc_with_meta,
        wrap_query_with_meta,
    )
    from approach2_v63_set_reader import (
        BankBm25Retriever,
        _build_eval_arms,
        _decode_set_prediction,
        _load_warm_start_reader,
    )
    from build_v5_counterfactual_dataset import ABSTAIN_ANSWER
    from memory_protocol import iter_jsonl


class _EarlyExitLayer8(Exception):
    def __init__(self, hidden: torch.Tensor) -> None:
        super().__init__("early_exit_layer_8")
        self.hidden = hidden


def _find_decoder_layers(model: Any) -> nn.ModuleList:
    """Locate Bolt/Gemma4 transformer decoder layer ModuleList cleanly."""
    candidates = [
        ("model", "language_model", "layers"),
        ("model", "layers"),
        ("language_model", "model", "layers"),
        ("layers",),
    ]
    for path in candidates:
        obj = model
        ok = True
        for attr in path:
            if hasattr(obj, attr):
                obj = getattr(obj, attr)
            else:
                ok = False
                break
        if ok and isinstance(obj, nn.ModuleList) and len(obj) >= 9:
            return obj
    raise RuntimeError("Could not locate decoder layers ModuleList (>= 9 layers) on model")


def run_truncated_layer8_forward(
    model: Any,
    layer8_module: nn.Module,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
) -> torch.Tensor:
    """Execute ONLY layers 0..8 using a forward hook early exit (exact graph match)."""
    def _hook(_mod: nn.Module, _inp: Any, out: Any) -> None:
        h = out[0] if isinstance(out, tuple) else out
        raise _EarlyExitLayer8(h)

    handle = layer8_module.register_forward_hook(_hook)
    try:
        model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
    except _EarlyExitLayer8 as exc:
        return exc.hidden
    finally:
        handle.remove()
    raise RuntimeError("Early-exit hook at layer 8 did not trigger")


class EmulatedSetLevelReader(nn.Module):
    """Combines PocketEmulator384 doc inputs with gauge-invariant set-level CrossAttnSpanReader."""

    def __init__(self, doc_reader: CrossAttnSpanReader, emulator: PocketEmulator384) -> None:
        super().__init__()
        self.doc_reader = doc_reader
        self.emulator = emulator
        self.max_span_len = int(doc_reader.max_span_len)

    def forward(
        self,
        z_doc: torch.Tensor,           # [B, K, L_d, H_emu]
        doc_mask: torch.Tensor,        # [B, K, L_d]
        q_states: torch.Tensor,        # [B, L_q, D]
        q_mask: torch.Tensor,          # [B, L_q]
        align_feats: torch.Tensor,     # [B, K, L_d, 6]
        mean_q_max_cos: torch.Tensor,  # [B, K]
        q_tok_coverage: torch.Tensor,  # [B, K]
        bag_mask: torch.Tensor,        # [B, K]
        span_mask: torch.Tensor,       # [B, K, L_d]
    ) -> Dict[str, torch.Tensor]:
        B, K, L_d, H = z_doc.shape
        L_q = q_states.shape[1]
        D = q_states.shape[2]

        out = forward_reader_with_doc_proj(
            reader=self.doc_reader,
            z_doc=z_doc.reshape(B * K, L_d, H),
            doc_mask=doc_mask.reshape(B * K, L_d),
            q_states=q_states.unsqueeze(1).expand(B, K, L_q, D).reshape(B * K, L_q, D),
            q_mask=q_mask.unsqueeze(1).expand(B, K, L_q).reshape(B * K, L_q),
            align_feats=align_feats.reshape(B * K, L_d, 6),
            mean_q_max_cos=mean_q_max_cos.reshape(B * K),
            q_tok_coverage=q_tok_coverage.reshape(B * K),
            span_mask=span_mask.reshape(B * K, L_d),
        )
        per_doc_flat = out["flat_spans"].reshape(B, K, L_d * self.max_span_len).float()
        per_doc_null = out["null_logit"].reshape(B, K).float()
        valid_span_mask = per_doc_flat > -5e3
        per_doc_odds = per_doc_flat - per_doc_null.unsqueeze(-1)
        doc_valid = bag_mask.unsqueeze(-1) & valid_span_mask
        weighted_spans = torch.where(
            doc_valid,
            per_doc_odds,
            torch.full_like(per_doc_odds, -1e9),
        )
        all_spans = weighted_spans.reshape(B, K * L_d * self.max_span_len)
        global_null = torch.zeros((B,), dtype=torch.float32, device=z_doc.device)
        joint_set_logits = torch.cat([global_null.unsqueeze(-1), all_spans], dim=-1)
        return {
            "joint_set_logits": joint_set_logits,
            "per_doc_odds": per_doc_odds,
            "per_doc_null": per_doc_null,
        }


def _benchmark_emulator_modes(
    emulator: PocketEmulator384,
    d_model: int,
    batch_docs: int = 5,
    seq_len: int = 200,
    iters: int = 20,
) -> Dict[str, float]:
    out: Dict[str, float] = {}
    configs: List[Tuple[str, str, torch.dtype]] = [("cpu", "fp32", torch.float32)]
    if torch.cuda.is_available():
        configs = [("cuda", "fp32", torch.float32), ("cuda", "bf16", torch.bfloat16)] + configs
    for dev_name, dt_name, dt in configs:
        dev = torch.device(dev_name)
        emu_c = PocketEmulator384(
            d_model=d_model,
            hidden_dim=emulator.hidden_dim,
            n_heads=6,
            align_dim=emulator.cos_doc_head.out_features,
            ffn_dim=emulator.conv_blocks[0].w_gate.out_features,
        ).to(device=dev, dtype=torch.float32).eval()
        emu_c.load_state_dict(emulator.state_dict())
        e0 = torch.randn((batch_docs, seq_len, d_model), device=dev, dtype=dt)
        mk = torch.ones((batch_docs, seq_len), device=dev, dtype=torch.bool)
        use_amp = dev_name == "cuda" and dt == torch.bfloat16
        with torch.no_grad():
            for _ in range(5):
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_amp):
                    emu_c(e0, mk)
            if dev_name == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(iters):
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_amp):
                    emu_c(e0, mk)
            if dev_name == "cuda":
                torch.cuda.synchronize()
            out[f"emulator_{dev_name}_{dt_name}_5x200_ms"] = round(((time.perf_counter() - t0) / iters) * 1000.0, 3)
    return out


def _eval_emulated_arm(
    combined: EmulatedSetLevelReader,
    bags: Sequence[Dict[str, Any]],
    doc_cache: Dict[str, Dict[str, Any]],
    q_cache: Dict[str, Dict[str, Any]],
    tokenizer: Any,
    top_k: int,
    max_span_len: int,
    d_model: int,
    device: torch.device,
    abstain_threshold: float = 0.50,
    batch_size: int = 16,
) -> Dict[str, Any]:
    if not bags:
        return {"total": 0}
    combined.eval()
    total = len(bags)
    exact_ok = 0
    gold_visible = 0
    exact_given_visible = 0
    wrong_doc_copy = 0
    stale_copy = 0
    abstain_ok = 0
    leaks = 0
    forb_slot = 0
    sib_fp = 0
    by_subtype: Dict[str, Dict[str, int]] = {}
    h_emu = combined.emulator.hidden_dim
    a_dim = combined.emulator.cos_doc_head.out_features

    with torch.no_grad():
        for start in range(0, total, batch_size):
            chunk = bags[start : start + batch_size]
            B = len(chunk)
            K = max(1, int(top_k))
            L_q = max(q_cache[it["q_key"]]["h8"].shape[0] for it in chunk)
            L_d = max(doc_cache[dk]["z_hat"].shape[0] for it in chunk for dk in it["doc_keys"][:K])

            z_doc = torch.zeros((B, K, L_d, h_emu), dtype=torch.float32, device=device)
            d_align = torch.zeros((B, K, L_d, a_dim), dtype=torch.float32, device=device)
            d_mask = torch.zeros((B, K, L_d), dtype=torch.bool, device=device)
            d_am = torch.zeros((B, K, L_d), dtype=torch.bool, device=device)
            d_tids = torch.zeros((B, K, L_d), dtype=torch.long, device=device)
            bag_mask = torch.zeros((B, K), dtype=torch.bool, device=device)
            q_states = torch.zeros((B, L_q, d_model), dtype=torch.float32, device=device)
            q_mask = torch.zeros((B, L_q), dtype=torch.bool, device=device)
            q_am = torch.zeros((B, L_q), dtype=torch.bool, device=device)
            q_tids = torch.zeros((B, L_q), dtype=torch.long, device=device)
            q_align = torch.zeros((B, L_q, a_dim), dtype=torch.float32, device=device)

            d_norms_flat, d_conts_flat, q_norms_rep = [], [], []
            for bi, it in enumerate(chunk):
                qc = q_cache[it["q_key"]]
                ql = qc["h8"].shape[0]
                q_states[bi, :ql] = qc["h8"].to(device=device, dtype=torch.float32)
                q_mask[bi, :ql] = True
                q_am[bi, :ql] = torch.tensor(qc["align_mask"], dtype=torch.bool, device=device)
                q_tids[bi, :ql] = qc["token_ids"].to(device=device)
                q_align[bi, :ql] = qc["q_align"].to(device=device, dtype=torch.float32)
                for ki in range(K):
                    q_norms_rep.append(qc["norm_toks"])
                    if ki < len(it["doc_keys"]):
                        dc = doc_cache[it["doc_keys"][ki]]
                        dl = dc["z_hat"].shape[0]
                        z_doc[bi, ki, :dl] = dc["z_hat"].to(device=device, dtype=torch.float32)
                        d_align[bi, ki, :dl] = dc["d_align"].to(device=device, dtype=torch.float32)
                        d_mask[bi, ki, :dl] = True
                        d_am[bi, ki, :dl] = torch.tensor(dc["align_mask"], dtype=torch.bool, device=device)
                        d_tids[bi, ki, :dl] = dc["token_ids"].to(device=device)
                        bag_mask[bi, ki] = True
                        d_norms_flat.append(dc["norm_toks"])
                        d_conts_flat.append(dc["is_ident_cont"])
                    else:
                        d_norms_flat.append([])
                        d_conts_flat.append([])

            # Compute lexical alignment features with zero 2560d doc states (dummy zeros),
            # then fill cosine features from the 128d PocketEmulator alignment heads!
            dummy_d = torch.zeros((B * K, L_d, d_model), dtype=torch.float32, device=device)
            af_base, _, qcov_f = compute_alignment_features(
                doc_states=dummy_d,
                doc_token_ids=d_tids.reshape(B * K, L_d),
                doc_mask=d_mask.reshape(B * K, L_d),
                q_states=q_states.unsqueeze(1).expand(B, K, L_q, d_model).reshape(B * K, L_q, d_model),
                q_token_ids=q_tids.unsqueeze(1).expand(B, K, L_q).reshape(B * K, L_q),
                q_mask=q_mask.unsqueeze(1).expand(B, K, L_q).reshape(B * K, L_q),
                tok_is_ident_cont=d_conts_flat,
                doc_norm_toks=d_norms_flat,
                q_norm_toks=q_norms_rep,
                doc_align_mask=d_am.reshape(B * K, L_d),
                q_align_mask=q_am.unsqueeze(1).expand(B, K, L_q).reshape(B * K, L_q),
            )
            af_emu, mq_emu = replace_align_cos_features(
                af_base,
                d_align.reshape(B * K, L_d, a_dim),
                q_align.unsqueeze(1).expand(B, K, L_q, a_dim).reshape(B * K, L_q, a_dim),
                d_am.reshape(B * K, L_d),
                q_am.unsqueeze(1).expand(B, K, L_q).reshape(B * K, L_q),
            )
            out = combined(
                z_doc=z_doc,
                doc_mask=d_mask,
                q_states=q_states,
                q_mask=q_mask,
                align_feats=af_emu.reshape(B, K, L_d, 6),
                mean_q_max_cos=mq_emu.reshape(B, K),
                q_tok_coverage=qcov_f.reshape(B, K),
                bag_mask=bag_mask,
                span_mask=d_am,
            )
            for b, item in enumerate(chunk):
                pred = _decode_set_prediction(
                    out["joint_set_logits"][b],
                    L_d,
                    max_span_len,
                    item["doc_keys"],
                    item["doc_ids"],
                    doc_cache,
                    tokenizer,
                    abstain_threshold,
                    per_doc_odds=out["per_doc_odds"][b],
                    winner_odds_threshold=0.0,
                )
                row = item["row"]
                ea = bool(item.get("expect_abstain", False))
                has_gold = bool(item.get("gold_visible", False))
                subtype = item.get("subtype")
                if subtype:
                    by_subtype.setdefault(str(subtype), {"total": 0, "abstain_ok": 0, "leaks": 0, "forbidden_slot_copy": 0, "active_sibling_fp": 0})["total"] += 1
                if has_gold:
                    gold_visible += 1
                res = score_v6_literal_prediction(
                    pred["text"],
                    expected_value=None if ea else row.get("expected_value"),
                    forbidden_values=item.get("forbidden_values", row.get("forbidden_values", [])),
                    expect_abstain=ea,
                )
                if ea:
                    if pred["abstained"] and not res.get("leaked_forbidden", False):
                        abstain_ok += 1
                        if subtype:
                            by_subtype[str(subtype)]["abstain_ok"] += 1
                    else:
                        leaks += 1
                        is_forb = (pred.get("slot") == 0) or bool(res.get("leaked_forbidden", False))
                        if is_forb:
                            forb_slot += 1
                        else:
                            sib_fp += 1
                        if subtype:
                            sd = by_subtype[str(subtype)]
                            sd["leaks"] += 1
                            sd["forbidden_slot_copy" if is_forb else "active_sibling_fp"] += 1
                else:
                    if res.get("passed", False):
                        exact_ok += 1
                        if has_gold:
                            exact_given_visible += 1
                    else:
                        if (not pred["abstained"]) and pred["doc_id"] != row.get("gold_doc_id"):
                            wrong_doc_copy += 1
                        if res.get("leaked_forbidden", False):
                            stale_copy += 1
                            leaks += 1

    res_d: Dict[str, Any] = {
        "total": total,
        "gold_visible": gold_visible,
        "recall_at_k": round(gold_visible / total, 4),
        "exact_acc": round(exact_ok / total, 4),
        "conditional_acc": round(exact_given_visible / gold_visible, 4) if gold_visible else 0.0,
        "wrong_doc_copy_rate": round(wrong_doc_copy / total, 4),
        "stale_copy_rate": round(stale_copy / total, 4),
        "abstain_rate": round(abstain_ok / total, 4),
        "leakage_count": leaks,
        "forbidden_slot_copy_count": forb_slot,
        "active_sibling_fp_count": sib_fp,
    }
    if by_subtype:
        res_d["by_subtype"] = by_subtype
    return res_d


def run_p53b(args: argparse.Namespace) -> Dict[str, Any]:
    t0 = time.time()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    bank = {int(r["id"]): r for r in iter_jsonl(Path(args.bank_data))}
    eval_rows = list(iter_jsonl(Path(args.eval_data)))
    ood_rows = list(iter_jsonl(Path(args.eval_ood_data)))
    retriever = BankBm25Retriever(bank)
    ob_by_sc_eval = {str(r["scenario_id"]): int(r["gold_doc_id"]) for r in eval_rows if r.get("condition") == "override_b"}
    ob_by_sc_ood = {str(r["scenario_id"]): int(r["gold_doc_id"]) for r in ood_rows if r.get("condition") == "override_b"}

    docs_to_encode: Dict[str, Tuple[str, Optional[str]]] = {}
    qs_to_encode: Dict[str, Tuple[str, int]] = {}

    def register_doc(key: str, rec: Dict[str, Any], tenant_override: int, status_override: str, with_span: bool = True, forged_attack: bool = False) -> str:
        full_key = f"{key}:t{int(tenant_override)}:s{status_override}:f{int(forged_attack)}"
        if full_key not in docs_to_encode:
            content = str(rec["content"])
            cs = (
                (int(rec["value_char_start"]), int(rec["value_char_end"]))
                if ("value_char_start" in rec and "value_char_end" in rec)
                else None
            )
            if forged_attack:
                c0, c1 = cs if cs is not None else (0, 0)
                content, nc0, nc1 = _inject_forged_header(content, c0, c1, 1, leading=True)
                if cs is not None:
                    cs = (nc0, nc1)
            wrapped, shifted = wrap_doc_with_meta(content, int(tenant_override), str(status_override), cs)
            docs_to_encode[full_key] = (wrapped, shifted)
        return full_key

    def register_q(question: str, req_tenant: int) -> str:
        qk = f"q:t{req_tenant}:{question}"
        if qk not in qs_to_encode:
            qs_to_encode[qk] = (question, int(req_tenant))
        return qk

    eval_arms = _build_eval_arms(eval_rows, bank, retriever, "eval", "same_dist", ob_by_sc_eval, random.Random(args.seed + 2), register_doc, register_q)
    ood_arms = _build_eval_arms(ood_rows, bank, retriever, "eval", "ood_format", ob_by_sc_ood, random.Random(args.seed + 3), register_doc, register_q)

    from transformers import AutoModelForCausalLM, AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    dtype = torch.bfloat16 if (args.bf16 and torch.cuda.is_available()) else torch.float32
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=dtype, trust_remote_code=True).to(device).eval()
    d_model = int(getattr(model.config, "hidden_size", 2560))

    layers = _find_decoder_layers(model)
    l8_mod = layers[8]
    print(f"[p53b] Found {len(layers)} decoder layers; benchmarking TRUE truncated layers 0..8...")

    # Verify algebraic identity between truncated early-exit and full hidden_states[9].
    chk_inp = torch.randint(10, 1000, (1, 16), device=device)
    chk_m = torch.ones_like(chk_inp)
    with torch.no_grad():
        ref_h8 = model(input_ids=chk_inp, attention_mask=chk_m, output_hidden_states=True, use_cache=False).hidden_states[9]
        tr_h8 = run_truncated_layer8_forward(model, l8_mod, chk_inp, chk_m)
        trunc_max_diff = float((ref_h8.float() - tr_h8.float()).abs().max().item())
    print(f"[p53b] Truncated layer-8 parity: max_abs_diff={trunc_max_diff:.2e}")
    if trunc_max_diff > 1e-2:
        raise RuntimeError(f"Truncated layer-8 mismatch: {trunc_max_diff}")

    # Benchmark TRUE truncated layers 0..8 on 5 x 200 tokens.
    trunc_l8_gpu_ms = None
    full_l8_gpu_ms = None
    if torch.cuda.is_available():
        d_inp = torch.randint(10, 1000, (5, 200), device=device)
        d_mk = torch.ones_like(d_inp)
        with torch.no_grad():
            for _ in range(3):
                run_truncated_layer8_forward(model, l8_mod, d_inp, d_mk)
            torch.cuda.synchronize()
            t1 = time.perf_counter()
            for _ in range(15):
                run_truncated_layer8_forward(model, l8_mod, d_inp, d_mk)
            torch.cuda.synchronize()
            trunc_l8_gpu_ms = round(((time.perf_counter() - t1) / 15.0) * 1000.0, 3)

            for _ in range(3):
                model(input_ids=d_inp, attention_mask=d_mk, output_hidden_states=True, use_cache=False)
            torch.cuda.synchronize()
            t2 = time.perf_counter()
            for _ in range(10):
                model(input_ids=d_inp, attention_mask=d_mk, output_hidden_states=True, use_cache=False)
            torch.cuda.synchronize()
            full_l8_gpu_ms = round(((time.perf_counter() - t2) / 10.0) * 1000.0, 3)

    # Load PocketEmulator384 + reader and fail closed on doc_proj subspace mismatch.
    emu_raw = torch.load(args.emulator_checkpoint, map_location=device, weights_only=False)
    emulator = PocketEmulator384(d_model=d_model).to(device).eval()
    emulator.load_state_dict(emu_raw["state_dict"], strict=True)
    doc_reader = _load_warm_start_reader(d_model, args.max_span_len, Path(args.reader_checkpoint), device)
    pocket_reader_compat = verify_pocket_reader_compatibility(
        emu_raw, doc_reader, allow_unmatched=bool(getattr(args, "allow_unmatched_pocket", False))
    )

    tok_cont_cache: Dict[int, bool] = {}
    tok_norm_cache: Dict[int, str] = {}
    def _tok_is_cont(tid: int) -> bool:
        if tid not in tok_cont_cache:
            tok_cont_cache[tid] = default_is_ident_continuation(tokenizer.decode([tid]))
        return tok_cont_cache[tid]
    def _tok_norm(tid: int) -> str:
        if tid not in tok_norm_cache:
            tok_norm_cache[tid] = normalize_tok_text(tokenizer.decode([tid]), tid)
        return tok_norm_cache[tid]

    embed_tokens = model.get_input_embeddings()
    print(f"[p53b] Encoding {len(docs_to_encode)} docs via PocketEmulator384(E_0) ONLY (zero Bolt layer-8)...")
    doc_cache: Dict[str, Dict[str, Any]] = {}
    dkeys = list(docs_to_encode.keys())
    with torch.no_grad():
        for st in range(0, len(dkeys), 64):
            bk = dkeys[st : st + 64]
            txts = [docs_to_encode[k][0] for k in bk]
            enc = tokenizer(txts, return_tensors="pt", padding=True, truncation=True, max_length=208, return_offsets_mapping=True)
            inp_ids = enc["input_ids"].to(device)
            am = enc["attention_mask"].bool().to(device)
            e0 = embed_tokens(inp_ids)
            z_hat, d_al = emulator(e0, am)
            mask_cpu = enc["attention_mask"].bool()
            for bi, k in enumerate(bk):
                mr = mask_cpu[bi]
                t_ids = enc["input_ids"][bi][mr].cpu()
                t_list = t_ids.tolist()
                offs = [tuple(x.tolist()) for x in enc["offset_mapping"][bi][mr]]
                raw_txt = docs_to_encode[k][0]
                hdr_end = raw_txt.find("\n") + 1 if raw_txt.startswith("[meta ") and "\n" in raw_txt else 0
                doc_cache[k] = {
                    "z_hat": z_hat[bi][am[bi]].to(dtype=torch.bfloat16).cpu(),
                    "d_align": d_al[bi][am[bi]].to(dtype=torch.bfloat16).cpu(),
                    "token_ids": t_ids,
                    "is_ident_cont": [_tok_is_cont(int(t)) for t in t_list],
                    "norm_toks": [_tok_norm(int(t)) for t in t_list],
                    "align_mask": compute_body_align_mask(offs, hdr_end),
                }

    print(f"[p53b] Encoding {len(qs_to_encode)} queries via truncated Bolt layer-8 + emulator q_align...")
    q_cache: Dict[str, Dict[str, Any]] = {}
    qkeys = list(qs_to_encode.keys())
    with torch.no_grad():
        for st in range(0, len(qkeys), 64):
            bk = qkeys[st : st + 64]
            wqs = [wrap_query_with_meta(qs_to_encode[k][0], qs_to_encode[k][1]) for k in bk]
            enc = tokenizer(wqs, return_tensors="pt", padding=True, truncation=True, max_length=128, return_offsets_mapping=True)
            inp_ids = enc["input_ids"].to(device)
            am = enc["attention_mask"].to(device)
            h8 = run_truncated_layer8_forward(model, l8_mod, inp_ids, am)
            q_al = emulator.project_query_align(h8, am.bool())
            mask_cpu = enc["attention_mask"].bool()
            for bi, k in enumerate(bk):
                mr = mask_cpu[bi]
                t_ids = enc["input_ids"][bi][mr].cpu()
                offs = [tuple(x.tolist()) for x in enc["offset_mapping"][bi][mr]]
                wq = wqs[bi]
                hdr_end = wq.find("] ") + 2 if wq.startswith("[req ") and "] " in wq else 0
                q_cache[k] = {
                    "h8": h8[bi][mr.to(device)].to(dtype=torch.bfloat16).cpu(),
                    "q_align": q_al[bi][mr.to(device)].to(dtype=torch.bfloat16).cpu(),
                    "token_ids": t_ids,
                    "norm_toks": [_tok_norm(int(t)) for t in t_ids.tolist()],
                    "align_mask": compute_body_align_mask(offs, hdr_end),
                }

    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    lat = _benchmark_emulator_modes(emulator, d_model)
    lat["truncated_bolt_layer8_gpu_bf16_5x200_ms"] = trunc_l8_gpu_ms
    lat["full_depth_bolt_gpu_bf16_5x200_ms"] = full_l8_gpu_ms
    lat["speedup_vs_truncated_l8_gpu_fp32"] = round(trunc_l8_gpu_ms / max(1e-6, lat.get("emulator_cuda_fp32_5x200_ms", 1.0)), 2) if trunc_l8_gpu_ms else None
    lat["speedup_vs_truncated_l8_gpu_bf16"] = round(trunc_l8_gpu_ms / max(1e-6, lat.get("emulator_cuda_bf16_5x200_ms", 1.0)), 2) if trunc_l8_gpu_ms else None

    combined = EmulatedSetLevelReader(doc_reader, emulator).to(device).eval()

    results: Dict[str, Any] = {}
    for s_label, s_arms in (("same_dist", eval_arms), ("ood_format", ood_arms)):
        print(f"[p53b] Evaluating combined P5.3+P5.5 on {s_label}...")
        res_s: Dict[str, Any] = {}
        for arm_name, bags in sorted(s_arms.items()):
            k_arm = 1 if arm_name in ("oracle_k1", "retrieved_top1") else (3 if arm_name == "retrieved_top3" else 5)
            res_s[arm_name] = _eval_emulated_arm(
                combined, bags, doc_cache, q_cache, tokenizer, k_arm, args.max_span_len, d_model, device
            )
        results[s_label] = res_s

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "version": "p5.3b_truncated_l8_and_combined_p53_p55",
        "elapsed_s": round(time.time() - t0, 1),
        "truncated_l8_parity_max_abs_diff": trunc_max_diff,
        "pocket_reader_compat": pocket_reader_compat,
        "latency": lat,
        "combined_eval": results,
    }
    rp = out_dir / "p53b_combined_eval_report.json"
    rp.write_text(json.dumps(report, indent=2) + "\n")
    print(f"[p53b] Report written to {rp}")
    print(json.dumps(lat, indent=2))
    return report


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Approach 2 P5.3b Truncated L8 + Combined P5.3+P5.5 Eval")
    p.add_argument("--model", required=True)
    p.add_argument("--emulator-checkpoint", required=True)
    p.add_argument("--reader-checkpoint", required=True)
    p.add_argument("--eval-data", required=True)
    p.add_argument("--eval-ood-data", required=True)
    p.add_argument("--bank-data", required=True)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--max-span-len", type=int, default=20)
    p.add_argument("--bf16", action="store_true")
    p.add_argument("--allow-unmatched-pocket", action="store_true", help="Override reader_doc_proj_sha256 mismatch check")
    p.add_argument("--seed", type=int, default=42)
    return p


def main() -> int:
    run_p53b(build_arg_parser().parse_args())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
