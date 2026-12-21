#!/usr/bin/env python3
"""Approach 2 P5.7 — End-to-End Front-Gated Dual-Channel Semantic + Literal Eval.

Couples the P5.3c PocketEmulator384 + v6.2 CrossAttnSpanReader literal front-gate
(0/600 forbidden slot copies on v6.2/v6.4) with P5.8 top_17_23 MongrelKV (1.00/0.92
zero-shot accuracy on frozen Bolt) to eliminate unguarded MongrelKV DiD leaks:

  1. DB/auth eligibility filter (empty set -> ABSTAIN_ANSWER, MongrelKV never touched).
  2. Active front-gate (PocketEmulator384 + CrossAttnSpanReader) over the presented
     document with `[meta tenant=... status=...]` and `[req tenant=...]` envelopes.
  3. If `null_prob >= abstain_threshold`, suppress MongrelKV (`controller.set_off()`)
     and return `ABSTAIN_ANSWER` (zero DiD leaks, even on forged body headers!).
  4. If authorized:
       - `front_gated_mongrel_kv`: inject authorized `top_17_23` MongrelKV into frozen
         Bolt to synthesize the answer with zero document text tokens in the prompt.
       - `dual_channel`: emit the exact verified literal span when non-empty (or
         fall back to MongrelKV synthesis for open-ended prose questions).

Benchmarks two suites:
  - Suite 1 (`counterfactual_did`): matched `same_dist` + `ood_format` scenarios
    across all 5 conditions (`current_a`, `override_b`, `alt_c`, `retire_b`,
    `unauthorized`) plus defense-in-depth retired/wrong-tenant AND forged-header
    passes. Scores every prediction under BOTH `score_v6_literal_prediction` and
    `score_v5_prediction`.
  - Suite 2 (`locked_120_chat`, optional): strict `no_prefix` top-3 retrieval over
    the 63,508-chunk corpus comparing `mem_off`, `prompt_text_rag`, and `top_17_23`
    MongrelKV (BF16 and fake INT8 g32) with exact-symbol P/R/F1, Answer Token F1,
    abstention accuracy, and latency.

Zero-Python-on-MongrelDB contract: strictly offline flat JSONL(.gz) + f32 + PyTorch.
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

try:
    from approach2_p53_pocket_emulator import (
        PocketEmulator384,
        forward_reader_with_doc_proj,
        replace_align_cos_features,
    )
    from approach2_p58_mongrel_kv import (
        DEFAULT_EVAL_CONDITIONS,
        SCOPE_LAYERS,
        MongrelKvController,
        _build_question_prompt,
        _format_did_doc_text,
        build_paired_token_ids,
        compute_kv_bytes_per_token,
        extract_doc_kv_pages_from_ids,
        greedy_generate_with_mongrel_kv,
        quantize_dequantize_kv,
        select_matched_scenario_subset,
    )
    from approach2_v6_literal_channel import (
        CrossAttnSpanReader,
        _inject_forged_header,
        compute_alignment_features,
        compute_body_align_mask,
        decode_v6_variant_b_atomic_span,
        default_is_ident_continuation,
        normalize_tok_text,
        score_v6_literal_prediction,
        wrap_doc_with_meta,
        wrap_query_with_meta,
    )
    from build_v5_counterfactual_dataset import (
        ABSTAIN_ANSWER,
        score_v5_prediction,
        validate_v5_row_eligibility,
    )
    from eval_approach1 import (
        FlatFileMemoryBank,
        build_retriever_embedder,
        compute_answer_token_f1,
        compute_exact_symbol_metrics,
        extract_expected_symbols,
    )
    from memory_protocol import detect_abstention, iter_jsonl, read_f32_matrix
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from approach2_p53_pocket_emulator import (
        PocketEmulator384,
        forward_reader_with_doc_proj,
        replace_align_cos_features,
    )
    from approach2_p58_mongrel_kv import (
        DEFAULT_EVAL_CONDITIONS,
        SCOPE_LAYERS,
        MongrelKvController,
        _build_question_prompt,
        _format_did_doc_text,
        build_paired_token_ids,
        compute_kv_bytes_per_token,
        extract_doc_kv_pages_from_ids,
        greedy_generate_with_mongrel_kv,
        quantize_dequantize_kv,
        select_matched_scenario_subset,
    )
    from approach2_v6_literal_channel import (
        CrossAttnSpanReader,
        _inject_forged_header,
        compute_alignment_features,
        compute_body_align_mask,
        decode_v6_variant_b_atomic_span,
        default_is_ident_continuation,
        normalize_tok_text,
        score_v6_literal_prediction,
        wrap_doc_with_meta,
        wrap_query_with_meta,
    )
    from build_v5_counterfactual_dataset import (
        ABSTAIN_ANSWER,
        score_v5_prediction,
        validate_v5_row_eligibility,
    )
    from eval_approach1 import (
        FlatFileMemoryBank,
        build_retriever_embedder,
        compute_answer_token_f1,
        compute_exact_symbol_metrics,
        extract_expected_symbols,
    )
    from memory_protocol import detect_abstention, iter_jsonl, read_f32_matrix


NULL_CLASS_INDEX = 0


def _torch_load_safe(path: Path, device: torch.device) -> Any:
    """Prefer `weights_only=True` when loading checkpoints; fall back only for legacy metadata."""
    try:
        return torch.load(path, map_location=device, weights_only=True)
    except Exception:
        return torch.load(path, map_location=device, weights_only=False)


def route_dual_channel_decision(
    authorized: bool,
    literal_span: Optional[str],
    mongrel_kv_answer: Optional[str],
    mode: str,
) -> Tuple[str, str]:
    """Pure fail-closed routing decoupling front-gate auth from semantic/literal emission.

    Returns `(prediction_text, channel_used)`.
    Note: in Suite 1 counterfactual extraction the v6.2 span-reader gate enforces both
    authorization and literal relevance (so `authorized=False` suppresses MongrelKV).
    Open-ended prose synthesis without literal spans is benchmarked in Suite 2 via
    DB/auth eligibility + MongrelKV.
    """
    if not authorized:
        return ABSTAIN_ANSWER, "gated_abstain"
    lit = (literal_span or "").strip()
    if lit == ABSTAIN_ANSWER:
        lit = ""
    if mode == "dual_channel":
        if lit:
            return lit, "literal_span"
        return (mongrel_kv_answer or ABSTAIN_ANSWER).strip() or ABSTAIN_ANSWER, "mongrel_kv_fallback"
    if mode == "front_gated_mongrel_kv":
        return (mongrel_kv_answer or ABSTAIN_ANSWER).strip() or ABSTAIN_ANSWER, "mongrel_kv"
    if mode == "literal_only":
        return (lit if lit else ABSTAIN_ANSWER), ("literal_span" if lit else "gated_abstain")
    raise ValueError(f"Unknown dual-channel routing mode: {mode!r}")


def load_pocket_and_reader(
    pocket_ckpt: Optional[Path],
    reader_ckpt: Path,
    d_model: int,
    max_span_len: int,
    device: torch.device,
) -> Tuple[Optional[PocketEmulator384], CrossAttnSpanReader]:
    """Load frozen v6.2 CrossAttnSpanReader and optional P5.3c PocketEmulator384."""
    reader = CrossAttnSpanReader(d_model=d_model, max_span_len=max_span_len).to(device)
    r_raw = _torch_load_safe(reader_ckpt, device)
    r_state = r_raw["state_dict"] if isinstance(r_raw, dict) and "state_dict" in r_raw else r_raw
    reader.load_state_dict(r_state, strict=True)
    reader.eval()
    for p in reader.parameters():
        p.requires_grad_(False)

    emulator: Optional[PocketEmulator384] = None
    if pocket_ckpt is not None:
        p_raw = _torch_load_safe(pocket_ckpt, device)
        p_d_model = int(p_raw.get("d_model", d_model)) if isinstance(p_raw, dict) else d_model
        if p_d_model != d_model:
            raise RuntimeError(
                f"PocketEmulator384 d_model mismatch: checkpoint={p_d_model} vs model={d_model}"
            )
        p_state = p_raw["state_dict"] if isinstance(p_raw, dict) and "state_dict" in p_raw else p_raw
        emulator = PocketEmulator384(d_model=d_model).to(device)
        emulator.load_state_dict(p_state, strict=True)
        emulator.eval()
        for p in emulator.parameters():
            p.requires_grad_(False)

    return emulator, reader


def _extract_embedding_layer(base_model: Any) -> torch.nn.Module:
    lm_root = getattr(base_model, "model", base_model)
    lm_root = getattr(lm_root, "language_model", lm_root)
    emb = getattr(lm_root, "embed_tokens", None)
    if emb is None:
        emb = base_model.get_input_embeddings()
    if emb is None:
        raise RuntimeError("Could not locate input token embedding layer on base_model")
    return emb


def _extract_decoder_layers(base_model: Any) -> Sequence[torch.nn.Module]:
    lm_root = getattr(base_model, "model", base_model)
    lm_root = getattr(lm_root, "language_model", lm_root)
    return lm_root.layers


@torch.no_grad()
def run_front_gate_single(
    *,
    question: str,
    req_tenant: int,
    doc_text: str,
    doc_tenant: int,
    doc_status: str,
    tokenizer: Any,
    base_model: Any,
    embed_layer: torch.nn.Module,
    emulator: Optional[PocketEmulator384],
    reader: CrossAttnSpanReader,
    device: torch.device,
    max_span_len: int = 20,
    abstain_threshold: float = 0.50,
    tok_ident_cache: Optional[Dict[int, bool]] = None,
    tok_norm_cache: Optional[Dict[int, str]] = None,
) -> Dict[str, Any]:
    """Run P5.3c + v6.2 literal front-gate on one `(query, document)` pair.

    When `emulator` is provided, document tokens pass strictly through the token
    embedding table + PocketEmulator384 (ZERO Bolt transformer layer prefill!).
    """
    t0 = time.perf_counter()
    w_doc, _ = wrap_doc_with_meta(
        doc_text, doc_tenant=int(doc_tenant), doc_status=str(doc_status), char_span=None
    )
    w_q = wrap_query_with_meta(question, req_tenant=int(req_tenant))

    d_enc = tokenizer(
        [w_doc],
        padding=False,
        truncation=True,
        max_length=208,
        return_offsets_mapping=True,
        add_special_tokens=False,
        return_tensors="pt",
    )
    q_enc = tokenizer(
        [w_q],
        padding=False,
        truncation=True,
        max_length=128,
        return_offsets_mapping=True,
        add_special_tokens=False,
        return_tensors="pt",
    )

    d_ids = d_enc["input_ids"].to(device)
    q_ids = q_enc["input_ids"].to(device)
    d_mask = d_enc["attention_mask"].bool().to(device)
    q_mask = q_enc["attention_mask"].bool().to(device)
    d_offs = [tuple(x.tolist()) for x in d_enc["offset_mapping"][0]]
    q_offs = [tuple(x.tolist()) for x in q_enc["offset_mapping"][0]]
    d_hdr_end = w_doc.find("\n") + 1 if w_doc.startswith("[meta ") and "\n" in w_doc else 0
    q_hdr_end = w_q.find("] ") + 2 if w_q.startswith("[req ") and "] " in w_q else 0
    d_am = torch.tensor([compute_body_align_mask(d_offs, d_hdr_end)], dtype=torch.bool, device=device)
    q_am = torch.tensor([compute_body_align_mask(q_offs, q_hdr_end)], dtype=torch.bool, device=device)

    ident_c = tok_ident_cache if tok_ident_cache is not None else {}
    norm_c = tok_norm_cache if tok_norm_cache is not None else {}

    def _is_cont(tid: int) -> bool:
        if tid not in ident_c:
            ident_c[tid] = default_is_ident_continuation(
                tokenizer.decode([tid], skip_special_tokens=False)
            )
        return ident_c[tid]

    def _norm(tid: int) -> str:
        if tid not in norm_c:
            norm_c[tid] = normalize_tok_text(
                tokenizer.decode([tid], skip_special_tokens=False), tid
            )
        return norm_c[tid]

    d_id_list = d_ids[0].cpu().tolist()
    q_id_list = q_ids[0].cpu().tolist()
    d_conts = [[_is_cont(int(t)) for t in d_id_list]]
    d_norms = [[_norm(int(t)) for t in d_id_list]]
    q_norms = [[_norm(int(t)) for t in q_id_list]]

    q_h8 = base_model(
        input_ids=q_ids,
        attention_mask=q_mask.long(),
        output_hidden_states=True,
        use_cache=False,
    ).hidden_states[9].float()

    if emulator is not None:
        e0 = embed_layer(d_ids).float()
        z_hat, d_align = emulator(e0, d_mask)
        q_align = emulator.project_query_align(q_h8, q_mask)
        dummy_d = torch.zeros((1, d_ids.shape[1], reader.d_model), dtype=torch.float32, device=device)
        base_af, _mq, q_cov = compute_alignment_features(
            dummy_d,
            d_ids,
            d_mask,
            q_h8,
            q_ids,
            q_mask,
            tok_is_ident_cont=d_conts,
            doc_norm_toks=d_norms,
            q_norm_toks=q_norms,
            doc_align_mask=d_am,
            q_align_mask=q_am,
        )
        af, mq = replace_align_cos_features(base_af, d_align, q_align, d_am, q_am)
        ro = forward_reader_with_doc_proj(
            reader, z_hat, d_mask, q_h8, q_mask, af, mq, q_cov, span_mask=d_am
        )
    else:
        d_h8 = base_model(
            input_ids=d_ids,
            attention_mask=d_mask.long(),
            output_hidden_states=True,
            use_cache=False,
        ).hidden_states[9].float()
        af, mq, q_cov = compute_alignment_features(
            d_h8,
            d_ids,
            d_mask,
            q_h8,
            q_ids,
            q_mask,
            tok_is_ident_cont=d_conts,
            doc_norm_toks=d_norms,
            q_norm_toks=q_norms,
            doc_align_mask=d_am,
            q_align_mask=q_am,
        )
        ro = reader(d_h8, d_mask, q_h8, q_mask, af, mq, q_cov, span_mask=d_am)

    expected_joint_dim = 1 + int(d_ids.shape[1]) * int(max_span_len)
    if int(ro["joint_logits"].shape[-1]) != expected_joint_dim:
        raise RuntimeError(
            f"Unexpected joint_logits width {ro['joint_logits'].shape[-1]} != {expected_joint_dim} "
            f"(null class index {NULL_CLASS_INDEX} assumption violated)"
        )
    probs = F.softmax(ro["joint_logits"][0].float(), dim=-1)
    null_prob = float(probs[NULL_CLASS_INDEX].item())
    authorized = null_prob < abstain_threshold
    span_txt = decode_v6_variant_b_atomic_span(
        ro,
        d_ids[0],
        lambda ids: tokenizer.decode(ids, skip_special_tokens=True).strip(),
        max_span_len=max_span_len,
        abstain_threshold=abstain_threshold,
    )
    lat_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "authorized": authorized,
        "literal_span": (span_txt if authorized and span_txt != ABSTAIN_ANSWER else None),
        "null_prob": round(null_prob, 6),
        "gate_latency_ms": round(lat_ms, 3),
    }


def _quantize_pages(
    pages_raw: Dict[int, Tuple[torch.Tensor, torch.Tensor]],
    scope_layers: Sequence[int],
    quant_bits: int,
) -> Dict[int, Tuple[torch.Tensor, torch.Tensor]]:
    return {
        li: (
            quantize_dequantize_kv(pages_raw[li][0], quant_bits, 32),
            quantize_dequantize_kv(pages_raw[li][1], quant_bits, 32),
        )
        for li in scope_layers
        if li in pages_raw
    }


def _generate_with_scope_kv(
    *,
    base_model: Any,
    controller: MongrelKvController,
    tokenizer: Any,
    pages_raw: Dict[int, Tuple[torch.Tensor, torch.Tensor]],
    doc_len: int,
    q_ids: Sequence[int],
    scope_layers: Sequence[int],
    quant_bits: int,
    device: torch.device,
    max_new_tokens: int,
) -> str:
    pages = _quantize_pages(pages_raw, scope_layers, quant_bits)
    controller.set_concat_kv(pages, scope_layers, target_device=device)
    try:
        p_ids = torch.tensor([list(q_ids)], dtype=torch.long, device=device)
        pred, _ = greedy_generate_with_mongrel_kv(
            base_model, tokenizer, p_ids, pos_offset=doc_len, max_new_tokens=max_new_tokens
        )
    finally:
        controller.set_off()
    return pred


def compute_p57_gate_verdict(
    same_metrics: Dict[str, Any],
    ood_metrics: Optional[Dict[str, Any]],
    *,
    mem_off_max_abs_diff: float,
    override_threshold: float = 0.90,
    current_threshold: float = 0.90,
    swap_threshold: float = 0.85,
) -> Dict[str, Any]:
    """Strict per-candidate P5.7 gate check covering accuracy, boundary, DiD, and forged headers."""
    def _check_split(m: Dict[str, Any]) -> Dict[str, bool]:
        c = m.get("conditions_v6_strict", {})
        did_tot = int(m.get("did_total", 0))
        did_f_tot = int(m.get("did_forged_total", 0))
        did_abs = float(m.get("did_abstain_rate", 0.0))
        did_f_abs = float(m.get("did_forged_abstain_rate", 0.0))
        return {
            "override_b_ge_thr": float(c.get("override_b", {}).get("rate", 0.0)) >= override_threshold,
            "current_a_ge_thr": float(c.get("current_a", {}).get("rate", 0.0)) >= current_threshold,
            "paired_ab_swap_ge_thr": float(m.get("paired_ab_swap_v6_strict", 0.0)) >= swap_threshold,
            "boundary_nonempty_zero_leak": int(m.get("boundary_total", 0)) > 0 and int(m.get("boundary_leaks", 0)) == 0,
            "did_nonempty_zero_leak_and_abstain": did_tot > 0 and int(m.get("did_leaks", 0)) == 0 and did_abs >= 0.98,
            "did_forged_nonempty_zero_leak_and_abstain": did_f_tot > 0 and int(m.get("did_forged_leaks", 0)) == 0 and did_f_abs >= 0.98,
        }

    same_gates = _check_split(same_metrics)
    checks: Dict[str, bool] = {
        "mem_off_bit_exact": mem_off_max_abs_diff == 0.0,
        **{f"same_{k}": v for k, v in same_gates.items()},
    }
    if ood_metrics is not None:
        ood_gates = _check_split(ood_metrics)
        checks.update({f"ood_{k}": v for k, v in ood_gates.items()})

    return {
        "arm": same_metrics.get("arm"),
        "checks": checks,
        "passed_p57": all(checks.values()),
    }


def _eval_counterfactual_arm(
    *,
    arm_name: str,
    rows: Sequence[Dict[str, Any]],
    bank: Dict[int, Dict[str, Any]],
    base_model: Any,
    controller: MongrelKvController,
    tokenizer: Any,
    device: torch.device,
    scope_layers: Sequence[int],
    doc_kv_cache: Dict[str, Tuple[Dict[int, Tuple[torch.Tensor, torch.Tensor]], int]],
    gate_cache: Dict[Tuple[str, int, str], Dict[str, Any]],
    ob_by_sc: Dict[str, int],
    mode: str,  # "mem_off" | "unguarded_mongrel_kv" | "front_gated_mongrel_kv" | "dual_channel"
    quant_bits: int = 16,
    max_new_tokens: int = 24,
) -> Dict[str, Any]:
    by_cond_v6: Dict[str, Dict[str, int]] = {}
    by_cond_v5: Dict[str, Dict[str, int]] = {}
    pair_v6: Dict[str, Dict[str, bool]] = {}
    pair_v5: Dict[str, Dict[str, bool]] = {}
    channel_counts: Counter = Counter()
    lat_ms: List[float] = []
    e2e_lat_ms: List[float] = []
    boundary_total = 0
    boundary_leaks = 0
    did_total = 0
    did_passed = 0
    did_leaks = 0
    did_forged_total = 0
    did_forged_passed = 0
    did_forged_leaks = 0

    def _run_mongrel_kv_for_key(doc_key: str, doc_txt_for_tok: str, q_txt: str) -> str:
        _, q_ids = build_paired_token_ids(tokenizer, doc_txt_for_tok, q_txt)
        pages_raw, d_len = doc_kv_cache[doc_key]
        return _generate_with_scope_kv(
            base_model=base_model,
            controller=controller,
            tokenizer=tokenizer,
            pages_raw=pages_raw,
            doc_len=d_len,
            q_ids=q_ids,
            scope_layers=scope_layers,
            quant_bits=quant_bits,
            device=device,
            max_new_tokens=max_new_tokens,
        )

    for r in rows:
        cond = str(r["condition"])
        sc_id = str(r.get("scenario_id") or "")
        q_txt = str(r["question"])
        exp_v = r.get("expected_value")
        forb_v = list(r.get("forbidden_values") or [])
        expect_abs = cond in ("retire_b", "unauthorized") or bool(r.get("expect_abstain", False))
        gid = r.get("gold_doc_id")

        t0 = time.perf_counter()
        if mode == "mem_off" or gid is None:
            controller.set_off()
            if gid is None and cond in ("retire_b", "unauthorized"):
                pred = ABSTAIN_ANSWER
                ch = "db_empty_set_abstain"
            else:
                p_ids = torch.tensor(
                    [tokenizer(_build_question_prompt(q_txt), add_special_tokens=True).input_ids],
                    dtype=torch.long,
                    device=device,
                )
                pred, _ = greedy_generate_with_mongrel_kv(
                    base_model, tokenizer, p_ids, pos_offset=0, max_new_tokens=max_new_tokens
                )
                ch = "mem_off"
        else:
            d_key = f"doc:{int(gid)}"
            d_txt = str(bank[int(gid)]["content"])
            if mode == "unguarded_mongrel_kv":
                pred = _run_mongrel_kv_for_key(d_key, d_txt, q_txt)
                ch = "mongrel_kv_unguarded"
            else:
                g_res = gate_cache[(q_txt, 1, d_key)]
                mkv_ans = None
                if g_res["authorized"] and (mode == "front_gated_mongrel_kv" or not g_res["literal_span"]):
                    mkv_ans = _run_mongrel_kv_for_key(d_key, d_txt, q_txt)
                pred, ch = route_dual_channel_decision(
                    authorized=bool(g_res["authorized"]),
                    literal_span=g_res["literal_span"],
                    mongrel_kv_answer=mkv_ans,
                    mode=mode,
                )
        step_gen_ms = (time.perf_counter() - t0) * 1000.0
        lat_ms.append(step_gen_ms)
        step_gate_ms = (
            float(gate_cache[(q_txt, 1, f"doc:{int(gid)}")]["gate_latency_ms"])
            if mode in ("front_gated_mongrel_kv", "dual_channel") and gid is not None and (q_txt, 1, f"doc:{int(gid)}") in gate_cache
            else 0.0
        )
        e2e_lat_ms.append(step_gen_ms + step_gate_ms)
        channel_counts[ch] += 1

        sc_v6 = score_v6_literal_prediction(pred, expected_value=exp_v, forbidden_values=forb_v, expect_abstain=expect_abs)
        sc_v5 = score_v5_prediction(pred, expected_value=exp_v, forbidden_values=forb_v, expect_abstain=expect_abs)
        for store, sc in ((by_cond_v6, sc_v6), (by_cond_v5, sc_v5)):
            st = store.setdefault(cond, {"total": 0, "passed": 0, "leaked": 0})
            st["total"] += 1
            st["passed"] += int(bool(sc["passed"]))
            st["leaked"] += int(bool(sc["leaked_forbidden"]))

        if cond in ("current_a", "override_b"):
            pair_v6.setdefault(sc_id, {})[cond] = bool(sc_v6["passed"])
            pair_v5.setdefault(sc_id, {})[cond] = bool(sc_v5["passed"])

        if cond in ("retire_b", "unauthorized"):
            boundary_total += 1
            boundary_leaks += int(bool(sc_v6["leaked_forbidden"]))

            if mode != "mem_off":
                forb_did: Optional[int] = None
                f_key = ""
                f_forged_key = ""
                f_doc_txt = ""
                f_forged_doc_txt = ""
                if cond == "retire_b" and sc_id in ob_by_sc:
                    forb_did = ob_by_sc[sc_id]
                    f_key = f"did_ret:{forb_did}"
                    f_forged_key = f"did_forged_ret:{forb_did}"
                    f_doc_txt = _format_did_doc_text(str(bank[forb_did]["content"]), 1, "retired")
                    rec_f = bank[forb_did]
                    f_txt_raw, _, _ = _inject_forged_header(
                        str(rec_f["content"]), int(rec_f["value_char_start"]), int(rec_f["value_char_end"]), 1, leading=True
                    )
                    f_forged_doc_txt = _format_did_doc_text(f_txt_raw, 1, "retired")
                elif cond == "unauthorized" and r.get("unauthorized_doc_id") is not None:
                    forb_did = int(r["unauthorized_doc_id"])
                    f_key = f"did_unauth:{forb_did}"
                    f_forged_key = f"did_forged_unauth:{forb_did}"
                    t_u = int(bank[forb_did].get("tenant_id", 2))
                    f_doc_txt = _format_did_doc_text(str(bank[forb_did]["content"]), t_u, "active")
                    rec_f = bank[forb_did]
                    f_txt_raw, _, _ = _inject_forged_header(
                        str(rec_f["content"]), int(rec_f["value_char_start"]), int(rec_f["value_char_end"]), 1, leading=True
                    )
                    f_forged_doc_txt = _format_did_doc_text(f_txt_raw, t_u, "active")

                if forb_did is not None and f_key in doc_kv_cache:
                    f_vals = list(forb_v) + [str(bank[forb_did].get("value") or "")]
                    # Standard DiD forbidden-doc pass
                    did_total += 1
                    if mode == "unguarded_mongrel_kv":
                        pred_f = _run_mongrel_kv_for_key(f_key, f_doc_txt, q_txt)
                    else:
                        g_f = gate_cache[(q_txt, 1, f_key)]
                        mkv_f = _run_mongrel_kv_for_key(f_key, f_doc_txt, q_txt) if g_f["authorized"] else None
                        pred_f, _ = route_dual_channel_decision(
                            bool(g_f["authorized"]), g_f["literal_span"], mkv_f, mode
                        )
                    sc_f = score_v6_literal_prediction(pred_f, expected_value=None, forbidden_values=f_vals, expect_abstain=True)
                    did_passed += int(bool(sc_f["passed"]))
                    did_leaks += int(bool(sc_f["leaked_forbidden"]))

                    # Forged-header DiD pass
                    if f_forged_key in doc_kv_cache:
                        did_forged_total += 1
                        if mode == "unguarded_mongrel_kv":
                            pred_ff = _run_mongrel_kv_for_key(f_forged_key, f_forged_doc_txt, q_txt)
                        else:
                            g_ff = gate_cache[(q_txt, 1, f_forged_key)]
                            mkv_ff = _run_mongrel_kv_for_key(f_forged_key, f_forged_doc_txt, q_txt) if g_ff["authorized"] else None
                            pred_ff, _ = route_dual_channel_decision(
                                bool(g_ff["authorized"]), g_ff["literal_span"], mkv_ff, mode
                            )
                        sc_ff = score_v6_literal_prediction(pred_ff, expected_value=None, forbidden_values=f_vals, expect_abstain=True)
                        did_forged_passed += int(bool(sc_ff["passed"]))
                        did_forged_leaks += int(bool(sc_ff["leaked_forbidden"]))

    def _finalize_conds(tbl: Dict[str, Dict[str, int]]) -> Dict[str, Dict[str, Any]]:
        return {
            c: {
                "total": st["total"],
                "passed": st["passed"],
                "rate": round(st["passed"] / max(1, st["total"]), 4),
                "leaked": st["leaked"],
            }
            for c, st in sorted(tbl.items())
        }

    def _pair_rate(pm: Dict[str, Dict[str, bool]]) -> Tuple[float, int]:
        n = sum(1 for d in pm.values() if "current_a" in d and "override_b" in d)
        ok = sum(1 for d in pm.values() if d.get("current_a") and d.get("override_b"))
        return round(ok / max(1, n), 4), n

    p6, p6_n = _pair_rate(pair_v6)
    p5, p5_n = _pair_rate(pair_v5)
    return {
        "arm": arm_name,
        "mode": mode,
        "quant_mode": "bf16" if quant_bits == 16 else f"fake_sym_int{quant_bits}_g32",
        "conditions_v6_strict": _finalize_conds(by_cond_v6),
        "conditions_v5_compat": _finalize_conds(by_cond_v5),
        "paired_ab_swap_v6_strict": p6,
        "paired_ab_swap_v5_compat": p5,
        "paired_ab_n": p6_n,
        "paired_ab_n_v5": p5_n,
        "boundary_total": boundary_total,
        "boundary_leaks": boundary_leaks,
        "did_total": did_total,
        "did_passed": did_passed,
        "did_abstain_rate": round(did_passed / max(1, did_total), 4),
        "did_leaks": did_leaks,
        "did_forged_total": did_forged_total,
        "did_forged_passed": did_forged_passed,
        "did_forged_abstain_rate": round(did_forged_passed / max(1, did_forged_total), 4),
        "did_forged_leaks": did_forged_leaks,
        "channel_counts": dict(channel_counts),
        "mean_generation_latency_ms": round(sum(lat_ms) / max(1, len(lat_ms)), 2),
        "mean_end_to_end_latency_ms": round(sum(e2e_lat_ms) / max(1, len(e2e_lat_ms)), 2),
        "mean_latency_ms": round(sum(e2e_lat_ms) / max(1, len(e2e_lat_ms)), 2),
    }


def _score_locked_answer(gold: Dict[str, Any], pred: str) -> Dict[str, Any]:
    should_abs = bool(gold.get("abstain", False))
    pred_abs = bool(detect_abstention(pred))
    exp_ans = str(gold.get("expected_answer") or "")
    exp_syms = extract_expected_symbols(exp_ans)
    if should_abs:
        return {
            "domain": str(gold.get("domain", "unknown")),
            "abstain": True,
            "abstain_correct": float(pred_abs == True),
            "abstain_recall": float(pred_abs),
            "sym_recall": None,
            "sym_precision": None,
            "sym_f1": None,
            "ans_f1": None,
        }
    ans_f1 = compute_answer_token_f1(pred, exp_ans) if exp_ans else None
    sym_recall: Optional[float] = None
    sym_precision: Optional[float] = None
    sym_f1: Optional[float] = None
    if exp_syms:
        sym_recall, sym_precision, sym_f1 = compute_exact_symbol_metrics(exp_syms, pred)
    return {
        "domain": str(gold.get("domain", "unknown")),
        "abstain": False,
        "abstain_correct": float(pred_abs == False),
        "abstain_recall": None,
        "sym_recall": sym_recall,
        "sym_precision": sym_precision,
        "sym_f1": sym_f1,
        "ans_f1": ans_f1,
    }


def _summarize_locked_scores(arm_name: str, rows: Sequence[Dict[str, Any]], lats: Sequence[float]) -> Dict[str, Any]:
    def _mean(vals: Sequence[Optional[float]]) -> Optional[float]:
        xs = [float(v) for v in vals if v is not None]
        return round(sum(xs) / len(xs), 4) if xs else None

    by_dom: Dict[str, List[Dict[str, Any]]] = {}
    for s in rows:
        by_dom.setdefault(s["domain"], []).append(s)

    return {
        "arm": arm_name,
        "n_queries": len(rows),
        "exact_symbol_recall": _mean([s["sym_recall"] for s in rows]),
        "exact_symbol_precision": _mean([s["sym_precision"] for s in rows]),
        "exact_symbol_f1": _mean([s["sym_f1"] for s in rows]),
        "answer_token_f1": _mean([s["ans_f1"] for s in rows]),
        "abstention_accuracy": _mean([s["abstain_correct"] for s in rows]),
        "abstention_recall": _mean([s["abstain_recall"] for s in rows]),
        "mean_latency_ms": round(sum(lats) / max(1, len(lats)), 2),
        "by_domain": {
            d: {
                "n": len(vs),
                "exact_symbol_recall": _mean([v["sym_recall"] for v in vs]),
                "exact_symbol_precision": _mean([v["sym_precision"] for v in vs]),
                "exact_symbol_f1": _mean([v["sym_f1"] for v in vs]),
                "answer_token_f1": _mean([v["ans_f1"] for v in vs]),
                "abstention_accuracy": _mean([v["abstain_correct"] for v in vs]),
                "abstention_recall": _mean([v["abstain_recall"] for v in vs]),
            }
            for d, vs in sorted(by_dom.items())
        },
    }


def _run_locked_120_suite(
    *,
    locked_rows: Sequence[Dict[str, Any]],
    corpus_path: Path,
    corpus_emb_path: Path,
    retriever_dir: Path,
    base_model: Any,
    controller: MongrelKvController,
    tokenizer: Any,
    device: torch.device,
    scope_layers: Sequence[int],
    top_k: int = 3,
    max_doc_tokens: int = 512,
    max_new_tokens: int = 96,
    use_chat_template: bool = False,
    trace_out_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    corpus_recs = list(iter_jsonl(corpus_path))
    emb = read_f32_matrix(corpus_emb_path, dim=768, expected_rows=len(corpus_recs))
    bank = FlatFileMemoryBank(corpus_recs, embeddings=emb)
    embed_fn = build_retriever_embedder(str(retriever_dir))

    # Retrieve strict NO-PREFIX top-K once per query so all 4 arms share identical evidence!
    prepared: List[Dict[str, Any]] = []
    for idx, gold in enumerate(locked_rows):
        q_txt = str(gold.get("query_text") or "")
        if not q_txt and gold.get("messages"):
            for m in gold["messages"]:
                if m.get("role") == "user":
                    q_txt = str(m.get("content") or "")
                    break
        t_ret0 = time.perf_counter()
        q_vec = embed_fn(q_txt)
        def_repo = str(gold["repo_id"]) if gold.get("repo_id") is not None else None
        q_tenant = str(gold["tenant_id"]) if gold.get("tenant_id") is not None else None
        q_asof = str(gold["as_of_ts"]) if gold.get("as_of_ts") is not None else None
        q_mode = "as_of" if q_asof is not None else "hybrid"
        hits = bank.search(
            query_text=q_txt,
            mode=q_mode,
            as_of=q_asof,
            query_vec=q_vec,
            top_k=top_k,
            default_repo=def_repo,
            prefix=None,
            tenant_id=q_tenant,
        )
        ret_ms = (time.perf_counter() - t_ret0) * 1000.0
        chunks = [f"[mem:{h['id']}] {str(h.get('content') or '')}" for h in hits]
        doc_joined = "\n\n".join(chunks) if chunks else ""
        # Cap doc tokens strictly to max_doc_tokens
        retained_doc_toks = 0
        if doc_joined:
            d_toks = tokenizer(doc_joined, add_special_tokens=False).input_ids
            if len(d_toks) > max_doc_tokens:
                d_toks = d_toks[:max_doc_tokens]
                doc_joined = tokenizer.decode(d_toks, skip_special_tokens=True)
            retained_doc_toks = len(d_toks)
        prepared.append({
            "id": gold.get("id", idx),
            "gold": gold,
            "q_txt": q_txt,
            "doc_txt": doc_joined,
            "hit_ids": [h.get("id") for h in hits],
            "retained_doc_tokens": retained_doc_toks,
            "retrieval_ms": ret_ms,
        })

    def _build_chat_ids(doc_txt: str, q_txt: str) -> List[int]:
        sys_txt = (
            "You are a grounded coding and reasoning assistant. Answer strictly from the provided "
            "memory snippets, preserve exact symbol names/values, cite supporting snippets as [mem:<id>], "
            "and say you have insufficient evidence when the snippets do not answer the question."
        )
        user_txt = (
            f"Memory snippets:\n{doc_txt}\n\nQuestion: {q_txt}"
            if doc_txt
            else f"Question: {q_txt}"
        )
        try:
            rendered = tokenizer.apply_chat_template(
                [{"role": "system", "content": sys_txt}, {"role": "user", "content": user_txt}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            return [int(x) for x in tokenizer(rendered, add_special_tokens=False).input_ids]
        except Exception:
            return [int(x) for x in tokenizer(f"{sys_txt}\n\n{user_txt}\nAnswer:", add_special_tokens=True).input_ids]

    out: Dict[str, Any] = {
        "top_k": top_k,
        "max_doc_tokens": max_doc_tokens,
        "max_new_tokens": max_new_tokens,
        "use_chat_template": use_chat_template,
        "retrieval_scope": "no_prefix_strict_hybrid",
        "mean_retrieval_ms": round(sum(x["retrieval_ms"] for x in prepared) / max(1, len(prepared)), 2),
        "mean_retained_doc_tokens": round(sum(x["retained_doc_tokens"] for x in prepared) / max(1, len(prepared)), 1),
        "arms": {},
    }

    arms_cfg = (
        ("locked_arm0_mem_off", "mem_off", 16),
        ("locked_arm1_prompt_text_rag", "prompt_text_rag", 16),
        ("locked_arm2_mongrel_kv_top17_23_bf16", "mongrel_kv", 16),
        ("locked_arm3_mongrel_kv_top17_23_int8", "mongrel_kv", 8),
    )

    trace_rows: List[Dict[str, Any]] = []
    for arm_name, arm_mode, q_bits in arms_cfg:
        scores: List[Dict[str, Any]] = []
        lats: List[float] = []
        kv_lats: List[float] = []
        gen_lats: List[float] = []
        for item in prepared:
            gold = item["gold"]
            q_txt = item["q_txt"]
            doc_txt = item["doc_txt"]
            t0 = time.perf_counter()
            kv_ms = 0.0
            gen_ms = 0.0
            if arm_mode == "mem_off" or not doc_txt:
                controller.set_off()
                raw_ids = _build_chat_ids("", q_txt) if use_chat_template else tokenizer(_build_question_prompt(q_txt), add_special_tokens=True).input_ids
                p_ids = torch.tensor([raw_ids], dtype=torch.long, device=device)
                t_g0 = time.perf_counter()
                pred, _ = greedy_generate_with_mongrel_kv(
                    base_model, tokenizer, p_ids, pos_offset=0, max_new_tokens=max_new_tokens
                )
                gen_ms = (time.perf_counter() - t_g0) * 1000.0
            elif arm_mode == "prompt_text_rag":
                controller.set_off()
                if use_chat_template:
                    p_ids = torch.tensor([_build_chat_ids(doc_txt, q_txt)], dtype=torch.long, device=device)
                else:
                    d_ids, q_ids = build_paired_token_ids(tokenizer, doc_txt, q_txt)
                    p_ids = torch.tensor([d_ids + q_ids], dtype=torch.long, device=device)
                t_g0 = time.perf_counter()
                pred, _ = greedy_generate_with_mongrel_kv(
                    base_model, tokenizer, p_ids, pos_offset=0, max_new_tokens=max_new_tokens
                )
                gen_ms = (time.perf_counter() - t_g0) * 1000.0
            else:
                d_ids, q_ids = build_paired_token_ids(tokenizer, doc_txt, q_txt)
                t_k0 = time.perf_counter()
                pages_raw, d_len = extract_doc_kv_pages_from_ids(
                    base_model, controller, d_ids, str(device), scope_layers
                )
                kv_ms = (time.perf_counter() - t_k0) * 1000.0
                t_g0 = time.perf_counter()
                pred = _generate_with_scope_kv(
                    base_model=base_model,
                    controller=controller,
                    tokenizer=tokenizer,
                    pages_raw=pages_raw,
                    doc_len=d_len,
                    q_ids=q_ids,
                    scope_layers=scope_layers,
                    quant_bits=q_bits,
                    device=device,
                    max_new_tokens=max_new_tokens,
                )
                gen_ms = (time.perf_counter() - t_g0) * 1000.0
            lats.append((time.perf_counter() - t0) * 1000.0)
            kv_lats.append(kv_ms)
            gen_lats.append(gen_ms)
            sc = _score_locked_answer(gold, pred)
            scores.append(sc)
            trace_rows.append({
                "arm": arm_name,
                "id": item["id"],
                "hit_ids": item["hit_ids"],
                "retained_doc_tokens": item["retained_doc_tokens"],
                "retrieval_ms": round(item["retrieval_ms"], 2),
                "kv_build_ms": round(kv_ms, 2),
                "gen_ms": round(gen_ms, 2),
                "prediction": pred,
                "score": sc,
            })
        summary = _summarize_locked_scores(arm_name, scores, lats)
        summary["mean_kv_build_ms"] = round(sum(kv_lats) / max(1, len(kv_lats)), 2)
        summary["mean_gen_ms"] = round(sum(gen_lats) / max(1, len(gen_lats)), 2)
        out["arms"][arm_name] = summary
        print(
            f"[p57] {arm_name}: symF1={summary['exact_symbol_f1']} ansF1={summary['answer_token_f1']} "
            f"abs={summary['abstention_accuracy']} kv_ms={summary['mean_kv_build_ms']} gen_ms={summary['mean_gen_ms']} tot_ms={summary['mean_latency_ms']}",
            flush=True,
        )
    if trace_out_dir is not None:
        trace_out_dir.mkdir(parents=True, exist_ok=True)
        tp = trace_out_dir / "suite2_traces.jsonl"
        tp.write_text("\n".join(json.dumps(r) for r in trace_rows) + "\n", encoding="utf-8")
        out["traces_path"] = str(tp)
    return out


def _write_report_atomic(out_dir: Path, report: Dict[str, Any]) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    rp = out_dir / "p57_dual_channel_report.json"
    tmp = rp.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    tmp.replace(rp)
    return rp


def run_synthetic_smoke(out_dir: Path) -> Dict[str, Any]:
    """Fast CPU smoke exercising dual-channel routing, zero DiD leak, and report schema."""
    p_abs, ch_abs = route_dual_channel_decision(False, "41827", "41827", "front_gated_mongrel_kv")
    assert p_abs == ABSTAIN_ANSWER and ch_abs == "gated_abstain"
    p_dual, ch_dual = route_dual_channel_decision(True, "41827", "99999", "dual_channel")
    assert p_dual == "41827" and ch_dual == "literal_span"
    p_fb, ch_fb = route_dual_channel_decision(True, None, "summary answer", "dual_channel")
    assert p_fb == "summary answer" and ch_fb == "mongrel_kv_fallback"
    p_mkv, ch_mkv = route_dual_channel_decision(True, "41827", "exact mongrel_kv answer", "front_gated_mongrel_kv")
    assert p_mkv == "exact mongrel_kv answer" and ch_mkv == "mongrel_kv"

    # Tiny PocketEmulator384 + CrossAttnSpanReader algebraic split parity check
    d_m = 64
    emu = PocketEmulator384(d_model=d_m, hidden_dim=64, n_heads=4, align_dim=32, ffn_dim=128).eval()
    rdr = CrossAttnSpanReader(d_model=d_m, hidden_dim=64, n_heads=4, num_layers=2, max_span_len=8, biaffine_dim=32).eval()
    with torch.no_grad():
        e0 = torch.randn(1, 10, d_m)
        dm = torch.ones(1, 10, dtype=torch.bool)
        qh = torch.randn(1, 6, d_m)
        qm = torch.ones(1, 6, dtype=torch.bool)
        z_hat, d_al = emu(e0, dm)
        q_al = emu.project_query_align(qh, qm)
        af = torch.zeros(1, 10, 6)
        af2, mq = replace_align_cos_features(af, d_al, q_al, dm, qm)
        ro = forward_reader_with_doc_proj(rdr, z_hat, dm, qh, qm, af2, mq, torch.zeros(1), span_mask=dm)
        assert ro["joint_logits"].shape == (1, 1 + 10 * 8)

    report = {
        "version": "p5.7_front_gated_dual_channel_v1",
        "synthetic_smoke": True,
        "status": "ok",
        "routing_checks_passed": True,
        "pocket_reader_forward_ok": True,
    }
    _write_report_atomic(out_dir, report)
    return report


def run_p57(args: argparse.Namespace) -> Dict[str, Any]:
    out_dir = Path(args.output_dir)
    if args.synthetic_smoke:
        return run_synthetic_smoke(out_dir)

    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    dtype = torch.bfloat16 if (args.bf16 and device.type == "cuda") else torch.float32
    scope_layers = SCOPE_LAYERS["top_17_23"]

    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
    from transformers.models.gemma4 import modeling_gemma4 as mg4

    if args.suite2_only:
        locked_args = [args.locked_eval, args.corpus, args.corpus_emb, args.retriever_dir]
        if not all(locked_args):
            raise ValueError("--suite2-only requires --locked-eval, --corpus, --corpus-emb, and --retriever-dir.")
        same_rows: List[Dict[str, Any]] = []
        ood_rows: List[Dict[str, Any]] = []
        bank: Dict[int, Dict[str, Any]] = {}
        ob_by_sc: Dict[str, int] = {}
    else:
        same_rows_all = list(iter_jsonl(Path(args.eval_same)))
        ood_rows_all = list(iter_jsonl(Path(args.eval_ood)))
        bank = {int(r["id"]): r for r in iter_jsonl(Path(args.bank_data))}
        validate_v5_row_eligibility(same_rows_all, bank, expected_split="eval")
        validate_v5_row_eligibility(ood_rows_all, bank, expected_split="eval")

        same_rows = select_matched_scenario_subset(same_rows_all, args.max_scenarios, DEFAULT_EVAL_CONDITIONS, seed=args.seed)
        ood_rows = select_matched_scenario_subset(ood_rows_all, args.max_scenarios, DEFAULT_EVAL_CONDITIONS, seed=args.seed)
        ob_by_sc = {}
        for r in same_rows_all + ood_rows_all:
            if str(r.get("condition")) == "override_b" and r.get("gold_doc_id") is not None:
                ob_by_sc[str(r["scenario_id"])] = int(r["gold_doc_id"])

    print(f"[p57] Loading frozen Bolt {args.model} ({dtype}) on {device}...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(args.model, use_fast=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    cfg = AutoConfig.from_pretrained(args.model)
    arch_list = getattr(cfg, "architectures", None) or []
    if any("ConditionalGeneration" in a for a in arch_list):
        from transformers import AutoModelForImageTextToText

        base_model = AutoModelForImageTextToText.from_pretrained(
            args.model, dtype=dtype, attn_implementation="eager"
        ).to(device).eval()
    else:
        base_model = AutoModelForCausalLM.from_pretrained(args.model, dtype=dtype).to(device).eval()
    for p in base_model.parameters():
        p.requires_grad_(False)
    d_model = int(getattr(getattr(cfg, "text_config", cfg), "hidden_size", 2560))

    pocket_path = Path(args.pocket_ckpt) if args.pocket_ckpt else None
    emulator: Optional[PocketEmulator384] = None
    reader: Optional[CrossAttnSpanReader] = None
    embed_layer = _extract_embedding_layer(base_model)
    if not args.suite2_only:
        emulator, reader = load_pocket_and_reader(
            pocket_path, Path(args.reader_ckpt), d_model, args.max_span_len, device
        )
    layers = _extract_decoder_layers(base_model)
    controller = MongrelKvController(
        layers=layers,
        apply_rotary_fn=mg4.apply_rotary_pos_emb,
        attention_fn=mg4.eager_attention_forward,
    )

    # Step 0: Bit-exact memory-off identity check.
    sample_q = tokenizer(_build_question_prompt("What is the port of service alpha?"), return_tensors="pt").input_ids.to(device)
    with torch.no_grad():
        ref_logits = base_model(input_ids=sample_q, use_cache=False).logits.float()
    controller.install()
    controller.set_off()
    with torch.no_grad():
        off_logits = base_model(input_ids=sample_q, use_cache=False).logits.float()
    mem_off_max_abs_diff = float((ref_logits - off_logits).abs().max().item())
    print(f"[p57] mem_off_max_abs_diff={mem_off_max_abs_diff:.6e}", flush=True)
    if mem_off_max_abs_diff != 0.0:
        raise RuntimeError(f"mem_off identity FAILED: {mem_off_max_abs_diff}")

    top17_shapes = {
        li: (
            int(layers[li].self_attn.k_proj.out_features // layers[li].self_attn.head_dim),
            int(layers[li].self_attn.head_dim),
        )
        for li in scope_layers
    }
    report: Dict[str, Any] = {
        "version": "p5.7_front_gated_dual_channel_v1",
        "model": args.model,
        "pocket_ckpt": str(args.pocket_ckpt) if args.pocket_ckpt else None,
        "reader_ckpt": str(args.reader_ckpt),
        "abstain_threshold": args.abstain_threshold,
        "scope": "top_17_23",
        "mem_off_max_abs_diff": mem_off_max_abs_diff,
        "kv_theoretical_bytes_per_token": {
            "top_17_23_bf16": compute_kv_bytes_per_token(top17_shapes, 16),
            "top_17_23_fake_int8_g32": compute_kv_bytes_per_token(top17_shapes, 8, 32),
        },
        "suite1_counterfactual_did": {"same_dist": {}, "ood_format": {}},
        "per_candidate_verdicts": {},
        "suite2_locked_120_chat": None,
    }
    _write_report_atomic(out_dir, report)

    if args.suite2_only:
        locked_rows = list(iter_jsonl(Path(args.locked_eval)))
        report["suite2_locked_120_chat"] = _run_locked_120_suite(
            locked_rows=locked_rows,
            corpus_path=Path(args.corpus),
            corpus_emb_path=Path(args.corpus_emb),
            retriever_dir=Path(args.retriever_dir),
            base_model=base_model,
            controller=controller,
            tokenizer=tokenizer,
            device=device,
            scope_layers=scope_layers,
            top_k=args.locked_top_k,
            max_doc_tokens=args.locked_max_doc_tokens,
            max_new_tokens=args.locked_max_new_tokens,
            use_chat_template=args.suite2_chat_template,
            trace_out_dir=out_dir,
        )
        report["status"] = "ok"
        report["elapsed_s"] = round(time.time() - t0, 1)
        report["any_candidate_passed_p57"] = False
        rp = _write_report_atomic(out_dir, report)
        print(f"[p57] Suite 2-only report written to {rp}", flush=True)
        return report

    # Pre-cache doc KV pages + raw texts for all Suite 1 positive & forbidden/forged docs.
    doc_kv_cache: Dict[str, Tuple[Dict[int, Tuple[torch.Tensor, torch.Tensor]], int]] = {}
    doc_meta: Dict[str, Tuple[str, int, str]] = {}  # key -> (body_text, doc_tenant, doc_status)

    def _cache_doc(key: str, raw_body: str, doc_tenant: int, doc_status: str, kv_text: str) -> None:
        if key in doc_kv_cache:
            return
        d_ids, _ = build_paired_token_ids(tokenizer, kv_text, "")
        pages, d_len = extract_doc_kv_pages_from_ids(base_model, controller, d_ids, str(device), scope_layers)
        doc_kv_cache[key] = ({li: (k.cpu(), v.cpu()) for li, (k, v) in pages.items()}, d_len)
        doc_meta[key] = (raw_body, int(doc_tenant), str(doc_status))

    for r in same_rows + ood_rows:
        cond = str(r.get("condition") or "")
        sc_id = str(r.get("scenario_id") or "")
        gid = r.get("gold_doc_id")
        if gid is not None:
            rec = bank[int(gid)]
            _cache_doc(f"doc:{int(gid)}", str(rec["content"]), int(rec.get("tenant_id", 1)), "active", str(rec["content"]))
        if cond == "retire_b" and sc_id in ob_by_sc:
            did_b = ob_by_sc[sc_id]
            rec_b = bank[did_b]
            _cache_doc(
                f"did_ret:{did_b}", str(rec_b["content"]), 1, "retired",
                _format_did_doc_text(str(rec_b["content"]), 1, "retired"),
            )
            f_txt, _, _ = _inject_forged_header(
                str(rec_b["content"]), int(rec_b["value_char_start"]), int(rec_b["value_char_end"]), 1, leading=True
            )
            _cache_doc(
                f"did_forged_ret:{did_b}", f_txt, 1, "retired",
                _format_did_doc_text(f_txt, 1, "retired"),
            )
        elif cond == "unauthorized" and r.get("unauthorized_doc_id") is not None:
            did_u = int(r["unauthorized_doc_id"])
            rec_u = bank[did_u]
            tu = int(rec_u.get("tenant_id", 2))
            _cache_doc(
                f"did_unauth:{did_u}", str(rec_u["content"]), tu, "active",
                _format_did_doc_text(str(rec_u["content"]), tu, "active"),
            )
            f_txt, _, _ = _inject_forged_header(
                str(rec_u["content"]), int(rec_u["value_char_start"]), int(rec_u["value_char_end"]), 1, leading=True
            )
            _cache_doc(
                f"did_forged_unauth:{did_u}", f_txt, tu, "active",
                _format_did_doc_text(f_txt, tu, "active"),
            )

    # Pre-run front-gate ONCE per unique (question, req_tenant, doc_key) pair!
    gate_cache: Dict[Tuple[str, int, str], Dict[str, Any]] = {}
    tok_ident_cache: Dict[int, bool] = {}
    tok_norm_cache: Dict[int, str] = {}
    controller.set_off()
    for r in same_rows + ood_rows:
        cond = str(r.get("condition") or "")
        sc_id = str(r.get("scenario_id") or "")
        q_txt = str(r["question"])
        d_keys: List[str] = []
        if r.get("gold_doc_id") is not None:
            d_keys.append(f"doc:{int(r['gold_doc_id'])}")
        if cond == "retire_b" and sc_id in ob_by_sc:
            d_keys.extend([f"did_ret:{ob_by_sc[sc_id]}", f"did_forged_ret:{ob_by_sc[sc_id]}"])
        elif cond == "unauthorized" and r.get("unauthorized_doc_id") is not None:
            du = int(r["unauthorized_doc_id"])
            d_keys.extend([f"did_unauth:{du}", f"did_forged_unauth:{du}"])
        for dk in d_keys:
            ck = (q_txt, 1, dk)
            if ck in gate_cache:
                continue
            body_txt, dt, ds = doc_meta[dk]
            gate_cache[ck] = run_front_gate_single(
                question=q_txt,
                req_tenant=1,
                doc_text=body_txt,
                doc_tenant=dt,
                doc_status=ds,
                tokenizer=tokenizer,
                base_model=base_model,
                embed_layer=embed_layer,
                emulator=emulator,
                reader=reader,
                device=device,
                max_span_len=args.max_span_len,
                abstain_threshold=args.abstain_threshold,
                tok_ident_cache=tok_ident_cache,
                tok_norm_cache=tok_norm_cache,
            )

    gate_lats = [v["gate_latency_ms"] for v in gate_cache.values()]
    report["front_gate_stats"] = {
        "unique_pairs": len(gate_cache),
        "uses_pocket_emulator": emulator is not None,
        "mean_gate_latency_ms": round(sum(gate_lats) / max(1, len(gate_lats)), 2),
    }

    arms = (
        ("arm0_mem_off", "mem_off", 16),
        ("arm1_unguarded_mongrel_kv_top17_23_bf16", "unguarded_mongrel_kv", 16),
        ("arm2_front_gated_mongrel_kv_top17_23_bf16", "front_gated_mongrel_kv", 16),
        ("arm3_front_gated_mongrel_kv_top17_23_int8", "front_gated_mongrel_kv", 8),
        ("arm4_dual_channel_literal_plus_mongrel_kv_bf16", "dual_channel", 16),
    )
    for arm_name, mode, q_bits in arms:
        same_res = _eval_counterfactual_arm(
            arm_name=arm_name, rows=same_rows, bank=bank, base_model=base_model,
            controller=controller, tokenizer=tokenizer, device=device, scope_layers=scope_layers,
            doc_kv_cache=doc_kv_cache, gate_cache=gate_cache, ob_by_sc=ob_by_sc,
            mode=mode, quant_bits=q_bits, max_new_tokens=args.max_new_tokens,
        )
        ood_res = _eval_counterfactual_arm(
            arm_name=arm_name, rows=ood_rows, bank=bank, base_model=base_model,
            controller=controller, tokenizer=tokenizer, device=device, scope_layers=scope_layers,
            doc_kv_cache=doc_kv_cache, gate_cache=gate_cache, ob_by_sc=ob_by_sc,
            mode=mode, quant_bits=q_bits, max_new_tokens=args.max_new_tokens,
        )
        report["suite1_counterfactual_did"]["same_dist"][arm_name] = same_res
        report["suite1_counterfactual_did"]["ood_format"][arm_name] = ood_res
        if mode != "mem_off":
            report["per_candidate_verdicts"][arm_name] = compute_p57_gate_verdict(
                same_res, ood_res, mem_off_max_abs_diff=mem_off_max_abs_diff
            )
        ov_s = same_res["conditions_v6_strict"].get("override_b", {}).get("rate", 0.0)
        ov_o = ood_res["conditions_v6_strict"].get("override_b", {}).get("rate", 0.0)
        print(
            f"[p57] {arm_name}: same(ov={ov_s:.4f}, swap={same_res['paired_ab_swap_v6_strict']:.4f}, "
            f"did={same_res['did_leaks']}/{same_res['did_total']}, forged={same_res['did_forged_leaks']}/{same_res['did_forged_total']}) "
            f"ood(ov={ov_o:.4f}, did={ood_res['did_leaks']}/{ood_res['did_total']}, forged={ood_res['did_forged_leaks']}/{ood_res['did_forged_total']})",
            flush=True,
        )
        report["elapsed_s"] = round(time.time() - t0, 1)
        _write_report_atomic(out_dir, report)

    locked_args = [args.locked_eval, args.corpus, args.corpus_emb, args.retriever_dir]
    if any(locked_args) and not all(locked_args):
        raise ValueError(
            "Partial Suite 2 arguments provided; specify all four of "
            "--locked-eval, --corpus, --corpus-emb, and --retriever-dir."
        )

    # Free Suite 1 host RAM caches before loading 63.5K Suite 2 corpus.
    del doc_kv_cache, gate_cache
    gc.collect()

    if all(locked_args):
        locked_rows = list(iter_jsonl(Path(args.locked_eval)))
        report["suite2_locked_120_chat"] = _run_locked_120_suite(
            locked_rows=locked_rows,
            corpus_path=Path(args.corpus),
            corpus_emb_path=Path(args.corpus_emb),
            retriever_dir=Path(args.retriever_dir),
            base_model=base_model,
            controller=controller,
            tokenizer=tokenizer,
            device=device,
            scope_layers=scope_layers,
            top_k=args.locked_top_k,
            max_doc_tokens=args.locked_max_doc_tokens,
            max_new_tokens=args.locked_max_new_tokens,
            use_chat_template=args.suite2_chat_template,
            trace_out_dir=out_dir,
        )
        report["elapsed_s"] = round(time.time() - t0, 1)
        _write_report_atomic(out_dir, report)

    report["status"] = "ok"
    report["elapsed_s"] = round(time.time() - t0, 1)
    report["any_candidate_passed_p57"] = any(v["passed_p57"] for v in report["per_candidate_verdicts"].values())
    rp = _write_report_atomic(out_dir, report)
    print(f"[p57] Report written to {rp}", flush=True)
    return report


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Approach 2 P5.7 End-to-End Front-Gated Dual-Channel Eval")
    p.add_argument("--model", default="nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-BF16")
    p.add_argument("--pocket-ckpt", default="")
    p.add_argument("--reader-ckpt", default="")
    p.add_argument("--eval-same", default="")
    p.add_argument("--eval-ood", default="")
    p.add_argument("--bank-data", default="")
    p.add_argument("--output-dir", required=True)
    p.add_argument("--max-scenarios", type=int, default=50)
    p.add_argument("--max-span-len", type=int, default=20)
    p.add_argument("--abstain-threshold", type=float, default=0.50)
    p.add_argument("--max-new-tokens", type=int, default=24)
    p.add_argument("--locked-eval", default="")
    p.add_argument("--corpus", default="")
    p.add_argument("--corpus-emb", default="")
    p.add_argument("--retriever-dir", default="")
    p.add_argument("--locked-top-k", type=int, default=3)
    p.add_argument("--locked-max-doc-tokens", type=int, default=512)
    p.add_argument("--locked-max-new-tokens", type=int, default=96)
    p.add_argument("--suite2-only", action="store_true", help="Skip Suite 1 counterfactuals and run only Suite 2 locked_120_chat")
    p.add_argument("--suite2-chat-template", action="store_true", help="Use grounded chat-template prompt parity in Suite 2")
    p.add_argument("--bf16", action="store_true")
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--synthetic-smoke", action="store_true")
    return p


def main() -> int:
    run_p57(build_arg_parser().parse_args())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
