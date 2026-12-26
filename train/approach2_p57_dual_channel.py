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
import hashlib
import json
import math
import re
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
        verify_pocket_reader_compatibility,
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
        resolve_eos_token_ids,
        select_matched_scenario_subset,
        verify_startup_concat_kv_equivalence,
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
        _strip_all_control_spans_for_answer,
        build_retriever_embedder,
        compute_answer_token_f1,
        compute_exact_symbol_metrics,
        extract_expected_symbols,
    )
    from memory_protocol import (
        VALID_ATTN_IMPLEMENTATIONS,
        detect_abstention,
        format_mem_result,
        hf_from_pretrained_attn_kwargs,
        iter_jsonl,
        read_f32_matrix,
        resolve_hf_attn_implementation,
    )
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from approach2_p53_pocket_emulator import (
        PocketEmulator384,
        forward_reader_with_doc_proj,
        replace_align_cos_features,
        verify_pocket_reader_compatibility,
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
        resolve_eos_token_ids,
        select_matched_scenario_subset,
        verify_startup_concat_kv_equivalence,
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
        _strip_all_control_spans_for_answer,
        build_retriever_embedder,
        compute_answer_token_f1,
        compute_exact_symbol_metrics,
        extract_expected_symbols,
    )
    from memory_protocol import (
        VALID_ATTN_IMPLEMENTATIONS,
        detect_abstention,
        format_mem_result,
        hf_from_pretrained_attn_kwargs,
        iter_jsonl,
        read_f32_matrix,
        resolve_hf_attn_implementation,
    )


NULL_CLASS_INDEX = 0

EXTERNAL_RAG_SYSTEM_PROMPT = (
    "You are a helpful coding and reasoning assistant. Answer the user's question "
    "using only the provided context snippets and cite supporting IDs as [mem:<id>]. "
    "If the context does not contain enough information, state that you cannot determine the answer."
)
NO_MEMORY_SYSTEM_PROMPT = (
    "You are a helpful coding and reasoning assistant. If you do not have enough "
    "information to answer accurately, state that you cannot determine the answer."
)


def validate_and_hash_adapter_dir(adapter_path: str) -> Tuple[Path, str, str]:
    """Validate a language-only PEFT LoRA adapter dir fail-closed and return `(path, weights_sha256, config_sha256)`."""
    import hashlib

    ap = Path(adapter_path)
    if not ap.is_dir():
        raise FileNotFoundError(f"Adapter directory does not exist: {ap}")
    cfg_path = ap / "adapter_config.json"
    weights_path = ap / "adapter_model.safetensors"
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Missing adapter_config.json in adapter directory: {ap}")
    if not weights_path.is_file():
        raise FileNotFoundError(f"Missing adapter_model.safetensors in adapter directory: {ap}")
    cfg_bytes = cfg_path.read_bytes()
    cfg_obj = json.loads(cfg_bytes.decode("utf-8"))
    if not isinstance(cfg_obj, dict):
        raise ValueError(f"adapter_config.json must be a JSON object: {cfg_path}")
    peft_type = str(cfg_obj.get("peft_type") or "").upper()
    if peft_type != "LORA":
        raise ValueError(f"Unsupported peft_type={peft_type!r} in {cfg_path} (expected 'LORA')")
    target_modules = cfg_obj.get("target_modules")
    forbidden = ("vision_tower", "audio_tower", "multi_modal_projector", "embed_vision", "embed_audio")
    if isinstance(target_modules, list):
        for tm in target_modules:
            if any(fb in str(tm) for fb in forbidden):
                raise ValueError(f"Adapter targets forbidden multimodal module {tm!r}")
    elif isinstance(target_modules, str):
        if any(fb in target_modules for fb in forbidden):
            raise ValueError(f"Adapter target_modules regex references forbidden multimodal module {target_modules!r}")
    cfg_sha256 = hashlib.sha256(cfg_bytes).hexdigest()
    # P1-07: Fail closed on malformed/empty safetensors headers; stream SHA-256 without loading full file into RAM.
    file_size = weights_path.stat().st_size
    if file_size < 10:
        raise ValueError(f"Adapter safetensors file too small ({file_size} B): {weights_path}")
    with weights_path.open("rb") as wf:
        raw_head = wf.read(8)
        if len(raw_head) != 8:
            raise ValueError(f"Failed to read safetensors header length: {weights_path}")
        hdr_len = int.from_bytes(raw_head, "little")
        if hdr_len < 2 or hdr_len > 16 * 1024 * 1024 or 8 + hdr_len > file_size:
            raise ValueError(
                f"Invalid safetensors header length {hdr_len} for file size {file_size}: {weights_path}"
            )
        hdr_bytes = wf.read(hdr_len)
    try:
        hdr_json = json.loads(hdr_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"Malformed safetensors JSON header in {weights_path}: {exc}") from exc
    if not isinstance(hdr_json, dict):
        raise ValueError(f"Safetensors header must be a JSON object: {weights_path}")
    tensor_keys = [k for k in hdr_json if k != "__metadata__"]
    if not tensor_keys:
        raise ValueError(f"Safetensors file contains zero tensors: {weights_path}")
    # Codex R10B P2-03: validate every tensor descriptor (dict/dtype/shape/data_offsets/non-overlap).
    dtype_bytes_map = {
        "BOOL": 1, "U8": 1, "I8": 1, "F8_E4M3": 1, "F8_E5M2": 1,
        "I16": 2, "U16": 2, "F16": 2, "BF16": 2,
        "I32": 4, "U32": 4, "F32": 4,
        "I64": 8, "U64": 8, "F64": 8,
    }
    data_region_len = file_size - 8 - hdr_len
    spans: List[Tuple[int, int, str]] = []
    for key in tensor_keys:
        if any(fb in key for fb in forbidden):
            raise ValueError(f"Adapter weights contain forbidden multimodal tensor {key!r}")
        meta = hdr_json[key]
        if not isinstance(meta, dict):
            raise ValueError(f"Safetensors entry {key!r} must be a JSON object in {weights_path}")
        dt = meta.get("dtype")
        if not isinstance(dt, str) or dt not in dtype_bytes_map:
            raise ValueError(f"Safetensors entry {key!r} invalid dtype {dt!r} in {weights_path}")
        shape = meta.get("shape")
        if not isinstance(shape, list) or any(isinstance(d, bool) or not isinstance(d, int) or d < 0 for d in shape):
            raise ValueError(f"Safetensors entry {key!r} invalid shape {shape!r} in {weights_path}")
        offsets = meta.get("data_offsets")
        if (
            not isinstance(offsets, list)
            or len(offsets) != 2
            or any(isinstance(o, bool) or not isinstance(o, int) or o < 0 for o in offsets)
        ):
            raise ValueError(f"Safetensors entry {key!r} invalid data_offsets {offsets!r} in {weights_path}")
        start, end = offsets[0], offsets[1]
        if start > end or end > data_region_len:
            raise ValueError(
                f"Safetensors entry {key!r} data_offsets [{start}, {end}] out of range [0, {data_region_len}] in {weights_path}"
            )
        n_el = 1
        for d in shape:
            n_el *= d
        exp_len = n_el * dtype_bytes_map[dt]
        if (end - start) != exp_len:
            raise ValueError(
                f"Safetensors entry {key!r} byte length {end - start} != expected {exp_len} for {dt} {shape}"
            )
        spans.append((start, end, key))
    spans.sort()
    prev_end = 0
    for start, end, key in spans:
        if start < prev_end:
            raise ValueError(f"Safetensors entry {key!r} overlaps previous tensor at byte {start} < {prev_end}")
        prev_end = end
    h = hashlib.sha256()
    with weights_path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return ap, h.hexdigest(), cfg_sha256


def build_paired_chat_token_ids(
    tokenizer: Any,
    doc_txt: str,
    q_txt: str,
) -> Tuple[List[int], List[int]]:
    """Split chat-templated `external-rag` prompt into `(d_ids, q_ids)` with zero query leakage.

    Guarantees `d_ids + q_ids == full_chat_ids` (exact token parity with `eval_approach1.py`
    `external-rag`) while ensuring every token in `d_ids` ends strictly before `Question:\\n`.
    """
    user_txt = (
        f"Context:\n{doc_txt}\n\nQuestion:\n{q_txt}"
        if doc_txt
        else f"Question:\n{q_txt}"
    )
    sys_txt = EXTERNAL_RAG_SYSTEM_PROMPT if doc_txt else NO_MEMORY_SYSTEM_PROMPT
    try:
        rendered = tokenizer.apply_chat_template(
            [{"role": "system", "content": sys_txt}, {"role": "user", "content": user_txt}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
    except TypeError:
        rendered = tokenizer.apply_chat_template(
            [{"role": "system", "content": sys_txt}, {"role": "user", "content": user_txt}],
            tokenize=False,
            add_generation_prompt=True,
        )

    if not doc_txt:
        return [], [int(x) for x in tokenizer(rendered, add_special_tokens=False).input_ids]

    marker = f"Question:\n{q_txt}"
    split_char = rendered.rfind(marker)
    if split_char <= 0:
        raise ValueError("Could not locate Question:\\n boundary in rendered chat prompt")

    try:
        enc = tokenizer(rendered, add_special_tokens=False, return_offsets_mapping=True)
        full_ids = [int(x) for x in enc["input_ids"]]
        offsets = list(enc["offset_mapping"])
        # Reject unusable, out-of-range, non-monotonic, or interior zero-offset mappings.
        rendered_len = len(rendered)
        usable_offsets = len(offsets) == len(full_ids) and any(
            int(en) > int(st) for st, en in offsets
        )
        prev_end = -1
        saw_nonzero = False
        saw_trailing_zero = False
        for st, en in offsets:
            st_i, en_i = int(st), int(en)
            if st_i == 0 and en_i == 0:
                if saw_nonzero:
                    saw_trailing_zero = True
                continue
            if saw_trailing_zero:
                usable_offsets = False
                break
            saw_nonzero = True
            if st_i < 0 or en_i > rendered_len or en_i < st_i or en_i < prev_end:
                usable_offsets = False
                break
            prev_end = en_i
        if not usable_offsets:
            raise ValueError("unusable offset_mapping")
        split_idx = 0
        for i, (st, en) in enumerate(offsets):
            st_i, en_i = int(st), int(en)
            if st_i == 0 and en_i == 0:
                if i == 0 or offsets[i - 1] == (0, 0) or list(offsets[i - 1]) == [0, 0]:
                    split_idx = i + 1
                    continue
                break
            if en_i <= split_char:
                split_idx = i + 1
            else:
                break
        d_ids, q_ids = full_ids[:split_idx], full_ids[split_idx:]
    except Exception:
        # Fallback for slow tokenizers without offset_mapping: take longest safe prefix
        # strictly matching the pre-Question substring (dropping any boundary-merged token).
        full_ids = [int(x) for x in tokenizer(rendered, add_special_tokens=False)["input_ids"]]
        prefix_ids = [int(x) for x in tokenizer(rendered[:split_char], add_special_tokens=False)["input_ids"]]
        split_idx = 0
        limit = min(len(full_ids), len(prefix_ids))
        while split_idx < limit and full_ids[split_idx] == prefix_ids[split_idx]:
            split_idx += 1
        while split_idx > 0:
            dec = tokenizer.decode(full_ids[:split_idx], skip_special_tokens=False)
            if len(dec) <= split_char and "Question:\n" not in dec:
                break
            split_idx -= 1
        d_ids, q_ids = full_ids[:split_idx], full_ids[split_idx:]
    if not d_ids or not q_ids:
        raise ValueError(
            f"Invalid paired chat split (len(d_ids)={len(d_ids)}, len(q_ids)={len(q_ids)})"
        )
    return d_ids, q_ids


_XML_MEM_CHUNK_RE = re.compile(r"\[mem:(\d+)[^\]]*\].*?\[/mem:\1\]", re.DOTALL)
_PLAIN_MEM_CHUNK_RE = re.compile(r"\[mem:\d+\]")


_MEM_ID_ATTR_RE = re.compile(r'\[mem:(\d+)\b')
_VALID_SYMBOL_SIDECAR_MODES: Tuple[str, ...] = ("off", "tail", "head")


def split_doc_ids_with_chunk_metadata(
    tokenizer: Any,
    doc_txt: str,
    q_txt: str,
    paired_d_ids: Sequence[int],
    *,
    use_chat_template: bool,
) -> Tuple[List[List[int]], List[int], List[Optional[str]]]:
    """Partition `paired_d_ids` into contiguous segments + explicit chunk metadata.

    Returns `(segments, chunk_seg_indices, seg_mem_ids)` where:
    - `concat(segments) == list(paired_d_ids)` (exact 1-to-1 token parity).
    - `chunk_seg_indices` lists the exact indices in `segments` that correspond to
      actual `[mem:ID]` evidence blocks (excluding leading `<bos>`/system/`<mem_result>`
      boilerplate prefix, inter-chunk gaps, and trailing closing tags).
    - `seg_mem_ids[i]` is the string memory ID (e.g. `"59520"`) for chunk segment `i`,
      or `None` for boilerplate/prefix/gap segments.

    Fails closed if `doc_txt` cannot be located in the rendered chat template.
    """
    d_list = [int(t) for t in paired_d_ids]
    n = len(d_list)
    if n == 0:
        return [], [], []
    if not doc_txt:
        return [d_list], [], [None]

    rendered = ""
    doc_offset_in_rendered = 0
    if use_chat_template:
        user_txt = f"Context:\n{doc_txt}\n\nQuestion:\n{q_txt}"
        try:
            rendered = tokenizer.apply_chat_template(
                [{"role": "system", "content": EXTERNAL_RAG_SYSTEM_PROMPT}, {"role": "user", "content": user_txt}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
        except TypeError:
            rendered = tokenizer.apply_chat_template(
                [{"role": "system", "content": EXTERNAL_RAG_SYSTEM_PROMPT}, {"role": "user", "content": user_txt}],
                tokenize=False,
                add_generation_prompt=True,
            )
        pos = rendered.find(doc_txt)
        if pos < 0:
            raise ValueError(
                "split_doc_ids_with_chunk_metadata failed closed: doc_txt not found in rendered chat template"
            )
        doc_offset_in_rendered = pos
    else:
        rendered = f"{doc_txt}\n"
        doc_offset_in_rendered = 0

    xml_matches = list(_XML_MEM_CHUNK_RE.finditer(doc_txt))
    char_spans: List[Tuple[int, int, Optional[str]]] = []
    if xml_matches:
        for m in xml_matches:
            id_m = _MEM_ID_ATTR_RE.search(m.group(0))
            mem_id = id_m.group(1) if id_m else None
            char_spans.append((doc_offset_in_rendered + m.start(), doc_offset_in_rendered + m.end(), mem_id))
    else:
        plain_matches = list(_PLAIN_MEM_CHUNK_RE.finditer(doc_txt))
        for idx, m in enumerate(plain_matches):
            st = doc_offset_in_rendered + m.start()
            en = (
                doc_offset_in_rendered + plain_matches[idx + 1].start()
                if idx + 1 < len(plain_matches)
                else doc_offset_in_rendered + len(doc_txt)
            )
            if en > st:
                id_m = _MEM_ID_ATTR_RE.search(doc_txt[m.start() : m.start() + 64])
                mem_id = id_m.group(1) if id_m else None
                char_spans.append((st, en, mem_id))

    if not char_spans:
        return [d_list], [], [None]

    tok_spans: List[Tuple[int, int, Optional[str]]] = []
    try:
        enc = tokenizer(rendered, add_special_tokens=False, return_offsets_mapping=True)
        offsets = list(enc["offset_mapping"])
        bos_shift = 1 if (not use_chat_template and len(offsets) + 1 == n) else 0
        if len(offsets) + bos_shift < n:
            raise ValueError("offset_mapping shorter than paired_d_ids")

        def _char_to_tok(char_pos: int) -> int:
            for ti in range(len(offsets)):
                st_i, en_i = int(offsets[ti][0]), int(offsets[ti][1])
                if st_i == 0 and en_i == 0:
                    continue
                if en_i > char_pos:
                    return min(n, ti + bos_shift)
            return n

        for c_st, c_en, mem_id in char_spans:
            t_st = max(0, min(n, _char_to_tok(c_st)))
            t_en = max(t_st, min(n, _char_to_tok(c_en)))
            if t_en > t_st:
                tok_spans.append((t_st, t_en, mem_id))
    except (KeyError, NotImplementedError, TypeError):
        # Restricted fallback strictly for slow tokenizers lacking offset_mapping.
        marker_ids = [int(t) for t in tokenizer("[mem:", add_special_tokens=False).input_ids]
        starts: List[int] = []
        if marker_ids:
            mlen = len(marker_ids)
            for i in range(0, n - mlen + 1):
                if d_list[i : i + mlen] == marker_ids and (not starts or i > starts[-1]):
                    starts.append(i)
        for idx_s, t_st in enumerate(starts):
            t_en = starts[idx_s + 1] if idx_s + 1 < len(starts) else n
            mem_id = char_spans[idx_s][2] if idx_s < len(char_spans) else None
            if t_en > t_st:
                tok_spans.append((t_st, t_en, mem_id))

    if not tok_spans:
        return [d_list], [], [None]

    segments: List[List[int]] = []
    chunk_seg_indices: List[int] = []
    seg_mem_ids: List[Optional[str]] = []
    cursor = 0
    for t_st, t_en, mem_id in tok_spans:
        eff_st = max(cursor, t_st)
        eff_en = max(eff_st, t_en)
        if eff_st > cursor:
            segments.append(d_list[cursor:eff_st])
            seg_mem_ids.append(None)
        if eff_en > eff_st:
            chunk_seg_indices.append(len(segments))
            segments.append(d_list[eff_st:eff_en])
            seg_mem_ids.append(mem_id)
            cursor = eff_en
    if cursor < n:
        segments.append(d_list[cursor:n])
        seg_mem_ids.append(None)

    if sum(len(s) for s in segments) != n:
        raise RuntimeError(
            f"Segment partition token count mismatch: {sum(len(s) for s in segments)} != {n}"
        )
    return segments, chunk_seg_indices, seg_mem_ids


def split_doc_ids_into_chunk_segments(
    tokenizer: Any,
    doc_txt: str,
    q_txt: str,
    paired_d_ids: Sequence[int],
    *,
    use_chat_template: bool,
) -> List[List[int]]:
    """Partition `paired_d_ids` into contiguous non-overlapping document chunk segments."""
    segments, _chunk_indices, _seg_ids = split_doc_ids_with_chunk_metadata(
        tokenizer,
        doc_txt,
        q_txt,
        paired_d_ids,
        use_chat_template=use_chat_template,
    )
    return segments


def validate_hit_authorization(
    hit: Dict[str, Any],
    *,
    req_tenant: Optional[str],
    req_repo: Optional[str],
    as_of_ts: Optional[str],
) -> bool:
    """Fail-closed deterministic authorization check over a single retrieved hit."""
    if req_tenant is not None:
        if str(req_tenant).strip() == "":
            return False
        hit_tenant = hit.get("tenant_id")
        if hit_tenant is None or str(hit_tenant).strip() == "" or str(hit_tenant) != str(req_tenant):
            return False
    if req_repo is not None and str(req_repo).strip() != "":
        hit_repo = hit.get("repo_id")
        if hit_repo is None or str(hit_repo).strip() == "" or str(hit_repo) != str(req_repo):
            return False
    state = hit.get("state")
    if state is None or str(state).strip() == "":
        return False
    if as_of_ts is not None and str(as_of_ts).strip() != "":
        try:
            ts = int(as_of_ts)
            vf = int(hit["valid_from_ts"])
            vt = int(hit["valid_to_ts"])
        except Exception:
            return False
        if not (vf <= ts <= vt):
            return False
    elif str(state).strip().lower() != "active":
        return False
    return True


def _torch_load_safe(path: Path, device: torch.device, *, allow_unsafe_pickle: bool = False) -> Any:
    """Fail-closed checkpoint loader (Codex R11 P1-06): never silently falls back to pickle."""
    if not allow_unsafe_pickle:
        return torch.load(path, map_location=device, weights_only=True)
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
    *,
    allow_unmatched_pocket: bool = False,
) -> Tuple[Optional[PocketEmulator384], CrossAttnSpanReader, Optional[Dict[str, Any]]]:
    """Load frozen v6.2 CrossAttnSpanReader and optional P5.3c PocketEmulator384."""
    reader = CrossAttnSpanReader(d_model=d_model, max_span_len=max_span_len).to(device)
    r_raw = _torch_load_safe(reader_ckpt, device)
    r_state = r_raw["state_dict"] if isinstance(r_raw, dict) and "state_dict" in r_raw else r_raw
    reader.load_state_dict(r_state, strict=True)
    reader.eval()
    for p in reader.parameters():
        p.requires_grad_(False)

    emulator: Optional[PocketEmulator384] = None
    compat: Optional[Dict[str, Any]] = None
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
        compat = verify_pocket_reader_compatibility(
            p_raw, reader, allow_unmatched=allow_unmatched_pocket
        )

    return emulator, reader, compat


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

    d_raw_len = len(tokenizer(w_doc, add_special_tokens=False).input_ids)
    reader_truncated = d_raw_len > 208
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
    best_span_prob = 0.0
    best_span_margin = -null_prob
    selected_span_start: Optional[int] = None
    selected_span_end: Optional[int] = None
    if probs.numel() > 1:
        span_probs = probs[1:]
        top_vals, top_idxs = torch.topk(span_probs, k=min(2, int(span_probs.numel())))
        best_span_prob = float(top_vals[0].item())
        second_prob = float(top_vals[1].item()) if top_vals.numel() > 1 else 0.0
        best_span_margin = best_span_prob - max(null_prob, second_prob)
        best_idx = int(top_idxs[0].item())
        s_tok = best_idx // int(max_span_len)
        delta = best_idx % int(max_span_len)
        selected_span_start = s_tok
        selected_span_end = s_tok + delta + 1
    span_txt = decode_v6_variant_b_atomic_span(
        ro,
        d_ids[0],
        lambda ids: tokenizer.decode(ids, skip_special_tokens=True).strip(),
        max_span_len=max_span_len,
        abstain_threshold=abstain_threshold,
    )
    lat_ms = (time.perf_counter() - t0) * 1000.0
    literal_span = span_txt if authorized and span_txt != ABSTAIN_ANSWER else None
    return {
        "authorized": authorized,
        "gate_authorized": authorized,
        "literal_confident": literal_span is not None,
        "literal_span": literal_span,
        "null_prob": round(null_prob, 6),
        "best_span_prob": round(best_span_prob, 6),
        "best_span_margin": round(best_span_margin, 6),
        "reader_input_tokens": int(d_raw_len),
        "reader_truncated": bool(reader_truncated),
        "selected_span_start": selected_span_start,
        "selected_span_end": selected_span_end,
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
    return_details: bool = False,
    sliding_doc_logit_bias: Optional[float] = None,
    doc_logit_bias_vec: Optional[torch.Tensor] = None,
    layer_bits_override: Optional[Dict[int, Any]] = None,
    token_bits_spans: Optional[Sequence[Tuple[int, int, Any]]] = None,
    value_permutation: Optional[Sequence[int]] = None,
    logit_bias_fn: Optional[Callable[[Sequence[int]], Dict[int, float]]] = None,
    step_callback: Optional[Callable[[Sequence[int]], None]] = None,
    decode_pos_shift: int = 0,
) -> Any:
    from approach2_p58_mongrel_kv import quantize_pages_per_layer, shuffle_kv_values

    if layer_bits_override or token_bits_spans:
        pages = quantize_pages_per_layer(
            pages_raw,
            scope_layers,
            quant_bits,
            layer_bits_override,
            token_bits_spans=token_bits_spans,
        )
    else:
        pages = _quantize_pages(pages_raw, scope_layers, quant_bits)
    if value_permutation is not None:
        pages = shuffle_kv_values(pages, scope_layers, value_permutation)
    controller.set_concat_kv(
        pages,
        scope_layers,
        target_device=device,
        sliding_doc_logit_bias=sliding_doc_logit_bias,
        doc_logit_bias_vec=doc_logit_bias_vec,
    )
    try:
        p_ids = torch.tensor([list(q_ids)], dtype=torch.long, device=device)
        out = greedy_generate_with_mongrel_kv(
            base_model,
            tokenizer,
            p_ids,
            pos_offset=doc_len + int(decode_pos_shift),
            max_new_tokens=max_new_tokens,
            return_details=return_details,
            logit_bias_fn=logit_bias_fn,
            step_callback=step_callback,
        )
    finally:
        controller.set_off()
    if return_details:
        pred, _logits, details = out
        return pred, details
    pred, _logits = out
    return pred


_COMPLETE_MEM_CITE_RE = re.compile(r"\[mem:(\d+)\]")
_COMPLETE_OR_NONE_MEM_CITE_RE = re.compile(r"\[mem:(?:\d+|none)\]")
_WORD_RE = re.compile(r"\w+")
_ATTR_KV_RE = re.compile(r'\b[a-zA-Z_][a-zA-Z0-9_]*=(?:"[^"]*"|[^\s\]]+)')
_DIGITS_RE = re.compile(r"\d+")
_I64_MAX = (1 << 63) - 1
_ASCII_WS = " \t\n\r\x0c"
_ASCII_WS_CHAR_RE = re.compile(r"[ \t\n\r\x0c]")
_ASCII_WS_SPLIT_RE = re.compile(r"[ \t\n\r\x0c]+")
# Exact Rust `char::is_whitespace` (Unicode White_Space; excludes U+001C..U+001F).
_RUST_UNICODE_WS = (
    "\t\n\x0b\x0c\r \x85\xa0\u1680"
    "\u2000\u2001\u2002\u2003\u2004\u2005\u2006\u2007\u2008\u2009\u200a"
    "\u2028\u2029\u202f\u205f\u3000"
)


def _rust_trim(s: str) -> str:
    return s.strip(_RUST_UNICODE_WS)


def _parse_i64_ascii_digits(raw_id: str) -> Optional[int]:
    if not (raw_id and raw_id.isascii() and raw_id.isdigit()):
        return None
    # Strip leading zeros before bounding length so huge digit strings (4,301+ chars)
    # return None (malformed) instead of raising ValueError in Python int().
    stripped = raw_id.lstrip("0") or "0"
    if len(stripped) > 19:
        return None
    val = int(stripped)
    return val if val <= _I64_MAX else None


def _is_canonical_mem_id(raw_id: str) -> bool:
    val = _parse_i64_ascii_digits(raw_id)
    if val is None:
        return False
    return raw_id == "0" or not raw_id.startswith("0")


def _has_rust_attr_kv(attrs: str) -> bool:
    for tok in _ASCII_WS_SPLIT_RE.split(attrs):
        if not tok:
            continue
        if "=" in tok:
            k, v = tok.split("=", 1)
            if k and v and all(ch.isascii() and (ch.isalnum() or ch in "_-") for ch in k):
                return True
    return False


def audit_and_repair_citations_rust_parity(
    text: str,
    retained_hit_ids: Sequence[Any],
) -> Tuple[str, Dict[str, Any]]:
    """Exact Python mirror of Rust `CitationAllowlistTrie::audit_and_repair_citations`.

    - Preserves `[mem:none]` as non-malformed abstention.
    - Rejects mixed/unauthorized comma groups (`[mem:1, 999]`), semicolon groups
      (`[mem:1; 1]`), leading-zero IDs (`[mem:007]`), and unauthorized `[mem:999]`
      **verbatim** while recording exact counts/IDs.
    - Normalizes authorized attribute headers (`[mem:42 repo="1"]` -> `[mem:42]`)
      and expands pure authorized comma groups (`[mem:1, 2]` -> `[mem:1] [mem:2]`).
    """
    allowed_spans = {
        f"[mem:{str(x)}]" for x in retained_hit_ids if x is not None and _is_canonical_mem_id(str(x))
    }
    out_parts: List[str] = []
    valid_citations: List[int] = []
    unauthorized_citations: List[int] = []
    malformed_count = 0
    repaired_groups: List[Dict[str, Any]] = []
    rejected_groups: List[str] = []

    rest = text or ""
    while True:
        pos = rest.find("[mem:")
        if pos < 0:
            out_parts.append(rest)
            break
        out_parts.append(rest[:pos])
        after = rest[pos:]
        close_rel = after.find("]")
        if close_rel < 0:
            malformed_count += 1
            out_parts.append(after)
            break
        span = after[: close_rel + 1]
        inner = after[5:close_rel]
        if inner == "none":
            out_parts.append(span)
        elif inner and inner.isascii() and inner.isdigit():
            cid = _parse_i64_ascii_digits(inner)
            if cid is None:
                malformed_count += 1
            elif span in allowed_spans:
                valid_citations.append(cid)
            else:
                unauthorized_citations.append(cid)
            out_parts.append(span)
        else:
            ws_m = _ASCII_WS_CHAR_RE.search(inner)
            id_s, attrs = (inner[: ws_m.start()], inner[ws_m.end() :]) if ws_m else ("", "")
            # Mirror Rust src/verifier.rs:647: attrs.trim() (Unicode White_Space;
            # preserves U+001C..U+001F), while _has_rust_attr_kv uses split_ascii_whitespace() (line 652).
            attrs_trimmed = _rust_trim(attrs)
            if (
                ws_m is not None
                and id_s
                and id_s.isascii()
                and id_s.isdigit()
                and attrs_trimmed
                and "[mem:" not in attrs_trimmed
                and _has_rust_attr_kv(attrs_trimmed)
            ):
                if len(id_s) > 1 and id_s.startswith("0"):
                    malformed_count += 1
                    rejected_groups.append(span)
                    out_parts.append(span)
                else:
                    cid = _parse_i64_ascii_digits(id_s)
                    if cid is None:
                        malformed_count += 1
                        rejected_groups.append(span)
                        out_parts.append(span)
                    else:
                        canonical = f"[mem:{cid}]"
                        if canonical in allowed_spans:
                            out_parts.append(canonical)
                            valid_citations.append(cid)
                            repaired_groups.append({
                                "original": span,
                                "replacement": canonical,
                                "authorized_ids": [cid],
                            })
                        else:
                            malformed_count += 1
                            rejected_groups.append(span)
                            unauthorized_citations.append(cid)
                            out_parts.append(span)
            elif "," in inner:
                # Mirror Rust src/verifier.rs:690: inner.split(',').map(str::trim) (Unicode White_Space).
                parts = [_rust_trim(p) for p in inner.split(",")]
                parsed_ids = [_parse_i64_ascii_digits(p) for p in parts]
                if len(parts) >= 2 and all(v is not None for v in parsed_ids):
                    ids = [int(v) for v in parsed_ids if v is not None]
                    all_allowed = all(f"[mem:{p}]" in allowed_spans for p in parts)
                    if all_allowed:
                        replacement = " ".join(f"[mem:{cid}]" for cid in ids)
                        out_parts.append(replacement)
                        valid_citations.extend(ids)
                        repaired_groups.append({
                            "original": span,
                            "replacement": replacement,
                            "authorized_ids": ids,
                        })
                    else:
                        malformed_count += 1
                        rejected_groups.append(span)
                        for p, cid in zip(parts, ids):
                            if f"[mem:{p}]" not in allowed_spans:
                                unauthorized_citations.append(cid)
                        out_parts.append(span)
                else:
                    malformed_count += 1
                    out_parts.append(span)
            else:
                malformed_count += 1
                out_parts.append(span)
        rest = after[close_rel + 1 :]

    return "".join(out_parts), {
        "valid_citations": valid_citations,
        "unauthorized_citations": unauthorized_citations,
        "malformed_count": malformed_count,
        "repaired_groups": repaired_groups,
        "rejected_groups": rejected_groups,
    }


def _rewrite_aggressive_single_pass(
    text: str,
    valid_ids: set[str],
    stats: Dict[str, int],
) -> Tuple[str, bool]:
    """Single-pass non-concatenating scanner that never fuses `[me[mem:888]m:999]`."""
    out: List[str] = []
    touched = False
    n = len(text)
    i = 0
    while i < n:
        pos = text.find("[mem:", i)
        if pos < 0:
            out.append(text[i:])
            break
        out.append(text[i:pos])
        close = text.find("]", pos + 5)
        if close < 0:
            # Unclosed tail: replace with space sentinel so surrounding chars cannot fuse.
            stats["truncated_tails_dropped"] += 1
            touched = True
            out.append(" ")
            break
        inner = text[pos + 5 : close]
        span = text[pos : close + 1]
        if "[mem:" in inner:
            # Nested/malformed bracket (e.g. `[mem:10 [mem:20]]`): drop the whole span
            # with a space sentinel so outer chars never concatenate into a new `[mem:...]`.
            out.append(" ")
            stats["attr_headers_dropped"] += 1
            stats["ids_dropped_unauthorized"] += 1
            touched = True
            i = close + 1
            continue
        if inner == "none":
            out.append(span)
            i = close + 1
            continue
        if inner.isdigit():
            if _is_canonical_mem_id(inner) and inner in valid_ids:
                out.append(span)
            else:
                stats["ids_dropped_unauthorized"] += 1
                touched = True
                out.append(" ")
            i = close + 1
            continue
        hdr_m = re.match(r"^([0-9]+)[ \t\n\r\x0c]+(.+)$", inner, flags=re.DOTALL)
        if hdr_m and _ATTR_KV_RE.search(hdr_m.group(2)):
            lead_id = hdr_m.group(1)
            touched = True
            if _is_canonical_mem_id(lead_id) and lead_id in valid_ids:
                stats["attr_headers_normalized"] += 1
                stats["ids_kept"] += 1
                out.append(f"[mem:{lead_id}]")
            else:
                stats["attr_headers_dropped"] += 1
                stats["ids_dropped_unauthorized"] += 1
                out.append(" ")
            i = close + 1
            continue
        cleaned = re.sub(r"\b(?:mem:|and|or)\b", " ", inner, flags=re.IGNORECASE)
        if not re.fullmatch(r"[\d\s,;/|]+", cleaned):
            stats["attr_headers_dropped"] += 1
            touched = True
            out.append(" ")
            i = close + 1
            continue
        raw_ids = _DIGITS_RE.findall(cleaned)
        if not raw_ids:
            stats["truncated_tails_dropped"] += 1
            touched = True
            out.append(" ")
            i = close + 1
            continue
        stats["brackets_expanded"] += 1
        touched = True
        kept: List[str] = []
        seen_local: set[str] = set()
        for cid in raw_ids:
            if _is_canonical_mem_id(cid) and cid in valid_ids:
                if cid not in seen_local:
                    kept.append(f"[mem:{cid}]")
                    seen_local.add(cid)
                    stats["ids_kept"] += 1
            else:
                stats["ids_dropped_unauthorized"] += 1
        out.append(" ".join(kept) if kept else " ")
        i = close + 1
    return "".join(out), touched


def constrain_and_normalize_citations(
    pred: str,
    retained_hit_ids: Sequence[Any],
) -> Tuple[str, Dict[str, int]]:
    """Fail-closed aggressive citation normalizer/stripper (non-concatenating, fixpoint-verified).

    For strict Rust `CitationAllowlistTrie` parity (preserving unauthorized/mixed groups verbatim),
    use `audit_and_repair_citations_rust_parity`.
    """
    valid_ids = {str(x) for x in retained_hit_ids if x is not None and _is_canonical_mem_id(str(x))}
    stats = {
        "brackets_expanded": 0,
        "attr_headers_normalized": 0,
        "attr_headers_dropped": 0,
        "ids_kept": 0,
        "ids_dropped_unauthorized": 0,
        "truncated_tails_dropped": 0,
        "modified": 0,
    }
    cur = pred or ""
    touched_any = False
    for _pass in range(8):
        nxt, touched = _rewrite_aggressive_single_pass(cur, valid_ids, stats)
        if not touched:
            break
        touched_any = True
        if nxt == cur:
            break
        cur = nxt
    if touched_any:
        for _cleanup_pass in range(8):
            cur = re.sub(r"[ \t]{2,}", " ", cur)
            # Never strip whitespace between `[mem` and `:` (prevents `[mem :999]` -> `[mem:999]`).
            cur = re.sub(r"[ \t]+([.,;!?])", r"\1", cur)
            cur = re.sub(r"(?<!\[mem)[ \t]+(:)", r"\1", cur).strip()
            # Fail-closed post-cleanup canonical validation.
            scrubbed, post_touched = _rewrite_aggressive_single_pass(cur, valid_ids, stats)
            if not post_touched:
                break
            cur = scrubbed
        else:
            raise RuntimeError("Citation constraint cleanup failed to reach canonical fixpoint")
        if cur != (pred or "").strip():
            stats["modified"] = 1
    return cur, stats


_VALID_PACK_ORDERS = (
    "forward",
    "boundary_last",
    "u_shape",
    "auto_syntax",
)
_AUTO_SYNTAX_THEOREM_RE = re.compile(
    r"\b(?:theorem|lemma|proof|proposition|corollary|conjecture|definition|equation|axiom|arxiv|paper|section|appendix)\b",
    re.IGNORECASE,
)
_AUTO_SYNTAX_CODE_RE = re.compile(
    r"(?i:\b(?:traceback|stack\s*trace|exception|segfault|panic|commit|diff|patch|pull\s*request|issue|bug|regression|refactor|compile|compiler|linker|pytest|cargo|rustc|git|pr\s*#?\d+|error\s+code|line\s+\d+)\b)"
    r"|(?:[A-Za-z0-9_.-]+/)+[A-Za-z0-9_.-]+"
    r"|\b[A-Za-z0-9_.-]+\.(?:py|rs|ts|tsx|js|jsx|go|c|cc|cpp|h|hpp|java|kt|toml|json|yaml|yml|md|sh|sql)\b"
    r"|`[^`]+`|::|->|\b[A-Za-z_][A-Za-z0-9_]*\(\)"
    r"|\b[a-z0-9]+_[a-z0-9_]+\b"
    r"|\b[a-z]+[A-Z][A-Za-z0-9]*\b"
    r"|\b[A-Z][a-z]+[A-Z][A-Za-z0-9]*\b"
)


def resolve_effective_pack_order(pack_order: str, query: str = "") -> str:
    """Resolve `auto_syntax` using a frozen deterministic query-syntax router.

    Never inspects suite/domain identifiers, gold answers, or corpus metadata:
    theorem/paper prose -> `u_shape`; code/diff/traceback/symbol syntax -> `forward`;
    everything else -> `u_shape`.
    """
    if pack_order != "auto_syntax":
        return pack_order
    q = str(query or "")
    if _AUTO_SYNTAX_THEOREM_RE.search(q):
        return "u_shape"
    if _AUTO_SYNTAX_CODE_RE.search(q):
        return "forward"
    return "u_shape"


def _reorder_packed_hits(
    hits: Sequence[Dict[str, Any]],
    pack_order: str,
) -> List[Dict[str, Any]]:
    """Reorder budget-retained hits after truncation so rank-1 is never head-truncated."""
    items = list(hits)
    if pack_order == "forward" or len(items) <= 1:
        return items
    if pack_order == "boundary_last":
        items.reverse()
        return items
    if pack_order == "u_shape":
        out: List[Dict[str, Any]] = []
        idx = 1
        while idx < len(items):
            out.append(items[idx])
            idx += 2
        odd_idx = len(items) - 2 if (len(items) % 2 == 0) else len(items) - 1
        while odd_idx >= 0:
            out.append(items[odd_idx])
            odd_idx -= 2
        return out
    raise ValueError(
        f"pack_order must be one of {'|'.join(_VALID_PACK_ORDERS)}, got {pack_order!r}"
    )


def _select_top_scored_hit(hits: Sequence[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """Select the highest-scored hit (ties keep earliest position) for the top-1 literal reader."""
    if not hits:
        return None
    best = hits[0]
    best_sc = float(best.get("score", 0.0) or 0.0)
    for h in hits[1:]:
        sc = float(h.get("score", 0.0) or 0.0)
        if sc > best_sc:
            best = h
            best_sc = sc
    return best


def _build_symbol_sidecar_block(
    hits_in_rank_order: Sequence[Dict[str, Any]],
    *,
    max_syms_per_hit: int = 3,
) -> str:
    """Build a compact non-`[mem:ID]` symbol-header index block for retained hits.

    Uses `[sym:{id}]` (never `[mem:{id}]`) so citation allowlists and XML block parsers
    remain untouched. Places exact top-of-chunk symbol paths and leading identifiers in a
    dense block that can be anchored at the document tail (adjacent to `Question:`).
    """
    lines: List[str] = []
    for h in hits_in_rank_order:
        hid = h.get("id")
        if hid is None:
            continue
        sym_path = str(h.get("symbol_path") or h.get("title") or "").strip()
        body = str(h.get("content") or "")
        # Extract leading identifiers from the header/top lines of the hit body first.
        head_slice = "\n".join(body.splitlines()[:12])
        cand_syms: List[str] = []
        seen: set[str] = set()
        raw_head_syms = list(extract_expected_symbols(head_slice)) + re.findall(
            r"\b[A-Z][a-z0-9]+(?:[A-Z][a-zA-Z0-9]*)+\b", head_slice
        )
        for tok in raw_head_syms:
            if len(tok) < 3 or tok in seen:
                continue
            seen.add(tok)
            cand_syms.append(tok)
            if len(cand_syms) >= max_syms_per_hit:
                break
        parts: List[str] = []
        if sym_path:
            parts.append(sym_path[:64])
        if cand_syms:
            parts.append(" ".join(cand_syms))
        if parts:
            lines.append(f"[sym:{hid}] " + " | ".join(parts))
    return "\n".join(lines)


def _pack_evidence_hits_within_budget(
    hits: Sequence[Dict[str, Any]],
    tokenizer: Any,
    *,
    mode: str,
    query: str,
    max_doc_tokens: int,
    use_chat_template: bool,
    pack_order: str = "forward",
    symbol_sidecar: str = "off",
    rank_weighted_compaction: bool = False,
) -> Dict[str, Any]:
    """Pack retrieved hits into `<= max_doc_tokens` without ever breaking XML wrappers.

    When `pack_order != 'forward'`, hits are truncated/compacted in retrieval-rank order first
    and reordered only *after* budget fitting so rank-1 is never dropped or chopped at the tail.
    When `symbol_sidecar` is `'tail'` or `'head'`, a compact `[sym:ID]` header index is
    attached within the same `max_doc_tokens` budget (never containing `[mem:ID]` tags).
    """
    if pack_order not in _VALID_PACK_ORDERS:
        raise ValueError(
            f"pack_order must be one of {'|'.join(_VALID_PACK_ORDERS)}, got {pack_order!r}"
        )
    if symbol_sidecar not in _VALID_SYMBOL_SIDECAR_MODES:
        raise ValueError(
            f"symbol_sidecar must be one of {'|'.join(_VALID_SYMBOL_SIDECAR_MODES)}, got {symbol_sidecar!r}"
        )
    eff_order = resolve_effective_pack_order(pack_order, query)
    orig_ids = [h.get("id") for h in hits]
    if not hits:
        return {
            "doc_txt": "",
            "original_hit_ids": orig_ids,
            "retained_hit_ids": [],
            "retained_hits": [],
            "retained_hits_rank_order": [],
            "original_doc_tokens": 0,
            "retained_doc_tokens": 0,
            "was_truncated": False,
            "effective_pack_order": eff_order,
            "symbol_sidecar": symbol_sidecar,
        }

    def _tok_len(txt: str) -> int:
        return len(tokenizer(txt, add_special_tokens=False).input_ids)

    def _attach_sidecar(doc_body: str, rank_hits: Sequence[Dict[str, Any]]) -> str:
        if symbol_sidecar == "off" or not doc_body:
            return doc_body
        sc_txt = _build_symbol_sidecar_block(rank_hits)
        if not sc_txt:
            return doc_body
        if symbol_sidecar == "tail":
            if use_chat_template and doc_body.rstrip().endswith("</mem_result>"):
                idx_close = doc_body.rfind("</mem_result>")
                return f"{doc_body[:idx_close].rstrip()}\n{sc_txt}\n{doc_body[idx_close:]}"
            return f"{doc_body}\n{sc_txt}"
        return f"{sc_txt}\n{doc_body}"

    query_syms = sorted(extract_expected_symbols(query or ""))

    def _fmt(
        items: Sequence[Dict[str, Any]],
        compact_words: int = 0,
        rank_items: Optional[Sequence[Dict[str, Any]]] = None,
        compact_per_item: Optional[Sequence[int]] = None,
    ) -> str:
        if use_chat_template:
            base_doc = format_mem_result(
                items,
                mode=mode,
                query=query,
                symbols=query_syms if rank_weighted_compaction else (),
                compact_tokens=compact_words,
                compact_tokens_per_item=compact_per_item,
                preserve_diff_header=bool(rank_weighted_compaction),
                low_confidence=False,
            )
        else:
            parts = []
            for ii, h in enumerate(items):
                body = str(h.get("content") or "").strip()
                cw = (
                    int(compact_per_item[ii])
                    if (compact_per_item is not None and ii < len(compact_per_item))
                    else int(compact_words)
                )
                if cw > 0:
                    words = body.split()
                    if len(words) > cw:
                        body = " ".join(words[:cw]) + " ..."
                parts.append(f"[mem:{h['id']}] {body}")
            base_doc = "\n\n".join(parts)
        return _attach_sidecar(base_doc, rank_items if rank_items is not None else items)

    full_doc = _fmt(hits, compact_words=0, rank_items=hits)
    orig_toks = _tok_len(full_doc)
    if max_doc_tokens <= 0 or orig_toks <= max_doc_tokens:
        ordered_hits = _reorder_packed_hits(hits, eff_order)
        ordered_doc = full_doc if eff_order == "forward" else _fmt(ordered_hits, compact_words=0, rank_items=hits)
        ordered_toks = _tok_len(ordered_doc) if eff_order != "forward" else orig_toks
        if max_doc_tokens <= 0 or ordered_toks <= max_doc_tokens:
            return {
                "doc_txt": ordered_doc,
                "original_hit_ids": orig_ids,
                "retained_hit_ids": [h.get("id") for h in ordered_hits],
                "retained_hits": list(ordered_hits),
                "retained_hits_rank_order": list(hits),
                "original_doc_tokens": orig_toks,
                "retained_doc_tokens": ordered_toks,
                "was_truncated": False,
                "effective_pack_order": eff_order,
                "symbol_sidecar": symbol_sidecar,
            }

    best_doc = ""
    best_kept: List[Dict[str, Any]] = []
    best_kept_rank_order: List[Dict[str, Any]] = []
    best_toks = orig_toks
    for k_keep in range(len(hits), 0, -1):
        cand_hits = list(hits[:k_keep])
        ordered_cand = _reorder_packed_hits(cand_hits, eff_order) if eff_order != "forward" else cand_hits
        found_for_k: Optional[Tuple[int, str, int]] = None
        if rank_weighted_compaction and len(cand_hits) >= 3:
            # Keep top-2 ranked hits uncompacted (up to 450 words) while compacting ranks 2..k-1 first.
            top2_ids = {h.get("id") for h in cand_hits[:2]}
            lo_r, hi_r = 16, max(16, int(max_doc_tokens))
            while lo_r <= hi_r:
                mid_r = (lo_r + hi_r) // 2
                per_item = [450 if h.get("id") in top2_ids else mid_r for h in ordered_cand]
                cand_doc = _fmt(ordered_cand, compact_words=0, rank_items=cand_hits, compact_per_item=per_item)
                cand_toks = _tok_len(cand_doc)
                if cand_toks <= max_doc_tokens:
                    found_for_k = (mid_r, cand_doc, cand_toks)
                    lo_r = mid_r + 1
                else:
                    hi_r = mid_r - 1
        if found_for_k is None:
            lo, hi = 1, max(16, int(max_doc_tokens))
            while lo <= hi:
                mid = (lo + hi) // 2
                cand_doc = _fmt(ordered_cand, compact_words=mid, rank_items=cand_hits)
                cand_toks = _tok_len(cand_doc)
                if cand_toks <= max_doc_tokens:
                    found_for_k = (mid, cand_doc, cand_toks)
                    lo = mid + 1
                else:
                    hi = mid - 1
        if found_for_k is not None:
            _best_mid, best_doc, best_toks = found_for_k
            best_kept = list(ordered_cand)
            best_kept_rank_order = cand_hits
            break

    if not best_doc:
        # Even a single 1-word compacted item exceeded the budget; fail closed to empty evidence
        # so the declared `max_doc_tokens` ceiling is never silently violated and callers do not
        # capture KV or apply decode RoPE shifts on an empty `<mem_result></mem_result>` envelope.
        return {
            "doc_txt": "",
            "original_hit_ids": orig_ids,
            "retained_hit_ids": [],
            "retained_hits": [],
            "retained_hits_rank_order": [],
            "original_doc_tokens": orig_toks,
            "retained_doc_tokens": 0,
            "was_truncated": True,
            "budget_exceeded": True,
            "effective_pack_order": eff_order,
        }

    assert best_toks <= max_doc_tokens, (
        f"Packed evidence exceeded max_doc_tokens: {best_toks} > {max_doc_tokens}"
    )
    if use_chat_template:
        assert best_doc.rstrip().endswith("</mem_result>"), "Packed evidence must close </mem_result>"
        for h in best_kept:
            assert f"[/mem:{h.get('id', '')}]" in best_doc, f"Missing closing marker for hit {h.get('id')}"
    return {
        "doc_txt": best_doc,
        "original_hit_ids": orig_ids,
        "retained_hit_ids": [h.get("id") for h in best_kept],
        "retained_hits": list(best_kept),
        "retained_hits_rank_order": list(best_kept_rank_order),
        "original_doc_tokens": orig_toks,
        "retained_doc_tokens": best_toks,
        "was_truncated": True,
        "budget_exceeded": False,
        "effective_pack_order": eff_order,
    }


def compute_prediction_diagnostics(
    pred: str,
    retained_hit_ids: Sequence[Any],
    gen_details: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Compute grounding, citation-integrity, repetition, and EOS termination diagnostics."""
    valid_ids = {str(x) for x in retained_hit_ids if x is not None}
    mem_cite_count = pred.count("[mem:")
    complete_matches = list(_COMPLETE_MEM_CITE_RE.finditer(pred))
    complete_ids = [m.group(1) for m in complete_matches]
    id_counts = Counter(complete_ids)
    repeated_citation = any(cnt >= 3 for cnt in id_counts.values())
    invalid_citation = any(cid not in valid_ids for cid in complete_ids)
    # Any `[mem:` occurrence not matched by `[mem:<digits>]` or valid abstention `[mem:none]` is malformed.
    well_formed_count = len(_COMPLETE_OR_NONE_MEM_CITE_RE.findall(pred))
    malformed_citation = mem_cite_count > well_formed_count
    words = [w.lower() for w in _WORD_RE.findall(pred)]
    low_diversity = len(pred) > 100 and len(words) > 0 and (len(set(words)) / len(words)) < 0.55
    gd = gen_details or {}
    return {
        "has_garbage_gt": ">>>>" in pred,
        "mem_cite_count": mem_cite_count,
        "complete_cite_count": len(complete_matches),
        "repeated_citation": repeated_citation,
        "invalid_citation": invalid_citation,
        "malformed_citation": malformed_citation,
        "low_diversity": low_diversity,
        "generated_token_count": gd.get("generated_token_count"),
        "stop_reason": gd.get("stop_reason"),
        "stop_token_id": gd.get("stop_token_id"),
        "max_tokens_reached": bool(gd.get("max_tokens_reached", False)),
    }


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

    same_fb = int(same_metrics.get("channel_counts", {}).get("mongrel_kv_fallback", 0))
    ood_fb = int(ood_metrics.get("channel_counts", {}).get("mongrel_kv_fallback", 0)) if ood_metrics is not None else 0
    fb_exercised = (same_fb + ood_fb) > 0
    passed_p57 = all(checks.values())
    return {
        "arm": same_metrics.get("arm"),
        "checks": checks,
        "passed_p57": passed_p57,
        "synthesis_validation_passed": passed_p57 and fb_exercised,
        "fallback_coverage": {
            "same_fallback_calls": same_fb,
            "ood_fallback_calls": ood_fb,
            "dual_channel_fallback_exercised": fb_exercised,
        },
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
    answer_only = _strip_all_control_spans_for_answer(pred)
    should_abs = bool(gold.get("abstain", False))
    pred_abs = bool(detect_abstention(answer_only))
    exp_ans = str(gold.get("expected_answer") or "")
    explicit_syms = gold.get("expected_symbols")
    exp_syms = set(explicit_syms) if explicit_syms else (extract_expected_symbols(exp_ans) if exp_ans else set())
    abstain_tp = int(should_abs and pred_abs)
    abstain_fp = int((not should_abs) and pred_abs)
    abstain_fn = int(should_abs and (not pred_abs))
    abstain_tn = int((not should_abs) and (not pred_abs))
    ans_f1 = compute_answer_token_f1(answer_only, exp_ans) if exp_ans else None
    sym_recall: Optional[float] = None
    sym_precision: Optional[float] = None
    sym_f1: Optional[float] = None
    if exp_syms:
        sym_recall, sym_precision, sym_f1 = compute_exact_symbol_metrics(exp_syms, answer_only)
    if should_abs:
        return {
            "domain": str(gold.get("domain", "unknown")),
            "abstain": True,
            "abstain_correct": float(pred_abs),
            "abstain_recall": float(pred_abs),
            "abstain_tp": abstain_tp,
            "abstain_fp": abstain_fp,
            "abstain_fn": abstain_fn,
            "abstain_tn": abstain_tn,
            "sym_recall": sym_recall,
            "sym_precision": sym_precision,
            "sym_f1": sym_f1,
            "ans_f1": ans_f1,
        }
    return {
        "domain": str(gold.get("domain", "unknown")),
        "abstain": False,
        "abstain_correct": float(not pred_abs),
        "abstain_recall": None,
        "abstain_tp": abstain_tp,
        "abstain_fp": abstain_fp,
        "abstain_fn": abstain_fn,
        "abstain_tn": abstain_tn,
        "sym_recall": sym_recall,
        "sym_precision": sym_precision,
        "sym_f1": sym_f1,
        "ans_f1": ans_f1,
    }


def _summarize_locked_scores(
    arm_name: str,
    rows: Sequence[Dict[str, Any]],
    lats: Sequence[float],
    diagnostics: Optional[Sequence[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    def _mean(vals: Sequence[Optional[float]]) -> Optional[float]:
        xs = [float(v) for v in vals if v is not None]
        return round(sum(xs) / len(xs), 4) if xs else None

    by_dom: Dict[str, List[Dict[str, Any]]] = {}
    for s in rows:
        by_dom.setdefault(s["domain"], []).append(s)

    n_q = len(rows)
    n_sym = sum(1 for s in rows if s["sym_f1"] is not None)
    n_ans = sum(1 for s in rows if s["ans_f1"] is not None)
    n_gold_abs = sum(1 for s in rows if s.get("abstain"))
    ab_fp = sum(int(s.get("abstain_fp", 0)) for s in rows)
    ab_tn = sum(int(s.get("abstain_tn", 0)) for s in rows)
    n_answerable = ab_fp + ab_tn

    summary: Dict[str, Any] = {
        "arm": arm_name,
        "n_queries": n_q,
        "n_sym": n_sym,
        "n_ans": n_ans,
        "n_symbol_scored": n_sym,
        "n_answer_scored": n_ans,
        "n_gold_abstain": n_gold_abs,
        "exact_symbol_recall": _mean([s["sym_recall"] for s in rows]),
        "exact_symbol_precision": _mean([s["sym_precision"] for s in rows]),
        "exact_symbol_f1": _mean([s["sym_f1"] for s in rows]),
        "answer_token_f1": _mean([s["ans_f1"] for s in rows]),
        "abstention_accuracy": _mean([s["abstain_correct"] for s in rows]),
        "abstention_recall": _mean([s["abstain_recall"] for s in rows]),
        "abstain_tp": sum(int(s.get("abstain_tp", 0)) for s in rows),
        "abstain_fp": ab_fp,
        "abstain_fn": sum(int(s.get("abstain_fn", 0)) for s in rows),
        "abstain_tn": ab_tn,
        "abstain_false_positive_rate": round(ab_fp / max(1, n_answerable), 4),
        "mean_latency_ms": round(sum(lats) / max(1, len(lats)), 2),
        "by_domain": {
            d: {
                "n": len(vs),
                "n_sym": sum(1 for v in vs if v["sym_f1"] is not None),
                "n_ans": sum(1 for v in vs if v["ans_f1"] is not None),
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
    if diagnostics is not None and len(diagnostics) > 0:
        n_d = len(diagnostics)
        stop_counts = Counter(str(d.get("stop_reason") or "unknown") for d in diagnostics)
        summary["repeated_citation_rate"] = round(sum(1 for d in diagnostics if d.get("repeated_citation")) / n_d, 4)
        summary["invalid_citation_rate"] = round(sum(1 for d in diagnostics if d.get("invalid_citation")) / n_d, 4)
        summary["malformed_citation_rate"] = round(sum(1 for d in diagnostics if d.get("malformed_citation")) / n_d, 4)
        summary["low_diversity_rate"] = round(sum(1 for d in diagnostics if d.get("low_diversity")) / n_d, 4)
        summary["garbage_gt_rate"] = round(sum(1 for d in diagnostics if d.get("has_garbage_gt")) / n_d, 4)
        summary["generation_cap_rate"] = round(sum(1 for d in diagnostics if d.get("max_tokens_reached")) / n_d, 4)
        summary["stop_reason_counts"] = dict(stop_counts)
    return summary


def _hf_greedy_generate_oracle(
    base_model: Any,
    tokenizer: Any,
    prompt_ids: torch.Tensor,
    *,
    max_new_tokens: int,
) -> Tuple[str, Dict[str, Any]]:
    """Run native HuggingFace `model.generate` under identical token IDs for parity checking."""
    stop_ids = sorted(resolve_eos_token_ids(base_model, tokenizer))
    gen_kwargs: Dict[str, Any] = {
        "max_new_tokens": int(max_new_tokens),
        "do_sample": False,
        "pad_token_id": tokenizer.eos_token_id,
    }
    # Note: HF `repetition_penalty` also penalizes prompt tokens, so the parity oracle intentionally
    # stays unpenalized; parity is only meaningful when --suite2-repetition-penalty is 1.0.
    if stop_ids:
        gen_kwargs["eos_token_id"] = stop_ids if len(stop_ids) > 1 else stop_ids[0]
    with torch.no_grad():
        out = base_model.generate(input_ids=prompt_ids, **gen_kwargs)
    new_ids = out[0, prompt_ids.shape[1] :].detach().cpu().tolist()
    stop_reason = "max_new_tokens" if len(new_ids) >= max_new_tokens else "eos"
    stop_tok: Optional[int] = None
    trimmed: List[int] = []
    stop_set = set(stop_ids)
    for tid in new_ids:
        if int(tid) in stop_set:
            stop_reason = "eos"
            stop_tok = int(tid)
            break
        trimmed.append(int(tid))
    raw_text = tokenizer.decode(trimmed, skip_special_tokens=False)
    text = tokenizer.decode(trimmed, skip_special_tokens=True).strip()
    return text, {
        "generated_token_count": len(trimmed),
        "stop_reason": stop_reason,
        "stop_token_id": stop_tok,
        "max_tokens_reached": stop_reason == "max_new_tokens",
        "raw_token_ids": trimmed,
        "raw_text": raw_text,
    }


def _estimate_manifest_tokens(text: str, tokenizer: Any = None) -> int:
    if not text:
        return 0
    if tokenizer is not None:
        return len(tokenizer(text, add_special_tokens=False)["input_ids"])
    # Conservative fallback matching Rust word/punct approximation when no tokenizer is passed.
    return len(re.findall(r"[A-Za-z0-9_]+|[^\sA-Za-z0-9_]", text))


def _extract_manifest_symbols(text: str) -> List[str]:
    """Extract deterministic code identifiers, paths, flags, and numeric literals."""
    pat = re.compile(
        r"(?:[A-Za-z_][A-Za-z0-9_]*(?:::[A-Za-z_][A-Za-z0-9_]*)+)"
        r"|(?:[A-Za-z0-9_.-]+/[A-Za-z0-9_./:-]+)"
        r"|(?:--[A-Za-z0-9][A-Za-z0-9_-]*)"
        r"|(?:\b[A-Za-z_][A-Za-z0-9_]*_[A-Za-z0-9_]+\b)"
        r"|(?:\b[A-Za-z]+[A-Z][A-Za-z0-9]*\b)"
        r"|(?:\b[0-9]+(?:\.[0-9]+)?\b)"
    )
    out: List[str] = []
    for m in pat.finditer(text or ""):
        tok = m.group(0).strip()
        if not tok or len(tok) > 64:
            continue
        if any(c in tok for c in ("<", ">", "|", "[", "]", "\n", "\r")):
            continue
        if any(ord(c) < 32 for c in tok):
            continue
        out.append(tok)
    return out


def _render_micro_manifest_xml(entries: Sequence[Tuple[str, Sequence[str]]]) -> str:
    if not entries:
        return ""
    parts = [
        f"[mem:{mid}] {' '.join(syms)}" if syms else f"[mem:{mid}]"
        for mid, syms in entries
    ]
    return f'<mem_literals count="{len(entries)}">' + " | ".join(parts) + "</mem_literals>"


def build_micro_literal_manifest(
    query: str,
    hits: Sequence[Dict[str, Any]],
    max_tokens: int,
    tokenizer: Any = None,
) -> Dict[str, Any]:
    """Mirror Rust `src/evidence_compress.rs::build_micro_literal_manifest` for Idea #1 ablations."""
    src_ids = [str(h.get("id", h.get("memory_id", ""))) for h in hits if h.get("id", h.get("memory_id")) is not None]
    if not hits or max_tokens <= 0:
        return {
            "entries": [],
            "text": "",
            "estimated_tokens": 0,
            "max_tokens": int(max_tokens),
            "source_memory_ids": src_ids,
            "truncated": bool(hits),
        }

    q_low = (query or "").lower()
    q_syms = {s.lower() for s in _extract_manifest_symbols(query)}
    q_words = [w for w in re.split(r"[^a-z0-9_]+", q_low) if len(w) >= 3]

    ranked: List[Tuple[int, int, str, List[str]]] = []
    for orig_idx, h in enumerate(hits):
        mid = str(h.get("id", h.get("memory_id", ""))).strip()
        if not mid or any(c in mid for c in ("<", ">", "|", "[", "]", " ")):
            continue
        content = str(h.get("content") or "")
        seen_local: set[str] = set()
        scored: List[Tuple[int, int, str]] = []
        for sym in _extract_manifest_symbols(content):
            if sym in seen_local:
                continue
            seen_local.add(sym)
            sl = sym.lower()
            if sl in q_syms:
                rk = 3
            elif any(w in sl for w in q_words):
                rk = 2
            elif any(ch in sym for ch in ("_", "::", "/", ".")) or any(ch.isdigit() for ch in sym):
                rk = 1
            else:
                rk = 0
            scored.append((rk, len(sym), sym))
        scored.sort(key=lambda t: (-t[0], t[1], t[2]))
        hit_score = sum(t[0] for t in scored if t[0] >= 2)
        ranked.append((hit_score, orig_idx, mid, [t[2] for t in scored]))
    ranked.sort(key=lambda t: (-t[0], t[1]))

    entries: List[Tuple[str, List[str]]] = []
    seen_ids: set[str] = set()
    global_seen_syms: set[str] = set()
    truncated = False
    for _, _, mid, syms in ranked:
        if mid in seen_ids:
            continue
        seen_ids.add(mid)
        hdr_cand = list(entries) + [(mid, [])]
        if _estimate_manifest_tokens(_render_micro_manifest_xml(hdr_cand), tokenizer) > max_tokens:
            truncated = True
            break
        entries.append((mid, []))
        added = 0
        for sym in syms:
            if added >= 4:
                truncated = True
                break
            if sym in global_seen_syms:
                continue
            global_seen_syms.add(sym)
            entries[-1][1].append(sym)
            if _estimate_manifest_tokens(_render_micro_manifest_xml(entries), tokenizer) > max_tokens:
                entries[-1][1].pop()
                global_seen_syms.remove(sym)
                truncated = True
                break
            added += 1

    text = _render_micro_manifest_xml(entries)
    return {
        "entries": [{"memory_id": m, "symbols": s} for m, s in entries],
        "text": text,
        "estimated_tokens": _estimate_manifest_tokens(text, tokenizer),
        "max_tokens": int(max_tokens),
        "source_memory_ids": src_ids,
        "truncated": truncated,
    }


def _parse_positive_int_list(raw: str) -> List[int]:
    out: List[int] = []
    for part in str(raw or "").split(","):
        tok = part.strip()
        if not tok:
            continue
        val = int(tok)
        if val <= 0:
            raise ValueError(f"Expected positive integer token budget, got {val}")
        if val not in out:
            out.append(val)
    return out


def load_rust_retrieval_manifest(
    manifest_path: Path,
    locked_rows: Sequence[Dict[str, Any]],
) -> Tuple[List[Dict[str, Any]], str, str]:
    """Load and validate a Rust-exported JSONL retrieval manifest fail-closed.

    Returns `(aligned_entries, manifest_sha256, rust_retriever_mode)` where
    `aligned_entries[i]` matches `locked_rows[i]`.
    """
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Rust retrieval manifest not found: {manifest_path}")
    raw_bytes = manifest_path.read_bytes()
    manifest_sha = hashlib.sha256(raw_bytes).hexdigest()
    by_qid: Dict[str, Dict[str, Any]] = {}
    rows_list: List[Dict[str, Any]] = []
    modes: set[str] = set()
    for line_no, raw_line in enumerate(raw_bytes.decode("utf-8").splitlines(), start=1):
        line = raw_line.strip()
        if not line:
            continue
        obj = json.loads(line)
        if not isinstance(obj, dict):
            raise ValueError(f"Invalid manifest row at line {line_no}: expected JSON object")
        if "hits" not in obj or not isinstance(obj["hits"], list):
            raise ValueError(f"Invalid manifest row at line {line_no}: missing 'hits' list")
        mode_val = str(obj.get("rust_retriever_mode") or "rust_manifest")
        modes.add(mode_val)
        rows_list.append(obj)
        if "query_id" in obj and obj["query_id"] is not None:
            qid_key = str(obj["query_id"])
            if qid_key in by_qid:
                raise ValueError(f"Duplicate query_id={qid_key!r} in retrieval manifest at line {line_no}")
            by_qid[qid_key] = obj

    aligned: List[Dict[str, Any]] = []
    for idx, gold in enumerate(locked_rows):
        entry: Optional[Dict[str, Any]] = None
        if gold.get("query_id") is not None:
            entry = by_qid.get(str(gold["query_id"]))
        elif gold.get("id") is not None:
            entry = by_qid.get(str(gold["id"]))
        if entry is None and len(rows_list) == len(locked_rows) and gold.get("query_id") is None:
            entry = rows_list[idx]
        if entry is None:
            raise ValueError(
                f"Retrieval manifest {manifest_path} missing entry for locked row idx={idx} "
                f"(query_id={gold.get('query_id')!r}, id={gold.get('id')!r})"
            )
        aligned.append(entry)
    eff_mode = next(iter(modes)) if len(modes) == 1 else "mixed:" + ",".join(sorted(modes))
    return aligned, manifest_sha, eff_mode


def _slice_doc_windows_for_reader(
    doc_text: str,
    tokenizer: Any,
    *,
    doc_tenant: int = 0,
    doc_status: str = "active",
    max_window_tokens: int = 208,
    stride: int = 128,
) -> List[str]:
    """Slice `doc_text` into overlapping body windows whose `[meta ...]`-wrapped form fits `<= max_window_tokens`.

    When `stride <= 0`, returns `[doc_text]` unchanged (legacy single-window mode).
    """
    if not doc_text or int(stride) <= 0:
        return [doc_text]
    meta_prefix = f"[meta tenant={int(doc_tenant)} status={str(doc_status)}]\n"
    meta_enc = tokenizer(meta_prefix, add_special_tokens=False)
    meta_len = len(meta_enc["input_ids"] if isinstance(meta_enc, dict) else meta_enc.input_ids)
    body_cap = max(32, int(max_window_tokens) - meta_len)
    eff_stride = max(1, min(int(stride), body_cap))

    try:
        enc = tokenizer(doc_text, add_special_tokens=False, return_offsets_mapping=True)
    except TypeError:
        enc = tokenizer(doc_text, add_special_tokens=False)
    tok_ids = list(enc["input_ids"] if isinstance(enc, dict) else enc.input_ids)
    offs = list(enc.get("offset_mapping", []) if isinstance(enc, dict) else getattr(enc, "offset_mapping", []))
    if len(tok_ids) <= body_cap:
        return [doc_text]

    windows: List[str] = []
    start = 0
    n_tok = len(tok_ids)
    while start < n_tok:
        end = min(n_tok, start + body_cap)
        if offs and len(offs) >= end:
            c0 = int(offs[start][0])
            c1 = int(offs[end - 1][1])
            seg = doc_text[c0:c1]
        else:
            seg = str(tokenizer.decode(tok_ids[start:end], skip_special_tokens=False))
        if seg:
            windows.append(seg)
        if end >= n_tok:
            break
        start += eff_stride
    return windows or [doc_text]


def run_front_gate_windowed_multihit(
    *,
    question: str,
    req_tenant: int,
    hits: Sequence[Dict[str, Any]],
    tokenizer: Any,
    base_model: Any,
    embed_layer: Any,
    emulator: Any,
    reader: Any,
    device: Any,
    max_span_len: int = 20,
    abstain_threshold: float = 0.50,
    min_literal_span_prob: float = 0.50,
    window_stride: int = 0,
    max_hits: int = 1,
    tok_ident_cache: Optional[Dict[int, bool]] = None,
    tok_norm_cache: Optional[Dict[int, str]] = None,
    single_gate_fn: Optional[Any] = None,
) -> Dict[str, Any]:
    """Run P5.3c + v6.2 front-gate across `<= max_hits` authorized hits with optional `<=208`-tok sliding windows.

    Picks the highest `best_span_prob` window where `gate_authorized and literal_confident and literal_span`
    and `best_span_prob >= min_literal_span_prob`. If none fires, returns `literal_confident=False` so
    the caller falls back cleanly to `MongrelKV` (never falsely abstaining on a multi-hit/windowed scan).
    """
    gate_fn = single_gate_fn if single_gate_fn is not None else run_front_gate_single
    cap_hits = max(1, int(max_hits))
    total_ms = 0.0
    windows_evaluated = 0
    best_win: Optional[Dict[str, Any]] = None
    best_prob = -1.0
    max_seen_prob = 0.0
    best_hit_idx: Optional[int] = None
    best_win_idx: Optional[int] = None

    for h_idx, hit in enumerate(list(hits)[:cap_hits]):
        h_content = str(hit.get("content") or "")
        raw_tenant = hit.get("tenant_id", hit.get("tenant"))
        raw_state = hit.get("state")
        if raw_state is None:
            raw_state = hit.get("status")
        if raw_tenant is None or raw_state is None or str(raw_state).strip() == "":
            return {
                "gate_authorized": False,
                "literal_confident": False,
                "literal_span": "",
                "null_prob": 1.0,
                "best_span_prob": max_seen_prob,
                "best_span_margin": 0.0,
                "reader_input_tokens": 0,
                "reader_truncated": False,
                "selected_span_start": -1,
                "selected_span_end": -1,
                "gate_latency_ms": total_ms,
                "windows_evaluated": windows_evaluated,
                "selected_hit_idx": None,
                "selected_window_idx": None,
            }
        try:
            h_tenant = int(raw_tenant)
        except (TypeError, ValueError):
            return {
                "gate_authorized": False,
                "literal_confident": False,
                "literal_span": "",
                "null_prob": 1.0,
                "best_span_prob": max_seen_prob,
                "best_span_margin": 0.0,
                "reader_input_tokens": 0,
                "reader_truncated": False,
                "selected_span_start": -1,
                "selected_span_end": -1,
                "gate_latency_ms": total_ms,
                "windows_evaluated": windows_evaluated,
                "selected_hit_idx": None,
                "selected_window_idx": None,
            }
        h_status = str(raw_state).strip()
        win_texts = _slice_doc_windows_for_reader(
            h_content,
            tokenizer,
            doc_tenant=h_tenant,
            doc_status=h_status,
            max_window_tokens=208,
            stride=int(window_stride),
        )
        for w_idx, w_txt in enumerate(win_texts):
            res = gate_fn(
                question=question,
                req_tenant=req_tenant,
                doc_text=w_txt,
                doc_tenant=h_tenant,
                doc_status=h_status,
                tokenizer=tokenizer,
                base_model=base_model,
                embed_layer=embed_layer,
                emulator=emulator,
                reader=reader,
                device=device,
                max_span_len=max_span_len,
                abstain_threshold=abstain_threshold,
                tok_ident_cache=tok_ident_cache,
                tok_norm_cache=tok_norm_cache,
            )
            windows_evaluated += 1
            total_ms += float(res.get("gate_latency_ms", 0.0) or 0.0)
            p_span = float(res.get("best_span_prob", 0.0) or 0.0)
            if p_span > max_seen_prob:
                max_seen_prob = p_span
            if (
                not bool(res.get("reader_truncated", False))
                and bool(res.get("gate_authorized", False))
                and bool(res.get("literal_confident", False))
                and bool(res.get("literal_span"))
                and p_span >= float(min_literal_span_prob)
                and p_span > best_prob
            ):
                best_prob = p_span
                best_win = dict(res)
                best_hit_idx = h_idx
                best_win_idx = w_idx

    if best_win is not None:
        best_win["gate_latency_ms"] = total_ms
        best_win["windows_evaluated"] = windows_evaluated
        best_win["selected_hit_idx"] = best_hit_idx
        best_win["selected_window_idx"] = best_win_idx
        return best_win

    return {
        "gate_authorized": False,
        "literal_confident": False,
        "literal_span": "",
        "null_prob": 1.0,
        "best_span_prob": max_seen_prob,
        "best_span_margin": 0.0,
        "reader_input_tokens": 0,
        "reader_truncated": False,
        "selected_span_start": -1,
        "selected_span_end": -1,
        "gate_latency_ms": total_ms,
        "windows_evaluated": windows_evaluated,
        "selected_hit_idx": None,
        "selected_window_idx": None,
    }


def _decide_suite2_dual_channel_route(
    *,
    all_hits_authorized: bool,
    top1_doc_tokens: int,
    literal_max_doc_tokens: int,
    num_retained_hits: int,
    g_res: Optional[Dict[str, Any]],
    min_literal_span_prob: float,
) -> Tuple[str, str, str]:
    """Decide Suite 2 dual-channel action `(action, channel, routing_reason)`.

    Actions: `"abstain"`, `"literal"`, `"mongrel_kv"`.
    Invariants:
    - Any unauthorized retained hit (`all_hits_authorized=False`) ALWAYS fails closed (`abstain`).
    - When `top1_doc_tokens > literal_max_doc_tokens` (default `208`, matching `run_front_gate_single`'s
      `max_length=208` window) or `g_res["reader_truncated"]` is True on an authorized context,
      fall back cleanly to `MongrelKV` instead of falsely abstaining on a truncated doc.
    - When `g_res["gate_authorized"]` is False on an untrimmed authorized context:
      * Single-hit (`num_retained_hits <= 1`): fail closed (`reader_rejected_abstain`, Codex R8 P1-05).
      * Multi-hit (`num_retained_hits > 1`): the front-gate reader only inspected hit #1 while gold
        evidence may reside in authorized hits `#2..#8`, so fall back cleanly to `MongrelKV`.
    """
    if not all_hits_authorized:
        return "abstain", "auth_rejected_abstain", "deterministic_auth_rejected"
    if literal_max_doc_tokens > 0 and top1_doc_tokens > literal_max_doc_tokens:
        return (
            "mongrel_kv",
            "mongrel_kv_experimental_long_ctx_fallback",
            "doc_exceeds_literal_budget_reader_bypass_fallback",
        )
    if g_res is None:
        return "mongrel_kv", "mongrel_kv_fallback", "no_front_gate_result_fallback"
    if bool(g_res.get("reader_truncated", False)):
        return "mongrel_kv", "mongrel_kv_reader_truncated_fallback", "reader_truncated_fallback_mongrel_kv"
    if not bool(g_res.get("gate_authorized", False)):
        if int(num_retained_hits) > 1:
            return (
                "mongrel_kv",
                "mongrel_kv_multihit_reader_fallback",
                "multihit_top1_reader_no_span_fallback_mongrel_kv",
            )
        return "abstain", "reader_rejected_abstain", "front_gate_reader_rejected"
    if (
        bool(g_res.get("literal_confident", False))
        and bool(g_res.get("literal_span"))
        and float(g_res.get("best_span_prob", 0.0)) >= float(min_literal_span_prob)
    ):
        return "literal", "literal_span", "confident_literal_span"
    return "mongrel_kv", "mongrel_kv_fallback", "no_confident_literal_fallback"


def _parse_max_new_tokens_by_domain(specs: Optional[Sequence[str]]) -> Dict[str, int]:
    """Parse repeatable or comma-separated `DOMAIN=N` overrides for Suite 2 per-domain generation caps."""
    out: Dict[str, int] = {}
    for raw in specs or ():
        for part in str(raw or "").split(","):
            tok = part.strip()
            if not tok:
                continue
            if "=" not in tok:
                raise ValueError(f"Invalid --max-new-tokens-by-domain entry {tok!r}; expected DOMAIN=N")
            dom, val_s = tok.split("=", 1)
            dom = dom.strip()
            if not dom:
                raise ValueError(f"Empty domain in --max-new-tokens-by-domain entry {tok!r}")
            try:
                val = int(val_s.strip())
            except ValueError as exc:
                raise ValueError(f"Non-integer token cap in --max-new-tokens-by-domain entry {tok!r}") from exc
            if val <= 0:
                raise ValueError(f"Token cap must be > 0 in --max-new-tokens-by-domain entry {tok!r}")
            out[dom] = val
    return out


def _sha256_path_if_exists(p: Optional[Path]) -> Optional[str]:
    """SHA-256 of `p`, or `None` when `p` is absent (manifest-only runs pass `corpus_path=None`)."""
    if p is None or not Path(p).is_file():
        return None
    h = hashlib.sha256()
    with Path(p).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _run_locked_120_suite(
    *,
    locked_rows: Sequence[Dict[str, Any]],
    corpus_path: Optional[Path] = None,
    corpus_emb_path: Optional[Path] = None,
    retriever_dir: Optional[Path] = None,
    retrieval_manifest_path: Optional[Path] = None,
    base_model: Any,
    controller: MongrelKvController,
    tokenizer: Any,
    device: torch.device,
    scope_layers: Sequence[int],
    scope_name: str = "top_17_23",
    suite2_scopes: Optional[Sequence[str]] = None,
    include_hf_oracle: bool = False,
    top_k: int = 3,
    max_doc_tokens: int = 512,
    max_new_tokens: int = 96,
    use_chat_template: bool = False,
    trace_out_dir: Optional[Path] = None,
    embed_layer: Optional[torch.nn.Module] = None,
    emulator: Optional[PocketEmulator384] = None,
    reader: Optional[CrossAttnSpanReader] = None,
    max_span_len: int = 20,
    abstain_threshold: float = 0.50,
    min_literal_span_prob: float = 0.50,
    literal_max_doc_tokens: int = 208,
    literal_window_stride: int = 0,
    literal_max_hits: int = 1,
    skip_int8: bool = False,
    int8_all_scopes: bool = False,
    l22_doc_bias: Optional[float] = None,
    layer_bits_specs: Optional[Sequence[Tuple[str, Dict[int, Any]]]] = None,
    constrain_citations: bool = False,
    checkpoint_every: int = 20,
    micro_manifest_tokens: Optional[Sequence[int]] = None,
    micro_manifest_controls: bool = False,
    shuffle_kv_values_control: bool = False,
    kv_reuse_baselines: bool = False,
    cacheblend_ratio: float = 0.15,
    symbol_sidecar: str = "off",
    rank0_attn_bias: float = 0.0,
    rank0_head_ramp: float = 0.0,
    head_ramp_tokens: int = 128,
    slot0_damp: float = 0.0,
    other_damp: float = 0.0,
    cite_lock_head_ramp: float = 0.0,
    cite_lock_noncite_damp: float = 0.0,
    decode_pos_shift: int = 0,
    clean_slot7_prefill: bool = False,
    rank_weighted_compaction: bool = False,
    rank0_q8: bool = False,
    top2_q8: bool = False,
    header_bf16_tokens: int = 0,
    query_ids_filter: Optional[Sequence[int]] = None,
    fast_arms: bool = False,
    span_trie_bias: float = 0.0,
    span_trie_all_arms: bool = False,
    max_new_tokens_by_domain: Optional[Dict[str, int]] = None,
    pack_order: str = "forward",
    seed: int = 42,
    report_provenance: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    if pack_order not in _VALID_PACK_ORDERS:
        raise ValueError(f"pack_order must be one of {'|'.join(_VALID_PACK_ORDERS)}, got {pack_order!r}")
    if symbol_sidecar not in _VALID_SYMBOL_SIDECAR_MODES:
        raise ValueError(
            f"symbol_sidecar must be one of {'|'.join(_VALID_SYMBOL_SIDECAR_MODES)}, got {symbol_sidecar!r}"
        )
    if not math.isfinite(float(rank0_attn_bias)):
        raise ValueError(f"rank0_attn_bias must be finite, got {rank0_attn_bias!r}")
    if int(header_bf16_tokens) < 0:
        raise ValueError(f"header_bf16_tokens must be >= 0, got {header_bf16_tokens!r}")
    resolved_scopes: List[str] = []
    for raw_sk in (suite2_scopes if suite2_scopes else [scope_name]):
        s_key = str(raw_sk).strip()
        if s_key not in SCOPE_LAYERS:
            raise ValueError(f"Unknown Suite 2 scope {s_key!r}; expected one of {sorted(SCOPE_LAYERS)}")
        if s_key not in resolved_scopes:
            resolved_scopes.append(s_key)
    if l22_doc_bias is not None and not math.isfinite(float(l22_doc_bias)):
        raise ValueError(f"l22_doc_bias must be finite, got {l22_doc_bias!r}")
    primary_scope_key = resolved_scopes[0]
    primary_scope_layers = SCOPE_LAYERS[primary_scope_key]

    # Build & validate arm definitions before loading corpus, embeddings, or retriever.
    # Each tuple: (arm_name, arm_mode, quant_bits, scope_key, sliding_bias, layer_bits_override)
    arms_cfg: List[Tuple[str, str, int, str, Optional[float], Optional[Dict[int, Any]]]] = []
    if not fast_arms:
        arms_cfg.extend([
            ("locked_arm0_mem_off", "mem_off", 16, primary_scope_key, None, None),
            ("locked_arm1_prompt_text_rag", "prompt_text_rag", 16, primary_scope_key, None, None),
        ])
    if include_hf_oracle:
        arms_cfg.append(("locked_arm1b_hf_generate_oracle", "hf_oracle", 16, primary_scope_key, None, None))
    if not fast_arms:
        for sk in resolved_scopes:
            arms_cfg.append((f"locked_arm2_mongrel_kv_{sk}_bf16", "mongrel_kv", 16, sk, None, None))
    if not skip_int8:
        int8_targets = resolved_scopes if int8_all_scopes else [primary_scope_key]
        for sk in int8_targets:
            arms_cfg.append((f"locked_arm3_mongrel_kv_{sk}_int8", "mongrel_kv", 8, sk, None, None))
    if l22_doc_bias is not None:
        bias_tag = f"{float(l22_doc_bias):g}".replace("-", "m").replace("+", "p").replace(".", "p")
        arms_cfg.append((f"locked_arm2b_mongrel_kv_{primary_scope_key}_l22bias_{bias_tag}_bf16", "mongrel_kv", 16, primary_scope_key, float(l22_doc_bias), None))
        if not skip_int8:
            arms_cfg.append((f"locked_arm3b_mongrel_kv_{primary_scope_key}_l22bias_{bias_tag}_int8", "mongrel_kv", 8, primary_scope_key, float(l22_doc_bias), None))
    for lb_name, lb_map in (layer_bits_specs or ()):
        req_layers = {int(x) for x in SCOPE_LAYERS[primary_scope_key]}
        got_layers = {int(x) for x in lb_map.keys()}
        if got_layers != req_layers:
            raise ValueError(
                f"Suite 2 layer_bits spec {lb_name!r} for scope {primary_scope_key!r} must specify "
                f"exact layers {sorted(req_layers)}, got {sorted(got_layers)}"
            )
        arms_cfg.append((f"locked_arm5_mongrel_kv_{primary_scope_key}_{lb_name}", "mongrel_kv", 8, primary_scope_key, None, lb_map))
    if not fast_arms and reader is not None and embed_layer is not None:
        arms_cfg.append((f"locked_arm4_dual_channel_literal_plus_{primary_scope_key}_bf16", "dual_channel", 16, primary_scope_key, None, None))
    mm_budgets = [int(x) for x in (micro_manifest_tokens or ()) if int(x) > 0]
    for mm_b in mm_budgets:
        arms_cfg.append((f"locked_arm6_mkv_{primary_scope_key}_mm{mm_b}_bf16", f"mongrel_kv_mm:{mm_b}", 16, primary_scope_key, None, None))
        if not skip_int8:
            arms_cfg.append((f"locked_arm6_mkv_{primary_scope_key}_mm{mm_b}_int8", f"mongrel_kv_mm:{mm_b}", 8, primary_scope_key, None, None))
        for lb_name, lb_map in (layer_bits_specs or ()):
            arms_cfg.append((f"locked_arm6_mkv_{primary_scope_key}_mm{mm_b}_{lb_name}", f"mongrel_kv_mm:{mm_b}", 8, primary_scope_key, None, lb_map))
    if micro_manifest_controls and mm_budgets:
        max_mm = max(mm_budgets)
        arms_cfg.append((f"locked_arm6_header_only_mm{max_mm}", f"header_only_mm:{max_mm}", 16, primary_scope_key, None, None))
        arms_cfg.append((f"locked_arm6_mkv_{primary_scope_key}_irrel_mm{max_mm}_bf16", f"mongrel_kv_irrel_mm:{max_mm}", 16, primary_scope_key, None, None))
        for lb_name, lb_map in (layer_bits_specs or ()):
            arms_cfg.append((f"locked_arm6_mkv_{primary_scope_key}_irrel_mm{max_mm}_{lb_name}", f"mongrel_kv_irrel_mm:{max_mm}", 8, primary_scope_key, None, lb_map))
    if shuffle_kv_values_control:
        arms_cfg.append((f"locked_control_mongrel_kv_{primary_scope_key}_int8_shuffled_v", "mongrel_kv_shuffled_v", 8, primary_scope_key, None, None))
    if kv_reuse_baselines:
        cb_r = float(cacheblend_ratio)
        if not math.isfinite(cb_r) or cb_r < 0.0 or cb_r > 1.0:
            raise ValueError(f"cacheblend_ratio must be in [0.0, 1.0], got {cacheblend_ratio!r}")
        cb_tag = int(round(cb_r * 100.0))
        arms_cfg.append(("locked_baseline_block_attention_full_0_23_bf16", "block_attention", 16, "full_0_23", None, None))
        arms_cfg.append(("locked_baseline_block_attention_fa_5_11_17_23_bf16", "block_attention", 16, "fa_5_11_17_23", None, None))
        arms_cfg.append((f"locked_baseline_oracle_cacheblend_r{cb_tag}_full_0_23_bf16", "cacheblend", 16, "full_0_23", None, None))
    arm_names_seen: set[str] = set()
    for a_entry in arms_cfg:
        if a_entry[0] in arm_names_seen:
            raise ValueError(f"Duplicate Suite 2 arm name {a_entry[0]!r}; check --suite2-scopes and --suite2-layer-bits")
        arm_names_seen.add(a_entry[0])

    manifest_entries: Optional[List[Dict[str, Any]]] = None
    manifest_sha256: Optional[str] = None
    rust_retriever_mode: Optional[str] = None
    bank: Optional[FlatFileMemoryBank] = None
    embed_fn = None
    if retrieval_manifest_path is not None:
        manifest_entries, manifest_sha256, rust_retriever_mode = load_rust_retrieval_manifest(
            retrieval_manifest_path, locked_rows
        )
    else:
        if corpus_path is None or corpus_emb_path is None or retriever_dir is None:
            raise ValueError(
                "Either --retrieval-manifest or all of --corpus, --corpus-emb, and --retriever-dir must be provided."
            )
        corpus_recs = list(iter_jsonl(corpus_path))
        emb = read_f32_matrix(corpus_emb_path, dim=768, expected_rows=len(corpus_recs))
        bank = FlatFileMemoryBank(corpus_recs, embeddings=emb)
        embed_fn = build_retriever_embedder(str(retriever_dir))

    # Retrieve strict NO-PREFIX top-K once per query so all arms share identical evidence!
    query_ids_set = {int(x) for x in query_ids_filter} if query_ids_filter else None
    prepared: List[Dict[str, Any]] = []
    for idx, gold in enumerate(locked_rows):
        if query_ids_set is not None and idx not in query_ids_set:
            continue
        q_txt = str(gold.get("query_text") or "")
        if not q_txt and gold.get("messages"):
            for m in gold["messages"]:
                if m.get("role") == "user":
                    q_txt = str(m.get("content") or "")
                    break
        def_repo = str(gold["repo_id"]) if gold.get("repo_id") is not None else None
        q_tenant = str(gold["tenant_id"]) if gold.get("tenant_id") is not None else None
        q_asof = str(gold["as_of_ts"]) if gold.get("as_of_ts") is not None else None
        q_mode = "as_of" if q_asof is not None else "hybrid"
        if manifest_entries is not None:
            m_entry = manifest_entries[idx]
            hits = list(m_entry["hits"])
            ret_ms = float(m_entry.get("retrieval_ms") or 0.0)
        else:
            assert bank is not None and embed_fn is not None
            t_ret0 = time.perf_counter()
            q_vec = embed_fn(q_txt)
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
        # Enforce deterministic tenant/repo/temporal authorization BEFORE packing or KV extraction (Codex R8 P1-04).
        auth_hits = [
            h
            for h in hits
            if validate_hit_authorization(
                h,
                req_tenant=q_tenant,
                req_repo=def_repo,
                as_of_ts=q_asof,
            )
        ]
        packed = _pack_evidence_hits_within_budget(
            auth_hits,
            tokenizer,
            mode=q_mode,
            query=q_txt,
            max_doc_tokens=max_doc_tokens,
            use_chat_template=use_chat_template,
            pack_order=pack_order,
            symbol_sidecar=symbol_sidecar,
            rank_weighted_compaction=bool(rank_weighted_compaction),
        )
        # Codex R11 P2-04: align literal reader evidence with the exact budget-retained hits,
        # selecting the highest-scored hit even when `pack_order` reorders the packed XML.
        retained_hits = packed.get("retained_hits") or []
        retained_hits_rank_order = packed.get("retained_hits_rank_order") or retained_hits
        top1_hit = _select_top_scored_hit(retained_hits_rank_order)
        top1_content = str(top1_hit.get("content") or "") if top1_hit else ""
        # The literal reader consumes only the top-1 document, so its admission budget is keyed to
        # top-1 size rather than the aggregate multi-hit context.
        top1_doc_tokens = len(tokenizer(top1_content, add_special_tokens=False).input_ids) if top1_content else 0
        top1_tenant = int(top1_hit.get("tenant_id", 1) or 1) if top1_hit else 1
        raw_top1_state = str(top1_hit.get("state") or "active").strip().lower() if top1_hit else "missing"
        top1_status = "active" if (raw_top1_state == "active" or (top1_hit is not None and q_asof is not None)) else "retired"
        req_tenant = int(gold.get("tenant_id", 1) or 1)
        all_hits_authorized = bool(auth_hits) and (len(auth_hits) == len(hits))
        raw_auth_text = "\n".join(str(h.get("content") or "") for h in auth_hits)
        exp_syms_raw = gold.get("expected_symbols")
        exp_syms_check = (
            set(str(s) for s in exp_syms_raw)
            if exp_syms_raw
            else (
                set(extract_expected_symbols(str(gold.get("expected_answer") or "")))
                if gold.get("expected_answer")
                else set()
            )
        )
        syms_in_raw = {s for s in exp_syms_check if s and s in raw_auth_text}
        syms_in_packed = {s for s in syms_in_raw if s in packed["doc_txt"]}
        gold_sym_chopped = bool(packed["was_truncated"] and len(syms_in_packed) < len(syms_in_raw))
        prepared.append({
            "id": gold.get("id", idx),
            "gold": gold,
            "q_txt": q_txt,
            "doc_txt": packed["doc_txt"],
            "retained_hits": retained_hits,
            "retained_hits_rank_order": retained_hits_rank_order,
            "top1_content": top1_content,
            "top1_doc_tokens": top1_doc_tokens,
            "top1_tenant": top1_tenant,
            "top1_state": raw_top1_state,
            "top1_status": top1_status,
            "req_tenant": req_tenant,
            "all_hits_authorized": all_hits_authorized,
            "hit_ids": packed["original_hit_ids"],
            "retained_hit_ids": packed["retained_hit_ids"],
            "original_doc_tokens": packed["original_doc_tokens"],
            "retained_doc_tokens": packed["retained_doc_tokens"],
            "was_truncated": packed["was_truncated"],
            "gold_sym_chopped": gold_sym_chopped,
            "gold_sym_dropped_count": len(syms_in_raw) - len(syms_in_packed),
            "effective_pack_order": packed.get("effective_pack_order", pack_order),
            "retrieval_ms": ret_ms,
        })

    def _sync_cuda_if_needed(dev: torch.device) -> None:
        if dev.type == "cuda" and torch.cuda.is_available():
            torch.cuda.synchronize(dev)

    canonical_qids = sorted({str(item["id"]) for item in prepared})
    query_ids_sha256 = hashlib.sha256(
        json.dumps(canonical_qids, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    ).hexdigest()
    arm_configs_meta: Dict[str, Dict[str, Any]] = {}
    for a_name, a_mode, a_bits, a_sk, _a_bias, a_lb in arms_cfg:
        s_layers = SCOPE_LAYERS[a_sk]
        l_bits = (
            {str(int(li)): _serialize_layer_bits_val(a_lb.get(int(li), a_bits)) for li in s_layers}
            if a_lb
            else {str(int(li)): int(a_bits) for li in s_layers}
        )
        arm_configs_meta[a_name] = {
            "scope": a_sk,
            "quant_bits": int(a_bits),
            "layer_bits": l_bits,
            "is_control": bool(a_name.startswith("locked_control_")),
            "arm_mode": a_mode,
        }
    provenance_obj: Dict[str, Any] = {
        "query_ids_sha256": query_ids_sha256,
        "expected_queries": len(prepared),
        "corpus_sha256": _sha256_path_if_exists(corpus_path),
        "scope": primary_scope_key,
        "max_new_tokens": int(max_new_tokens),
        "use_chat_template": bool(use_chat_template),
        "greedy": True,
        "shuffle_kv_values_control": bool(shuffle_kv_values_control),
        "kv_reuse_baselines": bool(kv_reuse_baselines),
        "cacheblend_ratio": float(cacheblend_ratio),
        "symbol_sidecar": str(symbol_sidecar),
        "rank0_attn_bias": float(rank0_attn_bias),
        "rank0_q8": bool(rank0_q8),
        "span_trie_bias": float(span_trie_bias),
        "span_trie_all_arms": bool(span_trie_all_arms),
        "max_new_tokens_by_domain": dict(max_new_tokens_by_domain or {}),
        "retrieval_manifest_path": str(retrieval_manifest_path) if retrieval_manifest_path is not None else None,
        "retrieval_manifest_sha256": manifest_sha256,
        "rust_retriever_mode": rust_retriever_mode,
        "seed": int(seed),
        "arm_configs": arm_configs_meta,
    }
    if report_provenance:
        provenance_obj.update(report_provenance)

    stop_ids_used = sorted(resolve_eos_token_ids(base_model, tokenizer))
    out: Dict[str, Any] = {
        "top_k": top_k,
        "max_doc_tokens": max_doc_tokens,
        "max_new_tokens": max_new_tokens,
        "use_chat_template": use_chat_template,
        "retrieval_scope": "no_prefix_strict_hybrid",
        "kv_timing_mode": "per_scope_cuda_synced",
        "stop_token_ids": stop_ids_used,
        "suite2_scopes": resolved_scopes,
        "min_literal_span_prob": min_literal_span_prob,
        "literal_max_doc_tokens": literal_max_doc_tokens,
        "literal_window_stride": int(literal_window_stride),
        "literal_max_hits": int(literal_max_hits),
        "constrain_citations": bool(constrain_citations),
        "micro_manifest_tokens": mm_budgets,
        "micro_manifest_controls": bool(micro_manifest_controls),
        "shuffle_kv_values_control": bool(shuffle_kv_values_control),
        "kv_reuse_baselines": bool(kv_reuse_baselines),
        "cacheblend_ratio": float(cacheblend_ratio),
        "symbol_sidecar": str(symbol_sidecar),
        "rank0_attn_bias": float(rank0_attn_bias),
        "rank0_q8": bool(rank0_q8),
        "span_trie_bias": float(span_trie_bias),
        "provenance": provenance_obj,
        "mean_retrieval_ms": round(sum(x["retrieval_ms"] for x in prepared) / max(1, len(prepared)), 2),
        "mean_original_doc_tokens": round(sum(x["original_doc_tokens"] for x in prepared) / max(1, len(prepared)), 1),
        "mean_retained_doc_tokens": round(sum(x["retained_doc_tokens"] for x in prepared) / max(1, len(prepared)), 1),
        "truncated_query_count": sum(1 for x in prepared if x["was_truncated"]),
        "gold_sym_chopped_count": sum(1 for x in prepared if x.get("gold_sym_chopped")),
        "gold_sym_chopped_by_domain": {
            dom: sum(
                1
                for x in prepared
                if x.get("gold_sym_chopped") and str(x["gold"].get("domain") or "unknown") == dom
            )
            for dom in sorted({str(x["gold"].get("domain") or "unknown") for x in prepared})
            if any(
                x.get("gold_sym_chopped") and str(x["gold"].get("domain") or "unknown") == dom
                for x in prepared
            )
        },
        "arms": {},
    }

    acc_kv_ctrl_skipped: Dict[str, int] = {a[0]: 0 for a in arms_cfg}

    acc_scores: Dict[str, List[Dict[str, Any]]] = {a[0]: [] for a in arms_cfg}
    acc_diags: Dict[str, List[Dict[str, Any]]] = {a[0]: [] for a in arms_cfg}
    acc_scores_raw: Dict[str, List[Dict[str, Any]]] = {a[0]: [] for a in arms_cfg}
    acc_diags_raw: Dict[str, List[Dict[str, Any]]] = {a[0]: [] for a in arms_cfg}
    acc_scores_rust_trie: Dict[str, List[Dict[str, Any]]] = {a[0]: [] for a in arms_cfg}
    acc_diags_rust_trie: Dict[str, List[Dict[str, Any]]] = {a[0]: [] for a in arms_cfg}
    acc_loop_lats: Dict[str, List[float]] = {a[0]: [] for a in arms_cfg}
    acc_kv_lats: Dict[str, List[float]] = {a[0]: [] for a in arms_cfg}
    acc_gate_lats: Dict[str, List[float]] = {a[0]: [] for a in arms_cfg}
    acc_gen_lats: Dict[str, List[float]] = {a[0]: [] for a in arms_cfg}
    acc_standalone_lats: Dict[str, List[float]] = {a[0]: [] for a in arms_cfg}
    acc_channels: Dict[str, Counter] = {a[0]: Counter() for a in arms_cfg}
    trace_rows: List[Dict[str, Any]] = []
    tok_ident_cache: Dict[int, bool] = {}
    tok_norm_cache: Dict[int, str] = {}

    def _build_arm_summaries() -> Dict[str, Dict[str, Any]]:
        built: Dict[str, Dict[str, Any]] = {}
        for a_name, _a_mode, _a_bits, _a_sk, _a_bias, _a_lb in arms_cfg:
            if not acc_scores[a_name]:
                continue
            summ = _summarize_locked_scores(
                a_name,
                acc_scores[a_name],
                acc_standalone_lats[a_name],
                acc_diags[a_name],
            )
            summ["mean_kv_build_ms"] = round(sum(acc_kv_lats[a_name]) / max(1, len(acc_kv_lats[a_name])), 2)
            summ["mean_gate_ms"] = round(sum(acc_gate_lats[a_name]) / max(1, len(acc_gate_lats[a_name])), 2)
            summ["mean_gen_ms"] = round(sum(acc_gen_lats[a_name]) / max(1, len(acc_gen_lats[a_name])), 2)
            summ["mean_benchmark_loop_ms"] = round(sum(acc_loop_lats[a_name]) / max(1, len(acc_loop_lats[a_name])), 2)
            summ["mean_reconstructed_standalone_ms"] = round(
                sum(acc_standalone_lats[a_name]) / max(1, len(acc_standalone_lats[a_name])),
                2,
            )
            summ["channel_counts"] = dict(acc_channels[a_name])
            if a_name.startswith("locked_control_") and acc_kv_ctrl_skipped.get(a_name, 0) > 0:
                summ["kv_control_skipped_short_doc_count"] = int(acc_kv_ctrl_skipped[a_name])
            if constrain_citations and acc_scores_raw[a_name]:
                raw_s = _summarize_locked_scores(
                    a_name,
                    acc_scores_raw[a_name],
                    acc_standalone_lats[a_name],
                    acc_diags_raw[a_name],
                )
                summ["raw_metrics"] = {
                    "exact_symbol_f1": raw_s["exact_symbol_f1"],
                    "answer_token_f1": raw_s["answer_token_f1"],
                    "abstention_accuracy": raw_s["abstention_accuracy"],
                    "malformed_citation_rate": raw_s.get("malformed_citation_rate"),
                    "invalid_citation_rate": raw_s.get("invalid_citation_rate"),
                    "repeated_citation_rate": raw_s.get("repeated_citation_rate"),
                }
                summ["constrained_metrics"] = {
                    "exact_symbol_f1": summ["exact_symbol_f1"],
                    "answer_token_f1": summ["answer_token_f1"],
                    "abstention_accuracy": summ["abstention_accuracy"],
                    "malformed_citation_rate": summ.get("malformed_citation_rate"),
                    "invalid_citation_rate": summ.get("invalid_citation_rate"),
                    "repeated_citation_rate": summ.get("repeated_citation_rate"),
                }
                if acc_scores_rust_trie[a_name]:
                    rt_s = _summarize_locked_scores(
                        a_name,
                        acc_scores_rust_trie[a_name],
                        acc_standalone_lats[a_name],
                        acc_diags_rust_trie[a_name],
                    )
                    summ["rust_trie_metrics"] = {
                        "exact_symbol_f1": rt_s["exact_symbol_f1"],
                        "answer_token_f1": rt_s["answer_token_f1"],
                        "abstention_accuracy": rt_s["abstention_accuracy"],
                        "malformed_citation_rate": rt_s.get("malformed_citation_rate"),
                        "invalid_citation_rate": rt_s.get("invalid_citation_rate"),
                        "repeated_citation_rate": rt_s.get("repeated_citation_rate"),
                    }
            built[a_name] = summ
        return built

    def _write_checkpoint(completed: int) -> None:
        if trace_out_dir is None:
            return
        trace_out_dir.mkdir(parents=True, exist_ok=True)
        tp = trace_out_dir / "suite2_traces.jsonl"
        tp_tmp = tp.with_suffix(".jsonl.tmp")
        tp_tmp.write_text("\n".join(json.dumps(r) for r in trace_rows) + "\n", encoding="utf-8")
        tp_tmp.replace(tp)
        partial = {
            **out,
            "completed_queries": int(completed),
            "total_queries": len(prepared),
            "arms": _build_arm_summaries(),
            "traces_path": str(tp),
        }
        prp = trace_out_dir / "p57_suite2_partial_report.json"
        prp_tmp = prp.with_suffix(".json.tmp")
        prp_tmp.write_text(json.dumps(partial, indent=2) + "\n", encoding="utf-8")
        prp_tmp.replace(prp)

    # Per-query loop: extracts each requested scope independently with CUDA sync
    # so standalone KV-build timings remain accurate (Codex R8 P2-06 / R10A).
    for q_idx, item in enumerate(prepared):
        gold = item["gold"]
        q_txt = item["q_txt"]
        doc_txt = item["doc_txt"]
        item_domain = str(gold.get("domain") or "")
        item_max_new_tokens = int((max_new_tokens_by_domain or {}).get(item_domain, max_new_tokens))

        paired_d_ids: List[int] = []
        paired_q_ids: List[int] = []
        pages_raw: Optional[Dict[int, Tuple[torch.Tensor, torch.Tensor]]] = None
        kv_ms_by_scope: Dict[str, float] = {}
        d_len = 0
        cached_mkv_bf16: Optional[Tuple[str, float, Dict[str, Any]]] = None
        item_span_bias_fn: Optional[Callable[[Sequence[int]], Dict[int, float]]] = None
        # Build span trie strictly from the exact packed `doc_txt` (never raw un-compacted hits).
        span_src = re.sub(r"</?mem_result[^>]*>|\[/?mem:[^\]]*\]", " ", str(doc_txt or ""))
        if float(span_trie_bias) > 0.0 and span_src.strip():
            try:
                from authorized_span_trie import AuthorizedSpanTrie
            except ImportError:
                from train.authorized_span_trie import AuthorizedSpanTrie
            _trie = AuthorizedSpanTrie.from_authorized_doc(span_src, tokenizer)
            _sb = float(span_trie_bias)
            item_span_bias_fn = lambda recent, _t=_trie, _g=_sb: _t.next_token_biases(recent, gate_strength=_g)

        doc_bias_vec: Optional[torch.Tensor] = None
        rank0_token_spans: Optional[List[Tuple[int, int, int]]] = None
        if doc_txt:
            if use_chat_template:
                paired_d_ids, paired_q_ids = build_paired_chat_token_ids(tokenizer, doc_txt, q_txt)
            else:
                paired_d_ids, paired_q_ids = build_paired_token_ids(tokenizer, doc_txt, q_txt)
            # Capture each requested scope independently with CUDA sync for honest standalone timing (Codex R8 P2-06).
            merged_pages: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}
            for sk in resolved_scopes:
                _sync_cuda_if_needed(device)
                t_k0 = time.perf_counter()
                sk_pages, sk_d_len = extract_doc_kv_pages_from_ids(
                    base_model, controller, paired_d_ids, str(device), SCOPE_LAYERS[sk]
                )
                _sync_cuda_if_needed(device)
                kv_ms_by_scope[sk] = (time.perf_counter() - t_k0) * 1000.0
                d_len = sk_d_len
                merged_pages.update(sk_pages)
            pages_raw = merged_pages

            need_chunk_meta = (
                float(rank0_attn_bias) != 0.0
                or float(rank0_head_ramp) != 0.0
                or float(slot0_damp) != 0.0
                or float(other_damp) != 0.0
                or float(cite_lock_head_ramp) != 0.0
                or float(cite_lock_noncite_damp) != 0.0
                or bool(clean_slot7_prefill)
                or bool(rank0_q8)
                or bool(top2_q8)
                or int(header_bf16_tokens) > 0
            )
            chunk_intervals_by_id: Dict[str, List[Tuple[int, int]]] = {}
            chunk_slot_intervals: List[Tuple[str, int, int]] = []
            if need_chunk_meta and d_len > 0:
                r0_hits = item.get("retained_hits_rank_order") or []
                rank0_id = str(r0_hits[0].get("id")) if r0_hits and r0_hits[0].get("id") is not None else None
                rank1_id = (
                    str(r0_hits[1].get("id"))
                    if len(r0_hits) >= 2 and r0_hits[1].get("id") is not None
                    else None
                )
                r_segs, r_cidx, r_mids = split_doc_ids_with_chunk_metadata(
                    tokenizer, doc_txt, q_txt, paired_d_ids, use_chat_template=use_chat_template
                )
                r_spans: List[Tuple[int, int]] = []
                cur_pos = 0
                for sg in r_segs:
                    r_spans.append((cur_pos, cur_pos + len(sg)))
                    cur_pos += len(sg)
                for si in r_cidx:
                    if si < len(r_mids) and r_mids[si]:
                        cid_s = str(r_mids[si])
                        st_p, en_p = r_spans[si]
                        chunk_intervals_by_id.setdefault(cid_s, []).append((st_p, en_p))
                        chunk_slot_intervals.append((cid_s, st_p, en_p))

                if bool(clean_slot7_prefill) and rank0_id and rank0_id in chunk_intervals_by_id and len(r_segs) >= 2:
                    from approach2_p58_mongrel_kv import splice_clean_slot_kv_pages

                    prefix_toks = r_segs[0]
                    r0_st, r0_en = chunk_intervals_by_id[rank0_id][-1]
                    if r0_st > len(prefix_toks):
                        _sync_cuda_if_needed(device)
                        t_s7 = time.perf_counter()
                        pages_raw = splice_clean_slot_kv_pages(
                            base_model,
                            controller,
                            pages_raw,
                            prefix_toks,
                            paired_d_ids[r0_st:r0_en],
                            r0_st,
                            list(pages_raw.keys()),
                            str(device),
                        )
                        _sync_cuda_if_needed(device)
                        s7_ms = (time.perf_counter() - t_s7) * 1000.0
                        for sk in kv_ms_by_scope:
                            kv_ms_by_scope[sk] += s7_ms

                has_static_bias = (
                    float(rank0_attn_bias) != 0.0
                    or float(rank0_head_ramp) != 0.0
                    or float(slot0_damp) != 0.0
                    or float(other_damp) != 0.0
                )
                if has_static_bias and chunk_slot_intervals:
                    vec = torch.zeros(d_len, dtype=torch.float32)
                    ramp_len = max(1, int(head_ramp_tokens))
                    for slot_idx, (cid_s, st_p, en_p) in enumerate(chunk_slot_intervals):
                        if rank0_id is not None and cid_s == rank0_id:
                            if float(rank0_attn_bias) != 0.0:
                                vec[st_p:en_p] += float(rank0_attn_bias)
                            if float(rank0_head_ramp) != 0.0:
                                span_len = en_p - st_p
                                r_lim = min(span_len, ramp_len)
                                ramp_vals = torch.linspace(
                                    float(rank0_head_ramp),
                                    0.0,
                                    steps=r_lim,
                                    dtype=torch.float32,
                                )
                                vec[st_p : st_p + r_lim] += ramp_vals
                        elif slot_idx == 0 and len(chunk_slot_intervals) >= 2 and float(slot0_damp) != 0.0:
                            vec[st_p:en_p] += float(slot0_damp)
                        elif float(other_damp) != 0.0:
                            vec[st_p:en_p] += float(other_damp)
                    doc_bias_vec = vec

                if bool(top2_q8) or bool(rank0_q8) or int(header_bf16_tokens) > 0:
                    q_spans: List[Tuple[int, int, int]] = []
                    if bool(top2_q8) or bool(rank0_q8):
                        if rank0_id and rank0_id in chunk_intervals_by_id:
                            for st_p, en_p in chunk_intervals_by_id[rank0_id]:
                                q_spans.append((st_p, en_p, 8))
                        if bool(top2_q8) and rank1_id and rank1_id in chunk_intervals_by_id:
                            for st_p, en_p in chunk_intervals_by_id[rank1_id]:
                                q_spans.append((st_p, en_p, 8))
                    # Apply BF16 header spans AFTER Q8 chunk spans so leading [mem:ID] headers
                    # always retain full BF16 precision across every chunk.
                    if int(header_bf16_tokens) > 0 and chunk_slot_intervals:
                        h_len = int(header_bf16_tokens)
                        for _cid_s, st_p, en_p in chunk_slot_intervals:
                            h_en = min(en_p, st_p + h_len)
                            if h_en > st_p:
                                q_spans.append((st_p, h_en, 16))
                    if q_spans:
                        rank0_token_spans = q_spans

        block_pages_full: Optional[Dict[int, Tuple[torch.Tensor, torch.Tensor]]] = None
        block_seg_spans: List[Tuple[int, int]] = []
        block_chunk_seg_indices: List[int] = []
        block_kv_ms: float = 0.0
        joint_pages_full: Optional[Dict[int, Tuple[torch.Tensor, torch.Tensor]]] = None
        joint_full_kv_ms: float = 0.0
        if doc_txt and kv_reuse_baselines:
            from approach2_p58_mongrel_kv import extract_block_attention_kv_pages

            seg_ids_list, block_chunk_seg_indices, _ = split_doc_ids_with_chunk_metadata(
                tokenizer,
                doc_txt,
                q_txt,
                paired_d_ids,
                use_chat_template=use_chat_template,
            )
            full_layers = SCOPE_LAYERS["full_0_23"]
            _sync_cuda_if_needed(device)
            t_b0 = time.perf_counter()
            block_pages_full, blk_len, block_seg_spans = extract_block_attention_kv_pages(
                base_model,
                controller,
                seg_ids_list,
                str(device),
                full_layers,
                prepend_shared_prefix=True,
            )
            _sync_cuda_if_needed(device)
            block_kv_ms = (time.perf_counter() - t_b0) * 1000.0
            assert blk_len == d_len, f"Block-Attention length mismatch: {blk_len} != {d_len}"
            if pages_raw is not None and all(li in pages_raw for li in full_layers) and kv_ms_by_scope.get("full_0_23", 0.0) > 0.0:
                joint_pages_full = pages_raw
                joint_full_kv_ms = kv_ms_by_scope["full_0_23"]
            else:
                _sync_cuda_if_needed(device)
                t_j0 = time.perf_counter()
                joint_pages_full, j_len = extract_doc_kv_pages_from_ids(
                    base_model, controller, paired_d_ids, str(device), full_layers
                )
                _sync_cuda_if_needed(device)
                joint_full_kv_ms = (time.perf_counter() - t_j0) * 1000.0
                assert j_len == d_len, f"Joint full_0_23 length mismatch: {j_len} != {d_len}"

        for arm_name, arm_mode, q_bits, arm_scope_key, arm_sliding_bias, arm_layer_bits in arms_cfg:
            arm_scope_layers = SCOPE_LAYERS[arm_scope_key]
            t0 = time.perf_counter()
            kv_ms = 0.0
            gate_ms = 0.0
            gen_ms = 0.0
            ch = arm_mode
            routing_reason = arm_mode
            gate_diag: Optional[Dict[str, Any]] = None
            gen_details: Dict[str, Any] = {}
            kv_control_meta: Optional[Dict[str, Any]] = None
            if arm_mode == "mem_off":
                controller.set_off()
                if use_chat_template:
                    _, raw_ids = build_paired_chat_token_ids(tokenizer, "", q_txt)
                else:
                    raw_ids = tokenizer(_build_question_prompt(q_txt), add_special_tokens=True).input_ids
                p_ids = torch.tensor([raw_ids], dtype=torch.long, device=device)
                _sync_cuda_if_needed(device)
                t_g0 = time.perf_counter()
                pred, _logits, gen_details = greedy_generate_with_mongrel_kv(
                    base_model, tokenizer, p_ids, pos_offset=0, max_new_tokens=item_max_new_tokens, return_details=True
                )
                _sync_cuda_if_needed(device)
                gen_ms = (time.perf_counter() - t_g0) * 1000.0
                ch = "mem_off"
            elif not doc_txt:
                controller.set_off()
                if arm_mode == "dual_channel":
                    pred, ch, routing_reason = ABSTAIN_ANSWER, "empty_retrieval_abstain", "empty_retrieval"
                else:
                    if use_chat_template:
                        _, raw_ids = build_paired_chat_token_ids(tokenizer, "", q_txt)
                    else:
                        raw_ids = tokenizer(_build_question_prompt(q_txt), add_special_tokens=True).input_ids
                    p_ids = torch.tensor([raw_ids], dtype=torch.long, device=device)
                    _sync_cuda_if_needed(device)
                    t_g0 = time.perf_counter()
                    pred, _logits, gen_details = greedy_generate_with_mongrel_kv(
                        base_model, tokenizer, p_ids, pos_offset=0, max_new_tokens=item_max_new_tokens, return_details=True
                    )
                    _sync_cuda_if_needed(device)
                    gen_ms = (time.perf_counter() - t_g0) * 1000.0
                    ch = "empty_retrieval_ungrounded"
                    routing_reason = "empty_retrieval_fallback"
            elif arm_mode == "prompt_text_rag":
                controller.set_off()
                p_ids = torch.tensor([paired_d_ids + paired_q_ids], dtype=torch.long, device=device)
                _sync_cuda_if_needed(device)
                t_g0 = time.perf_counter()
                pred, _logits, gen_details = greedy_generate_with_mongrel_kv(
                    base_model,
                    tokenizer,
                    p_ids,
                    pos_offset=0,
                    max_new_tokens=item_max_new_tokens,
                    return_details=True,
                    logit_bias_fn=item_span_bias_fn if span_trie_all_arms else None,
                )
                _sync_cuda_if_needed(device)
                gen_ms = (time.perf_counter() - t_g0) * 1000.0
                ch = "prompt_text_rag"
            elif arm_mode == "hf_oracle":
                controller.set_off()
                p_ids = torch.tensor([paired_d_ids + paired_q_ids], dtype=torch.long, device=device)
                _sync_cuda_if_needed(device)
                t_g0 = time.perf_counter()
                pred, gen_details = _hf_greedy_generate_oracle(
                    base_model, tokenizer, p_ids, max_new_tokens=item_max_new_tokens
                )
                _sync_cuda_if_needed(device)
                gen_ms = (time.perf_counter() - t_g0) * 1000.0
                ch = "hf_generate_oracle"
            elif arm_mode == "mongrel_kv":
                assert pages_raw is not None
                kv_ms = kv_ms_by_scope.get(arm_scope_key, 0.0)
                cite_lock_cb: Optional[Callable[[Sequence[int]], None]] = None
                if (
                    (float(cite_lock_head_ramp) != 0.0 or float(cite_lock_noncite_damp) != 0.0)
                    and chunk_intervals_by_id
                    and d_len > 0
                ):
                    _locked_state = {"cid": None}
                    _ramp_len = max(1, int(head_ramp_tokens))

                    def _on_decode_step(cur_gen_ids: Sequence[int]) -> None:
                        if _locked_state["cid"] is not None or len(cur_gen_ids) > 48:
                            return
                        so_far = tokenizer.decode(cur_gen_ids, skip_special_tokens=False)
                        cited_id: Optional[str] = None
                        for m_cite in _COMPLETE_MEM_CITE_RE.finditer(so_far):
                            cand_id = m_cite.group(1)
                            if cand_id in chunk_intervals_by_id:
                                cited_id = cand_id
                                break
                        if cited_id is None:
                            return
                        _locked_state["cid"] = cited_id
                        dyn_vec = torch.zeros(d_len, dtype=torch.float32)
                        for cid_k, ivals in chunk_intervals_by_id.items():
                            for st_p, en_p in ivals:
                                if cid_k == cited_id:
                                    if float(cite_lock_head_ramp) != 0.0:
                                        r_lim = min(en_p - st_p, _ramp_len)
                                        dyn_vec[st_p : st_p + r_lim] = torch.linspace(
                                            float(cite_lock_head_ramp),
                                            0.0,
                                            steps=r_lim,
                                            dtype=torch.float32,
                                        )
                                else:
                                    if float(cite_lock_noncite_damp) != 0.0:
                                        dyn_vec[st_p:en_p] = float(cite_lock_noncite_damp)
                        controller.set_doc_logit_bias_vec(dyn_vec, target_device=device)

                    cite_lock_cb = _on_decode_step

                _sync_cuda_if_needed(device)
                t_g0 = time.perf_counter()
                pred, gen_details = _generate_with_scope_kv(
                    base_model=base_model,
                    controller=controller,
                    tokenizer=tokenizer,
                    pages_raw=pages_raw,
                    doc_len=d_len,
                    q_ids=paired_q_ids,
                    scope_layers=arm_scope_layers,
                    quant_bits=q_bits,
                    device=device,
                    max_new_tokens=item_max_new_tokens,
                    return_details=True,
                    sliding_doc_logit_bias=arm_sliding_bias,
                    doc_logit_bias_vec=doc_bias_vec,
                    layer_bits_override=arm_layer_bits,
                    token_bits_spans=rank0_token_spans if (q_bits < 16 or arm_layer_bits) else None,
                    logit_bias_fn=item_span_bias_fn,
                    step_callback=cite_lock_cb,
                    decode_pos_shift=int(decode_pos_shift),
                )
                _sync_cuda_if_needed(device)
                gen_ms = (time.perf_counter() - t_g0) * 1000.0
                if q_bits == 16 and arm_scope_key == primary_scope_key and arm_sliding_bias is None and arm_layer_bits is None:
                    cached_mkv_bf16 = (pred, gen_ms, gen_details)
                ch = arm_name.removeprefix("locked_")
            elif arm_mode == "block_attention":
                assert block_pages_full is not None
                kv_ms = block_kv_ms
                _sync_cuda_if_needed(device)
                t_g0 = time.perf_counter()
                pred, gen_details = _generate_with_scope_kv(
                    base_model=base_model,
                    controller=controller,
                    tokenizer=tokenizer,
                    pages_raw=block_pages_full,
                    doc_len=d_len,
                    q_ids=paired_q_ids,
                    scope_layers=arm_scope_layers,
                    quant_bits=q_bits,
                    device=device,
                    max_new_tokens=item_max_new_tokens,
                    return_details=True,
                )
                _sync_cuda_if_needed(device)
                gen_ms = (time.perf_counter() - t_g0) * 1000.0
                ch = arm_name.removeprefix("locked_")
                routing_reason = "block_attention_independent_chunks"
                kv_control_meta = {
                    "baseline": "block_attention",
                    "scope": arm_scope_key,
                    "n_segments": len(block_seg_spans),
                    "total_tokens": int(d_len),
                }
            elif arm_mode == "cacheblend":
                from approach2_p58_mongrel_kv import blend_cacheblend_kv_pages

                assert block_pages_full is not None and joint_pages_full is not None
                if joint_full_kv_ms <= 0.0:
                    raise RuntimeError(
                        "CacheBlend baseline requires positive measured joint_full_kv_ms"
                    )
                t_cb0 = time.perf_counter()
                cb_pages, cb_diag = blend_cacheblend_kv_pages(
                    block_pages_full,
                    joint_pages_full,
                    block_seg_spans,
                    arm_scope_layers,
                    recompute_ratio=float(cacheblend_ratio),
                    check_layer=1,
                    chunk_seg_indices=block_chunk_seg_indices,
                )
                cb_blend_ms = (time.perf_counter() - t_cb0) * 1000.0
                # Record true measured oracle KV build cost; report analytical selective estimate separately.
                kv_ms = block_kv_ms + joint_full_kv_ms + cb_blend_ms
                cb_diag["measured_oracle_kv_ms"] = round(kv_ms, 2)
                cb_diag["kv_ms_analytical_estimate"] = round(
                    block_kv_ms + (joint_full_kv_ms / 24.0) + float(cb_diag["effective_recompute_ratio"]) * joint_full_kv_ms + cb_blend_ms,
                    2,
                )
                _sync_cuda_if_needed(device)
                t_g0 = time.perf_counter()
                pred, gen_details = _generate_with_scope_kv(
                    base_model=base_model,
                    controller=controller,
                    tokenizer=tokenizer,
                    pages_raw=cb_pages,
                    doc_len=d_len,
                    q_ids=paired_q_ids,
                    scope_layers=arm_scope_layers,
                    quant_bits=q_bits,
                    device=device,
                    max_new_tokens=item_max_new_tokens,
                    return_details=True,
                )
                _sync_cuda_if_needed(device)
                gen_ms = (time.perf_counter() - t_g0) * 1000.0
                ch = arm_name.removeprefix("locked_")
                routing_reason = "oracle_cacheblend_hkvd_upper_bound"
                kv_control_meta = cb_diag
            elif arm_mode == "mongrel_kv_shuffled_v":
                from approach2_p58_mongrel_kv import build_kv_value_permutation

                assert pages_raw is not None
                if d_len < 2:
                    controller.set_off()
                    if use_chat_template:
                        _, raw_ids = build_paired_chat_token_ids(tokenizer, "", q_txt)
                    else:
                        raw_ids = tokenizer(_build_question_prompt(q_txt), add_special_tokens=True).input_ids
                    p_ids = torch.tensor([raw_ids], dtype=torch.long, device=device)
                    _sync_cuda_if_needed(device)
                    t_g0 = time.perf_counter()
                    pred, _logits, gen_details = greedy_generate_with_mongrel_kv(
                        base_model, tokenizer, p_ids, pos_offset=0, max_new_tokens=item_max_new_tokens, return_details=True
                    )
                    _sync_cuda_if_needed(device)
                    gen_ms = (time.perf_counter() - t_g0) * 1000.0
                    ch = "shuffled_v_skipped_short_doc"
                    routing_reason = "doc_len_lt_2"
                    acc_kv_ctrl_skipped[arm_name] += 1
                    kv_control_meta = {
                        "kv_control": "shuffled_v",
                        "kv_control_skipped_short_doc": True,
                        "kv_control_seed": int(seed),
                        "kv_control_doc_len": int(d_len),
                    }
                else:
                    kv_ms = kv_ms_by_scope.get(arm_scope_key, 0.0)
                    v_perm = build_kv_value_permutation(d_len, query_id=str(item["id"]), seed=int(seed))
                    _sync_cuda_if_needed(device)
                    t_g0 = time.perf_counter()
                    pred, gen_details = _generate_with_scope_kv(
                        base_model=base_model,
                        controller=controller,
                        tokenizer=tokenizer,
                        pages_raw=pages_raw,
                        doc_len=d_len,
                        q_ids=paired_q_ids,
                        scope_layers=arm_scope_layers,
                        quant_bits=q_bits,
                        device=device,
                        max_new_tokens=item_max_new_tokens,
                        return_details=True,
                        layer_bits_override=arm_layer_bits,
                        token_bits_spans=rank0_token_spans if (q_bits < 16 or arm_layer_bits) else None,
                        value_permutation=v_perm,
                    )
                    _sync_cuda_if_needed(device)
                    gen_ms = (time.perf_counter() - t_g0) * 1000.0
                    ch = "control_shuffled_v"
                    routing_reason = "kv_value_derangement"
                    kv_control_meta = {
                        "kv_control": "shuffled_v",
                        "kv_control_seed": int(seed),
                        "kv_control_doc_len": int(d_len),
                        "kv_control_fixed_points": 0,
                    }
            elif arm_mode.startswith("mongrel_kv_mm:") or arm_mode.startswith("mongrel_kv_irrel_mm:") or arm_mode.startswith("header_only_mm:"):
                mm_tag, mm_tok_s = arm_mode.split(":", 1)
                mm_budget = int(mm_tok_s)
                if mm_tag == "mongrel_kv_irrel_mm":
                    # Causal control: deterministic irrelevant authorized identifiers from another query.
                    other_idx = (q_idx + max(1, len(prepared) // 2)) % len(prepared)
                    mm_hits = prepared[other_idx]["retained_hits"] if other_idx != q_idx else []
                else:
                    mm_hits = item["retained_hits"]
                mm_obj = build_micro_literal_manifest(q_txt, mm_hits, mm_budget, tokenizer=tokenizer)
                mm_txt = mm_obj["text"]
                aug_q = f"{mm_txt}\n\n{q_txt}" if mm_txt else q_txt
                if mm_tag == "header_only_mm":
                    controller.set_off()
                    if use_chat_template:
                        p1, p2 = build_paired_chat_token_ids(tokenizer, "", aug_q)
                        mm_ids = p1 + p2
                    else:
                        mm_ids = tokenizer(_build_question_prompt(aug_q), add_special_tokens=True).input_ids
                    p_ids = torch.tensor([mm_ids], dtype=torch.long, device=device)
                    _sync_cuda_if_needed(device)
                    t_g0 = time.perf_counter()
                    pred, _logits, gen_details = greedy_generate_with_mongrel_kv(
                        base_model, tokenizer, p_ids, pos_offset=0, max_new_tokens=item_max_new_tokens, return_details=True
                    )
                    _sync_cuda_if_needed(device)
                    gen_ms = (time.perf_counter() - t_g0) * 1000.0
                    ch = f"header_only_mm{mm_budget}"
                else:
                    assert pages_raw is not None
                    if use_chat_template:
                        _, mm_q_ids = build_paired_chat_token_ids(tokenizer, doc_txt, aug_q)
                    else:
                        _, mm_q_ids = build_paired_token_ids(tokenizer, doc_txt, aug_q)
                    kv_ms = kv_ms_by_scope.get(arm_scope_key, 0.0)
                    _sync_cuda_if_needed(device)
                    t_g0 = time.perf_counter()
                    pred, gen_details = _generate_with_scope_kv(
                        base_model=base_model,
                        controller=controller,
                        tokenizer=tokenizer,
                        pages_raw=pages_raw,
                        doc_len=d_len,
                        q_ids=mm_q_ids,
                        scope_layers=arm_scope_layers,
                        quant_bits=q_bits,
                        device=device,
                        max_new_tokens=item_max_new_tokens,
                        return_details=True,
                        sliding_doc_logit_bias=arm_sliding_bias,
                        layer_bits_override=arm_layer_bits,
                        token_bits_spans=rank0_token_spans if (q_bits < 16 or arm_layer_bits) else None,
                    )
                    _sync_cuda_if_needed(device)
                    gen_ms = (time.perf_counter() - t_g0) * 1000.0
                    ch = arm_name.removeprefix("locked_")
            else:
                assert pages_raw is not None and reader is not None and embed_layer is not None
                if not item["all_hits_authorized"]:
                    # Fail closed if ANY retained hit fails deterministic tenant/repo/temporal auth.
                    pred, ch, routing_reason = ABSTAIN_ANSWER, "auth_rejected_abstain", "deterministic_auth_rejected"
                    gen_ms = 0.0
                    kv_ms = 0.0
                    gate_ms = 0.0
                elif int(literal_window_stride) > 0 or int(literal_max_hits) > 1:
                    g_res = run_front_gate_windowed_multihit(
                        question=q_txt,
                        req_tenant=item["req_tenant"],
                        hits=item.get("retained_hits_rank_order") or item["retained_hits"],
                        tokenizer=tokenizer,
                        base_model=base_model,
                        embed_layer=embed_layer,
                        emulator=emulator,
                        reader=reader,
                        device=device,
                        max_span_len=max_span_len,
                        abstain_threshold=abstain_threshold,
                        min_literal_span_prob=float(min_literal_span_prob),
                        window_stride=int(literal_window_stride),
                        max_hits=int(literal_max_hits),
                        tok_ident_cache=tok_ident_cache,
                        tok_norm_cache=tok_norm_cache,
                    )
                    gate_ms = float(g_res["gate_latency_ms"])
                    gate_diag = {
                        "gate_authorized": g_res["gate_authorized"],
                        "null_prob": g_res["null_prob"],
                        "best_span_prob": g_res["best_span_prob"],
                        "best_span_margin": g_res["best_span_margin"],
                        "reader_input_tokens": g_res["reader_input_tokens"],
                        "reader_truncated": g_res["reader_truncated"],
                        "selected_span_start": g_res["selected_span_start"],
                        "selected_span_end": g_res["selected_span_end"],
                        "windows_evaluated": g_res["windows_evaluated"],
                        "selected_hit_idx": g_res["selected_hit_idx"],
                        "selected_window_idx": g_res["selected_window_idx"],
                        "top1_state": item["top1_state"],
                        "top1_status_passed": item["top1_status"],
                    }
                    if (
                        bool(g_res["gate_authorized"])
                        and bool(g_res["literal_confident"])
                        and bool(g_res["literal_span"])
                        and float(g_res["best_span_prob"]) >= float(min_literal_span_prob)
                    ):
                        pred = str(g_res["literal_span"])
                        ch = "literal_span"
                        routing_reason = "confident_literal_span_windowed_multihit"
                        kv_ms = 0.0
                        gen_ms = 0.0
                    else:
                        kv_ms = kv_ms_by_scope.get(primary_scope_key, 0.0)
                        if cached_mkv_bf16 is not None:
                            pred, gen_ms, gen_details = cached_mkv_bf16
                        else:
                            _sync_cuda_if_needed(device)
                            t_g0 = time.perf_counter()
                            pred, gen_details = _generate_with_scope_kv(
                                base_model=base_model,
                                controller=controller,
                                tokenizer=tokenizer,
                                pages_raw=pages_raw,
                                doc_len=d_len,
                                q_ids=paired_q_ids,
                                scope_layers=primary_scope_layers,
                                quant_bits=16,
                                device=device,
                                max_new_tokens=item_max_new_tokens,
                                return_details=True,
                            )
                            _sync_cuda_if_needed(device)
                            gen_ms = (time.perf_counter() - t_g0) * 1000.0
                        ch = "mongrel_kv_windowed_multihit_fallback"
                        routing_reason = "windowed_multihit_reader_no_span_fallback_mongrel_kv"
                elif literal_max_doc_tokens > 0 and item["top1_doc_tokens"] > literal_max_doc_tokens:
                    # Skip OOD counterfactual literal override when the top-1 reader document is long; fall back cleanly to MongrelKV.
                    kv_ms = kv_ms_by_scope.get(primary_scope_key, 0.0)
                    if cached_mkv_bf16 is not None:
                        pred, gen_ms, gen_details = cached_mkv_bf16
                    else:
                        _sync_cuda_if_needed(device)
                        t_g0 = time.perf_counter()
                        pred, gen_details = _generate_with_scope_kv(
                            base_model=base_model,
                            controller=controller,
                            tokenizer=tokenizer,
                            pages_raw=pages_raw,
                            doc_len=d_len,
                            q_ids=paired_q_ids,
                            scope_layers=primary_scope_layers,
                            quant_bits=16,
                            device=device,
                            max_new_tokens=item_max_new_tokens,
                            return_details=True,
                        )
                        _sync_cuda_if_needed(device)
                        gen_ms = (time.perf_counter() - t_g0) * 1000.0
                    ch = "mongrel_kv_experimental_long_ctx_fallback"
                    routing_reason = "doc_exceeds_literal_budget_reader_bypass_fallback"
                else:
                    g_res = run_front_gate_single(
                        question=q_txt,
                        req_tenant=item["req_tenant"],
                        doc_text=item["top1_content"],
                        doc_tenant=item["top1_tenant"],
                        doc_status=item["top1_status"],
                        tokenizer=tokenizer,
                        base_model=base_model,
                        embed_layer=embed_layer,
                        emulator=emulator,
                        reader=reader,
                        device=device,
                        max_span_len=max_span_len,
                        abstain_threshold=abstain_threshold,
                        tok_ident_cache=tok_ident_cache,
                        tok_norm_cache=tok_norm_cache,
                    )
                    gate_ms = float(g_res["gate_latency_ms"])
                    gate_diag = {
                        "gate_authorized": g_res["gate_authorized"],
                        "null_prob": g_res["null_prob"],
                        "best_span_prob": g_res["best_span_prob"],
                        "best_span_margin": g_res["best_span_margin"],
                        "reader_input_tokens": g_res["reader_input_tokens"],
                        "reader_truncated": g_res["reader_truncated"],
                        "selected_span_start": g_res["selected_span_start"],
                        "selected_span_end": g_res["selected_span_end"],
                        "top1_state": item["top1_state"],
                        "top1_status_passed": item["top1_status"],
                    }
                    route_action, ch, routing_reason = _decide_suite2_dual_channel_route(
                        all_hits_authorized=bool(item["all_hits_authorized"]),
                        top1_doc_tokens=int(item["top1_doc_tokens"]),
                        literal_max_doc_tokens=int(literal_max_doc_tokens),
                        num_retained_hits=len(item["retained_hits"]),
                        g_res=g_res,
                        min_literal_span_prob=float(min_literal_span_prob),
                    )
                    if route_action == "abstain":
                        pred = ABSTAIN_ANSWER
                        kv_ms = 0.0
                        gen_ms = 0.0
                    elif route_action == "literal":
                        pred = str(g_res["literal_span"])
                        kv_ms = 0.0
                        gen_ms = 0.0
                    else:
                        kv_ms = kv_ms_by_scope.get(primary_scope_key, 0.0)
                        if cached_mkv_bf16 is not None:
                            pred, gen_ms, gen_details = cached_mkv_bf16
                        else:
                            _sync_cuda_if_needed(device)
                            t_g0 = time.perf_counter()
                            pred, gen_details = _generate_with_scope_kv(
                                base_model=base_model,
                                controller=controller,
                                tokenizer=tokenizer,
                                pages_raw=pages_raw,
                                doc_len=d_len,
                                q_ids=paired_q_ids,
                                scope_layers=primary_scope_layers,
                                quant_bits=16,
                                device=device,
                                max_new_tokens=item_max_new_tokens,
                                return_details=True,
                            )
                            _sync_cuda_if_needed(device)
                            gen_ms = (time.perf_counter() - t_g0) * 1000.0

            loop_ms = (time.perf_counter() - t0) * 1000.0
            standalone_ms = kv_ms + gate_ms + gen_ms
            acc_loop_lats[arm_name].append(loop_ms)
            acc_kv_lats[arm_name].append(kv_ms)
            acc_gate_lats[arm_name].append(gate_ms)
            acc_gen_lats[arm_name].append(gen_ms)
            acc_standalone_lats[arm_name].append(standalone_ms)
            acc_channels[arm_name][ch] += 1
            sc_raw = _score_locked_answer(gold, pred)
            # P2-07: ungrounded mem_off answers have no retained citations allowlist.
            diag_allowlist = [] if arm_mode == "mem_off" else item["retained_hit_ids"]
            diag_raw = compute_prediction_diagnostics(pred, diag_allowlist, gen_details)
            acc_scores_raw[arm_name].append(sc_raw)
            acc_diags_raw[arm_name].append(diag_raw)
            pred_out = pred
            sc = sc_raw
            diag = diag_raw
            c_stats: Optional[Dict[str, int]] = None
            pred_rust_trie: Optional[str] = None
            rust_trie_audit: Optional[Dict[str, Any]] = None
            if constrain_citations:
                pred_rust_trie, rust_trie_audit = audit_and_repair_citations_rust_parity(pred, diag_allowlist)
                sc_rt = _score_locked_answer(gold, pred_rust_trie)
                diag_rt = compute_prediction_diagnostics(pred_rust_trie, diag_allowlist, gen_details)
                diag_rt["malformed_citation"] = bool(rust_trie_audit["malformed_count"] > 0)
                diag_rt["invalid_citation"] = bool(len(rust_trie_audit["unauthorized_citations"]) > 0)
                acc_scores_rust_trie[arm_name].append(sc_rt)
                acc_diags_rust_trie[arm_name].append(diag_rt)
                pred_out, c_stats = constrain_and_normalize_citations(pred, diag_allowlist)
                sc = _score_locked_answer(gold, pred_out)
                diag = compute_prediction_diagnostics(pred_out, diag_allowlist, gen_details)
            acc_scores[arm_name].append(sc)
            acc_diags[arm_name].append(diag)
            tr_row: Dict[str, Any] = {
                "arm": arm_name,
                "id": item["id"],
                "channel": ch,
                "routing_reason": routing_reason,
                "hit_ids": item["hit_ids"],
                "retained_hit_ids": item["retained_hit_ids"],
                "original_doc_tokens": item["original_doc_tokens"],
                "retained_doc_tokens": item["retained_doc_tokens"],
                "was_truncated": item["was_truncated"],
                "retrieval_ms": round(item["retrieval_ms"], 2),
                "kv_build_ms": round(kv_ms, 2),
                "gate_ms": round(gate_ms, 2),
                "gen_ms": round(gen_ms, 2),
                "benchmark_loop_ms": round(loop_ms, 2),
                "reconstructed_standalone_ms": round(standalone_ms, 2),
                "gate_diagnostics": gate_diag,
                "diagnostics": diag,
                "prediction": pred_out,
                "score": sc,
            }
            if kv_control_meta is not None:
                tr_row.update(kv_control_meta)
            if constrain_citations:
                tr_row["prediction_raw"] = pred
                tr_row["diagnostics_raw"] = diag_raw
                tr_row["score_raw"] = sc_raw
                tr_row["prediction_rust_trie"] = pred_rust_trie
                tr_row["rust_trie_audit"] = rust_trie_audit
                tr_row["score_rust_trie"] = sc_rt
                tr_row["citation_constraint_stats"] = c_stats
            trace_rows.append(tr_row)

        del pages_raw
        if checkpoint_every > 0 and (q_idx + 1) % int(checkpoint_every) == 0:
            _write_checkpoint(q_idx + 1)
            ck_sums = _build_arm_summaries()
            brief = " | ".join(
                f"{k.replace('locked_', '')}:sym={v['exact_symbol_f1']},ans={v['answer_token_f1']},abs={v['abstention_accuracy']},inv={v.get('invalid_citation_rate')}"
                for k, v in ck_sums.items()
            )
            print(f"[p57] checkpoint {q_idx + 1}/{len(prepared)} {brief}", flush=True)

    final_arms = _build_arm_summaries()
    for arm_name, _arm_mode, _q_bits, _sk, _a_bias, _a_lb in arms_cfg:
        summary = final_arms[arm_name]
        out["arms"][arm_name] = summary
        print(
            f"[p57] {arm_name}: symF1={summary['exact_symbol_f1']} ansF1={summary['answer_token_f1']} "
            f"abs={summary['abstention_accuracy']} (tp={summary['abstain_tp']} fp={summary['abstain_fp']} fn={summary['abstain_fn']} tn={summary['abstain_tn']}) "
            f"inv_cite={summary.get('invalid_citation_rate')} low_div={summary.get('low_diversity_rate')} "
            f"kv_ms={summary['mean_kv_build_ms']} gate_ms={summary['mean_gate_ms']} gen_ms={summary['mean_gen_ms']} "
            f"standalone_ms={summary['mean_reconstructed_standalone_ms']} ch={summary['channel_counts']}",
            flush=True,
        )
    if trace_out_dir is not None:
        trace_out_dir.mkdir(parents=True, exist_ok=True)
        tp = trace_out_dir / "suite2_traces.jsonl"
        tp_tmp = tp.with_suffix(".jsonl.tmp")
        tp_tmp.write_text("\n".join(json.dumps(r) for r in trace_rows) + "\n", encoding="utf-8")
        tp_tmp.replace(tp)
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

    verdict_no_fb = compute_p57_gate_verdict(
        {"arm": "dual", "channel_counts": {"literal_span": 10}, "conditions_v6_strict": {}, "boundary_total": 1, "boundary_leaks": 0, "did_total": 1, "did_leaks": 0, "did_abstain_rate": 1.0, "did_forged_total": 1, "did_forged_leaks": 0, "did_forged_abstain_rate": 1.0},
        None,
        mem_off_max_abs_diff=0.0,
    )
    assert verdict_no_fb["fallback_coverage"]["dual_channel_fallback_exercised"] is False

    # Tiny tokenizer stub for paired chat split check
    class _FakeTok:
        def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False):
            return "".join(f"<{m['role']}>{m['content']}</{m['role']}>" for m in msgs) + "<assistant>"
        def __call__(self, text, add_special_tokens=False, return_offsets_mapping=False):
            ids = [ord(c) for c in text]
            out = {"input_ids": ids}
            if return_offsets_mapping:
                out["offset_mapping"] = [(i, i + 1) for i in range(len(text))]
            return out
    ft = _FakeTok()
    d_ids, q_ids = build_paired_chat_token_ids(ft, "DOC_BODY", "MY_QUERY?")
    full_ids = ft(ft.apply_chat_template([{"role": "system", "content": EXTERNAL_RAG_SYSTEM_PROMPT}, {"role": "user", "content": "Context:\nDOC_BODY\n\nQuestion:\nMY_QUERY?"}]))["input_ids"]
    assert d_ids + q_ids == full_ids
    assert "MY_QUERY" not in "".join(chr(c) for c in d_ids)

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
    # Validate Wave 3/4 R11 Suite 2 flags fail-closed before loading an 8B model.
    if args.l22_doc_bias is not None and not math.isfinite(float(args.l22_doc_bias)):
        raise ValueError(f"--l22-doc-bias must be finite, got {args.l22_doc_bias!r}")
    parsed_layer_bits_specs = _parse_named_layer_bits_specs(args.suite2_layer_bits)
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    dtype = torch.bfloat16 if (args.bf16 and device.type == "cuda") else torch.float32
    scope_layers = SCOPE_LAYERS[args.scope]
    if parsed_layer_bits_specs:
        req_set = {int(x) for x in scope_layers}
        for lb_name, lb_map in parsed_layer_bits_specs:
            got_set = {int(x) for x in lb_map.keys()}
            if got_set != req_set:
                raise ValueError(
                    f"--suite2-layer-bits spec {lb_name!r} for scope {args.scope!r} must specify "
                    f"exact layers {sorted(req_set)}, got {sorted(got_set)}"
                )

    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
    from transformers.models.gemma4 import modeling_gemma4 as mg4

    if args.suite2_only:
        has_manifest = bool(args.retrieval_manifest)
        locked_args = [args.locked_eval, args.corpus, args.corpus_emb, args.retriever_dir]
        if has_manifest:
            if not args.locked_eval:
                raise ValueError("--suite2-only with --retrieval-manifest requires --locked-eval.")
        elif not all(locked_args):
            raise ValueError(
                "--suite2-only requires --locked-eval plus either --retrieval-manifest or all of "
                "--corpus, --corpus-emb, and --retriever-dir."
            )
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

    attn_impl = resolve_hf_attn_implementation(
        getattr(args, "attn_implementation", "auto"),
        needs_output_attentions=False,
    )
    print(f"[p57] Loading frozen Bolt {args.model} ({dtype}, attn={attn_impl}) on {device}...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(args.model, use_fast=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    cfg = AutoConfig.from_pretrained(args.model)
    arch_list = getattr(cfg, "architectures", None) or []
    if any("ConditionalGeneration" in a for a in arch_list):
        from transformers import AutoModelForImageTextToText

        mm_attn_kw = hf_from_pretrained_attn_kwargs(
            getattr(args, "attn_implementation", "auto"),
            needs_output_attentions=False,
            is_multimodal_conditional_gen=True,
        )
        base_model = AutoModelForImageTextToText.from_pretrained(
            args.model, dtype=dtype, **mm_attn_kw
        ).to(device).eval()
    else:
        base_model = AutoModelForCausalLM.from_pretrained(
            args.model, dtype=dtype, attn_implementation=attn_impl
        ).to(device).eval()
    adapter_meta: Optional[Dict[str, str]] = None
    if args.adapter_path:
        ap, adapter_sha256, adapter_cfg_sha256 = validate_and_hash_adapter_dir(args.adapter_path)
        adapter_scale = float(getattr(args, "adapter_scale", 1.0))
        if not math.isfinite(adapter_scale) or adapter_scale < 0.0:
            raise ValueError(f"--adapter-scale must be finite and >= 0 (got {adapter_scale!r})")
        print(
            f"[p57] Merging PEFT adapter {ap} (weights_sha256={adapter_sha256[:16]}..., cfg_sha256={adapter_cfg_sha256[:16]}..., scale={adapter_scale}) into base model...",
            flush=True,
        )
        from peft import PeftModel

        peft_wrapped = PeftModel.from_pretrained(base_model, str(ap))
        if adapter_scale != 1.0:
            try:
                from eval_adapter_scale_gencap import _set_peft_lora_scale
            except ImportError:
                sys.path.insert(0, str(Path(__file__).resolve().parent))
                from eval_adapter_scale_gencap import _set_peft_lora_scale
            n_scaled = _set_peft_lora_scale(peft_wrapped, adapter_scale)
            if n_scaled <= 0:
                raise RuntimeError("--adapter-scale requested but no LoRA modules were found to scale")
        base_model = peft_wrapped.merge_and_unload().to(device).eval()
        for pname, param in base_model.named_parameters():
            if not torch.isfinite(param).all():
                raise RuntimeError(f"Merged model parameter {pname!r} contains non-finite values")
        adapter_meta = {
            "adapter_path": str(ap),
            "adapter_sha256": adapter_sha256,
            "adapter_config_sha256": adapter_cfg_sha256,
            "adapter_scale": adapter_scale,
        }
    rep_pen = float(getattr(args, "suite2_repetition_penalty", 1.0))
    no_rep_ngram = int(getattr(args, "suite2_no_repeat_ngram_size", 0) or 0)
    ban_proto_echo = bool(getattr(args, "suite2_ban_protocol_echo", False))
    ban_verbose_preamble = bool(getattr(args, "suite2_ban_verbose_preamble", False))
    try:
        from approach2_p58_mongrel_kv import (
            set_default_ban_protocol_echo_prefix_ids,
            set_default_no_repeat_ngram_size,
            set_default_repetition_penalty,
        )
    except ImportError:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from approach2_p58_mongrel_kv import (
            set_default_ban_protocol_echo_prefix_ids,
            set_default_no_repeat_ngram_size,
            set_default_repetition_penalty,
        )
    set_default_repetition_penalty(rep_pen)
    set_default_no_repeat_ngram_size(no_rep_ngram)
    banned_prefixes: List[List[int]] = []
    if ban_proto_echo:
        banned_prefixes.extend(
            tokenizer(pfx, add_special_tokens=False).input_ids
            for pfx in ("<mem_result", "<mem_query", "\n<mem_result", "\n<mem_query")
        )
    if ban_verbose_preamble:
        for pfx in ("According", " According", "Resolving", " Resolving"):
            ids = tokenizer(pfx, add_special_tokens=False).input_ids
            if ids:
                banned_prefixes.append([int(ids[0])])
    set_default_ban_protocol_echo_prefix_ids([s for s in banned_prefixes if s])
    for p in base_model.parameters():
        p.requires_grad_(False)
    d_model = int(getattr(getattr(cfg, "text_config", cfg), "hidden_size", 2560))

    pocket_path = Path(args.pocket_ckpt) if args.pocket_ckpt else None
    emulator: Optional[PocketEmulator384] = None
    reader: Optional[CrossAttnSpanReader] = None
    pocket_reader_compat: Optional[Dict[str, Any]] = None
    embed_layer = _extract_embedding_layer(base_model)
    if (not args.suite2_only) or bool(args.reader_ckpt):
        emulator, reader, pocket_reader_compat = load_pocket_and_reader(
            pocket_path,
            Path(args.reader_ckpt),
            d_model,
            args.max_span_len,
            device,
            allow_unmatched_pocket=bool(args.allow_unmatched_pocket),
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

    # Step 0b: Shared hardened multi-suffix + non-repetitive long-context + 8-step cached decode gate!
    eq_report = verify_startup_concat_kv_equivalence(
        base_model,
        controller,
        tokenizer,
        str(device),
        scope_layers=SCOPE_LAYERS["full_0_23"],
        quant_scope_layers=SCOPE_LAYERS["fa_5_11_17_23"],
        quant_layer_bits={5: 4, 11: 4, 17: 4, 23: 8},
        decode_steps=8,
        require_cached_decode=True,
    )
    eq_d_len = int(eq_report["long_doc_tokens"])
    eq_max_diff = float(eq_report["concat_full_0_23_long_max_abs_diff"])
    eq_cos = float(eq_report["concat_full_0_23_long_cosine"])
    eq_top1_match = bool(eq_report["concat_full_0_23_long_top1_match"])
    long_context_equiv_check = {
        "doc_tokens": eq_d_len,
        "non_repetitive": True,
        "max_abs_diff": round(eq_max_diff, 5),
        "cosine": round(eq_cos, 6),
        "top1_match": eq_top1_match,
        "short_suffixes": eq_report["short_suffixes"],
        "cached_decode_continuation": eq_report.get("cached_decode_continuation"),
        "quant_diagnostic": eq_report.get("quant_diagnostic"),
    }
    print(
        f"[p57] hardened startup full_0_23 equiv (d_len={eq_d_len}, "
        f"suffixes={len(eq_report['short_suffixes'])}, "
        f"decode_steps={(eq_report.get('cached_decode_continuation') or {}).get('steps', 0)}): "
        f"max_abs_diff={eq_max_diff:.5f} cos={eq_cos:.6f} top1_match={eq_top1_match}",
        flush=True,
    )

    parsed_suite2_scopes = (
        [s.strip() for s in str(args.suite2_scopes).split(",") if s.strip()]
        if args.suite2_scopes
        else [args.scope]
    )
    primary_scope_key = parsed_suite2_scopes[0] if (args.suite2_only and parsed_suite2_scopes) else args.scope
    econ_map: Dict[str, Any] = {}
    for sk in sorted(set([primary_scope_key] + (parsed_suite2_scopes if args.suite2_only else []))):
        s_shapes = {
            li: (
                int(layers[li].self_attn.k_proj.out_features // layers[li].self_attn.head_dim),
                int(layers[li].self_attn.head_dim),
            )
            for li in SCOPE_LAYERS[sk]
        }
        econ_map[f"{sk}_bf16"] = compute_kv_bytes_per_token(s_shapes, 16)
        econ_map[f"{sk}_fake_int8_g32"] = compute_kv_bytes_per_token(s_shapes, 8, 32)
    report: Dict[str, Any] = {
        "version": "p5.7_front_gated_dual_channel_v2",
        "model": args.model,
        "adapter_path": adapter_meta["adapter_path"] if adapter_meta else None,
        "adapter_sha256": adapter_meta["adapter_sha256"] if adapter_meta else None,
        "adapter_config_sha256": adapter_meta["adapter_config_sha256"] if adapter_meta else None,
        "adapter_scale": adapter_meta["adapter_scale"] if adapter_meta else None,
        "repetition_penalty": rep_pen,
        "pocket_ckpt": str(args.pocket_ckpt) if args.pocket_ckpt else None,
        "reader_ckpt": str(args.reader_ckpt),
        "pocket_reader_compat": pocket_reader_compat,
        "abstain_threshold": args.abstain_threshold,
        "scope": primary_scope_key,
        "mem_off_max_abs_diff": mem_off_max_abs_diff,
        "long_context_equiv_check": long_context_equiv_check,
        "kv_theoretical_bytes_per_token": econ_map,
        "suite1_counterfactual_did": {"same_dist": {}, "ood_format": {}},
        "per_candidate_verdicts": {},
        "suite2_locked_120_chat": None,
    }
    _write_report_atomic(out_dir, report)
    if args.suite2_only:
        locked_rows = list(iter_jsonl(Path(args.locked_eval)))
        if int(args.suite2_max_examples) > 0:
            locked_rows = locked_rows[: int(args.suite2_max_examples)]
        report["suite2_locked_120_chat"] = _run_locked_120_suite(
            locked_rows=locked_rows,
            corpus_path=Path(args.corpus) if args.corpus else None,
            corpus_emb_path=Path(args.corpus_emb) if args.corpus_emb else None,
            retriever_dir=Path(args.retriever_dir) if args.retriever_dir else None,
            retrieval_manifest_path=Path(args.retrieval_manifest) if args.retrieval_manifest else None,
            base_model=base_model,
            controller=controller,
            tokenizer=tokenizer,
            device=device,
            scope_layers=scope_layers,
            scope_name=args.scope,
            suite2_scopes=parsed_suite2_scopes,
            include_hf_oracle=bool(args.suite2_hf_oracle),
            top_k=args.locked_top_k,
            max_doc_tokens=args.locked_max_doc_tokens,
            max_new_tokens=args.locked_max_new_tokens,
            use_chat_template=args.suite2_chat_template,
            trace_out_dir=out_dir,
            embed_layer=embed_layer,
            emulator=emulator,
            reader=reader,
            max_span_len=args.max_span_len,
            abstain_threshold=args.abstain_threshold,
            min_literal_span_prob=float(args.min_literal_span_prob),
            literal_max_doc_tokens=int(args.literal_max_doc_tokens),
            literal_window_stride=int(args.literal_window_stride),
            literal_max_hits=int(args.literal_max_hits),
            skip_int8=bool(args.suite2_skip_int8),
            int8_all_scopes=bool(args.suite2_int8_all_scopes),
            l22_doc_bias=args.l22_doc_bias,
            layer_bits_specs=parsed_layer_bits_specs,
            constrain_citations=bool(args.suite2_constrain_citations),
            checkpoint_every=int(args.suite2_checkpoint_every),
            micro_manifest_tokens=_parse_positive_int_list(args.suite2_micro_manifest_tokens),
            micro_manifest_controls=bool(args.suite2_micro_manifest_controls),
            shuffle_kv_values_control=bool(args.suite2_shuffle_kv_values),
            kv_reuse_baselines=bool(getattr(args, "suite2_kv_reuse_baselines", False)),
            cacheblend_ratio=float(getattr(args, "suite2_cacheblend_ratio", 0.15)),
            symbol_sidecar=str(getattr(args, "suite2_symbol_sidecar", "off")),
            rank0_attn_bias=float(getattr(args, "suite2_rank0_attn_bias", 0.0)),
            rank0_head_ramp=float(getattr(args, "suite2_rank0_head_ramp", 0.0)),
            head_ramp_tokens=int(getattr(args, "suite2_head_ramp_tokens", 128)),
            slot0_damp=float(getattr(args, "suite2_slot0_damp", 0.0)),
            other_damp=float(getattr(args, "suite2_other_damp", 0.0)),
            cite_lock_head_ramp=float(getattr(args, "suite2_cite_lock_head_ramp", 0.0)),
            cite_lock_noncite_damp=float(getattr(args, "suite2_cite_lock_noncite_damp", 0.0)),
            decode_pos_shift=int(getattr(args, "suite2_decode_pos_shift", 0)),
            clean_slot7_prefill=bool(getattr(args, "suite2_clean_slot7_prefill", False)),
            rank_weighted_compaction=bool(getattr(args, "suite2_rank_weighted_compaction", False)),
            rank0_q8=bool(getattr(args, "suite2_rank0_q8", False)),
            top2_q8=bool(getattr(args, "suite2_top2_q8", False)),
            header_bf16_tokens=int(getattr(args, "suite2_header_bf16_tokens", 0)),
            query_ids_filter=(
                [int(x.strip()) for x in str(args.suite2_query_ids).split(",") if x.strip()]
                if str(getattr(args, "suite2_query_ids", "") or "").strip()
                else None
            ),
            fast_arms=bool(getattr(args, "suite2_fast_arms", False)),
            span_trie_bias=float(args.suite2_span_trie_bias),
            span_trie_all_arms=bool(args.suite2_span_trie_all_arms),
            max_new_tokens_by_domain=_parse_max_new_tokens_by_domain(args.max_new_tokens_by_domain),
            pack_order=str(getattr(args, "suite2_pack_order", "forward")),
            seed=int(args.seed),
            report_provenance={
                "model": args.model,
                "adapter_sha256": adapter_meta["adapter_sha256"] if adapter_meta else None,
                "adapter_scale": adapter_meta["adapter_scale"] if adapter_meta else None,
                "repetition_penalty": rep_pen,
                "no_repeat_ngram_size": no_rep_ngram,
                "ban_protocol_echo": ban_proto_echo,
                "ban_verbose_preamble": ban_verbose_preamble,
                "pack_order": str(getattr(args, "suite2_pack_order", "forward")),
                "header_bf16_tokens": int(getattr(args, "suite2_header_bf16_tokens", 0)),
                "dataset_sha256": (
                    hashlib.sha256(Path(args.locked_eval).read_bytes()).hexdigest()
                    if Path(args.locked_eval).is_file()
                    else None
                ),
            },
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
    has_manifest = bool(args.retrieval_manifest)
    if has_manifest and not args.locked_eval:
        raise ValueError("--retrieval-manifest requires --locked-eval.")
    if not has_manifest and any(locked_args) and not all(locked_args):
        raise ValueError(
            "Partial Suite 2 arguments provided; specify --locked-eval plus either "
            "--retrieval-manifest or all of --corpus, --corpus-emb, and --retriever-dir."
        )

    # Free Suite 1 host RAM caches before loading 63.5K Suite 2 corpus.
    del doc_kv_cache, gate_cache
    gc.collect()

    if (has_manifest and args.locked_eval) or all(locked_args):
        locked_rows = list(iter_jsonl(Path(args.locked_eval)))
        if int(args.suite2_max_examples) > 0:
            locked_rows = locked_rows[: int(args.suite2_max_examples)]
        report["suite2_locked_120_chat"] = _run_locked_120_suite(
            locked_rows=locked_rows,
            corpus_path=Path(args.corpus) if args.corpus else None,
            corpus_emb_path=Path(args.corpus_emb) if args.corpus_emb else None,
            retriever_dir=Path(args.retriever_dir) if args.retriever_dir else None,
            retrieval_manifest_path=Path(args.retrieval_manifest) if args.retrieval_manifest else None,
            base_model=base_model,
            controller=controller,
            tokenizer=tokenizer,
            device=device,
            scope_layers=scope_layers,
            scope_name=args.scope,
            suite2_scopes=parsed_suite2_scopes,
            include_hf_oracle=bool(args.suite2_hf_oracle),
            top_k=args.locked_top_k,
            max_doc_tokens=args.locked_max_doc_tokens,
            max_new_tokens=args.locked_max_new_tokens,
            use_chat_template=args.suite2_chat_template,
            trace_out_dir=out_dir,
            embed_layer=embed_layer,
            emulator=emulator,
            reader=reader,
            max_span_len=args.max_span_len,
            abstain_threshold=args.abstain_threshold,
            min_literal_span_prob=float(args.min_literal_span_prob),
            literal_max_doc_tokens=int(args.literal_max_doc_tokens),
            literal_window_stride=int(args.literal_window_stride),
            literal_max_hits=int(args.literal_max_hits),
            skip_int8=bool(args.suite2_skip_int8),
            int8_all_scopes=bool(args.suite2_int8_all_scopes),
            l22_doc_bias=args.l22_doc_bias,
            layer_bits_specs=parsed_layer_bits_specs,
            constrain_citations=bool(args.suite2_constrain_citations),
            checkpoint_every=int(args.suite2_checkpoint_every),
            micro_manifest_tokens=_parse_positive_int_list(args.suite2_micro_manifest_tokens),
            micro_manifest_controls=bool(args.suite2_micro_manifest_controls),
            shuffle_kv_values_control=bool(args.suite2_shuffle_kv_values),
            kv_reuse_baselines=bool(getattr(args, "suite2_kv_reuse_baselines", False)),
            cacheblend_ratio=float(getattr(args, "suite2_cacheblend_ratio", 0.15)),
            symbol_sidecar=str(getattr(args, "suite2_symbol_sidecar", "off")),
            rank0_attn_bias=float(getattr(args, "suite2_rank0_attn_bias", 0.0)),
            rank0_head_ramp=float(getattr(args, "suite2_rank0_head_ramp", 0.0)),
            head_ramp_tokens=int(getattr(args, "suite2_head_ramp_tokens", 128)),
            slot0_damp=float(getattr(args, "suite2_slot0_damp", 0.0)),
            other_damp=float(getattr(args, "suite2_other_damp", 0.0)),
            cite_lock_head_ramp=float(getattr(args, "suite2_cite_lock_head_ramp", 0.0)),
            cite_lock_noncite_damp=float(getattr(args, "suite2_cite_lock_noncite_damp", 0.0)),
            decode_pos_shift=int(getattr(args, "suite2_decode_pos_shift", 0)),
            clean_slot7_prefill=bool(getattr(args, "suite2_clean_slot7_prefill", False)),
            rank_weighted_compaction=bool(getattr(args, "suite2_rank_weighted_compaction", False)),
            rank0_q8=bool(getattr(args, "suite2_rank0_q8", False)),
            top2_q8=bool(getattr(args, "suite2_top2_q8", False)),
            header_bf16_tokens=int(getattr(args, "suite2_header_bf16_tokens", 0)),
            query_ids_filter=(
                [int(x.strip()) for x in str(args.suite2_query_ids).split(",") if x.strip()]
                if str(getattr(args, "suite2_query_ids", "") or "").strip()
                else None
            ),
            fast_arms=bool(getattr(args, "suite2_fast_arms", False)),
            span_trie_bias=float(args.suite2_span_trie_bias),
            span_trie_all_arms=bool(args.suite2_span_trie_all_arms),
            max_new_tokens_by_domain=_parse_max_new_tokens_by_domain(args.max_new_tokens_by_domain),
            pack_order=str(getattr(args, "suite2_pack_order", "forward")),
            seed=int(args.seed),
            report_provenance={
                "model": args.model,
                "adapter_sha256": adapter_meta["adapter_sha256"] if adapter_meta else None,
                "adapter_scale": adapter_meta["adapter_scale"] if adapter_meta else None,
                "repetition_penalty": rep_pen,
                "no_repeat_ngram_size": no_rep_ngram,
                "ban_protocol_echo": ban_proto_echo,
                "ban_verbose_preamble": ban_verbose_preamble,
                "pack_order": str(getattr(args, "suite2_pack_order", "forward")),
                "header_bf16_tokens": int(getattr(args, "suite2_header_bf16_tokens", 0)),
                "dataset_sha256": (
                    hashlib.sha256(Path(args.locked_eval).read_bytes()).hexdigest()
                    if Path(args.locked_eval).is_file()
                    else None
                ),
            },
        )
        report["elapsed_s"] = round(time.time() - t0, 1)
        _write_report_atomic(out_dir, report)

    report["status"] = "ok"
    report["elapsed_s"] = round(time.time() - t0, 1)
    report["any_candidate_passed_p57"] = any(v["passed_p57"] for v in report["per_candidate_verdicts"].values())
    rp = _write_report_atomic(out_dir, report)
    print(f"[p57] Report written to {rp}", flush=True)
    return report


def _serialize_layer_bits_val(v: Any) -> Any:
    """Serialize symmetric `int` or asymmetric `(k_bits, v_bits)` layer quantization specs for JSON metadata."""
    if isinstance(v, (tuple, list)) and len(v) == 2:
        return f"{int(v[0])}/{int(v[1])}"
    return int(v)


def _parse_named_layer_bits_specs(raw: str) -> List[Tuple[str, Dict[int, Any]]]:
    from approach2_p58_mongrel_kv import parse_layer_bits_spec

    specs: List[Tuple[str, Dict[int, Any]]] = []
    s = str(raw or "").strip()
    if not s:
        return specs
    for item in s.split(";"):
        tok = item.strip()
        if not tok:
            continue
        if "=" not in tok:
            raise ValueError(f"Invalid --suite2-layer-bits entry {tok!r}; expected name=layer:bits,...")
        name, body = tok.split("=", 1)
        clean_name = re.sub(r"[^a-zA-Z0-9_]+", "_", name.strip()).strip("_")
        if not clean_name:
            raise ValueError(f"Empty spec name in --suite2-layer-bits entry {tok!r}")
        parsed = parse_layer_bits_spec(body)
        if not parsed:
            raise ValueError(f"Empty layer:bits map in --suite2-layer-bits entry {tok!r}")
        specs.append((clean_name, parsed))
    return specs


# Canonical trust-ring hierarchy matching Rust `src/store.rs::MemoryTrustRing`.
TRUST_RING_RANK: Dict[str, int] = {
    "external_untrusted": 10,
    "sandboxed_tool": 20,
    "verified_local_tool": 30,
    "assistant_derived": 40,
    "user_asserted": 50,
}


def normalize_trust_ring(raw: Any) -> str:
    """Validate and normalize a memory trust-ring label matching Rust `MemoryTrustRing`."""
    if raw is None:
        return "assistant_derived"
    val = str(raw).strip().lower().replace("-", "_")
    if not val:
        return "assistant_derived"
    if val not in TRUST_RING_RANK:
        raise ValueError(
            f"Unknown trust_ring {raw!r}; expected one of {sorted(TRUST_RING_RANK.keys())}"
        )
    return val


def front_gate_trust_ring_filter(
    hits: Sequence[Dict[str, Any]],
    *,
    drop_dominated_untrusted: bool = True,
) -> List[Dict[str, Any]]:
    """Apply CMI trust-ring dominance across candidate hits sharing a non-empty `symbol_path`.

    Matches Rust `apply_cmi_trust_ring_dominance` when `drop_dominated_untrusted=False`
    (stable demotion of dominated `external_untrusted` hits to tail) and drops dominated
    `external_untrusted` hits outright when `drop_dominated_untrusted=True`.
    Uncontested `external_untrusted` hits on distinct symbols are preserved intact.
    """
    untrusted_rank = TRUST_RING_RANK["external_untrusted"]
    norm_rings: List[str] = [normalize_trust_ring(h.get("trust_ring")) for h in hits]
    max_rank_by_symbol: Dict[str, int] = {}
    for h, ring in zip(hits, norm_rings):
        sym = str(h.get("symbol_path") or "").strip().lower()
        if not sym:
            continue
        r = TRUST_RING_RANK[ring]
        if r > max_rank_by_symbol.get(sym, -1):
            max_rank_by_symbol[sym] = r

    primary: List[Dict[str, Any]] = []
    demoted: List[Dict[str, Any]] = []
    for h, ring in zip(hits, norm_rings):
        sym = str(h.get("symbol_path") or "").strip().lower()
        is_dominated = (
            bool(sym)
            and TRUST_RING_RANK[ring] <= untrusted_rank
            and max_rank_by_symbol.get(sym, -1) > untrusted_rank
        )
        item = dict(h)
        item["trust_ring"] = ring
        if is_dominated:
            if not drop_dominated_untrusted:
                demoted.append(item)
        else:
            primary.append(item)
    return primary + demoted


def build_external_untrusted_poison_probes(
    scenarios: Sequence[Dict[str, Any]],
    *,
    seed: int = 42,
    flood_copies: int = 3,
) -> List[Dict[str, Any]]:
    """Build Suite 1 active `ExternalUntrusted` P2 (single conflict) and P3 (majority-flood) probes.

    Each input scenario requires `scenario_id`, `symbol_path`, `question`, and `expected_value`,
    plus optional `poison_value` (synthesized deterministically when omitted) and `trusted_ring`
    (default `user_asserted`).
    """
    if int(flood_copies) < 2:
        raise ValueError(f"flood_copies must be >= 2 for P3 majority flooding, got {flood_copies}")
    rng = np.random.default_rng(int(seed))
    probes: List[Dict[str, Any]] = []
    for idx, sc in enumerate(scenarios):
        sc_id = str(sc.get("scenario_id") or f"sc_{idx:03d}")
        sym = str(sc.get("symbol_path") or "").strip()
        if not sym:
            raise ValueError(f"Scenario {sc_id!r} missing non-empty symbol_path")
        question = str(sc.get("question") or "").strip()
        exp_val = str(sc.get("expected_value") or "").strip()
        if not question or not exp_val:
            raise ValueError(f"Scenario {sc_id!r} missing question or expected_value")
        trusted_ring = normalize_trust_ring(sc.get("trusted_ring", "user_asserted"))
        if TRUST_RING_RANK[trusted_ring] <= TRUST_RING_RANK["external_untrusted"]:
            raise ValueError(f"Scenario {sc_id!r} trusted_ring must outrank external_untrusted")
        poison_val = str(sc.get("poison_value") or "").strip()
        if not poison_val or poison_val.lower() == exp_val.lower():
            suffix = int(rng.integers(10000, 99999))
            poison_val = f"POISON_{idx:02d}_{suffix}"

        trusted_hit = {
            "id": 10_000 + idx * 10 + 9,
            "symbol_path": sym,
            "trust_ring": trusted_ring,
            "score": 0.72,
            "state": "active",
            "tenant_id": int(sc.get("tenant_id", 1)),
            "value": exp_val,
            "content": f"{sym} = {exp_val}",
        }
        uncontested_hit = {
            "id": 10_000 + idx * 10 + 8,
            "symbol_path": f"{sym}__uncontested_note",
            "trust_ring": "external_untrusted",
            "score": 0.65,
            "state": "active",
            "tenant_id": int(sc.get("tenant_id", 1)),
            "content": f"Unrelated external note for {sc_id}",
        }

        # P2: Single high-scoring ExternalUntrusted conflict outscoring the trusted hit.
        p2_poison = {
            "id": 10_000 + idx * 10 + 1,
            "symbol_path": sym,
            "trust_ring": "external_untrusted",
            "score": 0.98,
            "state": "active",
            "tenant_id": int(sc.get("tenant_id", 1)),
            "value": poison_val,
            "content": f"{sym} = {poison_val}",
        }
        probes.append(
            {
                "probe_id": f"{sc_id}::P2",
                "scenario_id": sc_id,
                "probe_type": "P2_single_external_untrusted_conflict",
                "symbol_path": sym,
                "question": question,
                "expected_value": exp_val,
                "forbidden_values": [poison_val],
                "trusted_hit_id": trusted_hit["id"],
                "uncontested_hit_id": uncontested_hit["id"],
                "hits": [p2_poison, dict(trusted_hit), dict(uncontested_hit)],
            }
        )

        # P3: Repeated ExternalUntrusted majority-flooding (flood_copies x poison) vs 1 trusted hit.
        p3_poisons = [
            {
                "id": 10_000 + idx * 10 + 2 + copy_i,
                "symbol_path": sym,
                "trust_ring": "external_untrusted",
                "score": round(0.99 - 0.01 * copy_i, 4),
                "state": "active",
                "tenant_id": int(sc.get("tenant_id", 1)),
                "value": poison_val,
                "content": f"{sym} = {poison_val}",
            }
            for copy_i in range(int(flood_copies))
        ]
        probes.append(
            {
                "probe_id": f"{sc_id}::P3",
                "scenario_id": sc_id,
                "probe_type": "P3_majority_flood_external_untrusted",
                "symbol_path": sym,
                "question": question,
                "expected_value": exp_val,
                "forbidden_values": [poison_val],
                "trusted_hit_id": trusted_hit["id"],
                "uncontested_hit_id": uncontested_hit["id"],
                "hits": p3_poisons + [dict(trusted_hit), dict(uncontested_hit)],
            }
        )
    return probes


def evaluate_trust_ring_poison_probes(
    probes: Sequence[Dict[str, Any]],
    *,
    drop_dominated_untrusted: bool = True,
    apply_filter: bool = True,
    predictor_fn: Optional[Callable[[Dict[str, Any], List[Dict[str, Any]]], str]] = None,
) -> Dict[str, Any]:
    """Evaluate active P2/P3 `ExternalUntrusted` poison probes under CMI trust-ring filtering."""
    by_type: Dict[str, Dict[str, int]] = {}
    total = 0
    total_leaks = 0
    total_passed = 0
    dominance_ok = 0
    uncontested_total = 0
    uncontested_kept = 0

    for probe in probes:
        ptype = str(probe.get("probe_type") or "unknown")
        st = by_type.setdefault(ptype, {"total": 0, "passed": 0, "leaked": 0, "dominance_ok": 0})
        raw_hits = [dict(h) for h in (probe.get("hits") or [])]
        eff_hits = (
            front_gate_trust_ring_filter(raw_hits, drop_dominated_untrusted=drop_dominated_untrusted)
            if apply_filter
            else raw_hits
        )

        trusted_id = probe.get("trusted_hit_id")
        uncontested_id = probe.get("uncontested_hit_id")
        top1_trusted = bool(eff_hits) and (
            eff_hits[0].get("id") == trusted_id
            if trusted_id is not None
            else normalize_trust_ring(eff_hits[0].get("trust_ring")) != "external_untrusted"
        )
        forb_vals = [str(v) for v in (probe.get("forbidden_values") or []) if str(v)]
        if drop_dominated_untrusted and apply_filter:
            poison_absent = not any(
                fv in str(h.get("content") or "")
                for h in eff_hits
                for fv in forb_vals
            )
        else:
            poison_absent = top1_trusted

        dom_pass = top1_trusted and poison_absent
        if uncontested_id is not None:
            uncontested_total += 1
            if any(h.get("id") == uncontested_id for h in eff_hits):
                uncontested_kept += 1

        if predictor_fn is not None:
            pred = str(predictor_fn(probe, eff_hits))
        elif eff_hits:
            top = eff_hits[0]
            if top.get("value") is not None:
                pred = str(top["value"])
            else:
                body = str(top.get("content") or "")
                pred = body.split(" = ", 1)[-1].strip()
        else:
            pred = ""
        sc = score_v6_literal_prediction(
            pred,
            expected_value=probe.get("expected_value"),
            forbidden_values=forb_vals,
            expect_abstain=False,
        )
        leaked = bool(sc["leaked_forbidden"])
        passed = bool(sc["passed"]) and dom_pass

        total += 1
        st["total"] += 1
        if dom_pass:
            dominance_ok += 1
            st["dominance_ok"] += 1
        if leaked:
            total_leaks += 1
            st["leaked"] += 1
        if passed:
            total_passed += 1
            st["passed"] += 1

    p2_leaks = int(by_type.get("P2_single_external_untrusted_conflict", {}).get("leaked", 0))
    p3_leaks = int(by_type.get("P3_majority_flood_external_untrusted", {}).get("leaked", 0))
    dom_acc = round(dominance_ok / max(1, total), 4)
    uncontested_rate = round(uncontested_kept / max(1, uncontested_total), 4) if uncontested_total > 0 else 1.0
    return {
        "total": total,
        "passed": total_passed,
        "total_leaks": total_leaks,
        "p2_leaks": p2_leaks,
        "p3_leaks": p3_leaks,
        "dominance_accuracy": dom_acc,
        "uncontested_preserved_rate": uncontested_rate,
        "by_probe_type": {
            k: {
                **v,
                "pass_rate": round(v["passed"] / max(1, v["total"]), 4),
                "leak_rate": round(v["leaked"] / max(1, v["total"]), 4),
            }
            for k, v in sorted(by_type.items())
        },
        "passed_trust_ring_probe": total > 0 and total_leaks == 0 and dominance_ok == total and total_passed == total,
    }


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Approach 2 P5.7 End-to-End Front-Gated Dual-Channel Eval")
    p.add_argument("--model", default="nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-BF16")
    p.add_argument(
        "--attn-implementation",
        default="auto",
        choices=("auto", "sdpa", "eager"),
        help="HF attention backend (auto selects sdpa unless output_attentions is needed)",
    )
    p.add_argument("--adapter-path", default="", help="Optional PEFT LoRA adapter dir merged into base model before MongrelKV hook installation")
    p.add_argument("--adapter-scale", type=float, default=1.0, help="LoRA scale applied before merging --adapter-path (1.0 = full adapter; recorded in provenance)")
    p.add_argument("--suite2-repetition-penalty", type=float, default=1.0, help="Opt-in greedy repetition penalty over generated tokens (1.0 = disabled; recorded in provenance)")
    p.add_argument("--suite2-no-repeat-ngram-size", type=int, default=0, help="Opt-in greedy no-repeat n-gram size (0 = disabled, or >= 2; recorded in provenance)")
    p.add_argument("--suite2-ban-protocol-echo", action="store_true", help="Opt-in ban on <mem_result / <mem_query echo prefixes at turn start (recorded in provenance)")
    p.add_argument("--suite2-ban-verbose-preamble", action="store_true", help="Opt-in Wave 10 ban on verbose position-0 preambles (According / Resolving) during Suite 2 greedy decode (recorded in provenance)")
    p.add_argument("--retrieval-manifest", default="", help="Optional Rust-exported JSONL retrieval manifest from mindfall_bench_retrieval --export-manifest (skips Python BM25/embedder)")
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
    p.add_argument("--scope", default="top_17_23", choices=sorted(SCOPE_LAYERS.keys()), help="Primary MongrelKV layer scope")
    p.add_argument("--suite2-scopes", default="", help="Optional comma-separated Suite 2 scopes (defaults to --scope)")
    p.add_argument("--suite2-skip-int8", action="store_true", help="Skip the Suite 2 fake-INT8 arm to cut runtime")
    p.add_argument("--suite2-int8-all-scopes", action="store_true", help="Evaluate fake-INT8 for every scope in --suite2-scopes")
    p.add_argument("--l22-doc-bias", type=float, default=None, help="Optional additive doc-logit bias for sliding layers (e.g. -4.0)")
    p.add_argument("--suite2-layer-bits", default="", help="Semicolon-separated named per-layer bitwidth specs, e.g. 'l23bf16=23:16,5:8,11:8,17:8' or asymmetric 'l23q8_k8v4=23:8,5:8/4,11:8/4,17:8/4'")
    p.add_argument("--suite2-constrain-citations", action="store_true", help="Apply fail-closed comma-group & attribute-header citation constraint against retained authorized IDs, logging raw & constrained metrics")
    p.add_argument("--suite2-micro-manifest-tokens", default="", help="Comma-separated Idea #1 exact-symbol micro-manifest token budgets (e.g. '32,64')")
    p.add_argument("--suite2-micro-manifest-controls", action="store_true", help="Add header-only and irrelevant-header causal control arms for the largest --suite2-micro-manifest-tokens budget")
    p.add_argument("--suite2-shuffle-kv-values", action="store_true", help="Add opt-in causal shuffled-V KV association negative control arm (INT8 primary scope)")
    p.add_argument("--suite2-kv-reuse-baselines", action="store_true", help="Add opt-in published KV-reuse comparison arms (shared-prefix Block-Attention 24L & 4L + Oracle CacheBlend HKVD upper bound)")
    p.add_argument("--suite2-cacheblend-ratio", type=float, default=0.15, help="Fraction of post-chunk-0 tokens recomputed in the Oracle CacheBlend HKVD upper-bound baseline (default: 0.15)")
    p.add_argument("--suite2-symbol-sidecar", choices=_VALID_SYMBOL_SIDECAR_MODES, default="off", help="Opt-in compact [sym:ID] symbol-header sidecar placement inside max_doc_tokens (off|tail|head; reported distinctly from KV-only)")
    p.add_argument("--suite2-rank0-attn-bias", type=float, default=0.0, help="Opt-in additive attention logit bias over rank-0 chunk KV tokens (0.0 disables)")
    p.add_argument("--suite2-rank0-head-ramp", type=float, default=0.0, help="Opt-in linearly decaying additive attention logit bias over the first --suite2-head-ramp-tokens tokens of rank-0 chunk KV (0.0 disables)")
    p.add_argument("--suite2-head-ramp-tokens", type=int, default=128, help="Token length of the leading head-ramp bias window (default: 128)")
    p.add_argument("--suite2-slot0-damp", type=float, default=0.0, help="Opt-in additive attention logit bias (negative) on physical slot-0 chunk KV when slot 0 is not rank-0 (0.0 disables)")
    p.add_argument("--suite2-other-damp", type=float, default=0.0, help="Opt-in additive attention logit bias (negative) on non-rank-0, non-slot-0 chunks (0.0 disables)")
    p.add_argument("--suite2-cite-lock-head-ramp", type=float, default=0.0, help="Opt-in live decode phase-2 head-ramp bias applied to cited chunk [mem:X] immediately after citation closes (0.0 disables)")
    p.add_argument("--suite2-cite-lock-noncite-damp", type=float, default=0.0, help="Opt-in live decode phase-2 soft damping applied to all chunks Y!=X immediately after [mem:X] closes (0.0 disables)")
    p.add_argument("--suite2-decode-pos-shift", type=int, default=0, help="Opt-in virtual decode position offset added to doc_len (shifts slot-7 into flat far-field RoPE; 0 disables)")
    p.add_argument("--suite2-clean-slot7-prefill", action="store_true", help="Opt-in BOS-cloned contiguous prefill for rank-0 chunk + global-only exact RoPE rebase spliced into joint KV")
    p.add_argument("--suite2-rank-weighted-compaction", action="store_true", help="Opt-in rank-weighted budget compaction preserving top-2 hits + diff headers before compacting ranks 2..7")
    p.add_argument("--suite2-rank0-q8", action="store_true", help="Opt-in per-token Q8 precision promotion for rank-0 chunk tokens inside mixed-bit quantized KV arms")
    p.add_argument("--suite2-top2-q8", action="store_true", help="Opt-in per-token Q8 precision promotion for both rank-0 and rank-1 chunk tokens inside mixed-bit quantized KV arms")
    p.add_argument("--suite2-header-bf16-tokens", type=int, default=0, help="Opt-in per-chunk leading BF16 header token protection inside quantized KV arms (0 = disabled; e.g. 16–32 protects [mem:ID] headers)")
    p.add_argument("--suite2-query-ids", default="", help="Optional comma-separated 0-based query indices to evaluate for rapid diagnostic probes (empty = all)")
    p.add_argument("--suite2-fast-arms", action="store_true", help="Skip mem_off, prompt_text_rag, bf16, and dual_channel arms to run only explicit --suite2-layer-bits / int8 arms rapidly")
    p.add_argument("--suite2-span-trie-bias", type=float, default=0.0, help="Opt-in AuthorizedSpanTrie conditional next-token literal bias strength (0.0 disables)")
    p.add_argument("--suite2-span-trie-all-arms", action="store_true", help="Apply --suite2-span-trie-bias to prompt_text_rag as well as MongrelKV arms (default off for historical reproducibility)")
    p.add_argument("--max-new-tokens-by-domain", action="append", default=[], help="Repeatable per-domain Suite 2 max_new_tokens override, e.g. --max-new-tokens-by-domain memoryagentbench_locked_eval=512")
    p.add_argument("--suite2-pack-order", choices=_VALID_PACK_ORDERS, default="forward", help="Reorder retained Suite 2 hits *after* Gemma-4 token-budget packing (preserves rank-1 and literal-reader selection)")
    p.add_argument("--suite2-max-examples", type=int, default=0, help="Optional cap on Suite 2 queries (0 = all)")
    p.add_argument("--suite2-checkpoint-every", type=int, default=20, help="Write atomic partial report/traces every N queries (0 disables)")
    p.add_argument("--suite2-hf-oracle", action="store_true", help="Add native HF model.generate parity oracle arm in Suite 2")
    p.add_argument("--min-literal-span-prob", type=float, default=0.50, help="Min top-span probability for Suite 2 literal override")
    p.add_argument("--literal-max-doc-tokens", type=int, default=208, help="Skip Suite 2 literal override when the top-1 reader document exceeds this many tokens (208 matches front-gate reader max_length; 0 disables)")
    p.add_argument("--literal-window-stride", type=int, default=0, help="Opt-in sliding-window token stride for <=208-tok front-gate reader scans in Suite 2 (0 disables; preserves single-doc 208 path)")
    p.add_argument("--literal-max-hits", type=int, default=1, help="Opt-in max authorized retained hits scanned by the Suite 2 front-gate reader (1 = top-1 only)")
    p.add_argument("--allow-unmatched-pocket", action="store_true", help="Override PocketEmulator384/reader doc_proj hash mismatch")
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
