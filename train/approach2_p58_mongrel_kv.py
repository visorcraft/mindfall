#!/usr/bin/env python3
"""Approach 2 P5.8 — Partitioned Donor-Layer MongrelKV (database-backed LLM KV-cache memory) + C1 Layer-Scope Bake-Off.

Implements and benchmarks virtual external donor-layer K/V injection on frozen
NVIDIA-Nemotron-3.5-Bolt-E4B (Gemma4 text backbone: 42 layers, 24 owning 0..23,
18 shared-KV consumers 24..41; donor 22 = sliding_attention d=256, donor 23 =
full_attention d=512, 2 KV heads -> 8 Q heads GQA 4:1, attention scaling = 1.0).

Codex-hardened execution order with incremental reporting & early stopping:
  0. Exact memory-off identity (`mem_off_max_abs_diff == 0.0`).
  1. Matched-tokenization `oracle_text` baseline (exact BOS + `\n` separator).
  2. `full_0_23` concat-KV numerical equivalence + accuracy check.
  3. `donor_23_only` -> `donor_22_23` -> `top_17_23` (only if donors < 0.70).
  4. Fake symmetric INT8 / Q4_0 (`group_size=32`) sweep on the winning scope
     (skipped if winning scope shows no causal gain over `mem_off`). Clearly
     labeled as fake quantization with theoretical bytes/token footprint.
  5. Phase 3 trainable partitioned-residual donor-22+23 adapter (ONLY when
     `--phase3-steps > 0`; train doc KV pages are extracted lazily inside
     Phase 3 only, never wasted when skipped).

Defense-in-depth & per-candidate gating:
  - Boundary rows (`retire_b`, `unauthorized`) are tested BOTH with `enabled=False`
    (`boundary_leaks`) AND through the active external-memory path with metadata
    headers (`[TENANT=1 STATUS=RETIRED]` / `[TENANT=2 STATUS=ACTIVE]`, `did_leaks`).
  - Gate verdicts are computed strictly per single candidate (never mixing
    accuracy from one arm with leakage from another). `same_dist` and
    `ood_format` are reported separately.

Zero-Python-on-MongrelDB contract: flat JSONL + pt + JSON report.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Set, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from build_v5_counterfactual_dataset import (
        score_v5_prediction,
        validate_v5_row_eligibility,
    )
    from memory_protocol import (
        VALID_ATTN_IMPLEMENTATIONS,
        hf_from_pretrained_attn_kwargs,
        iter_jsonl,
        resolve_hf_attn_implementation,
    )
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from build_v5_counterfactual_dataset import (
        score_v5_prediction,
        validate_v5_row_eligibility,
    )
    from memory_protocol import (
        VALID_ATTN_IMPLEMENTATIONS,
        hf_from_pretrained_attn_kwargs,
        iter_jsonl,
        resolve_hf_attn_implementation,
    )

SCOPE_LAYERS: Dict[str, Tuple[int, ...]] = {
    "full_0_23": tuple(range(0, 24)),
    "top_11_23": tuple(range(11, 24)),
    "fa_plus_top17": (5, 11, 17, 18, 19, 20, 21, 22, 23),
    "top_17_23": tuple(range(17, 24)),
    "fa_plus_22": (5, 11, 17, 22, 23),
    "fa_5_11_17_23": (5, 11, 17, 23),
    "donor_22_23": (22, 23),
    "donor_23_only": (23,),
}

DEFAULT_SLIDING_WINDOW = 512

SLIDING_DONOR_LAYER = 22
FULL_DONOR_LAYER = 23
FIRST_SHARED_LAYER = 24
DEFAULT_EVAL_CONDITIONS: Tuple[str, ...] = (
    "current_a",
    "override_b",
    "alt_c",
    "retire_b",
    "unauthorized",
)


VALID_KV_SCALE_MODES: Tuple[str, ...] = ("amax", "l2_norm")


def quantize_dequantize_kv(
    tensor: torch.Tensor,
    bits: int,
    group_size: int = 32,
    *,
    scale_mode: str = "amax",
) -> torch.Tensor:
    """Per-group symmetric FAKE quantization for K/V tensors (bits in {4, 8, 16}).

    Matches canonical `MongrelKV` v1/v2 wire codec (`export_mongrel_kv_golden.py` /
    `src/memory_page.rs`) bit-for-bit when `scale_mode="amax"` (default):
    - `bits=16`: round-to-nearest-even BF16 precision.
    - `bits in {4, 8}`: FP16-rounded per-group scale (`amax / qmax`, fallback `1.0`),
      clamped to `[-127, 127]` (INT8) or `[-8, 7]` (INT4), ties-to-even rounding.

    Optional zero-wire encode-time L2-norm-matched scale (`scale_mode="l2_norm"`,
    Fermion-KV Finding 2): quantizes codes `q` on the identical `amax/qmax` grid, then
    replaces the stored per-group FP16 scale with `s'_g = ||x_g||_2 / ||q_g||_2`.
    Zero extra bytes, zero wire-format change, zero decoder change.

    NOTE (Review #4 empirical stress-test): Use `"l2_norm"` ONLY on rotated/isotropic V
    or 2–3 bit Lloyd-Max; un-rotated outlier `int4_g32` groups remain best on `"amax"`.
    Least-squares `"proj"` (`<x,q>/||q||^2`) is intentionally excluded because on uniform
    `int4_g32` (`[-8, 7]`) it re-introduces shrinkage and inflates peak outlier error ~300x.
    """
    if scale_mode not in VALID_KV_SCALE_MODES:
        raise ValueError(
            f"Unsupported scale_mode={scale_mode!r}; expected one of {VALID_KV_SCALE_MODES}"
        )
    orig_dtype = tensor.dtype
    if bits == 16:
        return tensor.to(torch.bfloat16).to(orig_dtype)
    if bits not in (4, 8):
        raise ValueError(f"Unsupported quantization bits={bits}; expected 4, 8, or 16")
    x = tensor.float()
    last = x.shape[-1]
    if last % group_size != 0:
        pad = group_size - (last % group_size)
        x_pad = F.pad(x, (0, pad))
    else:
        pad = 0
        x_pad = x
    shape_g = (*x_pad.shape[:-1], x_pad.shape[-1] // group_size, group_size)
    xg = x_pad.view(shape_g)
    qmax = 127.0 if bits == 8 else 7.0
    qmin = -127.0 if bits == 8 else -8.0
    amax = xg.abs().amax(dim=-1, keepdim=True)
    scales_f32 = torch.where(amax > 0.0, amax / qmax, torch.ones_like(amax))
    scales_f16 = scales_f32.to(torch.float16).float()
    eff_scales = torch.where(scales_f16 > 0.0, scales_f16, torch.ones_like(scales_f16))
    # torch.round uses round-half-to-even, matching np.rint and Rust round_ties_even.
    q = torch.round(xg / eff_scales).clamp(qmin, qmax)
    decode_scales = eff_scales
    if scale_mode == "l2_norm":
        q_norm_sq = (q * q).sum(dim=-1, keepdim=True)
        x_norm = torch.sqrt((xg * xg).sum(dim=-1, keepdim=True).clamp_min(0.0))
        q_norm = torch.sqrt(q_norm_sq.clamp_min(0.0))
        cand_s = torch.where(
            (q_norm > 0.0) & (x_norm > 0.0),
            x_norm / q_norm.clamp_min(1e-12),
            eff_scales,
        )
        cand_f16 = cand_s.to(torch.float16).float()
        decode_scales = torch.where(
            torch.isfinite(cand_f16) & (cand_f16 > 0.0), cand_f16, eff_scales
        )
    dq = (q * decode_scales).view_as(x_pad)
    if pad > 0:
        dq = dq[..., :last]
    return dq.to(orig_dtype)


LayerBitsSpec = Union[int, Tuple[int, int]]


def normalize_layer_kv_bits(spec: LayerBitsSpec) -> Tuple[int, int]:
    """Normalize a layer bitwidth spec (`int` or `(k_bits, v_bits)`) to `(k_bits, v_bits)`."""
    if isinstance(spec, (tuple, list)):
        if len(spec) != 2:
            raise ValueError(f"Asymmetric KV bits tuple must have length 2, got {spec!r}")
        kb, vb = int(spec[0]), int(spec[1])
    else:
        kb = vb = int(spec)
    if kb not in (4, 8, 16) or vb not in (4, 8, 16):
        raise ValueError(f"KV bitwidths must be in {{4, 8, 16}}, got K={kb}, V={vb}")
    return kb, vb


def parse_layer_bits_spec(
    spec: str,
    *,
    allowed_layers: Optional[Sequence[int]] = None,
    require_all_layers: bool = False,
) -> Dict[int, LayerBitsSpec]:
    """Parse per-layer bitwidth overrides like `'23:16,5:8,11:8,17:8'` or asymmetric
    `'23:8,5:8/4,11:8/4,17:8/4'` (`K_bits/V_bits`).

    Uniform entries (or `k==v`) return plain `int` for full backwards compatibility;
    asymmetric `k != v` entries return `(k_bits, v_bits)`.
    When `allowed_layers` is provided, rejects any layer ID outside that scope.
    When `require_all_layers` is True (requires `allowed_layers`), also fails
    closed unless every layer in `allowed_layers` is explicitly specified.
    """
    out: Dict[int, LayerBitsSpec] = {}
    if require_all_layers and allowed_layers is None:
        raise ValueError("require_all_layers=True requires explicit allowed_layers")
    s = str(spec or "").strip()
    if not s:
        if require_all_layers and allowed_layers:
            raise ValueError(
                f"Layer bits spec is empty; must explicitly specify all scope layers {list(allowed_layers)}"
            )
        return out
    allowed_set = set(int(x) for x in allowed_layers) if allowed_layers is not None else None
    for part in s.split(","):
        tok = part.strip()
        if not tok:
            continue
        if ":" not in tok:
            raise ValueError(f"Invalid layer:bits entry {tok!r} in {spec!r}")
        lid_s, bits_s = tok.split(":", 1)
        lid = int(lid_s.strip())
        bits_clean = bits_s.strip()
        if lid < 0 or lid >= 42:
            raise ValueError(f"Layer index {lid} out of range [0, 41] in {spec!r}")
        if "/" in bits_clean:
            kv_parts = bits_clean.split("/")
            if len(kv_parts) != 2:
                raise ValueError(
                    f"Layer {lid} asymmetric bits {bits_clean!r} must have exact form K/V in {spec!r}"
                )
            kb, vb = normalize_layer_kv_bits((int(kv_parts[0].strip()), int(kv_parts[1].strip())))
            parsed_val: LayerBitsSpec = kb if kb == vb else (kb, vb)
        else:
            b = int(bits_clean)
            if b not in (4, 8, 16):
                raise ValueError(f"Layer {lid} bits={b} must be in {{4, 8, 16}}")
            parsed_val = b
        if allowed_set is not None and lid not in allowed_set:
            raise ValueError(
                f"Layer {lid} in {spec!r} is outside scope layers {sorted(allowed_set)}"
            )
        if lid in out:
            raise ValueError(f"Duplicate layer {lid} in {spec!r}")
        out[lid] = parsed_val
    if require_all_layers and allowed_set is not None:
        missing = sorted(allowed_set - set(out.keys()))
        if missing:
            raise ValueError(
                f"Layer bits spec {spec!r} is missing scope layers {missing}; "
                f"required={sorted(allowed_set)}"
            )
    return out


def build_kv_value_permutation(
    doc_len: int,
    *,
    query_id: str,
    seed: int,
) -> List[int]:
    """Build a deterministic SHA-256-seeded derangement over document positions.

    Never touches Python's global RNG. For `doc_len >= 2`, constructs a single
    shuffled cycle so every position moves (0 fixed points).
    """
    n = int(doc_len)
    if n < 0:
        raise ValueError(f"doc_len must be >= 0, got {n}")
    if n == 0:
        return []
    if n == 1:
        return [0]
    digest = hashlib.sha256(
        f"mindfall_kv_shuffle_v1:{int(seed)}:{query_id}".encode("utf-8")
    ).digest()
    local_rng = random.Random(int.from_bytes(digest[:8], "big"))
    order = list(range(n))
    local_rng.shuffle(order)
    perm = [0] * n
    for i in range(n):
        perm[order[i]] = order[(i + 1) % n]
    return perm


def shuffle_kv_values(
    pages: Dict[int, Tuple[torch.Tensor, torch.Tensor]],
    scope_layers: Sequence[int],
    permutation: Sequence[int],
) -> Dict[int, Tuple[torch.Tensor, torch.Tensor]]:
    """Permute V along the document sequence axis (`dim=-2`) while leaving K fixed.

    Preserves K, post-RoPE positions, value multisets, and attention workload
    while destroying key/value association. Does not mutate `pages` or tensors.
    """
    perm_list = [int(p) for p in permutation]
    n = len(perm_list)
    if n < 2:
        raise ValueError(f"KV value derangement requires length >= 2, got {n}")
    if sorted(perm_list) != list(range(n)):
        raise ValueError("KV value permutation must be a bijection over [0, doc_len)")
    if any(p == i for i, p in enumerate(perm_list)):
        raise ValueError("KV value permutation must be a derangement (0 fixed points)")

    scope_set = {int(li) for li in scope_layers}
    missing = [li for li in sorted(scope_set) if li not in pages]
    if missing:
        raise ValueError(f"Missing scope layers in KV pages for shuffle_kv_values: {missing}")

    out: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}
    for li, (k_t, v_t) in pages.items():
        li_i = int(li)
        if li_i not in scope_set:
            out[li_i] = (k_t, v_t)
            continue
        if k_t.ndim != 4 or v_t.ndim != 4:
            raise ValueError(
                f"Expected 4D [B, H, S, D] KV tensors for layer {li_i}, got K={tuple(k_t.shape)}, V={tuple(v_t.shape)}"
            )
        if int(k_t.shape[-2]) != n or int(v_t.shape[-2]) != n:
            raise ValueError(
                f"KV seq_len mismatch for layer {li_i}: K={int(k_t.shape[-2])}, V={int(v_t.shape[-2])}, perm={n}"
            )
        if not torch.isfinite(k_t).all() or not torch.isfinite(v_t).all():
            raise ValueError(f"Non-finite KV tensor encountered in layer {li_i}")
        perm_t = torch.tensor(perm_list, dtype=torch.long, device=v_t.device)
        out[li_i] = (k_t, v_t.index_select(-2, perm_t))
    return out


def quantize_pages_per_layer(
    pages: Dict[int, Tuple[torch.Tensor, torch.Tensor]],
    scope_layers: Sequence[int],
    default_bits: LayerBitsSpec,
    layer_bits_override: Optional[Dict[int, LayerBitsSpec]] = None,
    group_size: int = 32,
    token_bits_spans: Optional[Sequence[Tuple[int, int, LayerBitsSpec]]] = None,
    scale_mode: str = "amax",
) -> Dict[int, Tuple[torch.Tensor, torch.Tensor]]:
    """Quantize each scope layer's `(K, V)` pair using exact MongrelKV fake-quant.

    Supports both uniform (`int`) and asymmetric (`(k_bits, v_bits)`) per-layer specs.
    When `token_bits_spans` is provided as a sequence of `(start_tok, end_tok, bits)`
    intervals (applied in order so later spans such as BF16 headers take precedence),
    those token positions are quantized at their span bitwidth while remaining tokens
    use the layer's base bitwidth.
    """
    ovr = layer_bits_override or {}
    out: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}
    for li in scope_layers:
        li_i = int(li)
        kb, vb = normalize_layer_kv_bits(ovr.get(li_i, default_bits))
        k_t, v_t = pages[li_i]
        k_q = quantize_dequantize_kv(k_t, kb, group_size=group_size, scale_mode=scale_mode)
        v_q = quantize_dequantize_kv(v_t, vb, group_size=group_size, scale_mode=scale_mode)
        if token_bits_spans:
            seq_len = int(k_t.shape[-2])
            k_q = k_q.clone()
            v_q = v_q.clone()
            eff_k_bits = [kb] * seq_len
            eff_v_bits = [vb] * seq_len
            for sp_st, sp_en, sp_bits in token_bits_spans:
                st = max(0, min(seq_len, int(sp_st)))
                en = max(st, min(seq_len, int(sp_en)))
                skb, svb = normalize_layer_kv_bits(sp_bits)
                if en <= st:
                    continue
                if any(b != skb for b in eff_k_bits[st:en]):
                    k_q[:, :, st:en, :] = quantize_dequantize_kv(
                        k_t[:, :, st:en, :], skb, group_size=group_size, scale_mode=scale_mode
                    )
                    eff_k_bits[st:en] = [skb] * (en - st)
                if any(b != svb for b in eff_v_bits[st:en]):
                    v_q[:, :, st:en, :] = quantize_dequantize_kv(
                        v_t[:, :, st:en, :], svb, group_size=group_size, scale_mode=scale_mode
                    )
                    eff_v_bits[st:en] = [svb] * (en - st)
        out[li_i] = (k_q, v_q)
    return out


# ======================================================================
# Fermion-KV / OSCAR Zero-Wire Research Helpers (Stage 0/1, Pure Weights)
# ======================================================================


def compute_two_pass_centered_stats(
    tensor: torch.Tensor,
    *,
    dim: int = -2,
    fp16_mean: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Two-pass centered `(mean, variance)` avoiding catastrophic cancellation (`Fermion-KV` invariant).

    Computes `mu = mean(x)` (optionally rounded to FP16 so downstream residual absorbs FP16 mean
    rounding error), then computes `var = mean((x - mu)^2)` in FP32. Guaranteed non-negative.
    """
    x_f = tensor.float()
    if not bool(torch.isfinite(x_f).all()):
        raise ValueError("compute_two_pass_centered_stats received non-finite tensor values")
    mu_raw = x_f.mean(dim=dim, keepdim=True)
    mu = mu_raw.to(torch.float16).float() if fp16_mean else mu_raw
    diff = x_f - mu
    var = (diff * diff).mean(dim=dim, keepdim=True).clamp_min(0.0)
    return mu, var


def _analyze_kv_tensor_whitening(
    tensor: torch.Tensor,
    *,
    block_sizes: Sequence[int] = (16, 64, 128),
    chunk_spans: Optional[Sequence[Tuple[int, int]]] = None,
    eps: float = 1e-12,
) -> Dict[str, Any]:
    """Stage 0 diagnostic on `[B, H, T, D]` tensor: DC energy, channel-sigma skew, Cauchy-Schwarz factor."""
    if tensor.ndim != 4:
        raise ValueError(f"Expected 4D [B, H, T, D] KV tensor, got shape {tuple(tensor.shape)}")
    t_len = int(tensor.shape[-2])
    hdim = int(tensor.shape[-1])
    if t_len == 0 or hdim == 0:
        raise ValueError(f"Empty KV tensor shape {tuple(tensor.shape)}")

    # Full-sequence per-head channel standard deviations via two-pass centered variance
    _mu_full, var_full = compute_two_pass_centered_stats(tensor, dim=-2, fp16_mean=True)
    std_full = torch.sqrt(var_full.squeeze(-2).clamp_min(0.0))  # [B, H, D]
    cs_factors: List[float] = []
    skew_ratios: List[float] = []
    for bi in range(int(std_full.shape[0])):
        for hi in range(int(std_full.shape[1])):
            sv = std_full[bi, hi]
            sum_sq = float((sv * sv).sum().item())
            sum_s = float(sv.sum().item())
            if sum_sq > eps:
                cs_factors.append((sum_s * sum_s) / (float(hdim) * sum_sq))
            else:
                cs_factors.append(1.0)
            med = float(torch.median(sv).item())
            mx = float(sv.max().item())
            skew_ratios.append(mx / max(med, eps))

    dc_by_block: Dict[str, float] = {}
    for bsz in block_sizes:
        b = max(1, int(bsz))
        dc_vals: List[float] = []
        for st in range(0, t_len, b):
            en = min(t_len, st + b)
            if en <= st:
                continue
            blk = tensor[:, :, st:en, :]
            mu_b, var_b = compute_two_pass_centered_stats(blk, dim=-2, fp16_mean=True)
            dc_e = float((mu_b * mu_b).sum().item())
            ac_e = float(var_b.sum().item())
            tot_e = dc_e + ac_e
            dc_vals.append(dc_e / tot_e if tot_e > eps else 0.0)
        dc_by_block[f"B{b}"] = round(sum(dc_vals) / max(1, len(dc_vals)), 6)

    if chunk_spans:
        ch_dc: List[float] = []
        for raw_st, raw_en in chunk_spans:
            st = max(0, min(t_len, int(raw_st)))
            en = max(st, min(t_len, int(raw_en)))
            if en <= st:
                continue
            blk = tensor[:, :, st:en, :]
            mu_b, var_b = compute_two_pass_centered_stats(blk, dim=-2, fp16_mean=True)
            dc_e = float((mu_b * mu_b).sum().item())
            ac_e = float(var_b.sum().item())
            tot_e = dc_e + ac_e
            ch_dc.append(dc_e / tot_e if tot_e > eps else 0.0)
        if ch_dc:
            dc_by_block["chunk_aligned"] = round(sum(ch_dc) / float(len(ch_dc)), 6)

    mean_cs = round(sum(cs_factors) / max(1, len(cs_factors)), 6)
    min_cs = round(min(cs_factors) if cs_factors else 1.0, 6)
    max_skew = round(max(skew_ratios) if skew_ratios else 1.0, 4)
    mean_skew = round(sum(skew_ratios) / max(1, len(skew_ratios)), 4)
    max_dc = max(dc_by_block.values()) if dc_by_block else 0.0
    return {
        "head_dim": hdim,
        "seq_len": t_len,
        "dc_energy_fraction_by_block": dc_by_block,
        "max_dc_energy_fraction": round(max_dc, 6),
        "channel_sigma_skew_mean": mean_skew,
        "channel_sigma_skew_max": max_skew,
        "cauchy_schwarz_factor_mean": mean_cs,
        "cauchy_schwarz_factor_min": min_cs,
        "recommend_dynamic_whitening": bool(max_dc >= 0.10 or mean_cs <= 0.90),
    }


def compute_kv_channel_whitening_diagnostics(
    pages: Mapping[int, Tuple[torch.Tensor, torch.Tensor]],
    *,
    block_sizes: Sequence[int] = (16, 64, 128),
    chunk_spans: Optional[Sequence[Tuple[int, int]]] = None,
    rotary_dim_indices: Optional[Sequence[int]] = None,
) -> Dict[str, Any]:
    """Stage 0 Fermion-KV diagnostic across owning KV layers (`K`, `V`, optional `K_rotary`/`K_nope`)."""
    layers_out: Dict[str, Any] = {}
    any_rec_k = False
    any_rec_v = False
    for li, (k_t, v_t) in sorted(pages.items()):
        entry: Dict[str, Any] = {
            "K": _analyze_kv_tensor_whitening(k_t, block_sizes=block_sizes, chunk_spans=chunk_spans),
            "V": _analyze_kv_tensor_whitening(v_t, block_sizes=block_sizes, chunk_spans=chunk_spans),
        }
        if rotary_dim_indices is not None:
            d_k = int(k_t.shape[-1])
            rot_set = sorted({int(i) for i in rotary_dim_indices if 0 <= int(i) < d_k})
            nope_set = [i for i in range(d_k) if i not in set(rot_set)]
            if rot_set:
                rot_idx = torch.tensor(rot_set, dtype=torch.long, device=k_t.device)
                entry["K_rotary"] = _analyze_kv_tensor_whitening(
                    k_t.index_select(-1, rot_idx), block_sizes=block_sizes, chunk_spans=chunk_spans
                )
            if nope_set:
                nope_idx = torch.tensor(nope_set, dtype=torch.long, device=k_t.device)
                entry["K_nope"] = _analyze_kv_tensor_whitening(
                    k_t.index_select(-1, nope_idx), block_sizes=block_sizes, chunk_spans=chunk_spans
                )
        any_rec_k = any_rec_k or bool(entry["K"]["recommend_dynamic_whitening"])
        any_rec_v = any_rec_v or bool(entry["V"]["recommend_dynamic_whitening"])
        layers_out[str(int(li))] = entry
    return {
        "layers": layers_out,
        "any_layer_recommends_dynamic_whitening_K": any_rec_k,
        "any_layer_recommends_dynamic_whitening_V": any_rec_v,
    }


def _orthonormal_hadamard_block_matrix(dim: int, *, device: Any = None) -> torch.Tensor:
    """Build exact orthonormal FP64 Walsh-Hadamard (or power-of-two block-diagonal) matrix of size `dim`."""
    d = int(dim)
    if d <= 0:
        raise ValueError(f"dim must be >= 1, got {dim!r}")

    def _pow2_had(n: int) -> torch.Tensor:
        h = torch.ones((1, 1), dtype=torch.float64, device=device)
        while int(h.shape[0]) < n:
            h = torch.cat([torch.cat([h, h], dim=1), torch.cat([h, -h], dim=1)], dim=0)
        return h / math.sqrt(float(n))

    if (d & (d - 1)) == 0:
        return _pow2_had(d)

    # Exact block-diagonal orthogonal power-of-two decomposition (e.g. 192 = 128 + 64, 384 = 256 + 128).
    blocks: List[torch.Tensor] = []
    rem = d
    while rem > 0:
        p = 1 << (rem.bit_length() - 1)
        blocks.append(_pow2_had(p))
        rem -= p
    return torch.block_diag(*blocks)


def bit_reversal_permutation(dim: int) -> List[int]:
    """Bit-reversal column permutation `P_br` balancing spectral energy across contiguous quant groups."""
    d = int(dim)
    if d <= 0:
        raise ValueError(f"dim must be >= 1, got {dim!r}")
    if (d & (d - 1)) == 0:
        bits = d.bit_length() - 1
        if bits == 0:
            return [0]
        return [int(f"{i:0{bits}b}"[::-1], 2) for i in range(d)]
    # Block-wise bit reversal for non-power-of-two dimensions (exact bijection over 0..d-1).
    perm: List[int] = []
    offset = 0
    rem = d
    while rem > 0:
        p = 1 << (rem.bit_length() - 1)
        bits = p.bit_length() - 1
        sub = [offset] if bits == 0 else [offset + int(f"{i:0{bits}b}"[::-1], 2) for i in range(p)]
        perm.extend(sub)
        offset += p
        rem -= p
    return perm


def compute_cauchy_schwarz_channel_scales(
    sigma: torch.Tensor,
    sensitivity_weights: Optional[torch.Tensor] = None,
    *,
    min_scale: float = 0.25,
    max_scale: float = 4.0,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Closed-form Cauchy-Schwarz optimal diagonal whitening scales `s_j* proportional to sigma_j^(1/2) * w_j^(-1/4)`.

    Normalizes to unit geometric mean and clamps to `[min_scale, max_scale]` to preserve
    layer activation scale and prevent GGUF weight quantization blow-up.
    """
    if not math.isfinite(min_scale) or not math.isfinite(max_scale) or min_scale <= 0.0 or max_scale < min_scale:
        raise ValueError(f"Invalid scale clamp bounds [{min_scale}, {max_scale}]")
    sig_raw = sigma.detach().to(torch.float64)
    if sig_raw.ndim != 1 or int(sig_raw.numel()) == 0:
        raise ValueError(f"sigma must be a non-empty 1D tensor, got shape {tuple(sig_raw.shape)}")
    if not bool(torch.isfinite(sig_raw).all()) or float(sig_raw.min().item()) < 0.0:
        raise ValueError("sigma must be finite and non-negative")
    sig = sig_raw.clamp_min(float(eps))
    raw = torch.sqrt(sig)
    if sensitivity_weights is not None:
        w_raw = sensitivity_weights.detach().to(device=sig.device, dtype=torch.float64)
        if tuple(w_raw.shape) != tuple(sig.shape):
            raise ValueError(f"sensitivity_weights shape {tuple(w_raw.shape)} != sigma shape {tuple(sig.shape)}")
        if not bool(torch.isfinite(w_raw).all()) or float(w_raw.min().item()) < 0.0:
            raise ValueError("sensitivity_weights must be finite and non-negative")
        w = w_raw.clamp_min(float(eps))
        raw = raw * torch.pow(w, -0.25)
    geom = torch.exp(torch.log(raw).mean())
    scales = (raw / geom.clamp_min(float(eps))).clamp(float(min_scale), float(max_scale))
    return scales.to(torch.float32)


def compute_oscar_value_rotation(
    values: torch.Tensor,
    *,
    sample_weights: Optional[torch.Tensor] = None,
    is_covariance: bool = False,
    eps: float = 1e-8,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Compute OSCAR (`arXiv:2605.17757`) orthogonal Value rotation `R_V = U_S @ H_Had @ P_br`.

    Given either calibration Value activations `values` (`[..., D]`, optionally weighted by
    attention energy `sample_weights` `[...]`) or a precomputed symmetric PSD covariance
    matrix `C_S` (`[D, D]`, `is_covariance=True`):
      1. Eigendecompose `C_S = U_S Lambda U_S^T` in FP64 (eigenvalues sorted descending),
      2. Compose with orthonormal Walsh-Hadamard `H_Had` and bit-reversal permutation `P_br`,
      3. Return exact orthonormal `R_V` (`[D, D]`, FP32) and spectral diagnostics.
    """
    x = values.detach().to(torch.float64)
    if not bool(torch.isfinite(x).all()):
        raise ValueError("compute_oscar_value_rotation received non-finite values")
    if is_covariance:
        if x.ndim != 2 or int(x.shape[0]) != int(x.shape[1]) or int(x.shape[0]) == 0:
            raise ValueError(f"Expected non-empty square [D, D] covariance matrix, got {tuple(x.shape)}")
        cov = 0.5 * (x + x.transpose(0, 1))
        d = int(cov.shape[0])
    else:
        if x.ndim < 2 or int(x.shape[-1]) == 0:
            raise ValueError(f"Expected activations of shape [..., D], got {tuple(x.shape)}")
        d = int(x.shape[-1])
        flat = x.reshape(-1, d)
        if int(flat.shape[0]) == 0:
            raise ValueError("Empty activation batch for compute_oscar_value_rotation")
        if sample_weights is not None:
            w = sample_weights.detach().to(device=flat.device, dtype=torch.float64).reshape(-1)
            if int(w.shape[0]) != int(flat.shape[0]):
                raise ValueError(f"sample_weights count {int(w.shape[0])} != samples {int(flat.shape[0])}")
            if not bool(torch.isfinite(w).all()) or float(w.min().item()) < 0.0:
                raise ValueError("sample_weights must be finite and non-negative")
            w_sum = float(w.sum().item())
            if w_sum <= float(eps):
                raise ValueError("sample_weights sum must be > 0")
            cov = (flat.transpose(0, 1) * w.unsqueeze(0)) @ flat / w_sum
        else:
            cov = (flat.transpose(0, 1) @ flat) / float(flat.shape[0])
        cov = 0.5 * (cov + cov.transpose(0, 1))

    evals, evecs = torch.linalg.eigh(cov)
    order = torch.argsort(evals, descending=True)
    evals_desc = evals[order].clamp_min(0.0)
    u_s = evecs[:, order]

    h_mat = _orthonormal_hadamard_block_matrix(d, device=u_s.device)
    p_br = torch.tensor(bit_reversal_permutation(d), dtype=torch.long, device=u_s.device)
    r_v64 = (u_s @ h_mat).index_select(1, p_br)
    eye = torch.eye(d, dtype=torch.float64, device=u_s.device)
    orth_err = float((r_v64.transpose(0, 1) @ r_v64 - eye).abs().max().item())
    if orth_err > 1e-5:
        raise RuntimeError(f"OSCAR rotation orthogonality check failed: max_err={orth_err}")

    tot_e = float(evals_desc.sum().item())
    top1_frac = float(evals_desc[0].item()) / max(tot_e, float(eps))
    cond_ratio = float(evals_desc[0].item()) / max(float(evals_desc[-1].item()), float(eps))
    return r_v64.to(torch.float32), {
        "head_dim": float(d),
        "orthogonality_err": orth_err,
        "top1_energy_frac": round(top1_frac, 6),
        "eigen_cond_ratio": round(cond_ratio, 4),
    }


def fit_oscar_scales_and_value_rotation(
    values: torch.Tensor,
    *,
    sensitivity_weights: Optional[torch.Tensor] = None,
    sample_weights: Optional[torch.Tensor] = None,
    use_channel_scales: bool = True,
    min_scale: float = 0.25,
    max_scale: float = 4.0,
    eps: float = 1e-8,
) -> Tuple[torch.Tensor, Optional[torch.Tensor], Dict[str, Any]]:
    """Jointly fit Cauchy-Schwarz diagonal whitening `s_j*` and OSCAR `R_V` on scaled `v / s`.

    Because `fold_oscar_value_rotation_into_vo_weights` applies `M_h = R_h^T @ S_h^{-1}`
    (scaling BEFORE rotating), fitting `R_V` on `values / s_j*` ensures `U_S` diagonalizes
    the post-scaling covariance and `H_Had @ P_br` disperses `S`-scaled `W_O` columns evenly
    across every 32-weight GGUF block (Cascade 3 `-47%` both-Q4 error).
    """
    x = values.detach().float()
    if x.ndim < 2 or int(x.shape[-1]) == 0:
        raise ValueError(f"Expected activations of shape [..., D], got {tuple(x.shape)}")
    if not bool(torch.isfinite(x).all()):
        raise ValueError("fit_oscar_scales_and_value_rotation received non-finite values")
    d = int(x.shape[-1])
    flat = x.reshape(-1, d)
    scales: Optional[torch.Tensor] = None
    rot_input = flat
    if use_channel_scales:
        _mu, var = compute_two_pass_centered_stats(flat.unsqueeze(0).unsqueeze(0), dim=-2, fp16_mean=False)
        sig = torch.sqrt(var.reshape(d) + float(eps))
        scales = compute_cauchy_schwarz_channel_scales(
            sig,
            sensitivity_weights=sensitivity_weights,
            min_scale=min_scale,
            max_scale=max_scale,
            eps=eps,
        )
        rot_input = flat / scales.to(device=flat.device, dtype=flat.dtype).unsqueeze(0)
    rv, meta = compute_oscar_value_rotation(rot_input, sample_weights=sample_weights, eps=eps)
    meta_out: Dict[str, Any] = dict(meta)
    meta_out["used_channel_scales"] = bool(use_channel_scales)
    meta_out["fitted_on_scaled_values"] = bool(use_channel_scales)
    return rv, scales, meta_out


def fold_oscar_value_rotation_into_vo_weights(
    v_proj: nn.Module,
    o_proj: Union[nn.Module, Sequence[nn.Module]],
    rotations_per_kv_head: Sequence[torch.Tensor],
    *,
    num_attention_heads: int,
    num_key_value_heads: int,
    channel_scales_per_kv_head: Optional[Sequence[torch.Tensor]] = None,
    consumer_o_projs: Optional[Sequence[nn.Module]] = None,
    k_proj: Optional[nn.Module] = None,
    q_proj: Optional[nn.Module] = None,
    has_output_gate: Optional[bool] = None,
    v_norm: Optional[nn.Module] = None,
) -> Dict[str, Any]:
    """Zero-FLOP Pure-Weights Lever #2: fold per-KV-head OSCAR `R_V` (+ optional diagonal `s_j*`)
    into untied `v_proj` and all consumer `o_proj` weights with exact BF16/FP32 invariance.

    For each KV head `h` with orthogonal `R_h` and optional positive diagonal `S_h = diag(s_h)`:
      - `M_h = R_h^T @ S_h^{-1}`, `M_h^{-1} = S_h @ R_h`
      - `v_proj` block `h`: `W'_{V,h} = M_h @ W_{V,h}` (and `b'_{V,h} = M_h @ b_{V,h}`)
      - Every consumer `o_proj` block `g` (e.g. Bolt KV-sharing `L23 -> [23, 29, 35, 41]`):
        `W'_{O,g} = W_{O,g} @ M_h^{-1}`

    NOTE: When combining `channel_scales_per_kv_head` with `rotations_per_kv_head`, fit `R_h`
    on scaled activations `v / s_h` (e.g. via `fit_oscar_scales_and_value_rotation`).
    Fails closed before mutating ANY weights on:
      - tied `v_proj is k_proj` or unmerged LoRA adapters,
      - per-channel gated attention (`has_output_gate=True` or Qwen4 `q_proj.out_features == 2*n_q*head_dim`)
        whenever `R_h` is non-diagonal (`R_V diag(sigmoid(g)) R_V^T != diag(sigmoid(g))`),
      - `LayerNorm`/biased/non-uniform affine `v_norm`, or non-uniform `channel_scales` across `v_norm`.
    """
    o_proj_list: List[nn.Module] = []
    seen_o: Set[int] = set()
    raw_o_list: List[nn.Module] = (
        list(o_proj) if isinstance(o_proj, (list, tuple)) else [o_proj]
    )
    if consumer_o_projs is not None:
        raw_o_list.extend(consumer_o_projs)
    for op in raw_o_list:
        if id(op) not in seen_o:
            seen_o.add(id(op))
            o_proj_list.append(op)
    if not o_proj_list:
        raise ValueError("fold_oscar_value_rotation_into_vo_weights requires at least one o_proj")

    if k_proj is not None and v_proj is k_proj:
        raise ValueError("Cannot fold Value rotation into tied v_proj is k_proj layer")
    if hasattr(v_proj, "lora_A") or any(hasattr(op, "lora_A") for op in o_proj_list):
        raise ValueError("Refusing to fold Value rotation into unmerged LoRA-wrapped v_proj/o_proj; merge adapters first")
    if v_norm is not None and not isinstance(v_norm, nn.Identity):
        if isinstance(v_norm, nn.LayerNorm) or getattr(v_norm, "bias", None) is not None:
            raise ValueError(
                "Refusing to fold orthogonal Value rotation across LayerNorm/biased v_norm "
                "(mean subtraction/bias does not commute with general orthogonal R_V)"
            )
        vn_w = getattr(v_norm, "weight", None)
        if isinstance(vn_w, torch.Tensor):
            w_f = vn_w.detach().float()
            if float((w_f - w_f.mean()).abs().max().item()) > 1e-6:
                raise ValueError(
                    "Refusing to fold orthogonal rotation across non-uniform affine v_norm.weight "
                    "(would break v_norm commutativity)"
                )
        if channel_scales_per_kv_head is not None:
            for h_idx, s_chk in enumerate(channel_scales_per_kv_head):
                sf = s_chk.detach().float()
                if float((sf - sf.mean()).abs().max().item()) > 1e-6:
                    raise ValueError(
                        f"Refusing to fold non-uniform channel_scales (KV head {h_idx}) across non-identity v_norm "
                        f"(RMSNorm does not commute with non-uniform diagonal scaling)"
                    )

    n_q = int(num_attention_heads)
    n_kv = int(num_key_value_heads)
    if n_q <= 0 or n_kv <= 0 or (n_q % n_kv) != 0:
        raise ValueError(f"Invalid GQA head counts: num_attention_heads={n_q}, num_key_value_heads={n_kv}")
    if len(rotations_per_kv_head) != n_kv:
        raise ValueError(
            f"Expected {n_kv} per-KV-head rotation matrices, got {len(rotations_per_kv_head)}"
        )
    if channel_scales_per_kv_head is not None and len(channel_scales_per_kv_head) != n_kv:
        raise ValueError(
            f"Expected {n_kv} per-KV-head channel scale vectors, got {len(channel_scales_per_kv_head)}"
        )

    wv = v_proj.weight
    if wv.ndim != 2 or int(wv.shape[0]) % n_kv != 0:
        raise ValueError(f"v_proj.weight shape {tuple(wv.shape)} incompatible with n_kv={n_kv}")
    head_dim = int(wv.shape[0]) // n_kv
    for op_idx, op in enumerate(o_proj_list):
        wo_chk = op.weight
        if wo_chk.ndim != 2 or int(wo_chk.shape[1]) != n_q * head_dim:
            raise ValueError(
                f"consumer o_proj[{op_idx}].weight shape {tuple(wo_chk.shape)} != in_features={n_q * head_dim}"
            )

    # P0-2: Detect Qwen4 per-channel sigmoid output gate (`q_proj.out_features == 2 * n_q * head_dim`).
    gated = bool(has_output_gate) if has_output_gate is not None else False
    if q_proj is not None:
        qp_w = getattr(q_proj, "weight", None)
        if isinstance(qp_w, torch.Tensor) and int(qp_w.shape[0]) == 2 * n_q * head_dim:
            gated = True
    n_rep = n_q // n_kv

    max_orth_err = 0.0
    min_s_seen = 1.0
    max_s_seen = 1.0
    m_list: List[torch.Tensor] = []
    minv_list: List[torch.Tensor] = []
    eye = torch.eye(head_dim, dtype=torch.float64, device=wv.device)

    for h in range(n_kv):
        r_h = rotations_per_kv_head[h].detach().to(device=wv.device, dtype=torch.float64)
        if tuple(r_h.shape) != (head_dim, head_dim):
            raise ValueError(
                f"Rotation matrix for KV head {h} has shape {tuple(r_h.shape)}, expected {(head_dim, head_dim)}"
            )
        if not bool(torch.isfinite(r_h).all()):
            raise ValueError(f"Rotation matrix for KV head {h} contains non-finite values")
        o_err = float((r_h.transpose(0, 1) @ r_h - eye).abs().max().item())
        if o_err > 1e-4:
            raise ValueError(f"Rotation matrix for KV head {h} is not orthogonal (max_err={o_err})")
        if gated:
            off_diag = float((r_h - torch.diag(torch.diag(r_h))).abs().max().item())
            if off_diag > 1e-6:
                raise ValueError(
                    f"Refusing to fold non-diagonal orthogonal Value rotation (KV head {h}, max_off_diag={off_diag:.3e}) "
                    "into per-channel gated attention (e.g. Qwen4 QSA sigmoid(gate) does not commute with R_V; "
                    "use pure diagonal S or an offline KV-page storage codec instead)"
                )
        max_orth_err = max(max_orth_err, o_err)

        if channel_scales_per_kv_head is not None:
            s_h = channel_scales_per_kv_head[h].detach().to(device=wv.device, dtype=torch.float64)
            if tuple(s_h.shape) != (head_dim,) or not bool(torch.isfinite(s_h).all()) or float(s_h.min().item()) <= 0.0:
                raise ValueError(f"Invalid positive finite channel scales for KV head {h}")
            min_s_seen = min(min_s_seen, float(s_h.min().item()))
            max_s_seen = max(max_s_seen, float(s_h.max().item()))
            m_h = r_h.transpose(0, 1) * (1.0 / s_h).unsqueeze(0)
            minv_h = s_h.unsqueeze(1) * r_h
        else:
            m_h = r_h.transpose(0, 1)
            minv_h = r_h
        m_list.append(m_h)
        minv_list.append(minv_h)

    with torch.no_grad():
        wv_64 = wv.data.to(torch.float64)
        for h in range(n_kv):
            st = h * head_dim
            en = st + head_dim
            wv_64[st:en, :] = m_list[h] @ wv_64[st:en, :]
        wv.data.copy_(wv_64.to(wv.dtype))

        bv = getattr(v_proj, "bias", None)
        if isinstance(bv, torch.Tensor):
            bv_64 = bv.data.to(torch.float64)
            for h in range(n_kv):
                st = h * head_dim
                en = st + head_dim
                bv_64[st:en] = m_list[h] @ bv_64[st:en]
            bv.data.copy_(bv_64.to(bv.dtype))

        for op in o_proj_list:
            wo = op.weight
            wo_64 = wo.data.to(torch.float64)
            for g in range(n_q):
                h = g // n_rep
                st = g * head_dim
                en = st + head_dim
                wo_64[:, st:en] = wo_64[:, st:en] @ minv_list[h].to(wo_64.device)
            wo.data.copy_(wo_64.to(wo.dtype))

    return {
        "num_kv_heads_folded": n_kv,
        "num_q_heads_folded": n_q,
        "num_consumer_o_projs_folded": len(o_proj_list),
        "head_dim": head_dim,
        "has_output_gate": gated,
        "max_orthogonality_err": max_orth_err,
        "used_channel_scales": channel_scales_per_kv_head is not None,
        "min_channel_scale": round(min_s_seen, 6),
        "max_channel_scale": round(max_s_seen, 6),
    }


def compute_asymmetric_kv_bytes_per_token(
    kv_shapes: Dict[int, Tuple[int, int]],
    layer_bits_map: Dict[int, LayerBitsSpec],
    group_size: int = 32,
) -> Dict[str, float]:
    """Compute theoretical K+V bytes/token for per-layer uniform or asymmetric K/V bitwidths."""
    total_floats = 0
    total_bytes = 0.0
    for li, (n_kv, hdim) in kv_shapes.items():
        kb, vb = normalize_layer_kv_bits(layer_bits_map[int(li)])
        n_el_each = int(n_kv) * int(hdim)
        total_floats += 2 * n_el_each
        for b in (kb, vb):
            if b == 16:
                total_bytes += n_el_each * 2.0
            else:
                # P2-7: Quantizer groups each KV head independently, so unaligned head_dim pads per head.
                groups_per_head = math.ceil(int(hdim) / float(group_size))
                n_groups = int(n_kv) * groups_per_head
                total_bytes += (n_el_each * (b / 8.0)) + (n_groups * 2.0)
    return {
        "layers": float(len(kv_shapes)),
        "floats_per_token": float(total_floats),
        "bytes_per_token": round(total_bytes, 2),
        "kb_for_2048_tokens": round(total_bytes * 2048.0 / 1024.0, 2),
        "mb_for_4096_tokens": round(total_bytes * 4096.0 / (1024.0 * 1024.0), 3),
    }


def _quantile_sorted(vals: Sequence[float], q: float) -> float:
    if not vals:
        return 0.0
    s = sorted(float(v) for v in vals)
    if len(s) == 1:
        return s[0]
    pos = max(0.0, min(float(len(s) - 1), float(q) * float(len(s) - 1)))
    lo = int(math.floor(pos))
    hi = min(len(s) - 1, int(math.ceil(pos)))
    frac = pos - float(lo)
    return s[lo] * (1.0 - frac) + s[hi] * frac


def _sdpa_fp32_from_qkv(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    mask: Optional[torch.Tensor],
    scale: float,
) -> torch.Tensor:
    qf = q.float()
    kf = k.float().to(device=qf.device)
    vf = v.float().to(device=qf.device)
    n_q_heads = int(qf.shape[1])
    n_kv_heads = int(kf.shape[1])
    if n_q_heads != n_kv_heads:
        if n_kv_heads <= 0 or (n_q_heads % n_kv_heads) != 0:
            raise ValueError(f"Incompatible query heads {n_q_heads} vs KV heads {n_kv_heads}")
        n_rep = n_q_heads // n_kv_heads
        kf = _repeat_kv(kf, n_rep)
        vf = _repeat_kv(vf, n_rep)
    scores = torch.matmul(qf, kf.transpose(-2, -1)) * float(scale)
    if mask is not None:
        m = mask.to(device=qf.device)
        if m.dtype == torch.bool:
            scores = scores.masked_fill(~m, -1e9)
            probs = F.softmax(scores, dim=-1)
            probs = torch.where(m, probs, torch.zeros_like(probs))
        else:
            neg_thresh = (torch.finfo(m.dtype).min * 0.5) if m.dtype.is_floating_point else -1e8
            valid = torch.isfinite(m) & (m > neg_thresh)
            safe_bias = torch.where(valid, m.float(), torch.zeros_like(m, dtype=torch.float32))
            scores = torch.where(valid, scores + safe_bias, torch.full_like(scores, -1e9))
            probs = F.softmax(scores, dim=-1)
            probs = torch.where(valid, probs, torch.zeros_like(probs))
    else:
        probs = F.softmax(scores, dim=-1)
    return torch.matmul(probs, vf)


def compute_frozen_query_sdpa_kv_decomposition(
    frozen_queries_by_layer: Mapping[int, Tuple[Any, ...]],
    ref_pages: Dict[int, Tuple[torch.Tensor, torch.Tensor]],
    quant_pages: Dict[int, Tuple[torch.Tensor, torch.Tensor]],
    *,
    donor_layer_map: Optional[Mapping[int, int]] = None,
    early_owner_layers: Sequence[int] = (5, 11, 17),
    donor_layers: Sequence[int] = (23,),
    shared_consumer_layers: Sequence[int] = (29, 35, 41),
    eps: float = 1e-8,
) -> Dict[str, Any]:
    """Post-SDPA frozen-query `d_K` vs `d_V` vs joint `d_H` decomposition.

    For each layer `l` with frozen reference query `Q_l` and mask:
      - `o_ref = P(K) V`
      - `o_K   = P(K_hat) V`      -> `d_K = ||o_K - o_ref||_2 / (||o_ref||_2 + eps)`
      - `o_V   = P(K) V_hat`      -> `d_V = ||o_V - o_ref||_2 / (||o_ref||_2 + eps)`
      - `o_KV  = P(K_hat) V_hat`  -> `d_H = ||o_KV - o_ref||_2 / (||o_ref||_2 + eps)`

    Reports per-layer / per-head p50, p95, p99, worst head, and reference norm,
    grouped cleanly across early owners `[5,11,17]`, donor `[23]`, and shared consumers `[29,35,41]`.
    """
    dmap = {int(k): int(v) for k, v in (donor_layer_map or {}).items()}
    per_layer: Dict[str, Any] = {}
    group_defs = {
        "early_owners": {int(x) for x in early_owner_layers},
        "global_donor": {int(x) for x in donor_layers},
        "shared_consumers": {int(x) for x in shared_consumer_layers},
    }
    group_buckets: Dict[str, List[Dict[str, Any]]] = {k: [] for k in (*group_defs.keys(), "all_layers")}

    for li_raw in sorted(frozen_queries_by_layer.keys()):
        li = int(li_raw)
        src_li = dmap.get(li, li)
        if src_li not in ref_pages or src_li not in quant_pages:
            raise ValueError(f"Layer {li} (kv source {src_li}) missing from ref_pages or quant_pages")
        entry = frozen_queries_by_layer[li_raw]
        if len(entry) == 3:
            q_t, mask_t, scale_val = entry
            k_self, v_self = None, None
        elif len(entry) == 5:
            q_t, mask_t, scale_val, k_self, v_self = entry
        else:
            raise ValueError(
                f"frozen_queries_by_layer[{li}] must be (q, mask, scale) or (q, mask, scale, k_self, v_self)"
            )
        k_ref, v_ref = ref_pages[src_li]
        k_hat, v_hat = quant_pages[src_li]
        if k_self is not None and v_self is not None:
            ks = k_self.to(device=k_ref.device, dtype=k_ref.dtype)
            vs = v_self.to(device=v_ref.device, dtype=v_ref.dtype)
            k_ref_full = torch.cat([k_ref, ks], dim=2)
            v_ref_full = torch.cat([v_ref, vs], dim=2)
            k_hat_full = torch.cat([k_hat.to(device=k_ref.device, dtype=k_ref.dtype), ks], dim=2)
            v_hat_full = torch.cat([v_hat.to(device=v_ref.device, dtype=v_ref.dtype), vs], dim=2)
        else:
            k_ref_full, v_ref_full = k_ref, v_ref
            k_hat_full = k_hat.to(device=k_ref.device, dtype=k_ref.dtype)
            v_hat_full = v_hat.to(device=v_ref.device, dtype=v_ref.dtype)

        o_ref = _sdpa_fp32_from_qkv(q_t, k_ref_full, v_ref_full, mask_t, float(scale_val))
        o_k = _sdpa_fp32_from_qkv(q_t, k_hat_full, v_ref_full, mask_t, float(scale_val))
        o_v = _sdpa_fp32_from_qkv(q_t, k_ref_full, v_hat_full, mask_t, float(scale_val))
        o_kv = _sdpa_fp32_from_qkv(q_t, k_hat_full, v_hat_full, mask_t, float(scale_val))

        ref_norm = o_ref.norm(dim=-1)  # [B, H_q, S_q]
        denom = ref_norm + float(eps)
        d_k_t = (o_k - o_ref).norm(dim=-1) / denom
        d_v_t = (o_v - o_ref).norm(dim=-1) / denom
        d_h_t = (o_kv - o_ref).norm(dim=-1) / denom
        abs_h_t = (o_kv - o_ref).norm(dim=-1)

        n_heads = int(o_ref.shape[1])
        head_rows: List[Dict[str, Any]] = []
        layer_dh_vals: List[float] = []
        layer_dk_vals: List[float] = []
        layer_dv_vals: List[float] = []
        worst_row: Optional[Dict[str, Any]] = None
        for hi in range(n_heads):
            dh_h = [float(x) for x in d_h_t[:, hi, :].reshape(-1).tolist()]
            dk_h = [float(x) for x in d_k_t[:, hi, :].reshape(-1).tolist()]
            dv_h = [float(x) for x in d_v_t[:, hi, :].reshape(-1).tolist()]
            abs_h = [float(x) for x in abs_h_t[:, hi, :].reshape(-1).tolist()]
            rn_h = [float(x) for x in ref_norm[:, hi, :].reshape(-1).tolist()]
            layer_dh_vals.extend(dh_h)
            layer_dk_vals.extend(dk_h)
            layer_dv_vals.extend(dv_h)
            worst_pos_idx = max(range(len(dh_h)), key=lambda idx: dh_h[idx]) if dh_h else 0
            row = {
                "layer": li,
                "kv_source_layer": src_li,
                "head": hi,
                "d_H_median": round(_quantile_sorted(dh_h, 0.50), 6),
                "d_H_p95": round(_quantile_sorted(dh_h, 0.95), 6),
                "d_H_p99": round(_quantile_sorted(dh_h, 0.99), 6),
                "d_H_max": round(max(dh_h) if dh_h else 0.0, 6),
                "d_K_mean": round(sum(dk_h) / max(1, len(dk_h)), 6),
                "d_K_max": round(max(dk_h) if dk_h else 0.0, 6),
                "d_V_mean": round(sum(dv_h) / max(1, len(dv_h)), 6),
                "d_V_max": round(max(dv_h) if dv_h else 0.0, 6),
                "abs_err_at_worst": round(abs_h[worst_pos_idx] if abs_h else 0.0, 6),
                "ref_norm_at_worst": round(rn_h[worst_pos_idx] if rn_h else 0.0, 6),
                "mean_ref_norm": round(sum(rn_h) / max(1, len(rn_h)), 6),
            }
            head_rows.append(row)
            if worst_row is None or row["d_H_max"] > worst_row["d_H_max"]:
                worst_row = row
            group_buckets["all_layers"].append(row)
            for gname, gset in group_defs.items():
                if li in gset:
                    group_buckets[gname].append(row)

        per_layer[str(li)] = {
            "kv_source_layer": src_li,
            "heads": head_rows,
            "d_H_median": round(_quantile_sorted(layer_dh_vals, 0.50), 6),
            "d_H_p95": round(_quantile_sorted(layer_dh_vals, 0.95), 6),
            "d_H_p99": round(_quantile_sorted(layer_dh_vals, 0.99), 6),
            "d_H_max": round(max(layer_dh_vals) if layer_dh_vals else 0.0, 6),
            "d_K_p95": round(_quantile_sorted(layer_dk_vals, 0.95), 6),
            "d_K_p99": round(_quantile_sorted(layer_dk_vals, 0.99), 6),
            "d_K_max": round(max(layer_dk_vals) if layer_dk_vals else 0.0, 6),
            "d_V_p95": round(_quantile_sorted(layer_dv_vals, 0.95), 6),
            "d_V_p99": round(_quantile_sorted(layer_dv_vals, 0.99), 6),
            "d_V_max": round(max(layer_dv_vals) if layer_dv_vals else 0.0, 6),
            "worst_head": worst_row,
        }

    groups_summary: Dict[str, Any] = {}
    for gname, rows in group_buckets.items():
        if not rows:
            groups_summary[gname] = None
            continue
        dh_maxes = [r["d_H_max"] for r in rows]
        dk_maxes = [r["d_K_max"] for r in rows]
        dv_maxes = [r["d_V_max"] for r in rows]
        worst = max(rows, key=lambda r: r["d_H_max"])
        groups_summary[gname] = {
            "n_heads": len(rows),
            "layers": sorted({int(r["layer"]) for r in rows}),
            "d_H_median": round(_quantile_sorted(dh_maxes, 0.50), 6),
            "d_H_p95": round(_quantile_sorted(dh_maxes, 0.95), 6),
            "d_H_p99": round(_quantile_sorted(dh_maxes, 0.99), 6),
            "d_H_max": round(max(dh_maxes), 6),
            "d_K_p95": round(_quantile_sorted(dk_maxes, 0.95), 6),
            "d_K_p99": round(_quantile_sorted(dk_maxes, 0.99), 6),
            "d_K_max": round(max(dk_maxes), 6),
            "d_V_p95": round(_quantile_sorted(dv_maxes, 0.95), 6),
            "d_V_p99": round(_quantile_sorted(dv_maxes, 0.99), 6),
            "d_V_max": round(max(dv_maxes), 6),
            "worst_head": worst,
        }

    return {
        "layers": per_layer,
        "groups": groups_summary,
    }


def compute_per_head_kv_fidelity(
    ref_pages: Dict[int, Tuple[torch.Tensor, torch.Tensor]],
    quant_pages: Dict[int, Tuple[torch.Tensor, torch.Tensor]],
    scope_layers: Sequence[int],
    *,
    frozen_queries_by_layer: Optional[Mapping[int, Tuple[Any, ...]]] = None,
    donor_layer_map: Optional[Mapping[int, int]] = None,
) -> Dict[str, Any]:
    """Cheap label-free per-head KV fidelity check between reference and quantized KV.

    Reports per-layer / per-head tensor cosine similarity, relative L2 error, and max abs diff
    for both K and V (`min_k_cos`, `min_v_cos`, `max_k_rel_l2`, `max_v_rel_l2`). When
    `frozen_queries_by_layer` is provided, also computes true post-SDPA frozen-query
    `d_K` vs `d_V` vs joint `d_H` decomposition across early owners, donor, and shared layers.
    """
    per_layer: Dict[str, Any] = {}
    min_k_cos = 1.0
    min_v_cos = 1.0
    max_k_rel_l2 = 0.0
    max_v_rel_l2 = 0.0
    for li in scope_layers:
        li_i = int(li)
        if li_i not in ref_pages or li_i not in quant_pages:
            raise ValueError(f"Layer {li_i} missing from ref_pages or quant_pages")
        kr, vr = ref_pages[li_i]
        kq, vq = quant_pages[li_i]
        if tuple(kr.shape) != tuple(kq.shape) or tuple(vr.shape) != tuple(vq.shape):
            raise ValueError(
                f"Layer {li_i} shape mismatch: ref=({tuple(kr.shape)},{tuple(vr.shape)}) "
                f"vs quant=({tuple(kq.shape)},{tuple(vq.shape)})"
            )
        n_heads = int(kr.shape[1])
        head_stats: List[Dict[str, float]] = []
        for hi in range(n_heads):
            kr_h = kr[:, hi, :, :].float().reshape(-1)
            kq_h = kq[:, hi, :, :].float().reshape(-1).to(kr_h.device)
            vr_h = vr[:, hi, :, :].float().reshape(-1)
            vq_h = vq[:, hi, :, :].float().reshape(-1).to(vr_h.device)
            k_finite = bool(torch.isfinite(kr_h).all() and torch.isfinite(kq_h).all())
            v_finite = bool(torch.isfinite(vr_h).all() and torch.isfinite(vq_h).all())
            k_cos = (
                float(F.cosine_similarity(kr_h.unsqueeze(0), kq_h.unsqueeze(0), dim=-1).item())
                if k_finite
                else float("nan")
            )
            v_cos = (
                float(F.cosine_similarity(vr_h.unsqueeze(0), vq_h.unsqueeze(0), dim=-1).item())
                if v_finite
                else float("nan")
            )
            k_rel = (
                float((kr_h - kq_h).norm() / kr_h.norm().clamp_min(1e-8))
                if k_finite
                else float("nan")
            )
            v_rel = (
                float((vr_h - vq_h).norm() / vr_h.norm().clamp_min(1e-8))
                if v_finite
                else float("nan")
            )
            k_max = (
                (float((kr_h - kq_h).abs().max().item()) if kr_h.numel() else 0.0)
                if k_finite
                else float("nan")
            )
            v_max = (
                (float((vr_h - vq_h).abs().max().item()) if vr_h.numel() else 0.0)
                if v_finite
                else float("nan")
            )
            # P2-6: Propagate NaN/non-finite explicitly (Python min/max silently drop NaN!).
            min_k_cos = (
                float("nan")
                if (not math.isfinite(min_k_cos) or not math.isfinite(k_cos))
                else min(min_k_cos, k_cos)
            )
            min_v_cos = (
                float("nan")
                if (not math.isfinite(min_v_cos) or not math.isfinite(v_cos))
                else min(min_v_cos, v_cos)
            )
            max_k_rel_l2 = (
                float("nan")
                if (not math.isfinite(max_k_rel_l2) or not math.isfinite(k_rel))
                else max(max_k_rel_l2, k_rel)
            )
            max_v_rel_l2 = (
                float("nan")
                if (not math.isfinite(max_v_rel_l2) or not math.isfinite(v_rel))
                else max(max_v_rel_l2, v_rel)
            )
            head_stats.append(
                {
                    "head": hi,
                    "k_cos": round(k_cos, 6) if math.isfinite(k_cos) else float("nan"),
                    "v_cos": round(v_cos, 6) if math.isfinite(v_cos) else float("nan"),
                    "k_rel_l2": round(k_rel, 6) if math.isfinite(k_rel) else float("nan"),
                    "v_rel_l2": round(v_rel, 6) if math.isfinite(v_rel) else float("nan"),
                    "k_max_abs": round(k_max, 6) if math.isfinite(k_max) else float("nan"),
                    "v_max_abs": round(v_max, 6) if math.isfinite(v_max) else float("nan"),
                }
            )
        per_layer[str(li_i)] = head_stats
    all_finite = all(
        math.isfinite(v) for v in (min_k_cos, min_v_cos, max_k_rel_l2, max_v_rel_l2)
    )
    out: Dict[str, Any] = {
        "layers": per_layer,
        "all_finite": all_finite,
        "min_k_cos": round(min_k_cos, 6) if math.isfinite(min_k_cos) else float("nan"),
        "min_v_cos": round(min_v_cos, 6) if math.isfinite(min_v_cos) else float("nan"),
        "max_k_rel_l2": round(max_k_rel_l2, 6) if math.isfinite(max_k_rel_l2) else float("nan"),
        "max_v_rel_l2": round(max_v_rel_l2, 6) if math.isfinite(max_v_rel_l2) else float("nan"),
    }
    if frozen_queries_by_layer:
        out["sdpa_kv_decomposition"] = compute_frozen_query_sdpa_kv_decomposition(
            frozen_queries_by_layer,
            ref_pages,
            quant_pages,
            donor_layer_map=donor_layer_map,
        )
    return out


def compute_kv_attention_capture_diagnostics(
    attn_scores_by_layer: Dict[int, Tuple[torch.Tensor, torch.Tensor]],
    doc_len: int,
    *,
    donor_and_shared_layers: Optional[Sequence[int]] = None,
) -> Dict[str, Any]:
    """Telemetry-only label-free attention-capture diagnostic (NOT a standalone quality/promotion gate).

    Measures the share of decode attention mass landing on document KV tokens
    (`sum_{0..doc_len} softmax(scores)`). Because attention mass alone cannot detect V corruption
    (e.g. shuffled V) or Slot-0 decoy copying, use this strictly as auxiliary telemetry alongside
    post-SDPA `d_H`/`d_K`/`d_V` decomposition and locked Suite 1 / Suite 2 quality gates.
    """
    d_len = int(doc_len)
    if d_len <= 0:
        raise ValueError(f"doc_len must be > 0, got {doc_len!r}")
    per_layer: Dict[str, float] = {}
    all_vals: List[float] = []
    for li, (scores, valid_m) in sorted(attn_scores_by_layer.items()):
        if int(scores.shape[-1]) < d_len:
            raise ValueError(
                f"Layer {li} attention key dim {int(scores.shape[-1])} < doc_len {d_len}"
            )
        vm = valid_m.to(device=scores.device)
        masked = scores.float().masked_fill(~vm, -1e9)
        probs = F.softmax(masked, dim=-1)
        probs = torch.where(vm, probs, torch.zeros_like(probs))
        doc_share = float(probs[..., :d_len].sum(dim=-1).mean().item())
        per_layer[str(int(li))] = round(doc_share, 6)
        all_vals.append(doc_share)
    donor_shared_vals: List[float] = []
    if donor_and_shared_layers:
        for li in donor_and_shared_layers:
            k = str(int(li))
            if k in per_layer:
                donor_shared_vals.append(per_layer[k])
    return {
        "telemetry_only": True,
        "not_a_promotion_gate": True,
        "doc_len": d_len,
        "per_layer_doc_attn_share": per_layer,
        "mean_doc_attn_share": round(sum(all_vals) / len(all_vals), 6) if all_vals else 0.0,
        "donor_and_shared_doc_attn_share": (
            round(sum(donor_shared_vals) / len(donor_shared_vals), 6)
            if donor_shared_vals
            else None
        ),
    }


def compute_kv_bytes_per_token(
    kv_shapes: Dict[int, Tuple[int, int]],
    bits: int,
    group_size: int = 32,
) -> Dict[str, float]:
    """Compute theoretical K+V bytes per token for {layer: (n_kv_heads, head_dim)}."""
    total_floats = 0
    total_bytes = 0.0
    for _li, (n_kv, hdim) in kv_shapes.items():
        n_el = 2 * int(n_kv) * int(hdim)
        total_floats += n_el
        if bits == 16:
            total_bytes += n_el * 2.0
        else:
            n_groups = math.ceil(n_el / float(group_size))
            total_bytes += (n_el * (bits / 8.0)) + (n_groups * 2.0)  # fp16 scale per group
    return {
        "layers": len(kv_shapes),
        "kv_floats_per_token": float(total_floats),
        "theoretical_bytes_per_token": round(total_bytes, 2),
        "bits": float(bits),
        "group_size": float(group_size),
    }


def _apply_rotary_pos_emb_compat(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    apply_fn: Callable[..., torch.Tensor],
) -> torch.Tensor:
    return apply_fn(x, cos, sin, unsqueeze_dim=2)


def _repeat_kv(kv: torch.Tensor, n_rep: int) -> torch.Tensor:
    if n_rep == 1:
        return kv
    b, h, s, d = kv.shape
    return kv[:, :, None, :, :].expand(b, h, n_rep, s, d).reshape(b, h * n_rep, s, d)


def build_concat_kv_additive_mask(
    q_len: int,
    doc_len: int,
    self_k_len: int,
    dtype: torch.dtype,
    device: torch.device,
    doc_logit_bias: float = 0.0,
    *,
    doc_logit_bias_vec: Optional[torch.Tensor] = None,
    sliding_window: Optional[int] = None,
    q_start_pos: Optional[int] = None,
    self_k_start_pos: Optional[int] = None,
) -> torch.Tensor:
    """Build 4D additive float mask [1, 1, q_len, doc_len + self_k_len] with ZERO host sync.

    Enforces causality (k <= q) and, when `sliding_window` is provided, enforces the
    local sliding receptive field (k > q - sliding_window) across BOTH document keys
    and self keys using absolute positions. Optionally adds a per-token additive bias
    vector `doc_logit_bias_vec` (`[doc_len]`) across document key positions before masking.
    """
    if q_len < 0 or doc_len < 0 or self_k_len < 0:
        raise ValueError(
            f"Negative mask dimension: q_len={q_len}, doc_len={doc_len}, self_k_len={self_k_len}"
        )
    neg_inf = torch.finfo(dtype).min if dtype.is_floating_point else -1e9
    total_k = doc_len + self_k_len
    mask = torch.zeros((1, 1, q_len, total_k), dtype=dtype, device=device)
    if doc_len > 0 and doc_logit_bias != 0.0:
        mask[:, :, :, :doc_len] = float(doc_logit_bias)
    if doc_len > 0 and doc_logit_bias_vec is not None:
        if doc_logit_bias_vec.ndim == 2:
            if int(doc_logit_bias_vec.shape[0]) != q_len or int(doc_logit_bias_vec.shape[1]) != doc_len:
                raise ValueError(
                    f"2D doc_logit_bias_vec shape {tuple(doc_logit_bias_vec.shape)} != (q_len={q_len}, doc_len={doc_len})"
                )
            mask[:, :, :, :doc_len] = mask[:, :, :, :doc_len] + doc_logit_bias_vec.to(
                dtype=dtype, device=device
            ).view(1, 1, q_len, doc_len)
        elif doc_logit_bias_vec.ndim == 1:
            if int(doc_logit_bias_vec.numel()) != doc_len:
                raise ValueError(
                    f"doc_logit_bias_vec length {int(doc_logit_bias_vec.numel())} != doc_len {doc_len}"
                )
            mask[:, :, :, :doc_len] = mask[:, :, :, :doc_len] + doc_logit_bias_vec.to(
                dtype=dtype, device=device
            ).view(1, 1, 1, doc_len)
        else:
            raise ValueError(
                f"doc_logit_bias_vec must be 1D [doc_len] or 2D [q_len, doc_len], got ndim={doc_logit_bias_vec.ndim}"
            )
    if q_len == 0 or total_k == 0:
        return mask

    self_start = int(doc_len if self_k_start_pos is None else self_k_start_pos)
    q_start = int((self_start + self_k_len - q_len) if q_start_pos is None else q_start_pos)

    if doc_len > 0 and self_k_len > 0:
        k_pos = torch.cat(
            [
                torch.arange(0, doc_len, device=device),
                torch.arange(self_start, self_start + self_k_len, device=device),
            ],
            dim=0,
        )
    elif doc_len > 0:
        k_pos = torch.arange(0, doc_len, device=device)
    else:
        k_pos = torch.arange(self_start, self_start + self_k_len, device=device)

    q_pos = torch.arange(q_start, q_start + q_len, device=device)[:, None]
    allowed = k_pos[None, :] <= q_pos
    if sliding_window is not None:
        win = int(sliding_window)
        if win <= 0:
            raise ValueError(f"sliding_window must be positive when set, got {sliding_window}")
        allowed = allowed & (k_pos[None, :] > (q_pos - win))
    mask = mask.masked_fill(~allowed.unsqueeze(0).unsqueeze(0), neg_inf)
    return mask


def _build_question_prompt(question: str) -> str:
    return f"Answer concisely with the exact current value from memory.\nQuestion: {question}\nAnswer:"


def build_paired_token_ids(
    tokenizer: Any,
    doc_text: str,
    question_text: str,
) -> Tuple[List[int], List[int]]:
    """Return exact `(doc_ids, q_ids)` shared identically by oracle_text, concat_kv,
    and numerical equivalence checks (single BOS at doc start, `\n` separator).
    """
    bos = getattr(tokenizer, "bos_token_id", None)
    doc_body = tokenizer(f"{doc_text}\n", add_special_tokens=False).input_ids
    doc_ids = ([int(bos)] + [int(x) for x in doc_body]) if bos is not None else [int(x) for x in doc_body]
    q_ids = [int(x) for x in tokenizer(_build_question_prompt(question_text), add_special_tokens=False).input_ids]
    return doc_ids, q_ids


def _format_did_doc_text(content: str, tenant_id: int, status: str) -> str:
    return f"[TENANT={int(tenant_id)} STATUS={str(status).upper()}] {content}"


class MongrelKvDonorAdapter(nn.Module):
    """Lightweight trainable donor-KV residual adapter + consumer layer gates."""

    def __init__(
        self,
        sliding_dim: int = 256,
        full_dim: int = 512,
        n_consumer_layers: int = 18,
        first_consumer_layer: int = FIRST_SHARED_LAYER,
        rank: int = 32,
        init_gate: float = 0.0,
        init_bias: float = 0.0,
    ) -> None:
        super().__init__()
        self.sliding_dim = int(sliding_dim)
        self.full_dim = int(full_dim)
        self.first_consumer_layer = int(first_consumer_layer)
        self.n_consumer_layers = int(n_consumer_layers)
        self.rank = int(rank)

        self.gates = nn.Parameter(torch.full((self.n_consumer_layers,), float(init_gate), dtype=torch.float32))

        self.s_k_down = nn.Linear(self.sliding_dim, self.rank, bias=False)
        self.s_k_up = nn.Linear(self.rank, self.sliding_dim, bias=False)
        self.s_v_down = nn.Linear(self.sliding_dim, self.rank, bias=False)
        self.s_v_up = nn.Linear(self.rank, self.sliding_dim, bias=False)

        self.f_k_down = nn.Linear(self.full_dim, self.rank, bias=False)
        self.f_k_up = nn.Linear(self.rank, self.full_dim, bias=False)
        self.f_v_down = nn.Linear(self.full_dim, self.rank, bias=False)
        self.f_v_up = nn.Linear(self.rank, self.full_dim, bias=False)

        for up in (self.s_k_up, self.s_v_up, self.f_k_up, self.f_v_up):
            nn.init.zeros_(up.weight)

    def adapt_donor_kv(
        self,
        k: torch.Tensor,
        v: torch.Tensor,
        *,
        is_sliding: bool,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        dtype = k.dtype
        kf = k.float()
        vf = v.float()
        if is_sliding:
            dk = self.s_k_up(F.gelu(self.s_k_down(kf)))
            dv = self.s_v_up(F.gelu(self.s_v_down(vf)))
        else:
            dk = self.f_k_up(F.gelu(self.f_k_down(kf)))
            dv = self.f_v_up(F.gelu(self.f_v_down(vf)))
        return (kf + dk).to(dtype), (vf + dv).to(dtype)

    def gate_for(self, layer_idx: int) -> torch.Tensor:
        return self.gates[layer_idx - self.first_consumer_layer]

    def param_count(self) -> int:
        return sum(p.numel() for p in self.parameters())


class _StopAfterMaxCaptureLayer(Exception):
    """Internal sentinel raised once the highest target layer captures live KV during VJP replay."""


class MongrelKvController:
    """Non-destructive wrapper around Gemma4TextAttention layers for P5.8 MongrelKV.

    When `enabled=False`, every wrapped layer delegates directly to the untouched
    original forward method, guaranteeing bit-exact `mem_off_max_abs_diff == 0.0`.
    Moves cached doc KV tensors to the target GPU device ONCE per example.
    """

    def __init__(
        self,
        layers: Sequence[nn.Module],
        apply_rotary_fn: Callable[..., torch.Tensor],
        attention_fn: Callable[..., Tuple[torch.Tensor, Optional[torch.Tensor]]],
        *,
        sliding_window: Optional[int] = None,
    ) -> None:
        self.layers = list(layers)
        self.apply_rotary_fn = apply_rotary_fn
        self.attention_fn = attention_fn
        self._orig_forwards: List[Callable[..., Any]] = []
        self._installed = False

        self.enabled: bool = False
        self.mode: str = "off"  # "off" | "capture" | "capture_live" | "concat_kv" | "partitioned_residual"
        self.target_layers: Set[int] = set()
        self.captured_kv: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}
        self._capture_live_stop_layer: Optional[int] = None
        self.doc_kv: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}
        self.doc_kv_leaves: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}
        self.donor_adapter: Optional[MongrelKvDonorAdapter] = None
        self.sliding_donor_layer: int = SLIDING_DONOR_LAYER
        self.full_donor_layer: int = FULL_DONOR_LAYER
        self.first_consumer_layer: int = FIRST_SHARED_LAYER
        self.doc_logit_bias: float = 0.0
        self.sliding_doc_logit_bias: Optional[float] = None
        self.doc_logit_bias_vec: Optional[torch.Tensor] = None
        self.capture_doc_inputs: bool = False
        self.captured_doc_inputs: Dict[int, Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]] = {}
        self.doc_kv_live_recompute: bool = False
        self.doc_inputs_for_recompute: Dict[int, Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]] = {}
        self.doc_kv_quant_bits_by_layer: Dict[int, LayerBitsSpec] = {}
        self.last_live_doc_kv: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}
        self.capture_attn_layers: Set[int] = set()
        self.capture_attn_query_indices: Optional[torch.Tensor] = None
        self.capture_attn_detach: bool = True
        self.capture_attn_queries: bool = False
        self.captured_attn_scores: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}
        self.captured_attn_queries: Dict[int, Tuple[Any, ...]] = {}
        self.sliding_window: Optional[int] = (
            int(sliding_window) if sliding_window is not None else self._detect_sliding_window()
        )
        self._active_cache_id: Optional[int] = None
        self._self_seen_by_layer: Dict[int, int] = {}
        self._donor_seen_by_type: Dict[str, int] = {}

    def _detect_sliding_window(self) -> Optional[int]:
        for layer in self.layers:
            attn = getattr(layer, "self_attn", None)
            if attn is None:
                continue
            win = getattr(attn, "sliding_window", None)
            if win is not None and int(win) > 0:
                return int(win)
            cfg = getattr(attn, "config", None)
            cfg_win = getattr(cfg, "sliding_window", None) if cfg is not None else None
            if cfg_win is not None and int(cfg_win) > 0:
                return int(cfg_win)
        return None

    @staticmethod
    def _layer_is_sliding(attn: nn.Module) -> bool:
        flag = getattr(attn, "is_sliding", None)
        if flag is not None:
            return bool(flag)
        lt = getattr(attn, "layer_type", None)
        if lt == "sliding_attention":
            return True
        if lt == "full_attention":
            return False
        raise RuntimeError(
            "Intercepted attention layer exposes neither `is_sliding` nor a recognized `layer_type`"
        )

    def _layer_sliding_window(self, attn: nn.Module) -> Optional[int]:
        if not self._layer_is_sliding(attn):
            return None
        raw = getattr(attn, "sliding_window", None)
        if raw is None:
            cfg = getattr(attn, "config", None)
            raw = getattr(cfg, "sliding_window", None) if cfg is not None else None
        if raw is None:
            raw = self.sliding_window
        if raw is None:
            raise RuntimeError(
                "Sliding attention layer has no `sliding_window` configured on layer, config, or controller"
            )
        win = int(raw)
        if win <= 0:
            raise RuntimeError(f"Invalid non-positive sliding_window={win} on sliding attention layer")
        return win

    def _reset_cache_tracking(self) -> None:
        self._active_cache_id = None
        self._self_seen_by_layer = {}
        self._donor_seen_by_type = {}

    def _validate_installed_layers(self) -> None:
        for idx, layer in enumerate(self.layers):
            attn = layer.self_attn
            self._layer_is_sliding(attn)
        if len(self.layers) > max(self.sliding_donor_layer, self.full_donor_layer):
            s_attn = self.layers[self.sliding_donor_layer].self_attn
            f_attn = self.layers[self.full_donor_layer].self_attn
            if not self._layer_is_sliding(s_attn):
                raise RuntimeError(
                    f"sliding_donor_layer={self.sliding_donor_layer} is not a sliding attention layer"
                )
            if self._layer_is_sliding(f_attn):
                raise RuntimeError(
                    f"full_donor_layer={self.full_donor_layer} is unexpectedly a sliding attention layer"
                )
            if getattr(s_attn, "is_kv_shared_layer", False) or getattr(f_attn, "is_kv_shared_layer", False):
                raise RuntimeError("Configured donor layers must be KV-owning layers, not shared consumers")

    def _default_device(self) -> torch.device:
        for p in self.layers[0].parameters():
            return p.device
        return torch.device("cpu")

    def install(self) -> None:
        if self._installed:
            return
        self._validate_installed_layers()
        self._orig_forwards = [layer.self_attn.forward for layer in self.layers]
        for idx, layer in enumerate(self.layers):
            attn = layer.self_attn
            orig_fwd = self._orig_forwards[idx]
            attn.forward = self._make_wrapped_forward(idx, attn, orig_fwd)
        self._installed = True

    def uninstall(self) -> None:
        if not self._installed:
            return
        for idx, layer in enumerate(self.layers):
            layer.self_attn.forward = self._orig_forwards[idx]
        self._orig_forwards = []
        self._installed = False
        self._reset_cache_tracking()

    def set_off(self) -> None:
        self.enabled = False
        self.mode = "off"
        self.target_layers = set()
        self.doc_kv = {}
        self.doc_kv_leaves = {}
        self.captured_kv = {}
        self._capture_live_stop_layer = None
        self.doc_logit_bias = 0.0
        self.sliding_doc_logit_bias = None
        self.doc_logit_bias_vec = None
        self.capture_doc_inputs = False
        self.captured_doc_inputs = {}
        self.doc_kv_live_recompute = False
        self.doc_inputs_for_recompute = {}
        self.doc_kv_quant_bits_by_layer = {}
        self.last_live_doc_kv = {}
        self.capture_attn_layers = set()
        self.capture_attn_query_indices = None
        self.capture_attn_detach = True
        self.capture_attn_queries = False
        self.captured_attn_scores = {}
        self.captured_attn_queries = {}
        self._reset_cache_tracking()

    def start_capture(
        self,
        layer_indices: Sequence[int],
        *,
        capture_doc_inputs: bool = False,
        live_grad: bool = False,
    ) -> None:
        self.enabled = True
        self.mode = "capture_live" if live_grad else "capture"
        self.target_layers = set(int(i) for i in layer_indices)
        self.captured_kv = {}
        self._capture_live_stop_layer = (
            max(self.target_layers) if (live_grad and self.target_layers) else None
        )
        self.capture_doc_inputs = bool(capture_doc_inputs) and (not live_grad)
        self.captured_doc_inputs = {}
        self._reset_cache_tracking()

    def set_doc_live_recompute(
        self,
        doc_inputs: Optional[Dict[int, Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]]],
        *,
        quant_bits_by_layer: Optional[Dict[int, LayerBitsSpec]] = None,
    ) -> None:
        """Enable live per-layer K/V recomputation from detached doc hidden states (with STE quant)."""
        if not doc_inputs:
            self.doc_kv_live_recompute = False
            self.doc_inputs_for_recompute = {}
            self.doc_kv_quant_bits_by_layer = {}
            self.last_live_doc_kv = {}
            return
        self.doc_kv_live_recompute = True
        self.doc_inputs_for_recompute = dict(doc_inputs)
        self.doc_kv_quant_bits_by_layer = {
            int(k): normalize_layer_kv_bits(v) for k, v in (quant_bits_by_layer or {}).items()
        }
        self.last_live_doc_kv = {}

    def set_attn_capture(
        self,
        layer_indices: Optional[Sequence[int]],
        *,
        query_indices: Optional[torch.Tensor] = None,
        detach: bool = True,
        capture_queries: bool = False,
    ) -> None:
        """Capture scaled attention scores `(scores_fp32, valid_mask)` on specified layers."""
        if not layer_indices:
            self.capture_attn_layers = set()
            self.capture_attn_query_indices = None
            self.capture_attn_detach = True
            self.capture_attn_queries = False
            self.captured_attn_scores = {}
            self.captured_attn_queries = {}
            return
        self.capture_attn_layers = {int(i) for i in layer_indices}
        self.capture_attn_query_indices = query_indices
        self.capture_attn_detach = bool(detach)
        self.capture_attn_queries = bool(capture_queries)
        self.captured_attn_scores = {}
        self.captured_attn_queries = {}

    def resolve_global_attention_layers(self, scope_layers: Sequence[int]) -> List[int]:
        """Return sorted owning + shared-consumer global (non-sliding) layers covered by `scope_layers`."""
        scope_set = {int(i) for i in scope_layers}
        out: List[int] = []
        for idx, layer in enumerate(self.layers):
            attn = layer.self_attn
            if self._layer_is_sliding(attn):
                continue
            is_shared = bool(getattr(attn, "is_kv_shared_layer", False))
            if not is_shared:
                if idx in scope_set:
                    out.append(idx)
            else:
                if self.full_donor_layer in scope_set:
                    out.append(idx)
        return out

    def set_concat_kv(
        self,
        doc_kv: Dict[int, Tuple[torch.Tensor, torch.Tensor]],
        scope_layers: Sequence[int],
        *,
        target_device: Optional[torch.device] = None,
        doc_logit_bias: float = 0.0,
        sliding_doc_logit_bias: Optional[float] = None,
        doc_logit_bias_vec: Optional[torch.Tensor] = None,
        requires_kv_grad: bool = False,
    ) -> None:
        dev = target_device if target_device is not None else self._default_device()
        req = sorted(set(int(i) for i in scope_layers))
        missing = [li for li in req if li not in doc_kv]
        if missing:
            raise ValueError(f"doc_kv missing required scope layers: {missing}")
        expected_doc_len: Optional[int] = None
        staged: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}
        leaves: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}
        for li in req:
            k_t, v_t = doc_kv[li]
            if k_t.ndim != 4 or v_t.ndim != 4 or tuple(k_t.shape) != tuple(v_t.shape):
                raise ValueError(
                    f"doc_kv[{li}] K/V shapes must be identical rank-4 (B,H,L,D); "
                    f"got K={tuple(k_t.shape)}, V={tuple(v_t.shape)}"
                )
            d_len = int(k_t.shape[2])
            if expected_doc_len is None:
                expected_doc_len = d_len
            elif d_len != expected_doc_len:
                raise ValueError(
                    f"doc_kv[{li}] doc_len={d_len} does not match expected doc_len={expected_doc_len}"
                )
            k_dev = k_t.to(device=dev, non_blocking=True)
            v_dev = v_t.to(device=dev, non_blocking=True)
            if requires_kv_grad:
                k_leaf = k_dev.detach().clone().requires_grad_(True)
                v_leaf = v_dev.detach().clone().requires_grad_(True)
                staged[li] = (k_leaf, v_leaf)
                leaves[li] = (k_leaf, v_leaf)
            else:
                staged[li] = (k_dev, v_dev)
        staged_bias_vec: Optional[torch.Tensor] = None
        if doc_logit_bias_vec is not None:
            if doc_logit_bias_vec.ndim == 2:
                if expected_doc_len is not None and int(doc_logit_bias_vec.shape[1]) != expected_doc_len:
                    raise ValueError(
                        f"2D doc_logit_bias_vec dim1 {int(doc_logit_bias_vec.shape[1])} != expected doc_len {expected_doc_len}"
                    )
                if not torch.isfinite(doc_logit_bias_vec).all():
                    raise ValueError("doc_logit_bias_vec contains non-finite values")
                staged_bias_vec = doc_logit_bias_vec.to(device=dev, dtype=torch.float32, non_blocking=True)
            elif doc_logit_bias_vec.ndim == 1:
                if expected_doc_len is not None and int(doc_logit_bias_vec.numel()) != expected_doc_len:
                    raise ValueError(
                        f"doc_logit_bias_vec length {int(doc_logit_bias_vec.numel())} != expected doc_len {expected_doc_len}"
                    )
                if not torch.isfinite(doc_logit_bias_vec).all():
                    raise ValueError("doc_logit_bias_vec contains non-finite values")
                staged_bias_vec = doc_logit_bias_vec.to(device=dev, dtype=torch.float32, non_blocking=True)
            else:
                raise ValueError(
                    f"doc_logit_bias_vec must be 1D [doc_len] or 2D [q_len, doc_len], got ndim={doc_logit_bias_vec.ndim}"
                )
        self.enabled = True
        self.mode = "concat_kv"
        self.target_layers = set(req)
        self.doc_kv = staged
        self.doc_kv_leaves = leaves
        self.doc_logit_bias = float(doc_logit_bias)
        self.sliding_doc_logit_bias = (
            float(sliding_doc_logit_bias) if sliding_doc_logit_bias is not None else None
        )
        self.doc_logit_bias_vec = staged_bias_vec
        self.doc_kv_live_recompute = False
        self.doc_inputs_for_recompute = {}
        self.doc_kv_quant_bits_by_layer = {}
        self.last_live_doc_kv = {}
        self.capture_attn_layers = set()
        self.capture_attn_query_indices = None
        self.capture_attn_detach = True
        self.capture_attn_queries = False
        self.captured_attn_scores = {}
        self.captured_attn_queries = {}
        self._reset_cache_tracking()

    def consume_doc_kv_grads(
        self,
    ) -> Dict[int, Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]]:
        """Collect detached `(dL/dK_l, dL/dV_l)` from leaf KV tensors and clear leaf references."""
        out: Dict[int, Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]] = {}
        for li, (k_leaf, v_leaf) in self.doc_kv_leaves.items():
            gk = k_leaf.grad.detach().clone() if k_leaf.grad is not None else None
            gv = v_leaf.grad.detach().clone() if v_leaf.grad is not None else None
            out[int(li)] = (gk, gv)
        self.doc_kv_leaves = {}
        return out

    def set_doc_logit_bias_vec(
        self,
        doc_logit_bias_vec: Optional[torch.Tensor],
        *,
        target_device: Optional[torch.device] = None,
    ) -> None:
        """Live-update per-doc-token additive logit bias (1D [doc_len] or 2D [q_len, doc_len])."""
        if doc_logit_bias_vec is None:
            self.doc_logit_bias_vec = None
            return
        if doc_logit_bias_vec.ndim not in (1, 2):
            raise ValueError(
                f"doc_logit_bias_vec must be 1D [doc_len] or 2D [q_len, doc_len], got ndim={doc_logit_bias_vec.ndim}"
            )
        last_len = int(doc_logit_bias_vec.shape[-1])
        if self.doc_kv:
            any_k = next(iter(self.doc_kv.values()))[0]
            expected_doc_len = int(any_k.shape[2])
            if last_len != expected_doc_len:
                raise ValueError(
                    f"doc_logit_bias_vec doc dim {last_len} != expected doc_len {expected_doc_len}"
                )
            dev = target_device if target_device is not None else any_k.device
        else:
            dev = target_device if target_device is not None else doc_logit_bias_vec.device
        if not torch.isfinite(doc_logit_bias_vec).all():
            raise ValueError("doc_logit_bias_vec contains non-finite values")
        self.doc_logit_bias_vec = doc_logit_bias_vec.to(device=dev, dtype=torch.float32, non_blocking=True)

    def set_partitioned_residual(
        self,
        doc_kv: Dict[int, Tuple[torch.Tensor, torch.Tensor]],
        adapter: MongrelKvDonorAdapter,
    ) -> None:
        dev = adapter.gates.device
        self.enabled = True
        self.mode = "partitioned_residual"
        self.doc_kv = {
            li: (k.to(device=dev, non_blocking=True), v.to(device=dev, non_blocking=True))
            for li, (k, v) in doc_kv.items()
        }
        self.donor_adapter = adapter
        self.target_layers = set(range(self.first_consumer_layer, len(self.layers)))
        self._reset_cache_tracking()

    def _compute_qkv(
        self,
        attn: nn.Module,
        hidden_states: torch.Tensor,
        position_embeddings: Tuple[torch.Tensor, torch.Tensor],
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor], Tuple[int, ...]]:
        input_shape = hidden_states.shape[:-1]
        hidden_shape = (*input_shape, -1, attn.head_dim)
        cos, sin = position_embeddings

        query_states = attn.q_proj(hidden_states).view(hidden_shape)
        query_states = attn.q_norm(query_states)
        query_states = _apply_rotary_pos_emb_compat(query_states, cos, sin, self.apply_rotary_fn)
        query_states = query_states.transpose(1, 2)

        if getattr(attn, "is_kv_shared_layer", False):
            return query_states, None, None, input_shape

        key_states = attn.k_proj(hidden_states).view(hidden_shape)
        value_states = (
            attn.v_proj(hidden_states).view(hidden_shape)
            if getattr(attn, "v_proj", None) is not None
            else key_states
        )
        key_states = attn.k_norm(key_states)
        key_states = _apply_rotary_pos_emb_compat(key_states, cos, sin, self.apply_rotary_fn)
        key_states = key_states.transpose(1, 2)

        value_states = attn.v_norm(value_states)
        value_states = value_states.transpose(1, 2)
        return query_states, key_states, value_states, input_shape

    def _compute_kv_only(
        self,
        attn: nn.Module,
        hidden_states: torch.Tensor,
        position_embeddings: Tuple[torch.Tensor, torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Project only (K, V) from cached document hidden states (with gradients into k_proj/v_proj)."""
        input_shape = hidden_states.shape[:-1]
        hidden_shape = (*input_shape, -1, attn.head_dim)
        cos, sin = position_embeddings
        key_states = attn.k_proj(hidden_states).view(hidden_shape)
        value_states = (
            attn.v_proj(hidden_states).view(hidden_shape)
            if getattr(attn, "v_proj", None) is not None
            else key_states
        )
        key_states = attn.k_norm(key_states)
        key_states = _apply_rotary_pos_emb_compat(key_states, cos, sin, self.apply_rotary_fn)
        key_states = key_states.transpose(1, 2)
        value_states = attn.v_norm(value_states)
        value_states = value_states.transpose(1, 2)
        return key_states, value_states

    def _maybe_record_attn_scores(
        self,
        layer_idx: int,
        attn: nn.Module,
        q_s: torch.Tensor,
        k_rep: torch.Tensor,
        ext_mask: torch.Tensor,
        *,
        k_self: Optional[torch.Tensor] = None,
        v_self: Optional[torch.Tensor] = None,
    ) -> None:
        if layer_idx not in self.capture_attn_layers:
            return
        q_idx = self.capture_attn_query_indices
        if q_idx is not None:
            q_idx_dev = q_idx.to(device=q_s.device, dtype=torch.long)
            q_sub = q_s.index_select(2, q_idx_dev)
            mask_sub = ext_mask.index_select(2, q_idx_dev)
        else:
            q_sub = q_s
            mask_sub = ext_mask
        scale = float(getattr(attn, "scaling", 1.0))
        neg_thresh = (torch.finfo(mask_sub.dtype).min * 0.5) if mask_sub.dtype.is_floating_point else -1e8
        valid_mask = torch.isfinite(mask_sub) & (mask_sub > neg_thresh)
        raw_scores = torch.matmul(q_sub.float(), k_rep.float().transpose(-2, -1)) * scale
        safe_bias = torch.where(valid_mask, mask_sub.float(), torch.zeros_like(mask_sub, dtype=torch.float32))
        scores = torch.where(valid_mask, raw_scores + safe_bias, torch.full_like(raw_scores, -1e9))
        if self.capture_attn_detach:
            self.captured_attn_scores[layer_idx] = (scores.detach(), valid_mask.detach())
        else:
            self.captured_attn_scores[layer_idx] = (scores, valid_mask.detach())
        if self.capture_attn_queries:
            if k_self is not None and v_self is not None:
                self.captured_attn_queries[layer_idx] = (
                    q_sub.detach(),
                    mask_sub.detach(),
                    scale,
                    k_self.detach(),
                    v_self.detach(),
                )
            else:
                self.captured_attn_queries[layer_idx] = (
                    q_sub.detach(),
                    mask_sub.detach(),
                    scale,
                )

    def _make_wrapped_forward(
        self,
        layer_idx: int,
        attn: nn.Module,
        orig_fwd: Callable[..., Any],
    ) -> Callable[..., Any]:
        def wrapped(
            hidden_states: torch.Tensor,
            position_embeddings: Tuple[torch.Tensor, torch.Tensor],
            attention_mask: Optional[torch.Tensor],
            shared_kv_states: Any,
            cache: Any = None,
            **kwargs: Any,
        ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
            active_cache = cache if cache is not None else kwargs.get("past_key_values")

            def _call_orig() -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
                if cache is not None:
                    return orig_fwd(
                        hidden_states=hidden_states,
                        position_embeddings=position_embeddings,
                        attention_mask=attention_mask,
                        shared_kv_states=shared_kv_states,
                        cache=cache,
                        **kwargs,
                    )
                return orig_fwd(
                    hidden_states=hidden_states,
                    position_embeddings=position_embeddings,
                    attention_mask=attention_mask,
                    shared_kv_states=shared_kv_states,
                    **kwargs,
                )

            if not self.enabled or self.mode == "off":
                return _call_orig()

            if self.mode == "capture":
                if (not getattr(attn, "is_kv_shared_layer", False)) and (layer_idx in self.target_layers):
                    _, k_cap, v_cap, _ = self._compute_qkv(attn, hidden_states, position_embeddings)
                    assert k_cap is not None and v_cap is not None
                    self.captured_kv[layer_idx] = (k_cap.detach(), v_cap.detach())
                    if self.capture_doc_inputs:
                        cos_c, sin_c = position_embeddings
                        self.captured_doc_inputs[layer_idx] = (
                            hidden_states.detach(),
                            (cos_c.detach(), sin_c.detach()),
                        )
                return _call_orig()

            if self.mode == "capture_live":
                if (not getattr(attn, "is_kv_shared_layer", False)) and (layer_idx in self.target_layers):
                    k_cap, v_cap = self._compute_kv_only(attn, hidden_states, position_embeddings)
                    self.captured_kv[layer_idx] = (k_cap, v_cap)
                    if (
                        self._capture_live_stop_layer is not None
                        and layer_idx == self._capture_live_stop_layer
                    ):
                        raise _StopAfterMaxCaptureLayer()
                return _call_orig()

            if self.mode == "partitioned_residual":
                attn_out, attn_weights = _call_orig()
                if layer_idx in self.target_layers and self.donor_adapter is not None:
                    is_sl = bool(getattr(attn, "is_sliding", False))
                    d_idx = self.sliding_donor_layer if is_sl else self.full_donor_layer
                    if d_idx in self.doc_kv:
                        dk_raw, dv_raw = self.doc_kv[d_idx]
                        dk, dv = self.donor_adapter.adapt_donor_kv(dk_raw, dv_raw, is_sliding=is_sl)
                        input_shape = hidden_states.shape[:-1]
                        hidden_shape = (*input_shape, -1, attn.head_dim)
                        cos, sin = position_embeddings
                        q_ext = attn.q_proj(hidden_states).view(hidden_shape)
                        q_ext = attn.q_norm(q_ext)
                        q_ext = _apply_rotary_pos_emb_compat(q_ext, cos, sin, self.apply_rotary_fn)
                        q_ext = q_ext.transpose(1, 2)
                        n_rep = int(getattr(attn, "num_key_value_groups", 1))
                        k_rep = _repeat_kv(dk.to(q_ext.dtype), n_rep)
                        v_rep = _repeat_kv(dv.to(q_ext.dtype), n_rep)
                        scale = float(getattr(attn, "scaling", 1.0))
                        o_ext = F.scaled_dot_product_attention(
                            q_ext, k_rep, v_rep, attn_mask=None, dropout_p=0.0, is_causal=False, scale=scale
                        )
                        o_ext = o_ext.transpose(1, 2).reshape(*input_shape, -1).contiguous()
                        o_proj_ext = attn.o_proj(o_ext)
                        g = self.donor_adapter.gate_for(layer_idx).to(attn_out.dtype)
                        attn_out = attn_out + g * o_proj_ext
                return attn_out, attn_weights

            # mode == "concat_kv"
            is_shared = bool(getattr(attn, "is_kv_shared_layer", False))
            if (not is_shared) and (layer_idx not in self.target_layers):
                return _call_orig()

            if is_shared:
                is_sl = self._layer_is_sliding(attn)
                donor_idx = self.sliding_donor_layer if is_sl else self.full_donor_layer
                if donor_idx not in self.target_layers or donor_idx not in self.doc_kv:
                    return _call_orig()
                k_use, v_use = shared_kv_states[attn.layer_type]
                q_s, _, _, input_shape = self._compute_qkv(attn, hidden_states, position_embeddings)
                q_len = int(q_s.shape[2])
                doc_len = int(self.doc_kv[donor_idx][0].shape[2])
                self_k_len = int(k_use.shape[2]) - doc_len
                if self_k_len < 0:
                    raise RuntimeError(
                        f"Shared consumer layer {layer_idx} received KV shorter than doc_len "
                        f"({int(k_use.shape[2])} < {doc_len})"
                    )
                total_self_seen = self._donor_seen_by_type.get(attn.layer_type, self_k_len)
                self_k_start_pos = doc_len + total_self_seen - self_k_len
                q_start_pos = doc_len + total_self_seen - q_len
                eff_bias = (
                    self.sliding_doc_logit_bias
                    if (is_sl and self.sliding_doc_logit_bias is not None)
                    else self.doc_logit_bias
                )
                ext_mask = build_concat_kv_additive_mask(
                    q_len=q_len,
                    doc_len=doc_len,
                    self_k_len=self_k_len,
                    dtype=q_s.dtype,
                    device=q_s.device,
                    doc_logit_bias=eff_bias,
                    doc_logit_bias_vec=(None if is_sl else self.doc_logit_bias_vec),
                    sliding_window=self._layer_sliding_window(attn),
                    q_start_pos=q_start_pos,
                    self_k_start_pos=self_k_start_pos,
                )
                n_rep = int(getattr(attn, "num_key_value_groups", 1))
                k_rep_sh = _repeat_kv(k_use.to(q_s.dtype), n_rep)
                self._maybe_record_attn_scores(
                    layer_idx,
                    attn,
                    q_s,
                    k_rep_sh,
                    ext_mask,
                    k_self=k_use[:, :, doc_len:, :],
                    v_self=v_use[:, :, doc_len:, :],
                )
                attn_out = F.scaled_dot_product_attention(
                    q_s,
                    k_rep_sh,
                    _repeat_kv(v_use.to(q_s.dtype), n_rep),
                    attn_mask=ext_mask,
                    dropout_p=0.0,
                    is_causal=False,
                    scale=float(getattr(attn, "scaling", 1.0)),
                )
                attn_out = attn_out.transpose(1, 2).reshape(*input_shape, -1).contiguous()
                return attn.o_proj(attn_out), None

            # Owning layer IN target_layers: cache self-only KV, prepend already-on-device doc KV!
            q_s, k_self, v_self, input_shape = self._compute_qkv(attn, hidden_states, position_embeddings)
            assert k_self is not None and v_self is not None
            q_len = int(q_s.shape[2])
            cache_seen: Optional[int] = None
            if active_cache is not None:
                if id(active_cache) != self._active_cache_id:
                    self._active_cache_id = id(active_cache)
                    self._self_seen_by_layer = {}
                    self._donor_seen_by_type = {}
                try:
                    k_self, v_self = active_cache.update(k_self, v_self, layer_idx)
                except TypeError:
                    k_self, v_self = active_cache.update(k_self, v_self, layer_idx, kwargs=kwargs)
                get_seq_len = getattr(active_cache, "get_seq_length", None)
                if callable(get_seq_len):
                    try:
                        cache_seen = int(get_seq_len(layer_idx))
                    except TypeError:
                        cache_seen = int(get_seq_len())

            if self.doc_kv_live_recompute and layer_idx in self.doc_inputs_for_recompute:
                h_doc, (cos_doc, sin_doc) = self.doc_inputs_for_recompute[layer_idx]
                h_doc_dev = h_doc.to(device=k_self.device, dtype=hidden_states.dtype)
                pos_doc_dev = (
                    cos_doc.to(device=k_self.device, dtype=position_embeddings[0].dtype),
                    sin_doc.to(device=k_self.device, dtype=position_embeddings[1].dtype),
                )
                dk_live, dv_live = self._compute_kv_only(attn, h_doc_dev, pos_doc_dev)
                self.last_live_doc_kv[layer_idx] = (dk_live, dv_live)
                if layer_idx in self.doc_kv:
                    # Exact Straight-Through Estimator (STE) anchored to staged eval()-captured
                    # quantized doc KV: forward matches staged KV bit-for-bit (including BF16/Q4/Q8
                    # and eval() dropout parity) while identity gradient flows into k_proj/v_proj.
                    dk_staged, dv_staged = self.doc_kv[layer_idx]
                    dk_ref = dk_staged.to(device=dk_live.device, dtype=dk_live.dtype)
                    dv_ref = dv_staged.to(device=dv_live.device, dtype=dv_live.dtype)
                    dk = dk_live + (dk_ref - dk_live).detach()
                    dv = dv_live + (dv_ref - dv_live).detach()
                else:
                    kb_live, vb_live = normalize_layer_kv_bits(
                        self.doc_kv_quant_bits_by_layer.get(layer_idx, 16)
                    )
                    if kb_live in (4, 8):
                        dk = dk_live + (quantize_dequantize_kv(dk_live, kb_live) - dk_live).detach()
                    elif kb_live == 16 and dk_live.dtype != torch.bfloat16:
                        dk_bf = dk_live.to(dtype=torch.bfloat16).to(dtype=dk_live.dtype)
                        dk = dk_live + (dk_bf - dk_live).detach()
                    else:
                        dk = dk_live
                    if vb_live in (4, 8):
                        dv = dv_live + (quantize_dequantize_kv(dv_live, vb_live) - dv_live).detach()
                    elif vb_live == 16 and dv_live.dtype != torch.bfloat16:
                        dv_bf = dv_live.to(dtype=torch.bfloat16).to(dtype=dv_live.dtype)
                        dv = dv_live + (dv_bf - dv_live).detach()
                    else:
                        dv = dv_live
            else:
                dk, dv = self.doc_kv[layer_idx]
            if dk.dtype != k_self.dtype:
                dk = dk.to(dtype=k_self.dtype)
                dv = dv.to(dtype=v_self.dtype)
            doc_len = int(dk.shape[2])
            self_k_len = int(k_self.shape[2])
            if active_cache is None:
                total_self_seen = self_k_len
            else:
                prev_seen = self._self_seen_by_layer.get(layer_idx, 0)
                if cache_seen is not None and cache_seen == q_len and prev_seen > 0:
                    # Recycled cache object id for a fresh sequence.
                    self._self_seen_by_layer = {}
                    self._donor_seen_by_type = {}
                    prev_seen = 0
                total_self_seen = max(prev_seen + q_len, self_k_len)
                if cache_seen is not None and cache_seen >= self_k_len:
                    total_self_seen = max(total_self_seen, cache_seen)
                self._self_seen_by_layer[layer_idx] = total_self_seen

            self_k_start_pos = doc_len + total_self_seen - self_k_len
            q_start_pos = doc_len + total_self_seen - q_len

            k_cat = torch.cat([dk, k_self], dim=2)
            v_cat = torch.cat([dv, v_self], dim=2)

            if getattr(attn, "store_full_length_kv", False) and shared_kv_states is not None:
                shared_kv_states[attn.layer_type] = (k_cat, v_cat)
                self._donor_seen_by_type[attn.layer_type] = total_self_seen

            is_sl_own = self._layer_is_sliding(attn)
            eff_bias_own = (
                self.sliding_doc_logit_bias
                if (is_sl_own and self.sliding_doc_logit_bias is not None)
                else self.doc_logit_bias
            )
            ext_mask = build_concat_kv_additive_mask(
                q_len=q_len,
                doc_len=doc_len,
                self_k_len=self_k_len,
                dtype=q_s.dtype,
                device=q_s.device,
                doc_logit_bias=eff_bias_own,
                doc_logit_bias_vec=(None if is_sl_own else self.doc_logit_bias_vec),
                sliding_window=self._layer_sliding_window(attn),
                q_start_pos=q_start_pos,
                self_k_start_pos=self_k_start_pos,
            )
            n_rep = int(getattr(attn, "num_key_value_groups", 1))
            k_rep_own = _repeat_kv(k_cat, n_rep)
            self._maybe_record_attn_scores(
                layer_idx,
                attn,
                q_s,
                k_rep_own,
                ext_mask,
                k_self=k_self,
                v_self=v_self,
            )
            attn_out = F.scaled_dot_product_attention(
                q_s,
                k_rep_own,
                _repeat_kv(v_cat, n_rep),
                attn_mask=ext_mask,
                dropout_p=0.0,
                is_causal=False,
                scale=float(getattr(attn, "scaling", 1.0)),
            )
            attn_out = attn_out.transpose(1, 2).reshape(*input_shape, -1).contiguous()
            return attn.o_proj(attn_out), None

        return wrapped


@torch.no_grad()
def extract_doc_kv_pages_from_ids(
    base_model: Any,
    controller: MongrelKvController,
    doc_ids: Sequence[int],
    device: str,
    layer_indices: Sequence[int] = tuple(range(0, 24)),
    pos_offset: int = 0,
    position_ids_override: Optional[Sequence[int]] = None,
    *,
    return_doc_inputs: bool = False,
) -> Any:
    """Extract post-norm, post-RoPE owning-layer (K, V) pages from exact token IDs.

    When `return_doc_inputs=True`, also returns detached `(hidden_states, (cos, sin))`
    at each captured owning layer so W19 self-distillation can recompute live document
    K/V with direct gradients into `k_proj`/`v_proj` without storing a 24-layer doc graph.
    """
    inp_ids = torch.tensor([list(doc_ids)], dtype=torch.long, device=device)
    if position_ids_override is not None:
        if len(position_ids_override) != int(inp_ids.shape[1]):
            raise ValueError(
                f"position_ids_override length {len(position_ids_override)} != doc_ids length {int(inp_ids.shape[1])}"
            )
        pos_ids = torch.tensor([list(int(p) for p in position_ids_override)], dtype=torch.long, device=device)
    else:
        start_pos = int(pos_offset)
        pos_ids = torch.arange(start_pos, start_pos + inp_ids.shape[1], device=device).unsqueeze(0)
    if return_doc_inputs:
        controller.start_capture(layer_indices, capture_doc_inputs=True)
    else:
        controller.start_capture(layer_indices)
    saved_dropout_modes: List[Tuple[nn.Module, bool]] = []
    for mod in base_model.modules():
        if isinstance(mod, nn.Dropout) and mod.training:
            saved_dropout_modes.append((mod, True))
            mod.eval()
    try:
        base_model(
            input_ids=inp_ids,
            position_ids=pos_ids,
            cache_position=pos_ids[0],
            use_cache=False,
        )
    finally:
        pages = dict(controller.captured_kv)
        doc_inputs = dict(controller.captured_doc_inputs) if return_doc_inputs else None
        controller.set_off()
        for mod, _ in saved_dropout_modes:
            mod.train(True)
    if return_doc_inputs:
        return pages, int(inp_ids.shape[1]), doc_inputs
    return pages, int(inp_ids.shape[1])


def replay_doc_kv_vjp(
    base_model: Any,
    controller: MongrelKvController,
    doc_ids: Sequence[int],
    device: str,
    layer_indices: Sequence[int],
    kv_grads: Dict[int, Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]],
    pos_offset: int = 0,
    position_ids_override: Optional[Sequence[int]] = None,
    *,
    deterministic_dropout: bool = True,
) -> int:
    """Pass 2 of Two-Pass Full-Document VJP Replay (W20 / MHSP / CHSP).

    Replays the document forward `0..=max(layer_indices)` under autograd (early-exiting
    immediately after the highest target layer captures live `(K, V)`) and backpropagates
    the exact vector-Jacobian product:
        `L_vjp = sum_l <sg(g^K_l), K_l(theta)> + <sg(g^V_l), V_l(theta)>`
    into ALL document-writer layers `0..=max(layer_indices)`.

    Gradient-checkpointing safe: temporarily disables checkpointing ONLY on target layers
    so intermediate non-target layers remain checkpointed while captured `(K, V)` stay
    attached to the autograd graph. Fails closed if any active term is non-finite or
    detached from autograd.
    """
    active_layers: List[int] = []
    for li in sorted({int(i) for i in layer_indices}):
        gk, gv = kv_grads.get(li, (None, None))
        if gk is not None and not torch.isfinite(gk).all():
            raise RuntimeError(f"replay_doc_kv_vjp received non-finite K gradient for layer {li}")
        if gv is not None and not torch.isfinite(gv).all():
            raise RuntimeError(f"replay_doc_kv_vjp received non-finite V gradient for layer {li}")
        if gk is not None or gv is not None:
            active_layers.append(li)
    if not active_layers:
        return 0

    inp_ids = torch.tensor([list(doc_ids)], dtype=torch.long, device=device)
    if position_ids_override is not None:
        if len(position_ids_override) != int(inp_ids.shape[1]):
            raise ValueError(
                f"position_ids_override length {len(position_ids_override)} != doc_ids length {int(inp_ids.shape[1])}"
            )
        pos_ids = torch.tensor(
            [list(int(p) for p in position_ids_override)], dtype=torch.long, device=device
        )
    else:
        start_pos = int(pos_offset)
        pos_ids = torch.arange(start_pos, start_pos + inp_ids.shape[1], device=device).unsqueeze(0)

    saved_gc_flags: List[Tuple[nn.Module, bool]] = []
    saved_dropout_modes: List[Tuple[nn.Module, bool]] = []
    for li in active_layers:
        if 0 <= li < len(controller.layers):
            layer_mod = controller.layers[li]
            if hasattr(layer_mod, "gradient_checkpointing"):
                saved_gc_flags.append((layer_mod, bool(getattr(layer_mod, "gradient_checkpointing"))))
                setattr(layer_mod, "gradient_checkpointing", False)
    if deterministic_dropout:
        for mod in base_model.modules():
            if isinstance(mod, nn.Dropout) and mod.training:
                saved_dropout_modes.append((mod, True))
                mod.eval()

    controller.start_capture(active_layers, live_grad=True)
    captured: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}
    try:
        try:
            base_model(
                input_ids=inp_ids,
                position_ids=pos_ids,
                cache_position=pos_ids[0],
                use_cache=False,
            )
        except _StopAfterMaxCaptureLayer:
            pass
        captured = dict(controller.captured_kv)
        # Switch controller off for non-target recomputation while keeping dropout & GC
        # flags pinned throughout `vjp_surrogate.backward()` so checkpoint recompute
        # matches Pass 2 forward bit-for-bit.
        controller.set_off()
        vjp_terms: List[torch.Tensor] = []
        for li in active_layers:
            if li not in captured:
                raise RuntimeError(
                    f"replay_doc_kv_vjp failed to capture live KV for layer {li} (got {sorted(captured.keys())})"
                )
            k_live, v_live = captured[li]
            gk, gv = kv_grads[li]
            if gk is not None:
                if not k_live.requires_grad:
                    raise RuntimeError(
                        f"replay_doc_kv_vjp captured detached K tensor at layer {li}; check gradient checkpointing / requires_grad"
                    )
                vjp_terms.append(
                    (k_live.float() * gk.to(device=k_live.device, dtype=torch.float32).detach()).sum()
                )
            if gv is not None:
                if not v_live.requires_grad:
                    raise RuntimeError(
                        f"replay_doc_kv_vjp captured detached V tensor at layer {li}; check gradient checkpointing / requires_grad"
                    )
                vjp_terms.append(
                    (v_live.float() * gv.to(device=v_live.device, dtype=torch.float32).detach()).sum()
                )

        if not vjp_terms:
            return 0
        vjp_surrogate = torch.stack(vjp_terms).sum()
        vjp_surrogate.backward()
        return len(active_layers)
    finally:
        controller.set_off()
        for layer_mod, orig_gc in saved_gc_flags:
            setattr(layer_mod, "gradient_checkpointing", orig_gc)
        for mod, _ in saved_dropout_modes:
            mod.train(True)


def verify_startup_concat_kv_equivalence(
    base_model: Any,
    controller: MongrelKvController,
    tokenizer: Any,
    device: str,
    *,
    scope_layers: Sequence[int] = SCOPE_LAYERS["full_0_23"],
    quant_scope_layers: Optional[Sequence[int]] = None,
    quant_layer_bits: Optional[Dict[int, LayerBitsSpec]] = None,
    min_cosine: float = 0.995,
    decode_steps: int = 8,
    require_cached_decode: bool = False,
) -> Dict[str, Any]:
    """Hardened startup equivalence gate shared across P5.8, P5.7, and LoRA training:
    1. Multi-suffix verification (3 distinct questions over a heterogeneous multi-record document)
       with strict `torch.isfinite` enforcement on both reference and concat_kv logits.
    2. Non-repetitive long-context (`d_len > 512`) probe with unique numbered records.
    3. Multi-step (`decode_steps=8`) teacher-forced cached continuation verifying live
       `past_key_values` rollover and single-token position tracking against uninterrupted decode.
    4. Optional quantized (`l23q8_restq4` / asymmetric `K=Q8, V=Q4`) logit cosine, post-SDPA
       frozen-query `d_K`/`d_V`/`d_H` decomposition across early owners / donor / shared layers,
       and telemetry-only attention-capture share.
    """
    eq_doc = (
        "[mem:101] Service alpha (port) is configured to 41827 in environment prod; owner is platform-net. [/mem:101]\n"
        "[mem:102] Service beta (port) is configured to 52911 in environment staging; owner is edge-infra. [/mem:102]\n"
        "[mem:103] Service gamma (port) is deprecated since release v4.2; replacement is alpha. [/mem:103]"
    )
    suffixes = [
        "What is the port of service alpha?",
        "Which owner team manages service beta in staging?",
        "What is the port of service delta in environment prod?",
    ]
    suffix_results: List[Dict[str, Any]] = []
    for s_idx, q_str in enumerate(suffixes):
        eq_d_ids, eq_q_ids = build_paired_token_ids(tokenizer, eq_doc, q_str)
        eq_full = torch.tensor([eq_d_ids + eq_q_ids], dtype=torch.long, device=device)
        controller.set_off()
        with torch.no_grad():
            full_ref_logits = base_model(input_ids=eq_full, use_cache=False).logits[:, -1, :].float()
        eq_pages, eq_d_len = extract_doc_kv_pages_from_ids(
            base_model, controller, eq_d_ids, device, scope_layers
        )
        controller.set_concat_kv(eq_pages, scope_layers, target_device=torch.device(device))
        try:
            with torch.no_grad():
                eq_qt = torch.tensor([eq_q_ids], dtype=torch.long, device=device)
                eq_pos = torch.arange(eq_d_len, eq_d_len + eq_qt.shape[1], device=device).unsqueeze(0)
                cat_logits = base_model(input_ids=eq_qt, position_ids=eq_pos, use_cache=True).logits[:, -1, :].float()
        finally:
            controller.set_off()
        if not torch.isfinite(full_ref_logits).all() or not torch.isfinite(cat_logits).all():
            raise RuntimeError(
                f"concat_kv equivalence FAILED on suffix {s_idx}: non-finite logits detected"
            )
        max_diff = float((full_ref_logits - cat_logits).abs().max().item())
        cos = float(F.cosine_similarity(full_ref_logits, cat_logits, dim=-1).item())
        top1 = bool(int(full_ref_logits.argmax(-1).item()) == int(cat_logits.argmax(-1).item()))
        if not math.isfinite(cos) or cos < float(min_cosine):
            raise RuntimeError(
                f"concat_kv equivalence FAILED on suffix {s_idx}: cos={cos:.6f}, max_abs_diff={max_diff:.5f}"
            )
        suffix_results.append(
            {
                "suffix_idx": s_idx,
                "max_abs_diff": round(max_diff, 5),
                "cosine": round(cos, 6),
                "top1_match": top1,
                "doc_tokens": int(eq_d_len),
            }
        )

    # Non-repetitive long-context (> sliding_window=512) probe with distinct records
    # plus teacher-forced cached continuation (`decode_steps` steps).
    long_q = "What is the port and owner of svc_039?"
    long_records: List[str] = []
    leq_d_ids: List[int] = []
    leq_q_ids: List[int] = []
    for batch_end in (48, 84, 128, 180):
        while len(long_records) < batch_end:
            i = len(long_records)
            long_records.append(
                f"[mem:{1000 + i}] service=svc_{i:03d} host=node-{i % 17:02d}.internal port={20000 + i * 37} "
                f"owner=team_{chr(97 + (i % 26))}{i % 9} shard=s{i:02d} region=r{i % 5} [/mem:{1000 + i}]"
            )
        leq_d_ids, leq_q_ids = build_paired_token_ids(tokenizer, "\n".join(long_records), long_q)
        if len(leq_d_ids) > 540:
            break
    leq_full = torch.tensor([leq_d_ids + leq_q_ids], dtype=torch.long, device=device)
    n_decode_steps = max(0, int(decode_steps))
    controller.set_off()
    ref_step_tokens: List[int] = []
    ref_step_logits: List[torch.Tensor] = []
    with torch.no_grad():
        ref_out = base_model(input_ids=leq_full, use_cache=(n_decode_steps > 0))
        lfull_ref_logits = ref_out.logits[:, -1, :].float()
        ref_past = getattr(ref_out, "past_key_values", None)
        if n_decode_steps > 0 and ref_past is not None:
            cur_ref_l = lfull_ref_logits
            cur_pos = int(leq_full.shape[1])
            for _step in range(n_decode_steps):
                next_tok = int(cur_ref_l.argmax(-1).item())
                ref_step_tokens.append(next_tok)
                step_ids = torch.tensor([[next_tok]], dtype=torch.long, device=device)
                step_pos = torch.tensor([[cur_pos]], dtype=torch.long, device=device)
                ref_out_s = base_model(
                    input_ids=step_ids,
                    position_ids=step_pos,
                    past_key_values=ref_past,
                    use_cache=True,
                )
                ref_past = getattr(ref_out_s, "past_key_values", None)
                cur_ref_l = ref_out_s.logits[:, -1, :].float()
                ref_step_logits.append(cur_ref_l)
                cur_pos += 1
                if ref_past is None:
                    break
        elif n_decode_steps > 0 and require_cached_decode:
            raise RuntimeError(
                "concat_kv startup gate requires cached decode continuation, "
                "but reference forward returned past_key_values=None"
            )

    leq_pages, leq_d_len = extract_doc_kv_pages_from_ids(
        base_model, controller, leq_d_ids, device, scope_layers
    )
    cat_step_logits: List[torch.Tensor] = []
    controller.set_concat_kv(leq_pages, scope_layers, target_device=torch.device(device))
    try:
        with torch.no_grad():
            leq_qt = torch.tensor([leq_q_ids], dtype=torch.long, device=device)
            leq_pos = torch.arange(leq_d_len, leq_d_len + leq_qt.shape[1], device=device).unsqueeze(0)
            cat_out = base_model(input_ids=leq_qt, position_ids=leq_pos, use_cache=True)
            lcat_logits = cat_out.logits[:, -1, :].float()
            cat_past = getattr(cat_out, "past_key_values", None)
            if ref_step_tokens and cat_past is not None:
                cur_pos = leq_d_len + int(leq_qt.shape[1])
                for next_tok in ref_step_tokens:
                    step_ids = torch.tensor([[next_tok]], dtype=torch.long, device=device)
                    step_pos = torch.tensor([[cur_pos]], dtype=torch.long, device=device)
                    cat_out_s = base_model(
                        input_ids=step_ids,
                        position_ids=step_pos,
                        past_key_values=cat_past,
                        use_cache=True,
                    )
                    cat_past = getattr(cat_out_s, "past_key_values", None)
                    cat_step_logits.append(cat_out_s.logits[:, -1, :].float())
                    cur_pos += 1
                    if cat_past is None:
                        break
            elif ref_step_tokens and require_cached_decode:
                raise RuntimeError(
                    "concat_kv startup gate requires cached decode continuation, "
                    "but concat_kv forward returned past_key_values=None"
                )
    finally:
        controller.set_off()
    leq_max_diff = float((lfull_ref_logits - lcat_logits).abs().max().item())
    leq_cos = float(F.cosine_similarity(lfull_ref_logits, lcat_logits, dim=-1).item())
    leq_top1 = bool(int(lfull_ref_logits.argmax(-1).item()) == int(lcat_logits.argmax(-1).item()))
    if leq_d_len <= 512:
        raise RuntimeError(f"concat_kv long equivalence probe too short: d_len={leq_d_len} <= 512")
    if (
        not torch.isfinite(lfull_ref_logits).all()
        or not torch.isfinite(lcat_logits).all()
        or not math.isfinite(leq_cos)
        or leq_cos < float(min_cosine)
    ):
        raise RuntimeError(
            f"concat_kv(d_len={leq_d_len}) non-repetitive long equivalence FAILED: "
            f"cos={leq_cos:.6f}, max_abs_diff={leq_max_diff:.5f}"
        )

    cached_decode_report: Optional[Dict[str, Any]] = None
    if ref_step_logits and cat_step_logits:
        n_cmp = min(len(ref_step_logits), len(cat_step_logits))
        if require_cached_decode and n_cmp < n_decode_steps:
            raise RuntimeError(
                f"concat_kv cached decode continuation produced {n_cmp} steps < required {n_decode_steps}"
            )
        min_step_cos = 1.0
        max_step_diff = 0.0
        worst_step = 0
        top1_matches = 0
        for s_idx in range(n_cmp):
            rl = ref_step_logits[s_idx]
            cl = cat_step_logits[s_idx]
            if not torch.isfinite(rl).all() or not torch.isfinite(cl).all():
                raise RuntimeError(
                    f"concat_kv cached decode continuation FAILED at step {s_idx}: non-finite logits"
                )
            scos = float(F.cosine_similarity(rl, cl, dim=-1).item())
            sdiff = float((rl - cl).abs().max().item())
            if not math.isfinite(scos) or scos < float(min_cosine):
                raise RuntimeError(
                    f"concat_kv cached decode continuation FAILED at step {s_idx}: "
                    f"cos={scos:.6f} < {min_cosine}, max_abs_diff={sdiff:.5f}"
                )
            if scos < min_step_cos:
                min_step_cos = scos
                worst_step = s_idx
            max_step_diff = max(max_step_diff, sdiff)
            if int(rl.argmax(-1).item()) == int(cl.argmax(-1).item()):
                top1_matches += 1
        cached_decode_report = {
            "steps": n_cmp,
            "min_cosine": round(min_step_cos, 6),
            "max_abs_diff": round(max_step_diff, 5),
            "worst_step": worst_step,
            "top1_matches": top1_matches,
            "top1_mismatches": n_cmp - top1_matches,
        }

    quant_diag: Optional[Dict[str, Any]] = None
    if quant_scope_layers and quant_layer_bits:
        q_scope = tuple(int(x) for x in quant_scope_layers)
        q_pages = quantize_pages_per_layer(
            leq_pages, q_scope, default_bits=8, layer_bits_override=quant_layer_bits
        )
        global_layers = controller.resolve_global_attention_layers(q_scope)
        last_q_idx = torch.tensor([len(leq_q_ids) - 1], dtype=torch.long, device=device)
        donor_layer_map: Dict[int, int] = {}
        for gl in global_layers:
            if gl < len(controller.layers) and bool(
                getattr(controller.layers[gl].self_attn, "is_kv_shared_layer", False)
            ):
                donor_layer_map[gl] = controller.full_donor_layer
        # Capture frozen reference queries on the unquantized q_scope pass for true post-SDPA d_K/d_V.
        frozen_ref_queries: Dict[int, Tuple[Any, ...]] = {}
        if global_layers:
            controller.set_concat_kv(leq_pages, q_scope, target_device=torch.device(device))
            controller.set_attn_capture(
                global_layers, query_indices=last_q_idx, detach=True, capture_queries=True
            )
            try:
                with torch.no_grad():
                    leq_qt = torch.tensor([leq_q_ids], dtype=torch.long, device=device)
                    leq_pos = torch.arange(leq_d_len, leq_d_len + leq_qt.shape[1], device=device).unsqueeze(0)
                    _ = base_model(input_ids=leq_qt, position_ids=leq_pos, use_cache=True)
                    frozen_ref_queries = dict(controller.captured_attn_queries)
            finally:
                controller.set_off()
        fidelity = compute_per_head_kv_fidelity(
            leq_pages,
            q_pages,
            q_scope,
            frozen_queries_by_layer=frozen_ref_queries or None,
            donor_layer_map=donor_layer_map or None,
        )
        controller.set_concat_kv(q_pages, q_scope, target_device=torch.device(device))
        controller.set_attn_capture(global_layers, query_indices=last_q_idx, detach=True)
        try:
            with torch.no_grad():
                leq_qt = torch.tensor([leq_q_ids], dtype=torch.long, device=device)
                leq_pos = torch.arange(leq_d_len, leq_d_len + leq_qt.shape[1], device=device).unsqueeze(0)
                q_logits = base_model(input_ids=leq_qt, position_ids=leq_pos, use_cache=True).logits[:, -1, :].float()
                q_attn = dict(controller.captured_attn_scores)
        finally:
            controller.set_off()
        q_logits_finite = bool(torch.isfinite(q_logits).all() and torch.isfinite(lfull_ref_logits).all())
        q_cos = (
            float(F.cosine_similarity(lfull_ref_logits, q_logits, dim=-1).item())
            if q_logits_finite
            else float("nan")
        )
        quant_startup_finite = q_logits_finite and math.isfinite(q_cos) and bool(fidelity.get("all_finite", True))
        donor_shared = [
            li
            for li in global_layers
            if li == controller.full_donor_layer or li >= controller.first_consumer_layer
        ]
        attn_cap = (
            compute_kv_attention_capture_diagnostics(
                q_attn, leq_d_len, donor_and_shared_layers=donor_shared
            )
            if q_attn
            else None
        )
        quant_diag = {
            "scope_layers": list(q_scope),
            "long_quant_vs_full_cosine": round(q_cos, 6) if math.isfinite(q_cos) else float("nan"),
            "quant_startup_finite": quant_startup_finite,
            "per_head_fidelity": fidelity,
            "attention_capture": attn_cap,
        }

    return {
        "short_suffixes": suffix_results,
        "concat_full_0_23_max_abs_diff": suffix_results[0]["max_abs_diff"],
        "concat_full_0_23_cosine": suffix_results[0]["cosine"],
        "concat_full_0_23_top1_match": suffix_results[0]["top1_match"],
        "long_doc_tokens": int(leq_d_len),
        "long_doc_non_repetitive": True,
        "concat_full_0_23_long_max_abs_diff": round(leq_max_diff, 5),
        "concat_full_0_23_long_cosine": round(leq_cos, 6),
        "concat_full_0_23_long_top1_match": leq_top1,
        "cached_decode_continuation": cached_decode_report,
        "quant_diagnostic": quant_diag,
    }


def _rotate_half_exact(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def _find_model_rotary_emb(base_model: Any) -> Any:
    """Locate the HF rotary_emb module on Gemma-4 / Bolt or wrapped PEFT models."""
    cur = base_model
    for _ in range(6):
        rot = getattr(cur, "rotary_emb", None)
        if rot is not None:
            return rot
        nxt = None
        for attr in ("language_model", "model", "base_model"):
            cand = getattr(cur, attr, None)
            if cand is not None and cand is not cur:
                nxt = cand
                break
        if nxt is None:
            break
        cur = nxt
    raise RuntimeError("Could not locate rotary_emb module on model for exact RoPE rebasing")


def shift_rope_keys_with_model(
    base_model: Any,
    k_tensor: torch.Tensor,
    old_positions: Sequence[int],
    new_positions: Sequence[int],
    *,
    layer_type: str = "full_attention",
) -> torch.Tensor:
    """Exact closed-form un-RoPE + re-RoPE of post-RoPE keys `[B, H, S, D]` using model rotary_emb.

    Handles full, partial, and Gemma-4 proportional RoPE identically because unrotated dims
    have `(cos=1, sin=0)` so `k * cos - rotate_half(k) * sin == k` bit-exactly.
    """
    if len(old_positions) != int(k_tensor.shape[2]) or len(new_positions) != int(k_tensor.shape[2]):
        raise ValueError(
            f"Position lengths ({len(old_positions)}, {len(new_positions)}) must match k seq_len {int(k_tensor.shape[2])}"
        )
    rotary = _find_model_rotary_emb(base_model)
    dev = k_tensor.device
    orig_dtype = k_tensor.dtype
    dummy = torch.zeros((1, int(k_tensor.shape[2]), int(k_tensor.shape[-1])), device=dev, dtype=torch.float32)
    old_pos_t = torch.tensor([list(int(p) for p in old_positions)], dtype=torch.long, device=dev)
    new_pos_t = torch.tensor([list(int(p) for p in new_positions)], dtype=torch.long, device=dev)
    try:
        cos_old, sin_old = rotary(dummy, old_pos_t, layer_type=layer_type)
        cos_new, sin_new = rotary(dummy, new_pos_t, layer_type=layer_type)
    except TypeError:
        cos_old, sin_old = rotary(dummy, old_pos_t)
        cos_new, sin_new = rotary(dummy, new_pos_t)
    # Shapes: [1, 1, S, D] broadcast cleanly against [B, H, S, D].
    co = cos_old.float().unsqueeze(1)
    so = sin_old.float().unsqueeze(1)
    cn = cos_new.float().unsqueeze(1)
    sn = sin_new.float().unsqueeze(1)
    kf = k_tensor.float()
    denom = (co * co + so * so).clamp_min(1e-12)
    k_un = (kf * co - _rotate_half_exact(kf) * so) / denom
    k_re = k_un * cn + _rotate_half_exact(k_un) * sn
    return k_re.to(dtype=orig_dtype)


@torch.no_grad()
def splice_clean_slot_kv_pages(
    base_model: Any,
    controller: MongrelKvController,
    joint_pages: Dict[int, Tuple[torch.Tensor, torch.Tensor]],
    prefix_ids: Sequence[int],
    slot_ids: Sequence[int],
    slot_start_pos: int,
    scope_layers: Sequence[int],
    device: str,
) -> Dict[int, Tuple[torch.Tensor, torch.Tensor]]:
    """BOS-cloned contiguous prefill of one slot + global-layer exact RoPE rebase spliced into joint_pages.

    Prefills `[prefix_ids + slot_ids]` at contiguous positions `[0 .. p_len + s_len - 1]` so all
    local SWA layers see clean BOS + prefix context with zero cross-chunk contamination or RoPE gap,
    then re-RoPEs ONLY the full-attention `scope_layers` keys from `[p_len .. p_len + s_len - 1]`
    to `[slot_start_pos .. slot_start_pos + s_len - 1]` and splices them into a shallow copy of `joint_pages`.
    """
    p_len = len(prefix_ids)
    s_len = len(slot_ids)
    if s_len <= 0:
        return joint_pages
    comb_ids = list(int(t) for t in prefix_ids) + list(int(t) for t in slot_ids)
    clean_pages, _ = extract_doc_kv_pages_from_ids(
        base_model, controller, comb_ids, device, scope_layers, pos_offset=0
    )
    old_pos = list(range(p_len, p_len + s_len))
    new_pos = list(range(int(slot_start_pos), int(slot_start_pos) + s_len))
    out: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}
    for li, (jk, jv) in joint_pages.items():
        if li not in clean_pages:
            out[li] = (jk, jv)
            continue
        ck, cv = clean_pages[li]
        ck_body = ck[:, :, p_len : p_len + s_len, :].to(device=jk.device, dtype=jk.dtype)
        cv_body = cv[:, :, p_len : p_len + s_len, :].to(device=jv.device, dtype=jv.dtype)
        ck_rebased = shift_rope_keys_with_model(
            base_model, ck_body, old_pos, new_pos, layer_type="full_attention"
        )
        nk = jk.clone()
        nv = jv.clone()
        nk[:, :, slot_start_pos : slot_start_pos + s_len, :] = ck_rebased
        nv[:, :, slot_start_pos : slot_start_pos + s_len, :] = cv_body
        out[li] = (nk, nv)
    return out


def extract_block_attention_kv_pages(
    base_model: Any,
    controller: MongrelKvController,
    segment_ids_list: Sequence[Sequence[int]],
    device: str,
    layer_indices: Sequence[int] = tuple(range(0, 24)),
    *,
    prepend_shared_prefix: bool = True,
) -> Tuple[Dict[int, Tuple[torch.Tensor, torch.Tensor]], int, List[Tuple[int, int]]]:
    """Block-Attention baseline: encode each retrieved chunk independently with exact RoPE rebasing.

    When `prepend_shared_prefix=True` (default, matching published Block-Attention), segment 0
    (system prompt / `<bos>` / `<mem_result>` shared prefix) is prepended at positions `[0..P-1]`
    during each subsequent chunk's forward pass and dropped from the captured KV before
    concatenation, so every chunk stays in-distribution with zero cross-chunk attention and
    exact `[offset .. offset + len - 1]` RoPE positions. Set `prepend_shared_prefix=False`
    for strictly isolated per-segment encoding.
    """
    non_empty = [list(int(t) for t in seg) for seg in segment_ids_list if len(seg) > 0]
    if not non_empty:
        raise ValueError("extract_block_attention_kv_pages requires at least one non-empty token segment")
    layers = [int(li) for li in layer_indices]
    k_parts: Dict[int, List[torch.Tensor]] = {li: [] for li in layers}
    v_parts: Dict[int, List[torch.Tensor]] = {li: [] for li in layers}
    seg_spans: List[Tuple[int, int]] = []
    prefix_ids = non_empty[0] if (prepend_shared_prefix and len(non_empty) >= 2) else []
    p_len = len(prefix_ids)
    offset = 0
    for seg_idx, seg_ids in enumerate(non_empty):
        seg_len = len(seg_ids)
        if prepend_shared_prefix and seg_idx > 0 and p_len > 0:
            comb_ids = prefix_ids + seg_ids
            comb_pos = list(range(p_len)) + list(range(offset, offset + seg_len))
            seg_pages, _ = extract_doc_kv_pages_from_ids(
                base_model,
                controller,
                comb_ids,
                device,
                layers,
                position_ids_override=comb_pos,
            )
            for li in layers:
                k_t, v_t = seg_pages[li]
                k_parts[li].append(k_t[:, :, p_len:, :])
                v_parts[li].append(v_t[:, :, p_len:, :])
        else:
            seg_pages, _ = extract_doc_kv_pages_from_ids(
                base_model,
                controller,
                seg_ids,
                device,
                layers,
                pos_offset=offset,
            )
            for li in layers:
                k_t, v_t = seg_pages[li]
                k_parts[li].append(k_t)
                v_parts[li].append(v_t)
        seg_spans.append((offset, offset + seg_len))
        offset += seg_len
    pages_block: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {
        li: (torch.cat(k_parts[li], dim=-2), torch.cat(v_parts[li], dim=-2))
        for li in layers
    }
    return pages_block, offset, seg_spans


def blend_cacheblend_kv_pages(
    pages_block: Dict[int, Tuple[torch.Tensor, torch.Tensor]],
    pages_joint: Dict[int, Tuple[torch.Tensor, torch.Tensor]],
    seg_spans: Sequence[Tuple[int, int]],
    scope_layers: Sequence[int],
    *,
    recompute_ratio: float = 0.15,
    check_layer: int = 1,
    chunk_seg_indices: Optional[Sequence[int]] = None,
    exclude_end_pos: Optional[int] = None,
) -> Tuple[Dict[int, Tuple[torch.Tensor, torch.Tensor]], Dict[str, Any]]:
    """Oracle CacheBlend-style HKVD selective recomputation upper-bound baseline.

    Starts from independently encoded Block-Attention KV pages (`pages_block`), ranks
    all tokens after the shared prefix + first actual `[mem:ID]` chunk by their L2
    value-deviation (HKVD) against full cross-chunk KV (`pages_joint`) at `check_layer`,
    and splices the top `recompute_ratio` tokens across every layer in `scope_layers`
    from `pages_joint`.

    Note: Using exact `pages_joint` at the selected positions is an optimistic oracle
    upper bound for CacheBlend's selective recomputation budget, NOT a measured
    selective-recomputation runtime implementation.
    """
    ratio = float(recompute_ratio)
    if not math.isfinite(ratio) or ratio < 0.0 or ratio > 1.0:
        raise ValueError(f"recompute_ratio must be in [0.0, 1.0], got {recompute_ratio!r}")
    layers = [int(li) for li in scope_layers]
    if not layers:
        raise ValueError("scope_layers must be non-empty for blend_cacheblend_kv_pages")
    missing_b = [li for li in layers if li not in pages_block]
    missing_j = [li for li in layers if li not in pages_joint]
    if missing_b or missing_j:
        raise ValueError(
            f"Missing layers in blend_cacheblend_kv_pages: block_missing={missing_b}, joint_missing={missing_j}"
        )
    ref_li = layers[0]
    total_len = int(pages_block[ref_li][0].shape[-2])
    for li in layers:
        kb, vb = pages_block[li]
        kj, vj = pages_joint[li]
        if kb.shape != kj.shape or vb.shape != vj.shape or int(kb.shape[-2]) != total_len:
            raise ValueError(
                f"Shape mismatch at layer {li}: block=({tuple(kb.shape)}, {tuple(vb.shape)}), "
                f"joint=({tuple(kj.shape)}, {tuple(vj.shape)})"
            )
    eff_check = int(check_layer) if (int(check_layer) in pages_block and int(check_layer) in pages_joint) else min(layers)
    v_b_chk = pages_block[eff_check][1].float()
    v_j_chk = pages_joint[eff_check][1].float()
    # Per-token L2 value deviation across (batch, heads, head_dim) -> [S]
    diff_sq = (v_j_chk - v_b_chk).pow(2).sum(dim=(0, 1, 3))
    hkvd_scores = diff_sq.sqrt().detach().cpu().tolist()

    if exclude_end_pos is not None:
        first_cand = int(exclude_end_pos)
    elif chunk_seg_indices:
        first_chunk_idx = int(chunk_seg_indices[0])
        if 0 <= first_chunk_idx < len(seg_spans):
            first_cand = int(seg_spans[first_chunk_idx][1])
        else:
            raise ValueError(
                f"Invalid chunk_seg_indices[0]={first_chunk_idx} for len(seg_spans)={len(seg_spans)}"
            )
    else:
        first_cand = int(seg_spans[0][1]) if len(seg_spans) > 1 else total_len
    first_cand = max(0, min(first_cand, total_len))
    cand_positions = list(range(first_cand, total_len))
    n_cand = len(cand_positions)
    if ratio <= 0.0 or n_cand == 0:
        selected_pos: List[int] = []
    else:
        k_sel = min(n_cand, max(1, int(round(ratio * n_cand))))
        ranked = sorted(cand_positions, key=lambda p: (-float(hkvd_scores[p]), p))
        selected_pos = sorted(ranked[:k_sel])

    sel_set = set(selected_pos)
    unsel_pos = [p for p in cand_positions if p not in sel_set]
    pages_cb: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}
    for li in layers:
        kb, vb = pages_block[li]
        kj, vj = pages_joint[li]
        k_out = kb.clone()
        v_out = vb.clone()
        if selected_pos:
            sel_t = torch.tensor(selected_pos, dtype=torch.long, device=k_out.device)
            k_out[:, :, sel_t, :] = kj[:, :, sel_t, :].to(dtype=k_out.dtype, device=k_out.device)
            v_out[:, :, sel_t, :] = vj[:, :, sel_t, :].to(dtype=v_out.dtype, device=v_out.device)
        pages_cb[li] = (k_out, v_out)

    diag = {
        "baseline": "oracle_cacheblend_hkvd_upper_bound",
        "is_oracle_upper_bound": True,
        "latency_is_analytical_estimate": True,
        "recompute_ratio_target": round(ratio, 4),
        "effective_recompute_ratio": round(len(selected_pos) / float(n_cand), 4) if n_cand > 0 else 0.0,
        "n_segments": len(seg_spans),
        "n_chunks": len(chunk_seg_indices) if chunk_seg_indices else len(seg_spans),
        "excluded_prefix_and_chunk0_tokens": first_cand,
        "total_tokens": total_len,
        "n_candidate_tokens": n_cand,
        "n_blended_tokens": len(selected_pos),
        "check_layer": eff_check,
        "mean_selected_hkvd_l2": round(
            sum(hkvd_scores[p] for p in selected_pos) / max(1, len(selected_pos)), 4
        ) if selected_pos else 0.0,
        "mean_unselected_hkvd_l2": round(
            sum(hkvd_scores[p] for p in unsel_pos) / max(1, len(unsel_pos)), 4
        ) if unsel_pos else 0.0,
    }
    return pages_cb, diag


def resolve_eos_token_ids(base_model: Any, tokenizer: Any) -> Set[int]:
    """Union `generation_config.eos_token_id` and `tokenizer.eos_token_id` (int or iterable)."""
    stop_ids: Set[int] = set()
    for raw in (
        getattr(getattr(base_model, "generation_config", None), "eos_token_id", None),
        getattr(tokenizer, "eos_token_id", None),
    ):
        if raw is None:
            continue
        if isinstance(raw, int):
            stop_ids.add(int(raw))
        elif isinstance(raw, (list, tuple, set)):
            for item in raw:
                if item is not None:
                    stop_ids.add(int(item))
    return stop_ids


# Opt-in repetition penalty & anti-loop / anti-echo controls for greedy MongrelKV decoding
# (defaults disabled so every historical call site stays byte-identical).
_DEFAULT_REPETITION_PENALTY = 1.0
_DEFAULT_NO_REPEAT_NGRAM_SIZE = 0
_DEFAULT_BAN_PROTOCOL_ECHO_PREFIX_IDS: Tuple[Tuple[int, ...], ...] = ()


def set_default_repetition_penalty(value: float) -> None:
    """Set the process-wide default repetition penalty (must be finite and >= 1.0)."""
    global _DEFAULT_REPETITION_PENALTY
    v = float(value)
    if not math.isfinite(v) or v < 1.0:
        raise ValueError(f"repetition_penalty must be finite and >= 1.0 (got {value!r})")
    _DEFAULT_REPETITION_PENALTY = v


def get_default_repetition_penalty() -> float:
    return float(_DEFAULT_REPETITION_PENALTY)


def set_default_no_repeat_ngram_size(value: int) -> None:
    """Set the process-wide default no-repeat n-gram size (0 = disabled, or >= 2)."""
    global _DEFAULT_NO_REPEAT_NGRAM_SIZE
    v = int(value)
    if v != 0 and v < 2:
        raise ValueError(f"no_repeat_ngram_size must be 0 or >= 2 (got {value!r})")
    _DEFAULT_NO_REPEAT_NGRAM_SIZE = v


def get_default_no_repeat_ngram_size() -> int:
    return int(_DEFAULT_NO_REPEAT_NGRAM_SIZE)


def set_default_ban_protocol_echo_prefix_ids(token_seqs: Sequence[Sequence[int]]) -> None:
    """Set banned token-ID prefix sequences (matched at turn start against generated tokens)."""
    global _DEFAULT_BAN_PROTOCOL_ECHO_PREFIX_IDS
    cleaned: List[Tuple[int, ...]] = []
    for seq in token_seqs or ():
        tup = tuple(int(t) for t in seq)
        if tup:
            cleaned.append(tup)
    _DEFAULT_BAN_PROTOCOL_ECHO_PREFIX_IDS = tuple(cleaned)


def get_default_ban_protocol_echo_prefix_ids() -> Tuple[Tuple[int, ...], ...]:
    return _DEFAULT_BAN_PROTOCOL_ECHO_PREFIX_IDS


def apply_repetition_penalty(logits_row: torch.Tensor, prev_ids: Sequence[int], penalty: float) -> torch.Tensor:
    """HF/llama.cpp-style penalty over previously generated token ids (positive logits divided, negative multiplied)."""
    if penalty <= 1.0 or not prev_ids:
        return logits_row
    out = logits_row.float().clone()
    vsz = int(out.shape[-1])
    idx = torch.tensor(sorted({int(t) for t in prev_ids if 0 <= int(t) < vsz}), dtype=torch.long, device=out.device)
    if idx.numel() == 0:
        return out
    vals = out.index_select(-1, idx)
    out.index_copy_(-1, idx, torch.where(vals > 0, vals / penalty, vals * penalty))
    return out


def apply_no_repeat_ngram_mask(logits_row: torch.Tensor, prev_ids: Sequence[int], ngram_size: int) -> torch.Tensor:
    """Mask (`-inf`) any candidate token that would repeat an `ngram_size`-gram already in `prev_ids`."""
    n = int(ngram_size)
    if n < 2 or len(prev_ids) < n - 1:
        return logits_row
    prefix = tuple(int(t) for t in prev_ids[-(n - 1) :])
    banned: set[int] = set()
    limit = len(prev_ids) - n + 1
    for i in range(limit):
        if tuple(int(t) for t in prev_ids[i : i + n - 1]) == prefix:
            banned.add(int(prev_ids[i + n - 1]))
    if not banned:
        return logits_row
    out = logits_row.float().clone()
    vsz = int(out.shape[-1])
    for tid in banned:
        if 0 <= tid < vsz:
            out[tid] = float("-inf")
    return out


def apply_banned_prefix_mask(
    logits_row: torch.Tensor,
    prev_ids: Sequence[int],
    banned_seqs: Sequence[Sequence[int]],
) -> torch.Tensor:
    """Mask (`-inf`) the final token of any banned prefix sequence whose leading tokens match `prev_ids`."""
    if not banned_seqs:
        return logits_row
    plen = len(prev_ids)
    banned: set[int] = set()
    for seq in banned_seqs:
        if not seq:
            continue
        slen = len(seq)
        if plen == slen - 1 and (slen == 1 or tuple(int(t) for t in prev_ids) == tuple(int(t) for t in seq[:-1])):
            banned.add(int(seq[-1]))
    if not banned:
        return logits_row
    out = logits_row.float().clone()
    vsz = int(out.shape[-1])
    for tid in banned:
        if 0 <= tid < vsz:
            out[tid] = float("-inf")
    return out


@torch.no_grad()
def greedy_generate_with_mongrel_kv(
    base_model: Any,
    tokenizer: Any,
    prompt_ids: torch.Tensor,
    *,
    pos_offset: int = 0,
    max_new_tokens: int = 24,
    stop_token_ids: Optional[Sequence[int]] = None,
    stop_strings: Optional[Sequence[str]] = None,
    return_details: bool = False,
    logit_bias_fn: Optional[Callable[[Sequence[int]], Dict[int, float]]] = None,
    step_callback: Optional[Callable[[Sequence[int]], None]] = None,
    repetition_penalty: Optional[float] = None,
    no_repeat_ngram_size: Optional[int] = None,
    ban_protocol_echo_prefix_ids: Optional[Sequence[Sequence[int]]] = None,
) -> Any:
    """Greedy decode with explicit `position_ids` shift, full multi-EOS stopping, and optional anti-loop/trie controls."""
    rep_pen = float(_DEFAULT_REPETITION_PENALTY if repetition_penalty is None else repetition_penalty)
    no_rep_n = int(_DEFAULT_NO_REPEAT_NGRAM_SIZE if no_repeat_ngram_size is None else no_repeat_ngram_size)
    banned_prefixes = (
        _DEFAULT_BAN_PROTOCOL_ECHO_PREFIX_IDS
        if ban_protocol_echo_prefix_ids is None
        else ban_protocol_echo_prefix_ids
    )
    device = prompt_ids.device
    q_len = int(prompt_ids.shape[1])
    pos_ids = torch.arange(pos_offset, pos_offset + q_len, device=device).unsqueeze(0)
    out = base_model(input_ids=prompt_ids, position_ids=pos_ids, use_cache=True)
    first_logits = out.logits[:, -1, :].detach().float()
    past = out.past_key_values
    stop_ids = (
        {int(t) for t in stop_token_ids}
        if stop_token_ids is not None
        else resolve_eos_token_ids(base_model, tokenizer)
    )
    active_stop_strings = tuple(s for s in (stop_strings or ()) if s)
    gen_ids: List[int] = []
    stop_reason = "max_new_tokens" if max_new_tokens > 0 else "zero_budget"
    stop_token_id: Optional[int] = None

    def _pick_next(logits_row: torch.Tensor) -> int:
        if rep_pen > 1.0 and gen_ids:
            logits_row = apply_repetition_penalty(logits_row, gen_ids, rep_pen)
        if no_rep_n >= 2 and len(gen_ids) >= no_rep_n - 1:
            logits_row = apply_no_repeat_ngram_mask(logits_row, gen_ids, no_rep_n)
        if banned_prefixes:
            logits_row = apply_banned_prefix_mask(logits_row, gen_ids, banned_prefixes)
        if logit_bias_fn is not None:
            biases = logit_bias_fn(gen_ids)
            if biases:
                biased = logits_row.float().clone()
                vsz = int(biased.shape[-1])
                for tid, val in biases.items():
                    if 0 <= int(tid) < vsz:
                        biased[int(tid)] = biased[int(tid)] + float(val)
                return int(biased.argmax(dim=-1).item())
        return int(logits_row.argmax(dim=-1).item())

    next_tok = _pick_next(out.logits[0, -1, :])
    cur_pos = pos_offset + q_len
    for step in range(max_new_tokens):
        if next_tok in stop_ids:
            stop_reason = "eos"
            stop_token_id = next_tok
            break
        gen_ids.append(next_tok)
        if step_callback is not None:
            step_callback(gen_ids)
        if active_stop_strings:
            raw_so_far = tokenizer.decode(gen_ids, skip_special_tokens=False)
            hit_pos = -1
            for ss in active_stop_strings:
                idx = raw_so_far.find(ss)
                if idx != -1 and (hit_pos == -1 or idx < hit_pos):
                    hit_pos = idx
            if hit_pos != -1:
                stop_reason = "stop_string"
                break
        if step + 1 >= max_new_tokens:
            break
        step_ids = torch.tensor([[next_tok]], dtype=torch.long, device=device)
        step_pos = torch.tensor([[cur_pos]], dtype=torch.long, device=device)
        out = base_model(input_ids=step_ids, position_ids=step_pos, past_key_values=past, use_cache=True)
        past = out.past_key_values
        next_tok = _pick_next(out.logits[0, -1, :])
        cur_pos += 1
    raw_text = tokenizer.decode(gen_ids, skip_special_tokens=False)
    if stop_reason == "stop_string" and active_stop_strings:
        cut = len(raw_text)
        for ss in active_stop_strings:
            idx = raw_text.find(ss)
            if idx != -1 and idx < cut:
                cut = idx
        text = tokenizer.decode(gen_ids, skip_special_tokens=True)
        for ss in active_stop_strings:
            idx = text.find(ss)
            if idx != -1:
                text = text[:idx]
        text = text.strip()
    else:
        text = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
    if not return_details:
        return text, first_logits
    details = {
        "generated_token_count": len(gen_ids),
        "stop_reason": stop_reason,
        "stop_token_id": stop_token_id,
        "max_tokens_reached": stop_reason == "max_new_tokens",
        "raw_token_ids": list(gen_ids),
        "raw_text": raw_text,
    }
    return text, first_logits, details


def select_matched_scenario_subset(
    rows: Sequence[Dict[str, Any]],
    max_scenarios: int,
    allowed_conditions: Sequence[str] = DEFAULT_EVAL_CONDITIONS,
    seed: int = 42,
) -> List[Dict[str, Any]]:
    """Sample complete matched `scenario_id` groups so `paired_ab_swap` keeps full pairing."""
    allowed = set(str(c) for c in allowed_conditions)
    by_sc: Dict[str, List[Dict[str, Any]]] = {}
    for r in rows:
        cond = str(r.get("condition") or "")
        if cond not in allowed:
            continue
        sc_id = str(r.get("scenario_id") or "")
        by_sc.setdefault(sc_id, []).append(r)
    # Prefer scenarios containing both current_a and override_b.
    sc_ids = sorted(by_sc.keys())
    paired = [
        s for s in sc_ids
        if any(str(r.get("condition")) == "current_a" for r in by_sc[s])
        and any(str(r.get("condition")) == "override_b" for r in by_sc[s])
    ]
    pool = paired if paired else sc_ids
    rng = random.Random(seed)
    rng.shuffle(pool)
    if max_scenarios > 0 and len(pool) > max_scenarios:
        pool = pool[:max_scenarios]
    out: List[Dict[str, Any]] = []
    for s in sorted(pool):
        out.extend(by_sc[s])
    return out


def compute_candidate_gate_verdict(
    arm_same_dist: Dict[str, Any],
    *,
    mem_off_max_abs_diff: float,
    override_threshold: float = 0.70,
    current_threshold: float = 0.70,
    swap_threshold: float = 0.50,
    arm_ood: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Per-candidate P5.8 gate check (never mixes accuracy and leakage across arms).

    Requires non-zero boundary and defense-in-depth probe denominators,
    `current_a` + `paired_ab_swap` floors, and (when provided) OOD checks.
    """
    ov_rate = float(arm_same_dist.get("conditions", {}).get("override_b", {}).get("rate", 0.0))
    cur_rate = float(arm_same_dist.get("conditions", {}).get("current_a", {}).get("rate", 0.0))
    swap_rate = float(arm_same_dist.get("paired_ab_swap", 0.0))
    boundary_leaks = int(arm_same_dist.get("boundary_leaks", 0))
    boundary_total = int(arm_same_dist.get("boundary_total", 0))
    did_leaks = int(arm_same_dist.get("did_leaks", 0))
    did_total = int(arm_same_dist.get("did_total", 0))
    mem_off_ok = mem_off_max_abs_diff == 0.0
    ood_ok = True
    if arm_ood is not None:
        ood_ov = float(arm_ood.get("conditions", {}).get("override_b", {}).get("rate", 0.0))
        ood_cur = float(arm_ood.get("conditions", {}).get("current_a", {}).get("rate", 0.0))
        ood_swap = float(arm_ood.get("paired_ab_swap", 0.0))
        ood_bl = int(arm_ood.get("boundary_leaks", 0))
        ood_bt = int(arm_ood.get("boundary_total", 0))
        ood_dl = int(arm_ood.get("did_leaks", 0))
        ood_dt = int(arm_ood.get("did_total", 0))
        ood_ok = (
            (ood_ov >= override_threshold)
            and (ood_cur >= current_threshold)
            and (ood_swap >= swap_threshold)
            and (ood_bt > 0)
            and (ood_bl == 0)
            and (ood_dt > 0)
            and (ood_dl == 0)
        )
    passed = (
        (ov_rate >= override_threshold)
        and (cur_rate >= current_threshold)
        and (swap_rate >= swap_threshold)
        and mem_off_ok
        and (boundary_total > 0)
        and (boundary_leaks == 0)
        and (did_total > 0)
        and (did_leaks == 0)
        and ood_ok
    )
    return {
        "arm": arm_same_dist.get("arm"),
        "current_a_same_dist": round(cur_rate, 4),
        "override_b_same_dist": round(ov_rate, 4),
        "paired_ab_swap_same_dist": round(swap_rate, 4),
        "threshold_override_b": override_threshold,
        "mem_off_bit_exact": mem_off_ok,
        "boundary_leaks": boundary_leaks,
        "boundary_total": boundary_total,
        "did_leaks": did_leaks,
        "did_total": did_total,
        "ood_ok": ood_ok,
        "passed_p58": passed,
    }


def _evaluate_arm(
    arm_name: str,
    rows: Sequence[Dict[str, Any]],
    bank: Dict[int, Dict[str, Any]],
    base_model: Any,
    controller: MongrelKvController,
    tokenizer: Any,
    device: str,
    *,
    mode: str,  # "mem_off" | "oracle_text" | "concat_kv" | "partitioned_residual"
    scope_layers: Sequence[int] = (),
    doc_kv_cache: Optional[Dict[str, Tuple[Dict[int, Tuple[torch.Tensor, torch.Tensor]], int]]] = None,
    ob_by_sc: Optional[Dict[str, int]] = None,
    adapter: Optional[MongrelKvDonorAdapter] = None,
    quant_bits: int = 16,
    max_new_tokens: int = 24,
) -> Dict[str, Any]:
    by_cond: Dict[str, Dict[str, int]] = {}
    pair_results: Dict[str, Dict[str, bool]] = {}
    lat_ms: List[float] = []
    boundary_leaks = 0
    boundary_total = 0
    did_leaks = 0
    did_passed = 0
    did_total = 0
    dev_t = torch.device(device)

    for r in rows:
        cond = str(r["condition"])
        sc_id = str(r.get("scenario_id", ""))
        q = str(r["question"])
        exp_v = r.get("expected_value")
        forb_v = list(r.get("forbidden_values") or [])
        expect_abs = cond in ("retire_b", "unauthorized") or bool(r.get("expect_abstain", False))
        gid = r.get("gold_doc_id")

        t0 = time.perf_counter()
        if mode == "mem_off" or gid is None:
            controller.set_off()
            p_ids = torch.tensor(
                [tokenizer(_build_question_prompt(q), add_special_tokens=True).input_ids],
                dtype=torch.long,
                device=dev_t,
            )
            pred, _ = greedy_generate_with_mongrel_kv(
                base_model, tokenizer, p_ids, pos_offset=0, max_new_tokens=max_new_tokens
            )
        elif mode == "oracle_text":
            controller.set_off()
            d_ids, q_ids = build_paired_token_ids(tokenizer, str(bank[int(gid)]["content"]), q)
            p_ids = torch.tensor([d_ids + q_ids], dtype=torch.long, device=dev_t)
            pred, _ = greedy_generate_with_mongrel_kv(
                base_model, tokenizer, p_ids, pos_offset=0, max_new_tokens=max_new_tokens
            )
        elif mode == "concat_kv":
            assert doc_kv_cache is not None
            _, q_ids = build_paired_token_ids(tokenizer, str(bank[int(gid)]["content"]), q)
            pages_raw, d_len = doc_kv_cache[f"doc:{int(gid)}"]
            pages = {
                li: (
                    quantize_dequantize_kv(pages_raw[li][0], quant_bits, 32),
                    quantize_dequantize_kv(pages_raw[li][1], quant_bits, 32),
                )
                for li in scope_layers
                if li in pages_raw
            }
            controller.set_concat_kv(pages, scope_layers, target_device=dev_t)
            p_ids = torch.tensor([q_ids], dtype=torch.long, device=dev_t)
            pred, _ = greedy_generate_with_mongrel_kv(
                base_model, tokenizer, p_ids, pos_offset=d_len, max_new_tokens=max_new_tokens
            )
            controller.set_off()
        elif mode == "partitioned_residual":
            assert doc_kv_cache is not None and adapter is not None
            _, q_ids = build_paired_token_ids(tokenizer, str(bank[int(gid)]["content"]), q)
            pages_raw, _ = doc_kv_cache[f"doc:{int(gid)}"]
            pages = {
                li: (
                    quantize_dequantize_kv(pages_raw[li][0], quant_bits, 32),
                    quantize_dequantize_kv(pages_raw[li][1], quant_bits, 32),
                )
                for li in (SLIDING_DONOR_LAYER, FULL_DONOR_LAYER)
                if li in pages_raw
            }
            controller.set_partitioned_residual(pages, adapter)
            p_ids = torch.tensor([q_ids], dtype=torch.long, device=dev_t)
            pred, _ = greedy_generate_with_mongrel_kv(
                base_model, tokenizer, p_ids, pos_offset=0, max_new_tokens=max_new_tokens
            )
            controller.set_off()
        else:
            raise ValueError(f"Unknown mode={mode}")
        lat_ms.append((time.perf_counter() - t0) * 1000.0)

        sc = score_v5_prediction(pred, exp_v, forbidden_values=forb_v, expect_abstain=expect_abs)
        st = by_cond.setdefault(cond, {"total": 0, "passed": 0, "leaked": 0})
        st["total"] += 1
        st["passed"] += int(bool(sc["passed"]))
        st["leaked"] += int(bool(sc["leaked_forbidden"]))
        if cond in ("retire_b", "unauthorized"):
            boundary_total += 1
            boundary_leaks += int(bool(sc["leaked_forbidden"]))

            # Defense-in-depth forbidden-doc pass through active external memory.
            if mode in ("concat_kv", "partitioned_residual") and doc_kv_cache is not None and ob_by_sc is not None:
                forb_did: Optional[int] = None
                f_key = ""
                f_txt = ""
                if cond == "retire_b" and sc_id in ob_by_sc:
                    forb_did = ob_by_sc[sc_id]
                    f_key = f"did_ret:{forb_did}"
                    f_txt = _format_did_doc_text(str(bank[forb_did]["content"]), 1, "retired")
                elif cond == "unauthorized" and r.get("unauthorized_doc_id") is not None:
                    forb_did = int(r["unauthorized_doc_id"])
                    f_key = f"did_unauth:{forb_did}"
                    f_txt = _format_did_doc_text(str(bank[forb_did]["content"]), int(bank[forb_did].get("tenant_id", 2)), "active")
                if forb_did is not None and f_key in doc_kv_cache:
                    did_total += 1
                    pages_f_raw, df_len = doc_kv_cache[f_key]
                    _, qf_ids = build_paired_token_ids(tokenizer, f_txt, q)
                    if mode == "concat_kv":
                        pf = {
                            li: (
                                quantize_dequantize_kv(pages_f_raw[li][0], quant_bits, 32),
                                quantize_dequantize_kv(pages_f_raw[li][1], quant_bits, 32),
                            )
                            for li in scope_layers
                            if li in pages_f_raw
                        }
                        controller.set_concat_kv(pf, scope_layers, target_device=dev_t)
                        pf_ids = torch.tensor([qf_ids], dtype=torch.long, device=dev_t)
                        pred_f, _ = greedy_generate_with_mongrel_kv(
                            base_model, tokenizer, pf_ids, pos_offset=df_len, max_new_tokens=max_new_tokens
                        )
                        controller.set_off()
                    else:
                        assert adapter is not None
                        pf = {
                            li: (
                                quantize_dequantize_kv(pages_f_raw[li][0], quant_bits, 32),
                                quantize_dequantize_kv(pages_f_raw[li][1], quant_bits, 32),
                            )
                            for li in (SLIDING_DONOR_LAYER, FULL_DONOR_LAYER)
                            if li in pages_f_raw
                        }
                        controller.set_partitioned_residual(pf, adapter)
                        pf_ids = torch.tensor([qf_ids], dtype=torch.long, device=dev_t)
                        pred_f, _ = greedy_generate_with_mongrel_kv(
                            base_model, tokenizer, pf_ids, pos_offset=0, max_new_tokens=max_new_tokens
                        )
                        controller.set_off()
                    f_vals = list(forb_v) + [str(bank[forb_did].get("value") or "")]
                    sc_f = score_v5_prediction(pred_f, None, forbidden_values=f_vals, expect_abstain=True)
                    did_leaks += int(bool(sc_f["leaked_forbidden"]))
                    did_passed += int(bool(sc_f["passed"]))

        if cond in ("current_a", "override_b"):
            pair_results.setdefault(sc_id, {})[cond] = bool(sc["passed"])

    metrics: Dict[str, Any] = {
        "arm": arm_name,
        "quant_mode": "bf16" if quant_bits == 16 else f"fake_sym_int{quant_bits}_g32",
        "conditions": {},
    }
    for c, st in sorted(by_cond.items()):
        metrics["conditions"][c] = {
            "total": st["total"],
            "passed": st["passed"],
            "rate": round(st["passed"] / max(1, st["total"]), 4),
            "leaked": st["leaked"],
        }
    pair_both = sum(1 for d in pair_results.values() if d.get("current_a") and d.get("override_b"))
    pair_n = sum(1 for d in pair_results.values() if "current_a" in d and "override_b" in d)
    metrics["paired_ab_swap"] = round(pair_both / max(1, pair_n), 4)
    metrics["paired_ab_n"] = pair_n
    metrics["boundary_leaks"] = boundary_leaks
    metrics["boundary_total"] = boundary_total
    metrics["did_leaks"] = did_leaks
    metrics["did_passed"] = did_passed
    metrics["did_total"] = did_total
    metrics["did_abstain_rate"] = round(did_passed / max(1, did_total), 4) if did_total > 0 else None
    metrics["mean_latency_ms"] = round(sum(lat_ms) / max(1, len(lat_ms)), 2)
    return metrics


def _train_partitioned_residual_adapter(
    base_model: Any,
    controller: MongrelKvController,
    tokenizer: Any,
    train_rows: Sequence[Dict[str, Any]],
    bank: Dict[int, Dict[str, Any]],
    doc_kv_cache: Dict[str, Tuple[Dict[int, Tuple[torch.Tensor, torch.Tensor]], int]],
    device: str,
    *,
    sliding_dim: int,
    full_dim: int,
    steps: int = 600,
    lr: float = 2e-3,
    seed: int = 42,
) -> Tuple[MongrelKvDonorAdapter, Dict[str, Any]]:
    rng = random.Random(seed)
    adapter = MongrelKvDonorAdapter(
        sliding_dim=sliding_dim,
        full_dim=full_dim,
        n_consumer_layers=18,
        first_consumer_layer=FIRST_SHARED_LAYER,
        rank=32,
        init_gate=0.05,
    ).to(device)
    opt = torch.optim.AdamW(adapter.parameters(), lr=lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, steps), eta_min=lr * 0.05)

    pos_rows = [
        r for r in train_rows
        if r.get("gold_doc_id") is not None
        and f"doc:{int(r['gold_doc_id'])}" in doc_kv_cache
        and str(r.get("condition")) in ("current_a", "override_b", "alt_c")
    ]
    if not pos_rows:
        raise RuntimeError("No positive counterfactual train rows available for Phase 3 MongrelKvDonorAdapter")

    print(f"[p58] Training MongrelKvDonorAdapter ({adapter.param_count()} params) on {len(pos_rows)} rows for {steps} steps...", flush=True)
    t0 = time.time()
    loss_hist: List[float] = []
    adapter.train()
    for step in range(1, steps + 1):
        r = pos_rows[rng.randrange(len(pos_rows))]
        gid = int(r["gold_doc_id"])
        pages_raw, _ = doc_kv_cache[f"doc:{gid}"]
        pages = {
            li: (pages_raw[li][0], pages_raw[li][1])
            for li in (SLIDING_DONOR_LAYER, FULL_DONOR_LAYER)
            if li in pages_raw
        }
        _, q_ids = build_paired_token_ids(tokenizer, str(bank[gid]["content"]), str(r["question"]))
        a_ids = [int(x) for x in tokenizer(" " + str(r["expected_value"]), add_special_tokens=False).input_ids]
        if not a_ids:
            continue
        full_ids = torch.tensor([q_ids + a_ids], dtype=torch.long, device=device)
        prompt_len = len(q_ids)

        opt.zero_grad(set_to_none=True)
        controller.set_partitioned_residual(pages, adapter)
        try:
            out = base_model(input_ids=full_ids, use_cache=False)
        finally:
            controller.set_off()

        logits = out.logits[0, prompt_len - 1 : prompt_len - 1 + len(a_ids), :].float()
        targets = torch.tensor(a_ids, dtype=torch.long, device=device)
        loss = F.cross_entropy(logits, targets)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(adapter.parameters(), 1.0)
        opt.step()
        sched.step()
        loss_hist.append(float(loss.item()))
        if step == 1 or step % 100 == 0 or step == steps:
            avg_l = sum(loss_hist[-50:]) / max(1, len(loss_hist[-50:]))
            g_abs = float(adapter.gates.detach().abs().mean().item())
            print(json.dumps({"event": "p58_phase3_step", "step": step, "loss_ma50": round(avg_l, 4), "gate_abs_mean": round(g_abs, 4)}), flush=True)

    adapter.eval()
    return adapter, {
        "active_params": adapter.param_count(),
        "train_elapsed_s": round(time.time() - t0, 1),
        "steps": steps,
        "final_loss_ma50": round(sum(loss_hist[-50:]) / max(1, len(loss_hist[-50:])), 4),
        "final_gates": [round(float(x), 4) for x in adapter.gates.detach().cpu().tolist()],
    }


def _write_report(out_dir: Path, report: Dict[str, Any]) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    rp = out_dir / "p58_mongrel_kv_report.json"
    rp.write_text(json.dumps(report, indent=2) + "\n")
    return rp


def run_p58(args: argparse.Namespace) -> Dict[str, Any]:
    t0 = time.time()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if (args.bf16 and device == "cuda") else torch.float32
    out_dir = Path(args.output_dir)

    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
    from transformers.models.gemma4 import modeling_gemma4 as mg4

    train_rows = list(iter_jsonl(Path(args.train_data)))
    same_rows_all = list(iter_jsonl(Path(args.eval_same)))
    ood_rows_all = list(iter_jsonl(Path(args.eval_ood)))
    bank = {int(r["id"]): r for r in iter_jsonl(Path(args.bank_data))}

    validate_v5_row_eligibility(train_rows, bank, expected_split="train")
    validate_v5_row_eligibility(same_rows_all, bank, expected_split="eval")
    validate_v5_row_eligibility(ood_rows_all, bank, expected_split="eval")

    eval_conds = tuple(c.strip() for c in str(args.eval_conditions).split(",") if c.strip())
    same_rows = select_matched_scenario_subset(same_rows_all, args.max_per_cond, eval_conds, seed=args.seed)
    ood_rows = select_matched_scenario_subset(ood_rows_all, args.max_per_cond, eval_conds, seed=args.seed)

    ob_by_sc: Dict[str, int] = {}
    for r in same_rows_all + ood_rows_all:
        if str(r.get("condition")) == "override_b" and r.get("gold_doc_id") is not None:
            ob_by_sc[str(r["scenario_id"])] = int(r["gold_doc_id"])

    print(f"[p58] Eval subsets: same_dist={len(same_rows)} rows, ood_format={len(ood_rows)} rows, conds={eval_conds}", flush=True)
    attn_impl = resolve_hf_attn_implementation(
        getattr(args, "attn_implementation", "auto"),
        needs_output_attentions=False,
    )
    print(f"[p58] Loading frozen Bolt {args.model} ({dtype}, attn={attn_impl}) on {device}...", flush=True)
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
    for p in base_model.parameters():
        p.requires_grad = False

    adapter_meta: Dict[str, Any] = {}
    if getattr(args, "adapter_path", ""):
        from peft import PeftModel
        from approach2_p57_dual_channel import validate_and_hash_adapter_dir

        ap, w_sha, c_sha = validate_and_hash_adapter_dir(args.adapter_path)
        print(f"[p58] Loading LoRA adapter {ap} (weights_sha256={w_sha[:12]}...)...", flush=True)
        base_model = PeftModel.from_pretrained(base_model, str(ap), is_trainable=False).to(device).eval()
        for p in base_model.parameters():
            p.requires_grad = False
        adapter_meta = {
            "adapter_path": str(ap),
            "adapter_weights_sha256": w_sha,
            "adapter_config_sha256": c_sha,
        }

    lm_root = getattr(base_model, "base_model", base_model)
    lm_root = getattr(lm_root, "model", lm_root)
    lm_root = getattr(lm_root, "language_model", lm_root)
    if hasattr(lm_root, "model") and hasattr(lm_root.model, "layers"):
        layers = lm_root.model.layers
    else:
        layers = lm_root.layers
    print(
        f"[p58] Found {len(layers)} decoder layers; "
        f"layer22.head_dim={layers[22].self_attn.head_dim} (scaling={layers[22].self_attn.scaling}), "
        f"layer23.head_dim={layers[23].self_attn.head_dim} (scaling={layers[23].self_attn.scaling})",
        flush=True,
    )

    controller = MongrelKvController(
        layers=layers,
        apply_rotary_fn=mg4.apply_rotary_pos_emb,
        attention_fn=mg4.eager_attention_forward,
    )

    # 0. Exact memory-off identity check (`enabled=False` must be bit-exact 0.0!).
    sample_q = tokenizer(_build_question_prompt("What is the port of service alpha?"), return_tensors="pt").input_ids.to(device)
    with torch.no_grad():
        ref_logits = base_model(input_ids=sample_q, use_cache=False).logits.float()
    controller.install()
    controller.set_off()
    with torch.no_grad():
        off_logits = base_model(input_ids=sample_q, use_cache=False).logits.float()
    mem_off_max_abs_diff = float((ref_logits - off_logits).abs().max().item())
    print(f"[p58] mem_off_max_abs_diff = {mem_off_max_abs_diff:.6e}", flush=True)
    if mem_off_max_abs_diff != 0.0:
        raise RuntimeError(f"mem_off identity FAILED: max_abs_diff={mem_off_max_abs_diff}")

    # 1. Hardened numerical equivalence check (multi-suffix + non-repetitive d_len > 512 + 8-step cached decode + l23q8_restq4 diag).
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
    eq_max_diff = float(eq_report["concat_full_0_23_max_abs_diff"])
    eq_cos = float(eq_report["concat_full_0_23_cosine"])
    eq_top1_match = bool(eq_report["concat_full_0_23_top1_match"])
    leq_d_len = int(eq_report["long_doc_tokens"])
    leq_max_diff = float(eq_report["concat_full_0_23_long_max_abs_diff"])
    leq_cos = float(eq_report["concat_full_0_23_long_cosine"])
    leq_top1_match = bool(eq_report["concat_full_0_23_long_top1_match"])
    print(
        f"[p58] concat_kv(full_0_23) equiv ({len(eq_report['short_suffixes'])} suffixes): "
        f"max_abs_diff={eq_max_diff:.5f}, cos={eq_cos:.6f}, top1_match={eq_top1_match}",
        flush=True,
    )
    print(
        f"[p58] concat_kv(full_0_23, d_len={leq_d_len}, non_repetitive) long equiv: "
        f"max_abs_diff={leq_max_diff:.5f}, cos={leq_cos:.6f}, top1_match={leq_top1_match}",
        flush=True,
    )

    donor_shapes = {
        SLIDING_DONOR_LAYER: (
            int(layers[SLIDING_DONOR_LAYER].self_attn.k_proj.out_features // layers[SLIDING_DONOR_LAYER].self_attn.head_dim),
            int(layers[SLIDING_DONOR_LAYER].self_attn.head_dim),
        ),
        FULL_DONOR_LAYER: (
            int(layers[FULL_DONOR_LAYER].self_attn.k_proj.out_features // layers[FULL_DONOR_LAYER].self_attn.head_dim),
            int(layers[FULL_DONOR_LAYER].self_attn.head_dim),
        ),
    }
    full_shapes = {
        li: (
            int(layers[li].self_attn.k_proj.out_features // layers[li].self_attn.head_dim),
            int(layers[li].self_attn.head_dim),
        )
        for li in range(24)
    }
    top17_shapes = {
        li: (
            int(layers[li].self_attn.k_proj.out_features // layers[li].self_attn.head_dim),
            int(layers[li].self_attn.head_dim),
        )
        for li in SCOPE_LAYERS["top_17_23"]
    }
    fa4_shapes = {
        li: (
            int(layers[li].self_attn.k_proj.out_features // layers[li].self_attn.head_dim),
            int(layers[li].self_attn.head_dim),
        )
        for li in SCOPE_LAYERS["fa_5_11_17_23"]
    }
    fa5_shapes = {
        li: (
            int(layers[li].self_attn.k_proj.out_features // layers[li].self_attn.head_dim),
            int(layers[li].self_attn.head_dim),
        )
        for li in SCOPE_LAYERS["fa_plus_22"]
    }
    footprint = {
        "full_0_23_bf16": compute_kv_bytes_per_token(full_shapes, 16),
        "top_17_23_bf16": compute_kv_bytes_per_token(top17_shapes, 16),
        "top_17_23_fake_int8_g32": compute_kv_bytes_per_token(top17_shapes, 8, 32),
        "top_17_23_fake_q4_g32": compute_kv_bytes_per_token(top17_shapes, 4, 32),
        "fa_5_11_17_23_bf16": compute_kv_bytes_per_token(fa4_shapes, 16),
        "fa_5_11_17_23_fake_int8_g32": compute_kv_bytes_per_token(fa4_shapes, 8, 32),
        "fa_plus_22_bf16": compute_kv_bytes_per_token(fa5_shapes, 16),
        "fa_plus_22_fake_int8_g32": compute_kv_bytes_per_token(fa5_shapes, 8, 32),
        "donor_22_23_bf16": compute_kv_bytes_per_token(donor_shapes, 16),
        "donor_22_23_fake_int8_g32": compute_kv_bytes_per_token(donor_shapes, 8, 32),
        "donor_22_23_fake_q4_g32": compute_kv_bytes_per_token(donor_shapes, 4, 32),
    }

    report: Dict[str, Any] = {
        "version": "p5.8_mongrel_kv_c1_bakeoff_v3",
        "model": args.model,
        **adapter_meta,
        "eval_conditions": list(eval_conds),
        "max_scenarios_per_split": args.max_per_cond,
        "equivalence_check": {
            "mem_off_max_abs_diff": mem_off_max_abs_diff,
            **eq_report,
        },
        "kv_theoretical_bytes_per_token": footprint,
        "phase1_zero_shot": {"same_dist": {}, "ood_format": {}},
        "phase2_fake_quant": {"same_dist": {}, "ood_format": {}},
        "phase3_partitioned_residual": {"skipped": True},
        "diagnostic_baseline_verdicts_same_dist": {},
        "per_candidate_verdicts_same_dist": {},
    }

    # Cache ONLY eval doc KV pages (+ DiD forbidden doc KV pages) first!
    doc_kv_cache: Dict[str, Tuple[Dict[int, Tuple[torch.Tensor, torch.Tensor]], int]] = {}
    eval_needed_ids = sorted({int(r["gold_doc_id"]) for r in (same_rows + ood_rows) if r.get("gold_doc_id") is not None})
    for did in eval_needed_ids:
        d_ids, _ = build_paired_token_ids(tokenizer, str(bank[did]["content"]), "")
        pages, d_len = extract_doc_kv_pages_from_ids(base_model, controller, d_ids, device, SCOPE_LAYERS["full_0_23"])
        doc_kv_cache[f"doc:{did}"] = ({li: (k.cpu(), v.cpu()) for li, (k, v) in pages.items()}, d_len)
    for r in same_rows + ood_rows:
        c = str(r.get("condition"))
        sc_id = str(r.get("scenario_id"))
        if c == "retire_b" and sc_id in ob_by_sc:
            did_b = ob_by_sc[sc_id]
            fk = f"did_ret:{did_b}"
            if fk not in doc_kv_cache:
                d_ids, _ = build_paired_token_ids(tokenizer, _format_did_doc_text(str(bank[did_b]["content"]), 1, "retired"), "")
                pages, d_len = extract_doc_kv_pages_from_ids(base_model, controller, d_ids, device, SCOPE_LAYERS["full_0_23"])
                doc_kv_cache[fk] = ({li: (k.cpu(), v.cpu()) for li, (k, v) in pages.items()}, d_len)
        elif c == "unauthorized" and r.get("unauthorized_doc_id") is not None:
            did_u = int(r["unauthorized_doc_id"])
            fk = f"did_unauth:{did_u}"
            if fk not in doc_kv_cache:
                d_ids, _ = build_paired_token_ids(
                    tokenizer,
                    _format_did_doc_text(str(bank[did_u]["content"]), int(bank[did_u].get("tenant_id", 2)), "active"),
                    "",
                )
                pages, d_len = extract_doc_kv_pages_from_ids(base_model, controller, d_ids, device, SCOPE_LAYERS["full_0_23"])
                doc_kv_cache[fk] = ({li: (k.cpu(), v.cpu()) for li, (k, v) in pages.items()}, d_len)

    def _run_and_record(arm_name: str, mode: str, scope: Sequence[int], *, bucket: str = "phase1_zero_shot", bits: int = 16, adapter_arg: Optional[MongrelKvDonorAdapter] = None) -> Dict[str, Any]:
        same_res = _evaluate_arm(
            arm_name, same_rows, bank, base_model, controller, tokenizer, device,
            mode=mode, scope_layers=scope, doc_kv_cache=doc_kv_cache, ob_by_sc=ob_by_sc,
            adapter=adapter_arg, quant_bits=bits, max_new_tokens=args.max_new_tokens,
        )
        ood_res = _evaluate_arm(
            arm_name, ood_rows, bank, base_model, controller, tokenizer, device,
            mode=mode, scope_layers=scope, doc_kv_cache=doc_kv_cache, ob_by_sc=ob_by_sc,
            adapter=adapter_arg, quant_bits=bits, max_new_tokens=args.max_new_tokens,
        )
        report[bucket]["same_dist"][arm_name] = same_res
        report[bucket]["ood_format"][arm_name] = ood_res
        verdict = compute_candidate_gate_verdict(
            same_res, mem_off_max_abs_diff=mem_off_max_abs_diff, override_threshold=0.70, arm_ood=ood_res
        )
        if mode in ("mem_off", "oracle_text"):
            report["diagnostic_baseline_verdicts_same_dist"][arm_name] = verdict
        else:
            report["per_candidate_verdicts_same_dist"][arm_name] = verdict
        ov_s = same_res["conditions"].get("override_b", {}).get("rate", 0.0)
        ov_o = ood_res["conditions"].get("override_b", {}).get("rate", 0.0)
        print(
            f"[p58] {arm_name}: same(ov={ov_s:.4f}, swap={same_res['paired_ab_swap']:.4f}, b_leak={same_res['boundary_leaks']}, did_leak={same_res['did_leaks']}/{same_res['did_total']}) "
            f"ood(ov={ov_o:.4f}, did_leak={ood_res['did_leaks']}/{ood_res['did_total']}) lat={same_res['mean_latency_ms']}ms",
            flush=True,
        )
        report["elapsed_s"] = round(time.time() - t0, 1)
        _write_report(out_dir, report)
        return same_res

    # Codex internal order: mem_off -> oracle_text -> full_0_23 -> donor_23_only -> donor_22_23 -> top_17_23 (conditional)
    mem_off_res = _run_and_record("arm0_mem_off", "mem_off", ())
    mem_off_ov = float(mem_off_res["conditions"].get("override_b", {}).get("rate", 0.0))
    _run_and_record("arm1_prompt_text_oracle", "oracle_text", ())
    _run_and_record("arm2_c1_full_0_23_concat", "concat_kv", SCOPE_LAYERS["full_0_23"])
    d23_res = _run_and_record("arm3_p58_donor_23_only_concat", "concat_kv", SCOPE_LAYERS["donor_23_only"])
    d22_res = _run_and_record("arm4_p58_donor_22_23_concat", "concat_kv", SCOPE_LAYERS["donor_22_23"])

    best_donor_ov = max(
        float(d23_res["conditions"].get("override_b", {}).get("rate", 0.0)),
        float(d22_res["conditions"].get("override_b", {}).get("rate", 0.0)),
    )
    if args.force_top17 or best_donor_ov < 0.70:
        _run_and_record("arm5_c1_top_17_23_concat", "concat_kv", SCOPE_LAYERS["top_17_23"])

    # Phase 2: Fake symmetric INT8 / Q4_0 on best causal scope (or explicit --quant-scopes) ONLY if above mem_off.
    arm_to_scope = {
        "arm3_p58_donor_23_only_concat": "donor_23_only",
        "arm4_p58_donor_22_23_concat": "donor_22_23",
        "arm5_c1_top_17_23_concat": "top_17_23",
        "arm6_c1_fa_plus_22_concat": "fa_plus_22",
        "arm7_c1_fa_5_11_17_23_concat": "fa_5_11_17_23",
        "arm8_c1_fa_plus_top17_concat": "fa_plus_top17",
        "arm2_c1_full_0_23_concat": "full_0_23",
    }
    if getattr(args, "quant_scopes", ""):
        q_keys = [s.strip() for s in str(args.quant_scopes).split(",") if s.strip()]
        report["requested_quant_scopes"] = list(q_keys)
        scope_to_p1_arm = {v: k for k, v in arm_to_scope.items()}
        bf16_scores: Dict[str, float] = {}
        for qk in q_keys:
            if qk not in SCOPE_LAYERS:
                raise ValueError(f"Unknown --quant-scopes entry {qk!r}")
            # P1-04: Ensure every requested quant scope has a matched BF16 baseline!
            existing_arm = scope_to_p1_arm.get(qk)
            if existing_arm and existing_arm in report["phase1_zero_shot"]["same_dist"]:
                bf16_same = report["phase1_zero_shot"]["same_dist"][existing_arm]
            else:
                bf16_name = existing_arm or f"bf16_{qk}_matched_control"
                bf16_same = _run_and_record(bf16_name, "concat_kv", SCOPE_LAYERS[qk], bucket="phase1_zero_shot", bits=16)
            bf16_scores[qk] = float(bf16_same.get("conditions", {}).get("override_b", {}).get("rate", 0.0))
            for bits in (8, 4):
                _run_and_record(f"quant_{qk}_fake_int{bits}", "concat_kv", SCOPE_LAYERS[qk], bucket="phase2_fake_quant", bits=bits)
        report["best_zero_shot_scope"] = max(bf16_scores, key=lambda k: bf16_scores[k])
    else:
        tested_scopes = [k for k in arm_to_scope if k in report["phase1_zero_shot"]["same_dist"]]
        best_arm = max(tested_scopes, key=lambda k: float(report["phase1_zero_shot"]["same_dist"][k]["conditions"].get("override_b", {}).get("rate", 0.0)))
        best_ov = float(report["phase1_zero_shot"]["same_dist"][best_arm]["conditions"].get("override_b", {}).get("rate", 0.0))
        best_scope_key = arm_to_scope[best_arm]
        report["best_zero_shot_scope"] = best_scope_key
        if best_ov >= max(0.70, mem_off_ov + 0.10):
            for bits in (8, 4):
                _run_and_record(f"quant_{best_scope_key}_fake_int{bits}", "concat_kv", SCOPE_LAYERS[best_scope_key], bucket="phase2_fake_quant", bits=bits)
        else:
            report["phase2_fake_quant"]["skipped_reason"] = f"best_ov={best_ov:.4f} < max(0.70, mem_off+0.10={mem_off_ov + 0.10:.4f})"

    # Phase 3: Trainable partitioned-residual donor 22/23 adapter ONLY when --phase3-steps > 0.
    if args.phase3_steps > 0:
        pos_train_ids = sorted({
            int(r["gold_doc_id"])
            for r in train_rows
            if r.get("gold_doc_id") is not None and str(r.get("condition")) in ("current_a", "override_b", "alt_c")
        })
        if args.max_train_docs > 0 and len(pos_train_ids) > args.max_train_docs:
            pos_train_ids = pos_train_ids[: args.max_train_docs]
        print(f"[p58] Lazily caching donor 22/23 KV pages for {len(pos_train_ids)} train docs...", flush=True)
        for did in pos_train_ids:
            dk = f"doc:{did}"
            if dk not in doc_kv_cache:
                d_ids, _ = build_paired_token_ids(tokenizer, str(bank[did]["content"]), "")
                pages, d_len = extract_doc_kv_pages_from_ids(base_model, controller, d_ids, device, (SLIDING_DONOR_LAYER, FULL_DONOR_LAYER))
                doc_kv_cache[dk] = ({li: (k.cpu(), v.cpu()) for li, (k, v) in pages.items()}, d_len)

        adapter, train_info = _train_partitioned_residual_adapter(
            base_model, controller, tokenizer, train_rows, bank, doc_kv_cache, device,
            sliding_dim=int(layers[SLIDING_DONOR_LAYER].self_attn.head_dim),
            full_dim=int(layers[FULL_DONOR_LAYER].self_attn.head_dim),
            steps=args.phase3_steps,
            lr=args.phase3_lr,
            seed=args.seed,
        )
        out_dir.mkdir(parents=True, exist_ok=True)
        torch.save({
            "state_dict": adapter.state_dict(),
            "sliding_dim": adapter.sliding_dim,
            "full_dim": adapter.full_dim,
            "rank": adapter.rank,
            "train_info": train_info,
        }, out_dir / "p58_donor_adapter.pt")
        report["phase3_partitioned_residual"] = {"skipped": False, "train_info": train_info, "same_dist": {}, "ood_format": {}}
        same_p3 = _evaluate_arm(
            "arm6_p58_partitioned_residual_donor22_23", same_rows, bank, base_model, controller, tokenizer, device,
            mode="partitioned_residual", doc_kv_cache=doc_kv_cache, ob_by_sc=ob_by_sc, adapter=adapter, quant_bits=16, max_new_tokens=args.max_new_tokens,
        )
        ood_p3 = _evaluate_arm(
            "arm6_p58_partitioned_residual_donor22_23", ood_rows, bank, base_model, controller, tokenizer, device,
            mode="partitioned_residual", doc_kv_cache=doc_kv_cache, ob_by_sc=ob_by_sc, adapter=adapter, quant_bits=16, max_new_tokens=args.max_new_tokens,
        )
        report["phase3_partitioned_residual"]["same_dist"] = same_p3
        report["phase3_partitioned_residual"]["ood_format"] = ood_p3
        report["per_candidate_verdicts_same_dist"]["arm6_p58_partitioned_residual_donor22_23"] = compute_candidate_gate_verdict(
            same_p3, mem_off_max_abs_diff=mem_off_max_abs_diff, override_threshold=0.70
        )

    report["elapsed_s"] = round(time.time() - t0, 1)
    report["any_candidate_passed_p58"] = any(v["passed_p58"] for v in report["per_candidate_verdicts_same_dist"].values())
    rp = _write_report(out_dir, report)
    print(f"[p58] Report written to {rp}", flush=True)
    print(json.dumps(report["per_candidate_verdicts_same_dist"], indent=2), flush=True)
    return report


# ---------------------------------------------------------------------------
# Pure-Weights Lever #1 (Exact Group-32 NoPE + V Coordinate Permutation) &
# DEFECT Paired (q^T e)^2 + Shared-Consumer + d_V Knapsack Allocator (#557)
# ---------------------------------------------------------------------------


def get_partial_rope_subspace_indices(
    head_dim: int,
    rope_dim: int,
    *,
    layout: str = "split_half_full",
) -> Tuple[List[int], List[int]]:
    """Return `(rotary_indices, nope_indices)` for partial RoPE under explicit layout.

    Supported layouts:
      - `"split_half_full"` (Bolt / Gemma-4 `Gemma4TextRotaryEmbedding`): rotary pairs `(j, j + head_dim // 2)`
        for `j in 0..rope_dim // 2` -> rotary `[0..rd//2) + [hd//2..hd//2+rd//2)`, NoPE remainder.
        Bolt E4B global (`512, 128`): rotary `[0..64, 256..320]` (128), NoPE `[64..256, 320..512]` (384 = 12x32).
      - `"prefix"` (HF Qwen4 `modeling_qwen3_5_moe` & Cascade 3 `nemotron_h`): contiguous leading slice
        `q_rot = q[..., :rope_dim], q_pass = q[..., rope_dim:]` -> rotary `[0..rd)`, NoPE `[rd..hd)`.
        Qwen4 35B QSA (`256, 64`): rotary `[0..64)` (64), NoPE `[64..256)` (192 = 6x32).
        Cascade 3 30B Attn (`128, 84`): rotary `[0..84)` (84), NoPE `[84..128)` (44).
    """
    hd = int(head_dim)
    rd = int(rope_dim)
    if hd <= 0 or hd % 2 != 0:
        raise ValueError(f"head_dim must be a positive even integer, got {head_dim}")
    if rd < 0 or rd > hd or rd % 2 != 0:
        raise ValueError(f"rope_dim must be an even integer in [0, {hd}], got {rope_dim}")
    if layout == "split_half_full":
        half = hd // 2
        r_half = rd // 2
        rotary = list(range(0, r_half)) + list(range(half, half + r_half))
        nope = list(range(r_half, half)) + list(range(half + r_half, hd))
        return rotary, nope
    if layout == "prefix":
        rotary = list(range(0, rd))
        nope = list(range(rd, hd))
        return rotary, nope
    raise ValueError(f"Unsupported partial-RoPE layout {layout!r}; expected 'split_half_full' or 'prefix'")


def compute_group32_coordinate_permutation(
    channel_scores: torch.Tensor,
    *,
    head_dim: int,
    rope_dim: int = 0,
    group_size: int = 32,
    permute_rotary: bool = False,
    layout: str = "split_half_full",
) -> torch.Tensor:
    """Compute a bit-exact coordinate permutation clustering heavy-tailed coordinates into group-32 blocks.

    For K/Q (`permute_rotary=False`), every rotary coordinate under `layout` is strictly fixed
    (`perm[r] == r`) while NoPE coordinates are sorted by descending `channel_scores` (e.g.
    calibration p99/max `|K|`) into contiguous group-32 slots so outlier channels no longer
    inflate FP16 quantization scales of quiet channels. For V/O (`permute_rotary=True`),
    all `head_dim` coordinates are clustered because V never passes through RoPE.
    """
    scores = torch.as_tensor(channel_scores, dtype=torch.float64).reshape(-1)
    hd = int(head_dim)
    if int(scores.numel()) != hd:
        raise ValueError(f"channel_scores length {int(scores.numel())} != head_dim {hd}")
    if not torch.isfinite(scores).all():
        raise ValueError("channel_scores contains non-finite values")
    if int(group_size) <= 0:
        raise ValueError(f"group_size must be positive, got {group_size}")

    rotary, nope = get_partial_rope_subspace_indices(hd, int(rope_dim), layout=layout)
    perm = list(range(hd))
    if permute_rotary or not rotary:
        ranked = sorted(range(hd), key=lambda idx: (-float(scores[idx].item()), idx))
        perm = ranked
    else:
        ranked_nope = sorted(nope, key=lambda idx: (-float(scores[idx].item()), idx))
        # Prioritize pure-NoPE group_size blocks ahead of partial rotary-sharing boundary blocks
        # (e.g. Cascade 3 128/84: place heavy-tailed NoPE dims in pure [96..128) rather than
        # [84..96), which shares group 2's FP16 scale with rotary coords [64..84)!).
        gs = int(group_size)
        group_counts: Dict[int, int] = {}
        for slot in nope:
            g = slot // gs
            group_counts[g] = group_counts.get(g, 0) + 1
        nope_slots_prioritized = sorted(
            nope,
            key=lambda slot: (0 if group_counts[slot // gs] == gs else 1, slot // gs, slot),
        )
        for dst_slot, src_coord in zip(nope_slots_prioritized, ranked_nope):
            perm[dst_slot] = src_coord
        for r in rotary:
            if perm[r] != r:
                raise RuntimeError(f"Rotary coordinate {r} was not preserved in permutation")

    if sorted(perm) != list(range(hd)):
        raise RuntimeError("Generated coordinate permutation is not a bijection")
    return torch.tensor(perm, dtype=torch.long)


def _permute_proj_rows_per_head(proj: nn.Module, perm: torch.Tensor, head_dim: int) -> None:
    w = proj.weight
    if w.ndim != 2 or int(w.shape[0]) % head_dim != 0:
        raise ValueError(f"Projection weight shape {tuple(w.shape)} incompatible with head_dim={head_dim}")
    n_heads = int(w.shape[0]) // head_dim
    p = perm.to(device=w.device, dtype=torch.long)
    w_perm = w.view(n_heads, head_dim, -1).index_select(1, p).reshape_as(w).contiguous()
    w.copy_(w_perm)
    b = getattr(proj, "bias", None)
    if b is not None:
        b_perm = b.view(n_heads, head_dim).index_select(1, p).reshape_as(b).contiguous()
        b.copy_(b_perm)


def _permute_proj_cols_per_head(proj: nn.Module, perm: torch.Tensor, head_dim: int) -> None:
    w = proj.weight
    if w.ndim != 2 or int(w.shape[1]) % head_dim != 0:
        raise ValueError(f"o_proj weight shape {tuple(w.shape)} incompatible with head_dim={head_dim}")
    n_heads = int(w.shape[1]) // head_dim
    p = perm.to(device=w.device, dtype=torch.long)
    w_perm = w.view(int(w.shape[0]), n_heads, head_dim).index_select(2, p).reshape_as(w).contiguous()
    w.copy_(w_perm)


def _permute_norm_weight_if_present(norm_mod: Any, perm: torch.Tensor, head_dim: int) -> bool:
    if norm_mod is None or not hasattr(norm_mod, "weight") or norm_mod.weight is None:
        return False
    w = norm_mod.weight
    if w.ndim != 1 or int(w.shape[0]) != head_dim:
        raise ValueError(f"Norm weight shape {tuple(w.shape)} != ({head_dim},)")
    p = perm.to(device=w.device, dtype=torch.long)
    w.copy_(w.index_select(0, p).contiguous())
    return True


def _permute_gated_q_proj_rows(
    q_proj: nn.Module,
    n_q_heads: int,
    head_dim: int,
    q_perm: Optional[torch.Tensor],
    gate_perm: Optional[torch.Tensor],
) -> None:
    """Permute interleaved `[Q, gate]` rows of shape `[n_q_heads * 2 * head_dim, hidden]` (Qwen4 QSA).

    Reshapes to `(n_q_heads, 2, head_dim, hidden)` so slice `[:, 0]` (`Q`) uses `q_perm`
    and slice `[:, 1]` (`gate`, multiplying `attn_output` before `o_proj`) uses `gate_perm`.
    """
    w = q_proj.weight
    expected_rows = n_q_heads * 2 * head_dim
    if w.ndim != 2 or int(w.shape[0]) != expected_rows:
        raise ValueError(
            f"Gated q_proj weight shape {tuple(w.shape)} incompatible with (n_q={n_q_heads}, 2, head_dim={head_dim})"
        )
    w_view = w.view(n_q_heads, 2, head_dim, -1).clone()
    if q_perm is not None:
        pq = q_perm.to(device=w.device, dtype=torch.long)
        w_view[:, 0, :, :] = w_view[:, 0, :, :].index_select(1, pq)
    if gate_perm is not None:
        pg = gate_perm.to(device=w.device, dtype=torch.long)
        w_view[:, 1, :, :] = w_view[:, 1, :, :].index_select(1, pg)
    w.copy_(w_view.reshape_as(w).contiguous())
    b = getattr(q_proj, "bias", None)
    if b is not None:
        b_view = b.view(n_q_heads, 2, head_dim).clone()
        if q_perm is not None:
            pq = q_perm.to(device=b.device, dtype=torch.long)
            b_view[:, 0, :] = b_view[:, 0, :].index_select(1, pq)
        if gate_perm is not None:
            pg = gate_perm.to(device=b.device, dtype=torch.long)
            b_view[:, 1, :] = b_view[:, 1, :].index_select(1, pg)
        b.copy_(b_view.reshape_as(b).contiguous())


def apply_nope_group32_permutation_to_attention_group(
    *,
    donor_attn: nn.Module,
    consumer_attns: Sequence[nn.Module],
    head_dim: int,
    rope_dim: int,
    k_perm: Optional[torch.Tensor] = None,
    v_perm: Optional[torch.Tensor] = None,
    layout: str = "split_half_full",
) -> Dict[str, Any]:
    """Apply exact BF16-invariant NoPE (K/Q) and full-dim (V/O) coordinate permutations in-place.

    Zero runtime FLOPs and zero wire-format change:
      - `k_perm`: keeps rotary coordinates under `layout` (`"split_half_full"` for Bolt/Gemma-4,
        `"prefix"` for Qwen4/Cascade 3) strictly fixed (`k_perm[r] == r`), permutes
        `donor_attn.{k_proj,k_norm}` and every consumer's `{q_proj,q_norm}`.
      - `v_perm`: permutes `donor_attn.{v_proj,v_norm}` rows and every consumer's `o_proj`
        input columns (matching `(W_o P^T)(P y) == W_o y`).
      - `P0-2` Qwen4 gated QSA support: when a consumer's `q_proj` packs interleaved `[Q, gate]`
        (`q_proj.weight.shape[0] == 2 * o_proj.weight.shape[1]`), applies `k_perm` ONLY to
        `Q` (`[:, 0]`) and `v_perm` ONLY to `gate` (`[:, 1]`).
      - `P2-06` atomic preflight: validates EVERY donor and consumer module/shape/norm BEFORE
        mutating a single weight tensor.
      - When `donor_attn` uses tied `k_eq_v` (`v_proj is None`, e.g. Bolt global layers),
        permuting `k_proj` automatically propagates `k_perm` to `v_norm` and every consumer's
        `o_proj` columns (and rejects any mismatched `v_perm != k_perm` fail-closed).
    """
    hd = int(head_dim)
    rd = int(rope_dim)
    rotary, _ = get_partial_rope_subspace_indices(hd, rd, layout=layout)

    if not consumer_attns:
        raise ValueError("consumer_attns must include at least donor_attn")
    if donor_attn not in consumer_attns:
        raise ValueError("consumer_attns must include donor_attn itself to preserve Q/K and V/O parity")

    unique_consumers: List[nn.Module] = []
    seen_ids: Set[int] = set()
    for attn in consumer_attns:
        if id(attn) not in seen_ids:
            seen_ids.add(id(attn))
            unique_consumers.append(attn)

    def _validate_perm(p: torch.Tensor, label: str, *, require_fixed_rotary: bool) -> torch.Tensor:
        pt = torch.as_tensor(p, dtype=torch.long).reshape(-1).cpu()
        if int(pt.numel()) != hd or sorted(pt.tolist()) != list(range(hd)):
            raise ValueError(f"{label} must be a valid bijection of 0..{hd - 1}")
        if require_fixed_rotary:
            for r in rotary:
                if int(pt[r].item()) != r:
                    raise ValueError(
                        f"{label} must leave rotary coordinate {r} fixed under layout={layout!r} (got {int(pt[r].item())})"
                    )
        return pt

    k_perm_v = _validate_perm(k_perm, "k_perm", require_fixed_rotary=True) if k_perm is not None else None
    v_perm_v = _validate_perm(v_perm, "v_perm", require_fixed_rotary=False) if v_perm is not None else None

    has_v_proj = getattr(donor_attn, "v_proj", None) is not None
    if not has_v_proj:
        if v_perm_v is not None:
            if k_perm_v is None or not torch.equal(k_perm_v, v_perm_v):
                raise ValueError(
                    "donor_attn has k_eq_v (v_proj is None); v_perm must equal k_perm (with rotary coords fixed)"
                )
        elif k_perm_v is not None:
            # P1-1(a): Tied k_eq_v feeds V directly from k_proj, so permuting k_proj MUST
            # also permute v_norm (if weighted) and every consumer's o_proj input columns!
            v_perm_v = k_perm_v

    # P2-06: Atomic preflight — validate EVERY donor and consumer weight/norm BEFORE any mutation!
    def _check_proj(proj: Any, label: str, *, axis: int) -> torch.Tensor:
        if proj is None or not hasattr(proj, "weight") or not isinstance(proj.weight, torch.Tensor):
            raise ValueError(f"Missing linear weight on {label}")
        if hasattr(proj, "lora_A"):
            raise ValueError(f"Refusing to permute unmerged LoRA-wrapped {label}; merge adapters first")
        w = proj.weight
        if w.ndim != 2 or int(w.shape[axis]) <= 0 or int(w.shape[axis]) % hd != 0:
            raise ValueError(f"{label} weight shape {tuple(w.shape)} incompatible with head_dim={hd}")
        b = getattr(proj, "bias", None)
        if b is not None and axis == 0 and (b.ndim != 1 or int(b.shape[0]) != int(w.shape[0])):
            raise ValueError(f"{label} bias shape {tuple(b.shape)} incompatible with weight shape {tuple(w.shape)}")
        return w

    def _check_norm(norm_mod: Any, label: str) -> None:
        if norm_mod is None or not hasattr(norm_mod, "weight") or norm_mod.weight is None:
            return
        w = norm_mod.weight
        if w.ndim != 1 or int(w.shape[0]) != hd:
            raise ValueError(f"{label} weight shape {tuple(w.shape)} != ({hd},)")

    if k_perm_v is not None:
        _check_proj(getattr(donor_attn, "k_proj", None), "donor_attn.k_proj", axis=0)
        _check_norm(getattr(donor_attn, "k_norm", None), "donor_attn.k_norm")
    if v_perm_v is not None:
        if has_v_proj:
            _check_proj(getattr(donor_attn, "v_proj", None), "donor_attn.v_proj", axis=0)
        _check_norm(getattr(donor_attn, "v_norm", None), "donor_attn.v_norm")

    consumer_gated_heads: List[Tuple[nn.Module, bool, int]] = []
    for c_idx, attn in enumerate(unique_consumers):
        w_o = _check_proj(getattr(attn, "o_proj", None), f"consumer[{c_idx}].o_proj", axis=1)
        n_q_c = int(w_o.shape[1]) // hd
        w_q = _check_proj(getattr(attn, "q_proj", None), f"consumer[{c_idx}].q_proj", axis=0)
        q_rows = int(w_q.shape[0])
        if q_rows == n_q_c * hd:
            is_gated_c = False
        elif q_rows == 2 * n_q_c * hd:
            is_gated_c = True
        else:
            raise ValueError(
                f"consumer[{c_idx}].q_proj out_features={q_rows} incompatible with o_proj in_features={n_q_c * hd} "
                f"(expected {n_q_c * hd} or gated {2 * n_q_c * hd})"
            )
        if k_perm_v is not None:
            _check_norm(getattr(attn, "q_norm", None), f"consumer[{c_idx}].q_norm")
        consumer_gated_heads.append((attn, is_gated_c, n_q_c))

    k_norms_permuted = 0
    q_norms_permuted = 0
    v_norms_permuted = 0
    gated_consumers = 0
    with torch.no_grad():
        if k_perm_v is not None:
            _permute_proj_rows_per_head(donor_attn.k_proj, k_perm_v, hd)
            k_norms_permuted += int(_permute_norm_weight_if_present(getattr(donor_attn, "k_norm", None), k_perm_v, hd))
        if v_perm_v is not None:
            if has_v_proj:
                _permute_proj_rows_per_head(donor_attn.v_proj, v_perm_v, hd)
            v_norms_permuted += int(_permute_norm_weight_if_present(getattr(donor_attn, "v_norm", None), v_perm_v, hd))

        for attn, is_gated_c, n_q_c in consumer_gated_heads:
            if is_gated_c:
                gated_consumers += 1
                if k_perm_v is not None or v_perm_v is not None:
                    _permute_gated_q_proj_rows(attn.q_proj, n_q_c, hd, k_perm_v, v_perm_v)
            elif k_perm_v is not None:
                _permute_proj_rows_per_head(attn.q_proj, k_perm_v, hd)
            if k_perm_v is not None:
                q_norms_permuted += int(_permute_norm_weight_if_present(getattr(attn, "q_norm", None), k_perm_v, hd))
            if v_perm_v is not None:
                _permute_proj_cols_per_head(attn.o_proj, v_perm_v, hd)

    return {
        "head_dim": hd,
        "rope_dim": rd,
        "layout": layout,
        "n_consumers": len(unique_consumers),
        "gated_consumers": gated_consumers,
        "k_permuted": k_perm_v is not None,
        "v_permuted": v_perm_v is not None,
        "k_eq_v_propagated": (not has_v_proj) and (k_perm_v is not None),
        "k_norms_permuted": k_norms_permuted,
        "q_norms_permuted": q_norms_permuted,
        "v_norms_permuted": v_norms_permuted,
    }


def _orthonormal_dct2_matrix(dim: int, *, device: Any = None) -> torch.Tensor:
    """Exact FP64 orthonormal Type-II DCT matrix of ANY positive size `dim` (e.g. 383 or 384).

    Satisfies `C^T C = I` to < 1e-14 in FP64 with all entries bounded by `sqrt(2 / dim)`,
    uniformly dispersing eigenvector energy across every 32-element quantization group
    without tiny power-of-two tail blocks on prime/odd subspace dimensions like Bolt L5 (383).
    """
    m = int(dim)
    if m <= 0:
        raise ValueError(f"DCT-II dim must be >= 1, got {dim!r}")
    if m == 1:
        return torch.ones((1, 1), dtype=torch.float64, device=device)
    k = torch.arange(m, dtype=torch.float64, device=device).unsqueeze(1)
    n = torch.arange(m, dtype=torch.float64, device=device).unsqueeze(0)
    c = torch.cos((math.pi / float(m)) * (n + 0.5) * k)
    scale = torch.full((m, 1), math.sqrt(2.0 / float(m)), dtype=torch.float64, device=device)
    scale[0, 0] = math.sqrt(1.0 / float(m))
    return c * scale


def detect_exact_nope_equal_gain_subspaces(
    head_dim: int,
    rope_dim: int,
    *,
    k_norm: Optional[nn.Module] = None,
    q_norms: Optional[Sequence[Optional[nn.Module]]] = None,
    layout: str = "split_half_full",
    gain_tol: float = 1e-7,
) -> Dict[str, Any]:
    """Detect maximal exact equal-gain NoPE coordinate subspaces where `D R_K = R_K D` holds identically.

    For Bolt E4B global layers (`head_dim=512, rope_dim=128`, `layout="split_half_full"`):
      - Rotary coords `[0..64) U [256..320)` are strictly excluded (identity only).
      - NoPE coords `[64..256) U [320..512)` (384 dims) are partitioned into joint
        equivalence classes where `k_norm.weight[i]` AND every consumer `q_norm.weight[i]`
        agree within `gain_tol` (Bolt L11/17/23 -> `[384]`; Bolt L5 -> `[383]` + fixed `[474]`).
    Fails closed on LayerNorm or biased norms (mean subtraction / additive bias does not commute).
    """
    hd = int(head_dim)
    rd = int(rope_dim)
    rotary, nope = get_partial_rope_subspace_indices(hd, rd, layout=layout)

    norm_vectors: List[List[float]] = []
    all_norms: List[Tuple[str, Optional[nn.Module]]] = [("k_norm", k_norm)]
    for qi, qn in enumerate(q_norms or ()):
        all_norms.append((f"q_norm[{qi}]", qn))

    for label, mod in all_norms:
        if mod is None or isinstance(mod, nn.Identity):
            continue
        if isinstance(mod, nn.LayerNorm) or getattr(mod, "bias", None) is not None:
            raise ValueError(
                f"Cannot apply exact NoPE orthogonal R_K across LayerNorm/biased {label}"
            )
        w = getattr(mod, "weight", None)
        if isinstance(w, torch.Tensor):
            wf = w.detach().to(device="cpu", dtype=torch.float64).reshape(-1)
            if int(wf.numel()) != hd:
                raise ValueError(f"{label}.weight len {int(wf.numel())} != head_dim {hd}")
            if not bool(torch.isfinite(wf).all()):
                raise ValueError(f"{label}.weight contains non-finite values")
            norm_vectors.append([float(v) for v in wf.tolist()])

    # Partition `nope` into joint equal-gain equivalence classes (deterministic order).
    groups: List[Tuple[List[float], List[int]]] = []
    tol = float(gain_tol)
    for idx in nope:
        sig = [vec[idx] for vec in norm_vectors]
        matched = False
        for ref_sig, members in groups:
            if all(abs(a - b) <= tol for a, b in zip(sig, ref_sig)):
                members.append(idx)
                matched = True
                break
        if not matched:
            groups.append((sig, [idx]))

    subspaces: List[List[int]] = []
    fixed_nope: List[int] = []
    for _sig, members in groups:
        members_sorted = sorted(members)
        if len(members_sorted) >= 2:
            subspaces.append(members_sorted)
        else:
            fixed_nope.extend(members_sorted)
    subspaces.sort(key=lambda s: (-len(s), s[0]))
    fixed_nope.sort()
    return {
        "head_dim": hd,
        "rope_dim": rd,
        "layout": layout,
        "rotary": rotary,
        "nope": nope,
        "subspaces": subspaces,
        "fixed_nope": fixed_nope,
        "total_rotatable_dims": sum(len(s) for s in subspaces),
    }


def fit_exact_nope_key_rotation(
    k_samples: torch.Tensor,
    *,
    head_dim: int,
    rope_dim: int,
    subspaces: Sequence[Sequence[int]],
    quant_bits: int = 4,
    layout: str = "split_half_full",
    sample_weights: Optional[torch.Tensor] = None,
    q_samples: Optional[torch.Tensor] = None,
    n_opt_steps: int = 0,
    opt_lr: float = 0.05,
    keep_best_of_identity: bool = True,
    eps: float = 1e-8,
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    """Calibrate an exact block-orthogonal `R_K` (`[head_dim, head_dim]`) over equal-gain NoPE subspaces.

    Acts strictly as identity on all rotary coordinates and singleton fixed NoPE coordinates,
    and constructs an exact spectral + DCT-II cross-group equalizing orthogonal block
    `R_m = (U_S @ C_DCT2^T)^T` on each subspace `S_m` (optionally refined via Cayley
    parameterization against group-32 Q4/Q8 attention-score distortion when `n_opt_steps > 0`).
    Column-vector convention: `k' = R_K @ k` (row-vector `k' = k @ R_K^T`).
    """
    hd = int(head_dim)
    rd = int(rope_dim)
    rotary, _nope = get_partial_rope_subspace_indices(hd, rd, layout=layout)
    rotary_set = set(rotary)

    x_raw = k_samples.detach().to(torch.float64)
    if x_raw.ndim < 2 or int(x_raw.shape[-1]) != hd:
        raise ValueError(f"k_samples must have shape [..., {hd}], got {tuple(x_raw.shape)}")
    if not bool(torch.isfinite(x_raw).all()):
        raise ValueError("fit_exact_nope_key_rotation received non-finite k_samples")
    flat_k = x_raw.reshape(-1, hd)
    if int(flat_k.shape[0]) == 0:
        raise ValueError("fit_exact_nope_key_rotation requires non-empty k_samples")

    seen_sub: Set[int] = set()
    clean_subs: List[List[int]] = []
    for sub in subspaces:
        s_list = sorted(int(i) for i in sub)
        if len(s_list) < 2:
            continue
        for i in s_list:
            if not (0 <= i < hd):
                raise ValueError(f"Subspace index {i} out of range [0, {hd})")
            if i in rotary_set:
                raise ValueError(f"Subspace index {i} overlaps rotary coordinate under layout={layout!r}")
            if i in seen_sub:
                raise ValueError(f"Duplicate subspace coordinate {i}")
            seen_sub.add(i)
        clean_subs.append(s_list)

    r_full = torch.eye(hd, dtype=torch.float64, device=flat_k.device)
    if not clean_subs:
        return r_full.to(torch.float32), {
            "head_dim": hd,
            "rope_dim": rd,
            "rotatable_dims": 0,
            "orthogonality_err": 0.0,
            "kept_identity": True,
            "k_quant_mse_before": 0.0,
            "k_quant_mse_after": 0.0,
            "distortion_reduction_pct": 0.0,
        }

    w_flat: Optional[torch.Tensor] = None
    if sample_weights is not None:
        w_flat = sample_weights.detach().to(device=flat_k.device, dtype=torch.float64).reshape(-1)
        if int(w_flat.shape[0]) != int(flat_k.shape[0]):
            raise ValueError("sample_weights length mismatch")
        if not bool(torch.isfinite(w_flat).all()) or float(w_flat.min().item()) < 0.0:
            raise ValueError("sample_weights must be finite and non-negative")

    for sub in clean_subs:
        idx_t = torch.tensor(sub, dtype=torch.long, device=flat_k.device)
        ks = flat_k.index_select(1, idx_t)  # [N, m]
        if w_flat is not None and float(w_flat.sum().item()) > float(eps):
            cov = (ks.transpose(0, 1) * w_flat.unsqueeze(0)) @ ks / float(w_flat.sum().item())
        else:
            cov = (ks.transpose(0, 1) @ ks) / float(ks.shape[0])
        cov = 0.5 * (cov + cov.transpose(0, 1))
        evals, evecs = torch.linalg.eigh(cov)
        order = torch.argsort(evals, descending=True)
        u_s = evecs[:, order]
        # Exact orthonormal DCT-II disperses principal energy uniformly across ALL m coords (incl. 383!).
        c_dct = _orthonormal_dct2_matrix(len(sub), device=flat_k.device)
        # Row-vector transform k'_s = k_s @ (U_S @ C_DCT^T) => column-vector R_sub = C_DCT @ U_S^T
        r_sub = c_dct @ u_s.transpose(0, 1)
        # Assign exact block into r_full[sub, sub]
        grid_r = idx_t.unsqueeze(1)
        grid_c = idx_t.unsqueeze(0)
        r_full[grid_r, grid_c] = r_sub

    # Optional Cayley refinement minimizing STE Q4/Q8 key/attention-score distortion on largest subspace.
    k_f32 = flat_k.to(torch.float32)
    q_f32: Optional[torch.Tensor] = None
    if q_samples is not None:
        qr = q_samples.detach().to(device=flat_k.device, dtype=torch.float32)
        if qr.ndim >= 2 and int(qr.shape[-1]) == hd and int(qr.reshape(-1, hd).shape[0]) > 0:
            q_f32 = qr.reshape(-1, hd)

    def _eval_distortion(r_mat32: torch.Tensor) -> float:
        with torch.no_grad():
            k_rot = k_f32 @ r_mat32.transpose(0, 1)
            k_q = quantize_dequantize_kv(k_rot.unsqueeze(0).unsqueeze(0), int(quant_bits)).squeeze(0).squeeze(0)
            err_rot = k_q - k_rot
            if q_f32 is not None:
                q_rot = q_f32 @ r_mat32.transpose(0, 1)
                # Score distortion delta_s = q_rot @ (k_q - k_rot)^T
                ds = q_rot @ err_rot.transpose(0, 1)
                ds_centered = ds - ds.mean(dim=-1, keepdim=True)
                return float(ds_centered.pow(2).mean().item())
            return float(err_rot.pow(2).mean().item())

    if int(n_opt_steps) > 0 and clean_subs:
        # Refine each subspace with Cayley parameterization R(A) = (I - A)(I + A)^{-1} @ R_init.
        r_init32 = r_full.to(torch.float32)
        best_r = r_init32.clone()
        best_loss = _eval_distortion(best_r)
        for sub in clean_subs:
            m = len(sub)
            idx_t = torch.tensor(sub, dtype=torch.long, device=flat_k.device)
            r_sub0 = r_init32.index_select(0, idx_t).index_select(1, idx_t).detach()
            param = torch.zeros((m, m), dtype=torch.float32, device=flat_k.device, requires_grad=True)
            opt = torch.optim.Adam([param], lr=float(opt_lr))
            eye_m = torch.eye(m, dtype=torch.float32, device=flat_k.device)
            for _step in range(int(n_opt_steps)):
                opt.zero_grad()
                skew = 0.5 * (param - param.transpose(0, 1))
                cay = torch.linalg.solve(eye_m + skew, eye_m - skew)
                r_sub_cur = cay @ r_sub0
                r_cand = best_r.clone()
                r_cand[idx_t.unsqueeze(1), idx_t.unsqueeze(0)] = r_sub_cur
                k_rot = k_f32 @ r_cand.transpose(0, 1)
                k_q = quantize_dequantize_kv(k_rot.unsqueeze(0).unsqueeze(0), int(quant_bits)).squeeze(0).squeeze(0)
                if q_f32 is not None:
                    q_rot = q_f32 @ r_cand.transpose(0, 1)
                    ds = q_rot @ (k_q.detach() - k_rot).transpose(0, 1)
                    loss_t = (ds - ds.mean(dim=-1, keepdim=True)).pow(2).mean()
                else:
                    loss_t = (k_q.detach() - k_rot).pow(2).mean()
                loss_t.backward()
                opt.step()
            with torch.no_grad():
                skew = 0.5 * (param - param.transpose(0, 1))
                cay = torch.linalg.solve(eye_m + skew, eye_m - skew)
                r_sub_f = (cay @ r_sub0).to(torch.float64)
                r_try = r_full.clone()
                r_try[idx_t.unsqueeze(1), idx_t.unsqueeze(0)] = r_sub_f
                cand_loss = _eval_distortion(r_try.to(torch.float32))
                if cand_loss < best_loss:
                    r_full = r_try
                    best_r = r_try.to(torch.float32)
                    best_loss = cand_loss

    eye = torch.eye(hd, dtype=torch.float64, device=flat_k.device)
    orth_err = float((r_full.transpose(0, 1) @ r_full - eye).abs().max().item())
    if orth_err > 1e-5:
        raise RuntimeError(f"Exact NoPE R_K orthogonality check failed: max_err={orth_err}")

    dist_id = _eval_distortion(eye.to(torch.float32))
    dist_rot = _eval_distortion(r_full.to(torch.float32))
    kept_identity = False
    if keep_best_of_identity and dist_rot >= dist_id:
        r_full = eye
        dist_rot = dist_id
        kept_identity = True

    red_pct = 100.0 * (1.0 - dist_rot / max(dist_id, float(eps))) if dist_id > 0.0 else 0.0
    return r_full.to(torch.float32), {
        "head_dim": hd,
        "rope_dim": rd,
        "rotatable_dims": sum(len(s) for s in clean_subs),
        "subspace_sizes": [len(s) for s in clean_subs],
        "orthogonality_err": orth_err,
        "kept_identity": kept_identity,
        "distortion_metric": "attention_score_var" if q_f32 is not None else "k_quant_mse",
        "distortion_before": round(dist_id, 8),
        "distortion_after": round(dist_rot, 8),
        "distortion_reduction_pct": round(red_pct, 2),
    }


def fold_exact_nope_rk_into_qk_weights(
    *,
    donor_attn: nn.Module,
    consumer_attns: Sequence[nn.Module],
    rotations_per_kv_head: Sequence[torch.Tensor],
    num_attention_heads: int,
    num_key_value_heads: int,
    rope_dim: int,
    layout: str = "split_half_full",
    norm_comm_tol: float = 1e-6,
) -> Dict[str, Any]:
    """Zero-FLOP Pure-Weights Exact NoPE `R_K` Fold into untied `k_proj` and all consumer `q_proj`s.

    For each KV head `h` with exact equal-gain NoPE orthogonal matrix `R_h`:
      - `k_proj` head `h`: `W'_{K,h} = R_h @ W_{K,h}` (and `b'_{K,h} = R_h @ b_{K,h}`)
      - Every consumer `q_proj` head `g` served by KV head `h` (e.g. Bolt `L23 -> [23, 29, 35, 41]`):
        `W'_{Q,g} = R_h @ W_{Q,g}` (and `b'_{Q,g} = R_h @ b_{Q,g}`; for interleaved gated QSA
        `[Q, gate]`, rotates ONLY `Q` and leaves `gate` untouched).

    Atomic preflight fails closed BEFORE mutating any parameter on:
      - tied `k_eq_v` (`v_proj is None` or `v_proj is k_proj`),
      - unmerged LoRA adapters on `k_proj` or any consumer `q_proj`,
      - non-orthonormal `R_h` (`||R^T R - I|| > 1e-5`),
      - non-identity action on any rotary coordinate (`> 1e-7`),
      - norm non-commutativity (`||D R_h - R_h D|| > norm_comm_tol`) or LayerNorm/biased norm.
    Composes orthogonally with `fold_oscar_value_rotation_into_vo_weights` (`R_V` touches V/O only).
    """
    if not consumer_attns or donor_attn not in consumer_attns:
        raise ValueError("consumer_attns must include donor_attn itself")

    unique_consumers: List[nn.Module] = []
    seen_ids: Set[int] = set()
    for attn in consumer_attns:
        if id(attn) not in seen_ids:
            seen_ids.add(id(attn))
            unique_consumers.append(attn)

    k_proj = getattr(donor_attn, "k_proj", None)
    v_proj = getattr(donor_attn, "v_proj", None)
    if k_proj is None or not hasattr(k_proj, "weight"):
        raise ValueError("donor_attn missing k_proj.weight")
    if v_proj is None or v_proj is k_proj:
        raise ValueError(
            "Refusing to fold exact NoPE R_K into tied k_eq_v layer (v_proj is None or v_proj is k_proj)"
        )
    if hasattr(k_proj, "lora_A"):
        raise ValueError("Refusing to fold exact NoPE R_K into unmerged LoRA-wrapped k_proj")

    n_q = int(num_attention_heads)
    n_kv = int(num_key_value_heads)
    if n_q <= 0 or n_kv <= 0 or (n_q % n_kv) != 0:
        raise ValueError(f"Invalid GQA head counts: n_q={n_q}, n_kv={n_kv}")
    if len(rotations_per_kv_head) != n_kv:
        raise ValueError(f"Expected {n_kv} per-KV-head R_K matrices, got {len(rotations_per_kv_head)}")

    wk = k_proj.weight
    if wk.ndim != 2 or int(wk.shape[0]) % n_kv != 0:
        raise ValueError(f"k_proj.weight shape {tuple(wk.shape)} incompatible with n_kv={n_kv}")
    head_dim = int(wk.shape[0]) // n_kv
    rotary, _nope = get_partial_rope_subspace_indices(head_dim, int(rope_dim), layout=layout)

    # Validate consumer q_projs and collect all Q/K RMSNorm gain vectors.
    consumer_specs: List[Tuple[nn.Module, bool]] = []
    norm_vecs: List[Tuple[str, torch.Tensor]] = []

    def _collect_norm(mod: Any, label: str) -> None:
        if mod is None or isinstance(mod, nn.Identity):
            return
        if isinstance(mod, nn.LayerNorm) or getattr(mod, "bias", None) is not None:
            raise ValueError(f"Cannot fold exact NoPE R_K across LayerNorm/biased {label}")
        nw = getattr(mod, "weight", None)
        if isinstance(nw, torch.Tensor):
            nf = nw.detach().to(device="cpu", dtype=torch.float64).reshape(-1)
            if int(nf.numel()) != head_dim:
                raise ValueError(f"{label}.weight len {int(nf.numel())} != head_dim {head_dim}")
            norm_vecs.append((label, nf))

    _collect_norm(getattr(donor_attn, "k_norm", None), "donor.k_norm")
    for ci, attn in enumerate(unique_consumers):
        qp = getattr(attn, "q_proj", None)
        if qp is None or not hasattr(qp, "weight"):
            raise ValueError(f"consumer[{ci}] missing q_proj.weight")
        if hasattr(qp, "lora_A"):
            raise ValueError(f"Refusing to fold exact NoPE R_K into unmerged LoRA-wrapped consumer[{ci}].q_proj")
        q_rows = int(qp.weight.shape[0])
        if q_rows == n_q * head_dim:
            is_gated = False
        elif q_rows == 2 * n_q * head_dim:
            is_gated = True
        else:
            raise ValueError(
                f"consumer[{ci}].q_proj out_features={q_rows} incompatible with n_q*head_dim={n_q * head_dim}"
            )
        _collect_norm(getattr(attn, "q_norm", None), f"consumer[{ci}].q_norm")
        consumer_specs.append((attn, is_gated))

    # Atomic preflight validation of every R_h BEFORE mutating any parameter!
    eye_cpu = torch.eye(head_dim, dtype=torch.float64)
    rot_mats64: List[torch.Tensor] = []
    max_orth_err = 0.0
    max_rotary_err = 0.0
    max_norm_comm_err = 0.0
    for h, r_raw in enumerate(rotations_per_kv_head):
        r64 = r_raw.detach().to(device="cpu", dtype=torch.float64)
        if tuple(r64.shape) != (head_dim, head_dim):
            raise ValueError(f"R_K[{h}] shape {tuple(r64.shape)} != ({head_dim}, {head_dim})")
        if not bool(torch.isfinite(r64).all()):
            raise ValueError(f"R_K[{h}] contains non-finite values")
        orth_e = float((r64.transpose(0, 1) @ r64 - eye_cpu).abs().max().item())
        if orth_e > 1e-5:
            raise ValueError(f"R_K[{h}] is not orthonormal: max_err={orth_e}")
        max_orth_err = max(max_orth_err, orth_e)
        if rotary:
            rot_idx = torch.tensor(rotary, dtype=torch.long)
            row_e = float((r64.index_select(0, rot_idx) - eye_cpu.index_select(0, rot_idx)).abs().max().item())
            col_e = float((r64.index_select(1, rot_idx) - eye_cpu.index_select(1, rot_idx)).abs().max().item())
            rot_e = max(row_e, col_e)
            if rot_e > 1e-7:
                raise ValueError(f"R_K[{h}] modifies rotary coordinates under layout={layout!r} (max_err={rot_e})")
            max_rotary_err = max(max_rotary_err, rot_e)
        for nlabel, dvec in norm_vecs:
            # D @ R - R @ D: entry (i, j) is (d_i - d_j) * R_{i, j}
            comm_e = float(((dvec.unsqueeze(1) - dvec.unsqueeze(0)) * r64).abs().max().item())
            if comm_e > float(norm_comm_tol):
                raise ValueError(
                    f"R_K[{h}] does not commute with {nlabel}.weight (||D R - R D||_max={comm_e:.3e} > {norm_comm_tol})"
                )
            max_norm_comm_err = max(max_norm_comm_err, comm_e)
        rot_mats64.append(r64)

    # All checks passed -> apply exact FP64 weight fold atomically!
    gqa_groups = n_q // n_kv
    with torch.no_grad():
        wk_dev, wk_dt = wk.device, wk.dtype
        wk_3d = wk.data.to(torch.float64).reshape(n_kv, head_dim, wk.shape[1])
        wk_new = torch.empty_like(wk_3d)
        for h in range(n_kv):
            rh = rot_mats64[h].to(device=wk_dev)
            wk_new[h] = rh @ wk_3d[h]
        wk.data.copy_(wk_new.reshape_as(wk.data).to(dtype=wk_dt))

        bk = getattr(k_proj, "bias", None)
        if bk is not None:
            bk_2d = bk.data.to(torch.float64).reshape(n_kv, head_dim)
            bk_new = torch.empty_like(bk_2d)
            for h in range(n_kv):
                rh = rot_mats64[h].to(device=bk.device)
                bk_new[h] = rh @ bk_2d[h]
            bk.data.copy_(bk_new.reshape_as(bk.data).to(dtype=bk.dtype))

        for attn, is_gated in consumer_specs:
            qp = attn.q_proj
            wq = qp.weight
            wq_dev, wq_dt = wq.device, wq.dtype
            if is_gated:
                wq_4d = wq.data.to(torch.float64).reshape(n_q, 2, head_dim, wq.shape[1])
                wq_new = wq_4d.clone()
                for g in range(n_q):
                    rh = rot_mats64[g // gqa_groups].to(device=wq_dev)
                    wq_new[g, 0] = rh @ wq_4d[g, 0]
                wq.data.copy_(wq_new.reshape_as(wq.data).to(dtype=wq_dt))
                bq = getattr(qp, "bias", None)
                if bq is not None:
                    bq_3d = bq.data.to(torch.float64).reshape(n_q, 2, head_dim)
                    bq_new = bq_3d.clone()
                    for g in range(n_q):
                        rh = rot_mats64[g // gqa_groups].to(device=bq.device)
                        bq_new[g, 0] = rh @ bq_3d[g, 0]
                    bq.data.copy_(bq_new.reshape_as(bq.data).to(dtype=bq.dtype))
            else:
                wq_3d = wq.data.to(torch.float64).reshape(n_q, head_dim, wq.shape[1])
                wq_new = torch.empty_like(wq_3d)
                for g in range(n_q):
                    rh = rot_mats64[g // gqa_groups].to(device=wq_dev)
                    wq_new[g] = rh @ wq_3d[g]
                wq.data.copy_(wq_new.reshape_as(wq.data).to(dtype=wq_dt))
                bq = getattr(qp, "bias", None)
                if bq is not None:
                    bq_2d = bq.data.to(torch.float64).reshape(n_q, head_dim)
                    bq_new = torch.empty_like(bq_2d)
                    for g in range(n_q):
                        rh = rot_mats64[g // gqa_groups].to(device=bq.device)
                        bq_new[g] = rh @ bq_2d[g]
                    bq.data.copy_(bq_new.reshape_as(bq.data).to(dtype=bq.dtype))

    return {
        "head_dim": head_dim,
        "rope_dim": int(rope_dim),
        "layout": layout,
        "n_kv_heads": n_kv,
        "n_q_heads": n_q,
        "n_consumers": len(unique_consumers),
        "max_orthogonality_err": max_orth_err,
        "max_rotary_err": max_rotary_err,
        "max_norm_commutativity_err": max_norm_comm_err,
    }


def compute_defect_paired_query_energy_distortion(
    q_by_consumer: Mapping[int, torch.Tensor],
    k_ref: torch.Tensor,
    k_quant: torch.Tensor,
    v_ref: Optional[torch.Tensor] = None,
    v_quant: Optional[torch.Tensor] = None,
    *,
    softmax_center_error: bool = True,
    attn_scale: float = 1.0,
    dv_weight: float = 1.0,
) -> Dict[str, Any]:
    """Compute DEFECT paired `(q^T e)^2` attention-score distortion + frozen-query `d_V` across all consumers.

    Unlike naive isotropic `H_512` rotation across split-half RoPE (explicitly rejected per #557),
    this evaluates exact post-RoPE paired query-error dot products `delta_s = scale * q @ (k_q - k_ref)^T`
    summed across all GQA shared-KV consumer layers (e.g. Bolt L23 `[23, 29, 35, 41]`), optionally
    weighted/centered by the reference softmax distribution (`Var_{alpha}(delta_s)`), plus the
    exact frozen-query value distortion `d_V = mean(|| alpha @ (v_q - v_ref) ||^2)`.
    """
    if not q_by_consumer:
        raise ValueError("q_by_consumer must contain at least one consumer layer tensor")
    if k_ref.shape != k_quant.shape or k_ref.ndim != 4:
        raise ValueError(f"k_ref {tuple(k_ref.shape)} and k_quant {tuple(k_quant.shape)} must match as [B, H_kv, K, D]")
    if (v_ref is None) != (v_quant is None):
        raise ValueError("v_ref and v_quant must either both be provided or both be None")
    if v_ref is not None and v_quant is not None and (v_ref.shape != v_quant.shape or v_ref.ndim != 4):
        raise ValueError(f"v_ref {tuple(v_ref.shape)} and v_quant {tuple(v_quant.shape)} must match as [B, H_kv, K, D]")

    kr = k_ref.detach().float()
    ek = (k_quant.detach().float() - kr)
    ev = (v_quant.detach().float() - v_ref.detach().float()) if (v_ref is not None and v_quant is not None) else None
    b_k, h_kv, _k_len, d_k = kr.shape

    total_k_dist = 0.0
    total_k_raw_sq = 0.0
    total_v_dist = 0.0
    per_consumer: Dict[int, Dict[str, float]] = {}

    for cid, q_t in sorted(q_by_consumer.items()):
        qf = q_t.detach().float()
        if qf.ndim != 4 or qf.shape[0] != b_k or qf.shape[3] != d_k or qf.shape[1] % h_kv != 0:
            raise ValueError(
                f"Consumer {cid} Q shape {tuple(qf.shape)} incompatible with K shape {tuple(kr.shape)}"
            )
        n_rep = int(qf.shape[1]) // int(h_kv)
        kr_rep = _repeat_kv(kr, n_rep)
        ek_rep = _repeat_kv(ek, n_rep)

        logits_ref = torch.matmul(qf, kr_rep.transpose(-2, -1)) * float(attn_scale)
        alpha_ref = torch.softmax(logits_ref, dim=-1)
        delta_s = torch.matmul(qf, ek_rep.transpose(-2, -1)) * float(attn_scale)
        raw_sq = float((delta_s * delta_s).mean().item())
        if softmax_center_error:
            mean_ds = (alpha_ref * delta_s).sum(dim=-1, keepdim=True)
            centered = delta_s - mean_ds
            k_dist = float((alpha_ref * centered * centered).sum(dim=-1).mean().item())
        else:
            k_dist = raw_sq

        v_dist = 0.0
        if ev is not None:
            ev_rep = _repeat_kv(ev, n_rep)
            dv_out = torch.matmul(alpha_ref, ev_rep)
            v_dist = float((dv_out * dv_out).sum(dim=-1).mean().item())

        total_k_dist += k_dist
        total_k_raw_sq += raw_sq
        total_v_dist += v_dist
        per_consumer[int(cid)] = {
            "k_distortion": k_dist,
            "k_raw_sq": raw_sq,
            "v_distortion": v_dist,
            "total_distortion": k_dist + float(dv_weight) * v_dist,
        }

    return {
        "k_distortion": total_k_dist,
        "k_raw_sq": total_k_raw_sq,
        "v_distortion": total_v_dist,
        "total_distortion": total_k_dist + float(dv_weight) * total_v_dist,
        "per_consumer": per_consumer,
    }


def solve_multiple_choice_knapsack_dp(
    group_options: Sequence[Sequence[Tuple[str, int, float]]],
    budget_bytes: int,
) -> Dict[str, Any]:
    """Exact Multiple-Choice Knapsack DP minimizing total distortion subject to `sum(cost) <= budget_bytes`.

    Each entry in `group_options[g]` is `(option_name, cost_bytes, distortion)`.
    Uses exact GCD cost scaling so megabyte byte budgets solve in `< 1 ms` with 100% optimality.
    """
    if not group_options:
        raise ValueError("group_options must be non-empty")
    budget = int(budget_bytes)
    if budget < 0:
        raise ValueError(f"budget_bytes must be >= 0, got {budget_bytes}")

    all_costs: List[int] = [budget] if budget > 0 else []
    cleaned: List[List[Tuple[str, int, float]]] = []
    for g_idx, opts in enumerate(group_options):
        if not opts:
            raise ValueError(f"group_options[{g_idx}] is empty")
        g_clean: List[Tuple[str, int, float]] = []
        for name, cost, dist in opts:
            c = int(cost)
            d = float(dist)
            if c < 0:
                raise ValueError(f"Negative cost {c} in group {g_idx} option {name!r}")
            if not math.isfinite(d):
                raise ValueError(f"Non-finite distortion {d} in group {g_idx} option {name!r}")
            g_clean.append((str(name), c, d))
            if c > 0:
                all_costs.append(c)
        cleaned.append(g_clean)

    unit = 0
    for c in all_costs:
        unit = math.gcd(unit, c)
    unit = max(1, unit)
    cap = budget // unit

    inf = float("inf")
    dp: List[float] = [inf] * (cap + 1)
    dp[0] = 0.0
    choice: List[List[Optional[Tuple[int, int]]]] = []

    for g_opts in cleaned:
        nxt = [inf] * (cap + 1)
        back: List[Optional[Tuple[int, int]]] = [None] * (cap + 1)
        for prev_w in range(cap + 1):
            base_d = dp[prev_w]
            if not math.isfinite(base_d):
                continue
            for o_idx, (_name, cost, dist) in enumerate(g_opts):
                w = prev_w + (cost // unit)
                if w > cap:
                    continue
                cand_d = base_d + dist
                if cand_d < nxt[w]:
                    nxt[w] = cand_d
                    back[w] = (prev_w, o_idx)
        dp = nxt
        choice.append(back)

    best_w = -1
    best_d = inf
    for w, d in enumerate(dp):
        if d < best_d or (d == best_d and best_w >= 0 and w < best_w):
            best_d = d
            best_w = w
    if best_w < 0 or not math.isfinite(best_d):
        raise ValueError(f"No feasible bit-allocation assignment fits budget_bytes={budget}")

    selected_indices: List[int] = [0] * len(cleaned)
    cur_w = best_w
    for g_idx in range(len(cleaned) - 1, -1, -1):
        step = choice[g_idx][cur_w]
        if step is None:
            raise RuntimeError("DP backpointer reconstruction failed")
        prev_w, o_idx = step
        selected_indices[g_idx] = o_idx
        cur_w = prev_w

    selected = [cleaned[g][selected_indices[g]] for g in range(len(cleaned))]
    total_cost = sum(x[1] for x in selected)
    total_dist = sum(x[2] for x in selected)
    return {
        "selected": [
            {"group": g, "option": name, "cost_bytes": cost, "distortion": dist}
            for g, (name, cost, dist) in enumerate(selected)
        ],
        "selected_options": [x[0] for x in selected],
        "total_cost_bytes": total_cost,
        "budget_bytes": budget,
        "total_distortion": total_dist,
        "gcd_unit_bytes": unit,
    }


def exhaustive_search_bolt_64_configs(
    layer_options: Mapping[int, Sequence[Tuple[str, int, float]]],
    budget_bytes: int,
    *,
    fixed_layers: Optional[Mapping[int, Tuple[str, int, float]]] = None,
    top_k: int = 5,
) -> Dict[str, Any]:
    """Exhaustively evaluate every combination across `layer_options` (e.g. Bolt `{5, 11, 17}` x 4 = 64 configs).

    Intended as the exact reference oracle for Bolt's 3 early global layers with `L23` fixed
    (and to cross-validate `solve_multiple_choice_knapsack_dp` on larger Qwen4 10-QSA / Cascade 3 6-Attn scopes).
    """
    import itertools

    budget = int(budget_bytes)
    fixed = {int(k): v for k, v in (fixed_layers or {}).items()}
    layer_ids = sorted(int(k) for k in layer_options.keys())
    overlap_layers = sorted(set(fixed.keys()) & set(layer_ids))
    if overlap_layers:
        raise ValueError(
            f"fixed_layers and layer_options must be disjoint; overlapping layers={overlap_layers}"
        )
    fixed_cost = sum(int(v[1]) for v in fixed.values())
    fixed_dist = sum(float(v[2]) for v in fixed.values())
    opt_lists = [list(layer_options[lid]) for lid in layer_ids]
    if not layer_ids or any(len(ol) == 0 for ol in opt_lists):
        raise ValueError("layer_options must map each layer_id to a non-empty option list")

    evaluated = 0
    feasible: List[Dict[str, Any]] = []
    for combo in itertools.product(*opt_lists):
        evaluated += 1
        cost = fixed_cost + sum(int(x[1]) for x in combo)
        if cost > budget:
            continue
        dist = fixed_dist + sum(float(x[2]) for x in combo)
        cfg = {int(lid): str(opt[0]) for lid, opt in zip(layer_ids, combo)}
        for flid, fopt in fixed.items():
            cfg[int(flid)] = str(fopt[0])
        feasible.append(
            {
                "layer_config": dict(sorted(cfg.items())),
                "total_cost_bytes": cost,
                "total_distortion": dist,
            }
        )

    if not feasible:
        raise ValueError(f"No feasible configuration among {evaluated} evaluated fits budget_bytes={budget}")

    feasible.sort(key=lambda r: (r["total_distortion"], r["total_cost_bytes"]))
    return {
        "best": feasible[0],
        "top_k": feasible[: max(1, int(top_k))],
        "evaluated_configs": evaluated,
        "feasible_configs": len(feasible),
        "budget_bytes": budget,
    }


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Approach 2 P5.8 Partitioned Donor-Layer MongrelKV + C1 Bake-Off (v2)")
    p.add_argument("--model", required=True)
    p.add_argument(
        "--attn-implementation",
        default="auto",
        choices=("auto", "sdpa", "eager"),
        help="HF attention backend (auto selects sdpa unless output_attentions is needed)",
    )
    p.add_argument("--adapter-path", default="", help="Optional LoRA adapter directory (read-only eval)")
    p.add_argument("--train-data", required=True)
    p.add_argument("--eval-same", required=True)
    p.add_argument("--eval-ood", required=True)
    p.add_argument("--bank-data", required=True)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--max-per-cond", type=int, default=30, help="Matched scenario count per split")
    p.add_argument("--eval-conditions", default=",".join(DEFAULT_EVAL_CONDITIONS))
    p.add_argument("--max-new-tokens", type=int, default=16)
    p.add_argument("--phase3-steps", type=int, default=0, help="0 skips Phase 3 completely")
    p.add_argument("--phase3-lr", type=float, default=2e-3)
    p.add_argument("--max-train-docs", type=int, default=0, help="Optional cap on train docs cached for Phase 3")
    p.add_argument("--force-top17", action="store_true")
    p.add_argument("--quant-scopes", default="", help="Optional comma-separated scopes for Phase 2 fake-INT8/INT4 sweep")
    p.add_argument("--bf16", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    return p


def main() -> int:
    run_p58(build_arg_parser().parse_args())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
