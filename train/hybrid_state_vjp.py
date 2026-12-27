#!/usr/bin/env python3
"""Family-agnostic Two-Pass Full-Document Hybrid-State VJP Replay for Qwen4 (MHSP) & Cascade 3 (CHSP).

Extends the proven Bolt two-pass document VJP replay (`approach2_p58_mongrel_kv.replay_doc_kv_vjp`)
to hybrid recurrent + attention architectures:

  * **Qwen4 (`qwen4_moe` / `qwen4exp`, MHSP v1):**
      - 40 layers = 30 GDN `linear_attention` layers (`16x128 K, 32x128 V, conv=4, fp32`) +
        10 QSA `full_attention` layers at `[3, 7, 11, 15, 19, 23, 27, 31, 35, 39]`
        (`kv_heads=2, head_dim=256, partial_rotary_factor=0.25`; QSA indexer
        `budget=2048, compress_ratio=4, head_dim=128, kv_heads=1, n_heads=4`).
      - **PLE 1-indexed config vs 0-indexed runtime reconciliation:** HF `config.json`
        records `ple_layer_ids=[2]` (1-indexed), while weights/runtime live at 0-indexed
        `layers.1.ple`, storing `ple_conv_state` at `DynamicCache state_idx=1` and
        trailing `ngram_size - 1 = 2` token IDs at `state_idx=2`.
      - **96 GB VRAM CPU-offload helper:** `layers.1.ple.ple_embedding` (`~41 GB`
        `ngram_embedding.shard_0..127`) is CPU-gatherable, leaving `~70 GB` BF16 LM
        backbone on a 96 GB GPU with `~26 GB` free for LoRA, activations, and state.

  * **Cascade 3 (`nemotron_h` / `nemotron_h_moe`, CHSP v1):**
      - 52 layers = 23 Mamba-2 SSM/conv layers + 6 Attention layers + 23 MoE layers
        (`128` experts, top-6).

Two-pass VJP discipline (exact parity with joint end-to-end backprop):
  1. **Pass 1 (QA loss):** Detach all captured hybrid document states (`attn_kv`,
     `recurrent_states`, `conv_states`, `indexer_states`) into leaf tensors with
     `requires_grad=True` (preserving non-differentiable integer `token_history`),
     run QA forward + `loss.backward()`, and harvest finite upstream gradients
     `dL/dState`.
  2. **Pass 2 (Doc VJP replay):** Re-run document prefix forward with live autograd
     through the hybrid writers (with `nn.Dropout` pinned to `eval()` and
     cache-safe MLP checkpointing via `enable_qwen4_cache_safe_mlp_checkpointing`
     on `transformers >= 5.27` — see below — or `use_reentrant=False`
     `gradient_checkpointing` on older models; opt-in
     `disable_gradient_checkpointing=True` for legacy `use_reentrant=True`
     models, restored unconditionally in `finally:`), form
     `surrogate = sum(<live_state.float(), upstream_grad.float()>)`, and call
     `(surrogate * grad_scale).backward()`.

Real-35B Qwen4 (`Qwen/Qwen4-35B-A3B`) verified engineering findings (`#579`):
  * **`transformers 5.27` `GradientCheckpointingLayer` cache-nulling
    (`modeling_layers.py:105`):** Calling `peft_model.gradient_checkpointing_enable()`
    sets `gradient_checkpointing=True` on decoder layers and the backbone, causing
    `GradientCheckpointingLayer.__call__` / backbone forward to drop `cache=None` /
    `use_cache=False` during training (`vjp_terms=0`). Use
    `enable_qwen4_cache_safe_mlp_checkpointing(model)` instead: it disables
    layer/backbone-level `gradient_checkpointing` while checkpointing each
    `layer.mlp` (256-expert MoE FFN) with `use_reentrant=False`, keeping all `81`
    `MHSP` state tensors live in Two-Pass VJP (`1.91 s/step`, `75.93 GiB` peak /
    `22 GiB` VRAM headroom on 96 GB Blackwell).
  * **256-expert BF16 MoE `M`-tiling sensitivity:** `MHSP` state round-trip parity is
    `0.000000` bit-exact (`prefill_cos=1.0`, `8/8` and `4/4` decode `max_diff=0.0`)
    against `M`-matched native HF `DynamicCache` split (and FP32 mini-4L
    continuous-vs-split is `5.96e-08`), whereas even zero-cache `BS=1` vs `BS=2` on
    an identical 26-token prompt shifts BF16 logits (`cos=0.9203, top1=False`) from
    1-ULP cuBLAS GEMM tiling flipping 1–2 borderline MoE router decisions across 40
    layers. Real-35B BF16 parity gates must therefore compare against `M`-matched
    native `DynamicCache` split alongside reporting continuous-vs-split.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import functools
import re
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.utils.checkpoint as torch_checkpoint

ConvStateKey = Union[int, Tuple[int, int]]


@dataclass(frozen=True)
class HybridArchitectureSpec:
    """Declarative architecture contract for one hybrid-state model family."""

    family: str
    model_types: Tuple[str, ...]
    num_hidden_layers: int
    attention_layer_indices: Tuple[int, ...]
    recurrent_layer_indices: Tuple[int, ...]
    recurrent_kind: str  # "gdn" | "mamba2"
    kv_heads: int
    head_dim: int
    partial_rotary_factor: Optional[float] = None
    rope_dim: Optional[int] = None
    # Qwen4 QSA indexer geometry (None on Cascade 3).
    qsa_indexer_budget: Optional[int] = None
    qsa_indexer_compress_ratio: Optional[int] = None
    qsa_indexer_head_dim: Optional[int] = None
    qsa_indexer_kv_heads: Optional[int] = None
    qsa_indexer_n_heads: Optional[int] = None
    # Qwen4 PLE 0-indexed layer + DynamicCache state slots (None on Cascade 3).
    ple_layer_index_0based: Optional[int] = None
    ple_conv_state_idx: Optional[int] = None
    ple_tok_hist_state_idx: Optional[int] = None
    ple_ngram_size: Optional[int] = None
    # Qwen4 PLE reset token ID (`qwen4exp.ple.eos_token_id = 248044`, distinct from
    # `tokenizer.ggml.eos_token_id = 248046`).
    ple_eos_token_id: Optional[int] = None


QWEN4_35B_A3B_QSA_LAYERS: Tuple[int, ...] = (3, 7, 11, 15, 19, 23, 27, 31, 35, 39)
QWEN4_35B_A3B_GDN_LAYERS: Tuple[int, ...] = tuple(
    i for i in range(40) if i not in QWEN4_35B_A3B_QSA_LAYERS
)
# Verified GGUF census (52 layers = 6 Attn + 23 Mamba-2 + 23 MoE, rope_dim=84/128).
CASCADE3_30B_A3B_ATTN_LAYERS: Tuple[int, ...] = (5, 12, 19, 26, 33, 42)

QWEN4_35B_A3B_SPEC = HybridArchitectureSpec(
    family="qwen4",
    model_types=("qwen4_moe", "qwen4exp"),
    num_hidden_layers=40,
    attention_layer_indices=QWEN4_35B_A3B_QSA_LAYERS,
    recurrent_layer_indices=QWEN4_35B_A3B_GDN_LAYERS,
    recurrent_kind="gdn",
    kv_heads=2,
    head_dim=256,
    partial_rotary_factor=0.25,
    rope_dim=64,
    qsa_indexer_budget=2048,
    qsa_indexer_compress_ratio=4,
    qsa_indexer_head_dim=128,
    qsa_indexer_kv_heads=1,
    qsa_indexer_n_heads=4,
    ple_layer_index_0based=1,  # HF config ple_layer_ids=[2] (1-indexed) -> runtime layers.1.ple
    ple_conv_state_idx=1,
    ple_tok_hist_state_idx=2,
    ple_ngram_size=3,  # trailing ngram_size - 1 = 2 token IDs stored at state_idx=2
    ple_eos_token_id=248044,  # != tokenizer.eos_token_id (248046)
)

CASCADE3_30B_A3B_SPEC = HybridArchitectureSpec(
    family="cascade3",
    model_types=("nemotron_h", "nemotron_h_moe"),
    num_hidden_layers=52,
    attention_layer_indices=CASCADE3_30B_A3B_ATTN_LAYERS,
    recurrent_layer_indices=(),  # Mamba-2 indices resolved from HF hybrid_override_pattern
    recurrent_kind="mamba2",
    kv_heads=2,
    head_dim=128,
    partial_rotary_factor=0.0,
    rope_dim=0,  # Nemotron-3-Nano / Cascade 3 attention is pure NoPE
)

HYBRID_SPECS_BY_FAMILY: Dict[str, HybridArchitectureSpec] = {
    "qwen4": QWEN4_35B_A3B_SPEC,
    "cascade3": CASCADE3_30B_A3B_SPEC,
}


def _cfg_get(config: Any, key: str, default: Any = None) -> Any:
    if isinstance(config, Mapping):
        if key in config and config[key] is not None:
            return config[key]
        text_cfg = config.get("text_config")
        if isinstance(text_cfg, Mapping) and key in text_cfg and text_cfg[key] is not None:
            return text_cfg[key]
        return default
    val = getattr(config, key, None)
    if val is not None:
        return val
    text_cfg = getattr(config, "text_config", None)
    if text_cfg is not None:
        tval = getattr(text_cfg, key, None)
        if tval is not None:
            return tval
    return default


def resolve_cascade3_layer_roles(config: Any) -> Dict[str, Any]:
    """Resolve Cascade 3 / `NemotronHForCausalLM` per-layer roles (`M`, `*`, `E`, `-`).

    Accepts HF `hybrid_override_pattern` (e.g. 52-char string with `'M'` = Mamba-2,
    `'*'` = Attention, `'E'` = MoE, `'-'` = MLP) or `layers_block_type` (sequence of
    `'mamba'`, `'attention'`, `'moe'`, `'mlp'`). Fails closed on unknown tokens or
    length mismatches against `num_hidden_layers`.
    """
    pattern = _cfg_get(config, "hybrid_override_pattern")
    block_types = _cfg_get(config, "layers_block_type")
    cfg_n_layers = _cfg_get(config, "num_hidden_layers")

    mamba: List[int] = []
    attention: List[int] = []
    moe: List[int] = []
    mlp: List[int] = []

    if isinstance(pattern, str) and pattern.strip():
        pat = pattern.strip()
        for idx, ch in enumerate(pat):
            if ch == "M":
                mamba.append(idx)
            elif ch == "*":
                attention.append(idx)
            elif ch == "E":
                moe.append(idx)
            elif ch == "-":
                mlp.append(idx)
            else:
                raise ValueError(
                    f"Unsupported Cascade 3 hybrid_override_pattern char {ch!r} at layer {idx}; "
                    "expected one of 'M', '*', 'E', '-'"
                )
        n_layers = len(pat)
    elif isinstance(block_types, (list, tuple)) and len(block_types) > 0:
        for idx, bt in enumerate(block_types):
            s = str(bt).strip().lower()
            if s in ("mamba", "mamba2", "linear_attention"):
                mamba.append(idx)
            elif s in ("attention", "attn", "full_attention"):
                attention.append(idx)
            elif s == "moe":
                moe.append(idx)
            elif s == "mlp":
                mlp.append(idx)
            else:
                raise ValueError(
                    f"Unsupported Cascade 3 layers_block_type entry {bt!r} at layer {idx}"
                )
        n_layers = len(block_types)
    else:
        raise ValueError(
            "Cascade 3 config must define non-empty `hybrid_override_pattern` or `layers_block_type`"
        )

    if cfg_n_layers is not None and int(cfg_n_layers) != n_layers:
        raise ValueError(
            f"Cascade 3 layer count mismatch: config.num_hidden_layers={int(cfg_n_layers)} != pattern len {n_layers}"
        )

    return {
        "num_hidden_layers": n_layers,
        "attention": tuple(attention),
        "mamba": tuple(mamba),
        "moe": tuple(moe),
        "mlp": tuple(mlp),
    }


def build_cascade3_spec_from_config(config: Any) -> HybridArchitectureSpec:
    """Build a fully populated `HybridArchitectureSpec` for a `NemotronH` / Cascade 3 config."""
    roles = resolve_cascade3_layer_roles(config)
    head_dim = int(_cfg_get(config, "head_dim", 128))
    kv_heads = int(_cfg_get(config, "num_key_value_heads", 2))
    raw_prf = _cfg_get(config, "partial_rotary_factor")
    raw_rope_dim = _cfg_get(config, "rope_dim")
    if raw_rope_dim is not None:
        rope_dim = int(raw_rope_dim)
        prf = float(rope_dim) / float(head_dim) if head_dim > 0 else None
    elif raw_prf is not None:
        prf = float(raw_prf)
        rope_dim = int(round(head_dim * prf))
    else:
        # Cascade 3 / NemotronH attention is pure NoPE unless rope_dim or partial_rotary_factor is set.
        rope_dim = 0
        prf = 0.0
    return HybridArchitectureSpec(
        family="cascade3",
        model_types=("nemotron_h", "nemotron_h_moe"),
        num_hidden_layers=int(roles["num_hidden_layers"]),
        attention_layer_indices=tuple(roles["attention"]),
        recurrent_layer_indices=tuple(roles["mamba"]),
        recurrent_kind="mamba2",
        kv_heads=kv_heads,
        head_dim=head_dim,
        partial_rotary_factor=prf,
        rope_dim=rope_dim,
    )


def _read_cache_slot(
    cache: Any,
    attr_names: Sequence[str],
    layer_idx: int,
    *,
    state_idx: int = 0,
) -> Optional[torch.Tensor]:
    """Read a layer state tensor from HF legacy list/dict caches, `transformers 5.13`
    `cache.layers[i].<attr>` tensors, OR `transformers >= 5.24` `cache.layers[i].<attr>`
    `dict[state_idx, Tensor]` mappings (keyed by `state_idx=0`)."""
    def _unwrap(val: Any) -> Optional[torch.Tensor]:
        if isinstance(val, torch.Tensor):
            return val
        if isinstance(val, Mapping):
            if state_idx in val and isinstance(val[state_idx], torch.Tensor):
                return val[state_idx]
            if len(val) == 1:
                only = next(iter(val.values()))
                if isinstance(only, torch.Tensor):
                    return only
        return None

    for attr in attr_names:
        container = getattr(cache, attr, None)
        if isinstance(container, Mapping) and layer_idx in container:
            t = _unwrap(container[layer_idx])
            if t is not None:
                return t
        elif isinstance(container, (list, tuple)) and layer_idx < len(container):
            t = _unwrap(container[layer_idx])
            if t is not None:
                return t
    cache_layers = getattr(cache, "layers", None)
    if cache_layers is not None and layer_idx < len(cache_layers):
        cl = cache_layers[layer_idx]
        for attr in attr_names:
            t = _unwrap(getattr(cl, attr, None))
            if t is not None:
                return t
    return None


def _write_cache_slot(
    cache: Any,
    attr_names: Sequence[str],
    layer_idx: int,
    tensor: torch.Tensor,
    *,
    state_idx: int = 0,
) -> bool:
    """Write a layer state tensor into HF list/dict caches, `transformers 5.13`
    `cache.layers[i].<attr>` tensor slots, OR `transformers >= 5.24`
    `cache.layers[i].<attr>[state_idx]` dict slots."""
    for attr in attr_names:
        container = getattr(cache, attr, None)
        if isinstance(container, dict):
            container[layer_idx] = tensor
            return True
        if isinstance(container, list):
            while len(container) <= layer_idx:
                container.append(None)
            container[layer_idx] = tensor
            return True
    cache_layers = getattr(cache, "layers", None)
    if cache_layers is not None and layer_idx < len(cache_layers):
        cl = cache_layers[layer_idx]
        for attr in attr_names:
            if hasattr(cl, attr):
                cur = getattr(cl, attr, None)
                if isinstance(cur, dict):
                    cur[state_idx] = tensor
                else:
                    setattr(cl, attr, tensor)
                return True
    return False


def capture_nemotron_h_cache_snapshot(
    cache: Any,
    *,
    spec: HybridArchitectureSpec,
    n_pos: int,
    clone_tensors: bool = False,
) -> "HybridStateSnapshot":
    """Capture a `HybridStateSnapshot` (`family='cascade3'`) from a `NemotronH` hybrid dynamic cache.

    Supports both HF `HybridMambaAttentionDynamicCache` (`key_cache`/`value_cache`/
    `ssm_states`/`conv_states`) and `transformers 5.x` `cache.layers[i]` containers.
    When `clone_tensors=False` (default for Pass 2 VJP replay), preserves live autograd links.
    Fails closed if any expected Attention KV or Mamba-2 SSM/conv state is missing.
    """
    if spec.family != "cascade3":
        raise ValueError(f"capture_nemotron_h_cache_snapshot requires cascade3 spec, got {spec.family!r}")
    if isinstance(n_pos, bool) or not isinstance(n_pos, int) or n_pos < 1:
        raise ValueError(f"n_pos must be an int >= 1, got {n_pos!r}")

    def _maybe_clone(t: torch.Tensor) -> torch.Tensor:
        return t.clone() if clone_tensors else t

    attn_kv: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}
    for li in spec.attention_layer_indices:
        k = _read_cache_slot(cache, ("key_cache", "keys"), li)
        v = _read_cache_slot(cache, ("value_cache", "values"), li)
        if k is None or v is None:
            raise RuntimeError(
                f"NemotronH cache missing attention KV state on layer {li} (k={k is not None}, v={v is not None})"
            )
        attn_kv[int(li)] = (_maybe_clone(k), _maybe_clone(v))

    recurrent_states: Dict[int, torch.Tensor] = {}
    conv_states: Dict[ConvStateKey, torch.Tensor] = {}
    mamba_indices: Sequence[int] = spec.recurrent_layer_indices
    if not mamba_indices:
        # Discover populated Mamba-2 slots when using static default spec without pattern indices.
        discovered = []
        for li in range(int(spec.num_hidden_layers)):
            if li in attn_kv:
                continue
            if _read_cache_slot(cache, ("ssm_states", "recurrent_states", "recurrent_state"), li) is not None:
                discovered.append(li)
        mamba_indices = tuple(discovered)

    for li in mamba_indices:
        ssm = _read_cache_slot(cache, ("ssm_states", "recurrent_states", "recurrent_state"), li)
        conv = _read_cache_slot(cache, ("conv_states", "conv_state"), li)
        if ssm is None or conv is None:
            raise RuntimeError(
                f"NemotronH cache missing Mamba-2 state on layer {li} (ssm={ssm is not None}, conv={conv is not None})"
            )
        recurrent_states[int(li)] = _maybe_clone(ssm)
        conv_states[int(li)] = _maybe_clone(conv)

    snap = HybridStateSnapshot(
        family="cascade3",
        n_pos=int(n_pos),
        attn_kv=attn_kv,
        recurrent_states=recurrent_states,
        conv_states=conv_states,
    )
    snap.validate_against_spec(spec, strict_layer_roles=bool(spec.recurrent_layer_indices))
    return snap


def _is_dict_linear_attention_layer(cl: Any) -> bool:
    """Detect `transformers >= 5.24` `LinearAttentionLayer` whose state slots are `dict[state_idx, ...]`."""
    return (
        isinstance(getattr(cl, "conv_states", None), dict)
        or isinstance(getattr(cl, "recurrent_states", None), dict)
        or isinstance(getattr(cl, "is_conv_states_initialized", None), dict)
        or isinstance(getattr(cl, "is_recurrent_states_initialized", None), dict)
    )


def _oop_mamba2_selective_state_step(
    state: torch.Tensor,
    hidden_states: torch.Tensor,
    dt: torch.Tensor,
    A: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    D: Optional[torch.Tensor] = None,
    z: Optional[torch.Tensor] = None,
    dt_bias: Optional[torch.Tensor] = None,
    dt_softplus: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Pure out-of-place single-token Mamba-2 selective state update matching
    `transformers.models.nemotron_h.modeling_nemotron_h.mamba2_selective_state_update`
    without in-place `state.copy_(ssm_states)` (fixing `P1-1`/`P1-03` 1-token VJP crash)."""
    batch_size, num_heads, head_dim = hidden_states.shape
    num_groups = int(B.shape[1])
    state_size = int(B.shape[-1])

    if dt_bias is not None:
        dt = dt + dt_bias.to(dt.dtype)
    if dt_softplus:
        dt = torch.nn.functional.softplus(dt)
    dt = dt[..., None]

    dA = torch.exp(dt.float() * A.float()).to(device=state.device)

    B_exp = B.reshape(batch_size, num_groups, 1, state_size)
    B_exp = B_exp.expand(batch_size, num_groups, num_heads // num_groups, state_size).contiguous()
    B_exp = B_exp.reshape(batch_size, num_heads, 1, state_size)
    dB = dt * B_exp
    dBx = (dB * hidden_states[..., None]).to(device=state.device)

    # Pure out-of-place state transition (ZERO in-place `.copy_()`!)
    ssm_states = state * dA + dBx
    next_state = ssm_states.to(state.dtype)

    C_exp = C.reshape(batch_size, num_groups, 1, state_size)
    C_exp = C_exp.expand(batch_size, num_groups, num_heads // num_groups, state_size).contiguous()
    C_exp = C_exp.reshape(batch_size, num_heads, state_size)

    ssm_cast = ssm_states.to(device=C_exp.device, dtype=C_exp.dtype)
    ssm_reshaped = ssm_cast.view(batch_size * num_heads, head_dim, state_size)
    C_reshaped = C_exp.view(batch_size * num_heads, state_size, 1)
    out = torch.bmm(ssm_reshaped, C_reshaped).view(batch_size, num_heads, head_dim)

    if D is not None:
        out = (out + hidden_states * D).to(out.dtype)
    if z is not None:
        out = out * torch.nn.functional.silu(z)
    return out.to(hidden_states.dtype), next_state


def ensure_nemotron_h_autograd_safe_mamba_scan() -> bool:
    """Idempotently wrap `modeling_nemotron_h.mamba2_scan_forward` so Mindfall autograd-safe
    caches execute single-token (`seq_len == 1`) and `record_past` sequential Mamba-2 updates
    purely out-of-place without mutating saved state tensors via `state.copy_()` (`P1-03`)."""
    try:
        import transformers.models.nemotron_h.modeling_nemotron_h as _nh_mod
    except Exception:
        return False
    orig_scan = getattr(_nh_mod, "mamba2_scan_forward", None)
    if orig_scan is None:
        return False
    if getattr(orig_scan, "_mindfall_autograd_safe_scan", False):
        return True

    @functools.wraps(orig_scan)
    def _autograd_safe_mamba2_scan_forward(
        module: nn.Module,
        hidden_states: torch.Tensor,
        B: torch.Tensor,
        C: torch.Tensor,
        dt: torch.Tensor,
        cache: Any,
        **kwargs: Any,
    ) -> torch.Tensor:
        if not (
            torch.is_grad_enabled()
            and cache is not None
            and getattr(cache, "_mindfall_autograd_safe_cache", False)
        ):
            return orig_scan(module, hidden_states, B, C, dt, cache, **kwargs)

        batch_size, seq_len, _ = hidden_states.shape
        recurrent_state = cache.get_recurrent_state(module.layer_idx, state_idx=0)
        A = -torch.exp(module.A_log.float())

        # Out-of-place 1-token recurrent path (avoids mamba2_selective_state_update in-place copy_!)
        if recurrent_state is not None and seq_len == 1:
            hs_step = hidden_states.view(batch_size, module.num_heads, module.head_dim)
            dt_step = dt.transpose(1, 2).expand(-1, -1, module.head_dim)
            A_step = A[:, None, None].expand(-1, module.head_dim, module.ssm_state_size)
            B_step = B.view(batch_size, module.n_groups, module.ssm_state_size)
            C_step = C.view(batch_size, module.n_groups, module.ssm_state_size)
            D_step = module.D[:, None].expand(-1, module.head_dim)
            dt_bias_step = module.dt_bias[:, None].expand(-1, module.head_dim)
            scan_out, next_state = _oop_mamba2_selective_state_step(
                recurrent_state,
                hs_step,
                dt_step,
                A_step,
                B_step,
                C_step,
                D_step,
                z=None,
                dt_bias=dt_bias_step,
                dt_softplus=True,
            )
            cache.update_recurrent_state(next_state, module.layer_idx)
            return scan_out.view(batch_size, 1, -1)

        # Out-of-place sequential tail when `record_past=True` keeps intermediate recurrent states
        num_inter = (
            int(cache.get_recurrent_states_to_keep(module.layer_idx))
            if hasattr(cache, "get_recurrent_states_to_keep")
            else 0
        )
        num_inter = min(num_inter, seq_len)
        if num_inter <= 0:
            return orig_scan(module, hidden_states, B, C, dt, cache, **kwargs)

        eff_len = seq_len - num_inter
        chunked_hs, seq_hs = torch.tensor_split(hidden_states, [eff_len], dim=1)
        chunked_dt, seq_dt = torch.tensor_split(dt, [eff_len], dim=1)
        chunked_B, seq_B = torch.tensor_split(B, [eff_len], dim=1)
        chunked_C, seq_C = torch.tensor_split(C, [eff_len], dim=1)

        all_outputs: List[torch.Tensor] = []
        last_scan_state = recurrent_state
        if eff_len > 0:
            scan_out_c, last_scan_state = _nh_mod.mamba2_chunk_scan(
                chunked_hs.view(batch_size, eff_len, module.num_heads, module.head_dim),
                chunked_dt,
                A,
                chunked_B.view(batch_size, eff_len, module.n_groups, module.ssm_state_size),
                chunked_C.view(batch_size, eff_len, module.n_groups, module.ssm_state_size),
                chunk_size=module.chunk_size,
                D=module.D,
                z=None,
                return_final_states=True,
                dt_bias=module.dt_bias,
                dt_softplus=True,
                initial_states=recurrent_state,
                dt_limit=module.time_step_limit,
                **kwargs,
            )
            all_outputs.append(scan_out_c.reshape(batch_size, eff_len, module.intermediate_size))

        inter_states: List[torch.Tensor] = []
        cur_state = (
            last_scan_state
            if last_scan_state is not None
            else A.new_zeros(batch_size, module.num_heads, module.head_dim, module.ssm_state_size)
        )
        if eff_len > 0:
            inter_states.append(cur_state)
        A_exp = A[:, None, None].expand(-1, module.head_dim, module.ssm_state_size)
        D_exp = module.D[:, None].expand(-1, module.head_dim)
        dt_bias_exp = module.dt_bias[:, None].expand(-1, module.head_dim)
        for i in range(num_inter):
            local_out, cur_state = _oop_mamba2_selective_state_step(
                cur_state,
                seq_hs[:, i].view(batch_size, module.num_heads, module.head_dim),
                seq_dt[:, i : i + 1].transpose(1, 2).expand(-1, -1, module.head_dim),
                A_exp,
                seq_B[:, i].view(batch_size, module.n_groups, module.ssm_state_size),
                seq_C[:, i].view(batch_size, module.n_groups, module.ssm_state_size),
                D_exp,
                z=None,
                dt_bias=dt_bias_exp,
                dt_softplus=True,
            )
            all_outputs.append(local_out.view(batch_size, 1, -1))
            inter_states.append(cur_state)

        out_cat = torch.cat(all_outputs, dim=1)
        cache.update_recurrent_state(inter_states, module.layer_idx)
        return out_cat

    setattr(_autograd_safe_mamba2_scan_forward, "_mindfall_autograd_safe_scan", True)
    _nh_mod.mamba2_scan_forward = _autograd_safe_mamba2_scan_forward
    return True


def make_nemotron_h_autograd_safe_cache(cache: Any) -> Any:
    """Bind out-of-place `update_conv_state`/`update_recurrent_state` on `transformers 5.x`
    `LinearAttentionLayer` entries inside `cache.layers` so restored grad-requiring leaves
    and Pass 2 live captures never hit `RuntimeError: a leaf Variable that requires grad
    is being used in an in-place operation` from `.copy_()`.

    Supports BOTH:
    - `transformers 5.13` (`conv_states`/`recurrent_states` as direct `Tensor` attributes,
      returning the updated rolling `k_sz`-width `conv_states`), AND
    - `transformers >= 5.24` (`conv_states`/`recurrent_states`/`is_*_initialized`/
      `has_previous_state`/`conv_kernel_size` as `dict[state_idx, ...]` keyed by `state_idx=0`,
      updating `cumulative_length_linear` out-of-place, storing trailing `k_sz` window unless
      `record_past=True`, and returning `full_conv_states` without truncating).
    """
    cache_layers = getattr(cache, "layers", None)
    if cache_layers is None:
        return cache

    setattr(cache, "_mindfall_autograd_safe_cache", True)
    ensure_nemotron_h_autograd_safe_mamba_scan()

    # P1-03 (`transformers >= 5.24`): Single-token continuation (`seq_len == 1`) in BOTH
    # `modeling_nemotron_h.py:161` and `modeling_qwen4_moe.py:219` checks
    # `if conv_state is not None and seq_len == 1 and not cache.is_recording_past(layer_idx):`
    # and calls in-place `causal_conv1d_update` (`conv_state.copy_(...)`), which crashes on
    # grad-requiring leaf tensors. Returning True from `cache.is_recording_past(layer_idx)`
    # whenever that layer has a grad-requiring conv state routes single-token decode cleanly
    # through our out-of-place `cache.update_conv_state(...)` + `causal_conv1d_fn(...)`
    # without altering `layer.record_past` or `get_recurrent_states_to_keep`.
    if hasattr(cache, "is_recording_past") and not getattr(cache, "_mindfall_oop_rec_past_bound", False):
        _orig_is_recording_past = cache.is_recording_past

        def _oop_is_recording_past(layer_idx: int) -> bool:
            if bool(_orig_is_recording_past(layer_idx)):
                return True
            layers_ref = getattr(cache, "layers", None)
            if layers_ref is not None and 0 <= int(layer_idx) < len(layers_ref):
                cl_ref = layers_ref[int(layer_idx)]
                cs_ref = getattr(cl_ref, "conv_states", None)
                if isinstance(cs_ref, dict):
                    for t_cs in cs_ref.values():
                        if isinstance(t_cs, torch.Tensor) and t_cs.requires_grad:
                            return True
                elif isinstance(cs_ref, torch.Tensor) and cs_ref.requires_grad:
                    return True
            return False

        cache.is_recording_past = _oop_is_recording_past
        setattr(cache, "_mindfall_oop_rec_past_bound", True)

    for cl in cache_layers:
        if hasattr(cl, "update_conv_state") and not getattr(cl, "_mindfall_oop_conv_bound", False):

            def _make_oop_conv(_cl: Any):
                def _oop_update_conv_state(
                    conv_states: torch.Tensor,
                    state_idx: int = 0,
                    conv_kernel_size: Optional[int] = None,
                    **_kwargs: Any,
                ) -> torch.Tensor:
                    if _is_dict_linear_attention_layer(_cl):
                        s_idx = int(state_idx)
                        init_map = getattr(_cl, "is_conv_states_initialized", None)
                        is_init = (
                            bool(init_map.get(s_idx, False))
                            if isinstance(init_map, dict)
                            else bool(init_map)
                        )
                        if not is_init:
                            _cl.dtype = conv_states.dtype
                            _cl.device = conv_states.device
                            _cl.batch_size = int(conv_states.shape[0])
                            k_init = int(
                                conv_kernel_size
                                if conv_kernel_size is not None
                                else conv_states.shape[-1]
                            )
                            ksz_attr = getattr(_cl, "conv_kernel_size", None)
                            if isinstance(ksz_attr, dict):
                                ksz_attr[s_idx] = k_init
                            else:
                                _cl.conv_kernel_size = k_init
                            if isinstance(init_map, dict):
                                init_map[s_idx] = True
                            else:
                                _cl.is_conv_states_initialized = True
                        elif conv_kernel_size is not None:
                            # P1-04: Always preserve true conv kernel width passed by the
                            # model layer rather than letting extended recorded history width
                            # overwrite conv_kernel_size.
                            ksz_attr = getattr(_cl, "conv_kernel_size", None)
                            if isinstance(ksz_attr, dict):
                                ksz_attr[s_idx] = int(conv_kernel_size)
                            else:
                                _cl.conv_kernel_size = int(conv_kernel_size)

                        if s_idx == 0 and hasattr(_cl, "cumulative_length_linear"):
                            cum = getattr(_cl, "cumulative_length_linear")
                            if isinstance(cum, torch.Tensor):
                                _cl.cumulative_length_linear = cum + int(conv_states.shape[-1])
                            elif isinstance(cum, int):
                                _cl.cumulative_length_linear = cum + int(conv_states.shape[-1])

                        prev_map = getattr(_cl, "has_previous_state", None)
                        has_prev = (
                            bool(prev_map.get(s_idx, False))
                            if isinstance(prev_map, dict)
                            else (bool(prev_map) if not callable(prev_map) else False)
                        )
                        ksz_attr = getattr(_cl, "conv_kernel_size", None)
                        if isinstance(ksz_attr, dict):
                            raw_k = ksz_attr.get(s_idx)
                            k_sz = int(
                                conv_kernel_size
                                if conv_kernel_size is not None
                                else (raw_k if raw_k is not None else conv_states.shape[-1])
                            )
                        else:
                            k_sz = int(
                                conv_kernel_size
                                if conv_kernel_size is not None
                                else (ksz_attr if ksz_attr is not None else conv_states.shape[-1])
                            )
                        record_past = bool(getattr(_cl, "record_past", False))

                        if not has_prev:
                            full_conv_states = conv_states
                            if isinstance(prev_map, dict):
                                prev_map[s_idx] = True
                            elif not callable(prev_map):
                                _cl.has_previous_state = True
                            if not record_past and int(full_conv_states.shape[-1]) < k_sz:
                                pad_len = k_sz - int(full_conv_states.shape[-1])
                                full_conv_states = torch.nn.functional.pad(
                                    full_conv_states, (pad_len, 0), value=0
                                )
                        else:
                            prev_t = _cl.conv_states[s_idx]
                            full_conv_states = torch.cat([prev_t, conv_states], dim=-1)

                        if not record_past:
                            _cl.conv_states[s_idx] = full_conv_states[..., -k_sz:]
                        else:
                            _cl.conv_states[s_idx] = full_conv_states
                        return full_conv_states

                    # transformers 5.13 direct-Tensor LinearAttentionLayer path:
                    if not getattr(_cl, "is_conv_states_initialized", False):
                        _cl.dtype = conv_states.dtype
                        _cl.device = conv_states.device
                        _cl.batch_size = int(conv_states.shape[0])
                        _cl.conv_kernel_size = int(
                            conv_kernel_size if conv_kernel_size is not None else conv_states.shape[-1]
                        )
                        _cl.is_conv_states_initialized = True
                    if not getattr(_cl, "has_previous_state", False):
                        _cl.conv_states = conv_states
                        _cl.has_previous_state = True
                    else:
                        num_new = int(conv_states.shape[-1])
                        k_sz = int(getattr(_cl, "conv_kernel_size", conv_states.shape[-1]))
                        if num_new >= k_sz:
                            _cl.conv_states = conv_states[..., -k_sz:]
                        else:
                            _cl.conv_states = torch.cat(
                                [_cl.conv_states[..., num_new:], conv_states], dim=-1
                            )
                    return _cl.conv_states

                return _oop_update_conv_state

            cl.update_conv_state = _make_oop_conv(cl)
            setattr(cl, "_mindfall_oop_conv_bound", True)

        if hasattr(cl, "update_recurrent_state") and not getattr(
            cl, "_mindfall_oop_rec_bound", False
        ):

            def _make_oop_rec(_cl: Any):
                def _oop_update_recurrent_state(
                    recurrent_states: Union[torch.Tensor, Sequence[torch.Tensor]],
                    state_idx: int = 0,
                    **_kwargs: Any,
                ) -> torch.Tensor:
                    # P1-04 (`transformers >= 5.24`): `update_recurrent_state` may receive
                    # either a single Tensor or a list `[s_{t-k}, ..., s_t]` when
                    # `record_past=True` (for speculative/rollback `crop(-k)`). Split
                    # `(history, last_state)` faithfully and maintain `recurrent_states_history`.
                    if isinstance(recurrent_states, torch.Tensor):
                        step_history: List[torch.Tensor] = []
                        last_state = recurrent_states
                    else:
                        seq_states = list(recurrent_states)
                        if not seq_states:
                            raise ValueError("update_recurrent_state received empty state list")
                        step_history = seq_states[:-1]
                        last_state = seq_states[-1]

                    if _is_dict_linear_attention_layer(_cl):
                        s_idx = int(state_idx)
                        init_map = getattr(_cl, "is_recurrent_states_initialized", None)
                        was_init = (
                            bool(init_map.get(s_idx, False))
                            if isinstance(init_map, dict)
                            else bool(init_map)
                        )
                        if not was_init:
                            _cl.dtype = last_state.dtype
                            _cl.device = last_state.device
                            if isinstance(init_map, dict):
                                init_map[s_idx] = True
                            else:
                                _cl.is_recurrent_states_initialized = True
                            prev_state = torch.zeros_like(last_state)
                        else:
                            prev_state = _cl.recurrent_states.get(s_idx)
                            if prev_state is None:
                                prev_state = torch.zeros_like(last_state)

                        if bool(getattr(_cl, "record_past", False)):
                            hist_map = getattr(_cl, "recurrent_states_history", None)
                            if not isinstance(hist_map, dict):
                                n_st = int(getattr(_cl, "number_of_states", max(1, s_idx + 1)))
                                hist_map = {i: [] for i in range(n_st)}
                                _cl.recurrent_states_history = hist_map
                            if s_idx not in hist_map:
                                hist_map[s_idx] = []
                            hist_map[s_idx].extend([prev_state.clone()] + step_history)

                        _cl.recurrent_states[s_idx] = last_state
                        return _cl.recurrent_states[s_idx]

                    # transformers 5.13 direct-Tensor LinearAttentionLayer path:
                    if not getattr(_cl, "is_recurrent_states_initialized", False):
                        _cl.dtype = last_state.dtype
                        _cl.device = last_state.device
                        _cl.is_recurrent_states_initialized = True
                    _cl.recurrent_states = last_state
                    return _cl.recurrent_states

                return _oop_update_recurrent_state

            cl.update_recurrent_state = _make_oop_rec(cl)
            setattr(cl, "_mindfall_oop_rec_bound", True)
    return cache


make_hybrid_autograd_safe_cache = make_nemotron_h_autograd_safe_cache


def restore_nemotron_h_cache_from_snapshot(
    snapshot: "HybridStateSnapshot",
    cache: Any,
    *,
    spec: Optional[HybridArchitectureSpec] = None,
    preserve_autograd: bool = True,
    conv_kernel_size: Optional[int] = None,
) -> Any:
    """Restore a `cascade3` `HybridStateSnapshot` into a `NemotronH` hybrid dynamic cache.

    Supports both legacy `key_cache`/`value_cache`/`ssm_states`/`conv_states` caches AND
    real `transformers 5.x` `DynamicCache(config=NemotronHConfig)` (`DynamicLayer` +
    `LinearAttentionLayer`). Initializes all per-layer `is_initialized` /
    `is_conv_states_initialized` / `is_recurrent_states_initialized` / `has_previous_state`
    flags without clobbering `DynamicCache.has_previous_state()` methods, and when
    `preserve_autograd=True` binds out-of-place `LinearAttentionLayer` updates so restored
    Pass 1 leaf tensors (`requires_grad=True`) never crash on `.copy_()`.
    """
    if snapshot.family != "cascade3":
        raise ValueError(
            f"restore_nemotron_h_cache_from_snapshot requires family='cascade3', got {snapshot.family!r}"
        )
    if spec is not None:
        snapshot.validate_against_spec(spec, strict_layer_roles=bool(spec.recurrent_layer_indices))

    def _prep(t: torch.Tensor) -> torch.Tensor:
        return t if preserve_autograd else t.detach().clone()

    cache_layers = getattr(cache, "layers", None)

    for li, (k, v) in sorted(snapshot.attn_kv.items()):
        k_p = _prep(k)
        v_p = _prep(v)
        ok_k = _write_cache_slot(cache, ("key_cache", "keys"), li, k_p)
        ok_v = _write_cache_slot(cache, ("value_cache", "values"), li, v_p)
        if not (ok_k and ok_v):
            raise RuntimeError(f"Failed to restore NemotronH attention KV state into cache layer {li}")
        if cache_layers is not None and li < len(cache_layers):
            cl = cache_layers[li]
            if hasattr(cl, "is_initialized"):
                cl.dtype = k_p.dtype
                cl.device = k_p.device
                cl.is_initialized = True

    for li, ssm in sorted(snapshot.recurrent_states.items()):
        ssm_p = _prep(ssm)
        if not _write_cache_slot(
            cache, ("ssm_states", "recurrent_states", "recurrent_state"), li, ssm_p
        ):
            raise RuntimeError(f"Failed to restore NemotronH Mamba-2 SSM state into cache layer {li}")
        if cache_layers is not None and li < len(cache_layers):
            cl = cache_layers[li]
            if hasattr(cl, "is_recurrent_states_initialized"):
                cl.dtype = ssm_p.dtype
                cl.device = ssm_p.device
                cur_ri = getattr(cl, "is_recurrent_states_initialized")
                if isinstance(cur_ri, dict):
                    cur_ri[0] = True
                else:
                    cl.is_recurrent_states_initialized = True

    for ck, conv in sorted(snapshot.conv_states.items(), key=lambda kv: _conv_state_sort_key(kv[0])):
        li = int(ck[0]) if isinstance(ck, tuple) else int(ck)
        conv_p = _prep(conv)
        if not _write_cache_slot(cache, ("conv_states", "conv_state"), li, conv_p):
            raise RuntimeError(f"Failed to restore NemotronH Mamba-2 conv state into cache layer {li}")
        if cache_layers is not None and li < len(cache_layers):
            cl = cache_layers[li]
            if hasattr(cl, "is_conv_states_initialized"):
                cl.dtype = conv_p.dtype
                cl.device = conv_p.device
                cl.batch_size = int(conv_p.shape[0])
                cur_ksz = getattr(cl, "conv_kernel_size", None)
                if isinstance(cur_ksz, dict):
                    existing_k = cur_ksz.get(0)
                    resolved_k = (
                        int(conv_kernel_size)
                        if conv_kernel_size is not None
                        else (int(existing_k) if existing_k is not None and int(existing_k) > 0 else int(conv_p.shape[-1]))
                    )
                    cur_ksz[0] = resolved_k
                else:
                    resolved_k = (
                        int(conv_kernel_size)
                        if conv_kernel_size is not None
                        else (int(cur_ksz) if cur_ksz is not None and int(cur_ksz) > 0 else int(conv_p.shape[-1]))
                    )
                    cl.conv_kernel_size = resolved_k
                cur_ci = getattr(cl, "is_conv_states_initialized")
                if isinstance(cur_ci, dict):
                    cur_ci[0] = True
                else:
                    cl.is_conv_states_initialized = True
            if hasattr(cl, "has_previous_state") and not callable(
                getattr(cl, "has_previous_state", None)
            ):
                cur_hp = getattr(cl, "has_previous_state")
                if isinstance(cur_hp, dict):
                    cur_hp[0] = True
                else:
                    cl.has_previous_state = True
            if hasattr(cl, "cumulative_length_linear"):
                cur_cum = getattr(cl, "cumulative_length_linear")
                if isinstance(cur_cum, torch.Tensor):
                    cl.cumulative_length_linear = torch.tensor(
                        int(snapshot.n_pos), dtype=cur_cum.dtype, device=cur_cum.device
                    )
                elif isinstance(cur_cum, int):
                    cl.cumulative_length_linear = int(snapshot.n_pos)

    if preserve_autograd:
        make_nemotron_h_autograd_safe_cache(cache)

    # Only set boolean `cache.has_previous_state = True` on legacy caches; NEVER overwrite
    # `transformers 5.x` `DynamicCache.has_previous_state(self, layer_idx)` method!
    if hasattr(cache, "has_previous_state") and not callable(
        getattr(cache, "has_previous_state", None)
    ):
        setattr(cache, "has_previous_state", True)
    if hasattr(cache, "_seen_tokens"):
        setattr(cache, "_seen_tokens", int(snapshot.n_pos))
    return cache


def resolve_qwen4_ple_layer_indices(
    config: Any,
    *,
    layers: Optional[Sequence[nn.Module]] = None,
) -> Tuple[int, ...]:
    """Reconcile Qwen4 1-indexed `config.ple_layer_ids` to 0-indexed runtime decoder layer indices.

    HF `Qwen/Qwen4-35B-A3B` stores `ple_layer_ids=[2]` (1-indexed) on `config.text_config`
    (or top-level `config`), while the actual module lives at 0-indexed `layers[1].ple`
    (non-PLE layers set `self.ple = None`, so we check `getattr(layer, "ple", None) is not None`).
    If `layers` is supplied, verifies every resolved layer owns a non-None `.ple` submodule.
    """
    text_cfg = (
        config.get("text_config")
        if isinstance(config, Mapping)
        else getattr(config, "text_config", None)
    )
    raw_ids = (
        config.get("ple_layer_ids")
        if isinstance(config, Mapping)
        else getattr(config, "ple_layer_ids", None)
    )
    if raw_ids is None and text_cfg is not None:
        raw_ids = (
            text_cfg.get("ple_layer_ids")
            if isinstance(text_cfg, Mapping)
            else getattr(text_cfg, "ple_layer_ids", None)
        )
    if not raw_ids:
        return ()
    if layers is not None:
        n_layers = len(layers)
    else:
        cfg_n = (
            config.get("num_hidden_layers")
            if isinstance(config, Mapping)
            else getattr(config, "num_hidden_layers", None)
        )
        if cfg_n is None and text_cfg is not None:
            cfg_n = (
                text_cfg.get("num_hidden_layers")
                if isinstance(text_cfg, Mapping)
                else getattr(text_cfg, "num_hidden_layers", None)
            )
        n_layers = int(cfg_n or 0)
    resolved: List[int] = []
    for raw in raw_ids:
        if isinstance(raw, bool) or not isinstance(raw, int):
            raise ValueError(f"ple_layer_ids entries must be strict ints >= 1, got {raw!r}")
        idx_1based = raw
        if idx_1based <= 0:
            raise ValueError(f"ple_layer_ids entries must be >= 1 (1-indexed), got {raw!r}")
        idx_0based = idx_1based - 1
        if n_layers > 0 and idx_0based >= n_layers:
            raise ValueError(
                f"ple_layer_id {idx_1based} -> 0-based {idx_0based} out of range for num_hidden_layers={n_layers}"
            )
        if layers is not None and getattr(layers[idx_0based], "ple", None) is None:
            # Guard against future HF configs switching ple_layer_ids to 0-indexed: fail closed
            # rather than silently targeting the wrong layer.
            if idx_1based < len(layers) and getattr(layers[idx_1based], "ple", None) is not None:
                raise ValueError(
                    f"PLE indexing mismatch: config ple_layer_ids={list(raw_ids)} has .ple at "
                    f"layers[{idx_1based}] instead of expected 0-based layers[{idx_0based}]"
                )
            raise ValueError(
                f"Resolved PLE layer layers[{idx_0based}] (from 1-indexed {idx_1based}) has no .ple module"
            )
        resolved.append(idx_0based)
    return tuple(resolved)


def offload_qwen4_ple_embedding_to_cpu(
    model: nn.Module,
    *,
    ple_layer_idx: int = 1,
    freeze: bool = True,
    ple_tok_hist_state_idx: int = 2,
) -> Tuple[nn.Module, Any]:
    """Keep Qwen4's ~41 GB `layers.<ple_layer_idx>.ple.ple_embedding` on CPU RAM via forward hooks.

    Moves the PLE embedding module to `cpu`, freezes its parameters by default (`freeze=True`)
    so CPU-resident weights never accidentally mix into a GPU optimizer step, attaches a
    pre-hook that moves `input_ids` AND any `DynamicCache` `state_idx=2` (`token_history`) slot
    to CPU before `torch.cat([previous_context, input_ids])`, and attaches a post-hook that
    returns the gathered activation to the caller's original GPU device (using a reentrant stack
    and non-CPU fallback to `ple_mod`'s own GPU parameter device). Returns `(ple_embedding, remove_fn)`.
    """
    layers = _find_hybrid_decoder_layers(model)
    if ple_layer_idx < 0 or ple_layer_idx >= len(layers):
        raise ValueError(f"ple_layer_idx={ple_layer_idx} out of range for {len(layers)} layers")
    ple_mod = getattr(layers[ple_layer_idx], "ple", None)
    if ple_mod is None:
        raise ValueError(f"layers[{ple_layer_idx}] has no .ple submodule")
    ple_emb = getattr(ple_mod, "ple_embedding", None)
    if ple_emb is None:
        raise ValueError(f"layers[{ple_layer_idx}].ple has no .ple_embedding submodule")

    ple_emb.to("cpu")
    if freeze:
        for p in ple_emb.parameters():
            p.requires_grad_(False)
    caller_device_stack: List[Optional[torch.device]] = []

    def _move_tensors(obj: Any, dev: torch.device) -> Any:
        if isinstance(obj, torch.Tensor):
            return obj.to(device=dev, non_blocking=(dev.type == "cuda"))
        if isinstance(obj, tuple):
            return tuple(_move_tensors(x, dev) for x in obj)
        if isinstance(obj, list):
            return [_move_tensors(x, dev) for x in obj]
        if isinstance(obj, dict):
            return {k: _move_tensors(v, dev) for k, v in obj.items()}
        return obj

    def _first_non_cpu_device(obj: Any) -> Optional[torch.device]:
        if isinstance(obj, torch.Tensor):
            return obj.device if obj.device.type != "cpu" else None
        if isinstance(obj, (tuple, list)):
            for x in obj:
                d = _first_non_cpu_device(x)
                if d is not None:
                    return d
        if isinstance(obj, dict):
            for v in obj.values():
                d = _first_non_cpu_device(v)
                if d is not None:
                    return d
        return None

    def _ple_host_device() -> Optional[torch.device]:
        emb_ids = {id(p) for p in ple_emb.parameters()}
        for p in ple_mod.parameters():
            if id(p) not in emb_ids and p.device.type != "cpu":
                return p.device
        for p in layers[ple_layer_idx].parameters():
            if id(p) not in emb_ids and p.device.type != "cpu":
                return p.device
        return None

    def _ensure_cache_tok_hist_on_cpu(obj: Any) -> None:
        """Keep Qwen4 `DynamicCache` `state_idx=2` (`token_history`) on CPU so Turn-2
        `torch.cat([previous_context, input_ids])` inside `Qwen4MoeTextNGramEmbedding.forward`
        never hits a CPU/CUDA device mismatch (#556)."""
        if obj is None or isinstance(obj, (torch.Tensor, int, float, str, bool)):
            return
        if isinstance(obj, (tuple, list)):
            for item in obj:
                _ensure_cache_tok_hist_on_cpu(item)
            return
        if isinstance(obj, dict):
            for v in obj.values():
                _ensure_cache_tok_hist_on_cpu(v)
            return
        get_cs = getattr(obj, "get_conv_state", None)
        if callable(get_cs):
            try:
                prev_ctx = get_cs(ple_layer_idx, state_idx=ple_tok_hist_state_idx)
            except TypeError:
                try:
                    prev_ctx = get_cs(ple_layer_idx, ple_tok_hist_state_idx)
                except Exception:
                    prev_ctx = None
            except Exception:
                prev_ctx = None
            if isinstance(prev_ctx, torch.Tensor) and prev_ctx.device.type != "cpu":
                prev_cpu = prev_ctx.to("cpu")
                upd_cs = getattr(obj, "update_conv_state", None)
                updated = False
                if callable(upd_cs):
                    try:
                        upd_cs(ple_layer_idx, prev_cpu, state_idx=ple_tok_hist_state_idx)
                        updated = True
                    except TypeError:
                        try:
                            upd_cs(ple_layer_idx, prev_cpu, ple_tok_hist_state_idx)
                            updated = True
                        except Exception:
                            pass
                    except Exception:
                        pass
                if not updated:
                    cache_layers = getattr(obj, "layers", None)
                    if cache_layers is not None and ple_layer_idx < len(cache_layers):
                        cl = cache_layers[ple_layer_idx]
                        cstates = getattr(cl, "conv_states", None)
                        if isinstance(cstates, list) and ple_tok_hist_state_idx < len(cstates):
                            cstates[ple_tok_hist_state_idx] = prev_cpu
                        elif isinstance(cstates, dict) and ple_tok_hist_state_idx in cstates:
                            cstates[ple_tok_hist_state_idx] = prev_cpu

    def _pre_hook(_mod: nn.Module, args: Tuple[Any, ...], kwargs: Dict[str, Any]):
        dev = _first_non_cpu_device(args) or _first_non_cpu_device(kwargs) or _ple_host_device()
        caller_device_stack.append(dev)
        _ensure_cache_tok_hist_on_cpu(args)
        _ensure_cache_tok_hist_on_cpu(kwargs)
        cpu = torch.device("cpu")
        return _move_tensors(args, cpu), _move_tensors(kwargs, cpu)

    def _post_hook(_mod: nn.Module, _args: Tuple[Any, ...], output: Any):
        target = caller_device_stack.pop() if caller_device_stack else None
        if target is None or target.type == "cpu":
            return output
        return _move_tensors(output, target)

    h_pre = ple_emb.register_forward_pre_hook(_pre_hook, with_kwargs=True)
    h_post = ple_emb.register_forward_hook(_post_hook)

    def _remove() -> None:
        h_pre.remove()
        h_post.remove()

    return ple_emb, _remove


def _contains_grad_tensor(obj: Any) -> bool:
    if isinstance(obj, torch.Tensor):
        return bool(obj.requires_grad)
    if isinstance(obj, (tuple, list)):
        return any(_contains_grad_tensor(item) for item in obj)
    if isinstance(obj, Mapping):
        return any(_contains_grad_tensor(v) for v in obj.values())
    return False


def _infer_hybrid_family_for_mlp_gc(model: nn.Module, layers: Sequence[nn.Module], family: str) -> str:
    fam = str(family or "auto").strip().lower()
    if fam in ("qwen4", "cascade3"):
        return fam
    if fam != "auto":
        raise ValueError(f"Unsupported hybrid family {family!r}; expected 'auto', 'qwen4', or 'cascade3'")
    cfg = getattr(model, "config", None)
    if cfg is not None:
        mt = str(_cfg_get(cfg, "model_type", "") or "").strip().lower()
        if mt in ("nemotron_h", "nemotron_h_moe"):
            return "cascade3"
        if mt in ("qwen4_moe", "qwen4exp"):
            return "qwen4"
    for layer in layers:
        bt = str(getattr(layer, "block_type", "") or "").strip().lower()
        if bt in ("mamba", "mamba2", "linear_attention", "attention", "full_attention", "moe", "mlp"):
            return "cascade3"
    return "qwen4"


def _resolve_cache_safe_ffn_module(layer: nn.Module, *, eff_family: str, mlp_attr: Optional[str]) -> Optional[nn.Module]:
    if mlp_attr is not None:
        cand = getattr(layer, mlp_attr, None)
        return cand if isinstance(cand, nn.Module) else None
    if eff_family == "cascade3":
        # On NemotronH (`hybrid_override_pattern`), Mamba-2 ('M') and Attention ('*') layers hold
        # stateful `layer.mixer` modules that write to `cache_params`. Checkpoint ONLY feed-forward
        # MoE/MLP blocks (`block_type in {"moe", "mlp"}`) or explicit `.mlp` submodules!
        direct_mlp = getattr(layer, "mlp", None)
        if isinstance(direct_mlp, nn.Module):
            return direct_mlp
        bt = str(getattr(layer, "block_type", "") or "").strip().lower()
        if bt in ("moe", "mlp"):
            mixer = getattr(layer, "mixer", None)
            if isinstance(mixer, nn.Module):
                return mixer
        return None
    cand = getattr(layer, "mlp", None)
    return cand if isinstance(cand, nn.Module) else None


def enable_hybrid_cache_safe_mlp_checkpointing(
    model: nn.Module,
    *,
    family: str = "auto",
    use_reentrant: bool = False,
    disable_layer_level_gc: bool = True,
    mlp_attr: Optional[str] = None,
    layer_indices: Optional[Sequence[int]] = None,
) -> Tuple[Dict[str, Any], Callable[[], None]]:
    """Enable cache-safe MLP/MoE-only activation checkpointing for Qwen4 (`MHSP`) & Cascade 3 (`CHSP`).

    Why this helper exists (`#579`, `transformers 5.27`):
      - Standard `peft_model.gradient_checkpointing_enable()` sets
        `gradient_checkpointing=True` on the backbone and every
        `GradientCheckpointingLayer` (`modeling_layers.py:105`), which drops
        `cache=None` / `use_cache=False` during training and zeroes out
        `HybridStateVjpController` Pass-2 VJP replay (`vjp_terms=0`).
      - Wrapping ONLY feed-forward / MoE submodules (`layer.mlp` on Qwen4; `layer.mixer`
        strictly on `block_type in {"moe", "mlp"}` layers — NEVER stateful Mamba-2 or
        Attention mixers — on Cascade 3 `NemotronH`) with
        `torch.utils.checkpoint.checkpoint(..., use_reentrant=False)` while disabling
        layer/backbone-level `gradient_checkpointing` keeps all hybrid cache tensors live
        across Two-Pass Full-Doc VJP (`1.91 s/step`, `75.93 GiB` peak / `22 GiB` free VRAM
        on 96 GB Blackwell for Qwen4-35B).

    Safety invariants:
      - Only checkpoints when `mlp.training and torch.is_grad_enabled()` and gradients
        can flow (at least one input tensor has `requires_grad=True`, or for
        `use_reentrant=False` when `mlp` owns a trainable parameter); eval/`no_grad`/
        frozen-prefix layers execute directly without spurious checkpoint warnings.
      - Supports tuple outputs (e.g. MoE `(hidden_states, router_logits)`) and
        keyword arguments under `use_reentrant=False`; fails closed if
        `use_reentrant=True` is invoked with keyword arguments.
      - Idempotent: already-wrapped modules are skipped (never double-wrapped).
      - Fails closed (`RuntimeError`) if no matching MLP/MoE module is found on
        the selected decoder layers (rolling back any disabled GC flags cleanly).

    Returns `(info, restore_fn)` where `restore_fn()` cleanly restores every wrapped
    `forward` and every disabled `gradient_checkpointing` flag (idempotently).
    """
    if mlp_attr is not None and (not isinstance(mlp_attr, str) or not mlp_attr.strip()):
        raise ValueError(f"mlp_attr must be a non-empty string or None, got {mlp_attr!r}")

    layers = _find_hybrid_decoder_layers(model)
    n_layers = len(layers)
    eff_family = _infer_hybrid_family_for_mlp_gc(model, layers, family)
    if layer_indices is None:
        target_indices = list(range(n_layers))
    else:
        target_indices = []
        seen_idx = set()
        for raw_idx in layer_indices:
            if isinstance(raw_idx, bool) or not isinstance(raw_idx, int):
                raise ValueError(f"layer_indices entries must be strict ints, got {raw_idx!r}")
            if raw_idx < 0 or raw_idx >= n_layers:
                raise ValueError(f"layer_index {raw_idx} out of range [0, {n_layers})")
            if raw_idx not in seen_idx:
                seen_idx.add(raw_idx)
                target_indices.append(raw_idx)

    disabled_gc_modules: List[Tuple[nn.Module, bool]] = []
    if disable_layer_level_gc:
        for mod in model.modules():
            if getattr(mod, "gradient_checkpointing", False) is True:
                disabled_gc_modules.append((mod, True))
                setattr(mod, "gradient_checkpointing", False)

    wrapped_records: List[Tuple[nn.Module, bool, Any]] = []
    wrapped_layer_indices: List[int] = []
    already_wrapped_layer_indices: List[int] = []

    for li in target_indices:
        layer = layers[li]
        mlp = _resolve_cache_safe_ffn_module(layer, eff_family=eff_family, mlp_attr=mlp_attr)
        if not isinstance(mlp, nn.Module):
            continue
        if getattr(mlp, "_mindfall_cache_safe_mlp_gc", False):
            already_wrapped_layer_indices.append(li)
            continue

        orig_in_dict = "forward" in mlp.__dict__
        orig_dict_val = mlp.__dict__.get("forward", None)
        orig_forward = mlp.forward

        def _make_wrapper(
            _mlp: nn.Module,
            _orig_fwd: Callable[..., Any],
            _use_reentrant: bool,
        ) -> Callable[..., Any]:
            @functools.wraps(_orig_fwd)
            def _checkpointed_mlp_forward(*args: Any, **kwargs: Any) -> Any:
                if not (_mlp.training and torch.is_grad_enabled()):
                    return _orig_fwd(*args, **kwargs)
                has_input_grad = _contains_grad_tensor(args) or _contains_grad_tensor(kwargs)
                if _use_reentrant:
                    if not has_input_grad:
                        return _orig_fwd(*args, **kwargs)
                    if kwargs:
                        raise ValueError(
                            "enable_hybrid_cache_safe_mlp_checkpointing(..., use_reentrant=True) "
                            "does not support keyword arguments in mlp.forward; use use_reentrant=False"
                        )
                    return torch_checkpoint.checkpoint(
                        _orig_fwd, *args, use_reentrant=True
                    )
                if not has_input_grad and not any(p.requires_grad for p in _mlp.parameters()):
                    return _orig_fwd(*args, **kwargs)
                return torch_checkpoint.checkpoint(
                    _orig_fwd, *args, use_reentrant=False, **kwargs
                )

            return _checkpointed_mlp_forward

        mlp.forward = _make_wrapper(mlp, orig_forward, bool(use_reentrant))  # type: ignore[method-assign]
        setattr(mlp, "_mindfall_cache_safe_mlp_gc", True)
        wrapped_records.append((mlp, orig_in_dict, orig_dict_val))
        wrapped_layer_indices.append(li)

    if not wrapped_layer_indices and not already_wrapped_layer_indices:
        for mod, orig_gc in disabled_gc_modules:
            setattr(mod, "gradient_checkpointing", orig_gc)
        raise RuntimeError(
            f"enable_hybrid_cache_safe_mlp_checkpointing (family={eff_family!r}, mlp_attr={mlp_attr!r}) "
            "found 0 matching MLP/MoE decoder modules"
        )

    restored = False

    def _restore() -> None:
        nonlocal restored
        if restored:
            return
        restored = True
        for mlp_mod, orig_in_dict, orig_dict_val in wrapped_records:
            if orig_in_dict:
                mlp_mod.__dict__["forward"] = orig_dict_val
            else:
                mlp_mod.__dict__.pop("forward", None)
            if hasattr(mlp_mod, "_mindfall_cache_safe_mlp_gc"):
                delattr(mlp_mod, "_mindfall_cache_safe_mlp_gc")
        for mod, orig_gc in disabled_gc_modules:
            setattr(mod, "gradient_checkpointing", orig_gc)

    info: Dict[str, Any] = {
        "family": eff_family,
        "wrapped_mlp_layers": len(wrapped_layer_indices),
        "already_wrapped_mlp_layers": len(already_wrapped_layer_indices),
        "wrapped_layer_indices": tuple(wrapped_layer_indices),
        "disabled_layer_gc_modules": len(disabled_gc_modules),
        "use_reentrant": bool(use_reentrant),
        "mlp_attr": mlp_attr if mlp_attr is not None else ("mixer[moe|mlp]" if eff_family == "cascade3" else "mlp"),
    }
    return info, _restore


def enable_qwen4_cache_safe_mlp_checkpointing(
    model: nn.Module,
    *,
    use_reentrant: bool = False,
    disable_layer_level_gc: bool = True,
    mlp_attr: str = "mlp",
    layer_indices: Optional[Sequence[int]] = None,
) -> Tuple[Dict[str, Any], Callable[[], None]]:
    """Backwards-compatible Qwen4 alias for `enable_hybrid_cache_safe_mlp_checkpointing`."""
    return enable_hybrid_cache_safe_mlp_checkpointing(
        model,
        family="qwen4",
        use_reentrant=use_reentrant,
        disable_layer_level_gc=disable_layer_level_gc,
        mlp_attr=mlp_attr,
        layer_indices=layer_indices,
    )


def _find_hybrid_decoder_layers(model: nn.Module) -> Sequence[nn.Module]:
    """Locate the decoder layer ModuleList across HF Qwen4 / Cascade 3 / PEFT / custom wrappers."""
    cur: Any = model
    for _ in range(6):
        if hasattr(cur, "layers") and isinstance(cur.layers, (nn.ModuleList, list, tuple)):
            return cur.layers
        if hasattr(cur, "backbone") and hasattr(cur.backbone, "layers"):
            return cur.backbone.layers
        nxt = None
        for attr in ("base_model", "model", "language_model", "backbone"):
            cand = getattr(cur, attr, None)
            if cand is not None and cand is not cur:
                nxt = cand
                break
        if nxt is None:
            break
        cur = nxt
    raise RuntimeError("Could not locate decoder layers ModuleList on hybrid model")


def _conv_state_sort_key(k: ConvStateKey) -> Tuple[int, int]:
    if isinstance(k, tuple):
        return (int(k[0]), int(k[1]))
    return (int(k), -1)


def _conv_state_name(k: ConvStateKey) -> str:
    if isinstance(k, tuple):
        return f"conv:{int(k[0])}:{int(k[1])}"
    return f"conv:{int(k)}"


@dataclass
class HybridStateSnapshot:
    """Structured hybrid-state container for Qwen4 (`MHSP`) and Cascade 3 (`CHSP`) prefixes.

    Every floating-point tensor participates in Two-Pass VJP replay; integer metadata
    (e.g. Qwen4 PLE trailing `token_history` at `DynamicCache state_idx=2`, and pinned QSA
    `indexer_selected_indices`) is preserved verbatim without gradients.

    `conv_states` accepts `(layer_idx, state_idx)` tuple keys so Qwen4 Layer 1's GDN conv
    `(1, 0)` and PLE conv `(1, 1)` occupy distinct non-colliding slots, while remaining
    backwards-compatible with single `int` layer keys.
    """

    family: str
    n_pos: int
    attn_kv: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = field(default_factory=dict)
    recurrent_states: Dict[int, torch.Tensor] = field(default_factory=dict)
    conv_states: Dict[ConvStateKey, torch.Tensor] = field(default_factory=dict)
    indexer_states: Dict[int, Dict[str, torch.Tensor]] = field(default_factory=dict)
    extra_states: Dict[str, torch.Tensor] = field(default_factory=dict)
    token_history: Optional[torch.Tensor] = None
    indexer_selected_indices: Dict[int, torch.Tensor] = field(default_factory=dict)

    def validate_against_spec(
        self,
        spec: HybridArchitectureSpec,
        *,
        strict_layer_roles: bool = False,
    ) -> None:
        """Validate snapshot family, `n_pos`, and layer indices against `spec`."""
        if self.family != spec.family:
            raise ValueError(f"Snapshot family {self.family!r} != spec family {spec.family!r}")
        if isinstance(self.n_pos, bool) or not isinstance(self.n_pos, int) or self.n_pos < 1:
            raise ValueError(f"Snapshot n_pos must be an int >= 1, got {self.n_pos!r}")
        n_layers = int(spec.num_hidden_layers)
        for li in self.attn_kv.keys():
            if li < 0 or li >= n_layers:
                raise ValueError(f"attn_kv layer {li} out of range [0, {n_layers})")
            if strict_layer_roles and spec.attention_layer_indices and li not in spec.attention_layer_indices:
                raise ValueError(
                    f"attn_kv layer {li} not in {spec.family} attention_layer_indices={spec.attention_layer_indices}"
                )
        for li in self.recurrent_states.keys():
            if li < 0 or li >= n_layers:
                raise ValueError(f"recurrent_states layer {li} out of range [0, {n_layers})")
            if strict_layer_roles and spec.recurrent_layer_indices and li not in spec.recurrent_layer_indices:
                raise ValueError(
                    f"recurrent_states layer {li} not in {spec.family} recurrent_layer_indices"
                )
        for ck in self.conv_states.keys():
            li = int(ck[0]) if isinstance(ck, tuple) else int(ck)
            if isinstance(ck, tuple):
                if len(ck) != 2 or int(ck[1]) < 0:
                    raise ValueError(f"Invalid conv_states tuple key {ck!r}; expected (layer_idx, state_idx >= 0)")
            if li < 0 or li >= n_layers:
                raise ValueError(f"conv_states layer {li} out of range [0, {n_layers})")
        for li in self.indexer_states.keys():
            if li < 0 or li >= n_layers:
                raise ValueError(f"indexer_states layer {li} out of range [0, {n_layers})")
            if strict_layer_roles and spec.attention_layer_indices and li not in spec.attention_layer_indices:
                raise ValueError(
                    f"indexer_states layer {li} not in {spec.family} attention_layer_indices"
                )

    def iter_named_differentiable_tensors(self) -> Iterable[Tuple[str, torch.Tensor]]:
        """Yield canonical `(key, tensor)` pairs in deterministic sorted order."""
        for li in sorted(self.attn_kv.keys()):
            k, v = self.attn_kv[li]
            if k.is_floating_point():
                yield f"attn_k:{li}", k
            if v.is_floating_point():
                yield f"attn_v:{li}", v
        for li in sorted(self.recurrent_states.keys()):
            t = self.recurrent_states[li]
            if t.is_floating_point():
                yield f"rec:{li}", t
        for ck in sorted(self.conv_states.keys(), key=_conv_state_sort_key):
            t = self.conv_states[ck]
            if t.is_floating_point():
                yield _conv_state_name(ck), t
        for li in sorted(self.indexer_states.keys()):
            sub = self.indexer_states[li]
            for name in sorted(sub.keys()):
                t = sub[name]
                if t.is_floating_point():
                    yield f"idx:{li}:{name}", t
        for name in sorted(self.extra_states.keys()):
            t = self.extra_states[name]
            if t.is_floating_point():
                yield f"extra:{name}", t

    def detach_for_qa_leaves(
        self,
        *,
        requires_grad: bool = True,
        target_device: Optional[torch.device] = None,
        token_history_device: Optional[torch.device] = None,
    ) -> Tuple["HybridStateSnapshot", Dict[str, torch.Tensor]]:
        """Return a detached snapshot whose floating-point tensors are grad-tracking leaves."""
        leaves: Dict[str, torch.Tensor] = {}

        def _leaf(key: str, tensor: torch.Tensor) -> torch.Tensor:
            t = tensor.detach()
            if target_device is not None and t.device != target_device:
                t = t.to(device=target_device)
            t = t.clone()
            if requires_grad and t.is_floating_point():
                t.requires_grad_(True)
                leaves[key] = t
            return t

        attn_kv = {
            li: (_leaf(f"attn_k:{li}", k), _leaf(f"attn_v:{li}", v))
            for li, (k, v) in sorted(self.attn_kv.items())
        }
        rec = {li: _leaf(f"rec:{li}", t) for li, t in sorted(self.recurrent_states.items())}
        conv = {
            ck: _leaf(_conv_state_name(ck), t)
            for ck, t in sorted(self.conv_states.items(), key=lambda kv: _conv_state_sort_key(kv[0]))
        }
        idx = {
            li: {name: _leaf(f"idx:{li}:{name}", t) for name, t in sorted(sub.items())}
            for li, sub in sorted(self.indexer_states.items())
        }
        extra = {name: _leaf(f"extra:{name}", t) for name, t in sorted(self.extra_states.items())}
        tok_hist = None
        if self.token_history is not None:
            th = self.token_history.detach().clone()
            th_dev = token_history_device if token_history_device is not None else target_device
            if th_dev is not None and th.device != th_dev:
                th = th.to(device=th_dev)
            tok_hist = th
        sel_idx = {
            li: t.detach().clone().to(device=target_device) if target_device is not None else t.detach().clone()
            for li, t in sorted(self.indexer_selected_indices.items())
        }

        snap = HybridStateSnapshot(
            family=self.family,
            n_pos=self.n_pos,
            attn_kv=attn_kv,
            recurrent_states=rec,
            conv_states=conv,
            indexer_states=idx,
            extra_states=extra,
            token_history=tok_hist,
            indexer_selected_indices=sel_idx,
        )
        return snap, leaves


def _state_key_layer_idx(key: str) -> Optional[int]:
    """Extract the 0-based decoder layer index from a canonical `HybridStateSnapshot` key."""
    parts = str(key).split(":")
    if len(parts) >= 2 and parts[0] in ("attn_k", "attn_v", "rec", "conv", "idx"):
        try:
            return int(parts[1])
        except ValueError:
            return None
    return None


def infer_min_trainable_layer_idx(model: Optional[nn.Module]) -> Optional[int]:
    """Return the lowest decoder layer index carrying a trainable parameter, or `0` if an
    input/embedding parameter is trainable (`None` if no trainable parameters exist).

    Used by `HybridStateVjpController` (`P0-1`) so frozen prefix layers strictly below the
    first trainable layer (e.g. Qwen4 layers `0..2` under QSA-only LoRA, or Cascade 3
    layers `0..4` under Attn-only LoRA) are skipped without needing `enable_input_require_grads()`,
    while every layer `>= min_trainable_layer_idx` still fails closed if detached.
    """
    if model is None:
        return None
    min_layer: Optional[int] = None
    any_trainable = False
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        any_trainable = True
        m = re.search(r"(?:^|\.)layers\.(\d+)\.", name)
        if m is not None:
            li = int(m.group(1))
            if min_layer is None or li < min_layer:
                min_layer = li
        else:
            low = name.lower()
            if any(tok in low for tok in ("embed", "wte", "tok_embeddings", "word_embeddings")):
                return 0
    if not any_trainable:
        return None
    return min_layer


class HybridStateVjpController:
    """Family-agnostic Two-Pass Full-Document Hybrid-State VJP controller.

    Orchestrates:
      1. Pass 1 leaf staging (`stage_for_qa_pass`) + finite upstream gradient collection
         (`consume_state_grads`), validating snapshots against `self.spec`.
      2. Pass 2 full-document VJP replay (`replay_doc_state_vjp`) pinning `nn.Dropout` to
         `eval()` while keeping `use_reentrant=False` `gradient_checkpointing` active by
         default (on Qwen4 / `transformers >= 5.27`, use
         `enable_qwen4_cache_safe_mlp_checkpointing(model)` instead of layer-level
         `gradient_checkpointing_enable()` so `GradientCheckpointingLayer` does not drop
         `cache=None`; opt-in `disable_gradient_checkpointing=True` for legacy reentrant
         models, restoring all flags unconditionally in `finally:`).
      3. `P0-1` frozen-prefix exclusion (`min_trainable_layer_idx` / auto-inferred from
         `model`): skips layers strictly below the lowest trainable layer so QSA-only /
         Attn-only LoRA never crashes on detached prefix states or wastes VRAM via
         `enable_input_require_grads()`, while still failing closed on every layer
         `>= min_trainable_layer_idx`.
    """

    def __init__(
        self,
        family: str,
        *,
        spec: Optional[HybridArchitectureSpec] = None,
        strict_layer_roles: bool = False,
        min_trainable_layer_idx: Optional[int] = None,
    ) -> None:
        if family not in HYBRID_SPECS_BY_FAMILY:
            raise ValueError(
                f"Unknown hybrid family {family!r}; expected one of {sorted(HYBRID_SPECS_BY_FAMILY)}"
            )
        if min_trainable_layer_idx is not None and int(min_trainable_layer_idx) < 0:
            raise ValueError(
                f"min_trainable_layer_idx must be >= 0 or None, got {min_trainable_layer_idx!r}"
            )
        self.family = family
        self.spec = spec if spec is not None else HYBRID_SPECS_BY_FAMILY[family]
        self.strict_layer_roles = bool(strict_layer_roles)
        self.min_trainable_layer_idx: Optional[int] = (
            int(min_trainable_layer_idx) if min_trainable_layer_idx is not None else None
        )
        self._active_leaves: Dict[str, torch.Tensor] = {}
        self._staged_n_pos: Optional[int] = None
        self._staged_token_history: Optional[torch.Tensor] = None
        self._staged_selected_indices: Dict[int, torch.Tensor] = {}
        self._staged_min_trainable_layer_idx: Optional[int] = None
        self.last_missing_grad_keys: Tuple[str, ...] = ()
        self.last_skipped_frozen_prefix_keys: Tuple[str, ...] = ()

    def _resolve_min_trainable_layer_idx(
        self,
        override: Optional[int],
        model: Optional[nn.Module],
    ) -> Optional[int]:
        if override is not None:
            val = int(override)
            if val < 0:
                raise ValueError(f"min_trainable_layer_idx must be >= 0, got {override!r}")
            return val
        if self._staged_min_trainable_layer_idx is not None:
            return self._staged_min_trainable_layer_idx
        if self.min_trainable_layer_idx is not None:
            return self.min_trainable_layer_idx
        return infer_min_trainable_layer_idx(model)

    def stage_for_qa_pass(
        self,
        snapshot: HybridStateSnapshot,
        *,
        requires_state_grad: bool = True,
        target_device: Optional[torch.device] = None,
        token_history_device: Optional[torch.device] = None,
        replace: bool = False,
        model: Optional[nn.Module] = None,
        min_trainable_layer_idx: Optional[int] = None,
    ) -> HybridStateSnapshot:
        """Detach `snapshot` into leaf tensors for Pass 1 QA forward/backward."""
        if self._active_leaves and not replace:
            raise RuntimeError(
                "HybridStateVjpController already has unconsumed staged leaves; call "
                "consume_state_grads() first or pass replace=True"
            )
        snapshot.validate_against_spec(self.spec, strict_layer_roles=self.strict_layer_roles)
        eff_min = (
            int(min_trainable_layer_idx)
            if min_trainable_layer_idx is not None
            else (
                self.min_trainable_layer_idx
                if self.min_trainable_layer_idx is not None
                else infer_min_trainable_layer_idx(model)
            )
        )
        if eff_min is not None and eff_min < 0:
            raise ValueError(f"min_trainable_layer_idx must be >= 0, got {eff_min!r}")
        staged, leaves = snapshot.detach_for_qa_leaves(
            requires_grad=requires_state_grad,
            target_device=target_device,
            token_history_device=token_history_device,
        )
        skipped_prefix: List[str] = []
        if eff_min is not None and eff_min > 0:
            for key in list(leaves.keys()):
                li = _state_key_layer_idx(key)
                if li is not None and li < eff_min:
                    leaves[key].requires_grad_(False)
                    leaves.pop(key)
                    skipped_prefix.append(key)
        self._active_leaves = leaves
        self._staged_min_trainable_layer_idx = eff_min
        self.last_skipped_frozen_prefix_keys = tuple(sorted(skipped_prefix))
        self._staged_n_pos = int(snapshot.n_pos)
        self._staged_token_history = (
            snapshot.token_history.detach().cpu().clone()
            if snapshot.token_history is not None
            else None
        )
        self._staged_selected_indices = {
            li: t.detach().cpu().clone()
            for li, t in snapshot.indexer_selected_indices.items()
        }
        return staged

    def consume_state_grads(
        self,
        *,
        require_all_grads: bool = False,
        allow_none_grad_keys: Iterable[str] = (),
    ) -> Dict[str, torch.Tensor]:
        """Harvest detached finite `dL/dState` gradients from Pass 1 leaves and clear references.

        Records any leaves with `grad is None` in `self.last_missing_grad_keys`. When
        `require_all_grads=True`, fails closed if any expected leaf outside `allow_none_grad_keys`
        (e.g. frozen discrete QSA indexer states) received `grad is None`.
        """
        allowed_none = set(allow_none_grad_keys)
        grads: Dict[str, torch.Tensor] = {}
        missing: List[str] = []
        try:
            for key, leaf in self._active_leaves.items():
                if leaf.grad is None:
                    missing.append(key)
                    continue
                g = leaf.grad.detach().clone()
                if not torch.isfinite(g).all():
                    raise RuntimeError(f"Non-finite upstream hybrid-state gradient on {key!r}")
                grads[key] = g
        finally:
            self._active_leaves = {}
        self.last_missing_grad_keys = tuple(missing)
        if require_all_grads:
            unexpected = [k for k in missing if k not in allowed_none]
            if unexpected:
                raise RuntimeError(
                    f"Missing upstream hybrid-state gradients on expected differentiable leaves: {unexpected}"
                )
        return grads

    def replay_doc_state_vjp(
        self,
        doc_capture_live_fn: Callable[[], HybridStateSnapshot],
        upstream_grads: Mapping[str, torch.Tensor],
        *,
        model: Optional[nn.Module] = None,
        grad_scale: float = 1.0,
        allow_non_unit_grad_scale: bool = False,
        disable_gradient_checkpointing: bool = False,
        min_trainable_layer_idx: Optional[int] = None,
    ) -> int:
        """Pass 2 VJP replay: propagate exact `dL/dState` through live hybrid document writers.

        Scaling invariant (P1-02): Pass 1 `dL/dState` already carries any `1/grad_accum` or AMP
        scaling from `loss.backward()`, so `grad_scale` MUST be `1.0` unless the caller explicitly
        opts in via `allow_non_unit_grad_scale=True` (preventing silent double-scaling).
        """
        if not upstream_grads:
            return 0
        scale_f = float(grad_scale)
        if not torch.isfinite(torch.tensor(scale_f)) or scale_f <= 0.0:
            raise ValueError(f"grad_scale must be finite and > 0, got {grad_scale!r}")
        if abs(scale_f - 1.0) > 1e-12 and not allow_non_unit_grad_scale:
            raise ValueError(
                f"grad_scale={grad_scale!r} != 1.0 rejected to prevent double-scaling upstream "
                "Pass-1 gradients (pass allow_non_unit_grad_scale=True only if upstream grads are unscaled)"
            )

        saved_dropout_modes: List[Tuple[nn.Module, bool]] = []
        saved_gc_flags: List[Tuple[nn.Module, bool]] = []
        if model is not None:
            for mod in model.modules():
                if isinstance(mod, nn.Dropout) and mod.training:
                    saved_dropout_modes.append((mod, True))
                    mod.eval()
            if disable_gradient_checkpointing:
                layers = _find_hybrid_decoder_layers(model)
                for layer_mod in layers:
                    if getattr(layer_mod, "gradient_checkpointing", False):
                        saved_gc_flags.append((layer_mod, True))
                        setattr(layer_mod, "gradient_checkpointing", False)

        try:
            live_snapshot = doc_capture_live_fn()
            live_snapshot.validate_against_spec(
                self.spec, strict_layer_roles=self.strict_layer_roles
            )
            if self._staged_n_pos is not None and int(live_snapshot.n_pos) != self._staged_n_pos:
                raise RuntimeError(
                    f"Hybrid VJP replay n_pos mismatch: live={live_snapshot.n_pos} != staged={self._staged_n_pos}"
                )
            if self._staged_token_history is not None:
                if live_snapshot.token_history is None or not torch.equal(
                    live_snapshot.token_history.detach().cpu(), self._staged_token_history
                ):
                    raise RuntimeError(
                        "Hybrid VJP replay token_history does not match Pass-1 staged token_history"
                    )
            if self._staged_selected_indices:
                for li, expected_sel in self._staged_selected_indices.items():
                    actual_sel = live_snapshot.indexer_selected_indices.get(li)
                    if actual_sel is None or not torch.equal(
                        actual_sel.detach().cpu(), expected_sel
                    ):
                        raise RuntimeError(
                            f"Hybrid VJP replay QSA indexer_selected_indices mismatch on layer {li}"
                        )
            live_map = dict(live_snapshot.iter_named_differentiable_tensors())
            eff_min = self._resolve_min_trainable_layer_idx(min_trainable_layer_idx, model)
            skipped_replay: List[str] = []
            terms: List[torch.Tensor] = []
            for key, g_up in upstream_grads.items():
                li = _state_key_layer_idx(key)
                if eff_min is not None and eff_min > 0 and li is not None and li < eff_min:
                    skipped_replay.append(key)
                    continue
                if key not in live_map:
                    raise RuntimeError(
                        f"Hybrid VJP replay missing live state tensor for upstream grad key {key!r}"
                    )
                live_t = live_map[key]
                if not live_t.requires_grad:
                    raise RuntimeError(
                        f"Hybrid VJP replay state tensor {key!r} is detached (requires_grad=False)"
                    )
                if tuple(live_t.shape) != tuple(g_up.shape):
                    raise RuntimeError(
                        f"Hybrid VJP shape mismatch on {key!r}: live={tuple(live_t.shape)} vs grad={tuple(g_up.shape)}"
                    )
                if not torch.isfinite(g_up).all():
                    raise RuntimeError(f"Non-finite upstream hybrid-state grad on {key!r}")
                terms.append((live_t.float() * g_up.to(device=live_t.device, dtype=torch.float32)).sum())
            if skipped_replay:
                self.last_skipped_frozen_prefix_keys = tuple(
                    sorted(set(self.last_skipped_frozen_prefix_keys) | set(skipped_replay))
                )
            if not terms:
                return 0
            target_dev = terms[0].device
            surrogate = terms[0]
            for term in terms[1:]:
                surrogate = surrogate + (term if term.device == target_dev else term.to(target_dev))
            if scale_f != 1.0:
                surrogate = surrogate * scale_f
            if not torch.isfinite(surrogate):
                raise RuntimeError("Non-finite hybrid VJP surrogate encountered")
            surrogate.backward()
            return len(terms)
        finally:
            self._staged_n_pos = None
            self._staged_token_history = None
            self._staged_selected_indices = {}
            self._staged_min_trainable_layer_idx = None
            for layer_mod, orig_gc in saved_gc_flags:
                setattr(layer_mod, "gradient_checkpointing", orig_gc)
            for mod, _ in saved_dropout_modes:
                mod.train(True)


# Batch 10 (`#1187`): Re-export hybrid anti-FA Brier, canonical abstain Brier/token-2 margin,
# scoped concise-prose onset/direct-EOS, and long-answer anti-EOS helpers from
# `train_approach1_lora` so remote hybrid VJP runners (Cascade 3 C1B / Qwen4 Q1B) can import
# them directly alongside `HybridStateVjpController`!
from train_approach1_lora import (  # noqa: E402
    CONCISE_PROSE_LOSS_SOURCES,
    HYBRID_CANONICAL_ABSTAIN_OPENINGS,
    HYBRID_REFUSAL_OPENING_STRINGS,
    build_empty_memory_anchor_record,
    compute_hybrid_abstain_token2_margin_loss,
    compute_hybrid_anti_bare_cite_eos_loss,
    compute_hybrid_anti_fa_brier_loss,
    compute_hybrid_anti_refusal_ul_loss,
    compute_hybrid_base_kl_loss,
    compute_hybrid_concise_onset_ce_loss,
    compute_hybrid_direct_eos_margin_loss,
    compute_hybrid_long_ans_anti_eos_loss,
    count_answer_body_words_without_leading_cites,
    find_leading_cite_close_pred_positions,
    is_compound_or_multisymbol_answer_body,
    is_pure_numeral_or_bracket_body,
    mask_abstain_rows_for_base_kl,
    resolve_concise_prose_word_cutoffs,
    resolve_hybrid_abstain_token2_pair,
    resolve_hybrid_eos_token_ids,
    resolve_hybrid_refusal_token_ids,
    should_apply_hybrid_concise_direct_eos,
    should_apply_hybrid_concise_onset,
    should_apply_hybrid_long_ans_anti_eos,
    validate_contract_system_prompt,
    validate_hybrid_base_kl_args,
)
