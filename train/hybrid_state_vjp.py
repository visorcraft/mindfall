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
     `use_reentrant=False` `gradient_checkpointing` kept active by default so 35B/30B
     BF16 2048-tok doc replays fit in VRAM; opt-in `disable_gradient_checkpointing=True`
     for legacy `use_reentrant=True` models, restored unconditionally in `finally:`), form
     `surrogate = sum(<live_state.float(), upstream_grad.float()>)`, and call
     `(surrogate * grad_scale).backward()`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import torch
import torch.nn as nn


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


QWEN4_35B_A3B_QSA_LAYERS: Tuple[int, ...] = (3, 7, 11, 15, 19, 23, 27, 31, 35, 39)
QWEN4_35B_A3B_GDN_LAYERS: Tuple[int, ...] = tuple(
    i for i in range(40) if i not in QWEN4_35B_A3B_QSA_LAYERS
)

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
    qsa_indexer_budget=2048,
    qsa_indexer_compress_ratio=4,
    qsa_indexer_head_dim=128,
    qsa_indexer_kv_heads=1,
    qsa_indexer_n_heads=4,
    ple_layer_index_0based=1,  # HF config ple_layer_ids=[2] (1-indexed) -> runtime layers.1.ple
    ple_conv_state_idx=1,
    ple_tok_hist_state_idx=2,
    ple_ngram_size=3,  # trailing ngram_size - 1 = 2 token IDs stored at state_idx=2
)

CASCADE3_30B_A3B_SPEC = HybridArchitectureSpec(
    family="cascade3",
    model_types=("nemotron_h", "nemotron_h_moe"),
    num_hidden_layers=52,
    attention_layer_indices=(),  # Resolved dynamically from model config hybrid_override_pattern
    recurrent_layer_indices=(),
    recurrent_kind="mamba2",
    kv_heads=2,
    head_dim=128,
)

HYBRID_SPECS_BY_FAMILY: Dict[str, HybridArchitectureSpec] = {
    "qwen4": QWEN4_35B_A3B_SPEC,
    "cascade3": CASCADE3_30B_A3B_SPEC,
}


def resolve_qwen4_ple_layer_indices(
    config: Any,
    *,
    layers: Optional[Sequence[nn.Module]] = None,
) -> Tuple[int, ...]:
    """Reconcile Qwen4 1-indexed `config.ple_layer_ids` to 0-indexed runtime decoder layer indices.

    HF `Qwen/Qwen4-35B-A3B` stores `ple_layer_ids=[2]` (1-indexed) while the actual module
    lives at 0-indexed `layers[1].ple`. If `layers` is supplied, verifies that every resolved
    layer actually owns a `.ple` submodule and fails closed on mismatch.
    """
    raw_ids = getattr(config, "ple_layer_ids", None)
    if raw_ids is None and isinstance(config, Mapping):
        raw_ids = config.get("ple_layer_ids")
    if not raw_ids:
        return ()
    n_layers = (
        len(layers)
        if layers is not None
        else int(
            getattr(config, "num_hidden_layers", 0)
            if not isinstance(config, Mapping)
            else config.get("num_hidden_layers", 0)
        )
    )
    resolved: List[int] = []
    for raw in raw_ids:
        idx_1based = int(raw)
        if idx_1based <= 0:
            raise ValueError(f"ple_layer_ids entries must be >= 1 (1-indexed), got {raw!r}")
        idx_0based = idx_1based - 1
        if n_layers > 0 and idx_0based >= n_layers:
            raise ValueError(
                f"ple_layer_id {idx_1based} -> 0-based {idx_0based} out of range for num_hidden_layers={n_layers}"
            )
        if layers is not None and not hasattr(layers[idx_0based], "ple"):
            # Guard against future HF configs switching ple_layer_ids to 0-indexed: fail closed
            # rather than silently targeting the wrong layer.
            if idx_1based < len(layers) and hasattr(layers[idx_1based], "ple"):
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
) -> Tuple[nn.Module, Any]:
    """Keep Qwen4's ~41 GB `layers.<ple_layer_idx>.ple.ple_embedding` on CPU RAM via forward hooks.

    Moves the PLE embedding module to `cpu`, freezes its parameters by default (`freeze=True`)
    so CPU-resident weights never accidentally mix into a GPU optimizer step, attaches a
    pre-hook that moves `input_ids` to CPU before lookup, and attaches a post-hook that returns
    the gathered activation to the caller's original device. Returns `(ple_embedding, remove_fn)`.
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
    state: Dict[str, Optional[torch.device]] = {"caller_device": None}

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

    def _first_device(obj: Any) -> Optional[torch.device]:
        if isinstance(obj, torch.Tensor):
            return obj.device
        if isinstance(obj, (tuple, list)):
            for x in obj:
                d = _first_device(x)
                if d is not None:
                    return d
        if isinstance(obj, dict):
            for v in obj.values():
                d = _first_device(v)
                if d is not None:
                    return d
        return None

    def _pre_hook(_mod: nn.Module, args: Tuple[Any, ...], kwargs: Dict[str, Any]):
        dev = _first_device(args) or _first_device(kwargs)
        state["caller_device"] = dev
        cpu = torch.device("cpu")
        return _move_tensors(args, cpu), _move_tensors(kwargs, cpu)

    def _post_hook(_mod: nn.Module, _args: Tuple[Any, ...], output: Any):
        target = state["caller_device"]
        state["caller_device"] = None
        if target is None or target.type == "cpu":
            return output
        return _move_tensors(output, target)

    h_pre = ple_emb.register_forward_pre_hook(_pre_hook, with_kwargs=True)
    h_post = ple_emb.register_forward_hook(_post_hook)

    def _remove() -> None:
        h_pre.remove()
        h_post.remove()

    return ple_emb, _remove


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


@dataclass
class HybridStateSnapshot:
    """Structured hybrid-state container for Qwen4 (`MHSP`) and Cascade 3 (`CHSP`) prefixes.

    Every floating-point tensor participates in Two-Pass VJP replay; integer metadata
    (e.g. Qwen4 PLE trailing `token_history` at `DynamicCache state_idx=2`) is preserved
    verbatim without gradients.
    """

    family: str
    n_pos: int
    attn_kv: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = field(default_factory=dict)
    recurrent_states: Dict[int, torch.Tensor] = field(default_factory=dict)
    conv_states: Dict[int, torch.Tensor] = field(default_factory=dict)
    indexer_states: Dict[int, Dict[str, torch.Tensor]] = field(default_factory=dict)
    extra_states: Dict[str, torch.Tensor] = field(default_factory=dict)
    token_history: Optional[torch.Tensor] = None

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
        for li in sorted(self.conv_states.keys()):
            t = self.conv_states[li]
            if t.is_floating_point():
                yield f"conv:{li}", t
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
        conv = {li: _leaf(f"conv:{li}", t) for li, t in sorted(self.conv_states.items())}
        idx = {
            li: {name: _leaf(f"idx:{li}:{name}", t) for name, t in sorted(sub.items())}
            for li, sub in sorted(self.indexer_states.items())
        }
        extra = {name: _leaf(f"extra:{name}", t) for name, t in sorted(self.extra_states.items())}
        tok_hist = None
        if self.token_history is not None:
            th = self.token_history.detach().clone()
            if target_device is not None and th.device != target_device:
                th = th.to(device=target_device)
            tok_hist = th

        snap = HybridStateSnapshot(
            family=self.family,
            n_pos=self.n_pos,
            attn_kv=attn_kv,
            recurrent_states=rec,
            conv_states=conv,
            indexer_states=idx,
            extra_states=extra,
            token_history=tok_hist,
        )
        return snap, leaves


class HybridStateVjpController:
    """Family-agnostic Two-Pass Full-Document Hybrid-State VJP controller.

    Orchestrates:
      1. Pass 1 leaf staging (`stage_for_qa_pass`) + finite upstream gradient collection
         (`consume_state_grads`).
      2. Pass 2 full-document VJP replay (`replay_doc_state_vjp`) pinning `nn.Dropout` to
         `eval()` while keeping `use_reentrant=False` `gradient_checkpointing` active by
         default (opt-in `disable_gradient_checkpointing=True` for legacy reentrant models,
         restoring all flags unconditionally in `finally:`).
    """

    def __init__(
        self,
        family: str,
        *,
        spec: Optional[HybridArchitectureSpec] = None,
    ) -> None:
        if family not in HYBRID_SPECS_BY_FAMILY:
            raise ValueError(
                f"Unknown hybrid family {family!r}; expected one of {sorted(HYBRID_SPECS_BY_FAMILY)}"
            )
        self.family = family
        self.spec = spec if spec is not None else HYBRID_SPECS_BY_FAMILY[family]
        self._active_leaves: Dict[str, torch.Tensor] = {}

    def stage_for_qa_pass(
        self,
        snapshot: HybridStateSnapshot,
        *,
        requires_state_grad: bool = True,
        target_device: Optional[torch.device] = None,
    ) -> HybridStateSnapshot:
        """Detach `snapshot` into leaf tensors for Pass 1 QA forward/backward."""
        if snapshot.family != self.family:
            raise ValueError(
                f"Snapshot family {snapshot.family!r} != controller family {self.family!r}"
            )
        staged, leaves = snapshot.detach_for_qa_leaves(
            requires_grad=requires_state_grad,
            target_device=target_device,
        )
        self._active_leaves = leaves
        return staged

    def consume_state_grads(self) -> Dict[str, torch.Tensor]:
        """Harvest detached finite `dL/dState` gradients from Pass 1 leaves and clear references."""
        grads: Dict[str, torch.Tensor] = {}
        try:
            for key, leaf in self._active_leaves.items():
                if leaf.grad is None:
                    continue
                g = leaf.grad.detach().clone()
                if not torch.isfinite(g).all():
                    raise RuntimeError(f"Non-finite upstream hybrid-state gradient on {key!r}")
                grads[key] = g
        finally:
            self._active_leaves = {}
        return grads

    def replay_doc_state_vjp(
        self,
        doc_capture_live_fn: Callable[[], HybridStateSnapshot],
        upstream_grads: Mapping[str, torch.Tensor],
        *,
        model: Optional[nn.Module] = None,
        grad_scale: float = 1.0,
        disable_gradient_checkpointing: bool = False,
    ) -> int:
        """Pass 2 VJP replay: propagate exact `dL/dState` through live hybrid document writers.

        Args:
            doc_capture_live_fn: Zero-arg callable that runs the live autograd document prefix
                forward pass and returns a `HybridStateSnapshot` whose tensors carry `grad_fn`.
            upstream_grads: `Dict[str, Tensor]` harvested by `consume_state_grads()`.
            model: Optional model whose `nn.Dropout` submodules are pinned to `eval()` during
                replay so Pass 2 matches eval-mode capture deterministically.
            grad_scale: Optional scalar multiplier applied to the VJP surrogate (e.g. `1.0`).
            disable_gradient_checkpointing: Defaults to `False` so `use_reentrant=False`
                gradient checkpointing stays active across all 40/52 layers during Pass 2
                (essential to avoid OOM on 35B/30B BF16 2048-tok doc replays). Pass `True`
                only for legacy `use_reentrant=True` models; restored unconditionally in
                `finally:`.

        Returns:
            Number of state tensors that contributed live VJP terms to `.backward()`.
        """
        if not upstream_grads:
            return 0
        scale_f = float(grad_scale)
        if not torch.isfinite(torch.tensor(scale_f)):
            raise ValueError(f"grad_scale must be finite, got {grad_scale!r}")

        saved_dropout_modes: List[Tuple[nn.Module, bool]] = []
        saved_gc_flags: List[Tuple[nn.Module, bool]] = []
        if model is not None:
            for mod in model.modules():
                if isinstance(mod, nn.Dropout) and mod.training:
                    saved_dropout_modes.append((mod, True))
                    mod.eval()
            if disable_gradient_checkpointing:
                try:
                    layers = _find_hybrid_decoder_layers(model)
                except RuntimeError:
                    layers = ()
                for layer_mod in layers:
                    if getattr(layer_mod, "gradient_checkpointing", False):
                        saved_gc_flags.append((layer_mod, True))
                        setattr(layer_mod, "gradient_checkpointing", False)

        try:
            live_snapshot = doc_capture_live_fn()
            if live_snapshot.family != self.family:
                raise ValueError(
                    f"Live snapshot family {live_snapshot.family!r} != controller family {self.family!r}"
                )
            live_map = dict(live_snapshot.iter_named_differentiable_tensors())
            terms: List[torch.Tensor] = []
            for key, g_up in upstream_grads.items():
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
            if not terms:
                return 0
            surrogate = torch.stack(terms).sum() * scale_f
            if not torch.isfinite(surrogate):
                raise RuntimeError("Non-finite hybrid VJP surrogate encountered")
            surrogate.backward()
            return len(terms)
        finally:
            for layer_mod, orig_gc in saved_gc_flags:
                setattr(layer_mod, "gradient_checkpointing", orig_gc)
            for mod, _ in saved_dropout_modes:
                mod.train(True)
