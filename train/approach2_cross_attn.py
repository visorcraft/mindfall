#!/usr/bin/env python3
"""Mindfall P3 — Approach 2: Layer-Level Cross-Attention Memory Fusion.

Research follow-on architecture that grafts onto a strictly FROZEN base decoder
(Qwen/Qwen3-4B-Instruct-2507 or google/gemma-4-E2B-it):
  1. Learned mid-layer hidden-state query projection heads (d_model -> d_mem)
  2. Flat f32 memory bank queried inside the forward pass (exact cosine top-k)
  3. Zero-initialized gated cross-attention memory blocks (tanh(gate) with
     gate initialized to exact 0.0, guaranteeing step-0 identity preservation)

Also includes a head-to-head evaluation mode (--eval-compare) comparing
Approach 2 vs. Approach 1 on exact-symbol fidelity, recall, and latency.

Zero-Python-on-MongrelDB contract:
Queries flat little-endian f32 memory banks and JSONL metadata only.
Never imports or connects to MongrelDB.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import shutil
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

try:
    from eval_approach1 import (
        _symbol_present_exact,
        bootstrap_ci,
        extract_expected_symbols,
        extract_final_answer_text,
    )
    from memory_protocol import iter_jsonl, read_f32_matrix
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from eval_approach1 import (
        _symbol_present_exact,
        bootstrap_ci,
        extract_expected_symbols,
        extract_final_answer_text,
    )
    from memory_protocol import iter_jsonl, read_f32_matrix


DEFAULT_PRIMARY_MODEL = "nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-BF16"


@dataclass
class Approach2Config:
    model_name: str = DEFAULT_PRIMARY_MODEL
    mem_dim: int = 768
    tap_layers: Tuple[int, ...] = (14, 28)
    num_heads: int = 8
    top_k: int = 8
    max_seq_len: int = 2048
    batch_size: int = 4
    grad_accum_steps: int = 4
    lr: float = 3e-4
    weight_decay: float = 0.01
    epochs: int = 2
    max_steps: int = -1
    save_steps: int = 200
    log_steps: int = 10
    bf16: bool = True
    grad_clip: float = 1.0
    seed: int = 42


def build_approach2_torch_modules():
    """Lazily define PyTorch Approach 2 modules so non-torch tools can import comparison helpers."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class FlatF32MemoryBank(nn.Module):
        """Non-trainable flat f32 memory bank queried via exact cosine top-k."""

        def __init__(
            self,
            keys: torch.Tensor,
            values: Optional[torch.Tensor] = None,
            active_mask: Optional[torch.Tensor] = None,
        ) -> None:
            super().__init__()
            if keys.ndim != 2:
                raise ValueError(f"Expected 2D keys [N, D], got {tuple(keys.shape)}")
            if not torch.isfinite(keys).all():
                raise ValueError("Non-finite values in memory bank keys")
            norm_keys = F.normalize(keys.float(), p=2, dim=-1)
            self.register_buffer("keys", norm_keys, persistent=False)
            vals = values.float() if values is not None else norm_keys
            if not torch.isfinite(vals).all():
                raise ValueError("Non-finite values in memory bank values")
            self.register_buffer("values", vals, persistent=False)
            if active_mask is None:
                mask = torch.ones(keys.size(0), dtype=torch.bool)
            else:
                mask = torch.as_tensor(active_mask, dtype=torch.bool)
            self.register_buffer("active_mask", mask, persistent=False)

        @classmethod
        def from_f32_file(
            cls,
            keys_path: Path,
            dim: int,
            values_path: Optional[Path] = None,
            val_dim: Optional[int] = None,
            active_mask: Optional[Sequence[bool]] = None,
        ) -> "FlatF32MemoryBank":
            keys_np = read_f32_matrix(keys_path, dim=dim)
            keys_t = torch.from_numpy(keys_np.copy())
            vals_t = None
            if values_path is not None:
                v_np = read_f32_matrix(
                    values_path, dim=val_dim or dim, expected_rows=keys_np.shape[0]
                )
                vals_t = torch.from_numpy(v_np.copy())
            mask_t = (
                torch.tensor(list(active_mask), dtype=torch.bool)
                if active_mask is not None
                else None
            )
            return cls(keys_t, vals_t, mask_t)

        def retrieve(
            self,
            query_vecs: torch.Tensor,
            top_k: int = 8,
            shuffle_indices: bool = False,
        ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            """Retrieve top-k eligible memory values for normalized query_vecs [B, d_mem].

            Enforces active_mask strictly BEFORE topk and bounds k by eligible count.
            Returns empty [B, 0, d_val] tensors when zero entries are eligible.
            """
            bsz = query_vecs.size(0)
            q = F.normalize(query_vecs.float(), p=2, dim=-1)
            eligible_idx = torch.nonzero(self.active_mask, as_tuple=False).squeeze(-1)
            n_elig = int(eligible_idx.numel())
            if n_elig == 0 or top_k <= 0:
                empty_vals = self.values.new_zeros((bsz, 0, self.values.size(-1)))
                empty_scores = q.new_zeros((bsz, 0))
                empty_idx = eligible_idx.new_zeros((bsz, 0))
                return empty_vals, empty_scores, empty_idx

            k = min(top_k, n_elig)
            with torch.no_grad():
                if shuffle_indices:
                    perm = torch.randint(0, n_elig, (bsz, k), device=eligible_idx.device)
                    top_idx = eligible_idx[perm]
                elif n_elig == self.keys.size(0):
                    scores = torch.matmul(q, self.keys.transpose(0, 1))  # [B, N]
                    _, top_idx = torch.topk(scores, k=k, dim=-1)
                else:
                    elig_keys = self.keys[eligible_idx]
                    scores = torch.matmul(q, elig_keys.transpose(0, 1))  # [B, N_elig]
                    _, rel_idx = torch.topk(scores, k=k, dim=-1)
                    top_idx = eligible_idx[rel_idx]
            top_keys = self.keys[top_idx]  # [B, K, d_mem]
            top_scores = (q.unsqueeze(1) * top_keys).sum(dim=-1) * 10.0  # [B, K], differentiable
            retrieved = self.values[top_idx]  # [B, K, d_val]
            return retrieved, top_scores, top_idx

    class MidLayerQueryHead(nn.Module):
        """Projects mid-layer decoder hidden state [B, T, d_model] -> normalized query [B, d_mem]."""

        def __init__(self, d_model: int, d_mem: int) -> None:
            super().__init__()
            self.norm = nn.LayerNorm(d_model)
            self.proj = nn.Sequential(
                nn.Linear(d_model, d_model // 2),
                nn.GELU(),
                nn.Linear(d_model // 2, d_mem, bias=False),
            )

        def forward(
            self,
            hidden_states: torch.Tensor,
            attention_mask: Optional[torch.Tensor] = None,
            query_mask: Optional[torch.Tensor] = None,
        ) -> torch.Tensor:
            h = self.norm(hidden_states.to(self.norm.weight.dtype))
            active_mask = query_mask if query_mask is not None else attention_mask
            if active_mask is not None and active_mask.shape[1] == h.shape[1]:
                mask = active_mask.unsqueeze(-1).to(h.dtype)
                pooled = (h * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-6)
            else:
                pooled = h.mean(dim=1)
            q = self.proj(pooled)
            return F.normalize(q.float(), p=2, dim=-1)

    class ZeroInitMemoryCrossAttention(nn.Module):
        """Gated cross-attention memory block with exact zero-initialized gate.

        At initialization: gate == 0.0 -> tanh(gate) == 0.0 -> output == hidden_states
        (exact identity preservation for the frozen base decoder).
        """

        def __init__(self, d_model: int, d_mem: int, num_heads: int = 8) -> None:
            super().__init__()
            if d_model % num_heads != 0:
                raise ValueError(f"d_model ({d_model}) must be divisible by num_heads ({num_heads})")
            self.d_model = d_model
            self.num_heads = num_heads
            self.head_dim = d_model // num_heads

            self.q_norm = nn.LayerNorm(d_model)
            self.mem_norm = nn.LayerNorm(d_mem)
            self.q_proj = nn.Linear(d_model, d_model, bias=False)
            self.k_proj = nn.Linear(d_mem, d_model, bias=False)
            self.v_proj = nn.Linear(d_mem, d_model, bias=False)
            self.o_proj = nn.Linear(d_model, d_model, bias=False)
            # Zero-initialized scalar gate -> step-0 identity preservation
            self.gate = nn.Parameter(torch.zeros(1))

        def forward(
            self,
            hidden_states: torch.Tensor,
            memory_values: torch.Tensor,
            memory_scores: Optional[torch.Tensor] = None,
            return_attn_logits: bool = False,
        ):
            bsz, seq_len, _ = hidden_states.shape
            k_len = memory_values.size(1)
            w_dtype = self.q_norm.weight.dtype
            hidden_w = hidden_states.to(w_dtype)
            mem = memory_values.to(self.mem_norm.weight.dtype)

            q = self.q_proj(self.q_norm(hidden_w))
            k = self.k_proj(self.mem_norm(mem))
            v = self.v_proj(self.mem_norm(mem))

            q = q.view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
            k = k.view(bsz, k_len, self.num_heads, self.head_dim).transpose(1, 2)
            v = v.view(bsz, k_len, self.num_heads, self.head_dim).transpose(1, 2)

            attn_bias = (
                F.log_softmax(memory_scores, dim=-1)[:, None, None, :].to(q.dtype)
                if memory_scores is not None
                else None
            )
            if return_attn_logits:
                scale = 1.0 / math.sqrt(self.head_dim)
                attn_logits = torch.matmul(q, k.transpose(-2, -1)) * scale
                if attn_bias is not None:
                    attn_logits = attn_logits + attn_bias
                attn_weights = F.softmax(attn_logits.float(), dim=-1).to(v.dtype)
                attn_out = torch.matmul(attn_weights, v)
            else:
                attn_logits = None
                if attn_bias is not None:
                    attn_out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_bias)
                else:
                    attn_out = F.scaled_dot_product_attention(q, k, v)
            attn_out = (
                attn_out.transpose(1, 2).contiguous().view(bsz, seq_len, self.d_model)
            )
            delta = self.o_proj(attn_out)
            fused = hidden_states + (torch.tanh(self.gate).to(delta.dtype) * delta).to(
                hidden_states.dtype
            )
            if return_attn_logits:
                return fused, attn_logits
            return fused

    class MindfallApproach2Model(nn.Module):
        """Frozen decoder grafted with mid-layer query heads + zero-init cross-attention."""

        def __init__(
            self,
            base_decoder: nn.Module,
            decoder_layers: nn.ModuleList,
            d_model: int,
            d_mem: int,
            tap_layers: Sequence[int],
            num_heads: int = 8,
            top_k: int = 8,
            memory_bank: Optional[FlatF32MemoryBank] = None,
        ) -> None:
            super().__init__()
            self.base_decoder = base_decoder
            self.d_model = d_model
            self.d_mem = d_mem
            self.top_k = top_k
            self.memory_bank = memory_bank

            # Freeze ALL parameters of the base decoder
            for p in self.base_decoder.parameters():
                p.requires_grad = False

            n_layers = len(decoder_layers)
            if not tap_layers:
                raise ValueError("tap_layers must be non-empty")
            invalid_taps = [idx for idx in tap_layers if not (0 <= idx < n_layers)]
            if invalid_taps:
                raise ValueError(
                    f"Requested tap_layers {invalid_taps} out of bounds for decoder with {n_layers} layers"
                )
            self.tap_layers = sorted(set(tap_layers))

            self.query_heads = nn.ModuleDict(
                {str(i): MidLayerQueryHead(d_model, d_mem) for i in self.tap_layers}
            )
            self.cross_attn_blocks = nn.ModuleDict(
                {
                    str(i): ZeroInitMemoryCrossAttention(d_model, d_mem, num_heads=num_heads)
                    for i in self.tap_layers
                }
            )

            self._current_attention_mask: Optional[torch.Tensor] = None
            self._current_query_mask: Optional[torch.Tensor] = None
            self._current_answer_mask: Optional[torch.Tensor] = None
            self._current_gold_bank_indices: Optional[torch.Tensor] = None
            self._include_gold_in_topk: bool = False
            self._in_generate: bool = False
            self._ablation_mode: str = "learned"
            self._cached_gen_retrieval: Dict[int, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
            self._last_retrieved_indices: Dict[int, torch.Tensor] = {}
            self._last_free_retrieved_indices: Dict[int, torch.Tensor] = {}
            self._last_query_vecs: Dict[int, torch.Tensor] = {}
            self._last_attn_logits: Dict[int, torch.Tensor] = {}
            self._hooks: List[Any] = []
            for layer_idx in self.tap_layers:
                handle = decoder_layers[layer_idx].register_forward_hook(
                    self._make_layer_hook(layer_idx)
                )
                self._hooks.append(handle)

        def assert_base_decoder_frozen(self) -> None:
            unfrozen = [
                n for n, p in self.base_decoder.named_parameters() if p.requires_grad
            ]
            if unfrozen:
                raise AssertionError(
                    f"Base decoder parameters must stay frozen, found trainable: {unfrozen[:5]}"
                )

        def set_memory_bank(self, bank: FlatF32MemoryBank) -> None:
            self.memory_bank = bank

        def trainable_adapter_state_dict(self) -> Dict[str, torch.Tensor]:
            state: Dict[str, torch.Tensor] = {}
            for k, v in self.query_heads.state_dict().items():
                state[f"query_heads.{k}"] = v.detach().cpu().contiguous()
            for k, v in self.cross_attn_blocks.state_dict().items():
                state[f"cross_attn_blocks.{k}"] = v.detach().cpu().contiguous()
            return state

        def load_adapter_state_dict(self, state: Dict[str, torch.Tensor]) -> None:
            q_state = {
                k[len("query_heads.") :]: v
                for k, v in state.items()
                if k.startswith("query_heads.")
            }
            c_state = {
                k[len("cross_attn_blocks.") :]: v
                for k, v in state.items()
                if k.startswith("cross_attn_blocks.")
            }
            self.query_heads.load_state_dict(q_state, strict=True)
            self.cross_attn_blocks.load_state_dict(c_state, strict=True)

        def _make_layer_hook(self, layer_idx: int):
            key = str(layer_idx)

            def hook(_module, _inputs, output):
                if self.memory_bank is None or self._ablation_mode == "disabled":
                    return output
                if isinstance(output, tuple):
                    hidden = output[0]
                    rest = output[1:]
                else:
                    hidden = output
                    rest = None

                if self._in_generate and layer_idx in self._cached_gen_retrieval:
                    mem_vals, top_scores, top_idx = self._cached_gen_retrieval[layer_idx]
                else:
                    q_vec = self.query_heads[key](
                        hidden,
                        attention_mask=self._current_attention_mask,
                        query_mask=self._current_query_mask,
                    )
                    self._last_query_vecs[layer_idx] = q_vec
                    mem_vals, top_scores, top_idx = self.memory_bank.retrieve(
                        q_vec,
                        top_k=self.top_k,
                        shuffle_indices=(self._ablation_mode == "shuffled"),
                    )
                    self._last_free_retrieved_indices[layer_idx] = top_idx.detach()
                    # Phase-1 retrieval warmup: include ELIGIBLE gold slot in top-k during
                    # training ONLY (never during eval(), generate(), or for inactive rows).
                    if (
                        self.training
                        and not self._in_generate
                        and self._include_gold_in_topk
                        and self._current_gold_bank_indices is not None
                        and top_idx.size(1) > 0
                    ):
                        n_bank = self.memory_bank.keys.size(0)
                        patched_idx = top_idx.clone()
                        changed = False
                        for bi in range(patched_idx.size(0)):
                            g_id = int(self._current_gold_bank_indices[bi].item())
                            if (
                                0 <= g_id < n_bank
                                and bool(self.memory_bank.active_mask[g_id].item())
                                and not (patched_idx[bi] == g_id).any()
                            ):
                                patched_idx[bi, -1] = g_id
                                changed = True
                        if changed:
                            top_idx = patched_idx
                            top_keys = self.memory_bank.keys[top_idx]
                            top_scores = (q_vec.unsqueeze(1) * top_keys).sum(dim=-1) * 10.0
                            mem_vals = self.memory_bank.values[top_idx]

                    self._last_retrieved_indices[layer_idx] = top_idx.detach()
                    if self._in_generate:
                        self._cached_gen_retrieval[layer_idx] = (
                            mem_vals.detach(),
                            top_scores.detach(),
                            top_idx.detach(),
                        )

                if mem_vals.size(1) == 0:
                    return output

                want_attn_logits = (
                    self.training
                    and not self._in_generate
                    and self._current_gold_bank_indices is not None
                )
                if want_attn_logits:
                    fused, attn_logits = self.cross_attn_blocks[key](
                        hidden, mem_vals, memory_scores=top_scores, return_attn_logits=True
                    )
                    # Keep full per-position head-averaged logits [B, T, K] so compute_aux_attn_loss
                    # supervises every shifted answer-prediction position causally!
                    self._last_attn_logits[layer_idx] = attn_logits.float().mean(dim=1)
                else:
                    fused = self.cross_attn_blocks[key](
                        hidden, mem_vals, memory_scores=top_scores
                    )

                if rest is not None:
                    return (fused,) + rest
                return fused

            return hook

        def generate(self, *args, **kwargs):
            self._current_attention_mask = kwargs.get("attention_mask")
            self._current_query_mask = None
            self._current_answer_mask = None
            self._current_gold_bank_indices = None
            self._include_gold_in_topk = False
            self._in_generate = True
            self._cached_gen_retrieval.clear()
            self._last_retrieved_indices.clear()
            self._last_free_retrieved_indices.clear()
            self._last_query_vecs.clear()
            self._last_attn_logits.clear()
            try:
                return self.base_decoder.generate(*args, **kwargs)
            finally:
                self._in_generate = False
                self._cached_gen_retrieval.clear()
                self._current_attention_mask = None

        def forward(
            self,
            input_ids: torch.Tensor,
            attention_mask: Optional[torch.Tensor] = None,
            labels: Optional[torch.Tensor] = None,
            query_mask: Optional[torch.Tensor] = None,
            answer_mask: Optional[torch.Tensor] = None,
            gold_bank_indices: Optional[torch.Tensor] = None,
            include_gold_in_topk: bool = False,
        ):
            self._current_attention_mask = attention_mask
            self._current_query_mask = query_mask
            self._current_answer_mask = answer_mask
            self._current_gold_bank_indices = gold_bank_indices
            self._include_gold_in_topk = include_gold_in_topk
            self._last_retrieved_indices.clear()
            self._last_free_retrieved_indices.clear()
            self._last_query_vecs.clear()
            self._last_attn_logits.clear()
            try:
                return self.base_decoder(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=labels,
                )
            finally:
                self._current_attention_mask = None
                self._current_query_mask = None
                self._current_answer_mask = None
                self._current_gold_bank_indices = None
                self._include_gold_in_topk = False

        def compute_aux_query_loss(
            self,
            gold_bank_indices: torch.Tensor,
            temperature: float = 0.07,
            num_random_negatives: int = 128,
        ) -> Tuple[Optional[torch.Tensor], float]:
            """Query-to-key InfoNCE loss over strictly eligible (active_mask) bank entries."""
            if self.memory_bank is None or not self._last_query_vecs:
                return None, 0.0
            n_bank = self.memory_bank.keys.size(0)
            in_bounds = (gold_bank_indices >= 0) & (gold_bank_indices < n_bank)
            clamped = gold_bank_indices.clamp(0, max(0, n_bank - 1))
            active_ok = self.memory_bank.active_mask[clamped]
            valid_mask = in_bounds & active_ok
            if not valid_mask.any():
                return None, 0.0
            valid_pos = torch.nonzero(valid_mask, as_tuple=False).squeeze(-1)
            pos_idx = gold_bank_indices[valid_pos]

            # Deduplicate positive bank IDs so identical gold rows never act as false in-batch negatives
            unique_pos_list: List[int] = []
            pos_to_cand: Dict[int, int] = {}
            target_list: List[int] = []
            for gid in pos_idx.detach().cpu().tolist():
                if gid not in pos_to_cand:
                    pos_to_cand[gid] = len(unique_pos_list)
                    unique_pos_list.append(gid)
                target_list.append(pos_to_cand[gid])

            unique_pos_t = torch.tensor(unique_pos_list, dtype=torch.long, device=pos_idx.device)
            pos_keys = self.memory_bank.keys[unique_pos_t].float()  # [U, D]

            # Sample random negatives STRICTLY from active_mask eligible indices, excluding positives
            pos_set = set(unique_pos_list)
            elig_indices = torch.nonzero(self.memory_bank.active_mask, as_tuple=False).squeeze(-1)
            n_elig = int(elig_indices.numel())
            n_neg = min(num_random_negatives, max(0, n_elig - len(pos_set)))
            neg_list: List[int] = []
            if n_neg > 0 and n_elig > 0:
                raw_rel = torch.randint(0, n_elig, (n_neg * 2 + 16,), device=elig_indices.device)
                for cand in elig_indices[raw_rel].detach().cpu().tolist():
                    if cand not in pos_set:
                        neg_list.append(cand)
                        if len(neg_list) >= n_neg:
                            break
            if neg_list:
                neg_idx = torch.tensor(neg_list, dtype=torch.long, device=pos_keys.device)
                neg_keys = self.memory_bank.keys[neg_idx].float()
                cand_keys = torch.cat([pos_keys, neg_keys], dim=0)
            else:
                cand_keys = pos_keys
            targets = torch.tensor(target_list, dtype=torch.long, device=pos_keys.device)

            tap_losses = []
            tap_accs = []
            for layer_idx in self.tap_layers:
                q_all = self._last_query_vecs.get(layer_idx)
                if q_all is None:
                    continue
                q = q_all[valid_pos].float()  # [M, D]
                logits = torch.matmul(q, cand_keys.transpose(0, 1)) / temperature
                tap_losses.append(F.cross_entropy(logits, targets))
                preds = logits.argmax(dim=-1)
                tap_accs.append(float((preds == targets).float().mean().item()))

            if not tap_losses:
                return None, 0.0
            return torch.stack(tap_losses).mean(), float(sum(tap_accs) / len(tap_accs))

        def compute_aux_attn_loss(
            self,
            gold_bank_indices: torch.Tensor,
            answer_mask: Optional[torch.Tensor] = None,
        ) -> Tuple[Optional[torch.Tensor], float, float, float]:
            """Per-prediction-position cross-attention supervision over shifted answer_mask.

            Returns (loss, cond_acc, e2e_acc, first_tok_acc):
            - cond_acc: slot accuracy conditioned on gold being in top-k
            - e2e_acc: slot accuracy across all eligible gold rows (misses count as 0)
            - first_tok_acc: slot accuracy at the first answer-prediction position (prompt-only!)
            """
            if not self._last_attn_logits or not self._last_retrieved_indices:
                return None, 0.0, 0.0, 0.0
            n_bank = self.memory_bank.keys.size(0) if self.memory_bank is not None else 0
            pos_losses = []
            cond_correct = 0
            cond_total = 0
            e2e_total = 0
            first_correct = 0
            first_total = 0
            for layer_idx in self.tap_layers:
                logits_btk = self._last_attn_logits.get(layer_idx)
                top_idx_b = self._last_retrieved_indices.get(layer_idx)
                if logits_btk is None or top_idx_b is None:
                    continue
                bsz, seq_len, _k_len = logits_btk.shape
                for bi in range(bsz):
                    g_id = int(gold_bank_indices[bi].item())
                    if g_id < 0 or (self.memory_bank is not None and (g_id >= n_bank or not bool(self.memory_bank.active_mask[g_id].item()))):
                        continue
                    e2e_total += 1
                    matches = torch.nonzero(top_idx_b[bi] == g_id, as_tuple=False).squeeze(-1)
                    if matches.numel() == 0:
                        continue
                    target_slot = int(matches[0].item())
                    if answer_mask is not None and answer_mask.shape[1] == seq_len:
                        pos_idx = torch.nonzero(answer_mask[bi] > 0, as_tuple=False).squeeze(-1)
                    else:
                        pos_idx = torch.arange(seq_len, device=logits_btk.device)
                    if pos_idx.numel() == 0:
                        continue
                    sel_logits = logits_btk[bi, pos_idx, :]  # [P, K]
                    targets = torch.full(
                        (sel_logits.size(0),),
                        target_slot,
                        dtype=torch.long,
                        device=sel_logits.device,
                    )
                    pos_losses.append(F.cross_entropy(sel_logits, targets))
                    preds = sel_logits.argmax(dim=-1)
                    cond_correct += int((preds == target_slot).sum().item())
                    cond_total += int(preds.numel())
                    first_total += 1
                    if int(preds[0].item()) == target_slot:
                        first_correct += 1
            if not pos_losses:
                return None, 0.0, 0.0, 0.0
            cond_acc = float(cond_correct / max(1, cond_total))
            e2e_acc = float(cond_correct / max(1, cond_total)) * float(first_total / max(1, e2e_total))
            first_acc = float(first_correct / max(1, first_total))
            return torch.stack(pos_losses).mean(), cond_acc, e2e_acc, first_acc

        def compute_free_retrieval_hit_rate(self, gold_bank_indices: torch.Tensor) -> float:
            """Fraction of eligible gold rows retrieved in live top-k BEFORE Phase-1 patching."""
            if not self._last_free_retrieved_indices:
                return 0.0
            hits = 0
            total = 0
            n_bank = self.memory_bank.keys.size(0) if self.memory_bank is not None else 0
            for layer_idx in self.tap_layers:
                top_idx_b = self._last_free_retrieved_indices.get(layer_idx)
                if top_idx_b is None:
                    continue
                for bi in range(top_idx_b.size(0)):
                    g_id = int(gold_bank_indices[bi].item())
                    if g_id < 0 or (self.memory_bank is not None and (g_id >= n_bank or not bool(self.memory_bank.active_mask[g_id].item()))):
                        continue
                    total += 1
                    if bool((top_idx_b[bi] == g_id).any().item()):
                        hits += 1
            return float(hits / max(1, total))

    class TinySyntheticDecoderLayer(nn.Module):
        def __init__(self, d_model: int) -> None:
            super().__init__()
            self.norm = nn.LayerNorm(d_model)
            self.ffn = nn.Sequential(
                nn.Linear(d_model, d_model * 2),
                nn.GELU(),
                nn.Linear(d_model * 2, d_model),
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x + self.ffn(self.norm(x))

    class TinySyntheticDecoderLM(nn.Module):
        def __init__(self, vocab_size: int = 256, d_model: int = 64, n_layers: int = 4) -> None:
            super().__init__()
            self.embed = nn.Embedding(vocab_size, d_model)
            self.layers = nn.ModuleList(
                [TinySyntheticDecoderLayer(d_model) for _ in range(n_layers)]
            )
            self.lm_head = nn.Linear(d_model, vocab_size)
            self.config = type(
                "Cfg", (), {"hidden_size": d_model, "num_hidden_layers": n_layers}
            )()

        def forward(self, input_ids, attention_mask=None, labels=None):
            h = self.embed(input_ids)
            for layer in self.layers:
                h = layer(h)
            logits = self.lm_head(h)
            loss = None
            if labels is not None:
                shift_logits = logits[:, :-1, :].contiguous()
                shift_labels = labels[:, 1:].contiguous()
                loss = F.cross_entropy(
                    shift_logits.view(-1, shift_logits.size(-1)),
                    shift_labels.view(-1),
                    ignore_index=-100,
                )
            return type("LMOut", (), {"loss": loss, "logits": logits})()

    return (
        torch,
        nn,
        F,
        FlatF32MemoryBank,
        MidLayerQueryHead,
        ZeroInitMemoryCrossAttention,
        MindfallApproach2Model,
        TinySyntheticDecoderLM,
    )


def locate_decoder_layers(base_model: Any) -> Any:
    """Locate transformer decoder layers across Nemotron-Bolt/Gemma-4, Qwen3, and synthetic backbones."""
    if hasattr(base_model, "layers"):
        return base_model.layers
    if hasattr(base_model, "model"):
        if hasattr(base_model.model, "language_model") and hasattr(
            base_model.model.language_model, "layers"
        ):
            return base_model.model.language_model.layers
        if hasattr(base_model.model, "layers"):
            return base_model.model.layers
    if hasattr(base_model, "language_model"):
        lm = base_model.language_model
        if hasattr(lm, "layers"):
            return lm.layers
        if hasattr(lm, "model") and hasattr(lm.model, "layers"):
            return lm.model.layers
    raise AttributeError(
        f"Cannot locate decoder layers on model type {type(base_model).__name__}"
    )


def resolve_decoder_hidden_size(config: Any) -> int:
    """Resolve language-model hidden_size across text-only and multimodal HF configs."""
    if hasattr(config, "text_config") and hasattr(config.text_config, "hidden_size"):
        return int(config.text_config.hidden_size)
    if hasattr(config, "hidden_size"):
        return int(config.hidden_size)
    raise AttributeError(f"Cannot resolve hidden_size from config {type(config).__name__}")


def _token_f1(pred: str, gold: str) -> float:
    p_toks = pred.lower().split()
    g_toks = gold.lower().split()
    if not p_toks or not g_toks:
        return 1.0 if p_toks == g_toks else 0.0
    common = sum(min(p_toks.count(w), g_toks.count(w)) for w in set(p_toks) & set(g_toks))
    if common == 0:
        return 0.0
    prec = common / len(p_toks)
    rec = common / len(g_toks)
    return 2.0 * prec * rec / (prec + rec)


def compare_approach2_vs_approach1(
    gold_records: Sequence[Dict[str, Any]],
    approach1_preds: Sequence[Dict[str, Any]],
    approach2_preds: Sequence[Dict[str, Any]],
) -> Dict[str, Any]:
    """Head-to-head comparison of Approach 2 vs. Approach 1 on symbol fidelity, recall, and latency."""
    a1_map = {str(r.get("id", r.get("query_id", i))): r for i, r in enumerate(approach1_preds)}
    a2_map = {str(r.get("id", r.get("query_id", i))): r for i, r in enumerate(approach2_preds)}

    def eval_system(pred_map: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
        sym_scores: List[float] = []
        f1_scores: List[float] = []
        recall_scores: List[float] = []
        latencies: List[float] = []

        for i, gold in enumerate(gold_records):
            key = str(gold.get("id", gold.get("query_id", i)))
            pred = pred_map.get(key, {})
            raw_pred_text = str(pred.get("prediction") or pred.get("output") or "")
            # Answer-only extraction (strips <mem_result>, <mem_query>, etc.) so injected
            # evidence never inflates Approach 1 symbol fidelity or answer token F1!
            answer_only = extract_final_answer_text(raw_pred_text)
            expected_ans = str(gold.get("expected_answer", "") or "")

            # Exact-symbol fidelity (strict word-boundary match on answer prose only)
            syms = set(gold.get("expected_symbols", []) or [])
            if not syms and expected_ans:
                syms = extract_expected_symbols(expected_ans)
            if syms:
                sym_scores.append(
                    sum(1 for s in syms if _symbol_present_exact(s, answer_only)) / len(syms)
                )

            # Answer F1 (on answer prose only)
            if expected_ans:
                f1_scores.append(_token_f1(answer_only, expected_ans))

            # Memory recall@K if retrieved_ids & gold_ids are provided
            gold_ids = {str(x) for x in (gold.get("gold_ids") or [])}
            ret_ids = {str(x) for x in (pred.get("retrieved_ids") or [])}
            if gold_ids:
                recall_scores.append(len(gold_ids & ret_ids) / len(gold_ids))

            if pred.get("latency_ms") is not None:
                latencies.append(float(pred["latency_ms"]))

        return {
            "exact_symbol_fidelity": bootstrap_ci(sym_scores),
            "answer_token_f1": bootstrap_ci(f1_scores),
            "memory_recall": bootstrap_ci(recall_scores),
            "latency_p50_ms": round(float(np.percentile(latencies, 50)), 3) if latencies else None,
            "latency_p95_ms": round(float(np.percentile(latencies, 95)), 3) if latencies else None,
        }

    m1 = eval_system(a1_map)
    m2 = eval_system(a2_map)

    sym1 = m1["exact_symbol_fidelity"]["mean"]
    sym2 = m2["exact_symbol_fidelity"]["mean"]
    rec1 = m1["memory_recall"]["mean"]
    rec2 = m2["memory_recall"]["mean"]

    delta_sym = round(sym2 - sym1, 6) if (sym1 is not None and sym2 is not None) else None
    delta_rec = round(rec2 - rec1, 6) if (rec1 is not None and rec2 is not None) else None

    return {
        "examples": len(gold_records),
        "approach1": m1,
        "approach2": m2,
        "delta_approach2_minus_approach1": {
            "exact_symbol_fidelity": delta_sym,
            "memory_recall": delta_rec,
        },
        "runtime_note": (
            "Approach 1 deploys via standard GGUF + llama.cpp (in-process llama.h) "
            "with lossless exact-symbol preservation. Approach 2 requires a custom "
            "PyTorch/Rust runtime for mid-layer cross-attention memory injection."
        ),
    }


def format_comparison_markdown(report: Dict[str, Any]) -> str:
    a1 = report["approach1"]
    a2 = report["approach2"]

    def fmt(v: Any) -> str:
        return "n/a" if v is None else f"{v:.4f}"

    lines = [
        "# Mindfall P3 — Approach 2 vs. Approach 1 Head-to-Head Comparison",
        "",
        f"- **Examples:** `{report['examples']}`",
        "",
        "| Metric | Approach 1 (Native Memory-Loop) | Approach 2 (Cross-Attn Fusion) | Delta (A2 - A1) |",
        "|---|---:|---:|---:|",
        f"| Exact-symbol fidelity | {fmt(a1['exact_symbol_fidelity']['mean'])} | {fmt(a2['exact_symbol_fidelity']['mean'])} | {fmt(report['delta_approach2_minus_approach1']['exact_symbol_fidelity'])} |",
        f"| Memory recall | {fmt(a1['memory_recall']['mean'])} | {fmt(a2['memory_recall']['mean'])} | {fmt(report['delta_approach2_minus_approach1']['memory_recall'])} |",
        f"| Answer token F1 | {fmt(a1['answer_token_f1']['mean'])} | {fmt(a2['answer_token_f1']['mean'])} | — |",
        f"| Latency p50 (ms) | {fmt(a1['latency_p50_ms'])} | {fmt(a2['latency_p50_ms'])} | — |",
        f"| Latency p95 (ms) | {fmt(a1['latency_p95_ms'])} | {fmt(a2['latency_p95_ms'])} | — |",
        "",
        f"> {report['runtime_note']}",
        "",
    ]
    return "\n".join(lines)


def run_train(args: argparse.Namespace) -> Dict[str, Any]:
    (
        torch,
        nn,
        F,
        FlatF32MemoryBank,
        _MidLayerQueryHead,
        _ZeroInitMemoryCrossAttention,
        MindfallApproach2Model,
        TinySyntheticDecoderLM,
    ) = build_approach2_torch_modules()
    from safetensors.torch import save_file

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() and not args.cpu else "cpu"
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    drive_dir = Path(args.drive_dir) if args.drive_dir else None

    if args.synthetic_smoke:
        base = TinySyntheticDecoderLM(vocab_size=256, d_model=64, n_layers=4)
        layers = locate_decoder_layers(base)
        bank = FlatF32MemoryBank(torch.randn(32, args.mem_dim))
        model = MindfallApproach2Model(
            base_decoder=base,
            decoder_layers=layers,
            d_model=64,
            d_mem=args.mem_dim,
            tap_layers=[1, 3],
            num_heads=4,
            top_k=4,
            memory_bank=bank,
        ).to(device)
        model.assert_base_decoder_frozen()

        # Verify step-0 identity preservation against genuinely disabled baseline
        dummy_ids = torch.randint(1, 255, (2, 16), device=device)
        with torch.no_grad():
            model._ablation_mode = "disabled"
            base_logits = model(dummy_ids).logits
            model._ablation_mode = "learned"
            grafted_logits = model(dummy_ids).logits
            max_diff = float((base_logits - grafted_logits).abs().max().item())
        if max_diff > 1e-6:
            raise AssertionError(f"Zero-init identity check failed: max_diff={max_diff}")

        # Snapshot initial adapter weights to verify non-zero parameter updates
        init_q_params = {
            k: v.detach().clone() for k, v in model.query_heads.named_parameters()
        }
        init_c_params = {
            k: v.detach().clone() for k, v in model.cross_attn_blocks.named_parameters()
        }

        trainable = [p for p in model.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(trainable, lr=args.lr)
        losses = []
        q_grad_nonzero = False
        c_grad_nonzero = False
        for _step in range(max(3, args.max_steps if args.max_steps > 0 else 3)):
            opt.zero_grad(set_to_none=True)
            out = model(dummy_ids, labels=dummy_ids)
            loss = out.loss
            assert torch.isfinite(loss), "Non-finite Approach 2 loss"
            loss.backward()
            if any(
                p.grad is not None and float(p.grad.abs().max().item()) > 0.0
                for p in model.query_heads.parameters()
            ):
                q_grad_nonzero = True
            if any(
                p.grad is not None and float(p.grad.abs().max().item()) > 0.0
                for p in model.cross_attn_blocks.parameters()
            ):
                c_grad_nonzero = True
            torch.nn.utils.clip_grad_norm_(trainable, args.grad_clip)
            opt.step()
            losses.append(float(loss.item()))

        q_delta_norm = float(
            sum(
                float((v.detach() - init_q_params[k]).norm().item())
                for k, v in model.query_heads.named_parameters()
            )
        )
        c_delta_norm = float(
            sum(
                float((v.detach() - init_c_params[k]).norm().item())
                for k, v in model.cross_attn_blocks.named_parameters()
            )
        )

        model.assert_base_decoder_frozen()
        final_dir = output_dir / "final"
        final_dir.mkdir(parents=True, exist_ok=True)
        save_file(model.trainable_adapter_state_dict(), str(final_dir / "approach2_adapter.safetensors"))
        summary = {
            "status": "ok",
            "mode": "synthetic_smoke",
            "step0_identity_max_diff": max_diff,
            "steps": len(losses),
            "final_loss": losses[-1],
            "query_heads_grad_nonzero": q_grad_nonzero,
            "cross_attn_grad_nonzero": c_grad_nonzero,
            "query_heads_delta_norm": q_delta_norm,
            "cross_attn_delta_norm": c_delta_norm,
            "trainable_params": sum(p.numel() for p in trainable),
            "frozen_base_params": sum(p.numel() for p in base.parameters()),
        }
        (output_dir / "train_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        return summary

    # Fail-closed bank & training-data integrity checks BEFORE allocating 8B decoder!
    if not args.memory_bank_f32:
        raise ValueError("--memory-bank-f32 is required for Approach 2 training")
    bank_path = Path(args.memory_bank_f32)
    bank_bytes = bank_path.stat().st_size
    if bank_bytes == 0 or bank_bytes % (args.mem_dim * 4) != 0:
        raise ValueError(
            f"Memory bank {bank_path} size ({bank_bytes} bytes) is not a non-zero multiple of mem_dim*4 ({args.mem_dim * 4})"
        )
    bank = FlatF32MemoryBank.from_f32_file(bank_path, dim=args.mem_dim)
    n_bank = bank.keys.size(0)
    records = [rec for p in args.train_data for rec in iter_jsonl(Path(p))]
    if args.max_samples:
        records = records[: args.max_samples]
    bad_gold = [
        r.get("gold_bank_idx")
        for r in records
        if r.get("gold_bank_idx") is not None and not (0 <= int(r["gold_bank_idx"]) < n_bank)
    ]
    if bad_gold:
        raise ValueError(
            f"Found {len(bad_gold)} training records with gold_bank_idx out of bounds for bank size {n_bank}: sample={bad_gold[:5]}"
        )

    # Real HF training path (Nemotron-3.5-Bolt-E4B / Qwen3-4B / Gemma-4-E2B on Blackwell g4)
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    model_id = args.model
    tokenizer = AutoTokenizer.from_pretrained(model_id, use_fast=True)
    tokenizer.padding_side = "right"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    hf_cfg = AutoConfig.from_pretrained(model_id)
    arch_list = getattr(hf_cfg, "architectures", None) or []
    dtype = torch.bfloat16 if (args.bf16 and device == "cuda") else torch.float32
    if any("ConditionalGeneration" in a for a in arch_list):
        from transformers import AutoModelForImageTextToText

        base = AutoModelForImageTextToText.from_pretrained(
            model_id,
            torch_dtype=dtype,
            attn_implementation="eager",
        )
    else:
        base = AutoModelForCausalLM.from_pretrained(
            model_id,
            torch_dtype=dtype,
            attn_implementation="sdpa",
        )
    layers = locate_decoder_layers(base)
    d_model = resolve_decoder_hidden_size(base.config)
    tap_layers = [int(x) for x in args.tap_layers.split(",") if x.strip()]

    model = MindfallApproach2Model(
        base_decoder=base,
        decoder_layers=layers,
        d_model=d_model,
        d_mem=args.mem_dim,
        tap_layers=tap_layers,
        num_heads=args.num_heads,
        top_k=args.top_k,
        memory_bank=bank,
    ).to(device)
    model.assert_base_decoder_frozen()

    # Step-0 identity gate on production decoder (disabled vs learned at gate=0.0)
    with torch.no_grad():
        sample_ids = tokenizer("Mindfall identity gate.", return_tensors="pt")["input_ids"].to(device)
        model.eval()
        model._ablation_mode = "disabled"
        ref_logits = model(sample_ids).logits.float()
        model._ablation_mode = "learned"
        got_logits = model(sample_ids).logits.float()
        step0_diff = float((ref_logits - got_logits).abs().max().item())
        if step0_diff > 1e-6:
            raise AssertionError(f"Production step-0 identity check failed: max_diff={step0_diff}")
        print(f"[approach2] step-0 identity verified: max_diff={step0_diff:.2e}", flush=True)

    init_q_params = {
        k: v.detach().cpu().float().clone() for k, v in model.query_heads.named_parameters()
    }
    init_c_params = {
        k: v.detach().cpu().float().clone()
        for k, v in model.cross_attn_blocks.named_parameters()
    }
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=args.weight_decay)

    global_step = 0
    losses: List[float] = []
    aux_losses: List[float] = []
    aux_accs: List[float] = []
    t0 = time.time()
    model.train()

    for epoch in range(args.epochs):
        rng = random.Random(args.seed + epoch)
        rng.shuffle(records)
        optimizer.zero_grad(set_to_none=True)
        accum = 0
        for start in range(0, len(records), args.batch_size):
            if args.max_steps > 0 and global_step >= args.max_steps:
                break
            batch_recs = records[start : start + args.batch_size]
            texts = []
            prompt_texts = []
            for r in batch_recs:
                if r.get("messages") and isinstance(r["messages"], list):
                    msgs = r["messages"]
                    # Keep ALL preceding turns and strip ONLY the final supervised assistant response
                    last_asst = None
                    for mi in range(len(msgs) - 1, -1, -1):
                        if str(msgs[mi].get("role", "")).lower() == "assistant":
                            last_asst = mi
                            break
                    prompt_msgs = msgs[:last_asst] if last_asst is not None else msgs
                    if hasattr(tokenizer, "apply_chat_template") and getattr(
                        tokenizer, "chat_template", None
                    ):
                        try:
                            full_s = str(
                                tokenizer.apply_chat_template(
                                    msgs,
                                    tokenize=False,
                                    add_generation_prompt=False,
                                    enable_thinking=False,
                                )
                            )
                            prompt_s = str(
                                tokenizer.apply_chat_template(
                                    prompt_msgs,
                                    tokenize=False,
                                    add_generation_prompt=True,
                                    enable_thinking=False,
                                )
                            )
                        except TypeError:
                            full_s = str(
                                tokenizer.apply_chat_template(
                                    msgs, tokenize=False, add_generation_prompt=False
                                )
                            )
                            prompt_s = str(
                                tokenizer.apply_chat_template(
                                    prompt_msgs, tokenize=False, add_generation_prompt=True
                                )
                            )
                    else:
                        full_s = "\n".join(
                            f"{m.get('role', 'user')}: {m.get('content', '')}" for m in msgs
                        )
                        prompt_s = (
                            "\n".join(
                                f"{m.get('role', 'user')}: {m.get('content', '')}"
                                for m in prompt_msgs
                            )
                            + "\nassistant:"
                        )
                    texts.append(full_s)
                    prompt_texts.append(prompt_s)
                else:
                    s = str(r.get("text") or r.get("query_text") or "")
                    texts.append(s)
                    prompt_texts.append(s)

            enc = tokenizer(
                texts,
                padding=True,
                truncation=True,
                max_length=args.max_seq_len,
                return_tensors="pt",
            )
            p_enc = tokenizer(
                prompt_texts,
                padding=False,
                truncation=True,
                max_length=args.max_seq_len,
            )
            input_ids = enc["input_ids"].to(device)
            attention_mask = enc["attention_mask"].to(device)
            labels = input_ids.clone()
            labels[attention_mask == 0] = -100

            # Build strict causal prompt-only query_mask via exact token-prefix verification,
            # mask prompt tokens to -100 in labels (rejecting truncated empty-answer rows),
            # and shift answer_mask by 1 token to align with causal LM prediction positions!
            query_mask = torch.zeros_like(attention_mask)
            for bi, p_ids in enumerate(p_enc["input_ids"]):
                seq_len_i = int(attention_mask[bi].sum().item())
                full_ids_i = input_ids[bi, :seq_len_i].detach().cpu().tolist()
                # Exact longest common token prefix between prompt and full sequence
                lcp = 0
                max_cmp = min(len(p_ids), seq_len_i)
                while lcp < max_cmp and full_ids_i[lcp] == p_ids[lcp]:
                    lcp += 1
                p_len = lcp if lcp > 0 else min(len(p_ids), seq_len_i)
                query_mask[bi, :p_len] = 1
                if p_len < seq_len_i:
                    labels[bi, :p_len] = -100
                else:
                    # Truncation removed the entire answer — mask out completely!
                    labels[bi, :] = -100
            if not (labels != -100).any():
                continue
            answer_mask = torch.zeros_like(attention_mask)
            answer_mask[:, :-1] = (labels[:, 1:] != -100).long()

            g_indices = torch.tensor(
                [
                    int(r["gold_bank_idx"])
                    if r.get("gold_bank_idx") is not None
                    else -1
                    for r in batch_recs
                ],
                dtype=torch.long,
                device=device,
            )
            in_phase1 = global_step < getattr(args, "phase1_warmup_steps", 0)
            aux_attn_w = getattr(args, "aux_attn_loss_weight", 0.0)
            pass_gold = g_indices if (in_phase1 or aux_attn_w > 0.0) else None

            if args.bf16 and device == "cuda":
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    out = model(
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                        labels=labels,
                        query_mask=query_mask,
                        answer_mask=answer_mask,
                        gold_bank_indices=pass_gold,
                        include_gold_in_topk=in_phase1,
                    )
            else:
                out = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=labels,
                    query_mask=query_mask,
                    answer_mask=answer_mask,
                    gold_bank_indices=pass_gold,
                    include_gold_in_topk=in_phase1,
                )
            loss = out.loss
            if loss is None or not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite Approach 2 loss at step {global_step}")
            aux_val = 0.0
            aux_acc = 0.0
            if args.aux_query_loss_weight > 0.0:
                aux_loss, aux_acc = model.compute_aux_query_loss(g_indices)
                if aux_loss is not None:
                    if not torch.isfinite(aux_loss):
                        raise RuntimeError(f"Non-finite aux_query_loss at step {global_step}")
                    aux_val = float(aux_loss.item())
                    loss = loss + args.aux_query_loss_weight * aux_loss
            aux_attn_val = 0.0
            attn_cond_acc = 0.0
            attn_e2e_acc = 0.0
            first_tok_acc = 0.0
            if aux_attn_w > 0.0:
                aux_attn_loss, attn_cond_acc, attn_e2e_acc, first_tok_acc = (
                    model.compute_aux_attn_loss(g_indices, answer_mask=answer_mask)
                )
                if aux_attn_loss is not None:
                    if not torch.isfinite(aux_attn_loss):
                        raise RuntimeError(f"Non-finite aux_attn_loss at step {global_step}")
                    aux_attn_val = float(aux_attn_loss.item())
                    loss = loss + aux_attn_w * aux_attn_loss
            free_hit = model.compute_free_retrieval_hit_rate(g_indices)
            (loss / args.grad_accum_steps).backward()
            accum += 1
            if accum >= args.grad_accum_steps:
                torch.nn.utils.clip_grad_norm_(trainable, args.grad_clip)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                accum = 0
                global_step += 1
                losses.append(float(loss.item()))
                aux_losses.append(aux_val)
                aux_accs.append(aux_acc)
                if global_step % args.log_steps == 0 or global_step == 1:
                    print(
                        json.dumps(
                            {
                                "step": global_step,
                                "phase": 1 if in_phase1 else 2,
                                "loss": round(losses[-1], 6),
                                "aux_loss": round(aux_val, 6),
                                "top1_bank_acc": round(aux_acc, 4),
                                "free_hit_rate": round(free_hit, 4),
                                "aux_attn_loss": round(aux_attn_val, 6),
                                "attn_cond_acc": round(attn_cond_acc, 4),
                                "attn_e2e_acc": round(attn_e2e_acc, 4),
                                "first_tok_attn_acc": round(first_tok_acc, 4),
                                "gates": {
                                    k: round(float(b.gate.item()), 6)
                                    for k, b in model.cross_attn_blocks.items()
                                },
                                "elapsed_s": round(time.time() - t0, 2),
                            }
                        ),
                        flush=True,
                    )
                if args.save_steps > 0 and global_step % args.save_steps == 0:
                    ckpt_dir = output_dir / f"checkpoint-{global_step}"
                    ckpt_dir.mkdir(parents=True, exist_ok=True)
                    save_file(
                        model.trainable_adapter_state_dict(),
                        str(ckpt_dir / "approach2_adapter.safetensors"),
                    )
                    if drive_dir is not None:
                        drive_dir.mkdir(parents=True, exist_ok=True)
                        dst = drive_dir / ckpt_dir.name
                        if dst.exists():
                            shutil.rmtree(dst)
                        shutil.copytree(ckpt_dir, dst)
        if accum > 0 and (args.max_steps <= 0 or global_step < args.max_steps):
            torch.nn.utils.clip_grad_norm_(trainable, args.grad_clip)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            accum = 0
            global_step += 1

    final_dir = output_dir / "final"
    final_dir.mkdir(parents=True, exist_ok=True)
    save_file(
        model.trainable_adapter_state_dict(),
        str(final_dir / "approach2_adapter.safetensors"),
    )
    q_delta_norm = float(
        sum(
            float((v.detach().cpu().float() - init_q_params[k]).norm().item())
            for k, v in model.query_heads.named_parameters()
        )
    )
    c_delta_norm = float(
        sum(
            float((v.detach().cpu().float() - init_c_params[k]).norm().item())
            for k, v in model.cross_attn_blocks.named_parameters()
        )
    )
    summary = {
        "status": "ok",
        "model_name": model_id,
        "tap_layers": model.tap_layers,
        "steps": global_step,
        "final_loss": losses[-1] if losses else None,
        "final_aux_loss": aux_losses[-1] if aux_losses else None,
        "final_top1_bank_acc": aux_accs[-1] if aux_accs else None,
        "aux_query_loss_weight": args.aux_query_loss_weight,
        "aux_attn_loss_weight": getattr(args, "aux_attn_loss_weight", 0.0),
        "phase1_warmup_steps": getattr(args, "phase1_warmup_steps", 0),
        "gates": {
            k: round(float(b.gate.item()), 6) for k, b in model.cross_attn_blocks.items()
        },
        "query_heads_delta_norm": round(q_delta_norm, 6),
        "cross_attn_delta_norm": round(c_delta_norm, 6),
        "trainable_params": sum(p.numel() for p in trainable),
        "frozen_base_params": sum(p.numel() for p in base.parameters()),
    }
    (output_dir / "train_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def run_eval_generate(args: argparse.Namespace) -> Dict[str, Any]:
    """Load Approach 2 adapter onto frozen base + flat f32 memory bank and run greedy generation."""
    (
        torch,
        _nn,
        _F,
        FlatF32MemoryBank,
        _MidLayerQueryHead,
        _ZeroInitMemoryCrossAttention,
        MindfallApproach2Model,
        _TinySyntheticDecoderLM,
    ) = build_approach2_torch_modules()
    from safetensors.torch import load_file
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    if not (args.adapter_path and args.eval_data and args.memory_bank_f32):
        raise ValueError(
            "--eval-generate requires --adapter-path, --eval-data, and --memory-bank-f32"
        )

    corpus_ids: List[Any] = []
    active_mask_list: Optional[List[bool]] = None
    if args.corpus_jsonl:
        active_mask_list = []
        for idx, rec in enumerate(iter_jsonl(Path(args.corpus_jsonl))):
            corpus_ids.append(rec.get("id", rec.get("chunk_id", idx)))
            active_mask_list.append(str(rec.get("state", "active")) == "active")

    bank_path = Path(args.memory_bank_f32)
    bank_bytes = bank_path.stat().st_size
    if bank_bytes == 0 or bank_bytes % (args.mem_dim * 4) != 0:
        raise ValueError(
            f"Memory bank {bank_path} size ({bank_bytes} bytes) is not a multiple of mem_dim*4 ({args.mem_dim * 4})"
        )
    if active_mask_list is not None and len(active_mask_list) != (bank_bytes // (args.mem_dim * 4)):
        raise ValueError(
            f"Corpus length ({len(active_mask_list)}) != memory bank rows ({bank_bytes // (args.mem_dim * 4)})"
        )

    device = "cuda" if torch.cuda.is_available() and not args.cpu else "cpu"
    model_id = args.model
    tokenizer = AutoTokenizer.from_pretrained(model_id, use_fast=True)
    tokenizer.padding_side = "right"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    hf_cfg = AutoConfig.from_pretrained(model_id)
    arch_list = getattr(hf_cfg, "architectures", None) or []
    dtype = torch.bfloat16 if (args.bf16 and device == "cuda") else torch.float32
    if any("ConditionalGeneration" in a for a in arch_list):
        from transformers import AutoModelForImageTextToText

        base = AutoModelForImageTextToText.from_pretrained(
            model_id,
            torch_dtype=dtype,
            attn_implementation="eager",
        )
    else:
        base = AutoModelForCausalLM.from_pretrained(
            model_id,
            torch_dtype=dtype,
            attn_implementation="sdpa",
        )

    layers = locate_decoder_layers(base)
    d_model = resolve_decoder_hidden_size(base.config)
    bank = FlatF32MemoryBank.from_f32_file(
        bank_path, dim=args.mem_dim, active_mask=active_mask_list
    )
    tap_layers = [int(x) for x in args.tap_layers.split(",") if x.strip()]

    model = MindfallApproach2Model(
        base_decoder=base,
        decoder_layers=layers,
        d_model=d_model,
        d_mem=args.mem_dim,
        tap_layers=tap_layers,
        num_heads=args.num_heads,
        top_k=args.top_k,
        memory_bank=bank,
    )
    adapter_state = load_file(str(Path(args.adapter_path)))
    model.load_adapter_state_dict(adapter_state)
    model.assert_base_decoder_frozen()
    model._ablation_mode = getattr(args, "eval_ablation", "learned")
    model = model.to(device).eval()

    eval_records = list(iter_jsonl(Path(args.eval_data)))
    if args.max_samples:
        eval_records = eval_records[: args.max_samples]

    out_preds_path = (
        Path(args.out_preds)
        if args.out_preds
        else Path(args.output_dir) / "approach2_preds.jsonl"
    )
    out_preds_path.parent.mkdir(parents=True, exist_ok=True)

    latencies: List[float] = []
    with open(out_preds_path, "w", encoding="utf-8") as out_fh:
        for idx, rec in enumerate(eval_records):
            rec_id = rec.get("id", rec.get("query_id", idx))
            msgs: List[Dict[str, str]] = []
            if getattr(args, "clean_qa", False):
                q_text = str(rec.get("query_text") or rec.get("prompt") or "")
                if not q_text and rec.get("messages"):
                    for m in rec["messages"]:
                        if str(m.get("role", "")).lower() == "user":
                            q_text = str(m.get("content", ""))
                            break
                msgs = [
                    {
                        "role": "system",
                        "content": (
                            "You are Mindfall, a coding and reasoning assistant backed by a neural memory bank. "
                            "Answer the user's question accurately, concisely, and preserve exact code symbols, "
                            "file paths, and facts."
                        ),
                    },
                    {"role": "user", "content": q_text},
                ]
            else:
                if rec.get("messages") and isinstance(rec["messages"], list):
                    for m in rec["messages"]:
                        role = str(m.get("role", "user")).lower()
                        if role == "assistant":
                            break
                        msgs.append({"role": role, "content": str(m.get("content", ""))})
                if not msgs:
                    q_text = str(rec.get("query_text") or rec.get("prompt") or "")
                    msgs.append({"role": "user", "content": q_text})

            if hasattr(tokenizer, "apply_chat_template") and getattr(
                tokenizer, "chat_template", None
            ):
                try:
                    prompt = str(
                        tokenizer.apply_chat_template(
                            msgs,
                            tokenize=False,
                            add_generation_prompt=True,
                            enable_thinking=False,
                        )
                    )
                except TypeError:
                    prompt = str(
                        tokenizer.apply_chat_template(
                            msgs, tokenize=False, add_generation_prompt=True
                        )
                    )
            else:
                prompt = "\n".join(f"{m['role']}: {m['content']}" for m in msgs) + "\nassistant: "

            enc = tokenizer(
                prompt,
                truncation=True,
                max_length=args.max_seq_len,
                return_tensors="pt",
            ).to(device)
            t0 = time.perf_counter()
            with torch.no_grad():
                out_ids = model.generate(
                    **enc,
                    max_new_tokens=args.max_new_tokens,
                    do_sample=False,
                    pad_token_id=tokenizer.eos_token_id,
                )
            lat_ms = (time.perf_counter() - t0) * 1000.0
            latencies.append(lat_ms)

            new_tokens = out_ids[0, enc["input_ids"].shape[1] :]
            pred_text = tokenizer.decode(new_tokens, skip_special_tokens=True)

            # Map retrieved bank row indices across tap layers to corpus chunk IDs
            seen_ids: List[Any] = []
            seen_set = set()
            for layer_idx in sorted(model._last_retrieved_indices.keys()):
                idx_tensor = model._last_retrieved_indices[layer_idx]
                for row_idx in idx_tensor[0].tolist():
                    mapped = (
                        corpus_ids[row_idx]
                        if corpus_ids and 0 <= row_idx < len(corpus_ids)
                        else row_idx
                    )
                    if mapped not in seen_set:
                        seen_set.add(mapped)
                        seen_ids.append(mapped)

            out_fh.write(
                json.dumps(
                    {
                        "id": rec_id,
                        "prediction": pred_text,
                        "retrieved_ids": seen_ids,
                        "latency_ms": round(lat_ms, 3),
                    }
                )
                + "\n"
            )

    summary = {
        "status": "ok",
        "mode": "eval_generate",
        "examples": len(eval_records),
        "out_preds": str(out_preds_path),
        "latency_p50_ms": round(float(np.percentile(latencies, 50)), 3) if latencies else None,
        "latency_p95_ms": round(float(np.percentile(latencies, 95)), 3) if latencies else None,
    }
    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Mindfall P3 Approach 2 Cross-Attention Fusion Trainer & Head-to-Head Evaluator"
    )
    p.add_argument("--eval-compare", action="store_true", help="Run head-to-head comparison vs Approach 1")
    p.add_argument("--eval-generate", action="store_true", help="Run greedy generation with Approach 2 adapter")
    p.add_argument("--adapter-path", type=str, default=None, help="Path to approach2_adapter.safetensors")
    p.add_argument("--eval-data", type=str, default=None, help="Eval JSONL for --eval-generate")
    p.add_argument("--corpus-jsonl", type=str, default=None, help="Corpus JSONL(.gz) for mapping bank indices to chunk IDs")
    p.add_argument("--max-new-tokens", type=int, default=256)
    p.add_argument("--clean-qa", action="store_true", help="Use XML-free clean Q&A prompt during --eval-generate")
    p.add_argument(
        "--eval-ablation",
        choices=["learned", "disabled", "shuffled"],
        default="learned",
        help="Memory ablation mode for --eval-generate",
    )
    p.add_argument("--aux-query-loss-weight", type=float, default=0.5, help="Query-to-key InfoNCE contrastive loss weight on MidLayerQueryHead")
    p.add_argument("--aux-attn-loss-weight", type=float, default=0.25, help="Per-position cross-attention gold-slot supervision weight on retrieval layers")
    p.add_argument("--phase1-warmup-steps", type=int, default=100, help="Phase-1 steps with eligible gold-slot inclusion before Phase-2 free retrieval")
    p.add_argument("--out-preds", type=str, default=None, help="Output predictions JSONL for --eval-generate")
    p.add_argument("--gold-eval", type=str, default=None)
    p.add_argument("--approach1-preds", type=str, default=None)
    p.add_argument("--approach2-preds", type=str, default=None)
    p.add_argument("--train-data", nargs="+", default=[])
    p.add_argument("--memory-bank-f32", type=str, default=None)
    p.add_argument("--output-dir", type=str, required=True)
    p.add_argument("--drive-dir", type=str, default=None)
    p.add_argument(
        "--model",
        "--model-name",
        dest="model",
        type=str,
        default=DEFAULT_PRIMARY_MODEL,
        help="HF model ID (default: nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-BF16)",
    )
    p.add_argument("--mem-dim", type=int, default=768)
    p.add_argument("--tap-layers", type=str, default="14,28")
    p.add_argument("--num-heads", type=int, default=8)
    p.add_argument("--top-k", type=int, default=8)
    p.add_argument("--max-seq-len", type=int, default=2048)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--grad-accum-steps", type=int, default=4)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--max-steps", type=int, default=-1)
    p.add_argument("--max-samples", type=int, default=None)
    p.add_argument("--save-steps", type=int, default=200)
    p.add_argument("--log-steps", type=int, default=10)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--bf16", action="store_true", default=True)
    p.add_argument("--no-bf16", dest="bf16", action="store_false")
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--synthetic-smoke", action="store_true")
    return p


def main() -> None:
    args = build_arg_parser().parse_args()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.eval_compare:
        if not (args.gold_eval and args.approach1_preds and args.approach2_preds):
            raise ValueError(
                "--eval-compare requires --gold-eval, --approach1-preds, and --approach2-preds"
            )
        gold = list(iter_jsonl(Path(args.gold_eval)))
        a1 = list(iter_jsonl(Path(args.approach1_preds)))
        a2 = list(iter_jsonl(Path(args.approach2_preds)))
        report = compare_approach2_vs_approach1(gold, a1, a2)
        (out_dir / "approach2_vs_approach1_report.json").write_text(
            json.dumps(report, indent=2), encoding="utf-8"
        )
        (out_dir / "approach2_vs_approach1_report.md").write_text(
            format_comparison_markdown(report), encoding="utf-8"
        )
        print(json.dumps(report, indent=2))
        return

    if args.eval_generate:
        summary = run_eval_generate(args)
        print(json.dumps(summary, indent=2))
        return

    summary = run_train(args)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
