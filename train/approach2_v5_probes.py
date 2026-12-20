#!/usr/bin/env python3
"""Approach 2 v5 — Trial 1: Frozen Representation Reconstruction Probes (P0 / P1 / P2).

Pinpoints WHERE literal value identity disappears in Approach 2 v4:
  - P0: unpooled layer-8 token states `[L, d_model]`
  - P1: span-pooled `[16, d_model]` states
  - P2: v4 `LatentSlotCompressor` exported `[16, 384]` states

Trains an identical lightweight 2-layer 4-head 256d query-conditioned byte/char
seq2seq probe on P0, P1, and P2 (strict `K=1` gold-only documents, no gold
offsets provided at inference) and prints an automatic bottleneck verdict +
recommended `--slot-mode` for Trial 3.

Zero-Python-on-MongrelDB contract: strictly offline flat JSONL(.gz) + safetensors.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from memory_protocol import iter_jsonl
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from memory_protocol import iter_jsonl

# Printable ASCII (32..126) + PAD(0), BOS(1), EOS(2), UNK(3)
CHAR_PAD = 0
CHAR_BOS = 1
CHAR_EOS = 2
CHAR_UNK = 3
CHAR_VOCAB_SIZE = 128


def encode_ascii_chars(text: str, max_len: int = 32) -> List[int]:
    ids = [CHAR_BOS]
    for ch in text[: max_len - 2]:
        o = ord(ch)
        ids.append(o if 32 <= o < 127 else CHAR_UNK)
    ids.append(CHAR_EOS)
    return ids


def decode_ascii_chars(ids: Sequence[int]) -> str:
    out: List[str] = []
    for i in ids:
        if i == CHAR_BOS or i == CHAR_PAD:
            continue
        if i == CHAR_EOS:
            break
        if 32 <= i < 127:
            out.append(chr(i))
    return "".join(out)


class V4LatentSlotCompressor(nn.Module):
    """Exact mirror of Approach 2 v4's `LatentSlotCompressor` state-dict structure."""

    def __init__(self, d_raw: int = 2560, d_kv: int = 384, num_slots: int = 16) -> None:
        super().__init__()
        self.num_slots = num_slots
        self.in_norm = nn.LayerNorm(d_raw)
        self.down = nn.Linear(d_raw, d_kv, bias=False)
        self.act = nn.GELU()
        self.proj = nn.Linear(d_kv, d_kv, bias=False)
        self.out_norm = nn.LayerNorm(d_kv)
        self.slot_pos_embed = nn.Parameter(torch.randn(1, 1, num_slots, d_kv) * 0.02)

    def forward(self, raw_slots: torch.Tensor) -> torch.Tensor:
        w_dtype = self.in_norm.weight.dtype
        x = self.in_norm(raw_slots.to(w_dtype))
        x = self.proj(self.act(self.down(x)))
        x = self.out_norm(x)
        if x.ndim == 4:
            return x + self.slot_pos_embed.to(x.dtype)
        return x + self.slot_pos_embed.squeeze(0).to(x.dtype)


class QueryConditionedCharProbe(nn.Module):
    """Lightweight 2-layer 4-head 256d cross-attention probe from (q_vec, mem_states) -> ASCII value."""

    def __init__(self, mem_dim: int, query_dim: int, hidden_dim: int = 256, n_heads: int = 4, max_out: int = 32) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.max_out = max_out
        self.mem_proj = nn.Linear(mem_dim, hidden_dim)
        self.query_proj = nn.Linear(query_dim, hidden_dim)
        self.char_emb = nn.Embedding(CHAR_VOCAB_SIZE, hidden_dim)
        self.pos_emb = nn.Embedding(max_out, hidden_dim)
        dec_layer = nn.TransformerDecoderLayer(
            d_model=hidden_dim,
            nhead=n_heads,
            dim_feedforward=hidden_dim * 4,
            dropout=0.05,
            batch_first=True,
            norm_first=True,
        )
        self.decoder = nn.TransformerDecoder(dec_layer, num_layers=2)
        self.lm_head = nn.Linear(hidden_dim, CHAR_VOCAB_SIZE)

    def forward(
        self,
        mem_states: torch.Tensor,
        mem_mask: torch.Tensor,
        q_vec: torch.Tensor,
        tgt_ids: torch.Tensor,
    ) -> torch.Tensor:
        # mem_states: [B, M, mem_dim], mem_mask: [B, M] (True=valid), q_vec: [B, query_dim], tgt_ids: [B, T]
        B, T = tgt_ids.shape
        mem = self.mem_proj(mem_states) + self.query_proj(q_vec).unsqueeze(1)
        pos = torch.arange(T, device=tgt_ids.device).unsqueeze(0)
        tgt = self.char_emb(tgt_ids) + self.pos_emb(pos) + self.query_proj(q_vec).unsqueeze(1)
        causal_mask = nn.Transformer.generate_square_subsequent_mask(T, device=tgt_ids.device)
        out = self.decoder(
            tgt=tgt,
            memory=mem,
            tgt_mask=causal_mask,
            memory_key_padding_mask=~mem_mask,
        )
        return self.lm_head(out)

    @torch.no_grad()
    def greedy_decode(
        self,
        mem_states: torch.Tensor,
        mem_mask: torch.Tensor,
        q_vec: torch.Tensor,
    ) -> List[str]:
        B = mem_states.shape[0]
        cur = torch.full((B, 1), CHAR_BOS, dtype=torch.long, device=mem_states.device)
        finished = torch.zeros(B, dtype=torch.bool, device=mem_states.device)
        for _ in range(self.max_out - 1):
            logits = self.forward(mem_states, mem_mask, q_vec, cur)
            nxt = logits[:, -1, :].argmax(dim=-1)
            nxt = torch.where(finished, torch.full_like(nxt, CHAR_PAD), nxt)
            finished = finished | (nxt == CHAR_EOS)
            cur = torch.cat([cur, nxt.unsqueeze(1)], dim=1)
            if finished.all():
                break
        return [decode_ascii_chars(row.tolist()) for row in cur]


def train_and_eval_single_probe(
    name: str,
    train_items: Sequence[Tuple[torch.Tensor, torch.Tensor, str, str]],
    eval_items: Sequence[Tuple[torch.Tensor, torch.Tensor, str, str]],
    mem_dim: int,
    query_dim: int,
    steps: int = 1000,
    batch_size: int = 128,
    lr: float = 1e-3,
    max_out: int = 32,
    device: str = "cpu",
    seed: int = 42,
) -> Dict[str, Any]:
    """Train and evaluate one probe on (mem_tensor [M, D], q_vec [Q], target_val, family)."""
    rng = random.Random(seed)
    torch.manual_seed(seed)
    probe = QueryConditionedCharProbe(mem_dim=mem_dim, query_dim=query_dim, max_out=max_out).to(device)
    opt = torch.optim.AdamW(probe.parameters(), lr=lr, weight_decay=0.01)

    def _collate(batch: Sequence[Tuple[torch.Tensor, torch.Tensor, str, str]]):
        max_m = max(x[0].shape[0] for x in batch)
        mem = torch.zeros((len(batch), max_m, mem_dim), dtype=torch.float32, device=device)
        mmask = torch.zeros((len(batch), max_m), dtype=torch.bool, device=device)
        q = torch.stack([x[1].float() for x in batch]).to(device)
        t_seqs = [encode_ascii_chars(x[2], max_len=max_out) for x in batch]
        max_t = max(len(s) for s in t_seqs)
        tgt = torch.full((len(batch), max_t), CHAR_PAD, dtype=torch.long, device=device)
        for bi, (m_t, _, _, _) in enumerate(batch):
            L = m_t.shape[0]
            mem[bi, :L] = m_t.float().to(device)
            mmask[bi, :L] = True
            tgt[bi, : len(t_seqs[bi])] = torch.tensor(t_seqs[bi], dtype=torch.long, device=device)
        return mem, mmask, q, tgt

    probe.train()
    last_loss = 0.0
    for step in range(1, steps + 1):
        batch = [rng.choice(train_items) for _ in range(min(batch_size, len(train_items)))]
        mem, mmask, q, tgt = _collate(batch)
        logits = probe(mem, mmask, q, tgt[:, :-1])
        loss = F.cross_entropy(
            logits.reshape(-1, CHAR_VOCAB_SIZE),
            tgt[:, 1:].reshape(-1),
            ignore_index=CHAR_PAD,
        )
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(probe.parameters(), 1.0)
        opt.step()
        last_loss = float(loss.item())

    probe.eval()
    exact_hits = 0
    by_fam_ok: Counter = Counter()
    by_fam_tot: Counter = Counter()
    for start in range(0, len(eval_items), batch_size):
        batch = eval_items[start : start + batch_size]
        mem, mmask, q, _ = _collate(batch)
        preds = probe.greedy_decode(mem, mmask, q)
        for (_, _, gold_val, fam), pred_val in zip(batch, preds):
            by_fam_tot[fam] += 1
            if pred_val == gold_val:
                exact_hits += 1
                by_fam_ok[fam] += 1

    acc = exact_hits / max(1, len(eval_items))
    return {
        "probe": name,
        "steps": steps,
        "final_loss": round(last_loss, 5),
        "exact_accuracy": round(acc, 4),
        "exact_hits": exact_hits,
        "total": len(eval_items),
        "by_family": {f: round(by_fam_ok[f] / max(1, by_fam_tot[f]), 4) for f in sorted(by_fam_tot)},
    }


def classify_probe_verdict(p0_acc: float, p1_acc: float, p2_acc: float) -> Dict[str, str]:
    """Automatic bottleneck classification per Codex Trial 1 thresholds."""
    if p0_acc < 0.90:
        return {
            "bottleneck": "probe_or_dataset_issue",
            "recommended_slot_mode": "hybrid8_8",
            "note": f"P0={p0_acc:.4f} < 0.90 — inspect probe capacity or span extraction before drawing conclusions.",
        }
    if p1_acc < 0.50:
        return {
            "bottleneck": "span_pooling_destroys_literals",
            "recommended_slot_mode": "hybrid8_8",
            "note": f"P0={p0_acc:.4f} >= 0.90 but P1={p1_acc:.4f} < 0.50 — span pooling is the primary bottleneck; switch Trial 3 to hybrid8_8.",
        }
    if p2_acc < 0.50:
        return {
            "bottleneck": "compressor_destroys_literals",
            "recommended_slot_mode": "hybrid8_8",
            "note": f"P1={p1_acc:.4f} >= 0.50 but P2={p2_acc:.4f} < 0.50 — LatentSlotCompressor is the primary bottleneck; add literal reconstruction loss.",
        }
    return {
        "bottleneck": "frozen_decoder_utilization",
        "recommended_slot_mode": "pooled16",
        "note": f"P2={p2_acc:.4f} >= 0.50 — compressed slots preserve literals; focus on decoder reading / memory-swap supervision.",
    }


def _span_pool(h: torch.Tensor, num_slots: int = 16) -> torch.Tensor:
    L, D = h.shape
    out = torch.zeros((num_slots, D), dtype=h.dtype, device=h.device)
    for si in range(num_slots):
        lo = (si * L) // num_slots
        hi = max(lo + 1, ((si + 1) * L) // num_slots)
        hi = min(L, hi)
        if lo < hi:
            out[si] = h[lo:hi].mean(dim=0)
    return out


def run_probes(args: argparse.Namespace) -> Dict[str, Any]:
    t0 = time.time()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() and not args.cpu else "cpu"

    if args.synthetic_smoke:
        # Pure-CPU smoke verifying probe training, decoding, and verdict logic
        rng = random.Random(args.seed)
        d_m, d_c = 64, 32
        tr_p0, tr_p1, tr_p2 = [], [], []
        ev_p0, ev_p1, ev_p2 = [], [], []
        for idx in range(24):
            val = f"V{100 + idx}"
            # Encode characters cleanly into first len(val) token rows of P0
            p0 = torch.zeros((16, d_m))
            for ci, ch in enumerate(val):
                p0[ci, ord(ch) % d_m] = 5.0
            p1 = _span_pool(p0, 8)
            p2 = p1[:, :d_c]
            q = torch.ones(d_m) * 0.5
            item0 = (p0, q, val, "config")
            item1 = (p1, q, val, "config")
            item2 = (p2, q, val, "config")
            if idx < 18:
                tr_p0.append(item0); tr_p1.append(item1); tr_p2.append(item2)
            else:
                ev_p0.append(item0); ev_p1.append(item1); ev_p2.append(item2)
        r0 = train_and_eval_single_probe("P0", tr_p0, ev_p0, d_m, d_m, steps=40, batch_size=8, device="cpu")
        r1 = train_and_eval_single_probe("P1", tr_p1, ev_p1, d_m, d_m, steps=40, batch_size=8, device="cpu")
        r2 = train_and_eval_single_probe("P2", tr_p2, ev_p2, d_c, d_m, steps=40, batch_size=8, device="cpu")
        verdict = classify_probe_verdict(r0["exact_accuracy"], r1["exact_accuracy"], r2["exact_accuracy"])
        rep = {"status": "ok", "synthetic_smoke": True, "P0": r0, "P1": r1, "P2": r2, "verdict": verdict}
        (out_dir / "trial1_probe_report.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
        return rep

    from safetensors.torch import load_file
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    train_rows = [r for r in iter_jsonl(Path(args.train_data)) if not r.get("expect_abstain") and r.get("gold_doc_id") is not None]
    eval_rows = [r for r in iter_jsonl(Path(args.eval_data)) if r.get("condition") == "override_b" and r.get("gold_doc_id") is not None]
    bank = {int(r["id"]): r for r in iter_jsonl(Path(args.bank_data))}

    rng = random.Random(args.seed)
    rng.shuffle(train_rows)
    train_rows = train_rows[: args.max_train]
    eval_rows = eval_rows[: args.max_eval]

    dtype = torch.bfloat16 if (args.bf16 and device == "cuda") else torch.float32
    tokenizer = AutoTokenizer.from_pretrained(args.model, use_fast=True)
    tokenizer.padding_side = "right"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    cfg = AutoConfig.from_pretrained(args.model)
    arch_list = getattr(cfg, "architectures", None) or []
    if any("ConditionalGeneration" in a for a in arch_list):
        from transformers import AutoModelForImageTextToText

        model = AutoModelForImageTextToText.from_pretrained(args.model, torch_dtype=dtype, attn_implementation="eager").to(device).eval()
    else:
        model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=dtype).to(device).eval()

    # Load v4 LatentSlotCompressor weights fail-closed (NEVER silently slice when --v4-adapter is passed!)
    d_model = int(getattr(getattr(cfg, "text_config", cfg), "hidden_size", 2560))
    compressor = None
    has_comp = False
    if args.v4_adapter:
        if not Path(args.v4_adapter).exists():
            raise FileNotFoundError(f"--v4-adapter not found: {args.v4_adapter}")
        comp_sd = load_file(args.v4_adapter)
        sub = {k[len("slot_compressor.") :]: v for k, v in comp_sd.items() if k.startswith("slot_compressor.")}
        if not sub:
            raise RuntimeError(f"No 'slot_compressor.*' weights found in {args.v4_adapter}; refusing silent P2 fallback")
        compressor = V4LatentSlotCompressor(d_raw=d_model, d_kv=384, num_slots=16).to(device).eval()
        compressor.load_state_dict(sub, strict=True)
        has_comp = True

    def _extract_layer_states(texts: Sequence[str], layer_idx: int, add_special: bool = False) -> List[torch.Tensor]:
        outs: List[torch.Tensor] = []
        for s in range(0, len(texts), 16):
            batch = list(texts[s : s + 16])
            inp = tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=192,
                add_special_tokens=add_special,
                return_tensors="pt",
            ).to(device)
            with torch.no_grad():
                res = model(**inp, output_hidden_states=True, use_cache=False)
                hs = res.hidden_states[layer_idx + 1]  # [B, L, D]
                mask = inp["attention_mask"].bool()
                for bi in range(len(batch)):
                    outs.append(hs[bi][mask[bi]].float().cpu())
        return outs

    # Deduplicate docs and questions for fast extraction
    needed_doc_ids = sorted({int(r["gold_doc_id"]) for r in (train_rows + eval_rows)})
    doc_texts = [bank[did]["content"] for did in needed_doc_ids]
    print(f"[trial1] Extracting layer-8 states for {len(doc_texts)} unique docs...", flush=True)
    doc_l8_list = _extract_layer_states(doc_texts, layer_idx=8, add_special=False)
    doc_p0 = {did: h for did, h in zip(needed_doc_ids, doc_l8_list)}
    doc_p1 = {did: _span_pool(h, 16) for did, h in doc_p0.items()}
    doc_p2: Dict[int, torch.Tensor] = {}
    for did, p1 in doc_p1.items():
        if compressor is not None:
            with torch.no_grad():
                doc_p2[did] = compressor(p1.unsqueeze(0).to(device))[0].float().cpu()
        else:
            doc_p2[did] = p1[:, :384]

    needed_qs = sorted({str(r["question"]) for r in (train_rows + eval_rows)})
    print(f"[trial1] Extracting layer-14 query states for {len(needed_qs)} unique questions...", flush=True)
    q_l14_list = _extract_layer_states(needed_qs, layer_idx=14, add_special=True)
    q_vecs = {q: h[-1] for q, h in zip(needed_qs, q_l14_list)}

    def _pack(rows, store):
        return [(store[int(r["gold_doc_id"])], q_vecs[str(r["question"])], str(r["expected_value"]), str(r["family"])) for r in rows]

    r0 = train_and_eval_single_probe("P0_unpooled_layer8", _pack(train_rows, doc_p0), _pack(eval_rows, doc_p0), d_model, d_model, steps=args.steps, batch_size=args.batch_size, device=device, seed=args.seed)
    r1 = train_and_eval_single_probe("P1_pooled16_2560", _pack(train_rows, doc_p1), _pack(eval_rows, doc_p1), d_model, d_model, steps=args.steps, batch_size=args.batch_size, device=device, seed=args.seed)
    r2 = train_and_eval_single_probe("P2_compressed16_384", _pack(train_rows, doc_p2), _pack(eval_rows, doc_p2), 384, d_model, steps=args.steps, batch_size=args.batch_size, device=device, seed=args.seed)

    verdict = classify_probe_verdict(r0["exact_accuracy"], r1["exact_accuracy"], r2["exact_accuracy"])
    report = {
        "status": "ok",
        "elapsed_s": round(time.time() - t0, 1),
        "n_train": len(train_rows),
        "n_eval": len(eval_rows),
        "loaded_v4_compressor": has_comp,
        "P0": r0,
        "P1": r1,
        "P2": r2,
        "verdict": verdict,
    }
    (out_dir / "trial1_probe_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)
    return report


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Approach 2 v5 Trial 1: Frozen Representation Reconstruction Probes")
    p.add_argument("--model", type=str, default="nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-BF16")
    p.add_argument("--v4-adapter", type=str, default=None)
    p.add_argument("--train-data", type=str, default=None)
    p.add_argument("--eval-data", type=str, default=None)
    p.add_argument("--bank-data", type=str, default=None)
    p.add_argument("--output-dir", type=str, required=True)
    p.add_argument("--max-train", type=int, default=2000)
    p.add_argument("--max-eval", type=int, default=100)
    p.add_argument("--steps", type=int, default=1000)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--bf16", action="store_true", default=True)
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--synthetic-smoke", action="store_true")
    return p


def main() -> int:
    args = build_arg_parser().parse_args()
    run_probes(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
