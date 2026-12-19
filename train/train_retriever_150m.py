#!/usr/bin/env python3
"""Mindfall P2c — 150M Dense Retriever Contrastive Trainer & Exporter.

Trains a domain-adapted ~150M bi-encoder retriever with temperature-scaled
InfoNCE over in-batch negatives plus explicit hard negatives. Supports:
  - Blackwell GPU (102 GB) bf16 mixed precision, gradient accumulation & clipping
  - Periodic checkpointing + Drive mirroring + exact --resume recovery
  - Flat-file exports (Zero-Python-on-MongrelDB contract):
      1. HuggingFace safetensors + tokenizer + mindfall_retriever_config.json
      2. Flat little-endian f32 re-encoding for Rust p1_ladder / MindfallStore
      3. ONNX graph (input_ids, attention_mask -> L2-normalized embeddings)
         for the Rust runtime EmbeddingProvider (ort / candle)

Zero-Python-on-MongrelDB contract:
This script NEVER imports or connects to MongrelDB. It exchanges only flat
JSONL / JSONL.GZ / Parquet / f32 / safetensors / ONNX files.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import shutil
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

try:
    from memory_protocol import iter_jsonl, write_f32_matrix
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from memory_protocol import iter_jsonl, write_f32_matrix


@dataclass
class RetrieverTrainConfig:
    model_name: str = "BAAI/bge-base-en-v1.5"
    pooling: str = "mean"  # "mean" or "cls"
    embed_dim: int = 384  # projected dim if != backbone hidden_size, or 0 for native
    max_seq_len: int = 512
    temperature: float = 0.05
    symmetric_loss: bool = False
    batch_size: int = 64
    grad_accum_steps: int = 2
    max_hard_negatives: int = 4
    lr: float = 2e-5
    weight_decay: float = 0.01
    warmup_ratio: float = 0.05
    epochs: int = 2
    max_steps: int = -1
    save_steps: int = 500
    log_steps: int = 25
    bf16: bool = True
    grad_clip: float = 1.0
    seed: int = 42
    num_workers: int = 4


def load_contrastive_records(
    paths: Sequence[Path],
    max_samples: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """Load contrastive (query, positive, hard_negatives) records from JSONL(.gz) or Parquet."""
    records: List[Dict[str, Any]] = []
    for path in paths:
        if path.suffix == ".parquet":
            import pyarrow.parquet as pq

            table = pq.read_table(path)
            for row in table.to_pylist():
                rec = _normalize_contrastive_row(row)
                if rec is not None:
                    records.append(rec)
                    if max_samples is not None and len(records) >= max_samples:
                        return records
        else:
            for row in iter_jsonl(path):
                rec = _normalize_contrastive_row(row)
                if rec is not None:
                    records.append(rec)
                    if max_samples is not None and len(records) >= max_samples:
                        return records
    return records


def _normalize_contrastive_row(row: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    query = row.get("query") or row.get("query_text") or ""
    positive = row.get("positive") or row.get("pos") or row.get("positive_text") or ""
    query = str(query).strip()
    positive = str(positive).strip()
    if not query or not positive:
        return None
    raw_negs = row.get("hard_negatives") or row.get("negatives") or row.get("negs") or []
    if isinstance(raw_negs, str):
        raw_negs = [raw_negs]
    negatives = [str(n).strip() for n in raw_negs if str(n).strip()]
    return {
        "query": query,
        "positive": positive,
        "hard_negatives": negatives,
    }


def compute_infonce_loss_numpy(
    q_emb: np.ndarray,
    p_emb: np.ndarray,
    neg_emb: Optional[np.ndarray] = None,
    temperature: float = 0.05,
) -> float:
    """Reference NumPy InfoNCE loss (for unit tests and numerical verification)."""
    q = q_emb / np.clip(np.linalg.norm(q_emb, axis=-1, keepdims=True), 1e-12, None)
    p = p_emb / np.clip(np.linalg.norm(p_emb, axis=-1, keepdims=True), 1e-12, None)
    # In-batch logits: [B, B]
    logits = (q @ p.T) / temperature
    if neg_emb is not None and neg_emb.size > 0:
        # neg_emb: [B, K, D]
        n = neg_emb / np.clip(np.linalg.norm(neg_emb, axis=-1, keepdims=True), 1e-12, None)
        neg_logits = np.einsum("bd,bkd->bk", q, n) / temperature
        logits = np.concatenate([logits, neg_logits], axis=1)
    # Stable cross-entropy where positive for row i is column i
    shifted = logits - logits.max(axis=1, keepdims=True)
    log_probs = shifted - np.log(np.exp(shifted).sum(axis=1, keepdims=True))
    targets = np.arange(q.shape[0])
    return float(-log_probs[targets, targets].mean())


def _mirror_to_drive(local_dir: Path, drive_dir: Optional[Path]) -> None:
    if drive_dir is None:
        return
    drive_dir.mkdir(parents=True, exist_ok=True)
    dst = drive_dir / local_dir.name
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(local_dir, dst)


def _find_latest_checkpoint(output_dir: Path, drive_dir: Optional[Path]) -> Optional[Path]:
    candidates: List[Tuple[int, Path]] = []
    for root in [output_dir, drive_dir]:
        if root is None or not root.exists():
            continue
        for child in root.iterdir():
            if child.is_dir() and child.name.startswith("checkpoint-"):
                try:
                    step = int(child.name.split("-", 1)[1])
                    candidates.append((step, child))
                except ValueError:
                    continue
    if not candidates:
        return None
    candidates.sort(key=lambda pair: pair[0])
    return candidates[-1][1]


def build_torch_components():
    """Lazily import torch and define PyTorch modules so CPU-only environments can import helpers."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class TinySyntheticBackbone(nn.Module):
        """Tiny CPU-friendly encoder for local unit tests without downloading weights."""

        def __init__(self, vocab_size: int = 256, hidden_size: int = 64) -> None:
            super().__init__()
            self.embed = nn.Embedding(vocab_size, hidden_size, padding_idx=0)
            self.proj = nn.Sequential(
                nn.Linear(hidden_size, hidden_size),
                nn.GELU(),
                nn.Linear(hidden_size, hidden_size),
            )
            self.config = type("Cfg", (), {"hidden_size": hidden_size})()

        def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor):
            x = self.embed(input_ids)
            h = self.proj(x)
            return type("Out", (), {"last_hidden_state": h})()

    class MindfallBiEncoder(nn.Module):
        """Bi-encoder wrapper with configurable pooling, optional projection, and L2 norm."""

        def __init__(
            self,
            backbone: nn.Module,
            hidden_size: int,
            embed_dim: int = 384,
            pooling: str = "mean",
        ) -> None:
            super().__init__()
            self.backbone = backbone
            self.pooling = pooling
            self.hidden_size = hidden_size
            self.embed_dim = embed_dim if embed_dim > 0 else hidden_size
            if self.embed_dim != hidden_size:
                self.projection = nn.Linear(hidden_size, self.embed_dim, bias=False)
            else:
                self.projection = nn.Identity()

        def forward(
            self, input_ids: torch.Tensor, attention_mask: torch.Tensor
        ) -> torch.Tensor:
            out = self.backbone(input_ids=input_ids, attention_mask=attention_mask)
            hidden = out.last_hidden_state
            if self.pooling == "cls":
                pooled = hidden[:, 0]
            else:
                mask = attention_mask.unsqueeze(-1).to(hidden.dtype)
                denom = mask.sum(dim=1).clamp(min=1e-6)
                pooled = (hidden * mask).sum(dim=1) / denom
            projected = self.projection(pooled)
            return F.normalize(projected.float(), p=2, dim=-1)

    def infonce_loss(
        q_emb: torch.Tensor,
        p_emb: torch.Tensor,
        hard_neg_emb: Optional[torch.Tensor],
        hard_neg_mask: Optional[torch.Tensor],
        temperature: float = 0.05,
        symmetric: bool = False,
    ) -> torch.Tensor:
        """Compute InfoNCE with in-batch negatives + masked explicit hard negatives."""
        bsz = q_emb.size(0)
        in_batch_logits = torch.matmul(q_emb, p_emb.transpose(0, 1)) / temperature
        targets = torch.arange(bsz, device=q_emb.device, dtype=torch.long)

        if hard_neg_emb is not None and hard_neg_emb.numel() > 0:
            # hard_neg_emb: [B, K, D], hard_neg_mask: [B, K] (1=valid, 0=pad)
            neg_logits = (
                torch.einsum("bd,bkd->bk", q_emb, hard_neg_emb) / temperature
            )
            if hard_neg_mask is not None:
                neg_logits = neg_logits.masked_fill(hard_neg_mask == 0, -1e4)
            logits = torch.cat([in_batch_logits, neg_logits], dim=1)
        else:
            logits = in_batch_logits

        loss = F.cross_entropy(logits, targets)
        if symmetric:
            loss_rev = F.cross_entropy(in_batch_logits.transpose(0, 1), targets)
            loss = 0.5 * (loss + loss_rev)
        return loss

    return torch, nn, F, TinySyntheticBackbone, MindfallBiEncoder, infonce_loss


class ByteLevelSmokeTokenizer:
    """Minimal byte-level tokenizer used only for --synthetic-smoke CPU tests."""

    def __init__(self, max_length: int = 64) -> None:
        self.max_length = max_length

    def __call__(
        self,
        texts: Sequence[str],
        padding: bool = True,
        truncation: bool = True,
        max_length: Optional[int] = None,
        return_tensors: str = "pt",
    ) -> Dict[str, Any]:
        import torch

        limit = max_length or self.max_length
        encoded = []
        for t in texts:
            raw = list(t.encode("utf-8", errors="ignore"))[:limit]
            # Reserve 0 for PAD, shift bytes by +1 modulo 255
            ids = [((b % 254) + 1) for b in raw] or [1]
            encoded.append(ids)
        pad_len = max(len(x) for x in encoded) if padding else limit
        input_ids = []
        attn_mask = []
        for ids in encoded:
            pad = pad_len - len(ids)
            input_ids.append(ids + [0] * pad)
            attn_mask.append([1] * len(ids) + [0] * pad)
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attn_mask, dtype=torch.long),
        }

    def save_pretrained(self, out_dir: Path) -> None:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "smoke_tokenizer.json").write_text(
            json.dumps({"type": "ByteLevelSmokeTokenizer", "max_length": self.max_length}),
            encoding="utf-8",
        )


def save_checkpoint(
    model: Any,
    tokenizer: Any,
    optimizer: Any,
    scheduler: Any,
    step: int,
    epoch: int,
    cfg: RetrieverTrainConfig,
    ckpt_dir: Path,
    drive_dir: Optional[Path] = None,
) -> None:
    import torch
    from safetensors.torch import save_file

    ckpt_dir.mkdir(parents=True, exist_ok=True)
    state_dict = {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}
    for name, tensor in state_dict.items():
        if not torch.isfinite(tensor).all():
            raise RuntimeError(f"Non-finite parameter {name} detected at step {step}")
    save_file(state_dict, str(ckpt_dir / "model.safetensors"))
    tokenizer.save_pretrained(ckpt_dir)

    torch.save(
        {
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict() if scheduler is not None else None,
            "step": step,
            "epoch": epoch,
            "rng_python": random.getstate(),
            "rng_numpy": np.random.get_state(),
            "rng_torch": torch.get_rng_state(),
        },
        ckpt_dir / "trainer_state.pt",
    )
    meta = {
        "step": step,
        "epoch": epoch,
        "embed_dim": model.embed_dim,
        "hidden_size": model.hidden_size,
        "pooling": model.pooling,
        "config": asdict(cfg),
    }
    (ckpt_dir / "mindfall_retriever_config.json").write_text(
        json.dumps(meta, indent=2), encoding="utf-8"
    )
    _mirror_to_drive(ckpt_dir, drive_dir)


def export_onnx(
    model: Any,
    out_path: Path,
    seq_len: int = 32,
    opset: int = 17,
) -> None:
    """Export bi-encoder to ONNX (input_ids, attention_mask -> L2-normalized embeddings)."""
    import torch

    model_cpu = model.eval().to("cpu")
    dummy_ids = torch.ones((2, seq_len), dtype=torch.long)
    dummy_mask = torch.ones((2, seq_len), dtype=torch.long)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        model_cpu,
        (dummy_ids, dummy_mask),
        str(out_path),
        input_names=["input_ids", "attention_mask"],
        output_names=["embeddings"],
        dynamic_axes={
            "input_ids": {0: "batch", 1: "seq_len"},
            "attention_mask": {0: "batch", 1: "seq_len"},
            "embeddings": {0: "batch"},
        },
        opset_version=opset,
        do_constant_folding=True,
    )


def reencode_jsonl_to_f32(
    model: Any,
    tokenizer: Any,
    jsonl_path: Path,
    out_f32_path: Path,
    text_field: str,
    max_seq_len: int,
    batch_size: int,
    device: str,
    bf16: bool = True,
) -> Tuple[int, int]:
    """Encode a JSONL file into a flat little-endian f32 matrix for Rust p1_ladder."""
    import torch

    texts: List[str] = []
    for rec in iter_jsonl(jsonl_path):
        txt = rec.get(text_field)
        if txt is None:
            txt = rec.get("content") or rec.get("query_text") or rec.get("text") or ""
        texts.append(str(txt))

    model.eval()
    all_vecs: List[np.ndarray] = []
    use_amp = bf16 and device.startswith("cuda")
    with torch.no_grad():
        for start in range(0, len(texts), batch_size):
            batch_texts = texts[start : start + batch_size]
            enc = tokenizer(
                batch_texts,
                padding=True,
                truncation=True,
                max_length=max_seq_len,
                return_tensors="pt",
            )
            input_ids = enc["input_ids"].to(device)
            attention_mask = enc["attention_mask"].to(device)
            if use_amp:
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    emb = model(input_ids=input_ids, attention_mask=attention_mask)
            else:
                emb = model(input_ids=input_ids, attention_mask=attention_mask)
            arr = emb.detach().cpu().float().numpy()
            if not np.isfinite(arr).all():
                raise RuntimeError(f"Non-finite embeddings produced for {jsonl_path}")
            all_vecs.append(arr)

    matrix = np.concatenate(all_vecs, axis=0) if all_vecs else np.zeros((0, model.embed_dim), dtype="<f4")
    write_f32_matrix(out_f32_path, matrix)
    return int(matrix.shape[0]), int(matrix.shape[1])


def train(args: argparse.Namespace) -> Dict[str, Any]:
    torch, nn, F, TinySyntheticBackbone, MindfallBiEncoder, infonce_loss = (
        build_torch_components()
    )
    from safetensors.torch import load_file

    cfg = RetrieverTrainConfig(
        model_name=args.model_name,
        pooling=args.pooling,
        embed_dim=args.embed_dim,
        max_seq_len=args.max_seq_len,
        temperature=args.temperature,
        symmetric_loss=args.symmetric_loss,
        batch_size=args.batch_size,
        grad_accum_steps=args.grad_accum_steps,
        max_hard_negatives=args.max_hard_negatives,
        lr=args.lr,
        weight_decay=args.weight_decay,
        warmup_ratio=args.warmup_ratio,
        epochs=args.epochs,
        max_steps=args.max_steps,
        save_steps=args.save_steps,
        log_steps=args.log_steps,
        bf16=args.bf16 and torch.cuda.is_available(),
        grad_clip=args.grad_clip,
        seed=args.seed,
    )

    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(cfg.seed)

    device = "cuda" if torch.cuda.is_available() and not args.cpu else "cpu"
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    drive_dir = Path(args.drive_dir) if args.drive_dir else None

    if args.synthetic_smoke:
        backbone = TinySyntheticBackbone(vocab_size=256, hidden_size=64)
        tokenizer = ByteLevelSmokeTokenizer(max_length=cfg.max_seq_len)
        hidden_size = 64
        records = [
            {
                "query": f"find symbol MindfallStore::search_{i}",
                "positive": f"fn search_{i}() executes authorized hybrid retrieval on memories",
                "hard_negatives": [
                    f"fn unrelated_{i}() touches recall_telemetry only",
                    f"expired row superseded_by={i + 100}",
                ],
            }
            for i in range(max(16, cfg.batch_size * 2))
        ]
    else:
        from transformers import AutoModel, AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(cfg.model_name)
        backbone = AutoModel.from_pretrained(
            cfg.model_name,
            torch_dtype=torch.bfloat16 if cfg.bf16 else torch.float32,
        )
        hidden_size = int(backbone.config.hidden_size)
        data_paths = [Path(p) for p in args.train_data]
        records = load_contrastive_records(data_paths, max_samples=args.max_samples)
        if not records:
            raise ValueError(f"No valid contrastive records loaded from {args.train_data}")

    model = MindfallBiEncoder(
        backbone=backbone,
        hidden_size=hidden_size,
        embed_dim=cfg.embed_dim,
        pooling=cfg.pooling,
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay
    )

    steps_per_epoch = max(1, math.ceil(len(records) / (cfg.batch_size * cfg.grad_accum_steps)))
    total_steps = cfg.max_steps if cfg.max_steps > 0 else steps_per_epoch * cfg.epochs
    warmup_steps = max(1, int(total_steps * cfg.warmup_ratio))

    def lr_lambda(current_step: int) -> float:
        if current_step < warmup_steps:
            return float(current_step + 1) / float(warmup_steps)
        progress = float(current_step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return max(0.05, 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress))))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    start_step = 0
    start_epoch = 0
    if args.resume:
        ckpt = (
            Path(args.resume)
            if args.resume != "latest"
            else _find_latest_checkpoint(output_dir, drive_dir)
        )
        if ckpt is not None and (ckpt / "model.safetensors").exists():
            print(f"[resume] Loading checkpoint from {ckpt}", flush=True)
            model.load_state_dict(load_file(str(ckpt / "model.safetensors")), strict=True)
            st = torch.load(ckpt / "trainer_state.pt", map_location="cpu", weights_only=False)
            optimizer.load_state_dict(st["optimizer"])
            if st.get("scheduler") is not None:
                scheduler.load_state_dict(st["scheduler"])
            start_step = int(st["step"])
            start_epoch = int(st["epoch"])

    global_step = start_step
    losses: List[float] = []
    t0 = time.time()
    model.train()

    for epoch in range(start_epoch, cfg.epochs):
        rng = random.Random(cfg.seed + epoch)
        indices = list(range(len(records)))
        rng.shuffle(indices)

        optimizer.zero_grad(set_to_none=True)
        accum_count = 0

        for batch_start in range(0, len(indices), cfg.batch_size):
            if cfg.max_steps > 0 and global_step >= cfg.max_steps:
                break
            batch_idx = indices[batch_start : batch_start + cfg.batch_size]
            if len(batch_idx) < 2:
                continue
            batch = [records[i] for i in batch_idx]

            q_texts = [r["query"] for r in batch]
            p_texts = [r["positive"] for r in batch]

            q_enc = tokenizer(
                q_texts,
                padding=True,
                truncation=True,
                max_length=cfg.max_seq_len,
                return_tensors="pt",
            )
            p_enc = tokenizer(
                p_texts,
                padding=True,
                truncation=True,
                max_length=cfg.max_seq_len,
                return_tensors="pt",
            )

            # Gather up to max_hard_negatives per query
            k_max = min(
                cfg.max_hard_negatives,
                max((len(r["hard_negatives"]) for r in batch), default=0),
            )
            flat_negs: List[str] = []
            neg_mask_rows: List[List[int]] = []
            if k_max > 0:
                for r in batch:
                    negs = r["hard_negatives"][:k_max]
                    mask_row = [1] * len(negs) + [0] * (k_max - len(negs))
                    neg_mask_rows.append(mask_row)
                    flat_negs.extend(negs + [""] * (k_max - len(negs)))

            use_amp = cfg.bf16 and device == "cuda"
            amp_ctx = (
                torch.autocast(device_type="cuda", dtype=torch.bfloat16)
                if use_amp
                else _NullContext()
            )
            with amp_ctx:
                q_emb = model(
                    q_enc["input_ids"].to(device),
                    q_enc["attention_mask"].to(device),
                )
                p_emb = model(
                    p_enc["input_ids"].to(device),
                    p_enc["attention_mask"].to(device),
                )
                hard_neg_emb = None
                hard_neg_mask = None
                if k_max > 0:
                    n_enc = tokenizer(
                        flat_negs,
                        padding=True,
                        truncation=True,
                        max_length=cfg.max_seq_len,
                        return_tensors="pt",
                    )
                    n_flat_emb = model(
                        n_enc["input_ids"].to(device),
                        n_enc["attention_mask"].to(device),
                    )
                    hard_neg_emb = n_flat_emb.view(len(batch), k_max, -1)
                    hard_neg_mask = torch.tensor(
                        neg_mask_rows, dtype=torch.long, device=device
                    )

                loss = infonce_loss(
                    q_emb=q_emb,
                    p_emb=p_emb,
                    hard_neg_emb=hard_neg_emb,
                    hard_neg_mask=hard_neg_mask,
                    temperature=cfg.temperature,
                    symmetric=cfg.symmetric_loss,
                )

            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite InfoNCE loss at step {global_step}: {loss.item()}")

            (loss / cfg.grad_accum_steps).backward()
            accum_count += 1

            if accum_count >= cfg.grad_accum_steps:
                grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
                if not math.isfinite(float(grad_norm)):
                    raise RuntimeError(f"Non-finite grad_norm at step {global_step}: {grad_norm}")
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                accum_count = 0
                global_step += 1
                loss_val = float(loss.item())
                losses.append(loss_val)

                if global_step % cfg.log_steps == 0 or global_step == 1:
                    print(
                        json.dumps(
                            {
                                "step": global_step,
                                "epoch": epoch,
                                "loss": round(loss_val, 6),
                                "lr": scheduler.get_last_lr()[0],
                                "elapsed_s": round(time.time() - t0, 2),
                            }
                        ),
                        flush=True,
                    )

                if cfg.save_steps > 0 and global_step % cfg.save_steps == 0:
                    save_checkpoint(
                        model,
                        tokenizer,
                        optimizer,
                        scheduler,
                        global_step,
                        epoch,
                        cfg,
                        output_dir / f"checkpoint-{global_step}",
                        drive_dir=drive_dir,
                    )

        if cfg.max_steps > 0 and global_step >= cfg.max_steps:
            break

    # Final export
    final_dir = output_dir / "final"
    save_checkpoint(
        model,
        tokenizer,
        optimizer,
        scheduler,
        global_step,
        cfg.epochs,
        cfg,
        final_dir,
        drive_dir=drive_dir,
    )

    summary: Dict[str, Any] = {
        "status": "ok",
        "steps": global_step,
        "final_loss": losses[-1] if losses else None,
        "embed_dim": model.embed_dim,
        "final_dir": str(final_dir),
        "elapsed_s": round(time.time() - t0, 2),
    }

    if args.export_onnx:
        onnx_path = final_dir / "model.onnx"
        export_onnx(model, onnx_path, seq_len=min(32, cfg.max_seq_len))
        model.to(device)
        summary["onnx_path"] = str(onnx_path)
        if drive_dir is not None:
            shutil.copy2(onnx_path, drive_dir / "final" / "model.onnx")

    if args.reencode_corpus:
        c_rows, c_dim = reencode_jsonl_to_f32(
            model,
            tokenizer,
            Path(args.reencode_corpus),
            Path(args.reencode_corpus_out or (final_dir / f"corpus_emb_{model.embed_dim}.f32")),
            text_field="content",
            max_seq_len=cfg.max_seq_len,
            batch_size=args.eval_batch_size,
            device=device,
            bf16=cfg.bf16,
        )
        summary["reencoded_corpus"] = {"rows": c_rows, "dim": c_dim}

    if args.reencode_queries:
        q_rows, q_dim = reencode_jsonl_to_f32(
            model,
            tokenizer,
            Path(args.reencode_queries),
            Path(args.reencode_queries_out or (final_dir / f"query_emb_{model.embed_dim}.f32")),
            text_field="query_text",
            max_seq_len=cfg.max_seq_len,
            batch_size=args.eval_batch_size,
            device=device,
            bf16=cfg.bf16,
        )
        summary["reencoded_queries"] = {"rows": q_rows, "dim": q_dim}

    (output_dir / "train_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return summary


class _NullContext:
    def __enter__(self):
        return None

    def __exit__(self, exc_type, exc_val, exc_tb):
        return False


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Mindfall P2c 150M Dense Retriever Contrastive InfoNCE Trainer"
    )
    p.add_argument("--train-data", nargs="+", default=[], help="JSONL(.gz) or Parquet contrastive files")
    p.add_argument("--output-dir", type=str, required=True)
    p.add_argument("--drive-dir", type=str, default=None, help="Optional Google Drive checkpoint mirror dir")
    p.add_argument("--model-name", type=str, default="BAAI/bge-base-en-v1.5")
    p.add_argument("--pooling", choices=["mean", "cls"], default="mean")
    p.add_argument("--embed-dim", type=int, default=384)
    p.add_argument("--max-seq-len", type=int, default=512)
    p.add_argument("--temperature", type=float, default=0.05)
    p.add_argument("--symmetric-loss", action="store_true")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--eval-batch-size", type=int, default=128)
    p.add_argument("--grad-accum-steps", type=int, default=2)
    p.add_argument("--max-hard-negatives", type=int, default=4)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--warmup-ratio", type=float, default=0.05)
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--max-steps", type=int, default=-1)
    p.add_argument("--max-samples", type=int, default=None)
    p.add_argument("--save-steps", type=int, default=500)
    p.add_argument("--log-steps", type=int, default=25)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--bf16", action="store_true", default=True)
    p.add_argument("--no-bf16", dest="bf16", action="store_false")
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--resume", type=str, default=None, help="'latest' or path to checkpoint dir")
    p.add_argument("--export-onnx", action="store_true")
    p.add_argument("--reencode-corpus", type=str, default=None)
    p.add_argument("--reencode-corpus-out", type=str, default=None)
    p.add_argument("--reencode-queries", type=str, default=None)
    p.add_argument("--reencode-queries-out", type=str, default=None)
    p.add_argument("--synthetic-smoke", action="store_true", help="Run tiny CPU smoke test")
    return p


def main() -> None:
    args = build_arg_parser().parse_args()
    summary = train(args)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
