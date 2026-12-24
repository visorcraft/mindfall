#!/usr/bin/env python3
"""Exact Eckart-Young rank-r QR-reduced SVD merger for compatible PEFT LoRA adapters.

Merges ΔW = Σ_i w_i (B_i @ A_i) in float32 using thin QR factorizations of the
vertically/horizontally stacked LoRA factors so the full (d_out, d_in) matrix is
never materialized. Fails closed on config, key, shape, or non-finite mismatches.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import math
import shutil
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _parse_adapter_spec(spec: str) -> Tuple[Path, float]:
    if "=" not in spec:
        raise ValueError(f"--adapter must be PATH=WEIGHT, got {spec!r}")
    raw_path, raw_weight = spec.rsplit("=", 1)
    p = Path(raw_path).expanduser()
    try:
        w = float(raw_weight)
    except ValueError as exc:
        raise ValueError(f"Invalid weight in --adapter {spec!r}") from exc
    if not math.isfinite(w) or w == 0.0:
        raise ValueError(f"Adapter weight must be finite and non-zero, got {w!r} in {spec!r}")
    return p, w


def _canonical_target_modules(val: Any) -> Any:
    if isinstance(val, list):
        return sorted(str(x) for x in val)
    return val


def _validate_configs(configs: Sequence[Dict[str, Any]], paths: Sequence[Path]) -> Dict[str, Any]:
    ref = configs[0]
    if str(ref.get("peft_type", "")).upper() != "LORA":
        raise ValueError(f"{paths[0]}: peft_type must be LORA, got {ref.get('peft_type')!r}")
    ref_r = int(ref.get("r", 0) or 0)
    if ref_r <= 0:
        raise ValueError(f"{paths[0]}: invalid LoRA rank r={ref_r!r}")
    if ref.get("use_dora"):
        raise ValueError(f"{paths[0]}: DoRA adapters are not supported by QR-SVD LoRA merge")
    if ref.get("modules_to_save"):
        raise ValueError(f"{paths[0]}: modules_to_save is not supported by QR-SVD LoRA merge")
    if str(ref.get("bias", "none")) != "none":
        raise ValueError(f"{paths[0]}: bias={ref.get('bias')!r} is not supported (expected 'none')")

    for cfg, path in zip(configs[1:], paths[1:]):
        if str(cfg.get("peft_type", "")).upper() != "LORA":
            raise ValueError(f"{path}: peft_type must be LORA, got {cfg.get('peft_type')!r}")
        for field in ("r", "lora_alpha", "use_rslora", "use_dora", "modules_to_save", "bias"):
            if cfg.get(field) != ref.get(field):
                raise ValueError(
                    f"Adapter config mismatch on {field!r}: {paths[0]} has {ref.get(field)!r} "
                    f"vs {path} has {cfg.get(field)!r}"
                )
        if _canonical_target_modules(cfg.get("target_modules")) != _canonical_target_modules(
            ref.get("target_modules")
        ):
            raise ValueError(
                f"Adapter config mismatch on 'target_modules': {paths[0]} has "
                f"{ref.get('target_modules')!r} vs {path} has {cfg.get('target_modules')!r}"
            )
    return ref


def _pair_lora_keys(keys: Sequence[str], path: Path) -> List[Tuple[str, str, str]]:
    """Pair `<prefix>.lora_A.<adapter>.weight` and `<prefix>.lora_B.<adapter>.weight` keys."""
    a_map: Dict[str, str] = {}
    b_map: Dict[str, str] = {}
    other: List[str] = []
    for k in sorted(keys):
        if ".lora_A." in k and k.endswith(".weight"):
            base = k.replace(".lora_A.", ".<LORA>.", 1)
            a_map[base] = k
        elif ".lora_B." in k and k.endswith(".weight"):
            base = k.replace(".lora_B.", ".<LORA>.", 1)
            b_map[base] = k
        else:
            other.append(k)
    if other:
        raise ValueError(f"{path}: unexpected non-LoRA tensor keys: {other[:5]}")
    if set(a_map.keys()) != set(b_map.keys()):
        missing_b = sorted(set(a_map) - set(b_map))
        missing_a = sorted(set(b_map) - set(a_map))
        raise ValueError(f"{path}: unpaired LoRA keys (missing_B={missing_b[:3]}, missing_A={missing_a[:3]})")
    if not a_map:
        raise ValueError(f"{path}: adapter contains zero LoRA A/B key pairs")
    return [(base, a_map[base], b_map[base]) for base in sorted(a_map.keys())]


def qr_svd_merge_pair(
    a_mats: Sequence[Any],
    b_mats: Sequence[Any],
    weights: Sequence[float],
    rank: int,
) -> Tuple[Any, Any, float]:
    """Compute exact Eckart-Young rank-`rank` factorization of `sum_i w_i * (B_i @ A_i)` in float32."""
    import torch

    if len(a_mats) != len(b_mats) or len(a_mats) != len(weights) or len(a_mats) < 2:
        raise ValueError("Expected >= 2 matched (A, B, weight) tuples")
    ref_a_shape = tuple(a_mats[0].shape)
    ref_b_shape = tuple(b_mats[0].shape)
    if ref_a_shape[0] != rank or ref_b_shape[1] != rank:
        raise ValueError(f"Expected rank {rank}, got A={ref_a_shape}, B={ref_b_shape}")

    a_parts = []
    b_parts = []
    for a, b, w in zip(a_mats, b_mats, weights):
        if tuple(a.shape) != ref_a_shape or tuple(b.shape) != ref_b_shape:
            raise ValueError(f"Shape mismatch: expected A={ref_a_shape}, B={ref_b_shape}; got A={tuple(a.shape)}, B={tuple(b.shape)}")
        af = a.to(dtype=torch.float32)
        bf = b.to(dtype=torch.float32)
        if not bool(torch.isfinite(af).all()) or not bool(torch.isfinite(bf).all()):
            raise ValueError("Non-finite values found in input LoRA tensors")
        a_parts.append(af)
        b_parts.append(bf * float(w))

    b_cat = torch.cat(b_parts, dim=1)  # (d_out, K*r)
    a_cat = torch.cat(a_parts, dim=0)  # (K*r, d_in)

    q_b, r_b = torch.linalg.qr(b_cat, mode="reduced")
    q_a, r_a = torch.linalg.qr(a_cat.T, mode="reduced")
    core = r_b @ r_a.T  # (p, q)
    u, s, vh = torch.linalg.svd(core, full_matrices=False)

    total_sq = float(torch.sum(s * s).item())
    keep = min(rank, s.shape[0])
    s_keep = s[:keep].clamp_min(0.0)
    tail_sq = float(torch.sum(s[keep:] * s[keep:]).item()) if keep < s.shape[0] else 0.0
    rel_err = math.sqrt(tail_sq / total_sq) if total_sq > 1e-30 else 0.0

    sqrt_s = torch.sqrt(s_keep)
    b_out = (q_b @ u[:, :keep]) * sqrt_s.unsqueeze(0)
    a_out = sqrt_s.unsqueeze(1) * (vh[:keep, :] @ q_a.T)

    if keep < rank:
        pad_b = torch.zeros((b_out.shape[0], rank - keep), dtype=torch.float32, device=b_out.device)
        pad_a = torch.zeros((rank - keep, a_out.shape[1]), dtype=torch.float32, device=a_out.device)
        b_out = torch.cat([b_out, pad_b], dim=1)
        a_out = torch.cat([a_out, pad_a], dim=0)

    if not bool(torch.isfinite(a_out).all()) or not bool(torch.isfinite(b_out).all()):
        raise ValueError("Non-finite values produced during QR-SVD LoRA merge")
    return a_out, b_out, rel_err


def merge_adapters(
    specs: Sequence[Tuple[Path, float]],
    output_dir: Path,
    *,
    normalize_weights: bool = False,
) -> Dict[str, Any]:
    import torch
    from safetensors.torch import load_file, save_file

    if len(specs) < 2:
        raise ValueError("At least 2 --adapter specs are required")
    paths = [p for p, _ in specs]
    raw_weights = [w for _, w in specs]
    if normalize_weights:
        w_sum = sum(raw_weights)
        if not math.isfinite(w_sum) or abs(w_sum) < 1e-12:
            raise ValueError(f"Cannot normalize weights summing to {w_sum!r}")
        weights = [w / w_sum for w in raw_weights]
    else:
        weights = list(raw_weights)

    configs: List[Dict[str, Any]] = []
    input_shas: List[str] = []
    state_dicts: List[Dict[str, Any]] = []
    key_pairs_list: List[List[Tuple[str, str, str]]] = []
    for p in paths:
        cfg_path = p / "adapter_config.json"
        st_path = p / "adapter_model.safetensors"
        if not cfg_path.is_file():
            raise FileNotFoundError(f"Missing adapter_config.json: {cfg_path}")
        if not st_path.is_file():
            raise FileNotFoundError(f"Missing adapter_model.safetensors: {st_path}")
        configs.append(json.loads(cfg_path.read_text(encoding="utf-8")))
        input_shas.append(_sha256_file(st_path))
        sd = load_file(str(st_path), device="cpu")
        state_dicts.append(sd)
        key_pairs_list.append(_pair_lora_keys(list(sd.keys()), st_path))

    ref_cfg = _validate_configs(configs, paths)
    ref_pairs = key_pairs_list[0]
    ref_bases = [b for b, _, _ in ref_pairs]
    for p, kp in zip(paths[1:], key_pairs_list[1:]):
        if [b for b, _, _ in kp] != ref_bases:
            raise ValueError(f"LoRA layer key set mismatch between {paths[0]} and {p}")

    rank = int(ref_cfg["r"])
    out_sd: Dict[str, Any] = {}
    rel_errors: List[float] = []
    for idx, (_base, a_key_ref, b_key_ref) in enumerate(ref_pairs):
        a_mats = [sd[kp[idx][1]] for sd, kp in zip(state_dicts, key_pairs_list)]
        b_mats = [sd[kp[idx][2]] for sd, kp in zip(state_dicts, key_pairs_list)]
        target_a_dtype = a_mats[0].dtype
        target_b_dtype = b_mats[0].dtype
        a_merged, b_merged, rel_err = qr_svd_merge_pair(a_mats, b_mats, weights, rank)
        a_final = a_merged.to(dtype=target_a_dtype).contiguous()
        b_final = b_merged.to(dtype=target_b_dtype).contiguous()
        if not bool(torch.isfinite(a_final).all()) or not bool(torch.isfinite(b_final).all()):
            raise ValueError(f"Non-finite values after dtype cast on {a_key_ref}/{b_key_ref}")
        out_sd[a_key_ref] = a_final
        out_sd[b_key_ref] = b_final
        rel_errors.append(rel_err)

    output_dir.mkdir(parents=True, exist_ok=True)
    out_st = output_dir / "adapter_model.safetensors"
    out_cfg = output_dir / "adapter_config.json"
    save_file(out_sd, str(out_st), metadata={"format": "pt"})
    shutil.copy2(paths[0] / "adapter_config.json", out_cfg)
    out_sha = _sha256_file(out_st)

    summary = {
        "method": "exact_qr_reduced_svd",
        "rank": rank,
        "lora_alpha": ref_cfg.get("lora_alpha"),
        "normalized_weights": bool(normalize_weights),
        "inputs": [
            {
                "path": str(p),
                "weight_raw": rw,
                "weight_effective": ew,
                "adapter_model_sha256": sha,
            }
            for p, rw, ew, sha in zip(paths, raw_weights, weights, input_shas)
        ],
        "output_dir": str(output_dir),
        "output_adapter_model_sha256": out_sha,
        "num_layers_merged": len(rel_errors),
        "mean_rel_svd_error": sum(rel_errors) / float(len(rel_errors)),
        "max_rel_svd_error": max(rel_errors),
        "created_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
    }
    (output_dir / "merge_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Exact rank-r QR-reduced SVD LoRA adapter merger")
    p.add_argument(
        "--adapter",
        action="append",
        required=True,
        help="Repeatable PATH=WEIGHT adapter specification (at least 2 required)",
    )
    p.add_argument("--output-dir", required=True, help="Output directory for merged PEFT adapter")
    p.add_argument(
        "--normalize-weights",
        action="store_true",
        help="Divide adapter weights by their sum before merging",
    )
    return p


def main() -> int:
    args = build_arg_parser().parse_args()
    specs = [_parse_adapter_spec(s) for s in args.adapter]
    summary = merge_adapters(
        specs,
        Path(args.output_dir).expanduser(),
        normalize_weights=bool(args.normalize_weights),
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
