#!/usr/bin/env python3
"""Zero-GPU-hour global-only task arithmetic merge between two PEFT LoRA adapters.

Computes the exact projected adapter merge:
    W_alpha = W_C + alpha * P_G(W_X - W_C)
where:
  - `W_C` is the clean reference adapter (e.g. `W20_CleanTextRAG_FromBase`),
  - `W_X` is the candidate MongrelKV adapter (e.g. `W20C` / `W20E` / `W20F`),
  - `P_G` projects the effective delta `(s_X B_X A_X - s_C B_C A_C)` strictly onto
    global attention projections (`layers.<L>.self_attn.(q|k|v|o)_proj` for `L in G`,
    default Bolt E4B `[5, 11, 17, 23, 29, 35, 41]`), leaving all SWA layers, MLPs,
    and non-global parameters 100% identical to `W_C`.

Supports two mathematically verified representations on global modules when `0 < alpha < 1`:
  - `exact` (default): block-concatenates `(A_C, A_X)` and scaled `(B_C, B_X)` with PEFT
    `rank_pattern` / `alpha_pattern` (`r_out = r_C + r_X`, zero approximation error).
  - `svd`: computes the exact FP64 effective delta `(1 - alpha) dW_C + alpha dW_X` and
    factors it via SVD to `--svd-rank` (default `max(r_C, r_X)`), reporting exact
    relative Frobenius error.

When `alpha == 1.0`, grafts `W_X`'s exact global LoRA weights onto `W_C`'s non-global
LoRA weights directly with zero approximation error; when `alpha == 0.0`, reproduces `W_C`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

DEFAULT_GLOBAL_LAYERS: Tuple[int, ...] = (5, 11, 17, 23, 29, 35, 41)

_GLOBAL_LORA_PREFIX_RE = re.compile(
    r"^(?P<prefix>.*?\.layers\.(?P<layer>\d+)\.self_attn\.(?P<proj>q_proj|k_proj|v_proj|o_proj))\.lora_(?P<ab>[AB])\.weight$"
)
_ANY_LORA_PREFIX_RE = re.compile(r"^(?P<prefix>.+?)\.lora_(?P<ab>[AB])\.weight$")


def parse_global_layers(raw: str) -> Tuple[int, ...]:
    vals: List[int] = []
    for part in str(raw or "").split(","):
        tok = part.strip()
        if not tok:
            continue
        li = int(tok)
        if li < 0:
            raise ValueError(f"Global layer index must be >= 0 (got {li})")
        if li not in vals:
            vals.append(li)
    if not vals:
        raise ValueError("--global-layers must specify at least one layer index")
    return tuple(sorted(vals))


def _resolve_module_rank_alpha(
    cfg: Dict[str, Any],
    module_prefix: str,
    r_from_tensor: int,
) -> Tuple[int, float]:
    """Resolve effective `(r, alpha)` for a LoRA module matching PEFT's pattern lookup."""
    default_r = int(cfg.get("r", r_from_tensor))
    default_alpha = float(cfg.get("lora_alpha", default_r))
    rank_pat = cfg.get("rank_pattern") or {}
    alpha_pat = cfg.get("alpha_pattern") or {}

    r_eff = int(r_from_tensor) if r_from_tensor > 0 else default_r
    alpha_eff = default_alpha
    # PEFT matches rank_pattern/alpha_pattern keys as suffixes or regexes against module names.
    stripped = module_prefix
    for pfx in ("base_model.model.", "base_model."):
        if stripped.startswith(pfx):
            stripped = stripped[len(pfx) :]
            break
    for pat, val in rank_pat.items():
        if stripped == pat or stripped.endswith(f".{pat}") or re.search(pat, stripped):
            r_eff = int(val)
            break
    for pat, val in alpha_pat.items():
        if stripped == pat or stripped.endswith(f".{pat}") or re.search(pat, stripped):
            alpha_eff = float(val)
            break
    if r_eff <= 0:
        raise ValueError(f"Resolved non-positive rank r={r_eff} for module {module_prefix!r}")
    return r_eff, alpha_eff


def _lora_scale(cfg: Dict[str, Any], module_prefix: str, r_from_tensor: int) -> float:
    r_eff, alpha_eff = _resolve_module_rank_alpha(cfg, module_prefix, r_from_tensor)
    if bool(cfg.get("use_rslora", False)):
        return float(alpha_eff) / math.sqrt(float(r_eff))
    return float(alpha_eff) / float(r_eff)


def _strip_peft_prefix(module_prefix: str) -> str:
    stripped = module_prefix
    for pfx in ("base_model.model.", "base_model."):
        if stripped.startswith(pfx):
            stripped = stripped[len(pfx) :]
            break
    return stripped


def is_global_attn_lora_module(module_prefix: str, global_layers: Set[int]) -> bool:
    m = _GLOBAL_LORA_PREFIX_RE.match(f"{module_prefix}.lora_A.weight")
    if m is None:
        return False
    return int(m.group("layer")) in global_layers


def merge_global_task_arithmetic_tensors(
    clean_tensors: Dict[str, Any],
    clean_cfg: Dict[str, Any],
    cand_tensors: Dict[str, Any],
    cand_cfg: Dict[str, Any],
    *,
    alpha: float,
    global_layers: Sequence[int] = DEFAULT_GLOBAL_LAYERS,
    mode: str = "exact",
    svd_rank: Optional[int] = None,
) -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any]]:
    """Pure-tensor implementation of `W_alpha = W_C + alpha * P_G(W_X - W_C)`.

    Returns `(merged_tensors, merged_adapter_config, report)`.
    """
    import torch

    alpha_f = float(alpha)
    if not math.isfinite(alpha_f) or not (0.0 <= alpha_f <= 2.0):
        raise ValueError(f"alpha must be finite in [0.0, 2.0] (got {alpha!r})")
    if mode not in ("exact", "svd"):
        raise ValueError(f"mode must be 'exact' or 'svd' (got {mode!r})")
    if svd_rank is not None and int(svd_rank) <= 0:
        raise ValueError(f"svd_rank must be > 0 (got {svd_rank!r})")

    global_set = {int(li) for li in global_layers}
    if not global_set:
        raise ValueError("global_layers must be non-empty")

    def _group_ab(tensors: Dict[str, Any], label: str) -> Tuple[Dict[str, Tuple[Any, Any]], Dict[str, Any]]:
        pairs: Dict[str, Dict[str, Any]] = {}
        extras: Dict[str, Any] = {}
        for k, t in tensors.items():
            if not bool(torch.isfinite(t).all()):
                raise ValueError(f"{label} tensor {k!r} contains non-finite values")
            m = _ANY_LORA_PREFIX_RE.match(k)
            if m is not None:
                pairs.setdefault(m.group("prefix"), {})[m.group("ab")] = t
            else:
                extras[k] = t
        complete: Dict[str, Tuple[Any, Any]] = {}
        for pfx, d in pairs.items():
            if "A" not in d or "B" not in d:
                raise ValueError(f"{label} LoRA module {pfx!r} missing A or B tensor")
            complete[pfx] = (d["A"], d["B"])
        return complete, extras

    clean_ab, clean_extras = _group_ab(clean_tensors, "clean")
    cand_ab, _cand_extras = _group_ab(cand_tensors, "candidate")

    all_prefixes = sorted(set(clean_ab.keys()) | set(cand_ab.keys()))
    merged_tensors: Dict[str, Any] = {}
    for ek, et in clean_extras.items():
        merged_tensors[ek] = et.detach().clone()

    out_cfg: Dict[str, Any] = json.loads(json.dumps(clean_cfg))
    out_cfg["use_rslora"] = False
    base_r = int(out_cfg.get("r", 16))
    base_alpha = float(out_cfg.get("lora_alpha", base_r))
    rank_pattern: Dict[str, int] = dict(out_cfg.get("rank_pattern") or {})
    alpha_pattern: Dict[str, float] = dict(out_cfg.get("alpha_pattern") or {})

    global_merged_count = 0
    non_global_clean_count = 0
    global_cand_only_count = 0
    max_delta_verify_err = 0.0
    max_svd_rel_err = 0.0

    for pfx in all_prefixes:
        is_glob = is_global_attn_lora_module(pfx, global_set)
        in_c = pfx in clean_ab
        in_x = pfx in cand_ab

        if not is_glob:
            # P_G is strictly zero off global layers: keep W_C verbatim (drop X-only non-global modules).
            if in_c:
                ac, bc = clean_ab[pfx]
                merged_tensors[f"{pfx}.lora_A.weight"] = ac.detach().clone()
                merged_tensors[f"{pfx}.lora_B.weight"] = bc.detach().clone()
                # P2-1: When clean_cfg had use_rslora=True and out_cfg normalizes use_rslora=False,
                # preserve exact effective scaling (alpha / sqrt(r)) via alpha_pattern = sc * rc.
                if bool(clean_cfg.get("use_rslora", False)):
                    rc_ng = int(ac.shape[0])
                    sc_ng = _lora_scale(clean_cfg, pfx, rc_ng)
                    pat_ng = _strip_peft_prefix(pfx)
                    rank_pattern[pat_ng] = rc_ng
                    alpha_pattern[pat_ng] = float(sc_ng * rc_ng)
                non_global_clean_count += 1
            continue

        # Global attention module: compute target delta = (1 - alpha) * dW_C + alpha * dW_X.
        if in_c:
            ac, bc = clean_ab[pfx]
            out_dtype = ac.dtype
            rc = int(ac.shape[0])
            sc = _lora_scale(clean_cfg, pfx, rc)
            if in_x:
                ax, bx = cand_ab[pfx]
                if tuple(ac.shape[1:]) != tuple(ax.shape[1:]) or tuple(bc.shape[:-1]) != tuple(bx.shape[:-1]):
                    raise ValueError(
                        f"Shape mismatch on global module {pfx!r}: "
                        f"clean A={tuple(ac.shape)} B={tuple(bc.shape)} vs "
                        f"cand A={tuple(ax.shape)} B={tuple(bx.shape)}"
                    )
        else:
            # Candidate-only global module (e.g. merged Clean base + fresh global-only LoRA W20G):
            # W_C has zero LoRA delta here, so target delta is alpha * dW_X.
            ax, bx = cand_ab[pfx]
            out_dtype = ax.dtype
            rc = 0
            sc = 0.0
            ac = bc = None
            global_cand_only_count += 1

        if in_x:
            ax, bx = cand_ab[pfx]
            rx = int(ax.shape[0])
            sx = _lora_scale(cand_cfg, pfx, rx)
        else:
            ax = bx = None
            rx = 0
            sx = 0.0

        # Exact target delta in FP64 for verification / SVD.
        if ac is not None and ax is not None:
            dw_c = sc * (bc.detach().to(torch.float64) @ ac.detach().to(torch.float64))
            dw_x = sx * (bx.detach().to(torch.float64) @ ax.detach().to(torch.float64))
            target_dw = (1.0 - alpha_f) * dw_c + alpha_f * dw_x
        elif ac is not None:
            dw_c = sc * (bc.detach().to(torch.float64) @ ac.detach().to(torch.float64))
            target_dw = (1.0 - alpha_f) * dw_c
        else:
            assert ax is not None and bx is not None
            dw_x = sx * (bx.detach().to(torch.float64) @ ax.detach().to(torch.float64))
            target_dw = alpha_f * dw_x

        pat_key = _strip_peft_prefix(pfx)

        # Fast exact paths for endpoints (alpha == 0.0 or alpha == 1.0) or single-sided modules.
        if alpha_f == 0.0:
            if ac is not None:
                a_out = ac.detach().clone()
                b_out = bc.detach().clone()
                r_out = rc
                a_scale_out = sc * rc
            else:
                assert ax is not None and bx is not None
                a_out = torch.zeros_like(ax)
                b_out = torch.zeros_like(bx)
                r_out = rx
                a_scale_out = float(rx)
        elif alpha_f == 1.0 and ax is not None:
            a_out = ax.detach().to(dtype=out_dtype).clone()
            b_out = bx.detach().to(dtype=out_dtype).clone()
            r_out = rx
            a_scale_out = sx * rx
        elif ac is None and ax is not None:
            a_out = ax.detach().to(dtype=out_dtype).clone()
            b_out = (bx.detach().to(torch.float64) * alpha_f).to(dtype=out_dtype)
            r_out = rx
            a_scale_out = sx * rx
        elif ax is None and ac is not None:
            a_out = ac.detach().to(dtype=out_dtype).clone()
            b_out = (bc.detach().to(torch.float64) * (1.0 - alpha_f)).to(dtype=out_dtype)
            r_out = rc
            a_scale_out = sc * rc
        elif mode == "exact":
            assert ac is not None and bc is not None and ax is not None and bx is not None
            r_out = rc + rx
            # Use unit effective scale (lora_alpha == r_out) so B blocks carry exact coefficients.
            a_scale_out = float(r_out)
            a_out = torch.cat([ac.detach().to(torch.float64), ax.detach().to(torch.float64)], dim=0).to(
                dtype=out_dtype
            )
            b_out = torch.cat(
                [
                    bc.detach().to(torch.float64) * ((1.0 - alpha_f) * sc),
                    bx.detach().to(torch.float64) * (alpha_f * sx),
                ],
                dim=1,
            ).to(dtype=out_dtype)
        else:
            # mode == "svd"
            u, s_vals, vh = torch.linalg.svd(target_dw, full_matrices=False)
            r_out = min(
                int(svd_rank) if svd_rank is not None else max(rc, rx),
                int(s_vals.shape[0]),
            )
            sq_s = torch.sqrt(s_vals[:r_out].clamp_min(0.0))
            b_out = (u[:, :r_out] * sq_s.unsqueeze(0)).to(dtype=out_dtype)
            a_out = (sq_s.unsqueeze(1) * vh[:r_out, :]).to(dtype=out_dtype)
            a_scale_out = float(r_out)
            rec_svd = b_out.to(torch.float64) @ a_out.to(torch.float64)
            denom = float(target_dw.norm().item())
            rel_err = float((rec_svd - target_dw).norm().item()) / max(denom, 1e-12)
            max_svd_rel_err = max(max_svd_rel_err, rel_err)

        if not (bool(torch.isfinite(a_out).all()) and bool(torch.isfinite(b_out).all())):
            raise RuntimeError(f"Non-finite merged LoRA tensor produced for {pfx!r}")

        merged_tensors[f"{pfx}.lora_A.weight"] = a_out.contiguous()
        merged_tensors[f"{pfx}.lora_B.weight"] = b_out.contiguous()

        eff_scale_out = float(a_scale_out) / float(r_out)
        rec_dw = eff_scale_out * (b_out.to(torch.float64) @ a_out.to(torch.float64))
        denom_v = float(target_dw.norm().item())
        ver_err = float((rec_dw - target_dw).norm().item()) / max(denom_v, 1e-12)
        max_delta_verify_err = max(max_delta_verify_err, ver_err)

        if r_out != base_r or abs(a_scale_out - base_alpha) > 1e-6:
            rank_pattern[pat_key] = int(r_out)
            alpha_pattern[pat_key] = float(a_scale_out)
        global_merged_count += 1

    if global_merged_count == 0:
        raise RuntimeError(
            f"Matched 0 global attention LoRA modules for global_layers={sorted(global_set)}"
        )

    out_cfg["rank_pattern"] = rank_pattern
    out_cfg["alpha_pattern"] = alpha_pattern

    report = {
        "alpha": alpha_f,
        "mode": mode,
        "svd_rank": svd_rank,
        "global_layers": sorted(global_set),
        "global_modules_merged": global_merged_count,
        "global_modules_cand_only": global_cand_only_count,
        "non_global_clean_modules_preserved": non_global_clean_count,
        "max_delta_rel_frobenius_err": round(max_delta_verify_err, 8),
        "max_svd_rel_frobenius_err": round(max_svd_rel_err, 8),
    }
    return merged_tensors, out_cfg, report


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def merge_global_task_arithmetic_dirs(
    clean_adapter_dir: Path,
    cand_adapter_dir: Path,
    output_dir: Path,
    *,
    alpha: float,
    global_layers: Sequence[int] = DEFAULT_GLOBAL_LAYERS,
    mode: str = "exact",
    svd_rank: Optional[int] = None,
) -> Dict[str, Any]:
    """Load two PEFT safetensors adapter dirs and save `W_alpha = W_C + alpha * P_G(W_X - W_C)`."""
    from safetensors.torch import load_file, save_file

    clean_dir = Path(clean_adapter_dir).resolve()
    cand_dir = Path(cand_adapter_dir).resolve()
    out_dir = Path(output_dir).resolve()

    clean_w = clean_dir / "adapter_model.safetensors"
    clean_c = clean_dir / "adapter_config.json"
    cand_w = cand_dir / "adapter_model.safetensors"
    cand_c = cand_dir / "adapter_config.json"
    for p in (clean_w, clean_c, cand_w, cand_c):
        if not p.is_file():
            raise FileNotFoundError(f"Missing required adapter artifact: {p}")

    clean_cfg = json.loads(clean_c.read_text(encoding="utf-8"))
    cand_cfg = json.loads(cand_c.read_text(encoding="utf-8"))
    clean_tensors = load_file(str(clean_w), device="cpu")
    cand_tensors = load_file(str(cand_w), device="cpu")

    merged_tensors, merged_cfg, report = merge_global_task_arithmetic_tensors(
        clean_tensors,
        clean_cfg,
        cand_tensors,
        cand_cfg,
        alpha=alpha,
        global_layers=global_layers,
        mode=mode,
        svd_rank=svd_rank,
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    out_w = out_dir / "adapter_model.safetensors"
    out_c = out_dir / "adapter_config.json"
    save_file(merged_tensors, str(out_w))
    out_c.write_text(json.dumps(merged_cfg, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    # Copy tokenizer files from clean adapter dir when present so PEFT/eval scripts load seamlessly.
    for tok_name in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "chat_template.jinja"):
        src_tok = clean_dir / tok_name
        if src_tok.is_file():
            (out_dir / tok_name).write_bytes(src_tok.read_bytes())

    full_report = {
        **report,
        "clean_adapter_dir": str(clean_dir),
        "clean_adapter_weights_sha256": _sha256_file(clean_w),
        "cand_adapter_dir": str(cand_dir),
        "cand_adapter_weights_sha256": _sha256_file(cand_w),
        "output_dir": str(out_dir),
        "output_weights_sha256": _sha256_file(out_w),
        "output_config_sha256": _sha256_file(out_c),
    }
    (out_dir / "merge_report.json").write_text(
        json.dumps(full_report, indent=2) + "\n", encoding="utf-8"
    )
    return full_report


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Zero-GPU-hour global-only LoRA task arithmetic merge: W_alpha = W_C + alpha * P_G(W_X - W_C)."
    )
    p.add_argument("--clean-adapter", required=True, help="Clean reference LoRA adapter dir (W_C)")
    p.add_argument("--cand-adapter", required=True, help="Candidate MongrelKV LoRA adapter dir (W_X)")
    p.add_argument("--output-dir", required=True, help="Output merged LoRA adapter dir")
    p.add_argument("--alpha", type=float, default=1.0, help="Projection interpolation alpha (e.g. 0.50, 0.75, 1.00)")
    p.add_argument(
        "--global-layers",
        default="5,11,17,23,29,35,41",
        help="Comma-separated global attention layer indices for P_G (default Bolt E4B: 5,11,17,23,29,35,41)",
    )
    p.add_argument(
        "--mode",
        choices=("exact", "svd"),
        default="exact",
        help="Global delta combination mode for 0 < alpha < 1 (exact block-concat via rank_pattern, or svd)",
    )
    p.add_argument(
        "--svd-rank",
        type=int,
        default=None,
        help="Target rank when --mode svd (default max(r_C, r_X))",
    )
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    report = merge_global_task_arithmetic_dirs(
        Path(args.clean_adapter),
        Path(args.cand_adapter),
        Path(args.output_dir),
        alpha=args.alpha,
        global_layers=parse_global_layers(args.global_layers),
        mode=args.mode,
        svd_rank=args.svd_rank,
    )
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
