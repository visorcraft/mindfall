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
import struct
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

DEFAULT_GLOBAL_LAYERS: Tuple[int, ...] = (5, 11, 17, 23, 29, 35, 41)
BASE_FINGERPRINT_FILENAME = "mindfall_base_fingerprint.json"
BASE_FINGERPRINT_SCHEMA_V1 = "mindfall.base_vo_fingerprint.v1"
BASE_FINGERPRINT_SCHEMA = "mindfall.base_vo_fingerprint.v2"
SUPPORTED_BASE_FINGERPRINT_SCHEMAS: Tuple[str, ...] = (
    BASE_FINGERPRINT_SCHEMA_V1,
    BASE_FINGERPRINT_SCHEMA,
)

_GLOBAL_LORA_PREFIX_RE = re.compile(
    r"^(?P<prefix>.*?\.layers\.(?P<layer>\d+)\.self_attn\.(?P<proj>q_proj|k_proj|v_proj|o_proj))\.lora_(?P<ab>[AB])\.weight$"
)
_ANY_LORA_PREFIX_RE = re.compile(r"^(?P<prefix>.+?)\.lora_(?P<ab>[AB])\.weight$")
_VO_WEIGHT_NAME_RE = re.compile(
    r"(?:^|\.)layers\.(?:5|11|17|23|29|35|41)\.self_attn\.(?:q_proj|k_proj|v_proj|o_proj)\.weight$"
)


def _path_looks_oscar_folded(path_str: str) -> bool:
    low = str(path_str or "").lower()
    return ("oscar_rv" in low) or ("oscar_rk" in low) or ("folded_base_model" in low)


def _hash_safetensors_vo_slice(
    model_dir: Path,
    *,
    max_bytes_per_tensor: Optional[int] = None,
) -> Optional[str]:
    """Compute an immutable SHA-256 over global Q/K/V/O weights in a local safetensors dir.

    - `max_bytes_per_tensor=None` (default, v2 schema): hashes the ENTIRE tensor payload
      in 1 MiB streaming chunks so tail NoPE / V/O rotations are always covered.
    - `max_bytes_per_tensor=4096` (legacy v1 compat): hashes the exact legacy 4,096-byte
      prefix per tensor to verify pre-existing `mindfall.base_vo_fingerprint.v1` adapters.
    """
    if not model_dir.is_dir():
        return None
    index_path = model_dir / "model.safetensors.index.json"
    shard_to_tensors: Dict[Path, List[str]] = {}
    if index_path.is_file():
        try:
            idx_obj = json.loads(index_path.read_text(encoding="utf-8"))
            wmap = idx_obj.get("weight_map") or {}
        except Exception:
            return None
        vo_names = sorted(k for k in wmap if _VO_WEIGHT_NAME_RE.search(str(k)))
        if not vo_names:
            vo_names = sorted(str(k) for k in wmap)[:8]
        for tname in vo_names:
            shard = model_dir / str(wmap[tname])
            shard_to_tensors.setdefault(shard, []).append(tname)
    else:
        st_files = sorted(model_dir.glob("*.safetensors"))
        if not st_files:
            return None
        for sf in st_files:
            shard_to_tensors[sf] = []

    h = hashlib.sha256()
    cfg_path = model_dir / "config.json"
    if cfg_path.is_file():
        h.update(b"config:")
        h.update(cfg_path.read_bytes())

    hashed_any = False
    for shard_path in sorted(shard_to_tensors.keys()):
        if not shard_path.is_file():
            return None
        with shard_path.open("rb") as f:
            raw_len = f.read(8)
            if len(raw_len) != 8:
                return None
            hdr_len = int(struct.unpack("<Q", raw_len)[0])
            if hdr_len <= 0 or hdr_len > 64 * 1024 * 1024:
                return None
            hdr_bytes = f.read(hdr_len)
            if len(hdr_bytes) != hdr_len:
                return None
            hdr = json.loads(hdr_bytes.decode("utf-8"))
            data_base = 8 + hdr_len
            targets = shard_to_tensors[shard_path]
            if not targets:
                all_keys = [k for k in hdr.keys() if k != "__metadata__"]
                targets = sorted(k for k in all_keys if _VO_WEIGHT_NAME_RE.search(str(k)))
                if not targets:
                    targets = sorted(all_keys)[:8]
            for tname in sorted(targets):
                meta = hdr.get(tname)
                if not isinstance(meta, dict):
                    continue
                offs = meta.get("data_offsets")
                if not isinstance(offs, list) or len(offs) != 2:
                    continue
                st_off, en_off = int(offs[0]), int(offs[1])
                if st_off < 0 or en_off < st_off:
                    continue
                f.seek(data_base + st_off)
                h.update(tname.encode("utf-8"))
                h.update(str(meta.get("dtype", "")).encode("utf-8"))
                h.update(json.dumps(meta.get("shape", [])).encode("utf-8"))
                h.update(struct.pack("<QQ", st_off, en_off))
                total_len = en_off - st_off
                remaining = (
                    min(int(max_bytes_per_tensor), total_len)
                    if max_bytes_per_tensor is not None
                    else total_len
                )
                while remaining > 0:
                    chunk = f.read(min(1024 * 1024, remaining))
                    if not chunk:
                        return None
                    h.update(chunk)
                    remaining -= len(chunk)
                hashed_any = True
    return h.hexdigest() if hashed_any else None


def read_base_fingerprint_file(dir_path: Path) -> Optional[Dict[str, Any]]:
    fp_path = Path(dir_path) / BASE_FINGERPRINT_FILENAME
    if not fp_path.is_file():
        return None
    try:
        obj = json.loads(fp_path.read_text(encoding="utf-8"))
        if isinstance(obj, dict) and obj.get("schema") in SUPPORTED_BASE_FINGERPRINT_SCHEMAS:
            return obj
    except Exception:
        return None
    return None


def compute_base_model_vo_fingerprint(
    model_path_or_id: str,
    *,
    is_oscar_rv_folded: Optional[bool] = None,
    rotation_kind: Optional[str] = None,
    rotation_layers: Optional[Sequence[int]] = None,
    rotation_sha256: Optional[str] = None,
) -> Dict[str, Any]:
    """Build or load an immutable V/O basis fingerprint (`v2` full-tensor SHA-256) for a model dir or ID."""
    raw = str(model_path_or_id or "").strip()
    p = Path(raw) if raw else None
    existing = read_base_fingerprint_file(p) if (p is not None and p.is_dir()) else None
    vo_sha = _hash_safetensors_vo_slice(p, max_bytes_per_tensor=None) if (p is not None and p.is_dir()) else None
    schema_out = BASE_FINGERPRINT_SCHEMA
    if vo_sha is None and existing is not None:
        vo_sha = existing.get("vo_basis_sha256")
        schema_out = str(existing.get("schema") or BASE_FINGERPRINT_SCHEMA)
    folded = (
        bool(is_oscar_rv_folded)
        if is_oscar_rv_folded is not None
        else (
            bool(existing.get("is_oscar_rv_folded"))
            if existing is not None and "is_oscar_rv_folded" in existing
            else _path_looks_oscar_folded(raw)
        )
    )
    rot_kind = rotation_kind or (existing.get("rotation_kind") if existing else None)
    if rot_kind is None and folded:
        rot_kind = "oscar_rv"
    rot_layers = (
        [int(x) for x in rotation_layers]
        if rotation_layers is not None
        else (existing.get("rotation_layers") if existing else None)
    )
    rot_sha = rotation_sha256 or (existing.get("rotation_sha256") if existing else None)
    return {
        "schema": schema_out,
        "base_model_name_or_path": raw,
        "vo_basis_sha256": vo_sha,
        "is_oscar_rv_folded": folded,
        "rotation_kind": rot_kind,
        "rotation_layers": rot_layers,
        "rotation_sha256": rot_sha,
    }


def write_base_fingerprint_file(dir_path: Path, fp: Dict[str, Any]) -> Path:
    out_path = Path(dir_path) / BASE_FINGERPRINT_FILENAME
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(fp, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return out_path


def verify_adapter_base_compatibility(
    runtime_model_path: str,
    adapter_dir: Path,
    *,
    allow_mismatched_base: bool = False,
) -> Dict[str, Any]:
    """Fail closed before PeftModel attachment if runtime `--model` V/O basis disagrees with adapter."""
    if allow_mismatched_base:
        return {"checked": False, "skipped_allow_mismatched_base": True}
    adp_dir = Path(adapter_dir)
    cfg_path = adp_dir / "adapter_config.json"
    adp_cfg = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.is_file() else {}
    adp_base = str(adp_cfg.get("base_model_name_or_path") or "").strip()

    adp_fp = read_base_fingerprint_file(adp_dir)
    if adp_fp is None and adp_base:
        adp_fp = compute_base_model_vo_fingerprint(adp_base)
    rt_fp = compute_base_model_vo_fingerprint(str(runtime_model_path or "").strip())

    adp_folded = bool(adp_fp.get("is_oscar_rv_folded")) if adp_fp else _path_looks_oscar_folded(adp_base)
    rt_folded = bool(rt_fp.get("is_oscar_rv_folded"))
    if adp_folded != rt_folded:
        raise ValueError(
            f"Adapter/base OSCAR rotation mismatch: adapter {adp_dir} expects "
            f"is_oscar_rv_folded={adp_folded} (base={adp_base!r}), but runtime --model "
            f"{runtime_model_path!r} has is_oscar_rv_folded={rt_folded}. "
            "Attach OSCAR-folded adapters ONLY to their exact folded base model."
        )

    adp_schema = adp_fp.get("schema") if adp_fp else None
    rt_schema = rt_fp.get("schema")
    adp_sha = adp_fp.get("vo_basis_sha256") if adp_fp else None
    rt_sha = rt_fp.get("vo_basis_sha256")
    rt_str = str(runtime_model_path or "").strip()
    legacy_v1_slice_verified = False

    if adp_schema == BASE_FINGERPRINT_SCHEMA_V1 and adp_sha:
        # Backwards-compatible verification of pre-existing `v1` (4,096-byte slice) adapter fingerprints!
        rt_v1_sha: Optional[str] = None
        if rt_str and Path(rt_str).is_dir():
            rt_v1_sha = _hash_safetensors_vo_slice(Path(rt_str), max_bytes_per_tensor=4096)
        if rt_v1_sha is None and rt_schema == BASE_FINGERPRINT_SCHEMA_V1:
            rt_v1_sha = rt_sha
        if not rt_v1_sha:
            raise ValueError(
                f"Adapter/base legacy v1 V/O basis fingerprint incomplete: adapter {adp_dir} "
                f"vo_basis_sha256={adp_sha[:16]}... (v1) cannot be verified against runtime --model "
                f"{runtime_model_path!r} (pass --allow-mismatched-base to override)."
            )
        if adp_sha != rt_v1_sha:
            raise ValueError(
                f"Adapter/base immutable V/O basis fingerprint mismatch (v1): adapter {adp_dir} "
                f"vo_basis_sha256={adp_sha[:16]}... (base={adp_base!r}) != runtime --model "
                f"{runtime_model_path!r} v1_sha256={rt_v1_sha[:16]}.... "
                "Refusing to attach LoRA onto a different base/rotation basis (pass --allow-mismatched-base to override)."
            )
        hash_verified = True
        legacy_v1_slice_verified = True
    elif adp_sha and rt_sha:
        if rt_schema != BASE_FINGERPRINT_SCHEMA or (adp_schema is not None and adp_schema != BASE_FINGERPRINT_SCHEMA):
            raise ValueError(
                f"Adapter/base V/O fingerprint schema mismatch: adapter={adp_schema!r} vs runtime={rt_schema!r} "
                "(pass --allow-mismatched-base to override)."
            )
        if adp_sha != rt_sha:
            raise ValueError(
                f"Adapter/base immutable V/O basis fingerprint mismatch: adapter {adp_dir} "
                f"vo_basis_sha256={adp_sha[:16]}... (base={adp_base!r}) != runtime --model "
                f"{runtime_model_path!r} vo_basis_sha256={rt_sha[:16]}.... "
                "Refusing to attach LoRA onto a different base/rotation basis (pass --allow-mismatched-base to override)."
            )
        hash_verified = True
    elif adp_sha or rt_sha:
        # `#864` P1-4: Fail closed whenever only one side has a tensor hash (never silently return checked=True!).
        raise ValueError(
            f"Adapter/base immutable V/O basis fingerprint incomplete: adapter {adp_dir} "
            f"vo_basis_sha256={adp_sha!r} (base={adp_base!r}) vs runtime --model "
            f"{runtime_model_path!r} vo_basis_sha256={rt_sha!r}. "
            "Cannot verify exact basis equality (pass --allow-mismatched-base to override)."
        )
    else:
        # Neither side is a local safetensors dir (e.g. remote HF model IDs): require exact base ID match.
        if not adp_base or not rt_str or adp_base != rt_str:
            raise ValueError(
                f"Adapter/base identity mismatch without local V/O hashes: adapter {adp_dir} "
                f"base={adp_base!r} != runtime --model {rt_str!r}. "
                "Cannot verify basis compatibility (pass --allow-mismatched-base to override)."
            )
        hash_verified = False

    adp_rot_sha = adp_fp.get("rotation_sha256") if adp_fp else None
    rt_rot_sha = rt_fp.get("rotation_sha256")
    if (adp_rot_sha or rt_rot_sha) and adp_rot_sha != rt_rot_sha:
        raise ValueError(
            f"Adapter/base rotation_sha256 mismatch: {adp_rot_sha!r} != {rt_rot_sha!r}"
        )
    return {
        "checked": True,
        "hash_verified": hash_verified,
        "legacy_v1_slice_verified": legacy_v1_slice_verified,
        "adapter_base": adp_base,
        "runtime_model": rt_str,
        "is_oscar_rv_folded": rt_folded,
        "vo_basis_sha256": rt_sha or adp_sha,
    }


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


def _peft_pattern_matches(pattern: str, stripped_module: str) -> bool:
    """Match PEFT `get_pattern_key` semantics: exact or end-anchored regex match only."""
    if stripped_module == pattern or stripped_module.endswith(f".{pattern}"):
        return True
    try:
        return re.fullmatch(rf"(?:.*\.)?{pattern}", stripped_module) is not None
    except re.error:
        return False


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
    stripped = _strip_peft_prefix(module_prefix)
    for pat, val in rank_pat.items():
        if _peft_pattern_matches(str(pat), stripped):
            r_eff = int(val)
            break
    for pat, val in alpha_pat.items():
        if _peft_pattern_matches(str(pat), stripped):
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
    residual: bool = False,
    allow_mismatched_base: bool = False,
    clean_base_fingerprint: Optional[Dict[str, Any]] = None,
    cand_base_fingerprint: Optional[Dict[str, Any]] = None,
) -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any]]:
    """Pure-tensor implementation of global-only LoRA task arithmetic merge.

    When `residual=False` (default, both adapters trained on the same base `B`):
        `W_alpha = W_C + alpha * P_G(W_X - W_C)`  (global delta `(1 - alpha) dW_C + alpha dW_X`).
    When `residual=True` (`W_X` is a residual adapter trained on top of Clean-merged base `B + dW_C`):
        `W_alpha = W_C + alpha * P_G(W_X)`        (global delta `dW_C + alpha dW_X`).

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

    # P1-3 (#781/#783) + P1-6 (#755/#756): Verify immutable V/O base & rotation fingerprints
    # rather than relying only on path substrings so two unrelated folded models never merge silently.
    clean_base = str(clean_cfg.get("base_model_name_or_path") or "").strip()
    cand_base = str(cand_cfg.get("base_model_name_or_path") or "").strip()
    clean_fp = clean_base_fingerprint or (
        compute_base_model_vo_fingerprint(clean_base) if clean_base else None
    )
    cand_fp = cand_base_fingerprint or (
        compute_base_model_vo_fingerprint(cand_base) if cand_base else None
    )
    clean_oscar = (
        bool(clean_fp.get("is_oscar_rv_folded"))
        if clean_fp is not None
        else _path_looks_oscar_folded(clean_base)
    )
    cand_oscar = (
        bool(cand_fp.get("is_oscar_rv_folded"))
        if cand_fp is not None
        else _path_looks_oscar_folded(cand_base)
    )
    clean_vo_sha = clean_fp.get("vo_basis_sha256") if clean_fp else None
    cand_vo_sha = cand_fp.get("vo_basis_sha256") if cand_fp else None
    clean_rot_sha = clean_fp.get("rotation_sha256") if clean_fp else None
    cand_rot_sha = cand_fp.get("rotation_sha256") if cand_fp else None

    if not allow_mismatched_base:
        if clean_oscar != cand_oscar:
            raise ValueError(
                f"OSCAR R_V basis mismatch between clean base ({clean_base!r}) and cand base ({cand_base!r}); "
                "cannot linearly combine LoRA deltas across rotated vs unrotated V/O bases"
            )
        if clean_rot_sha and cand_rot_sha and clean_rot_sha != cand_rot_sha:
            raise ValueError(
                f"OSCAR rotation_sha256 mismatch between clean ({clean_rot_sha[:16]}...) "
                f"and cand ({cand_rot_sha[:16]}...); refusing to combine two different rotated bases"
            )
        if not residual:
            if clean_vo_sha and cand_vo_sha and clean_vo_sha != cand_vo_sha:
                raise ValueError(
                    f"Immutable base V/O fingerprint mismatch: clean vo_basis_sha256={clean_vo_sha[:16]}... "
                    f"!= cand vo_basis_sha256={cand_vo_sha[:16]}.... "
                    "If cand_adapter was trained on a Clean-merged base (B + dW_C), pass --residual."
                )
            if clean_base and cand_base and clean_base != cand_base:
                raise ValueError(
                    f"Base model mismatch: clean_base={clean_base!r} != cand_base={cand_base!r}. "
                    "If cand_adapter was trained on a Clean-merged base (B + dW_C), pass --residual; "
                    "otherwise verify both adapters share the same base (or pass --allow-mismatched-base)."
                )
        elif clean_oscar and cand_oscar and not (clean_rot_sha and cand_rot_sha):
            # Residual merge across two OSCAR-folded paths without identical rotation_sha256:
            # require matching vo_basis_sha256 or identical base path so unrelated folds fail closed.
            if (clean_vo_sha and cand_vo_sha and clean_vo_sha != cand_vo_sha) or (
                not (clean_vo_sha and cand_vo_sha) and clean_base and cand_base and clean_base != cand_base
            ):
                raise ValueError(
                    f"Refusing residual merge across unverified OSCAR-folded bases ({clean_base!r} vs {cand_base!r}) "
                    "without matching rotation_sha256 / vo_basis_sha256."
                )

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
    # P1-5 (#755/#756): Rebuild rank_pattern/alpha_pattern cleanly from emitted tensors only
    # (never inherit stale clean_cfg overrides that can shadow emitted tensor ranks!).
    rank_pattern: Dict[str, int] = {}
    alpha_pattern: Dict[str, float] = {}

    global_merged_count = 0
    cand_global_matched_count = 0
    non_global_clean_count = 0
    global_cand_only_count = 0
    cand_only_module_names: Set[str] = set()
    emitted_global_targets: List[Tuple[str, Any, Any, Any, int]] = []
    max_svd_rel_err = 0.0

    c_coeff = 1.0 if residual else (1.0 - alpha_f)

    for pfx in all_prefixes:
        is_glob = is_global_attn_lora_module(pfx, global_set)
        in_c = pfx in clean_ab
        in_x = pfx in cand_ab
        pat_key = _strip_peft_prefix(pfx)

        if not is_glob:
            # P_G is strictly zero off global layers: keep W_C verbatim (drop X-only non-global modules).
            if in_c:
                ac, bc = clean_ab[pfx]
                rc_ng = int(ac.shape[0])
                sc_ng = _lora_scale(clean_cfg, pfx, rc_ng)
                a_scale_ng = float(sc_ng * rc_ng)
                merged_tensors[f"{pfx}.lora_A.weight"] = ac.detach().clone()
                merged_tensors[f"{pfx}.lora_B.weight"] = bc.detach().clone()
                if rc_ng != base_r or abs(a_scale_ng - base_alpha) > 1e-6:
                    rank_pattern[pat_key] = rc_ng
                    alpha_pattern[pat_key] = a_scale_ng
                non_global_clean_count += 1
            continue

        # Global attention module: target delta = c_coeff * dW_C + alpha * dW_X.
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
            ax, bx = cand_ab[pfx]
            out_dtype = ax.dtype
            rc = 0
            sc = 0.0
            ac = bc = None
            global_cand_only_count += 1
            cand_only_module_names.add(pat_key)

        if in_x:
            cand_global_matched_count += 1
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
            target_dw = c_coeff * dw_c + alpha_f * dw_x
        elif ac is not None:
            dw_c = sc * (bc.detach().to(torch.float64) @ ac.detach().to(torch.float64))
            target_dw = c_coeff * dw_c
        else:
            assert ax is not None and bx is not None
            dw_x = sx * (bx.detach().to(torch.float64) @ ax.detach().to(torch.float64))
            target_dw = alpha_f * dw_x

        # Fast exact paths when one side has zero weight or is absent.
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
        elif c_coeff == 0.0 and ax is not None:
            a_out = ax.detach().to(dtype=out_dtype).clone()
            b_out = (bx.detach().to(torch.float64) * alpha_f).to(dtype=out_dtype)
            r_out = rx
            a_scale_out = sx * rx
        elif ac is None and ax is not None:
            a_out = ax.detach().to(dtype=out_dtype).clone()
            b_out = (bx.detach().to(torch.float64) * alpha_f).to(dtype=out_dtype)
            r_out = rx
            a_scale_out = sx * rx
        elif ax is None and ac is not None:
            a_out = ac.detach().to(dtype=out_dtype).clone()
            b_out = (bc.detach().to(torch.float64) * c_coeff).to(dtype=out_dtype)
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
                    bc.detach().to(torch.float64) * (c_coeff * sc),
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

        if r_out != base_r or abs(a_scale_out - base_alpha) > 1e-6:
            rank_pattern[pat_key] = int(r_out)
            alpha_pattern[pat_key] = float(a_scale_out)
        emitted_global_targets.append((pfx, a_out, b_out, target_dw, int(r_out)))
        global_merged_count += 1

    if global_merged_count == 0:
        raise RuntimeError(
            f"Matched 0 global attention LoRA modules for global_layers={sorted(global_set)}"
        )
    # P1-4 (#781/#783): Never silently zero out clean global weights at alpha > 0 when the
    # candidate adapter contains zero matching global modules!
    if alpha_f > 0.0 and cand_global_matched_count == 0:
        raise ValueError(
            f"Candidate adapter matched 0 global attention LoRA modules for global_layers={sorted(global_set)} "
            f"with alpha={alpha_f}; refusing to silently scale/zero clean global weights"
        )

    out_cfg["rank_pattern"] = rank_pattern
    out_cfg["alpha_pattern"] = alpha_pattern

    # P1-4 (#781/#783): Use exact PEFT 0.22 `re.fullmatch` semantics and full module names
    # (never bare proj names or `re.search`, which either leak onto SWA layers or let PEFT drop modules).
    if cand_only_module_names:
        tm = out_cfg.get("target_modules")
        if isinstance(tm, list):
            for mod_name in sorted(cand_only_module_names):
                already_matched = any(
                    mod_name == str(t) or mod_name.endswith(f".{t}") for t in tm
                )
                if not already_matched:
                    tm.append(mod_name)
            out_cfg["target_modules"] = tm
        elif isinstance(tm, str) and tm:
            missing_cand_pfxs = [
                mod_name
                for mod_name in sorted(cand_only_module_names)
                if re.fullmatch(tm, mod_name) is None
            ]
            if missing_cand_pfxs:
                extra_rx = "|".join(re.escape(mp) for mp in missing_cand_pfxs)
                out_cfg["target_modules"] = f"(?:{tm})|(?:{extra_rx})"
        else:
            out_cfg["target_modules"] = sorted(cand_only_module_names)

    # Verify target_modules matches every emitted global module under PEFT 0.22 exact semantics.
    final_tm = out_cfg.get("target_modules")
    for pfx, _a_out, _b_out, _tdw, _r_out in emitted_global_targets:
        stripped = _strip_peft_prefix(pfx)
        if isinstance(final_tm, str) and final_tm:
            if re.fullmatch(final_tm, stripped) is None:
                raise RuntimeError(
                    f"Merged target_modules regex {final_tm!r} fails PEFT re.fullmatch on emitted global module {stripped!r}"
                )
        elif isinstance(final_tm, list):
            if not any(stripped == str(t) or stripped.endswith(f".{t}") for t in final_tm):
                raise RuntimeError(
                    f"Merged target_modules list does not cover emitted global module {stripped!r}"
                )

    # P1-5 (#755/#756): Verify every emitted global module using the FINAL serialized out_cfg
    # (exact PEFT pattern resolution) so stale/shadowed patterns can never pass silently!
    max_delta_verify_err = 0.0
    for pfx, a_out, b_out, target_dw, r_out in emitted_global_targets:
        r_ver, alpha_ver = _resolve_module_rank_alpha(out_cfg, pfx, r_out)
        if r_ver != r_out:
            raise RuntimeError(
                f"Serialized adapter_config rank mismatch on {pfx!r}: emitted r={r_out}, resolved r={r_ver}"
            )
        eff_scale_ver = float(alpha_ver) / float(r_ver)
        rec_dw = eff_scale_ver * (b_out.to(torch.float64) @ a_out.to(torch.float64))
        denom_v = float(target_dw.norm().item())
        ver_err = float((rec_dw - target_dw).norm().item()) / max(denom_v, 1e-12)
        max_delta_verify_err = max(max_delta_verify_err, ver_err)

    report = {
        "alpha": alpha_f,
        "mode": mode,
        "residual": bool(residual),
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
    residual: bool = False,
    allow_mismatched_base: bool = False,
) -> Dict[str, Any]:
    """Load two PEFT safetensors adapter dirs and save global-only task arithmetic merge."""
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
    clean_fp = read_base_fingerprint_file(clean_dir)
    cand_fp = read_base_fingerprint_file(cand_dir)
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
        residual=residual,
        allow_mismatched_base=allow_mismatched_base,
        clean_base_fingerprint=clean_fp,
        cand_base_fingerprint=cand_fp,
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    out_w = out_dir / "adapter_model.safetensors"
    out_c = out_dir / "adapter_config.json"
    save_file(merged_tensors, str(out_w))
    out_c.write_text(json.dumps(merged_cfg, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    # P1-3 (#781/#783): Persist immutable V/O base fingerprint sidecar on merged adapter.
    merged_base_fp = clean_fp or compute_base_model_vo_fingerprint(
        str(merged_cfg.get("base_model_name_or_path") or "")
    )
    write_base_fingerprint_file(out_dir, merged_base_fp)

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
    p.add_argument(
        "--residual",
        action="store_true",
        help="Treat --cand-adapter as a residual adapter trained on top of Clean-merged base (computes dW_C + alpha*dW_X)",
    )
    p.add_argument(
        "--allow-mismatched-base",
        action="store_true",
        help="Override base_model_name_or_path compatibility check (advanced/manual verification only)",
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
        residual=bool(args.residual),
        allow_mismatched_base=bool(args.allow_mismatched_base),
    )
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
