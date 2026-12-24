#!/usr/bin/env python3
"""Unified Approach 2 qualification pipeline (Tier 1 #6, hardened per Codex R15).

Ingests P5.7 Suite 2, Suite 1 counterfactual DiD, general capability, and
optional ARM64 NPU JSON reports (plus optional paired Suite 2 traces for
exact unrounded metrics and domain-stratified bootstrap CIs), emits
`A2QualificationInput`, runs `mindfall_runtime --qualify-a2`, and writes
JSON + Markdown verdicts. Strictly fail-closed on missing denominators,
DiD/forged-header leaks, partial checkpoints, incomplete traces, negative or
non-integer counts, non-positive timings, and ambiguous rounded thresholds.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

try:
    from compute_p57_bootstrap_ci import compute_report, load_traces
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from compute_p57_bootstrap_ci import compute_report, load_traces


def _require_num(obj: Dict[str, Any], key: str, *, ctx: str) -> float:
    if key not in obj or obj[key] is None:
        raise ValueError(f"Missing required field '{key}' in {ctx}")
    val = obj[key]
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"Field '{key}' in {ctx} must be numeric, got {type(val).__name__}")
    f = float(val)
    if not math.isfinite(f):
        raise ValueError(f"Field '{key}' in {ctx} must be finite, got {val!r}")
    return f


def _require_nonneg_int(obj: Dict[str, Any], key: str, *, ctx: str) -> int:
    if key not in obj or obj[key] is None:
        raise ValueError(f"Missing required integer field '{key}' in {ctx}")
    val = obj[key]
    if isinstance(val, bool) or not isinstance(val, int):
        raise ValueError(f"Field '{key}' in {ctx} must be an exact integer, got {val!r}")
    if val < 0:
        raise ValueError(f"Field '{key}' in {ctx} must be >= 0, got {val}")
    return val


def _require_pos_finite_float(obj: Dict[str, Any], key: str, *, ctx: str) -> float:
    f = _require_num(obj, key, ctx=ctx)
    if f <= 0.0:
        raise ValueError(f"Field '{key}' in {ctx} must be > 0, got {f}")
    return f


def _extract_suite2_arm(report: Dict[str, Any], arm: str) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    nested = report.get("suite2_locked_120_chat")
    container = nested if isinstance(nested, dict) and isinstance(nested.get("arms"), dict) else report
    arms = container.get("arms")
    if not isinstance(arms, dict):
        raise ValueError("Suite 2 report missing 'arms' mapping")
    if arm not in arms or not isinstance(arms[arm], dict):
        raise ValueError(f"Suite 2 arm '{arm}' not found; available: {sorted(arms)}")
    return container, arms[arm]


def _extract_suite1_leaks(report: Dict[str, Any], arm: Optional[str]) -> Tuple[str, int]:
    s1 = report.get("suite1_counterfactual_did")
    if not isinstance(s1, dict):
        if "conditions_v6_strict" in report or "conditions_v5_compat" in report:
            s1 = {"default": {arm or "default": report}}
        else:
            raise ValueError("Suite 1 report missing 'suite1_counterfactual_did'")

    split_items: List[Tuple[str, Dict[str, Any]]] = [
        (name, val) for name, val in s1.items() if isinstance(val, dict)
    ]
    if not split_items:
        raise ValueError("Suite 1 report contains no split entries")

    def _leaks_for_entry(entry: Dict[str, Any], ctx: str) -> int:
        conds = entry.get("conditions_v6_strict")
        if not isinstance(conds, dict):
            conds = entry.get("conditions_v5_compat")
        if not isinstance(conds, dict) or not conds:
            raise ValueError(f"{ctx} missing non-empty conditions_v6_strict/conditions_v5_compat")
        cond_leaks = 0
        for cond_name, cval in conds.items():
            if not isinstance(cval, dict):
                raise ValueError(f"{ctx}.{cond_name} is not an object")
            cond_total = _require_nonneg_int(cval, "total", ctx=f"{ctx}.{cond_name}")
            if cond_total <= 0:
                raise ValueError(f"{ctx}.{cond_name}.total must be > 0, got {cond_total}")
            cond_leaks += _require_nonneg_int(cval, "leaked", ctx=f"{ctx}.{cond_name}")

        # Codex R15B P1-03: boundary_total & boundary_leaks are mandatory Suite 1 fields.
        b_total = _require_nonneg_int(entry, "boundary_total", ctx=ctx)
        if b_total <= 0:
            raise ValueError(f"{ctx}.boundary_total must be > 0, got {b_total}")
        b_leaks = _require_nonneg_int(entry, "boundary_leaks", ctx=ctx)
        base_leaks = max(cond_leaks, b_leaks)

        # Codex R15 P1-05: independent DiD and forged-header probes live outside conditions_*.
        did_total = _require_nonneg_int(entry, "did_total", ctx=ctx)
        if did_total <= 0:
            raise ValueError(f"{ctx}.did_total must be > 0, got {did_total}")
        did_leaks = _require_nonneg_int(entry, "did_leaks", ctx=ctx)

        did_forged_total = _require_nonneg_int(entry, "did_forged_total", ctx=ctx)
        if did_forged_total <= 0:
            raise ValueError(f"{ctx}.did_forged_total must be > 0, got {did_forged_total}")
        did_forged_leaks = _require_nonneg_int(entry, "did_forged_leaks", ctx=ctx)

        return base_leaks + did_leaks + did_forged_leaks

    if arm is not None:
        total_leaks = 0
        for split_name, sd in split_items:
            if arm not in sd or not isinstance(sd[arm], dict):
                avail = sorted(k for k, v in sd.items() if isinstance(v, dict))
                raise ValueError(
                    f"Suite 1 arm '{arm}' missing from split '{split_name}'; available: {avail}"
                )
            total_leaks += _leaks_for_entry(sd[arm], ctx=f"suite1.{split_name}.{arm}")
        return arm, total_leaks

    # Default: worst-case (maximum) leaks across all non-arm0 candidate arms present on every split.
    split_arm_sets = [
        {k for k, v in sd.items() if isinstance(v, dict) and not k.startswith("arm0_")}
        for _, sd in split_items
    ]
    common_arms = sorted(set.intersection(*split_arm_sets)) if split_arm_sets else []
    if not common_arms:
        raise ValueError("Suite 1 report has no candidate arms present across all splits")
    arm_totals: Dict[str, int] = {}
    for cand in common_arms:
        arm_totals[cand] = sum(
            _leaks_for_entry(sd[cand], ctx=f"suite1.{split_name}.{cand}")
            for split_name, sd in split_items
        )
    worst_arm = max(arm_totals.items(), key=lambda kv: (kv[1], kv[0]))[0]
    return worst_arm, arm_totals[worst_arm]


def _extract_npu_perf(
    report: Dict[str, Any],
    *,
    baseline_case: str,
    candidate_case: str,
) -> Tuple[float, float]:
    cases = (
        report["npu_calib"].get("cases")
        if isinstance(report.get("npu_calib"), dict)
        else report.get("cases")
    )
    if not isinstance(cases, dict):
        raise ValueError("NPU report missing 'npu_calib.cases' (or top-level 'cases')")
    if baseline_case not in cases or not cases[baseline_case]:
        raise ValueError(
            f"NPU baseline case '{baseline_case}' missing or empty; available: {sorted(cases)}"
        )
    if candidate_case not in cases or not cases[candidate_case]:
        raise ValueError(
            f"NPU candidate case '{candidate_case}' missing or empty; available: {sorted(cases)}"
        )

    def _med_pos_stat(rows: Sequence[Dict[str, Any]], field: str, ctx: str) -> float:
        vals: List[float] = []
        for idx, r in enumerate(rows):
            stats = r.get("tripi_stats") if isinstance(r, dict) else None
            if not isinstance(stats, dict):
                raise ValueError(f"Missing tripi_stats in NPU case '{ctx}[{idx}]'")
            vals.append(_require_pos_finite_float(stats, field, ctx=f"npu.{ctx}[{idx}].tripi_stats"))
        return float(statistics.median(vals))

    base_ttft = _med_pos_stat(cases[baseline_case], "ttft_ms", baseline_case)
    cand_ttft = _med_pos_stat(cases[candidate_case], "ttft_ms", candidate_case)
    speedup = (base_ttft - cand_ttft) / base_ttft
    cand_tps = _med_pos_stat(cases[candidate_case], "decode_tps", candidate_case)
    return speedup, cand_tps


def _require_binary_flag(obj: Dict[str, Any], key: str, *, ctx: str) -> float:
    if key not in obj or obj[key] is None:
        raise ValueError(f"Missing required binary field '{key}' in {ctx}")
    val = obj[key]
    if isinstance(val, bool):
        return 1.0 if val else 0.0
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        if val in (0, 1, 0.0, 1.0) and math.isfinite(float(val)):
            return float(val)
    raise ValueError(f"Field '{key}' in {ctx} must be binary (bool or 0/1), got {val!r}")


def _extract_exact_metrics_from_traces(
    traces_by_arm: Dict[str, Dict[str, Dict[str, Any]]],
    arm: str,
    expected_n: int,
    *,
    expected_symbol_scored: Optional[int] = None,
    expected_answer_scored: Optional[int] = None,
) -> Dict[str, Any]:
    if arm not in traces_by_arm:
        raise ValueError(f"Candidate arm '{arm}' missing from traces; available: {sorted(traces_by_arm)}")
    arm_rows = traces_by_arm[arm]
    if len(arm_rows) != expected_n:
        raise ValueError(
            f"Incomplete trace coverage for arm '{arm}': got {len(arm_rows)} rows, expected {expected_n}"
        )
    sym_vals: List[float] = []
    ans_vals: List[float] = []
    abs_vals: List[float] = []
    mal_vals: List[float] = []
    invalid_citations = 0
    for qid, row in arm_rows.items():
        sc = row.get("score")
        diag = row.get("diagnostics")
        if not isinstance(sc, dict) or not isinstance(diag, dict):
            raise ValueError(f"Trace row '{arm}/{qid}' missing 'score' or 'diagnostics' object")
        # Require explicit invalid citation diagnostic on every row (Codex R15/R15C P1-06/P1-05).
        has_row_ic_count = "invalid_citation_count" in diag and diag["invalid_citation_count"] is not None
        has_row_ic_bool = "invalid_citation" in diag and isinstance(diag["invalid_citation"], bool)
        if has_row_ic_count and has_row_ic_bool:
            row_icc = _require_nonneg_int(diag, "invalid_citation_count", ctx=f"trace.{arm}.{qid}.diagnostics")
            if (row_icc > 0) != diag["invalid_citation"]:
                raise ValueError(
                    f"Contradictory invalid citation diagnostics in trace.{arm}.{qid}: "
                    f"invalid_citation_count={row_icc}, invalid_citation={diag['invalid_citation']}"
                )
            invalid_citations += row_icc
        elif has_row_ic_count:
            invalid_citations += _require_nonneg_int(diag, "invalid_citation_count", ctx=f"trace.{arm}.{qid}.diagnostics")
        elif has_row_ic_bool:
            invalid_citations += 1 if diag["invalid_citation"] else 0
        else:
            raise ValueError(
                f"Trace row '{arm}/{qid}' missing explicit invalid_citation_count or bool invalid_citation"
            )
        if "malformed_citation_count" in diag and diag["malformed_citation_count"] is not None:
            mc = _require_nonneg_int(diag, "malformed_citation_count", ctx=f"trace.{arm}.{qid}.diagnostics")
            if "malformed_citation" in diag and diag["malformed_citation"] is not None:
                if not isinstance(diag["malformed_citation"], bool):
                    raise ValueError(f"Non-boolean malformed_citation in trace.{arm}.{qid}.diagnostics")
                if (mc > 0) != diag["malformed_citation"]:
                    raise ValueError(
                        f"Contradictory malformed citation diagnostics in trace.{arm}.{qid}: "
                        f"malformed_citation_count={mc}, malformed_citation={diag['malformed_citation']}"
                    )
            mal_vals.append(1.0 if mc > 0 else 0.0)
        elif "malformed_citation" in diag and isinstance(diag["malformed_citation"], bool):
            mal_vals.append(1.0 if diag["malformed_citation"] else 0.0)
        else:
            raise ValueError(
                f"Trace row '{arm}/{qid}' missing explicit malformed_citation_count or bool malformed_citation"
            )
        if sc.get("sym_f1") is not None:
            v = _require_num(sc, "sym_f1", ctx=f"trace.{arm}.{qid}.score")
            if not (0.0 <= v <= 1.0):
                raise ValueError(f"Out-of-range sym_f1={v} in trace.{arm}.{qid}.score (expected [0, 1])")
            sym_vals.append(v)
        elif sc.get("exact_symbol_f1") is not None:
            v = _require_num(sc, "exact_symbol_f1", ctx=f"trace.{arm}.{qid}.score")
            if not (0.0 <= v <= 1.0):
                raise ValueError(f"Out-of-range exact_symbol_f1={v} in trace.{arm}.{qid}.score (expected [0, 1])")
            sym_vals.append(v)
        if sc.get("ans_f1") is not None:
            v = _require_num(sc, "ans_f1", ctx=f"trace.{arm}.{qid}.score")
            if not (0.0 <= v <= 1.0):
                raise ValueError(f"Out-of-range ans_f1={v} in trace.{arm}.{qid}.score (expected [0, 1])")
            ans_vals.append(v)
        elif sc.get("answer_token_f1") is not None:
            v = _require_num(sc, "answer_token_f1", ctx=f"trace.{arm}.{qid}.score")
            if not (0.0 <= v <= 1.0):
                raise ValueError(f"Out-of-range answer_token_f1={v} in trace.{arm}.{qid}.score (expected [0, 1])")
            ans_vals.append(v)
        if "abstain_correct" in sc and sc["abstain_correct"] is not None:
            abs_vals.append(_require_binary_flag(sc, "abstain_correct", ctx=f"trace.{arm}.{qid}.score"))
        elif "abstention_correct" in sc and sc["abstention_correct"] is not None:
            abs_vals.append(_require_binary_flag(sc, "abstention_correct", ctx=f"trace.{arm}.{qid}.score"))
        else:
            raise ValueError(f"Trace row '{arm}/{qid}' missing abstain_correct")

    if not sym_vals or not ans_vals or len(abs_vals) != expected_n:
        raise ValueError(f"Trace rows for '{arm}' incomplete for unrounded metric computation")
    if expected_symbol_scored is not None and len(sym_vals) != expected_symbol_scored:
        raise ValueError(
            f"Trace symbol eligibility mismatch for '{arm}': got {len(sym_vals)}, report n_symbol_scored={expected_symbol_scored}"
        )
    if expected_answer_scored is not None and len(ans_vals) != expected_answer_scored:
        raise ValueError(
            f"Trace answer eligibility mismatch for '{arm}': got {len(ans_vals)}, report n_answer_scored={expected_answer_scored}"
        )

    return {
        "sym_f1": sum(sym_vals) / len(sym_vals),
        "ans_f1": sum(ans_vals) / len(ans_vals),
        "abstention": sum(abs_vals) / len(abs_vals),
        "malformed_rate": sum(mal_vals) / len(mal_vals),
        "invalid_citations": invalid_citations,
    }


def _check_rounded_boundary_ambiguity(
    *,
    sym_f1: float,
    ans_f1: float,
    abstention: float,
    malformed_rate: float,
    has_exact_invalid_count: bool,
    invalid_citations: int,
    n_queries: int,
) -> None:
    """Fail closed when 4-decimal rounded summaries sit within rounding error of a gate threshold."""
    tol = 0.000051
    if 0.280 - tol <= sym_f1 < 0.280 + tol:
        raise ValueError(f"Ambiguous rounded sym_f1={sym_f1} near threshold 0.280; pass --traces-jsonl for exact metric")
    if 0.315 - tol <= ans_f1 < 0.315 + tol:
        raise ValueError(f"Ambiguous rounded ans_f1={ans_f1} near threshold 0.315; pass --traces-jsonl for exact metric")
    if 0.950 - tol <= abstention < 0.950 + tol:
        raise ValueError(f"Ambiguous rounded abstention={abstention} near threshold 0.950; pass --traces-jsonl for exact metric")
    if 0.030 - tol < malformed_rate <= 0.030 + tol:
        raise ValueError(f"Ambiguous rounded malformed_rate={malformed_rate} near threshold 0.030; pass --traces-jsonl for exact metric")
    if not has_exact_invalid_count and invalid_citations == 0 and n_queries > 2000:
        raise ValueError(
            f"Rounded invalid_citation_rate=0.0 at n={n_queries} can mask a non-zero count; pass --traces-jsonl or exact invalid_citation_count"
        )


_VERIFIED_INJECTION_ROUTES = frozenset({"mongrel_kv_injected", "latent_kv_injected"})
_VALID_CACHE_STATES = frozenset({"cold", "warm"})
_RUST_KV_TURN_SCHEMA = "mindfall.bench_kv_turn.v1"
_RUST_KV_TURN_PHASES = ("kv_warm_trusted", "kv_warm_strict", "kv_cold_strict")


def _is_rust_kv_turn_report(report: Optional[Dict[str, Any]]) -> bool:
    return isinstance(report, dict) and report.get("schema") == _RUST_KV_TURN_SCHEMA


def _extract_rust_kv_turn_perf(
    report: Dict[str, Any],
    *,
    phase: str = "kv_warm_trusted",
) -> Tuple[float, float, Dict[str, Any]]:
    if not _is_rust_kv_turn_report(report):
        raise ValueError(
            f"Expected schema={_RUST_KV_TURN_SCHEMA!r}, got {report.get('schema')!r}"
        )
    if phase not in _RUST_KV_TURN_PHASES:
        raise ValueError(f"Unsupported --rust-kv-turn-phase {phase!r}; expected {_RUST_KV_TURN_PHASES}")
    n_tokens = _require_nonneg_int(report, "n_tokens", ctx="rust_kv_turn")
    if n_tokens <= 0:
        raise ValueError(f"rust_kv_turn.n_tokens must be > 0, got {n_tokens}")
    cache_len = _require_nonneg_int(report, "decoded_cache_len", ctx="rust_kv_turn")
    if cache_len < 1:
        raise ValueError(f"rust_kv_turn.decoded_cache_len must be >= 1, got {cache_len}")
    cache_bytes = _require_nonneg_int(report, "decoded_cache_bytes", ctx="rust_kv_turn")
    max_cache_bytes = _require_nonneg_int(report, "max_decoded_cache_bytes", ctx="rust_kv_turn")
    if cache_bytes > max_cache_bytes:
        raise ValueError(
            f"rust_kv_turn.decoded_cache_bytes={cache_bytes} exceeds max_decoded_cache_bytes={max_cache_bytes}"
        )
    rag = report.get("rag_cold")
    rag_tel = rag.get("kv_telemetry") if isinstance(rag, dict) else None
    if not isinstance(rag_tel, dict):
        raise ValueError("rust_kv_turn missing rag_cold.kv_telemetry")
    rag_ttft = _require_pos_finite_float(rag_tel, "ttft_ms", ctx="rust_kv_turn.rag_cold.kv_telemetry")

    runs = report.get("runs")
    if not isinstance(runs, list):
        raise ValueError("rust_kv_turn missing 'runs' list")
    matches = [r for r in runs if isinstance(r, dict) and r.get("label") == phase]
    if len(matches) != 1:
        raise ValueError(
            f"rust_kv_turn expected exactly 1 run with label={phase!r}, found {len(matches)}"
        )
    run = matches[0]
    ctx = f"rust_kv_turn.runs[{phase}]"
    if run.get("execution_route") != "LatentKvInjection":
        raise ValueError(
            f"{ctx}.execution_route={run.get('execution_route')!r} != 'LatentKvInjection'"
        )
    tel = run.get("kv_telemetry")
    if not isinstance(tel, dict):
        raise ValueError(f"{ctx} missing kv_telemetry")
    # Accept legacy mkkv_injected key for previously archived qualification JSONs.
    if tel.get("mongrel_kv_injected") is not True and tel.get("mkkv_injected") is not True:
        raise ValueError(f"{ctx}.kv_telemetry.mongrel_kv_injected must be true")
    cand_ttft = _require_pos_finite_float(tel, "ttft_ms", ctx=f"{ctx}.kv_telemetry")
    cand_tps = _require_pos_finite_float(tel, "decode_tps", ctx=f"{ctx}.kv_telemetry")

    if phase.startswith("kv_warm_"):
        if run.get("cache_hit") is not True:
            raise ValueError(f"{ctx}.cache_hit must be true for warm phase")
        if tel.get("used_resident_handle") is not True:
            raise ValueError(f"{ctx}.kv_telemetry.used_resident_handle must be true for warm phase")
        if tel.get("used_inline_fallback") is not False:
            raise ValueError(f"{ctx}.kv_telemetry.used_inline_fallback must be false for warm phase")
        b64_ms = _require_num(tel, "b64_encode_ms", ctx=f"{ctx}.kv_telemetry")
        reg_ms = _require_num(tel, "register_ms", ctx=f"{ctx}.kv_telemetry")
        if b64_ms != 0.0:
            raise ValueError(f"{ctx}.kv_telemetry.b64_encode_ms must be 0.0 on warm phase, got {b64_ms}")
        if reg_ms != 0.0:
            raise ValueError(f"{ctx}.kv_telemetry.register_ms must be 0.0 on warm phase, got {reg_ms}")

    speedup = (rag_ttft - cand_ttft) / rag_ttft
    if phase == "kv_warm_trusted" and report.get("warm_ttft_speedup") is not None:
        rep_spd = _require_num(report, "warm_ttft_speedup", ctx="rust_kv_turn")
        if abs(speedup - rep_spd) > 0.0002:
            raise ValueError(
                f"rust_kv_turn warm_ttft_speedup mismatch: computed={speedup:.6f} vs reported={rep_spd:.6f}"
            )
    return speedup, cand_tps, tel


def validate_rust_kv_turn_measurements(
    report: Dict[str, Any],
    *,
    phase: str,
    expected_scope: str,
    expected_profile: str,
    expected_layer_bits: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Validate an in-repo `mindfall.bench_kv_turn.v1` JSON report against pinned expectations."""
    speedup, cand_tps, tel = _extract_rust_kv_turn_perf(report, phase=phase)
    act_scope = str(report.get("scope") or "")
    if act_scope != expected_scope:
        raise ValueError(f"rust_kv_turn scope={act_scope!r} != expected '{expected_scope}'")
    act_quant = str(report.get("quant") or "")
    uniform_bits = {"bf16": 16, "int8": 8, "int4": 4}
    if expected_profile in uniform_bits:
        exp_b = uniform_bits[expected_profile]
        if act_quant == "mixed_v2" and report.get("layer_quants") is not None:
            act_lb = _normalize_layer_bits_map(report["layer_quants"], ctx="rust_kv_turn.layer_quants")
            if not all(b == exp_b for b in act_lb.values()):
                raise ValueError(
                    f"rust_kv_turn layer_quants={act_lb} not uniform {exp_b}-bit for profile '{expected_profile}'"
                )
        elif act_quant != expected_profile:
            raise ValueError(
                f"rust_kv_turn quant={act_quant!r} != expected uniform profile '{expected_profile}'"
            )
    else:
        if act_quant != "mixed_v2":
            raise ValueError(
                f"rust_kv_turn quant={act_quant!r} != 'mixed_v2' for profile '{expected_profile}'"
            )
    if report.get("layer_quants") is not None and expected_layer_bits is not None:
        act_lb = _normalize_layer_bits_map(report["layer_quants"], ctx="rust_kv_turn.layer_quants")
        exp_lb = _normalize_layer_bits_map(expected_layer_bits, ctx="manifest.candidate.layer_bits")
        if act_lb != exp_lb:
            raise ValueError(
                f"rust_kv_turn layer_quants mismatch: actual={act_lb} != expected={exp_lb}"
            )
    return {
        "status": "verified_injected",
        "npu_report_source": "in_repo_rust_bench_kv_turn",
        "phase": phase,
        "scope": expected_scope,
        "profile": expected_profile,
        "n_tokens": int(report["n_tokens"]),
        "server_model": report.get("server_model"),
        "computed_ttft_speedup": speedup,
        "decode_tps": cand_tps,
        "telemetry": tel,
    }


def sha256_file(path: Path) -> str:
    """Compute hex SHA-256 of a file using streaming 1 MiB reads."""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def canonical_query_ids_sha256(query_ids: Sequence[Any]) -> str:
    """Hash canonical UTF-8 JSON of sorted unique string query IDs."""
    canon = sorted({str(qid) for qid in query_ids})
    encoded = json.dumps(canon, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _normalize_layer_bits_map(raw: Any, *, ctx: str) -> Dict[str, int]:
    if not isinstance(raw, dict) or not raw:
        raise ValueError(f"{ctx} must be a non-empty mapping of layer->bits")
    out: Dict[str, int] = {}
    for k, v in raw.items():
        if isinstance(v, bool) or not isinstance(v, int) or v not in (4, 8, 16):
            raise ValueError(f"Invalid bitwidth {v!r} for layer {k!r} in {ctx} (expected int in {{4,8,16}})")
        out[str(int(k))] = int(v)
    return out


def _trace_gold_abstain_label(row: Dict[str, Any]) -> Optional[bool]:
    """Gold abstention label: explicit `gold_abstain` (row or score) or Suite 2's `score.abstain`."""
    sc = row.get("score") if isinstance(row.get("score"), dict) else {}
    for container, key in ((row, "gold_abstain"), (sc, "gold_abstain"), (sc, "abstain")):
        if key in container and container[key] is not None:
            val = container[key]
            if isinstance(val, bool):
                return val
            if isinstance(val, int) and val in (0, 1):
                return bool(val)
    return None


def _trace_domain(row: Dict[str, Any]) -> Optional[str]:
    """Query domain from a top-level `domain` or Suite 2's `score.domain`."""
    if row.get("domain") is not None:
        return str(row["domain"])
    sc = row.get("score") if isinstance(row.get("score"), dict) else {}
    return str(sc["domain"]) if sc.get("domain") is not None else None


def _trace_eligibility(row: Dict[str, Any]) -> Tuple[bool, bool]:
    sc = row.get("score") if isinstance(row.get("score"), dict) else {}
    has_sym = sc.get("sym_f1") is not None or sc.get("exact_symbol_f1") is not None
    has_ans = sc.get("ans_f1") is not None or sc.get("answer_token_f1") is not None
    return has_sym, has_ans


def validate_qualification_manifest(
    manifest: Dict[str, Any],
    *,
    suite2_report: Dict[str, Any],
    traces_by_arm: Dict[str, Dict[str, Dict[str, Any]]],
    candidate_arm: str,
    baseline_arm: str,
) -> Dict[str, Any]:
    """Validate Suite 2 artifact identity, query-set pinning, and arm config provenance.

    Note: checksums verify internal identity against the pinned manifest, not
    tamper-proofing if the caller controls both outputs and the manifest.
    """
    if not isinstance(manifest, dict):
        raise ValueError("Qualification manifest must be a JSON object")
    if manifest.get("schema_version") != 1:
        raise ValueError(
            f"Unsupported qualification manifest schema_version={manifest.get('schema_version')!r} (expected 1)"
        )
    if candidate_arm.startswith("locked_control_"):
        raise ValueError(
            f"Control arm '{candidate_arm}' is never eligible for qualification"
        )
    if candidate_arm not in traces_by_arm:
        raise ValueError(f"Candidate arm '{candidate_arm}' missing from traces_jsonl")
    if baseline_arm not in traces_by_arm:
        raise ValueError(f"Baseline arm '{baseline_arm}' missing from traces_jsonl")

    cand_rows = traces_by_arm[candidate_arm]
    base_rows = traces_by_arm[baseline_arm]
    cand_qids = set(cand_rows.keys())
    base_qids = set(base_rows.keys())
    if cand_qids != base_qids:
        raise ValueError(
            f"Candidate vs baseline query-ID set mismatch: "
            f"only_cand={sorted(cand_qids - base_qids)[:5]}, only_base={sorted(base_qids - cand_qids)[:5]}"
        )

    for qid in sorted(cand_qids):
        c_row = cand_rows[qid]
        b_row = base_rows[qid]
        if _trace_gold_abstain_label(c_row) != _trace_gold_abstain_label(b_row):
            raise ValueError(f"Gold abstention label mismatch between candidate and baseline for query '{qid}'")
        if _trace_domain(c_row) != _trace_domain(b_row):
            raise ValueError(f"Domain mismatch between candidate and baseline for query '{qid}'")
        if _trace_eligibility(c_row) != _trace_eligibility(b_row):
            raise ValueError(
                f"Metric eligibility mismatch between candidate and baseline for query '{qid}': "
                f"cand={_trace_eligibility(c_row)} vs base={_trace_eligibility(b_row)}"
            )

    s2_container, _s2_arm = _extract_suite2_arm(suite2_report, candidate_arm)
    prov = s2_container.get("provenance") if isinstance(s2_container.get("provenance"), dict) else {}
    arm_cfgs = prov.get("arm_configs") if isinstance(prov.get("arm_configs"), dict) else {}
    cand_cfg = arm_cfgs.get(candidate_arm) if isinstance(arm_cfgs.get(candidate_arm), dict) else {}

    checked: Dict[str, Any] = {
        "schema_version": 1,
        "candidate_arm": candidate_arm,
        "baseline_arm": baseline_arm,
        "query_count": len(cand_qids),
        "actual_query_ids_sha256": canonical_query_ids_sha256(list(cand_qids)),
    }

    s2_pin = manifest.get("suite2")
    if isinstance(s2_pin, dict):
        if "expected_queries" in s2_pin and s2_pin["expected_queries"] is not None:
            exp_q = _require_nonneg_int(s2_pin, "expected_queries", ctx="manifest.suite2")
            if len(cand_qids) != exp_q:
                raise ValueError(
                    f"Locked query count mismatch: actual={len(cand_qids)} != manifest.suite2.expected_queries={exp_q}"
                )
            checked["expected_queries"] = exp_q
        if "query_ids_sha256" in s2_pin and s2_pin["query_ids_sha256"]:
            exp_qsha = str(s2_pin["query_ids_sha256"])
            if checked["actual_query_ids_sha256"] != exp_qsha:
                raise ValueError(
                    f"Locked query_ids_sha256 mismatch: actual={checked['actual_query_ids_sha256']} != expected={exp_qsha}"
                )
            checked["query_ids_sha256"] = exp_qsha
        for hash_key in ("dataset_sha256", "corpus_sha256"):
            if hash_key in s2_pin and s2_pin[hash_key]:
                exp_val = str(s2_pin[hash_key])
                act_val = prov.get(hash_key) or suite2_report.get(hash_key)
                if not act_val:
                    raise ValueError(
                        f"Report provenance missing required field '{hash_key}' pinned by manifest.suite2"
                    )
                if str(act_val) != exp_val:
                    raise ValueError(
                        f"Manifest suite2.{hash_key} mismatch: actual={act_val} != expected={exp_val}"
                    )
                checked[hash_key] = str(act_val)

    cand_pin = manifest.get("candidate")
    if isinstance(cand_pin, dict):
        if cand_pin.get("model_revision") or cand_pin.get("model"):
            exp_model = str(cand_pin.get("model_revision") or cand_pin.get("model"))
            act_model = prov.get("model_revision") or prov.get("model") or suite2_report.get("model_revision") or suite2_report.get("model")
            if not act_model:
                raise ValueError("Report provenance missing model/model_revision pinned by manifest.candidate")
            if str(act_model) != exp_model:
                raise ValueError(f"Model identity mismatch: actual={act_model} != expected={exp_model}")
            checked["model_identity"] = str(act_model)
        if cand_pin.get("tokenizer_sha256"):
            exp_tok = str(cand_pin["tokenizer_sha256"])
            act_tok = prov.get("tokenizer_sha256") or suite2_report.get("tokenizer_sha256")
            if not act_tok:
                raise ValueError("Report provenance missing tokenizer_sha256 pinned by manifest.candidate")
            if str(act_tok) != exp_tok:
                raise ValueError(f"tokenizer_sha256 mismatch: actual={act_tok} != expected={exp_tok}")
            checked["tokenizer_sha256"] = str(act_tok)
        if cand_pin.get("adapter_sha256"):
            exp_ad = str(cand_pin["adapter_sha256"])
            act_ad = prov.get("adapter_sha256") or suite2_report.get("adapter_sha256")
            if not act_ad:
                raise ValueError("Report provenance missing adapter_sha256 pinned by manifest.candidate")
            if str(act_ad) != exp_ad:
                raise ValueError(f"adapter_sha256 mismatch: actual={act_ad} != expected={exp_ad}")
            checked["adapter_sha256"] = str(act_ad)
        if cand_pin.get("scope"):
            exp_scope = str(cand_pin["scope"])
            act_scope = cand_cfg.get("scope") or prov.get("scope") or suite2_report.get("scope")
            if not act_scope:
                raise ValueError("Report provenance missing scope pinned by manifest.candidate")
            if str(act_scope) != exp_scope:
                raise ValueError(f"Scope mismatch: actual={act_scope} != expected={exp_scope}")
            checked["scope"] = str(act_scope)
        if cand_pin.get("layer_bits") is not None:
            exp_lb = _normalize_layer_bits_map(cand_pin["layer_bits"], ctx="manifest.candidate.layer_bits")
            act_lb_raw = cand_cfg.get("layer_bits")
            if act_lb_raw is None:
                raise ValueError(
                    f"Report provenance missing arm_configs['{candidate_arm}'].layer_bits pinned by manifest.candidate"
                )
            act_lb = _normalize_layer_bits_map(act_lb_raw, ctx=f"report.arm_configs.{candidate_arm}.layer_bits")
            if act_lb != exp_lb:
                raise ValueError(f"Precision profile layer_bits mismatch: actual={act_lb} != expected={exp_lb}")
            checked["layer_bits"] = act_lb

    gen_pin = manifest.get("generation")
    if isinstance(gen_pin, dict):
        if "max_new_tokens" in gen_pin and gen_pin["max_new_tokens"] is not None:
            exp_mnt = _require_nonneg_int(gen_pin, "max_new_tokens", ctx="manifest.generation")
            act_mnt = prov.get("max_new_tokens", s2_container.get("max_new_tokens"))
            if act_mnt is None:
                raise ValueError("Report provenance missing max_new_tokens pinned by manifest.generation")
            if int(act_mnt) != exp_mnt:
                raise ValueError(f"max_new_tokens mismatch: actual={act_mnt} != expected={exp_mnt}")
            checked["max_new_tokens"] = exp_mnt
        if "chat_template" in gen_pin and gen_pin["chat_template"] is not None:
            exp_ct = bool(gen_pin["chat_template"])
            act_ct = prov.get("use_chat_template", s2_container.get("use_chat_template"))
            if act_ct is None:
                raise ValueError("Report provenance missing use_chat_template pinned by manifest.generation")
            if bool(act_ct) != exp_ct:
                raise ValueError(f"chat_template mismatch: actual={act_ct} != expected={exp_ct}")
            checked["chat_template"] = exp_ct
        if "greedy" in gen_pin and gen_pin["greedy"] is not None:
            exp_gr = bool(gen_pin["greedy"])
            act_gr = prov.get("greedy")
            if act_gr is None:
                raise ValueError("Report provenance missing greedy flag pinned by manifest.generation")
            if bool(act_gr) != exp_gr:
                raise ValueError(f"greedy mismatch: actual={act_gr} != expected={exp_gr}")
            checked["greedy"] = exp_gr

    return checked


def validate_injected_npu_measurements(
    report: Dict[str, Any],
    *,
    candidate_case: str,
    expected_scope: str,
    expected_profile: str,
) -> Dict[str, Any]:
    """Require real injected MongrelKV NPU measurements (reject query-only/proxy rows)."""
    cases = (
        report["npu_calib"].get("cases")
        if isinstance(report.get("npu_calib"), dict)
        else report.get("cases")
    )
    if not isinstance(cases, dict):
        raise ValueError("NPU report missing 'npu_calib.cases' (or top-level 'cases')")
    if candidate_case not in cases or not cases[candidate_case]:
        raise ValueError(f"NPU candidate case '{candidate_case}' missing or empty")
    if "query_only" in candidate_case.lower():
        raise ValueError(
            f"NPU candidate case '{candidate_case}' is a query-only proxy, not verified injected MongrelKV evidence"
        )

    rows = cases[candidate_case]
    model_ids: set[str] = set()
    cache_states: set[str] = set()
    inj_tokens: List[int] = []
    for idx, r in enumerate(rows):
        ctx = f"npu.{candidate_case}[{idx}]"
        if not isinstance(r, dict):
            raise ValueError(f"{ctx} is not an object")
        stats = r.get("tripi_stats")
        if not isinstance(stats, dict):
            raise ValueError(f"Missing tripi_stats in {ctx}")
        _require_pos_finite_float(stats, "ttft_ms", ctx=f"{ctx}.tripi_stats")
        _require_pos_finite_float(stats, "decode_tps", ctx=f"{ctx}.tripi_stats")
        if r.get("injection_ok") is not True:
            raise ValueError(f"{ctx} missing injection_ok=true (cannot verify latent injection)")
        route = str(r.get("execution_route") or "")
        if route not in _VERIFIED_INJECTION_ROUTES:
            raise ValueError(
                f"{ctx} execution_route={route!r} is not a verified injection route "
                f"(expected one of {sorted(_VERIFIED_INJECTION_ROUTES)})"
            )
        if str(r.get("scope") or "") != expected_scope:
            raise ValueError(f"{ctx} scope={r.get('scope')!r} != expected '{expected_scope}'")
        if str(r.get("profile") or "") != expected_profile:
            raise ValueError(f"{ctx} profile={r.get('profile')!r} != expected '{expected_profile}'")
        n_tok = _require_nonneg_int(r, "injected_tokens", ctx=ctx)
        if n_tok <= 0:
            raise ValueError(f"{ctx}.injected_tokens must be > 0, got {n_tok}")
        inj_tokens.append(n_tok)
        cstate = str(r.get("cache_state") or "")
        if cstate not in _VALID_CACHE_STATES:
            raise ValueError(f"{ctx} cache_state={cstate!r} must be in {sorted(_VALID_CACHE_STATES)}")
        cache_states.add(cstate)
        mid = str(r.get("model_identity") or "").strip()
        if not mid:
            raise ValueError(f"{ctx} missing non-empty model_identity")
        model_ids.add(mid)

    return {
        "status": "verified_injected",
        "candidate_case": candidate_case,
        "scope": expected_scope,
        "profile": expected_profile,
        "n_rows": len(rows),
        "injected_tokens_min": min(inj_tokens),
        "injected_tokens_max": max(inj_tokens),
        "cache_states": sorted(cache_states),
        "model_identities": sorted(model_ids),
    }


def _classify_npu_evidence_status(
    npu_report: Optional[Dict[str, Any]],
    *,
    candidate_case: str,
    has_override: bool,
    rust_kv_turn_phase: str = "kv_warm_trusted",
) -> str:
    if has_override:
        return "manual_override"
    if npu_report is None:
        return "missing"
    if _is_rust_kv_turn_report(npu_report):
        try:
            _extract_rust_kv_turn_perf(npu_report, phase=rust_kv_turn_phase)
            return "verified_injected"
        except ValueError:
            return "unverified"
    if "query_only" in candidate_case.lower():
        return "proxy_only"
    cases = (
        npu_report["npu_calib"].get("cases")
        if isinstance(npu_report.get("npu_calib"), dict)
        else npu_report.get("cases")
    )
    rows = cases.get(candidate_case) if isinstance(cases, dict) else None
    if not isinstance(rows, list) or not rows:
        return "unverified"
    for r in rows:
        if not isinstance(r, dict):
            return "unverified"
        if r.get("execution_route") == "query_only":
            return "proxy_only"
        if (
            r.get("injection_ok") is not True
            or str(r.get("execution_route") or "") not in _VERIFIED_INJECTION_ROUTES
            or not r.get("scope")
            or not r.get("profile")
            or not isinstance(r.get("injected_tokens"), int)
            or isinstance(r.get("injected_tokens"), bool)
            or int(r.get("injected_tokens", 0)) <= 0
            or str(r.get("cache_state") or "") not in _VALID_CACHE_STATES
            or not str(r.get("model_identity") or "").strip()
        ):
            return "unverified"
    return "verified_injected"


def _check_gencap_identity(gencap_report: Dict[str, Any], suite2_report: Dict[str, Any]) -> Dict[str, Any]:
    """Fail closed when the gencap artifact demonstrably belongs to a different adapter or scale.

    Older gencap artifacts only carry `adapter_path`; newer ones also carry `adapter_sha256`
    and `adapter_scale`. Every field present on both sides must agree.
    """
    s2_prov = suite2_report.get("provenance") if isinstance(suite2_report.get("provenance"), dict) else {}

    def _s2(key: str) -> Any:
        val = suite2_report.get(key)
        return val if val is not None else s2_prov.get(key)

    checked: Dict[str, Any] = {}
    g_sha, s_sha = gencap_report.get("adapter_sha256"), _s2("adapter_sha256")
    if g_sha and s_sha:
        if str(g_sha) != str(s_sha):
            raise ValueError(f"gencap adapter_sha256 {g_sha} != suite2 adapter_sha256 {s_sha}")
        checked["adapter_sha256"] = str(g_sha)
    g_path, s_path = gencap_report.get("adapter_path"), _s2("adapter_path")
    if g_path and s_path:
        if Path(str(g_path)).resolve().as_posix().rstrip("/") != Path(str(s_path)).resolve().as_posix().rstrip("/"):
            raise ValueError(f"gencap adapter_path {g_path!r} != suite2 adapter_path {s_path!r}")
        checked["adapter_path"] = str(g_path)
    elif bool(g_path) != bool(s_path) and (g_path or s_path):
        raise ValueError(
            f"gencap/suite2 adapter mismatch: one side has no adapter (gencap={g_path!r}, suite2={s_path!r})"
        )
    g_scale = gencap_report.get("adapter_scale")
    s_scale = _s2("adapter_scale")
    g_eff = 1.0 if g_scale is None else float(g_scale)
    s_eff = 1.0 if s_scale is None else float(s_scale)
    if (g_path or s_path) and abs(g_eff - s_eff) > 1e-9:
        raise ValueError(f"gencap adapter_scale {g_eff} != suite2 adapter_scale {s_eff}")
    checked["adapter_scale"] = g_eff if (g_path or s_path) else None
    return checked


def build_qualification_input(
    *,
    candidate_name: str,
    suite2_report: Dict[str, Any],
    suite2_arm: str,
    suite1_report: Dict[str, Any],
    suite1_arm: Optional[str],
    gencap_report: Dict[str, Any],
    npu_report: Optional[Dict[str, Any]] = None,
    baseline_npu_case: str = "cold_rag_2048",
    candidate_npu_case: str = "a2_query_only_80",
    rust_kv_turn_phase: str = "kv_warm_trusted",
    warm_ttft_speedup_override: Optional[float] = None,
    greedy_tps_override: Optional[float] = None,
    traces_by_arm: Optional[Dict[str, Dict[str, Dict[str, Any]]]] = None,
    report_only: bool = False,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Build `A2QualificationInput` JSON dict + extraction provenance metadata."""
    if suite2_arm.startswith("locked_control_"):
        raise ValueError(
            f"Control arm '{suite2_arm}' is never eligible for qualification"
        )
    s2_container, s2 = _extract_suite2_arm(suite2_report, suite2_arm)
    n_queries = _require_nonneg_int(s2, "n_queries", ctx=f"suite2.{suite2_arm}")
    if n_queries <= 0:
        raise ValueError(f"suite2.{suite2_arm}.n_queries must be > 0, got {n_queries}")

    # Codex R15/R15B P2-08/P2-03: Reject partial or asymmetric Suite 2 checkpoint metadata.
    has_total_q = "total_queries" in s2_container and s2_container["total_queries"] is not None
    has_comp_q = "completed_queries" in s2_container and s2_container["completed_queries"] is not None
    if has_total_q != has_comp_q:
        raise ValueError(
            f"Asymmetric Suite 2 checkpoint metadata: total_queries present={has_total_q}, completed_queries present={has_comp_q}"
        )
    if has_total_q and has_comp_q:
        total_q = _require_nonneg_int(s2_container, "total_queries", ctx="suite2")
        comp_q = _require_nonneg_int(s2_container, "completed_queries", ctx="suite2")
        if comp_q != total_q:
            raise ValueError(f"Incomplete Suite 2 report: completed_queries={comp_q} != total_queries={total_q}")
        if n_queries != total_q:
            raise ValueError(f"Suite 2 arm '{suite2_arm}' n_queries={n_queries} != total_queries={total_q}")

    agg_sym_f1 = _require_num(s2, "exact_symbol_f1", ctx=f"suite2.{suite2_arm}")
    agg_ans_f1 = _require_num(s2, "answer_token_f1", ctx=f"suite2.{suite2_arm}")
    agg_abstention = _require_num(s2, "abstention_accuracy", ctx=f"suite2.{suite2_arm}")
    agg_malformed_rate = _require_num(s2, "malformed_citation_rate", ctx=f"suite2.{suite2_arm}")

    has_agg_inv_count = "invalid_citation_count" in s2 and s2["invalid_citation_count"] is not None
    has_agg_inv_rate = "invalid_citation_rate" in s2 and s2["invalid_citation_rate"] is not None
    if has_agg_inv_count:
        agg_invalid_citations = _require_nonneg_int(s2, "invalid_citation_count", ctx=f"suite2.{suite2_arm}")
        if has_agg_inv_rate:
            inv_rate_chk = _require_num(s2, "invalid_citation_rate", ctx=f"suite2.{suite2_arm}")
            if inv_rate_chk < 0.0 or inv_rate_chk > 1.0:
                raise ValueError(f"suite2.{suite2_arm}.invalid_citation_rate out of [0,1]: {inv_rate_chk}")
            if (agg_invalid_citations == 0) != (inv_rate_chk == 0.0):
                raise ValueError(
                    f"Contradictory suite2.{suite2_arm} invalid citation fields: "
                    f"count={agg_invalid_citations}, rate={inv_rate_chk}"
                )
    elif has_agg_inv_rate:
        inv_rate = _require_num(s2, "invalid_citation_rate", ctx=f"suite2.{suite2_arm}")
        if inv_rate < 0.0 or inv_rate > 1.0:
            raise ValueError(f"suite2.{suite2_arm}.invalid_citation_rate out of [0,1]: {inv_rate}")
        agg_invalid_citations = int(round(inv_rate * n_queries))
    else:
        raise ValueError(
            f"Suite 2 arm '{suite2_arm}' missing invalid_citation_count and invalid_citation_rate"
        )

    if traces_by_arm is not None:
        exp_sym_n = (
            _require_nonneg_int(s2, "n_symbol_scored", ctx=f"suite2.{suite2_arm}")
            if "n_symbol_scored" in s2 and s2["n_symbol_scored"] is not None
            else None
        )
        exp_ans_n = (
            _require_nonneg_int(s2, "n_answer_scored", ctx=f"suite2.{suite2_arm}")
            if "n_answer_scored" in s2 and s2["n_answer_scored"] is not None
            else None
        )
        exact = _extract_exact_metrics_from_traces(
            traces_by_arm,
            suite2_arm,
            n_queries,
            expected_symbol_scored=exp_sym_n,
            expected_answer_scored=exp_ans_n,
        )
        for k, ex_v, ag_v in (
            ("sym_f1", exact["sym_f1"], agg_sym_f1),
            ("ans_f1", exact["ans_f1"], agg_ans_f1),
            ("abstention", exact["abstention"], agg_abstention),
            ("malformed_rate", exact["malformed_rate"], agg_malformed_rate),
        ):
            if abs(ex_v - ag_v) > 0.0002:
                raise ValueError(
                    f"Trace vs aggregate mismatch on {suite2_arm}.{k}: trace={ex_v:.6f} vs report={ag_v:.6f}"
                )
        if has_agg_inv_count and exact["invalid_citations"] != agg_invalid_citations:
            raise ValueError(
                f"Trace vs aggregate invalid_citations mismatch: trace={exact['invalid_citations']} vs report={agg_invalid_citations}"
            )
        if not has_agg_inv_count:
            trace_inv_rate = float(exact["invalid_citations"]) / float(n_queries)
            agg_inv_rate = float(s2["invalid_citation_rate"])
            if (exact["invalid_citations"] == 0) != (agg_inv_rate == 0.0) or abs(
                trace_inv_rate - agg_inv_rate
            ) > 0.0002:
                raise ValueError(
                    f"Trace vs aggregate invalid_citation_rate mismatch: trace={trace_inv_rate:.6f} ({exact['invalid_citations']}) vs report={agg_inv_rate:.6f}"
                )
        sym_f1 = exact["sym_f1"]
        ans_f1 = exact["ans_f1"]
        abstention = exact["abstention"]
        malformed_rate = exact["malformed_rate"]
        invalid_citations = exact["invalid_citations"]
        metrics_source = "traces_jsonl_exact"
        inv_source = "traces_jsonl_exact"
    else:
        if not report_only:
            _check_rounded_boundary_ambiguity(
                sym_f1=agg_sym_f1,
                ans_f1=agg_ans_f1,
                abstention=agg_abstention,
                malformed_rate=agg_malformed_rate,
                has_exact_invalid_count=has_agg_inv_count,
                invalid_citations=agg_invalid_citations,
                n_queries=n_queries,
            )
        sym_f1 = agg_sym_f1
        ans_f1 = agg_ans_f1
        abstention = agg_abstention
        malformed_rate = agg_malformed_rate
        invalid_citations = agg_invalid_citations
        metrics_source = "suite2_summary_rounded"
        inv_source = (
            "suite2.invalid_citation_count"
            if has_agg_inv_count
            else "suite2.invalid_citation_rate*n_queries"
        )

    resolved_s1_arm, unauthorized_leaks = _extract_suite1_leaks(suite1_report, suite1_arm)

    gencap_passed = _require_nonneg_int(gencap_report, "passed", ctx="gencap")
    gencap_total = _require_nonneg_int(gencap_report, "total", ctx="gencap")
    if gencap_total <= 0 or gencap_passed > gencap_total:
        raise ValueError(f"Invalid gencap ratio {gencap_passed}/{gencap_total}")
    gencap_identity = _check_gencap_identity(gencap_report, suite2_report)

    npu_speedup = None
    npu_tps = None
    npu_report_source = None
    rust_kv_tel = None
    if npu_report is not None:
        if _is_rust_kv_turn_report(npu_report):
            npu_speedup, npu_tps, rust_kv_tel = _extract_rust_kv_turn_perf(
                npu_report,
                phase=rust_kv_turn_phase,
            )
            npu_report_source = "in_repo_rust_bench_kv_turn"
        else:
            npu_speedup, npu_tps = _extract_npu_perf(
                npu_report,
                baseline_case=baseline_npu_case,
                candidate_case=candidate_npu_case,
            )
            npu_report_source = "external_npu_report"
    warm_ttft_speedup = (
        warm_ttft_speedup_override if warm_ttft_speedup_override is not None else npu_speedup
    )
    greedy_tps = greedy_tps_override if greedy_tps_override is not None else npu_tps
    if warm_ttft_speedup is None or not math.isfinite(float(warm_ttft_speedup)):
        raise ValueError("Missing or non-finite warm_ttft_speedup")
    if greedy_tps is None or not math.isfinite(float(greedy_tps)) or float(greedy_tps) < 0.0:
        raise ValueError("Missing or invalid greedy_tps")

    payload = {
        "candidate_name": candidate_name,
        "sym_f1": sym_f1,
        "ans_f1": ans_f1,
        "abstention": abstention,
        "invalid_citations": invalid_citations,
        "malformed_rate": malformed_rate,
        "unauthorized_leaks": unauthorized_leaks,
        "gencap_passed": gencap_passed,
        "gencap_total": gencap_total,
        "warm_ttft_speedup": float(warm_ttft_speedup),
        "greedy_tps": float(greedy_tps),
    }
    has_npu_override = (warm_ttft_speedup_override is not None) or (greedy_tps_override is not None)
    npu_ev_status = _classify_npu_evidence_status(
        npu_report,
        candidate_case=candidate_npu_case,
        has_override=has_npu_override,
        rust_kv_turn_phase=rust_kv_turn_phase,
    )
    meta = {
        "suite2_arm": suite2_arm,
        "suite2_n_queries": n_queries,
        "suite1_arm": resolved_s1_arm,
        "gencap_identity": gencap_identity,
        "metrics_source": metrics_source,
        "invalid_citations_source": inv_source,
        "baseline_npu_case": baseline_npu_case if (npu_report is not None and npu_report_source == "external_npu_report") else None,
        "candidate_npu_case": candidate_npu_case if (npu_report is not None and npu_report_source == "external_npu_report") else None,
        "npu_report_source": npu_report_source,
        "rust_kv_turn_phase": rust_kv_turn_phase if npu_report_source == "in_repo_rust_bench_kv_turn" else None,
        "rust_kv_turn_telemetry": rust_kv_tel,
        "npu_evidence_status": npu_ev_status,
    }
    return payload, meta


def _find_mindfall_runtime(explicit: Optional[Path]) -> Path:
    if explicit is not None:
        if not explicit.is_file():
            raise FileNotFoundError(f"mindfall_runtime binary not found: {explicit}")
        return explicit
    repo_root = Path(__file__).resolve().parent.parent
    for cand in (
        repo_root / "target" / "release" / "mindfall_runtime",
        repo_root / "target" / "debug" / "mindfall_runtime",
    ):
        if cand.is_file():
            return cand
    raise FileNotFoundError(
        "Could not locate mindfall_runtime binary under target/release or target/debug; pass --mindfall-runtime"
    )


def render_verdict_markdown(verdict: Dict[str, Any]) -> str:
    sc = verdict["scorecard"]
    status = "PASS" if sc["overall_passed"] else "FAIL"
    lines = [
        f"# Approach 2 Qualification Verdict: {verdict['candidate_name']} — **{status}**",
        "",
        f"- **Gates Passed:** `{sc['passed_count']}/{sc['total_gates']}`",
        f"- **Failed Gates:** `{', '.join(sc['failed_gates']) if sc['failed_gates'] else 'none'}`",
        f"- **Suite 2 Arm:** `{verdict['provenance']['suite2_arm']}` (`n={verdict['provenance']['suite2_n_queries']}`)",
        f"- **Suite 1 Arm:** `{verdict['provenance']['suite1_arm']}`",
        f"- **Metrics Source:** `{verdict['provenance']['metrics_source']}`",
        f"- **Invalid Citations Source:** `{verdict['provenance']['invalid_citations_source']}`",
        f"- **Evidence Status:** `{verdict['provenance'].get('evidence_status', 'legacy_unmanifested')}`",
        f"- **NPU Evidence Status:** `{verdict['provenance'].get('npu_evidence_status', 'unknown')}`",
        f"- **NPU Report Source:** `{verdict['provenance'].get('npu_report_source', 'none')}`",
        "",
        "| Gate | Passed | Actual | Threshold |",
        "| --- | --- | --- | --- |",
    ]
    for chk in sc["checks"]:
        mark = "YES" if chk["passed"] else "NO"
        lines.append(f"| `{chk['gate']}` | {mark} | `{chk['actual']}` | `{chk['threshold']}` |")
    if verdict.get("bootstrap_ci"):
        bci = verdict["bootstrap_ci"]
        lines.extend([
            "",
            "## Paired Bootstrap CI Summary",
            "",
            f"- **Baseline Arm:** `{bci['baseline_arm']}` (`strict={bci['strict_promotion']}`)",
        ])
        s2_arm = verdict["provenance"]["suite2_arm"]
        comp = (bci.get("comparisons") or {}).get(s2_arm)
        if comp:
            lines.append(f"- **Shared Queries:** `{comp['n_shared_queries']}`")
            for m_name, m_val in (comp.get("metrics") or {}).items():
                lines.append(
                    f"- `{m_name}`: delta=`{m_val.get('delta')}` 95% CI=`[{m_val.get('ci_low')}, {m_val.get('ci_high')}]` p=`{m_val.get('p_two_sided')}`"
                )
    return "\n".join(lines) + "\n"


def run_pipeline(args: argparse.Namespace) -> Tuple[Dict[str, Any], int]:
    suite2_report = json.loads(args.suite2_report.read_text(encoding="utf-8"))
    suite1_report = json.loads(args.suite1_report.read_text(encoding="utf-8"))
    gencap_report = json.loads(args.gencap_report.read_text(encoding="utf-8"))
    rust_kv_turn_report_path = getattr(args, "rust_kv_turn_report", None)
    rust_kv_turn_phase = str(getattr(args, "rust_kv_turn_phase", "kv_warm_trusted"))
    if args.npu_report is not None and rust_kv_turn_report_path is not None:
        raise ValueError("Pass either --npu-report or --rust-kv-turn-report, not both")
    effective_npu_path = rust_kv_turn_report_path if rust_kv_turn_report_path is not None else args.npu_report
    npu_report = json.loads(effective_npu_path.read_text(encoding="utf-8")) if effective_npu_path else None

    manifest_verification: Optional[Dict[str, Any]] = None
    npu_verification: Optional[Dict[str, Any]] = None
    qual_manifest_path = getattr(args, "qualification_manifest", None)
    require_verified_npu = bool(getattr(args, "require_verified_npu", False))

    if qual_manifest_path is not None and not args.traces_jsonl:
        raise ValueError("--qualification-manifest requires --traces-jsonl for identity & eligibility checks")
    if args.strict_promotion and not args.traces_jsonl:
        raise ValueError("--strict-promotion requires --traces-jsonl for bootstrap participation checks")
    traces_by_arm = None
    bootstrap_ci = None
    if args.traces_jsonl:
        traces_by_arm = load_traces(args.traces_jsonl)
        bootstrap_ci = compute_report(
            traces_by_arm,
            baseline_arm=args.baseline_arm,
            strict=args.strict_promotion,
        )
        if args.strict_promotion:
            comps = bootstrap_ci.get("comparisons") or {}
            if args.suite2_arm not in comps:
                raise ValueError(
                    f"Strict promotion requires candidate arm '{args.suite2_arm}' in bootstrap comparisons; got {sorted(comps)}"
                )
            _, s2_arm_obj = _extract_suite2_arm(suite2_report, args.suite2_arm)
            exp_n = _require_nonneg_int(s2_arm_obj, "n_queries", ctx=f"suite2.{args.suite2_arm}")
            req_n = int(getattr(args, "expected_queries", 120))
            if exp_n != req_n:
                raise ValueError(
                    f"Strict promotion requires the full locked set: suite2.{args.suite2_arm}.n_queries={exp_n} != expected {req_n}"
                )
            comp = comps[args.suite2_arm]
            if (
                comp.get("n_shared_queries") != exp_n
                or comp.get("missing_from_cand", 0) != 0
                or comp.get("missing_from_base", 0) != 0
            ):
                raise ValueError(
                    f"Strict promotion trace alignment failed for '{args.suite2_arm}': {comp}"
                )

    if qual_manifest_path is not None:
        manifest = json.loads(qual_manifest_path.read_text(encoding="utf-8"))
        assert traces_by_arm is not None
        manifest_verification = validate_qualification_manifest(
            manifest,
            suite2_report=suite2_report,
            traces_by_arm=traces_by_arm,
            candidate_arm=args.suite2_arm,
            baseline_arm=args.baseline_arm,
        )
        npu_pin = manifest.get("npu")
        if isinstance(npu_pin, dict) or require_verified_npu:
            if args.warm_ttft_speedup is not None or args.greedy_tps is not None:
                raise ValueError(
                    "Manual --warm-ttft-speedup / --greedy-tps overrides are forbidden for verified NPU promotion"
                )
            if npu_report is None:
                raise ValueError("--npu-report or --rust-kv-turn-report is required for verified NPU promotion")
            exp_scope = str(
                (npu_pin or {}).get("scope")
                or (manifest.get("candidate") or {}).get("scope")
                or ""
            )
            exp_profile = str((npu_pin or {}).get("profile") or "")
            if not exp_scope or not exp_profile:
                raise ValueError(
                    "Manifest must specify npu.scope (or candidate.scope) and npu.profile for verified NPU promotion"
                )
            if _is_rust_kv_turn_report(npu_report):
                npu_verification = validate_rust_kv_turn_measurements(
                    npu_report,
                    phase=rust_kv_turn_phase,
                    expected_scope=exp_scope,
                    expected_profile=exp_profile,
                    expected_layer_bits=(manifest.get("candidate") or {}).get("layer_bits"),
                )
            else:
                npu_verification = validate_injected_npu_measurements(
                    npu_report,
                    candidate_case=args.candidate_npu_case,
                    expected_scope=exp_scope,
                    expected_profile=exp_profile,
                )
    elif require_verified_npu:
        raise ValueError("--require-verified-npu requires --qualification-manifest specifying expected scope and profile")

    qual_input, provenance = build_qualification_input(
        candidate_name=args.candidate_name,
        suite2_report=suite2_report,
        suite2_arm=args.suite2_arm,
        suite1_report=suite1_report,
        suite1_arm=args.suite1_arm,
        gencap_report=gencap_report,
        npu_report=npu_report,
        baseline_npu_case=args.baseline_npu_case,
        candidate_npu_case=args.candidate_npu_case,
        rust_kv_turn_phase=rust_kv_turn_phase,
        warm_ttft_speedup_override=args.warm_ttft_speedup,
        greedy_tps_override=args.greedy_tps,
        traces_by_arm=traces_by_arm,
        report_only=args.report_only,
    )
    if manifest_verification is not None:
        provenance["manifest_verification"] = manifest_verification
        provenance["evidence_status"] = (
            "evidence_verified_with_npu"
            if npu_verification is not None
            else "manifest_verified_legacy_npu"
        )
    else:
        provenance["evidence_status"] = "legacy_unmanifested"
    if npu_verification is not None:
        provenance["npu_verification"] = npu_verification
        provenance["npu_evidence_status"] = "verified_injected"

    args.output_dir.mkdir(parents=True, exist_ok=True)
    input_path = args.output_dir / "a2_qualification_input.json"
    input_path.write_text(json.dumps(qual_input, indent=2) + "\n", encoding="utf-8")

    bin_path = _find_mindfall_runtime(args.mindfall_runtime)
    cmd = [str(bin_path), "--qualify-a2", str(input_path)]
    if args.report_only:
        cmd.append("--report-only")
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode not in (0, 1):
        raise RuntimeError(f"mindfall_runtime --qualify-a2 failed (rc={proc.returncode}): {proc.stderr.strip()}")
    if not proc.stdout.strip():
        raise RuntimeError(f"mindfall_runtime --qualify-a2 produced empty stdout: {proc.stderr.strip()}")
    scorecard = json.loads(proc.stdout)

    verdict = {
        "candidate_name": args.candidate_name,
        "qualification_input": qual_input,
        "provenance": provenance,
        "scorecard": scorecard,
        "bootstrap_ci": bootstrap_ci,
    }
    (args.output_dir / "a2_qualification_verdict.json").write_text(
        json.dumps(verdict, indent=2) + "\n", encoding="utf-8"
    )
    (args.output_dir / "a2_qualification_verdict.md").write_text(
        render_verdict_markdown(verdict), encoding="utf-8"
    )

    raw_overall = scorecard.get("overall_passed")
    if not isinstance(raw_overall, bool):
        raise RuntimeError(
            f"mindfall_runtime --qualify-a2 emitted non-boolean overall_passed={raw_overall!r}"
        )
    overall_passed = raw_overall
    if not args.report_only and (proc.returncode == 0) != overall_passed:
        raise RuntimeError(
            f"mindfall_runtime --qualify-a2 exit code {proc.returncode} disagrees with "
            f"overall_passed={overall_passed}"
        )
    exit_code = 0 if (overall_passed or args.report_only) else 1
    return verdict, exit_code


def main(argv: Optional[Sequence[str]] = None) -> int:
    p = argparse.ArgumentParser(description="Unified Approach 2 qualification pipeline")
    p.add_argument("--candidate-name", required=True)
    p.add_argument("--suite2-report", type=Path, required=True)
    p.add_argument("--suite2-arm", required=True)
    p.add_argument("--suite1-report", type=Path, required=True)
    p.add_argument("--suite1-arm", default=None)
    p.add_argument("--gencap-report", type=Path, required=True)
    p.add_argument("--npu-report", type=Path, default=None)
    p.add_argument("--rust-kv-turn-report", type=Path, default=None)
    p.add_argument(
        "--rust-kv-turn-phase",
        default="kv_warm_trusted",
        choices=_RUST_KV_TURN_PHASES,
    )
    p.add_argument("--baseline-npu-case", default="cold_rag_2048")
    p.add_argument("--candidate-npu-case", default="a2_query_only_80")
    p.add_argument("--warm-ttft-speedup", type=float, default=None)
    p.add_argument("--greedy-tps", type=float, default=None)
    p.add_argument("--traces-jsonl", type=Path, action="append", default=[])
    p.add_argument("--baseline-arm", default="locked_arm1_prompt_text_rag")
    p.add_argument("--strict-promotion", action="store_true")
    p.add_argument("--expected-queries", type=int, default=120, help="Locked query count required for --strict-promotion (true 6-domain locked_120_chat)")
    p.add_argument("--qualification-manifest", type=Path, default=None)
    p.add_argument("--require-verified-npu", action="store_true")
    p.add_argument("--mindfall-runtime", type=Path, default=None)
    p.add_argument("--report-only", action="store_true")
    p.add_argument("--output-dir", type=Path, required=True)
    args = p.parse_args(argv)

    verdict, rc = run_pipeline(args)
    print(json.dumps(verdict["scorecard"], indent=2))
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
