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
    warm_ttft_speedup_override: Optional[float] = None,
    greedy_tps_override: Optional[float] = None,
    traces_by_arm: Optional[Dict[str, Dict[str, Dict[str, Any]]]] = None,
    report_only: bool = False,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Build `A2QualificationInput` JSON dict + extraction provenance metadata."""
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

    npu_speedup = None
    npu_tps = None
    if npu_report is not None:
        npu_speedup, npu_tps = _extract_npu_perf(
            npu_report,
            baseline_case=baseline_npu_case,
            candidate_case=candidate_npu_case,
        )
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
    meta = {
        "suite2_arm": suite2_arm,
        "suite2_n_queries": n_queries,
        "suite1_arm": resolved_s1_arm,
        "metrics_source": metrics_source,
        "invalid_citations_source": inv_source,
        "baseline_npu_case": baseline_npu_case if npu_report is not None else None,
        "candidate_npu_case": candidate_npu_case if npu_report is not None else None,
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
    npu_report = json.loads(args.npu_report.read_text(encoding="utf-8")) if args.npu_report else None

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
            comp = comps[args.suite2_arm]
            if (
                comp.get("n_shared_queries") != exp_n
                or comp.get("missing_from_cand", 0) != 0
                or comp.get("missing_from_base", 0) != 0
            ):
                raise ValueError(
                    f"Strict promotion trace alignment failed for '{args.suite2_arm}': {comp}"
                )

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
        warm_ttft_speedup_override=args.warm_ttft_speedup,
        greedy_tps_override=args.greedy_tps,
        traces_by_arm=traces_by_arm,
        report_only=args.report_only,
    )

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
    p.add_argument("--baseline-npu-case", default="cold_rag_2048")
    p.add_argument("--candidate-npu-case", default="a2_query_only_80")
    p.add_argument("--warm-ttft-speedup", type=float, default=None)
    p.add_argument("--greedy-tps", type=float, default=None)
    p.add_argument("--traces-jsonl", type=Path, action="append", default=[])
    p.add_argument("--baseline-arm", default="locked_arm1_prompt_text_rag")
    p.add_argument("--strict-promotion", action="store_true")
    p.add_argument("--mindfall-runtime", type=Path, default=None)
    p.add_argument("--report-only", action="store_true")
    p.add_argument("--output-dir", type=Path, required=True)
    args = p.parse_args(argv)

    verdict, rc = run_pipeline(args)
    print(json.dumps(verdict["scorecard"], indent=2))
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
