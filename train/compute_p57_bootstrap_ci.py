#!/usr/bin/env python3
"""Domain-stratified paired bootstrap 95% CIs & exact McNemar tests for P5.7 Suite 2 traces.

Aligns candidate arms strictly on `(domain, id)` against `--baseline`, resamples
within each domain to preserve original domain weights, reports both query-weighted
and equal-domain macro averages, and computes exact two-sided McNemar binomial
p-values for binary outcomes (`abstention_accuracy`, `invalid_citation_rate`,
`malformed_citation_rate`).
"""

from __future__ import annotations

import argparse
import json
import math
import random
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

BINARY_METRICS = frozenset({
    "abstention_accuracy",
    "invalid_citation_rate",
    "malformed_citation_rate",
})


def exact_mcnemar_test(cand_vals: Sequence[float], base_vals: Sequence[float]) -> Dict[str, Any]:
    """Exact two-sided binomial McNemar test on paired binary `{0, 1}` outcomes."""
    b01 = 0  # cand=0, base=1
    b10 = 0  # cand=1, base=0
    for c, b in zip(cand_vals, base_vals):
        ci = 1 if float(c) >= 0.5 else 0
        bi = 1 if float(b) >= 0.5 else 0
        if ci == 0 and bi == 1:
            b01 += 1
        elif ci == 1 and bi == 0:
            b10 += 1
    k = b01 + b10
    if k == 0:
        return {"cand0_base1": 0, "cand1_base0": 0, "mcnemar_p_two_sided": 1.0}
    m = min(b01, b10)
    # Exact two-sided p = min(1, 2 * sum_{i=0..m} C(k, i) * 0.5^k), computed stably in log-space.
    log_half_k = -float(k) * math.log(2.0)
    tail = 0.0
    for i in range(m + 1):
        log_term = math.lgamma(k + 1) - math.lgamma(i + 1) - math.lgamma(k - i + 1) + log_half_k
        tail += math.exp(log_term)
    p = min(1.0, 2.0 * tail)
    return {
        "cand0_base1": b01,
        "cand1_base0": b10,
        "mcnemar_p_two_sided": p,
    }


def paired_bootstrap_delta(
    cand_vals: Sequence[float],
    base_vals: Sequence[float],
    *,
    domains: Optional[Sequence[str]] = None,
    n_boot: int = 10_000,
    seed: int = 42,
    alpha: float = 0.05,
    is_binary: bool = False,
) -> Dict[str, Any]:
    """Compute paired mean delta `cand - base`, domain-stratified 95% CI, and p-value."""
    if n_boot <= 0:
        raise ValueError(f"n_boot must be > 0 (got {n_boot})")
    if len(cand_vals) != len(base_vals):
        raise ValueError(f"Mismatched paired lengths: {len(cand_vals)} vs {len(base_vals)}")
    n = len(cand_vals)
    if n == 0:
        return {
            "n": 0,
            "cand_mean": None,
            "base_mean": None,
            "delta": None,
            "ci_low": None,
            "ci_high": None,
            "p_two_sided": None,
            "macro_cand_mean": None,
            "macro_base_mean": None,
        }
    diffs = [float(c) - float(b) for c, b in zip(cand_vals, base_vals)]
    obs_delta = sum(diffs) / float(n)

    strata: Dict[str, List[float]] = defaultdict(list)
    cand_by_dom: Dict[str, List[float]] = defaultdict(list)
    base_by_dom: Dict[str, List[float]] = defaultdict(list)
    if domains is not None:
        if len(domains) != n:
            raise ValueError(f"Mismatched domains length: {len(domains)} vs {n}")
        for d, c, b, df in zip(domains, cand_vals, base_vals, diffs):
            strata[d].append(df)
            cand_by_dom[d].append(float(c))
            base_by_dom[d].append(float(b))
    else:
        strata["_all"] = list(diffs)
        cand_by_dom["_all"] = [float(c) for c in cand_vals]
        base_by_dom["_all"] = [float(b) for b in base_vals]

    macro_cand = sum(sum(v) / len(v) for v in cand_by_dom.values()) / len(cand_by_dom)
    macro_base = sum(sum(v) / len(v) for v in base_by_dom.values()) / len(base_by_dom)
    strata_lists = [strata[k] for k in sorted(strata)]

    rng = random.Random(seed)
    boot_means: List[float] = []
    extreme_count = 0
    abs_obs = abs(obs_delta)
    for _ in range(n_boot):
        # Domain-stratified percentile bootstrap CI preserving domain sample sizes.
        s = 0.0
        sf = 0.0
        for group in strata_lists:
            gn = len(group)
            for _ in range(gn):
                s += group[rng.randrange(gn)]
            for d in group:
                sf += d if rng.getrandbits(1) else -d
        boot_means.append(s / float(n))
        if abs(sf / float(n)) >= abs_obs - 1e-12:
            extreme_count += 1
    boot_means.sort()
    lo_idx = max(0, min(n_boot - 1, int(math.floor((alpha / 2.0) * (n_boot - 1)))))
    hi_idx = max(0, min(n_boot - 1, int(math.ceil((1.0 - alpha / 2.0) * (n_boot - 1)))))
    ci_low = boot_means[lo_idx]
    ci_high = boot_means[hi_idx]
    p_val = float(extreme_count + 1) / float(n_boot + 1)

    res: Dict[str, Any] = {
        "n": n,
        "cand_mean": sum(cand_vals) / float(n),
        "base_mean": sum(base_vals) / float(n),
        "macro_cand_mean": macro_cand,
        "macro_base_mean": macro_base,
        "delta": obs_delta,
        "ci_low": ci_low,
        "ci_high": ci_high,
        "p_two_sided": p_val,
    }
    if is_binary:
        res.update(exact_mcnemar_test(cand_vals, base_vals))
    return res


def _extract_metric(row: Dict[str, Any], metric: str) -> Optional[float]:
    sc = row.get("score") or {}
    diag = row.get("diagnostics") or {}
    if metric == "exact_symbol_f1":
        v = sc.get("sym_f1", sc.get("exact_symbol_f1"))
        return None if v is None else float(v)
    if metric == "answer_token_f1":
        v = sc.get("ans_f1", sc.get("answer_token_f1"))
        return None if v is None else float(v)
    if metric == "abstention_accuracy":
        v = sc.get("abstain_correct", sc.get("abstention_correct"))
        if v is None:
            v = sc.get("abstention_accuracy")
        return None if v is None else (1.0 if bool(v) else 0.0) if isinstance(v, bool) else float(v)
    if metric == "invalid_citation_rate":
        v = diag.get("invalid_citation")
        if v is not None:
            return 1.0 if bool(v) else 0.0
        v2 = diag.get("invalid_citation_count")
        return None if v2 is None else (1.0 if float(v2) > 0 else 0.0)
    if metric == "malformed_citation_rate":
        v = diag.get("malformed_citation")
        if v is not None:
            return 1.0 if bool(v) else 0.0
        v2 = diag.get("malformed_citation_count")
        return None if v2 is None else (1.0 if float(v2) > 0 else 0.0)
    raise ValueError(f"Unknown metric: {metric}")


def _row_domain(row: Dict[str, Any]) -> str:
    sc = row.get("score") or {}
    return str(row.get("domain") or sc.get("domain") or "unknown")


def load_traces(paths: Sequence[Path]) -> Dict[str, Dict[str, Dict[str, Any]]]:
    """Load traces grouped as `{arm: {query_id: row}}`, failing on duplicate `(arm, id)`."""
    by_arm: Dict[str, Dict[str, Dict[str, Any]]] = defaultdict(dict)
    for p in paths:
        with p.open("r", encoding="utf-8") as f:
            for line_no, raw in enumerate(f, start=1):
                line = raw.strip()
                if not line:
                    continue
                row = json.loads(line)
                arm = str(row["arm"])
                qid = str(row["id"])
                if qid in by_arm[arm]:
                    raise ValueError(f"Duplicate trace for arm={arm} id={qid} at {p}:{line_no}")
                by_arm[arm][qid] = row
    return dict(by_arm)


def compute_report(
    traces_by_arm: Dict[str, Dict[str, Dict[str, Any]]],
    *,
    baseline_arm: str,
    n_boot: int = 10_000,
    seed: int = 42,
    strict: bool = False,
    metrics: Sequence[str] = (
        "exact_symbol_f1",
        "answer_token_f1",
        "abstention_accuracy",
        "invalid_citation_rate",
        "malformed_citation_rate",
    ),
) -> Dict[str, Any]:
    if n_boot <= 0:
        raise ValueError(f"n_boot must be > 0 (got {n_boot})")
    if baseline_arm not in traces_by_arm:
        raise KeyError(
            f"Baseline arm '{baseline_arm}' not found. Available arms: {sorted(traces_by_arm)}"
        )
    base_map = traces_by_arm[baseline_arm]
    comparisons: Dict[str, Any] = {}

    for arm in sorted(traces_by_arm):
        if arm == baseline_arm:
            continue
        cand_map = traces_by_arm[arm]
        shared_ids = sorted(set(base_map) & set(cand_map))
        missing_from_cand = len(set(base_map) - set(cand_map))
        missing_from_base = len(set(cand_map) - set(base_map))
        if strict and (missing_from_cand > 0 or missing_from_base > 0):
            raise ValueError(
                f"Strict promotion mismatch vs {baseline_arm} for {arm}: "
                f"missing_from_cand={missing_from_cand}, missing_from_base={missing_from_base}"
            )
        for qid in shared_ids:
            bd = _row_domain(base_map[qid])
            cd = _row_domain(cand_map[qid])
            if bd != cd:
                raise ValueError(f"Domain mismatch on id={qid}: baseline={bd!r} vs {arm}={cd!r}")
            b_abs = bool((base_map[qid].get("score") or {}).get("abstain"))
            c_abs = bool((cand_map[qid].get("score") or {}).get("abstain"))
            if strict and b_abs != c_abs:
                raise ValueError(
                    f"Strict promotion gold abstention mismatch on id={qid}: baseline={b_abs} vs {arm}={c_abs}"
                )

        n_gold_abs = sum(1 for qid in shared_ids if bool((base_map[qid].get("score") or {}).get("abstain")))
        tp = sum(int((cand_map[qid].get("score") or {}).get("abstain_tp", 0)) for qid in shared_ids)
        fp = sum(int((cand_map[qid].get("score") or {}).get("abstain_fp", 0)) for qid in shared_ids)
        fn = sum(int((cand_map[qid].get("score") or {}).get("abstain_fn", 0)) for qid in shared_ids)
        tn = sum(int((cand_map[qid].get("score") or {}).get("abstain_tn", 0)) for qid in shared_ids)

        arm_res: Dict[str, Any] = {
            "n_shared_queries": len(shared_ids),
            "missing_from_cand": missing_from_cand,
            "missing_from_base": missing_from_base,
            "abstention_confusion": {
                "n_gold_abstain": n_gold_abs,
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "tn": tn,
            },
            "metrics": {},
            "by_domain": {},
        }
        for m_idx, metric in enumerate(metrics):
            c_vals: List[float] = []
            b_vals: List[float] = []
            dom_labels: List[str] = []
            dom_pairs: Dict[str, Tuple[List[float], List[float]]] = defaultdict(lambda: ([], []))
            for qid in shared_ids:
                cv = _extract_metric(cand_map[qid], metric)
                bv = _extract_metric(base_map[qid], metric)
                if (cv is None) != (bv is None) and strict:
                    raise ValueError(
                        f"Strict promotion eligibility mismatch for {arm}.{metric} on id={qid}: "
                        f"cand={cv!r} vs base={bv!r}"
                    )
                if cv is None or bv is None:
                    continue
                dom = _row_domain(cand_map[qid])
                c_vals.append(cv)
                b_vals.append(bv)
                dom_labels.append(dom)
                dom_pairs[dom][0].append(cv)
                dom_pairs[dom][1].append(bv)

            m_res = paired_bootstrap_delta(
                c_vals,
                b_vals,
                domains=dom_labels,
                n_boot=n_boot,
                seed=seed + m_idx * 97,
                is_binary=metric in BINARY_METRICS,
            )
            m_res["n_total_shared"] = len(shared_ids)
            m_res["n_scored"] = len(c_vals)
            arm_res["metrics"][metric] = m_res
            if metric in ("exact_symbol_f1", "answer_token_f1", "abstention_accuracy"):
                for dom in sorted(dom_pairs):
                    dc, db = dom_pairs[dom]
                    arm_res["by_domain"].setdefault(dom, {})[metric] = paired_bootstrap_delta(
                        dc,
                        db,
                        n_boot=n_boot,
                        seed=seed + m_idx * 97 + 13,
                        is_binary=metric in BINARY_METRICS,
                    )
        comparisons[arm] = arm_res

    return {
        "baseline_arm": baseline_arm,
        "strict_promotion": bool(strict),
        "stratified_by_domain": True,
        "n_boot": n_boot,
        "seed": seed,
        "metrics": list(metrics),
        "arms_present": sorted(traces_by_arm),
        "comparisons": comparisons,
    }


def format_markdown_table(report: Dict[str, Any]) -> str:
    lines = [
        f"Domain-stratified paired bootstrap vs `{report['baseline_arm']}` (n_boot={report['n_boot']}, seed={report['seed']})",
        "",
        "| Arm | Metric | n | Cand (Macro) | Base (Macro) | Δ | 95% CI | p (sign-flip) | McNemar p (b01/b10) |",
        "|---|---|---:|---:|---:|---:|---|---:|---:|",
    ]
    for arm, res in report["comparisons"].items():
        for metric, st in res["metrics"].items():
            if st["n"] == 0:
                continue
            mc = (
                f"{st['mcnemar_p_two_sided']:.4f} ({st['cand0_base1']}/{st['cand1_base0']})"
                if "mcnemar_p_two_sided" in st
                else "-"
            )
            lines.append(
                f"| `{arm}` | `{metric}` | {st['n']} | "
                f"{st['cand_mean']:.4f} ({st['macro_cand_mean']:.4f}) | "
                f"{st['base_mean']:.4f} ({st['macro_base_mean']:.4f}) | "
                f"{st['delta']:+.4f} | [{st['ci_low']:+.4f}, {st['ci_high']:+.4f}] | "
                f"{st['p_two_sided']:.4f} | {mc} |"
            )
    return "\n".join(lines) + "\n"


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Domain-stratified paired bootstrap 95% CIs for P5.7 Suite 2 traces.")
    p.add_argument("--traces", nargs="+", required=True, help="One or more suite2_traces.jsonl files")
    p.add_argument("--baseline", default="locked_arm1_prompt_text_rag")
    p.add_argument("--n-boot", type=int, default=10_000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--strict-promotion", action="store_true", help="Fail closed on missing IDs or metric eligibility mismatches")
    p.add_argument("--out", default="", help="Optional JSON output path")
    return p


def main() -> int:
    args = build_arg_parser().parse_args()
    traces = load_traces([Path(p) for p in args.traces])
    report = compute_report(
        traces,
        baseline_arm=args.baseline,
        n_boot=args.n_boot,
        seed=args.seed,
        strict=bool(args.strict_promotion),
    )
    print(format_markdown_table(report))
    if args.out:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
