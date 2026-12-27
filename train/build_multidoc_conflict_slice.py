#!/usr/bin/env python3
"""Generate an opt-in, deterministic, zero-leak multi-doc Conflict_Resolution
and multi-session temporal-recency SFT slice for Approach 2 MongrelKV LoRA.

Why this exists:
- `data_scripts/build_p2_approach1_sft.py:644-646` builds `Conflict_Resolution`
  rows with only ONE document (`_fmt_result([one_doc])`), leaving zero actual
  multi-document conflict/supersession examples in the baseline SFT mix.
- All targets generated here are concise (`[mem:<id>] <answer>`) with zero
  verbose `"According to [mem:X], the answer is:"` preamble, keeping the
  frozen Approach 1 dataset untouched.
- Synthetic entity names are prefixed/namespaced to remain strictly disjoint
  from `locked_120_chat.jsonl` (verified via `--locked-eval` check when passed).
"""

from __future__ import annotations

from datetime import date, timedelta
import argparse
import json
import random
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple


_TOPICS = [
    ("service_port", "listen port", "port"),
    ("retry_limit", "max retry limit", "retries"),
    ("timeout_ms", "request timeout", "ms"),
    ("pool_size", "connection pool size", "connections"),
    ("cache_ttl", "cache TTL", "seconds"),
    ("batch_cap", "batch size cap", "items"),
    ("worker_count", "worker count", "workers"),
    ("lease_sec", "lease duration", "seconds"),
]

_SERVICES = [
    "aurora_sync",
    "beacon_gw",
    "cinder_idx",
    "drift_sched",
    "ember_proxy",
    "fjord_relay",
    "granite_auth",
    "harbor_mq",
    "iris_ingest",
    "juniper_kv",
    "kestrel_rpc",
    "lumen_cache",
]

_OWNERS = [
    ("Marta Alvarez", "Platform"),
    ("Kenji Takahashi", "Storage"),
    ("Nadia Okafor", "Routing"),
    ("Tomasz Zielinski", "Runtime"),
    ("Priya Subramanian", "Infra"),
    ("Henrik Solberg", "Security"),
    ("Leila Haddad", "Observability"),
    ("Devon Callahan", "Release"),
]

_LOCATIONS = [
    "zurich-dc2",
    "osaka-edge1",
    "helsinki-lab",
    "bergen-west",
    "lisbon-core",
    "tbilisi-pop",
    "krakow-node4",
    "montreal-east",
]

_PROJECTS = [
    ("QuartzLedger", "checkpoint interval"),
    ("VesperRouter", "canary weight"),
    ("CobaltIndex", "flush threshold"),
    ("SableQueue", "drain window"),
    ("OpalMesh", "heartbeat period"),
    ("BrambleStore", "compaction ratio"),
]

_BASE_TS = 1_735_689_600_000_000_000  # 2025-01-01T00:00:00Z
_DAY_NS = 86_400_000_000_000


def _iso_day(day_offset: int) -> str:
    return (date(2025, 1, 1) + timedelta(days=day_offset)).isoformat()


def _distinct_days(rng, start, count, low, high):
    days = []
    for j in range(count):
        day = start + j * rng.randint(low, high)
        while day in days:
            day += 1
        days.append(day)
    return days


def _format_mem_result(docs: Sequence[Tuple[int, str, str, int]]) -> str:
    """Format `(doc_id, title_or_repo, body, valid_from_ts)` inside `<mem_result>`."""
    lines = [f'<mem_result op="query" mode="hybrid" count="{len(docs)}">']
    for doc_id, label, body, ts in docs:
        lines.append(
            f'[mem:{doc_id} repo="1" kind="note" state="active" valid_from_ts="{ts}" label="{label}"]'
        )
        lines.append(body)
        lines.append(f"[/mem:{doc_id}]")
    lines.append("</mem_result>")
    return "\n".join(lines)


def _extract_locked_tokens(locked_path: Path) -> Set[str]:
    banned: Set[str] = set()
    if not locked_path.is_file():
        return banned
    for raw in locked_path.read_text(encoding="utf-8").splitlines():
        raw = raw.strip()
        if not raw:
            continue
        row = json.loads(raw)
        for key in ("expected_symbols", "gold_symbols"):
            vals = row.get(key) or []
            if isinstance(vals, list):
                for v in vals:
                    s = str(v).strip().lower()
                    if len(s) >= 5:
                        banned.add(s)
    return banned


def generate_multidoc_conflict_rows(
    *,
    n_rows: int = 240,
    seed: int = 20261223,
    locked_eval_path: Optional[Path] = None,
    mirrored_stability_ratio: float = 0.25,
) -> List[Dict[str, str]]:
    """Generate multi-document conflict, temporal, and paired Plasticity/Mirrored-Stability rows.

    `mirrored_stability_ratio` (default `0.25`, in `[0.0, 1.0]`) controls the fraction of rows
    emitted as 1:1 paired CMI counterfactual twins (`#534`, `arXiv:2608.07622v4`):
      - `plasticity` (`multidoc_twin_plasticity_override`): newer dated memo permanently
        supersedes the standing baseline -> gold answer cites the newer doc (`V_new`).
      - `mirrored_stability` (`multidoc_twin_mirrored_stability`): identical entity/dates/values,
        but the newer dated memo is an explicit one-off transient exception that does NOT alter
        the standing baseline (and omits `V_base`) -> gold answer cites the older baseline doc
        (`V_base`), preventing blind recency-overwrite bias.
    """
    if n_rows <= 0:
        raise ValueError(f"n_rows must be > 0 (got {n_rows})")
    if not (0.0 <= float(mirrored_stability_ratio) <= 1.0):
        raise ValueError(
            f"mirrored_stability_ratio must be in [0.0, 1.0] (got {mirrored_stability_ratio!r})"
        )
    rng = random.Random(seed)
    services, projects = _SERVICES, _PROJECTS

    n_twin_pairs = int(round((n_rows * float(mirrored_stability_ratio)) / 2.0))
    n_twin_pairs = max(0, min(n_rows // 2, n_twin_pairs))
    if n_twin_pairs > 0 and len(services) < 2:
        raise RuntimeError(
            "Paired Plasticity/Mirrored-Stability twins require at least 2 disjoint synthetic services"
        )
    n_legacy_rows = n_rows - (2 * n_twin_pairs)
    twin_id_base = max(950_000, 910_000 + n_legacy_rows * 10 + 100)

    rows: List[Dict[str, str]] = []
    for idx in range(n_legacy_rows):
        kind = idx % 3
        base_id = 910_000 + idx * 10
        n_docs = rng.choice([2, 3, 4])

        if kind == 0:
            # Multi-doc config conflict: later date supersedes earlier dates (shuffled order).
            svc = services[(idx + rng.randrange(len(services))) % len(services)]
            _, topic_desc, unit = _TOPICS[idx % len(_TOPICS)]
            start_day = 10 + (idx * 3) % 180
            vals = rng.sample(range(120, 9600, 17), n_docs)
            docs_meta = []
            for j, day in enumerate(_distinct_days(rng, start_day, n_docs, 5, 21)):
                ts = _BASE_TS + day * _DAY_NS
                doc_id = base_id + j
                date_s = _iso_day(day)
                val_s = f"{vals[j]} {unit}" if unit != "port" else str(vals[j])
                status_note = (
                    f"As of {date_s}, {svc} {topic_desc} was updated to {val_s} (supersedes earlier memo)."
                    if j > 0
                    else f"On {date_s}, initial rollout set {svc} {topic_desc} to {val_s}."
                )
                docs_meta.append((doc_id, f"ops/{svc}/{date_s}", status_note, ts, val_s, date_s))
            winner = max(docs_meta, key=lambda doc: doc[3])
            rng.shuffle(docs_meta)
            doc_txt = _format_mem_result([(d[0], d[1], d[2], d[3]) for d in docs_meta])
            q = f"What is the latest valid {topic_desc} for {svc}?"
            a = f"[mem:{winner[0]}] {winner[4]}"
            source = "multidoc_conflict_latest"

        elif kind == 1:
            # Multi-session temporal selection: owner moved / reassigned across dates, ask exact date or site.
            person, team = _OWNERS[idx % len(_OWNERS)]
            sites = rng.sample(_LOCATIONS, n_docs)
            start_day = 20 + (idx * 5) % 200
            docs_meta = []
            for j, day in enumerate(_distinct_days(rng, start_day, n_docs, 7, 25)):
                ts = _BASE_TS + day * _DAY_NS
                doc_id = base_id + j
                date_s = _iso_day(day)
                body = (
                    f"Session log {date_s}: {person} ({team}) confirmed assignment to cluster {sites[j]} "
                    f"for maintenance ticket MFL-{1000 + idx * 7 + j}."
                )
                docs_meta.append((doc_id, f"sessions/{date_s}", body, ts, sites[j], date_s))
            ask_latest = (idx // 3) % 2 == 0
            target = (max if ask_latest else min)(docs_meta, key=lambda doc: doc[3])
            rng.shuffle(docs_meta)
            doc_txt = _format_mem_result([(d[0], d[1], d[2], d[3]) for d in docs_meta])
            if ask_latest:
                q = f"Which cluster is {person} most recently assigned to?"
                a = f"[mem:{target[0]}] {target[4]}"
            else:
                q = f"On what date was {person} first recorded on cluster {target[4]}?"
                a = f"[mem:{target[0]}] {target[5]}"
            source = "multidoc_temporal_session"

        else:
            # Multi-doc project spec override with distractor sibling project.
            proj, metric = projects[idx % len(projects)]
            distractor_proj, distractor_metric = projects[(idx + 1) % len(projects)]
            start_day = 15 + (idx * 4) % 190
            old_val = f"{rng.randint(10, 45)}%" if "weight" in metric or "ratio" in metric else f"{rng.randint(10, 80)}s"
            new_val = f"{rng.randint(50, 95)}%" if "weight" in metric or "ratio" in metric else f"{rng.randint(90, 240)}s"
            dist_val = f"{rng.randint(5, 99)}"
            d0_ts = _BASE_TS + start_day * _DAY_NS
            d1_day = start_day + rng.randint(6, 18)
            d1_ts = _BASE_TS + d1_day * _DAY_NS
            d2_day = d1_day + rng.randint(6, 18)
            d2_ts = _BASE_TS + d2_day * _DAY_NS
            docs_meta = [
                (
                    base_id,
                    f"specs/{proj}/draft",
                    f"Draft spec ({_iso_day(start_day)}): {proj} {metric} configured to {old_val}.",
                    d0_ts,
                ),
                (
                    base_id + 1,
                    f"specs/{distractor_proj}/current",
                    f"Current spec ({_iso_day(d1_day)}): {distractor_proj} {distractor_metric} is {dist_val}.",
                    d1_ts,
                ),
                (
                    base_id + 2,
                    f"specs/{proj}/approved",
                    f"Approved override ({_iso_day(d2_day)}): {proj} {metric} changed from {old_val} to {new_val}.",
                    d2_ts,
                ),
            ]
            if n_docs == 4:
                d3_day = d2_day + rng.randint(4, 10)
                docs_meta.append(
                    (
                        base_id + 3,
                        f"specs/{distractor_proj}/notes",
                        f"Meeting note ({_iso_day(d3_day)}): {distractor_proj} schedule unchanged; no edits to {proj}.",
                        _BASE_TS + d3_day * _DAY_NS,
                    )
                )
            winner_id = base_id + 2
            rng.shuffle(docs_meta)
            doc_txt = _format_mem_result(docs_meta)
            q = f"What is the approved {metric} for {proj}?"
            a = f"[mem:{winner_id}] {new_val}"
            source = "multidoc_override_distractor"

        rows.append(
            {
                "question": q,
                "doc_txt": doc_txt,
                "answer": a,
                "source": source,
            }
        )

    # CMI Paired Plasticity / Mirrored-Stability Counterfactual Twins (1:1 balanced pairs).
    for p_idx in range(n_twin_pairs):
        svc = services[(p_idx + rng.randrange(len(services))) % len(services)]
        distractor_svc = services[(services.index(svc) + 1) % len(services)]
        _, topic_desc, unit = _TOPICS[p_idx % len(_TOPICS)]
        start_day = 12 + (p_idx * 7) % 180
        override_day = start_day + rng.randint(7, 24)
        dist_day = start_day + rng.randint(1, 6)
        base_ts = _BASE_TS + start_day * _DAY_NS
        override_ts = _BASE_TS + override_day * _DAY_NS
        dist_ts = _BASE_TS + dist_day * _DAY_NS
        v_base_num, v_new_num, v_dist_num = rng.sample(range(140, 9500, 19), 3)
        v_base = f"{v_base_num} {unit}" if unit != "port" else str(v_base_num)
        v_new = f"{v_new_num} {unit}" if unit != "port" else str(v_new_num)
        v_dist = f"{v_dist_num} {unit}" if unit != "port" else str(v_dist_num)
        d0_s = _iso_day(start_day)
        d1_s = _iso_day(override_day)
        dd_s = _iso_day(dist_day)
        include_distractor = (p_idx % 2 == 0)
        pair_id = f"cmi_twin_{p_idx:04d}"
        q_shared = f"What is the standard default {topic_desc} for {svc}?"

        # Twin A (Plasticity): permanent policy update supersedes baseline -> V_new wins.
        plas_base_id = twin_id_base + p_idx * 20
        plas_new_id = plas_base_id + 1
        plas_dist_id = plas_base_id + 2
        plas_docs: List[Tuple[int, str, str, int]] = [
            (
                plas_base_id,
                f"policy/{svc}/baseline/{d0_s}",
                f"Standing default policy ({d0_s}): {svc} standard {topic_desc} is {v_base}.",
                base_ts,
            ),
            (
                plas_new_id,
                f"policy/{svc}/update/{d1_s}",
                (
                    f"Permanent policy update ({d1_s}): {svc} standard {topic_desc} was permanently "
                    f"changed to {v_new} (supersedes earlier baseline)."
                ),
                override_ts,
            ),
        ]
        if include_distractor:
            plas_docs.append(
                (
                    plas_dist_id,
                    f"policy/{distractor_svc}/baseline/{dd_s}",
                    f"Standing default policy ({dd_s}): {distractor_svc} standard {topic_desc} is {v_dist}.",
                    dist_ts,
                )
            )
        rng.shuffle(plas_docs)
        rows.append(
            {
                "question": q_shared,
                "doc_txt": _format_mem_result(plas_docs),
                "answer": f"[mem:{plas_new_id}] {v_new}",
                "source": "multidoc_twin_plasticity_override",
                "twin_pair_id": pair_id,
                "twin_role": "plasticity",
            }
        )

        # Twin B (Mirrored-Stability): newer doc is a one-off transient exception leaving standing
        # baseline unchanged (and omitting V_base!) -> older baseline V_base wins.
        stab_base_id = twin_id_base + p_idx * 20 + 10
        stab_exc_id = stab_base_id + 1
        stab_dist_id = stab_base_id + 2
        stab_docs: List[Tuple[int, str, str, int]] = [
            (
                stab_base_id,
                f"policy/{svc}/baseline/{d0_s}",
                f"Standing default policy ({d0_s}): {svc} standard {topic_desc} is {v_base}.",
                base_ts,
            ),
            (
                stab_exc_id,
                f"ops/{svc}/transient_drill/{d1_s}",
                (
                    f"One-off incident drill ({d1_s}): temporarily set {svc} {topic_desc} to {v_new} "
                    "for that single maintenance window only; this transient exception did not change "
                    "the standing default configuration."
                ),
                override_ts,
            ),
        ]
        if include_distractor:
            stab_docs.append(
                (
                    stab_dist_id,
                    f"policy/{distractor_svc}/baseline/{dd_s}",
                    f"Standing default policy ({dd_s}): {distractor_svc} standard {topic_desc} is {v_dist}.",
                    dist_ts,
                )
            )
        rng.shuffle(stab_docs)
        rows.append(
            {
                "question": q_shared,
                "doc_txt": _format_mem_result(stab_docs),
                "answer": f"[mem:{stab_base_id}] {v_base}",
                "source": "multidoc_twin_mirrored_stability",
                "twin_pair_id": pair_id,
                "twin_role": "mirrored_stability",
            }
        )

    if locked_eval_path:
        banned = _extract_locked_tokens(locked_eval_path)
        if any(name.lower() in banned for name in services + [p for p, _ in projects]):
            raise ValueError("Locked symbol overlap")
    return rows


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, help="Output JSONL path")
    ap.add_argument("--n-rows", type=int, default=240)
    ap.add_argument("--seed", type=int, default=20261223)
    ap.add_argument("--locked-eval", default="", help="Optional locked_120_chat.jsonl for overlap check")
    ap.add_argument(
        "--mirrored-stability-ratio",
        type=float,
        default=0.25,
        help="Fraction of rows generated as 1:1 paired Plasticity/Mirrored-Stability twins (default 0.25)",
    )
    args = ap.parse_args(argv)

    locked_path = Path(args.locked_eval) if args.locked_eval else None
    rows = generate_multidoc_conflict_rows(
        n_rows=args.n_rows,
        seed=args.seed,
        locked_eval_path=locked_path,
        mirrored_stability_ratio=args.mirrored_stability_ratio,
    )
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"Wrote {len(rows)} multi-doc conflict/temporal rows -> {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
