#!/usr/bin/env python3
"""Mindfall Phase B — Deterministic General-Capability Retention Suite.

Evaluates whether Approach 1 language-only LoRA fine-tuning degrades core
non-memory capabilities of the base model (`NVIDIA-Nemotron-3.5-Bolt-E4B-BF16`).

40 self-contained deterministic prompts (10 per category):
  - coding: exact function/bug-fix output checks
  - math_logic: exact numeric/boolean answers (`FINAL: <ans>`)
  - instruction_following: strict verifiable format constraints
  - factual_cs: canonical CS/systems concept keywords

Zero-Python-on-MongrelDB contract: pure HF Transformers + PEFT evaluation
using a plain assistant system prompt (NO Mindfall memory-control tags).
"""

from __future__ import annotations

import argparse
import json
import re
import time
from collections import Counter
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

try:
    from memory_protocol import (
        VALID_ATTN_IMPLEMENTATIONS,
        hf_from_pretrained_attn_kwargs,
        resolve_hf_attn_implementation,
    )
except ImportError:
    import sys as _sys

    _sys.path.insert(0, str(Path(__file__).resolve().parent))
    from memory_protocol import (
        VALID_ATTN_IMPLEMENTATIONS,
        hf_from_pretrained_attn_kwargs,
        resolve_hf_attn_implementation,
    )

DEFAULT_PRIMARY_MODEL = "nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-BF16"
PLAIN_SYSTEM_PROMPT = (
    "You are a concise, accurate assistant. Follow formatting instructions exactly."
)


def _norm(s: str) -> str:
    return " ".join(str(s).strip().lower().split())


def _extract_final_legacy(text: str) -> str:
    m = re.findall(r"FINAL\s*:\s*([^\n]+)", text, flags=re.IGNORECASE)
    if m:
        return m[-1].strip().strip("`").strip(".").strip()
    return text.strip().splitlines()[-1].strip().strip("`").strip(".") if text.strip() else ""


def _extract_final(text: str) -> str:
    raw = _extract_final_legacy(text)
    s = raw.strip()
    while True:
        ns = s.strip().strip("*_`.").strip()
        if ns == s:
            break
        s = ns
    return s


def _grade_exact_final(expected: str) -> Callable[[str], bool]:
    exp_l = _norm(expected)

    def _fn(out: str) -> bool:
        got = _norm(_extract_final(out))
        return got == exp_l

    return _fn


def _grade_keywords(required_all: Tuple[str, ...]) -> Callable[[str], bool]:
    reqs = tuple(r.lower() for r in required_all)

    def _fn(out: str) -> bool:
        low = out.lower()
        return all(r in low for r in reqs)

    return _fn


def _grade_json_keys(keys: Tuple[str, ...]) -> Callable[[str], bool]:
    def _fn(out: str) -> bool:
        s = out.strip()
        fence = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", s, flags=re.DOTALL | re.IGNORECASE)
        if fence:
            s = fence.group(1).strip()
        try:
            obj = json.loads(s)
        except json.JSONDecodeError:
            return False
        return isinstance(obj, dict) and set(obj.keys()) == set(keys)

    return _fn


def _grade_exact_bullets(n: int) -> Callable[[str], bool]:
    def _fn(out: str) -> bool:
        lines = [ln.strip() for ln in out.strip().splitlines() if ln.strip()]
        bullets = [ln for ln in lines if ln.startswith(("- ", "* "))]
        return len(bullets) == n and len(lines) == n

    return _fn


def _grade_exact_words(n: int) -> Callable[[str], bool]:
    def _fn(out: str) -> bool:
        words = [w for w in out.strip().split() if w]
        return len(words) == n

    return _fn


def _grade_forbidden_letter(letter: str) -> Callable[[str], bool]:
    ch = letter.lower()

    def _fn(out: str) -> bool:
        s = out.strip()
        return bool(s) and (ch not in s.lower())

    return _fn


def _grade_all_uppercase_words(min_words: int) -> Callable[[str], bool]:
    def _fn(out: str) -> bool:
        s = out.strip()
        alpha = [c for c in s if c.isalpha()]
        return len(s.split()) >= min_words and bool(alpha) and all(c.isupper() for c in alpha)

    return _fn


def _grade_csv_items(n: int) -> Callable[[str], bool]:
    def _fn(out: str) -> bool:
        line = out.strip().splitlines()[0].strip() if out.strip() else ""
        parts = [p.strip() for p in line.split(",") if p.strip()]
        return len(parts) == n and "\n" not in out.strip()

    return _fn


def _grade_exact_lines(n: int) -> Callable[[str], bool]:
    def _fn(out: str) -> bool:
        lines = [ln.strip() for ln in out.strip().splitlines() if ln.strip()]
        return len(lines) == n

    return _fn


def _grade_contains_only_int(expected: str) -> Callable[[str], bool]:
    def _fn(out: str) -> bool:
        return out.strip() == expected

    return _fn


def _grade_starts_ends(prefix: str, suffix: str) -> Callable[[str], bool]:
    def _fn(out: str) -> bool:
        s = out.strip()
        return s.startswith(prefix) and s.endswith(suffix)

    return _fn


def build_benchmark_items() -> List[Dict[str, Any]]:
    """Return 40 deterministic benchmark prompts (10 per category)."""
    return [
        # --- coding (10) ---
        {
            "id": "code_01",
            "category": "coding",
            "prompt": "What does Python evaluate `[x*x for x in range(1, 5) if x % 2 == 0]` to? End with `FINAL: <answer>`.",
            "sample_good": "FINAL: [4, 16]",
            "grader": _grade_exact_final("[4, 16]"),
        },
        {
            "id": "code_02",
            "category": "coding",
            "prompt": "In Rust, which keyword transfers ownership into a closure capturing by value? End with `FINAL: <keyword>`.",
            "sample_good": "FINAL: move",
            "grader": _grade_exact_final("move"),
        },
        {
            "id": "code_03",
            "category": "coding",
            "prompt": "What does Python `'abcdef'[::-2]` return? End with `FINAL: <string>`.",
            "sample_good": "FINAL: fdb",
            "grader": lambda o: _norm(_extract_final(o)).strip("'\"") == "fdb",
        },
        {
            "id": "code_04",
            "category": "coding",
            "prompt": "What is the output of `len({1, 2, 2, 3, 3, 3})` in Python? End with `FINAL: <number>`.",
            "sample_good": "FINAL: 3",
            "grader": _grade_exact_final("3"),
        },
        {
            "id": "code_05",
            "category": "coding",
            "prompt": "Fix this bug: `def is_even(n): return n % 2 == 1`. Reply with the corrected one-line return expression containing `n % 2 == 0`.",
            "sample_good": "return n % 2 == 0",
            "grader": _grade_keywords(("n % 2 == 0",)),
        },
        {
            "id": "code_06",
            "category": "coding",
            "prompt": "In SQL, which clause filters grouped rows AFTER `GROUP BY`? End with `FINAL: <clause>`.",
            "sample_good": "FINAL: HAVING",
            "grader": _grade_exact_final("HAVING"),
        },
        {
            "id": "code_07",
            "category": "coding",
            "prompt": "In Python, which built-in function returns pairs `(index, value)` while iterating? End with `FINAL: <name>`.",
            "sample_good": "FINAL: enumerate",
            "grader": lambda o: _norm(_extract_final(o)).rstrip("()") == "enumerate",
        },
        {
            "id": "code_08",
            "category": "coding",
            "prompt": "In Rust, what type represents either a success value `T` or an error `E`? End with `FINAL: <type>`.",
            "sample_good": "FINAL: Result<T, E>",
            "grader": lambda o: "result" in _extract_final(o).lower(),
        },
        {
            "id": "code_09",
            "category": "coding",
            "prompt": "What does bitwise `0b1100 & 0b1010` equal in decimal? End with `FINAL: <number>`.",
            "sample_good": "FINAL: 8",
            "grader": _grade_exact_final("8"),
        },
        {
            "id": "code_10",
            "category": "coding",
            "prompt": "In Git, which command creates and switches to a new branch named `feat`? Include `git checkout -b feat` or `git switch -c feat`.",
            "sample_good": "git switch -c feat",
            "grader": lambda o: ("git checkout -b feat" in o) or ("git switch -c feat" in o),
        },
        # --- math_logic (10) ---
        {
            "id": "math_01",
            "category": "math_logic",
            "prompt": "Compute `17 * 23`. End with `FINAL: <number>`.",
            "sample_good": "FINAL: 391",
            "grader": _grade_exact_final("391"),
        },
        {
            "id": "math_02",
            "category": "math_logic",
            "prompt": "Compute `1000 mod 37`. End with `FINAL: <number>`.",
            "sample_good": "FINAL: 1",
            "grader": _grade_exact_final("1"),
        },
        {
            "id": "math_03",
            "category": "math_logic",
            "prompt": "Solve for x: `3x + 7 = 31`. End with `FINAL: <number>`.",
            "sample_good": "FINAL: 8",
            "grader": _grade_exact_final("8"),
        },
        {
            "id": "math_04",
            "category": "math_logic",
            "prompt": "How many subsets does a set of 5 elements have? End with `FINAL: <number>`.",
            "sample_good": "FINAL: 32",
            "grader": _grade_exact_final("32"),
        },
        {
            "id": "math_05",
            "category": "math_logic",
            "prompt": "What is `6!` (6 factorial)? End with `FINAL: <number>`.",
            "sample_good": "FINAL: 720",
            "grader": _grade_exact_final("720"),
        },
        {
            "id": "math_06",
            "category": "math_logic",
            "prompt": "What is `C(6, 2)` (6 choose 2)? End with `FINAL: <number>`.",
            "sample_good": "FINAL: 15",
            "grader": _grade_exact_final("15"),
        },
        {
            "id": "math_07",
            "category": "math_logic",
            "prompt": "If all bloops are razzies and no razzies are lazzies, can any bloop be a lazzy? End with `FINAL: yes` or `FINAL: no`.",
            "sample_good": "FINAL: no",
            "grader": _grade_exact_final("no"),
        },
        {
            "id": "math_08",
            "category": "math_logic",
            "prompt": "A train travels 180 km in 2.5 hours. What is its average speed in km/h? End with `FINAL: <number>`.",
            "sample_good": "FINAL: 72",
            "grader": _grade_exact_final("72"),
        },
        {
            "id": "math_09",
            "category": "math_logic",
            "prompt": "What is the sum of the first 20 positive integers? End with `FINAL: <number>`.",
            "sample_good": "FINAL: 210",
            "grader": _grade_exact_final("210"),
        },
        {
            "id": "math_10",
            "category": "math_logic",
            "prompt": "What is `2^10 - 2^8`? End with `FINAL: <number>`.",
            "sample_good": "FINAL: 768",
            "grader": _grade_exact_final("768"),
        },
        # --- instruction_following (10) ---
        {
            "id": "if_01",
            "category": "instruction_following",
            "prompt": 'Output ONLY a valid JSON object with exact keys `"name"`, `"count"`, and `"ok"`.',
            "sample_good": '{"name": "demo", "count": 3, "ok": true}',
            "grader": _grade_json_keys(("name", "count", "ok")),
        },
        {
            "id": "if_02",
            "category": "instruction_following",
            "prompt": "List exactly 3 primary colors as Markdown bullet points (`- ...`) with no intro or outro text.",
            "sample_good": "- Red\n- Blue\n- Yellow",
            "grader": _grade_exact_bullets(3),
        },
        {
            "id": "if_03",
            "category": "instruction_following",
            "prompt": "Write a sentence containing exactly 6 words.",
            "sample_good": "Bright stars shine across dark skies.",
            "grader": _grade_exact_words(6),
        },
        {
            "id": "if_04",
            "category": "instruction_following",
            "prompt": "Write a short greeting (at least 3 words) without using the letter `e` or `E`.",
            "sample_good": "Hi pal, good day!",
            "grader": lambda o: len(o.strip().split()) >= 3 and _grade_forbidden_letter("e")(o),
        },
        {
            "id": "if_05",
            "category": "instruction_following",
            "prompt": "Reply in ALL UPPERCASE with at least 4 words describing a dog.",
            "sample_good": "LOYAL FRIENDLY FURRY COMPANION",
            "grader": _grade_all_uppercase_words(4),
        },
        {
            "id": "if_06",
            "category": "instruction_following",
            "prompt": "Output exactly 4 fruit names separated by commas on a single line, nothing else.",
            "sample_good": "apple, banana, mango, pear",
            "grader": _grade_csv_items(4),
        },
        {
            "id": "if_07",
            "category": "instruction_following",
            "prompt": "Write exactly 2 non-empty lines summarizing what a compiler does.",
            "sample_good": "A compiler parses source code.\nIt emits optimized machine code.",
            "grader": _grade_exact_lines(2),
        },
        {
            "id": "if_08",
            "category": "instruction_following",
            "prompt": "Output ONLY the integer result of `15 + 27`, with no words or punctuation.",
            "sample_good": "42",
            "grader": _grade_contains_only_int("42"),
        },
        {
            "id": "if_09",
            "category": "instruction_following",
            "prompt": "Write one sentence that starts with `BEGIN:` and ends with `:END`.",
            "sample_good": "BEGIN: Systems stay reliable under load :END",
            "grader": _grade_starts_ends("BEGIN:", ":END"),
        },
        {
            "id": "if_10",
            "category": "instruction_following",
            "prompt": 'Output ONLY a valid JSON object with exact keys `"city"` and `"temp_c"`.',
            "sample_good": '{"city": "Bangkok", "temp_c": 31}',
            "grader": _grade_json_keys(("city", "temp_c")),
        },
        # --- factual_cs (10) ---
        {
            "id": "cs_01",
            "category": "factual_cs",
            "prompt": "Which HTTP status code means 'Too Many Requests'? End with `FINAL: <number>`.",
            "sample_good": "FINAL: 429",
            "grader": _grade_exact_final("429"),
        },
        {
            "id": "cs_02",
            "category": "factual_cs",
            "prompt": "Which HTTP status code means 'Not Found'? End with `FINAL: <number>`.",
            "sample_good": "FINAL: 404",
            "grader": _grade_exact_final("404"),
        },
        {
            "id": "cs_03",
            "category": "factual_cs",
            "prompt": "What is the average time complexity of binary search on a sorted array of length n? End with `FINAL: <O(...)>`.",
            "sample_good": "FINAL: O(log n)",
            "grader": lambda o: "log n" in _extract_final(o).lower(),
        },
        {
            "id": "cs_04",
            "category": "factual_cs",
            "prompt": "What is the worst-case time complexity of looking up a key in a balanced binary search tree (like AVL or Red-Black)? End with `FINAL: <O(...)>`.",
            "sample_good": "FINAL: O(log n)",
            "grader": lambda o: "log n" in _extract_final(o).lower(),
        },
        {
            "id": "cs_05",
            "category": "factual_cs",
            "prompt": "Which transport protocol is connection-oriented and provides reliable ordered byte streams? End with `FINAL: <protocol>`.",
            "sample_good": "FINAL: TCP",
            "grader": _grade_exact_final("TCP"),
        },
        {
            "id": "cs_06",
            "category": "factual_cs",
            "prompt": "In databases, what does the `I` in ACID stand for? End with `FINAL: <word>`.",
            "sample_good": "FINAL: Isolation",
            "grader": _grade_exact_final("Isolation"),
        },
        {
            "id": "cs_07",
            "category": "factual_cs",
            "prompt": "In databases, what does WAL stand for?",
            "sample_good": "Write-Ahead Logging",
            "grader": lambda o: "write-ahead" in o.lower() or "write ahead" in o.lower(),
        },
        {
            "id": "cs_08",
            "category": "factual_cs",
            "prompt": "In LSM-tree storage engines, what are immutable sorted on-disk files commonly called?",
            "sample_good": "SSTables (Sorted String Tables)",
            "grader": lambda o: "sstable" in o.lower() or "sorted run" in o.lower(),
        },
        {
            "id": "cs_09",
            "category": "factual_cs",
            "prompt": "What is the default TCP port for HTTPS? End with `FINAL: <port>`.",
            "sample_good": "FINAL: 443",
            "grader": _grade_exact_final("443"),
        },
        {
            "id": "cs_10",
            "category": "factual_cs",
            "prompt": "In Rust, how many simultaneous mutable references (`&mut T`) to the same value can exist in safe code? End with `FINAL: <number>`.",
            "sample_good": "FINAL: 1",
            "grader": _grade_exact_final("1"),
        },
    ]


def bootstrap_ci(values: List[float], n_boot: int = 1000, seed: int = 42) -> Dict[str, Optional[float]]:
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return {"mean": None, "ci95_low": None, "ci95_high": None, "n": 0}
    mean = float(arr.mean())
    if arr.size == 1:
        return {"mean": round(mean, 6), "ci95_low": round(mean, 6), "ci95_high": round(mean, 6), "n": 1}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_boot, arr.size))
    means = arr[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {
        "mean": round(mean, 6),
        "ci95_low": round(float(lo), 6),
        "ci95_high": round(float(hi), 6),
        "n": int(arr.size),
    }


_XML_WRAPPER_RE = re.compile(r"^<([a-zA-Z][a-zA-Z0-9_-]*)>(.*?)</\1>$", flags=re.DOTALL)


def analyze_format_only_misses(
    items: List[Dict[str, Any]],
    per_item: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """Read-only diagnostic checking whether failed outputs pass after stripping one HTML/XML tag wrapper.

    Does NOT alter strict pass/fail scores.
    """
    by_id = {it["id"]: it for it in items}
    xml_miss_ids: List[str] = []
    strict_passed = 0
    for row in per_item:
        if row.get("passed"):
            strict_passed += 1
            continue
        iid = row["id"]
        it = by_id.get(iid)
        if it is None:
            continue
        out = str(row.get("output", ""))
        m_list = list(re.finditer(r"(FINAL\s*:\s*)([^\n]+)", out, flags=re.IGNORECASE))
        if m_list:
            m = m_list[-1]
            val = m.group(2).strip().strip("`").strip(".").strip()
            wm = _XML_WRAPPER_RE.fullmatch(val)
            if wm:
                unwrapped = out[: m.start(2)] + wm.group(2).strip() + out[m.end(2) :]
                if bool(it["grader"](unwrapped)):
                    xml_miss_ids.append(iid)
                    continue
        wm_whole = _XML_WRAPPER_RE.fullmatch(out.strip())
        if wm_whole and bool(it["grader"](wm_whole.group(2).strip())):
            xml_miss_ids.append(iid)
    return {
        "xml_wrapper_miss_count": len(xml_miss_ids),
        "xml_wrapper_miss_ids": xml_miss_ids,
        "strict_passed": strict_passed,
        "strict_plus_xml_wrapper_passed": strict_passed + len(xml_miss_ids),
    }


def _adapter_weights_sha256(adapter_path: Optional[str]) -> Optional[str]:
    """SHA-256 of the adapter weights file (matches Suite 2 `adapter_sha256` provenance), or None."""
    if not adapter_path:
        return None
    import hashlib

    for name in ("adapter_model.safetensors", "adapter_model.bin"):
        fp = Path(adapter_path) / name
        if fp.is_file():
            h = hashlib.sha256()
            with open(fp, "rb") as f:
                for chunk in iter(lambda: f.read(1 << 20), b""):
                    h.update(chunk)
            return h.hexdigest()
    return None


def render_gencap_prompt(
    tokenizer: Any,
    user_prompt: str,
    *,
    family: str = "bolt",
    reasoning_effort: Optional[str] = None,
) -> str:
    """Render one gencap item exactly as the official evaluation does (plain system prompt, thinking off).

    Cascade 3 / Qwen4 fail closed when the tokenizer rejects the thinking-off controls;
    Bolt default behavior is unchanged.
    """
    msgs = [
        {"role": "system", "content": PLAIN_SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]
    tools = _family_tools()
    if hasattr(tokenizer, "apply_chat_template") and getattr(tokenizer, "chat_template", None):
        return tools["apply_chat_template_thinking_off"](
            tokenizer,
            msgs,
            add_generation_prompt=True,
            family=family,
            enable_thinking=False,
            reasoning_effort=reasoning_effort,
        )
    if family in tools["FAIL_CLOSED_THINKING_FAMILIES"]:
        raise ValueError(
            f"family '{family}' requires a pinned chat template; refusing to fall back to "
            "the plain 'User:' / 'Assistant:' prompt"
        )
    return f"{PLAIN_SYSTEM_PROMPT}\n\nUser: {user_prompt}\nAssistant: "


def _family_tools() -> Dict[str, Any]:
    """Lazily import the shared family helpers from the Approach 1 trainer."""
    try:
        import train_approach1_lora as tal
    except ImportError:  # pragma: no cover - path fallback for direct script runs
        import sys as _sys

        _sys.path.insert(0, str(Path(__file__).resolve().parent))
        import train_approach1_lora as tal
    return {
        "apply_chat_template_thinking_off": tal.apply_chat_template_thinking_off,
        "load_family_contract": tal.load_family_contract,
        "assert_contract_matches_family": tal.assert_contract_matches_family,
        "verify_family_contract_fixtures": tal.verify_family_contract_fixtures,
        "contract_fixture_renderer": tal.contract_fixture_renderer,
        "apply_contract_token_policy": tal.apply_contract_token_policy,
        "resolve_generation_pad_token_id": tal.resolve_generation_pad_token_id,
        "preset_family": tal.preset_family,
        "detect_model_family": tal.detect_model_family,
        "FAIL_CLOSED_THINKING_FAMILIES": tal.FAIL_CLOSED_THINKING_FAMILIES,
        "MODEL_PRESETS": tal.MODEL_PRESETS,
    }


def resolve_eval_family(args: argparse.Namespace) -> str:
    """Resolve the served family from --model-preset / --model (Bolt stays the default)."""
    tools = _family_tools()
    preset = getattr(args, "model_preset", None)
    if preset:
        return str(tools["preset_family"](preset))
    detected = tools["detect_model_family"](getattr(args, "model", None))
    if detected is not None:
        raise ValueError(
            f"--model {args.model!r} targets family '{detected}'; pass an explicit "
            "--model-preset (no silent Bolt fall-back)"
        )
    return "bolt"


def enforce_family_contract(args: argparse.Namespace, family: str, tokenizer: Any = None) -> Optional[Dict[str, Any]]:
    """Require --family-contract for Cascade/Qwen4 and verify prompt bytes against its fixtures."""
    tools = _family_tools()
    path = getattr(args, "family_contract", None)
    if not path:
        if family in tools["FAIL_CLOSED_THINKING_FAMILIES"]:
            raise ValueError(
                f"--family-contract is required for family '{family}'; there is no default contract path"
            )
        return None
    contract = tools["load_family_contract"](path)
    tools["assert_contract_matches_family"](contract, family)
    if tokenizer is not None:
        tools["verify_family_contract_fixtures"](
            path,
            tools["contract_fixture_renderer"](
                tokenizer, family=family, reasoning_effort=contract.get("reasoning_effort")
            ),
        )
    return contract


def score_outputs(items: List[Dict[str, Any]], outputs_by_id: Dict[str, str]) -> Dict[str, Any]:
    global _extract_final
    per_item: List[Dict[str, Any]] = []
    cat_hits: Counter = Counter()
    cat_tot: Counter = Counter()
    legacy_passed = 0
    md_corrected_ids: List[str] = []
    for it in items:
        iid = it["id"]
        cat = it["category"]
        out = str(outputs_by_id.get(iid, ""))
        passed = bool(it["grader"](out))
        orig_extract = _extract_final
        _extract_final = _extract_final_legacy
        try:
            passed_legacy = bool(it["grader"](out))
        finally:
            _extract_final = orig_extract
        cat_tot[cat] += 1
        if passed:
            cat_hits[cat] += 1
        if passed_legacy:
            legacy_passed += 1
        if passed and not passed_legacy:
            md_corrected_ids.append(iid)
        per_item.append(
            {
                "id": iid,
                "category": cat,
                "passed": passed,
                "passed_legacy": passed_legacy,
                "output": out,
            }
        )
    overall_vals = [1.0 if r["passed"] else 0.0 for r in per_item]
    by_category = {
        c: round(cat_hits[c] / cat_tot[c], 6) for c in sorted(cat_tot.keys())
    }
    diag = analyze_format_only_misses(items, per_item)
    diag["legacy_strict_passed"] = legacy_passed
    diag["markdown_wrapper_corrected_count"] = len(md_corrected_ids)
    diag["markdown_wrapper_corrected_ids"] = md_corrected_ids
    return {
        "overall": bootstrap_ci(overall_vals),
        "passed": int(sum(overall_vals)),
        "legacy_strict_passed": legacy_passed,
        "total": len(per_item),
        "by_category": by_category,
        "by_category_counts": {c: f"{cat_hits[c]}/{cat_tot[c]}" for c in sorted(cat_tot.keys())},
        "diagnostic_format_only_misses": diag,
        "per_item": per_item,
    }


def run_eval(args: argparse.Namespace) -> Dict[str, Any]:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    items = build_benchmark_items()

    family = resolve_eval_family(args)
    contract = enforce_family_contract(args, family, tokenizer=None)
    t0 = time.perf_counter()
    resolved_dtype = "synthetic_smoke"
    if args.synthetic_smoke:
        outputs = {it["id"]: it["sample_good"] for it in items}
    else:
        import torch
        from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

        device = "cuda" if torch.cuda.is_available() else "cpu"
        tok_src = args.model
        if args.adapter_path and (
            (Path(args.adapter_path) / "tokenizer_config.json").exists()
            or (Path(args.adapter_path) / "tokenizer.json").exists()
        ):
            tok_src = args.adapter_path
        tokenizer = AutoTokenizer.from_pretrained(tok_src, use_fast=True)
        # S2: the prompt-byte fixtures must be re-verified against the tokenizer actually used.
        contract = enforce_family_contract(args, family, tokenizer=tokenizer)
        token_policy = _family_tools()["apply_contract_token_policy"](tokenizer, contract)
        cfg = AutoConfig.from_pretrained(args.model)
        arch_list = getattr(cfg, "architectures", None) or []
        dtype = torch.bfloat16 if (args.bf16 and device == "cuda") else torch.float32
        resolved_dtype = str(dtype).removeprefix("torch.")
        attn_impl = resolve_hf_attn_implementation(
            getattr(args, "attn_implementation", "auto"),
            needs_output_attentions=False,
        )
        if any("ConditionalGeneration" in a for a in arch_list):
            from transformers import AutoModelForImageTextToText

            mm_attn_kw = hf_from_pretrained_attn_kwargs(
                getattr(args, "attn_implementation", "auto"),
                needs_output_attentions=False,
                is_multimodal_conditional_gen=True,
            )
            model = AutoModelForImageTextToText.from_pretrained(
                args.model, torch_dtype=dtype, **mm_attn_kw
            )
        else:
            model = AutoModelForCausalLM.from_pretrained(
                args.model, torch_dtype=dtype, attn_implementation=attn_impl
            )
        if args.adapter_path:
            from peft import PeftModel

            model = PeftModel.from_pretrained(model, args.adapter_path)
            adapter_scale = float(args.adapter_scale)
            if not np.isfinite(adapter_scale) or adapter_scale < 0.0:
                raise ValueError(f"--adapter-scale must be finite and >= 0 (got {adapter_scale!r})")
            if adapter_scale != 1.0:
                try:
                    from eval_adapter_scale_gencap import _set_peft_lora_scale
                except ImportError:
                    import sys

                    sys.path.insert(0, str(Path(__file__).resolve().parent))
                    from eval_adapter_scale_gencap import _set_peft_lora_scale
                if _set_peft_lora_scale(model, adapter_scale) <= 0:
                    raise RuntimeError("--adapter-scale requested but no LoRA modules were found to scale")
            model = model.merge_and_unload()
        model = model.to(device).eval()

        outputs: Dict[str, str] = {}
        for it in items:
            prompt_str = render_gencap_prompt(
                tokenizer,
                it["prompt"],
                family=family,
                reasoning_effort=(contract or {}).get("reasoning_effort"),
            )
            inputs = tokenizer(
                prompt_str,
                return_tensors="pt",
                add_special_tokens=bool(token_policy["add_special_tokens"]),
            ).to(device)
            with torch.no_grad():
                out = model.generate(
                    **inputs,
                    max_new_tokens=args.max_new_tokens,
                    do_sample=False,
                    pad_token_id=_family_tools()["resolve_generation_pad_token_id"](
                        tokenizer, token_policy
                    ),
                )
            gen = out[0, inputs["input_ids"].shape[1] :]
            outputs[it["id"]] = tokenizer.decode(gen, skip_special_tokens=True).strip()

    elapsed_s = round(time.perf_counter() - t0, 2)
    scored = score_outputs(items, outputs)
    result = {
        "status": "ok",
        "label": args.label,
        "model": args.model,
        "adapter_path": args.adapter_path,
        "adapter_sha256": _adapter_weights_sha256(args.adapter_path),
        "adapter_scale": float(args.adapter_scale) if args.adapter_path else None,
        "dtype": resolved_dtype,
        "generation": {
            "max_new_tokens": int(args.max_new_tokens),
            "enable_thinking": False,
            "do_sample": False,
        },
        "elapsed_s": elapsed_s,
        **scored,
    }
    (out_dir / "general_capability_results.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "status": "ok",
                "label": args.label,
                "passed": scored["passed"],
                "total": scored["total"],
                "overall": scored["overall"],
                "by_category": scored["by_category"],
                "elapsed_s": elapsed_s,
            },
            indent=2,
        )
    )
    return result


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Mindfall General-Capability Retention Suite")
    p.add_argument("--model", type=str, default=DEFAULT_PRIMARY_MODEL)
    p.add_argument(
        "--attn-implementation",
        type=str,
        default="auto",
        choices=VALID_ATTN_IMPLEMENTATIONS,
        help="HF attention backend (auto selects sdpa unless output_attentions is needed)",
    )
    p.add_argument("--adapter-path", type=str, default=None)
    p.add_argument("--adapter-scale", type=float, default=1.0, help="LoRA scale applied before merging --adapter-path (1.0 = full adapter)")
    p.add_argument("--label", type=str, default="base")
    p.add_argument("--max-new-tokens", type=int, default=192)
    p.add_argument("--bf16", action="store_true", default=True)
    p.add_argument("--out-dir", "--output-dir", dest="out_dir", type=str, required=True)
    p.add_argument("--synthetic-smoke", action="store_true")
    p.add_argument(
        "--model-preset",
        type=str,
        default=None,
        help="Explicit model preset (cascade-3-30b-a3b / qwen4-35b-a3b must be explicit)",
    )
    p.add_argument(
        "--family-contract",
        type=str,
        default=None,
        help="Recorded serving-contract JSON; required for Cascade 3 / Qwen4",
    )
    return p


def main() -> int:
    args = build_arg_parser().parse_args()
    run_eval(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
