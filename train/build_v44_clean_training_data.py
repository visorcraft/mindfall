"""Offline v44 build. Run with the Approach 2 training environment and local Bolt tokenizer."""

import gzip
import hashlib
import json
import os
import random
import re
import tomllib
from collections import Counter, defaultdict
from datetime import date, timedelta
from pathlib import Path

if __package__:
    from . import build_multidoc_conflict_slice as conflict
    from .build_v5_counterfactual_dataset import ABSTAIN_ANSWER
else:
    import build_multidoc_conflict_slice as conflict
    from build_v5_counterfactual_dataset import ABSTAIN_ANSWER

ROOT = Path(os.environ.get("MINDFALL_ROOT", "."))
DATA = ROOT / "data"
OUT = DATA / "v44_clean"
MAIN = "p4_approach1_sft_v44_docs_train.jsonl.gz"
PERSONAL = "v44_multisession_personal_sft.jsonl"
CONFLICT = "multidoc_conflict_sft_v2.jsonl"
SEED = 44027
CITE = re.compile(r"\[mem:(\d+)\]")
BLOCK = re.compile(r"\[mem:(\d+)([^\]]*)\]\n(.*?)\n\[/mem:\1\]", re.S)
BANNED = re.compile(r"cc-by-sa-4\.0|sharealike|syn_tms|cc-by-nc", re.I)
NAMES = "Mira Omar Hana Luis Anya Theo Jo Priya Rafael Ines Ezra Lin Bea Amara Luca Noor Sora Jules Asha Ben Tomoko Samir".split()
PLACES = "Riga Sendai Bristol Porto Lyon Taipei Bergen Kobe Seattle Durham Florence Nantes Accra Lima Quito Austin Kyoto Cork Ghent Pune".split()
ACTIVITIES = [
    "ceramics",
    "photography",
    "rowing",
    "knitting",
    "chess",
    "printmaking",
    "gardening",
    "improv",
    "cycling",
    "painting",
]
TIMES = [
    "Monday morning",
    "Tuesday evening",
    "Wednesday afternoon",
    "Thursday evening",
    "Saturday morning",
    "Sunday afternoon",
]
TOPICS = {
    "home city": PLACES,
    "main hobby": ACTIVITIES,
    "weekly lesson": TIMES,
    "job": ["baker", "librarian", "designer", "teacher", "florist", "editor", "carpenter"],
    "monthly arts budget": [f"${n}" for n in range(30, 160, 10)],
    "family doctor": ["Dr. " + n for n in "Patel Chen Souza Mori Flynn Lopez Park".split()],
    "note-taking tool": ["paper planner", "tablet", "voice recorder", "pocket notebook", "desktop app"],
}
COUNTS = [
    ("books", "finished", "reading challenge"),
    ("miles", "walked", "walking club"),
    ("hours", "volunteered", "shelter"),
    ("dollars", "spent", "studio renovation"),
    ("items", "packed", "food drive"),
    ("visits", "made", "museum pass"),
]
KINDS = ("sum", "duration", "update", "aggregate", "preference")


def solve(kind, facts, unit):
    """Facts are (date, memory ID, attribute, value), independent of retrieval order."""
    ordered = sorted(facts)
    values = [v for _, _, _, v in ordered]
    if kind == "sum":
        return f"{sum(values)} {unit}"
    if kind == "duration":
        start, end = ordered[0][0], ordered[-1][0]
        days = (end - start).days
        if unit == "weeks":
            assert days % 7 == 0
            return f"{days // 7} weeks"
        if unit == "months":
            assert end.day == start.day
            return f"{12 * (end.year - start.year) + end.month - start.month} months"
        if unit == "order":
            return ", then ".join(values)
        return f"{days} days"
    if kind == "update":
        return " → ".join(values)
    if kind == "preference":
        dish = {
            "vegan": "lentil salad",
            "vegetarian": "spinach omelet",
            "gluten-free": "rice bowl",
            "dairy-free": "bean burrito",
            "nut-free": "tomato soup",
        }[values[0]]
        return f"Try a {values[1]} with {values[0]} {dish} {values[2]}."
    return ", ".join(f"{key}: {value}" for _, _, key, value in ordered)


def personal_rows():
    rng = random.Random(SEED)
    pick = rng.choice
    for i in range(3000):
        kind = KINDS[i % 5]
        name, other = rng.sample(NAMES, 2)
        city, away = rng.sample(PLACES, 2)
        activity = pick(ACTIVITIES)
        n = rng.randint(2, 4)
        unit = ""
        companion = next(
            person for person in NAMES[NAMES.index(name) + 1 :] + NAMES if person not in (name, other)
        )
        if kind == "sum":
            unit, verb, goal = pick(COUNTS)
            topic = f"my {city} {goal}"
            q = pick(
                [
                    f"For {topic}, how many {unit} have I {verb} altogether?",
                    f"Add up the {unit} I logged for {topic}.",
                    f"What's my running total in {unit} for {topic}?",
                ]
            )
            entries = [(unit, rng.randint(2, 8 if unit != "dollars" else 85)) for _ in range(n)]
            texts = [
                pick(
                    [
                        f"I {verb} {v} more {unit} for {topic} today.",
                        f"Please log another {v} {unit} for {topic}.",
                        f"Today's entry for {topic} is {v} {unit}.",
                    ]
                )
                for _, v in entries
            ]
            noise = [f"I logged {v} {unit} for my {away} {goal}." for v in rng.sample(range(2, 9), 3)]
        elif kind == "duration":
            unit = pick(["days", "weeks", "months", "order"])
            n = n if unit == "order" else 2
            events = rng.sample(
                [
                    "orientation",
                    "first workshop",
                    "open house",
                    "fundraiser",
                    "picnic",
                    "exhibition",
                    "awards night",
                ],
                n,
            )
            topic = f"{city} {activity} club"
            if unit == "order":
                q = f"Put these {topic} events in order from earliest to latest: {', '.join(sorted(events))}."
            else:
                a, b = rng.sample(events, 2)
                q = pick(
                    [
                        f"How many {unit} apart were the {topic} {a} and {b}?",
                        f"For the {topic}, what was the gap in {unit} between the {a} and the {b}?",
                    ]
                )
            entries = [("event", e) for e in events]
            texts = [
                pick([f"I went to the {topic} {e} today.", f"Just back from the {e} at the {topic}!"])
                for e in events
            ]
            noise = [f"The {away} {activity} club held its {e} today." for e in events]
        elif kind == "update":
            topic = pick(list(TOPICS))
            entries = [(topic, v) for v in rng.sample(TOPICS[topic], n)]
            q = pick(
                [
                    f"Trace the changes in my {topic}, from the original to the current one.",
                    f"What was my {topic} at each stage, oldest first?",
                    f"List every version of my {topic} in date order, including the latest.",
                ]
            )
            texts = [
                (f"My {topic} is now {v}." if j % 2 else f"Please change my {topic} to {v}.")
                if j
                else f"Can you remember my {topic}? It's {v}."
                for j, (_, v) in enumerate(entries)
            ]
            noise = [
                f"{friend} just told me their {topic} is {pick(TOPICS[topic])}."
                for friend in rng.sample(NAMES, 3)
            ]
        elif kind == "aggregate":
            topic, alt, fields = pick(
                [
                    (
                        f"{name}'s trip",
                        f"{other}'s trip",
                        {
                            "destination": city,
                            "travel companion": companion,
                            "transport": pick(["train", "coach", "plane"]),
                            "lodging": pick(["hostel", "cabin", "hotel"]),
                        },
                    ),
                    (
                        f"my {activity} class",
                        f"{other}'s {activity} class",
                        {
                            "teacher": name,
                            "time": pick(TIMES),
                            "city": city,
                            "fee": f"${rng.randint(12, 98)}",
                        },
                    ),
                    (
                        f"{name}'s soup recipe",
                        f"{other}'s soup recipe",
                        {
                            "base": pick(["lentils", "squash", "potatoes"]),
                            "herb": pick(["sage", "thyme", "dill"]),
                            "garnish": pick(["croutons", "seeds", "parsley"]),
                            "cooking time": f"{rng.randint(20, 60)} minutes",
                        },
                    ),
                    (
                        f"the {city} mural project",
                        f"the {away} mural project",
                        {
                            "lead": name,
                            "theme": pick(["rivers", "birds", "wildflowers"]),
                            "site": pick(["library", "station", "park"]),
                            "painting day": pick(TIMES),
                        },
                    ),
                ]
            )
            entries = rng.sample(list(fields.items()), n)
            keys = ", ".join(sorted(k for k, _ in entries))
            q = pick(
                [
                    f"Remind me of the following details for {topic}: {keys}.",
                    f"For {topic}, what did I say about the {keys}?",
                ]
            )
            texts = [
                pick(
                    [f"For {topic}, the {k} is {v}.", f"One detail about {topic} I want to save: {k} is {v}."]
                )
                for k, v in entries
            ]
            noise = [f"I need to ask about the {k} for {alt}." for k in list(fields)[:3]]
        else:
            food = pick(["vegan", "vegetarian", "gluten-free", "dairy-free", "nut-free"])
            style = pick(["casual", "quiet", "outdoor", "family-friendly", "relaxed"])
            meal = pick(["breakfast", "lunch", "dinner", "brunch"])
            limit = rng.randrange(15, 65, 5)
            minutes = pick([30, 45, 60, 90])
            topic = f"{meal} in {city}"
            entries = [
                ("diet", food),
                ("setting", f"{style} {meal}"),
                ("limits", f"under ${limit} within {minutes} minutes"),
            ]
            texts = [
                f"For {topic}, I need {food} food.",
                f"I'd like a {style} place for {topic}.",
                f"For {topic} I've got {minutes} minutes at most and want to spend less than ${limit}.",
            ]
            q = pick(
                [
                    f"Suggest a plan for my {topic} that fits my diet, setting, time and spending limits.",
                    f"What kind of {topic} would suit me? Include my food and atmosphere preferences and both limits.",
                ]
            )
            noise = [
                f"For {meal} in {away}, I prefer {pick(['a terrace', 'table service', 'a booth'])}.",
                f"{other} can spend ${limit + 10} on {topic}.",
                f"{name} has {minutes + 15} minutes for {topic}.",
            ]
        n = len(entries)
        start = date(rng.randint(2019, 2024), rng.randint(1, 12), rng.randint(1, 26))
        dates = [start + timedelta(days=t) for t in sorted(rng.sample(range(1, 130), n))]
        if unit == "weeks":
            dates = [start, start + timedelta(weeks=rng.randint(2, 20))]
        if unit == "months":
            year, month = divmod(start.month - 1 + rng.randint(2, 15), 12)
            dates = [start, start.replace(year=start.year + year, month=month + 1)]
        distractors = rng.sample(noise, rng.randint(1, min(len(noise), 6 - n)))
        if kind == "update":
            q = f"Starting with my {dates[0]} note, " + q[0].lower() + q[1:]
        dates += [
            start + timedelta(days=t)
            for t in rng.sample(
                [t for t in range(150) if start + timedelta(days=t) not in dates], len(distractors)
            )
        ]
        ids = rng.sample(range(2000000 + i * 10, 2000010 + i * 10), len(dates))
        facts = [(dates[j], ids[j], k, v) for j, (k, v) in enumerate(entries)]
        answer = " ".join(f"[mem:{mid}]" for mid in ids[:n]) + " " + solve(kind, facts, unit)
        replies = (
            "I'll make a note of that.",
            "Got it, thanks.",
            "I'll remember that detail.",
            "Thanks for the update.",
            "Okay, I've noted it.",
        )
        docs = [
            (
                mid,
                "conversation",
                f"{day} User: {body}\nAssistant: {replies[mid % len(replies)]}",
                (day - date(1970, 1, 1)).days * conflict._DAY_NS,
            )
            for mid, day, body in zip(ids, dates, texts + distractors, strict=True)
        ]
        rng.shuffle(docs)
        row = dict(
            source="personal_" + kind, question=q, answer=answer, doc_txt=conflict._format_mem_result(docs)
        )
        yield row
        if kind == "aggregate" and i // 5 % 15 == 0:
            missing = ids[n - 1]
            paired = [
                (
                    mid,
                    label,
                    body
                    if mid != missing
                    else f"{body[:10]} User: I still need to confirm the {entries[-1][0]} for {topic}.\nAssistant: Let me know when you hear back.",
                    ts,
                )
                for mid, label, body, ts in docs
            ]
            yield dict(
                row,
                source="personal_missing",
                answer=ABSTAIN_ANSWER,
                doc_txt=conflict._format_mem_result(paired),
            )


def complete_diff(patch):
    hunks = re.split(r"^@@ -\d+(?:,(\d+))? \+\d+(?:,(\d+))? @@[^\n]*\n", patch, flags=re.M)
    if len(hunks) < 4 or patch.count("diff --git") != 1:
        return False
    for j in range(1, len(hunks), 3):
        old, new, body = hunks[j : j + 3]
        lines = body.splitlines()
        if sum(line.startswith((" ", "-")) or not line for line in lines) != int(old or 1) or sum(
            line.startswith((" ", "+")) or not line for line in lines
        ) != int(new or 1):
            return False
    return True


def words(s):
    return set(re.findall(r"[a-z][a-z0-9_]{3,}", s.lower())) - set(
        "that this from with have been when then code issue following test tests import return true false file should would could please repository python pandas description your about using there they their some what like want need help".split()
    )


def mismatch(q, body):
    if "diff --git" in body:
        issue = re.split(r"<(?:issue|pr)_description>|ISSUE:", q)[-1]
        if re.search(r"^\+\+\+ b/(?:.*/)?(?:install|setup)\.sh$", body, re.M) and not re.search(
            r"install\.sh|setup\.sh", issue, re.I
        ):
            return True
        changes = "\n".join(re.findall(r"^[+-](?![+-]).+", body, re.M))
        return not words(issue).intersection(words(changes))
    return not words(q).intersection(words(body))


def diagnostics(q, doc, a):
    flags = set()
    ids = CITE.findall(a)
    blocks = re.findall(r"^\[mem:(\d+)[^\]]*\]\n(.*?)(?=\n(?:\[/?mem:|</mem_result>)|\Z)", doc, re.M | re.S)
    cited = {k: b.strip() for k, b in blocks if k in ids}
    if not blocks:
        flags.add("empty_memory")
    if not doc or doc.count("<mem_result") != doc.count("</mem_result>"):
        flags.add("missing_or_broken_envelope")
    if (
        not blocks
        or doc.count("<mem_result") != doc.count("</mem_result>")
        or len(BLOCK.findall(doc)) != len(blocks)
        or doc.count("[/mem:") != len(blocks)
    ):
        flags.add("invalid_or_unclosed_memory")
    if set(ids) - cited.keys() or a.count("[mem:") != len(ids):
        flags.add("broken_citation")
    issue = q.partition("\n")[2].split("\nRetrieve relevant")[0]
    if len(issue) == 1000 or len(q) == 2000 or q.count("```") % 2 or q.endswith(("...", "…")):
        flags.add("question_cut")
    for mid, raw in blocks:
        b = raw.strip()
        if (
            len(b) in range(315, 321)
            or len(b) in range(355, 361)
            or any(limit - 10 <= len(b) <= limit for limit in (900, 1000, 1100))
            or ("Context: [" in b and not b.endswith("]"))
            or b.endswith(("...", "…"))
            or (b.startswith("diff --git") and not complete_diff(b))
        ):
            flags.add("memory_cut")
            if mid in ids:
                flags.add("cited_memory_cut")
    if (
        a.count("```") % 2
        or a.endswith(("...", "…", ":", ","))
        or any(
            len(b) >= 1190 or (b.startswith("diff --git") and not complete_diff(b))
            for b in re.findall(r"```(?:diff)?\n(.*?)\n```", a, re.S)
        )
    ):
        flags.add("answer_cut")
    if cited and mismatch(q, "\n".join(cited.values())):
        flags.add("weak_alignment")
    return flags, cited


def clean_source(rows, extract, is_abstain):
    seen, retained = set(), set()
    counts, removals, domains, kept = Counter(), Counter(), Counter(), []
    examples = []
    for i, r in enumerate(rows, 1):
        domain = r["domain"]
        domains[domain] += 1
        content = tuple((m["role"], m["content"]) for m in r["messages"])
        duplicate = content in seen
        seen.add(content)
        ex = extract(r)
        if not ex:
            removals["not_parseable"] += 1
            continue
        q, doc, a = (ex[k] for k in ("question", "doc_txt", "answer"))
        flags, cited = diagnostics(q, doc, a)
        if len(set(CITE.findall(a))) > 1:
            counts["multi_cite"] += 1
        if is_abstain(ex):
            counts["abstain"] += 1
        if not CITE.search(a):
            counts["uncited"] += 1
        if (
            domain == "swe_resolution"
            and "install.sh" in a
            and "warning" in q.lower()
            and "pandas" in q.lower()
        ):
            counts["pandas_warning_install"] += 1
            if len(examples) < 3:
                examples.append(dict(line=i, id=r["id"], citation=CITE.findall(a), flags=sorted(flags)))
        counts.update(flags)
        if domain in ("swe_resolution", "git_evolution") and "weak_alignment" in flags:
            counts["software_weak_alignment"] += 1
        if domain == "swe_resolution" and "install.sh" in a and "weak_alignment" in flags:
            counts["install_script_mismatch"] += 1
        if flags.intersection(
            {"question_cut", "memory_cut", "answer_cut", "invalid_or_unclosed_memory", "broken_citation"}
        ):
            counts["cut_or_malformed_union"] += 1
        if duplicate:
            removals["duplicate"] += 1
            continue
        if domain not in ("swe_resolution", "git_evolution", "personamem_dev"):
            removals["outside_verified_sources"] += 1
            continue
        if len(cited) != 1 or "broken_citation" in flags or BANNED.search(str(r)):
            removals["invalid_or_excluded"] += 1
            continue
        mid, b = next(iter(cited.items()))
        if "weak_alignment" in flags:
            removals["weak_alignment"] += 1
            continue
        if "cited_memory_cut" in flags or "answer_cut" in flags:
            removals["cut_evidence_or_target"] += 1
            continue
        if domain == "swe_resolution":
            # All archived issue prompts hit the 1000-character cap. Reuse only complete,
            # aligned one-file patches, with an extractive question about changed lines.
            path = re.search(r"^\+\+\+ b/(\S+)$", b, re.M)
            changes = re.findall(r"^\+(?!\+)(.*\S.*)$", b, re.M)
            if not path or not changes or not complete_diff(b) or re.search(r"install\.sh|setup\.sh", b):
                removals["unsupported_patch"] += 1
                continue
            q = f"Which nonblank lines were added to `{path[1]}` in this patch? Quote them in order."
            a = f"[mem:{mid}]\n```\n" + "\n".join(changes) + "\n```"
        elif domain == "git_evolution":
            if "Cargo.toml" not in q or "Cargo.toml" not in doc:
                removals["unsupported_git"] += 1
                continue
            cfg = tomllib.loads(b)
            version = cfg.get("package", cfg.get("workspace", {}).get("package", {})).get("version")
            if not isinstance(version, str):
                removals["unsupported_git"] += 1
                continue
            q = "Which version is declared in this Cargo.toml revision?"
            a = f"[mem:{mid}] {version}"
        else:
            # Only complete, non-sensitive, preference-grounded histories.
            pref, _, history = b.partition("\nContext: ")
            if (
                "question_cut" in flags
                or not a.startswith("Grounded in")
                or not history.endswith("]")
                or not words(pref).intersection(words(a))
                or not words(q).intersection(words(a))
                or re.search(r"\d{3}-\d\d-\d{4}|password|api.key|account number|passport|ssn", str(r), re.I)
            ):
                removals["unsupported_personal"] += 1
                continue
            try:
                json.loads(history)
            except ValueError:
                removals["invalid_history"] += 1
                continue
        if (q, b, a.split("]", 1)[-1]) in retained:
            removals["duplicate_rebuilt"] += 1
            continue
        retained.add((q, b, a.split("]", 1)[-1]))
        header = re.search(rf"^\[mem:{mid}[^\]]*\]", doc, re.M)[0]
        kept.append(
            dict(
                question=q,
                answer=a,
                doc_txt=f"<mem_result>\n{header}\n{b}\n[/mem:{mid}]\n</mem_result>",
                source=domain,
                id=r["id"],
            )
        )
    return kept, dict(
        rows=sum(domains.values()),
        domains=domains,
        software=domains["swe_resolution"] + domains["git_evolution"],
        overlapping_flags=counts,
        exclusive_removals=removals,
        removed_examples=examples,
        rebuilt=Counter(x["source"] for x in kept),
    )


def verify_conflicts(rows, old):
    changes = []
    for line, (row, prev) in enumerate(zip(rows, old, strict=True), 1):
        assert row["question"] == prev["question"]

        def parse(r):
            return {
                mid: (int(re.search(r'valid_from_ts="(\d+)"', h)[1]), b)
                for mid, h, b in BLOCK.findall(r["doc_txt"])
            }

        docs, prior = parse(row), parse(prev)
        assert docs.keys() == prior.keys() and len({ts for ts, _ in docs.values()}) == len(docs)
        for mid, (ts, b) in docs.items():
            day = date(1970, 1, 1) + timedelta(days=ts // conflict._DAY_NS)
            assert str(day) in b
        if row["source"] == "multidoc_override_distractor":
            approved = [mid for mid, (_, body) in docs.items() if body.startswith("Approved override")]
            assert CITE.findall(row["answer"]) == approved and len(approved) == 1
            assert docs[approved[0]][1].endswith(" to " + row["answer"].split("] ", 1)[1] + ".")
            continue
        winner = (min if row["question"].startswith("On what") else max)(docs, key=lambda k: docs[k][0])
        target = row["answer"].split("] ", 1)[1]
        assert CITE.findall(row["answer"]) == [winner] and target in docs[winner][1]
        if row["source"] == "multidoc_conflict_latest":
            assert target == re.search(r" to (.*?)(?: \(|\.$)", docs[winner][1])[1]
        tied = len({ts for ts, _ in prior.values()}) != len(prior)
        old_mid = CITE.findall(prev["answer"])[0]
        stale = not row["question"].startswith("On what") and prior[old_mid][0] < max(
            ts for ts, _ in prior.values()
        )
        if tied or row["answer"] != prev["answer"]:
            changes.append(
                dict(
                    line=line,
                    source=row["source"],
                    tie=tied,
                    stale=stale,
                    old=prev["answer"],
                    new=row["answer"],
                    old_dates={k: re.search(r"\d{4}-\d\d-\d\d", b)[0] for k, (_, b) in prior.items()},
                    dates={k: re.search(r"\d{4}-\d\d-\d\d", b)[0] for k, (_, b) in docs.items()},
                )
            )
    return changes


def normalized(s):
    return " ".join(re.findall(r"\w+", s.casefold()))


def grams(s):
    tokens = normalized(s).split()
    for j in range(len(tokens) - 7):
        yield tuple(tokens[j : j + 8])


def audit(rows, eval_rows, expected):
    index = defaultdict(set)
    questions, pairs = defaultdict(set), defaultdict(set)
    for j, row in enumerate(rows):
        q, a = row["question"], CITE.sub("", row["answer"])
        questions[normalized(q)].add(j)
        pairs[normalized(q), normalized(a)].add(j)
        for field in [q + " " + a, *[b for _, _, b in BLOCK.findall(row["doc_txt"])]]:
            for g in grams(field):
                index[g].add(j)
    exact, qa, overlap = set(), set(), set()
    count = 0
    for count, r in enumerate(eval_rows, 1):
        q = r.get("question") or r.get("query")
        a = r.get("answer", r.get("expected_answer"))
        if not q or a is None:
            raise ValueError(list(r))
        exact.update(questions.get(normalized(q), ()))
        for answer in a if isinstance(a, list) else [a]:
            qa.update(pairs.get((normalized(q), normalized(str(answer))), ()))
        evidence = [turn["content"] for session in r.get("haystack_sessions", []) for turn in session]
        evidence.extend(hit["content"] for hit in r.get("hits", []))
        for field in [q + " " + str(a), *evidence]:
            for g in grams(field):
                overlap.update(index.get(g, ()))
    if count != expected:
        raise ValueError(count)
    return dict(
        eval_rows=count, exact_question=len(exact), question_answer=len(qa), eight_gram=len(overlap)
    ), exact | qa | overlap


def posthoc(rows):
    reports, bad = {}, set()
    for path, n in [
        (ROOT / "manifests/longmemeval_s_cleaned.json", 500),
        (DATA / "locked_120_rust_tiered_v1.jsonl", 120),
    ]:
        with path.open() as f:
            if n == 500:
                refs = json.load(f)
            else:
                with (DATA / "locked_120_chat.jsonl").open() as labels:
                    lookup = {r["query_id"]: r for r in map(json.loads, labels)}
                refs = []
                for row in map(json.loads, f):
                    label = lookup.pop(row["query_id"])
                    assert label["domain"] == row["domain"]
                    refs.append(dict(row, question=label["query_text"], answer=label["expected_answer"]))
                assert not lookup
            reports[path.name], hits = audit(rows, refs, n)
        bad.update(hits)
    return reports, bad


def dry_run(path, trainer, tok, n):
    examples = trainer.build_mongrel_kv_sft_examples([path], cf_mix_ratio=0)
    skips = Counter()
    max_d = max_q = 0
    for ex in examples:
        q, a = ex["question"], ex["answer"]
        packed = trainer._pack_doc_txt_safely(
            tok, ex["doc_txt"], 2048, answer=a, question=q, use_eval_packer=True
        )
        if not packed or not trainer._all_cited_ids_retained(packed, a):
            skips["missing_evidence"] += 1
            continue
        d, question = trainer.build_paired_chat_token_ids(tok, packed, q)
        answer = tok(a, add_special_tokens=False).input_ids
        qa = len(question) + len(answer) + 1
        max_d, max_q = max(max_d, len(d)), max(max_q, qa)
        if not d or not answer or len(d) > 2048 or len(question) + 17 > 1024 or qa > 1024:
            skips["budget_or_empty"] += 1
    if len(examples) != n or skips:
        raise ValueError((path, len(examples), n, skips))
    return dict(loaded=n, skips=0, skip_rate=0, max_document_tokens=max_d, max_qa_tokens=max_q)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def summary(rows):
    sources = Counter(r["source"] for r in rows)
    n = len(rows)
    software = sources["git_evolution"] + sources["swe_resolution"]
    abstain = sum(r["answer"] == ABSTAIN_ANSWER for r in rows)
    return dict(
        rows=n,
        exact_duplicates=n - len({(r["question"], r["doc_txt"], r["answer"]) for r in rows}),
        sources=sources,
        multi_cite=sum(len(set(CITE.findall(r["answer"]))) > 1 for r in rows),
        software=software,
        software_share=software / n,
        abstain=abstain,
        abstain_share=abstain / n,
    )


def main():
    if not __debug__:
        raise RuntimeError("Run without -O so dataset integrity assertions are enabled")
    import train_approach2_mongrel_kv_lora as trainer
    from transformers import AutoTokenizer

    original = DATA / "v43_fixed/p4_approach1_sft_v4_docs_train.jsonl.gz"
    prior = DATA / "multidoc_conflict_sft.jsonl"
    clean, before = clean_source(
        trainer.iter_jsonl(original), trainer._extract_from_sft_row, trainer._is_abstention_example
    )
    before["software_share"] = before["software"] / before["rows"]
    before["abstain_share"] = before["overlapping_flags"]["abstain"] / before["rows"]
    for name in ("broken_citation", "missing_or_broken_envelope"):
        before["overlapping_flags"].setdefault(name, 0)
    personal = list(personal_rows())
    fixed = conflict.generate_multidoc_conflict_rows(mirrored_stability_ratio=0)
    changes = verify_conflicts(fixed, trainer.iter_jsonl(prior))
    candidates = clean + personal + fixed
    initial, bad = posthoc(candidates)
    if any(j >= len(clean) for j in bad):
        raise ValueError("Synthetic overlap")
    main_rows = [r for j, r in enumerate(clean + personal) if j not in bad]
    random.Random(SEED).shuffle(main_rows)
    report, remaining = posthoc(main_rows + fixed)
    if remaining:
        raise ValueError("Residual overlap")
    manifest = dict(
        seed=SEED,
        audit_scope="Casefolded word 8-grams over question + answer and each evidence body vs evaluation question + answer, all haystack turns and retrieved hits. Locked labels joined by query_id from locked_120_chat.jsonl.",
        diagnostics="Overlapping indicators use upstream length caps, incomplete diff hunks, context and protocol boundaries, and lexical overlap with changed lines or evidence. Unclosed legacy blocks may be accepted by the original loader. Rebuilt rows use complete cited units only.",
        before=before,
        after=summary(main_rows),
        personal=summary(personal),
        conflict=dict(
            rows=len(fixed),
            latest=sum(r["source"] == "multidoc_conflict_latest" for r in fixed),
            latest_stale_before=sum(
                c["stale"] and c["source"] == "multidoc_conflict_latest" for c in changes
            ),
            latest_ties_before=sum(c["tie"] and c["source"] == "multidoc_conflict_latest" for c in changes),
            ties_after=0,
            stale_after=0,
            changes=changes,
        ),
        audit_candidates=initial,
        audit_removed=Counter(candidates[j]["source"] for j in bad),
        audit_final=report,
        trainer={},
        sha256={},
        inputs={p.name: sha(p) for p in (original, prior)},
        provenance={
            "swe_resolution": "Extracts from commercial training pool in data_scripts/build_p2_approach1_sft.py (nebius/SWE-agent-trajectories and nvidia/SWE-Hero-openhands-trajectories CC-BY-4.0, SWE-bench/SWE-smith-trajectories MIT)",
            "personamem_dev": "bowen-upenn/PersonaMem-v2 CC-BY-4.0",
            "git_evolution": "visorcraft/MongrelDB MIT/Apache-2.0",
            "personal_and_conflict": "Original deterministic synthetic scenarios",
        },
    )
    assert before["rows"] == sum(before["exclusive_removals"].values()) + len(clean)
    assert manifest["after"]["software_share"] <= 0.35 and manifest["after"]["abstain_share"] <= 0.015
    tokenizer = ROOT / "adapters/b7_assertive_ckpt5"
    tok = AutoTokenizer.from_pretrained(tokenizer, local_files_only=True)
    manifest["tokenizer"] = dict(path=str(tokenizer), sha256=sha(tokenizer / "tokenizer.json"))
    OUT.mkdir(exist_ok=True)
    for name, rows in [(MAIN, main_rows), (PERSONAL, personal), (CONFLICT, fixed)]:
        path = OUT / name
        seen = set()
        for row in rows:
            ids = [k for k, _, _ in BLOCK.findall(row["doc_txt"])]
            cites = CITE.findall(row["answer"])
            assert ids and len(set(ids)) == len(ids) and set(cites) <= set(ids)
            assert cites or row["answer"] == ABSTAIN_ANSWER
            assert not BANNED.search(str(row))
            key = (row["question"], row["doc_txt"], row["answer"])
            assert key not in seen
            seen.add(key)
        blob = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows).encode()
        path.write_bytes(gzip.compress(blob, mtime=0) if name.endswith(".gz") else blob)
        manifest["trainer"][name] = dry_run(path, trainer, tok, len(rows))
        manifest["sha256"][name] = sha(path)
    (OUT / "v44_clean_manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print(manifest["after"], manifest["trainer"])


if __name__ == "__main__":
    main()
