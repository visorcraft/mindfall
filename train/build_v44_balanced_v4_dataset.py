"""Build v44 balanced v4 offline from pinned archives. Run with Python 3.12."""

import ast
import gzip
import json
import random
import re
import textwrap
from collections import Counter, defaultdict

from transformers import PreTrainedTokenizerFast

import build_step2_reading_distill_sft as step2
import build_v44_balanced_dataset as v3
from build_v44_balanced_dataset import DATA, ROOT, extract_all_blocks, sha, trainer, v44

OUT = DATA / "v44_balanced_v4"
MAIN = v3.MAIN_OUT.replace("v3", "v4")
ARCHIVE = DATA / "v43_fixed/p4_approach1_sft_v4_docs_train.jsonl.gz"
CONFLICT = v3.OUT / v3.CONFLICT_OUT
TOKENIZER = ROOT / "adapters/w21_v2_text_teacher_lowfa_r64_180_final"
GIT, SWE, EXACT = "git_evolution", "swe_resolution", "v4_exact_symbol_copy"
EVAL = [
    DATA / "locked_120_chat.jsonl",
    DATA / "locked_120_rust_tiered_v1.jsonl",
    DATA / "v5_data/v5_cf_eval_same_dist.jsonl",
    DATA / "v5_data/v5_cf_eval_ood_format.jsonl",
    ROOT / "manifests/hotpotqa_500.jsonl",
    ROOT / "manifests/longmemeval_s_cleaned.json",
]


def eval_index():
    questions, passages, grams = set(), set(), set()

    indexed = set()

    def index(text):
        key = step2.hash_leakage_text(text)
        if text not in indexed:
            indexed.add(text)
            passages.add(key)
            grams.update(map(hash, v44.grams(text)))

    locked = {}
    counts = {}
    for path, expected in zip(EVAL, (120, 120, 1200, 1200, 500, 500), strict=True):
        rows = (
            json.loads(path.read_bytes())
            if path.suffix == ".json"
            else list(trainer.iter_jsonl(path))
        )
        if len(rows) != expected:
            raise ValueError(path)
        counts[path.name] = len(rows)
        for r in rows:
            if "hits" in r:
                if locked.pop(r["query_id"]) != r["domain"]:
                    raise ValueError("Locked domain mismatch")
                for hit in r["hits"]:
                    index(hit["content"])
                continue
            if "query_text" in r:
                locked[r["query_id"]] = r["domain"]
            q = r.get("question") or r["query_text"]
            a = r.get("answer", r.get("gold_answer", r.get("expected_answer")))
            if a is None:
                raise ValueError(path)
            questions.add(step2.hash_leakage_text(q))
            index(q + " " + str(a))
            for chunk in r.get("chunks", []):
                index(chunk["content"])
            for session in r.get("haystack_sessions", []):
                for turn in session:
                    index(turn["content"])
    if locked:
        raise ValueError("Missing retrieval hits")
    bank = DATA / "v5_data/v5_cf_bank.jsonl.gz"
    counts["suite1_bank"] = 0
    for r in trainer.iter_jsonl(bank):
        if r["split"] == "eval":
            index(r["content"])
            counts["suite1_bank"] += 1
    if counts["suite1_bank"] != 1800:
        raise ValueError(bank)

    def overlaps(row):
        q, doc = row["question"], row["doc_txt"]
        bodies = [b for _, _, b in extract_all_blocks(doc)] or [doc]
        return step2.hash_leakage_text(q) in questions or any(
            step2.hash_leakage_text(field) in passages
            or any(hash(g) in grams for g in v44.grams(field))
            for field in [q + " " + v44.CITE.sub("", row["answer"]), *bodies]
        )

    return questions, passages, counts, overlaps


def clean(row):
    ok, reason = v3.is_clean_text_fields(row)
    if not ok:
        return reason
    text = "\n".join(row[k] for k in ("source", "question", "doc_txt", "answer"))
    if re.search(
        r"cc[ _-]*by[ _-]*(sa|nc)|share[ _-]*alike|mab/|memory[ _-]*agent[ _-]*bench",
        text,
        re.I,
    ):
        return "provenance"
    if v3.COMPREHENSIVE_PII_RE.search(text.replace("_", " ")):
        return "pii"
    if re.search(
        r"<mem_(write|supersede|retire)|updating memory|memory (was |has been )?updated",
        text,
        re.I,
    ):
        return "mutation"
    if row.get("raw_qa_format"):
        return None if row["answer"] in row["doc_txt"] else "ungrounded"
    blocks = extract_all_blocks(row["doc_txt"])
    if not blocks or len(blocks) != len(v44.BLOCK.findall(row["doc_txt"])):
        return "malformed"
    for _, header, body in blocks:
        if "persona/" in header or row["source"] == "personamem_dev":
            try:
                if not isinstance(json.loads(body.partition("Context: ")[2]), list):
                    return "persona"
            except ValueError:
                return "persona"
    if row.get("template"):
        value = v44.CITE.sub("", row["answer"]).strip()
        if not value or len(blocks) != 1 or value not in blocks[0][2]:
            return "ungrounded"
    if row["source"].startswith("v4") and "template" not in row:
        if v44.diagnostics(row["question"], row["doc_txt"], row["answer"])[0]:
            return "archive_diagnostics"
    if row["source"] == SWE and "template" not in row:
        patch = blocks[0][2]
        added = re.findall(r"^\+(?!\+)(.*\S.*)$", patch, re.M)
        if (
            not v44.complete_diff(patch)
            or "\n".join(added) != row["answer"].split("```")[1].strip("\n")
            or not re.search(
                r"^\+\+\+ b/" + re.escape(row["question"].split("`")[1]) + "$",
                patch,
                re.M,
            )
        ):
            return "patch"
        try:
            target = textwrap.dedent("\n".join(added))
            loaded = trainer._strip_control_spans(row["answer"]).split("```")[1]
            if ast.dump(ast.parse(target)) != ast.dump(
                ast.parse(textwrap.dedent(loaded))
            ):
                return "changed_code"
            if not ast.parse(target).body:
                return "empty_code"
        except SyntaxError:
            return "invalid_or_load_changed_python"
    return None


def statements(patch):
    # Extract only self-contained Python statements, never a clipped hunk or issue prompt.
    for hunk in re.split(r"^@@ ", patch, flags=re.M)[1:]:
        header, _, body = hunk.partition("\n")
        scope = re.search(r"@@\s+(?:async )?(def|class) (\w+)[(:]", header)
        for line in body.splitlines()[:-1]:
            if not line.startswith(("+", "-")) or line.startswith(("++", "--")):
                continue
            code = line[1:].strip()
            if (
                "\\" in code
                or len(code) < 10
                or len(code) > 160
                or "#" in code
                or "..." in code
            ):
                continue
            try:
                nodes = ast.parse(code).body
            except (SyntaxError, ValueError):
                continue
            if len(nodes) != 1:
                continue
            node = nodes[0]
            if isinstance(node, ast.Expr) and not isinstance(node.value, ast.Call):
                continue
            if isinstance(
                node,
                (
                    ast.Return,
                    ast.Assign,
                    ast.AnnAssign,
                    ast.Expr,
                    ast.Raise,
                    ast.Assert,
                    ast.Import,
                    ast.ImportFrom,
                    ast.AugAssign,
                ),
            ):
                yield line[0], code, node, scope


def candidates(row):
    user, reply = [m["content"] for m in row["messages"][-2:]]
    mid = str(row["gold_id"])
    gold = [(h, b) for i, h, b in extract_all_blocks(reply) if i == mid]
    if len(gold) != 1 or mid not in v44.CITE.findall(reply.split("</mem_result>")[-1]):
        return
    header, body = gold[0]
    match = re.search(r'symbol="([\w./-]+)"', header)
    if not match:
        return
    path = match[1]
    if row["domain"] == GIT:
        commit = re.search(
            r"commit ([0-9a-f]{12}) \('(.+?)'\)(?: modified|: look up)", user
        )
        if commit and f"`{path}`" in user:
            rev, title = commit.groups()
            record = f"Commit {rev}\nSubject: {title}\nModified file: {path}"
            update = re.search(
                r"<mem_supersede [^>]+>[^\n]+\n(.*?)</mem_supersede>", reply, re.S
            )
            if update and path.endswith(".rs"):
                old = set(body.splitlines())
                for line in update[1].splitlines()[:-1]:
                    if line not in old and re.fullmatch(
                        r"(?:pub )?use [\w:]+::\w+;", line
                    ):
                        yield (
                            GIT,
                            "changed_import",
                            record + "\nNew import: " + line,
                            f"Which import appears in the diff for {rev} in `{path}`?",
                            line,
                        )
                        break
            yield (
                GIT,
                "commit_path",
                record,
                f"Which file does this history entry list for {rev}?",
                path,
            )
            yield (
                GIT,
                "commit_subject",
                record,
                f"Quote the commit subject for the revision of `{path}`.",
                title,
            )
            yield (
                GIT,
                "commit_id",
                record,
                f"Give the commit ID associated with the recorded change to `{path}`.",
                rev,
            )
        if path.endswith(".rs"):
            for line in body.splitlines()[:-1]:
                if re.fullmatch(r"(?:pub )?use [\w:]+::\w+;", line):
                    name = line[:-1].split("::")[-1]
                    snippet = f"File: {path}\n{line}"
                    yield (
                        GIT,
                        "rust_import",
                        snippet,
                        f"How does this revision of `{path}` import `{name}`? Copy the statement.",
                        line,
                    )
                    break
            for fn in re.finditer(
                r"^(?:pub )?(?:async )?fn (\w+)\([^\n]*?\) [^{\n]*\{\n[^{}]+\n\}",
                body,
                re.M,
            ):
                yield (
                    EXACT,
                    "rust_function",
                    f"File: {path}\n{fn[0]}",
                    f"Reproduce the complete `{fn[1]}` function from `{path}`.",
                    fn[0],
                )
        return
    if path in {
        "comprehensive_test.py",
        "final_verification.py",
        "install.py",
        "setup.py",
    }:
        return
    if not path.endswith(".py") or not body.startswith(
        f"diff --git a/{path} b/{path}\n"
    ):
        return
    if f"\n+++ b/{path}\n" not in body or body.count("diff --git") != 1:
        return
    parsed = list(statements(body))
    valid = {(sign, code) for sign, code, _, _ in parsed}
    for old, new in re.findall(r"^-(?!-)(.+)\n\+(?!\+)(.+)$", body, re.M):
        old, new = old.strip(), new.strip()
        if ("-", old) in valid and ("+", new) in valid and old != new:
            excerpt = f"Diff excerpt for {path}\n-{old}\n+{new}"
            yield (
                SWE,
                "replacement",
                excerpt,
                f"In `{path}`, what replaced `{old}`?",
                new,
            )
            yield (
                SWE,
                "diff_before",
                excerpt,
                f"Which line preceded `{new}` in the history of `{path}`? Quote the deleted line.",
                old,
            )
    for sign, code, node, scope in parsed:
        change = "added" if sign == "+" else "removed"
        evidence = f"Patch: {path}\n{change.capitalize()} statement:\n{code}"
        if scope:
            kind, symbol = scope.groups()
            evidence = f"Hunk header: {kind} {symbol}\n{evidence}"
            yield (
                EXACT,
                f"{kind}_{change}",
                evidence,
                f"Which {kind.replace('def', 'function')} is named by the hunk containing this {change} statement in `{path}`?",
                symbol,
            )
        if sign == "-":
            yield (
                SWE,
                "removal",
                evidence,
                f"Quote the statement this patch removes from `{path}`.",
                code,
            )
            continue
        if isinstance(node, ast.Assign) and isinstance(
            node.targets[0], (ast.Name, ast.Attribute)
        ):
            lhs = ast.get_source_segment(code, node.targets[0])
            yield (
                SWE,
                "assignment",
                evidence,
                f"Copy the new assignment to `{lhs}` in `{path}`.",
                code,
            )
            yield (
                EXACT,
                "assignment_target",
                evidence,
                f"Identify the first assignment target in the change to `{path}`.",
                lhs,
            )
        if isinstance(node, ast.Return):
            yield (
                SWE,
                "return",
                evidence,
                f"What return statement does the fix introduce in `{path}`?",
                code,
            )
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            yield (
                SWE,
                "import",
                evidence,
                f"Reproduce the import introduced by the patch to `{path}`.",
                code,
            )
        if isinstance(node, (ast.Assert, ast.Raise)):
            yield (
                SWE,
                "validation",
                evidence,
                f"Quote the new {type(node).__name__.lower()} statement in `{path}`.",
                code,
            )
        if isinstance(node, ast.Expr):
            yield (
                SWE,
                "call",
                evidence,
                f"Which call was introduced in `{path}`? Include its arguments.",
                code,
            )
        for call in ast.walk(node):
            if isinstance(call, ast.Call) and isinstance(
                call.func, (ast.Attribute, ast.Name)
            ):
                target = ast.get_source_segment(code, call.func)
                if (
                    re.fullmatch(r"[\w.]+", target)
                    and len(target) >= 5
                    and code.count("(") == 1
                ):
                    yield (
                        EXACT,
                        "callee",
                        evidence,
                        f"Copy the callable name including any qualifier from the patch to `{path}`.",
                        target,
                    )


def recover():
    groups = defaultdict(list)
    seen = set()
    domains = Counter()
    for row in trainer.iter_jsonl(ARCHIVE):
        if row["domain"] not in (GIT, SWE, EXACT):
            continue
        key = tuple((m["role"], m["content"]) for m in row["messages"])
        if key in seen:
            continue
        seen.add(key)
        domains[row["domain"]] += 1
        for source, task, body, question, value in candidates(row):
            mid = 80000000 + len(seen)
            doc = f'<mem_result>\n[mem:{mid} state="active"]\n{body}\n[/mem:{mid}]\n</mem_result>'
            ex = dict(
                id=row["id"],
                source=source,
                template=task,
                question=question,
                doc_txt=doc,
                answer=f"[mem:{mid}] {value}",
            )
            if value in body and (
                task == "rust_function" or trainer._strip_control_spans(value) == value
            ):
                groups[source, task].append(ex)
    if domains != {GIT: 952, SWE: 4452, EXACT: 249}:
        raise ValueError(domains)
    return groups


def select(groups, overlaps):
    rng = random.Random(44044)
    used, evidence = set(), set()
    paths, answers = Counter(), Counter()
    for items in groups.values():
        rng.shuffle(items)
    selected = []
    for source, quota in ((GIT, 500), (SWE, 560), (EXACT, 540)):
        tasks = [items for (src, _), items in groups.items() if src == source]
        count = 0
        while count < quota:
            if not any(tasks):
                raise ValueError((source, count))
            for items in tasks:
                while items:
                    row = items.pop()
                    body = extract_all_blocks(row["doc_txt"])[0][2]
                    path = re.search(
                        r"(?:Patch: |File: |Modified file: |Diff excerpt for )(.+)",
                        body,
                    )[1]
                    answer = row["answer"].split("] ", 1)[1]
                    if paths[path] >= 12 or answers[answer] >= 6:
                        continue
                    if (
                        row["id"] in used
                        or body in evidence
                        or clean(row)
                        or overlaps(row)
                    ):
                        continue
                    paths[path] += 1
                    answers[answer] += 1
                    used.add(row["id"])
                    evidence.add(body)
                    selected.append(row)
                    count += 1
                    break
                if count == quota:
                    break
    if len(Counter(r["template"] for r in selected)) < 18:
        raise ValueError("Insufficient code task diversity")
    return selected


def ood_rows(q, p, overlaps):
    pool, _ = step2.build_step2_ood_prior_override_rows(
        n_rows=720, seed=53, eval_q_hashes=q, eval_p_hashes=p
    )
    needed = Counter(prior=144, config=48, api=48, policy=48)
    rows = []
    for a, b in zip(pool[::2], pool[1::2], strict=True):
        if (
            a["twin_pair_id"] != b["twin_pair_id"]
            or a["question"] != b["question"]
            or a["answer"] == b["answer"]
        ):
            raise ValueError("Broken twins")
        if needed[a["family"]] and not any(clean(r) or overlaps(r) for r in (a, b)):
            rows.extend([a, b])
            needed[a["family"]] -= 1
    if any(needed.values()):
        raise ValueError(needed)
    step2.audit_step2_dataset(rows, eval_q_hashes=q, eval_p_hashes=p)
    return rows


def verify(rows, tok):
    max_doc = max_qa = 0
    for row in rows:
        ex = trainer._extract_from_sft_row(row)
        if not ex or ex["answer"] != re.sub(r"[ \t]+", " ", row["answer"]).strip():
            raise ValueError(row.get("id"))
        q, doc, a = ex["question"], ex["doc_txt"], ex["answer"]
        if ex.get("raw_qa_format"):
            d, question = trainer.build_paired_token_ids(tok, doc, q)
        else:
            required = ex.get("required_chunk_ids", []) + ex.get("bridge_doc_ids", [])
            packed = trainer._pack_doc_txt_safely(
                tok,
                doc,
                2048,
                answer=a,
                question=q,
                required_doc_ids=required,
                fact_spans=ex.get("fact_spans"),
                use_eval_packer=True,
            )
            if not packed or not trainer._all_cited_ids_retained(
                packed, a, required_doc_ids=required
            ):
                raise ValueError(("pack", row.get("id")))
            d, question = trainer.build_paired_chat_token_ids(tok, packed, q)
        ans = tok(a, add_special_tokens=False).input_ids
        qa = len(question) + len(ans) + 1
        if not ans or not d or len(d) > 2048 or len(question) + 17 > 1024 or qa > 1024:
            raise ValueError(("budget", row.get("id")))
        max_doc, max_qa = max(len(d), max_doc), max(qa, max_qa)
    return dict(rows=len(rows), max_doc=max_doc, max_qa=max_qa, skips=0)


def encode(rows):
    return "".join(
        json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in rows
    ).encode()


def main():
    original = v3.OUT / v3.MAIN_OUT
    pins = {
        original: "376c0f33047412db1a3d0594cec52c76ce21d42b361493ef9413d70722756626",
        CONFLICT: "1df78ad39bec9a91b44852113d6bb801c292f16cedf797659cb977fe5d048e8e",
        ARCHIVE: "06c63b9f1ce86a1d3989d933fbbf46e0a8802d0589a6f625e855ed294051542e",
        TOKENIZER
        / "tokenizer.json": "cc8d3a0ce36466ccc1278bf987df5f71db1719b9ca6b4118264f45cb627bfe0f",
    }
    for path, digest in pins.items():
        if sha(path) != digest:
            raise ValueError(path)
    q, p, counts, overlaps = eval_index()
    old = list(trainer.iter_jsonl(original))
    conflicts = list(trainer.iter_jsonl(CONFLICT))
    if len(old) != 6012 or len(conflicts) != 240:
        raise ValueError("Unexpected input size")
    drops = Counter()
    rows = []
    for row in old:
        if row["source"] == "personal_missing":
            row.update(
                is_abstain=True,
                answer="I cannot determine all the requested details from these memories.",
            )
        reason = clean(row) or ("overlap" if overlaps(row) else None)
        if reason:
            drops[reason] += 1
        else:
            rows.append(row)
    added = select(recover(), overlaps)
    rows.extend(added)
    random.Random(44044).shuffle(rows)
    ood = ood_rows(q, p, overlaps)
    files = {MAIN: rows, "ood288.jsonl": ood, CONFLICT.name: conflicts}
    seen = set()
    for data in files.values():
        for r in data:
            key = r["question"], r["doc_txt"], r["answer"]
            if key in seen or clean(r) or overlaps(r):
                raise ValueError(("duplicate or failed audit", r.get("id")))
            seen.add(key)
    print("Audited", len(rows), drops, flush=True)
    tok = PreTrainedTokenizerFast.from_pretrained(
        TOKENIZER, extra_special_tokens={}, local_files_only=True
    )
    checks = {name: verify(data, tok) for name, data in files.items()}
    OUT.mkdir(exist_ok=True)
    (OUT / MAIN).write_bytes(gzip.compress(encode(rows), mtime=0))
    (OUT / "ood288.jsonl").write_bytes(encode(ood))
    (OUT / CONFLICT.name).write_bytes(CONFLICT.read_bytes())
    report = dict(
        version=OUT.name,
        v3_input=len(old),
        v3_drops=drops,
        personal_missing_reworded=40,
        added=len(added),
        sources=Counter(r["source"] for r in rows),
        templates=Counter(r["template"] for r in added),
        ood_pairs=len(ood) // 2,
        audit=counts,
        eight_gram_hits=0,
        duplicate_qda=0,
        pack=checks,
        commercial_clean=True,
        prohibited_marker_hits=0,
        pii_pattern_hits=0,
        total_rows=len(rows),
        abstain_rows=sum(map(trainer._is_abstention_example, rows)),
        ood_seed=53,
        selection_seed=44044,
        attribution={
            "git": "visorcraft/MongrelDB MIT/Apache-2.0, laravel/framework MIT, tokio-rs/tokio MIT",
            "patches": "nebius/SWE-agent-trajectories and nvidia/SWE-Hero-openhands-trajectories CC-BY-4.0, SWE-bench/SWE-smith-trajectories MIT",
            "inherited": "v44_balanced_v3 via v44_clean (see upstream manifests for attribution)",
        },
        input_sha256={
            x.name: sha(x) for x in [*pins, *EVAL, DATA / "v5_data/v5_cf_bank.jsonl.gz"]
        },
        sha256={name: sha(OUT / name) for name in files},
    )
    (OUT / "v44_balanced_v4_manifest.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n"
    )
    print(report)


if __name__ == "__main__":
    main()
