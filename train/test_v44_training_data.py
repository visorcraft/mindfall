import gzip
import json
import re
import unittest
from datetime import date

if __package__:
    from . import build_v44_clean_training_data as b
else:
    import build_v44_clean_training_data as b


class V44Tests(unittest.TestCase):
    def test_repeated_messages_ignore_metadata(self):
        raw = dict(domain="swe_resolution", messages=[dict(role="user", content="test")])
        ex = dict(question="Fix a warning", doc_txt="<mem_result></mem_result>", answer="[mem:1] fix")
        kept, stats = b.clean_source([dict(raw, id=i) for i in range(2)], lambda r: ex, lambda r: False)
        self.assertFalse(kept)
        self.assertEqual(stats["exclusive_removals"]["duplicate"], 1)

    def test_cut_and_mismatch(self):
        q = (
            "Repository pandas:\n"
            + "How to fix a pandas FutureWarning?".ljust(1000)
            + "\nRetrieve relevant code"
        )
        patch = "diff --git a/install.sh b/install.sh\n--- a/install.sh\n+++ b/install.sh\n@@ -1 +1,2 @@\n-old\n+build_pandas"
        flags, _ = b.diagnostics(
            q, f"<mem_result>\n[mem:42]\n{patch}\n</mem_result>", "[mem:42] ```diff\n" + patch + "\n```"
        )
        self.assertTrue(
            {"weak_alignment", "question_cut", "answer_cut", "cited_memory_cut", "invalid_or_unclosed_memory"}
            <= flags
        )
        self.assertIn("broken_citation", b.diagnostics(q, "<mem_result>\n[mem:1]\nx", "[mem:2] x")[0])
        self.assertTrue(b.complete_diff(patch + "\n+second"))
        self.assertFalse(
            b.mismatch("Fix request_timeout", patch.replace("install.sh", "server.py") + "\n+request_timeout")
        )

    def test_conflicts(self):
        fixed = b.conflict.generate_multidoc_conflict_rows(mirrored_stability_ratio=0)
        self.assertEqual(len(fixed), 240)
        b.verify_conflicts(fixed, fixed)
        path = b.OUT / b.CONFLICT
        if path.exists():
            self.assertEqual(fixed, list(map(json.loads, path.read_text().splitlines())))
            with (b.DATA / "multidoc_conflict_sft.jsonl").open() as f:
                changes = b.verify_conflicts(fixed, map(json.loads, f))
            self.assertEqual([r["line"] for r in changes if r["tie"]], [85, 88])
            self.assertEqual(
                [r["line"] for r in changes if not r["tie"] and r["source"].endswith("latest")],
                [40, 124, 127, 148, 196, 214, 217],
            )

    def test_grounding_and_computation(self):
        rows = list(b.personal_rows())
        self.assertEqual(len(rows), 3040)
        if (b.OUT / b.PERSONAL).exists():
            self.assertEqual(rows, list(map(json.loads, (b.OUT / b.PERSONAL).read_text().splitlines())))
        for i, r in enumerate(rows):
            docs = {mid: body.splitlines()[0] for mid, _, body in b.BLOCK.findall(r["doc_txt"])}
            self.assertTrue(3 <= len(docs) <= 6)
            self.assertEqual(len({v[:10] for v in docs.values()}), len(docs))
            ids = b.CITE.findall(r["answer"])
            if r["source"] == "personal_missing":
                prev = rows[i - 1]
                self.assertEqual(prev["question"], r["question"])
                self.assertEqual(r["answer"], b.ABSTAIN_ANSWER)
                self.assertFalse(ids)
                self.assertIn("still need to confirm", r["doc_txt"])
                self.assertEqual(
                    sum(
                        docs[mid] != body.splitlines()[0] for mid, _, body in b.BLOCK.findall(prev["doc_txt"])
                    ),
                    1,
                )
                continue
            self.assertTrue(2 <= len(set(ids)) == len(ids) <= 4)
            self.assertTrue(1 <= len(docs) - len(ids) <= 3)
            gold = sorted(docs[mid] for mid in ids)
            answer = b.CITE.sub("", r["answer"]).strip()
            kind = r["source"].removeprefix("personal_")
            if kind == "sum":
                total = sum(int(re.search(r"\b\d+\b", body[10:])[0]) for body in gold)
                self.assertEqual(answer, f"{total} {answer.split()[-1]}")
                self.assertTrue(all(answer.split()[-1] in body for body in gold))
            elif kind == "duration":
                start, end = [date.fromisoformat(body[:10]) for body in (gold[0], gold[-1])]
                if "then" in answer:
                    values = answer.split(", then ")
                    self.assertEqual(len(values), len(gold))
                    for value, body in zip(values, gold):
                        self.assertIn(value, body)
                elif "months" in answer:
                    self.assertEqual(start.day, end.day)
                    self.assertEqual(
                        int(answer.split()[0]), 12 * (end.year - start.year) + end.month - start.month
                    )
                else:
                    self.assertEqual(
                        (end - start).days, int(answer.split()[0]) * (7 if "weeks" in answer else 1)
                    )
            elif kind == "update":
                for value, body in zip(answer.split(" → "), gold, strict=True):
                    self.assertTrue(body.endswith(value + "."))
            elif kind == "aggregate":
                for pair, body in zip(answer.split(", "), gold, strict=True):
                    self.assertIn(pair.replace(": ", " is "), body)
            else:
                self.assertEqual(kind, "preference")
                self.assertIn(gold[0].split("need ")[1].split()[0], answer)
                self.assertIn(gold[1].split("like a ")[1].split()[0], answer)
                self.assertEqual(sorted(re.findall(r"\d+", gold[2][10:])), sorted(re.findall(r"\d+", answer)))

    def test_audit_detects_normalized_leakage(self):
        row = dict(question="One two three FOUR five six seven eight!", answer="[mem:8] Yes", doc_txt="")
        stats, hits = b.audit([row], [dict(question=row["question"].lower(), answer="yes")], 1)
        self.assertEqual(hits, {0})
        self.assertEqual([stats[k] for k in ("exact_question", "question_answer", "eight_gram")], [1, 1, 1])
        _, hits = b.audit(
            [row], [dict(question="different", answer="no", hits=[dict(content=row["question"])])], 1
        )
        self.assertEqual(hits, {0})

    @unittest.skipUnless((b.OUT / b.MAIN).exists(), "local v44 artifacts required")
    def test_final_posthoc_and_hashes(self):
        manifest = json.loads((b.OUT / "v44_clean_manifest.json").read_text())
        for name, digest in manifest["sha256"].items():
            self.assertEqual(digest, b.sha(b.OUT / name))
        with gzip.open(b.OUT / b.MAIN) as f:
            rows = list(map(json.loads, f))
        self.assertEqual(b.summary(rows), manifest["after"])
        self.assertFalse(any(b.BANNED.search(str(r)) for r in rows))
        with (b.OUT / b.CONFLICT).open() as f:
            rows.extend(map(json.loads, f))
        stats, hits = b.posthoc(rows)
        self.assertEqual(stats, manifest["audit_final"])
        self.assertFalse(hits)
