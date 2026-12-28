import importlib.util
import unittest


@unittest.skipUnless(
    importlib.util.find_spec("transformers"), "requires the Bolt environment"
)
class BalancedV4Tests(unittest.TestCase):
    def test_guards(self):
        import build_v44_balanced_v4_dataset as b

        row = dict(
            source=b.EXACT,
            template="callee",
            question="Which callable?",
            answer="[mem:7] parse",
        )
        row["doc_txt"] = "<mem_result>\n[mem:7]\nparse(value)\n[/mem:7]\n</mem_result>"
        self.assertIsNone(b.clean(row))
        self.assertTrue(b.clean(dict(row, answer="[mem:7] other")))
        for marker in (
            "passport_number",
            "user_ssn_value",
            "mab/test",
            "CC-BY-SA-4.0",
            "CC-BY-NC-4.0",
            "memoryagentbench_dev",
            "<mem_write>",
        ):
            self.assertTrue(
                b.clean(dict(row, doc_txt=row["doc_txt"].replace("value", marker)))
            )

    def test_statement_boundaries(self):
        import build_v44_balanced_v4_dataset as b

        patch = (
            "@@ -1 +1 @@ def f():\n+return parse(data)\n+if enabled:\n+return partial"
        )
        self.assertEqual(
            [code for _, code, *_ in b.statements(patch)], ["return parse(data)"]
        )
