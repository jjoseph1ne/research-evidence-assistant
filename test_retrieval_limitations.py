import unittest

from lesson_04_deepseek import (
    RETRIEVAL_LIMIT_EXAMPLE,
    apply_table_guard,
    missing_named_tables,
    split_retrieval_limitations,
    uncited_decimal_values,
)


class RetrievalLimitationTests(unittest.TestCase):
    def test_prompt_example_and_legacy_bilingual_grammar(self):
        for sentence in (
            RETRIEVAL_LIMIT_EXAMPLE,
            "The retrieved passages do not provide Table A.2 numeric values.",
            "检索到的段落未给出 Table 2 的数值。",
        ):
            with self.subTest(sentence=sentence):
                self.assertEqual(split_retrieval_limitations(sentence), ("", [sentence.rstrip(".。")]))
                self.assertEqual(missing_named_tables(sentence, []), [])

    def test_affirmative_claims_still_need_evidence(self):
        claim = "Table 7 reports 0.101. " + RETRIEVAL_LIMIT_EXAMPLE
        self.assertEqual(missing_named_tables(claim, []), ["7"])
        self.assertEqual(uncited_decimal_values(claim, []), ["0.101"])
        for sentence in (
            "The paper does not report Table 2 values.",
            "Retrieved passages do not report Table 2 values, but Table 7 reports 0.101.",
            "Retrieved passages describe PSNR/SSIM/LPIPS but do not report Table 2 values.",
        ):
            with self.subTest(sentence=sentence):
                _, limits = split_retrieval_limitations(sentence)
                self.assertEqual(limits, [])
                self.assertIn("2", missing_named_tables(sentence, []))

    def test_limitation_requires_snapshot_and_checks_returned_tables(self):
        result = {"status": "supported", "reason": "Checked."}
        card = {"measured": RETRIEVAL_LIMIT_EXAMPLE}
        self.assertEqual(apply_table_guard(card, [], result)["status"], "uncertain")
        card["trace"] = [{"type": "tool_result", "source_ids": ["p1"]}]
        card["retrieved_passages"] = [
            {"id": "p1", "text": "The experiment uses a control group.", "url": "https://example.org/#p1"}
        ]
        self.assertEqual(apply_table_guard(card, [], result)["status"], "supported")
        card["retrieved_passages"][0]["text"] = "Table 2: Experimental results"
        self.assertEqual(apply_table_guard(card, [], result)["status"], "uncertain")
