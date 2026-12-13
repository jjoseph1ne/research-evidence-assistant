import json
from pathlib import Path
import unittest

from eval.retrieval_recall import evaluate
from eval.run import run
from eval.transports import Transport


ROOT = Path(__file__).parent / "eval"


class PublicEvaluationTests(unittest.TestCase):
    def test_cassette_scores_without_network(self):
        read = lambda name: json.loads((ROOT / "tasks" / name).read_text())
        transport = Transport(read("replay_config.json"), ROOT / "cassettes/synthetic.json")
        result = run(read("replay_inputs.json"), read("labels.json"), transport, "provided_evidence")
        self.assertEqual(result["requests"], 2)
        self.assertEqual(result["live_requests"], 0)
        self.assertEqual(result["estimated_cost_upper_usd"], 0)
        self.assertEqual(len(result["prompt_sha256"]), 64)
        self.assertTrue(result["commit"])
        self.assertEqual(result["scores"]["fixed_accuracy"], 1)
        self.assertEqual(result["scores"]["coverage"], 1)
        self.assertEqual(result["scores"]["precision"], 1)

    def test_retiming_weak_overlap_can_abstain(self):
        data = json.loads((ROOT / "tasks/development.json").read_text())
        checked = evaluate(data, ROOT / "tasks/snapshots", "hybrid_v2", 4)
        self.assertFalse(checked["cases"][0]["any_evidence"])
        self.assertEqual(checked["cases"][0]["missed"], ["S3.p1"])
        self.assertEqual(checked["cases"][1]["found"], ["S4.p1"])

    def test_unrelated_question_and_table_do_not_force_evidence(self):
        from evidence_coverage import inspect_evidence
        rows = [("S3.p1", "Training duration steadily increases."),
                ("S4.T1", "Table 1: Group A | 22")]
        for question in ("What does quantum chromodynamics predict?",
                         "Compare quantum chromodynamics measurements"):
            result = inspect_evidence(question, rows, "https://example.org", version="hybrid_v2")
            self.assertEqual(result["evidence"], [])
            self.assertEqual(set(result["unmatched_buckets"]), set(result["buckets"]))

    def test_optional_vector_channel_requires_minimum_similarity(self):
        from evidence_coverage import inspect_evidence
        rows = [("S3.p1", "Optical calibration"), ("S4.T1", "Table 1: Group A | 22")]
        result = inspect_evidence("Compare latency metrics", rows, "https://example.org", version="hybrid_v2",
                                  semantic_scores={"S3.p1": 0.9, "S4.T1": 0.1})
        self.assertEqual([row["id"] for row in result["evidence"]], ["S3.p1"])
        self.assertIn("semantic", result["evidence"][0]["retrieval_channels"])
