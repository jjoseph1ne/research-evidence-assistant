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

    def test_retiming_morphology_recovers_empty_query(self):
        data = json.loads((ROOT / "tasks/development.json").read_text())
        lexical = evaluate(data, ROOT / "tasks/snapshots", "lexical_v1", 4)
        hybrid = evaluate(data, ROOT / "tasks/snapshots", "hybrid_v1", 4)
        self.assertFalse(lexical["cases"][0]["any_evidence"])
        self.assertEqual(hybrid["cases"][0]["found"], ["S3.p1"])
        self.assertEqual(hybrid["hits"], 2)

    def test_optional_vector_channel_and_table_fallback(self):
        from evidence_coverage import inspect_evidence
        rows = [("S3.p1", "Optical calibration"), ("S4.T1", "Table 1: Group A | 22")]
        result = inspect_evidence("Compare latency metrics", rows, "https://example.org", version="hybrid_v1",
                                  semantic_scores={"S3.p1": 0.9, "S4.T1": 0})
        evidence = {row["id"]: row for row in result["evidence"]}
        self.assertIn("semantic", evidence["S3.p1"]["retrieval_channels"])
        self.assertIn("table_fallback", evidence["S4.T1"]["retrieval_channels"])
