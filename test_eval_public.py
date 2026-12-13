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

    def test_actual_workflow_replays_extraction_and_span_review(self):
        read = lambda name: json.loads((ROOT / "tasks" / name).read_text())
        transport = Transport(read("replay_config.json"), ROOT / "cassettes/workflow-synthetic.json")
        result = run(read("development.json"), read("workflow_labels.json"), transport,
                     "hybrid_v2", snapshots=ROOT / "tasks/snapshots")
        self.assertEqual((result["requests"], result["live_requests"]), (2, 0))
        self.assertEqual(result["estimated_cost_upper_usd"], 0)
        self.assertEqual(result["scores"]["states"]["empty"], 1)
        self.assertEqual(result["scores"]["coverage"], 1)
        self.assertEqual(result["scores"]["precision"], 1)
        self.assertEqual(result["workflow"]["D01"]["retrieved"], [])
        task = result["workflow"]["D02"]
        self.assertIn("S4.p1", task["retrieved"])
        self.assertEqual(task["review_states"], ["model_supported_pending_human"])
        candidate = task["draft"]["claims"][0]
        self.assertEqual(candidate["claim"]["human_approval_status"], "pending")
        review = candidate["reviews"][0]
        self.assertEqual(review["citation_protocol"], "span_v1")
        self.assertTrue(review["evidence_spans"])
        self.assertEqual(review["review"]["checks"]["metric"]["source_id"], "S4.p1")
        self.assertEqual(review["review"]["checks"]["metric"]["quote"], candidate["structured"]["quote"])

    def test_workflow_does_not_allow_paid_transport_or_missing_cassette(self):
        read = lambda name: json.loads((ROOT / "tasks" / name).read_text())
        args = (read("development.json"), read("workflow_labels.json"))
        cassette = ROOT / "cassettes/synthetic.json"
        with self.assertRaisesRegex(ValueError, "replay-only"):
            run(*args, Transport(read("replay_config.json"), cassette, approve_paid=True),
                "hybrid_v2", snapshots=ROOT / "tasks/snapshots")
        with self.assertRaisesRegex(LookupError, "Missing cassette"):
            run(*args, Transport(read("replay_config.json"), cassette),
                "hybrid_v2", snapshots=ROOT / "tasks/snapshots")

    def test_workflow_records_mock_provider_and_replays_without_network(self):
        from tempfile import TemporaryDirectory
        from unittest.mock import MagicMock, patch
        from eval.transports import digest

        read = lambda name: json.loads((ROOT / "tasks" / name).read_text())
        cfg = read("replay_config.json")
        cfg["input_usd_per_million"] = 1
        cfg["output_usd_per_million"] = 2
        dataset, labels = read("development.json"), read("workflow_labels.json")
        replies = json.loads((ROOT / "cassettes/workflow-synthetic.json").read_text())
        with TemporaryDirectory() as tmp:
            cassette = Path(tmp) / "recorded.json"
            fake_key = "mock-secret"
            def respond(request, **kwargs):
                payload = json.loads(request.data)
                reply = replies[digest([cfg["endpoint"], payload])]
                response = MagicMock()
                response.__enter__.return_value.read.return_value = json.dumps({
                    "model": "mock-provider-revision",
                    "usage": {"prompt_tokens": 42, "completion_tokens": 18},
                    "choices": [{"message": reply, "finish_reason": "stop"}],
                }).encode()
                return response

            live = Transport(cfg, cassette, approve_paid=True, record_workflow=True,
                             request_cap=2, usd_cap=1)
            with patch.dict("os.environ", {"RESEARCH_MODEL_API_KEY": fake_key}), patch(
                "eval.transports.build_opener"
            ) as opener:
                opener.return_value.open.side_effect = respond
                recorded = run(dataset, labels, live, "hybrid_v2", snapshots=ROOT / "tasks/snapshots")
                self.assertEqual(opener.return_value.open.call_count, 2)
            self.assertNotIn(fake_key, cassette.read_text())
            self.assertEqual(recorded["transport_events"][0]["usage"]["prompt_tokens"], 42)
            with patch("eval.transports.build_opener", side_effect=AssertionError("Unexpected network")):
                replay = run(dataset, labels, Transport(cfg, cassette), "hybrid_v2",
                             snapshots=ROOT / "tasks/snapshots")
            self.assertEqual(replay["live_requests"], 0)
            self.assertEqual(recorded["scores"], replay["scores"])
            self.assertEqual(recorded["cassette_sha256"], replay["cassette_sha256"])

    def test_transport_refuses_over_budget_before_opening_connection(self):
        from tempfile import TemporaryDirectory
        from unittest.mock import patch
        from eval.transports import BudgetExceeded

        cfg = json.loads((ROOT / "tasks/replay_config.json").read_text())
        cfg["output_usd_per_million"] = 10
        with TemporaryDirectory() as tmp:
            transport = Transport(cfg, Path(tmp) / "cassette.json", approve_paid=True,
                                  record_workflow=True, request_cap=1, usd_cap=0.00001)
            with patch("eval.transports.build_opener", side_effect=AssertionError("Unexpected network")):
                with self.assertRaises(BudgetExceeded):
                    transport([{"role": "user", "content": "Check the evidence."}], "mock-key")
            self.assertEqual(transport.live_requests, 0)
            self.assertEqual(transport.events[-1]["mode"], "budget_blocked")
