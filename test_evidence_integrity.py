from copy import deepcopy
import unittest

from evidence_spans import exact_citations, spans_for
from readiness.schema import VERSION, authorize_claim_transition


class EvidenceIntegrityTests(unittest.TestCase):
    def test_span_citation_comes_from_frozen_context(self):
        evidence = [{"id": "p1", "sha256": "a" * 64, "text": "The test group scored 0.101."}]
        spans = spans_for(evidence, "b" * 64)
        review = {"checks": {"metric": {
            "status": "supported", "span_id": next(iter(spans)), "reason": "The metric is present.",
        }}, "conflicts": []}
        check = exact_citations(review, spans)["checks"]["metric"]
        self.assertEqual((check["source_id"], check["quote"]), ("p1", evidence[0]["text"]))
        with self.assertRaisesRegex(ValueError, "frozen review context"):
            exact_citations(review, spans_for(evidence, "c" * 64))
        review["checks"]["metric"]["quote"] = "A model-written quote"
        with self.assertRaisesRegex(ValueError, "span reference only"):
            exact_citations(review, spans)

    def test_only_human_can_accept_and_history_is_append_only(self):
        pending = dict(record_type="claim", schema_version=VERSION, claim_id="example",
                       text="A result", category="direct_finding", scope="Test set",
                       supporting_evidence_ids=["ev:source"], conflicting_evidence_ids=[],
                       assumptions=[], verification_status="unverified", human_approval_status="pending",
                       revision_history=[dict(revision=1, actor="system", timestamp="2026-01-01", rationale="Extracted")])
        accepted = deepcopy(pending)
        accepted.update(verification_status="human_verified", human_approval_status="accepted")
        accepted["revision_history"].append(dict(revision=2, actor="human", timestamp="2026-01-02", rationale="Verified"))
        self.assertTrue(authorize_claim_transition(pending, accepted, "human"))
        with self.assertRaisesRegex(ValueError, "Only a human"):
            authorize_claim_transition(pending, accepted, "model")
        accepted["revision_history"][0]["rationale"] = "Changed"
        with self.assertRaisesRegex(ValueError, "history was rewritten"):
            authorize_claim_transition(pending, accepted, "human")
