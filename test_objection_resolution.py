from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from structured_claims import validate_results
from v2_workflow import V2Store, V2Workflow, objection


class ObjectionTests(unittest.TestCase):
    def test_human_resolution_legacy_and_export(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            artifact = root / "paper.html"
            artifact.write_text("<html></html>")
            text = "The trial reduces latency from 20 to 14."
            store = V2Store(root / "runs")
            flow = V2Workflow({"example": {"path": artifact, "title": "Example", "url": "https://example.org"}},
                              store, rows_fn=lambda _: [("S4.p1", text)])
            rid = flow.start("How did the trial reduce latency?", "example")["id"]
            snap = flow.inspect(rid)
            raw = dict(metric="latency", task="trial", baseline="unknown", baseline_value="unknown",
                       configuration="trial", result_value="14", unit="not_reported", source_id="S4.p1", quote=text)
            item = validate_results({"results": [raw], "missing_evidence": []}, snap)["results"][0]
            run = store.get(rid)
            flow._add_candidate(run, snap, snap["canonical_evidence_ids"], item)
            candidate = run["candidates"][0]
            legacy = {"type": "truncated_source"}
            candidate["objections"] = [legacy]
            candidate["reviews"] = [{"review_status": "uncertain_requires_review"}]
            store.save(run)
            cid = item["claim_id"]
            opened = flow.get(rid)["candidates"][0]["objections"][0]
            self.assertEqual(opened["status"], "open")
            self.assertEqual(store.get(rid)["candidates"][0]["objections"], [legacy])
            oid = opened["id"]
            with self.assertRaisesRegex(ValueError, "Only a human"):
                flow.resolve_objection(rid, cid, oid, "dismissed", "Read full source", actor="model")
            with self.assertRaisesRegex(ValueError, "reason"):
                flow.resolve_objection(rid, cid, oid, "dismissed", " ", actor="human")
            before = store.get(rid)
            flow.resolve_objection(rid, cid, oid, "dismissed", "Read full source", actor="human")
            after = store.get(rid)
            self.assertEqual(after["events"][:len(before["events"])], before["events"])
            self.assertEqual([event["type"] for event in after["events"][len(before["events"]):]],
                             ["objection_resolution"])
            self.assertEqual(after["candidates"][0]["objections"], [legacy])
            with self.assertRaisesRegex(ValueError, "resolved"):
                flow.resolve_objection(rid, cid, oid, "confirmed", "Changed mind", actor="human")
            flow.decide(rid, cid, "accepted", "Verified the full passage")
            final = flow.export(rid, final=True)["claims"][0]
            self.assertEqual(final["objections"][0]["resolution"]["reason"], "Read full source")
            run = store.get(rid)
            reversal = objection({"type": "reversed_direction"}, run["created_at"])
            run["candidates"][0]["objections"].append(reversal)
            store.save(run)
            with self.assertRaisesRegex(ValueError, "Confirm or revise"):
                flow.resolve_objection(rid, cid, reversal["id"], "dismissed", "Override", actor="human")
            flow.resolve_objection(rid, cid, reversal["id"], "confirmed", "Reversed", actor="human")
            self.assertEqual(flow.get(rid)["candidates"][0]["claim"]["human_approval_status"], "rejected")
            with self.assertRaisesRegex(ValueError, "No human-verified"):
                flow.export(rid, final=True)

    def test_identical_legacy_objections_keep_separate_ids(self):
        from v2_workflow import objection_view

        old = {"type": "truncated_source"}
        run = {"events": [], "created_at": "2026-01-01"}
        candidate = {"claim": {"claim_id": "claim"}, "objections": [old.copy(), old.copy()]}
        first, second = objection_view(run, candidate)
        self.assertNotEqual(first["id"], second["id"])
        self.assertEqual(candidate["objections"], [old, old])

    def test_identical_stored_objections_have_stable_separate_ids(self):
        from v2_workflow import objection_view

        timestamp = "2026-01-01"
        original = objection({"type": "truncated_source"}, timestamp)
        candidate = {"claim": {"claim_id": "claim"}, "objections": [original.copy(), original.copy()]}
        run = {"events": [], "created_at": timestamp}
        first, second = objection_view(run, candidate)
        self.assertEqual(first["id"], original["id"])
        self.assertNotEqual(first["id"], second["id"])
        run["events"].append(dict(type="objection_resolution", claim_id="claim", objection_id=second["id"],
                                  resolution="dismissed", reason="Read full source", actor="human"))
        self.assertEqual([item["status"] for item in objection_view(run, candidate)], ["open", "dismissed"])
        self.assertEqual(candidate["objections"], [original, original])
