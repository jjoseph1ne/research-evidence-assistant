import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from v2_workflow import V2Store, V2Workflow


class SavedInspectionTests(unittest.TestCase):
    def test_older_ranking_snapshot_reopens_without_mutating_saved_run(self):
        # Synthetic run generated with the retriever from commit 0b7c3dd.
        fixture = Path(__file__).with_name("test_fixtures") / "legacy_inspection.json"
        old = json.loads(fixture.read_text())
        rows = [
            ("p1", "Temporal measurements summarize the protocol."),
            ("p2", "Time controls the trial."),
        ]
        with TemporaryDirectory() as folder:
            root = Path(folder)
            paper = root / "paper.html"
            paper.write_text("<html><body>Synthetic compatibility fixture</body></html>")
            store = V2Store(root / "runs")
            flow = V2Workflow(
                {"example": {"path": paper, "title": old["paper_title"], "url": old["paper_url"]}},
                store, rows_fn=lambda _: rows,
            )
            store.save(old, create=True)
            reopened = flow.get(old["id"])
            self.assertEqual(reopened["configuration"]["resolved_retrieval"], "legacy_aliases")
            self.assertEqual(reopened["inspections"], old["inspections"])
            self.assertEqual(store.get(old["id"]), old)
            flow.inspect(old["id"], limit=1)
            config = store.get(old["id"])["configuration"]
            self.assertEqual(config["retrieval"], old["configuration"]["retrieval"])
            self.assertEqual(config["resolved_retrieval"], "legacy_aliases")

            new = flow.start(old["question"], old["paper_id"])
            flow.inspect(new["id"], limit=1)
            self.assertEqual(flow.get(new["id"])["inspections"][0]["evidence"], [])
