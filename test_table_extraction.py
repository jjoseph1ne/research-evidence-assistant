import hashlib
import unittest

from lesson_01 import Tables
from structured_claims import extraction_spans, resolve_extraction
from table_extraction import table_index


class TableExtractionTests(unittest.TestCase):
    def setUp(self):
        html = """<table id="S4.T1"><caption>Table 1: Scores</caption>
        <tr><th>Model</th><th>Condition</th><th>Set A</th><th>Set B</th></tr>
        <tr><td>Model X</td><td>Standard</td><td>10</td><td>20</td></tr>
        <tr><td></td><td>Adjusted</td><td>15 (+5)</td><td>25</td></tr>
        <tr><td>Model Y</td><td>Adjusted</td><td>16</td><td>26</td></tr></table>"""
        self.html = html
        parser = Tables()
        parser.feed(html)
        locator, text = parser.rows[0]
        self.inspection = dict(question="How did Model X score on Set A?", coverage_status="bounded",
                               evidence=[dict(id=locator, text=text, kind="table", truncated=False,
                                              url="https://example.org/#S4.T1",
                                              artifact_text_sha256=hashlib.sha256(text.encode()).hexdigest())])
        self.tables = table_index(html, self.inspection)
        self.selection = dict(table_id=next(iter(self.tables)), subject_column_id="c0",
                              group_column_id="c1", value_column_id="c2", baseline_row_id="r1",
                              result_row_id="r2", baseline_cell_id="r1:c2", result_cell_id="r2:c2")

    def resolve(self, selection):
        return resolve_extraction([selection], self.inspection, tables=self.tables,
                                  intent={"subject": "Model X"})

    def test_program_binds_subject_dataset_groups_values_and_missing_unit(self):
        result = self.resolve(self.selection)
        claim = result["results"][0]
        self.assertEqual([claim[k] for k in ("task", "metric", "baseline", "configuration",
                                             "baseline_value", "result_value", "unit")],
                         ["Model X", "Set A", "Standard", "Adjusted", "10", "15", "not_reported"])
        self.assertEqual(result["table_bindings"][claim["claim_id"]], self.selection)

    def test_wrong_cell_cross_model_and_raw_selector_are_rejected(self):
        for change in (dict(result_cell_id="r2:c3"),
                       dict(result_row_id="r3", result_cell_id="r3:c2"),
                       dict(unit="%"), dict(result_value="15 (+5)")):
            with self.subTest(change=change):
                self.assertEqual(self.resolve(self.selection | change)["results"], [])
        old = {"span_id": next(iter(extraction_spans(self.inspection)))}
        self.assertEqual(self.resolve(old)["rejected_candidates"][0]["reason"],
                         "Table evidence requires row, column and cell IDs")

    def test_wrapped_envelope_preserves_validation(self):
        envelope = dict(results=[self.selection], missing_evidence=[], empty_reason="none")
        accepted = resolve_extraction([envelope], self.inspection, tables=self.tables,
                                      intent={"subject": "Model X"})
        self.assertEqual(accepted["format_note"], "singleton_array_envelope")
        self.assertEqual(accepted["results"][0]["result_value"], "15")
        rejected = resolve_extraction([dict(envelope, results=[self.selection | {"result_cell_id": "r2:c3"}])],
                                      self.inspection, tables=self.tables)
        self.assertEqual(rejected["results"], [])
        with self.assertRaisesRegex(ValueError, "Invalid missing evidence list"):
            resolve_extraction([dict(envelope, missing_evidence=None)], self.inspection, tables=self.tables)

    def test_header_and_table_notes_block_missing_unit_exemption(self):
        from table_extraction import has_external_unit_context

        self.assertFalse(has_external_unit_context(self.selection, self.tables))
        table = self.tables[self.selection["table_id"]]
        table["columns"]["c2"] = "Accuracy (%)"
        self.assertTrue(has_external_unit_context(self.selection, self.tables))
        table["columns"]["c2"] = "Accuracy"
        for note in ("Results shown as percentages.", "Measurements in ms."):
            table["notes"] = [note]
            self.assertTrue(has_external_unit_context(self.selection, self.tables))

    def test_associated_html_note_is_seen_without_changing_flattened_evidence(self):
        from table_extraction import has_external_unit_context

        html = '<figure>' + self.html + '<p class="table-note">Measurements in ms.</p></figure>'
        index = table_index(html, self.inspection)
        self.assertTrue(has_external_unit_context(self.selection, index))

    def test_printed_annotation_binds_unit_and_keeps_its_source(self):
        from table_extraction import explicit_unit

        table = self.tables[self.selection["table_id"]]
        table["notes"] = ["All metrics are accuracy (%)."]
        result = self.resolve(self.selection)
        self.assertEqual(result["results"][0]["unit"], "%")
        self.assertEqual(explicit_unit(self.selection, self.tables),
                         {"unit": "%", "origin": "table_annotation", "text": table["notes"][0].rstrip(".")})

    def test_detects_additional_units_without_matching_possessives(self):
        from table_extraction import has_external_unit_context

        table = self.tables[self.selection["table_id"]]
        for label in ("Speedup ×", "Speedup x", "Cost $", "Cost USD", "GFLOPs",
                      "Params M", "Energy J", "Power W", "Temp °C"):
            with self.subTest(label=label):
                table["columns"]["c2"] = label
                self.assertTrue(has_external_unit_context(self.selection, self.tables))
        table["columns"]["c2"] = "Set A"
        table["notes"] = ["Wall-clock time in sec."]
        self.assertTrue(has_external_unit_context(self.selection, self.tables))
        table["notes"] = ["The model's scores are shown."]
        self.assertFalse(has_external_unit_context(self.selection, self.tables))

    def test_column_units_take_precedence_and_ambiguous_notes_abstain(self):
        from table_extraction import explicit_unit

        table = self.tables[self.selection["table_id"]]
        table["notes"] = ["All metrics are accuracy (%)."]
        table["columns"].update(c2="Accuracy (%)", c3="Latency (ms)")
        self.assertEqual(explicit_unit(self.selection, self.tables)["unit"], "%")
        self.assertEqual(explicit_unit(self.selection | {"value_column_id": "c3"}, self.tables)["unit"], "ms")
        table["columns"]["c2"] = "AQuA"
        table["notes"] = ["All metrics are accuracy (%), except AQuA which reports F1."]
        self.assertIsNone(explicit_unit(self.selection, self.tables))
        table["notes"] = []
        for header in ("Size M", "Rank x", "Top-1 s"):
            table["columns"]["c2"] = header
            self.assertIsNone(explicit_unit(self.selection, self.tables))
        for header, unit in (("Params (M)", "M"), ("Time [s]", "s")):
            table["columns"]["c2"] = header
            self.assertEqual(explicit_unit(self.selection, self.tables)["unit"], unit)
        table["columns"]["c2"] = "Accuracy"
        for note, unit in (("All values are in seconds.", "seconds"),
                           ("Accuracy is reported in % for all columns.", "%")):
            table["notes"] = [note]
            self.assertEqual(explicit_unit(self.selection, self.tables)["unit"], unit)

    def test_real_workflow_checks_cell_citations_and_preserves_long_unit_note(self):
        import json
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from claim_review import CHECKS
        from v2_workflow import V2Store, V2Workflow

        html = '<figure>' + self.html + '<p class="table-note">' + ('Background. ' * 80) + 'All metrics are accuracy (%).</p></figure>'
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "paper.html"
            path.write_text(html)
            flow = V2Workflow({"paper": {"title": "Comparison", "path": path, "url": "https://example.org/"}},
                              V2Store(Path(tmp) / "runs"),
                              rows_fn=lambda _: [("S4.T1", self.inspection["evidence"][0]["text"])])
            rid = flow.start("Compare Model X scores on Set A.", "paper")["id"]
            flow.inspect(rid)

            def extraction(messages, _):
                tables = json.loads(messages[-1]["content"])["extraction_tables"]
                return {"content": json.dumps({"results": [self.selection | {"table_id": next(iter(tables))}],
                                               "missing_evidence": [], "empty_reason": "none"})}

            result = flow.extract(rid, consent=True, api_key="offline", request_fn=extraction, span_protocol=True)
            self.assertEqual(result["claims"]["results"][0]["unit"], "%")

            def audit(messages, _):
                data = json.loads(messages[-1]["content"])
                spans = data["spans"]
                note = next(key for key, span in spans.items() if span["text"] == "All metrics are accuracy (%)")
                result_cell = data["table_cell_sources"]["result_mapping"]
                self.assertIn(result_cell, spans)
                self.assertTrue(spans[result_cell]["source_id"].endswith(":cell:r2:c2"))
                checks = {name: dict(status="supported", span_id=note, reason="Offline test response.")
                          for name in CHECKS}
                checks["baseline_mapping"]["span_id"] = result_cell
                checks["result_mapping"]["span_id"] = result_cell
                return {"content": json.dumps({"checks": checks, "conflicts": []})}

            reviewed = flow.review(rid, consent=True, api_key="offline", request_fn=audit)["results"][0]
            self.assertEqual(reviewed["cell_citation_mismatches"], ["baseline_mapping"])
            self.assertEqual(reviewed["review"]["checks"]["baseline_mapping"]["status"], "uncertain")
            self.assertEqual(reviewed["model_review"]["checks"]["baseline_mapping"]["status"], "supported")
            self.assertEqual(reviewed["review_status"], "uncertain_requires_review")
