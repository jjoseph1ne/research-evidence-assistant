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

    def test_retrieved_merged_table_is_reported_as_unselectable(self):
        from structured_claims import extract_results

        html = self.html.replace("<th>Set A</th><th>Set B</th>", '<th colspan="2">Sets</th>')
        parser = Tables()
        parser.feed(html)
        item = dict(self.inspection["evidence"][0], text=parser.rows[0][1])
        diagnostics = {}

        def reply(messages, _):
            self.assertNotIn('"extraction_tables"', messages[1]["content"])
            return {"content": '{"results":[],"missing_evidence":["No selectable table"],"empty_reason":"evidence_missing"}'}

        result = extract_results(dict(self.inspection, evidence=[item]), "offline", reply,
                                 span_protocol=True, table_html=html, diagnostics=diagnostics)
        self.assertEqual(result["results"], [])
        self.assertEqual(diagnostics, {"retrieved": ["S4.T1"], "selectable": [], "unselectable": ["S4.T1"]})

    def test_grouped_header_and_cross_configuration_preserve_coordinates(self):
        from table_extraction import comparison_context

        html = """<table id="S4.T1"><caption>Table 1: Results</caption>
        <tr><th rowspan="2">System</th><th rowspan="2">Workload</th><th rowspan="2">Batch</th>
        <th colspan="2">Measurements</th></tr>
        <tr><th>Latency (ms)</th><th>Rate (fps)</th></tr>
        <tr><td>Standard</td><td>Images</td><td>2</td><td id="base">20</td><td>30</td></tr>
        <tr><td>Tuned</td><td>Images</td><td>4</td><td>14</td><td>40</td></tr>
        <tr><td>Tuned alternate</td><td>Video</td><td>4</td><td>12</td><td>50</td></tr></table>"""
        parser = Tables()
        parser.feed(html)
        _, text = parser.rows[0]
        inspection = dict(self.inspection, evidence=[dict(self.inspection["evidence"][0], text=text, artifact_text_sha256=hashlib.sha256(text.encode()).hexdigest())])
        tables = table_index(html, inspection)
        key = next(iter(tables))
        selection = dict(table_id=key, comparison_mode="cross_configuration",
                         group_column_id="c0", fixed_column_ids=["c1"], value_column_id="c3",
                         baseline_row_id="r2", result_row_id="r3",
                         baseline_cell_id="r2:c3", result_cell_id="r3:c3")
        verified = resolve_extraction([selection], inspection, tables=tables)
        fields = verified["results"][0]
        self.assertEqual((fields["baseline_value"], fields["result_value"], fields["unit"]), ("20", "14", "ms"))
        self.assertEqual(tables[key]["rows"]["r2"]["c3"]["html_id"], "base")
        context = comparison_context(selection, tables[key])
        self.assertEqual([cell["text"] for cell in context["metric_header_path"]], ["Measurements", "Latency (ms)"])
        self.assertEqual(context["fixed_conditions"][0]["baseline"]["text"], "Images")
        self.assertEqual(context["other_varying_columns"][0]["column"], "Batch")
        for wrong in (dict(result_cell_id="r3:c4"),
                      dict(result_row_id="r4", result_cell_id="r4:c3"),
                      dict(fixed_column_ids=["c1", "c2"])):
            self.assertFalse(resolve_extraction([selection | wrong], inspection, tables=tables)["results"])

    def test_qualitative_classification_uses_exact_subject_and_cell(self):
        import hashlib
        from structured_claims import extract_results
        import json

        html = """<table id="S4.T1"><caption>Table 1: Roles</caption>
        <tr><th>Area</th><th>Training role</th><th>Audit role</th></tr>
        <tr><td>Images</td><td>Calibration</td><td>Validation</td></tr>
        <tr><td>Audio</td><td>Adaptation</td><td>External review</td></tr></table>"""
        parser = Tables()
        parser.feed(html)
        text = parser.rows[0][1]
        item = dict(self.inspection["evidence"][0], text=text,
                    artifact_text_sha256=hashlib.sha256(text.encode()).hexdigest())
        inspection = dict(self.inspection, question="What audit role does Images have?", evidence=[item])
        tables = table_index(html, inspection)
        selection = dict(table_id=next(iter(tables)), comparison_mode="classification",
                         subject_column_id="c0", value_column_id="c2", result_row_id="r1",
                         result_cell_id="r1:c2")
        def reply(messages, _):
            self.assertIn("comparison_mode=classification", messages[0]["content"])
            return {"content": json.dumps([selection])}

        output = extract_results(inspection, "offline", reply, span_protocol=True, table_html=html,
                                 intent={"subject": "Images"})
        self.assertEqual(output["results"][0]["configuration"], "Validation")
        self.assertEqual(output["results"][0]["metric"], "Audit role")
        self.assertEqual(output["results"][0]["unit"], "not_reported")
        for change in ({"result_cell_id": "r1:c1"}, {"result_row_id": "r2", "result_cell_id": "r2:c2"},
                       {"unit": "ms"}):
            self.assertFalse(resolve_extraction([selection | change], inspection,
                                                intent={"subject": "Images"}, tables=tables)["results"])
