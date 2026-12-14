import unittest

from structured_claims import extraction_spans, resolve_extraction


class ExtractionArrayTests(unittest.TestCase):
    def setUp(self):
        self.inspection = {"question": "How did Model X score?", "coverage_status": "bounded",
                           "evidence": [{"id": "T1", "url": "https://example.org/#T1",
                                         "artifact_text_sha256": "a" * 64,
                                         "text": "Model X accuracy: standard 17.9, reasoning 56.9 (+39.0)."}]}
        self.item = dict(span_id=next(iter(extraction_spans(self.inspection))), metric="accuracy",
                         task="Model X", baseline="standard", configuration="reasoning",
                         baseline_value="17.9", result_value="56.9", unit="not_reported")

    def test_array_only_changes_envelope(self):
        result = resolve_extraction([self.item], self.inspection)
        self.assertEqual(result["format_note"], "top_level_candidate_array")
        self.assertEqual(result["results"][0]["task"], "Model X")
        self.assertEqual(result["results"][0]["result_value"], "56.9")

    def test_array_does_not_bypass_literal_validation(self):
        for field, value, reason in (
            ("span_id", "extract:unknown", "Unknown extraction span"),
            ("metric", "solve rate", "Field locator not in original span: metric"),
            ("task", "Model Y", "Field locator not in original span: task"),
            ("unit", "%", "Field locator not in original span: unit"),
            ("result_value", "56.9 (+39.0)", "Expected a single numeric value: result_value"),
        ):
            with self.subTest(field=field):
                result = resolve_extraction([dict(self.item, **{field: value})], self.inspection)
                self.assertEqual(result["results"], [])
                self.assertEqual(result["rejected_candidates"][0]["reason"], reason)

    def test_explicit_model_attribution_is_required_and_never_inserted(self):
        intent = {"subject": "Model X"}
        missing = dict(self.item, task="unknown")
        result = resolve_extraction([missing], self.inspection, intent=intent)
        self.assertEqual(result["results"], [])
        self.assertIn("Required model or entity attribution missing from task",
                      result["rejected_candidates"][0]["reasons"])
        self.assertEqual(missing["task"], "unknown")
        self.assertEqual(len(resolve_extraction([self.item], self.inspection, intent=intent)["results"]), 1)

    def test_empty_array_cannot_invent_abstention_reason(self):
        with self.assertRaisesRegex(ValueError, "Invalid extraction envelope"):
            resolve_extraction([], self.inspection)

    def test_source_bound_ratios_and_upper_lower_bounds(self):
        from claim_review import directional_check

        text = ("Engine A's throughput is 2.5 times that of Engine B. "
                "Engine A's latency was below 20 ms. Engine A's rate was at least 3 fps.")
        inspection = dict(self.inspection, evidence=[dict(self.inspection["evidence"][0], text=text)])
        span = next(iter(extraction_spans(inspection)))
        base = dict(self.item, span_id=span, task="unknown", configuration="Engine A",
                    baseline_value="unknown", baseline="unknown")
        ratio = dict(base, metric="throughput", baseline="Engine B", result_value="2.5 times")
        lower = dict(base, metric="rate", result_value="at least 3", unit="fps")
        upper = dict(base, metric="latency", result_value="below 20", unit="ms")
        for proposal in (ratio, lower, upper):
            with self.subTest(proposal=proposal):
                output = resolve_extraction([proposal], inspection)
                self.assertEqual(len(output["results"]), 1)
                self.assertEqual(directional_check(output["results"][0]), "not_applicable")
        for proposal in (dict(ratio, baseline="Engine A"), dict(ratio, baseline_value="20"),
                         dict(ratio, configuration="Engine B", baseline="Engine A"),
                         dict(upper, unit="fps"), dict(upper, result_value="at least 3")):
            with self.subTest(proposal=proposal):
                self.assertEqual(resolve_extraction([proposal], inspection)["results"], [])
