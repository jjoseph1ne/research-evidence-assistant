import unittest

from claim_review import CHECKS, validate_review
from evidence_spans import exact_citations, normalize_named_checks, spans_for


class ReviewChecksArrayTests(unittest.TestCase):
    def setUp(self):
        self.context = [{"id": "S4.T1", "text": "Baseline 10, adjusted 15.", "sha256": "a" * 64}]
        self.spans = spans_for(self.context, "b" * 64)
        self.items = [{"check": name, "status": "supported", "span_id": next(iter(self.spans)),
                       "reason": "The selected span supports this check."} for name in CHECKS]
        self.items[CHECKS.index("unit")].update(status="uncertain", span_id="", reason="Unit not printed.")

    def test_preserves_uncertainty_and_conflicts(self):
        conflict = {"span_id": next(iter(self.spans)), "reason": "Check the experimental scope."}
        normalized = normalize_named_checks({"checks": self.items, "conflicts": [conflict]}, CHECKS)
        checked = validate_review(exact_citations(normalized, self.spans), self.context)
        self.assertEqual(checked["checks"]["unit"],
                         {"status": "uncertain", "source_id": "", "quote": "", "reason": "Unit not printed."})
        self.assertEqual(checked["conflicts"][0]["reason"], conflict["reason"])

    def test_rejects_missing_duplicate_unknown_and_extra_checks(self):
        for items in (self.items[:-1], self.items[:-1] + self.items[:1],
                      self.items[:-1] + [dict(self.items[-1], check="unknown")], self.items + self.items[:1]):
            with self.subTest(items=items), self.assertRaises(ValueError):
                normalize_named_checks({"checks": items, "conflicts": []}, CHECKS)

    def test_invalid_span_is_still_rejected(self):
        self.items[0]["span_id"] = "span:invalid"
        normalized = normalize_named_checks({"checks": self.items, "conflicts": []}, CHECKS)
        with self.assertRaisesRegex(ValueError, "Span not in frozen review context"):
            exact_citations(normalized, self.spans)

    def test_unit_rule_requires_revalidated_table_binding(self):
        from claim_review import apply_table_unit_check

        normalized = normalize_named_checks({"checks": self.items, "conflicts": []}, CHECKS)
        checked = validate_review(exact_citations(normalized, self.spans), self.context)
        candidate = {"unit": "not_reported"}
        self.assertEqual(apply_table_unit_check(candidate, checked, verified_without_printed_unit=False), {})
        self.assertEqual(apply_table_unit_check(candidate, checked, verified_without_printed_unit=True),
                         {"unit": "not_applicable_in_bound_cells"})
        self.assertEqual(checked["checks"]["unit"]["status"], "uncertain")
        checked["checks"]["unit"]["status"] = "contradicted"
        self.assertEqual(apply_table_unit_check(candidate, checked, verified_without_printed_unit=True), {})

    def test_bare_check_array_validates_names_but_not_locator_aliases(self):
        normalized = normalize_named_checks(self.items, CHECKS)
        self.assertEqual(normalized["conflicts"], [])
        validate_review(exact_citations(normalized, self.spans), self.context)
        self.items[0]["span_id"] = "S4.T1:cell:r1:c2"
        with self.assertRaisesRegex(ValueError, "Span not in frozen review context"):
            exact_citations(normalize_named_checks(self.items, CHECKS), self.spans)

    def test_strict_schema_names_and_evidence_enum(self):
        from claim_review import matches_review_schema, review_schema

        schema = review_schema(self.spans, {"unit"})
        fields = schema["properties"]["checks"]
        self.assertEqual(set(fields["required"]), set(CHECKS))
        for name, check in fields["properties"].items():
            self.assertEqual(set(check["properties"]["span_id"]["enum"]), {*self.spans, ""})
            self.assertEqual("not_applicable" in check["properties"]["status"]["enum"], name == "unit")
        normalized = normalize_named_checks({"checks": self.items, "conflicts": []}, CHECKS)
        self.assertTrue(matches_review_schema(normalized, schema))
        self.assertFalse(matches_review_schema({"checks": self.items, "conflicts": []}, schema))
        normalized["checks"]["metric"]["span_id"] = "S4.T1:cell:r1:c2"
        self.assertFalse(matches_review_schema(normalized, schema))

    def test_reason_length_boundary_has_the_same_field_path(self):
        from claim_review import REVIEW_REASON_MAX, review_schema, review_schema_error

        schema = review_schema(self.spans, ())
        body = normalize_named_checks({"checks": self.items, "conflicts": []}, CHECKS)
        body["checks"]["metric"]["reason"] = "a" * REVIEW_REASON_MAX
        self.assertIsNone(review_schema_error(body, schema))
        validate_review(exact_citations(body, self.spans), self.context)
        body["checks"]["metric"]["reason"] += "a"
        expected = f"checks.metric.reason: maximum {REVIEW_REASON_MAX} characters (got {REVIEW_REASON_MAX + 1})"
        self.assertEqual(review_schema_error(body, schema), expected)
        with self.assertRaises(ValueError) as exc:
            validate_review(exact_citations(body, self.spans), self.context)
        self.assertEqual(str(exc.exception), expected)

    def test_deepseek_normalizes_only_unambiguous_aliases(self):
        from evidence_spans import normalize_deepseek_checks

        items = [dict({key: value for key, value in item.items() if key != "check"},
                      **{("check", "check_id", "name")[i % 3]: item["check"]})
                 for i, item in enumerate(self.items)]
        items[0].update(status="contradicted", span_id="S4.T1")
        normalized = normalize_deepseek_checks({"checks": items, "conflicts": []}, CHECKS, self.spans)
        result = validate_review(exact_citations(normalized, self.spans), self.context)
        self.assertEqual(result["checks"][CHECKS[0]]["status"], "contradicted")
        self.assertEqual(result["checks"][CHECKS[0]]["quote"], self.context[0]["text"])
        for invalid in (items[:-1], items[:-1] + items[:1], [dict(items[0], name=CHECKS[0]), *items[1:]]):
            with self.assertRaises(ValueError):
                normalize_deepseek_checks(invalid, CHECKS, self.spans)
        for spans in ({}, {**self.spans, "span:second": next(iter(self.spans.values()))}):
            with self.assertRaisesRegex(ValueError, "exactly one frozen span"):
                normalize_deepseek_checks(items, CHECKS, spans)

    def test_long_unit_declaration_is_exact_and_citable(self):
        from claim_review import unit_declaration_sentence

        sentence = "For rows sharing " + "the fixed calibration and instrument settings, " * 19 + "all values are in ms."
        note = "This table reports the results. " + sentence
        self.assertEqual(unit_declaration_sentence("all values are in ms", [note]), sentence)
        source = {"id": "unit-note", "text": sentence, "sha256": "a" * 64, "full_unit_declaration": True}
        spans = spans_for([source], "b" * 64)
        self.assertEqual(len(spans), 1)
        reply = {"checks": {name: dict(status="supported", span_id=next(iter(spans)), reason="See note.")
                            for name in CHECKS}, "conflicts": []}
        resolved = exact_citations(reply, spans)
        validate_review(resolved, [source])
        with self.assertRaisesRegex(ValueError, "maximum 800 characters"):
            validate_review(resolved, [{k: v for k, v in source.items() if k != "full_unit_declaration"}])
