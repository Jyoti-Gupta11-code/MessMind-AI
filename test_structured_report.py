"""Offline checks for shape, SQLite grounding, rules, and machine-readable output."""

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import Mock

from llm_report import MockTextProvider, REPORT_SCHEMA, ReportError, generate_report
from messmind import synthetic_report_rows
from structured_demo import SimulatedResponse
from structured_report import SCHEMA_VERSION


class StructuredReportTests(unittest.TestCase):
    def setUp(self):
        self.results = synthetic_report_rows()

    def report(self, provider):
        return generate_report(provider, self.results, threshold=2, start=None, end=None)

    def test_valid_contract_returns_immutable_typed_verified_rows(self):
        draft = self.report(MockTextProvider())
        self.assertEqual(draft.total, 25)
        self.assertEqual([row.count for row in draft.categories], [12, 8, 5])
        first = draft.categories[0]
        self.assertEqual((first.category, first.priority, first.review_status),
                         ("cold_food", "review_required", "pending"))
        self.assertEqual(first.supporting_evidence.source, "sqlite_complaint_count")
        self.assertEqual(first.supporting_evidence.report_count, 12)
        self.assertTrue(first.possible_causes[0].endswith("?"))
        self.assertIn("holding temperatures", first.recommended_action)
        self.assertEqual(draft.categories[1].possible_causes, ())

    def test_schema_requires_every_member_and_disallows_extra_fields(self):
        def verify(schema):
            if schema["type"] == "object":
                self.assertEqual(set(schema["properties"]), set(schema["required"]))
                self.assertIs(schema["additionalProperties"], False)
                for child in schema["properties"].values():
                    verify(child)
            elif schema["type"] == "array":
                verify(schema["items"])

        verify(REPORT_SCHEMA)
        row = REPORT_SCHEMA["properties"]["categories"]["items"]
        self.assertEqual(row["properties"]["priority"]["enum"], ["review_required", "routine"])

    def test_parser_rejects_malformed_nonstandard_and_duplicate_json(self):
        for raw in ("{", '{"total":NaN}', '{"total":25,"total":99}'):
            with self.subTest(raw=raw[:40]), self.assertRaisesRegex(ReportError, "not valid JSON"):
                self.report(SimulatedResponse(raw=raw))
        with self.assertRaisesRegex(ReportError, "exceeded the response limit"):
            self.report(Mock(generate=Mock(return_value="x" * 128_001)))

    def test_shape_rejects_missing_unknown_and_incorrect_field_values(self):
        cases = (
            (lambda row: row.pop("supporting_evidence"), "Missing or unexpected fields"),
            (lambda row: row.update(execute=True), "Missing or unexpected fields"),
            (lambda row: row.update(count="12"), "Expected integer"),
            (lambda row: row.update(count=True), "Expected integer"),
            (lambda row: row.update(priority="urgent"), "priority"),
            (lambda row: row["supporting_evidence"].update(source="internet"), "source"),
        )
        for change, error in cases:
            with self.subTest(error=error), self.assertRaisesRegex(ReportError, error):
                self.report(SimulatedResponse(change=change))

    def test_semantics_rejects_invented_categories_counts_and_references(self):
        cases = (
            (lambda row: row.update(category="unreported_food"), "categories do not match"),
            (lambda row: row.update(category="repeated_menu"), "categories do not match"),
            (lambda row: row.update(count=999), "statistics do not match"),
            (lambda row: row["supporting_evidence"].update(report_count=999), "statistics do not match"),
        )
        for change, error in cases:
            with self.subTest(error=error), self.assertRaisesRegex(ReportError, error):
                self.report(SimulatedResponse(change=change))

    def test_business_rules_reject_valid_enum_with_wrong_state_and_claimed_cause(self):
        cases = (
            (lambda row: row.update(priority="routine"), "priority or review status"),
            (lambda row: row.update(review_status="resolved"), "priority or review status"),
            (lambda row: row.update(flagged=False), "priority or review status"),
            (lambda row: row.update(possible_causes=["Serving delays caused the problem."]), "investigation questions"),
        )
        for change, error in cases:
            with self.subTest(error=error), self.assertRaisesRegex(ReportError, error):
                self.report(SimulatedResponse(change=change))

    def test_incomplete_and_refusals_stop_even_if_content_is_valid(self):
        for provider, error in (
            (SimulatedResponse(finish_reason="length"), "did not complete"),
            (SimulatedResponse(finish_reason="content_filter"), "declined"),
            (SimulatedResponse(refusal="private provider refusal"), "declined"),
        ):
            with self.subTest(error=error), self.assertRaisesRegex(ReportError, error) as failure:
                self.report(provider)
            self.assertNotIn("private provider refusal", str(failure.exception))

    def test_json_cli_preserves_local_status_and_exposes_schema_version(self):
        app = Path(__file__).with_name("messmind.py")
        with tempfile.TemporaryDirectory() as folder:
            db = Path(folder) / "fixture.sqlite3"
            cli = [sys.executable, "-B", str(app), "--db", str(db)]

            def run(*args):
                return subprocess.run(cli + list(args), check=True, capture_output=True, text=True).stdout

            empty = json.loads(run("report", "--format", "json"))
            self.assertEqual((empty["total"], empty["categories"]), (0, []))
            run("seed-demo")
            run("review", "cold_food", "in_review")
            report = json.loads(run("report", "--format", "json"))
            self.assertEqual((report["schema_version"], report["mode"], report["total"]),
                             (SCHEMA_VERSION, "mock", 5))
            self.assertEqual(report["categories"][0]["review_status"], "in_review")
            self.assertEqual(report["categories"][2]["priority"], "routine")
            self.assertEqual(report["categories"][2]["review_status"], "none")
            event = json.loads(db.with_name("api_activity.jsonl").read_text(encoding="utf-8"))
            self.assertEqual(event["schema_version"], SCHEMA_VERSION)
            demo = run("demo-structured")
            self.assertIn("25 verified reports", demo)
            self.assertEqual(demo.count("REJECTED"), 10)
