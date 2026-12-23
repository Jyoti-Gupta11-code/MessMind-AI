"""Test plan validation, snapshots, budgets, and execution offline."""

from contextlib import closing
from dataclasses import asdict
from datetime import date
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from complaint_tools import dispatch
from groq_provider import DEFAULT_MODEL, DEFAULT_PRICES, GroqProvider
from investigation import open_read_only
from llm_report import MockTextProvider
from messmind import open_database
from plan_demo import AS_OF, MENU, QUALITY, ChangedPlan, seed_plan_demo
from planning import MENU_LIMIT, PLAN_SCHEMA, MockPlanningProvider, run_plan
from planning_budget import Budget, Limits
from structured_report import ReportError


class PlanningTests(unittest.TestCase):
    def setUp(self):
        self.folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.db = self.folder / "plans.sqlite3"
        with open_database(self.db) as connection:
            connection.execute("PRAGMA journal_mode=WAL")
            seed_plan_demo(connection)
        self.connection = self.enterContext(open_read_only(self.db, timeout=0))

    def run_case(self, *, question=QUALITY, limits=None, change=None, as_of=AS_OF):
        budget = Budget(limits or Limits())
        provider = ChangedPlan(budget, change) if change else MockPlanningProvider(budget)
        result = run_plan(self.connection, provider, question=question, as_of=as_of, threshold=2, budget=budget)
        return result, budget

    def test_monthly_plan_orders_reversed_proposals_and_binds_verified_category(self):
        result, budget = self.run_case(change=lambda plan: plan["steps"].reverse())
        self.assertEqual(result.status, "completed")
        history, trend, major = result.steps
        self.assertEqual([step.id for step in result.steps], ["history", "trend", "major_issue"])
        self.assertEqual(history.observation.rows[0][0], "cold_food")
        self.assertEqual(major.observation.rows, (("cold_food", 3, True, None),))
        comparison = trend.observation
        self.assertEqual((comparison.start, comparison.end), ("2026-12-01", "2026-12-07"))
        self.assertEqual((comparison.details["previous_count"], comparison.details["recent_count"]), (2, 6))
        self.assertEqual(comparison.details["changes"], {"cold_food": 2, "oily_food": 1, "repeated_menu": 1})
        self.assertEqual((result.draft.total, budget.tool_calls, budget.api_calls), (6, 3, 2))

    def test_menu_plan_reports_evidence_limit_and_no_inferred_menu_schedule(self):
        result, budget = self.run_case(question=MENU)
        self.assertEqual((result.status, result.notes, budget.tokens, budget.cost_microusd),
                         ("completed", (MENU_LIMIT,), 0, 0))
        self.assertEqual(result.draft.total, 2)
        self.assertEqual(result.draft.categories[0].category, "repeated_menu")
        self.assertEqual(len(result.steps[-1].observation.details["records"]), 2)

    def test_all_plan_constraints_are_validated_before_any_sql_dispatch(self):
        cases = (
            (lambda p: p.pop("completion"), "Missing"),
            (lambda p: p["steps"][-1].update(tool="run_sql"), "unauthorized"),
            (lambda p: p["steps"][0].update(depends_on=["trend"]), "circular"),
            (lambda p: p["steps"][0].update(depends_on=["missing"]), "invalid dependencies"),
            (lambda p: p["steps"][-1]["arguments"].update(category="from:unknown"), "declared dependency"),
            (lambda p: p["steps"][-1]["arguments"].update(lookback_days=91), "lookback"),
            (lambda p: p["steps"][0].update(expected_result="records"), "expected result"),
            (lambda p: p["execution_limits"].update(tool_calls=5), "limits must match"),
            (lambda p: p["completion"].update(report_from="missing"), "completion criteria"),
        )
        for change, message in cases:
            with self.subTest(message=message), patch("planning.dispatch") as dispatcher:
                result, budget = self.run_case(change=change)
                self.assertEqual((result.status, result.steps, budget.tool_calls), ("rejected", (), 0))
                self.assertIn(message, result.message)
                dispatcher.assert_not_called()

    def test_missing_evidence_and_database_failure_stop_dependent_steps(self):
        result, budget = self.run_case(as_of=date(2025, 1, 1))
        self.assertEqual((result.status, result.steps[0].status, result.draft), ("incomplete", "missing_evidence", None))
        self.assertEqual((budget.tool_calls, budget.api_calls), (1, 1))
        with closing(sqlite3.connect(":memory:")) as missing:
            budget = Budget(Limits())
            result = run_plan(missing, MockPlanningProvider(budget), question=QUALITY,
                              as_of=AS_OF, threshold=2, budget=budget)
        self.assertEqual((result.status, result.steps[0].status, budget.tool_calls),
                         ("incomplete", "failed", 1))
        self.assertIn("tool could not complete", result.message)

    def test_tool_request_and_time_budgets_stop_without_unapproved_actions(self):
        result, budget = self.run_case(limits=Limits(tool_calls=2))
        self.assertEqual((result.status, budget.tool_calls), ("rejected", 0))
        result, budget = self.run_case(limits=Limits(api_calls=1))
        self.assertEqual((result.status, result.draft, budget.api_calls), ("incomplete", None, 1))
        self.assertEqual(len(result.steps), 3)
        result, budget = self.run_case(limits=Limits(seconds=0))
        self.assertEqual((result.status, budget.api_calls, budget.tool_calls), ("incomplete", 0, 0))
        self.assertIn("time budget", result.message)

    def test_one_sqlite_snapshot_survives_concurrent_inserts_between_steps(self):
        real_dispatch = dispatch
        reads = 0

        def insert_after_read(*args, **kwargs):
            nonlocal reads
            result = real_dispatch(*args, **kwargs)
            reads += 1
            if reads == 1:
                with closing(sqlite3.connect(self.db)) as writer, writer:
                    writer.execute("INSERT INTO complaints (category,recorded_at) VALUES (?,?)",
                                   ("cold_food", "2026-12-07T23:00:00Z"))
            return result

        with patch("planning.dispatch", side_effect=insert_after_read):
            result, _ = self.run_case()
        self.assertEqual(result.status, "completed")
        self.assertEqual(result.draft.total, 6)
        self.assertEqual(result.steps[-1].observation.rows[0][1], 3)
        self.assertEqual(self.connection.execute("SELECT count(*) FROM complaints").fetchone()[0], 9)

    def test_live_budget_reservations_and_accounting(self):
        payload = {"messages": [{"content": "demo"}], "max_completion_tokens": 1200}
        for limits, message in (
            (Limits(tokens=100), "token budget"), (Limits(cost_microusd=1), "cost budget"),
            (Limits(api_calls=0), "request budget"),
        ):
            budget = Budget(limits)
            with self.subTest(message=message), self.assertRaisesRegex(ReportError, message):
                budget.reserve_live(payload, DEFAULT_PRICES)
            self.assertEqual(budget.api_calls, 0)
        budget = Budget(Limits())
        reserved = budget.reserve_live(payload, DEFAULT_PRICES)
        self.assertGreater(reserved[0], 1200)
        budget.account_live(reserved, SimpleNamespace(prompt_tokens=369, completion_tokens=160, total_tokens=529),
                            DEFAULT_PRICES)
        self.assertEqual((budget.tokens, budget.cost_microusd), (529, 121))
        reserved = budget.reserve_live(payload, DEFAULT_PRICES)
        budget.account_live(reserved, None, DEFAULT_PRICES)
        self.assertEqual(budget.tokens, 529 + reserved[0])
        with self.assertRaisesRegex(ReportError, "request budget"):
            budget.reserve_live(payload, DEFAULT_PRICES)

    def test_sdk_live_budget_denies_before_instantiating_network_client(self):
        import openai
        with (
            patch.object(openai, "OpenAI") as client,
            patch.dict(os.environ, {"GROQ_API_KEY": "fixture-not-a-secret"}, clear=True),
            patch("groq_provider.ENV_FILE") as env_file,
        ):
            env_file.is_file.return_value = False
            budget = Budget(Limits(tokens=100))
            provider = GroqProvider(verified_model=DEFAULT_MODEL, approved=True, budget=budget)
            result = run_plan(self.connection, provider, question=QUALITY, as_of=AS_OF,
                              threshold=2, budget=budget)
            self.assertEqual(result.status, "incomplete")
            self.assertIn("token budget", result.message)
            client.assert_not_called()

    def test_budgeted_sdk_uses_two_mock_http_requests_and_verified_usage(self):
        import httpx
        import openai

        sdk = openai.OpenAI
        calls = []

        def reply(request):
            payload = json.loads(request.content)
            calls.append(payload)
            self.assertEqual(payload["max_completion_tokens"], 1200)
            self.assertEqual(payload["reasoning_format"], "hidden")
            self.assertNotIn("tools", payload)
            schema = payload["response_format"]["json_schema"]
            data = payload["messages"][1]["content"]
            if len(calls) == 1:
                self.assertEqual(schema["schema"], PLAN_SCHEMA)
                separate = Budget(Limits())
                text = MockPlanningProvider(separate).create_plan(instructions="", evidence=data, schema=PLAN_SCHEMA)
            else:
                self.assertEqual(len(calls), 2)
                self.assertEqual(json.loads(data)["tool_observation"]["report_from"], "trend")
                text = MockTextProvider().generate(instructions="", evidence=data, schema=schema["schema"])
            return httpx.Response(200, json={
                "id": "mock", "object": "chat.completion", "created": 0, "model": DEFAULT_MODEL,
                "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": text}}],
                "usage": {"prompt_tokens": 400, "completion_tokens": 200, "total_tokens": 600},
            })

        def factory(**kwargs):
            self.assertEqual(kwargs["max_retries"], 0)
            self.assertLessEqual(kwargs["timeout"], 20)
            return sdk(http_client=httpx.Client(transport=httpx.MockTransport(reply)), **kwargs)

        with (
            patch.object(openai, "OpenAI", side_effect=factory),
            patch.dict(os.environ, {"GROQ_API_KEY": "fixture-not-a-secret"}, clear=True),
            patch("groq_provider.ENV_FILE") as env_file,
        ):
            env_file.is_file.return_value = False
            budget = Budget(Limits())
            provider = GroqProvider(verified_model=DEFAULT_MODEL, approved=True, budget=budget)
            result = run_plan(self.connection, provider, question=QUALITY, as_of=AS_OF,
                              threshold=2, budget=budget)
        self.assertEqual(result.status, "completed", result.message)
        self.assertEqual((len(calls), budget.tokens, budget.cost_microusd), (2, 1200, 280))

    def test_cli_is_offline_by_default_and_live_is_gated(self):
        app = Path(__file__).with_name("messmind.py")
        argv = [sys.executable, "-B", str(app), "--db", str(self.db), "plan-investigation",
                MENU, "--as-of", AS_OF.isoformat()]
        offline = subprocess.run(argv, check=True, capture_output=True, text=True)
        self.assertEqual(json.loads(offline.stdout)["mode"], "mock")
        log = [json.loads(line) for line in self.db.with_name("api_activity.jsonl").read_text().splitlines()]
        self.assertEqual([event["event"] for event in log], ["tool", "tool", "report"])
        self.assertTrue(all("plan_prompt_version" in event for event in log))
        self.assertNotIn(MENU, json.dumps(log))
        refused = subprocess.run(argv + ["--live"], capture_output=True, text=True)
        self.assertEqual(refused.returncode, 2)
        self.assertIn("requires explicit request approval", refused.stderr)
