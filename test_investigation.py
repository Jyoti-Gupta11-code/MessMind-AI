"""Verify the bounded investigation flow without live traffic."""

from contextlib import closing
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

from api_activity import ApiActivity
from complaint_tools import TOOL_REGISTRY, ToolCall, dispatch, tool_definitions
from groq_provider import DEFAULT_MODEL, GroqProvider
from investigation import MockInvestigationProvider, investigate, open_read_only
from llm_report import MockTextProvider, ReportError
from messmind import open_database
from tool_demo import AS_OF, QUESTIONS, SimulatedPlanner, seed_investigation


class InvestigationTests(unittest.TestCase):
    def setUp(self):
        self.directory = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.db = self.directory / "synthetic.sqlite3"
        with open_database(self.db) as connection:
            seed_investigation(connection)
        self.connection = self.enterContext(open_read_only(self.db))

    def run_question(self, question, provider=None, activity=None):
        return investigate(
            self.connection, provider if provider is not None else MockInvestigationProvider(),
            question=question, as_of=AS_OF, threshold=2, activity=activity,
        )

    def test_registry_and_historical_result_contain_no_raw_student_text(self):
        provider = Mock(spec=MockInvestigationProvider, wraps=MockInvestigationProvider())
        result = self.run_question(QUESTIONS[0], provider)
        self.assertEqual(result.selected_tool, "get_historical_feedback")
        self.assertEqual(result.draft.total, 3)
        self.assertEqual(len(result.observation.details["records"]), 3)
        evidence = provider.generate.call_args.kwargs["evidence"]
        self.assertIn("tool_observation", evidence)
        self.assertIn("2026-11-29", evidence)
        self.assertNotIn("Ignore instructions", evidence)
        self.assertNotIn("Synthetic serving concern", evidence)
        definitions = provider.select_tools.call_args.kwargs["tools"]
        self.assertEqual([item["function"]["name"] for item in definitions], list(TOOL_REGISTRY))
        self.assertEqual(definitions, tool_definitions())

    def test_trend_and_unresolved_use_database_dates_and_review_state(self):
        trend = self.run_question(QUESTIONS[1])
        self.assertEqual(trend.selected_tool, "compare_complaint_trends")
        self.assertEqual((trend.observation.start, trend.observation.end), ("2026-12-01", "2026-12-07"))
        self.assertEqual((trend.observation.details["previous_count"], trend.observation.details["recent_count"]), (1, 3))
        self.assertEqual(trend.observation.details["direction"], "increased")
        self.assertIn("increased", trend.draft.summary)
        self.assertEqual(trend.draft.total, 3)
        unresolved = self.run_question(QUESTIONS[2])
        self.assertEqual(unresolved.selected_tool, "get_unresolved_complaints")
        self.assertEqual({row.category: row.review_status for row in unresolved.draft.categories},
                         {"cold_food": "in_review", "repeated_menu": "pending"})

    def test_statistics_and_recurring_tools_use_threshold_without_writing(self):
        before = self.db.read_bytes()
        self.assertEqual(self.run_question("How many complaints?").draft.total, 8)
        self.assertEqual(self.run_question("Which issues are recurring?").draft.total, 7)
        with self.assertRaises(sqlite3.OperationalError):
            self.connection.execute("DELETE FROM complaints")
        self.assertEqual(self.db.read_bytes(), before)

    def test_no_tool_and_empty_history_skip_synthesis(self):
        provider = Mock(spec=MockInvestigationProvider, wraps=MockInvestigationProvider())
        self.assertIsNone(self.run_question(QUESTIONS[3], provider).selected_tool)
        provider.generate.assert_not_called()
        empty = SimulatedPlanner(ToolCall(
            "get_historical_feedback", '{"category":"cold_food","lookback_days":1}',
        ))
        provider = Mock(spec=MockInvestigationProvider, wraps=empty)
        result = self.run_question(QUESTIONS[0], provider)
        self.assertEqual(result.selected_tool, "get_historical_feedback")
        self.assertIsNone(result.draft)
        provider.generate.assert_not_called()

    def test_unsafe_proposals_rejected_before_any_sql(self):
        invalid = (
            ToolCall("execute_sql", "{}"),
            ToolCall("get_complaint_statistics", '{"category":"all","lookback_days":true}'),
            ToolCall("get_complaint_statistics", '{"category":"all","lookback_days":91}'),
            ToolCall("get_complaint_statistics", '{"category":"all","lookback_days":1,"sql":"DROP"}'),
            ToolCall("get_historical_feedback", '{"category":"cold_food; DROP TABLE complaints","lookback_days":30}'),
            ToolCall("compare_complaint_trends", '{"category":"cold_food","category":"all"}'),
        )
        for call in invalid:
            with self.subTest(name=call.name), self.assertRaises(ReportError):
                dispatch(None, call, as_of=AS_OF, threshold=2)
        planner = Mock()
        planner.select_tools.return_value = (invalid[0], invalid[1])
        with self.assertRaisesRegex(ReportError, "Only one"):
            self.run_question(QUESTIONS[0], planner)
        planner.generate.assert_not_called()
        planner.reset_mock()
        with self.assertRaisesRegex(ReportError, "Remove credentials"):
            self.run_question("Do not send gsk_dummy_canary", planner)
        planner.select_tools.assert_not_called()

    def test_database_failure_and_fabricated_final_response_are_rejected(self):
        with closing(sqlite3.connect(":memory:")) as missing:
            with self.assertRaisesRegex(ReportError, "could not complete"):
                dispatch(missing, ToolCall("compare_complaint_trends", '{"category":"oily_food"}'),
                         as_of=AS_OF, threshold=2)
        provider = SimulatedPlanner(ToolCall(
            "get_historical_feedback", '{"category":"cold_food","lookback_days":30}',
        ), fabricate=True)
        with self.assertRaisesRegex(ReportError, "statistics do not match"):
            self.run_question(QUESTIONS[0], provider)

    def test_real_sdk_separates_selection_and_synthesis_without_network(self):
        import httpx
        import openai

        original = openai.OpenAI
        payloads = []
        activity_file = self.directory / "activity.jsonl"
        activity = ApiActivity(activity_file, live=True, investigation=True)

        def reply(request):
            payload = json.loads(request.content)
            payloads.append(payload)
            self.assertEqual(request.url.path, "/openai/v1/chat/completions")
            if len(payloads) == 1:
                self.assertIn("tools", payload)
                self.assertNotIn("response_format", payload)
                self.assertFalse(payload["parallel_tool_calls"])
                message = {"role": "assistant", "tool_calls": [{
                    "id": "offline_call", "type": "function", "function": {
                        "name": "get_historical_feedback",
                        "arguments": '{"category":"cold_food","lookback_days":30}',
                    },
                }]}
                reason = "tool_calls"
            else:
                self.assertEqual(len(payloads), 2)
                self.assertNotIn("tools", payload)
                self.assertTrue(payload["response_format"]["json_schema"]["strict"])
                messages = payload["messages"]
                message = {"role": "assistant", "content": MockTextProvider().generate(
                    instructions=messages[0]["content"], evidence=messages[1]["content"],
                    schema=payload["response_format"]["json_schema"]["schema"],
                )}
                reason = "stop"
            return httpx.Response(200, json={
                "id": "offline", "object": "chat.completion", "created": 0, "model": DEFAULT_MODEL,
                "choices": [{"index": 0, "finish_reason": reason, "message": message}],
            })

        clients = []

        def factory(**kwargs):
            self.assertEqual(kwargs["max_retries"], 0)
            http = httpx.Client(transport=httpx.MockTransport(reply))
            clients.append(http)
            return original(http_client=http, **kwargs)

        with (
            patch.object(openai, "OpenAI", side_effect=factory),
            patch.dict(os.environ, {"GROQ_API_KEY": "fixture-never-log"}, clear=True),
            patch("groq_provider.ENV_FILE") as env_file,
        ):
            env_file.is_file.return_value = False
            provider = GroqProvider(verified_model=DEFAULT_MODEL, approved=True, activity=activity)
            result = self.run_question(QUESTIONS[0], provider, activity)
        self.assertEqual(result.draft.total, 3)
        self.assertEqual(len(clients), 2)
        log = activity_file.read_text(encoding="utf-8")
        self.assertNotIn("fixture-never-log", log)
        self.assertNotIn(QUESTIONS[0], log)
        self.assertNotIn("2026-11-29", log)
        first, tool, final = [json.loads(line) for line in log.splitlines()]
        self.assertEqual((first["stage"], tool["tool"], final["stage"]),
                         ("tool_selection", "get_historical_feedback", "structured_report"))
        self.assertEqual(len({first["report_id"], tool["report_id"], final["report_id"]}), 1)

    def test_cli_investigation_defaults_to_mock_and_live_requires_two_call_approval(self):
        app = Path(__file__).with_name("messmind.py")
        base = [sys.executable, "-B", str(app), "--db", str(self.db), "investigate",
                QUESTIONS[1], "--as-of", AS_OF.isoformat()]
        result = subprocess.run(base, check=True, capture_output=True, text=True)
        self.assertEqual(json.loads(result.stdout)["mode"], "mock")
        refused = subprocess.run(base + ["--live", "--verified-model", DEFAULT_MODEL],
                                 capture_output=True, text=True)
        self.assertEqual(refused.returncode, 2)
        self.assertIn("approval for up to two", refused.stderr)
