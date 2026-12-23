"""Exercise adaptive decisions, budgets, and the SDK path without network I/O."""

from contextlib import closing
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from agent_demo import BudgetProbe, QUESTION, READ, ScriptedAgent
from agent_runtime import AgentLimits, HISTORY, MockAgentProvider, NEUTRAL, STATISTICS, TREND, run_agent
from api_activity import ApiActivity
from complaint_tools import dispatch
from groq_provider import DEFAULT_MODEL, GroqProvider
from investigation import open_read_only
from llm_report import MockTextProvider, ReportError
from messmind import open_database
from planning_budget import Budget, Limits
from tool_demo import AS_OF, seed_investigation


class AgentRuntimeTests(unittest.TestCase):
    def setUp(self):
        self.folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.db = self.folder / "fixture.sqlite3"
        with open_database(self.db) as connection:
            connection.execute("PRAGMA journal_mode=WAL")
            seed_investigation(connection)
        self.connection = self.enterContext(open_read_only(self.db, timeout=0))

    def run_case(self, provider=None, *, limits=None, as_of=AS_OF, activity=None):
        budget = provider.budget if provider is not None else Budget(limits or AgentLimits())
        provider = provider if provider is not None else MockAgentProvider(budget)
        result = run_agent(self.connection, provider, question=QUESTION, as_of=as_of,
                           threshold=2, budget=budget, activity=activity)
        return result, budget

    def test_cold_food_goal_stops_after_sufficient_verified_evidence(self):
        result, budget = self.run_case()
        self.assertEqual(result.status, "completed")
        self.assertEqual([step.tool for step in result.trace], [STATISTICS, HISTORY, TREND, None])
        self.assertEqual(result.trace[-1].missing_goals, ())
        self.assertEqual(result.trace[-1].outcome, "goal_met")
        trend = result.trace[2].observation.details
        self.assertEqual((trend["previous_count"], trend["recent_count"]), (1, 2))
        self.assertEqual((budget.tool_calls, budget.api_calls), (3, 5))
        self.assertIn("increased", result.draft.summary)
        self.assertIn("holding temperatures", result.draft.recommendations[0])

    def test_empty_initial_result_changes_the_next_tool(self):
        result, budget = self.run_case(MockAgentProvider(Budget(AgentLimits()), start_narrow=True))
        self.assertEqual(result.status, "completed")
        first, second = result.trace[:2]
        self.assertEqual((first.tool, first.arguments["lookback_days"], first.outcome),
                         (STATISTICS, 1, "missing_information"))
        self.assertEqual((second.tool, second.outcome), (HISTORY, "observed"))
        self.assertEqual((budget.tool_calls, budget.api_calls), (4, 6))

    def test_failed_read_can_replan_within_recovery_limit(self):
        attempts = []

        def flaky_read(connection, call, **kwargs):
            attempts.append(call.name)
            if len(attempts) == 1:
                raise ReportError("Fixture read failure.")
            return dispatch(connection, call, **kwargs)

        with patch("agent_runtime.dispatch", side_effect=flaky_read):
            result, _ = self.run_case()
        self.assertEqual(result.status, "completed")
        self.assertEqual(result.trace[0].outcome, "tool_failed")
        self.assertEqual(attempts[:2], [STATISTICS, HISTORY])
        with patch("agent_runtime.dispatch", side_effect=ReportError("Fixture read failure.")):
            result, budget = self.run_case(limits=AgentLimits(recoveries=1))
        self.assertEqual((result.status, budget.tool_calls, result.draft), ("incomplete", 2, None))
        self.assertIn("recovery limit", result.message)

    def test_repeated_call_preserves_partial_observation(self):
        provider = ScriptedAgent(Budget(AgentLimits()), READ, READ)
        result, budget = self.run_case(provider)
        self.assertEqual((result.status, budget.tool_calls, result.draft), ("incomplete", 1, None))
        self.assertEqual(result.trace[-1].outcome, "repeated_call_blocked")
        self.assertEqual(result.trace[0].observation.rows[0][1], 3)

    def test_invalid_tool_or_scope_and_premature_finish_cannot_execute(self):
        cases = (
            ({**READ, "tool": "execute_sql"}, "not authorized"),
            ({**READ, "arguments": {**READ["arguments"], "category": "all"}}, "outside"),
            ({**READ, "arguments": {**READ["arguments"], "lookback_days": 91}}, "lookback"),
            ({"action": "finish", "tool": "", "arguments": NEUTRAL}, "before the required"),
        )
        for action, expected in cases:
            with self.subTest(expected=expected), patch("agent_runtime.dispatch") as tool:
                result, budget = self.run_case(ScriptedAgent(Budget(AgentLimits()), action))
                self.assertIn(expected, result.message)
                self.assertEqual(budget.tool_calls, 0)
                tool.assert_not_called()

    def test_proposed_extra_read_is_not_run_after_goal_is_met(self):
        history = {**READ, "tool": HISTORY}
        trend = {**READ, "tool": TREND, "arguments": {
            "category": "cold_food", "lookback_days": 0, "period": "week",
        }}
        result, budget = self.run_case(ScriptedAgent(Budget(AgentLimits()), READ, history, trend, READ))
        self.assertEqual((result.status, budget.tool_calls), ("completed", 3))
        self.assertEqual(result.trace[-1].outcome, "goal_met")

    def test_iteration_tool_api_token_cost_and_time_limits_are_enforced(self):
        result, budget = self.run_case(limits=AgentLimits(iterations=1))
        self.assertIn("iteration limit", result.message)
        self.assertEqual(budget.tool_calls, 1)
        result, budget = self.run_case(limits=AgentLimits(tool_calls=1))
        self.assertEqual((budget.api_calls, budget.tool_calls), (1, 1))
        self.assertIn("tool-call budget", result.message)
        result, budget = self.run_case(limits=AgentLimits(api_calls=3))
        self.assertEqual((result.status, result.evidence_sufficient, result.draft), ("incomplete", True, None))
        self.assertEqual(budget.api_calls, 3)
        result, budget = self.run_case(limits=AgentLimits(seconds=0))
        self.assertEqual((budget.api_calls, budget.tool_calls), (0, 0))
        self.assertIn("time budget", result.message)
        for limits, message in ((AgentLimits(tokens=0), "token budget"),
                                (AgentLimits(cost_microusd=0), "cost budget")):
            with self.subTest(message=message):
                result, budget = self.run_case(BudgetProbe(Budget(limits)))
                self.assertIn(message, result.message)
                self.assertEqual((budget.api_calls, budget.tool_calls), (0, 0))
        with self.assertRaisesRegex(ReportError, "API calls"):
            Limits(api_calls=3)

    def test_one_snapshot_covers_decisions_and_reads(self):
        reads = 0

        def interleave(connection, call, **kwargs):
            nonlocal reads
            result = dispatch(connection, call, **kwargs)
            reads += 1
            if reads == 1:
                with closing(sqlite3.connect(self.db)) as writer, writer:
                    writer.execute("INSERT INTO complaints (category, recorded_at) VALUES (?, ?)",
                                   ("cold_food", "2026-12-07T23:00:00Z"))
            return result

        with patch("agent_runtime.dispatch", side_effect=interleave):
            result, _ = self.run_case()
        self.assertEqual(result.trace[2].observation.details["recent_count"], 2)
        self.assertEqual(self.connection.execute("SELECT count(*) FROM complaints").fetchone()[0], 9)

    def test_sdk_wire_behavior_is_budgeted_and_logs_are_safe(self):
        import httpx
        import openai

        sdk = openai.OpenAI
        calls = []
        simulator = MockAgentProvider(Budget(AgentLimits()))

        def reply(request):
            payload = json.loads(request.content)
            self.assertNotIn("tools", payload)
            self.assertEqual(payload["reasoning_format"], "hidden")
            schema = payload["response_format"]["json_schema"]
            calls.append(schema["name"])
            messages = payload["messages"]
            context = {"instructions": messages[0]["content"], "evidence": messages[1]["content"],
                       "schema": schema["schema"]}
            content = (simulator.choose_action(**context) if schema["name"] == "messmind_action"
                       else MockTextProvider().generate(**context))
            return httpx.Response(200, json={
                "id": "offline", "object": "chat.completion", "created": 0, "model": DEFAULT_MODEL,
                "choices": [{"index": 0, "finish_reason": "stop",
                             "message": {"role": "assistant", "content": content}}],
                "usage": {"prompt_tokens": 400, "completion_tokens": 200, "total_tokens": 600},
            })

        def factory(**kwargs):
            self.assertEqual(kwargs["max_retries"], 0)
            return sdk(http_client=httpx.Client(transport=httpx.MockTransport(reply)), **kwargs)

        activity_path = self.folder / "activity.jsonl"
        activity = ApiActivity(activity_path, live=True, agent=True)
        with (
            patch.object(openai, "OpenAI", side_effect=factory),
            patch.dict(os.environ, {"GROQ_API_KEY": "fixture-do-not-log"}, clear=True),
            patch("groq_provider.ENV_FILE") as env_file,
        ):
            env_file.is_file.return_value = False
            budget = Budget(AgentLimits())
            provider = GroqProvider(verified_model=DEFAULT_MODEL, approved=True, activity=activity, budget=budget)
            result = run_agent(self.connection, provider, question=QUESTION, as_of=AS_OF,
                               threshold=2, budget=budget, activity=activity)
        self.assertEqual(result.status, "completed", result.message)
        self.assertEqual(calls, ["messmind_action"] * 4 + ["messmind_report"])
        self.assertEqual((budget.api_calls, budget.tokens, budget.cost_microusd), (5, 3000, 700))
        log = activity_path.read_text(encoding="utf-8")
        for private in (QUESTION, "fixture-do-not-log", "2026-11-29", "lookback_days"):
            self.assertNotIn(private, log)
        events = [json.loads(line) for line in log.splitlines()]
        self.assertEqual(len({event["report_id"] for event in events}), 1)
        self.assertEqual(sum(event.get("stage") == "agent_decision" for event in events), 4)

    def test_cli_is_mock_by_default_and_live_requires_explicit_approval(self):
        app = Path(__file__).with_name("messmind.py")
        args = [sys.executable, "-B", str(app), "--db", str(self.db), "agent-investigate",
                QUESTION, "--as-of", AS_OF.isoformat()]
        run = subprocess.run(args, check=True, capture_output=True, text=True)
        self.assertEqual(json.loads(run.stdout)["mode"], "mock")
        refused = subprocess.run(args + ["--live"], capture_output=True, text=True)
        self.assertEqual(refused.returncode, 2)
        self.assertIn("explicit request approval", refused.stderr)
