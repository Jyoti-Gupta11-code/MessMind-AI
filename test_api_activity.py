"""Exercise the live-mode policy using only simulated SDK transport."""

from contextlib import ExitStack
from datetime import datetime, timedelta, timezone
from email.utils import format_datetime
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from api_activity import ApiActivity
from groq_provider import DEFAULT_MODEL, GroqProvider, retry_after_seconds
from llm_report import REPORT_SCHEMA, ReportError


class ApiPolicyTests(unittest.TestCase):
    def setUp(self):
        self.directory = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.log = self.directory / "api_activity.jsonl"
        self.activity = ApiActivity(self.log, live=True)
        self.enterContext(patch.dict(os.environ, {"GROQ_API_KEY": "fixture-private-key"}, clear=True))
        self.env_file = self.enterContext(patch("groq_provider.ENV_FILE"))
        self.env_file.is_file.return_value = False
        self.sleep = self.enterContext(patch("groq_provider.time.sleep"))

    def simulate(self, *replies, retries=0):
        import httpx
        import openai

        sdk = openai.OpenAI
        self.calls = []
        factory_options = []

        def respond(request):
            self.calls.append(request)
            reply = replies[len(self.calls) - 1]
            if reply is None:
                raise httpx.ReadTimeout("fixture-private-key", request=request)
            if isinstance(reply, tuple):
                status, headers = reply
                return httpx.Response(status, headers=headers, json={"error": {"message": "fixture-private-key"}})
            return httpx.Response(200, json={
                "id": "offline", "created": 0, "object": "chat.completion", "model": DEFAULT_MODEL,
                "choices": [{"index": 0, "finish_reason": "stop",
                             "message": {"role": "assistant", "content": "fixture-output"}}],
                "usage": {"prompt_tokens": 369, "completion_tokens": 160, "total_tokens": 529},
            })

        with ExitStack() as stack:
            http = stack.enter_context(httpx.Client(transport=httpx.MockTransport(respond)))

            def client(**settings):
                factory_options.append((settings["timeout"], settings["max_retries"]))
                return sdk(http_client=http, **settings)

            stack.enter_context(patch.object(openai, "OpenAI", side_effect=client))
            provider = GroqProvider(
                verified_model=DEFAULT_MODEL, approved=True, max_retries=retries, activity=self.activity,
            )
            result = provider.generate(instructions="fixture-prompt", evidence="fixture-student", schema=REPORT_SCHEMA)
        return result, factory_options

    def events(self):
        return [json.loads(line) for line in self.log.read_text(encoding="utf-8").splitlines()]

    def test_success_records_only_safe_metadata_and_verified_cost(self):
        self.assertEqual(self.simulate(True, retries=0), ("fixture-output", [(30, 0)]))
        event, = self.events()
        self.assertEqual((event["input_tokens"], event["output_tokens"], event["total_tokens"]), (369, 160, 529))
        self.assertEqual(event["estimated_cost_usd"], 0.00012033)
        self.assertGreaterEqual(event["latency_ms"], 0)
        self.assertEqual(event["mode"], "live")
        self.assertNotIn("fixture-", self.log.read_text(encoding="utf-8"))

    def test_configured_timeout_and_pricing(self):
        with patch.dict(os.environ, {
            "GROQ_TIMEOUT_SECONDS": "12.5", "GROQ_INPUT_USD_PER_MILLION": "1",
            "GROQ_OUTPUT_USD_PER_MILLION": "2",
        }):
            self.assertEqual(self.simulate(True)[1], [(12.5, 0)])
        self.assertEqual(self.events()[0]["estimated_cost_usd"], 0.000689)

    def test_rate_limit_honors_retry_after_and_then_succeeds(self):
        self.simulate((429, {"Retry-After": "3"}), True, retries=1)
        self.sleep.assert_called_once_with(3)
        first, second = self.events()
        self.assertEqual((first["outcome"], first["retry_after_seconds"]), ("rate_limited", 3))
        self.assertEqual((second["attempt"], second["http_status"]), (2, 200))

    def test_rate_limits_back_off_exponentially_and_stop_at_retry_limit(self):
        with self.assertRaisesRegex(ReportError, "rate limit"):
            self.simulate((429, {}), (429, {}), (429, {}), retries=2)
        self.assertEqual([call.args[0] for call in self.sleep.call_args_list], [1, 2])
        self.assertEqual([event["attempt"] for event in self.events()], [1, 2, 3])

    def test_long_retry_after_does_not_send_an_early_retry(self):
        with self.assertRaisesRegex(ReportError, "rate limit"):
            self.simulate((429, {"Retry-After": "60"}), retries=1)
        self.assertEqual(len(self.calls), 1)
        self.sleep.assert_not_called()

    def test_auth_server_and_timeout_fail_without_retries_even_with_budget(self):
        for reply, message in (
            ((401, {}), "authentication"), ((403, {}), "authentication"),
            ((503, {}), "HTTP 503"), (None, "timed out"),
        ):
            with self.subTest(message=message), self.assertRaisesRegex(ReportError, message):
                self.simulate(reply, retries=3)
            self.assertEqual(len(self.calls), 1)
        self.sleep.assert_not_called()
        self.assertEqual([event["outcome"] for event in self.events()],
                         ["access_denied", "access_denied", "http_error", "timeout"])
        self.assertNotIn("fixture-private-key", self.log.read_text(encoding="utf-8"))

    def test_invalid_settings_fail_before_request(self):
        with patch.dict(os.environ, {"GROQ_TIMEOUT_SECONDS": "nan"}):
            with self.assertRaisesRegex(ReportError, "GROQ_TIMEOUT_SECONDS"):
                GroqProvider(verified_model=DEFAULT_MODEL, approved=True)
        with self.assertRaisesRegex(ReportError, "Retry limit"):
            GroqProvider(verified_model=DEFAULT_MODEL, approved=True, max_retries=4)
        self.assertFalse(self.log.exists())

    def test_retry_after_accepts_an_http_date(self):
        now = datetime(2026, 12, 8, tzinfo=timezone.utc)
        with patch("groq_provider.datetime") as clock:
            clock.now.return_value = now
            self.assertEqual(retry_after_seconds(format_datetime(now + timedelta(seconds=7), usegmt=True)), 7)
            self.assertIsNone(retry_after_seconds("malformed"))

    def test_cli_defaults_to_mock_and_requires_explicit_live_retry_approval(self):
        app = Path(__file__).with_name("messmind.py")
        command = [sys.executable, "-B", str(app), "--db", str(self.directory / "demo.sqlite3")]
        subprocess.run(command + ["seed-demo"], check=True, capture_output=True)
        mock = subprocess.run(command + ["report"], check=True, capture_output=True, text=True)
        self.assertIn("offline mock", mock.stdout)
        event, = self.events()
        self.assertEqual((event["mode"], event["outcome"]), ("mock", "validated"))
        self.assertNotIn("estimated_cost_usd", event)
        gate = subprocess.run(command + ["report", "--live", "--max-retries", "1"],
                              capture_output=True, text=True)
        self.assertEqual(gate.returncode, 2)
        self.assertIn("requires --live and --approve-paid-request", gate.stderr)
