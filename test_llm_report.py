"""Offline tests for the report contract, transport, and CLI."""

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, Mock, patch

from groq_provider import GroqProvider
from llm_report import MockTextProvider, REPORT_SCHEMA, ReportError, generate_report


MODEL = "openai/gpt-oss-20b"
RESULTS = [("cold_food", 2, True, "in_review"), ("oily_food", 1, False, None)]
APP = Path(__file__).with_name("messmind.py")


class ReportTests(unittest.TestCase):
    def generate(self, provider):
        return generate_report(provider, RESULTS, threshold=2, start=None, end="2026-12-02")

    def test_interface_and_evidence(self):
        provider = Mock(spec=MockTextProvider)
        provider.generate.side_effect = MockTextProvider().generate
        report = self.generate(provider)
        sent = provider.generate.call_args.kwargs
        facts = json.loads(sent["evidence"])
        self.assertEqual(facts, {
            "total": 3, "threshold": 2, "utc_start": None, "utc_end": "2026-12-02",
            "review_statuses": {"cold_food": "in_review", "oily_food": "none"},
            "categories": [
                {"category": "cold_food", "count": 2, "flagged": True},
                {"category": "oily_food", "count": 1, "flagged": False},
            ],
        })
        self.assertEqual(sent["schema"], REPORT_SCHEMA)
        self.assertIn("holding temperatures", report.recommendations[0])

    def test_rejects_invalid_structure_and_statistics(self):
        mutations = {
            "total": lambda response: response.update(total=4),
            "count": lambda response: response["categories"][0].update(count=3),
            "flag": lambda response: response["categories"][1].update(flagged=True),
            "integer instead of boolean": lambda response: response["categories"][0].update(flagged=1),
            "boolean instead of integer": lambda response: response["categories"][1].update(count=True),
            "duplicate": lambda response: response["categories"].__setitem__(1, response["categories"][0]),
            "missing": lambda response: response["categories"].pop(),
            "unexpected field": lambda response: response.update(published=True),
            "claim with number": lambda response: response.update(summary="There were 99 reports."),
            "empty actions": lambda response: response.update(recommendations=[]),
        }
        for case, mutate in mutations.items():
            with self.subTest(case=case):
                def response(**kwargs):
                    document = json.loads(MockTextProvider().generate(**kwargs))
                    mutate(document)
                    return json.dumps(document)

                with self.assertRaises(ReportError):
                    self.generate(Mock(generate=response))
        with self.assertRaisesRegex(ReportError, "not valid JSON"):
            self.generate(Mock(generate=Mock(return_value="not JSON")))

    def test_provider_is_not_called_for_excessive_evidence(self):
        provider = Mock()
        with self.assertRaisesRegex(ReportError, "size limit"):
            generate_report(provider, [("x" * 8000, 1, False, None)],
                            threshold=2, start=None, end=None)
        provider.generate.assert_not_called()


class GroqAdapterTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict(
            os.environ, {"GROQ_API_KEY": "unit-test-placeholder", "GROQ_MODEL": MODEL},
        ))
        self.env_file = self.enterContext(patch("groq_provider.ENV_FILE"))
        self.env_file.is_file.return_value = False

        class SDKError(Exception):
            pass

        class StatusError(SDKError):
            def __init__(self, status_code):
                super().__init__("sensitive response body")
                self.status_code = status_code

        self.sdk = SimpleNamespace(
            OpenAI=MagicMock(), OpenAIError=SDKError, APIStatusError=StatusError,
            APITimeoutError=type("APITimeoutError", (SDKError,), {}),
            APIConnectionError=type("APIConnectionError", (SDKError,), {}),
            RateLimitError=type("RateLimitError", (StatusError,), {}),
            AuthenticationError=type("AuthenticationError", (StatusError,), {}),
            PermissionDeniedError=type("PermissionDeniedError", (StatusError,), {}),
        )
        self.enterContext(patch.dict(sys.modules, {"openai": self.sdk}))
        self.client = self.sdk.OpenAI.return_value.__enter__.return_value
        self.create = self.client.chat.completions.create

    def test_explicit_approval_and_model_confirmation(self):
        with self.assertRaisesRegex(ReportError, "explicit approval"):
            GroqProvider(verified_model=MODEL)
        with self.assertRaisesRegex(ReportError, "Confirm the exact"):
            GroqProvider(verified_model="different-model", approved=True)
        self.sdk.OpenAI.assert_not_called()

    def test_missing_key_and_default_model(self):
        with patch.dict(os.environ, {"GROQ_API_KEY": ""}):
            with self.assertRaisesRegex(ReportError, "GROQ_API_KEY is missing"):
                GroqProvider(verified_model=MODEL, approved=True)
        with patch.dict(os.environ, {"GROQ_MODEL": ""}):
            GroqProvider(verified_model=MODEL, approved=True)
        self.sdk.OpenAI.assert_not_called()

    def test_dotenv_config_and_process_precedence(self):
        self.env_file.is_file.return_value = True
        load = Mock(return_value={"GROQ_API_KEY": "fixture-file-key", "GROQ_MODEL": "fixture-model"})
        with patch.dict(sys.modules, {"dotenv": SimpleNamespace(dotenv_values=load)}):
            with patch.dict(os.environ, {"GROQ_MODEL": MODEL}):
                self.completion()
                self.generate()
                self.assertEqual(self.sdk.OpenAI.call_args.kwargs["api_key"], "unit-test-placeholder")
            with patch.dict(os.environ, {}, clear=True):
                self.generate(verified_model="fixture-model")
                self.assertEqual(self.sdk.OpenAI.call_args.kwargs["api_key"], "fixture-file-key")
                self.assertEqual(self.create.call_args.kwargs["model"], "fixture-model")
        self.assertEqual(load.call_args.kwargs["interpolate"], False)

    def test_translates_request_and_reads_chat_completion(self):
        self.completion()
        self.assertEqual(self.generate(), "{}")
        self.sdk.OpenAI.assert_called_once_with(
            base_url="https://api.groq.com/openai/v1", api_key="unit-test-placeholder",
            timeout=30.0, max_retries=0,
        )
        payload = self.create.call_args.kwargs
        self.assertEqual(payload["model"], MODEL)
        self.assertEqual(payload["response_format"], {
            "type": "json_schema",
            "json_schema": {"name": "messmind_report", "schema": REPORT_SCHEMA, "strict": True},
        })
        self.assertEqual(payload["messages"][1], {"role": "user", "content": "{}"})
        self.assertEqual(payload["max_completion_tokens"], 4096)
        self.sdk.OpenAI.return_value.__exit__.assert_called_once()

    def test_sdk_errors_are_sanitized_and_not_retried(self):
        for error, expected in (
            (self.sdk.RateLimitError(429), "rate limit"),
            (self.sdk.APIStatusError(503), "HTTP 503"),
            (self.sdk.AuthenticationError(401), "authentication"),
            (self.sdk.PermissionDeniedError(403), "authentication"),
            (self.sdk.APIStatusError(504), "timed out"),
            (self.sdk.APITimeoutError("sensitive response body"), "timed out"),
            (self.sdk.APIConnectionError("sensitive response body"), "Could not connect"),
        ):
            with self.subTest(error=type(error)):
                self.create.reset_mock()
                self.create.side_effect = error
                with self.assertRaisesRegex(ReportError, expected) as failure:
                    self.generate()
                self.assertNotIn("sensitive response body", str(failure.exception))
                self.create.assert_called_once()

    def test_incomplete_and_invalid_chat_completions(self):
        self.create.return_value = SimpleNamespace(choices=[])
        with self.assertRaisesRegex(ReportError, "invalid API response"):
            self.generate()
        self.completion(finish_reason="length")
        with self.assertRaisesRegex(ReportError, "did not complete"):
            self.generate()
        self.completion(content=None)
        with self.assertRaisesRegex(ReportError, "no usable"):
            self.generate()

    def completion(self, finish_reason="stop", content="{}"):
        self.create.return_value = SimpleNamespace(choices=[
            SimpleNamespace(finish_reason=finish_reason, message=SimpleNamespace(content=content)),
        ])

    def generate(self, verified_model=MODEL):
        return GroqProvider(verified_model=verified_model, approved=True).generate(
            instructions="Test", evidence="{}", schema=REPORT_SCHEMA,
        )

class ReportCLITests(unittest.TestCase):
    def test_empty_mock_filtered_report_and_live_gate(self):
        with tempfile.TemporaryDirectory() as directory:
            db = Path(directory) / "cli.sqlite3"
            command = [sys.executable, "-B", str(APP), "--db", str(db)]
            environment = {name: value for name, value in os.environ.items()
                           if name not in ("GROQ_MODEL", "GROQ_API_KEY")}

            def run(*args):
                return subprocess.run([*command, *args], capture_output=True, text=True,
                                      env=environment, timeout=10)

            self.assertIn("No complaints", run("report").stdout)
            self.assertEqual(run("seed-demo").returncode, 0)
            before = db.read_bytes()
            report = run("report", "--start", "2026-12-02", "--end", "2026-12-02")
            self.assertEqual(report.returncode, 0, report.stderr)
            self.assertIn("Verified complaint total: 2", report.stdout)
            self.assertIn("offline mock", report.stdout)
            self.assertNotIn("FLAGGED", report.stdout)
            self.assertEqual(db.read_bytes(), before)
            refused = run("report", "--live", "--verified-model", MODEL)
            self.assertEqual(refused.returncode, 2)
            self.assertIn("explicit approval", refused.stderr)

class InstalledSDKTests(unittest.TestCase):
    def test_real_sdk_serializes_groq_request_without_network(self):
        try:
            import httpx
            import openai
        except ImportError:
            self.skipTest("Live SDK is not installed in this Python environment.")

        def handle(request):
            self.assertEqual(str(request.url), "https://api.groq.com/openai/v1/chat/completions")
            self.assertEqual(request.headers["Authorization"], "Bearer unit-test-placeholder")
            payload = json.loads(request.content)
            self.assertEqual(payload["model"], MODEL)
            self.assertTrue(payload["response_format"]["json_schema"]["strict"])
            return httpx.Response(200, json={
                "id": "offline-test", "object": "chat.completion", "created": 0,
                "model": MODEL,
                "choices": [{"index": 0, "finish_reason": "stop",
                             "message": {"role": "assistant", "content": "{}"}}],
            })

        sdk_client = openai.OpenAI
        transport = httpx.MockTransport(handle)
        with (
            httpx.Client(transport=transport) as http,
            patch.object(openai, "OpenAI", side_effect=lambda **kwargs: sdk_client(http_client=http, **kwargs)),
            patch.dict(os.environ, {"GROQ_API_KEY": "unit-test-placeholder", "GROQ_MODEL": MODEL}),
            patch("groq_provider.ENV_FILE") as env_file,
        ):
            env_file.is_file.return_value = False
            provider = GroqProvider(verified_model=MODEL, approved=True)
            self.assertEqual(provider.generate(instructions="Test", evidence="{}", schema=REPORT_SCHEMA), "{}")
