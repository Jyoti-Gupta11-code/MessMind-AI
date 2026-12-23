"""Groq Chat Completions adapter using the OpenAI Python SDK."""

from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
import math
import os
from pathlib import Path
import time

from llm_report import ReportError
from complaint_tools import ToolCall


BASE_URL = "https://api.groq.com/openai/v1"
DEFAULT_MODEL = "openai/gpt-oss-20b"
ENV_FILE = Path(__file__).with_name(".env")
MAX_RETRIES = 3
# USD per million tokens, Groq production model list, verified 2026-12-08.
DEFAULT_PRICES = (0.17, 0.36)


def numeric_setting(name, raw, minimum, maximum):
    try:
        value = float(raw)
    except (TypeError, ValueError):
        raise ReportError(f"{name} must be a number from {minimum} to {maximum}.") from None
    if not minimum <= value <= maximum:
        raise ReportError(f"{name} must be a number from {minimum} to {maximum}.")
    return value


def retry_after_seconds(raw):
    if not raw:
        return None
    try:
        delay = float(raw)
        return max(0, delay) if math.isfinite(delay) else None
    except ValueError:
        try:
            deadline = parsedate_to_datetime(raw)
            if deadline.tzinfo is None:
                deadline = deadline.replace(tzinfo=timezone.utc)
            return max(0, (deadline - datetime.now(timezone.utc)).total_seconds())
        except (TypeError, ValueError, OverflowError):
            return None


class GroqProvider:
    def __init__(self, *, verified_model, approved=False, max_retries=0, activity=None, budget=None):
        if not approved:
            raise ReportError("Live Groq requires explicit approval for a potentially paid request.")
        settings = {}
        if ENV_FILE.is_file():
            try:
                from dotenv import dotenv_values
            except ImportError:
                raise ReportError("Install the live dependencies from requirements.txt.") from None
            try:
                settings = dotenv_values(ENV_FILE, interpolate=False, verbose=False)
            except (OSError, UnicodeError):
                raise ReportError("Could not read the local Groq settings file.") from None
        self._key = (os.environ.get("GROQ_API_KEY", settings.get("GROQ_API_KEY")) or "").strip()
        self._model = (
            os.environ.get("GROQ_MODEL", settings.get("GROQ_MODEL")) or ""
        ).strip() or DEFAULT_MODEL
        if not self._key:
            raise ReportError("GROQ_API_KEY is missing.")
        if verified_model != self._model:
            raise ReportError("Confirm the exact Groq model is available to your account in the Groq Console.")
        if type(max_retries) is not int or not 0 <= max_retries <= MAX_RETRIES:
            raise ReportError(f"Retry limit must be an integer from 0 to {MAX_RETRIES}.")
        self._max_retries = max_retries
        self._activity = activity
        self._budget = budget
        if budget is not None and max_retries:
            raise ReportError("Budgeted investigations do not allow API retries.")
        self._timeout = numeric_setting(
            "GROQ_TIMEOUT_SECONDS", os.environ.get("GROQ_TIMEOUT_SECONDS", settings.get("GROQ_TIMEOUT_SECONDS", 30)),
            0.1, 120,
        )
        self._max_retry_wait = numeric_setting(
            "GROQ_MAX_RETRY_WAIT_SECONDS",
            os.environ.get("GROQ_MAX_RETRY_WAIT_SECONDS", settings.get("GROQ_MAX_RETRY_WAIT_SECONDS", 15)),
            0, 60,
        )
        input_rate = os.environ.get("GROQ_INPUT_USD_PER_MILLION", settings.get("GROQ_INPUT_USD_PER_MILLION"))
        output_rate = os.environ.get("GROQ_OUTPUT_USD_PER_MILLION", settings.get("GROQ_OUTPUT_USD_PER_MILLION"))
        if input_rate is None and output_rate is None:
            self._prices = DEFAULT_PRICES if self._model == DEFAULT_MODEL else None
        else:
            self._prices = (
                numeric_setting("GROQ_INPUT_USD_PER_MILLION", input_rate, 0, 10_000),
                numeric_setting("GROQ_OUTPUT_USD_PER_MILLION", output_rate, 0, 10_000),
            )

    def generate(self, *, instructions, evidence, schema):
        completion = self._complete({
            "messages": [
                {"role": "system", "content": instructions},
                {"role": "user", "content": evidence},
            ],
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": "messmind_report", "schema": schema, "strict": True},
            },
            "max_completion_tokens": 4096,
        }, stage="structured_report")
        return self._response_text(completion)

    def create_plan(self, *, instructions, evidence, schema):
        return self._structured_decision(
            instructions=instructions, evidence=evidence, schema=schema,
            name="messmind_plan", stage="plan_creation", completion_limit=1200,
        )

    def choose_action(self, *, instructions, evidence, schema):
        return self._structured_decision(
            instructions=instructions, evidence=evidence, schema=schema,
            name="messmind_action", stage="agent_decision", completion_limit=600,
        )

    def _structured_decision(self, *, instructions, evidence, schema, name, stage, completion_limit):
        completion = self._complete({
            "messages": [
                {"role": "system", "content": instructions},
                {"role": "user", "content": evidence},
            ],
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": name, "schema": schema, "strict": True},
            },
            "max_completion_tokens": completion_limit,
        }, stage=stage)
        return self._response_text(completion)

    def select_tools(self, *, instructions, request, tools):
        completion = self._complete({
            "messages": [
                {"role": "system", "content": instructions},
                {"role": "user", "content": request},
            ],
            "tools": tools,
            "tool_choice": "auto",
            "parallel_tool_calls": False,
            "max_completion_tokens": 800,
        }, stage="tool_selection")
        try:
            choice = completion.choices[0]
            if getattr(choice.message, "refusal", None) or choice.finish_reason == "content_filter":
                raise ReportError("Groq declined tool selection.")
            calls = choice.message.tool_calls or []
            if choice.finish_reason == "stop" and not calls:
                return ()
            if choice.finish_reason != "tool_calls" or len(calls) != 1:
                raise ReportError("Groq did not return one complete tool request.")
            function = calls[0].function
            if calls[0].type != "function" or not isinstance(function.name, str):
                raise ReportError("Groq returned an invalid tool request.")
            return (ToolCall(function.name, function.arguments),)
        except (AttributeError, IndexError, TypeError):
            raise ReportError("Groq returned an invalid tool selection response.") from None

    def _complete(self, payload, *, stage):
        try:
            import openai
        except ImportError:
            raise ReportError("Install the live dependencies from requirements.txt.") from None

        payload = {"model": self._model, **payload}
        timeout = self._timeout
        if self._budget is not None:
            payload["max_completion_tokens"] = min(payload["max_completion_tokens"], 1200)
            payload["extra_body"] = {"reasoning_format": "hidden"}
            reservation = self._budget.reserve_live(payload, self._prices)
            timeout = min(timeout, self._budget.remaining_seconds())

        try:
            with openai.OpenAI(
                base_url=BASE_URL, api_key=self._key, timeout=timeout, max_retries=0,
            ) as client:
                completion = self._request(client, openai, payload, stage=stage)
            if self._budget is not None:
                self._budget.account_live(reservation, getattr(completion, "usage", None), self._prices)
            return completion
        except (openai.OpenAIError, TypeError):
            raise ReportError("Groq request settings are invalid.") from None

    def _request(self, client, openai, payload, *, stage):
        for attempt in range(1, self._max_retries + 2):
            started = time.monotonic()
            retry_delay = None
            try:
                completion = client.chat.completions.create(**payload)
            except openai.APITimeoutError:
                outcome, status, message = "timeout", None, "Groq request timed out."
            except openai.RateLimitError as error:
                outcome, status = "rate_limited", 429
                message = "Groq rate limit reached. Try again later."
                if attempt <= self._max_retries:
                    headers = getattr(getattr(error, "response", None), "headers", {})
                    delay = retry_after_seconds(headers.get("retry-after"))
                    retry_delay = max(2 ** (attempt - 1), delay or 0)
                    if retry_delay > self._max_retry_wait:
                        retry_delay = None
            except (openai.AuthenticationError, openai.PermissionDeniedError) as error:
                outcome, status = "access_denied", error.status_code
                message = "Groq authentication or access failed. Check the key and account permissions."
            except openai.APIStatusError as error:
                status = error.status_code
                if status in (408, 504):
                    outcome, message = "timeout", "Groq request timed out."
                else:
                    outcome, message = "http_error", f"Groq API request failed (HTTP {status})."
            except openai.APIConnectionError:
                outcome, status, message = "connection_error", None, "Could not connect to the Groq API."
            except (openai.OpenAIError, AttributeError, TypeError, ValueError):
                outcome, status = "invalid_response", None
                message = "Groq returned an invalid API response or rejected the request settings."
            else:
                self._record(attempt, started, "response_received", 200, stage=stage,
                             usage=getattr(completion, "usage", None))
                return completion

            self._record(attempt, started, outcome, status, stage=stage, retry_delay=retry_delay)
            if retry_delay is None:
                raise ReportError(message) from None
            time.sleep(retry_delay)

    def _record(self, attempt, started, outcome, status, *, stage, usage=None, retry_delay=None):
        if self._activity is not None:
            self._activity.attempt(
                attempt=attempt, outcome=outcome, http_status=status,
                duration=time.monotonic() - started, usage=usage, prices=self._prices,
                retry_delay=retry_delay, stage=stage,
            )

    @staticmethod
    def _response_text(completion):
        try:
            choice = completion.choices[0]
            if getattr(choice.message, "refusal", None) or choice.finish_reason == "content_filter":
                raise ReportError("Groq declined to produce a report.")
            if choice.finish_reason != "stop":
                raise ReportError("Groq did not complete the report.")
            if getattr(choice.message, "tool_calls", None):
                raise ReportError("Groq proposed a tool during report synthesis.")
            content = choice.message.content
            if not isinstance(content, str) or not content.strip() or len(content) > 128_000:
                raise ReportError("Groq returned no usable report text.")
            return content
        except ReportError:
            raise
        except (AttributeError, IndexError, TypeError, ValueError):
            raise ReportError("Groq returned an invalid API response or rejected the request settings.") from None
