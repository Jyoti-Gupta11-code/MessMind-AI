"""Write an allowlist of operational facts to a local JSON Lines file."""

from datetime import datetime, timezone
import json
from uuid import uuid4

from report_prompts import (
    AGENT_PROMPT_VERSION, DEFAULT_STRATEGY, PLAN_PROMPT_VERSION, PROMPT_TEMPLATES,
    PROMPT_VERSION, TOOL_PROMPT_VERSION,
)
from structured_report import SCHEMA_VERSION


class ApiActivity:
    def __init__(self, path, *, live, strategy=DEFAULT_STRATEGY, investigation=False, planning=False, agent=False):
        if strategy not in PROMPT_TEMPLATES:
            raise ValueError("Unknown report prompt strategy.")
        self.path = path
        self.mode = "live" if live else "mock"
        self.report_id = uuid4().hex
        self.strategy = strategy
        self.investigation = investigation
        self.planning = planning
        self.agent = agent

    def attempt(self, *, attempt, outcome, http_status, duration, usage=None,
                prices=None, retry_delay=None, stage="structured_report"):
        counts = {}
        for field, source in (("input_tokens", "prompt_tokens"),
                              ("output_tokens", "completion_tokens"),
                              ("total_tokens", "total_tokens")):
            count = getattr(usage, source, None)
            counts[field] = count if type(count) is int and count >= 0 else None
        cost = None
        if prices is not None and None not in (counts["input_tokens"], counts["output_tokens"]):
            cost = round((counts["input_tokens"] * prices[0] +
                          counts["output_tokens"] * prices[1]) / 1_000_000, 10)
        self._write({
            "event": "api_attempt", "stage": stage, "attempt": attempt, "outcome": outcome,
            "http_status": http_status, "latency_ms": round(duration * 1000, 2),
            "retry_after_seconds": retry_delay, **counts, "estimated_cost_usd": cost,
        })

    def tool(self, *, outcome, duration, name=None):
        self._write({
            "event": "tool", "outcome": outcome, "tool": name,
            "latency_ms": round(duration * 1000, 2),
        })

    def report(self, *, outcome, duration):
        self._write({
            "event": "report", "outcome": outcome, "latency_ms": round(duration * 1000, 2),
        })

    def transition(self, *, iteration, outcome, tool=None):
        self._write({"event": "agent_transition", "iteration": iteration, "outcome": outcome, "tool": tool})

    def _write(self, event):
        record = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "report_id": self.report_id,
            "mode": self.mode,
            "prompt_version": PROMPT_VERSION,
            "prompt_strategy": self.strategy,
            "schema_version": SCHEMA_VERSION,
            **event,
        }
        if self.investigation:
            record["tool_prompt_version"] = TOOL_PROMPT_VERSION
        if self.planning:
            record["plan_prompt_version"] = PLAN_PROMPT_VERSION
        if self.agent:
            record["agent_prompt_version"] = AGENT_PROMPT_VERSION
        with self.path.open("a", encoding="utf-8") as file:
            file.write(json.dumps(record, allow_nan=False) + "\n")
