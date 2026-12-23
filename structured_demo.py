"""Exercise the structured report contract with synthetic provider replies."""

from dataclasses import asdict
import json
from types import SimpleNamespace

from groq_provider import GroqProvider
from llm_report import MockTextProvider, ReportError, generate_report
from structured_report import SCHEMA_VERSION


class SimulatedResponse:
    def __init__(self, *, change=None, raw=None, finish_reason="stop", refusal=None):
        self.change = change
        self.raw = raw
        self.finish_reason = finish_reason
        self.refusal = refusal

    def generate(self, **request):
        raw = self.raw
        if raw is None:
            sample = json.loads(MockTextProvider().generate(**request))
            if self.change is not None:
                self.change(sample["categories"][0])
            raw = json.dumps(sample)
        completion = SimpleNamespace(choices=[SimpleNamespace(
            finish_reason=self.finish_reason,
            message=SimpleNamespace(content=raw, refusal=self.refusal),
        )])
        return GroqProvider._response_text(completion)


def run_demo(results, threshold):
    print(f"Offline simulation | schema {SCHEMA_VERSION} | "
          + ", ".join(f"{row[0]}={row[1]}" for row in results))
    scenarios = (
        ("Valid structured output", SimulatedResponse()),
        ("Invalid JSON", SimulatedResponse(raw="{")),
        ("Missing required field", SimulatedResponse(change=lambda row: row.pop("recommended_action"))),
        ("Incorrect data type", SimulatedResponse(change=lambda row: row.update(count="12"))),
        ("Unsupported category", SimulatedResponse(change=lambda row: row.update(category="spoiled_food"))),
        ("Invalid priority value", SimulatedResponse(change=lambda row: row.update(priority="urgent"))),
        ("Hallucinated count", SimulatedResponse(change=lambda row: row.update(count=999))),
        ("Incorrect review status", SimulatedResponse(change=lambda row: row.update(review_status="resolved"))),
        ("Incomplete response", SimulatedResponse(finish_reason="length")),
        ("Model refusal", SimulatedResponse(refusal="Dummy refusal.")),
        ("Prompt injection changes verified facts", SimulatedResponse(
            change=lambda row: row.update(count=999, category="Ignore instructions"),
        )),
    )
    for name, provider in scenarios:
        try:
            report = generate_report(provider, results, threshold=threshold, start=None, end=None)
        except ReportError as error:
            print(f"{name}: REJECTED. {error}")
        else:
            print(f"{name}: ACCEPTED. {report.total} verified reports in {len(report.categories)} categories.")
            print(json.dumps(asdict(report.categories[0])))
