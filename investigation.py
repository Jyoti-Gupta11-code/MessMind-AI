"""One bounded tool-selection step followed by optional structured synthesis."""

from contextlib import closing, contextmanager
from dataclasses import dataclass, replace
from datetime import date
import json
from pathlib import Path
import sqlite3
from time import monotonic

from complaint_tools import Observation, TOOL_REGISTRY, ToolCall, dispatch, tool_definitions
from llm_report import DraftReport, MockTextProvider, ReportError, generate_report
from report_prompts import DEFAULT_STRATEGY, TOOL_SELECTION
from safety_checks import check_question


@contextmanager
def open_read_only(path, *, timeout=2):
    uri = Path(path).resolve().as_uri() + "?mode=ro"
    try:
        connection = sqlite3.connect(uri, uri=True, timeout=timeout)
    except sqlite3.Error:
        raise ReportError("Could not open the SQLite complaint database in read-only mode.") from None
    with closing(connection):
        connection.execute("PRAGMA query_only = ON")
        yield connection


@dataclass(frozen=True)
class Investigation:
    selected_tool: str | None
    observation: Observation | None
    draft: DraftReport | None
    message: str


class MockInvestigationProvider(MockTextProvider):
    """Deterministic routing fixture, independent of any live model."""

    def select_tools(self, *, instructions, request, tools):
        question = json.loads(request)["question"].casefold()
        names = {"cold food": "cold_food", "oily food": "oily_food", "menu": "repeated_menu"}
        category = next((value for text, value in names.items() if text in question), "all")
        if any(term in question for term in ("last week", "trend", "increasing", "decreasing")):
            return (ToolCall("compare_complaint_trends", json.dumps({"category": category})),)
        if "unresolved" in question or "still open" in question:
            name = "get_unresolved_complaints"
        elif category != "all" and ("why" in question or "histor" in question):
            name = "get_historical_feedback"
        elif any(term in question for term in ("recurring", "repeatedly", "repeated complaints")):
            name = "get_recurring_issues"
        elif any(term in question for term in ("count", "statistics", "how many")):
            name = "get_complaint_statistics"
        else:
            return ()
        return (ToolCall(name, json.dumps({"category": category, "lookback_days": 30})),)


def investigate(connection, provider, *, question, as_of, threshold,
                strategy=DEFAULT_STRATEGY, activity=None):
    check_question(question)
    if as_of < date(1900, 1, 1):
        raise ReportError("Investigation cutoff must be on or after 1900-01-01.")
    request = json.dumps({"question": question, "as_of_exclusive_utc": as_of.isoformat()})
    calls = provider.select_tools(instructions=TOOL_SELECTION, request=request, tools=tool_definitions())
    if not calls:
        return Investigation(None, None, None, "No database lookup was selected. No complaint facts were inferred.")
    if len(calls) != 1 or not isinstance(calls[0], ToolCall):
        raise ReportError("Only one registered tool call is allowed per investigation.")

    call = calls[0]
    started = monotonic()
    try:
        result = dispatch(connection, call, as_of=as_of, threshold=threshold)
    except ReportError:
        if activity is not None:
            activity.tool(outcome="rejected", duration=monotonic() - started)
        raise
    if activity is not None:
        activity.tool(outcome="read_completed", duration=monotonic() - started, name=call.name)

    if not result.rows:
        return Investigation(call.name, result, None, "No matching records in the selected report window.")
    draft = generate_report(
        provider, result.rows, threshold=threshold, start=result.start, end=result.end,
        strategy=strategy, tool_observation={"tool": call.name, **result.details},
    )
    if call.name == "compare_complaint_trends":
        direction = result.details["direction"]
        summary = f"Complaint volume {direction} across the compared periods." if direction != "unchanged" else (
            "Complaint volume stayed the same across the compared periods."
        )
        draft = replace(draft, summary=summary)
    return Investigation(call.name, result, draft, "Draft recommendations require staff review.")
