"""Allowlisted complaint tools and the boundary around model-supplied arguments."""

from dataclasses import dataclass
from collections.abc import Callable
from datetime import date, timedelta
import sqlite3
from time import monotonic

from llm_report import KNOWN_REPORT_CATEGORIES
from structured_report import ReportError, enum_schema, object_schema, parse_response


CAT = enum_schema(*sorted(KNOWN_REPORT_CATEGORIES), "all")
WINDOW = object_schema(category=CAT, lookback_days={"type": "integer", "minimum": 1, "maximum": 90})


@dataclass(frozen=True)
class ToolCall:
    name: str
    arguments: str


@dataclass(frozen=True)
class Observation:
    start: str
    end: str
    rows: tuple
    details: dict


@dataclass(frozen=True)
class Tool:
    description: str
    schema: dict
    read: Callable[[sqlite3.Connection, date, date, str, int], Observation]


def bounds(start, end):
    return f"{start.isoformat()}T00:00:00Z", f"{end.isoformat()}T00:00:00Z"


def counts(connection, start, end, category, threshold):
    low, high = bounds(start, end)
    rows = connection.execute("""
        SELECT c.category, count(*), r.status
        FROM complaints AS c LEFT JOIN reviews AS r USING (category)
        WHERE c.recorded_at >= ? AND c.recorded_at < ?
          AND c.category IN (?, ?, ?) AND (? = 'all' OR c.category = ?)
        GROUP BY c.category, r.status
        ORDER BY count(*) DESC, c.category
    """, (low, high, *sorted(KNOWN_REPORT_CATEGORIES), category, category))
    return tuple((name, count, count >= threshold, status) for name, count, status in rows)


def observation(start, end, rows, **details):
    return Observation(start.isoformat(), (end - timedelta(days=1)).isoformat(), rows, details)


def get_complaint_statistics(connection, start, end, category, threshold):
    return observation(start, end, counts(connection, start, end, category, threshold))


def get_historical_feedback(connection, start, end, category, threshold):
    rows = counts(connection, start, end, category, threshold)
    low, high = bounds(start, end)
    recent = connection.execute("""
        SELECT category, substr(recorded_at, 1, 10)
        FROM complaints
        WHERE recorded_at >= ? AND recorded_at < ?
          AND category IN (?, ?, ?) AND (? = 'all' OR category = ?)
        ORDER BY recorded_at DESC, id DESC LIMIT 20
    """, (low, high, *sorted(KNOWN_REPORT_CATEGORIES), category, category))
    records = [{"category": name, "utc_date": day} for name, day in recent]
    return observation(start, end, rows, records=records,
                       records_truncated=sum(row[1] for row in rows) > len(records))


def get_recurring_issues(connection, start, end, category, threshold):
    rows = counts(connection, start, end, category, threshold)
    return observation(start, end, tuple(row for row in rows if row[2]))


def get_unresolved_complaints(connection, start, end, category, threshold):
    rows = counts(connection, start, end, category, threshold)
    unresolved = tuple(
        row for row in rows if row[3] in ("pending", "in_review") or (row[3] is None and row[2])
    )
    return observation(start, end, unresolved)


def compare_complaint_trends(connection, start, end, category, threshold):
    previous_start = start - timedelta(days=7)
    return compare_windows(connection, start, end, previous_start, start, category, threshold)


def compare_windows(connection, start, end, previous_start, previous_end, category, threshold):
    previous_rows = counts(connection, previous_start, previous_end, category, threshold)
    previous = sum(row[1] for row in previous_rows)
    rows = counts(connection, start, end, category, threshold)
    recent = sum(row[1] for row in rows)
    direction = "increased" if recent > previous else "decreased" if recent < previous else "unchanged"
    prior_counts = {row[0]: row[1] for row in previous_rows}
    recent_counts = {row[0]: row[1] for row in rows}
    return observation(start, end, rows, category=category, recent_count=recent,
                       previous_count=previous, previous_start=previous_start.isoformat(),
                       previous_end=(previous_end - timedelta(days=1)).isoformat(), direction=direction,
                       changes={name: recent_counts.get(name, 0) - prior_counts.get(name, 0)
                                for name in sorted(recent_counts.keys() | prior_counts.keys())})


def compare_calendar_months(connection, end, category, threshold):
    first = end.replace(day=1)
    if first == end:
        first = (end - timedelta(days=1)).replace(day=1)
    previous_start = (first - timedelta(days=1)).replace(day=1)
    length = min((end - first).days, (first - previous_start).days)
    span = timedelta(days=length)
    return compare_windows(connection, first, first + span, previous_start, previous_start + span,
                           category, threshold)


TREND = object_schema(category=CAT, period=enum_schema("week", "calendar_month"))
TREND["required"] = ["category"]


TOOL_REGISTRY = {
    "get_complaint_statistics": Tool("Count reports by category over the preceding days.", WINDOW,
                                   get_complaint_statistics),
    "get_historical_feedback": Tool("Retrieve recent dated complaint records and category totals. "
                                    "Use to investigate a reported issue or a possible cause.", WINDOW,
                                    get_historical_feedback),
    "get_recurring_issues": Tool("Return categories that meet the complaint review threshold.", WINDOW,
                                 get_recurring_issues),
    "get_unresolved_complaints": Tool("Find pending or in-review issues, including implicit pending flags.",
                                      WINDOW, get_unresolved_complaints),
    "compare_complaint_trends": Tool(
        "Compare the prior two seven-day periods by default or equal-length calendar-month portions.",
        TREND, compare_complaint_trends,
    ),
}


def tool_definitions():
    return [{"type": "function", "function": {
        "name": name, "description": tool.description, "parameters": tool.schema,
    }} for name, tool in TOOL_REGISTRY.items()]


def validate_tool_arguments(name, arguments):
    tool = TOOL_REGISTRY.get(name) if isinstance(name, str) else None
    if tool is None:
        raise ReportError("The proposed tool is not authorized.")
    if (not isinstance(arguments, dict) or not set(tool.schema["required"]) <= arguments.keys()
            or not arguments.keys() <= tool.schema["properties"].keys()):
        raise ReportError("Invalid tool arguments: missing or extra fields.")
    if arguments["category"] not in CAT["enum"]:
        raise ReportError("Invalid tool arguments: unknown category.")
    days = arguments.get("lookback_days", 7)
    if type(days) is not int or not 1 <= days <= 90:
        raise ReportError("Invalid tool arguments: lookback must be an integer from 1 to 90.")
    if arguments.get("period", "week") not in ("week", "calendar_month"):
        raise ReportError("Invalid tool arguments: unknown comparison period.")
    return tool


def dispatch(connection, call, *, as_of, threshold, deadline=None):
    if not isinstance(call.name, str) or call.name not in TOOL_REGISTRY:
        raise ReportError("The proposed tool is not authorized.")
    if not isinstance(call.arguments, str) or len(call.arguments) > 512:
        raise ReportError("Invalid tool arguments.")
    try:
        arguments = parse_response(call.arguments)
    except ReportError:
        raise ReportError("Invalid tool arguments: expected a JSON object.") from None
    tool = validate_tool_arguments(call.name, arguments)
    category = arguments["category"]
    days = arguments.get("lookback_days", 7)
    ticks = 0

    def limit_query():
        nonlocal ticks
        ticks += 1
        return ticks > 500 or (deadline is not None and monotonic() >= deadline)

    try:
        connection.execute("SAVEPOINT complaint_tool_snapshot")
        try:
            connection.set_progress_handler(limit_query, 1000)
            if arguments.get("period") == "calendar_month":
                return compare_calendar_months(connection, as_of, category, threshold)
            return tool.read(connection, as_of - timedelta(days=days), as_of, category, threshold)
        finally:
            connection.set_progress_handler(None, 0)
            connection.execute("RELEASE complaint_tool_snapshot")
    except sqlite3.Error:
        if deadline is not None and monotonic() >= deadline:
            raise ReportError("Investigation time budget exhausted.") from None
        raise ReportError("The read-only complaint tool could not complete.") from None
