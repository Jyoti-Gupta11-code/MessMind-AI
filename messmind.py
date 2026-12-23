"""Store and review hostel mess complaints with SQLite."""

import argparse
from contextlib import closing, contextmanager
from dataclasses import asdict
from datetime import date, datetime, timedelta, timezone
import json
from pathlib import Path
import sqlite3
import time

from api_activity import ApiActivity
from agent_runtime import AgentLimits, MockAgentProvider, run_agent
from autonomy_store import SERIOUS_HYGIENE, ensure_schema, flag_hygiene, utc_clock
from groq_provider import GroqProvider, MAX_RETRIES
from investigation import MockInvestigationProvider, investigate, open_read_only
from llm_report import MockTextProvider, ReportError, generate_report
from planning import MockPlanningProvider, run_plan
from planning_budget import Budget, Limits
from report_prompts import (
    AGENT_PROMPT_VERSION, DEFAULT_STRATEGY, PLAN_PROMPT_VERSION, PROMPT_TEMPLATES, PROMPT_VERSION,
    TOOL_PROMPT_VERSION, prompt_instructions,
)
from structured_report import DraftReport, REVIEW_STATUSES, SCHEMA_VERSION


DEFAULT_DB = Path(__file__).with_name("messmind.sqlite3")
DEFAULT_THRESHOLD = 2
SAMPLES = (
    ("cold_food", "Synthetic report of cold rice.", "2026-12-01T12:00:00Z"),
    ("repeated_menu", "Synthetic report of a repeated lunch.", "2026-12-01T13:00:00Z"),
    ("oily_food", "Synthetic report of oily dal.", "2026-12-02T12:00:00Z"),
    ("cold_food", "Synthetic report of cold chapati.", "2026-12-02T13:00:00Z"),
    ("repeated_menu", "Synthetic report of a repeated dinner.", "2026-12-03T12:00:00Z"),
)


@contextmanager
def open_database(path):
    """Initialize the schema, then commit or roll back the operation."""
    with closing(sqlite3.connect(path)) as connection:
        connection.row_factory = sqlite3.Row
        connection.executescript("""
            CREATE TABLE IF NOT EXISTS complaints (
                id INTEGER PRIMARY KEY,
                category TEXT NOT NULL CHECK (length(trim(category)) > 0),
                description TEXT,
                recorded_at TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS complaints_recorded_at
                ON complaints (recorded_at);
            CREATE TABLE IF NOT EXISTS reviews (
                category TEXT PRIMARY KEY NOT NULL,
                status TEXT NOT NULL CHECK (status IN ('pending', 'in_review', 'resolved')),
                updated_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS seed_batches (
                name TEXT PRIMARY KEY NOT NULL
            );
        """)
        with connection:
            yield connection


def utc_now():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def normalize_category(category):
    if not isinstance(category, str) or not category.strip():
        raise ValueError("Category must be non-empty text.")
    return "_".join(category.casefold().split())


def save_feedback(connection, category, description=None, *, serious_hygiene=False):
    category = normalize_category(category)
    if description is not None and not isinstance(description, str):
        raise ValueError("Description must be text when supplied.")
    description = (description.strip() or None) if description is not None else None
    urgent = serious_hygiene or category in SERIOUS_HYGIENE
    now = utc_clock() if urgent else None
    if urgent:
        ensure_schema(connection)
    cursor = connection.execute(
        "INSERT INTO complaints (category, description, recorded_at) VALUES (?, ?, ?)",
        (category, description, utc_now()),
    )
    if urgent:
        flag_hygiene(connection, cursor.lastrowid, now)
    return cursor.lastrowid


def parse_day(value):
    try:
        day = date.fromisoformat(value)
    except (TypeError, ValueError) as error:
        raise ValueError("Dates must use YYYY-MM-DD.") from error
    if day.isoformat() != value:
        raise ValueError("Dates must use YYYY-MM-DD.")
    return day


def retrieve_feedback(connection, start=None, end=None):
    first = parse_day(start) if start is not None else date.min
    last = parse_day(end) if end is not None else date.max
    if first > last:
        raise ValueError("Start date must be on or before end date.")

    conditions = []
    bounds = []
    if start is not None:
        conditions.append("recorded_at >= ?")
        bounds.append(f"{first.isoformat()}T00:00:00Z")
    if end is not None and last < date.max:
        conditions.append("recorded_at < ?")
        bounds.append(f"{(last + timedelta(days=1)).isoformat()}T00:00:00Z")

    where = " WHERE " + " AND ".join(conditions) if conditions else ""
    return connection.execute(
        "SELECT id, category, description, recorded_at FROM complaints"
        + where + " ORDER BY recorded_at, id",
        bounds,
    ).fetchall()


def count_complaints(categories):
    """Preserve the Phase 1 counting rule."""
    counts = {}
    for category in categories:
        counts[category] = counts.get(category, 0) + 1
    return counts


def analyze_feedback(connection, threshold=DEFAULT_THRESHOLD, start=None, end=None):
    if type(threshold) is not int or threshold < 1:
        raise ValueError("Threshold must be a positive integer.")
    records = retrieve_feedback(connection, start, end)
    counts = count_complaints(record["category"] for record in records)
    reviews = {
        row["category"]: row["status"]
        for row in connection.execute("SELECT category, status FROM reviews")
    }
    return [
        (category, count, count >= threshold, reviews.get(category))
        for category, count in counts.items()
    ]


def set_review_status(connection, category, status):
    category = normalize_category(category)
    if status not in REVIEW_STATUSES:
        raise ValueError("Review status must be pending, in_review, or resolved.")
    cursor = connection.execute("""
        INSERT INTO reviews (category, status, updated_at)
        SELECT ?, ?, ?
        WHERE EXISTS (SELECT 1 FROM complaints WHERE category = ?)
        ON CONFLICT (category) DO UPDATE
        SET status = excluded.status, updated_at = excluded.updated_at
    """, (category, status, utc_now(), category))
    if cursor.rowcount == 0:
        raise ValueError("No complaints exist for that category.")


def seed_demo(connection):
    cursor = connection.execute(
        "INSERT INTO seed_batches (name) VALUES (?) ON CONFLICT (name) DO NOTHING",
        ("phase2_demo_v1",),
    )
    if cursor.rowcount == 0:
        return 0
    connection.executemany(
        "INSERT INTO complaints (category, description, recorded_at) VALUES (?, ?, ?)",
        SAMPLES,
    )
    return len(SAMPLES)


def add_dates(parser):
    parser.add_argument("--start", help="First date in UTC, YYYY-MM-DD")
    parser.add_argument("--end", help="Last date in UTC, YYYY-MM-DD (inclusive)")


def draft_feedback_report(args, results):
    activity = ApiActivity(
        args.db.with_name("api_activity.jsonl"), live=args.live, strategy=args.prompt_strategy,
    )
    start = time.monotonic()
    try:
        provider = (
            GroqProvider(
                verified_model=args.verified_model, approved=args.approve_paid_request,
                max_retries=args.max_retries, activity=activity,
            ) if args.live else MockTextProvider()
        )
        draft = generate_report(
            provider, results, threshold=args.threshold, start=args.start, end=args.end,
            strategy=args.prompt_strategy,
        )
    except ReportError:
        activity.report(outcome="failed", duration=time.monotonic() - start)
        raise
    activity.report(outcome="validated", duration=time.monotonic() - start)
    return draft


def synthetic_report_rows():
    with open_database(":memory:") as connection:
        for category, count in (("cold_food", 12), ("repeated_menu", 8), ("oily_food", 5)):
            for _ in range(count):
                save_feedback(connection, category)
        return analyze_feedback(connection)


def compare_prompts():
    """Run the same synthetic SQLite evidence through every offline template."""
    results = synthetic_report_rows()
    print(f"Offline mock comparison | prompt version {PROMPT_VERSION}")
    print("Verified synthetic evidence:", ", ".join(f"{row[0]}={row[1]}" for row in results))
    for strategy, template in PROMPT_TEMPLATES.items():
        draft = generate_report(MockTextProvider(), results, threshold=DEFAULT_THRESHOLD,
                                start=None, end=None, strategy=strategy)
        print(f"{strategy}: {len(template.examples)} examples, "
              f"{len(prompt_instructions(strategy))} instruction characters, validated")
    print(f"Shared mock summary: {draft.summary}")
    print(f"Evidence limit: {draft.evidence_limit}")
    for recommendation in draft.recommendations:
        print(f"- {recommendation}")


def run_investigation(args):
    if args.live and not (args.approve_paid_requests and args.verified_model):
        raise ReportError("Live investigations require approval for up to two API requests and a verified model.")
    activity = ApiActivity(args.db.with_name("api_activity.jsonl"), live=args.live,
                           strategy=args.prompt_strategy, investigation=True)
    started = time.monotonic()
    try:
        provider = (
            GroqProvider(verified_model=args.verified_model, approved=args.approve_paid_requests,
                         activity=activity)
            if args.live else MockInvestigationProvider()
        )
        with open_read_only(args.db) as connection:
            result = investigate(connection, provider, question=args.question, as_of=parse_day(args.as_of),
                                 threshold=DEFAULT_THRESHOLD, strategy=args.prompt_strategy, activity=activity)
    except ReportError:
        activity.report(outcome="failed", duration=time.monotonic() - started)
        raise
    activity.report(outcome="validated" if result.draft else "no_draft",
                    duration=time.monotonic() - started)
    response = {
        "mode": "live" if args.live else "mock", "schema_version": SCHEMA_VERSION,
        "tool_prompt_version": TOOL_PROMPT_VERSION, "prompt_version": PROMPT_VERSION,
        **asdict(result),
    }
    add_document_references(response, args.question)
    print(json.dumps(response))


def add_document_references(response, question):
    from rag_report import references, wants_references

    if response.get("draft") and wants_references(question):
        response["reference_evidence"] = references(question)


def run_budgeted_investigation(args):
    agent = args.command == "agent-investigate"
    if args.live and not (args.approve_paid_requests and args.verified_model):
        operation = "agent execution" if agent else "planning"
        raise ReportError(f"Live {operation} requires explicit request approval and a verified model.")
    caps = (args.max_tool_calls, args.max_api_calls, args.max_tokens, args.max_cost_microusd, args.max_seconds)
    limits = AgentLimits(*caps, iterations=args.max_iterations, recoveries=args.max_recoveries) if agent else Limits(*caps)
    started = time.monotonic()
    budget = Budget(limits)
    activity = ApiActivity(args.db.with_name("api_activity.jsonl"), live=args.live, planning=not agent, agent=agent,
                           strategy=args.prompt_strategy)
    fixture = MockAgentProvider if agent else MockPlanningProvider
    provider = (
        GroqProvider(verified_model=args.verified_model, approved=args.approve_paid_requests,
                     activity=activity, budget=budget)
        if args.live else fixture(budget)
    )
    execute = run_agent if agent else run_plan
    with open_read_only(args.db, timeout=0) as connection:
        result = execute(
            connection, provider, question=args.question, as_of=parse_day(args.as_of),
            threshold=DEFAULT_THRESHOLD, budget=budget, strategy=args.prompt_strategy, activity=activity,
        )
    activity.report(outcome=result.status, duration=time.monotonic() - started)
    response = {
        "mode": "live" if args.live else "mock",
        **({"agent_prompt_version": AGENT_PROMPT_VERSION} if agent else {"plan_prompt_version": PLAN_PROMPT_VERSION}),
        "prompt_version": PROMPT_VERSION, "schema_version": SCHEMA_VERSION,
        "budget_used_or_reserved": {
            "api_calls": budget.api_calls, "tool_calls": budget.tool_calls,
            "tokens": budget.tokens, "cost_microusd": budget.cost_microusd,
        },
        **asdict(result),
    }
    add_document_references(response, args.question)
    print(json.dumps(response))
    return 0 if result.status == "completed" else 2


def configure_budgeted_command(command, defaults):
    command.add_argument("question")
    command.add_argument("--as-of", default=datetime.now(timezone.utc).date().isoformat(),
                         help="Exclusive UTC cutoff, YYYY-MM-DD")
    command.add_argument("--prompt-strategy", choices=PROMPT_TEMPLATES, default=DEFAULT_STRATEGY)
    command.add_argument("--live", action="store_true")
    command.add_argument("--approve-paid-requests", action="store_true")
    command.add_argument("--verified-model")
    command.add_argument("--max-tool-calls", type=int, default=defaults.tool_calls)
    command.add_argument("--max-api-calls", type=int, default=defaults.api_calls)
    command.add_argument("--max-tokens", type=int, default=defaults.tokens)
    command.add_argument("--max-cost-microusd", type=int, default=defaults.cost_microusd)
    command.add_argument("--max-seconds", type=int, default=defaults.seconds)


def main():
    from autonomy_cli import configure_commands, run_command

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, default=DEFAULT_DB)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("seed-demo", help="Insert five synthetic complaints once")
    commands.add_parser("compare-prompts", help="Compare every prompt strategy offline")
    commands.add_parser("demo-structured", help="Exercise structured output validation offline")
    commands.add_parser("demo-tools", help="Demonstrate tool calling on synthetic SQLite data")
    commands.add_parser("demo-plans", help="Demonstrate bounded planning offline on synthetic SQLite data")
    commands.add_parser("demo-agent", help="Demonstrate adaptive execution offline on synthetic SQLite data")
    configure_commands(commands)
    planned = commands.add_parser("plan-investigation", help="Plan and execute a bounded read-only investigation")
    configure_budgeted_command(planned, Limits())
    agent = commands.add_parser("agent-investigate", help="Run a bounded adaptive read-only investigation")
    agent_defaults = AgentLimits()
    configure_budgeted_command(agent, agent_defaults)
    agent.add_argument("--max-iterations", type=int, default=agent_defaults.iterations)
    agent.add_argument("--max-recoveries", type=int, default=agent_defaults.recoveries)
    investigation = commands.add_parser("investigate", help="Read complaint evidence via one optional tool")
    investigation.add_argument("question")
    investigation.add_argument("--as-of", default=datetime.now(timezone.utc).date().isoformat(),
                               help="Exclusive UTC cutoff, YYYY-MM-DD")
    investigation.add_argument("--prompt-strategy", choices=PROMPT_TEMPLATES, default=DEFAULT_STRATEGY)
    investigation.add_argument("--live", action="store_true")
    investigation.add_argument("--approve-paid-requests", action="store_true",
                               help="Approve up to two live Groq requests with no retries")
    investigation.add_argument("--verified-model")
    add = commands.add_parser("add", help="Save a complaint")
    add.add_argument("category")
    add.add_argument("--description")
    add.add_argument("--serious-hygiene", action="store_true",
                     help="Immediately flag this complaint for local human review")
    listing = commands.add_parser("list", help="Retrieve stored complaints")
    add_dates(listing)
    analyze = commands.add_parser("analyze", help="Count complaints and flag categories")
    analyze.add_argument("--threshold", type=int, default=DEFAULT_THRESHOLD)
    add_dates(analyze)
    review = commands.add_parser("review", help="Save a category's review status")
    review.add_argument("category")
    review.add_argument("status", choices=REVIEW_STATUSES)
    report = commands.add_parser("report", help="Draft a feedback report (offline mock by default)")
    report.add_argument("--threshold", type=int, default=DEFAULT_THRESHOLD)
    add_dates(report)
    report.add_argument("--live", action="store_true", help="Use Groq with explicit live-request approval")
    report.add_argument("--approve-paid-request", action="store_true")
    report.add_argument("--verified-model", help="Exact model ID already verified in the Groq Console")
    report.add_argument("--prompt-strategy", choices=PROMPT_TEMPLATES, default=DEFAULT_STRATEGY)
    report.add_argument("--format", choices=("text", "json"), default="text")
    report.add_argument(
        "--max-retries", type=int, choices=range(MAX_RETRIES + 1), default=0,
        help="Additional rate-limit attempts explicitly approved for this live report (default: 0)",
    )
    args = parser.parse_args()
    if args.command in ("autonomy", "demo-autonomy"):
        try:
            run_command(args, open_database)
        except (ValueError, OSError, sqlite3.Error) as error:
            message = str(error) if isinstance(error, ValueError) else "Local autonomy storage is unavailable."
            parser.exit(2, f"Error: {message}\n")
        return
    if args.command == "compare-prompts":
        compare_prompts()
        return
    if args.command == "demo-structured":
        from structured_demo import run_demo

        run_demo(synthetic_report_rows(), DEFAULT_THRESHOLD)
        return
    if args.command == "demo-tools":
        from tool_demo import run_demo

        run_demo(open_database)
        return
    if args.command == "demo-plans":
        from plan_demo import run_demo as demo_plans

        demo_plans(open_database)
        return
    if args.command == "demo-agent":
        from agent_demo import run_demo

        run_demo(open_database)
        return
    if args.command in ("plan-investigation", "agent-investigate"):
        try:
            result = run_budgeted_investigation(args)
        except (ValueError, OSError, sqlite3.Error) as error:
            message = str(error) if isinstance(error, ValueError) else "Local investigation failed."
            parser.exit(2, f"Error: {message}\n")
        if result:
            parser.exit(result)
        return
    if args.command == "investigate":
        try:
            run_investigation(args)
        except (ValueError, OSError, sqlite3.Error) as error:
            message = str(error) if isinstance(error, ValueError) else "Local investigation failed."
            parser.exit(2, f"Error: {message}\n")
        return
    if args.command == "report" and args.max_retries and not (args.live and args.approve_paid_request):
        parser.error("--max-retries requires --live and --approve-paid-request.")

    try:
        with open_database(args.db) as connection:
            if args.command == "seed-demo":
                lines = [f"Added {seed_demo(connection)} synthetic complaints."]
            elif args.command == "add":
                record_id = save_feedback(connection, args.category, args.description,
                                          serious_hygiene=args.serious_hygiene)
                lines = [f"Saved complaint #{record_id}."]
                if args.serious_hygiene or normalize_category(args.category) in SERIOUS_HYGIENE:
                    lines.append("Flagged for immediate local human review.")
            elif args.command == "list":
                records = retrieve_feedback(connection, args.start, args.end)
                lines = [
                    f"#{row['id']} | {row['recorded_at']} | {row['category']} | "
                    f"{row['description'] or '(no description)'}"
                    for row in records
                ] or ["No complaints in this date range."]
            elif args.command in ("analyze", "report"):
                results = analyze_feedback(connection, args.threshold, args.start, args.end)
                lines = []
                for category, count, flagged, status in results:
                    decision = "FLAGGED" if flagged else "below threshold"
                    review_label = status or ("pending (default)" if flagged else "none")
                    lines.append(f"{category}: {count} | {decision} | review: {review_label}")
                if not lines:
                    lines.append("No complaints in this date range.")
            else:
                set_review_status(connection, args.category, args.status)
                lines = [f"Saved review status for {normalize_category(args.category)}: {args.status}."]
        if args.command == "report" and args.format == "json":
            draft = draft_feedback_report(args, results) if results else DraftReport(lines[0], ())
            print(json.dumps({
                "schema_version": SCHEMA_VERSION, "mode": "live" if args.live else "mock",
                "prompt_version": PROMPT_VERSION, "prompt_strategy": args.prompt_strategy,
                "utc_start": args.start, "utc_end": args.end, "threshold": args.threshold,
                **asdict(draft),
            }))
            return
        if args.command == "report" and results:
            draft = draft_feedback_report(args, results)
            source = "live Groq" if args.live else "offline mock"
            lines = [f"Verified complaint total: {sum(row[1] for row in results)}", *lines]
            lines.extend([
                f"Draft analysis ({source})",
                f"Prompt {PROMPT_VERSION} | {args.prompt_strategy}", draft.summary,
                f"Evidence limit: {draft.evidence_limit}", "Suggested actions:",
            ])
            lines.extend(f"- {item}" for item in draft.recommendations)
    except (ValueError, sqlite3.Error) as error:
        parser.exit(2, f"Error: {error}\n")
    except OSError:
        parser.exit(2, "Error: Could not write local API activity. No automatic repeat was made.\n")

    print("\n".join(lines))


if __name__ == "__main__":
    main()
