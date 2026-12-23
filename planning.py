"""Validate a finite dependency graph, execute it once, and ground a final draft."""

from dataclasses import asdict, dataclass, replace
from datetime import date
import json
import re
import sqlite3
from time import monotonic

from complaint_tools import TOOL_REGISTRY, Observation, ToolCall, dispatch, tool_definitions, validate_tool_arguments
from llm_report import MockTextProvider, generate_report
from report_prompts import DEFAULT_STRATEGY, PLAN_INSTRUCTIONS
from safety_checks import check_question
from structured_report import DraftReport, ReportError, enum_schema, object_schema, parse_response, validate_shape


TEXT = {"type": "string"}
INTEGER = {"type": "integer"}
TEXT_LIST = {"type": "array", "items": TEXT}
EXPECTED_RESULTS = {
    "get_complaint_statistics": "counts",
    "get_historical_feedback": "records",
    "get_recurring_issues": "recurring_categories",
    "get_unresolved_complaints": "open_reviews",
    "compare_complaint_trends": "comparison",
}
PLAN_SCHEMA = object_schema(
    objective=TEXT,
    steps={"type": "array", "items": object_schema(
        id=TEXT, tool=TEXT,
        arguments=object_schema(category=TEXT, lookback_days=INTEGER,
                                period=enum_schema("rolling_days", "week", "calendar_month")),
        depends_on=TEXT_LIST, expected_result=enum_schema(*EXPECTED_RESULTS.values()),
    )},
    execution_limits=object_schema(tool_calls=INTEGER, api_calls=INTEGER, tokens=INTEGER,
                                   cost_microusd=INTEGER, seconds=INTEGER),
    completion=object_schema(required_steps=TEXT_LIST, report_from=TEXT),
)
STEP_ID = re.compile(r"[a-z][a-z0-9_]{0,23}")
MENU_LIMIT = "Complaint history has no menu schedules or records of meals actually served."


@dataclass(frozen=True)
class StepState:
    id: str
    tool: str
    status: str
    observation: Observation | None = None


@dataclass(frozen=True)
class PlanResult:
    status: str
    message: str
    plan: dict | None
    steps: tuple[StepState, ...]
    notes: tuple[str, ...] = ()
    draft: DraftReport | None = None


def tool_arguments(step, category):
    args = step["arguments"]
    if step["tool"] == "compare_complaint_trends":
        if args["lookback_days"] != 0 or args["period"] not in ("week", "calendar_month"):
            raise ReportError("Plan comparison arguments require a fixed week or calendar-month period.")
        return {"category": category, "period": args["period"]}
    if args["period"] != "rolling_days":
        raise ReportError("Plan read arguments require the rolling-days period.")
    return {"category": category, "lookback_days": args["lookback_days"]}


def validate_plan(raw, limits):
    plan = parse_response(raw)
    validate_shape(plan, PLAN_SCHEMA, "plan")
    if plan["execution_limits"] != asdict(limits):
        raise ReportError("Plan execution limits must match the application's budget.")
    objective = plan["objective"]
    if (not 0 < len(objective.strip()) <= 160 or not objective.isprintable()
            or "gsk_" in objective.casefold()):
        raise ReportError("Invalid plan objective.")
    steps = plan["steps"]
    if not 1 <= len(steps) <= limits.tool_calls:
        raise ReportError("Plan exceeds the tool-call budget or has no steps.")
    step_ids = {step["id"] for step in steps}
    if len(step_ids) != len(steps) or not all(STEP_ID.fullmatch(name) for name in step_ids):
        raise ReportError("Plan step IDs must be unique and use the identifier format.")
    for step in steps:
        name = step["tool"]
        if name not in TOOL_REGISTRY:
            raise ReportError("The plan proposes an unauthorized tool.")
        dependencies = step["depends_on"]
        if len(set(dependencies)) != len(dependencies) or not set(dependencies) <= step_ids:
            raise ReportError("Plan contains invalid dependencies.")
        if step["expected_result"] != EXPECTED_RESULTS[name]:
            raise ReportError("Plan expected result does not match the selected tool.")
        category = step["arguments"]["category"]
        if category.startswith("from:"):
            if category[5:] not in dependencies:
                raise ReportError("A category reference must name a declared dependency.")
            category = "all"
        validate_tool_arguments(name, tool_arguments(step, category))
    required = plan["completion"]["required_steps"]
    if len(required) != len(steps) or set(required) != step_ids or plan["completion"]["report_from"] not in step_ids:
        raise ReportError("Plan completion criteria must name all steps and one valid report source.")

    order = []
    done = set()
    while len(order) < len(steps):
        ready = [step for step in steps if step["id"] not in done and set(step["depends_on"]) <= done]
        if not ready:
            raise ReportError("Plan contains circular dependencies.")
        order.extend(ready)
        done.update(step["id"] for step in ready)
    return plan, order


def execute_plan(connection, order, *, budget, as_of, threshold, state, activity):
    observations = {}
    budget.remaining_seconds()
    connection.execute("SAVEPOINT phase8_snapshot")
    try:
        for step in order:
            started = monotonic()
            name = step["tool"]
            try:
                budget.claim_tool()
                category = step["arguments"]["category"]
                if category.startswith("from:"):
                    category = observations[category[5:]].rows[0][0]
                call = ToolCall(name, json.dumps(tool_arguments(step, category)))
                observed = dispatch(connection, call, as_of=as_of, threshold=threshold,
                                    deadline=budget.deadline)
                budget.remaining_seconds()
            except ReportError:
                state.append(StepState(step["id"], name, "failed"))
                if activity is not None:
                    activity.tool(outcome="failed", duration=monotonic() - started, name=name)
                raise
            status = "completed" if observed.rows else "missing_evidence"
            state.append(StepState(step["id"], name, status, observed))
            if activity is not None:
                activity.tool(outcome=status, duration=monotonic() - started, name=name)
            if not observed.rows:
                raise ReportError("A required step found no matching complaint evidence.")
            observations[step["id"]] = observed
    finally:
        connection.execute("RELEASE phase8_snapshot")
    return observations


def run_plan(connection, provider, *, question, as_of, threshold, budget,
             strategy=DEFAULT_STRATEGY, activity=None):
    check_question(question)
    if as_of < date(1900, 1, 1):
        raise ReportError("Investigation cutoff must be on or after 1900-01-01.")
    plan_context = json.dumps({
        "question": question, "as_of_exclusive_utc": as_of.isoformat(),
        "execution_limits": asdict(budget.limits), "tools": tool_definitions(),
        "expected_results": EXPECTED_RESULTS,
    })
    try:
        budget.check_api_capacity()
        raw = provider.create_plan(instructions=PLAN_INSTRUCTIONS, evidence=plan_context, schema=PLAN_SCHEMA)
        budget.remaining_seconds()
    except ReportError as error:
        return PlanResult("incomplete", str(error), None, ())
    try:
        plan, order = validate_plan(raw, budget.limits)
    except ReportError as error:
        return PlanResult("rejected", str(error), None, ())

    state = []
    notes = (MENU_LIMIT,) if "menu" in question.casefold() else ()
    try:
        observations = execute_plan(connection, order, budget=budget, as_of=as_of,
                                    threshold=threshold, state=state, activity=activity)
        source = observations[plan["completion"]["report_from"]]
        if any(row[0] == "repeated_menu" for outcome in observations.values() for row in outcome.rows):
            notes = (MENU_LIMIT,)
        context = {
            "steps": [{
                "step_id": step["id"], "tool": step["tool"], "utc_start": observations[step["id"]].start,
                "utc_end": observations[step["id"]].end, "details": observations[step["id"]].details,
                "counts": {row[0]: row[1] for row in observations[step["id"]].rows},
            } for step in order],
            "report_from": plan["completion"]["report_from"],
            "evidence_limits": notes,
        }
        budget.check_api_capacity()
        draft = generate_report(provider, source.rows, threshold=threshold, start=source.start, end=source.end,
                                strategy=strategy, tool_observation=context)
        budget.remaining_seconds()
        if "direction" in source.details:
            direction = source.details["direction"]
            summary = ("Complaint volume stayed the same across the compared periods."
                       if direction == "unchanged" else f"Complaint volume {direction} across the compared periods.")
            draft = replace(draft, summary=summary)
    except (ReportError, sqlite3.Error) as error:
        message = str(error) if isinstance(error, ReportError) else "Could not read a consistent SQLite snapshot."
        return PlanResult("incomplete", message, plan, tuple(state), notes)
    return PlanResult("completed", "Verified evidence and draft recommendations for staff review.",
                      plan, tuple(state), notes, draft)


class MockPlanningProvider(MockTextProvider):
    """Produce repeatable proposal fixtures and consume simulated request slots."""

    def __init__(self, budget):
        self.budget = budget

    def create_plan(self, *, instructions, evidence, schema):
        self.budget.claim_mock()
        supplied = json.loads(evidence)
        question = supplied["question"].casefold()
        as_of = date.fromisoformat(supplied["as_of_exclusive_utc"])

        def step(identifier, tool, category, days, period="rolling_days", depends=()):
            return {"id": identifier, "tool": tool, "expected_result": EXPECTED_RESULTS[tool],
                    "depends_on": list(depends), "arguments": {
                        "category": category, "lookback_days": days, "period": period,
                    }}

        if "weekly food improvement report" in question:
            steps = [step("weekly_totals", "get_complaint_statistics", "all", 7)]
            objective, source = "Review the preceding week and draft practical food improvements.", "weekly_totals"
        elif "month" in question or "increased" in question:
            days = as_of.day - 1 or 30
            steps = [
                step("history", "get_complaint_statistics", "all", days),
                step("trend", "compare_complaint_trends", "all", 0, "calendar_month", ("history",)),
                step("major_issue", "get_recurring_issues", "from:history", days, depends=("history", "trend")),
            ]
            objective, source = "Compare complaint volume across calendar-month periods and identify major issues.", "trend"
        else:
            category = "repeated_menu" if "menu" in question else "all"
            steps = [
                step("recurring", "get_recurring_issues", category, 30),
                step("history", "get_historical_feedback", "from:recurring", 30, depends=("recurring",)),
            ]
            objective, source = "Review dated complaint evidence and propose practical checks.", "history"
        return json.dumps({
            "objective": objective, "steps": steps, "execution_limits": supplied["execution_limits"],
            "completion": {"required_steps": [item["id"] for item in steps], "report_from": source},
        })

    def generate(self, **request):
        self.budget.claim_mock()
        return super().generate(**request)
