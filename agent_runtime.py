"""Bounded, observation-driven investigation over existing read-only tools."""

from dataclasses import asdict, dataclass, replace
from datetime import date
import json
import sqlite3
from typing import ClassVar

from complaint_tools import Observation, ToolCall, dispatch, tool_definitions, validate_tool_arguments
from llm_report import DraftReport, MockTextProvider, generate_report
from planning import tool_arguments
from planning_budget import BudgetError, Limits
from report_prompts import AGENT_DECISION_POLICY, DEFAULT_STRATEGY
from safety_checks import check_question
from structured_report import ReportError, enum_schema, object_schema, parse_response, validate_shape


ACTION_SCHEMA = object_schema(
    action=enum_schema("read", "finish", "stop"),
    tool={"type": "string"},
    arguments=object_schema(
        category={"type": "string"}, lookback_days={"type": "integer"},
        period=enum_schema("rolling_days", "week", "calendar_month"),
    ),
)
NEUTRAL = {"category": "all", "lookback_days": 0, "period": "rolling_days"}
HISTORY = "get_historical_feedback"
STATISTICS = "get_complaint_statistics"
TREND = "compare_complaint_trends"
MENU_LIMIT = "Complaint records do not establish which menus were planned or served."


@dataclass(frozen=True)
class AgentLimits(Limits):
    API_CAP: ClassVar[int] = 8
    api_calls: int = 7
    iterations: int = 6
    recoveries: int = 2

    def __post_init__(self):
        super().__post_init__()
        if type(self.iterations) is not int or not 0 <= self.iterations <= 7:
            raise ReportError("Agent iteration limit must be an integer from 0 to 7.")
        if type(self.recoveries) is not int or not 0 <= self.recoveries <= 2:
            raise ReportError("Agent recovery limit must be an integer from 0 to 2.")


@dataclass(frozen=True)
class Goal:
    category: str
    required_tools: tuple[str, ...]
    trend_period: str


def investigation_goal(question):
    text = question.casefold()
    category = "all"
    for phrase, label in (("cold food", "cold_food"), ("oily food", "oily_food"),
                          ("menu", "repeated_menu")):
        if phrase in text:
            category = label
            break
    required = [STATISTICS]
    if "unresolved" in text or "still open" in text:
        required = ["get_unresolved_complaints"]
    elif "recurring" in text:
        required = ["get_recurring_issues", HISTORY]
    elif "why" in text or "histor" in text:
        required.append(HISTORY)
    if any(word in text for word in ("increas", "decreas", "trend", "compar", "last week", "month")):
        required.append(TREND)
    return Goal(category, tuple(required), "calendar_month" if "month" in text else "week")


@dataclass(frozen=True)
class AgentStep:
    iteration: int
    action: str
    tool: str | None
    arguments: dict | None
    outcome: str
    missing_goals: tuple[str, ...]
    observation: Observation | None = None


@dataclass(frozen=True)
class AgentResult:
    status: str
    message: str
    goal: Goal
    evidence_sufficient: bool
    trace: tuple[AgentStep, ...]
    notes: tuple[str, ...]
    draft: DraftReport | None = None


def verified_goal_results(goal, trace):
    verified = {}
    for step in trace:
        if step.observation is None or step.arguments["category"] != goal.category:
            continue
        if step.tool == TREND:
            if step.arguments["period"] == goal.trend_period and (
                step.observation.rows or step.observation.details["previous_count"]
            ):
                verified[step.tool] = step.observation
        elif step.observation.rows:
            verified[step.tool] = step.observation
    return verified


def record_transition(trace, activity, iteration, action, outcome, goal, *, tool=None,
                      arguments=None, observation=None):
    provisional = AgentStep(iteration, action, tool, arguments, outcome, (), observation)
    verified = verified_goal_results(goal, [*trace, provisional])
    missing = tuple(name for name in goal.required_tools if name not in verified)
    trace.append(replace(provisional, missing_goals=missing))
    if activity is not None:
        activity.transition(iteration=iteration, outcome=outcome, tool=tool)


def select_action(provider, question, goal, trace, missing, as_of, budget):
    budget.check_api_capacity()
    evidence = json.dumps({
        "question": question, "as_of_exclusive_utc": as_of.isoformat(), "goal": asdict(goal),
        "missing_goals": missing, "trace": [asdict(item) for item in trace],
        "tools": tool_definitions(),
        "tool_calls_left": budget.limits.tool_calls - budget.tool_calls,
        "iterations_left": budget.limits.iterations - len(trace),
    })
    raw = provider.choose_action(instructions=AGENT_DECISION_POLICY, evidence=evidence, schema=ACTION_SCHEMA)
    budget.remaining_seconds()
    action = parse_response(raw)
    validate_shape(action, ACTION_SCHEMA, "action")
    return action


def choose_reads(connection, provider, question, goal, trace, *, as_of, threshold, budget, activity):
    attempted = set()
    recoveries = 0
    for iteration in range(1, budget.limits.iterations + 1):
        verified = verified_goal_results(goal, trace)
        missing = tuple(name for name in goal.required_tools if name not in verified)
        if not missing and budget.limits.api_calls - budget.api_calls <= 1:
            record_transition(trace, activity, iteration, "finish", "goal_met", goal)
            return
        if missing and budget.tool_calls >= budget.limits.tool_calls:
            record_transition(trace, activity, iteration, "stop", "tool_budget_stop", goal)
            raise ReportError("Investigation tool-call budget exhausted.")
        try:
            decision = select_action(provider, question, goal, trace, missing, as_of, budget)
            action = decision["action"]
            if action != "read" and (decision["tool"] or decision["arguments"] != NEUTRAL):
                raise ReportError("A terminal action must not contain a tool request.")
            if not missing:
                record_transition(trace, activity, iteration, "finish", "goal_met", goal)
                return
            if action != "read":
                record_transition(trace, activity, iteration, action, "insufficient_evidence", goal)
                raise ReportError("The agent stopped before the required evidence was available.")
            name = decision["tool"]
            category = decision["arguments"]["category"]
            arguments = tool_arguments(decision, category)
            validate_tool_arguments(name, arguments)
            if category != goal.category:
                raise ReportError("The tool request is outside the investigation category.")
            if name == TREND and arguments["period"] != goal.trend_period:
                raise ReportError("The comparison period does not match the investigation goal.")
            signature = (name, tuple(sorted(arguments.items())))
        except ReportError as error:
            if not trace or trace[-1].iteration != iteration:
                outcome = "budget_stop" if isinstance(error, BudgetError) else "decision_rejected"
                record_transition(trace, activity, iteration, "decide", outcome, goal)
            raise

        if signature in attempted:
            record_transition(trace, activity, iteration, action, "repeated_call_blocked", goal,
                              tool=name, arguments=arguments)
            raise ReportError("A repeated tool call was blocked.")
        try:
            budget.claim_tool()
        except ReportError:
            record_transition(trace, activity, iteration, action, "tool_budget_stop", goal, tool=name)
            raise
        attempted.add(signature)
        observed = None
        try:
            observed = dispatch(connection, ToolCall(name, json.dumps(arguments)), as_of=as_of,
                                threshold=threshold, deadline=budget.deadline)
            budget.remaining_seconds()
        except ReportError:
            record_transition(trace, activity, iteration, action, "tool_failed", goal,
                              tool=name, arguments=arguments)
            recoveries += 1
            budget.remaining_seconds()
        else:
            has_evidence = bool(observed.rows or observed.details.get("previous_count"))
            record_transition(trace, activity, iteration, action,
                              "observed" if has_evidence else "missing_information", goal,
                              tool=name, arguments=arguments, observation=observed)
            if not has_evidence:
                recoveries += 1
        if recoveries > budget.limits.recoveries:
            raise ReportError("Agent recovery limit exhausted after a failed or empty read.")
    if not set(goal.required_tools) <= verified_goal_results(goal, trace).keys():
        raise ReportError("Agent iteration limit reached before goal completion.")


def run_agent(connection, provider, *, question, as_of, threshold, budget,
              strategy=DEFAULT_STRATEGY, activity=None):
    check_question(question)
    if as_of < date(1900, 1, 1):
        raise ReportError("Investigation cutoff must be on or after 1900-01-01.")
    goal = investigation_goal(question)
    trace = []
    notes = (MENU_LIMIT,) if goal.category == "repeated_menu" else ()
    try:
        budget.remaining_seconds()
        connection.execute("SAVEPOINT phase9_snapshot")
        try:
            choose_reads(connection, provider, question, goal, trace,
                         as_of=as_of, threshold=threshold, budget=budget, activity=activity)
        finally:
            connection.execute("RELEASE phase9_snapshot")
        verified = verified_goal_results(goal, trace)
        source = next((verified[name] for name in (TREND, HISTORY, *goal.required_tools)
                       if name in verified and verified[name].rows), None)
        if source is None:
            raise ReportError("No current-period rows were available for recommendations.")
        budget.check_api_capacity()
        draft = generate_report(
            provider, source.rows, threshold=threshold, start=source.start, end=source.end, strategy=strategy,
            tool_observation={
                "verified_reads": {name: asdict(result) for name, result in verified.items() if name in goal.required_tools},
                "evidence_limits": notes,
            },
        )
        budget.remaining_seconds()
        if TREND in verified:
            direction = verified[TREND].details["direction"]
            summary = ("Complaint volume stayed the same across the compared periods."
                       if direction == "unchanged" else f"Complaint volume {direction} across the compared periods.")
            draft = replace(draft, summary=summary)
    except (ReportError, sqlite3.Error) as error:
        message = str(error) if isinstance(error, ReportError) else "Could not use a consistent local SQLite snapshot."
        sufficient = set(goal.required_tools) <= verified_goal_results(goal, trace).keys()
        return AgentResult("incomplete", message, goal, sufficient, tuple(trace), notes)
    return AgentResult("completed", "Goal criteria met. Draft recommendations require staff review.",
                       goal, True, tuple(trace), notes, draft)


class MockAgentProvider(MockTextProvider):
    """Choose the next fixture action from missing goals and observed outcomes."""

    def __init__(self, budget, *, start_narrow=False):
        self.budget = budget
        self.start_narrow = start_narrow

    def choose_action(self, *, instructions, evidence, schema):
        self.budget.claim_mock()
        data = json.loads(evidence)
        goal, trace, missing = data["goal"], data["trace"], data["missing_goals"]
        if not missing:
            return json.dumps({"action": "finish", "tool": "", "arguments": NEUTRAL})
        if trace and trace[-1]["outcome"] in ("missing_information", "tool_failed") and len(missing) > 1:
            missing = [name for name in missing if name != trace[-1]["tool"]] or missing
        for name in missing:
            if name == TREND:
                period = goal["trend_period"]
                windows = (0,)
            else:
                period = "rolling_days"
                windows = (1, 30, 60) if self.start_narrow and not trace else (30, 60)
            for days in windows:
                if any(step["tool"] == name and step["arguments"] is not None
                       and step["arguments"].get("lookback_days", 0) == days for step in trace):
                    continue
                return json.dumps({"action": "read", "tool": name, "arguments": {
                    "category": goal["category"], "lookback_days": days, "period": period,
                }})
        return json.dumps({"action": "stop", "tool": "", "arguments": NEUTRAL})

    def generate(self, **request):
        self.budget.claim_mock()
        return super().generate(**request)
