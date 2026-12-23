"""Repeatable offline investigations and failure traces."""

from contextlib import closing
from datetime import date
import json
import sqlite3

from planning import MockPlanningProvider, run_plan
from planning_budget import Budget, Limits


AS_OF = date(2026, 12, 8)
QUALITY = "Why have food complaints increased this month compared to last month?"
MENU = "Investigate recurring menu complaints and suggest improvements."


def seed_plan_demo(connection):
    rows = [
        ("cold_food", "2026-11-02T12:00:00Z"), ("repeated_menu", "2026-11-03T12:00:00Z"),
        ("cold_food", "2026-12-01T12:00:00Z"), ("cold_food", "2026-12-03T12:00:00Z"),
        ("cold_food", "2026-12-06T12:00:00Z"), ("repeated_menu", "2026-12-03T12:00:00Z"),
        ("repeated_menu", "2026-12-05T12:00:00Z"), ("oily_food", "2026-12-07T12:00:00Z"),
    ]
    connection.executemany("INSERT INTO complaints (category, recorded_at) VALUES (?, ?)", rows)


class ChangedPlan(MockPlanningProvider):
    def __init__(self, budget, change):
        super().__init__(budget)
        self.change = change

    def create_plan(self, **request):
        plan = json.loads(super().create_plan(**request))
        self.change(plan)
        return json.dumps(plan)


def run_demo(open_database):
    print("Offline mock planning and recommendations | synthetic SQLite evidence")
    with open_database(":memory:") as connection:
        seed_plan_demo(connection)
        connection.commit()
        connection.execute("PRAGMA query_only = ON")
        for question in (QUALITY, MENU):
            budget = Budget(Limits())
            result = run_plan(connection, MockPlanningProvider(budget), question=question,
                              as_of=AS_OF, threshold=2, budget=budget)
            print(f"{question} -> {result.status}")
            print(json.dumps(result.plan))
            for step in result.steps:
                details = step.observation.details if step.observation else {}
                counts = {row[0]: row[1] for row in step.observation.rows} if step.observation else {}
                print(f"  {step.id}: {step.status}; counts={json.dumps(counts)}; {json.dumps(details)}")
            if result.draft:
                for recommendation in result.draft.recommendations:
                    print(f"  Draft: {recommendation}")
            for note in result.notes:
                print(f"  Evidence limit: {note}")

        failures = (
            ("Invalid plan", Limits(), AS_OF, lambda plan: plan.pop("completion")),
            ("Unauthorized tool", Limits(), AS_OF, lambda plan: plan["steps"][0].update(tool="write_sql")),
            ("Circular dependencies", Limits(), AS_OF, lambda plan: plan["steps"][0].update(depends_on=["trend"])),
            ("Missing information", Limits(), date(2025, 1, 1), None),
            ("Exhausted API budget", Limits(api_calls=1), AS_OF, None),
            ("Exceeded execution limit", Limits(seconds=0), AS_OF, None),
        )
        for label, limits, cutoff, change in failures:
            budget = Budget(limits)
            provider = ChangedPlan(budget, change) if change else MockPlanningProvider(budget)
            result = run_plan(connection, provider, question=QUALITY, as_of=cutoff, threshold=2, budget=budget)
            print(f"{label}: {result.status.upper()}. {result.message}")
    with closing(sqlite3.connect(":memory:")) as empty_database:
        budget = Budget(Limits())
        result = run_plan(empty_database, MockPlanningProvider(budget), question=QUALITY, as_of=AS_OF,
                          threshold=2, budget=budget)
        print(f"Tool execution failure: {result.status.upper()}. {result.message}")
