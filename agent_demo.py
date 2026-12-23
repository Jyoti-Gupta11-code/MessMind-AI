"""Offline agent traces with real reads of synthetic SQLite data."""

from contextlib import closing
from datetime import date
import json
import sqlite3

from agent_runtime import AgentLimits, MockAgentProvider, STATISTICS, run_agent
from groq_provider import DEFAULT_PRICES
from planning_budget import Budget
from tool_demo import AS_OF, seed_investigation


QUESTION = "Investigate why cold food complaints are increasing."
READ = {"action": "read", "tool": STATISTICS,
        "arguments": {"category": "cold_food", "lookback_days": 30, "period": "rolling_days"}}


class ScriptedAgent(MockAgentProvider):
    def __init__(self, budget, *actions):
        super().__init__(budget)
        self.actions = iter(actions)

    def choose_action(self, **request):
        self.budget.claim_mock()
        return json.dumps(next(self.actions))


class BudgetProbe(MockAgentProvider):
    """Exercise live admission checks with no SDK client or network."""

    def choose_action(self, **request):
        self.budget.reserve_live({"messages": [{"content": request["evidence"]}],
                                  "max_completion_tokens": 600}, DEFAULT_PRICES)
        raise AssertionError("A demo with an exhausted budget must not admit a request.")


def run_demo(open_database):
    print("Offline agent simulation | mocked decisions and synthesis | synthetic SQLite observations")

    def run(label, connection, provider, *, as_of=AS_OF):
        result = run_agent(connection, provider, question=QUESTION, as_of=as_of, threshold=2,
                           budget=provider.budget)
        print(f"{label}: {result.status.upper()}. {result.message}")
        for step in result.trace:
            details = ""
            if step.observation is not None:
                count = sum(row[1] for row in step.observation.rows)
                details = f" | rows represent {count} reports"
                if "previous_count" in step.observation.details:
                    details += f" vs {step.observation.details['previous_count']} in prior window"
            print(f"  {step.iteration} {step.outcome}: {step.tool or step.action}{details}")
        if result.draft:
            print(f"  Verified comparison: {result.draft.summary}")
            print(f"  Draft: {result.draft.recommendations[0]}")

    with open_database(":memory:") as connection:
        seed_investigation(connection)
        connection.commit()
        connection.execute("PRAGMA query_only = ON")
        run("Goal completion", connection, MockAgentProvider(Budget(AgentLimits())))
        run("Adaptive alternate read", connection, MockAgentProvider(Budget(AgentLimits()), start_narrow=True))
        run("Repeated tool", connection, ScriptedAgent(Budget(AgentLimits()), READ, READ))
        run("Invalid action", connection, ScriptedAgent(Budget(AgentLimits()), {**READ, "tool": "execute_sql"}))
        run("Missing information", connection, MockAgentProvider(Budget(AgentLimits(recoveries=0))),
            as_of=date(2025, 1, 1))
        run("Maximum iterations", connection, MockAgentProvider(Budget(AgentLimits(iterations=1))))
        run("Exhausted token budget", connection, BudgetProbe(Budget(AgentLimits(tokens=0))))
        run("Exhausted cost budget", connection, BudgetProbe(Budget(AgentLimits(cost_microusd=0))))
        run("Execution time limit", connection, MockAgentProvider(Budget(AgentLimits(seconds=0))))
    with closing(sqlite3.connect(":memory:")) as missing:
        run("Tool execution failures", missing, MockAgentProvider(Budget(AgentLimits(recoveries=1))))
