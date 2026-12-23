"""Local, mock-only task scheduler with explicit supervision and durable leases."""

from dataclasses import asdict
from datetime import date, datetime, time, timedelta, timezone
import json
import re
import sqlite3
from uuid import uuid4

from agent_runtime import AgentLimits, MockAgentProvider, run_agent
from autonomy_store import audit, control, ensure_schema, stamp, utc_clock
from complaint_tools import counts
from investigation import open_read_only
from llm_report import KNOWN_REPORT_CATEGORIES, ReportError
from planning import MockPlanningProvider, run_plan
from planning_budget import Budget, BudgetError, Limits


TASK_LIMITS = AgentLimits(api_calls=6)
MAX_ATTEMPTS = 2
LEASE_SECONDS = TASK_LIMITS.seconds + 15
RETRY_DELAY_SECONDS = 60
CONFIG_FIELDS = frozenset(("weekday", "weekly_time", "recurring_threshold", "daily_attempts"))
CATEGORY_WORDS = {"cold_food": "cold food", "repeated_menu": "menu", "oily_food": "oily food"}


def initialize(connection):
    connection.execute("PRAGMA foreign_keys = ON")
    journal = connection.execute("PRAGMA journal_mode").fetchone()[0]
    if journal != "wal":
        journal = connection.execute("PRAGMA journal_mode = WAL").fetchone()[0]
    if journal != "wal":
        raise ValueError("The scheduler requires a local SQLite file with WAL support.")
    ensure_schema(connection)


def settings(connection):
    return connection.execute("SELECT * FROM autonomy_settings WHERE id=1").fetchone()


def configure(path, now, **changes):
    if not changes or not changes.keys() <= CONFIG_FIELDS:
        raise ValueError("Select supported autonomy settings to update.")
    for name, low, high in (("weekday", 0, 6), ("recurring_threshold", 1, 1000),
                            ("daily_attempts", 0, 10)):
        if name in changes and (type(changes[name]) is not int or not low <= changes[name] <= high):
            raise ValueError(f"{name} must be an integer from {low} to {high}.")
    if "weekly_time" in changes and not re.fullmatch(r"(?:[01][0-9]|2[0-3]):[0-5][0-9]", changes["weekly_time"]):
        raise ValueError("Weekly time must use HH:MM in UTC.")
    with control(path, write=True) as connection:
        original = settings(connection)
        values = dict(original) | changes
        since = stamp(now) if any(values[name] != original[name] for name in ("weekday", "weekly_time")) else (
            original["enabled_since"]
        )
        connection.execute("""
            UPDATE autonomy_settings SET weekday=?,weekly_time=?,recurring_threshold=?,
                daily_attempts=?,enabled_since=? WHERE id=1
        """, (values["weekday"], values["weekly_time"], values["recurring_threshold"],
              values["daily_attempts"], since))
        audit(connection, now, "settings_updated", **changes)


def change_mode(path, now, operation):
    with control(path, write=True) as connection:
        current = settings(connection)
        if operation == "enable":
            if current["stopped"]:
                raise ValueError("Clear the emergency stop before enabling autonomy.")
            if not current["enabled"]:
                connection.execute("UPDATE autonomy_settings SET enabled=1,enabled_since=? WHERE id=1",
                                   (stamp(now),))
        elif operation == "disable":
            connection.execute("UPDATE autonomy_settings SET enabled=0 WHERE id=1")
            connection.execute("""
                UPDATE autonomy_tasks SET cancel_requested=1 WHERE status='running' AND kind<>'manual'
            """)
        elif operation == "stop":
            connection.execute("UPDATE autonomy_settings SET enabled=0,stopped=1 WHERE id=1")
            connection.execute("UPDATE autonomy_tasks SET status='cancelled' WHERE status='queued'")
            connection.execute("UPDATE autonomy_tasks SET cancel_requested=1 WHERE status='running'")
        elif operation == "reset-stop":
            if not current["stopped"]:
                raise ValueError("Emergency stop is not active.")
            connection.execute("UPDATE autonomy_settings SET enabled=0,stopped=0 WHERE id=1")
        else:
            raise ValueError("Unsupported autonomy operation.")
        audit(connection, now, "autonomy_mode_changed", operation=operation)


def enqueue(connection, now, *, key, kind, category, cutoff):
    written = connection.execute("""
        INSERT OR IGNORE INTO autonomy_tasks(task_key,kind,category,cutoff,status,ready_at,created_at)
        VALUES (?,?,?,?,'queued',?,?)
    """, (key, kind, category, cutoff.isoformat(), stamp(now), stamp(now)))
    task = connection.execute("SELECT id,status FROM autonomy_tasks WHERE task_key=?", (key,)).fetchone()
    if written.rowcount:
        audit(connection, now, "task_queued", task_id=task["id"], trigger=kind, category=category)
    return {"task_id": task["id"], "status": task["status"], "created": bool(written.rowcount)}


def manual_trigger(path, now, category):
    if category not in KNOWN_REPORT_CATEGORIES and category != "all":
        raise ValueError("Unknown investigation category.")
    with control(path, write=True) as connection:
        if settings(connection)["stopped"]:
            raise ValueError("Emergency stop is active.")
        return enqueue(connection, now, key=f"manual:{now.date()}:{category}", kind="manual",
                       category=category, cutoff=now.date() + timedelta(days=1))


def weekly_slot(now, weekday, hour_minute):
    scheduled = time.fromisoformat(hour_minute)
    day = now.date() - timedelta(days=(now.weekday() - weekday) % 7)
    slot = datetime.combine(day, scheduled, timezone.utc)
    return slot - timedelta(days=7) if slot > now else slot


def scan_triggers(connection, now, config):
    slot = weekly_slot(now, config["weekday"], config["weekly_time"])
    if stamp(slot) >= config["enabled_since"]:
        year, week, _ = slot.isocalendar()
        enqueue(connection, now, key=f"weekly:{year}-W{week:02}", kind="weekly",
                category="all", cutoff=slot.date())

    cutoff = now.date() + timedelta(days=1)
    rows = counts(connection, cutoff - timedelta(days=7), cutoff, "all", config["recurring_threshold"])
    totals = {row[0]: row[1] for row in rows}
    for category in sorted(KNOWN_REPORT_CATEGORIES):
        prior = connection.execute("""
            SELECT active,episode FROM autonomy_recurring_state WHERE category=?
        """, (category,)).fetchone()
        active = totals.get(category, 0) > config["recurring_threshold"]
        old_active, episode = tuple(prior) if prior else (0, 0)
        if active and not old_active:
            episode += 1
            enqueue(connection, now, key=f"recurring:{category}:{episode}", kind="recurring",
                    category=category, cutoff=cutoff)
        if active != old_active or prior is None:
            connection.execute("""
                INSERT INTO autonomy_recurring_state(category,active,episode) VALUES (?,?,?)
                ON CONFLICT(category) DO UPDATE SET active=excluded.active,episode=excluded.episode
            """, (category, int(active), episode))


def close_attempt(connection, now, task, status, *, delay=0, event, reason=None):
    connection.execute("""
        UPDATE autonomy_tasks SET status=?,ready_at=?,lease_until=NULL,claim_token=NULL
        WHERE id=?
    """, (status, stamp(now + timedelta(seconds=delay)), task["id"]))
    connection.execute("""
        UPDATE autonomy_attempts SET status=? WHERE task_id=? AND attempt=?
    """, (status, task["id"], task["attempts"]))
    audit(connection, now, event, task_id=task["id"], status=status, attempt=task["attempts"], reason=reason)


def recover_expired(connection, now, stopped):
    task = connection.execute("""
        SELECT * FROM autonomy_tasks WHERE status='running' AND lease_until<=?
    """, (stamp(now),)).fetchone()
    if task is not None:
        if stopped or task["cancel_requested"]:
            status = "cancelled"
        else:
            status = "queued" if task["attempts"] < MAX_ATTEMPTS else "failed"
        close_attempt(connection, now, task, status, event="expired_lease_recovered")


def claim_next(path, now):
    with control(path, write=True) as connection:
        config = settings(connection)
        recover_expired(connection, now, config["stopped"])
        if config["stopped"]:
            return None, "stopped"
        if config["enabled"]:
            scan_triggers(connection, now, config)
        if connection.execute("SELECT 1 FROM autonomy_tasks WHERE status='running'").fetchone():
            return None, "busy"
        task = connection.execute("""
            SELECT * FROM autonomy_tasks WHERE status='queued' AND ready_at<=?
              AND (? OR kind='manual')
            ORDER BY CASE kind WHEN 'manual' THEN 0 WHEN 'weekly' THEN 1 ELSE 2 END, id LIMIT 1
        """, (stamp(now), config["enabled"])).fetchone()
        if task is None:
            return None, "idle" if config["enabled"] else "disabled"
        day = now.date().isoformat()
        used = connection.execute(
            "SELECT count(*) FROM autonomy_attempts WHERE utc_day=?", (day,),
        ).fetchone()[0]
        if used >= config["daily_attempts"]:
            if not connection.execute("""
                SELECT 1 FROM autonomy_audit WHERE event='daily_budget_exhausted' AND occurred_at>=?
            """, (day + "T00:00:00Z",)).fetchone():
                audit(connection, now, "daily_budget_exhausted", slots_used=used)
            return None, "daily_budget_exhausted"
        attempt = task["attempts"] + 1
        token = uuid4().hex
        lease = stamp(now + timedelta(seconds=LEASE_SECONDS))
        connection.execute("""
            UPDATE autonomy_tasks SET status='running', attempts=?, lease_until=?, claim_token=? WHERE id=?
        """, (attempt, lease, token, task["id"]))
        connection.execute("""
            INSERT INTO autonomy_attempts(task_id,attempt,utc_day,started_at,status)
            VALUES (?,?,?,?,'running')
        """, (task["id"], attempt, day, stamp(now)))
        audit(connection, now, "task_claimed", task_id=task["id"], attempt=attempt, mode="mock")
        return dict(task) | {"attempts": attempt, "claim_token": token}, "claimed"


def has_lease(connection, task, now):
    return connection.execute("""
        SELECT * FROM autonomy_tasks WHERE id=? AND status='running' AND claim_token=? AND lease_until>?
    """, (task["id"], task["claim_token"], stamp(now))).fetchone()


class SupervisedBudget(Budget):
    def __init__(self, path, task, clock):
        limits = Limits() if task["kind"] == "weekly" else TASK_LIMITS
        super().__init__(limits)
        self.path, self.task, self.clock = path, task, clock

    def remaining_seconds(self):
        remaining = super().remaining_seconds()
        with control(self.path) as connection:
            record = has_lease(connection, self.task, self.clock())
            if record is None or record["cancel_requested"] or settings(connection)["stopped"]:
                raise BudgetError("Autonomy supervision stopped this task.")
        return min(remaining, super().remaining_seconds())


def execute_task(path, task, budget):
    cutoff = date.fromisoformat(task["cutoff"])
    with open_read_only(path, timeout=0) as connection:
        if task["kind"] == "weekly":
            return run_plan(connection, MockPlanningProvider(budget), question="Draft a weekly food improvement report.",
                            as_of=cutoff, threshold=2, budget=budget)
        category = CATEGORY_WORDS.get(task["category"], "food")
        question = f"Investigate recurring {category} complaints and suggest improvements."
        if task["kind"] == "manual":
            question = f"Summarize {category} complaints and suggest improvements."
        return run_agent(connection, MockAgentProvider(budget), question=question,
                         as_of=cutoff, threshold=2, budget=budget)


def finish_task(path, task, now, result, *, failure="incomplete_investigation", references=None):
    with control(path, write=True) as connection:
        current = has_lease(connection, task, now)
        if current is None:
            return {"status": "lease_lost", "task_id": task["id"]}
        report_id = None
        if current["cancel_requested"] or settings(connection)["stopped"]:
            status, event = "cancelled", "task_cancelled"
        elif result is not None and result.status == "completed" and result.draft is not None:
            body = asdict(result)
            if references is not None:
                body["reference_evidence"] = references
            cursor = connection.execute("""
                INSERT INTO autonomy_reports(task_id,created_at,mode,report_json) VALUES (?,?,'mock',?)
            """, (task["id"], stamp(now), json.dumps(body, allow_nan=False)))
            report_id = cursor.lastrowid
            status, event = "completed", "report_saved"
        elif current["attempts"] < MAX_ATTEMPTS:
            status, event = "queued", "task_retry_scheduled"
        else:
            status, event = "failed", "task_failed"
        close_attempt(connection, now, current, status,
                      delay=RETRY_DELAY_SECONDS if status == "queued" else 0, event=event,
                      reason=failure if status in ("queued", "failed") else None)
        return {"status": status, "task_id": task["id"], "report_id": report_id}


def tick(path, *, clock=utc_clock, runner=execute_task, enrich=None):
    task, status = claim_next(path, clock())
    if task is None:
        return {"status": status}
    budget = SupervisedBudget(path, task, clock)
    result = None
    references = None
    failure = "incomplete_investigation"
    try:
        budget.remaining_seconds()
        result = runner(path, task, budget)
        if result is not None and result.status == "completed" and enrich is not None:
            budget.remaining_seconds()
            references = enrich(task)
        budget.remaining_seconds()
    except (ReportError, sqlite3.Error, OSError):
        result = None
        failure = "runtime_error"
    return finish_task(path, task, clock(), result, failure=failure, references=references)
