"""Durable task, safety review, report, and approval storage."""

from contextlib import closing, contextmanager
from datetime import datetime, timezone
import json
import sqlite3


SERIOUS_HYGIENE = frozenset((
    "serious_hygiene", "food_contamination", "pest_in_food", "suspected_foodborne_illness",
))
OPERATIONAL_ACTIONS = ("external_communication", "operational_change")
DDL = (
    """CREATE TABLE IF NOT EXISTS autonomy_settings (
        id INTEGER PRIMARY KEY CHECK(id=1), enabled INTEGER NOT NULL DEFAULT 0,
        stopped INTEGER NOT NULL DEFAULT 0, enabled_since TEXT NOT NULL DEFAULT '',
        weekday INTEGER NOT NULL DEFAULT 0, weekly_time TEXT NOT NULL DEFAULT '09:00',
        recurring_threshold INTEGER NOT NULL DEFAULT 3, daily_attempts INTEGER NOT NULL DEFAULT 4
    )""",
    """CREATE TABLE IF NOT EXISTS autonomy_tasks (
        id INTEGER PRIMARY KEY, task_key TEXT NOT NULL UNIQUE,
        kind TEXT NOT NULL CHECK(kind IN ('weekly','recurring','manual')),
        category TEXT NOT NULL, cutoff TEXT NOT NULL, status TEXT NOT NULL
            CHECK(status IN ('queued','running','completed','failed','cancelled')),
        attempts INTEGER NOT NULL DEFAULT 0, ready_at TEXT NOT NULL,
        lease_until TEXT, claim_token TEXT, cancel_requested INTEGER NOT NULL DEFAULT 0,
        created_at TEXT NOT NULL
    )""",
    """CREATE UNIQUE INDEX IF NOT EXISTS autonomy_single_running
       ON autonomy_tasks(status) WHERE status='running'""",
    """CREATE TABLE IF NOT EXISTS autonomy_attempts (
        task_id INTEGER NOT NULL REFERENCES autonomy_tasks(id), attempt INTEGER NOT NULL,
        utc_day TEXT NOT NULL, started_at TEXT NOT NULL, status TEXT NOT NULL,
        PRIMARY KEY(task_id,attempt)
    )""",
    """CREATE INDEX IF NOT EXISTS autonomy_attempt_days ON autonomy_attempts(utc_day)""",
    """CREATE TABLE IF NOT EXISTS autonomy_recurring_state (
        category TEXT PRIMARY KEY, active INTEGER NOT NULL, episode INTEGER NOT NULL
    )""",
    """CREATE TABLE IF NOT EXISTS autonomy_reports (
        id INTEGER PRIMARY KEY, task_id INTEGER NOT NULL UNIQUE REFERENCES autonomy_tasks(id),
        created_at TEXT NOT NULL, mode TEXT NOT NULL CHECK(mode='mock'), report_json TEXT NOT NULL
    )""",
    """CREATE TABLE IF NOT EXISTS hygiene_reviews (
        complaint_id INTEGER PRIMARY KEY REFERENCES complaints(id), priority TEXT NOT NULL,
        status TEXT NOT NULL CHECK(status IN ('pending','acknowledged')), opened_at TEXT NOT NULL
    )""",
    """CREATE TABLE IF NOT EXISTS autonomy_approvals (
        id INTEGER PRIMARY KEY, report_id INTEGER NOT NULL REFERENCES autonomy_reports(id),
        action TEXT NOT NULL CHECK(action IN ('external_communication','operational_change')),
        status TEXT NOT NULL CHECK(status IN ('pending','approved','rejected')),
        created_at TEXT NOT NULL, decided_at TEXT, UNIQUE(report_id,action)
    )""",
    """CREATE TABLE IF NOT EXISTS autonomy_audit (
        id INTEGER PRIMARY KEY, occurred_at TEXT NOT NULL, event TEXT NOT NULL,
        task_id INTEGER REFERENCES autonomy_tasks(id), metadata_json TEXT NOT NULL
    )""",
)


def utc_clock():
    return datetime.now(timezone.utc)


def stamp(now):
    return now.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def ensure_schema(connection):
    # Individual statements preserve the caller's feedback transaction.
    for statement in DDL:
        connection.execute(statement)
    connection.execute("INSERT OR IGNORE INTO autonomy_settings(id) VALUES (1)")


@contextmanager
def control(path, *, write=False):
    with closing(sqlite3.connect(path, timeout=2)) as connection, connection:
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        if write:
            connection.execute("BEGIN IMMEDIATE")
        yield connection


def audit(connection, now, event, *, task_id=None, **metadata):
    connection.execute("""
        INSERT INTO autonomy_audit(occurred_at,event,task_id,metadata_json) VALUES (?,?,?,?)
    """, (stamp(now), event, task_id, json.dumps(metadata, allow_nan=False)))


def flag_hygiene(connection, complaint_id, now):
    cursor = connection.execute("""
        INSERT OR IGNORE INTO hygiene_reviews(complaint_id,priority,status,opened_at)
        VALUES (?,'immediate','pending',?)
    """, (complaint_id, stamp(now)))
    if cursor.rowcount:
        audit(connection, now, "hygiene_escalated", complaint_id=complaint_id, priority="immediate")


def acknowledge_hygiene(path, now, complaint_id):
    with control(path, write=True) as connection:
        cursor = connection.execute("""
            UPDATE hygiene_reviews SET status='acknowledged' WHERE complaint_id=? AND status='pending'
        """, (complaint_id,))
        if cursor.rowcount:
            audit(connection, now, "hygiene_acknowledged", complaint_id=complaint_id)
        return bool(cursor.rowcount)


def request_approval(path, now, report_id, action):
    if action not in OPERATIONAL_ACTIONS:
        raise ValueError("Unsupported operational action.")
    with control(path, write=True) as connection:
        if not connection.execute("SELECT 1 FROM autonomy_reports WHERE id=?", (report_id,)).fetchone():
            raise ValueError("Improvement report does not exist.")
        written = connection.execute("""
            INSERT OR IGNORE INTO autonomy_approvals(report_id,action,status,created_at)
            VALUES (?,?,'pending',?)
        """, (report_id, action, stamp(now)))
        record = connection.execute("""
            SELECT * FROM autonomy_approvals WHERE report_id=? AND action=?
        """, (report_id, action)).fetchone()
        if written.rowcount:
            audit(connection, now, "approval_requested", approval_id=record["id"], action=action)
        return dict(record)


def decide_approval(path, now, approval_id, decision):
    if decision not in ("approved", "rejected"):
        raise ValueError("Choose approved or rejected.")
    with control(path, write=True) as connection:
        if connection.execute("SELECT stopped FROM autonomy_settings WHERE id=1").fetchone()[0]:
            raise ValueError("Clear the emergency stop before deciding operational approvals.")
        cursor = connection.execute("""
            UPDATE autonomy_approvals SET status=?,decided_at=? WHERE id=? AND status='pending'
        """, (decision, stamp(now), approval_id))
        if not cursor.rowcount:
            raise ValueError("There is no pending approval with that ID.")
        audit(connection, now, "approval_decided", approval_id=approval_id, decision=decision)
        return {"approval_id": approval_id, "status": decision, "action_executed": False}
