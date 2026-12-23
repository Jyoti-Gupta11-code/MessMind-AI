"""Operator commands for explicit foreground scheduling and local review."""

from dataclasses import asdict
import json
import sqlite3
import sys
import time

from autonomy import TASK_LIMITS, change_mode, configure, initialize, manual_trigger, settings, tick
from autonomy_store import (
    OPERATIONAL_ACTIONS, acknowledge_hygiene, audit, control, decide_approval, request_approval, utc_clock,
)
from llm_report import KNOWN_REPORT_CATEGORIES
from rag_report import task_references


def configure_commands(commands):
    commands.add_parser("demo-autonomy", help="Demonstrate supervised scheduling offline")
    root = commands.add_parser("autonomy", help="Manage supervised, mock-only local tasks")
    operations = root.add_subparsers(dest="operation", required=True)
    for name in ("enable", "disable", "stop", "reset-stop", "status", "tick", "audit", "hygiene", "approvals"):
        operations.add_parser(name)
    config = operations.add_parser("configure")
    config.add_argument("--weekday", type=int, help="Weekly UTC day: Monday=0, Sunday=6")
    config.add_argument("--weekly-time", help="Weekly time in UTC, HH:MM")
    config.add_argument("--recurring-threshold", type=int)
    config.add_argument("--daily-attempts", type=int)
    scheduler = operations.add_parser("run", help="Run a foreground scheduler until stopped")
    scheduler.add_argument("--poll-seconds", type=int, default=15)
    scheduler.add_argument("--max-ticks", type=int, help="Optional finite foreground poll count")
    manual = operations.add_parser("manual")
    manual.add_argument("--category", choices=("all", *sorted(KNOWN_REPORT_CATEGORIES)), default="all")
    manual.add_argument("--enqueue-only", action="store_true")
    report = operations.add_parser("reports")
    report.add_argument("--id", type=int)
    hygiene = operations.add_parser("acknowledge-hygiene")
    hygiene.add_argument("complaint_id", type=int)
    proposal = operations.add_parser("propose")
    proposal.add_argument("report_id", type=int)
    proposal.add_argument("action", choices=OPERATIONAL_ACTIONS)
    approval = operations.add_parser("decide")
    approval.add_argument("approval_id", type=int)
    approval.add_argument("decision", choices=("approved", "rejected"))


def scheduler_loop(path, poll_seconds, max_ticks):
    if not 1 <= poll_seconds <= 60 or (max_ticks is not None and max_ticks < 1):
        raise ValueError("Poll seconds must be 1 to 60, and max ticks must be positive.")
    completed = 0
    try:
        while max_ticks is None or completed < max_ticks:
            try:
                result = tick(path, enrich=task_references)
                if result["status"] not in ("idle", "busy"):
                    print(json.dumps(result), flush=True)
                if result["status"] in ("stopped", "disabled"):
                    return
            except (sqlite3.Error, OSError):
                try:
                    with control(path, write=True) as connection:
                        audit(connection, utc_clock(), "scheduler_poll_failed")
                except (sqlite3.Error, OSError):
                    pass
                print("Scheduler poll failed. The next poll will check durable task state.", file=sys.stderr, flush=True)
            completed += 1
            if max_ticks is None or completed < max_ticks:
                time.sleep(poll_seconds)
    except KeyboardInterrupt:
        print("Foreground scheduler stopped. Task state is saved.")


def inspect_state(path, operation, report_id=None):
    with control(path) as connection:
        if operation == "status":
            tasks = connection.execute("""
                SELECT id,kind,category,cutoff,status,attempts,ready_at,lease_until,cancel_requested
                FROM autonomy_tasks ORDER BY id DESC LIMIT 50
            """)
            config = dict(settings(connection))
            daily_envelope = {
                key: value * config["daily_attempts"]
                for key, value in asdict(TASK_LIMITS).items()
            }
            return {"settings": config, "mode": "mock", "per_task_limits": asdict(TASK_LIMITS),
                    "daily_reserved_limits": daily_envelope, "tasks": [dict(row) for row in tasks]}
        if operation == "reports":
            if report_id is not None:
                row = connection.execute("SELECT * FROM autonomy_reports WHERE id=?", (report_id,)).fetchone()
                if row is None:
                    raise ValueError("Improvement report does not exist.")
                result = dict(row)
                result["report"] = json.loads(result.pop("report_json"))
                return result
            query = "SELECT id,task_id,created_at,mode FROM autonomy_reports ORDER BY id DESC LIMIT 50"
        elif operation == "hygiene":
            query = """SELECT * FROM hygiene_reviews
                       ORDER BY CASE status WHEN 'pending' THEN 0 ELSE 1 END, complaint_id DESC LIMIT 50"""
        elif operation == "approvals":
            query = "SELECT * FROM autonomy_approvals ORDER BY id DESC LIMIT 50"
        else:
            query = "SELECT * FROM autonomy_audit ORDER BY id DESC LIMIT 50"
        return [dict(row) for row in connection.execute(query)]


def run_command(args, open_database):
    if args.command == "demo-autonomy":
        from autonomy_demo import run_demo

        run_demo(open_database)
        return
    with open_database(args.db) as connection:
        initialize(connection)
    now = utc_clock()
    op = args.operation
    if op == "run":
        scheduler_loop(args.db, args.poll_seconds, args.max_ticks)
        return
    if op in ("enable", "disable", "stop", "reset-stop"):
        change_mode(args.db, now, op)
        result = inspect_state(args.db, "status")
    elif op == "configure":
        changes = {name: getattr(args, name) for name in
                   ("weekday", "weekly_time", "recurring_threshold", "daily_attempts")
                   if getattr(args, name) is not None}
        configure(args.db, now, **changes)
        result = inspect_state(args.db, "status")
    elif op == "tick":
        result = tick(args.db, enrich=task_references)
    elif op == "manual":
        result = {"queued": manual_trigger(args.db, now, args.category)}
        if not args.enqueue_only:
            result["scheduler"] = tick(args.db, enrich=task_references)
    elif op == "acknowledge-hygiene":
        result = {"acknowledged": acknowledge_hygiene(args.db, now, args.complaint_id)}
    elif op == "propose":
        result = request_approval(args.db, now, args.report_id, args.action)
    elif op == "decide":
        result = decide_approval(args.db, now, args.approval_id, args.decision)
    else:
        result = inspect_state(args.db, op, getattr(args, "id", None))
    print(json.dumps(result))
