"""Deterministic supervised-scheduler simulation on temporary databases."""

from datetime import datetime, timedelta, timezone
from pathlib import Path
import tempfile

from autonomy import LEASE_SECONDS, change_mode, claim_next, configure, finish_task, initialize, manual_trigger, tick
from autonomy_store import control, decide_approval, request_approval


START = datetime(2026, 12, 7, 8, 55, tzinfo=timezone.utc)


def seed_autonomy(connection):
    complaints = [("cold_food", "2026-12-03T12:00:00Z")] * 2
    complaints += [("oily_food", "2026-12-06T12:00:00Z")] * 4
    connection.executemany("INSERT INTO complaints(category,recorded_at) VALUES (?,?)", complaints)


def run_demo(open_database):
    from messmind import save_feedback

    print("Offline autonomy simulation | mock investigations | temporary SQLite")
    with tempfile.TemporaryDirectory() as directory:
        db = Path(directory) / "scheduler.sqlite3"
        with open_database(db) as connection:
            initialize(connection)
            seed_autonomy(connection)
            urgent_id = save_feedback(connection, "serious_hygiene", "Synthetic fixture.")
        print(f"Disabled autonomy: {tick(db, clock=lambda: START)['status']}")
        with control(db) as connection:
            review = connection.execute("SELECT * FROM hygiene_reviews WHERE complaint_id=?", (urgent_id,)).fetchone()
            print(f"One hygiene complaint: {review['priority']} review, {review['status']}")

        configure(db, START, weekly_time="09:00", recurring_threshold=3)
        change_mode(db, START, "enable")
        due = START + timedelta(minutes=5)
        weekly = tick(db, clock=lambda: due)
        recurring = tick(db, clock=lambda: due)
        print(f"Weekly report: {weekly['status']}; report ID {weekly['report_id']}")
        print(f"Recurring threshold exceeded (4 > 3): {recurring['status']}; report ID {recurring['report_id']}")
        print(f"Duplicate poll: {tick(db, clock=lambda: due)['status']}")

        proposal = request_approval(db, due, weekly["report_id"], "operational_change")
        decision = decide_approval(db, due, proposal["id"], "approved")
        print(f"Human approval: {proposal['status']} -> {decision['status']}; action executed: {decision['action_executed']}")

        configure(db, due, daily_attempts=2)
        requested = manual_trigger(db, due, "cold_food")
        print(f"Manual task {requested['task_id']} waits: {tick(db, clock=lambda: due)['status']}")
        tomorrow = due + timedelta(days=1)
        original, _ = claim_next(db, tomorrow)
        recovered = tick(db, clock=lambda: tomorrow + timedelta(seconds=LEASE_SECONDS + 1))
        stale = finish_task(db, original, tomorrow + timedelta(seconds=LEASE_SECONDS + 1), None)
        print(f"Restart recovery: {recovered['status']}; obsolete worker: {stale['status']}")

        future = due + timedelta(days=2)
        manual_trigger(db, future, "oily_food")
        interrupted, _ = claim_next(db, future)
        change_mode(db, future, "stop")
        cancelled = finish_task(db, interrupted, future, None)
        print(f"Emergency stop: {cancelled['status']}; next poll: {tick(db, clock=lambda: future)['status']}")

        failing = Path(directory) / "empty.sqlite3"
        with open_database(failing) as connection:
            initialize(connection)
        manual_trigger(failing, START, "cold_food")
        first = tick(failing, clock=lambda: START)
        second = tick(failing, clock=lambda: START + timedelta(minutes=1))
        print(f"Failed investigation recovery: {first['status']} for one retry -> {second['status']}; no draft")
