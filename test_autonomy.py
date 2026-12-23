"""Verify task durability and supervision using synthetic data and no network."""

from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
import json
from pathlib import Path
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from autonomy import (
    LEASE_SECONDS, change_mode, claim_next, configure, execute_task, finish_task,
    initialize, manual_trigger, tick,
)
from autonomy_cli import inspect_state, scheduler_loop
from autonomy_demo import START, seed_autonomy
from autonomy_store import acknowledge_hygiene, control, decide_approval, request_approval
from messmind import open_database, save_feedback


class AutonomyTests(unittest.TestCase):
    def setUp(self):
        self.folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.path = self.folder / "test.sqlite3"
        self.now = START
        with open_database(self.path) as connection:
            initialize(connection)
            seed_autonomy(connection)

    def poll(self, **kwargs):
        return tick(self.path, clock=lambda: self.now, **kwargs)

    def tasks(self):
        return inspect_state(self.path, "status")["tasks"]

    def reports(self):
        return inspect_state(self.path, "reports")

    def test_disabled_automatic_triggers_but_manual_is_explicit_and_deduplicated(self):
        self.assertEqual(self.poll()["status"], "disabled")
        self.assertEqual(self.tasks(), [])
        first = manual_trigger(self.path, self.now, "cold_food")
        second = manual_trigger(self.path, self.now, "cold_food")
        self.assertEqual(first["task_id"], second["task_id"])
        self.assertFalse(second["created"])
        self.assertEqual(self.poll()["status"], "completed")
        self.assertEqual(len(self.reports()), 1)
        self.assertEqual(self.poll()["status"], "disabled")

    def test_weekly_schedule_respects_utc_time_and_saves_one_validated_report(self):
        configure(self.path, self.now, weekly_time="09:02", recurring_threshold=100)
        change_mode(self.path, self.now, "enable")
        self.now += timedelta(minutes=6)
        self.assertEqual(self.poll()["status"], "idle")
        self.now += timedelta(minutes=1)
        outcome = self.poll()
        report = inspect_state(self.path, "reports", outcome["report_id"])
        self.assertEqual((report["mode"], report["report"]["draft"]["total"]), ("mock", 6))
        self.assertEqual(report["report"]["steps"][0]["observation"]["end"], "2026-12-06")
        self.assertEqual(self.poll()["status"], "idle")
        self.assertEqual(len(self.reports()), 1)

    def test_threshold_is_strict_and_stays_deduplicated_until_new_episode(self):
        configure(self.path, self.now, recurring_threshold=4, weekly_time="23:59")
        change_mode(self.path, self.now, "enable")
        self.assertEqual(self.poll()["status"], "idle")
        configure(self.path, self.now, recurring_threshold=3)
        self.assertEqual(self.poll()["status"], "completed")
        self.assertEqual(self.poll()["status"], "idle")
        self.now += timedelta(days=8)
        self.poll()
        with control(self.path, write=True) as connection:
            connection.executemany("INSERT INTO complaints(category,recorded_at) VALUES ('oily_food',?)",
                                   [("2026-12-15T01:00:00Z",)] * 4)
        self.assertEqual(self.poll()["status"], "completed")
        recurring = [task for task in self.tasks() if task["kind"] == "recurring"]
        self.assertEqual(len(recurring), 2)

    def test_serious_hygiene_event_is_immediate_and_atomic_even_when_stopped(self):
        change_mode(self.path, self.now, "stop")
        with open_database(self.path) as connection:
            complaint_id = save_feedback(connection, "food_contamination", "fixture-private-description")
        with self.assertRaises(RuntimeError), open_database(self.path) as connection:
            save_feedback(connection, "oily_food", serious_hygiene=True)
            raise RuntimeError("Rollback fixture")
        rows = inspect_state(self.path, "hygiene")
        self.assertEqual([(row["complaint_id"], row["priority"], row["status"]) for row in rows],
                         [(complaint_id, "immediate", "pending")])
        self.assertTrue(acknowledge_hygiene(self.path, self.now, complaint_id))
        self.assertFalse(acknowledge_hygiene(self.path, self.now, complaint_id))
        self.assertNotIn("fixture-private-description", json.dumps(inspect_state(self.path, "audit")))

    def test_concurrent_workers_get_at_most_one_active_claim(self):
        manual_trigger(self.path, self.now, "cold_food")
        manual_trigger(self.path, self.now, "oily_food")
        with ThreadPoolExecutor(max_workers=2) as pool:
            claims = list(pool.map(lambda _: claim_next(self.path, self.now), range(2)))
        self.assertEqual(sorted(status for _, status in claims), ["busy", "claimed"])
        self.assertEqual(sorted(task["status"] for task in self.tasks()), ["queued", "running"])

    def test_restart_reclaims_same_task_and_fences_previous_worker(self):
        queued = manual_trigger(self.path, self.now, "cold_food")
        old, _ = claim_next(self.path, self.now)
        self.assertEqual(self.poll()["status"], "busy")
        self.now += timedelta(seconds=LEASE_SECONDS + 1)
        outcome = self.poll()
        self.assertEqual((outcome["status"], outcome["task_id"]), ("completed", queued["task_id"]))
        self.assertEqual(self.tasks()[0]["attempts"], 2)
        self.assertEqual(finish_task(self.path, old, self.now, None)["status"], "lease_lost")
        self.assertEqual(len(self.reports()), 1)

    def test_stop_during_execution_blocks_publication_and_requires_explicit_reset(self):
        queued = manual_trigger(self.path, self.now, "cold_food")
        other = manual_trigger(self.path, self.now, "oily_food")

        def interrupt(path, task, budget):
            draft = execute_task(path, task, budget)
            self.assertIsNotNone(draft.draft)
            change_mode(path, self.now, "stop")
            return draft

        outcome = self.poll(runner=interrupt)
        self.assertEqual((outcome["status"], outcome["task_id"]), ("cancelled", queued["task_id"]))
        self.assertEqual(self.reports(), [])
        self.assertEqual({row["id"]: row["status"] for row in self.tasks()}[other["task_id"]], "cancelled")
        self.assertEqual(self.poll()["status"], "stopped")
        with self.assertRaisesRegex(ValueError, "Emergency stop"):
            manual_trigger(self.path, self.now, "all")
        change_mode(self.path, self.now, "reset-stop")
        self.assertEqual(self.poll()["status"], "disabled")

    def test_daily_budget_counts_failed_attempts_and_defers_work(self):
        configure(self.path, self.now, daily_attempts=1)
        manual_trigger(self.path, self.now, "cold_food")
        self.assertEqual(self.poll(runner=lambda *args: None)["status"], "queued")
        self.now += timedelta(minutes=1)
        self.assertEqual(self.poll()["status"], "daily_budget_exhausted")
        self.assertEqual(self.poll()["status"], "daily_budget_exhausted")
        events = [entry["event"] for entry in inspect_state(self.path, "audit")]
        self.assertEqual(events.count("daily_budget_exhausted"), 1)
        self.now += timedelta(days=1)
        self.assertEqual(self.poll()["status"], "completed")
        self.assertEqual(self.tasks()[0]["attempts"], 2)

    def test_failed_investigation_retries_once_after_delay_then_stops(self):
        manual_trigger(self.path, self.now, "repeated_menu")
        self.assertEqual(self.poll()["status"], "queued")
        self.assertEqual(self.poll()["status"], "disabled")
        self.now += timedelta(minutes=1)
        self.assertEqual(self.poll()["status"], "failed")
        self.assertEqual(self.tasks()[0]["attempts"], 2)
        self.assertEqual(self.reports(), [])

    def test_human_approval_is_durable_idempotent_and_only_records_decision(self):
        with self.assertRaisesRegex(ValueError, "does not exist"):
            request_approval(self.path, self.now, 999, "operational_change")
        manual_trigger(self.path, self.now, "cold_food")
        report_id = self.poll()["report_id"]
        proposal = request_approval(self.path, self.now, report_id, "external_communication")
        duplicate = request_approval(self.path, self.now, report_id, "external_communication")
        self.assertEqual(proposal, duplicate)
        self.assertEqual(proposal["status"], "pending")
        result = decide_approval(self.path, self.now, proposal["id"], "approved")
        self.assertEqual(result, {"approval_id": proposal["id"], "status": "approved", "action_executed": False})
        with self.assertRaisesRegex(ValueError, "no pending approval"):
            decide_approval(self.path, self.now, proposal["id"], "rejected")

    def test_scheduler_handles_poll_failure_without_printing_exception(self):
        with patch("autonomy_cli.tick", side_effect=sqlite3.OperationalError("fixture-sensitive-error")), \
                patch("sys.stderr") as stderr:
            scheduler_loop(self.path, poll_seconds=1, max_ticks=1)
            self.assertNotIn("fixture-sensitive-error", str(stderr.mock_calls))
        self.assertEqual(inspect_state(self.path, "audit")[0]["event"], "scheduler_poll_failed")

    def test_cli_mock_only_and_hygiene_visible_across_processes(self):
        app = Path(__file__).with_name("messmind.py")
        base = [sys.executable, "-B", str(app), "--db", str(self.path)]
        added = subprocess.run(base + ["add", "cold_food", "--serious-hygiene"],
                               check=True, capture_output=True, text=True)
        self.assertIn("immediate local human review", added.stdout)
        found = subprocess.run(base + ["autonomy", "hygiene"], check=True, capture_output=True, text=True)
        self.assertEqual(json.loads(found.stdout)[0]["status"], "pending")
        refused = subprocess.run(base + ["autonomy", "tick", "--live"], capture_output=True, text=True)
        self.assertEqual(refused.returncode, 2)
        self.assertIn("unrecognized arguments", refused.stderr)
