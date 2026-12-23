"""Integration checks against the offline dashboard and isolated synthetic data."""

from datetime import datetime, timezone
from http.client import HTTPConnection
import json
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch

from dashboard import DashboardServer, dashboard_state, handle_action, prepare_sample


class DashboardTests(unittest.TestCase):
    def setUp(self):
        directory = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.db = directory / "sample.sqlite3"
        fixed = datetime(2026, 12, 9, 8, 0, tzinfo=timezone.utc)
        self.enterContext(patch("dashboard.utc_clock", return_value=fixed))
        prepare_sample(self.db)

    def test_sample_seeding_persists_and_is_idempotent(self):
        prepare_sample(self.db)
        state = dashboard_state(self.db)
        self.assertEqual(state["total"], 13)
        self.assertFalse(state["autonomy"]["settings"]["enabled"])
        self.assertEqual(state["hygiene"][0]["status"], "pending")
        self.assertEqual(state["autonomy"]["tasks"], [])

    def test_add_review_and_analysis_use_existing_rules(self):
        complaint = handle_action(self.db, "/api/complaints", {
            "category": "cold food", "description": "Synthetic test.", "urgent": True,
        })
        handle_action(self.db, "/api/review", {"category": "cold_food", "status": "resolved"})
        dashboard = dashboard_state(self.db)
        self.assertEqual(dashboard["total"], 14)
        self.assertTrue(any(item["complaint_id"] == complaint["id"] for item in dashboard["hygiene"]))
        result = handle_action(self.db, "/api/analyze", {"threshold": 2, "strategy": "few-shot", "draft": True})
        self.assertEqual(result["mode"], "mock")
        self.assertEqual(result["draft"]["total"], 14)
        cold = next(item for item in result["counts"] if item[0] == "cold_food")
        self.assertEqual(cold[1:], (6, True, "resolved"))
        with self.assertRaises(ValueError):
            handle_action(self.db, "/api/analyze", {"threshold": 0})

    def test_investigation_modes_and_exhausted_budget(self):
        for engine, question, expected in (
            ("tool", "Are oily food complaints increasing compared to last week?", 2),
            ("plan", "Investigate recurring menu complaints and suggest improvements.", 4),
            ("agent", "Investigate why cold food complaints are increasing.", 4),
        ):
            with self.subTest(engine=engine):
                result = handle_action(self.db, "/api/investigate", {"engine": engine, "question": question})
                self.assertEqual((result["mode"], result["draft"]["total"]), ("mock", expected))
        result = handle_action(self.db, "/api/investigate", {
            "engine": "agent", "question": "Investigate why cold food complaints are increasing.", "api_calls": 0,
        })
        self.assertEqual((result["status"], result["draft"]), ("incomplete", None))
        self.assertIn("budget", result["message"])

    def test_autonomy_simulation_approval_and_emergency_stop(self):
        def send(action, **data):
            return handle_action(self.db, "/api/autonomy", {"action": action, **data})

        self.assertEqual(send("tick")["status"], "disabled")
        send("configure", weekday=2, weekly_time="09:00", recurring_threshold=3, daily_attempts=1)
        send("enable")
        conditional = send("tick")
        self.assertEqual(conditional["status"], "completed")
        self.assertEqual(send("manual", category="all")["poll"]["status"], "daily_budget_exhausted")
        send("configure", weekday=2, weekly_time="09:00", recurring_threshold=3, daily_attempts=3)
        weekly = send("simulate")
        self.assertEqual((weekly["status"], weekly["simulated_utc"]), ("completed", "2026-12-09T09:00:00+00:00"))
        report = handle_action(self.db, "/api/report", {"id": weekly["report_id"]})
        self.assertEqual(report["mode"], "mock")
        proposal = send("propose", id=report["id"], kind="external_communication")
        self.assertEqual(proposal["status"], "pending")
        self.assertFalse(send("decide", id=proposal["id"], decision="approved")["action_executed"])
        send("stop")
        self.assertEqual(send("tick")["status"], "stopped")
        with self.assertRaisesRegex(ValueError, "Emergency stop"):
            send("manual", category="cold_food")
        send("reset-stop")
        self.assertEqual(send("tick")["status"], "disabled")

    def test_http_assets_and_mock_only_same_origin_boundary(self):
        server = self.enterContext(DashboardServer(("127.0.0.1", 0), self.db))
        worker = threading.Thread(target=server.serve_forever, daemon=True)
        worker.start()
        self.addCleanup(worker.join, 2)
        self.addCleanup(server.shutdown)
        port = server.server_port
        with self.assertRaises(OSError):
            DashboardServer(("127.0.0.1", port), self.db)
        connection = HTTPConnection("127.0.0.1", port, timeout=4)
        self.addCleanup(connection.close)

        def call(method, path, body=None, **headers):
            connection.request(method, path, json.dumps(body) if body is not None else None, headers)
            reply = connection.getresponse()
            return reply.status, reply.read()

        self.assertIn(b"MessMind AI", call("GET", "/")[1])
        self.assertEqual(call("GET", "/app.js")[0], 200)
        self.assertEqual(call("GET", "/style.css")[0], 200)
        self.assertEqual(call("GET", "/.env")[0], 404)
        self.assertEqual(call("GET", "/api/state", Host="untrusted.example")[0], 403)
        state = json.loads(call("GET", "/api/state")[1])
        self.assertEqual(state["total"], 13)
        headers = {"Origin": f"http://127.0.0.1:{port}", "Content-Type": "application/json",
                   "X-MessMind-Token": state["token"]}
        self.assertEqual(call("POST", "/api/analyze", {"draft": True})[0], 403)
        self.assertEqual(call("POST", "/api/analyze", {"live": True}, **headers)[0], 400)
        status, body = call("POST", "/api/analyze", {"draft": True}, **headers)
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(body)["draft"]["total"], 13)
