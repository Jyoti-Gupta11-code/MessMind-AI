"""Loopback-only testing UI for the existing MessMind workflows."""

import argparse
import base64
import binascii
from collections import deque
from dataclasses import asdict
from datetime import timedelta
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import secrets
import socket
from types import SimpleNamespace
import webbrowser
import sqlite3
from time import monotonic

from agent_runtime import AgentLimits, MockAgentProvider, run_agent
from api_activity import ApiActivity
from autonomy import change_mode, configure, initialize, manual_trigger, settings, tick, weekly_slot
from autonomy_cli import inspect_state
from autonomy_store import acknowledge_hygiene, control, decide_approval, flag_hygiene, request_approval, utc_clock
from investigation import MockInvestigationProvider, investigate, open_read_only
from knowledge_base import ChunkSettings, KnowledgeBase
from llm_report import KNOWN_REPORT_CATEGORIES, ReportError
from messmind import DEFAULT_THRESHOLD, analyze_feedback, draft_feedback_report, open_database, parse_day, save_feedback, set_review_status
from planning import MockPlanningProvider, run_plan
from planning_budget import Budget, Limits
from report_prompts import DEFAULT_STRATEGY, PROMPT_TEMPLATES
from rag_report import cold_food_investigation, references, save_cold_food_report, task_references, wants_references
from evaluation import evaluate, history as evaluation_history


ROOT = Path(__file__).resolve().parent
SAMPLE_DB = ROOT / "work" / "local-dashboard" / "messmind.sqlite3"
ASSETS = {"/": ("index.html", "text/html"), "/style.css": ("style.css", "text/css"),
          "/app.js": ("app.js", "text/javascript")}


def prepare_sample(path, *, now=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    now = now or utc_clock()
    with open_database(path) as connection:
        initialize(connection)
        inserted = connection.execute("INSERT OR IGNORE INTO seed_batches VALUES ('dashboard_v1')")
        if not inserted.rowcount:
            return
        for category, offsets in {
            "cold_food": (1, 2, 4, 5, 9), "repeated_menu": (1, 3, 5, 11), "oily_food": (1, 3, 8),
        }.items():
            connection.executemany(
                "INSERT INTO complaints(category,description,recorded_at) VALUES (?,?,?)",
                [(category, "Synthetic dashboard sample.", f"{now.date() - timedelta(days=day)}T08:00:00Z")
                 for day in offsets],
            )
        set_review_status(connection, "cold_food", "in_review")
        set_review_status(connection, "repeated_menu", "pending")
        cursor = connection.execute("INSERT INTO complaints(category,description,recorded_at) VALUES (?,?,?)",
                                    ("serious_hygiene", "Synthetic safety review fixture.",
                                     f"{now.date() - timedelta(days=1)}T10:00:00Z"))
        flag_hygiene(connection, cursor.lastrowid, now)


def integer(data, name, *, low, high, default=None):
    value = data.get(name, default)
    if type(value) is not int or not low <= value <= high:
        raise ValueError(f"{name} must be an integer from {low} to {high}.")
    return value


def choice(data, name, allowed, default=None):
    value = data.get(name, default)
    if not isinstance(value, str) or value not in allowed:
        raise ValueError(f"Invalid selection for {name}.")
    return value


def date_range(data):
    start, end = data.get("start") or None, data.get("end") or None
    if (start is not None and not isinstance(start, str)) or (end is not None and not isinstance(end, str)):
        raise ValueError("Dates must use YYYY-MM-DD.")
    if start:
        parse_day(start)
    if end:
        parse_day(end)
    return start, end


def dashboard_state(path):
    with open_read_only(path) as connection:
        connection.row_factory = sqlite3.Row
        total = connection.execute("SELECT count(*) FROM complaints").fetchone()[0]
        recent = [{"id": identifier, "category": category, "description": description, "recorded_at": recorded}
                  for identifier, category, description, recorded in connection.execute("""
                    SELECT id,category,description,recorded_at FROM complaints
                    ORDER BY recorded_at DESC,id DESC LIMIT 100
                  """)]
        counts = analyze_feedback(connection)
    log_path = path.with_name("api_activity.jsonl")
    activity = []
    if log_path.exists():
        with log_path.open(encoding="utf-8") as file:
            for line in deque(file, maxlen=50):
                try:
                    activity.append(json.loads(line))
                except json.JSONDecodeError:
                    continue  # A concurrent append can leave the newest line incomplete.
    return {
        "day": utc_clock().date().isoformat(), "total": total, "complaints": recent, "counts": counts,
        "autonomy": inspect_state(path, "status"), "hygiene": inspect_state(path, "hygiene"),
        "reports": inspect_state(path, "reports"), "approvals": inspect_state(path, "approvals"),
        "audit": inspect_state(path, "audit"), "activity": list(reversed(activity)),
    }


def analyze(path, data):
    threshold = integer(data, "threshold", low=1, high=1000, default=2)
    start, end = date_range(data)
    strategy = choice(data, "strategy", PROMPT_TEMPLATES, DEFAULT_STRATEGY)
    with open_read_only(path) as connection:
        connection.row_factory = sqlite3.Row
        rows = analyze_feedback(connection, threshold, start, end)
    args = SimpleNamespace(db=path, live=False, prompt_strategy=strategy, threshold=threshold, start=start, end=end)
    draft = draft_feedback_report(args, rows) if rows and data.get("draft") is True else None
    return {"mode": "mock", "counts": rows, "draft": asdict(draft) if draft else None}


def investigation(path, data):
    engine = choice(data, "engine", ("tool", "plan", "agent"))
    question = data.get("question")
    as_of = parse_day(data.get("as_of") or utc_clock().date().isoformat())
    api_limit = integer(data, "api_calls", low=0, high=7 if engine == "agent" else 2,
                        default=7 if engine == "agent" else 2)
    if engine == "tool" and api_limit != 2:
        raise ValueError("Use the Plan or Adaptive mode to test adjustable budgets.")
    activity = ApiActivity(path.with_name("api_activity.jsonl"), live=False,
                           investigation=engine == "tool", planning=engine == "plan", agent=engine == "agent")
    started = monotonic()
    budget = None
    try:
        with open_read_only(path, timeout=0) as connection:
            if engine == "tool":
                result = investigate(connection, MockInvestigationProvider(), question=question,
                                     as_of=as_of, threshold=DEFAULT_THRESHOLD, activity=activity)
            else:
                budget = Budget(AgentLimits(api_calls=api_limit) if engine == "agent" else Limits(api_calls=api_limit))
                provider = MockAgentProvider(budget) if engine == "agent" else MockPlanningProvider(budget)
                runner = run_agent if engine == "agent" else run_plan
                result = runner(connection, provider, question=question, as_of=as_of,
                                threshold=DEFAULT_THRESHOLD, budget=budget, activity=activity)
    except ReportError:
        activity.report(outcome="failed", duration=monotonic() - started)
        raise
    activity.report(outcome=getattr(result, "status", "validated" if result.draft else "no_draft"),
                    duration=monotonic() - started)
    response = {"mode": "mock", "engine": engine, "api_slots_used": budget.api_calls if budget else None,
                **asdict(result)}
    if result.draft and wants_references(question):
        response["reference_evidence"] = references(question)
    return response


def autonomy_action(path, data):
    now = utc_clock()
    action = data.get("action")
    if action in ("enable", "disable", "stop", "reset-stop"):
        change_mode(path, now, action)
        return {"status": action}
    if action == "configure":
        configure(path, now, weekday=integer(data, "weekday", low=0, high=6),
                  weekly_time=data.get("weekly_time", ""),
                  recurring_threshold=integer(data, "recurring_threshold", low=1, high=1000),
                  daily_attempts=integer(data, "daily_attempts", low=0, high=10))
        return {"status": "settings saved"}
    if action == "tick":
        return tick(path, clock=utc_clock, enrich=task_references)
    if action == "simulate":
        with control(path) as connection:
            config = settings(connection)
        if not config["enabled"] or config["stopped"]:
            raise ValueError("Enable autonomy before simulating a scheduled poll.")
        slot = weekly_slot(now, config["weekday"], config["weekly_time"]) + timedelta(days=7)
        return {"simulated_utc": slot.isoformat(), **tick(path, clock=lambda: slot, enrich=task_references)}
    if action == "manual":
        category = choice(data, "category", KNOWN_REPORT_CATEGORIES | {"all"})
        queued = manual_trigger(path, now, category)
        return {"queued": queued, "poll": tick(path, clock=utc_clock, enrich=task_references)}
    if action == "ack":
        return {"acknowledged": acknowledge_hygiene(path, now, integer(data, "id", low=1, high=2**63-1))}
    if action == "propose":
        return request_approval(path, now, integer(data, "id", low=1, high=2**63-1),
                                choice(data, "kind", ("external_communication", "operational_change")))
    if action == "decide":
        return decide_approval(path, now, integer(data, "id", low=1, high=2**63-1),
                               choice(data, "decision", ("approved", "rejected")))
    raise ValueError("Unknown autonomy action.")


def handle_action(path, route, data):
    if route == "/api/evaluation":
        if data != {"action": "run"}:
            raise ValueError("Only the offline evaluation can run here.")
        return evaluate(path.with_name("evaluation.sqlite3"))
    if route == "/api/knowledge":
        return knowledge_action(path, data)
    if route == "/api/analyze":
        return analyze(path, data)
    if route == "/api/investigate":
        return investigation(path, data)
    if route == "/api/autonomy":
        return autonomy_action(path, data)
    if route == "/api/report":
        return inspect_state(path, "reports", integer(data, "id", low=1, high=2**63-1))
    category = data.get("category")
    if not isinstance(category, str) or not 1 <= len(category.strip()) <= 60:
        raise ValueError("Enter a category of 1 to 60 characters.")
    with open_database(path) as connection:
        if route == "/api/review":
            set_review_status(connection, category, choice(data, "status", ("pending", "in_review", "resolved")))
            return {"status": "review saved"}
        description = data.get("description", "")
        if not isinstance(description, str) or len(description) > 500:
            raise ValueError("Description must be at most 500 characters.")
        if "gsk_" in (category + description).casefold():
            raise ValueError("Remove credentials from the complaint.")
        recorded = save_feedback(connection, category, description, serious_hygiene=data.get("urgent") is True)
        return {"id": recorded, "status": "complaint saved"}


def knowledge_action(path, data):
    base = KnowledgeBase()
    action = data.get("action")
    if action in ("sync", "upload"):
        config = ChunkSettings(data.get("size", 140), data.get("overlap", 25))
        if action == "sync":
            return {"outcomes": base.sync(config, refresh=data.get("refresh") is True)}
        content = data.get("content")
        if not isinstance(content, str):
            raise ValueError("Choose a PDF or text file.")
        try:
            decoded = base64.b64decode(content, validate=True)
        except (ValueError, binascii.Error):
            raise ValueError("The upload encoding is invalid.") from None
        return {"outcomes": base.upload(data.get("title", ""), data.get("suffix"), decoded,
                                        data.get("kind"), config)}
    if action in ("search", "investigate", "save"):
        query = data.get("query")
        top_k = integer(data, "top_k", low=1, high=10, default=4)
        minimum = data.get("minimum", 0.12)
        if type(minimum) not in (int, float) or not 0 <= minimum <= 1:
            raise ValueError("Similarity threshold must be from zero to one.")
        kind = data.get("kind", "official")
        if action == "search":
            return {"sources": base.search(query, top_k=top_k, minimum=minimum, kind=kind)}
        if not isinstance(query, str) or "cold food" not in query.casefold():
            raise ValueError("The combined demonstration currently supports cold-food investigations.")
        report = cold_food_investigation(path, query, top_k=top_k, minimum=minimum, kind=kind)
        if action == "save":
            report["report_id"] = save_cold_food_report(path, report)
        return report
    raise ValueError("Unknown knowledge base action.")


class DashboardServer(ThreadingHTTPServer):
    allow_reuse_address = False

    def __init__(self, address, db):
        self.db = db
        self.token = secrets.token_urlsafe(24)
        self.browser_seen = False
        super().__init__(address, DashboardHandler)
        self.host_header = f"127.0.0.1:{self.server_port}"

    def server_bind(self):
        if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        super().server_bind()

    def handle_error(self, request, client_address):
        # Client disconnects and unexpected request errors must not log bodies.
        print("A local dashboard request ended unexpectedly.", flush=True)


class DashboardHandler(BaseHTTPRequestHandler):
    server_version = "MessMind"

    def log_message(self, format, *args):
        pass  # Keep request paths and user data out of the server log.

    def send_body(self, status, kind, body):
        self.send_response(status)
        self.send_header("Content-Type", kind + "; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Security-Policy", "default-src 'self'; frame-ancestors 'none'; base-uri 'none'")
        self.end_headers()
        self.wfile.write(body)

    def json_reply(self, data, status=200):
        self.send_body(status, "application/json", json.dumps(data).encode())

    def do_GET(self):
        if self.headers.get("Host") != self.server.host_header:
            self.json_reply({"error": "Use the displayed localhost URL."}, 403)
        elif self.path == "/api/evaluation":
            try:
                self.json_reply(evaluation_history(self.server.db.with_name("evaluation.sqlite3")))
            except (OSError, sqlite3.Error):
                self.json_reply({"error": "Evaluation history is unavailable."}, 503)
        elif self.path == "/api/knowledge":
            try:
                self.json_reply(KnowledgeBase().status())
            except (OSError, sqlite3.Error):
                self.json_reply({"error": "The knowledge index is unavailable."}, 503)
        elif self.path == "/api/state":
            try:
                self.json_reply(dashboard_state(self.server.db) | {"token": self.server.token})
                if self.headers.get("Sec-Fetch-Site") == "same-origin" and not self.server.browser_seen:
                    self.server.browser_seen = True
                    print("Local browser loaded the dashboard and requested sample data.", flush=True)
            except (OSError, sqlite3.Error):
                self.json_reply({"error": "The sample database is unavailable."}, 503)
        elif self.path in ASSETS:
            filename, kind = ASSETS[self.path]
            self.send_body(200, kind, (ROOT / "dashboard_ui" / filename).read_bytes())
        else:
            self.json_reply({"error": "Page not found."}, 404)

    def do_POST(self):
        host = self.server.host_header
        if (self.headers.get("Host") != host or self.headers.get("Origin") != f"http://{host}"
                or not secrets.compare_digest(self.headers.get("X-MessMind-Token", ""), self.server.token)):
            self.json_reply({"error": "Request must come from the local dashboard."}, 403)
            return
        if self.path not in ("/api/analyze", "/api/investigate", "/api/autonomy", "/api/report", "/api/knowledge",
                             "/api/complaints", "/api/review", "/api/evaluation"):
            self.json_reply({"error": "Action not found."}, 404)
            return
        try:
            size = int(self.headers.get("Content-Length", "0"))
            limit = 12 * 1024 * 1024 if self.path == "/api/knowledge" else 8192
            if not 1 <= size <= limit or self.headers.get_content_type() != "application/json":
                raise ValueError("Expected a small JSON request.")
            try:
                data = json.loads(self.rfile.read(size))
            except (UnicodeError, ValueError, RecursionError):
                raise ValueError("Request contains invalid JSON.") from None
            if not isinstance(data, dict) or any(key in data for key in ("live", "api_key", "provider")):
                raise ValueError("The dashboard accepts mock-mode actions only.")
            self.json_reply(handle_action(self.server.db, self.path, data))
        except (ValueError, TypeError) as error:
            self.json_reply({"error": str(error) if isinstance(error, ValueError) else "Invalid request fields."}, 400)
        except (OSError, sqlite3.Error):
            self.json_reply({"error": "The local operation could not complete."}, 503)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--open", action="store_true", help="Open the local URL in the default browser")
    args = parser.parse_args()
    if not 1024 <= args.port <= 65526:
        parser.error("Use a port from 1024 to 65526.")
    prepare_sample(SAMPLE_DB)
    for port in range(args.port, args.port + 10):
        try:
            server = DashboardServer(("127.0.0.1", port), SAMPLE_DB)
            break
        except OSError as error:
            if error.errno not in (48, 98, 10013, 10048) and getattr(error, "winerror", None) not in (10013, 10048):
                raise
    else:
        parser.exit(2, "No free dashboard port in the requested range.\n")
    url = f"http://{server.host_header}/"
    print(f"MessMind dashboard: {url}", flush=True)
    with server:
        if args.open:
            webbrowser.open(url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            print("Dashboard stopped.", flush=True)


if __name__ == "__main__":
    main()
