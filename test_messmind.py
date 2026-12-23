"""Verify Phase 2 through fresh Python processes and isolated database files."""

from contextlib import closing
from pathlib import Path
import sqlite3
import subprocess
import sys
import tempfile
import unittest


APP = Path(__file__).with_name("messmind.py")


class PersistentMemoryTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.db = Path(temporary.name) / "test.sqlite3"

    def cli(self, *args, expected_code=0):
        result = subprocess.run(
            [sys.executable, str(APP), "--db", str(self.db), *args],
            capture_output=True, text=True, timeout=10,
        )
        self.assertEqual(result.returncode, expected_code, result.stderr)
        return result.stdout if expected_code == 0 else result.stderr

    def test_empty_database(self):
        for command in ("list", "analyze"):
            self.assertEqual(self.cli(command), "No complaints in this date range.\n")

    def test_repeat_reports_and_optional_description_survive_restart(self):
        self.assertIn("#1", self.cli("add", " Cold Food ", "--description", "Synthetic"))
        self.assertIn("#2", self.cli("add", "cold_food"))
        listing = self.cli("list")
        self.assertIn("cold_food | Synthetic", listing)
        self.assertIn("cold_food | (no description)", listing)
        self.assertIn("cold_food: 2 | FLAGGED", self.cli("analyze"))

    def test_seed_is_idempotent_and_thresholds_match_phase_one(self):
        self.assertIn("Added 5", self.cli("seed-demo"))
        self.assertIn("Added 0", self.cli("seed-demo"))
        self.assertEqual(len(self.cli("list").splitlines()), 5)
        for threshold, expected in ((1, 3), (2, 2), (3, 0)):
            with self.subTest(threshold=threshold):
                output = self.cli("analyze", "--threshold", str(threshold))
                self.assertEqual(output.count("FLAGGED"), expected)

    def test_date_filters_include_both_endpoints(self):
        self.cli("seed-demo")
        day = self.cli("list", "--start", "2026-12-02", "--end", "2026-12-02")
        self.assertEqual(len(day.splitlines()), 2)
        self.assertEqual(day.count("2026-12-02"), 2)
        self.assertEqual(len(self.cli("list", "--end", "2026-12-02").splitlines()), 4)
        self.assertEqual(len(self.cli("list", "--start", "2026-12-02").splitlines()), 3)
        self.assertNotIn("FLAGGED", self.cli("analyze", "--end", "2026-12-01"))

    def test_review_status_survives_restart_and_is_independent_of_flag(self):
        self.cli("seed-demo")
        self.cli("review", "cold_food", "in_review")
        self.assertIn("cold_food: 2 | FLAGGED | review: in_review", self.cli("analyze"))
        self.cli("review", "cold_food", "resolved")
        self.assertIn("cold_food: 2 | FLAGGED | review: resolved", self.cli("analyze"))
        filtered = self.cli("analyze", "--end", "2026-12-01")
        self.assertIn("cold_food: 1 | below threshold | review: resolved", filtered)

    def test_invalid_inputs_do_not_write_feedback(self):
        cases = (
            (("add", "   "), "Category must be non-empty"),
            (("list", "--start", "2026-02-30"), "YYYY-MM-DD"),
            (("list", "--start", "2026-12-02", "--end", "2026-12-01"), "on or before"),
            (("analyze", "--threshold", "0"), "positive integer"),
            (("analyze", "--threshold", "1.5"), "invalid int"),
            (("review", "missing", "resolved"), "No complaints exist"),
            (("review", "missing", "done"), "invalid choice"),
        )
        for args, message in cases:
            with self.subTest(args=args):
                self.assertIn(message, self.cli(*args, expected_code=2))
        self.assertIn("No complaints", self.cli("list"))

    def test_failed_seed_rolls_back_batch_and_partial_data(self):
        self.cli("list")
        with closing(sqlite3.connect(self.db)) as connection, connection:
            connection.execute("""
                CREATE TRIGGER reject_first_oily_report BEFORE INSERT ON complaints
                WHEN NEW.category = 'oily_food'
                BEGIN SELECT RAISE(ABORT, 'temporary write failure'); END;
            """)
        self.assertIn("temporary write failure", self.cli("seed-demo", expected_code=2))
        self.assertIn("No complaints", self.cli("list"))
        with closing(sqlite3.connect(self.db)) as connection, connection:
            connection.execute("DROP TRIGGER reject_first_oily_report")
        self.assertIn("Added 5", self.cli("seed-demo"))


if __name__ == "__main__":
    unittest.main()
