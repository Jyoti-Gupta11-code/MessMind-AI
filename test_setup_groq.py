"""Check the setup's persistence and verification without touching the real key."""

from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import setup_groq


class SetupTests(unittest.TestCase):
    def test_initialization_preserves_settings_and_key_update_replaces_previous_value(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / ".env"
            with patch.object(setup_groq, "ENV_FILE", path):
                setup_groq.create_if_missing(path, setup_groq.TEMPLATE)
                setup_groq.change_key("test-first")
                setup_groq.create_if_missing(path, "should not overwrite")
                setup_groq.change_key("test-second")
            contents = path.read_text(encoding="utf-8")
            self.assertIn("GROQ_MODEL=openai/gpt-oss-20b", contents)
            self.assertEqual(contents.count("GROQ_API_KEY="), 1)
            self.assertIn("GROQ_API_KEY=test-second", contents)
            self.assertNotIn("test-first", contents)
            self.assertEqual(list(Path(temporary).glob(".env.*")), [])

    def test_hidden_prompt_retries_without_echoing_invalid_or_valid_inputs(self):
        import io
        from contextlib import redirect_stdout

        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / ".env"
            output = io.StringIO()
            with (
                patch.object(setup_groq, "ENV_FILE", path),
                patch.object(setup_groq.sys, "argv", ["setup_groq.py"]),
                patch.object(setup_groq.sys.stdin, "isatty", return_value=True),
                patch.object(setup_groq.getpass, "getpass",
                             side_effect=["", "bad input", "fixture-valid"]) as prompt,
                patch.object(setup_groq, "check_settings", return_value=0),
                redirect_stdout(output),
            ):
                self.assertEqual(setup_groq.main(), 0)
            self.assertEqual(prompt.call_count, 3)
            self.assertEqual(output.getvalue().count("Try again"), 2)
            self.assertNotIn("bad input", output.getvalue())
            self.assertNotIn("fixture-valid", output.getvalue())
            self.assertIn("GROQ_API_KEY=fixture-valid", path.read_text(encoding="utf-8"))

    def test_private_stdin_handoff_shows_confirmation_without_echoing_key(self):
        import io
        from contextlib import redirect_stdout

        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / ".env"
            output = io.StringIO()
            with (
                patch.object(setup_groq, "ENV_FILE", path),
                patch.object(setup_groq.sys, "argv", ["setup_groq.py", "--stdin-key"]),
                patch.object(setup_groq.sys, "stdin", io.StringIO("fixture-pasted\n")),
                patch.object(setup_groq, "check_settings", return_value=0),
                redirect_stdout(output),
            ):
                self.assertEqual(setup_groq.main(), 0)
            self.assertIn("key saved privately", output.getvalue())
            self.assertNotIn("fixture-pasted", output.getvalue())
            self.assertIn("GROQ_API_KEY=fixture-pasted", path.read_text(encoding="utf-8"))

    def test_gui_validates_and_saves_without_echoing(self):
        import setup_groq_gui

        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / ".env"
            with patch.object(setup_groq_gui, "ENV_FILE", path), patch.object(setup_groq, "ENV_FILE", path):
                self.assertFalse(setup_groq_gui.save_key("invalid with spaces")[0])
                self.assertFalse(path.exists())
                success, message = setup_groq_gui.save_key("  gsk_fixture_test  ")
                self.assertTrue(success)
                self.assertNotIn("gsk_fixture_test", message)
                self.assertIn("GROQ_API_KEY=gsk_fixture_test", path.read_text(encoding="utf-8"))

    def test_native_clipboard_import_with_dummy_unicode_data(self):
        import ctypes
        from unittest.mock import Mock
        import setup_groq_gui

        dummy = "gsk_dummy_clipboard"
        data = ctypes.create_string_buffer(("  " + dummy + "\0").encode("utf-16-le"))
        user32 = Mock()
        kernel32 = Mock()
        user32.OpenClipboard.return_value = True
        user32.GetClipboardData.return_value = 123
        kernel32.GlobalSize.return_value = ctypes.sizeof(data)
        kernel32.GlobalLock.return_value = ctypes.addressof(data)
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / ".env"
            with (
                patch.object(setup_groq_gui, "ENV_FILE", path),
                patch.object(setup_groq, "ENV_FILE", path),
                patch.object(setup_groq_gui, "clipboard_text",
                             side_effect=lambda: setup_groq_gui.read_windows_clipboard(user32, kernel32)),
            ):
                success, message = setup_groq_gui.import_key()
            self.assertTrue(success)
            self.assertNotIn(dummy, message)
            self.assertIn("GROQ_API_KEY=" + dummy, path.read_text(encoding="utf-8"))
        user32.GetClipboardData.assert_called_once_with(13)
        user32.CloseClipboard.assert_called_once()
        kernel32.GlobalUnlock.assert_called_once_with(123)

    def test_unavailable_clipboard_returns_safe_failure_without_writing(self):
        from unittest.mock import Mock
        import setup_groq_gui

        user32, kernel32 = Mock(), Mock()
        user32.OpenClipboard.return_value = True
        user32.GetClipboardData.return_value = 0
        with (
            patch.object(setup_groq_gui, "clipboard_text",
                         side_effect=lambda: setup_groq_gui.read_windows_clipboard(user32, kernel32)),
            patch.object(setup_groq_gui, "change_key") as writer,
        ):
            success, message = setup_groq_gui.import_key()
        self.assertFalse(success)
        self.assertIn("Could not read", message)
        user32.CloseClipboard.assert_called_once()
        writer.assert_not_called()
