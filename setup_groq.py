"""Create and verify local Groq configuration without printing credentials."""

import argparse
import getpass
import os
from pathlib import Path
import re
import sys
import tempfile
import warnings

from groq_provider import DEFAULT_MODEL, ENV_FILE


TEMPLATE = "# Local Groq settings. Keep the actual key private.\nGROQ_API_KEY=\n" f"GROQ_MODEL={DEFAULT_MODEL}\n"
KEY_FORMAT = re.compile(r"[A-Za-z0-9_-]+")
KEY_LINE = re.compile(r"(?m)^[ \t]*(?:export[ \t]+)?GROQ_API_KEY[ \t]*=.*$")


def create_if_missing(path, content):
    try:
        with path.open("x", encoding="utf-8", newline="\n") as file:
            file.write(content)
    except FileExistsError:
        pass


def change_key(key):
    existing = ENV_FILE.read_text(encoding="utf-8-sig")
    remaining = KEY_LINE.sub("", existing).strip()
    # The temporary file is covered by the same Git ignore rule as .env.
    temporary = tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", newline="\n", dir=ENV_FILE.parent,
        prefix=".env.", delete=False,
    )
    try:
        with temporary:
            temporary.write(f"{remaining}\nGROQ_API_KEY={key}\n")
        os.replace(temporary.name, ENV_FILE)
    finally:
        Path(temporary.name).unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--initialize", action="store_true", help="Create missing templates without prompting")
    mode.add_argument("--check", action="store_true", help="Check local settings and imports without network access")
    mode.add_argument('--stdin-key', action='store_true', help=argparse.SUPPRESS)
    args = parser.parse_args()
    try:
        create_if_missing(ENV_FILE.with_name(".env.example"), TEMPLATE)
        create_if_missing(ENV_FILE, TEMPLATE)
        if args.initialize:
            print("Groq configuration files are ready.")
            return 0

        if args.stdin_key:
            if sys.stdin.isatty():
                print("Use the secure setup launcher for interactive entry.", file=sys.stderr)
                return 2
            key = sys.stdin.read(8192).strip()
            if not KEY_FORMAT.fullmatch(key):
                print("No key saved. The supplied key format is invalid.", file=sys.stderr)
                return 2
        elif not args.check:
            if not sys.stdin.isatty():
                print("Open setup in an interactive terminal with hidden input.", file=sys.stderr)
                return 2
            while True:
                with warnings.catch_warnings():
                    warnings.simplefilter("error", getpass.GetPassWarning)
                    key = getpass.getpass("Enter your Groq API key (input is hidden): ").strip()
                if KEY_FORMAT.fullmatch(key):
                    break
                print("Empty or invalid key. Try again, or press Ctrl+C to cancel.")

        if not args.check:
            change_key(key)
            print("Groq key saved privately.")
        return check_settings()
    except (EOFError, KeyboardInterrupt, getpass.GetPassWarning):
        print("Secure input canceled or unavailable. No key saved.", file=sys.stderr)
        return 2
    except (OSError, UnicodeError):
        print("Could not access the local configuration files.", file=sys.stderr)
        return 2


def check_settings():
    try:
        import openai
        from dotenv import dotenv_values
    except ImportError:
        print("Live dependencies are unavailable. No network request made.", file=sys.stderr)
        return 2

    from groq_provider import GroqProvider
    from llm_report import ReportError

    local = dotenv_values(ENV_FILE, interpolate=False)
    key = os.environ.get("GROQ_API_KEY", local.get("GROQ_API_KEY")) or ""
    if not KEY_FORMAT.fullmatch(key.strip()):
        print("No usable Groq key is configured. No network request made.")
        return 2
    model = (os.environ.get("GROQ_MODEL", local.get("GROQ_MODEL")) or "").strip() or DEFAULT_MODEL
    try:
        GroqProvider(verified_model=model, approved=True)
    except ReportError:
        print("Groq settings could not be validated. No network request made.", file=sys.stderr)
        return 2
    print("Groq key present. SDK and configuration verified locally. No network request made.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
