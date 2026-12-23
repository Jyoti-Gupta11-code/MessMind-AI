"""Import a Groq credential directly from the Windows clipboard."""

import ctypes
import re
import sys
import tkinter as tk
from tkinter import ttk

from setup_groq import ENV_FILE, TEMPLATE, change_key, create_if_missing


GROQ_KEY_FORMAT = re.compile(r"gsk_[A-Za-z0-9_-]+")


def save_key(value):
    """Validate and store the credential, returning only a safe status message."""
    key = value.strip()
    if not GROQ_KEY_FORMAT.fullmatch(key):
        return False, "Enter a Groq key beginning with gsk_ and containing no spaces."
    try:
        create_if_missing(ENV_FILE, TEMPLATE)
        change_key(key)
    except (OSError, UnicodeError):
        return False, "Could not save the key. Check that the project folder is writable and retry."
    return True, "API key saved privately. No network request was made."


TITLE = "MessMind AI - Groq API key"


CF_UNICODETEXT = 13
MAX_CLIPBOARD_BYTES = 8192


def read_windows_clipboard(user32, kernel32):
    """Read bounded Unicode text without modifying the system clipboard."""
    if not user32.OpenClipboard(None):
        raise OSError("Clipboard unavailable.")
    try:
        handle = user32.GetClipboardData(CF_UNICODETEXT)
        if not handle:
            raise OSError("Clipboard does not contain text.")
        size = kernel32.GlobalSize(handle)
        if size < 2 or size > MAX_CLIPBOARD_BYTES:
            raise OSError("Clipboard text size is invalid.")
        pointer = kernel32.GlobalLock(handle)
        if not pointer:
            raise OSError("Clipboard data is unavailable.")
        try:
            data = ctypes.string_at(pointer, size - size % 2)
            text, terminator, _ = data.decode("utf-16-le", errors="replace").partition("\0")
            if not terminator:
                raise OSError("Clipboard text is invalid.")
            return text
        finally:
            kernel32.GlobalUnlock(handle)
    finally:
        user32.CloseClipboard()


def clipboard_text():
    user32 = ctypes.windll.user32
    kernel32 = ctypes.windll.kernel32
    user32.OpenClipboard.argtypes = (ctypes.c_void_p,)
    user32.GetClipboardData.argtypes = (ctypes.c_uint,)
    user32.GetClipboardData.restype = ctypes.c_void_p
    kernel32.GlobalSize.argtypes = (ctypes.c_void_p,)
    kernel32.GlobalSize.restype = ctypes.c_size_t
    kernel32.GlobalLock.argtypes = (ctypes.c_void_p,)
    kernel32.GlobalLock.restype = ctypes.c_void_p
    kernel32.GlobalUnlock.argtypes = (ctypes.c_void_p,)
    return read_windows_clipboard(user32, kernel32)


def import_key():
    try:
        return save_key(clipboard_text())
    except OSError:
        return False, "Could not read a text key from the Windows clipboard."

def close_previous_windows():
    if sys.platform != "win32":
        return
    user32 = ctypes.windll.user32
    user32.FindWindowW.argtypes = (ctypes.c_wchar_p, ctypes.c_wchar_p)
    user32.FindWindowW.restype = ctypes.c_void_p
    user32.SendMessageTimeoutW.argtypes = (
        ctypes.c_void_p, ctypes.c_uint, ctypes.c_size_t, ctypes.c_ssize_t,
        ctypes.c_uint, ctypes.c_uint, ctypes.POINTER(ctypes.c_size_t),
    )
    window = user32.FindWindowW("TkTopLevel", TITLE)
    if window:
        result = ctypes.c_size_t()
        user32.SendMessageTimeoutW(window, 0x0010, 0, 0, 2, 1000, ctypes.byref(result))


def main():
    close_previous_windows()
    root = tk.Tk()
    root.title(TITLE)
    root.resizable(False, False)
    panel = ttk.Frame(root, padding=20)
    panel.grid()
    status = ttk.Label(panel, text="", wraplength=325)

    def on_import():
        success, message = import_key()
        status.configure(text=message)
        if success:
            button.configure(state="disabled")

    button = ttk.Button(panel, text="Import API Key from Clipboard", command=on_import)
    button.grid(row=0, column=0, sticky="w")
    status.grid(row=1, column=0, sticky="w", pady=(10, 0))
    root.mainloop()

if __name__ == "__main__":
    main()
