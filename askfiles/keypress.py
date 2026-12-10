"""A "press q to stop" key watcher for the indexing CLI.

Only active on a real terminal. It puts stdin into cbreak mode (so a key is
seen without Enter) and, when ``q`` is pressed, sends the process a SIGINT --
the same thing Ctrl-C does -- so the existing save-on-cancel path in
``run_index`` runs and nothing indexed so far is lost.

The worker runs in its own session, so the signal reaches only askfiles.
"""
from __future__ import annotations

import os
import signal
import sys
import threading
from contextlib import contextmanager

try:
    import termios
    import tty
except ImportError:  # pragma: no cover - non-POSIX
    termios = None
    tty = None


@contextmanager
def quit_on_q():
    """Yield True when ``q`` handling is active; restore the terminal on exit."""
    active = bool(termios and tty and sys.stdin.isatty() and sys.stderr.isatty())
    if not active:
        yield False
        return

    fd = sys.stdin.fileno()
    saved = termios.tcgetattr(fd)
    stop = threading.Event()

    def watch() -> None:
        try:
            while not stop.is_set():
                ch = os.read(fd, 1)
                if not ch:
                    break
                if ch in (b"q", b"Q"):
                    os.kill(os.getpid(), signal.SIGINT)
                    return
        except OSError:
            pass

    try:
        tty.setcbreak(fd)
        threading.Thread(target=watch, daemon=True).start()
        yield True
    finally:
        stop.set()
        try:
            termios.tcsetattr(fd, termios.TCSADRAIN, saved)
        except (OSError, termios.error):
            pass
