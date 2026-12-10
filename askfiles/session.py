"""Save/load a research thread: the question and the pinned answers.

A session is a small JSON file, so you can pin answers now and pick the thread
up again later (or share it). The TUI saves with `s` and loads with `l`.
"""
from __future__ import annotations

import json
from pathlib import Path

from .config import DATA_DIR

DEFAULT_SESSION = DATA_DIR / "session.json"


def save(path, question: str, pins: list[dict]):
    path = Path(path).expanduser()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"question": question, "pinned": pins}, indent=2))
    return path


def load(path) -> tuple[str, list[dict]]:
    data = json.loads(Path(path).expanduser().read_text())
    return data.get("question", ""), data.get("pinned", [])
