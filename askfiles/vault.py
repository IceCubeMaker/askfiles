"""A research vault: a folder of markdown files you pin answers into.

The TUI shows it as a filetree. Pinning a result appends it to the selected
file (with its source link and context), so a research thread turns into a
document you can keep working on. All plain markdown under ``vault_dir``.
"""
from __future__ import annotations

import re
from pathlib import Path

from .config import Config


def vault_dir(config: Config) -> Path:
    return Path(config.vault_dir).expanduser()


def ensure(config: Config) -> Path:
    d = vault_dir(config)
    d.mkdir(parents=True, exist_ok=True)
    return d


def _slug(name: str) -> str:
    s = re.sub(r"[^A-Za-z0-9._ -]+", "", name).strip().strip(".")
    return s or "untitled"


def create_folder(parent: Path, name: str) -> Path:
    p = parent / _slug(name)
    p.mkdir(parents=True, exist_ok=True)
    return p


def create_file(parent: Path, name: str) -> Path:
    name = _slug(name)
    if not name.endswith(".md"):
        name += ".md"
    p = parent / name
    if not p.exists():
        p.write_text(f"# {p.stem}\n", encoding="utf-8")
    return p


def append_result(path: Path, question: str, group: dict) -> None:
    """Append a pinned answer to ``path`` as markdown, with its source."""
    lines = [f"\n## {question}\n\n"]
    loc = group["path"]
    if group.get("line"):
        loc += f":{group['line']}"
    lines.append(f"**{round(group['prob'] * 100)}%** — `{loc}`\n\n")
    for ctx, text in group["lines"]:
        if ctx:
            lines.append(f"*{ctx}*\n")
        lines.append(f"> {text}\n")
    lines.append("\n")
    with path.open("a", encoding="utf-8") as f:
        f.write("".join(lines))
