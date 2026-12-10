"""Output formatting for the CLI: highlight the question's terms, trim a
snippet down to the part that matters, and render clickable file links.

The whole point of askfiles is that the user reads as little as possible, so
the top snippet is trimmed to a small window around the densest cluster of the
question's terms and those terms are highlighted.
"""
from __future__ import annotations

import os
import re
import sys

YELLOW = "\033[1;33m"
DIM = "\033[2m"
RESET = "\033[0m"


def color_enabled() -> bool:
    return sys.stdout.isatty() and not os.environ.get("NO_COLOR")


def links_enabled() -> bool:
    return color_enabled()


def link(text: str, url: str, enabled: bool | None = None) -> str:
    if enabled is None:
        enabled = links_enabled()
    if not enabled:
        return text
    return f"\033]8;;{url}\033\\{text}\033]8;;\033\\"


def dim(text: str) -> str:
    if not color_enabled():
        return text
    return f"{DIM}{text}{RESET}"


def bold(text: str) -> str:
    if not color_enabled():
        return text
    return f"\033[1m{text}\033[0m"


def bar(fraction: float, width: int) -> str:
    """A block progress bar of the given cell width (0.0..1.0)."""
    fraction = 0.0 if fraction < 0 else (1.0 if fraction > 1 else fraction)
    filled = int(round(fraction * width))
    return "\u2588" * filled + "\u2591" * (width - filled)


def _term_pattern(terms: list[str]):
    if not terms:
        return None
    ordered = sorted(set(terms), key=len, reverse=True)
    return re.compile(r"\b(" + "|".join(re.escape(t) for t in ordered) + r")\b", re.IGNORECASE)


def highlight(text: str, terms: list[str], color: bool | None = None) -> str:
    pattern = _term_pattern(terms)
    if pattern is None:
        return text
    if color is None:
        color = color_enabled()
    if color:
        return pattern.sub(lambda m: f"{YELLOW}{m.group(0)}{RESET}", text)
    return pattern.sub(lambda m: f"*{m.group(0)}*", text)


def trim_to_terms(text: str, terms: list[str], max_chars: int = 220) -> str:
    """Cut a long passage down to a window around its densest term cluster."""
    if len(text) <= max_chars or not terms:
        return text
    low = text.lower()
    positions: list[int] = []
    for t in terms:
        positions.extend(m.start() for m in re.finditer(r"\b" + re.escape(t.lower()) + r"\b", low))
    if not positions:
        return text[:max_chars].rstrip() + " ..."
    positions.sort()
    # Slide a fixed-width window and keep the one covering the most term hits.
    best_start, best_hits = positions[0], -1
    for i, start in enumerate(positions):
        hits = sum(1 for p in positions[i:] if p - start < max_chars)
        if hits > best_hits:
            best_hits, best_start = hits, start
    start = max(0, best_start - max_chars // 3)
    end = min(len(text), start + max_chars)
    snippet = text[start:end].strip()
    if start > 0:
        snippet = "... " + snippet
    if end < len(text):
        snippet = snippet + " ..."
    return snippet
