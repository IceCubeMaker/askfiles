"""Sentence segmentation and passage building.

The unit of search is a single sentence: it is small enough to fit Laya's
question budget, and it makes the answer a snippet by construction. Each
passage keeps the character offsets it came from, plus a line number (text
files) or page number (PDFs), so the source link is exact.

The splitter is a dependency-free, offline heuristic: it breaks on ``.!?``
followed by whitespace and a capital/digit, skips common abbreviations and
mid-sentence lowercase continuations, and hard-wraps any run longer than
``max_sentence_chars`` into word-boundary windows.
"""
from __future__ import annotations

import re

from .config import CODE_EXTENSIONS, Config

_TERM = re.compile(r'([.!?]+)(["\')\]]*)(\s+|$)')

# Structural hints for code/config files (best-effort, no per-language parser):
# a line that opens a block ("key = {" / "key:" / "key = {"), a TOML/INI
# section header, and a markdown heading.
_CODE_OPEN = re.compile(r'^([\w.\-"\'\[\]]+)\s*(?:=|:)\s*\{?\s*$')
_SECTION = re.compile(r'^\[([^\]]+)\]\s*$')
_HEADING = re.compile(r'^#{1,6}\s+(.*\S)\s*$')

_ABBREV = {
    "mr", "mrs", "ms", "dr", "prof", "sr", "jr", "st", "vs", "etc", "fig",
    "no", "inc", "ltd", "co", "corp", "dept", "est", "al", "approx", "min",
    "max", "vol", "ch", "sec", "pp", "cf", "resp", "gen", "sen", "rep",
    "gov", "univ", "e.g", "i.e",
}


def _trim(text: str, spans: list[tuple[int, int]]) -> list[tuple[int, int, str]]:
    out = []
    for s, e in spans:
        seg = text[s:e]
        ls = len(seg) - len(seg.lstrip())
        le = len(seg) - len(seg.rstrip())
        s2, e2 = s + ls, e - le
        if e2 > s2:
            out.append((s2, e2, text[s2:e2]))
    return out


def split_sentences(text: str) -> list[tuple[int, int, str]]:
    """Return ``(start, end, sentence)`` for each sentence in ``text``."""
    spans: list[tuple[int, int]] = []
    start = 0
    for m in _TERM.finditer(text):
        term_end = m.start() + len(m.group(1)) + len(m.group(2))
        after = m.end()
        word = text[:m.start()].rsplit(None, 1)[-1].strip("([\"'").lower() if m.start() else ""
        if m.group(1).startswith(".") and word in _ABBREV:
            continue
        nxt = text[after:after + 1]
        if nxt and nxt.islower():
            continue
        spans.append((start, term_end))
        start = after
    if start < len(text):
        spans.append((start, len(text)))
    return _trim(text, spans)


def _windows(text: str, start: int, max_chars: int):
    """Yield ``(start, end, piece)`` splitting ``text`` at word boundaries."""
    if len(text) <= max_chars:
        yield start, start + len(text), text
        return
    i, n = 0, len(text)
    while i < n:
        j = min(i + max_chars, n)
        if j < n:
            k = text.rfind(" ", i, j)
            if k > i:
                j = k
        piece = text[i:j]
        ls = len(piece) - len(piece.lstrip())
        clean = piece.strip()
        if clean:
            yield start + i + ls, start + j, clean
        i = j
        while i < n and text[i].isspace():
            i += 1


def _emit(out: list[dict], ordn: int, text: str, s: int, e: int, line, page, source, config,
          context: str = "", prev: str = ""):
    for ws, we, piece in _windows(text, s, config.max_sentence_chars):
        if len(piece) < config.min_sentence_chars:
            continue
        # Embed with the heading/breadcrumb and the previous sentence, so a
        # fragment like "It was red." still carries some context.
        embed = " ".join(x for x in (context, prev[:200], piece) if x)
        out.append({
            "ord": ordn,
            "start": ws,
            "end": we,
            "line": line,
            "page": page,
            "source": source,
            "context": context,
            "embed": embed,
            "text": piece,
        })
        ordn += 1
    return ordn


def _code_passages(text: str, source: str, config: Config) -> list[dict]:
    """Chunk a code/config file into logical blocks with a key breadcrumb.

    A single line is rarely meaningful on its own, so each passage carries the
    path of the enclosing keys (``kde > kwin > decorations``), tracked with a
    light indentation/brace scan. Blocks are split at blank lines and capped at
    ``code_block_lines`` so nothing gets too big.
    """
    lines = text.split("\n")
    offs: list[int] = []
    p = 0
    for ln in lines:
        offs.append(p)
        p += len(ln) + 1

    stack: list[list] = []  # [key, indent]
    crumbs: list[str] = []
    for raw in lines:
        s = raw.strip()
        indent = len(raw) - len(raw.lstrip())
        if s:
            while stack and indent <= stack[-1][1]:
                stack.pop()
            sec = _SECTION.match(s)
            if sec:
                stack = [[sec.group(1), -1]]
                crumbs.append(sec.group(1))
                continue
            op = _CODE_OPEN.match(s)
            if op:
                stack.append([op.group(1), indent])
                crumbs.append(" > ".join(k for k, _ in stack))
                continue
        crumbs.append(" > ".join(k for k, _ in stack))

    out: list[dict] = []
    ordn = 0
    cap = max(1, config.code_block_lines)
    i, n = 0, len(lines)
    while i < n:
        if not lines[i].strip():
            i += 1
            continue
        j = i
        # A block ends at a blank line, at the size cap, or when the breadcrumb
        # changes -- so a nested block (e.g. `kwin > decorations`) becomes its
        # own passage instead of inheriting the file-opening wrapper's context.
        while (j < n and lines[j].strip() and (j - i) < cap
               and crumbs[j] == crumbs[i]):
            j += 1
        body = "\n".join(lines[i:j]).rstrip()
        if len(body) >= config.min_sentence_chars:
            out.append({
                "ord": ordn,
                "start": offs[i],
                "end": offs[j - 1] + len(lines[j - 1]),
                "line": i + 1,
                "page": None,
                "source": source,
                "context": crumbs[i],
                "text": body,
            })
            ordn += 1
        i = j
    return out


def _markdown_passages(text: str, source: str, config: Config) -> list[dict]:
    """Markdown: strip heading lines into a heading path, sentence the rest.

    Keeps line numbers (heading lines become blank, so line counts are stable)
    and gives each sentence a context like ``Lina > Public Appearance`` instead
    of leaving ``#``/``##`` markers in the text.
    """
    lines = text.split("\n")
    stack: list[list] = []  # [level, title]
    clean: list[str] = []
    ctx_by_line: list[str] = []
    for ln in lines:
        m = _HEADING.match(ln)
        if m:
            level = len(ln) - len(ln.lstrip("#"))
            while stack and stack[-1][0] >= level:
                stack.pop()
            stack.append([level, m.group(1)])
            clean.append("")
        else:
            clean.append(ln)
        ctx_by_line.append(" > ".join(t for _, t in stack))
    cleaned = "\n".join(clean)

    out: list[dict] = []
    ordn = 0
    for s, e, seg in split_sentences(cleaned):
        line = cleaned.count("\n", 0, s) + 1
        ctx = ctx_by_line[line - 1] if 0 < line <= len(ctx_by_line) else ""
        ordn = _emit(out, ordn, seg, s, e, line, None, source, config, ctx)
    return out


def build_passages(text: str, source: str, config: Config, ext: str = "") -> list[dict]:
    """Split extracted ``text`` into passages tagged with their origin.

    Code/config files become structural blocks with a breadcrumb; markdown
    becomes sentences with a heading path; other prose becomes sentences (with
    the enclosing heading, if any).
    """
    if not text:
        return []
    if ext in CODE_EXTENSIONS:
        return _code_passages(text, source, config)
    if ext in (".md", ".markdown"):
        return _markdown_passages(text, source, config)
    out: list[dict] = []
    ordn = 0
    if source == "pdf":
        # pdftotext separates pages with form-feeds; track the page number.
        base = 0
        for pageno, page_text in enumerate(text.split("\f"), start=1):
            for s, e, seg in split_sentences(page_text):
                ordn = _emit(out, ordn, seg, base + s, base + e, None, pageno, source, config)
            base += len(page_text) + 1
    else:
        for s, e, seg in split_sentences(text):
            line = text.count("\n", 0, s) + 1
            ordn = _emit(out, ordn, seg, s, e, line, None, source, config)
    return out
