"""Query understanding: spelling correction against the corpus vocabulary, and
term expansion learned from the passages you picked. Both offline and cheap.

The vocabulary comes from the FTS index (an ``fts5vocab`` view), cached to a
file and rebuilt only when the index changes. Expansion is learned from your
logged picks: a term that appears in questions whose chosen passage contained
some other term becomes associated with it, so a later question can pull in the
words your files actually use.
"""
from __future__ import annotations

import json
import re
from collections import Counter

from .config import DATA_DIR
from .retrieve import query_terms

_VOCAB = DATA_DIR / "vocab.txt"
_VOCAB_META = DATA_DIR / "vocab.json"


def _load_vocab(conn) -> set[str]:
    n = conn.execute("SELECT COUNT(*) FROM passages").fetchone()[0]
    if _VOCAB.exists() and _VOCAB_META.exists():
        try:
            if json.loads(_VOCAB_META.read_text()).get("count") == n:
                return set(_VOCAB.read_text().split("\n"))
        except (ValueError, OSError):
            pass
    try:
        terms = [r[0] for r in conn.execute(
            "SELECT term FROM passages_vocab WHERE doc >= 1")]
    except Exception:
        return set()
    try:
        _VOCAB.write_text("\n".join(terms))
        _VOCAB_META.write_text(json.dumps({"count": n}))
    except OSError:
        pass
    return set(terms)


def _within1(a: str, b: str) -> bool:
    """True if ``a`` and ``b`` differ by at most one insertion/deletion/sub."""
    if a == b:
        return True
    la, lb = len(a), len(b)
    if abs(la - lb) > 1:
        return False
    if la == lb:
        diffs = [i for i, (x, y) in enumerate(zip(a, b)) if x != y]
        if len(diffs) <= 1:
            return True
        if len(diffs) == 2:  # a single adjacent transposition
            i, j = diffs
            return j == i + 1 and a[i] == b[j] and a[j] == b[i]
        return False
    if la > lb:
        a, b = b, a
    i = j = diff = 0
    while i < len(a) and j < len(b):
        if a[i] == b[j]:
            i += 1
            j += 1
        else:
            diff += 1
            if diff > 1:
                return False
            j += 1
    return True


def correct(conn, question: str) -> str:
    """Fix query words that aren't in the corpus vocabulary (single-edit typos)."""
    words = re.findall(r"[A-Za-z0-9_]+", question)
    if not words:
        return question
    vocab = _load_vocab(conn)
    if not vocab:
        return question
    by_first: dict[str, list[str]] = {}
    for v in vocab:
        if v:
            by_first.setdefault(v[0], []).append(v)
    out = question
    for w in words:
        lw = w.lower()
        if len(lw) < 4 or lw in vocab:
            continue
        for v in by_first.get(lw[0], ()):
            if abs(len(v) - len(lw)) <= 1 and _within1(lw, v):
                out = re.sub(rf"\b{re.escape(w)}\b", v, out, count=1)
                break
    return out


def _associations(conn) -> dict[str, list[str]]:
    rows = conn.execute(
        "SELECT q.question, r.text FROM query_results r "
        "JOIN queries q ON q.id = r.query_id WHERE r.picked = 1"
    ).fetchall()
    if not rows:
        return {}
    counts: dict[str, Counter] = {}
    for question, text in rows:
        qterms = set(query_terms(question))
        pterms = [t for t in query_terms(text) if t not in qterms]
        for qt in qterms:
            c = counts.setdefault(qt, Counter())
            for pt in pterms:
                c[pt] += 1
    return {t: [w for w, _ in c.most_common(3)] for t, c in counts.items()}


def expand(conn, question: str, limit: int = 6) -> list[str]:
    """Extra search terms learned from the passages you picked before."""
    assoc = _associations(conn)
    if not assoc:
        return []
    extra: list[str] = []
    for t in query_terms(question):
        for w in assoc.get(t, ()):
            if w not in extra:
                extra.append(w)
    return extra[:limit]
