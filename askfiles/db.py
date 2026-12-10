"""SQLite storage for askfiles: files, sentence passages, the FTS5 index and
the per-passage Laya-encoder vectors.

The database is self-contained (its own file, not tagbrowser's): a ``files``
row per indexed file, a ``passages`` row per sentence, an FTS5 virtual table
over the passage text for BM25, and a ``vectors`` row per embedded passage.
Passage rows carry the source path and the character offset, line and page, so
every snippet can be traced back to exactly where it came from.
"""
from __future__ import annotations

import fcntl
import sqlite3
from array import array
from contextlib import contextmanager

from .config import DATA_DIR, DB_PATH

_schema_path: str | None = None

SCHEMA = """
CREATE TABLE IF NOT EXISTS files (
    path TEXT PRIMARY KEY,
    mtime REAL NOT NULL,
    size INTEGER NOT NULL,
    tags TEXT NOT NULL DEFAULT '',   -- optional, from user.xdg.tags (may be empty)
    indexed_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS passages (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    path TEXT NOT NULL,
    ord INTEGER NOT NULL,       -- order of the passage within the file
    start INTEGER NOT NULL,     -- character offset into the extracted text
    end INTEGER NOT NULL,
    line INTEGER,               -- 1-based line (text files), else NULL
    page INTEGER,               -- 1-based page (PDFs), else NULL
    source TEXT NOT NULL DEFAULT '',  -- how the text was obtained: text/pdf/ocr/...
    context TEXT NOT NULL DEFAULT '', -- breadcrumb of enclosing keys (code) / heading (md)
    text TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_passages_path ON passages(path);

-- External-content FTS5 over the passage text; BM25 is the lexical retriever.
CREATE VIRTUAL TABLE IF NOT EXISTS passages_fts USING fts5(
    text, content='passages', content_rowid='id'
);
-- Term vocabulary over the FTS index (used for spelling correction).
CREATE VIRTUAL TABLE IF NOT EXISTS passages_vocab USING fts5vocab('passages_fts', 'row');

CREATE TABLE IF NOT EXISTS vectors (
    passage_id INTEGER PRIMARY KEY,
    dim INTEGER NOT NULL,
    vec BLOB NOT NULL           -- float32 little-endian, `dim` values
);

-- Keep the FTS index in step with `passages` (insert + delete; passages are
-- replaced wholesale on reindex, never updated in place).
CREATE TRIGGER IF NOT EXISTS passages_ai AFTER INSERT ON passages BEGIN
    INSERT INTO passages_fts(rowid, text) VALUES (new.id, new.text);
END;
CREATE TRIGGER IF NOT EXISTS passages_ad AFTER DELETE ON passages BEGIN
    INSERT INTO passages_fts(passages_fts, rowid, text) VALUES ('delete', old.id, old.text);
END;

-- Background catch-up state: directories still to scan for new files (drained
-- a little at a time by `askfiles ask`), and a small key/value store.
CREATE TABLE IF NOT EXISTS scan_queue (
    path TEXT PRIMARY KEY
);
CREATE TABLE IF NOT EXISTS meta (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

-- Usage data, all local: every question and its ranked results (with the one
-- the user picked, if any), plus a small answer cache. The picks are the
-- labelled examples for fine-tuning a local Laya model later.
CREATE TABLE IF NOT EXISTS queries (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    question TEXT NOT NULL,
    created_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS query_results (
    query_id INTEGER NOT NULL,
    rank INTEGER NOT NULL,
    path TEXT NOT NULL,
    line INTEGER,
    page INTEGER,
    context TEXT NOT NULL DEFAULT '',
    text TEXT NOT NULL,
    probability REAL,
    picked INTEGER NOT NULL DEFAULT 0,
    rejected INTEGER NOT NULL DEFAULT 0,
    source TEXT NOT NULL DEFAULT '',   -- who labelled it: 'human' or 'ai'
    PRIMARY KEY (query_id, rank)
);
CREATE INDEX IF NOT EXISTS idx_query_results_picked ON query_results(picked);
CREATE INDEX IF NOT EXISTS idx_query_results_path ON query_results(path);
CREATE TABLE IF NOT EXISTS answer_cache (
    question_key TEXT PRIMARY KEY,
    answers TEXT NOT NULL,
    created_at REAL NOT NULL
);

-- Cached external "who is this outlet" profiles (Wikipedia), used to give Laya
-- context when assessing an article.
CREATE TABLE IF NOT EXISTS sources (
    domain TEXT PRIMARY KEY,
    outlet TEXT NOT NULL DEFAULT '',
    summary TEXT NOT NULL DEFAULT '',
    fetched_at REAL NOT NULL
);
"""


@contextmanager
def connect():
    global _schema_path
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH, timeout=30.0)
    conn.execute("PRAGMA busy_timeout = 30000")
    conn.execute("PRAGMA journal_mode = WAL")
    if _schema_path != str(DB_PATH):
        conn.executescript(SCHEMA)
        _migrate(conn)
        _schema_path = str(DB_PATH)
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def _migrate(conn: sqlite3.Connection) -> None:
    """Bring an existing database up to the current schema."""
    cols = {row[1] for row in conn.execute("PRAGMA table_info(passages)")}
    if "context" not in cols:
        conn.execute("ALTER TABLE passages ADD COLUMN context TEXT NOT NULL DEFAULT ''")
    qcols = {row[1] for row in conn.execute("PRAGMA table_info(query_results)")}
    if qcols and "rejected" not in qcols:
        conn.execute("ALTER TABLE query_results ADD COLUMN rejected INTEGER NOT NULL DEFAULT 0")
    if qcols and "source" not in qcols:
        conn.execute("ALTER TABLE query_results ADD COLUMN source TEXT NOT NULL DEFAULT ''")


@contextmanager
def index_lock(blocking: bool = False):
    """Cross-process lock so a full index and a background catch-up never run
    at once (two writers and two GPU users would clash). Yields True if
    acquired, False if it was already held (when non-blocking)."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    lock_file = open(DATA_DIR / "index.lock", "w")
    try:
        fcntl.flock(lock_file, fcntl.LOCK_EX | (0 if blocking else fcntl.LOCK_NB))
        acquired = True
    except OSError:
        acquired = False
    try:
        yield acquired
    finally:
        if acquired:
            try:
                fcntl.flock(lock_file, fcntl.LOCK_UN)
            except OSError:
                pass
        lock_file.close()


def pack_vec(values) -> bytes:
    return array("f", (float(v) for v in values)).tobytes()


def unpack_vec(blob: bytes) -> array:
    out = array("f")
    out.frombytes(blob)
    return out


def file_state(conn: sqlite3.Connection, path: str) -> tuple[float, int] | None:
    row = conn.execute("SELECT mtime, size FROM files WHERE path = ?", (path,)).fetchone()
    return (row[0], row[1]) if row else None


def has_unembedded(conn, path: str) -> bool:
    """True if a file has passages but at least one has no vector.

    Lets a run that was cancelled (or lost the worker) heal itself: the file
    is re-processed instead of being skipped as 'unchanged', so its sentences
    get embeddings on the next run.
    """
    row = conn.execute(
        "SELECT 1 FROM passages p WHERE p.path = ? "
        "AND NOT EXISTS (SELECT 1 FROM vectors v WHERE v.passage_id = p.id) LIMIT 1",
        (path,),
    ).fetchone()
    return row is not None


def upsert_file(conn, path, mtime, size, tags, now) -> None:
    conn.execute(
        "INSERT INTO files (path, mtime, size, tags, indexed_at) VALUES (?, ?, ?, ?, ?) "
        "ON CONFLICT(path) DO UPDATE SET mtime=excluded.mtime, size=excluded.size, "
        "tags=excluded.tags, indexed_at=excluded.indexed_at",
        (path, mtime, size, tags, now),
    )


def touch_file(conn, path, mtime, size, now) -> None:
    """Mark a file seen without changing its (possibly tag-bearing) row."""
    conn.execute(
        "INSERT INTO files (path, mtime, size, tags, indexed_at) VALUES (?, ?, ?, '', ?) "
        "ON CONFLICT(path) DO UPDATE SET mtime=excluded.mtime, size=excluded.size, "
        "indexed_at=excluded.indexed_at",
        (path, mtime, size, now),
    )


def clear_passages(conn, path: str) -> None:
    """Drop a file's passages and vectors (the FTS delete trigger fires here)."""
    conn.execute(
        "DELETE FROM vectors WHERE passage_id IN (SELECT id FROM passages WHERE path = ?)",
        (path,),
    )
    conn.execute("DELETE FROM passages WHERE path = ?", (path,))


def add_passages(conn, path: str, passages: list[dict], vectors: list[array] | None) -> int:
    """Insert passages (and their vectors, aligned by index) for one file.

    Inserted in one executemany rather than a row at a time; callers clear the
    file's old passages first, so ordering the new rows by `ord` recovers their
    ids for the vector inserts.
    """
    if not passages:
        return 0
    conn.executemany(
        "INSERT INTO passages (path, ord, start, end, line, page, source, context, text) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
        [(path, p["ord"], p["start"], p["end"], p.get("line"), p.get("page"),
          p.get("source", ""), p.get("context", ""), p["text"]) for p in passages],
    )
    ids = [r[0] for r in conn.execute(
        "SELECT id FROM passages WHERE path = ? ORDER BY ord", (path,))]
    if vectors:
        rows = [
            (pid, len(vec), pack_vec(vec))
            for pid, vec in zip(ids, vectors)
            if vec is not None
        ]
        conn.executemany(
            "INSERT OR REPLACE INTO vectors (passage_id, dim, vec) VALUES (?, ?, ?)", rows
        )
    return len(ids)


def delete_file(conn, path: str) -> None:
    clear_passages(conn, path)
    conn.execute("DELETE FROM files WHERE path = ?", (path,))


def prune_missing(conn, existing: set[str], roots=()) -> int:
    """Delete rows for files that no longer exist.

    Only under the roots that were actually walked: if a root is missing (an
    unmounted network/removable drive), its files are kept rather than dropped,
    so a flaky mount doesn't cause everything to be re-indexed next time.
    """
    prefixes = [str(r).rstrip("/") + "/" for r in roots]
    removed = 0
    for (path,) in conn.execute("SELECT path FROM files").fetchall():
        if path in existing:
            continue
        if prefixes and not any(path.startswith(p) for p in prefixes):
            continue
        delete_file(conn, path)
        removed += 1
    return removed


def bm25_search(conn, match: str, limit: int) -> list[tuple]:
    """Top lexical hits: (passage_id, path, text, line, page, bm25).

    FTS5's bm25() is lower-is-better (negative), so ORDER BY ascending.
    """
    return conn.execute(
        """
        SELECT p.id, p.path, p.text, p.line, p.page, bm25(passages_fts) AS score
        FROM passages_fts f JOIN passages p ON p.id = f.rowid
        WHERE passages_fts MATCH ?
        ORDER BY score
        LIMIT ?
        """,
        (match, limit),
    ).fetchall()


def get_passages(conn, ids: list[int]) -> dict[int, tuple]:
    """id -> (path, text, line, page, source, context, ord) for the given ids."""
    if not ids:
        return {}
    marks = ",".join("?" * len(ids))
    rows = conn.execute(
        f"SELECT id, path, text, line, page, source, context, ord FROM passages "
        f"WHERE id IN ({marks})",
        ids,
    ).fetchall()
    return {r[0]: (r[1], r[2], r[3], r[4], r[5], r[6], r[7]) for r in rows}


def passages_around(conn, path: str, ord_center: int, before: int, after: int) -> list[dict]:
    """Ordered passages around a hit (for the multi-passage refinement)."""
    rows = conn.execute(
        "SELECT id, path, text, line, page, source, context, ord FROM passages "
        "WHERE path = ? AND ord BETWEEN ? AND ? ORDER BY ord",
        (path, ord_center - before, ord_center + after),
    ).fetchall()
    return [
        {"id": r[0], "path": r[1], "text": r[2], "line": r[3], "page": r[4],
         "source": r[5], "context": r[6], "ord": r[7]}
        for r in rows
    ]


def vectors_for(conn, ids: list[int]) -> dict[int, array]:
    if not ids:
        return {}
    marks = ",".join("?" * len(ids))
    rows = conn.execute(
        f"SELECT passage_id, vec FROM vectors WHERE passage_id IN ({marks})", ids
    ).fetchall()
    return {pid: unpack_vec(blob) for pid, blob in rows}


def tags_for(conn, path: str) -> list[str]:
    row = conn.execute("SELECT tags FROM files WHERE path = ?", (path,)).fetchone()
    return [t for t in (row[0].split(",") if row and row[0] else []) if t]


def tags_for_paths(conn, paths: list[str]) -> dict[str, list[str]]:
    """path -> tags for many paths in one query (used by the tag prior)."""
    if not paths:
        return {}
    marks = ",".join("?" * len(paths))
    rows = conn.execute(
        f"SELECT path, tags FROM files WHERE path IN ({marks})", paths
    ).fetchall()
    return {p: [t for t in (tags or "").split(",") if t] for p, tags in rows}


def counts(conn) -> tuple[int, int, int]:
    files = conn.execute("SELECT COUNT(*) FROM files").fetchone()[0]
    passages = conn.execute("SELECT COUNT(*) FROM passages").fetchone()[0]
    vectors = conn.execute("SELECT COUNT(*) FROM vectors").fetchone()[0]
    return files, passages, vectors


def popular_paths(conn, limit: int = 500) -> dict[str, int]:
    """Paths the user has picked, with counts -- the personalisation prior."""
    rows = conn.execute(
        "SELECT path, COUNT(*) FROM query_results WHERE picked = 1 "
        "GROUP BY path ORDER BY COUNT(*) DESC LIMIT ?",
        (limit,),
    ).fetchall()
    return {path: n for path, n in rows}


def clear_cache(conn) -> int:
    """Drop cached answers -- run after indexing, since results may change."""
    return conn.execute("DELETE FROM answer_cache").rowcount


def source_get(conn, domain: str) -> dict | None:
    row = conn.execute("SELECT outlet, summary FROM sources WHERE domain = ?",
                       (domain,)).fetchone()
    return {"outlet": row[0], "summary": row[1]} if row else None


def source_put(conn, domain: str, outlet: str, summary: str, now: float) -> None:
    conn.execute(
        "INSERT OR REPLACE INTO sources (domain, outlet, summary, fetched_at) "
        "VALUES (?, ?, ?, ?)",
        (domain, outlet, summary, now),
    )


def picked_query_ids(conn) -> list[int]:
    rows = conn.execute(
        "SELECT DISTINCT query_id FROM query_results WHERE picked = 1 ORDER BY query_id"
    ).fetchall()
    return [r[0] for r in rows]


def query_with_results(conn, query_id: int):
    """Return (question, [(rank, path, line, page, context, text, prob, picked)])."""
    q = conn.execute("SELECT question FROM queries WHERE id = ?", (query_id,)).fetchone()
    if q is None:
        return None, []
    rows = conn.execute(
        "SELECT rank, path, line, page, context, text, probability, picked "
        "FROM query_results WHERE query_id = ? ORDER BY rank",
        (query_id,),
    ).fetchall()
    return q[0], rows
