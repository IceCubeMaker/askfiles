"""Bounded, resumable catch-up indexing.

A full ``askfiles index`` stats every file and can be slow on a big or network
tree. So ``askfiles ask`` can quietly make progress instead: a persisted queue
of directories is drained a little at a time, picking up new files over
successive asks without a long blocking run.

This is a *freshness* mechanism, not a substitute for the initial build -- if
the index is empty the caller should tell the user to run ``askfiles index``.
A new file appears once its directory comes up in the cycle (roughly one full
cycle after it is added), not instantly. In-place edits to existing files are
only caught by the full ``askfiles index``, because a directory's mtime does
not change when a file inside it is edited.
"""
from __future__ import annotations

import os
import time
from pathlib import Path

from . import db, extract
from .chunk import build_passages
from .config import DEFAULT_EXCLUDE_DIRS, Config
from .indexer import IndexProgress, _excluded, _flush
from .worker import LayaWorker


def seed_queue(conn, roots) -> None:
    """If the queue is empty, start a new cycle from the roots."""
    if conn.execute("SELECT 1 FROM scan_queue LIMIT 1").fetchone() is None:
        conn.executemany(
            "INSERT OR IGNORE INTO scan_queue(path) VALUES (?)",
            [(str(r),) for r in roots],
        )


def _needs_work(conn, path_str: str, st, config: Config) -> bool:
    state = db.file_state(conn, path_str)
    if state == (st.st_mtime, st.st_size) and not db.has_unembedded(conn, path_str):
        return False
    return True


def run_catchup(
    config: Config,
    worker: LayaWorker,
    budget_seconds: float = 1.0,
    max_files: int = 20,
) -> int:
    """Drain a bounded slice of the directory queue. Returns files indexed.

    Skips silently if a full index (or another catch-up) holds the lock.
    """
    progress = IndexProgress()
    pending: list = []
    pending_texts = 0
    indexed = 0
    deadline = time.monotonic() + max(0.1, budget_seconds)

    with db.index_lock(blocking=False) as acquired:
        if not acquired:
            return 0
        with db.connect() as conn:
            def flush_pending() -> None:
                nonlocal pending, pending_texts
                if pending:
                    _flush(conn, worker, pending, progress, config)
                    pending = []
                    pending_texts = 0

            try:
                seed_queue(conn, config.root_paths)
                sentences = 0
                stop = False
                while (not stop and indexed < max_files
                       and sentences < config.background_index_sentences
                       and time.monotonic() < deadline):
                    row = conn.execute("SELECT path FROM scan_queue LIMIT 1").fetchone()
                    if row is None:
                        seed_queue(conn, config.root_paths)  # start the next cycle
                        break
                    dirpath = row[0]
                    conn.execute("DELETE FROM scan_queue WHERE path = ?", (dirpath,))
                    try:
                        entries = list(os.scandir(dirpath))
                    except OSError:
                        continue
                    for entry in entries:
                        # Check the budget every entry, so scanning a big folder
                        # of already-indexed files can't run past it either.
                        if (stop or indexed >= max_files
                                or sentences >= config.background_index_sentences
                                or time.monotonic() >= deadline):
                            stop = True
                            break
                        name = entry.name
                        if name.startswith(".") or _excluded(name, config.exclude_patterns):
                            continue
                        try:
                            if entry.is_dir(follow_symlinks=False):
                                if name not in DEFAULT_EXCLUDE_DIRS:
                                    conn.execute(
                                        "INSERT OR IGNORE INTO scan_queue(path) VALUES (?)",
                                        (entry.path,),
                                    )
                                continue
                            if not entry.is_file(follow_symlinks=False):
                                continue
                            st = entry.stat(follow_symlinks=False)
                            path_str = entry.path
                            if not _needs_work(conn, path_str, st, config):
                                continue
                            path = Path(path_str)
                            text, source = extract.extract_text(path, config)
                            passages = (build_passages(text, source, config, path.suffix.lower())
                                        [: config.max_passages_per_file]) if text else []
                            n = len(passages)
                            # One big file must not blow the budget: defer it
                            # (and the rest of this directory) if it wouldn't fit
                            # -- unless nothing has been done yet, so a slice
                            # always makes at least some progress.
                            if n and indexed > 0 and sentences + n > config.background_index_sentences:
                                stop = True
                                break
                            if passages:
                                pending.append({
                                    "path": path_str,
                                    "mtime": st.st_mtime,
                                    "size": st.st_size,
                                    "tags": extract.read_tags(path),
                                    "passages": passages,
                                })
                                pending_texts += n
                                sentences += n
                                if pending_texts >= config.embed_batch:
                                    flush_pending()
                            else:
                                db.clear_passages(conn, path_str)
                                db.upsert_file(
                                    conn, path_str, st.st_mtime, st.st_size,
                                    extract.tags_to_str(extract.read_tags(path)),
                                    time.time(),
                                )
                            indexed += 1
                        except OSError:
                            continue
                    if stop:
                        # retry the rest of this directory on a later slice
                        conn.execute(
                            "INSERT OR IGNORE INTO scan_queue(path) VALUES (?)", (dirpath,)
                        )
                flush_pending()
                if indexed:
                    db.clear_cache(conn)  # new files may change answers
                conn.commit()
            except BaseException:
                try:
                    flush_pending()
                    conn.commit()
                except BaseException:
                    try:
                        conn.commit()
                    except Exception:
                        pass
                raise
    return indexed
