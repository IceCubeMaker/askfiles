"""Indexing: walk the roots, extract text, split into sentences, embed with
Laya's encoder, and store everything in SQLite.

Re-running is cheap: a file whose size and mtime are unchanged is left alone
(its passages and vectors stay). Changed files have their passages replaced
wholesale -- the FTS delete trigger keeps the lexical index in step.
"""
from __future__ import annotations

import fnmatch
import os
import queue
import sys
import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path

from . import db, extract
from .chunk import build_passages
from .config import DEFAULT_EXCLUDE_DIRS, Config
from .worker import LayaWorker, WorkerError

WALK_WORKERS = 16


def _is_hidden(name: str) -> bool:
    return name.startswith(".")


def _excluded(name: str, patterns) -> bool:
    return any(fnmatch.fnmatch(name, p) for p in patterns)


def _scandir_dir(directory: str, exclude=()):
    """One directory read in a worker thread: (subdirs, [(file, stat)], seen)."""
    dirs: list[str] = []
    files: list[tuple[str, os.stat_result]] = []
    count = 0
    try:
        with os.scandir(directory) as it:
            for entry in it:
                name = entry.name
                if _is_hidden(name) or _excluded(name, exclude):
                    continue
                count += 1
                try:
                    if entry.is_dir(follow_symlinks=False):
                        if name not in DEFAULT_EXCLUDE_DIRS:
                            dirs.append(entry.path)
                    elif entry.is_file(follow_symlinks=False):
                        files.append((entry.path, entry.stat(follow_symlinks=False)))
                except OSError:
                    continue
    except OSError:
        pass
    return dirs, files, count


def walk_files(roots: list[Path], on_scan: Callable[[int], None] | None = None, exclude=()):
    """Yield ``(path, stat)`` for every regular, non-hidden file under roots.

    Directories are read concurrently (a network mount costs one round-trip
    each, and overlapping those waits is ~10x faster than a sequential walk).
    """
    seen: set[str] = set()
    scanned = 0
    last_emit = 0.0
    for root in roots:
        try:
            if not root.exists():
                continue
        except OSError:
            continue
        stack = [str(root)]
        with ThreadPoolExecutor(max_workers=WALK_WORKERS) as pool:
            while stack:
                batch = stack[:WALK_WORKERS]
                del stack[:WALK_WORKERS]
                for dirs, files, count in pool.map(partial(_scandir_dir, exclude=exclude), batch):
                    scanned += count
                    now = time.monotonic()
                    if on_scan and now - last_emit >= 0.3:
                        last_emit = now
                        on_scan(scanned)
                    for f, st in files:
                        if f not in seen:
                            seen.add(f)
                            yield Path(f), st
                    stack.extend(dirs)
    if on_scan:
        on_scan(scanned)


@dataclass
class IndexProgress:
    scanned: int = 0
    total: int = 0
    processed: int = 0   # files examined so far (moves every iteration)
    done: int = 0
    skipped: int = 0
    empty: int = 0
    passages: int = 0
    errors: int = 0
    embed_failed: bool = False
    current: str = ""
    scanning: bool = True
    checking: bool = False
    saving: bool = False
    save_done: int = 0
    save_total: int = 0


ProgressCallback = Callable[[IndexProgress], None]


def _flush(conn, worker, pending: list[dict], progress: IndexProgress,
           config, on_progress=None) -> None:
    """Embed and store a batch of ``{path, mtime, size, tags, passages}`` items.

    Embedding is done in bounded chunks, so one huge file (a big log can add
    tens of thousands of sentences) can't turn into a single giant call that
    looks like a freeze -- and multi-chunk saves report their own progress.
    """
    if not pending:
        return
    texts: list[str] = []
    for item in pending:
        for p in item["passages"]:
            embed = p.get("embed")
            if not embed:
                ctx = p.get("context", "")
                embed = f"{ctx}\n{p['text']}" if ctx else p["text"]
            texts.append(embed)

    vectors: list | None = []
    if worker is None:
        vectors = None
        progress.embed_failed = True
    else:
        step = max(1, config.embed_batch)
        report = len(texts) > step  # only show a bar for multi-chunk saves
        if report:
            progress.saving = True
            progress.save_total = len(texts)
            progress.save_done = 0
            if on_progress:
                on_progress(progress)
        for i in range(0, len(texts), step):
            try:
                chunk_vecs, _dim = worker.embed(texts[i:i + step])
            except WorkerError:
                vectors = None
                progress.embed_failed = True
                break
            vectors.extend(chunk_vecs)
            if report:
                progress.save_done = min(i + step, len(texts))
                if on_progress:
                    on_progress(progress)
        if vectors is not None and len(vectors) != len(texts):
            vectors = None
            progress.embed_failed = True
        if report:
            progress.saving = False
            if on_progress:
                on_progress(progress)

    pos = 0
    for item in pending:
        n = len(item["passages"])
        file_vecs = vectors[pos:pos + n] if vectors is not None else None
        pos += n
        db.clear_passages(conn, item["path"])
        db.add_passages(conn, item["path"], item["passages"], file_vecs)
        db.upsert_file(conn, item["path"], item["mtime"], item["size"],
                       extract.tags_to_str(item["tags"]), time.time())
        progress.passages += n
        progress.done += 1
    conn.commit()


def run_index(
    config: Config,
    worker: LayaWorker | None,
    on_progress: ProgressCallback | None = None,
    rebuild: bool = False,
) -> IndexProgress:
    """Index every file under the configured roots.

    ``rebuild`` re-extracts and re-embeds even files whose size/mtime are
    unchanged (e.g. after changing the sentence or chunk settings).
    """
    progress = IndexProgress()

    def on_scan(count: int) -> None:
        progress.scanned = count
        if on_progress:
            on_progress(progress)

    files = list(walk_files(config.root_paths, on_scan, config.exclude_patterns))
    progress.scanning = False
    progress.total = len(files)
    if on_progress:
        on_progress(progress)

    pending: list[dict] = []
    pending_texts = 0

    def extract_one(path, st):
        text, source = extract.extract_text(path, config)
        passages = (build_passages(text, source, config, path.suffix.lower())
                    [: config.max_passages_per_file]) if text else []
        return path, st, passages

    with db.connect() as conn:
        def flush_pending() -> None:
            nonlocal pending, pending_texts
            if pending:
                _flush(conn, worker, pending, progress, config, on_progress)
                pending = []
                pending_texts = 0

        try:
            db.prune_missing(conn, {str(p) for p, _ in files},
                             [r for r in config.root_paths if r.exists()])

            # Pass 1: decide which files need work. DB reads stay on this
            # thread (one connection). Unchanged files are skipped; a file left
            # without vectors by an earlier cancellation is re-done instead.
            progress.checking = True
            todo: list = []
            for path, st in files:
                progress.processed += 1
                path_str = str(path)
                state = db.file_state(conn, path_str)
                if (not rebuild and state == (st.st_mtime, st.st_size)
                        and not db.has_unembedded(conn, path_str)):
                    db.touch_file(conn, path_str, st.st_mtime, st.st_size, time.time())
                    progress.skipped += 1
                    progress.current = path_str
                    if on_progress:
                        on_progress(progress)
                    continue
                todo.append((path, st))
            progress.checking = False
            progress.total = len(todo)
            progress.processed = 0
            conn.commit()  # persist the "seen" markers from the check pass
            if on_progress:
                on_progress(progress)

            # Pass 2: extract on a few daemon threads (reads and subprocess
            # extractors are I/O-bound) while this thread stores and embeds, so
            # extraction overlaps the model instead of running one-at-a-time.
            # Daemon threads so a Ctrl-C isn't held up by a slow read; the
            # bounded queue keeps memory flat on a huge tree.
            workers = max(1, config.extract_concurrency)
            out: queue.Queue = queue.Queue(maxsize=workers * 2)
            lock = threading.Lock()
            cursor = [0]

            def producer() -> None:
                while True:
                    with lock:
                        i = cursor[0]
                        if i >= len(todo):
                            break
                        cursor[0] = i + 1
                    path, st = todo[i]
                    try:
                        result = extract_one(path, st)
                    except Exception:
                        result = (path, st, None)  # None = could not read
                    out.put(result)
                out.put(None)

            for _ in range(workers):
                threading.Thread(target=producer, daemon=True).start()

            finished = 0
            since_commit = 0
            while finished < workers:
                item = out.get()
                if item is None:
                    finished += 1
                    continue
                path, st, passages = item
                path_str = str(path)
                progress.processed += 1
                progress.current = path_str
                if passages is None:
                    progress.errors += 1
                elif not passages:
                    db.clear_passages(conn, path_str)
                    db.upsert_file(conn, path_str, st.st_mtime, st.st_size,
                                   extract.tags_to_str(extract.read_tags(path)), time.time())
                    progress.empty += 1
                    progress.done += 1
                else:
                    pending.append({
                        "path": path_str,
                        "mtime": st.st_mtime,
                        "size": st.st_size,
                        "tags": extract.read_tags(path),
                        "passages": passages,
                    })
                    pending_texts += len(passages)
                    if pending_texts >= config.embed_batch:
                        flush_pending()
                # Empty files don't trigger a flush, so commit on a counter too:
                # otherwise an interrupted run loses their "seen" markers and
                # they get re-scanned next time.
                since_commit += 1
                if since_commit >= 500:
                    conn.commit()
                    since_commit = 0
                if on_progress:
                    on_progress(progress)
            flush_pending()
            db.clear_cache(conn)  # results may change now the index has grown
            from . import retrieve
            retrieve.ensure_vector_index(conn, force=True)  # refresh the scan matrix
        except BaseException:
            # Ctrl-C (or any error): persist the in-flight batch before letting
            # the exception out, so the next run resumes instead of redoing it.
            try:
                if pending:
                    print("Stopping -- saving everything indexed so far...", file=sys.stderr)
                    flush_pending()
                conn.commit()
            except BaseException:
                try:
                    conn.commit()
                except Exception:
                    pass
            raise

    if on_progress:
        on_progress(progress)
    return progress
