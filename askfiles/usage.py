"""Usage & learning: local query logs, picks, the answer cache, and the CLI
commands that drive them.

Every question and its results are stored here; ``askfiles open N`` records
which result answered it, ``cache`` manages the repeated-question cache, and
``finetune`` turns the picks into a Laya training session. All of it is local.

These are the SQL helpers plus their CLI entry points; the indexing-side
storage stays in ``db``.
"""
from __future__ import annotations

import json
import os
import subprocess
import time
from pathlib import Path

from . import db
from .config import load_config
from .finetune import build_session, run_training, set_finetuned


def log_query(conn, question: str, now: float) -> int:
    cur = conn.execute("INSERT INTO queries (question, created_at) VALUES (?, ?)",
                       (question, now))
    return int(cur.lastrowid)


def log_results(conn, query_id: int, results: list[dict]) -> None:
    conn.executemany(
        "INSERT OR REPLACE INTO query_results "
        "(query_id, rank, path, line, page, context, text, probability, picked) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, 0)",
        [(query_id, r["rank"], r["path"], r.get("line"), r.get("page"),
          r.get("context", ""), r["text"], r.get("probability"))
         for r in results],
    )


def last_query_id(conn) -> int | None:
    row = conn.execute("SELECT id FROM queries ORDER BY id DESC LIMIT 1").fetchone()
    return row[0] if row else None


def record_pick(conn, query_id: int, rank: int, source: str = "human") -> dict | None:
    """Mark result ``rank`` of a query as the one the user used; return it."""
    row = conn.execute(
        "SELECT path, line, page, text FROM query_results WHERE query_id = ? AND rank = ?",
        (query_id, rank),
    ).fetchone()
    if row is None:
        return None
    conn.execute("UPDATE query_results SET picked = 1, rejected = 0, source = ? "
                 "WHERE query_id = ? AND rank = ?", (source, query_id, rank))
    return {"path": row[0], "line": row[1], "page": row[2], "text": row[3]}


def record_mark(conn, query_id: int, rank: int, good: bool, source: str = "ai") -> str | None:
    """Mark a result useful (good) or not; return its path, or None if absent."""
    row = conn.execute(
        "SELECT path FROM query_results WHERE query_id = ? AND rank = ?",
        (query_id, rank),
    ).fetchone()
    if row is None:
        return None
    if good:
        conn.execute("UPDATE query_results SET picked = 1, rejected = 0, source = ? "
                     "WHERE query_id = ? AND rank = ?", (source, query_id, rank))
    else:
        conn.execute("UPDATE query_results SET picked = 0, rejected = 1, source = ? "
                     "WHERE query_id = ? AND rank = ?", (source, query_id, rank))
    return row[0]


def cache_get(conn, key: str, max_age: float | None) -> list | None:
    row = conn.execute("SELECT answers, created_at FROM answer_cache WHERE question_key = ?",
                       (key,)).fetchone()
    if row is None:
        return None
    if max_age and (time.time() - row[1]) > max_age:
        return None
    try:
        return json.loads(row[0])
    except ValueError:
        return None


def cache_put(conn, key: str, answers: list, now: float) -> None:
    conn.execute(
        "INSERT OR REPLACE INTO answer_cache (question_key, answers, created_at) "
        "VALUES (?, ?, ?)",
        (key, json.dumps(answers), now),
    )


# --- CLI commands ---------------------------------------------------------

def cmd_open(args) -> int:
    with db.connect() as conn:
        qid = last_query_id(conn)
        if qid is None:
            print("No recent question to pick from -- run `askfiles ask` first.")
            return 1
        res = record_pick(conn, qid, args.rank)
    if res is None:
        print(f"No result #{args.rank} for the last question.")
        return 1
    loc = res["path"] + (f":{res['line']}" if res.get("line") else "")
    print(f"Noted: result #{args.rank} answered it -> {loc}")
    if not args.no_open:
        opener = os.environ.get("ASKFILES_OPENER", "xdg-open")
        try:
            subprocess.Popen([opener, res["path"]],
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                             start_new_session=True)
        except OSError:
            print("(could not open the file -- set ASKFILES_OPENER to your opener)")
    return 0


def cmd_label(args) -> int:
    """Label several results of a query in one call -- the AI-friendly path."""
    with db.connect() as conn:
        qid = args.query if args.query is not None else last_query_id(conn)
        if qid is None:
            print("No query to label -- run `askfiles ask` first, or pass --query ID.")
            return 1
        marked = 0
        for rank in (args.good or []):
            if record_mark(conn, qid, rank, True, args.source):
                marked += 1
        for rank in (args.bad or []):
            if record_mark(conn, qid, rank, False, args.source):
                marked += 1
    print(f"Labelled {marked} result(s) for query {qid} (source={args.source}).")
    return 0


def cmd_finetune(args) -> int:
    config = load_config()
    session, n_train, n_val = build_session(config)
    print(f"Built a fine-tuning session at {session}")
    print(f"  train cases: {n_train}   val cases: {n_val}")
    if args.run:
        return run_training(config, session)
    out = Path(config.models_dir).expanduser() / "laya-askfiles"
    print("\nTrain it with (needs a GPU; runs in the torch env):")
    print(f"  laya-train {session}/train_laya.py --session {session} --out {out}")
    print(f"or re-run `askfiles finetune --run`. Then:  askfiles finetune-use {out}")
    return 0


def cmd_finetune_use(args) -> int:
    config = load_config()
    if args.clear:
        set_finetuned(config, None)
        print("fine-tuned model cleared; using the base model.")
    elif args.model_dir:
        set_finetuned(config, args.model_dir)
        print(f"askfiles will use the fine-tuned model at {args.model_dir}.")
    else:
        print("usage: askfiles finetune-use <model-dir> | --clear", file=__import__("sys").stderr)
        return 2
    return 0


def cmd_cache(args) -> int:
    with db.connect() as conn:
        if args.clear:
            print(f"cleared {db.clear_cache(conn)} cached answers.")
        else:
            print("nothing to do (use `askfiles cache --clear`)")
    return 0
