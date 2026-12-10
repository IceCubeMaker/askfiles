"""Turn your picks into a Laya fine-tuning session, and manage the result.

Every question and its results are logged; the one you mark with
``askfiles open N`` is the positive label and the rest are negatives. This
builds the exact ``{state, questions, gold}`` cases the runtime asks -- same
``noul`` wording -- splits them into train/val, and writes a self-contained
session directory with the trainer. Training itself is run by *you*
(``askfiles finetune --run``, or the printed ``laya-train`` command), so it
never happens behind your back.
"""
from __future__ import annotations

import json
import shutil
import subprocess
import time
from pathlib import Path

from . import db
from .config import Config, save_config

INSTRUCTIONS = "This text answers the question: {q}"


def _state(context: str, text: str) -> str:
    return f"{context}\n{text}" if context else text


def build_cases(conn) -> list[dict]:
    """One case per (question, shown passage): picked = positive, rest negative."""
    cases = []
    for qid in db.picked_query_ids(conn):
        question, rows = db.query_with_results(conn, qid)
        if question is None:
            continue
        for rank, path, line, page, context, text, prob, picked in rows:
            cases.append({
                "query_id": qid,
                "picked": bool(picked),
                "state": _state(context or "", text),
                "questions": {"a": {"type": "noul",
                                    "instructions": INSTRUCTIONS.format(q=question)}},
                "gold": {"a": {"noul": 1.0 if picked else 0.0}},
            })
    return cases


def build_session(config: Config) -> tuple[Path, int, int]:
    """Write a fine-tuning session under ``finetune_dir``.

    Returns ``(session_dir, train_count, val_count)``. Raises SystemExit when
    there is no labelled data yet.
    """
    with db.connect() as conn:
        cases = build_cases(conn)
    if not cases:
        raise SystemExit(
            "No labelled examples yet. Ask a question, then `askfiles open N` to "
            "record which result answered it; repeat a few times."
        )

    # Split by query so a query's cases stay on one side.
    by_query: dict[int, list[dict]] = {}
    for c in cases:
        by_query.setdefault(c["query_id"], []).append(c)
    qids = sorted(by_query)
    n_val = max(1, int(len(qids) * 0.15)) if len(qids) > 1 else 0
    val_qids = set(qids[-n_val:]) if n_val else set()
    train = [c for q in qids if q not in val_qids for c in by_query[q]]
    val = [c for q in qids if q in val_qids for c in by_query[q]]
    for c in train + val:
        c.pop("query_id", None)
        c.pop("picked", None)

    stamp = time.strftime("%Y%m%d-%H%M%S")
    session = Path(config.finetune_dir).expanduser() / stamp
    session.mkdir(parents=True, exist_ok=True)
    (session / "train.jsonl").write_text("".join(json.dumps(c) + "\n" for c in train))
    (session / "val.jsonl").write_text("".join(json.dumps(c) + "\n" for c in val))
    shutil.copyfile(Path(__file__).with_name("finetune_train.py"), session / "train_laya.py")
    (session / "session.json").write_text(json.dumps({
        "created": stamp, "train": len(train), "val": len(val),
        "queries": len(qids), "base_model": config.model,
    }, indent=2))
    (session / "README.md").write_text(_readme(config, session, len(train), len(val)))
    return session, len(train), len(val)


def output_dir(config: Config) -> Path:
    return Path(config.models_dir).expanduser() / "laya-askfiles"


def _readme(config: Config, session: Path, n_train: int, n_val: int) -> str:
    return f"""# askfiles fine-tuning session

Built from your picks: each case is {{state, questions, gold}} with the exact
`noul` question the runtime asks ("{INSTRUCTIONS.format(q='...')}").

    train cases: {n_train}
    val cases:   {n_val}

Train it (needs a real GPU; `laya-train` runs the script in the torch env):

    laya-train train_laya.py --session {session} --out {output_dir(config)}

Then point askfiles at the result (restart the worker to pick it up):

    askfiles finetune-use {output_dir(config)}
"""


def run_training(config: Config, session: Path) -> int:
    """Run the trainer via ``laya-train`` (torch env), streaming its output."""
    cmd = ["laya-train", str(session / "train_laya.py"),
           "--session", str(session), "--out", str(output_dir(config)),
           "--base", config.model]
    print("running:", " ".join(cmd), flush=True)
    try:
        return subprocess.call(cmd)
    except FileNotFoundError:
        print("laya-train not found -- enable custom.askfiles.laya.enable, then retry.")
        return 1


def set_finetuned(config: Config, model_dir: str | None) -> None:
    config.finetuned = model_dir or ""
    save_config(config)
