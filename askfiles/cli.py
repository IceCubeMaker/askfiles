"""askfiles command-line interface.

    askfiles index [--rebuild] [--root PATH ...]   # build/refresh the index
    askfiles ask "question" [-n N] [--json]        # find the answering sentence
    askfiles open N                                # result N answered it (records + opens)
    askfiles label --query ID --good 2 --bad 1     # label results (AI-friendly)
    askfiles finetune [--run]                      # build a fine-tune session from picks
    askfiles finetune-use <dir> | --clear          # use a fine-tuned checkpoint
    askfiles cache --clear                         # empty the answer cache
    askfiles warmup                                # pre-load the Laya model
    askfiles stats                                 # what's indexed
    askfiles config-path                           # where the config lives
    askfiles tui                                   # interactive TUI (later)

Everything is offline and Laya-only: `index` and `ask` both just drive the
local `laya-worker` process.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time

from . import db
from . import format as fmt
from . import usage
from .answer import ANSWER_VERSION, NO_ANSWER_THRESHOLD, Answer, answer_question
from .catchup import run_catchup
from .config import CONFIG_PATH, DB_PATH, Config, load_config
from .indexer import IndexProgress, run_index
from .keypress import quit_on_q
from .retrieve import query_terms
from .worker import LayaWorker, WorkerError, daemon_running, stop_daemon


def _progress_line(p: IndexProgress) -> str:
    """A full-width, plain-English status line with a progress bar."""
    width = shutil.get_terminal_size((100, 24)).columns
    if p.scanning:
        return f"Looking through your folders for files... {p.scanned:,} found so far"
    if p.saving:
        frac = p.save_done / max(1, p.save_total)
        bar = fmt.bar(frac, max(10, min(40, width // 3)))
        return (f"Saving   [{bar}] {100 * frac:5.1f}%  "
                f"{p.save_done:,}/{p.save_total:,} sentences")
    total = p.total or 1
    frac = p.processed / total
    pct = f"{100 * frac:.1f}%"
    bar = fmt.bar(frac, max(10, min(40, width // 3)))
    if p.checking:
        line = f"Checking changes [{bar}] {pct:>6}  {p.processed:,}/{p.total:,}"
    else:
        line = (
            f"Indexing         [{bar}] {pct:>6}  "
            f"{p.processed:,}/{p.total:,} files  {p.passages:,} sentences"
        )
        if p.empty:
            line += f"  ({p.empty:,} had no text)"
        if p.errors:
            line += f"  ({p.errors:,} errors)"
        if p.current:
            line += f"  -- {os.path.basename(p.current)}"
    return line[:width]


def _index_summary(p: IndexProgress) -> str:
    """The final, plain-English report printed when indexing finishes."""
    indexed = max(p.done - p.empty, 0)
    out = f"Done. Indexed {indexed:,} files into {p.passages:,} searchable sentences"
    extras = []
    if p.skipped:
        extras.append(f"{p.skipped:,} were already up to date")
    if p.empty:
        extras.append(f"{p.empty:,} had no readable text")
    if p.errors:
        extras.append(f"{p.errors:,} could not be read")
    if extras:
        out += " (" + "; ".join(extras) + ")"
    out += "."
    if p.embed_failed:
        out += (
            "\nNote: the meaning-embedding step failed for some files, so those "
            "sentences can only be found by keyword, not by meaning."
        )
    return out


def cmd_index(args) -> int:
    config = load_config()
    if args.root:
        config.roots = list(args.root)
    print(f"Indexing: {', '.join(config.roots)}")

    worker = None
    try:
        worker = LayaWorker(config)
        if not worker.ping():
            print("Loading the Laya model (the first run downloads ~850 MB; "
                  "later runs just load it)...", flush=True)
        worker.warmup()
        print("Model ready.")
    except WorkerError as e:
        print(
            f"warning: {e}\n  Continuing without it: files are indexed for keyword "
            f"search only, with no meaning-based vectors.",
            file=sys.stderr,
        )
        worker = None

    def on_progress(p: IndexProgress) -> None:
        if sys.stderr.isatty():
            w = shutil.get_terminal_size((100, 24)).columns
            print("\r" + _progress_line(p).ljust(w), end="", file=sys.stderr, flush=True)

    with quit_on_q() as q_active:
        if q_active:
            print("Press q to stop (progress is saved).", file=sys.stderr, flush=True)
        try:
            with db.index_lock(blocking=True):
                progress = run_index(config, worker, on_progress, rebuild=args.rebuild)
        except KeyboardInterrupt:
            print(
                "\nIndexing stopped. Everything indexed so far has been saved -- run "
                "`askfiles index` again to continue where it left off.",
                file=sys.stderr,
            )
            return 130
        finally:
            if worker is not None:
                worker.close()
    if sys.stderr.isatty():
        w = shutil.get_terminal_size((100, 24)).columns
        print("\r" + " " * w + "\r", end="", file=sys.stderr)
    print(_index_summary(progress))
    return 0


def _short_path(path: str) -> str:
    home = os.path.expanduser("~")
    return "~" + path[len(home):] if path.startswith(home + "/") else path


def _print_answers(question: str, answers, links: bool, empty: bool = False) -> None:
    if not answers:
        if empty:
            print("No passages found -- is the index built?  Run:  askfiles index")
        else:
            print("Nothing in your files matched that question. Try different words.")
        return
    terms = query_terms(question)
    print(f"{fmt.bold('Q:')} {question}")
    if answers[0].probability < NO_ANSWER_THRESHOLD:
        print(fmt.dim("   (no passage clearly answers this -- closest matches below)"))
    print()

    # Group by file, so several sentences from one document read as a single
    # multi-sentence answer instead of scattered fragments.
    groups: dict[str, list] = {}
    order: list[str] = []
    for a in answers:
        if a.path not in groups:
            groups[a.path] = []
            order.append(a.path)
        groups[a.path].append(a)
    for path in order:
        groups[path].sort(
            key=lambda x: (x.passage.get("ord") if x.passage.get("ord") is not None
                           else (x.passage.get("line") or 0))
        )

    for gi, path in enumerate(order):
        group = groups[path]
        top = group[0]
        conf = f"{round(top.probability * 100)}%"
        loc = top.location() if len(group) == 1 else path
        loc = fmt.link(_short_path(loc), top.file_uri(), links)
        print(f"  {fmt.bold(f'{gi + 1})')} {conf:>4}  {loc}")
        prev_ord = prev_ctx = None
        for a in group:
            ctx = a.passage.get("context") or ""
            if ctx and ctx != prev_ctx:
                print(f"        {fmt.dim('\u25b8 ' + ctx)}")
                prev_ctx = ctx
            o = a.passage.get("ord")
            if prev_ord is not None and o is not None and o > prev_ord + 1:
                print(f"        {fmt.dim('\u2026')}")
            print(f"        {fmt.highlight(a.passage['text'].strip(), terms)}")
            prev_ord = o
        print()

    print(fmt.dim("  tip: `askfiles open N` records which result answered it"))


def cmd_ask(args) -> int:
    question = " ".join(args.question).strip()
    if not question:
        print("askfiles: empty question", file=sys.stderr)
        return 2
    config = load_config()
    links = fmt.links_enabled() and not args.no_links
    key = f"v{ANSWER_VERSION}:{question.lower()}"
    ttl = config.cache_ttl_days * 86400 if config.cache_ttl_days else None
    worker = LayaWorker(config)
    answers: list = []
    empty = False
    cached = False
    query_id = None
    try:
        if not worker.ping():
            print("Loading the Laya model...", file=sys.stderr, flush=True)
        worker.warmup()
        with db.connect() as conn:
            if config.cache_answers and not args.no_cache:
                stored = usage.cache_get(conn, key, ttl)
                if stored is not None:
                    answers = [Answer.from_dict(d) for d in stored]
                    cached = True
            if not cached:
                answers = answer_question(config, conn, worker, question, top_n=args.n)
            empty = db.counts(conn)[0] == 0
            # Log the question + its results for feedback and personalisation,
            # and cache the fresh answer.
            if answers:
                query_id = usage.log_query(conn, question, time.time())
                usage.log_results(conn, query_id, [a.to_dict() for a in answers])
                if config.cache_answers and not args.no_cache and not cached:
                    usage.cache_put(conn, key, [a.to_dict() for a in answers], time.time())

        if args.json:
            print(json.dumps({
                "query_id": query_id,
                "results": [
                    {
                        "rank": a.rank,
                        "probability": a.probability,
                        "path": a.path,
                        "line": a.passage.get("line"),
                        "page": a.passage.get("page"),
                        "source": a.passage.get("source"),
                        "context": a.passage.get("context"),
                        "text": a.passage["text"],
                        "uri": a.file_uri(),
                    }
                    for a in answers
                ],
            }, indent=2))
        else:
            if cached:
                print("(cached)\n")
            _print_answers(question, answers, links, empty)

        # Background catch-up: the model is already warm, so indexing a few
        # new files here is cheap and keeps the index fresh without a full run.
        if config.background_index and not args.no_index:
            if empty:
                print("(the index is empty -- run `askfiles index` to build it)",
                      file=sys.stderr)
            else:
                n = run_catchup(config, worker,
                                config.background_index_seconds,
                                config.background_index_files)
                if n:
                    print(f"(indexed {n} new file{'' if n == 1 else 's'} in the background)",
                          file=sys.stderr)
    except WorkerError as e:
        print(f"askfiles: {e}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\nCancelled.", file=sys.stderr)
        return 130
    finally:
        worker.close()

    if args.json:
        return 0
    return 0 if answers else 1


def cmd_warmup(args) -> int:
    config = load_config()
    try:
        LayaWorker(config).warmup()
    except WorkerError as e:
        print(f"askfiles: {e}", file=sys.stderr)
        return 1
    print("Laya model ready.")
    return 0


def cmd_stats(args) -> int:
    if not DB_PATH.exists():
        print(f"No index yet at {DB_PATH}. Run `askfiles index`.")
        return 0
    config = load_config()
    with db.connect() as conn:
        files, passages, vectors = db.counts(conn)
    print(f"index:    {DB_PATH}")
    print(f"config:   {CONFIG_PATH}")
    print(f"model:    {config.model}{(' (' + config.subfolder + ')') if config.subfolder else ''}")
    print(f"roots:    {', '.join(config.roots)}")
    print(f"files:    {files}")
    print(f"passages: {passages}")
    print(f"vectors:  {vectors}")
    return 0


def cmd_tui(args) -> int:
    try:
        from .tui import run_tui
    except ImportError:
        print("askfiles: the TUI is not built yet; use `askfiles ask \"...\"`.",
              file=sys.stderr)
        return 1
    return run_tui(load_config())


def cmd_daemon(args) -> int:
    if getattr(args, "serve", None):
        from .daemon import serve
        return serve(args.serve)
    config = load_config()
    if args.stop:
        print("worker daemon stopped." if stop_daemon(config)
              else "no worker daemon running.")
    else:
        print(f"worker daemon: {'running' if daemon_running(config) else 'not running'}")
    return 0


def cmd_web(args) -> int:
    question = " ".join(args.question).strip()
    if not question:
        print("askfiles: empty question", file=sys.stderr)
        return 2
    config = load_config()
    worker = LayaWorker(config)
    answers: list[dict] = []
    source_line = ""
    try:
        if not worker.ping():
            print("Loading the Laya model...", file=sys.stderr, flush=True)
        worker.warmup()
        from .web import web_answer
        with db.connect() as conn:
            answers = web_answer(config, conn, worker, question,
                                 n_results=args.results, top_n=args.n,
                                 fetch=(2 if args.deep else None))
            if answers and not args.no_assess:
                from . import bias
                profile = bias.source_profile(config, conn, answers[0]["path"])
                flags = bias.format_flags(bias.assess(worker, answers[0]["text"], profile))
                source_line = f"{profile['outlet']} -- {flags}"
    except WorkerError as e:
        print(f"askfiles: {e}", file=sys.stderr)
        return 1
    except Exception as e:
        print(f"askfiles web: {type(e).__name__}: {e}\n"
              f"  is SearXNG running at {config.searxng_url}?", file=sys.stderr)
        return 1
    finally:
        worker.close()

    if not answers:
        print("No web answers found (SearXNG running? network up? extractable pages?)")
        return 1
    print(f"Q: {question}\n")
    for i, a in enumerate(answers, 1):
        print(f"  {i}) {round(a['prob'] * 100)}%  {a['title']}")
        print(f"      {a['path']}")
        print(f"      {a['text']}")
        if i == 1 and source_line:
            print(f"      source: {source_line}")
        print()
    return 0


def cmd_source(args) -> int:
    config = load_config()
    from . import bias
    with db.connect() as conn:
        p = bias.source_profile(config, conn, args.url)
    if not p:
        print("could not resolve a source profile", file=sys.stderr)
        return 1
    print(f"domain:  {p['domain']}")
    print(f"outlet:  {p['outlet']}")
    print(f"profile: {p['summary']}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="askfiles", description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="command", required=True)

    pi = sub.add_parser("index", help="build or refresh the index")
    pi.add_argument("--rebuild", action="store_true",
                    help="re-extract and re-embed even unchanged files")
    pi.add_argument("--root", action="append", metavar="PATH",
                    help="override the configured roots (repeatable)")
    pi.set_defaults(func=cmd_index)

    pa = sub.add_parser("ask", help="ask a question, get the answering sentence")
    pa.add_argument("question", nargs="+", help="the question (quote it)")
    pa.add_argument("-n", type=int, default=None, help="how many snippets to show")
    pa.add_argument("--json", action="store_true", help="machine-readable output")
    pa.add_argument("--no-links", action="store_true", help="plain paths, no hyperlinks")
    pa.add_argument("--no-index", action="store_true",
                    help="skip the background catch-up indexing this time")
    pa.add_argument("--no-cache", action="store_true",
                    help="ignore and don't write the answer cache")
    pa.set_defaults(func=cmd_ask)

    pw = sub.add_parser("web", help="ask a question; answer from web articles (SearXNG)")
    pw.add_argument("question", nargs="+", help="the question (quote it)")
    pw.add_argument("-n", type=int, default=None, help="how many snippets to show")
    pw.add_argument("--results", type=int, default=None, help="how many web results to fetch")
    pw.add_argument("--deep", action="store_true",
                    help="also fetch/extract the top articles (slower, more context)")
    pw.add_argument("--no-assess", action="store_true",
                    help="skip the source profile + bias assessment of the top answer")
    pw.set_defaults(func=cmd_web)

    ps = sub.add_parser("source", help="show the external source profile for a URL/domain")
    ps.add_argument("url", help="e.g. https://theguardian.com/... or theguardian.com")
    ps.set_defaults(func=cmd_source)

    po = sub.add_parser("open", help="record that result N answered the last question, and open it")
    po.add_argument("rank", type=int, help="the result number shown by `ask`")
    po.add_argument("--no-open", action="store_true", help="just record it, don't open the file")
    po.set_defaults(func=usage.cmd_open)

    pl = sub.add_parser("label", help="label results of a query (training data; AI-friendly)")
    pl.add_argument("--query", type=int, default=None, help="query id (default: the last one)")
    pl.add_argument("--good", type=int, nargs="+", metavar="RANK", help="ranks that answered")
    pl.add_argument("--bad", type=int, nargs="+", metavar="RANK", help="ranks that did not")
    pl.add_argument("--source", default="ai", help="who labelled: 'ai' (default) or 'human'")
    pl.set_defaults(func=usage.cmd_label)

    pf = sub.add_parser("finetune", help="build a Laya fine-tuning session from your picks")
    pf.add_argument("--run", action="store_true", help="run the trainer now (needs a GPU)")
    pf.set_defaults(func=usage.cmd_finetune)

    pfu = sub.add_parser("finetune-use", help="use a fine-tuned checkpoint (or --clear)")
    pfu.add_argument("model_dir", nargs="?", help="checkpoint directory")
    pfu.add_argument("--clear", action="store_true", help="go back to the base model")
    pfu.set_defaults(func=usage.cmd_finetune_use)

    pc = sub.add_parser("cache", help="manage the answer cache")
    pc.add_argument("--clear", action="store_true", help="empty the cache")
    pc.set_defaults(func=usage.cmd_cache)

    sub.add_parser("warmup", help="pre-load the Laya model").set_defaults(func=cmd_warmup)

    pd = sub.add_parser("daemon", help="status of / stop the persistent worker")
    pd.add_argument("--stop", action="store_true", help="stop it (frees the GPU)")
    pd.add_argument("--serve", metavar="SOCKET", help=argparse.SUPPRESS)
    pd.set_defaults(func=cmd_daemon)
    sub.add_parser("stats", help="show what is indexed").set_defaults(func=cmd_stats)
    sub.add_parser("tui", help="interactive TUI").set_defaults(func=cmd_tui)
    sub.add_parser("config-path", help="print the config file path").set_defaults(
        func=lambda a: (print(CONFIG_PATH), 0)[1])
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
