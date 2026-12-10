"""Textual TUI for askfiles: ask a question, pin the answers that work.

A *collection* is a saved research thread: the question plus the answers you
pinned, stored as a JSON file under the vault. Three columns: results (left),
the current collection's pins (middle), and a slim vault filetree (right).
Selecting a collection in the tree loads it; `s` saves the current one (you
choose the name/folder); `r` re-searches using the pins as context. Markdown
sources open in neovim (the TUI suspends until you quit the editor).
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import time
from pathlib import Path

from rich.text import Text
from textual import work
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical
from textual.screen import ModalScreen
from textual.widgets import (Checkbox, Footer, Header, Input, Label, ListItem,
                             ListView, LoadingIndicator, Select, Static, Tree)

from . import db, session, usage, vault
from .answer import Answer, answer_question
from .config import Config
from .retrieve import query_terms
from .worker import LayaWorker, WorkerError

_MD = (".md", ".markdown")


def _highlight(text: str, terms: list[str]) -> Text:
    out = Text()
    if not terms:
        out.append(text)
        return out
    pattern = re.compile(
        r"\b(" + "|".join(re.escape(t) for t in sorted(set(terms), key=len, reverse=True)) + r")\b",
        re.IGNORECASE)
    pos = 0
    for m in pattern.finditer(text):
        out.append(text[pos:m.start()])
        out.append(m.group(0), style="bold yellow")
        pos = m.end()
    out.append(text[pos:])
    return out


class ResultItem(ListItem):
    def __init__(self, pane: str, index: int, label: Label):
        super().__init__(label)
        self.pane = pane
        self.result_index = index


class ResultsView(ListView):
    """A left-click's Selected opens the source; a right-click pins and
    suppresses that Selected."""


class NamePrompt(ModalScreen):
    def __init__(self, title: str):
        super().__init__()
        self._title = title

    def compose(self) -> ComposeResult:
        yield Vertical(Static(self._title), Input(id="name"), id="prompt")

    def on_mount(self) -> None:
        self.query_one("#name", Input).focus()

    def on_input_submitted(self, event: Input.Submitted) -> None:
        self.dismiss(event.value)

    def on_key(self, event) -> None:
        if event.key == "escape":
            self.dismiss(None)


class AskfilesApp(App):
    CSS = """
    #toggles { height: auto; padding: 0 1; }
    #toggles Label { padding: 1 1 0 0; color: $text-muted; }
    #toggles Select { width: 22; }
    #toggles Switch { margin: 1 0 0 2; }
    #statusrow { height: 1; }
    #status { width: 1fr; height: 1; padding: 0 1; color: $text-muted; }
    #spinner { display: none; width: 3; height: 1; }
    #panes { height: 1fr; }
    #results { width: 3fr; height: 1fr; border: round $primary; }
    #pinned { width: 2fr; height: 1fr; border: round $success; }
    #vault { width: 1fr; min-width: 16; height: 1fr; border: round $accent; }
    #prompt { width: 50; height: auto; padding: 1 2; background: $panel; border: round $primary; }
    ListItem { height: auto; padding: 0 1; }
    ListItem Label { width: 1fr; }
    """
    BINDINGS = [
        Binding("q", "quit", "Quit"),
        Binding("slash", "focus_input", "Ask"),
        Binding("tab", "next_pane", "Pane", show=True),
        Binding("o", "open_result", "Open"),
        Binding("f", "pin", "Pin"),
        Binding("r", "refine", "Re-search"),
        Binding("s", "save", "Save"),
        Binding("n", "new_collection", "New"),
        Binding("m", "new_folder", "Folder"),
        Binding("c", "copy_path", "Copy path"),
        Binding("i", "index_now", "Index"),
        Binding("w", "toggle_source", "Source"),
    ]

    _SOURCES = {"local": "offline (files)", "web": "online (web)", "both": "both"}

    def __init__(self, config: Config):
        super().__init__()
        from .tuitheme import apply as _apply_theme
        _apply_theme(self)
        self.config = config
        self._groups: list[dict] = []     # left: search results
        self._good: list[dict] = []       # middle: pins of the current collection
        self._question = ""
        self._collection: Path | None = None
        self._suppress_select = False
        self._excluded_paths: set[str] = set()
        self._source = "local"            # local | web | both
        self._assess = config.assess
        self._deep = config.web_fetch > 0
        # vault files the LLM-driven flow changed this session: path -> "+", "-" or "±"
        self._edits: dict[Path, str] = {}

    def compose(self) -> ComposeResult:
        yield Header(show_clock=True)
        yield Input(placeholder="Ask a question and press Enter...", id="question")
        yield Horizontal(
            Label("source"),
            Select([("offline (files)", "local"), ("online (web)", "web"),
                    ("both", "both")], value="local", allow_blank=False, id="source"),
            Checkbox("assess", id="assess", value=self.config.assess),
            Checkbox("deep", id="deep", value=self.config.web_fetch > 0),
            id="toggles",
        )
        yield Horizontal(Static("", id="status"), LoadingIndicator(id="spinner"),
                         id="statusrow")
        yield Horizontal(ResultsView(id="results"), ResultsView(id="pinned"),
                         Tree("vault", id="vault"), id="panes")
        yield Footer()

    def on_mount(self) -> None:
        self.title = "askfiles"
        self.query_one("#results", ResultsView).border_title = "results"
        self.query_one("#pinned", ResultsView).border_title = "collection"
        self.query_one("#vault", Tree).border_title = "vault"
        self._build_tree()
        self._refresh_status()
        self.query_one("#question", Input).focus()

    # --- vault tree -------------------------------------------------------
    def _build_tree(self) -> None:
        tree = self.query_one("#vault", Tree)
        tree.clear()
        root = vault.ensure(self.config)
        tree.root.data = root
        self._add_dir(tree.root, root)
        tree.root.expand_all()

    _EDIT_STYLE = {"+": "bold green", "-": "bold red", "±": "bold yellow"}

    def _label(self, name: str, path: Path) -> Text:
        mark = self._edits.get(path)
        if mark is None and path.is_dir():       # folder: bubble up its children's marks
            kids = {m for p, m in self._edits.items() if path in p.parents}
            mark = "±" if len(kids) > 1 else next(iter(kids), None)
        if mark is None:
            return Text(name)
        return Text(f"{mark} {name}", style=self._EDIT_STYLE[mark])

    def _add_dir(self, node, directory: Path) -> None:
        try:
            entries = sorted(directory.iterdir(),
                             key=lambda p: (p.is_file(), p.name.lower()))
        except OSError:
            return
        for e in entries:
            if e.name.startswith("."):
                continue
            if e.is_dir():
                child = node.add(self._label(e.name + "/", e), data=e)
                self._add_dir(child, e)
            elif e.suffix == ".json":          # a collection
                node.add_leaf(self._label(e.stem, e), data=e)
            else:                              # notes and any other file
                node.add_leaf(self._label(e.name, e), data=e)

    def _mark_edit(self, path: Path, mark: str) -> None:
        prev = self._edits.get(path)
        self._edits[path] = mark if prev in (None, mark) else "±"

    def on_tree_node_selected(self, event: Tree.NodeSelected) -> None:
        data = event.node.data
        if not isinstance(data, Path) or not data.is_file():
            return
        if data.suffix == ".json":
            self._load_collection(data)
        else:
            self._open_path(str(data))

    def _selected_dir(self) -> Path:
        node = self.query_one("#vault", Tree).cursor_node
        data = getattr(node, "data", None)
        if isinstance(data, Path):
            return data if data.is_dir() else data.parent
        return vault.ensure(self.config)

    # --- status -----------------------------------------------------------
    def _set_status(self, text: str) -> None:
        self.query_one("#status", Static).update(text)

    def _busy(self, on: bool) -> None:
        self.query_one("#spinner", LoadingIndicator).display = on

    def _refresh_status(self) -> None:
        try:
            with db.connect() as conn:
                files, passages, _vectors = db.counts(conn)
            self._set_status(f"[{self._SOURCES[self._source]}] index: {files:,} files"
                             f" | {passages:,} sentences")
        except Exception:
            self._set_status(f"[{self._SOURCES[self._source]}] index: none"
                             f" -- run `askfiles index`")

    def action_toggle_source(self) -> None:
        order = ["local", "web", "both"]
        self._source = order[(order.index(self._source) + 1) % len(order)]
        self.query_one("#source", Select).value = self._source
        self.notify(f"source: {self._SOURCES[self._source]}")
        self._set_status(f"[{self._SOURCES[self._source]}] ask a question")

    def on_select_changed(self, event: Select.Changed) -> None:
        if event.select.id == "source" and event.value is not None:
            self._source = str(event.value)
            self._set_status(f"[{self._SOURCES[self._source]}] ask a question")

    def on_checkbox_changed(self, event: Checkbox.Changed) -> None:
        if event.checkbox.id == "assess":
            self._assess = bool(event.value)
        elif event.checkbox.id == "deep":
            self._deep = bool(event.value)

    def _collection_label(self) -> str:
        return self._short(str(self._collection)) if self._collection else "(unsaved)"

    # --- search -----------------------------------------------------------
    def on_input_submitted(self, event: Input.Submitted) -> None:
        question = event.value.strip()
        if question:
            self._question = question
            self._excluded_paths = set()
            self._set_status(f"searching: {question} ...")
            self.search(question)

    @work(exclusive=True, thread=True)
    def search(self, question: str, feedback: list[str] | None = None,
               exclude_ids: set[int] | None = None,
               exclude_paths: set[str] | None = None) -> None:
        self.call_from_thread(self._busy, True)
        worker = LayaWorker(self.config)
        groups: list[dict] = []
        err: str | None = None
        try:
            with db.connect() as conn:
                if self._source in ("local", "both"):
                    answers = answer_question(
                        self.config, conn, worker, question,
                        top_n=self.config.results, feedback=feedback,
                        exclude_ids=exclude_ids, exclude_paths=exclude_paths,
                        on_stage=lambda m: self.call_from_thread(self._set_status, m))
                    groups += self._groups_from_answers(answers)
                    if answers:
                        qid = usage.log_query(conn, question, time.time())
                        usage.log_results(conn, qid, [a.to_dict() for a in answers])
                if self._source in ("web", "both"):
                    self.call_from_thread(self._set_status, "searching the web ...")
                    from .web import web_answer
                    wans = web_answer(self.config, conn, worker, question,
                                      top_n=self.config.results, feedback=feedback,
                                      exclude_paths=exclude_paths,
                                      fetch=2 if self._deep else 0)
                    web_groups = self._groups_from_web(wans)
                    if web_groups and self._assess and wans:
                        self.call_from_thread(self._set_status, "assessing the source ...")
                        from . import bias
                        profile = bias.source_profile(self.config, conn, wans[0]["path"])
                        flags = bias.format_flags(bias.assess(worker, wans[0]["text"], profile))
                        web_groups[0]["source_line"] = f"{profile['outlet']} -- {flags}"
                    groups += web_groups
            if self.config.background_index:
                try:
                    self.call_from_thread(self._set_status, "indexing a few files ...")
                    from .catchup import run_catchup
                    run_catchup(self.config, worker,
                                self.config.background_index_seconds,
                                self.config.background_index_files)
                except Exception:
                    pass
        except WorkerError as e:
            err = str(e)
        except Exception as e:
            err = f"{type(e).__name__}: {e}"
        finally:
            worker.close()
        self.call_from_thread(self._show, question, groups, err)

    def _groups_from_answers(self, answers) -> list[dict]:
        by_file: dict[str, list] = {}
        order: list[str] = []
        for a in answers:
            if a.path not in by_file:
                by_file[a.path] = []
                order.append(a.path)
            by_file[a.path].append(a)
        groups = []
        for path in order:
            group = sorted(by_file[path], key=lambda x: (x.passage.get("ord") or 0))
            top = group[0]
            groups.append({
                "path": path,
                "line": top.passage.get("line"),
                "rank": top.rank,
                "prob": top.probability,
                "ids": [a.passage["id"] for a in group],
                "lines": [(a.passage.get("context") or "", a.passage["text"].strip())
                          for a in group],
                "web": False,
            })
        return groups

    def _groups_from_web(self, wans) -> list[dict]:
        return [{
            "path": w["path"], "line": None, "rank": i + 1, "prob": w["prob"],
            "ids": [w["id"]], "lines": [(w.get("title") or "", w["text"])], "web": True,
        } for i, w in enumerate(wans)]

    def _show(self, question: str, groups: list[dict], err: str | None) -> None:
        self._busy(False)
        if err:
            self._groups = [{"placeholder": err, "kind": "error"}]
        elif not groups:
            self._groups = [{"placeholder": "Nothing matched. Try different words.",
                             "kind": "plain"}]
        else:
            self._groups = groups
        self._populate(question, focus=True)
        if err:
            self._set_status(f"error: {err}")
        elif self._groups and "placeholder" in self._groups[0]:
            self._set_status("no results")
        else:
            self._set_status(f"[{self._SOURCES[self._source]}] {len(self._groups)} result(s)"
                             f" | collection {self._collection_label()} ({len(self._good)} pins)")

    def _populate(self, question: str, focus: bool = False) -> None:
        terms = query_terms(question)
        left = self.query_one("#results", ResultsView)
        mid = self.query_one("#pinned", ResultsView)
        left.clear()
        mid.clear()
        for i, g in enumerate(self._groups):
            if "placeholder" in g:
                style = "red" if g.get("kind") == "error" else ""
                left.append(ResultItem("results", -1, Label(Text(g["placeholder"], style=style))))
            else:
                left.append(ResultItem("results", i, Label(self._render_group(g, terms))))
        for i, g in enumerate(self._good):
            mid.append(ResultItem("pinned", i,
                                  Label(self._render_group(dict(g, good=True), terms))))
        if not self._good:
            mid.append(ResultItem("pinned", -1, Label(Text(
                "pinned answers appear here (right-click or f)", style="dim"))))
        if focus and left.children:
            left.index = 0
            left.focus()

    def _render_group(self, g: dict, terms: list[str]) -> Text:
        t = Text()
        mark = "\u2713 " if g.get("good") else ""
        t.append(f"{mark}{round(g['prob'] * 100):>4}%  ", style="bold")
        t.append(self._short(g["path"]) + "\n", style="cyan")
        if g.get("source_line"):
            t.append(f"      {g['source_line']}\n", style="dim")
        prev_ctx = None
        for ctx, text in g["lines"]:
            if ctx and ctx != prev_ctx:
                t.append(f"     \u25b8 {ctx}\n", style="dim")
                prev_ctx = ctx
            t.append("     ")
            t.append_text(_highlight(text, terms))
            t.append("\n")
        return t

    @staticmethod
    def _short(path: str) -> str:
        home = os.path.expanduser("~")
        return "~" + path[len(home):] if path.startswith(home + "/") else path

    # --- opening ----------------------------------------------------------
    def _open_path(self, path: str) -> None:
        p = Path(path)
        if p.suffix.lower() in _MD:
            editor = os.environ.get("ASKFILES_EDITOR", "nvim")
            try:
                with self.suspend():
                    subprocess.call([editor, str(p)])
                self._build_tree()
            except Exception as e:
                self.notify(f"could not open {editor}: {e}")
        else:
            opener = os.environ.get("ASKFILES_OPENER", "xdg-open")
            try:
                subprocess.Popen([opener, str(p)], stdout=subprocess.DEVNULL,
                                 stderr=subprocess.DEVNULL, start_new_session=True)
                self.notify(f"opened {self._short(str(p))}")
            except OSError:
                self.notify("could not open -- set ASKFILES_OPENER")

    # --- collections ------------------------------------------------------
    def _load_collection(self, path: Path) -> None:
        try:
            question, pins = session.load(path)
        except Exception as e:
            self.notify(f"could not load {path.name}: {e}")
            return
        self._collection = path
        self._question = question
        self._good = pins
        self._groups = []
        self._excluded_paths = set()
        self.query_one("#question", Input).value = question
        self._populate(question)
        self._set_status(f"collection: {self._short(str(path))} ({len(pins)} pins)"
                         f" -- r to re-search")

    def _save_to(self, path: Path) -> None:
        try:
            old = {pid for g in session.load(path)[1] for pid in g["ids"]} \
                if path.exists() else None
        except Exception:
            old = None
        new = {pid for g in self._good for pid in g["ids"]}
        try:
            session.save(path, self._question, self._good)
        except OSError as e:
            self.notify(f"could not save {path}: {e}")
            return
        self._collection = path
        if old is None:
            self._mark_edit(path, "+")
        else:
            if new - old:
                self._mark_edit(path, "+")
            if old - new:
                self._mark_edit(path, "-")
        self._build_tree()
        self.notify(f"saved {len(self._good)} pin(s) to {self._short(str(path))}")

    # --- actions ----------------------------------------------------------
    def action_focus_input(self) -> None:
        self.query_one("#question", Input).focus()

    def action_next_pane(self) -> None:
        order = ["#results", "#pinned", "#vault"]
        for i, sel in enumerate(order):
            if self.query_one(sel).has_focus:
                self.query_one(order[(i + 1) % len(order)]).focus()
                return
        self.query_one("#results").focus()

    def _group(self, pane: str, idx: int) -> dict | None:
        lst = self._groups if pane == "results" else self._good
        return lst[idx] if 0 <= idx < len(lst) else None

    def _focused_result(self) -> dict | None:
        for pane, sel in (("results", "#results"), ("pinned", "#pinned")):
            lv = self.query_one(sel, ResultsView)
            if lv.has_focus and lv.index is not None:
                g = self._group(pane, lv.index)
                if g and "path" in g:
                    return g
        return None

    def on_list_view_selected(self, event: ListView.Selected) -> None:
        if self._suppress_select:
            self._suppress_select = False
            return
        item = event.item
        if isinstance(item, ResultItem) and item.result_index >= 0:
            g = self._group(item.pane, item.result_index)
            if g and "path" in g:
                self._open_path(g["path"])

    def on_click(self, event) -> None:
        node = event.widget
        while node is not None and not isinstance(node, ResultItem):
            node = node.parent
        if not isinstance(node, ResultItem) or node.result_index < 0:
            return
        self._suppress_select = (event.button == 3)
        if event.button == 3:
            self.toggle_pin(node.pane, node.result_index)

    def action_open_result(self) -> None:
        if self.query_one("#vault", Tree).has_focus:
            node = self.query_one("#vault", Tree).cursor_node
            data = getattr(node, "data", None)
            if isinstance(data, Path) and data.is_file():
                if data.suffix == ".json":
                    self._load_collection(data)
                else:
                    self._open_path(str(data))
            return
        g = self._focused_result()
        if g:
            self._open_path(g["path"])

    def toggle_pin(self, pane: str, idx: int) -> None:
        g = self._group(pane, idx)
        if not g or "path" not in g:
            return
        ids = set(g["ids"])
        for i, gg in enumerate(self._good):   # already pinned -> unpin
            if set(gg["ids"]) == ids:
                del self._good[i]
                self._populate(self._question)
                self._set_status(f"{len(self._good)} pinned (collection "
                                 f"{self._collection_label()})")
                return
        self._good.append(dict(g, question=self._question))
        try:
            with db.connect() as conn:
                qid = usage.last_query_id(conn)
                if qid is not None:
                    usage.record_mark(conn, qid, g["rank"], True, "human")
        except Exception:
            pass
        self._populate(self._question)
        self._set_status(f"{len(self._good)} pinned (collection "
                         f"{self._collection_label()}) -- s to save, r to re-search")

    def action_pin(self) -> None:
        g = self._focused_result()
        if not g:
            return
        pane = "results" if g in self._groups else "pinned"
        idx = (self._groups if pane == "results" else self._good).index(g)
        self.toggle_pin(pane, idx)

    def action_refine(self) -> None:
        if not self._good:
            self.notify("pin some answers first (f or right-click)")
            return
        pinned_paths = {g["path"] for g in self._good}
        self._excluded_paths |= {g["path"] for g in self._groups
                                 if "path" in g and g["path"] not in pinned_paths}
        # Only pins from *this* question bias the re-search; a pin from another
        # question may not be relevant. All pins are still excluded from it.
        relevant = [gg for gg in self._good if gg.get("question") == self._question]
        feedback = [text for gg in relevant for _ctx, text in gg["lines"]]
        exclude_ids = {pid for gg in self._good for pid in gg["ids"]}
        self._set_status(f"re-searching (excluding {len(self._excluded_paths)} seen file(s)) ...")
        self.search(self._question, feedback, exclude_ids, self._excluded_paths)

    def action_save(self) -> None:
        if self._collection is not None:
            self._save_to(self._collection)
            return
        parent = self._selected_dir()
        self.push_screen(NamePrompt(f"Save collection as (in {self._short(str(parent))}/)"),
                         lambda name: self._save_new(parent, name))

    def _save_new(self, parent: Path, name: str | None) -> None:
        if not name:
            return
        slug = vault._slug(name)
        if not slug.endswith(".json"):
            slug += ".json"
        self._save_to(parent / slug)

    def action_new_collection(self) -> None:
        parent = self._selected_dir()
        self.push_screen(NamePrompt(f"New collection in {self._short(str(parent))}/"),
                         lambda name: self._new_collection(parent, name))

    def _new_collection(self, parent: Path, name: str | None) -> None:
        if not name:
            return
        slug = vault._slug(name)
        if not slug.endswith(".json"):
            slug += ".json"
        path = parent / slug
        self._collection = path
        self._good = []
        self._groups = []
        self._question = ""
        self.query_one("#question", Input).value = ""
        self._populate("")
        self._save_to(path)
        self._set_status(f"new collection {self._short(str(path))}")

    def action_new_folder(self) -> None:
        parent = self._selected_dir()
        self.push_screen(NamePrompt(f"New folder in {self._short(str(parent))}/"),
                         lambda name: self._create_folder(parent, name))

    def _create_folder(self, parent: Path, name: str | None) -> None:
        if not name:
            return
        try:
            path = vault.create_folder(parent, name)
        except OSError as e:
            self.notify(f"could not create: {e}")
            return
        self._build_tree()
        self._set_status(f"created {self._short(str(path))}")

    def action_copy_path(self) -> None:
        g = self._focused_result()
        if g:
            self.copy_to_clipboard(g["path"])
            self.notify("path copied")

    @work(exclusive=True, thread=True)
    def action_index_now(self) -> None:
        from .catchup import run_catchup
        self.call_from_thread(self._busy, True)
        self.call_from_thread(self._set_status, "indexing a few files ...")
        worker = LayaWorker(self.config)
        try:
            n = run_catchup(self.config, worker, 5.0, 200)
        finally:
            worker.close()
        self.call_from_thread(self._busy, False)
        self.call_from_thread(self.notify, f"indexed {n} new file(s)")
        self.call_from_thread(self._refresh_status)


def run_tui(config: Config) -> int:
    AskfilesApp(config).run()
    return 0
