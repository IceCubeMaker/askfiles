"""The Laya judgment: which candidate passages answer the question.

This is the only part that touches the model. Candidates come from retrieval;
then Laya runs a pairwise ``choice`` tournament -- fold each new sentence in
against the current best, and Laya picks the new one, the best so far, or their
combination. So it judges how well a *set* of sentences answers the question,
not each sentence on its own, and can build a multi-sentence answer. Sentences
are returned verbatim (extractive) and grouped by file for display.

Tags and past picks are only gentle priors on the candidate order; a file with
no tags is never penalised.
"""
from __future__ import annotations

from dataclasses import dataclass

from . import db, query, retrieve
from .config import Config
from .worker import LayaWorker

# Below this, Laya is not confident enough to call it an answer.
NO_ANSWER_THRESHOLD = 0.30
# Bump when the answer logic changes, so cached answers from an older version
# aren't reused (the cache key includes it).
ANSWER_VERSION = 2
TAG_PRIOR = 0.02
USAGE_PRIOR = 0.03
# Confidence in the top answer decides how many alternatives to show: a sure
# answer is shown alone; a shaky one gets up to `results` candidates.
CONFIDENT = 0.75
FAIRLY_CONFIDENT = 0.45


@dataclass
class Answer:
    passage: dict
    probability: float
    rank: int

    @property
    def path(self) -> str:
        return self.passage["path"]

    def location(self) -> str:
        """Human-readable source: ``path:line`` or ``path (p.N)``."""
        if self.passage.get("page"):
            return f"{self.path} (p.{self.passage['page']})"
        if self.passage.get("line"):
            return f"{self.path}:{self.passage['line']}"
        return self.path

    def file_uri(self) -> str:
        """A ``file://`` link, with a fragment so editors can jump to the line."""
        from pathlib import Path

        uri = Path(self.path).as_uri()
        if self.passage.get("line"):
            return f"{uri}#L{self.passage['line']}"
        return uri

    def to_dict(self) -> dict:
        d = dict(self.passage)
        d["rank"] = self.rank
        d["probability"] = self.probability
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "Answer":
        passage = {k: d.get(k) for k in
                   ("id", "path", "text", "line", "page", "source", "context", "ord")}
        passage["path"] = d["path"]
        passage["text"] = d["text"]
        return cls(passage=passage,
                   probability=float(d.get("probability") or 0.0),
                   rank=int(d.get("rank") or 1))


def _apply_usage_prior(conn, cands: list[dict]) -> None:
    """Boost passages whose file the user has picked before (personalisation)."""
    pops = db.popular_paths(conn)
    if not pops:
        return
    top = max(pops.values())
    for c in cands:
        n = pops.get(c["path"])
        if n:
            c["rrf"] = c.get("rrf", 0.0) + USAGE_PRIOR * (n / top)


def _apply_tag_prior(conn, question: str, cands: list[dict]) -> None:
    tags_by_path = db.tags_for_paths(conn, sorted({c["path"] for c in cands}))
    ql = question.lower()
    for c in cands:
        if any(t.lower() in ql for t in tags_by_path.get(c["path"], ())):
            c["rrf"] = c.get("rrf", 0.0) + TAG_PRIOR


def _state(p: dict) -> str:
    """The text Laya sees for a passage: its breadcrumb/heading + body."""
    t = p["text"]
    return f"{p['context']}\n{t}" if p.get("context") else t


def _window(conn, p: dict) -> str:
    """A passage plus its immediate neighbours -- the 3-sentence group Laya
    evaluates and that the answer shows, so a fragment carries context."""
    neigh = db.passages_around(conn, p["path"], p.get("ord") or 0, 1, 1)
    text = "\n".join(n["text"] for n in neigh) if neigh else p["text"]
    return f"{p['context']}\n{text}" if p.get("context") else text


def _cap(text: str, n: int = 240) -> str:
    """Shorten an option so three of them fit Laya's choice budget."""
    text = text.strip()
    if len(text) <= n:
        return text
    return text[:n].rsplit(" ", 1)[0] + " ..."


def _choose(worker: LayaWorker, question: str, options: dict):
    """One Laya choice: which option best answers the question."""
    ans = worker.predict(question, {"pick": {
        "type": "choice",
        "instructions": f"Which of these best answers the question: {question}?",
        "criteria": options,
    }})
    a = ans.get("pick", {})
    return a.get("choice"), (a.get("probabilities") or {})


def _tournament(config: Config, worker: LayaWorker, question: str,
                passages: list[dict], max_len: int) -> tuple[list[dict], float]:
    """Pairwise choice tournament over candidate passages.

    Fold each candidate in against the current best: Laya picks the new one,
    the best so far, or their combination -- so it judges how well a *set* of
    sentences answers the question, not each sentence on its own. Returns
    ``(winning_passages, confidence)``.
    """
    best = [passages[0]]
    best_text = _state(passages[0])
    prob = 1.0
    budget = max(4, config.refine_budget)
    for cand in passages[1:]:
        if budget <= 0:
            break
        budget -= 1
        ctext = _state(cand)
        options = {"new": _cap(ctext), "best": _cap(best_text)}
        if len(best) < max_len:
            options["both"] = _cap(best_text + "\n" + ctext)
        choice, probs = _choose(worker, question, options)
        prob = float(probs.get(choice, 0.0))
        if choice == "new":
            best, best_text = [cand], ctext
        elif choice == "both":
            best = best + [cand]
            best_text = best_text + "\n" + ctext
    return best, prob


def answer_question(
    config: Config,
    conn,
    worker: LayaWorker,
    question: str,
    top_n: int | None = None,
    feedback: list[str] | None = None,
    exclude_ids: set[int] | None = None,
    exclude_paths: set[str] | None = None,
    on_stage=None,
) -> list[Answer]:
    """Return the top passages most likely to answer ``question``.

    ``feedback`` is a list of passages known to answer well; they bias the
    search toward similar passages (their terms expand the query, and they're
    blended into the query vector), so a re-run finds more like the good ones.
    ``exclude_ids`` drops those passages from the candidate pool (already-known
    answers aren't re-scanned). ``on_stage`` is called with a short status
    string as the search progresses.
    """
    def _stage(msg: str) -> None:
        if on_stage:
            try:
                on_stage(msg)
            except Exception:
                pass

    top_n = top_n or config.results
    # Correct typos against the corpus vocabulary and add terms learned from
    # past picks, then search with the improved query.
    search_q = query.correct(conn, question) if config.spelling else question
    extra = query.expand(conn, search_q) if config.expansion else []
    embed_text = search_q
    if feedback:
        extra = list(dict.fromkeys(extra + retrieve.query_terms(" ".join(feedback))))
        embed_text = (search_q + "\n" + "\n".join(feedback))[:1500]
    _stage("embedding your question")
    qvecs, _dim = worker.embed([embed_text])
    qvec = qvecs[0] if qvecs else None

    _stage("retrieving candidates")
    cands = retrieve.shortlist(conn, search_q, qvec, config, extra)
    if exclude_ids:
        cands = [c for c in cands if c["id"] not in exclude_ids]
    if exclude_paths:
        cands = [c for c in cands if c["path"] not in exclude_paths]
    if not cands:
        return []
    _apply_tag_prior(conn, question, cands)
    if config.personalization:
        _apply_usage_prior(conn, cands)
    cands.sort(key=lambda c: c.get("rrf", 0.0), reverse=True)

    # Two-stage: keep candidates from only the best-scoring files, so an answer
    # isn't drawn from an obviously-unrelated document.
    best_by_file: dict[str, float] = {}
    for c in cands:
        s = c.get("rrf", 0.0)
        if s > best_by_file.get(c["path"], 0.0):
            best_by_file[c["path"]] = s
    keep = set(sorted(best_by_file, key=lambda p: best_by_file[p], reverse=True)[: config.file_k])
    cands = [c for c in cands if c["path"] in keep]

    finalists = cands[: config.noul_k]
    if not finalists:
        return []
    cap = max(3, top_n)   # always at least 3 candidate answers
    want = cap
    used_ids: set[int] = set()
    used_files: set[str] = set()
    remaining = list(finalists)
    answers: list[Answer] = []
    winners = 0
    while winners < want:
        # Each placement comes from a file not used yet, so 1st/2nd/3rd are
        # different documents (and no file is linked twice).
        pool = [c for c in remaining if c["path"] not in used_files]
        if not pool:
            break
        _stage(f"judging candidates ({winners + 1} of {want})")
        winning, prob = _tournament(config, worker, question, pool, max(2, 4))
        if winners == 0:
            # Adapt how many candidates to show to the top answer's confidence
            # (but never fewer than 3).
            if prob >= CONFIDENT:
                want = 3
            elif prob >= FAIRLY_CONFIDENT:
                want = min(cap, 4)
            else:
                want = cap
        win_ids = {p["id"] for p in winning}
        used_files.update(p["path"] for p in winning)
        remaining = [c for c in remaining if c["id"] not in win_ids]
        # Expand each winning sentence to its neighbours (context by default).
        group: list[dict] = []
        for p in winning:
            for q in db.passages_around(conn, p["path"], p.get("ord") or 0, 1, 1):
                if q["id"] not in used_ids:
                    used_ids.add(q["id"])
                    group.append(q)
        group.sort(key=lambda q: (q["path"], q.get("ord") or 0))
        answers.extend(Answer(passage=q, probability=prob, rank=0) for q in group)
        winners += 1
    for i, a in enumerate(answers, start=1):
        a.rank = i
    return answers
