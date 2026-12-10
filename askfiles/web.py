"""Web-article search: SearXNG discovery + article extraction + the same Laya
judgment funnel askfiles uses for local files.

SearXNG returns candidate URLs; each article's text is extracted (trafilatura),
chunked into sentences, embedded with Laya's encoder and cached by URL (so a
repeat query skips the fetch), then the same choice tournament picks the
sentences that answer the question. Laya stays local; only discovery and fetch
touch the network.
"""
from __future__ import annotations

import json
import re
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from . import db
from .config import DATA_DIR, Config
from .retrieve import query_terms
from .sources import (doc_search, doc_site as docs_site, openalex, arxiv,
                      wants_docs, wants_research)
from .trust import domain_trust
from .worker import LayaWorker

_UA = "Mozilla/5.0 (X11; Linux x86_64) askfiles/0.1"

# A tiny on-disk cache for discovery results (SearXNG + Wikipedia). Free
# search backends throttle hard when hit repeatedly, and repeat/related
# queries are common, so cache by (source, query, n) for a few hours.
_CACHE_PATH = DATA_DIR / "web_cache.json"
_CACHE_TTL = 6 * 3600


def _cache_get(key: str):
    try:
        data = json.loads(_CACHE_PATH.read_text(encoding="utf-8"))
        ent = data.get(key)
        if ent and time.time() - ent[0] < _CACHE_TTL:
            return ent[1]
    except Exception:
        pass
    return None


def _cache_put(key: str, value) -> None:
    try:
        try:
            data = json.loads(_CACHE_PATH.read_text(encoding="utf-8"))
        except Exception:
            data = {}
        now = time.time()
        data = {k: v for k, v in data.items() if now - v[0] < _CACHE_TTL}
        data[key] = [now, value]
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        _CACHE_PATH.write_text(json.dumps(data), encoding="utf-8")
    except Exception:
        pass

# Cap sentences per article (the answer is usually early; this also keeps the
# embedding + ranking fast on big pages).
_MAX_PER_ARTICLE = 150
# Reference/citation/boilerplate that litters extracted pages (esp. Wikipedia).
_JUNK = re.compile(
    r"archived from the original|retrieved on|\bISBN\b|\bdoi:|\bOCLC\b|"
    r"^\s*[-^•]\s|\u2191|\(\s*PDF\s*\)|wayback|click here|sign in|subscribe|"
    r"cookie|privacy policy|terms of (use|service)|tap to unmute|"
    r"browser can't play|enable javascript|learn more", re.I)


def _norm(s: str) -> str:
    return re.sub(r"\W+", " ", s.lower()).strip()


def _is_echo(text: str, question: str) -> bool:
    """A candidate that is just the question restated adds nothing."""
    t, q = _norm(text), _norm(question)
    if not t or t.endswith("?") or text.strip().endswith("?"):
        return True
    return bool(q) and (q in t or t in q)


def _is_junk(t: str) -> bool:
    t = t.strip()
    if len(t) < 20:
        return True
    if _JUNK.search(t):
        return True
    if "|" in t or "{{" in t:            # table / infobox / template fragments
        return True
    if t[:1] in "\"'\u201c\u2018":        # a quoted title, not a statement
        return True
    if t.count('"') >= 2 and len(t) < 80:
        return True
    return False


# Question type -> what an answer looks like, so we can prefer it.
_WHEN = re.compile(r"^\s*(when|in what (year|date)|what (year|date))", re.I)
_WHO = re.compile(r"^\s*(who|whose)", re.I)
_WHERE = re.compile(r"^\s*(where|in (which|what) (country|city|place|region))", re.I)
_HOWMANY = re.compile(r"^\s*how (many|much|old|tall|long|far|big|fast|deep)", re.I)
# How do I do X -- best answered by documentation / Stack Overflow, not
# encyclopedias. Includes code/programming and how-to phrasing.
_PROCEDURAL = re.compile(
    r"^\s*(?:"
    r"how (?:do|can|would|should) i|how to|how do you|how does one|"
    r"steps to|guide to|tutorial|"
    r"what\b(?=.*\b(?:syntax|command|api|code)\b)|"
    r"(?:write|create|build|make|implement|install|configure|set ?up) (?:a|an|the|my)\b"
    r")", re.I)
_COMPLEX = re.compile(
    r"^\s*(why|how (do|does|did|can|could|would|is|are|was|were)|explain|describe|"
    r"what (are|were|is the (cause|causes|effect|effects|reason|reasons|diff|"
    r"difference|types|kinds|benefits|advantages|purpose|process|role|impact))|"
    r"what (causes|leads to|makes|happens)|"
    r"compare|list|summari[sz]e|what happens|tell me about)", re.I)
_YEAR = re.compile(r"\b(1[0-9]{3}|20[0-9]{2})\b")
_NAME = re.compile(r"\b[A-Z][a-z]{2,}(?:\s+[A-Z][a-z]{2,})+\b")
_NUM = re.compile(r"\b\d[\d,.]*\b")
# Free engines sometimes serve adult/spam/malware results; drop them outright.
_BLOCKED = ("xvideos", "pornhub", "xnxx", "xhamster", "redtube", "youporn",
            "chaturbate", "onlyfans", "porn", "xxx", "hentai")
_SPAM_HOST = re.compile(r"casino|betting|loan|essay|homework|curse|talisman|"
                        r"spellcaster|ritual|lottery", re.I)
_FOREIGN = re.compile(r"[æøåÆØÅäöüÄÖÜßéèêëñçÇÐÞðþ]", re.U)


def _foreignish(text: str) -> bool:
    """Crude non-English detector for the user's English queries."""
    return len(_FOREIGN.findall(text)) >= 3


def _qtype(question: str) -> str:
    if _PROCEDURAL.search(question):
        return "procedural"
    if _COMPLEX.search(question):
        return "complex"
    if _WHEN.search(question):
        return "when"
    if _WHO.search(question):
        return "who"
    if _WHERE.search(question):
        return "where"
    if _HOWMANY.search(question):
        return "howmany"
    return "simple"


def _paragraphs(text: str, max_chars: int = 700, limit: int = 40) -> list[str]:
    """Split an article into paragraph-sized passages (good for 'why/how').

    Extracted docs/main-content arrives with newlines collapsed to single
    spaces, so when there are no blank-line breaks we regroup sentences into
    ~``max_chars`` windows instead of emitting fragments.
    """
    from .chunk import split_sentences

    blocks = [b for b in re.split(r"\n+", text)]
    if len(blocks) <= 3:                       # no real paragraph structure
        blocks = []
        buf = ""
        for _s, _e, sent in split_sentences(text):
            sent = sent.strip()
            if not sent:
                continue
            if buf and len(buf) + len(sent) + 1 > max_chars:
                blocks.append(buf)
                buf = ""
            buf = f"{buf} {sent}".strip()
        if buf:
            blocks.append(buf)
    out: list[str] = []
    for para in blocks:
        para = re.sub(r"\s+", " ", para).strip()
        if len(para) < 40 or _is_junk(para):
            continue
        # Nav/sidebar fragments extracted as one line ("X - Minimum",
        # "Y - Recommended", bare menu labels) add nothing; skip them.
        if len(para) < 80 and not re.search(r"[.!?]", para):
            continue
        if len(para) > max_chars:
            buf = ""
            for _s, _e, sent in split_sentences(para):
                if buf and len(buf) + len(sent) + 1 > max_chars:
                    out.append(buf.strip())
                    buf = ""
                buf += " " + sent
            if buf.strip():
                out.append(buf.strip())
        else:
            out.append(para)
        if len(out) >= limit:
            break
    return out


def _host(url: str) -> str:
    return urllib.parse.urlparse(url).netloc.lower().replace("www.", "")


def research_papers(question: str, n: int, cache_get, cache_put) -> list[dict]:
    """Papers from OpenAlex, falling back to arXiv."""
    try:
        out = openalex(question, n, cache_get, cache_put)
    except Exception:
        out = []
    if not out:
        try:
            out = arxiv(question, n, cache_get, cache_put)
        except Exception:
            out = []
    return out


def searxng(config: Config, question: str, n: int) -> list[dict]:
    """Candidate articles from the local SearXNG instance (JSON API).

    Pass the question as natural language: real search engines rank
    "what causes the seasons" far better than a bag of keywords (keyword
    stripping turns it into "seasons" and surfaces travel spam).
    """
    q = question.strip()
    ck = f"searxng:{q}:{n}"
    cached = _cache_get(ck)
    if cached is not None:
        return cached
    url = config.searxng_url.rstrip("/") + "/search?" + urllib.parse.urlencode(
        {"q": q, "format": "json", "language": "en", "safesearch": "2"})
    req = urllib.request.Request(url, headers={"User-Agent": _UA})
    with urllib.request.urlopen(req, timeout=20) as r:
        data = json.loads(r.read().decode("utf-8", "ignore"))
    out: list[dict] = []
    for res in data.get("results", []):
        u = res.get("url")
        if not u:
            continue
        host = _host(u)
        if any(b in host for b in _BLOCKED) or _SPAM_HOST.search(host):
            continue
        title = (res.get("title") or "").strip()
        snippet = (res.get("content") or "").strip()
        out.append({"url": u, "title": title, "snippet": snippet})
        if len(out) >= n:
            break
    if out:
        _cache_put(ck, out)   # don't cache empty (rate-limit) answers
    return out


def _wiki_queries(question: str) -> list[str]:
    """Search phrasings to try, in order, against Wikipedia's search API.

    Natural-language questions ("what causes the seasons") rank poorly in
    Wikipedia search (it returns "Daytime" for that one). Trying a few
    reformulations -- the head noun phrase, the key terms -- surfaces the
    right article, and the local reranker picks the winner.
    """
    qs: list[str] = []
    head = re.sub(
        r"^\s*(why|how|what|when|where|who|which|does|do|did|is|are|was|were|"
        r"can|could|would|should)\b\s*", "", question, flags=re.I).strip(" ?.")
    head = re.sub(r"^(are|is|do|does|did|the|a|an)\b\s*", "", head, flags=re.I)
    head = re.sub(r"^(causes?|cause) of\b\s*", "", head, flags=re.I).strip()
    if head and head != question:
        qs.append(head)
    terms = query_terms(question)
    if terms:
        qs.append(" ".join(terms))
    # A subject + question-word phrase ("largest planet") often matches the
    # exact article ("Jupiter") when the full question does not.
    key = " ".join(query_terms(head)) if head else ""
    if key and key not in qs:
        qs.append(key)
    qs.append(question)
    out: list[str] = []
    for q in qs:
        if q and q not in out:
            out.append(q)
    return out


def _wiki_search(q: str, limit: int, mode: str = "text") -> list[str]:
    params = {"action": "query", "list": "search", "srsearch": q,
              "format": "json", "srlimit": limit, "srprop": ""}
    if mode == "morelike":
        params["srsearch"] = f"morelike:{q}"
    api = "https://en.wikipedia.org/w/api.php?" + urllib.parse.urlencode(params)
    req = urllib.request.Request(api, headers={"User-Agent": _UA})
    with urllib.request.urlopen(req, timeout=8) as r:
        data = json.loads(r.read().decode("utf-8", "ignore"))
    return [h["title"] for h in data.get("query", {}).get("search", [])]


def _wiki_summaries(question: str, n: int = 3,
                    deep: bool = False) -> list[dict]:
    """Lead paragraphs of the best-matching Wikipedia articles.

    Extraction is hit-or-miss for explanatory questions (and ambiguous terms
    can land on a wrong page), but Wikipedia's lead paragraph is a reliable
    answer source, so put a few in the running and let ranking decide. Searches
    several formulations (see ``_wiki_queries``); they surface different
    articles. ``deep`` pulls a wider set of leads (used for explanatory
    questions, where the right article is often not Wikipedia's first hit).
    """
    titles: list[str] = []
    pos: dict[str, int] = {}
    # The question's head noun ("seasons", "planet") is the article we want;
    # Wikipedia's own ranking often prefers an incidental match ("Daytime").
    queries = _wiki_queries(question)
    focus = set(query_terms(question))
    if len(queries) > 1:
        focus |= set(query_terms(queries[0]))
    for qi, q in enumerate(queries):
        found_any = False
        for mi, mode in enumerate(("text", "morelike")):
            ck = f"wiki-search:{mode}:{q}:{n}"
            found = _cache_get(ck)
            if found is None:
                try:
                    found = _wiki_search(q, n, mode)
                    _cache_put(ck, found)
                except Exception:
                    found = []
            for rank, t in enumerate(found):
                key = t.lower()
                if key.startswith("list of"):
                    continue
                found_any = True
                # Rough prior only (rank within a formulation); the local
                # reranker makes the real decision, so keep it weak.
                sc = rank + 5 * qi + 10 * mi
                # A title that names the thing the question is about is
                # almost always the right article; demote titles that don't.
                if focus and not (focus & set(query_terms(t))):
                    sc += 8
                pos[key] = min(pos.get(key, 10_000), sc)
                if t not in titles:
                    titles.append(t)
        if not found_any:
            continue
    titles.sort(key=lambda t: pos[t.lower()])
    # Fetch the top leads eagerly; explanatory questions pull a wider set
    # (their answer is often not Wikipedia's first hit, e.g. "Season" for
    # "what causes the seasons"). Extra fetches are cheap once cached.
    limit = (n + 6) if deep else n
    out: list[dict] = []
    for t in titles[:n + 8]:
        if len(out) >= limit:
            break
        surl = ("https://en.wikipedia.org/api/rest_v1/page/summary/"
                + urllib.parse.quote(t.replace(" ", "_")))
        ck = f"wiki-summary:{t}"
        d = _cache_get(ck)
        if d is None:
            try:
                req = urllib.request.Request(surl, headers={"User-Agent": _UA})
                with urllib.request.urlopen(req, timeout=8) as r:
                    d = json.loads(r.read().decode("utf-8", "ignore"))
                _cache_put(ck, d)
            except Exception:
                continue
        try:
            extract = (d.get("extract") or "").strip()
            page = (d.get("content_urls", {}).get("desktop", {}).get("page")
                    or surl)
            if len(extract) >= 60:
                out.append({"url": page, "title": d.get("title", t),
                            "extract": extract})
        except Exception:
            continue
    return out


def _strip_html(html: str) -> str:
    html = re.sub(r"(?is)<(script|style|noscript|template)[^>]*>.*?</\1>", " ", html)
    text = re.sub(r"(?s)<[^>]+>", " ", html)
    text = re.sub(r"&[a-zA-Z#0-9]+;", " ", text)
    return re.sub(r"[ \t\r\f\v]+", " ", text).strip()


def _main_content(html: str) -> str | None:
    """Pull the main content block out of a docs page.

    Sphinx/Read-the-Docs pages (Godot, Python, Read the Docs, ...) carry a
    huge navigation sidebar before the body, which swamps boilerplate-removal
    extractors and leaves only menu labels. The real content sits in a
    ``role="main"`` / ``rst-content`` / ``<main>`` container, so prefer that.
    """
    for marker in ('<div role="main"', 'class="rst-content"', "<main",
                   'class="md-content"', '<article', 'id="content"',
                   'class="document"'):
        i = html.find(marker)
        if i < 0:
            continue
        tail = html[i:]
        # Cut at the footer/sidebar that follows the body.
        for end in ("<footer", 'class="rst-footer', "<!--/main",
                    'class="md-footer', "</main>"):
            j = tail.find(end)
            if j > 200:
                tail = tail[:j]
                break
        text = _strip_html(tail)
        if len(text) >= 400:
            return text
    return None


def fetch_text(url: str) -> str | None:
    """Download an article and extract its main text."""
    req = urllib.request.Request(url, headers={"User-Agent": _UA})
    with urllib.request.urlopen(req, timeout=12) as r:
        raw = r.read(1_500_000)
    html = raw.decode("utf-8", "ignore")
    # 1) Docs main-content container (avoids the sidebar-soup problem).
    main = _main_content(html)
    if main and len(main) >= 400:
        return main
    # 2) General article extraction.
    try:
        import trafilatura

        text = trafilatura.extract(html, url=url, include_comments=False,
                                   include_tables=True)
    except Exception:
        text = None
    return text or _strip_html(html)


def _safe_fetch(url: str) -> str | None:
    try:
        return fetch_text(url)
    except Exception:
        return None


def _load_passages(conn, url: str, rank: int = 0) -> list[dict]:
    rows = conn.execute(
        "SELECT id, text, ord, context FROM passages WHERE path = ? ORDER BY ord",
        (url,)).fetchall()
    ids = [r[0] for r in rows]
    vecs = db.vectors_for(conn, ids)
    out: list[dict] = []
    for pid, text, ordn, ctx in rows:
        v = vecs.get(pid)
        if v is None or _is_junk(text):
            continue
        out.append({"id": pid, "path": url, "text": text, "ord": ordn,
                    "context": ctx or "", "line": None, "page": None, "vec": v,
                    "rank": rank})
        if len(out) >= _MAX_PER_ARTICLE:
            break
    return out


def _ingest(conn, config: Config, worker: LayaWorker, url: str, title: str,
            text: str, rank: int = 0) -> list[dict]:
    # Paragraph-sized passages: a whole paragraph answers "why/how" questions
    # far better than a lone sentence.
    passages = [
        {"ord": i, "start": 0, "end": len(para), "line": None, "page": None,
         "source": "web", "context": title,
         "embed": f"{title}\n{para}" if title else para, "text": para}
        for i, para in enumerate(_paragraphs(text))
    ]
    if passages:
        vectors, _ = worker.embed([p["embed"] for p in passages])
        db.clear_passages(conn, url)
        db.add_passages(conn, url, passages, vectors)
    db.upsert_file(conn, url, 0.0, len(text), "", time.time())
    conn.commit()
    return _load_passages(conn, url, rank)


def web_answer(config: Config, conn, worker: LayaWorker, question: str,
               n_results: int | None = None, top_n: int | None = None,
               feedback: list[str] | None = None,
               exclude_paths: set[str] | None = None,
               fetch: int | None = None) -> list[dict]:
    """Fetch candidate articles and return the sentences that answer.

    ``fetch`` overrides ``config.web_fetch``: 0 ranks SearchXNG snippets only
    (fast, ~1s); >0 also fetches that many articles (deep, slower).
    """
    top_n = top_n or config.results
    qtype = _qtype(question)
    n_fetch = config.web_fetch if fetch is None else fetch
    if fetch is None and qtype == "complex":
        n_fetch = max(n_fetch, 2)   # explanations need whole paragraphs
    query = question
    if feedback:   # bias the web query toward what pinned answers are about
        query = question + " " + " ".join(query_terms(" ".join(feedback)))
    # Primary-source discovery, in parallel with the general web search:
    #  - research questions -> OpenAlex/arXiv (the paper itself)
    #  - how-to/syntax questions with a known subject -> official docs site
    doc_site_entry = docs_site(question)
    doc_domain = doc_site_entry[0] if doc_site_entry else ""
    research = wants_research(question)

    with ThreadPoolExecutor(max_workers=4) as pool:
        fut_results = pool.submit(searxng, config, query,
                                  n_results or config.web_results)
        fut_wiki = pool.submit(_wiki_summaries, question, 3,
                               qtype == "complex" or research)
        fut_research = (pool.submit(research_papers, question, 4,
                                    _cache_get, _cache_put)
                        if research else None)
        # Official docs: query the site's own search directly (reliable and
        # primary), not through the throttled general web search.
        fut_docs = (pool.submit(doc_search, question, doc_site_entry, 5,
                                _cache_get, _cache_put)
                    if doc_site_entry else None)
        try:
            results = fut_results.result()
        except Exception:
            results = []
        try:
            wiki = fut_wiki.result()
        except Exception:
            wiki = []
        try:
            papers = fut_research.result() if fut_research else []
        except Exception:
            papers = []
        try:
            docs = fut_docs.result() if fut_docs else []
        except Exception:
            docs = []
    if len(results) < 2:   # natural language can return little; try keywords
        alt = " ".join(query_terms(question))
        if alt and alt != query:
            try:
                seen = {r["url"] for r in results}
                results += [r for r in searxng(config, alt, n_results
                                               or config.web_results)
                            if r["url"] not in seen]
            except Exception:
                pass

    candidates: list[dict] = []
    snippets: list[dict] = []
    jobs: list[tuple[str, str]] = []
    # A Wikipedia lead paragraph is a strong candidate for factual/explanatory
    # questions. Wikipedia's own ordering is unreliable, so include them all
    # (they are cheap/cached) and let the local reranker arbitrate.
    for i, w in enumerate(wiki):
        snippets.append({
            "id": -(1000 + i), "path": w["url"], "text": w["extract"],
            "ord": None, "context": f"Wikipedia \u2014 {w['title']}",
            "line": None, "page": None, "rank": len(results), "wiki": True,
        })
    # Research papers (primary sources): abstract text + a DOI/landing link.
    for i, p in enumerate(papers):
        if not p.get("snippet"):
            continue
        snippets.append({
            "id": -(3000 + i), "path": p["url"], "text": p["snippet"],
            "ord": None, "context": f"Paper \u2014 {p['title']}", "line": None,
            "page": None, "rank": 0, "paper": True,
        })
    for i, r in enumerate(results):
        url = r["url"]
        if exclude_paths and url in exclude_paths:
            continue
        # The search-result snippet often contains the answer outright.
        if r.get("snippet"):
            snippets.append({
                "id": -(i + 1), "path": url, "text": r["snippet"], "ord": -1,
                "context": f"{_host(url)} \u2014 search result", "line": None,
                "page": None, "rank": i,
            })
        if conn.execute("SELECT 1 FROM files WHERE path = ? LIMIT 1", (url,)).fetchone():
            candidates.extend(_load_passages(conn, url, i))
        elif len(jobs) < n_fetch:
            jobs.append((url, r["title"], i))

    # Official-documentation results: fetch the top pages so their verbatim
    # text can compete (a title alone scores poorly). These are primary
    # sources for how-to/syntax questions, so they get priority fetch slots.
    doc_jobs: list[tuple[str, str, int]] = []
    for i, d in enumerate(docs[:3]):
        url = d["url"]
        if conn.execute("SELECT 1 FROM files WHERE path = ? LIMIT 1", (url,)).fetchone():
            candidates.extend(_load_passages(conn, url, 0))
        else:
            doc_jobs.append((url, d.get("title", ""), 0))
    # Fetch the chosen articles concurrently (the slow part), then embed them
    # one at a time on this thread (the worker is single-model).
    for url, title, rank in doc_jobs:
        if len(jobs) < n_fetch + 3:   # docs get extra slots beyond web fetches
            jobs.append((url, title, rank))
    if jobs:
        with ThreadPoolExecutor(max_workers=min(4, len(jobs))) as pool:
            texts = list(pool.map(lambda j: _safe_fetch(j[0]), jobs))
        for (url, title, rank), text in zip(jobs, texts):
            if text and len(text) >= 200:
                try:
                    candidates.extend(_ingest(conn, config, worker, url, title, text, rank))
                except Exception:
                    pass
    if not candidates and not snippets:
        return []
    candidates = [c for c in candidates if not _is_echo(c["text"], question)]

    # Embed the snippets too, so they compete with article sentences.
    if snippets:
        try:
            vecs, _ = worker.embed([s["text"] for s in snippets])
            for s, v in zip(snippets, vecs):
                s["vec"] = v
            candidates.extend(snippets)
        except Exception:
            pass
    if not candidates:
        return []

    terms = set(query_terms(question)) | set(re.findall(r"\d+", question))
    qvecs, _ = worker.embed([question])
    q = np.asarray(qvecs[0], dtype=np.float32)
    qn = float(np.linalg.norm(q)) or 1.0
    nranks = max(1, len(results))
    for c in candidates:
        cos = 0.0
        v = c.get("vec")
        if v is not None:
            va = np.asarray(v, dtype=np.float32)
            vn = float(np.linalg.norm(va)) or 1.0
            cos = float(np.dot(q, va) / (qn * vn))
        toks = set(query_terms(c["text"]))
        overlap = len(terms & toks) / max(1, len(terms))
        # Semantic + lexical, plus a prior from the SearXNG result order (its
        # top hits are usually the right sources), the article lead, and
        # snippets (which often *are* the answer).
        score = 0.4 * cos + 0.35 * overlap
        score += 0.15 * max(0.0, 1.0 - c.get("rank", 0) / nranks)
        if c.get("ord") is not None and 0 <= c["ord"] < 3:
            score += 0.15   # an article's lead sentences are where answers live
        if c.get("wiki"):
            score += 0.10   # a reliable lead paragraph, but not an automatic win
        elif c["id"] < 0:
            score += 0.05
        # Prefer the kind of answer the question is asking for.
        text = c["text"]
        if qtype == "when" and _YEAR.search(text):
            score += 0.25
        elif qtype == "who" and _NAME.search(text):
            score += 0.20
        elif qtype == "where" and _NAME.search(text):
            score += 0.12
        elif qtype == "howmany" and _NUM.search(text):
            score += 0.18
        # Source trust: push authoritative sources up, UGC/unreliable down.
        # A small modifier only -- relevance must still dominate (a trusted
        # page that doesn't answer must lose).
        score += 0.10 * (domain_trust(c["path"]) - 0.5)
        if _foreignish(text):
            score -= 0.25   # a non-English page rarely answers an English query
        if qtype == "complex" and len(text) > 180:
            score += 0.12   # a paragraph explains better than a fragment
        if qtype == "procedural":
            # Mark (don't score) docs here: the post-rerank blend applies the
            # bonus only in proportion to relevance, so an official page that
            # does not actually answer cannot win.
            if (doc_domain and doc_domain in _host(c["path"])) or c.get("docs"):
                c["is_docs"] = True
            if c.get("stack"):
                score += 0.20   # a voted-on answer is the source we want
            if "wikipedia.org" in _host(c["path"]) or "britannica.com" in _host(c["path"]):
                score -= 0.20   # a summary is not a how-to
            if re.search(r"\b(def|function|=>|\{\s*$|;\s*$)\b|code|syntax", text, re.I):
                score += 0.08   # contains actual code / instructions
        if c.get("paper"):
            score += 0.15   # a primary source beats an article about it
        c["rrf"] = score
    candidates.sort(key=lambda c: c["rrf"], reverse=True)

    # A local cross-encoder (score-only) reorders the shortlist. It never
    # writes text, so answers stay verbatim from the source.
    if config.rerank and candidates:
        shortlist = candidates[:30]
        try:
            scores = worker.rerank(question, [c["text"] for c in shortlist])
        except Exception:
            scores = []
        if scores and len(scores) == len(shortlist):
            lo, hi = min(scores), max(scores)
            span = (hi - lo) or 1.0
            for c, s in zip(shortlist, scores):
                rel = (s - lo) / span          # 0..1 relevance from the reranker
                bonus = 0.0
                if c.get("is_docs"):
                    bonus += 0.20 * rel        # official docs, if relevant
                if c.get("paper"):
                    bonus += 0.12 * rel        # primary source, if relevant
                # Trust is scaled by relevance, so an authoritative-but-
                # irrelevant page gains nothing: among *relevant* results, the
                # more trustworthy source wins.
                c["rrf"] = (0.7 * rel + 0.2 * c["rrf"] + bonus
                            + 0.10 * (domain_trust(c["path"]) - 0.5) * rel)
            candidates.sort(key=lambda c: c["rrf"], reverse=True)

    want = max(3, top_n)   # always at least 3 candidate answers
    return [{"id": c["id"], "path": c["path"], "title": c.get("context", ""),
             "text": c["text"], "prob": round(float(c["rrf"]), 3),
             "trust": round(domain_trust(c["path"]), 2)}
            for c in candidates[:want]]
