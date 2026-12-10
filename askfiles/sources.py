"""Primary-source discovery: official documentation and research papers.

The web search path prefers *direct* sources over secondary reporting:

* **Official documentation** -- vendor docs sites and doc gateways
  (docs.rs, MDN, DevDocs, readthedocs, Godot/Python/Linux docs, ...). We
  detect the subject of a question and search the matching official site
  first, falling back to a generic ``site:``-scoped web search.
* **Research papers** -- OpenAlex and arXiv APIs, which return the paper
  itself (title/abstract/DOI/PDF link), not an article about it.

Everything is local/offline except the one-time API calls, which are cached.
No API keys are required for the volumes askfiles uses.
"""
from __future__ import annotations

import json
import re
import time
import urllib.parse
import urllib.request
from pathlib import Path

_UA = "Mozilla/5.0 (X11; Linux x86_64) askfiles/0.1"


# subject -> (domain, search-URL template). The template uses {base} and {q};
# each platform has its own search shape (Sphinx "search.html?q=", MediaWiki
# "index.php?search=", pkg.go.dev, MDN, ...). Only sites whose search page is
# scrapeable without JS are listed. Verified reachable; the reranker decides
# whether the page actually answers.
_SPHINX = "{base}/search.html?q={q}&check_keywords=yes&area=default"
_MEDIAWIKI = "{base}/w/index.php?search={q}&title=Special%3ASearch&go=Go"

_DOCS: dict[str, tuple[str, str]] = {
    "godot": ("docs.godotengine.org/en/stable", _SPHINX),
    "python": ("docs.python.org/3", _SPHINX),
    "django": ("docs.djangoproject.com/en/stable", _SPHINX),
    "flask": ("flask.palletsprojects.com", _SPHINX),
    "nixos": ("wiki.nixos.org", _MEDIAWIKI),
    "nix": ("nix.dev", _SPHINX),
    "nixpkgs": ("nixos.org/manual/nixpkgs/stable", _SPHINX),
    "nix flake": ("nix.dev", _SPHINX),
    "linux": ("man.archlinux.org", "{base}/search?q={q}"),
    "systemd": ("man.archlinux.org", "{base}/search?q={q}"),
    "man": ("man.archlinux.org", "{base}/search?q={q}"),
    "arch": ("wiki.archlinux.org", _MEDIAWIKI),
    "rust": ("doc.rust-lang.org/std", "{base}/?search={q}"),
    "cargo": ("doc.rust-lang.org/cargo", _SPHINX),
    "golang": ("pkg.go.dev", "{base}/search?q={q}"),
    "go": ("pkg.go.dev", "{base}/search?q={q}"),
    "javascript": ("developer.mozilla.org", "{base}/en-US/search?q={q}"),
    "html": ("developer.mozilla.org", "{base}/en-US/search?q={q}"),
    "css": ("developer.mozilla.org", "{base}/en-US/search?q={q}"),
    "numpy": ("numpy.org/doc/stable", _SPHINX),
    "pandas": ("pandas.pydata.org/docs", _SPHINX),
    "pytorch": ("pytorch.org/docs/stable", _SPHINX),
    "typescript": ("typescriptlang.org/docs", _SPHINX),
    "sqlite": ("sqlite.org", _SPHINX),
    "bash": ("www.gnu.org/software/bash/manual", _SPHINX),
}

# Domains recognised as official documentation for the trust/scoring bonus.
_DOC_DOMAINS = (
    "docs.godotengine.org", "docs.python.org", "docs.djangoproject.com",
    "flask.palletsprojects.com", "wiki.nixos.org", "nix.dev",
    "nixos.org", "man.archlinux.org", "wiki.archlinux.org",
    "doc.rust-lang.org", "pkg.go.dev", "developer.mozilla.org",
    "numpy.org", "pandas.pydata.org", "pytorch.org", "typescriptlang.org",
    "sqlite.org", "www.gnu.org",
)

# Questions that are fundamentally about research / science, where a paper
# (primary source) is preferred over a news article or encyclopedia summary.
_RESEARCH = re.compile(
    r"\b(paper|study|studies|research|literature|evidence|meta-analysis|"
    r"systematic review|journal|peer[- ]reviewed|doi|preprint|"
    r"what does (the )?(science|research|literature) say|"
    r"is there (any )?evidence)\b", re.I)

# Questions that are "how do I ..." / syntax / tutorial -- documentation wins.
_DOCS_Q = re.compile(
    r"^\s*(how (do|can|would|should) i|how to|how do you|how does one|"
    r"what('s| is) the (syntax|command|api|code)|"
    r"(write|create|build|make|implement|install|configure|set ?up) (a|an|the|my)\b)",
    re.I)


def _host(url: str) -> str:
    return urllib.parse.urlparse(url).netloc.lower().replace("www.", "")


def doc_site(question: str) -> tuple[str, str] | None:
    """(domain, search-template) for the question's subject, if any."""
    words = set(re.findall(r"[a-z0-9.+#]+", question.lower()))
    best = None
    for key, entry in _DOCS.items():
        parts = key.split()
        if all(p in words or p in question.lower() for p in parts):
            if best is None or len(key) > len(best[0]):
                best = (key, entry)
    return best[1] if best else None


def wants_research(question: str) -> bool:
    return bool(_RESEARCH.search(question))


def wants_docs(question: str) -> bool:
    return bool(_DOCS_Q.search(question))


def openalex(question: str, n: int = 4, cache_get=None, cache_put=None) -> list[dict]:
    """Research papers from OpenAlex (title, abstract, DOI landing page)."""
    ck = f"openalex:{question}:{n}"
    if cache_get is not None:
        cached = cache_get(ck)
        if cached is not None:
            return cached
    params = urllib.parse.urlencode({
        "search": question, "per-page": n,
        "select": "id,title,doi,publication_year,primary_location,"
                  "abstract_inverted_index,cited_by_count",
    })
    url = "https://api.openalex.org/works?" + params
    req = urllib.request.Request(url, headers={"User-Agent": _UA})
    with urllib.request.urlopen(req, timeout=15) as r:
        data = json.loads(r.read().decode("utf-8", "ignore"))
    out: list[dict] = []
    for w in data.get("results", [])[:n]:
        title = w.get("title") or ""
        doi = (w.get("doi") or "").replace("https://doi.org/", "")
        link = (w.get("primary_location") or {}).get("landing_page_url") or doi
        if not link:
            continue
        abstract = _from_inverted(w.get("abstract_inverted_index"))
        out.append({
            "url": link if "://" in link else f"https://doi.org/{link}",
            "title": f"{title} ({w.get('publication_year', '')})".strip(),
            "snippet": abstract,
            "doi": doi,
            "citations": w.get("cited_by_count", 0),
        })
    if out and cache_put is not None:
        cache_put(ck, out)
    return out


def arxiv(question: str, n: int = 4, cache_get=None, cache_put=None) -> list[dict]:
    """Preprints from arXiv (title + abstract)."""
    ck = f"arxiv:{question}:{n}"
    if cache_get is not None:
        cached = cache_get(ck)
        if cached is not None:
            return cached
    params = urllib.parse.urlencode({
        "search_query": f'all:"{question}"', "start": 0, "max_results": n})
    url = "http://export.arxiv.org/api/query?" + params
    req = urllib.request.Request(url, headers={"User-Agent": _UA})
    with urllib.request.urlopen(req, timeout=15) as r:
        xml = r.read().decode("utf-8", "ignore")
    out: list[dict] = []
    for entry in re.findall(r"<entry>(.*?)</entry>", xml, re.S):
        def tag(name):
            m = re.search(rf"<{name}>(.*?)</{name}>", entry, re.S)
            return re.sub(r"\s+", " ", m.group(1)).strip() if m else ""
        title = tag("title")
        abstract = tag("summary")
        link = tag("id")
        if title and link:
            out.append({"url": link, "title": title, "snippet": abstract})
    if out and cache_put is not None:
        cache_put(ck, out)
    return out


def _from_inverted(idx: dict | None) -> str:
    """Rebuild OpenAlex's inverted abstract index into plain text."""
    if not idx:
        return ""
    positions: list[tuple[int, str]] = []
    for word, places in idx.items():
        for p in places:
            positions.append((p, word))
    positions.sort()
    return " ".join(w for _, w in positions)[:900]


def _strip_tags(html: str) -> str:
    html = re.sub(r"(?is)<(script|style)[^>]*>.*?</\1>", " ", html)
    return re.sub(r"\s+", " ", re.sub(r"(?s)<[^>]+>", " ", html)).strip()


def sphinx_search(question: str, site: tuple[str, str], n: int = 4,
                  cache_get=None, cache_put=None) -> list[dict]:
    """Search a Sphinx site via its ``searchindex.js`` (static and reliable).

    Sphinx docs (Godot, Python, nix.dev, Read the Docs, ...) publish a
    ``searchindex.js`` that maps every heading to a document. Matching the
    question's terms against those headings gives exactly the doc pages that
    cover the topic -- no web-search backend, no JS, and it works offline
    once the index is cached.
    """
    domain, _ = site
    ck = f"sphinxidx:{domain}"
    idx = cache_get(ck) if cache_get is not None else None
    if idx is None:
        base = domain if "://" in domain else f"https://{domain}"
        raw = None
        for suffix in ("/searchindex.js", "/searchindex.js"):
            try:
                req = urllib.request.Request(base.rstrip("/") + suffix,
                                             headers={"User-Agent": _UA})
                with urllib.request.urlopen(req, timeout=25) as r:
                    raw = r.read(20_000_000).decode("utf-8", "ignore")
                break
            except Exception:
                continue
        if not raw:
            return []
        m = re.search(r"Search\.setIndex\((\{.*\})\)\s*;?\s*$", raw, re.S)
        if not m:
            return []
        try:
            data = json.loads(m.group(1))
        except Exception:
            return []
        idx = {
            "docnames": data.get("docnames", []),
            "filenames": data.get("filenames", []),
            "alltitles": data.get("alltitles", {}),
        }
        if cache_put is not None:
            cache_put(ck, idx)
    terms = [t for t in re.findall(r"[a-z0-9]+", question.lower())
             if len(t) > 2 and t not in _STOP]
    # Match singular/plural loosely: "signals" should hit "signal".
    def stem(t: str) -> str:
        return t[:-1] if len(t) > 3 and t.endswith("s") else t
    stems = {stem(t) for t in terms}
    docnames = idx.get("docnames", [])
    filenames = idx.get("filenames", [])
    scored: dict[int, int] = {}
    nt = max(1, len(stems))
    for title, entries in idx.get("alltitles", {}).items():
        tl = title.lower()
        hits = sum(1 for s in stems if s in tl)
        if not hits:
            continue
        for doc_id, _anchor in entries:
            if not isinstance(doc_id, int) or doc_id >= len(docnames):
                continue
            name = docnames[doc_id].lower()
            # Reward coverage of the query terms and a page name that matches
            # the subject; a short, precise heading beats a long tangential one.
            cover = hits / nt
            bonus = 2.0 if any(s in name for s in stems) else 0.0
            sc = cover * 3.0 + bonus + (1.0 if hits == nt else 0.0) \
                 - len(title) / 200.0
            scored[doc_id] = max(scored.get(doc_id, -99.0), sc)
    base = domain if "://" in domain else f"https://{domain}"
    out: list[dict] = []
    for doc_id, _score in sorted(scored.items(), key=lambda kv: -kv[1])[:n]:
        stem_path = (filenames[doc_id] if doc_id < len(filenames)
                     else docnames[doc_id])
        stem_path = re.sub(r"\.(rst|txt|md)$", "", stem_path)
        url = base.rstrip("/") + "/" + stem_path + ".html"
        out.append({"url": url, "title": docnames[doc_id], "snippet": "",
                    "docs": True})
    return out


_STOP = set("the a an of in is are to and or for with on at by how what does "
            "do i you your my can use using".split())


def doc_search(question: str, site: tuple[str, str], n: int = 4,
               cache_get=None, cache_put=None) -> list[dict]:
    """Search an official documentation site directly (a primary source).

    ``site`` is (domain, template) from :func:`doc_site`. The template is
    filled with the base URL and the query, then the result links are scraped
    -- no web-search backend involved, so this works even when SearXNG is
    throttled.
    """
    domain, template = site
    # Sphinx sites publish a static search index: use it (reliable, offline
    # after one download) rather than the JS-rendered search page.
    if "search.html" in template:
        return sphinx_search(question, site, n, cache_get, cache_put)
    ck = f"docsearch:{domain}:{question}:{n}"
    if cache_get is not None:
        cached = cache_get(ck)
        if cached is not None:
            return cached
    base = f"https://{domain}"
    surl = template.format(base=base, q=urllib.parse.quote(question))
    try:
        req = urllib.request.Request(surl, headers={"User-Agent": _UA})
        with urllib.request.urlopen(req, timeout=12) as r:
            html = r.read(1_500_000).decode("utf-8", "ignore")
    except Exception:
        return []
    out: list[dict] = []
    seen: set[str] = set()

    def add(href: str, label: str) -> None:
        if href.startswith(("http", "//", "mailto:", "javascript:", "#")):
            return
        clean = href.split("#", 1)[0]
        url = urllib.parse.urljoin(base + "/", clean.lstrip("/"))
        if url in seen or not url.startswith(base):
            return
        label = _strip_tags(label)
        if not label or label.lower() in {"index", "next", "previous", ""}:
            label = clean.rstrip("/").rsplit("/", 1)[-1].replace(
                ".html", "").replace("_", " ")
        seen.add(url)
        out.append({"url": url, "title": label, "snippet": "", "docs": True})

    # MediaWiki: results are explicitly marked.
    mw = html.find("mw-search-result")
    if mw >= 0:
        for m in re.finditer(
                r'<a\b[^>]*href="([^"]+)"[^>]*title="([^"]*)"', html[mw:mw + 8000]):
            add(m.group(1), m.group(2))
            if len(out) >= n:
                break
    # Generic fallback: docs-looking links on the page.
    if not out:
        for m in re.finditer(r'<a\b[^>]*href="([^"]+)"[^>]*>(.*?)</a>', html, re.S):
            href = m.group(1)
            low = href.lower()
            if (low.endswith(".html") or "/wiki/" in low or "/docs/" in low
                    or "/pkg/" in low or "/reference/" in low
                    or "/tutorial" in low or "/man/" in low or "/api/" in low):
                add(href, m.group(2))
                if len(out) >= n:
                    break
    if out and cache_put is not None:
        cache_put(ck, out)
    return out

