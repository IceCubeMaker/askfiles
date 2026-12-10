"""Source context + bias/quality assessment.

Two halves, deliberately separated:

- **External facts** (`source_profile`): who publishes this, and how they lean.
  Pulled from Wikipedia *algorithmically* -- the infobox (`political_alignment`,
  `owner`, `type`, `founded`), the categories ("Centre-left newspapers", ...),
  and the "Perennial sources" reliability table -- then cached per domain.
- **Laya's graded judgment** (`assess`): a fixed rubric of typed questions run
  on the article *with that profile as context*, so Laya judges the specific
  piece knowing the outlet's known leaning.

Everything local except the Wikipedia lookups.
"""
from __future__ import annotations

import json
import re
import time
import urllib.parse
import urllib.request

from . import db
from .config import DATA_DIR, Config

_UA = "Mozilla/5.0 (X11; Linux x86_64) askfiles/0.1"
_WIKI = "https://en.wikipedia.org/w/api.php"
_PERENNIAL_CACHE = DATA_DIR / "perennial_sources.txt"

# A fixed rubric: Laya answers these per article. `choice` for framing, `score`
# for the graded balance, `noul` for yes/no flags.
RUBRIC = {
    "framing": {
        "type": "choice",
        "instructions": "Which best describes this text?",
        "criteria": {
            "Factual reporting": "reports facts and events",
            "Opinion/analysis": "argues a position or gives analysis",
            "Promotional": "promotes a product, person, or cause",
            "Unclear": "is unclear or mixed",
        },
    },
    "balance": {
        "type": "score",
        "instructions": "How balanced is this text across different viewpoints?",
        "criteria": ["very one-sided", "fairly one-sided", "mixed",
                     "fairly balanced", "very balanced"],
    },
    "sensational": {
        "type": "noul",
        "instructions": "This text uses sensational or emotionally loaded language",
    },
    "promotional": {
        "type": "noul",
        "instructions": "This text is promotional or sponsored content",
    },
    "cites": {
        "type": "noul",
        "instructions": "This text cites or links its sources",
    },
}

# Infobox fields worth pulling, and the keywords that make a category relevant.
_INFOBOX = ["political_alignment", "political alignment", "type", "owner",
            "founded", "format", "circulation", "editor"]
_CAT_KEYS = ("left", "right", "centr", "conserv", "liberal", "social", "national",
             "state", "propaganda", "satir", "newspaper", "newsmagazine", "journal",
             "fake", "alternative", "weekly", "daily", "magazine", "broadcaster")
_CAT_DENY = ("all articles", "articles", "cs1", "use ", "webarchive", "wikipedia",
             "pages", "short description", "commons")
_STATUSES = ("Deprecated", "Generally unreliable", "No consensus",
             "Generally reliable", "Considered reliable", "Biased or opinionated",
             "Blacklisted", "Questionable", "Reliable")


# --- Wikipedia (algorithmic) ---------------------------------------------
def _wiki_get(params: dict) -> dict:
    url = _WIKI + "?" + urllib.parse.urlencode(params)
    req = urllib.request.Request(url, headers={"User-Agent": _UA})
    with urllib.request.urlopen(req, timeout=15) as r:
        return json.loads(r.read().decode("utf-8", "ignore"))


def _clean(value: str) -> str:
    value = re.sub(r"(?s)<ref.*?(/>|</ref>)", "", value)
    value = re.sub(r"\[\[([^\]|]+)(\|[^\]]+)?\]\]", r"\1", value)
    value = re.sub(r"\{\{.*?\}\}", "", value, flags=re.S)
    value = re.sub(r"'''?", "", value)
    return re.sub(r"\s+", " ", value).strip(" .;|")


def _wiki_title(domain: str) -> tuple[str, str]:
    """(article title, lead extract) for the outlet, or ('', '')."""
    name = domain.split(".")[0]
    for term in (name, domain, f"{name} newspaper", f"{name} news"):
        try:
            hits = _wiki_get({"action": "query", "list": "search", "srsearch": term,
                              "srlimit": "1", "format": "json"}).get("query", {}).get("search", [])
        except Exception:
            hits = []
        if not hits:
            continue
        title = hits[0]["title"]
        try:
            pages = _wiki_get({"action": "query", "prop": "extracts", "exintro": "1",
                               "explaintext": "1", "redirects": "1", "titles": title,
                               "format": "json"}).get("query", {}).get("pages", {})
            lead = (next(iter(pages.values()), {}).get("extract") or "").strip()
        except Exception:
            lead = ""
        return title, lead
    return "", ""


def _infobox(title: str) -> dict:
    try:
        wt = _wiki_get({"action": "parse", "page": title, "prop": "wikitext",
                        "redirects": "1", "format": "json"}).get("parse", {}).get("wikitext", {}).get("*", "")
    except Exception:
        return {}
    if not wt:
        return {}
    m = re.search(r"\{\{\s*Infobox(.*?)\n\}\}", wt, re.S | re.I)
    block = m.group(1) if m else wt[:6000]
    out: dict = {}
    for field in _INFOBOX:
        mm = re.search(r"\|\s*" + re.escape(field) + r"\s*=\s*([^\n|]+)", block, re.I)
        if mm:
            val = _clean(mm.group(1))
            if val:
                out[field.replace(" ", "_")] = val[:120]
    # Leaning/ownership hide under several parameter names across templates.
    for pat in (r"political[_ ]?alignment", r"political[_ ]?leaning", r"political",
                r"ideolog\w*", r"leaning"):
        mm = re.search(r"\|\s*" + pat + r"\s*=\s*([^\n|]+)", block, re.I)
        if mm:
            val = _clean(mm.group(1))
            if val:
                out["political_alignment"] = val[:120]
                break
    return out


def _categories(title: str) -> list[str]:
    try:
        pages = _wiki_get({"action": "query", "prop": "categories", "titles": title,
                           "cllimit": "50", "format": "json"}).get("query", {}).get("pages", {})
        cats = [c["title"].replace("Category:", "")
                for c in next(iter(pages.values()), {}).get("categories", [])]
        return [c for c in cats
                if not any(c.lower().startswith(d) for d in _CAT_DENY)
                and any(k in c.lower() for k in _CAT_KEYS)][:8]
    except Exception:
        return []


def _perennial_table() -> str:
    if _PERENNIAL_CACHE.exists() and time.time() - _PERENNIAL_CACHE.stat().st_mtime < 7 * 86400:
        return _PERENNIAL_CACHE.read_text(encoding="utf-8", errors="ignore")
    try:
        wt = _wiki_get({"action": "parse", "page": "Wikipedia:Reliable sources/Perennial sources",
                        "prop": "wikitext", "redirects": "1",
                        "format": "json"}).get("parse", {}).get("wikitext", {}).get("*", "")
        if wt:
            _PERENNIAL_CACHE.write_text(wt, encoding="utf-8")
        return wt
    except Exception:
        return ""


def _perennial(outlet: str) -> str:
    """Best-effort reliability status from the Perennial sources table."""
    wt = _perennial_table()
    if not wt or not outlet:
        return ""
    for m in re.finditer(re.escape(outlet), wt):
        window = wt[max(0, m.start() - 400):m.start() + 800]
        for status in _STATUSES:
            if status.lower() in window.lower():
                return status
        return "listed"
    return ""


def _context(facts: dict) -> str:
    parts = [f"Source: {facts['outlet']}"]
    for key, label in (("political_alignment", "political alignment"), ("type", "type"),
                       ("owner", "owner"), ("founded", "founded")):
        if facts.get(key):
            parts.append(f"{label}: {facts[key]}")
    if facts.get("reliability"):
        parts.append(f"Wikipedia reliability: {facts['reliability']}")
    if facts.get("categories"):
        parts.append("categories: " + ", ".join(facts["categories"][:6]))
    return ". ".join(parts) + "."


def source_profile(config: Config, conn, url: str) -> dict | None:
    """Structured, cached profile for the outlet publishing ``url``."""
    if "://" not in url:
        url = "http://" + url
    d = urllib.parse.urlparse(url).netloc.lower()
    domain = d[4:] if d.startswith("www.") else d
    if not domain:
        return None
    cached = db.source_get(conn, domain)
    if cached:
        return {"domain": domain, **cached}

    title, lead = _wiki_title(domain)
    facts = {"outlet": title or domain}
    facts.update(_infobox(title) if title else {})
    facts["categories"] = _categories(title) if title else []
    facts["reliability"] = _perennial(title) if title else ""
    if lead and not facts.get("political_alignment"):
        facts["lead"] = lead.split(". ")[0]
    context = _context(facts)
    db.source_put(conn, domain, facts["outlet"], context, time.time())
    conn.commit()
    return {"domain": domain, "outlet": facts["outlet"], "summary": context}


# --- Laya judgment --------------------------------------------------------
def assess(worker, text: str, profile: dict | None = None) -> dict:
    """Run the rubric on ``text``, with the source profile as Laya's context."""
    state = ""
    if profile and profile.get("summary"):
        state = f"{profile['summary']}\n\n"
    state += text[:1800]
    return worker.predict(state, RUBRIC)


def format_flags(a: dict) -> str:
    parts: list[str] = []
    fr = a.get("framing", {})
    if fr.get("choice"):
        parts.append(str(fr["choice"]).lower())
    ba = a.get("balance", {})
    if "score" in ba:
        crit = RUBRIC["balance"]["criteria"]
        i = max(0, min(len(crit) - 1, int(round(float(ba["score"])))))
        parts.append(f"balance: {crit[i]}")
    for key, label in (("sensational", "sensational language"),
                       ("promotional", "promotional")):
        v = a.get(key, {})
        if "noul" in v and float(v["noul"]) >= 0.5:
            parts.append(label)
    v = a.get("cites", {})
    if "noul" in v and float(v["noul"]) < 0.5:
        parts.append("doesn't cite sources")
    return " \u00b7 ".join(parts)
