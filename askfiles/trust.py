"""Source-trust scoring for web results.

Method evaluation (why this design, and each method's bias)
-----------------------------------------------------------
No source-reputation dataset is neutral ground truth; they all encode choices.
We surveyed the common ones:

* **Wikipedia Perennial Sources (WP:RSP)** -- community-maintained, openly
  licensed, and transparent (every rating links to the discussion). Strong and
  free, but reflects English-Wikipedia editor consensus: Western/English-skewed,
  not comprehensive, and "consensus can change".
* **Media Bias/Fact Check (MBFC)** -- the largest dataset (~11k sources), but a
  2026 arXiv study ("Stop using Media Bias/Fact Check in research") shows its
  methodology is effectively one person's opinions and does not meet research
  rigor. Earlier studies found it agrees with NewsGuard/BuzzFeed, so it is
  useful but must not be treated as fact.
* **Ad Fontes Media** -- rated "generally unreliable" by WP:RSP (self-published,
  questioned methodology). Avoided here.
* **AllSides** -- WP:RSP: no consensus; its ratings are partly user surveys.
* **NewsGuard** -- generally respected but commercial/paywalled, so unusable
  offline.
* **Google E-E-A-T** -- a framework, not a queryable signal (HTTPS, authorship,
  transparency, backlinks). We can only approximate its surface cues.

Because every list is biased, we do NOT hard-filter on any of them. We combine
(a) a small, auditable tier list (see below) seeded from the categories above,
with (b) structural rules (TLD / academic / UGC patterns). Trust is applied as
a *ranking modifier*, never as a substitute for relevance: a trustworthy page
that does not answer the question must still lose. Everything is computed
locally at query time; nothing is fetched.

Bias caveat: the tier list below is a judgement call. It deliberately favours
primary/academic/government sources, treats established news as high but not
perfect, and demotes user-generated and known-unreliable outlets. It is
intentionally small and readable so it can be audited and edited.
"""
from __future__ import annotations

import urllib.parse

NEUTRAL = 0.5

# Higher = more trustworthy. Order of insertion does not matter (we match the
# most specific suffix that appears).
_TIERS: dict[str, float] = {}


def _add(score: float, *domains: str) -> None:
    for d in domains:
        _TIERS[d] = score


# Primary / reference / peer-reviewed / official scientific bodies.
_add(1.0,
     "wikipedia.org", "britannica.com", "doi.org", "arxiv.org", "biorxiv.org",
     "pubmed.ncbi.nlm.nih.gov", "ncbi.nlm.nih.gov", "europepmc.org",
     "nature.com", "science.org", "sciencedirect.com", "springer.com",
     "link.springer.com", "onlinelibrary.wiley.com", "jstor.org", "plos.org",
     "frontiersin.org", "cambridge.org", "oup.com", "ieee.org", "acm.org",
     "who.int", "un.org", "europa.eu", "oecd.org", "nasa.gov", "noaa.gov",
     "cdc.gov", "nih.gov", "nsf.gov", "cern.ch", "esa.int", "jpl.nasa.gov")

# Established, high-quality news, science media, and public institutions.
_add(0.85,
     "reuters.com", "apnews.com", "bbc.com", "bbc.co.uk", "npr.org", "pbs.org",
     "cnn.com", "nytimes.com", "washingtonpost.com", "theguardian.com",
     "aljazeera.com", "bloomberg.com", "economist.com", "ft.com", "wsj.com",
     "abcnews.go.com", "cbsnews.com", "nbcnews.com", "latimes.com", "cnbc.com",
     "dw.com", "france24.com", "rte.ie", "cbc.ca", "abc.net.au", "thetimes.co.uk",
     "telegraph.co.uk", "independent.co.uk", "theatlantic.com", "axios.com",
     "politico.com", "pewresearch.org", "ourworldindata.org", "khanacademy.org",
     "mayoclinic.org", "clevelandclinic.org", "nhs.uk", "hopkinsmedicine.org",
     "statista.com", "imf.org", "worldbank.org", "federalreserve.gov",
     "ecb.europa.eu", "nature.org", "scientificamerican.com", "sciencemag.org",
     "nationalgeographic.com", "smithsonianmag.com", "space.com",
     "livescience.com", "theconversation.com", "usatoday.com", "politifact.com",
     "snopes.com", "factcheck.org")

# Mainstream outlets with recognised bias / lower editorial control, but not
# disreputable. Kept near neutral so relevance still decides.
_add(0.55,
     "foxnews.com", "msnbc.com", "huffpost.com", "nypost.com", "newsweek.com",
     "thehill.com", "forbes.com", "businessinsider.com", "vice.com", "slate.com",
     "salon.com", "thedailybeast.com", "newyorker.com", "vanityfair.com",
     "rollingstone.com", "nationalreview.com", "theamericanconservative.com",
     "thenation.com", "motherjones.com", "commondreams.org", "alternet.org",
     "thecanary.co", "scmp.com", "cgtn.com", "xinhuanet.com", "globaltimes.cn",
     "presstv.ir", "middleeasteye.net")

# User-generated / minimal editorial oversight.
_add(0.25,
     "reddit.com", "quora.com", "medium.com", "youtube.com", "facebook.com",
     "x.com", "twitter.com", "tiktok.com", "instagram.com", "pinterest.com",
     "tumblr.com", "stackexchange.com", "answers.com",
     "ask.com", "ehow.com", "wikihow.com", "fandom.com", "blogspot.com",
     "wordpress.com", "substack.com", "linkedin.com", "academia.edu",
     "researchgate.net")

# Stack Exchange sites: voted, reviewed answers -- better than generic UGC.
_add(0.70,
     "stackoverflow.com", "superuser.com", "serverfault.com", "askubuntu.com",
     "stackexchange.com", "math.stackexchange.com", "stats.stackexchange.com",
     "unix.stackexchange.com", "security.stackexchange.com",
     "electronics.stackexchange.com", "physics.stackexchange.com",
     "stackapps.com", "softwareengineering.stackexchange.com")

# Known-unreliable / deprecated (WP:RSP "deprecated"/"generally unreliable"
# and similar). Down-weighted sharply rather than blocked, so they only surface
# when nothing better exists.
_add(0.05,
     "dailymail.co.uk", "thesun.co.uk", "naturalnews.com", "infowars.com",
     "zerohedge.com", "beforeitsnews.com", "worldnewsdailyreport.com",
     "thegatewaypundit.com", "breitbart.com", "globalresearch.ca",
     "activistpost.com", "veteranstoday.com", "yournewswire.com",
     "newspunch.com", "empirenews.net", "huzlers.com", "nationalreport.net")


def host_of(url: str) -> str:
    return urllib.parse.urlparse(url).netloc.lower().split("@")[-1].split(":")[0]


def domain_trust(url: str) -> float:
    """Return a 0..1 trust score for a URL or bare host."""
    host = host_of(url) if "//" in url else url.lower()
    host = host.removeprefix("www.")
    if not host:
        return NEUTRAL
    for dom, score in _TIERS.items():        # specific suffix match
        if host == dom or host.endswith("." + dom):
            return score
    if host.endswith((".gov", ".mil")) or ".gov." in host:
        return 0.85
    if host.endswith((".edu", ".int")) or ".ac." in host or ".edu." in host:
        return 0.80
    if host.endswith(".org"):
        return 0.60
    return NEUTRAL


def trust_label(score: float) -> str:
    if score >= 0.9:
        return "authoritative"
    if score >= 0.75:
        return "established"
    if score >= 0.45:
        return "general"
    if score >= 0.2:
        return "user-generated"
    return "low"
