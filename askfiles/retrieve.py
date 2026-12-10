"""Retrieval: the cheap, algorithmic half of the funnel.

The question becomes a safe FTS5 query (BM25 over a few hundred lexical
candidates) and is also embedded and compared against *every* passage vector
(a memmapped matrix, so semantic recall isn't capped by the keyword hits). The
two rankings are fused with Reciprocal Rank Fusion; Laya only ever sees the
fused shortlist (see answer.py).
"""
from __future__ import annotations

import json
import re
from array import array
from pathlib import Path

import numpy as np

from . import db
from .config import DATA_DIR, Config

_VEC_NPY = DATA_DIR / "vectors.npy"
_VEC_IDS = DATA_DIR / "vector_ids.npy"
_VEC_META = DATA_DIR / "vectors.json"

_STOP = {
    "the", "a", "an", "of", "to", "in", "on", "at", "for", "and", "or", "is",
    "are", "was", "were", "be", "been", "being", "what", "who", "whom",
    "whose", "which", "when", "where", "why", "how", "that", "this", "these",
    "those", "it", "its", "as", "by", "with", "from", "do", "does", "did",
    "i", "you", "he", "she", "they", "we", "my", "your", "his", "her",
    "their", "our", "me", "him", "them", "us",
}


def query_terms(question: str) -> list[str]:
    """Content terms of a question, deduped and stop-word filtered."""
    terms = re.findall(r"[A-Za-z0-9_]+", question.lower())
    kept = [t for t in terms if t not in _STOP and len(t) > 1]
    if not kept:
        kept = [t for t in terms if len(t) > 1] or terms
    return list(dict.fromkeys(kept))


def fts_query(question: str, extra=()) -> str:
    """A safe FTS5 MATCH string: quoted content terms OR'd for high recall."""
    kept = query_terms(question)
    for t in extra:
        if t not in kept:
            kept.append(t)
    if not kept:
        return ""
    return " OR ".join(f'"{t}"' for t in kept)


def ensure_vector_index(conn, force: bool = False) -> None:
    """Build the memmapped, L2-normalised vector matrix for the semantic scan.

    Rebuilding it is O(corpus) (~20 s on a big index), so it is rebuilt only
    when *forced* (at the end of a full index) or when the file is missing --
    never because a background catch-up added a few vectors. A slightly stale
    index is used until the next full index; new files are still found by BM25.
    """
    n = conn.execute("SELECT COUNT(*) FROM vectors").fetchone()[0]
    if not force and _VEC_NPY.exists() and _VEC_IDS.exists():
        return
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    if not n:
        for f in (_VEC_NPY, _VEC_IDS, _VEC_META):
            try:
                f.unlink()
            except FileNotFoundError:
                pass
        return
    dim = conn.execute("SELECT dim FROM vectors LIMIT 1").fetchone()[0]
    mat = np.lib.format.open_memmap(_VEC_NPY, mode="w+", dtype=np.float16, shape=(n, dim))
    ids = np.lib.format.open_memmap(_VEC_IDS, mode="w+", dtype=np.int64, shape=(n,))
    i = 0
    for pid, blob in conn.execute("SELECT passage_id, vec FROM vectors"):
        v = np.frombuffer(blob, dtype=np.float32)
        norm = float(np.linalg.norm(v)) or 1.0
        mat[i] = (v / norm).astype(np.float16)
        ids[i] = pid
        i += 1
    mat.flush()
    ids.flush()
    _VEC_META.write_text(json.dumps({"count": n, "dim": dim}))


def semantic_scan(question_vec, k: int) -> list[tuple[int, float]]:
    """Cosine over every stored vector (chunked, so RAM stays bounded)."""
    if question_vec is None or not _VEC_NPY.exists():
        return []
    mat = np.load(_VEC_NPY, mmap_mode="r")
    ids = np.load(_VEC_IDS, mmap_mode="r")
    q = np.asarray(question_vec, dtype=np.float32)
    nq = float(np.linalg.norm(q))
    if nq == 0.0 or mat.shape[0] == 0:
        return []
    q = q / nq
    scores = np.empty(mat.shape[0], dtype=np.float32)
    step = 20000
    for i in range(0, mat.shape[0], step):
        block = np.asarray(mat[i:i + step], dtype=np.float32)
        scores[i:i + step] = block @ q
    k = min(k, scores.shape[0])
    idx = np.argpartition(-scores, k - 1)[:k]
    idx = idx[np.argsort(-scores[idx])]
    return [(int(ids[j]), float(scores[j])) for j in idx]


def rrf(rank_lists: list[list[int]], k: int = 60) -> dict[int, float]:
    """Reciprocal Rank Fusion of several ranked id lists."""
    scores: dict[int, float] = {}
    for ids in rank_lists:
        for rank, pid in enumerate(ids):
            scores[pid] = scores.get(pid, 0.0) + 1.0 / (k + rank + 1)
    return scores


def shortlist(conn, question: str, question_vec: array | None, config: Config,
              extra=()) -> list[dict]:
    """Return the fused top candidates as passage dicts, best first."""
    match = fts_query(question, extra)
    bm_rows = db.bm25_search(conn, match, config.bm25_k) if match else []
    bm_ids = [r[0] for r in bm_rows]
    bm_scores = {r[0]: r[5] for r in bm_rows}

    # Semantic search over the whole corpus, not just the keyword hits.
    sims: dict[int, float] = {}
    sem_ids: list[int] = []
    if question_vec is not None:
        ensure_vector_index(conn)
        for pid, score in semantic_scan(question_vec, config.semantic_k):
            sem_ids.append(pid)
            sims[pid] = score

    rank_lists = [lst for lst in (bm_ids, sem_ids) if lst]
    fused = rrf(rank_lists)
    if not fused:
        return []

    order = sorted(fused, key=lambda p: fused[p], reverse=True)[:config.shortlist_k]
    meta = db.get_passages(conn, order)
    out: list[dict] = []
    for pid in order:
        row = meta.get(pid)
        if row is None:
            continue
        path, text, line, page, source, context, ord_ = row
        out.append({
            "id": pid,
            "path": path,
            "text": text,
            "line": line,
            "page": page,
            "source": source,
            "context": context,
            "ord": ord_,
            "bm25": bm_scores.get(pid),
            "cosine": sims.get(pid),
            "rrf": fused[pid],
        })
    return out
