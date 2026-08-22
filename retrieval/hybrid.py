"""Dense ANN (FAISS) + BM25 + RRF fusion with language filter."""

from __future__ import annotations

import re
from collections import defaultdict

from rank_bm25 import BM25Okapi

from models import RetrievedHit, RetrieveInput, RetrieveOutput
from store import FaissStore

_TOKEN = re.compile(r"\w+", re.UNICODE)

# In-process BM25 corpus mirror (rebuilt on demand / after ingest).
_bm25: BM25Okapi | None = None
_bm25_docs: list[dict] = []


def _tokenize(text: str) -> list[str]:
    return [t.lower() for t in _TOKEN.findall(text)]


def rebuild_bm25(store: FaissStore) -> int:
    """Load payloads from FAISS into BM25 index."""
    global _bm25, _bm25_docs
    docs: list[dict] = []
    for pl in store.payloads:
        docs.append(
            {
                "chunk_id": pl.get("chunk_id") or "",
                "text": pl.get("text") or "",
                "language": pl.get("language") or "en",
                "payload": pl,
            }
        )
    _bm25_docs = docs
    corpus = [_tokenize(d["text"]) for d in docs]
    _bm25 = BM25Okapi(corpus) if corpus else None
    return len(docs)


def dense_search(
    store: FaissStore,
    embedding: list[float],
    language: str | None,
    top_k: int,
) -> list[RetrievedHit]:
    hits: list[RetrievedHit] = []
    for score, pl in store.search(embedding, top_k, language):
        hits.append(
            RetrievedHit(
                chunk_id=str(pl.get("chunk_id") or ""),
                text=pl.get("text") or "",
                language=pl.get("language") or "en",
                score=score,
                source="dense",
                payload=pl,
            )
        )
    return hits


def bm25_search(query: str, language: str | None, top_k: int) -> list[RetrievedHit]:
    if _bm25 is None or not _bm25_docs:
        return []
    scores = _bm25.get_scores(_tokenize(query))
    ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
    hits: list[RetrievedHit] = []
    for i in ranked:
        if scores[i] <= 0:
            break
        d = _bm25_docs[i]
        if language and d["language"] != language:
            continue
        hits.append(
            RetrievedHit(
                chunk_id=d["chunk_id"],
                text=d["text"],
                language=d["language"],
                score=float(scores[i]),
                source="bm25",
                payload=d["payload"],
            )
        )
        if len(hits) >= top_k:
            break
    # soft fallback if language filter emptied the list
    if not hits and language:
        return bm25_search(query, None, top_k)
    return hits


def rrf_fuse(
    dense: list[RetrievedHit],
    sparse: list[RetrievedHit],
    *,
    k: int = 60,
    top_k: int = 30,
) -> list[RetrievedHit]:
    scores: dict[str, float] = defaultdict(float)
    by_id: dict[str, RetrievedHit] = {}
    for rank, h in enumerate(dense, start=1):
        scores[h.chunk_id] += 1.0 / (k + rank)
        by_id[h.chunk_id] = h
    for rank, h in enumerate(sparse, start=1):
        scores[h.chunk_id] += 1.0 / (k + rank)
        by_id.setdefault(h.chunk_id, h)
    ordered = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:top_k]
    return [
        RetrievedHit(
            chunk_id=cid,
            text=by_id[cid].text,
            language=by_id[cid].language,
            score=score,
            source="fused",
            payload=by_id[cid].payload,
        )
        for cid, score in ordered
    ]


def hybrid_retrieve(store: FaissStore, inp: RetrieveInput) -> RetrieveOutput:
    global _bm25
    if _bm25 is None:
        rebuild_bm25(store)
    sparse = bm25_search(inp.query, inp.language, inp.top_k)
    if not inp.embedding:  # embed server degraded upstream -> BM25-only
        return RetrieveOutput(hits=sparse[: inp.top_k], empty=not sparse)
    dense = dense_search(store, inp.embedding, inp.language, inp.top_k)
    fused = rrf_fuse(dense, sparse, top_k=inp.top_k)
    # keep best dense cosine on fused hits for relevance gating
    dense_by_id = {h.chunk_id: h.score for h in dense}
    for h in fused:
        if h.chunk_id in dense_by_id:
            h.payload = {**h.payload, "dense_score": dense_by_id[h.chunk_id]}
    return RetrieveOutput(hits=fused, empty=not fused)


if __name__ == "__main__":
    a = [RetrievedHit(chunk_id="a", text="a", language="en", score=1, source="dense")]
    b = [RetrievedHit(chunk_id="b", text="b", language="en", score=1, source="bm25")]
    c = [RetrievedHit(chunk_id="a", text="a", language="en", score=0.5, source="bm25")]
    fused = rrf_fuse(a, b + c, top_k=2)
    assert fused[0].chunk_id == "a"
    print("ok", fused[0].score)
