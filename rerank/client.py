"""Rerank: remote Infinity /rerank, else fused rank + dense cosine for gating.

Local bge-reranker-v2-m3 is ~560M and costs multiple seconds on MPS (plus a
20s+ Hub load on first request). It cannot live on the /ask path.
"""

from __future__ import annotations

import httpx

from config import get_settings
from models import RerankInput, RerankOutput, RetrievedHit


async def _remote_rerank(query: str, texts: list[str]) -> list[float]:
    s = get_settings()
    async with httpx.AsyncClient(timeout=60.0) as client:
        resp = await client.post(
            s.rerank_url,
            json={"model": s.rerank_model, "query": query, "documents": texts},
        )
        resp.raise_for_status()
        data = resp.json()
        if "results" in data:
            results = sorted(data["results"], key=lambda r: r.get("index", 0))
            return [float(r.get("relevance_score", r.get("score", 0.0))) for r in results]
        if "data" in data:
            results = sorted(data["data"], key=lambda r: r.get("index", 0))
            return [float(r.get("score", 0.0)) for r in results]
        raise RuntimeError(f"unexpected rerank response: {data.keys()}")


def _dense_or_fused(hits: list[RetrievedHit]) -> list[float]:
    # fused RRF is 1/(60+rank) ≤ ~0.033 — cannot be compared to relevance_threshold
    return [float(h.payload.get("dense_score", h.score)) for h in hits]


async def rerank(inp: RerankInput) -> RerankOutput:
    if not inp.hits:
        return RerankOutput(hits=[], top_score=0.0)
    s = get_settings()
    candidates = inp.hits[: s.rerank_candidates]
    if s.rerank_url and not s.rerank_disabled:
        scores = await _remote_rerank(inp.query, [h.text for h in candidates])
    else:
        scores = _dense_or_fused(candidates)

    ranked = sorted(
        zip(candidates, scores),
        key=lambda x: x[1],
        reverse=True,
    )[: inp.top_k]
    hits = [
        RetrievedHit(
            chunk_id=h.chunk_id,
            text=h.text,
            language=h.language,
            score=float(sc),
            source="rerank",
            payload=h.payload,
        )
        for h, sc in ranked
    ]
    top = hits[0].score if hits else 0.0
    return RerankOutput(hits=hits, top_score=top)


if __name__ == "__main__":
    h = RetrievedHit(
        chunk_id="a", text="a", language="en", score=0.016, source="fused",
        payload={"dense_score": 0.82},
    )
    assert _dense_or_fused([h])[0] == 0.82
    print("ok")
