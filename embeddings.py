"""Infinity OpenAI-compatible embedding client. Batches at <=32."""

from __future__ import annotations

import httpx
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

from config import get_settings

# ponytail: remote Infinity + LLM share a GPU; 32-text bge-m3 batches can exceed 60s
_EMBED_TIMEOUT = 180.0


@retry(
    stop=stop_after_attempt(5),
    wait=wait_exponential(multiplier=1, min=2, max=30),
    retry=retry_if_exception_type((httpx.TimeoutException, httpx.TransportError, httpx.HTTPStatusError)),
    reraise=True,
)
async def _post_batch(client: httpx.AsyncClient, texts: list[str]) -> list[list[float]]:
    settings = get_settings()
    resp = await client.post(
        settings.embed_url,
        json={"model": settings.embed_model, "input": texts},
        headers={"Authorization": f"Bearer {settings.embed_api_key}"},
        timeout=_EMBED_TIMEOUT,
    )
    resp.raise_for_status()
    data = resp.json()["data"]
    # Infinity may not guarantee input order; sort by index if present
    if data and "index" in data[0]:
        data = sorted(data, key=lambda d: d["index"])
    return [d["embedding"] for d in data]


async def embed(texts: list[str], client: httpx.AsyncClient | None = None) -> list[list[float]]:
    if not texts:
        return []
    settings = get_settings()
    batch_size = settings.embed_batch_size
    own = client is None
    client = client or httpx.AsyncClient()
    try:
        out: list[list[float]] = []
        for i in range(0, len(texts), batch_size):
            out.extend(await _post_batch(client, texts[i : i + batch_size]))
        return out
    finally:
        if own:
            await client.aclose()


async def embed_one(text: str, client: httpx.AsyncClient | None = None) -> list[float]:
    return (await embed([text], client))[0]


# --- live query path: separate SLA from bulk ingestion above ---
# ponytail: ingestion tolerates the shared GPU queueing (180s/5 retries);
# a live query can't. Fail fast + cache, since demo queries repeat.
_QUERY_TIMEOUT = 8.0
_query_cache: dict[str, list[float]] = {}


@retry(
    stop=stop_after_attempt(2),
    wait=wait_exponential(multiplier=0.5, min=0.5, max=2),
    retry=retry_if_exception_type((httpx.TimeoutException, httpx.TransportError, httpx.HTTPStatusError)),
    reraise=True,
)
async def _post_query(client: httpx.AsyncClient, text: str) -> list[float]:
    settings = get_settings()
    resp = await client.post(
        settings.embed_url,
        json={"model": settings.embed_model, "input": [text]},
        headers={"Authorization": f"Bearer {settings.embed_api_key}"},
        timeout=_QUERY_TIMEOUT,
    )
    resp.raise_for_status()
    return resp.json()["data"][0]["embedding"]


async def embed_query(text: str, client: httpx.AsyncClient | None = None) -> list[float]:
    if text in _query_cache:
        return _query_cache[text]
    own = client is None
    client = client or httpx.AsyncClient()
    try:
        emb = await _post_query(client, text)
        _query_cache[text] = emb
        if len(_query_cache) > 500:  # ponytail: no LRU, just clear at demo scale
            _query_cache.clear()
        return emb
    finally:
        if own:
            await client.aclose()
