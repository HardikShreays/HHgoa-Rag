"""Streaming ingest → embed (batch≤32) → FAISS add."""

from __future__ import annotations

import argparse
import asyncio
import logging
from pathlib import Path
from typing import Any, Iterator

import httpx

from config import get_settings
from embeddings import embed
from ingestion.chunkers import chunk_all_strategies
from models import Chunk
from store import FaissStore, get_store

log = logging.getLogger(__name__)


def _payload(c: Chunk) -> dict[str, Any]:
    return {
        "chunk_id": c.chunk_id,
        "text": c.text,
        "language": c.language,
        "script": c.script,
        "source_query_id": c.source_query_id,
        "passage_id": c.passage_id,
        "token_count": c.token_count,
        "chunk_strategy": c.chunk_strategy.value,
    }


async def upsert_chunks(
    chunks: list[Chunk],
    store: FaissStore,
    http: httpx.AsyncClient,
) -> int:
    if not chunks:
        return 0
    vectors = await embed([c.text for c in chunks], http)
    return store.add(vectors, [_payload(c) for c in chunks])


def _demo_rows(max_rows: int) -> Iterator[dict[str, Any]]:
    demo = [
        {
            "query_id": "d1",
            "passage_id": "p1",
            "passage": "Goa is a coastal state on the southwestern coast of India known for its beaches and Portuguese heritage.",
            "language": "en",
        },
        {
            "query_id": "d2",
            "passage_id": "p2",
            "passage": "पनजी गोवा की राजधानी है और मांडवी नदी के किनारे बसी है।",
            "language": "hi",
        },
        {
            "query_id": "d2b",
            "passage_id": "p2b",
            "passage": "Panaji (Panjim) is the capital of Goa and sits on the banks of the Mandovi River.",
            "language": "en",
        },
        {
            "query_id": "d3",
            "passage_id": "p3",
            "passage": "The Basilica of Bom Jesus in Old Goa holds the remains of St. Francis Xavier and is a UNESCO World Heritage site.",
            "language": "en",
        },
        {
            "query_id": "d4",
            "passage_id": "p4",
            "passage": "Feni is a traditional spirit distilled in Goa from cashew apples or coconut sap.",
            "language": "en",
        },
        {
            "query_id": "d5",
            "passage_id": "p5",
            "passage": "MS MARCO is a large-scale machine reading comprehension dataset used to train and evaluate retrieval systems.",
            "language": "en",
        },
        {
            "query_id": "d6",
            "passage_id": "p6",
            "passage": "Calangute and Baga are among the most visited beaches in North Goa, popular for water sports and nightlife.",
            "language": "en",
        },
        {
            "query_id": "d7",
            "passage_id": "p7",
            "passage": "Konkani is the official language of Goa, while English, Hindi, and Marathi are also widely spoken.",
            "language": "en",
        },
    ]
    for row in demo[:max_rows]:
        yield row


_HF_PARQUET = {
    "as": "asmtrain.parquet",
    "bn": "bentrain.parquet",
    "gu": "gujtrain.parquet",
    "hi": "hintrain.parquet",
    "kn": "kantrain.parquet",
    "ml": "maltrain.parquet",
    "mr": "martrain.parquet",
    "ne": "neptrain.parquet",
    "or": "oritrain.parquet",
    "pa": "pantrain.parquet",
    "sa": "santrain.parquet",
    "ta": "tamtrain.parquet",
    "ur": "urdtrain.parquet",
}
_EMPTY_ANSWERS = {"कोई उत्तर नहीं मिला।", "no answer found.", ""}


def _langs(spec: str) -> list[str]:
    spec = spec.strip().lower()
    if spec in {"all", "*"}:
        return list(_HF_PARQUET)
    langs = [x.strip() for x in spec.split(",") if x.strip()]
    bad = [x for x in langs if x not in _HF_PARQUET]
    if bad:
        raise ValueError(f"unknown lang(s) {bad}; have {list(_HF_PARQUET)}")
    return langs


class _RangeFile:
    """Seekable HTTP file using Range requests (CDN). Avoids Xet full-file reconstruct."""

    closed = False

    def __init__(self, url: str, size: int):
        self.url = url
        self.size = size
        self.pos = 0
        self._c = httpx.Client(timeout=180.0, follow_redirects=True)

    def seek(self, off: int, whence: int = 0) -> int:
        if whence == 0:
            self.pos = off
        elif whence == 1:
            self.pos += off
        else:
            self.pos = self.size + off
        return self.pos

    def tell(self) -> int:
        return self.pos

    def read(self, n: int = -1) -> bytes:
        if n is None or n < 0:
            n = self.size - self.pos
        if n <= 0 or self.pos >= self.size:
            return b""
        start = self.pos
        end = min(self.size - 1, self.pos + n - 1)
        r = self._c.get(self.url, headers={"Range": f"bytes={start}-{end}"})
        r.raise_for_status()
        data = r.content
        self.pos += len(data)
        return data

    def seekable(self) -> bool:
        return True

    def readable(self) -> bool:
        return True

    def close(self) -> None:
        self.closed = True
        self._c.close()


def _hf_table(lang: str, dataset: str):
    import pyarrow as pa
    import pyarrow.parquet as pq

    cache = Path("data") / f"{lang}_qa.parquet"
    if cache.exists():
        log.info("reading cache %s", cache)
        return pq.read_table(cache)

    fname = _HF_PARQUET.get(lang)
    if not fname:
        raise ValueError(f"no parquet mapping for HF_CONFIG={lang!r}")
    hub = f"https://huggingface.co/datasets/{dataset}/resolve/main/train/{fname}"
    log.info("fetching %s QA columns from %s (once)", lang, hub)
    head = httpx.head(hub, follow_redirects=True, timeout=60.0)
    head.raise_for_status()
    size = int(head.headers["content-length"])
    raw = _RangeFile(str(head.url), size)
    try:
        pf = pq.ParquetFile(pa.PythonFile(raw, mode="r"))
        table = pf.read_row_group(0, columns=["query", "Answer", "query_id"])
    finally:
        raw.close()
    cache.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, cache)
    log.info("cached %s rows -> %s", table.num_rows, cache)
    return table


def _iter_sample_rows(
    max_rows: int, *, use_hf: bool = False, langs: str | None = None
) -> Iterator[dict[str, Any]]:
    if not use_hf:
        yield from _demo_rows(max_rows)
        return
    s = get_settings()
    for lang in _langs(langs or s.hf_config):
        table = _hf_table(lang, s.hf_dataset)
        n = 0
        log.info("ingest %s: up to %s rows", lang, max_rows)
        for row in table.to_pylist():
            row["language"] = lang
            yield row
            n += 1
            if n >= max_rows:
                break


def _passage_texts(row: dict[str, Any]) -> list[str]:
    p = row.get("passages")
    if isinstance(p, dict):
        trans = p.get("Translated_passages") or p.get("passage_text") or []
        sel = p.get("is_selected") or []
        picked = [t for t, flag in zip(trans, sel) if flag]
        texts = picked or list(trans)
    else:
        raw = row.get("Answer") or row.get("passage") or row.get("text")
        texts = [raw] if raw else []
    out = []
    for t in texts:
        s = str(t).strip()
        if s and s.lower() not in _EMPTY_ANSWERS:
            out.append(s)
    return out


def _row_to_chunks(row: dict[str, Any]) -> list[Chunk]:
    lang = str(row.get("language") or row.get("lang") or "hi")
    qid = str(row.get("query_id") or row.get("qid") or "") or None
    out: list[Chunk] = []
    for i, text in enumerate(_passage_texts(row)):
        out.extend(
            chunk_all_strategies(
                text,
                language=lang,
                source_query_id=qid,
                passage_id=str(row.get("passage_id") or i),
            )
        )
    return out


async def run_ingest(
    max_rows: int | None = None, *, use_hf: bool = False, langs: str | None = None
) -> int:
    s = get_settings()
    max_rows = max_rows if max_rows is not None else s.ingest_max_rows
    store = get_store()
    total = 0
    buf: list[Chunk] = []
    async with httpx.AsyncClient(timeout=180.0) as http:
        for row in _iter_sample_rows(max_rows, use_hf=use_hf, langs=langs):
            buf.extend(_row_to_chunks(row))
            while len(buf) >= s.embed_batch_size:
                batch, buf = buf[: s.embed_batch_size], buf[s.embed_batch_size :]
                total += await upsert_chunks(batch, store, http)
                log.info("upserted %s chunks", total)
        if buf:
            total += await upsert_chunks(buf, store, http)
    log.info("done: %s chunks", total)
    return total


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    p = argparse.ArgumentParser(description="Stream-ingest passages into FAISS")
    p.add_argument("--max-rows", type=int, default=None)
    p.add_argument("--demo", action="store_true", help="8 canned Goa passages; ignores large --max-rows")
    p.add_argument("--hf", action="store_true", help="ignored; MSMARCO-XI is the default")
    p.add_argument(
        "--langs",
        default=None,
        help="comma langs or 'all' (default HF_CONFIG). --max-rows is per language",
    )
    args = p.parse_args()
    use_hf = not args.demo
    if use_hf:
        log.info("ingesting MSMARCO-XI (pass --demo for the 8-passage corpus)")
    n = asyncio.run(run_ingest(args.max_rows, use_hf=use_hf, langs=args.langs))
    print(f"indexed {n} chunks")


if __name__ == "__main__":
    main()
