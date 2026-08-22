"""Typed FSM: STT → query-process → retrieve → rerank → guardrail → generate → groundedness."""

from __future__ import annotations

import logging
import time
from typing import Callable

import httpx
from langdetect import detect
from tenacity import retry, stop_after_attempt, wait_exponential

from config import get_settings
from embeddings import embed_query
from guardrails.checks import (
    check_groundedness,
    check_input_safety,
    check_relevance,
    generate_answer,
)
from models import (
    GenerateInput,
    GroundednessInput,
    GuardrailInput,
    PipelineResult,
    QueryProcessInput,
    QueryProcessOutput,
    RerankInput,
    RetrieveInput,
    STTInput,
    StageLog,
)
from rerank.client import rerank
from retrieval.hybrid import hybrid_retrieve
from store import FaissStore
from stt.sarvam import transcribe

log = logging.getLogger(__name__)


class StageTimer:
    def __init__(self) -> None:
        self.stages: list[StageLog] = []

    def track(self, stage: str, payload: bytes | str | None = None) -> Callable:
        class _Ctx:
            def __init__(self, outer: StageTimer, name: str, payload: bytes | str | None):
                self.outer = outer
                self.name = name
                self.payload = payload
                self.t0 = 0.0
                self.ok = True
                self.detail = None

            def __enter__(self):
                self.t0 = time.perf_counter()
                return self

            def __exit__(self, exc_type, exc, tb):
                ms = (time.perf_counter() - self.t0) * 1000
                size = 0
                if self.payload is not None:
                    size = len(self.payload) if isinstance(self.payload, bytes) else len(self.payload.encode())
                self.outer.stages.append(
                    StageLog(
                        stage=self.name,
                        started_ms=self.t0 * 1000,
                        duration_ms=ms,
                        payload_bytes=size,
                        ok=exc is None,
                        detail=None if exc is None else str(exc),
                    )
                )
                return False

        return _Ctx(self, stage, payload)


def _detect_lang(text: str, declared: str | None) -> str:
    if declared:
        return declared.split("-")[0].lower()
    try:
        return detect(text)
    except Exception:
        return "en"


async def _embed_with_retry(text: str, client: httpx.AsyncClient) -> list[float]:
    return await embed_query(text, client)  # own short timeout + retry live in embeddings.py


async def process_query(
    inp: QueryProcessInput,
    http: httpx.AsyncClient,
    timer: StageTimer,
) -> QueryProcessOutput:
    ok, reason = check_input_safety(inp.transcript)
    lang = _detect_lang(inp.transcript, inp.language)
    with timer.track("query_embed", inp.transcript):
        try:
            emb = await _embed_with_retry(inp.transcript, http)
        except Exception as e:
            # ponytail: embed server degraded (shared GPU) -> BM25-only instead of blocking the query
            log.warning("query embed failed after retries (%s); falling back to BM25-only", e)
            emb = []
    return QueryProcessOutput(
        query=inp.transcript.strip(),
        language=lang,
        embedding=emb,
        safety_ok=ok,
        safety_reason=reason,
    )


async def run_text_pipeline(
    text: str,
    store: FaissStore,
    *,
    language: str | None = None,
    http: httpx.AsyncClient | None = None,
) -> PipelineResult:
    """Full pipeline from transcript (skips STT)."""
    s = get_settings()
    timer = StageTimer()
    t_full0 = time.perf_counter()
    own = http is None
    http = http or httpx.AsyncClient()
    retrieval_ms = 0.0
    try:
        t_ret0 = time.perf_counter()
        qp = await process_query(QueryProcessInput(transcript=text, language=language), http, timer)
        if not qp.safety_ok:
            return PipelineResult(
                answer="I can't help with that request.",
                refused=True,
                reason=qp.safety_reason,
                language=qp.language,
                transcript=text,
                stages=timer.stages,
                full_pipeline_ms=(time.perf_counter() - t_full0) * 1000,
            )

        with timer.track("retrieve"):
            retrieved = hybrid_retrieve(
                store,
                RetrieveInput(
                    query=qp.query,
                    embedding=qp.embedding,
                    language=qp.language,
                    top_k=s.rerank_candidates,
                ),
            )
        if retrieved.empty:
            return PipelineResult(
                answer="Outside what I can answer from this dataset — no relevant passages found.",
                refused=True,
                reason="empty_retrieval",
                language=qp.language,
                transcript=text,
                stages=timer.stages,
                retrieval_path_ms=(time.perf_counter() - t_ret0) * 1000,
                full_pipeline_ms=(time.perf_counter() - t_full0) * 1000,
            )

        with timer.track("rerank"):
            ranked = await rerank(
                RerankInput(query=qp.query, hits=retrieved.hits, top_k=s.rerank_top_k)
            )

        with timer.track("guardrail"):
            gate = check_relevance(
                GuardrailInput(query=qp.query, hits=ranked.hits, top_score=ranked.top_score)
            )
        retrieval_ms = (time.perf_counter() - t_ret0) * 1000

        if not gate.allow:
            return PipelineResult(
                answer=gate.reason or "Outside what I can answer from this dataset.",
                refused=True,
                reason="off_topic_or_weak_context",
                language=qp.language,
                transcript=text,
                stages=timer.stages,
                retrieval_path_ms=retrieval_ms,
                full_pipeline_ms=(time.perf_counter() - t_full0) * 1000,
            )

        with timer.track("generate"):
            try:
                gen = await generate_answer(
                    GenerateInput(query=qp.query, hits=gate.hits, language=qp.language)
                )
            except Exception as e:
                log.warning("LLM failed once: %s; retrying", e)
                try:
                    gen = await generate_answer(
                        GenerateInput(query=qp.query, hits=gate.hits, language=qp.language)
                    )
                except Exception:
                    return PipelineResult(
                        answer="Sorry — answer generation timed out. Please try again.",
                        refused=True,
                        reason="llm_timeout",
                        language=qp.language,
                        transcript=text,
                        stages=timer.stages,
                        retrieval_path_ms=retrieval_ms,
                        full_pipeline_ms=(time.perf_counter() - t_full0) * 1000,
                    )

        if gen.refused:
            return PipelineResult(
                answer=gen.answer,
                refused=True,
                reason="insufficient_context",
                citations=gen.citations,
                language=qp.language,
                transcript=text,
                stages=timer.stages,
                retrieval_path_ms=retrieval_ms,
                full_pipeline_ms=(time.perf_counter() - t_full0) * 1000,
            )

        with timer.track("groundedness"):
            g = await check_groundedness(
                GroundednessInput(
                    query=qp.query,
                    answer=gen.answer,
                    hits=gate.hits,
                    citations=gen.citations,
                )
            )
        return PipelineResult(
            answer=g.answer,
            refused=g.refused,
            reason=g.reason,
            citations=gen.citations,
            language=qp.language,
            transcript=text,
            stages=timer.stages,
            retrieval_path_ms=retrieval_ms,
            full_pipeline_ms=(time.perf_counter() - t_full0) * 1000,
        )
    finally:
        if own:
            await http.aclose()


async def run_voice_pipeline(
    audio_bytes: bytes,
    store: FaissStore,
    *,
    mime_type: str = "audio/wav",
    language_code: str | None = None,
) -> PipelineResult:
    timer = StageTimer()
    t0 = time.perf_counter()
    with timer.track("stt", audio_bytes):
        stt = await transcribe(
            STTInput(audio_bytes=audio_bytes, mime_type=mime_type, language_code=language_code)
        )
    if stt.needs_repeat:
        return PipelineResult(
            answer="I didn't catch that clearly — please repeat your question.",
            refused=True,
            reason="stt_low_confidence",
            language=stt.language,
            transcript=stt.transcript,
            stages=timer.stages,
            full_pipeline_ms=(time.perf_counter() - t0) * 1000,
        )
    result = await run_text_pipeline(stt.transcript, store, language=stt.language)
    # prepend STT stage timings
    result.stages = timer.stages + result.stages
    result.transcript = stt.transcript
    result.full_pipeline_ms = (time.perf_counter() - t0) * 1000
    return result
