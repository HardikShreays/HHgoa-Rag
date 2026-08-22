from __future__ import annotations

from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


class ChunkStrategy(str, Enum):
    PASSAGE_NATIVE = "passage_native"
    FIXED_OVERLAP = "fixed_overlap"
    SEMANTIC = "semantic"


class Chunk(BaseModel):
    chunk_id: str
    text: str
    language: str = "en"
    script: str = "Latn"
    source_query_id: str | None = None
    passage_id: str | None = None
    token_count: int = 0
    chunk_strategy: ChunkStrategy = ChunkStrategy.PASSAGE_NATIVE


class StageLog(BaseModel):
    stage: str
    started_ms: float
    duration_ms: float
    payload_bytes: int = 0
    ok: bool = True
    detail: str | None = None


class STTInput(BaseModel):
    audio_bytes: bytes | None = None
    audio_path: str | None = None
    mime_type: str = "audio/wav"
    language_code: str | None = None


class STTOutput(BaseModel):
    transcript: str
    language: str
    confidence: float
    needs_repeat: bool = False


class QueryProcessInput(BaseModel):
    transcript: str
    language: str | None = None


class QueryProcessOutput(BaseModel):
    query: str
    language: str
    embedding: list[float]
    safety_ok: bool = True
    safety_reason: str | None = None


class RetrievedHit(BaseModel):
    chunk_id: str
    text: str
    language: str
    score: float
    source: str  # dense | bm25 | fused
    payload: dict[str, Any] = Field(default_factory=dict)


class RetrieveInput(BaseModel):
    query: str
    embedding: list[float]
    language: str
    top_k: int = 30


class RetrieveOutput(BaseModel):
    hits: list[RetrievedHit]
    empty: bool = False


class RerankInput(BaseModel):
    query: str
    hits: list[RetrievedHit]
    top_k: int = 5


class RerankOutput(BaseModel):
    hits: list[RetrievedHit]
    top_score: float = 0.0


class GuardrailInput(BaseModel):
    query: str
    hits: list[RetrievedHit]
    top_score: float


class GuardrailOutput(BaseModel):
    allow: bool
    reason: str | None = None
    hits: list[RetrievedHit] = Field(default_factory=list)


class GenerateInput(BaseModel):
    query: str
    hits: list[RetrievedHit]
    language: str = "en"


class GenerateOutput(BaseModel):
    answer: str
    citations: list[str] = Field(default_factory=list)
    refused: bool = False


class GroundednessInput(BaseModel):
    query: str
    answer: str
    hits: list[RetrievedHit]
    citations: list[str]


class GroundednessOutput(BaseModel):
    grounded: bool
    answer: str
    refused: bool = False
    reason: str | None = None


class PipelineResult(BaseModel):
    answer: str
    refused: bool = False
    reason: str | None = None
    citations: list[str] = Field(default_factory=list)
    language: str | None = None
    transcript: str | None = None
    retrieval_path_ms: float = 0.0
    full_pipeline_ms: float = 0.0
    stages: list[StageLog] = Field(default_factory=list)
