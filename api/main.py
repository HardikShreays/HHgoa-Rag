"""FastAPI live demo: text + voice RAG endpoints + static UI."""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from config import get_settings
from harness.pipeline import run_text_pipeline, run_voice_pipeline
from ingestion.pipeline import run_ingest
from models import PipelineResult
from retrieval.hybrid import rebuild_bm25
from store import get_store

log = logging.getLogger(__name__)
_store = None
_FRONTEND = Path(__file__).resolve().parent.parent / "frontend"


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _store
    logging.basicConfig(level=logging.INFO)
    s = get_settings()
    _store = get_store()
    try:
        n = rebuild_bm25(_store)
        if n == 0:
            log.info("empty index — seeding demo ingest (may take a minute)")
            await run_ingest(min(20, s.ingest_max_rows))
            rebuild_bm25(_store)
    except Exception as e:
        log.warning("startup index setup failed: %s", e)
    yield


app = FastAPI(title="Voice RAG — HH Goa 2026", version="0.1.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)
if _FRONTEND.is_dir():
    app.mount("/assets", StaticFiles(directory=_FRONTEND), name="assets")


class TextQuery(BaseModel):
    query: str = Field(..., min_length=1)
    language: str | None = None


class Health(BaseModel):
    status: str
    collection: str
    points: int | None = None


@app.get("/health", response_model=Health)
def health() -> Health:
    points = _store.ntotal if _store is not None else 0
    return Health(status="ok", collection="faiss", points=points)


@app.post("/ingest")
async def ingest(max_rows: int | None = None) -> dict[str, Any]:
    n = await run_ingest(max_rows)
    rebuild_bm25(_store)
    return {"indexed_chunks": n}


@app.post("/ask", response_model=PipelineResult)
async def ask(body: TextQuery) -> PipelineResult:
    return await run_text_pipeline(body.query, _store, language=body.language)


@app.post("/ask/voice", response_model=PipelineResult)
async def ask_voice(
    file: UploadFile = File(...),
    language_code: str | None = Form(None),
) -> PipelineResult:
    audio = await file.read()
    if not audio:
        raise HTTPException(400, "empty audio")
    mime = file.content_type or "audio/wav"
    try:
        return await run_voice_pipeline(
            audio, _store, mime_type=mime, language_code=language_code
        )
    except RuntimeError as e:
        raise HTTPException(503, str(e)) from e


@app.get("/")
def root() -> FileResponse:
    index = _FRONTEND / "index.html"
    if not index.is_file():
        raise HTTPException(404, "frontend/index.html missing")
    return FileResponse(index)
