from __future__ import annotations

import re
import uuid

from models import Chunk, ChunkStrategy

# Indic danda / Latin sentence ends — not naive "." only
_SENT_SPLIT = re.compile(r"(?<=[\.\!\?\u0964\u06D4])\s+")


def _approx_tokens(text: str) -> int:
    return max(1, len(text.split()))


def _script_for(lang: str) -> str:
    return {
        "as": "Beng",
        "bn": "Beng",
        "en": "Latn",
        "gu": "Gujr",
        "hi": "Deva",
        "kn": "Knda",
        "ml": "Mlym",
        "mr": "Deva",
        "ne": "Deva",
        "or": "Orya",
        "pa": "Guru",
        "sa": "Deva",
        "ta": "Taml",
        "te": "Telu",
        "ur": "Arab",
    }.get(lang, "Latn")


def _base(
    text: str,
    *,
    language: str,
    source_query_id: str | None,
    passage_id: str | None,
    strategy: ChunkStrategy,
) -> Chunk:
    return Chunk(
        chunk_id=str(uuid.uuid4()),
        text=text.strip(),
        language=language,
        script=_script_for(language),
        source_query_id=source_query_id,
        passage_id=passage_id,
        token_count=_approx_tokens(text),
        chunk_strategy=strategy,
    )


def chunk_passage_native(
    text: str,
    *,
    language: str = "en",
    source_query_id: str | None = None,
    passage_id: str | None = None,
) -> list[Chunk]:
    if not text.strip():
        return []
    return [
        _base(
            text,
            language=language,
            source_query_id=source_query_id,
            passage_id=passage_id,
            strategy=ChunkStrategy.PASSAGE_NATIVE,
        )
    ]


def chunk_fixed_overlap(
    text: str,
    *,
    window: int = 256,
    overlap_ratio: float = 0.2,
    language: str = "en",
    source_query_id: str | None = None,
    passage_id: str | None = None,
) -> list[Chunk]:
    words = text.split()
    if not words:
        return []
    if len(words) <= window:
        return chunk_passage_native(
            text, language=language, source_query_id=source_query_id, passage_id=passage_id
        )
    stride = max(1, int(window * (1 - overlap_ratio)))
    chunks: list[Chunk] = []
    for start in range(0, len(words), stride):
        piece = " ".join(words[start : start + window])
        chunks.append(
            _base(
                piece,
                language=language,
                source_query_id=source_query_id,
                passage_id=passage_id,
                strategy=ChunkStrategy.FIXED_OVERLAP,
            )
        )
        if start + window >= len(words):
            break
    return chunks


def chunk_semantic(
    text: str,
    *,
    max_tokens: int = 256,
    language: str = "en",
    source_query_id: str | None = None,
    passage_id: str | None = None,
) -> list[Chunk]:
    sentences = [s.strip() for s in _SENT_SPLIT.split(text) if s.strip()]
    if not sentences:
        return chunk_passage_native(
            text, language=language, source_query_id=source_query_id, passage_id=passage_id
        )
    chunks: list[Chunk] = []
    buf: list[str] = []
    tok = 0
    for sent in sentences:
        st = _approx_tokens(sent)
        if buf and tok + st > max_tokens:
            chunks.append(
                _base(
                    " ".join(buf),
                    language=language,
                    source_query_id=source_query_id,
                    passage_id=passage_id,
                    strategy=ChunkStrategy.SEMANTIC,
                )
            )
            buf, tok = [], 0
        buf.append(sent)
        tok += st
    if buf:
        chunks.append(
            _base(
                " ".join(buf),
                language=language,
                source_query_id=source_query_id,
                passage_id=passage_id,
                strategy=ChunkStrategy.SEMANTIC,
            )
        )
    return chunks


def chunk_all_strategies(
    text: str,
    *,
    language: str = "en",
    source_query_id: str | None = None,
    passage_id: str | None = None,
) -> list[Chunk]:
    """Index multiple views of the same passage (plan §2)."""
    out: list[Chunk] = []
    out.extend(
        chunk_passage_native(
            text, language=language, source_query_id=source_query_id, passage_id=passage_id
        )
    )
    # Only add alternate views when text is long enough to matter
    if _approx_tokens(text) > 280:
        out.extend(
            chunk_fixed_overlap(
                text, language=language, source_query_id=source_query_id, passage_id=passage_id
            )
        )
        out.extend(
            chunk_semantic(
                text, language=language, source_query_id=source_query_id, passage_id=passage_id
            )
        )
    return out


if __name__ == "__main__":
    sample = "Goa is a state in India. भारत एक देश है। Tourism is popular."
    cs = chunk_all_strategies(sample, language="hi")
    assert cs and cs[0].chunk_strategy == ChunkStrategy.PASSAGE_NATIVE
    assert _script_for("as") == "Beng" and _script_for("or") == "Orya"
    assert chunk_fixed_overlap(" ".join(["w"] * 400), window=50, overlap_ratio=0.2)
    print("ok", len(cs))
