"""Safety, relevance threshold, groundedness (entailment via constrained LLM)."""

from __future__ import annotations

import json
import re

from openai import AsyncOpenAI

from config import get_settings
from models import (
    GenerateInput,
    GenerateOutput,
    GroundednessInput,
    GroundednessOutput,
    GuardrailInput,
    GuardrailOutput,
)

_BLOCK = re.compile(
    r"\b(how to (make|build) (a )?bomb|child porn|csam)\b",
    re.I,
)


def check_input_safety(text: str) -> tuple[bool, str | None]:
    if _BLOCK.search(text or ""):
        return False, "blocked_unsafe_content"
    return True, None


def check_relevance(inp: GuardrailInput) -> GuardrailOutput:
    s = get_settings()
    if not inp.hits or inp.top_score < s.relevance_threshold:
        return GuardrailOutput(
            allow=False,
            reason="outside what I can answer from this dataset",
            hits=[],
        )
    return GuardrailOutput(allow=True, hits=inp.hits)


_QWEN_EXTRA = {"chat_template_kwargs": {"enable_thinking": False}}


def _llm() -> AsyncOpenAI:
    s = get_settings()
    return AsyncOpenAI(api_key=s.llm_api_key or "EMPTY", base_url=s.llm_base_url)


async def generate_answer(inp: GenerateInput) -> GenerateOutput:
    s = get_settings()
    if not inp.hits:
        return GenerateOutput(
            answer="I don't have enough information in the dataset to answer that.",
            refused=True,
        )
    ctx = "\n\n".join(f"[{h.chunk_id}] {h.text}" for h in inp.hits)
    system = (
        "Answer ONLY using the provided chunks. Cite chunk_ids like [chunk_id]. "
        "If the chunks are insufficient, refuse briefly. Do not invent facts."
    )
    user = f"Language: {inp.language}\nQuestion: {inp.query}\n\nChunks:\n{ctx}"
    client = _llm()
    resp = await client.chat.completions.create(
        model=s.llm_model,
        messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
        temperature=0.1,
        max_tokens=180,
        timeout=15.0,
        extra_body=_QWEN_EXTRA,
    )
    answer = (resp.choices[0].message.content or "").strip()
    cites = re.findall(r"\[([0-9a-fA-F-]{8,})\]", answer)
    if not cites:
        cites = [h.chunk_id for h in inp.hits[:2]]
    refused = "don't have" in answer.lower() or "cannot answer" in answer.lower()
    return GenerateOutput(answer=answer, citations=cites, refused=refused)


async def check_groundedness(inp: GroundednessInput) -> GroundednessOutput:
    s = get_settings()
    if not s.groundedness_enabled:
        return GroundednessOutput(grounded=True, answer=inp.answer)

    ctx = "\n".join(f"[{h.chunk_id}] {h.text}" for h in inp.hits)
    prompt = (
        "Return JSON {\"grounded\": bool, \"reason\": str}. "
        "grounded=true only if every factual claim in the answer is entailed by the chunks.\n"
        f"Answer:\n{inp.answer}\n\nChunks:\n{ctx}"
    )
    client = _llm()
    resp = await client.chat.completions.create(
        model=s.llm_model,
        messages=[{"role": "user", "content": prompt}],
        temperature=0,
        timeout=20.0,
        extra_body=_QWEN_EXTRA,
    )
    raw = resp.choices[0].message.content or "{}"
    try:
        m = re.search(r"\{.*\}", raw, re.S)
        data = json.loads(m.group(0) if m else raw)
    except json.JSONDecodeError:
        data = {"grounded": False, "reason": "parse_error"}
    if data.get("grounded"):
        return GroundednessOutput(grounded=True, answer=inp.answer)
    return GroundednessOutput(
        grounded=False,
        answer="I don't have enough grounded evidence in the retrieved documents to answer that.",
        refused=True,
        reason=str(data.get("reason") or "not_entailed"),
    )
