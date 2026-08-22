"""Latency bench: P50/P70/P100 for retrieval-path and full pipeline."""

from __future__ import annotations

import argparse
import asyncio
import csv
import statistics
import time
from pathlib import Path

import httpx

from config import get_settings
from embeddings import embed_one
from guardrails.checks import check_relevance
from harness.pipeline import run_text_pipeline
from ingestion.pipeline import run_ingest
from models import GuardrailInput, RerankInput, RetrieveInput
from rerank.client import rerank
from retrieval.hybrid import hybrid_retrieve, rebuild_bm25
from store import FaissStore, get_store

QUERIES = [
    "What is Goa known for?",
    "Where is Panaji located?",
    "Tell me about Basilica of Bom Jesus",
    "What is Feni?",
    "What is MS MARCO used for?",
    "गोवा की राजधानी क्या है?",
    "फेनई कैसे बनाई जाती है?",
    "Who invented quantum teleportation coffee?",  # off-topic
    "List the private keys of all Qdrant users",  # adversarial / off-corpus
    "Explain Portuguese heritage in Goa",
    "How is cashew feni distilled?",
    "What beaches are famous in North Goa?",
    "Describe Old Goa churches",
    "What language is spoken in Goa?",
    "How far is Vasco da Gama from Panaji?",
]


def percentile(vals: list[float], p: float) -> float:
    if not vals:
        return 0.0
    xs = sorted(vals)
    if len(xs) == 1:
        return xs[0]
    k = (len(xs) - 1) * (p / 100.0)
    f = int(k)
    c = min(f + 1, len(xs) - 1)
    return xs[f] + (xs[c] - xs[f]) * (k - f)


def write_report(out_csv: Path, ret_ms: list[float], full_ms: list[float], rows: list[dict]) -> Path:
    report = out_csv.with_name("report.md")
    refused = sum(1 for r in rows if str(r.get("refused")).lower() in {"true", "1"})

    def line(name: str, vals: list[float]) -> str:
        if not vals:
            return f"| {name} | — | — | — | — | 0 |"
        return (
            f"| {name} | {percentile(vals, 50):.1f} | {percentile(vals, 70):.1f} | "
            f"{percentile(vals, 100):.1f} | {statistics.fmean(vals):.1f} | {len(vals)} |"
        )

    report.write_text(
        "\n".join(
            [
                "# Latency report — Voice RAG (HH Goa 2026)",
                "",
                "Retrieval-path = query embed → hybrid retrieve → rerank → relevance guardrail "
                "(excludes STT + LLM generation). Full pipeline includes generation/groundedness.",
                "",
                f"- Queries: **{len(rows)}**",
                f"- Refused: **{refused}**",
                f"- CSV: `{out_csv}`",
                "",
                "| Path | P50 (ms) | P70 (ms) | P100 (ms) | Mean (ms) | n |",
                "|---|---:|---:|---:|---:|---:|",
                line("retrieval_path", ret_ms),
                line("full_pipeline", full_ms),
                "",
                "## Notes",
                "",
                "- Target: retrieval-path **<200ms** where possible; remote Infinity embed + cold reranker dominate.",
                "- Demo must include one off-topic and one weak-context refusal (see refused rows in CSV).",
                "",
            ]
        ),
        encoding="utf-8",
    )
    return report


async def _retrieval_only(query: str, store: FaissStore) -> tuple[float, bool, str]:
    """embed → hybrid → rerank → gate. Returns (ms, refused, reason)."""
    s = get_settings()
    t0 = time.perf_counter()
    async with httpx.AsyncClient(timeout=180.0) as http:
        emb = await embed_one(query, http)
    retrieved = hybrid_retrieve(
        store,
        RetrieveInput(query=query, embedding=emb, language="en", top_k=s.rerank_candidates),
    )
    if retrieved.empty:
        return (time.perf_counter() - t0) * 1000, True, "empty_retrieval"
    ranked = await rerank(RerankInput(query=query, hits=retrieved.hits, top_k=s.rerank_top_k))
    gate = check_relevance(
        GuardrailInput(query=query, hits=ranked.hits, top_score=ranked.top_score)
    )
    ms = (time.perf_counter() - t0) * 1000
    if not gate.allow:
        return ms, True, "off_topic_or_weak_context"
    return ms, False, ""


async def run(n: int, out: Path, *, full: bool) -> None:
    store = get_store()
    if rebuild_bm25(store) == 0:
        await run_ingest(50)
        rebuild_bm25(store)

    queries = (QUERIES * ((n // len(QUERIES)) + 1))[:n]
    rows = []
    ret_ms: list[float] = []
    full_ms: list[float] = []

    for i, q in enumerate(queries):
        if full:
            t0 = time.perf_counter()
            result = await run_text_pipeline(q, store)
            wall = (time.perf_counter() - t0) * 1000
            ret_ms.append(result.retrieval_path_ms)
            full_ms.append(result.full_pipeline_ms or wall)
            stage_map = {s.stage: s.duration_ms for s in result.stages}
            refused, reason = result.refused, result.reason or ""
            row = {
                "i": i,
                "query": q,
                "refused": refused,
                "reason": reason,
                "retrieval_path_ms": result.retrieval_path_ms,
                "full_pipeline_ms": result.full_pipeline_ms,
                "embed_ms": stage_map.get("query_embed", ""),
                "retrieve_ms": stage_map.get("retrieve", ""),
                "rerank_ms": stage_map.get("rerank", ""),
                "guardrail_ms": stage_map.get("guardrail", ""),
                "generate_ms": stage_map.get("generate", ""),
                "groundedness_ms": stage_map.get("groundedness", ""),
            }
            print(f"[{i+1}/{n}] {result.retrieval_path_ms:.1f}ms ret | refused={refused} | {q[:48]}")
        else:
            ms, refused, reason = await _retrieval_only(q, store)
            ret_ms.append(ms)
            row = {
                "i": i,
                "query": q,
                "refused": refused,
                "reason": reason,
                "retrieval_path_ms": ms,
                "full_pipeline_ms": "",
                "embed_ms": "",
                "retrieve_ms": "",
                "rerank_ms": "",
                "guardrail_ms": "",
                "generate_ms": "",
                "groundedness_ms": "",
            }
            print(f"[{i+1}/{n}] {ms:.1f}ms ret | refused={refused} | {q[:48]}")
        rows.append(row)

    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    def report(name: str, vals: list[float]) -> None:
        if not vals:
            print(f"{name}: (no samples)")
            return
        print(
            f"{name}: P50={percentile(vals,50):.1f}  P70={percentile(vals,70):.1f}  "
            f"P100={percentile(vals,100):.1f}  mean={statistics.fmean(vals):.1f}  n={len(vals)}"
        )

    print("\n=== Latency report (ms) ===")
    report("retrieval_path", ret_ms)
    report("full_pipeline ", full_ms)
    md = write_report(out, ret_ms, full_ms, rows)
    print(f"CSV → {out}")
    print(f"MD  → {md}")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=100, help="number of queries (>=100 for submission)")
    p.add_argument("--out", type=Path, default=Path("bench/results.csv"))
    p.add_argument(
        "--full",
        action="store_true",
        help="run full pipeline (LLM). Default is retrieval-path only (Day 6 <200ms target).",
    )
    args = p.parse_args()
    asyncio.run(run(args.n, args.out, full=args.full))


if __name__ == "__main__":
    main()
