# Latency report — Voice RAG (HH Goa 2026)

Retrieval-path = query embed → hybrid retrieve → rerank → relevance guardrail (excludes STT + LLM).

- Retrieval-path queries: **100** (refused 14)
- Full-pipeline sample: **10**
- Live: `https://bab2-115-244-141-202.ngrok-free.app`

| Path | P50 (ms) | P70 (ms) | P100 (ms) | Mean (ms) | n |
|---|---:|---:|---:|---:|---:|
| retrieval_path | 355.3 | 373.5 | 529.0 | 351.1 | 100 |
| full_pipeline | 3579.6 | 3724.3 | 7067.9 | 3090.1 | 10 |

## Notes

- Remote Infinity embed dominates retrieval-path latency (target <200ms local).
- Off-topic refusal verified in demo UI / `/ask`.
