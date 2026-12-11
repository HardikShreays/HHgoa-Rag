import os
from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict

# ponytail: FAISS + torch each ship libomp; macOS aborts without this
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    embed_url: str = "http://13.232.60.251:8001/embeddings"
    embed_model: str = "BAAI/bge-m3"
    embed_api_key: str = ""
    embed_dim: int = 1024
    embed_batch_size: int = 32

    faiss_path: str = "data/faiss"
    faiss_in_memory: bool = False

    rerank_model: str = "BAAI/bge-reranker-v2-m3"
    rerank_url: str = ""
    rerank_top_k: int = 3
    rerank_candidates: int = 15
    rerank_deadline: float = 4.0
    # ponytail: local 560M CrossEncoder is seconds-per-query; live path uses dense cosine
    rerank_disabled: bool = True

    sarvam_api_key: str = ""
    sarvam_stt_url: str = "https://api.sarvam.ai/speech-to-text"
    sarvam_stt_model: str = "saaras:v3"
    sarvam_stt_mode: str = "transcribe"
    stt_confidence_threshold: float = 0.55

    llm_api_key: str = "EMPTY"
    llm_base_url: str = "http://13.232.60.251:8000/v1"
    llm_model: str = "Qwen/Qwen3-14B-AWQ"

    relevance_threshold: float = 0.35
    groundedness_enabled: bool = False  # second LLM round-trip; skip on the live path

    ingest_max_rows: int = 500
    hf_dataset: str = "ai4bharat/MSMARCO-XI"
    hf_config: str = "all"


@lru_cache
def get_settings() -> Settings:
    return Settings()
