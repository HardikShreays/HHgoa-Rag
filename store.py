"""Local FAISS index + JSON payloads. Cosine via L2-normalized inner product."""

from __future__ import annotations

import json
from pathlib import Path

from config import get_settings  # sets KMP_DUPLICATE_LIB_OK before faiss/torch
import faiss
import numpy as np

_store: FaissStore | None = None


def _normed(vectors: list[list[float]] | np.ndarray) -> np.ndarray:
    x = np.asarray(vectors, dtype=np.float32)
    if x.ndim == 1:
        x = x.reshape(1, -1)
    faiss.normalize_L2(x)
    return x


class FaissStore:
    def __init__(self, dim: int, path: Path | None):
        self.dim = dim
        self.path = path
        self.index = faiss.IndexFlatIP(dim)  # ponytail: exact IP; IVF if n >> 100k
        self.payloads: list[dict] = []
        if path:
            self._load()

    @property
    def ntotal(self) -> int:
        return int(self.index.ntotal)

    def add(self, vectors: list[list[float]], payloads: list[dict]) -> int:
        self.index.add(_normed(vectors))
        self.payloads.extend(payloads)
        self._save()
        return len(payloads)

    def search(
        self, vector: list[float], top_k: int, language: str | None = None
    ) -> list[tuple[float, dict]]:
        if self.ntotal == 0 or top_k <= 0:
            return []
        k = min(self.ntotal, top_k * 8 if language else top_k)
        scores, idxs = self.index.search(_normed(vector), k)
        hits: list[tuple[float, dict]] = []
        for score, i in zip(scores[0], idxs[0]):
            if i < 0:
                continue
            pl = self.payloads[int(i)]
            if language and pl.get("language") != language:
                continue
            hits.append((float(score), pl))
            if len(hits) >= top_k:
                break
        if not hits and language:
            return self.search(vector, top_k, language=None)
        return hits

    def _save(self) -> None:
        if not self.path:
            return
        self.path.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(self.path / "index.faiss"))
        (self.path / "payloads.json").write_text(
            json.dumps(self.payloads, ensure_ascii=False)
        )

    def _load(self) -> None:
        assert self.path is not None
        idx, pay = self.path / "index.faiss", self.path / "payloads.json"
        if not idx.exists() or not pay.exists():
            return
        self.index = faiss.read_index(str(idx))
        self.payloads = json.loads(pay.read_text())
        if self.index.d != self.dim or len(self.payloads) != self.index.ntotal:
            self.index = faiss.IndexFlatIP(self.dim)
            self.payloads = []


def get_store() -> FaissStore:
    global _store
    if _store is not None:
        return _store
    s = get_settings()
    path = None if s.faiss_in_memory else Path(s.faiss_path)
    _store = FaissStore(s.embed_dim, path)
    return _store


if __name__ == "__main__":
    st = FaissStore(3, None)
    st.add(
        [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        [
            {"chunk_id": "a", "text": "a", "language": "en"},
            {"chunk_id": "b", "text": "b", "language": "hi"},
        ],
    )
    hits = st.search([1.0, 0.0, 0.0], 1, language="en")
    assert hits[0][1]["chunk_id"] == "a"
    print("ok")
