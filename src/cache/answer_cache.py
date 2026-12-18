"""Answer cache. Identity = query + exact evidence + memory + model + prompt version,
so an answer is only reused when it would be regenerated from identical inputs."""

from __future__ import annotations

from typing import Any

from src.cache.base import CacheStats, SqliteCache, stable_hash
from src.cache.retrieval_cache import normalize_query
from src.core.models import ChunkResult

PROMPT_VERSION = "v2"


class AnswerCache:
    def __init__(self, backend: SqliteCache, enabled: bool = True) -> None:
        self.backend = backend
        self.enabled = enabled

    @staticmethod
    def make_key(
        *, query: str, chunks: list[ChunkResult], store_version: str, llm_model: str,
        memory_fingerprint: str = "",
    ) -> str:
        evidence = [(c.chunk.id, stable_hash(c.chunk.text), c.chunk.page_num) for c in chunks]
        return stable_hash(
            "answer", normalize_query(query), evidence, store_version, llm_model,
            memory_fingerprint, PROMPT_VERSION,
        )

    def get(self, key: str) -> dict[str, Any] | None:
        return self.backend.get_json(key) if self.enabled else None

    def put(self, key: str, value: dict[str, Any]) -> None:
        if self.enabled:
            self.backend.set_json(key, value)

    def invalidate(self, reason: str) -> int:
        return self.backend.clear(reason)

    def stats(self) -> CacheStats:
        return self.backend.stats()
