"""Retrieval-result cache. The key includes everything that can change the result,
including the vector-store version, so stale entries can never be served."""

from __future__ import annotations

from typing import Any

from src.cache.base import CacheStats, SqliteCache, stable_hash
from src.core.models import RetrievalTrace


def normalize_query(query: str) -> str:
    return " ".join(query.lower().split())


class RetrievalCache:
    def __init__(self, backend: SqliteCache, enabled: bool = True) -> None:
        self.backend = backend
        self.enabled = enabled

    @staticmethod
    def make_key(
        *, query: str, embedding_model: str, store_version: str, strategy: dict[str, Any],
        filters: dict | None, top_k: int, hyde: dict[str, Any], rerank: dict[str, Any],
    ) -> str:
        return stable_hash(
            "retrieval", normalize_query(query), embedding_model, store_version,
            strategy, filters or {}, top_k, hyde, rerank,
        )

    def get(self, key: str) -> RetrievalTrace | None:
        if not self.enabled:
            return None
        raw = self.backend.get_json(key)
        return RetrievalTrace.model_validate(raw) if raw else None

    def put(self, key: str, trace: RetrievalTrace) -> None:
        if self.enabled:
            self.backend.set_json(key, trace.model_dump(mode="json"))

    def invalidate(self, reason: str) -> int:
        return self.backend.clear(reason)

    def stats(self) -> CacheStats:
        return self.backend.stats()
