from __future__ import annotations

import asyncio

from src.core.errors import RetrievalError, VectorStoreError
from src.core.interfaces import Retriever
from src.core.models import ChunkResult
from src.vector_store.base import Filters, VectorStore


class VectorRetriever(Retriever):
    """Dense retrieval through any VectorStore backend (runs off the event loop)."""

    def __init__(self, vector_store: VectorStore, top_k: int = 10, min_score: float = 0.0) -> None:
        self.vector_store = vector_store
        self.top_k = top_k
        self.min_score = min_score

    async def retrieve(
        self,
        query_embedding: list[float],
        top_k: int | None = None,
        filters: Filters | None = None,
        tag: str = "dense",
    ) -> list[ChunkResult]:
        k = top_k or self.top_k
        try:
            results = await asyncio.to_thread(
                self.vector_store.search, query_embedding, k, filters
            )
        except VectorStoreError:
            raise
        except Exception as exc:
            raise RetrievalError("Vector search failed", details={"error": str(exc)}) from exc
        out = [r for r in results if r.score >= self.min_score]
        for r in out:
            r.retrieval_methods = [tag]
        return out
