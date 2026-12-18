from __future__ import annotations

from src.core.interfaces import Embedder
from src.memory.memory_store import MemoryStore, SummaryHit


class MemoryRetriever:
    """Finds relevant summaries from the user's *other* sessions. Unrelated history is
    excluded by a similarity floor."""

    def __init__(self, store: MemoryStore, embedder: Embedder) -> None:
        self.store = store
        self.embedder = embedder

    async def retrieve(
        self, user_id: str, session_id: str, query: str, top_k: int, min_similarity: float
    ) -> list[SummaryHit]:
        if top_k <= 0:
            return []
        vec = await self.embedder.embed_query(query)
        return self.store.search_summaries(
            user_id, vec, top_k=top_k, min_similarity=min_similarity, exclude_session=session_id
        )
