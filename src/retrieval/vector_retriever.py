from __future__ import annotations

from src.core.errors import RetrievalError
from src.core.interfaces import Retriever
from src.core.models import Chunk, ChunkResult
from src.vector_store import VectorStore


class VectorRetriever(Retriever):
    def __init__(self, vector_store: VectorStore, top_k: int = 10):
        self.vector_store = vector_store
        self.top_k = top_k

    async def retrieve(
        self, query_embedding: list[float], top_k: int | None = None
    ) -> list[ChunkResult]:
        k = top_k or self.top_k
        try:
            results = self.vector_store.search(query_embedding, k)
        except Exception as e:
            raise RetrievalError("Vector search failed", details={"error": str(e)})

        chunk_results = []
        for r in results:
            chunk = Chunk(
                id=r["id"],
                document_id=r["metadata"].get("document_id", ""),
                text=r["text"],
                page_num=int(r["metadata"].get("page_num", 0)),
                source=r["metadata"].get("source", ""),
                has_images=r["metadata"].get("has_images", "False") == "True",
                metadata=r["metadata"],
            )
            chunk_results.append(ChunkResult(
                chunk=chunk,
                score=1 - r.get("distance", 1),
                distance=r.get("distance", 1),
            ))

        return chunk_results
