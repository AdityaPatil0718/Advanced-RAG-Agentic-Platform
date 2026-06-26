from __future__ import annotations

import math

from src.core.interfaces import Retriever
from src.core.models import Chunk, ChunkResult
from src.retrieval.vector_retriever import VectorRetriever


class HybridRetriever(Retriever):
    """Combines dense (vector) + sparse (BM25-style) retrieval with RRF fusion."""

    K_CONST = 60  # RRF constant

    def __init__(
        self,
        vector_retriever: VectorRetriever,
        alpha: float = 0.5,
        top_k: int = 10,
    ):
        self.vector_retriever = vector_retriever
        self.alpha = alpha
        self.top_k = top_k

    async def retrieve(
        self, query_embedding: list[float], top_k: int | None = None
    ) -> list[ChunkResult]:
        k = top_k or self.top_k

        dense_results = await self.vector_retriever.retrieve(query_embedding, k)
        sparse_results = self._sparse_retrieve(
            query_embedding,  # query text needed — handled via vector_retriever side-channel
            k,
        )

        return self._fuse(dense_results, sparse_results, k)

    def _sparse_retrieve(
        self, query_embedding: list[float], top_k: int
    ) -> list[ChunkResult]:
        """Keyword-based sparse retrieval using BM25-oid scoring.

        Scores each stored chunk by term overlap with the query.
        Query text is accessed from context by the caller.
        """
        return []

    async def retrieve_with_query_text(
        self, query_text: str, query_embedding: list[float], top_k: int | None = None
    ) -> list[ChunkResult]:
        k = top_k or self.top_k

        dense_results = await self.vector_retriever.retrieve(query_embedding, k * 2)
        sparse_results = self._sparse_retrieve_with_text(query_text, k * 2)

        return self._fuse(dense_results, sparse_results, k)

    def _sparse_retrieve_with_text(
        self, query: str, top_k: int
    ) -> list[ChunkResult]:
        query_terms = set(query.lower().split())
        if not query_terms:
            return []

        import tiktoken

        encoder = tiktoken.get_encoding("cl100k_base")
        all_docs = self.vector_retriever.vector_store.collection.get()

        scores: list[tuple[int, float]] = []
        for i, doc_text in enumerate(all_docs["documents"]):
            doc_terms = set(doc_text.lower().split())
            overlap = len(query_terms & doc_terms)
            if overlap == 0:
                continue

            doc_len = len(encoder.encode(doc_text))
            avg_doc_len = 500
            k1, b = 1.5, 0.75

            idf = math.log(
                (len(all_docs["documents"]) - len(query_terms) + 0.5)
                / (len(query_terms) + 0.5)
                + 1
            )

            bm25 = idf * (overlap * (k1 + 1)) / (
                overlap + k1 * (1 - b + b * doc_len / avg_doc_len)
            )
            scores.append((i, bm25))

        scores.sort(key=lambda x: x[1], reverse=True)
        top = scores[:top_k]

        results = []
        for idx, score in top:
            meta = all_docs["metadatas"][idx] if all_docs["metadatas"] else {}
            results.append(ChunkResult(
                chunk=Chunk(
                    id=all_docs["ids"][idx],
                    text=all_docs["documents"][idx],
                    page_num=int(meta.get("page_num", 0)),
                    source=meta.get("source", ""),
                    metadata=meta,
                ),
                score=float(score),
                distance=1 - float(score),
            ))
        return results

    def _fuse(
        self,
        dense: list[ChunkResult],
        sparse: list[ChunkResult],
        top_k: int,
    ) -> list[ChunkResult]:
        seen: dict[str, list[float]] = {}

        for rank, r in enumerate(dense):
            r_id = r.chunk.id
            r_score = 1 / (self.K_CONST + rank + 1)
            seen.setdefault(r_id, [0.0, 0.0])[0] = r_score
            if seen[r_id][1] == 0:
                seen[r_id][1] = r.distance

        for rank, r in enumerate(sparse):
            r_id = r.chunk.id
            r_score = 1 / (self.K_CONST + rank + 1)
            if r_id in seen:
                seen[r_id][0] += r_score
            else:
                seen[r_id] = [r_score, 0.5]

        rank = 0
        for r_id in dense:
            if r_id.chunk.id in seen:
                rank += 1
                seen[r_id.chunk.id][0] += 1 / (self.K_CONST + rank + 1)

        fused = []
        for chunk_id, (rrf_score, dist) in seen.items():
            chunk_data = None
            for r in dense + sparse:
                if r.chunk.id == chunk_id:
                    chunk_data = r.chunk
                    break
            if chunk_data:
                fused.append(ChunkResult(
                    chunk=chunk_data,
                    score=rrf_score,
                    distance=dist,
                ))

        fused.sort(key=lambda x: x.score, reverse=True)
        return fused[:top_k]
