from __future__ import annotations

import google.generativeai as genai

from src.config.settings import settings
from src.core.interfaces import Retriever
from src.core.models import ChunkResult


class MultiQueryExpansion:
    """Expands a user query into multiple sub-queries for better recall."""

    def __init__(self, model_name: str | None = None):
        self.model_name = model_name or settings.LLM_MODEL
        self._model: genai.GenerativeModel | None = None

    @property
    def model(self) -> genai.GenerativeModel:
        if self._model is None:
            self._model = genai.GenerativeModel(self.model_name)
        return self._model

    async def expand(self, query: str, num_queries: int = 3) -> list[str]:
        prompt = (
            f"You are a helpful assistant that generates varied re-phrasings "
            f"of a user's question to improve document retrieval. "
            f"Generate {num_queries} distinct versions of the question below. "
            f"Return one per line, numbered 1. 2. 3.\n\n"
            f"Original: {query}"
        )
        try:
            resp = await self.model.generate_content_async(prompt)
            text = resp.text.strip()
            lines = [
                line.split(". ", 1)[-1].strip()
                for line in text.split("\n")
                if line.strip() and line[0].isdigit()
            ]
            result = [query] + lines[:num_queries]
            return list(set(result))  # deduplicate
        except Exception:
            return [query]

    async def expand_and_retrieve(
        self, query: str, retriever: Retriever, query_embedding: list[float],
        top_k: int = 5, num_queries: int = 3,
    ) -> list[ChunkResult]:
        queries = await self.expand(query, num_queries)
        all_results: dict[str, ChunkResult] = {}

        for q in queries:
            from src.embedding.gemini_embedder import GeminiEmbedder
            embedder = GeminiEmbedder()
            q_emb = await embedder.embed_query(q)
            results = await retriever.retrieve(q_emb, top_k)

            for r in results:
                cid = r.chunk.id
                if cid not in all_results or r.score > all_results[cid].score:
                    all_results[cid] = r

        sorted_results = sorted(
            all_results.values(), key=lambda x: x.score, reverse=True
        )
        return sorted_results[:top_k]
