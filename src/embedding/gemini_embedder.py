from __future__ import annotations

import asyncio

import google.generativeai as genai

from src.config.settings import settings
from src.core.errors import EmbeddingError, RateLimitError
from src.core.interfaces import Embedder
from src.embedding.cache import EmbeddingCache


class GeminiEmbedder(Embedder):
    def __init__(self):
        self.model_name = settings.EMBEDDING_MODEL
        self.cache = EmbeddingCache(settings.EMBEDDING_CACHE_SIZE)
        self._semaphore = asyncio.Semaphore(5)
        self._retries = settings.MAX_RETRIES

    async def embed(self, text: str) -> list[float]:
        cached = self.cache.get(text)
        if cached is not None:
            return cached

        for attempt in range(self._retries):
            try:
                async with self._semaphore:
                    result = genai.embed_content(
                        model=self.model_name,
                        content=text,
                        task_type="retrieval_document",
                    )
                embedding = result["embedding"]
                self.cache.set(text, embedding)
                return embedding
            except Exception as e:
                if "rate" in str(e).lower() or "quota" in str(e).lower():
                    await asyncio.sleep(2 ** attempt)
                    if attempt == self._retries - 1:
                        raise RateLimitError(
                            "Gemini rate limit exceeded", details={"error": str(e)}
                        )
                else:
                    raise EmbeddingError("Embedding failed", details={"error": str(e)})

        raise EmbeddingError("Embedding failed after retries")

    async def embed_batch(self, texts: list[str]) -> list[list[float]]:
        uncached_indices: list[int] = []
        uncached_texts: list[str] = []
        results: list[list[float] | None] = [None] * len(texts)

        for i, t in enumerate(texts):
            cached = self.cache.get(t)
            if cached is not None:
                results[i] = cached
            else:
                uncached_indices.append(i)
                uncached_texts.append(t)

        if uncached_texts:
            for attempt in range(self._retries):
                try:
                    async with self._semaphore:
                        batch_result = genai.embed_content(
                            model=self.model_name,
                            content=uncached_texts,
                            task_type="retrieval_document",
                        )
                    embeddings = batch_result["embedding"]
                    for idx, emb in zip(uncached_indices, embeddings):
                        results[idx] = emb
                        self.cache.set(texts[idx], emb)
                    break
                except Exception as e:
                    if "rate" in str(e).lower() or "quota" in str(e).lower():
                        await asyncio.sleep(2 ** attempt)
                    else:
                        raise EmbeddingError("Batch embedding failed", details={"error": str(e)})

        return [r for r in results if r is not None]

    async def embed_query(self, query: str) -> list[float]:
        for attempt in range(self._retries):
            try:
                async with self._semaphore:
                    result = genai.embed_content(
                        model=self.model_name,
                        content=query,
                        task_type="retrieval_query",
                    )
                return result["embedding"]
            except Exception as e:
                if "rate" in str(e).lower() or "quota" in str(e).lower():
                    await asyncio.sleep(2 ** attempt)
                else:
                    raise EmbeddingError("Query embedding failed", details={"error": str(e)})
        raise EmbeddingError("Query embedding failed after retries")
