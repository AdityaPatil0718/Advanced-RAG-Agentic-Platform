from __future__ import annotations

import asyncio

import google.generativeai as genai

from src.cache.embedding_cache import EmbeddingCache
from src.config.settings import settings
from src.core.async_utils import async_retry, is_transient_api_error
from src.core.errors import EmbeddingError, RateLimitError
from src.core.interfaces import Embedder
from src.monitoring.metrics_collector import metrics


class GeminiEmbedder(Embedder):
    """Gemini embeddings: batched, cached, retried, and non-blocking.

    ``genai.embed_content`` is synchronous, so calls run in a worker thread.
    """

    def __init__(self, cache: EmbeddingCache | None = None) -> None:
        self.model_name = settings.EMBEDDING_MODEL
        self.cache = cache or EmbeddingCache(settings.EMBEDDING_CACHE_SIZE)
        self._semaphore: asyncio.Semaphore | None = None
        self._retries = settings.MAX_RETRIES
        self._batch = max(1, settings.EMBEDDING_BATCH_SIZE)

    @property
    def semaphore(self) -> asyncio.Semaphore:
        # Created lazily so it binds to the running loop.
        if self._semaphore is None:
            self._semaphore = asyncio.Semaphore(5)
        return self._semaphore

    async def _call(self, content: str | list[str], task_type: str) -> list:
        async def _once() -> list:
            async with self.semaphore:
                result = await asyncio.to_thread(
                    genai.embed_content,
                    model=self.model_name,
                    content=content,
                    task_type=task_type,
                )
            return result["embedding"]

        try:
            with metrics.timer("embedding"):
                out = await async_retry(
                    _once, retries=self._retries, retry_on=is_transient_api_error
                )
            metrics.incr("embedding.requests")
            return out
        except Exception as exc:
            metrics.record_error("embedding", str(exc))
            msg = str(exc).lower()
            if "rate" in msg or "quota" in msg:
                raise RateLimitError("Gemini rate limit exceeded", details={"error": str(exc)}) from exc
            raise EmbeddingError("Embedding failed", details={"error": str(exc)}) from exc

    async def _embed_many(self, texts: list[str], task_type: str) -> list[list[float]]:
        results: list[list[float] | None] = [None] * len(texts)
        missing: list[int] = []
        for i, t in enumerate(texts):
            cached = self.cache.get(t, model=self.model_name, task=task_type)
            if cached is not None:
                results[i] = cached
            else:
                missing.append(i)

        for start in range(0, len(missing), self._batch):
            idxs = missing[start : start + self._batch]
            batch_texts = [texts[i] for i in idxs]
            embeddings = await self._call(batch_texts, task_type)
            if len(embeddings) != len(batch_texts):
                raise EmbeddingError(
                    "Embedding API returned a different number of vectors than requested",
                    details={"requested": len(batch_texts), "returned": len(embeddings)},
                )
            for i, emb in zip(idxs, embeddings, strict=True):
                results[i] = list(emb)
                self.cache.set(texts[i], list(emb), model=self.model_name, task=task_type)

        return [r for r in results if r is not None]

    async def embed(self, text: str) -> list[float]:
        return (await self._embed_many([text], "retrieval_document"))[0]

    async def embed_batch(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        return await self._embed_many(texts, "retrieval_document")

    async def embed_query(self, query: str) -> list[float]:
        return (await self._embed_many([query], "retrieval_query"))[0]
