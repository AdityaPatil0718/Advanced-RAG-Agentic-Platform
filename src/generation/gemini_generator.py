from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator

import google.generativeai as genai

from src.config.settings import settings
from src.core.errors import GenerationError, RateLimitError
from src.core.interfaces import Generator
from src.core.models import ChunkResult
from src.generation.caching import SemanticCache


class GeminiGenerator(Generator):
    def __init__(self):
        self.model_name = settings.LLM_MODEL
        self.cache = SemanticCache(
            capacity=settings.LLM_CACHE_SIZE,
            similarity_threshold=settings.LLM_CACHE_SIMILARITY,
        )
        self._model: genai.GenerativeModel | None = None
        self._retries = settings.MAX_RETRIES

    @property
    def model(self) -> genai.GenerativeModel:
        if self._model is None:
            self._model = genai.GenerativeModel(self.model_name)
        return self._model

    async def generate(
        self, query: str, context: list[ChunkResult]
    ) -> str:
        cached = self.cache.get(query)
        if cached is not None:
            return cached

        prompt = self._build_prompt(query, context)

        for attempt in range(self._retries):
            try:
                resp = await self.model.generate_content_async(prompt)
                answer = resp.text.strip()
                self.cache.set(query, answer)
                return answer
            except Exception as e:
                if "rate" in str(e).lower() or "quota" in str(e).lower():
                    await asyncio.sleep(2 ** attempt)
                    if attempt == self._retries - 1:
                        raise RateLimitError("Generation rate limit", details={"error": str(e)})
                else:
                    raise GenerationError("Generation failed", details={"error": str(e)})

        raise GenerationError("Generation failed after retries")

    async def generate_stream(
        self, query: str, context: list[ChunkResult]
    ) -> AsyncIterator[str]:
        prompt = self._build_prompt(query, context)

        try:
            resp = await self.model.generate_content_async(prompt, stream=True)
            async for chunk in resp:
                if chunk.text:
                    yield chunk.text
        except Exception as e:
            raise GenerationError("Streaming generation failed", details={"error": str(e)})

    def _build_prompt(self, query: str, context: list[ChunkResult]) -> str:
        context_parts = []
        for i, cr in enumerate(context, 1):
            src = cr.chunk.source
            page = cr.chunk.page_num
            context_parts.append(
                f"[Source: {src}, Page {page}, Relevance: {cr.relevance_score:.2f}]\n"
                f"{cr.chunk.text}"
            )

        context_str = "\n\n---\n\n".join(context_parts)

        return (
            "You are a precise document analysis assistant. Answer the user's "
            "question based ONLY on the provided context below.\n\n"
            "Requirements:\n"
            "- If the context lacks sufficient information, say so clearly\n"
            "- Cite sources and page numbers where relevant\n"
            "- Be comprehensive but concise\n"
            "- Use bullet points for structured answers\n\n"
            f"Context:\n{context_str}\n\n"
            f"Question: {query}\n\n"
            "Answer:"
        )
