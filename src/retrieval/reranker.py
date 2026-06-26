from __future__ import annotations

import google.generativeai as genai

from src.config.settings import settings
from src.core.interfaces import Reranker
from src.core.models import ChunkResult


class LLMReranker(Reranker):
    """Lightweight re-ranker using Gemini to score chunk relevance."""

    def __init__(self, model_name: str | None = None):
        self.model_name = model_name or settings.RERANKING_MODEL
        self._model: genai.GenerativeModel | None = None

    @property
    def model(self) -> genai.GenerativeModel:
        if self._model is None:
            self._model = genai.GenerativeModel(self.model_name)
        return self._model

    async def rerank(
        self, query: str, chunks: list[ChunkResult], top_k: int = 5
    ) -> list[ChunkResult]:
        if not chunks:
            return []

        batch_size = 10
        scored_chunks: list[ChunkResult] = []

        for i in range(0, len(chunks), batch_size):
            batch = chunks[i : i + batch_size]
            batch_scores = await self._score_batch(query, batch)
            scored_chunks.extend(batch_scores)

        scored_chunks.sort(key=lambda x: x.relevance_score, reverse=True)
        return scored_chunks[:top_k]

    async def _score_batch(
        self, query: str, chunks: list[ChunkResult]
    ) -> list[ChunkResult]:
        prompt_parts = [
            "You are a relevance judge. Rate how relevant each text is to the query.\n"
            f"Query: {query}\n\n"
            "Rate each passage from 0.0 (not relevant) to 1.0 (highly relevant).\n\n"
        ]

        for i, cr in enumerate(chunks):
            prompt_parts.append(f"Passage {i+1}: {cr.chunk.text[:500]}\n")

        prompt_parts.append(
            "\nRespond with one score per line: 'Passage X: 0.XX'"
        )

        try:
            resp = await self.model.generate_content_async("".join(prompt_parts))
            text = resp.text.strip()

            for line in text.split("\n"):
                line = line.strip()
                if "Passage" in line and ":" in line:
                    try:
                        idx_part = line.split(":")[0].replace("Passage", "").strip()
                        idx = int(idx_part) - 1
                        score_str = line.split(":")[-1].strip()
                        score = float(score_str)
                        if 0 <= idx < len(chunks):
                            chunks[idx].relevance_score = max(0, min(1, score))
                    except (ValueError, IndexError):
                        continue
        except Exception:
            pass

        for cr in chunks:
            if cr.relevance_score == 0:
                cr.relevance_score = cr.score

        return chunks
