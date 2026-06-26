from __future__ import annotations

import google.generativeai as genai

from src.config.settings import settings
from src.core.models import ChunkResult


class ContextCompressor:
    """Compresses retrieved context by removing redundancy and summarising."""

    def __init__(self, model_name: str | None = None):
        self.model_name = model_name or settings.LLM_MODEL
        self._model: genai.GenerativeModel | None = None

    @property
    def model(self) -> genai.GenerativeModel:
        if self._model is None:
            self._model = genai.GenerativeModel(self.model_name)
        return self._model

    async def compress(
        self, query: str, chunks: list[ChunkResult], max_chunks: int = 5
    ) -> list[ChunkResult]:
        if len(chunks) <= max_chunks:
            return chunks

        merged = self._merge_adjacent_chunks(chunks, max_chunks)
        return merged

    def _merge_adjacent_chunks(
        self, chunks: list[ChunkResult], target: int
    ) -> list[ChunkResult]:
        if len(chunks) <= target:
            return chunks

        merged: list[ChunkResult] = []
        i = 0

        while i < len(chunks):
            if len(merged) < target - 1 and i < len(chunks) - 1:
                combined = chunks[i].chunk.text + "\n" + chunks[i + 1].chunk.text
                combined_score = max(chunks[i].score, chunks[i + 1].score)
                combined_distance = min(chunks[i].distance, chunks[i + 1].distance)

                new_chunk = chunks[i].chunk.model_copy(deep=True)
                new_chunk.text = combined
                new_chunk.tokens = len(
                    __import__("tiktoken").get_encoding("cl100k_base").encode(combined)
                )

                merged.append(ChunkResult(
                    chunk=new_chunk,
                    score=combined_score,
                    distance=combined_distance,
                ))
                i += 2
            else:
                merged.append(chunks[i])
                i += 1

        return merged

    async def extractive_compress(
        self, query: str, chunk: ChunkResult
    ) -> ChunkResult:
        prompt = (
            "Extract only the sentences relevant to this query "
            f"from the passage below. Return ONLY the extracted sentences.\n\n"
            f"Query: {query}\n\n"
            f"Passage:\n{chunk.chunk.text}"
        )
        try:
            resp = await self.model.generate_content_async(prompt)
            compressed = resp.text.strip()
            if compressed:
                chunk.chunk.text = compressed
                chunk.chunk.tokens = len(
                    __import__("tiktoken").get_encoding("cl100k_base").encode(compressed)
                )
        except Exception:
            pass

        return chunk
