from __future__ import annotations

import google.generativeai as genai

from src.config.settings import settings


class QueryOptimizer:
    """Optimises user queries for better retrieval."""

    def __init__(self, model_name: str | None = None):
        self.model_name = model_name or settings.LLM_MODEL
        self._model: genai.GenerativeModel | None = None

    @property
    def model(self) -> genai.GenerativeModel:
        if self._model is None:
            self._model = genai.GenerativeModel(self.model_name)
        return self._model

    async def expand_query(self, query: str) -> str:
        prompt = (
            "Rewrite the following question to be more specific and "
            "search-engine friendly for retrieving relevant documents:\n\n"
            f"{query}\n\n"
            "Rewritten query:"
        )
        try:
            resp = await self.model.generate_content_async(prompt)
            return resp.text.strip()
        except Exception:
            return query

    async def extract_keywords(self, query: str) -> list[str]:
        prompt = (
            "Extract 3-5 key search terms from this question:\n\n"
            f"{query}\n\n"
            "Return as a comma-separated list:"
        )
        try:
            resp = await self.model.generate_content_async(prompt)
            keywords = [k.strip() for k in resp.text.split(",") if k.strip()]
            return keywords[:5]
        except Exception:
            return [query]

    async def decompose(self, query: str) -> list[str]:
        prompt = (
            "Break down the following complex question into 2-3 simpler "
            "sub-questions that together cover the full scope. "
            "Return one per line, numbered.\n\n"
            f"{query}"
        )
        try:
            resp = await self.model.generate_content_async(prompt)
            sub_queries = [
                line.split(". ", 1)[-1].strip()
                for line in resp.text.strip().split("\n")
                if line.strip() and line[0].isdigit()
            ]
            return sub_queries[:3]
        except Exception:
            return [query]

    async def detect_intent(self, query: str) -> str:
        prompt = (
            "Classify the intent of this question into exactly one of:\n"
            "- FACTUAL (seeking specific facts, data, definitions)\n"
            "- SUMMARY (seeking overview or summary)\n"
            "- COMPARISON (comparing multiple items)\n"
            "- PROCEDURAL (how-to, steps, process)\n"
            "- ANALYTICAL (analysis, interpretation, reasoning)\n\n"
            f"Question: {query}\n\n"
            "Intent:"
        )
        try:
            resp = await self.model.generate_content_async(prompt)
            return resp.text.strip()
        except Exception:
            return "FACTUAL"
