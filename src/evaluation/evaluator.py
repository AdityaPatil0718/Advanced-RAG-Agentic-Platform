from __future__ import annotations

import asyncio
import time
from typing import Any

import google.generativeai as genai

from src.config.settings import settings
from src.core.models import EvaluationResult
from src.monitoring.logger import logger


class Evaluator:
    """RAG evaluation harness computing faithfulness, relevancy, precision, recall."""

    def __init__(self, model_name: str | None = None):
        self.model_name = model_name or settings.EVAL_LLM_MODEL
        self._model: genai.GenerativeModel | None = None

    @property
    def model(self) -> genai.GenerativeModel:
        if self._model is None:
            self._model = genai.GenerativeModel(self.model_name)
        return self._model

    async def evaluate(
        self,
        query: str,
        answer: str,
        context: list[str],
        ground_truth: str | None = None,
    ) -> EvaluationResult:
        start = time.perf_counter()

        faithfulness_task = self._score_faithfulness(answer, context)
        relevancy_task = self._score_answer_relevancy(query, answer)
        precision_task = self._score_context_precision(query, context)
        recall_task = (
            self._score_context_recall(query, context, ground_truth) if ground_truth else None
        )

        results = await asyncio.gather(
            faithfulness_task,
            relevancy_task,
            precision_task,
            *(recall_task for _ in [0] if recall_task),
        )

        latency = (time.perf_counter() - start) * 1000

        return EvaluationResult(
            query=query,
            answer=answer,
            ground_truth=ground_truth,
            faithfulness=results[0],
            answer_relevancy=results[1],
            context_precision=results[2],
            context_recall=results[3] if len(results) > 3 and recall_task else 0.0,
            latency_ms=latency,
        )

    async def _score_faithfulness(self, answer: str, context: list[str]) -> float:
        context_str = "\n".join(context[:3])
        prompt = (
            f"Context:\n{context_str}\n\n"
            f"Answer:\n{answer}\n\n"
            "Score the faithfulness of the answer to the context from 0.0 to 1.0. "
            "Consider: Are all claims in the answer supported by the context? "
            "Are there any hallucinated facts?\n"
            "Respond with ONLY a number between 0.0 and 1.0:"
        )
        try:
            resp = await self.model.generate_content_async(prompt)
            return max(0.0, min(1.0, float(resp.text.strip())))
        except Exception:
            return 0.5

    async def _score_answer_relevancy(self, query: str, answer: str) -> float:
        prompt = (
            f"Question:\n{query}\n\n"
            f"Answer:\n{answer}\n\n"
            "Score how relevant the answer is to the question from 0.0 to 1.0. "
            "Consider: Does the answer directly address the question? "
            "Is the information provided useful and on-topic?\n"
            "Respond with ONLY a number between 0.0 and 1.0:"
        )
        try:
            resp = await self.model.generate_content_async(prompt)
            return max(0.0, min(1.0, float(resp.text.strip())))
        except Exception:
            return 0.5

    async def _score_context_precision(self, query: str, context: list[str]) -> float:
        prompt = (
            f"Question:\n{query}\n\n"
            f"Retrieved Context:\n{''.join(context[:5])}\n\n"
            "Score the precision of the retrieved context from 0.0 to 1.0. "
            "Consider: What fraction of the retrieved context is actually relevant "
            "to answering the question? Higher means less irrelevant information.\n"
            "Respond with ONLY a number between 0.0 and 1.0:"
        )
        try:
            resp = await self.model.generate_content_async(prompt)
            return max(0.0, min(1.0, float(resp.text.strip())))
        except Exception:
            return 0.5

    async def _score_context_recall(
        self, query: str, context: list[str], ground_truth: str
    ) -> float:
        prompt = (
            f"Question:\n{query}\n\n"
            f"Ground Truth Answer:\n{ground_truth}\n\n"
            f"Retrieved Context:\n{''.join(context[:5])}\n\n"
            "Score the recall of the retrieved context from 0.0 to 1.0. "
            "Consider: What fraction of the information needed to answer the question "
            "is present in the retrieved context? Higher means less missing information.\n"
            "Respond with ONLY a number between 0.0 and 1.0:"
        )
        try:
            resp = await self.model.generate_content_async(prompt)
            return max(0.0, min(1.0, float(resp.text.strip())))
        except Exception:
            return 0.5

    async def evaluate_batch(
        self, requests: list[tuple[str, str, list[str], str | None]]
    ) -> list[EvaluationResult]:
        tasks = [self.evaluate(q, a, ctx, gt) for q, a, ctx, gt in requests]
        return await asyncio.gather(*tasks, return_exceptions=False)

    async def evaluate_pipeline(
        self,
        pipeline: Any,
        queries: list[str],
        ground_truths: list[str | None] | None = None,
    ) -> list[EvaluationResult]:
        results = []
        for i, query in enumerate(queries):
            resp = await pipeline.aquery(query)
            gt = ground_truths[i] if ground_truths else None
            context_texts = [c.chunk.text for c in resp.chunks]

            result = await self.evaluate(query, resp.answer, context_texts, gt)
            results.append(result)
            logger.info(
                "Evaluated query",
                extra={
                    "query": query[:50],
                    "faithfulness": f"{result.faithfulness:.2f}",
                    "relevancy": f"{result.answer_relevancy:.2f}",
                },
            )
        return results
