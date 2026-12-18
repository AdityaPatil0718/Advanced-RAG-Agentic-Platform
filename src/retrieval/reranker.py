from __future__ import annotations

import json
import re
import time

from src.core.interfaces import LLMClient, Reranker
from src.core.models import ChunkResult, RerankOutcome
from src.monitoring.logger import logger
from src.monitoring.metrics_collector import metrics

BATCH_SIZE = 10
PASSAGE_CHARS = 700

PROMPT = (
    "You are a relevance judge for a retrieval system. For each passage, rate how well it helps "
    "answer the query from 0.0 (irrelevant) to 1.0 (directly answers).\n"
    'Return ONLY JSON: {{"scores": [{{"id": <passage number>, "score": <0.0-1.0>}}, ...]}} '
    "with one entry per passage.\n\nQuery: {query}\n\n{passages}"
)


def _parse_scores(raw: str, n: int) -> dict[int, float]:
    raw = re.sub(r"^```(?:json)?|```$", "", raw.strip(), flags=re.M).strip()
    data = json.loads(raw)
    items = data.get("scores", data) if isinstance(data, dict) else data
    scores: dict[int, float] = {}
    for item in items:
        idx = int(item["id"]) - 1
        val = float(item["score"])
        if 0 <= idx < n and 0.0 <= val <= 1.0:
            scores[idx] = val
    return scores


class LLMReranker(Reranker):
    """Gemini-based pointwise reranker.

    Retrieval scores are never overwritten: ``rerank_score`` is stored
    separately. Passages the LLM could not score are *not* given invented
    scores - they are ranked after scored ones and flagged, and a total
    failure returns the original order with ``reranked=False`` and a reason.
    """

    name = "gemini-llm"

    def __init__(self, llm: LLMClient) -> None:
        self.llm = llm

    async def rerank(
        self, query: str, chunks: list[ChunkResult], top_k: int = 5
    ) -> RerankOutcome:
        start = time.perf_counter()
        if not chunks:
            return RerankOutcome(reranker=self.name)

        work = [c.model_copy(deep=True) for c in chunks]
        errors: list[str] = []
        for i in range(0, len(work), BATCH_SIZE):
            batch = work[i : i + BATCH_SIZE]
            try:
                scores = await self._score_batch(query, batch)
            except Exception as exc:
                errors.append(f"batch {i // BATCH_SIZE + 1}: {type(exc).__name__}: {str(exc)[:120]}")
                continue
            for idx, val in scores.items():
                batch[idx].rerank_score = val
                batch[idx].relevance_score = val
                batch[idx].reranked = True

        scored = [c for c in work if c.rerank_score is not None]
        latency = (time.perf_counter() - start) * 1000
        metrics.record_latency("rerank", latency)

        if not scored:
            reason = "Reranking failed; showing retrieval order. " + "; ".join(errors or ["no scores returned"])
            logger.warning("Rerank fallback", reason=reason[:200])
            metrics.record_error("rerank", reason)
            metrics.incr("rerank.fallbacks")
            return RerankOutcome(
                results=chunks[:top_k], reranked=False, fallback_reason=reason,
                scored=0, total=len(chunks), latency_ms=latency, reranker=self.name,
            )

        unscored = [c for c in work if c.rerank_score is None]
        scored.sort(key=lambda c: (-(c.rerank_score or 0.0), -c.score))
        reason = ""
        if unscored:
            reason = f"{len(unscored)} of {len(work)} passages could not be scored and were ranked last"
            logger.warning("Partial rerank", reason=reason)
            metrics.incr("rerank.partial")
        return RerankOutcome(
            results=(scored + unscored)[:top_k], reranked=True, fallback_reason=reason,
            scored=len(scored), total=len(work), latency_ms=latency, reranker=self.name,
        )

    async def _score_batch(self, query: str, batch: list[ChunkResult]) -> dict[int, float]:
        passages = "\n\n".join(
            f"Passage {i + 1}: {cr.chunk.text[:PASSAGE_CHARS]}" for i, cr in enumerate(batch)
        )
        raw = await self.llm.generate(
            PROMPT.format(query=query, passages=passages),
            temperature=0.0, json_mode=True, purpose="rerank",
        )
        return _parse_scores(raw, len(batch))
