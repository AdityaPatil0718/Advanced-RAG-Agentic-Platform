"""Retrieval orchestration: HyDE, multi-query, dense + BM25, fusion, reranking."""

from __future__ import annotations

import asyncio
import time
from typing import Any

from src.cache.retrieval_cache import RetrievalCache
from src.config.app_config import RetrievalConfig
from src.core.interfaces import Embedder, Reranker
from src.core.models import ChunkResult, RetrievalTrace
from src.monitoring.logger import logger
from src.monitoring.metrics_collector import metrics
from src.retrieval.bm25_retriever import BM25Retriever
from src.retrieval.fusion import reciprocal_rank_fusion, weighted_fusion
from src.retrieval.hyde import HyDEGenerator
from src.retrieval.multi_query import MultiQueryExpansion
from src.retrieval.query_processor import preprocess_query
from src.retrieval.vector_retriever import VectorRetriever
from src.vector_store.base import Filters, VectorStore


class RetrievalPipeline:
    def __init__(
        self,
        store: VectorStore,
        embedder: Embedder,
        *,
        hyde: HyDEGenerator | None = None,
        multi_query: MultiQueryExpansion | None = None,
        reranker: Reranker | None = None,
        cache: RetrievalCache | None = None,
        bm25: BM25Retriever | None = None,
        max_query_chars: int = 4000,
    ) -> None:
        self.store = store
        self.embedder = embedder
        self.hyde = hyde
        self.multi_query = multi_query
        self.reranker = reranker
        self.cache = cache
        self.dense = VectorRetriever(store)
        self.bm25 = bm25 or BM25Retriever(store)
        self.max_query_chars = max_query_chars

    @staticmethod
    def _strategy_sig(cfg: RetrievalConfig) -> dict[str, Any]:
        return {
            "dense": cfg.dense_enabled, "bm25": cfg.bm25_enabled, "fusion": cfg.fusion,
            "rrf_k": cfg.rrf_k, "dense_weight": cfg.dense_weight,
            "dense_k": cfg.dense_k, "bm25_k": cfg.bm25_k, "candidate_k": cfg.candidate_k,
            "mq": cfg.num_query_variants if cfg.multi_query_enabled else 0,
            "min_dense": cfg.min_dense_score,
        }

    async def retrieve(
        self, query: str, cfg: RetrievalConfig, filters: Filters | None = None
    ) -> RetrievalTrace:
        q = preprocess_query(query, self.max_query_chars)
        trace = RetrievalTrace(
            original_query=query, search_query=q, store_version=self.store.version,
            config_signature=str(self._strategy_sig(cfg)),
        )
        key = None
        if self.cache is not None:
            key = RetrievalCache.make_key(
                query=q, embedding_model=self.embedder.model_name,
                store_version=self.store.version, strategy=self._strategy_sig(cfg),
                filters=filters, top_k=cfg.top_k,
                hyde={"on": cfg.hyde_enabled},
                rerank={"on": cfg.rerank_enabled, "who": getattr(self.reranker, "name", "")},
            )
            hit = self.cache.get(key)
            if hit is not None:
                hit.cache_hit = True
                return hit

        t0 = time.perf_counter()
        lat = trace.latency_ms
        self.dense.min_score = cfg.min_dense_score

        queries = [q]
        if cfg.multi_query_enabled and self.multi_query:
            t = time.perf_counter()
            try:
                queries = await self.multi_query.expand(q, cfg.num_query_variants)
            except Exception as exc:
                self._fallback(trace, f"Multi-query expansion failed; using the original query only ({exc})")
            lat["multi_query"] = (time.perf_counter() - t) * 1000
        trace.variants = queries[1:]

        hyde_task = None
        if cfg.hyde_enabled and self.hyde:
            hyde_task = asyncio.create_task(self._hyde(q, cfg, filters, trace))

        t = time.perf_counter()
        rankings: dict[str, list[ChunkResult]] = {}
        weights: dict[str, float] = {}
        if cfg.dense_enabled:
            vecs = await asyncio.gather(*[self.embedder.embed_query(x) for x in queries])
            lat["embedding"] = (time.perf_counter() - t) * 1000
            t = time.perf_counter()
            dense_lists = await asyncio.gather(*[
                self.dense.retrieve(v, cfg.dense_k, filters, tag="dense" if i == 0 else f"dense:v{i}")
                for i, v in enumerate(vecs)
            ])
            lat["dense"] = (time.perf_counter() - t) * 1000
            trace.dense_results = dense_lists[0]
            for i, lst in enumerate(dense_lists):
                rankings[f"dense:{i}"] = lst
                weights[f"dense:{i}"] = cfg.dense_weight / len(dense_lists)
        if cfg.bm25_enabled:
            t = time.perf_counter()
            bm = await asyncio.gather(*[
                asyncio.to_thread(self.bm25.retrieve, x, cfg.bm25_k, filters) for x in queries
            ])
            lat["bm25"] = (time.perf_counter() - t) * 1000
            trace.bm25_results = bm[0]
            for i, lst in enumerate(bm):
                rankings[f"bm25:{i}"] = lst
                weights[f"bm25:{i}"] = (1 - cfg.dense_weight) / len(bm)

        if hyde_task is not None:
            hyde_results = await hyde_task
            if hyde_results:
                trace.hyde_results = hyde_results
                rankings["hyde"] = hyde_results
                weights["hyde"] = cfg.dense_weight / max(1, len(queries))

        t = time.perf_counter()
        if len(rankings) == 1:
            fused = next(iter(rankings.values()))
        elif cfg.fusion == "weighted":
            fused = weighted_fusion(rankings, weights)
        else:
            fused = reciprocal_rank_fusion(rankings, k=cfg.rrf_k)
        lat["fusion"] = (time.perf_counter() - t) * 1000
        trace.fused_results = fused[: max(cfg.candidate_k, cfg.top_k)]

        candidates = trace.fused_results
        if cfg.rerank_enabled and self.reranker and candidates:
            outcome = await self.reranker.rerank(q, candidates, cfg.top_k)
            lat["rerank"] = outcome.latency_ms
            trace.reranked = outcome.reranked
            if outcome.fallback_reason:
                self._fallback(trace, outcome.fallback_reason)
            trace.reranked_results = outcome.results if outcome.reranked else []
            trace.final = outcome.results
        else:
            if cfg.rerank_enabled and not self.reranker:
                self._fallback(trace, "Reranking enabled but no reranker configured")
            trace.final = candidates[: cfg.top_k]

        lat["total"] = (time.perf_counter() - t0) * 1000
        metrics.record_latency("retrieval", lat["total"])
        if key and self.cache is not None and not any("failed" in f.lower() for f in trace.fallbacks):
            self.cache.put(key, trace)  # never cache a degraded result
        return trace

    async def _hyde(
        self, q: str, cfg: RetrievalConfig, filters: Filters | None, trace: RetrievalTrace
    ) -> list[ChunkResult]:
        t = time.perf_counter()
        try:
            assert self.hyde is not None
            text = await self.hyde.generate(q)
            trace.hyde_text = text
            vec = await self.embedder.embed(text)
            return await self.dense.retrieve(vec, cfg.dense_k, filters, tag="hyde")
        except Exception as exc:
            self._fallback(trace, f"HyDE failed; continuing without it ({exc})")
            return []
        finally:
            trace.latency_ms["hyde"] = (time.perf_counter() - t) * 1000

    @staticmethod
    def _fallback(trace: RetrievalTrace, message: str) -> None:
        trace.fallbacks.append(message)
        metrics.record_event("fallback", message[:200])
        logger.warning("Retrieval fallback", reason=message[:200])
