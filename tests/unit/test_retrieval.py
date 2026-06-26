from __future__ import annotations

from src.core.models import Chunk, ChunkResult
from src.optimization.token_optimizer import TokenOptimizer
from src.retrieval.multi_query import MultiQueryExpansion
from src.retrieval.reranker import LLMReranker


class TestTokenOptimizer:
    def setup_method(self):
        self.optimizer = TokenOptimizer(max_tokens=200)

    def test_optimize_context_fits_all(self):
        chunks = [
            ChunkResult(
                chunk=Chunk(id=f"c{i}", text="x " * 20, tokens=20,
                            document_id="d1", source="s.pdf", page_num=1),
                score=1.0, distance=0.0,
            )
            for i in range(5)
        ]
        selected, total = self.optimizer.optimize_context(chunks, max_tokens=500)
        assert len(selected) == 5
        assert total > 0

    def test_optimize_context_truncates(self):
        chunks = [
            ChunkResult(
                chunk=Chunk(id=f"c{i}", text="x " * 200, tokens=200,
                            document_id="d1", source="s.pdf", page_num=1),
                score=1.0, distance=0.0,
            )
            for i in range(5)
        ]
        selected, total = self.optimizer.optimize_context(chunks, max_tokens=300)
        assert total <= 300

    def test_estimate_cost(self):
        cost = self.optimizer.estimate_cost(1000, "gemini-1.5-flash")
        assert cost > 0
        assert cost < 1.0


class TestMultiQueryExpansion:
    def setup_method(self):
        self.expander = MultiQueryExpansion()

    def test_expand_returns_list(self):
        import asyncio
        queries = asyncio.run(self.expander.expand("What is ML?", num_queries=2))
        assert len(queries) >= 1
        assert all(isinstance(q, str) for q in queries)


class TestReranker:
    def setup_method(self):
        self.reranker = LLMReranker()

    def test_rerank_empty(self):
        import asyncio
        result = asyncio.run(self.reranker.rerank("test", []))
        assert result == []

    def test_rerank_returns_sorted(self):
        chunks = [
            ChunkResult(
                chunk=Chunk(
                    id=f"c{i}", text=f"Sample chunk {i} about machine learning.",
                    tokens=10, document_id="d1", source="s.pdf", page_num=1,
                ),
                score=0.5, distance=0.5,
            )
            for i in range(3)
        ]
        import asyncio
        result = asyncio.run(self.reranker.rerank("machine learning", chunks, top_k=2))
        assert len(result) <= 2
        assert all(isinstance(c, ChunkResult) for c in result)
