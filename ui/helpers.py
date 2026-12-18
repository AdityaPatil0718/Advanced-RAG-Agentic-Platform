"""UI helpers kept free of Streamlit state so they can be unit-tested."""

from __future__ import annotations

import queue
from collections.abc import Iterator
from typing import Any

import pandas as pd

from src.core.async_utils import submit
from src.core.models import ChunkResult, MetricResult, QueryRequest, QueryResponse
from src.core.tokenizer import count_tokens
from src.rag_pipeline import RAGPipeline

_DONE = object()


class StreamHandle:
    """Bridges the pipeline's async token stream to Streamlit's synchronous ``write_stream``.

    The coroutine runs on its own event loop in a worker thread; tokens cross a queue.
    After the generator is exhausted, ``response`` holds the final QueryResponse (or ``error``).
    """

    def __init__(self, pipeline: RAGPipeline, request: QueryRequest) -> None:
        self.response: QueryResponse | None = None
        self.error: Exception | None = None
        self.streamed_live = False
        self._q: queue.Queue[Any] = queue.Queue()
        self._future = submit(self._consume(pipeline, request))

    async def _consume(self, pipeline: RAGPipeline, request: QueryRequest) -> None:
        try:
            async for ev in pipeline.astream(request):
                if ev["type"] == "token":
                    self.streamed_live = self.streamed_live or ev.get("streamed", False)
                    self._q.put(ev["text"])
                else:
                    self.response = ev["response"]
        except Exception as exc:  # surfaced to the UI by the caller; never swallowed
            self.error = exc
        finally:
            self._q.put(_DONE)

    def tokens(self) -> Iterator[str]:
        while True:
            item = self._q.get()
            if item is _DONE:
                return
            yield item


def chunks_frame(chunks: list) -> pd.DataFrame:
    return pd.DataFrame([
        {
            "#": c.chunk_index,
            "pages": f"{c.page_num}-{c.page_end}" if c.page_end and c.page_end != c.page_num else str(c.page_num),
            "tokens": c.tokens,
            "section": c.section_path,
            "strategy": c.strategy,
            "preview": c.text_preview,
        }
        for c in chunks
    ])


def retrieved_frame(results: list[ChunkResult]) -> pd.DataFrame:
    def f(v: float | None) -> float | None:
        return None if v is None else round(float(v), 4)

    return pd.DataFrame([
        {
            "chunk": r.chunk.id,
            "source": r.chunk.source,
            "pages": ", ".join(map(str, sorted(set(r.pages) or {r.chunk.page_num}))),
            "methods": ", ".join(r.retrieval_methods),
            "dense": f(r.dense_score),
            "bm25": f(r.sparse_score),
            "fusion": f(r.fusion_score),
            "rerank": f(r.rerank_score) if r.reranked else None,
            "reranked": r.reranked,
        }
        for r in results
    ])


def score_text(m: MetricResult) -> str:
    return "N/A" if m.score is None else f"{m.score:.3f}"


def estimate_tokens(text: str) -> int:
    return count_tokens(text)


def flatten_latency(snapshot: dict[str, Any]) -> pd.DataFrame:
    rows = [{"stage": k, **{m: round(v, 1) if isinstance(v, float) else v for m, v in s.items()}}
            for k, s in snapshot.get("latency", {}).items()]
    return pd.DataFrame(rows)


def cache_row(name: str, s: dict[str, Any]) -> dict[str, Any]:
    total = s.get("hits", 0) + s.get("misses", 0)
    return {
        "cache": name, "entries": s.get("entries", 0), "hits": s.get("hits", 0),
        "misses": s.get("misses", 0),
        "hit rate": f"{100 * s.get('hits', 0) / total:.0f}%" if total else "n/a",
        "size KB": round(s.get("storage_bytes", 0) / 1024, 1),
        "avg lookup ms": round(s.get("avg_latency_ms", 0.0), 3),
        "last invalidation": (s.get("invalidations") or [{}])[-1].get("reason", ""),
    }
