"""Internal document retrieval exposed as a (non-web) tool."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from typing import Any

from pydantic import BaseModel, Field

from src.agents.tool_registry import Tool
from src.core.models import RetrievalTrace


class DocumentSearchInput(BaseModel):
    query: str = Field(..., min_length=1, max_length=4000)
    filters: dict[str, Any] | None = None
    top_k: int | None = Field(default=None, ge=1, le=50)


class DocumentSearchOutput(BaseModel):
    trace: RetrievalTrace


class DocumentSearchTool(Tool):
    name = "search_documents"
    description = "Search the user's uploaded PDF documents (dense + BM25 hybrid retrieval)."
    input_model = DocumentSearchInput
    output_model = DocumentSearchOutput

    def __init__(self, search: Callable[[str, dict[str, Any] | None, int | None], Awaitable[RetrievalTrace]]) -> None:
        self._search = search

    async def run(self, data: DocumentSearchInput) -> DocumentSearchOutput:
        return DocumentSearchOutput(trace=await self._search(data.query, data.filters, data.top_k))

    def summarize(self, output) -> str:  # type: ignore[no-untyped-def]
        t = output.trace
        return f"{len(t.final)} chunks retrieved" + (" (cache hit)" if t.cache_hit else "")
