from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

from src.core.models import AnswerEvaluation, Citation, ToolCallRecord, WebResult


class QueryRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=4000, description="User question")
    top_k: int | None = Field(default=None, ge=1, le=50, description="Overrides the configured top-k for this call")
    session_id: str | None = Field(default=None, min_length=8, max_length=64, pattern=r"^[A-Za-z0-9_-]+$")
    filters: dict[str, Any] | None = None
    stream: bool = False
    evaluate: bool = False
    reference_answer: str | None = Field(default=None, max_length=8000)


class RetrievedChunk(BaseModel):
    chunk_id: str = ""
    source: str = ""
    page: str = "0"
    relevance: str = "0.00"
    retrieval_score: float = 0.0
    rerank_score: float | None = None
    methods: list[str] = Field(default_factory=list)
    text_preview: str = ""


class QueryResponse(BaseModel):
    answer: str
    context_chunks: int = 0
    total_tokens_used: int = 0
    sources: list[str] = Field(default_factory=list)
    latency_ms: str = "0"
    retrieved_chunks: list[RetrievedChunk] = Field(default_factory=list)
    citations: list[Citation] = Field(default_factory=list)
    web_results: list[WebResult] = Field(default_factory=list)
    tool_calls: list[ToolCallRecord] = Field(default_factory=list)
    session_id: str | None = None
    cached: bool = False
    fallbacks: list[str] = Field(default_factory=list)
    memory_context: str = ""
    evaluation: AnswerEvaluation | None = None


class AnswerEvalRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=4000)
    answer: str = Field(..., min_length=1, max_length=20000)
    citations: list[Citation] = Field(default_factory=list)
    reference_answer: str | None = None
