from __future__ import annotations

from pydantic import BaseModel, Field


class QueryRequest(BaseModel):
    query: str = Field(..., min_length=1, description="User question")
    top_k: int = Field(default=5, ge=1, le=50)
    stream: bool = False


class RetrievedChunk(BaseModel):
    source: str = ""
    page: int = 0
    relevance: str = "0.00"
    text_preview: str = ""


class QueryResponse(BaseModel):
    answer: str
    context_chunks: int = 0
    total_tokens_used: int = 0
    sources: list[str] = Field(default_factory=list)
    latency_ms: str = "0"
    retrieved_chunks: list[RetrievedChunk] = Field(default_factory=list)
