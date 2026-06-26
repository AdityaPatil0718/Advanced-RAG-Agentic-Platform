from __future__ import annotations

from pydantic import BaseModel, Field


class IngestResponse(BaseModel):
    document_id: str = ""
    filename: str
    status: str = "success"
    pages: int = 0
    images: int = 0
    chunks: int = 0
    total_tokens: int = 0
    message: str = ""
    latency_ms: float = 0.0


class IngestBatchResponse(BaseModel):
    results: list[IngestResponse]


class DeleteResponse(BaseModel):
    status: str = "ok"
    message: str = "All data cleared"


class StatsResponse(BaseModel):
    documents_processed: int = 0
    chunks_stored: int = 0
    files: list[str] = Field(default_factory=list)
