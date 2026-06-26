from __future__ import annotations

import uuid
from datetime import datetime
from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


class DocumentType(str, Enum):
    PDF = "pdf"
    DOCX = "docx"
    TXT = "txt"
    HTML = "html"
    MD = "md"
    IMAGE = "image"


class ChunkStrategy(str, Enum):
    SEMANTIC = "semantic"
    RECURSIVE = "recursive"
    HIERARCHICAL = "hierarchical"
    AGENTIC = "agentic"


class RetrievalStrategy(str, Enum):
    VECTOR = "vector"
    HYBRID = "hybrid"
    MULTI_QUERY = "multi_query"


class Document(BaseModel):
    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    filename: str
    doc_type: DocumentType = DocumentType.PDF
    content: str = ""
    pages: list[dict] = Field(default_factory=list)
    images: list[dict] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)
    total_tokens: int = 0
    created_at: datetime = Field(default_factory=datetime.now)

    @property
    def page_count(self) -> int:
        return len(self.pages)

    @property
    def image_count(self) -> int:
        return len(self.images)


class Chunk(BaseModel):
    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    document_id: str
    text: str
    tokens: int = 0
    page_num: int = 0
    chunk_index: int = 0
    source: str = ""
    has_images: bool = False
    embedding: list[float] | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)

    @property
    def text_preview(self) -> str:
        return self.text[:200] + ("..." if len(self.text) > 200 else "")


class ChunkResult(BaseModel):
    chunk: Chunk
    score: float = 0.0
    distance: float = 1.0
    relevance_score: float = 0.0


class QueryRequest(BaseModel):
    query: str
    top_k: int = 5
    retrieval_strategy: RetrievalStrategy = RetrievalStrategy.HYBRID
    stream: bool = False
    filters: dict[str, Any] | None = None


class QueryResponse(BaseModel):
    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    answer: str
    chunks: list[ChunkResult] = Field(default_factory=list)
    total_tokens_used: int = 0
    sources: list[str] = Field(default_factory=list)
    latency_ms: float = 0.0
    created_at: datetime = Field(default_factory=datetime.now)


class IngestResult(BaseModel):
    document_id: str = ""
    filename: str
    status: str = "success"
    pages: int = 0
    images: int = 0
    chunks: int = 0
    total_tokens: int = 0
    message: str = ""
    latency_ms: float = 0.0


class EvaluationResult(BaseModel):
    query: str
    answer: str
    ground_truth: str | None = None
    faithfulness: float = 0.0
    answer_relevancy: float = 0.0
    context_precision: float = 0.0
    context_recall: float = 0.0
    latency_ms: float = 0.0


class DocumentSummary(BaseModel):
    document_id: str
    filename: str
    chunk_count: int
    total_tokens: int
    page_count: int
    image_count: int
    created_at: datetime
