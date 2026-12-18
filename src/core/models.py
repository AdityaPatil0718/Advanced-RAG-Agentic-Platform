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
    FIXED_SIZE = "fixed_size"
    STRUCTURE_AWARE = "structure_aware"
    SEMANTIC = "semantic"
    # Legacy strategies kept for backward compatibility with existing code/API.
    PARAGRAPH = "paragraph"
    RECURSIVE = "recursive"
    HIERARCHICAL = "hierarchical"


class RetrievalStrategy(str, Enum):
    VECTOR = "vector"
    HYBRID = "hybrid"
    MULTI_QUERY = "multi_query"


class SourceType(str, Enum):
    PDF = "pdf"  # internal uploaded document
    WEB = "web"  # external web search result
    MEMORY = "memory"  # conversation memory (never a citable fact source)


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
    page_end: int = 0
    chunk_index: int = 0
    source: str = ""
    has_images: bool = False
    section_title: str = ""
    subsection_title: str = ""
    parent_section_id: str = ""
    strategy: str = ""
    embedding: list[float] | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)

    @property
    def text_preview(self) -> str:
        return self.text[:200] + ("..." if len(self.text) > 200 else "")

    @property
    def section_path(self) -> str:
        return " > ".join(t for t in (self.section_title, self.subsection_title) if t)

    @property
    def embedding_text(self) -> str:
        """Text that is embedded: content prefixed with its section path."""
        path = self.section_path
        return f"{path}\n{self.text}" if path else self.text

    @property
    def page_label(self) -> str:
        if self.page_end and self.page_end != self.page_num:
            return f"{self.page_num}-{self.page_end}"
        return str(self.page_num)


class ChunkResult(BaseModel):
    """A retrieved chunk with all stage scores kept separately."""

    chunk: Chunk
    score: float = 0.0  # similarity-style retrieval score (higher is better)
    distance: float = 1.0
    relevance_score: float = 0.0  # rerank score (kept for backward compat)
    dense_score: float | None = None
    sparse_score: float | None = None
    fusion_score: float | None = None
    rerank_score: float | None = None
    reranked: bool = False
    retrieval_methods: list[str] = Field(default_factory=list)
    source_type: SourceType = SourceType.PDF
    # Original chunk ids preserved when chunks are merged/compressed.
    source_chunk_ids: list[str] = Field(default_factory=list)
    pages: list[int] = Field(default_factory=list)


class WebResult(BaseModel):
    title: str
    snippet: str
    url: str
    position: int = 0
    query: str = ""
    retrieved_at: datetime = Field(default_factory=datetime.now)


class Citation(BaseModel):
    id: int
    source_type: SourceType
    label: str  # e.g. "paper.pdf, Page 12" or the URL
    source: str = ""
    page: str = ""
    url: str = ""
    chunk_ids: list[str] = Field(default_factory=list)
    text: str = ""  # evidence text behind the citation


class ToolCallRecord(BaseModel):
    tool: str
    input: dict[str, Any] = Field(default_factory=dict)
    status: str = "ok"  # ok | error | timeout | skipped
    output_summary: str = ""
    error: str = ""
    duration_ms: float = 0.0
    iteration: int = 0


class QueryRequest(BaseModel):
    query: str
    top_k: int | None = None  # per-request override of the configured top_k
    retrieval_strategy: RetrievalStrategy = RetrievalStrategy.HYBRID
    stream: bool = False
    filters: dict[str, Any] | None = None
    session_id: str | None = None
    user_id: str = "local"
    reference_answer: str | None = None


class QueryResponse(BaseModel):
    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    answer: str
    chunks: list[ChunkResult] = Field(default_factory=list)
    web_results: list[WebResult] = Field(default_factory=list)
    citations: list[Citation] = Field(default_factory=list)
    tool_calls: list[ToolCallRecord] = Field(default_factory=list)
    total_tokens_used: int = 0
    sources: list[str] = Field(default_factory=list)
    latency_ms: float = 0.0
    session_id: str | None = None
    memory_context: str = ""
    trace: dict[str, Any] = Field(default_factory=dict)
    cached: bool = False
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


class MetricStatus(str, Enum):
    OK = "ok"
    NOT_AVAILABLE = "n/a"
    ESTIMATED = "estimated"
    ERROR = "error"


class MetricResult(BaseModel):
    """Structured evaluation result; ``score`` is None when not computable."""

    metric: str
    score: float | None = None
    status: MetricStatus = MetricStatus.OK
    explanation: str = ""
    supporting_evidence: list[str] = Field(default_factory=list)
    unsupported_claims: list[str] = Field(default_factory=list)
    details: dict[str, Any] = Field(default_factory=dict)


class AnswerEvaluation(BaseModel):
    query: str
    answer: str
    reference_answer: str | None = None
    faithfulness: MetricResult
    hallucination_rate: MetricResult
    answer_correctness: MetricResult
    answer_relevance: MetricResult
    citation_correctness: MetricResult
    latency_ms: float = 0.0
    evaluated_at: datetime = Field(default_factory=datetime.now)

    def metrics(self) -> list[MetricResult]:
        return [
            self.faithfulness,
            self.hallucination_rate,
            self.answer_correctness,
            self.answer_relevance,
            self.citation_correctness,
        ]


# Backward-compatible alias used by older scripts.
EvaluationResult = AnswerEvaluation


class DocumentSummary(BaseModel):
    document_id: str
    filename: str
    chunk_count: int
    total_tokens: int
    page_count: int
    image_count: int
    created_at: datetime
    status: str = "ingested"
    chunk_strategy: str = ""
    backend: str = ""


class RerankOutcome(BaseModel):
    """Result of a rerank pass. ``reranked`` is False when a fallback occurred."""

    results: list[ChunkResult] = Field(default_factory=list)
    reranked: bool = True
    fallback_reason: str = ""
    scored: int = 0
    total: int = 0
    latency_ms: float = 0.0
    reranker: str = ""


class RetrievalTrace(BaseModel):
    """Everything the retrieval pipeline did for one query (for the dashboard)."""

    original_query: str
    search_query: str = ""
    variants: list[str] = Field(default_factory=list)
    hyde_text: str = ""  # hypothetical passage: NEVER evidence
    dense_results: list[ChunkResult] = Field(default_factory=list)
    bm25_results: list[ChunkResult] = Field(default_factory=list)
    hyde_results: list[ChunkResult] = Field(default_factory=list)
    fused_results: list[ChunkResult] = Field(default_factory=list)
    reranked_results: list[ChunkResult] = Field(default_factory=list)
    final: list[ChunkResult] = Field(default_factory=list)
    reranked: bool = False
    latency_ms: dict[str, float] = Field(default_factory=dict)
    fallbacks: list[str] = Field(default_factory=list)
    cache_hit: bool = False
    store_version: str = ""
    config_signature: str = ""
