"""Vector store interface and shared helpers."""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from typing import Any

from pydantic import BaseModel, Field

from src.core.models import Chunk, ChunkResult

Filters = dict[str, Any]  # {"source": "a.pdf"} or {"page_num": [1, 2]} (IN semantics)

_FLAT_KEYS = (
    "document_id", "source", "page_num", "page_end", "chunk_index", "tokens",
    "has_images", "section_title", "subsection_title", "parent_section_id", "strategy",
)


class StoreInfo(BaseModel):
    backend: str
    count: int = 0
    documents: int = 0
    dimension: int = 0
    embedding_model: str = ""
    index_type: str = ""  # requested
    effective_index_type: str = ""
    index_params: dict[str, Any] = Field(default_factory=dict)
    notes: list[str] = Field(default_factory=list)  # fallbacks / warnings
    persist_path: str = ""
    revision: int = 0
    version: str = ""


def flatten_chunk(chunk: Chunk) -> dict[str, Any]:
    """Chunk -> flat metadata dict valid for both Chroma and FAISS filtering."""
    meta: dict[str, Any] = {k: getattr(chunk, k) for k in _FLAT_KEYS}
    meta["has_images"] = bool(meta["has_images"])
    meta["extra_json"] = json.dumps(chunk.metadata, default=str)
    return meta


def chunk_from_record(chunk_id: str, text: str, meta: dict[str, Any]) -> Chunk:
    has_images = meta.get("has_images", False)
    if isinstance(has_images, str):  # legacy collections stored "True"/"False"
        has_images = has_images == "True"
    extra: dict[str, Any] = {}
    raw = meta.get("extra_json")
    if raw:
        try:
            extra = json.loads(raw)
        except json.JSONDecodeError:
            extra = {}
    for k, v in meta.items():  # legacy metadata keys not in the flat schema
        if k not in _FLAT_KEYS and k != "extra_json":
            extra.setdefault(k, v)
    page = int(meta.get("page_num", 0) or 0)
    return Chunk(
        id=chunk_id,
        document_id=str(meta.get("document_id", "")),
        text=text,
        tokens=int(meta.get("tokens", 0) or 0),
        page_num=page,
        page_end=int(meta.get("page_end", page) or page),
        chunk_index=int(meta.get("chunk_index", 0) or 0),
        source=str(meta.get("source", "")),
        has_images=bool(has_images),
        section_title=str(meta.get("section_title", "")),
        subsection_title=str(meta.get("subsection_title", "")),
        parent_section_id=str(meta.get("parent_section_id", "")),
        strategy=str(meta.get("strategy", "")),
        metadata=extra,
    )


def matches_filters(meta: dict[str, Any], filters: Filters | None) -> bool:
    if not filters:
        return True
    for key, want in filters.items():
        have = meta.get(key)
        if isinstance(want, (list, tuple, set)):
            if have not in want:
                return False
        elif have != want:
            return False
    return True


def make_result(chunk: Chunk, similarity: float) -> ChunkResult:
    return ChunkResult(
        chunk=chunk,
        score=similarity,
        distance=1.0 - similarity,
        dense_score=similarity,
        retrieval_methods=["dense"],
    )


class VectorStore(ABC):
    backend_name: str = "base"

    @property
    @abstractmethod
    def version(self) -> str:
        """Changes whenever data or index configuration changes (cache identity)."""

    @abstractmethod
    def add(self, chunks: list[Chunk], embeddings: list[list[float]]) -> list[str]:
        """Add (or replace by id) chunks with their embeddings."""

    @abstractmethod
    def update(self, chunks: list[Chunk], embeddings: list[list[float]]) -> int:
        """Replace existing chunks by id; raises if an id is unknown. Returns count."""

    @abstractmethod
    def search(
        self, query_embedding: list[float], top_k: int = 10, filters: Filters | None = None
    ) -> list[ChunkResult]:
        """Top-k similarity search; ``score`` is cosine similarity (higher = closer)."""

    @abstractmethod
    def delete_documents(self, document_ids: list[str]) -> int:
        """Delete every chunk of the given documents. Returns chunks removed."""

    @abstractmethod
    def delete_chunks(self, chunk_ids: list[str]) -> int: ...

    @abstractmethod
    def get_all(self, filters: Filters | None = None) -> list[Chunk]:
        """All stored chunks (used to build the BM25 index)."""

    @abstractmethod
    def get_embeddings(self, chunk_ids: list[str]) -> dict[str, list[float]]: ...

    @abstractmethod
    def count(self) -> int: ...

    @abstractmethod
    def clear(self) -> None:
        """Remove all data from *this* backend only."""

    @abstractmethod
    def persist(self) -> None: ...

    @abstractmethod
    def info(self) -> StoreInfo: ...
