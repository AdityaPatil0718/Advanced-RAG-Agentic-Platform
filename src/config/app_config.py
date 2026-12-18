"""Persisted, user-tunable pipeline configuration.

Saved as JSON so the selected vector database / index options survive
restarts and are shared by the FastAPI server and the Streamlit UI.
"""

from __future__ import annotations

import json
import os
import tempfile
import threading
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, model_validator

from src.config.settings import settings
from src.core.errors import ConfigurationError


class ChunkingConfig(BaseModel):
    strategy: Literal[
        "fixed_size", "structure_aware", "semantic", "recursive", "hierarchical", "paragraph"
    ] = "fixed_size"
    # fixed_size
    chunk_size: int = Field(512, ge=16, le=8192)
    overlap: int = Field(50, ge=0)
    # structure_aware
    max_chunk_tokens: int = Field(512, ge=32, le=8192)
    min_chunk_tokens: int = Field(64, ge=0)
    heading_font_ratio: float = Field(1.15, ge=1.0, le=3.0)
    # semantic
    similarity_threshold: float = Field(0.75, ge=0.0, le=1.0)
    semantic_min_tokens: int = Field(100, ge=0)
    semantic_max_tokens: int = Field(512, ge=32, le=8192)

    @model_validator(mode="after")
    def _check(self) -> ChunkingConfig:
        if self.overlap >= self.chunk_size:
            raise ValueError("overlap must be smaller than chunk_size")
        if self.min_chunk_tokens > self.max_chunk_tokens:
            raise ValueError("min_chunk_tokens must not exceed max_chunk_tokens")
        if self.semantic_min_tokens > self.semantic_max_tokens:
            raise ValueError("semantic_min_tokens must not exceed semantic_max_tokens")
        return self


class VectorStoreConfig(BaseModel):
    backend: Literal["faiss", "chroma"] = "faiss"
    # FAISS only
    faiss_index_type: Literal["flat", "ivf", "hnsw"] = "flat"
    ivf_nlist: int = Field(100, ge=1)
    ivf_nprobe: int = Field(10, ge=1)
    hnsw_m: int = Field(32, ge=2, le=256)
    hnsw_ef_construction: int = Field(200, ge=4)
    hnsw_ef_search: int = Field(64, ge=1)
    # Chroma only (Chroma's own HNSW configuration)
    chroma_ef_construction: int = Field(100, ge=4)
    chroma_ef_search: int = Field(100, ge=1)
    chroma_max_neighbors: int = Field(16, ge=2, le=256)

    def index_signature(self) -> str:
        if self.backend == "faiss":
            t = self.faiss_index_type
            if t == "ivf":
                return f"faiss:ivf:{self.ivf_nlist}:{self.ivf_nprobe}"
            if t == "hnsw":
                return f"faiss:hnsw:{self.hnsw_m}:{self.hnsw_ef_construction}:{self.hnsw_ef_search}"
            return "faiss:flat"
        return (
            f"chroma:hnsw:{self.chroma_max_neighbors}:"
            f"{self.chroma_ef_construction}:{self.chroma_ef_search}"
        )


class RetrievalConfig(BaseModel):
    dense_enabled: bool = True
    bm25_enabled: bool = True
    fusion: Literal["rrf", "weighted"] = "rrf"
    rrf_k: int = Field(60, ge=1)
    dense_weight: float = Field(0.5, ge=0.0, le=1.0)  # only for "weighted"
    dense_k: int = Field(20, ge=1, le=200)
    bm25_k: int = Field(20, ge=1, le=200)
    top_k: int = Field(5, ge=1, le=50)  # final chunks passed on
    candidate_k: int = Field(10, ge=1, le=100)  # fused candidates before rerank
    hyde_enabled: bool = False
    multi_query_enabled: bool = False
    num_query_variants: int = Field(3, ge=1, le=8)
    rerank_enabled: bool = True
    min_dense_score: float = Field(0.0, ge=-1.0, le=1.0)
    context_token_budget: int = Field(4000, ge=256, le=64000)
    compress_merge_adjacent: bool = True
    compress_extract_sentences: bool = False
    compress_remove_redundant: bool = True
    redundancy_threshold: float = Field(0.9, ge=0.5, le=1.0)

    @model_validator(mode="after")
    def _check(self) -> RetrievalConfig:
        if not (self.dense_enabled or self.bm25_enabled):
            raise ValueError("Enable at least one of dense or BM25 retrieval")
        return self


class MemoryConfig(BaseModel):
    enabled: bool = True
    summarize_threshold_tokens: int = Field(2500, ge=200)
    keep_recent_turns: int = Field(4, ge=1, le=50)
    prompt_recent_turns: int = Field(6, ge=0, le=50)
    memory_top_k: int = Field(2, ge=0, le=10)
    memory_min_similarity: float = Field(0.55, ge=0.0, le=1.0)
    rewrite_followups: bool = True


class CacheConfig(BaseModel):
    embedding_enabled: bool = True
    retrieval_enabled: bool = True
    answer_enabled: bool = True
    ttl_seconds: int = Field(24 * 3600, ge=1)
    persist: bool = True


class ToolsConfig(BaseModel):
    web_search_enabled: bool = False
    max_tool_iterations: int = Field(3, ge=1, le=8)
    tool_timeout_seconds: float = Field(20.0, ge=1.0, le=120.0)
    web_results_count: int = Field(5, ge=1, le=10)


class AppConfig(BaseModel):
    chunking: ChunkingConfig = Field(default_factory=ChunkingConfig)
    vector_store: VectorStoreConfig = Field(default_factory=VectorStoreConfig)
    retrieval: RetrievalConfig = Field(default_factory=RetrievalConfig)
    memory: MemoryConfig = Field(default_factory=MemoryConfig)
    cache: CacheConfig = Field(default_factory=CacheConfig)
    tools: ToolsConfig = Field(default_factory=ToolsConfig)

    @classmethod
    def from_settings(cls) -> AppConfig:
        """Initial defaults derived from environment settings."""
        strategy = settings.CHUNK_STRATEGY
        return cls(
            chunking=ChunkingConfig(
                strategy=strategy,
                chunk_size=settings.CHUNK_SIZE,
                overlap=settings.CHUNK_OVERLAP,
                max_chunk_tokens=settings.CHUNK_SIZE,
                semantic_max_tokens=settings.CHUNK_SIZE,
            ),
            vector_store=VectorStoreConfig(backend=settings.VECTOR_BACKEND),
            retrieval=RetrievalConfig(
                top_k=settings.TOP_K_RERANK,
                candidate_k=settings.TOP_K_RETRIEVAL,
                rerank_enabled=settings.USE_RERANKING,
                multi_query_enabled=settings.USE_MULTI_QUERY,
                context_token_budget=settings.MAX_CONTEXT_TOKENS,
            ),
            cache=CacheConfig(ttl_seconds=settings.CACHE_TTL_SECONDS),
        )


class ConfigManager:
    """Loads and atomically saves the AppConfig JSON file."""

    def __init__(self, path: Path | None = None) -> None:
        self.path = Path(path) if path else settings.config_path
        self._lock = threading.Lock()

    def load(self) -> AppConfig:
        with self._lock:
            if not self.path.exists():
                return AppConfig.from_settings()
            try:
                return AppConfig.model_validate(json.loads(self.path.read_text("utf-8")))
            except (json.JSONDecodeError, ValueError) as exc:
                raise ConfigurationError(
                    f"Invalid configuration file {self.path}: {exc}. "
                    "Fix or delete the file to restore defaults."
                ) from exc

    def save(self, config: AppConfig) -> None:
        with self._lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            fd, tmp = tempfile.mkstemp(dir=self.path.parent, suffix=".tmp")
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as fh:
                    fh.write(config.model_dump_json(indent=2))
                os.replace(tmp, self.path)
            except BaseException:
                if os.path.exists(tmp):
                    os.unlink(tmp)
                raise
