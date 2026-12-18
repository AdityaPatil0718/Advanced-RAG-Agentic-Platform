from __future__ import annotations

import asyncio
from abc import ABC, abstractmethod
from collections.abc import AsyncIterator

from src.core.models import Chunk, ChunkResult, Document, RerankOutcome


class DocumentLoader(ABC):
    @abstractmethod
    async def load(self, path: str) -> Document: ...

    @abstractmethod
    async def load_batch(self, paths: list[str]) -> list[Document]: ...


class Chunker(ABC):
    """Splits a Document into Chunks. ``achunk`` is the primary entry point."""

    name: str = "chunker"

    @abstractmethod
    def chunk(self, document: Document) -> list[Chunk]: ...

    async def achunk(self, document: Document) -> list[Chunk]:
        return await asyncio.to_thread(self.chunk, document)

    def chunk_batch(self, documents: list[Document]) -> list[list[Chunk]]:
        return [self.chunk(doc) for doc in documents]


class Embedder(ABC):
    model_name: str = ""

    @abstractmethod
    async def embed(self, text: str) -> list[float]: ...

    @abstractmethod
    async def embed_batch(self, texts: list[str]) -> list[list[float]]: ...

    @abstractmethod
    async def embed_query(self, query: str) -> list[float]: ...


class LLMClient(ABC):
    """Text-generation backend (Gemini today). Everything that needs an LLM
    depends on this interface so it can be mocked in tests."""

    model_name: str = ""

    @abstractmethod
    async def generate(
        self,
        prompt: str,
        *,
        temperature: float | None = None,
        json_mode: bool = False,
        purpose: str = "generate",
    ) -> str: ...

    @abstractmethod
    def stream(self, prompt: str, *, purpose: str = "stream") -> AsyncIterator[str]: ...


class Retriever(ABC):
    @abstractmethod
    async def retrieve(
        self, query_embedding: list[float], top_k: int = 10
    ) -> list[ChunkResult]: ...


class Reranker(ABC):
    name: str = "reranker"

    @abstractmethod
    async def rerank(
        self, query: str, chunks: list[ChunkResult], top_k: int = 5
    ) -> RerankOutcome: ...


class Generator(ABC):
    @abstractmethod
    async def generate(self, prompt: str) -> str: ...

    @abstractmethod
    def generate_stream(self, prompt: str) -> AsyncIterator[str]: ...


class TokenOptimizer(ABC):
    @abstractmethod
    def optimize_context(
        self, chunks: list[ChunkResult], max_tokens: int
    ) -> tuple[list[ChunkResult], int]: ...
