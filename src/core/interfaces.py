from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import AsyncIterator

from src.core.models import Chunk, ChunkResult, Document


class DocumentLoader(ABC):
    @abstractmethod
    async def load(self, path: str) -> Document: ...

    @abstractmethod
    async def load_batch(self, paths: list[str]) -> list[Document]: ...


class Chunker(ABC):
    @abstractmethod
    def chunk(self, document: Document) -> list[Chunk]: ...

    @abstractmethod
    def chunk_batch(self, documents: list[Document]) -> list[list[Chunk]]: ...


class Embedder(ABC):
    @abstractmethod
    async def embed(self, text: str) -> list[float]: ...

    @abstractmethod
    async def embed_batch(self, texts: list[str]) -> list[list[float]]: ...

    @abstractmethod
    async def embed_query(self, query: str) -> list[float]: ...


class Retriever(ABC):
    @abstractmethod
    async def retrieve(
        self, query_embedding: list[float], top_k: int = 10
    ) -> list[ChunkResult]: ...


class Reranker(ABC):
    @abstractmethod
    async def rerank(
        self, query: str, chunks: list[ChunkResult], top_k: int = 5
    ) -> list[ChunkResult]: ...


class Generator(ABC):
    @abstractmethod
    async def generate(
        self, query: str, context: list[ChunkResult]
    ) -> str: ...

    @abstractmethod
    async def generate_stream(
        self, query: str, context: list[ChunkResult]
    ) -> AsyncIterator[str]: ...


class TokenOptimizer(ABC):
    @abstractmethod
    def optimize_context(
        self, chunks: list[ChunkResult], max_tokens: int
    ) -> tuple[list[ChunkResult], int]: ...
