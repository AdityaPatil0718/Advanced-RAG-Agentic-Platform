

from typing import Optional


class RAGError(Exception):
    """Base exception for all RAG pipeline errors."""

    def __init__(self, message: str, details: Optional[dict] = None):  # noqa: UP045
        self.details = details or {}
        super().__init__(message)


class ConfigurationError(RAGError):
    """Invalid or missing configuration."""


class IngestionError(RAGError):
    """Error during document ingestion."""


class RetrievalError(RAGError):
    """Error during document retrieval."""


class GenerationError(RAGError):
    """Error during LLM generation."""


class EmbeddingError(RAGError):
    """Error during embedding generation."""


class ChunkingError(RAGError):
    """Error during document chunking."""


class APIError(RAGError):
    """External API error (e.g. Gemini, ChromaDB)."""


class RateLimitError(APIError):
    """Rate limit exceeded for external API."""


class AuthenticationError(APIError):
    """Authentication failure for external API."""
