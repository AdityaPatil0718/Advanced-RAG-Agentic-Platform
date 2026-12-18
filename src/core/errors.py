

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


class VectorStoreError(RAGError):
    """Vector store failure (add/search/delete/update)."""


class IndexCorruptionError(VectorStoreError):
    """Persisted index/metadata missing, unreadable or out of sync."""


class IndexConfigurationError(VectorStoreError):
    """Index parameters invalid or incompatible with persisted data."""


class CacheError(RAGError):
    """Cache backend failure."""


class SessionError(RAGError):
    """Session / memory failure."""


class SessionAccessError(SessionError):
    """A user tried to access a session that belongs to someone else."""


class ToolError(RAGError):
    """Tool execution failure."""


class ToolTimeoutError(ToolError):
    """Tool exceeded its time budget."""


class EvaluationError(RAGError):
    """Evaluation could not be performed."""
