from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # API Keys
    GEMINI_API_KEY: str = ""

    # Models
    EMBEDDING_MODEL: str = "models/text-embedding-004"
    LLM_MODEL: str = "gemini-pro"
    VISION_MODEL: str = "gemini-pro"
    RERANKING_MODEL: str = "gemini-pro"

    # Chunking defaults
    CHUNK_SIZE: int = 512
    CHUNK_OVERLAP: int = 50
    CHUNK_STRATEGY: Literal["semantic", "recursive", "hierarchical"] = "semantic"

    # Retrieval defaults
    RETRIEVAL_STRATEGY: Literal["vector", "hybrid", "multi_query"] = "hybrid"
    TOP_K_RETRIEVAL: int = 10
    TOP_K_RERANK: int = 5
    SIMILARITY_THRESHOLD: float = 0.25
    USE_RERANKING: bool = True
    USE_MULTI_QUERY: bool = True

    # Token budget
    MAX_CONTEXT_TOKENS: int = 8000
    MAX_OUTPUT_TOKENS: int = 2048

    # Caching
    EMBEDDING_CACHE_SIZE: int = 10000
    LLM_CACHE_SIZE: int = 1000
    LLM_CACHE_SIMILARITY: float = 0.92

    # API
    API_HOST: str = "0.0.0.0"
    API_PORT: int = 8000
    API_RATE_LIMIT: int = 60
    API_KEY: str = ""
    ENABLE_AUTH: bool = False
    CORS_ORIGINS: list[str] = ["*"]

    # Storage
    CHROMA_PERSIST_DIR: str = str(Path.cwd() / "chroma_db")
    TEMP_DIR: str = str(Path.cwd() / "temp")
    UPLOAD_DIR: str = str(Path.cwd() / "data" / "uploads")

    # Async
    MAX_CONCURRENT_INGESTIONS: int = 4
    MAX_RETRIES: int = 3
    REQUEST_TIMEOUT_SECONDS: int = 120

    # Evaluation
    EVAL_LLM_MODEL: str = "gemini-1.5-flash"
    EVAL_DATASET_PATH: str = ""

    # Monitoring
    ENABLE_METRICS: bool = False
    LOG_LEVEL: str = "INFO"
    SENTRY_DSN: str = ""

    def validate_api_key(self):
        if not self.GEMINI_API_KEY:
            raise ValueError(
                "GEMINI_API_KEY is required. Set it in .env or as an environment variable."
            )


settings = Settings()
