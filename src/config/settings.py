from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict

from src.core.errors import ConfigurationError

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    """Environment-level settings (secrets, paths, models, limits).

    Runtime/user-tunable pipeline options live in ``AppConfig`` (persisted).
    """

    model_config = SettingsConfigDict(
        env_file=str(PROJECT_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # API Keys
    GEMINI_API_KEY: str = ""
    SERPER_API_KEY: str = ""

    # Models (override in .env to match the models your key can access)
    EMBEDDING_MODEL: str = "models/gemini-embedding-001"
    LLM_MODEL: str = "gemini-2.5-flash"
    VISION_MODEL: str = "gemini-2.5-flash"
    RERANKING_MODEL: str = "gemini-2.5-flash"
    EMBEDDING_BATCH_SIZE: int = 100
    LLM_TEMPERATURE: float = 0.2

    # Default pipeline options (initial values for the persisted AppConfig)
    CHUNK_SIZE: int = 512
    CHUNK_OVERLAP: int = 50
    CHUNK_STRATEGY: Literal[
        "fixed_size", "structure_aware", "semantic", "recursive", "hierarchical", "paragraph"
    ] = "fixed_size"
    VECTOR_BACKEND: Literal["faiss", "chroma"] = "faiss"
    RETRIEVAL_STRATEGY: Literal["vector", "hybrid", "multi_query"] = "hybrid"
    TOP_K_RETRIEVAL: int = 10
    TOP_K_RERANK: int = 5
    SIMILARITY_THRESHOLD: float = 0.25
    USE_RERANKING: bool = True
    USE_MULTI_QUERY: bool = False

    # Token budget
    MAX_CONTEXT_TOKENS: int = 8000
    MAX_OUTPUT_TOKENS: int = 2048

    # Caching
    EMBEDDING_CACHE_SIZE: int = 10000
    CACHE_TTL_SECONDS: int = 24 * 3600

    # API / security
    API_HOST: str = "127.0.0.1"
    API_PORT: int = 8000
    API_RATE_LIMIT: int = 60  # requests per minute per user
    API_KEY: str = ""  # single key -> user "api-user"
    API_KEYS: str = ""  # "alice:key1,bob:key2" -> per-user keys (session isolation)
    ENABLE_AUTH: bool = False
    CORS_ORIGINS: list[str] = ["http://localhost:8501", "http://127.0.0.1:8501"]
    MAX_UPLOAD_MB: int = 50
    MAX_UPLOAD_FILES: int = 10
    MAX_QUERY_CHARS: int = 4000

    # Storage (all under DATA_DIR unless overridden)
    DATA_DIR: str = str(PROJECT_ROOT / "data")
    CHROMA_PERSIST_DIR: str = str(PROJECT_ROOT / "chroma_db")
    FAISS_PERSIST_DIR: str = ""
    TEMP_DIR: str = str(PROJECT_ROOT / "temp")
    UPLOAD_DIR: str = str(PROJECT_ROOT / "data" / "uploads")

    # Async
    MAX_CONCURRENT_INGESTIONS: int = 4
    MAX_RETRIES: int = 3
    REQUEST_TIMEOUT_SECONDS: int = 120

    # Evaluation
    EVAL_LLM_MODEL: str = "gemini-2.5-flash"
    EVAL_DATASET_PATH: str = ""

    # Monitoring
    ENABLE_METRICS: bool = True
    LOG_LEVEL: str = "INFO"
    SENTRY_DSN: str = ""

    @property
    def data_dir(self) -> Path:
        return Path(self.DATA_DIR)

    @property
    def faiss_dir(self) -> Path:
        return Path(self.FAISS_PERSIST_DIR) if self.FAISS_PERSIST_DIR else self.data_dir / "faiss"

    @property
    def config_path(self) -> Path:
        return self.data_dir / "config" / "app_config.json"

    @property
    def cache_db_path(self) -> Path:
        return self.data_dir / "cache" / "cache.sqlite"

    @property
    def memory_db_path(self) -> Path:
        return self.data_dir / "memory" / "memory.sqlite"

    @property
    def registry_path(self) -> Path:
        return self.data_dir / "documents.json"

    @property
    def eval_history_path(self) -> Path:
        return self.data_dir / "eval" / "retrieval_history.jsonl"

    def validate_api_key(self) -> None:
        if not self.GEMINI_API_KEY:
            raise ConfigurationError(
                "GEMINI_API_KEY is required. Set it in .env or as an environment variable."
            )

    def auth_users(self) -> dict[str, str]:
        """Map api_key -> user_id from API_KEY / API_KEYS."""
        users: dict[str, str] = {}
        if self.API_KEY:
            users[self.API_KEY] = "api-user"
        for part in filter(None, (p.strip() for p in self.API_KEYS.split(","))):
            if ":" not in part:
                raise ValueError("API_KEYS entries must look like 'user:key'")
            user, key = part.split(":", 1)
            if user and key:
                users[key] = user
        return users


settings = Settings()
