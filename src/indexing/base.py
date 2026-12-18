"""FAISS index builders. These are FAISS-specific and are *not* options of ChromaDB."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import faiss
import numpy as np
from pydantic import BaseModel, Field

from src.config.app_config import VectorStoreConfig


class BuiltIndex(BaseModel):
    model_config = {"arbitrary_types_allowed": True}

    index: Any
    requested_type: str
    effective_type: str
    params: dict[str, Any] = Field(default_factory=dict)
    fallback_reason: str = ""


class FaissIndexBuilder(ABC):
    """Builds a cosine-similarity (inner product on unit vectors) FAISS index."""

    type_name: str

    def __init__(self, config: VectorStoreConfig) -> None:
        self.config = config

    @abstractmethod
    def build(self, vectors: np.ndarray) -> BuiltIndex:
        """Create and populate an index from (n, d) float32 unit vectors."""

    @abstractmethod
    def configure_search(self, index: Any) -> None:
        """Apply search-time parameters (nprobe / efSearch). Must be re-applied after loading."""

    @staticmethod
    def new_flat(dim: int) -> Any:
        return faiss.IndexFlatIP(dim)
