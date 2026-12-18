from __future__ import annotations

from src.config.app_config import VectorStoreConfig
from src.config.settings import settings
from src.vector_store.base import (
    Filters,
    StoreInfo,
    VectorStore,
    chunk_from_record,
    flatten_chunk,
    matches_filters,
)


def create_vector_store(
    config: VectorStoreConfig, embedding_model: str = "", *, root=None
) -> VectorStore:
    """Open the persistent store for ``config.backend``.

    Each backend keeps its data in its own directory, so switching backends
    never mixes or overwrites indexes; documents stay in the store they were
    ingested into.
    """
    from pathlib import Path

    if config.backend == "faiss":
        from src.vector_store.faiss_store import FaissVectorStore

        base = Path(root) / "faiss" if root else settings.faiss_dir
        return FaissVectorStore(config, base, embedding_model)

    from src.vector_store.chroma_store import ChromaVectorStore

    persist = Path(root) / "chroma_db" if root else Path(settings.CHROMA_PERSIST_DIR)
    manifest = (Path(root) if root else settings.data_dir) / "stores" / "chroma_manifest.json"
    return ChromaVectorStore(config, persist, embedding_model=embedding_model, manifest_path=manifest)


__all__ = [
    "Filters", "StoreInfo", "VectorStore", "chunk_from_record", "create_vector_store",
    "flatten_chunk", "matches_filters",
]
