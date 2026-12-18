from src.config.app_config import VectorStoreConfig
from src.core.errors import IndexConfigurationError
from src.indexing.base import BuiltIndex, FaissIndexBuilder
from src.indexing.flat_index import FlatIndexBuilder
from src.indexing.hnsw_index import HNSWIndexBuilder
from src.indexing.ivf_index import IVFIndexBuilder


def make_index_builder(config: VectorStoreConfig) -> FaissIndexBuilder:
    t = config.faiss_index_type
    if t == "flat":
        return FlatIndexBuilder(config)
    if t == "ivf":
        return IVFIndexBuilder(config)
    if t == "hnsw":
        return HNSWIndexBuilder(config)
    raise IndexConfigurationError(f"Unknown FAISS index type: {t}")


__all__ = ["BuiltIndex", "FaissIndexBuilder", "make_index_builder"]
