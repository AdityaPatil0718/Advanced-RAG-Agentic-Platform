from __future__ import annotations

from typing import Any

import faiss
import numpy as np

from src.indexing.base import BuiltIndex, FaissIndexBuilder


class HNSWIndexBuilder(FaissIndexBuilder):
    """Hierarchical Navigable Small World graph.

    Trade-off: higher ``M`` / ``efConstruction`` build a denser graph (better
    recall, more memory and slower inserts); higher ``efSearch`` explores more
    candidates per query (better recall, higher latency). Needs no training.
    """

    type_name = "hnsw"

    def build(self, vectors: np.ndarray) -> BuiltIndex:
        dim = vectors.shape[1]
        index = faiss.IndexHNSWFlat(dim, self.config.hnsw_m, faiss.METRIC_INNER_PRODUCT)
        index.hnsw.efConstruction = self.config.hnsw_ef_construction
        if len(vectors):
            index.add(vectors)
        self.configure_search(index)
        return BuiltIndex(
            index=index,
            requested_type="hnsw",
            effective_type="hnsw",
            params={
                "M": self.config.hnsw_m,
                "efConstruction": self.config.hnsw_ef_construction,
                "efSearch": self.config.hnsw_ef_search,
            },
        )

    def configure_search(self, index: Any) -> None:
        if hasattr(index, "hnsw"):
            index.hnsw.efSearch = self.config.hnsw_ef_search
