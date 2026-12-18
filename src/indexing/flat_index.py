from __future__ import annotations

from typing import Any

import numpy as np

from src.indexing.base import BuiltIndex, FaissIndexBuilder


class FlatIndexBuilder(FaissIndexBuilder):
    """Exact nearest-neighbour search (brute force). Accuracy baseline, O(n) per query."""

    type_name = "flat"

    def build(self, vectors: np.ndarray) -> BuiltIndex:
        index = self.new_flat(vectors.shape[1])
        if len(vectors):
            index.add(vectors)
        return BuiltIndex(index=index, requested_type="flat", effective_type="flat")

    def configure_search(self, index: Any) -> None:
        return None
