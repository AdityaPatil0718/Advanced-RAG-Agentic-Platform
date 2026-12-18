from __future__ import annotations

from typing import Any

import faiss
import numpy as np

from src.indexing.base import BuiltIndex, FaissIndexBuilder

# FAISS warns below 39 training points per centroid; we use it as the minimum.
MIN_POINTS_PER_CENTROID = 39


class IVFIndexBuilder(FaissIndexBuilder):
    """Inverted-file index: k-means partitions the space into ``nlist`` cells and
    a query only scans the ``nprobe`` closest cells (approximate, faster).

    IVF must be *trained* on vectors first. With too few vectors the requested
    ``nlist`` is reduced; if even 2 clusters cannot be trained sensibly the
    builder falls back to an exact Flat index and reports why.
    """

    type_name = "ivf"

    def effective_nlist(self, n: int) -> int:
        return min(self.config.ivf_nlist, n // MIN_POINTS_PER_CENTROID)

    def build(self, vectors: np.ndarray) -> BuiltIndex:
        n, dim = vectors.shape
        nlist = self.effective_nlist(n)
        if nlist < 2:
            flat = self.new_flat(dim)
            if n:
                flat.add(vectors)
            return BuiltIndex(
                index=flat,
                requested_type="ivf",
                effective_type="flat",
                fallback_reason=(
                    f"IVF needs >= {2 * MIN_POINTS_PER_CENTROID} vectors to train 2 clusters "
                    f"(have {n}); using exact Flat search until enough vectors exist."
                ),
            )
        quantizer = faiss.IndexFlatIP(dim)
        index = faiss.IndexIVFFlat(quantizer, dim, nlist, faiss.METRIC_INNER_PRODUCT)
        index.train(vectors)
        index.add(vectors)
        self.configure_search(index)
        reason = (
            f"nlist reduced from {self.config.ivf_nlist} to {nlist} (only {n} vectors)"
            if nlist < self.config.ivf_nlist else ""
        )
        return BuiltIndex(
            index=index,
            requested_type="ivf",
            effective_type="ivf",
            params={"nlist": nlist, "nprobe": index.nprobe, "trained_on": n},
            fallback_reason=reason,
        )

    def configure_search(self, index: Any) -> None:
        if hasattr(index, "nprobe"):
            index.nprobe = max(1, min(self.config.ivf_nprobe, int(index.nlist)))
