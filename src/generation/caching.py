from __future__ import annotations

import hashlib
import threading
from collections import OrderedDict

import numpy as np


class SemanticCache:
    """LRU cache with semantic similarity matching for LLM responses.

    Returns a cached response if a semantically similar query exists.
    Uses cosine similarity on embedding-like hash vectors (simulated).
    For production, use actual embeddings via the embedder.
    """

    def __init__(self, capacity: int = 1000, similarity_threshold: float = 0.92):
        self.capacity = capacity
        self.similarity_threshold = similarity_threshold
        self._cache: OrderedDict[str, tuple[str, bytes]] = OrderedDict()
        self._lock = threading.RLock()

    def _hash(self, text: str) -> bytes:
        return hashlib.sha256(text.encode("utf-8")).digest()

    def _cosine_sim(self, a: bytes, b: bytes) -> float:
        a_arr = np.frombuffer(a, dtype=np.uint8).astype(np.float32)
        b_arr = np.frombuffer(b, dtype=np.uint8).astype(np.float32)
        if np.linalg.norm(a_arr) == 0 or np.linalg.norm(b_arr) == 0:
            return 0.0
        return float(np.dot(a_arr, b_arr) / (np.linalg.norm(a_arr) * np.linalg.norm(b_arr)))

    def get(self, query: str) -> str | None:
        q_hash = self._hash(query)
        with self._lock:
            best_score = 0.0
            best_answer: str | None = None
            for cached_query, (answer, c_hash) in self._cache.items():
                score = self._cosine_sim(q_hash, c_hash)
                if score > best_score:
                    best_score = score
                    best_answer = answer
                    if score >= self.similarity_threshold:
                        self._cache.move_to_end(cached_query)
                        return answer
            return best_answer if best_score >= self.similarity_threshold else None

    def set(self, query: str, answer: str):
        q_hash = self._hash(query)
        with self._lock:
            self._cache[query] = (answer, q_hash)
            self._cache.move_to_end(query)
            while len(self._cache) > self.capacity:
                self._cache.popitem(last=False)

    def clear(self):
        with self._lock:
            self._cache.clear()

    @property
    def size(self) -> int:
        with self._lock:
            return len(self._cache)
