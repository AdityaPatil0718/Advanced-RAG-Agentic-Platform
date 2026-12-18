"""Embedding cache: in-process LRU in front of an optional persistent cache.

Keys are SHA-256 over (model, task type, text) so a model/version change can
never return vectors produced by another model.
"""

from __future__ import annotations

import threading
import time
from collections import OrderedDict

import numpy as np

from src.cache.base import CacheStats, SqliteCache, stable_hash


class EmbeddingCache:
    def __init__(
        self,
        capacity: int = 10000,
        persistent: SqliteCache | None = None,
        enabled: bool = True,
    ) -> None:
        self.capacity = capacity
        self.enabled = enabled
        self._persistent = persistent
        self._lru: OrderedDict[str, list[float]] = OrderedDict()
        self._lock = threading.RLock()
        self._hits = 0
        self._misses = 0
        self._lat_total = 0.0
        self._lat_n = 0

    @staticmethod
    def make_key(text: str, model: str = "", task: str = "") -> str:
        return stable_hash("emb", model, task, text)

    def get(self, text: str, *, model: str = "", task: str = "") -> list[float] | None:
        if not self.enabled:
            return None
        start = time.perf_counter()
        key = self.make_key(text, model, task)
        value: list[float] | None = None
        with self._lock:
            if key in self._lru:
                self._lru.move_to_end(key)
                value = self._lru[key]
        if value is None and self._persistent is not None:
            raw = self._persistent.get(key)
            if raw is not None:
                value = np.frombuffer(raw, dtype=np.float32).astype(float).tolist()
                self._remember(key, value)
        with self._lock:
            if value is None:
                self._misses += 1
            else:
                self._hits += 1
            self._lat_total += (time.perf_counter() - start) * 1000
            self._lat_n += 1
        return value

    def set(self, text: str, embedding: list[float], *, model: str = "", task: str = "") -> None:
        if not self.enabled:
            return
        key = self.make_key(text, model, task)
        self._remember(key, embedding)
        if self._persistent is not None:
            self._persistent.set(key, np.asarray(embedding, dtype=np.float32).tobytes())

    def _remember(self, key: str, value: list[float]) -> None:
        with self._lock:
            self._lru[key] = value
            self._lru.move_to_end(key)
            while len(self._lru) > self.capacity:
                self._lru.popitem(last=False)

    def clear(self, reason: str = "manual clear") -> None:
        with self._lock:
            self._lru.clear()
        if self._persistent is not None:
            self._persistent.clear(reason)

    @property
    def size(self) -> int:
        with self._lock:
            return len(self._lru)

    def stats(self) -> CacheStats:
        base = self._persistent.stats() if self._persistent else CacheStats(namespace="embedding")
        with self._lock:
            total = self._hits + self._misses
            base.hits, base.misses = self._hits, self._misses
            base.hit_ratio = self._hits / total if total else 0.0
            base.avg_latency_ms = self._lat_total / self._lat_n if self._lat_n else 0.0
            if self._persistent is None:
                base.entries = len(self._lru)
                dim = len(next(iter(self._lru.values()))) if self._lru else 0
                base.storage_bytes = len(self._lru) * dim * 4
        return base
