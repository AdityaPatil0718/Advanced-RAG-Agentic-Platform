"""SQLite-backed key/value cache with TTL, size accounting and statistics."""

from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from src.core.errors import CacheError


class CacheStats(BaseModel):
    namespace: str
    hits: int = 0
    misses: int = 0
    hit_ratio: float = 0.0
    entries: int = 0
    storage_bytes: int = 0
    avg_latency_ms: float = 0.0
    invalidations: list[dict[str, Any]] = Field(default_factory=list)


def stable_hash(*parts: Any) -> str:
    """Deterministic SHA-256 over JSON-serialised parts."""
    payload = json.dumps(parts, sort_keys=True, default=str, ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


class SqliteCache:
    """Namespaced persistent cache. Use ``path=None`` for an in-memory DB."""

    def __init__(
        self,
        namespace: str,
        path: Path | None = None,
        ttl_seconds: int = 24 * 3600,
        max_entries: int = 50_000,
    ) -> None:
        self.namespace = namespace
        self.ttl = ttl_seconds
        self.max_entries = max_entries
        self._lock = threading.RLock()
        self._hits = 0
        self._misses = 0
        self._lat_total = 0.0
        self._lat_n = 0
        self._invalidations: list[dict[str, Any]] = []
        try:
            if path is not None:
                Path(path).parent.mkdir(parents=True, exist_ok=True)
            self._db = sqlite3.connect(
                str(path) if path else ":memory:", check_same_thread=False
            )
            self._db.execute(
                "CREATE TABLE IF NOT EXISTS cache ("
                "ns TEXT NOT NULL, key TEXT NOT NULL, value BLOB NOT NULL, "
                "created REAL NOT NULL, expires REAL NOT NULL, size INTEGER NOT NULL, "
                "PRIMARY KEY (ns, key))"
            )
            self._db.commit()
        except sqlite3.Error as exc:
            raise CacheError(f"Cannot open cache database: {exc}") from exc

    # -- core operations --------------------------------------------------
    def get(self, key: str) -> bytes | None:
        start = time.perf_counter()
        with self._lock:
            row = self._db.execute(
                "SELECT value, expires FROM cache WHERE ns=? AND key=?",
                (self.namespace, key),
            ).fetchone()
            value: bytes | None = None
            if row is not None:
                if row[1] < time.time():
                    self._db.execute(
                        "DELETE FROM cache WHERE ns=? AND key=?", (self.namespace, key)
                    )
                    self._db.commit()
                else:
                    value = bytes(row[0])
            if value is None:
                self._misses += 1
            else:
                self._hits += 1
            self._lat_total += (time.perf_counter() - start) * 1000
            self._lat_n += 1
            return value

    def set(self, key: str, value: bytes) -> None:
        now = time.time()
        with self._lock:
            self._db.execute(
                "INSERT OR REPLACE INTO cache (ns,key,value,created,expires,size) "
                "VALUES (?,?,?,?,?,?)",
                (self.namespace, key, value, now, now + self.ttl, len(value)),
            )
            count = self._db.execute(
                "SELECT COUNT(*) FROM cache WHERE ns=?", (self.namespace,)
            ).fetchone()[0]
            if count > self.max_entries:
                self._db.execute(
                    "DELETE FROM cache WHERE rowid IN (SELECT rowid FROM cache WHERE ns=? "
                    "ORDER BY created ASC LIMIT ?)",
                    (self.namespace, count - self.max_entries),
                )
            self._db.commit()

    def get_json(self, key: str) -> Any | None:
        raw = self.get(key)
        return None if raw is None else json.loads(raw.decode("utf-8"))

    def set_json(self, key: str, value: Any) -> None:
        self.set(key, json.dumps(value, default=str).encode("utf-8"))

    # -- invalidation -----------------------------------------------------
    def clear(self, reason: str = "manual clear") -> int:
        with self._lock:
            cur = self._db.execute("DELETE FROM cache WHERE ns=?", (self.namespace,))
            self._db.commit()
            removed = cur.rowcount or 0
            self._invalidations.append(
                {"time": datetime.now().isoformat(timespec="seconds"),
                 "reason": reason, "entries_removed": removed}
            )
            self._invalidations = self._invalidations[-100:]
            return removed

    def reset_stats(self) -> None:
        with self._lock:
            self._hits = self._misses = self._lat_n = 0
            self._lat_total = 0.0

    # -- stats ------------------------------------------------------------
    def stats(self) -> CacheStats:
        with self._lock:
            entries, size = self._db.execute(
                "SELECT COUNT(*), COALESCE(SUM(size),0) FROM cache WHERE ns=?",
                (self.namespace,),
            ).fetchone()
            total = self._hits + self._misses
            return CacheStats(
                namespace=self.namespace,
                hits=self._hits,
                misses=self._misses,
                hit_ratio=self._hits / total if total else 0.0,
                entries=entries,
                storage_bytes=int(size),
                avg_latency_ms=self._lat_total / self._lat_n if self._lat_n else 0.0,
                invalidations=list(self._invalidations),
            )

    def close(self) -> None:
        with self._lock:
            self._db.close()
