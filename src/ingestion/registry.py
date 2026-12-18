"""Persistent registry of ingested documents (survives restarts)."""

from __future__ import annotations

import json
import os
import tempfile
import threading
from datetime import datetime
from pathlib import Path

from pydantic import BaseModel, Field

from src.core.errors import IngestionError


class DocumentRecord(BaseModel):
    id: str
    filename: str
    pages: int = 0
    images: int = 0
    tokens: int = 0
    chunks: int = 0
    status: str = "ingested"  # ingested | failed
    chunk_strategy: str = ""
    chunk_params: dict = Field(default_factory=dict)
    backend: str = ""
    error: str = ""
    created_at: datetime = Field(default_factory=datetime.now)

    @property
    def key(self) -> str:
        return f"{self.backend}:{self.id}"


class DocumentRegistry:
    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self._lock = threading.RLock()
        self._records: dict[str, DocumentRecord] = {}
        self._load()

    def _load(self) -> None:
        if not self.path.exists():
            return
        try:
            raw = json.loads(self.path.read_text("utf-8"))
            self._records = {k: DocumentRecord.model_validate(v) for k, v in raw.items()}
        except (json.JSONDecodeError, ValueError) as exc:
            raise IngestionError(
                f"Document registry {self.path} is corrupted: {exc}. "
                "Move the file away to rebuild it by re-ingesting documents."
            ) from exc

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=self.path.parent, suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                json.dump({k: json.loads(v.model_dump_json()) for k, v in self._records.items()}, fh, indent=2)
            os.replace(tmp, self.path)
        except BaseException:
            if os.path.exists(tmp):
                os.unlink(tmp)
            raise

    def upsert(self, record: DocumentRecord) -> None:
        with self._lock:
            self._records[record.key] = record
            self._save()

    def get(self, doc_id: str, backend: str) -> DocumentRecord | None:
        with self._lock:
            return self._records.get(f"{backend}:{doc_id}")

    def remove(self, doc_id: str, backend: str) -> bool:
        with self._lock:
            existed = self._records.pop(f"{backend}:{doc_id}", None) is not None
            if existed:
                self._save()
            return existed

    def list(self, backend: str | None = None) -> list[DocumentRecord]:
        with self._lock:
            recs = list(self._records.values())
        if backend:
            recs = [r for r in recs if r.backend == backend]
        return sorted(recs, key=lambda r: r.created_at)

    def clear(self, backend: str | None = None) -> None:
        with self._lock:
            if backend:
                self._records = {k: v for k, v in self._records.items() if v.backend != backend}
            else:
                self._records.clear()
            self._save()
