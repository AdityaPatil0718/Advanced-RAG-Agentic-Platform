"""FAISS-backed vector store.

Source of truth on disk: ``vectors.npy`` (unit vectors) + ``records.json``
(ids, texts, flat metadata, same row order) + ``manifest.json`` (commit
marker with counts, dimension, embedding model, revision). The FAISS index
file is derived data and is rebuilt from the vectors whenever it is missing,
corrupt, out of sync, or the index configuration changes. That keeps ids and
vectors synchronized and makes delete/update (unsupported by HNSW/IVF)
trivial and safe.
"""

from __future__ import annotations

import json
import os
import tempfile
import threading
from pathlib import Path
from typing import Any

import faiss
import numpy as np

from src.config.app_config import VectorStoreConfig
from src.core.errors import (
    IndexConfigurationError,
    IndexCorruptionError,
    VectorStoreError,
)
from src.core.models import Chunk, ChunkResult
from src.indexing import make_index_builder
from src.indexing.base import BuiltIndex
from src.monitoring.logger import logger
from src.vector_store.base import (
    Filters,
    StoreInfo,
    VectorStore,
    chunk_from_record,
    flatten_chunk,
    make_result,
    matches_filters,
)

FORMAT_VERSION = 1


def _normalize(vecs: np.ndarray) -> np.ndarray:
    vecs = np.asarray(vecs, dtype=np.float32)
    if vecs.ndim == 1:
        vecs = vecs[None, :]
    norms = np.linalg.norm(vecs, axis=1, keepdims=True)
    return vecs / np.where(norms == 0, 1.0, norms)


def _read_json(path: Path) -> Any:
    """Read JSON as UTF-8; accept cp1252 only for files written by builds before the encoding fix."""
    raw = path.read_bytes()
    try:
        return json.loads(raw.decode("utf-8"))
    except UnicodeDecodeError:
        value = json.loads(raw.decode("cp1252"))  # raises ValueError if this is not that legacy case either
        logger.warning("Read legacy cp1252-encoded index file; it will be rewritten as UTF-8", file=path.name)
        return value


def _atomic_write(path: Path, writer: Any, mode: str = "wb") -> None:
    fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    try:
        # Text files must be UTF-8 explicitly: Windows defaults to cp1252, which corrupted records.json.
        with os.fdopen(fd, mode, encoding=None if "b" in mode else "utf-8", newline=None if "b" in mode else "\n") as fh:
            writer(fh)
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


class FaissVectorStore(VectorStore):
    backend_name = "faiss"

    def __init__(
        self,
        config: VectorStoreConfig,
        persist_dir: Path | None = None,
        embedding_model: str = "",
    ) -> None:
        self.config = config
        self.dir = Path(persist_dir) if persist_dir else None
        self.embedding_model = embedding_model
        self._lock = threading.RLock()
        self._records: list[dict[str, Any]] = []  # {"id","text","meta"}
        self._vectors = np.zeros((0, 0), dtype=np.float32)
        self._row: dict[str, int] = {}
        self._index: Any = None
        self._built: BuiltIndex | None = None
        self._dim = 0
        self._revision = 0
        if self.dir is not None:
            self.dir.mkdir(parents=True, exist_ok=True)
            self._load()

    # ----------------------------------------------------------------- paths
    def _p(self, name: str) -> Path:
        assert self.dir is not None
        return self.dir / name

    @property
    def version(self) -> str:
        return f"{self.config.index_signature()}:r{self._revision}"

    # ------------------------------------------------------------- load/save
    def _load(self) -> None:
        manifest_path = self._p("manifest.json")
        if not manifest_path.exists():
            if any(self._p(n).exists() for n in ("records.json", "vectors.npy", "index.faiss")):
                raise IndexCorruptionError(
                    f"FAISS store at {self.dir} has data files but no manifest.json. "
                    "Restore the manifest or remove the directory to start fresh."
                )
            return
        try:
            manifest = _read_json(manifest_path)
            records = _read_json(self._p("records.json"))
            vectors = np.load(self._p("vectors.npy"), allow_pickle=False)
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            raise IndexCorruptionError(
                f"FAISS store at {self.dir} is unreadable: {exc}. "
                "Re-ingest your documents or restore a backup."
            ) from exc

        if manifest.get("format_version") != FORMAT_VERSION:
            raise IndexCorruptionError(f"Unsupported FAISS store format: {manifest.get('format_version')}")
        stored_model = manifest.get("embedding_model", "")
        if self.embedding_model and stored_model and stored_model != self.embedding_model:
            raise IndexConfigurationError(
                f"This FAISS store was built with embedding model '{stored_model}' but the "
                f"current model is '{self.embedding_model}'. Mixing embeddings is not allowed; "
                "clear the store or switch back to the original model."
            )
        n = int(manifest.get("count", -1))
        if not (len(records) == n == vectors.shape[0]):
            raise IndexCorruptionError(
                f"FAISS store out of sync: manifest={n}, records={len(records)}, "
                f"vectors={vectors.shape[0]}. Re-ingest or restore a backup."
            )
        ids = [r["id"] for r in records]
        if len(set(ids)) != len(ids):
            raise IndexCorruptionError("FAISS store contains duplicate chunk ids")

        self._records = records
        self._vectors = vectors.astype(np.float32, copy=False)
        self._dim = int(manifest.get("dimension", vectors.shape[1] if vectors.size else 0))
        self._revision = int(manifest.get("revision", 0))
        self.embedding_model = self.embedding_model or stored_model
        self._row = {rid: i for i, rid in enumerate(ids)}
        self._load_or_rebuild_index(manifest)

    def _load_or_rebuild_index(self, manifest: dict[str, Any]) -> None:
        idx_path = self._p("index.faiss")
        same_cfg = manifest.get("index_signature") == self.config.index_signature()
        if idx_path.exists() and same_cfg:
            try:
                index = faiss.read_index(str(idx_path))
                if index.ntotal == len(self._records) and (not len(self._records) or index.d == self._dim):
                    self._index = index
                    builder = make_index_builder(self.config)
                    builder.configure_search(index)
                    self._built = BuiltIndex(
                        index=index,
                        requested_type=self.config.faiss_index_type,
                        effective_type=manifest.get("effective_index_type", self.config.faiss_index_type),
                        params=manifest.get("index_params", {}),
                        fallback_reason=manifest.get("fallback_reason", ""),
                    )
                    return
                logger.warning("FAISS index out of sync with records; rebuilding", ntotal=index.ntotal)
            except Exception as exc:  # corrupt index file: derived data, rebuild
                logger.warning("FAISS index unreadable; rebuilding from vectors", error=str(exc)[:120])
        self._rebuild_index()
        self._save()

    def _save(self) -> None:
        if self.dir is None:
            return
        try:
            _atomic_write(self._p("vectors.npy"), lambda fh: np.save(fh, self._vectors, allow_pickle=False))
            _atomic_write(
                self._p("records.json"),
                lambda fh: fh.write(json.dumps(self._records, ensure_ascii=False)),
                mode="w",
            )
            if self._index is not None:
                faiss.write_index(self._index, str(self._p("index.faiss")))
            manifest = {
                "format_version": FORMAT_VERSION,
                "backend": "faiss",
                "count": len(self._records),
                "dimension": self._dim,
                "embedding_model": self.embedding_model,
                "revision": self._revision,
                "index_signature": self.config.index_signature(),
                "effective_index_type": self._built.effective_type if self._built else "",
                "index_params": self._built.params if self._built else {},
                "fallback_reason": self._built.fallback_reason if self._built else "",
            }
            # Manifest last: it is the commit marker.
            _atomic_write(self._p("manifest.json"), lambda fh: fh.write(json.dumps(manifest, indent=2)), mode="w")
        except OSError as exc:
            raise VectorStoreError(f"Failed to persist FAISS store: {exc}") from exc

    def persist(self) -> None:
        with self._lock:
            self._save()

    # ----------------------------------------------------------------- index
    def _rebuild_index(self) -> None:
        if not self._records:
            self._index, self._built = None, None
            return
        builder = make_index_builder(self.config)
        try:
            self._built = builder.build(self._vectors)
        except Exception as exc:
            raise IndexConfigurationError(
                f"Could not build FAISS {self.config.faiss_index_type} index: {exc}"
            ) from exc
        self._index = self._built.index
        if self._built.fallback_reason:
            logger.warning("FAISS index note", reason=self._built.fallback_reason)

    def _check_dim(self, vecs: np.ndarray) -> None:
        if self._dim and vecs.shape[1] != self._dim:
            raise IndexConfigurationError(
                f"Embedding dimension {vecs.shape[1]} does not match the store dimension "
                f"{self._dim}. The embedding model likely changed; mixing is not allowed."
            )

    # ------------------------------------------------------------ operations
    def add(self, chunks: list[Chunk], embeddings: list[list[float]]) -> list[str]:
        if len(chunks) != len(embeddings):
            raise VectorStoreError("chunks and embeddings must have the same length")
        if not chunks:
            return []
        vecs = _normalize(np.asarray(embeddings))
        with self._lock:
            self._check_dim(vecs)
            if not self._dim:
                self._dim = vecs.shape[1]
                self._vectors = np.zeros((0, self._dim), dtype=np.float32)
            existing = [c.id for c in chunks if c.id in self._row]
            if existing:
                self._remove_ids(set(existing))
            start = len(self._records)
            self._records.extend(
                {"id": c.id, "text": c.text, "meta": flatten_chunk(c)} for c in chunks
            )
            self._vectors = np.vstack([self._vectors, vecs])
            for i, c in enumerate(chunks):
                self._row[c.id] = start + i
            self._after_mutation(append_only=not existing, new_vecs=vecs)
        return [c.id for c in chunks]

    def update(self, chunks: list[Chunk], embeddings: list[list[float]]) -> int:
        if len(chunks) != len(embeddings):
            raise VectorStoreError("chunks and embeddings must have the same length")
        with self._lock:
            unknown = [c.id for c in chunks if c.id not in self._row]
            if unknown:
                raise VectorStoreError(f"Cannot update unknown chunk ids: {unknown[:5]}")
            vecs = _normalize(np.asarray(embeddings))
            self._check_dim(vecs)
            for c, v in zip(chunks, vecs, strict=True):
                r = self._row[c.id]
                self._records[r] = {"id": c.id, "text": c.text, "meta": flatten_chunk(c)}
                self._vectors[r] = v
            self._after_mutation(append_only=False)
        return len(chunks)

    def _remove_ids(self, ids: set[str]) -> int:
        keep = [i for i, r in enumerate(self._records) if r["id"] not in ids]
        removed = len(self._records) - len(keep)
        if removed:
            self._records = [self._records[i] for i in keep]
            self._vectors = self._vectors[keep] if keep else np.zeros((0, self._dim), dtype=np.float32)
            self._row = {r["id"]: i for i, r in enumerate(self._records)}
        return removed

    def delete_documents(self, document_ids: list[str]) -> int:
        wanted = set(document_ids)
        with self._lock:
            ids = {r["id"] for r in self._records if r["meta"].get("document_id") in wanted}
            return self._delete(ids)

    def delete_chunks(self, chunk_ids: list[str]) -> int:
        with self._lock:
            return self._delete({c for c in chunk_ids if c in self._row})

    def _delete(self, ids: set[str]) -> int:
        removed = self._remove_ids(ids)
        if removed:
            self._after_mutation(append_only=False)
        return removed

    def _after_mutation(self, append_only: bool, new_vecs: np.ndarray | None = None) -> None:
        """Keep the index current. Flat/HNSW can append; everything else rebuilds."""
        self._revision += 1
        can_append = (
            append_only
            and new_vecs is not None
            and self._index is not None
            and self._built is not None
            and self._built.effective_type in ("flat", "hnsw")
            and self._built.effective_type == self.config.faiss_index_type
        )
        if can_append:
            self._index.add(new_vecs)
        elif self._built is not None and self._built.effective_type == "ivf" and append_only and new_vecs is not None \
                and len(self._records) < 2 * int(self._built.params.get("trained_on", 0)):
            self._index.add(new_vecs)  # IVF: reuse trained centroids until the set has doubled
        else:
            self._rebuild_index()
        self._save()

    def search(
        self, query_embedding: list[float], top_k: int = 10, filters: Filters | None = None
    ) -> list[ChunkResult]:
        with self._lock:
            n = len(self._records)
            if n == 0 or top_k <= 0:
                return []
            q = _normalize(np.asarray(query_embedding))
            if q.shape[1] != self._dim:
                raise IndexConfigurationError(
                    f"Query dimension {q.shape[1]} != store dimension {self._dim}"
                )
            fetch = min(n, top_k if not filters else max(top_k * 4, 32))
            results: list[ChunkResult] = []
            while True:
                scores, ids = self._index.search(q, fetch)
                results = []
                for score, row in zip(scores[0], ids[0], strict=True):
                    if row < 0:
                        continue
                    rec = self._records[int(row)]
                    if matches_filters(rec["meta"], filters):
                        results.append(make_result(
                            chunk_from_record(rec["id"], rec["text"], rec["meta"]), float(score)
                        ))
                        if len(results) == top_k:
                            return results
                if fetch >= n or not filters:
                    return results
                fetch = min(n, fetch * 4)  # filtered out too many: widen the candidate pool

    # ------------------------------------------------------------- accessors
    def get_all(self, filters: Filters | None = None) -> list[Chunk]:
        with self._lock:
            return [
                chunk_from_record(r["id"], r["text"], r["meta"])
                for r in self._records
                if matches_filters(r["meta"], filters)
            ]

    def get_embeddings(self, chunk_ids: list[str]) -> dict[str, list[float]]:
        with self._lock:
            return {i: self._vectors[self._row[i]].tolist() for i in chunk_ids if i in self._row}

    def count(self) -> int:
        with self._lock:
            return len(self._records)

    def clear(self) -> None:
        with self._lock:
            self._records, self._row = [], {}
            self._vectors = np.zeros((0, self._dim), dtype=np.float32)
            self._index, self._built = None, None
            self._revision += 1
            self._save()
            if self.dir is not None and self._p("index.faiss").exists():
                self._p("index.faiss").unlink()

    # ------------------------------------------------------- reconfiguration
    def reconfigure(self, config: VectorStoreConfig) -> None:
        """Apply new index parameters by rebuilding from the stored vectors (no re-embedding)."""
        with self._lock:
            self.config = config
            self._rebuild_index()
            self._revision += 1
            self._save()

    def clone(self, config: VectorStoreConfig) -> FaissVectorStore:
        """In-memory copy with a different index configuration (strategy benchmarking)."""
        with self._lock:
            other = FaissVectorStore(config, None, self.embedding_model)
            other._records = [dict(r) for r in self._records]
            other._vectors = self._vectors.copy()
            other._dim = self._dim
            other._row = dict(self._row)
            other._rebuild_index()
            return other

    def info(self) -> StoreInfo:
        with self._lock:
            notes = []
            if self._built and self._built.fallback_reason:
                notes.append(self._built.fallback_reason)
            return StoreInfo(
                backend="faiss",
                count=len(self._records),
                documents=len({r["meta"].get("document_id") for r in self._records}),
                dimension=self._dim,
                embedding_model=self.embedding_model,
                index_type=self.config.faiss_index_type,
                effective_index_type=self._built.effective_type if self._built else "empty",
                index_params=self._built.params if self._built else {},
                notes=notes,
                persist_path=str(self.dir) if self.dir else "(memory)",
                revision=self._revision,
                version=self.version,
            )
