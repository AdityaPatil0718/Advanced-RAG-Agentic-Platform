"""ChromaDB-backed vector store (persistent collection).

Chroma has its own HNSW index. Its options (``max_neighbors``,
``ef_construction``, ``ef_search``) are *not* FAISS Flat/IVF/HNSW and are
configured separately. ``ef_search`` can be changed on an existing
collection; ``ef_construction`` / ``max_neighbors`` are fixed at creation, so
changing them rebuilds the collection from its stored embeddings.
"""

from __future__ import annotations

import json
import os
import tempfile
import threading
from pathlib import Path
from typing import Any

import chromadb
from chromadb.config import Settings as ChromaSettings

from src.config.app_config import VectorStoreConfig
from src.core.errors import IndexConfigurationError, IndexCorruptionError, VectorStoreError
from src.core.models import Chunk, ChunkResult
from src.monitoring.logger import logger
from src.vector_store.base import (
    Filters,
    StoreInfo,
    VectorStore,
    chunk_from_record,
    flatten_chunk,
    make_result,
)

BATCH = 1000


def _where(filters: Filters | None) -> dict[str, Any] | None:
    if not filters:
        return None
    clauses = []
    for key, want in filters.items():
        if isinstance(want, (list, tuple, set)):
            clauses.append({key: {"$in": list(want)}})
        else:
            clauses.append({key: want})
    return clauses[0] if len(clauses) == 1 else {"$and": clauses}


class ChromaVectorStore(VectorStore):
    backend_name = "chroma"

    def __init__(
        self,
        config: VectorStoreConfig,
        persist_dir: Path,
        collection_name: str = "rag_documents",
        embedding_model: str = "",
        manifest_path: Path | None = None,
    ) -> None:
        self.config = config
        self.persist_dir = Path(persist_dir)
        self.collection_name = collection_name
        self.embedding_model = embedding_model
        self.manifest_path = manifest_path or (self.persist_dir.parent / "chroma_manifest.json")
        self._lock = threading.RLock()
        self.notes: list[str] = []
        self.persist_dir.mkdir(parents=True, exist_ok=True)
        try:
            self.client = chromadb.PersistentClient(
                path=str(self.persist_dir), settings=ChromaSettings(anonymized_telemetry=False)
            )
            self._manifest = self._read_manifest()
            self._check_embedding_model()
            self.collection = self._open_collection()
        except (VectorStoreError, IndexConfigurationError):
            raise
        except Exception as exc:
            raise IndexCorruptionError(
                f"Could not open Chroma store at {self.persist_dir}: {exc}. "
                "If the directory is corrupted, back it up and remove it, then re-ingest."
            ) from exc

    # -------------------------------------------------------------- manifest
    def _read_manifest(self) -> dict[str, Any]:
        if not self.manifest_path.exists():
            return {"revision": 0, "embedding_model": self.embedding_model, "dimension": 0}
        try:
            return json.loads(self.manifest_path.read_text("utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise IndexCorruptionError(f"Chroma manifest {self.manifest_path} unreadable: {exc}") from exc

    def _write_manifest(self) -> None:
        self.manifest_path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=self.manifest_path.parent, suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                json.dump(self._manifest, fh, indent=2)
            os.replace(tmp, self.manifest_path)
        except BaseException:
            if os.path.exists(tmp):
                os.unlink(tmp)
            raise

    def _check_embedding_model(self) -> None:
        stored = self._manifest.get("embedding_model", "")
        if self.embedding_model and stored and stored != self.embedding_model:
            raise IndexConfigurationError(
                f"This Chroma collection was built with embedding model '{stored}' but the "
                f"current model is '{self.embedding_model}'. Mixing embeddings is not allowed."
            )
        self._manifest.setdefault("embedding_model", self.embedding_model)

    def _bump(self) -> None:
        self._manifest["revision"] = int(self._manifest.get("revision", 0)) + 1
        self._manifest["embedding_model"] = self.embedding_model or self._manifest.get("embedding_model", "")
        self._write_manifest()

    @property
    def version(self) -> str:
        return f"{self.config.index_signature()}:r{self._manifest.get('revision', 0)}"

    # ------------------------------------------------------------ collection
    def _hnsw_cfg(self) -> dict[str, Any]:
        return {
            "space": "cosine",
            "ef_construction": self.config.chroma_ef_construction,
            "ef_search": self.config.chroma_ef_search,
            "max_neighbors": self.config.chroma_max_neighbors,
        }

    def _open_collection(self) -> Any:
        col = self.client.get_or_create_collection(
            name=self.collection_name,
            configuration={"hnsw": self._hnsw_cfg()},  # type: ignore[arg-type]  # dict form is accepted by chromadb
            embedding_function=None,
        )
        self._sync_search_params(col)
        return col

    def _current_hnsw(self, col: Any) -> dict[str, Any]:
        try:
            return dict((col.configuration or {}).get("hnsw") or {})
        except Exception:
            return {}

    def _sync_search_params(self, col: Any) -> None:
        self.notes = []
        cur = self._current_hnsw(col)
        want = self._hnsw_cfg()
        if cur.get("ef_search") not in (None, want["ef_search"]):
            col.modify(configuration={"hnsw": {"ef_search": want["ef_search"]}})
        for key in ("ef_construction", "max_neighbors"):
            if cur.get(key) not in (None, want[key]):
                self.notes.append(
                    f"Collection was created with {key}={cur.get(key)}; requested {want[key]}. "
                    "This parameter is fixed at creation - use 'Rebuild index' to apply it."
                )

    def reconfigure(self, config: VectorStoreConfig) -> None:
        """Apply new Chroma HNSW settings; rebuilds the collection if creation-time params changed."""
        with self._lock:
            self.config = config
            cur = self._current_hnsw(self.collection)
            need_rebuild = any(
                cur.get(k) not in (None, v)
                for k, v in (("ef_construction", config.chroma_ef_construction),
                             ("max_neighbors", config.chroma_max_neighbors))
            )
            if need_rebuild:
                data = self.collection.get(include=["embeddings", "documents", "metadatas"])
                self.client.delete_collection(self.collection_name)
                self.collection = self._open_collection()
                ids = list(data["ids"])
                for i in range(0, len(ids), BATCH):
                    sl = slice(i, i + BATCH)
                    self.collection.upsert(
                        ids=ids[sl],
                        embeddings=[list(map(float, e)) for e in data["embeddings"][sl]],
                        documents=data["documents"][sl],
                        metadatas=data["metadatas"][sl],
                    )
                logger.info("Chroma collection rebuilt with new HNSW parameters", chunks=len(ids))
            else:
                self._sync_search_params(self.collection)
            self._bump()

    # ------------------------------------------------------------ operations
    def add(self, chunks: list[Chunk], embeddings: list[list[float]]) -> list[str]:
        if len(chunks) != len(embeddings):
            raise VectorStoreError("chunks and embeddings must have the same length")
        if not chunks:
            return []
        with self._lock:
            dim = len(embeddings[0])
            known = int(self._manifest.get("dimension", 0))
            if known and known != dim:
                raise IndexConfigurationError(
                    f"Embedding dimension {dim} does not match the collection dimension {known}."
                )
            try:
                for i in range(0, len(chunks), BATCH):
                    sl = slice(i, i + BATCH)
                    self.collection.upsert(
                        ids=[c.id for c in chunks[sl]],
                        embeddings=embeddings[sl],
                        documents=[c.text for c in chunks[sl]],
                        metadatas=[flatten_chunk(c) for c in chunks[sl]],
                    )
            except Exception as exc:
                raise VectorStoreError(f"Chroma add failed: {exc}") from exc
            self._manifest["dimension"] = dim
            self._bump()
        return [c.id for c in chunks]

    def update(self, chunks: list[Chunk], embeddings: list[list[float]]) -> int:
        with self._lock:
            existing = set(self.collection.get(ids=[c.id for c in chunks], include=[])["ids"])
            unknown = [c.id for c in chunks if c.id not in existing]
            if unknown:
                raise VectorStoreError(f"Cannot update unknown chunk ids: {unknown[:5]}")
            self.add(chunks, embeddings)
        return len(chunks)

    def search(
        self, query_embedding: list[float], top_k: int = 10, filters: Filters | None = None
    ) -> list[ChunkResult]:
        with self._lock:
            n = self.collection.count()
            if n == 0 or top_k <= 0:
                return []
            try:
                res = self.collection.query(
                    query_embeddings=[query_embedding],
                    n_results=min(top_k, n),
                    where=_where(filters),
                    include=["documents", "metadatas", "distances"],
                )
            except Exception as exc:
                raise VectorStoreError(f"Chroma search failed: {exc}") from exc
        out: list[ChunkResult] = []
        for cid, doc, meta, dist in zip(
            res["ids"][0], res["documents"][0], res["metadatas"][0], res["distances"][0], strict=True
        ):
            out.append(make_result(chunk_from_record(cid, doc, meta or {}), 1.0 - float(dist)))
        return out

    def delete_documents(self, document_ids: list[str]) -> int:
        with self._lock:
            before = self.collection.count()
            self.collection.delete(where={"document_id": {"$in": list(document_ids)}})
            removed = before - self.collection.count()
            if removed:
                self._bump()
            return removed

    def delete_chunks(self, chunk_ids: list[str]) -> int:
        with self._lock:
            before = self.collection.count()
            self.collection.delete(ids=list(chunk_ids))
            removed = before - self.collection.count()
            if removed:
                self._bump()
            return removed

    def get_all(self, filters: Filters | None = None) -> list[Chunk]:
        with self._lock:
            out: list[Chunk] = []
            offset = 0
            while True:
                page = self.collection.get(
                    where=_where(filters), limit=BATCH, offset=offset,
                    include=["documents", "metadatas"],
                )
                ids = page["ids"]
                if not ids:
                    return out
                for cid, doc, meta in zip(ids, page["documents"], page["metadatas"], strict=True):
                    out.append(chunk_from_record(cid, doc, meta or {}))
                offset += len(ids)

    def get_embeddings(self, chunk_ids: list[str]) -> dict[str, list[float]]:
        with self._lock:
            data = self.collection.get(ids=list(chunk_ids), include=["embeddings"])
            return {i: list(map(float, e)) for i, e in zip(data["ids"], data["embeddings"], strict=True)}

    def count(self) -> int:
        with self._lock:
            return int(self.collection.count())

    def clear(self) -> None:
        with self._lock:
            self.client.delete_collection(self.collection_name)
            self.collection = self._open_collection()
            self._manifest["dimension"] = 0
            self._bump()

    def persist(self) -> None:
        return None  # Chroma's PersistentClient writes through on every operation

    def info(self) -> StoreInfo:
        with self._lock:
            docs = {m.get("document_id") for m in self.collection.get(include=["metadatas"])["metadatas"] or []}
            cur = self._current_hnsw(self.collection)
            return StoreInfo(
                backend="chroma",
                count=self.collection.count(),
                documents=len(docs),
                dimension=int(self._manifest.get("dimension", 0)),
                embedding_model=self.embedding_model or self._manifest.get("embedding_model", ""),
                index_type="hnsw (chroma-managed)",
                effective_index_type="hnsw (chroma-managed)",
                index_params={k: cur.get(k) for k in ("space", "max_neighbors", "ef_construction", "ef_search")},
                notes=list(self.notes),
                persist_path=str(self.persist_dir),
                revision=int(self._manifest.get("revision", 0)),
                version=self.version,
            )
