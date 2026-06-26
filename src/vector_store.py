from __future__ import annotations

import uuid
from typing import Any

import chromadb
from chromadb.config import Settings


class VectorStore:
    """ChromaDB-based vector store with persistent storage."""

    def __init__(self, persist_dir: str = "./chroma_db"):
        self.client = chromadb.PersistentClient(
            path=persist_dir,
            settings=Settings(anonymized_telemetry=False),
        )
        self.collection = self.client.get_or_create_collection(
            name="rag_documents",
            metadata={"hnsw:space": "cosine"},
        )

    def add_chunks(
        self, chunks: list[dict[str, Any]], embeddings: list[list[float]]
    ) -> list[str]:
        ids = [c.get("id", str(uuid.uuid4())) for c in chunks]
        texts = [c["text"] for c in chunks]
        metadatas = [
            {
                "document_id": c.get("document_id", ""),
                "source": c.get("source", ""),
                "page_num": c.get("page_num", 0),
                "tokens": c.get("tokens", 0),
                "chunk_index": c.get("chunk_index", 0),
                "has_images": str(c.get("has_images", False)),
            }
            for c in chunks
        ]

        self.collection.add(
            ids=ids,
            embeddings=embeddings,
            documents=texts,
            metadatas=metadatas,
        )
        return ids

    def search(
        self, query_embedding: list[float], top_k: int = 10
    ) -> list[dict[str, Any]]:
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k,
        )

        formatted = []
        for i in range(len(results["ids"][0])):
            formatted.append(
                {
                    "id": results["ids"][0][i],
                    "text": results["documents"][0][i],
                    "metadata": results["metadatas"][0][i]
                    if results["metadatas"]
                    else {},
                    "distance": (
                        results["distances"][0][i] if results["distances"] else 0.0
                    ),
                }
            )
        return formatted

    def get_all_documents(self) -> list[dict[str, Any]]:
        results = self.collection.get()
        formatted = []
        for i in range(len(results["ids"])):
            formatted.append(
                {
                    "id": results["ids"][i],
                    "text": results["documents"][i],
                    "metadata": results["metadatas"][i]
                    if results["metadatas"]
                    else {},
                }
            )
        return formatted

    def delete_collection(self):
        self.client.delete_collection("rag_documents")
        self.collection = self.client.get_or_create_collection(
            name="rag_documents",
            metadata={"hnsw:space": "cosine"},
        )

    def count(self) -> int:
        return self.collection.count()
