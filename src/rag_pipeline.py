from __future__ import annotations

import asyncio
import os
import shutil
import time
from pathlib import Path
from typing import Any

import google.generativeai as genai

from src.chunking.hierarchical import HierarchicalChunker
from src.chunking.recursive import RecursiveChunker
from src.chunking.semantic import SemanticChunker
from src.config.settings import settings
from src.core.errors import RAGError
from src.core.models import (
    Document,
    DocumentSummary,
    IngestResult,
    QueryRequest,
    QueryResponse,
)
from src.embedding.gemini_embedder import GeminiEmbedder
from src.generation.gemini_generator import GeminiGenerator
from src.ingestion.loader import DocumentLoader
from src.monitoring.logger import Timer, logger
from src.optimization.token_optimizer import TokenOptimizer
from src.retrieval.hybrid_retriever import HybridRetriever
from src.retrieval.multi_query import MultiQueryExpansion
from src.retrieval.reranker import LLMReranker
from src.retrieval.vector_retriever import VectorRetriever
from src.vector_store import VectorStore


class RAGPipeline:
    """Production-grade RAG pipeline orchestrating ingestion, retrieval, and generation."""

    def __init__(self, api_key: str | None = None):
        if api_key:
            os.environ["GEMINI_API_KEY"] = api_key
        settings.validate_api_key()
        genai.configure(api_key=settings.GEMINI_API_KEY)

        self.loader = DocumentLoader(max_concurrent=settings.MAX_CONCURRENT_INGESTIONS)
        self.chunker = self._build_chunker()
        self.embedder = GeminiEmbedder()
        self.vector_store = VectorStore(settings.CHROMA_PERSIST_DIR)
        self.retriever = self._build_retriever()
        self.multi_query = MultiQueryExpansion()
        self.reranker = LLMReranker()
        self.generator = GeminiGenerator()
        self.token_optimizer = TokenOptimizer(settings.MAX_CONTEXT_TOKENS)
        self.processed_files: set[str] = set()
        self.documents: dict[str, Document] = {}
        self.processed_paths: set[str] = set()

    def _build_chunker(self):
        strategy = settings.CHUNK_STRATEGY
        if strategy == "recursive":
            return RecursiveChunker(settings.CHUNK_SIZE, settings.CHUNK_OVERLAP)
        elif strategy == "hierarchical":
            return HierarchicalChunker()
        return SemanticChunker(settings.CHUNK_SIZE, settings.CHUNK_OVERLAP)

    def _build_retriever(self):
        vector_retriever = VectorRetriever(self.vector_store, settings.TOP_K_RETRIEVAL)
        if settings.RETRIEVAL_STRATEGY == "hybrid":
            return HybridRetriever(vector_retriever, top_k=settings.TOP_K_RETRIEVAL)
        return vector_retriever

    async def ingest_pdf(self, pdf_path: str) -> IngestResult:
        start = time.perf_counter()
        filename = Path(pdf_path).name
        abs_path = str(Path(pdf_path).resolve())

        if abs_path in self.processed_paths:
            return IngestResult(
                filename=filename, status="skipped",
                message=f"{filename} already processed",
            )

        try:
            with Timer(f"Ingesting {filename}"):
                document = await self.loader.load(pdf_path)
                chunks = self.chunker.chunk(document)

                if not chunks:
                    return IngestResult(
                        filename=filename, status="warning",
                        message=f"No extractable content in {filename}",
                    )

                texts = [c.text for c in chunks]
                embeddings = await self.embedder.embed_batch(texts)

                chunk_dicts = []
                for c, emb in zip(chunks, embeddings):
                    c.embedding = emb
                    chunk_dicts.append({
                        "id": c.id,
                        "document_id": c.document_id,
                        "text": c.text,
                        "tokens": c.tokens,
                        "page_num": c.page_num,
                        "chunk_index": c.chunk_index,
                        "source": c.source,
                        "has_images": c.has_images,
                        "embedding": emb,
                        "metadata": c.metadata,
                    })

                self.vector_store.add_chunks(chunk_dicts, embeddings)
                self.documents[document.id] = document
                self.processed_files.add(filename)
                self.processed_paths.add(abs_path)

                latency = (time.perf_counter() - start) * 1000
                logger.info(
                    f"Ingested {filename}",
                    pages=document.page_count,
                    images=document.image_count,
                    chunks=len(chunks),
                    tokens=document.total_tokens,
                    latency_ms=f"{latency:.0f}",
                )

                return IngestResult(
                    document_id=document.id,
                    filename=filename,
                    status="success",
                    pages=document.page_count,
                    images=document.image_count,
                    chunks=len(chunks),
                    total_tokens=document.total_tokens,
                    latency_ms=latency,
                )

        except RAGError:
            raise
        except Exception as e:
            logger.error(f"Ingestion failed for {filename}", error=str(e))
            return IngestResult(
                filename=filename, status="error",
                message=str(e),
            )

    async def ingest_pdfs(self, pdf_paths: list[str]) -> list[IngestResult]:
        results = []
        for path in pdf_paths:
            result = await self.ingest_pdf(path)
            results.append(result)
        return results

    async def aquery(self, request: QueryRequest | str) -> QueryResponse:
        start = time.perf_counter()
        query = request.query if isinstance(request, QueryRequest) else request

        with Timer("Query processing"):
            query_embedding = await self.embedder.embed_query(query)

            if settings.USE_MULTI_QUERY and isinstance(request, QueryRequest):
                top_k = request.top_k
            else:
                top_k = settings.TOP_K_RETRIEVAL

            if settings.USE_MULTI_QUERY:
                chunk_results = await self.multi_query.expand_and_retrieve(
                    query, self.retriever, query_embedding, top_k * 2,
                )
            elif isinstance(self.retriever, HybridRetriever):
                chunk_results = await self.retriever.retrieve_with_query_text(
                    query, query_embedding, top_k,
                )
            else:
                chunk_results = await self.retriever.retrieve(query_embedding, top_k)

            if not chunk_results:
                latency = (time.perf_counter() - start) * 1000
                return QueryResponse(
                    answer="No relevant information found in the uploaded documents.",
                    total_tokens_used=0,
                    latency_ms=latency,
                )

            if settings.USE_RERANKING:
                chunk_results = await self.reranker.rerank(
                    query, chunk_results, settings.TOP_K_RERANK,
                )

            chunk_results, total_tokens = self.token_optimizer.optimize_context(
                chunk_results,
            )

            answer = await self.generator.generate(query, chunk_results)

            sources = list(set(c.chunk.source for c in chunk_results))
            latency = (time.perf_counter() - start) * 1000

            logger.info(
                "Query answered",
                chunks=len(chunk_results),
                tokens=total_tokens,
                sources=len(sources),
                latency_ms=f"{latency:.0f}",
            )

            return QueryResponse(
                answer=answer,
                chunks=chunk_results,
                total_tokens_used=total_tokens,
                sources=sources,
                latency_ms=latency,
            )

    def query(self, question: str) -> dict[str, Any]:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        try:
            resp = loop.run_until_complete(self.aquery(question))
        finally:
            loop.close()
        return self._response_to_dict(resp)

    def _response_to_dict(self, resp: QueryResponse) -> dict[str, Any]:
        return {
            "answer": resp.answer,
            "context_chunks": len(resp.chunks),
            "total_tokens_used": resp.total_tokens_used,
            "sources": resp.sources,
            "latency_ms": f"{resp.latency_ms:.0f}",
            "retrieved_chunks": [
                {
                    "source": c.chunk.source,
                    "page": c.chunk.page_num,
                    "relevance": f"{c.relevance_score:.2f}",
                    "text_preview": c.chunk.text_preview,
                }
                for c in resp.chunks[:5]
            ],
        }

    def clear(self):
        self.vector_store.delete_collection()
        self.processed_files.clear()
        self.processed_paths.clear()
        self.documents.clear()
        temp_path = Path(settings.TEMP_DIR)
        if temp_path.exists():
            shutil.rmtree(temp_path)
        temp_path.mkdir(parents=True, exist_ok=True)
        logger.info("All data cleared")

    def get_stats(self) -> dict[str, Any]:
        return {
            "documents_processed": len(self.processed_files),
            "chunks_stored": self.vector_store.count(),
            "files": sorted(self.processed_files),
            "cached_embeddings": self.embedder.cache.size,
            "documents": [
                DocumentSummary(
                    document_id=doc_id,
                    filename=doc.filename,
                    chunk_count=0,
                    total_tokens=doc.total_tokens,
                    page_count=doc.page_count,
                    image_count=doc.image_count,
                    created_at=doc.created_at,
                )
                for doc_id, doc in self.documents.items()
            ],
        }
