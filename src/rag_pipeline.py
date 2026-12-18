"""RAGPipeline: the single application service used by both FastAPI and Streamlit."""

from __future__ import annotations

import asyncio
import os
import shutil
import time
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import google.generativeai as genai

from src.agents.agent import AgentResult, ToolAgent
from src.agents.document_search import DocumentSearchOutput, DocumentSearchTool
from src.agents.tool_registry import ToolRegistry
from src.agents.web_search import WebSearchTool
from src.cache.answer_cache import AnswerCache
from src.cache.base import SqliteCache
from src.cache.embedding_cache import EmbeddingCache
from src.cache.retrieval_cache import RetrievalCache
from src.chunking.base import ChunkStats, summarize_chunks
from src.chunking.factory import build_chunker
from src.config.app_config import AppConfig, ChunkingConfig, ConfigManager
from src.config.settings import settings
from src.core.errors import ConfigurationError, RAGError
from src.core.interfaces import Embedder, LLMClient
from src.core.models import (
    AnswerEvaluation,
    Chunk,
    Citation,
    Document,
    DocumentSummary,
    IngestResult,
    QueryRequest,
    QueryResponse,
    RetrievalTrace,
    ToolCallRecord,
    WebResult,
)
from src.core.tokenizer import count_tokens, get_tokenizer
from src.embedding.gemini_embedder import GeminiEmbedder
from src.evaluation.answer_evaluator import AnswerEvaluator
from src.evaluation.retrieval_evaluator import EvalHistory, LLMRelevanceJudge, RetrievalEvaluator
from src.generation.citation_manager import CitationManager
from src.generation.gemini_generator import GeminiGenerator
from src.generation.llm_client import GeminiLLMClient
from src.ingestion.loader import DocumentLoader
from src.ingestion.registry import DocumentRecord, DocumentRegistry
from src.memory.conversation_manager import ConversationManager, MemoryContext
from src.memory.memory_store import MemoryStore
from src.memory.memory_summarizer import MemorySummarizer
from src.monitoring.logger import Timer, logger
from src.monitoring.metrics_collector import metrics
from src.optimization.context_compressor import CompressionReport, ContextCompressor
from src.optimization.token_optimizer import TokenOptimizer
from src.retrieval.hyde import HyDEGenerator
from src.retrieval.multi_query import MultiQueryExpansion
from src.retrieval.pipeline import RetrievalPipeline
from src.retrieval.query_processor import ConversationQueryRewriter, preprocess_query
from src.retrieval.reranker import LLMReranker
from src.vector_store import VectorStore, create_vector_store

NO_EVIDENCE = (
    "I could not find relevant information for this question in the uploaded documents"
    "{web}. Try rephrasing, uploading the relevant document, or enabling web search."
)


@dataclass
class PreparedQuery:
    question: str
    user_id: str
    session_id: str | None
    memory: MemoryContext
    search_query: str
    trace: RetrievalTrace | None
    web_results: list[WebResult]
    citations: list[Citation]
    chunks: list
    tool_calls: list[ToolCallRecord]
    prompt: str
    compression: CompressionReport | None
    fallbacks: list[str] = field(default_factory=list)
    decisions: list[str] = field(default_factory=list)
    cached_answer: dict[str, Any] | None = None
    cache_key: str = ""
    no_evidence: bool = False
    timings: dict[str, float] = field(default_factory=dict)
    start: float = 0.0


class RAGPipeline:
    def __init__(
        self,
        api_key: str | None = None,
        *,
        data_dir: Path | None = None,
        llm: LLMClient | None = None,
        embedder: Embedder | None = None,
        web_tool: WebSearchTool | None = None,
        config: AppConfig | None = None,
    ) -> None:
        if api_key:
            os.environ["GEMINI_API_KEY"] = api_key
            settings.GEMINI_API_KEY = api_key
        if llm is None or embedder is None:
            settings.validate_api_key()
            genai.configure(api_key=settings.GEMINI_API_KEY)

        self.data_dir = Path(data_dir) if data_dir else settings.data_dir
        self._injected_root = Path(data_dir) if data_dir else None
        self.config_manager = ConfigManager(self.data_dir / "config" / "app_config.json")
        self.config = config or self.config_manager.load()

        cache_path = self.data_dir / "cache" / "cache.sqlite" if self.config.cache.persist else None
        ttl = self.config.cache.ttl_seconds
        self._emb_backend = SqliteCache("embedding", cache_path, ttl, max_entries=200_000)
        self._ret_backend = SqliteCache("retrieval", cache_path, ttl)
        self._ans_backend = SqliteCache("answer", cache_path, ttl)
        c = self.config.cache
        self.embedding_cache = EmbeddingCache(settings.EMBEDDING_CACHE_SIZE, self._emb_backend, c.embedding_enabled)
        self.retrieval_cache = RetrievalCache(self._ret_backend, c.retrieval_enabled)
        self.answer_cache = AnswerCache(self._ans_backend, c.answer_enabled)

        self.llm: LLMClient = llm or GeminiLLMClient()
        self.embedder: Embedder = embedder or GeminiEmbedder(self.embedding_cache)
        self.loader = DocumentLoader(max_concurrent=settings.MAX_CONCURRENT_INGESTIONS)
        self.registry = DocumentRegistry(self.data_dir / "documents.json")
        self.store: VectorStore = self._open_store()

        self.reranker = LLMReranker(self.llm)
        self.compressor = ContextCompressor()
        self.token_optimizer = TokenOptimizer(self.config.retrieval.context_token_budget)
        self.citations = CitationManager()
        self.generator = GeminiGenerator(self.llm)
        self.rewriter = ConversationQueryRewriter(self.llm)
        self.answer_evaluator = AnswerEvaluator(self.llm)
        self.eval_history = EvalHistory(self.data_dir / "eval" / "retrieval_history.jsonl")

        self.memory_store = MemoryStore(self.data_dir / "memory" / "memory.sqlite")
        self.conversations = ConversationManager(
            self.memory_store, MemorySummarizer(self.llm), self.embedder, self.config.memory
        )

        self.tools = ToolRegistry()
        self.tools.register(DocumentSearchTool(self._search_documents))
        self.web_tool = web_tool or WebSearchTool()
        self.tools.register(self.web_tool)
        self._build_retrieval()
        self.documents: dict[str, Document] = {}  # in-session documents (not persisted)

    # ------------------------------------------------------------ construction
    def _open_store(self) -> VectorStore:
        return create_vector_store(
            self.config.vector_store, self.embedder.model_name or settings.EMBEDDING_MODEL,
            root=self._injected_root,
        )

    def _build_retrieval(self) -> None:
        self.retrieval = RetrievalPipeline(
            self.store, self.embedder,
            hyde=HyDEGenerator(self.llm), multi_query=MultiQueryExpansion(self.llm),
            reranker=self.reranker, cache=self.retrieval_cache,
            max_query_chars=settings.MAX_QUERY_CHARS,
        )

    def _retrieval_pipeline_for(self, store: VectorStore) -> RetrievalPipeline:
        """Uncached pipeline over an arbitrary store (used for strategy benchmarking)."""
        return RetrievalPipeline(
            store, self.embedder, hyde=HyDEGenerator(self.llm),
            multi_query=MultiQueryExpansion(self.llm), reranker=self.reranker, cache=None,
        )

    def retrieval_evaluator(self) -> RetrievalEvaluator:
        return RetrievalEvaluator(
            self.store, self._retrieval_pipeline_for, self.eval_history, LLMRelevanceJudge(self.llm)
        )

    # ------------------------------------------------------------ configuration
    def update_config(self, new: AppConfig) -> list[str]:
        """Apply and persist a new configuration. Returns human-readable notes."""
        new = new.model_copy(deep=True)  # never alias the caller's object
        old = self.config
        notes: list[str] = []
        if new.vector_store.backend != old.vector_store.backend:
            self.config = new
            self.store = self._open_store()
            notes.append(
                f"Switched to the {new.vector_store.backend.upper()} store, which holds "
                f"{self.store.count()} chunks. Documents ingested into the other backend are kept "
                "there untouched and are not searched; re-ingest to add them here."
            )
        elif new.vector_store != old.vector_store:
            self.store_reconfigure(new)
            notes.append("Index configuration applied by rebuilding the index from stored vectors.")
        self.config = new
        self.embedding_cache.enabled = new.cache.embedding_enabled
        self.retrieval_cache.enabled = new.cache.retrieval_enabled
        self.answer_cache.enabled = new.cache.answer_enabled
        self.conversations.config = new.memory
        self.token_optimizer.max_tokens = new.retrieval.context_token_budget
        self._build_retrieval()
        if new.vector_store != old.vector_store:
            self._invalidate_caches("index configuration changed")
        self.config_manager.save(new)
        return notes

    def store_reconfigure(self, new: AppConfig) -> None:
        reconf = getattr(self.store, "reconfigure", None)
        if reconf is None:
            raise ConfigurationError("The active store does not support reconfiguration")
        reconf(new.vector_store)

    def _invalidate_caches(self, reason: str) -> None:
        self.retrieval_cache.invalidate(reason)
        self.answer_cache.invalidate(reason)
        metrics.record_event("cache_invalidation", reason)

    # ----------------------------------------------------------------- ingestion
    async def prepare_document(self, path: str) -> Document:
        return await self.loader.load(path)

    async def chunk_document(
        self, document: Document, chunking: ChunkingConfig | None = None
    ) -> tuple[list[Chunk], ChunkStats]:
        cfg = chunking or self.config.chunking
        chunker = build_chunker(cfg, self.embedder)
        with metrics.timer("chunking"):
            chunks = await chunker.achunk(document)
        overlap = cfg.overlap if cfg.strategy == "fixed_size" else 0
        return chunks, summarize_chunks(chunks, overlap)

    async def ingest_prepared(
        self, document: Document, chunks: list[Chunk], chunking: ChunkingConfig | None = None
    ) -> IngestResult:
        start = time.perf_counter()
        cfg = chunking or self.config.chunking
        backend = self.config.vector_store.backend
        if not chunks:
            return IngestResult(
                filename=document.filename, status="warning",
                message=f"No extractable content in {document.filename}",
            )
        try:
            embeddings = await self.embedder.embed_batch([c.embedding_text for c in chunks])
            if self.registry.get(document.id, backend):  # re-ingest replaces the old copy
                await asyncio.to_thread(self.store.delete_documents, [document.id])
            await asyncio.to_thread(self.store.add, chunks, embeddings)
            self.registry.upsert(DocumentRecord(
                id=document.id, filename=document.filename, pages=document.page_count,
                images=document.image_count, tokens=document.total_tokens, chunks=len(chunks),
                chunk_strategy=cfg.strategy, chunk_params=cfg.model_dump(), backend=backend,
            ))
        except RAGError as exc:
            logger.error("Ingestion failed", file=document.filename, error=str(exc)[:200])
            metrics.record_error("ingestion", str(exc))
            return IngestResult(document_id=document.id, filename=document.filename,
                                status="error", message=str(exc))
        self.documents[document.id] = document
        self._invalidate_caches(f"documents changed: ingested {document.filename}")
        latency = (time.perf_counter() - start) * 1000
        metrics.record_latency("ingest", latency)
        return IngestResult(
            document_id=document.id, filename=document.filename, status="success",
            pages=document.page_count, images=document.image_count, chunks=len(chunks),
            total_tokens=document.total_tokens, latency_ms=latency,
        )

    async def ingest_pdf(self, pdf_path: str, *, replace: bool = False) -> IngestResult:
        filename = Path(pdf_path).name
        try:
            with Timer(f"Ingesting {filename}"):
                document = await self.prepare_document(pdf_path)
                if not replace and self.registry.get(document.id, self.config.vector_store.backend):
                    return IngestResult(
                        document_id=document.id, filename=filename, status="skipped",
                        message=f"{filename} is already ingested (identical content). "
                                "Use replace to re-ingest with the current settings.",
                    )
                chunks, _ = await self.chunk_document(document)
                return await self.ingest_prepared(document, chunks)
        except RAGError as exc:
            metrics.record_error("ingestion", str(exc))
            return IngestResult(filename=filename, status="error", message=str(exc))
        except Exception as exc:  # unexpected: report, record and keep other files going
            logger.error("Ingestion failed", file=filename, error=str(exc)[:200])
            metrics.record_error("ingestion", f"{type(exc).__name__}: {exc}")
            return IngestResult(filename=filename, status="error", message=f"{type(exc).__name__}: {exc}")

    async def ingest_pdfs(self, pdf_paths: list[str], *, replace: bool = False) -> list[IngestResult]:
        return [await self.ingest_pdf(p, replace=replace) for p in pdf_paths]

    async def delete_document(self, document_id: str) -> int:
        removed = await asyncio.to_thread(self.store.delete_documents, [document_id])
        self.registry.remove(document_id, self.config.vector_store.backend)
        self.documents.pop(document_id, None)
        self._invalidate_caches(f"documents changed: deleted {document_id}")
        return removed

    def clear(self) -> None:
        """Remove all documents from the *active* backend (the other backend is untouched)."""
        self.store.clear()
        self.registry.clear(self.config.vector_store.backend)
        self.documents.clear()
        temp = Path(settings.TEMP_DIR)
        if temp.exists():
            shutil.rmtree(temp, ignore_errors=True)
        temp.mkdir(parents=True, exist_ok=True)
        self._invalidate_caches("all documents cleared")
        logger.info("All data cleared", backend=self.config.vector_store.backend)

    # ---------------------------------------------------------------- retrieval
    async def _search_documents(
        self, query: str, filters: dict[str, Any] | None, top_k: int | None
    ) -> RetrievalTrace:
        cfg = self.config.retrieval
        if top_k is not None and top_k != cfg.top_k:
            cfg = cfg.model_copy(update={"top_k": top_k, "candidate_k": max(cfg.candidate_k, top_k)})
        return await self.retrieval.retrieve(query, cfg, filters)

    async def _prepare(self, request: QueryRequest) -> PreparedQuery:
        start = time.perf_counter()
        cfg = self.config
        question = preprocess_query(request.query, settings.MAX_QUERY_CHARS)
        timings: dict[str, float] = {}
        fallbacks: list[str] = []

        session_id = None
        memory = MemoryContext()
        if request.session_id:
            session_id = self.conversations.start_session(request.user_id, request.session_id)
            t = time.perf_counter()
            memory = await self.conversations.build_context(request.user_id, session_id, question)
            timings["memory"] = (time.perf_counter() - t) * 1000

        search_query = question
        if memory.history and cfg.memory.enabled and cfg.memory.rewrite_followups:
            try:
                search_query = await self.rewriter.rewrite(question, memory.history)
            except Exception as exc:
                fallbacks.append(f"Follow-up rewriting failed; using the question as written ({exc})")

        tool_calls: list[ToolCallRecord] = []
        trace: RetrievalTrace | None = None
        chunks: list = []
        if self.store.count() > 0:
            record, output = await self.tools.execute(
                "search_documents", {"query": search_query, "filters": request.filters, "top_k": request.top_k},
                timeout=float(settings.REQUEST_TIMEOUT_SECONDS),
            )
            tool_calls.append(record)
            if isinstance(output, DocumentSearchOutput):
                trace = output.trace
                chunks = trace.final
                fallbacks.extend(trace.fallbacks)
                timings.update({f"retrieval.{k}": v for k, v in trace.latency_ms.items()})
            elif record.error:
                fallbacks.append(f"Document search failed: {record.error}")

        web_results: list[WebResult] = []
        decisions: list[str] = []
        if cfg.tools.web_search_enabled:
            if not settings.SERPER_API_KEY and not getattr(self.web_tool, "api_key", ""):
                fallbacks.append("Web search is enabled but SERPER_API_KEY is not set")
            else:
                t = time.perf_counter()
                agent = ToolAgent(
                    self.llm, self.tools, max_iterations=cfg.tools.max_tool_iterations,
                    timeout=cfg.tools.tool_timeout_seconds, enabled_tools={"web_search"},
                )
                summary = (
                    f"{len(chunks)} chunks, best score "
                    f"{max((c.score for c in chunks), default=0):.3f}" if chunks
                    else "no documents uploaded or nothing relevant found"
                )
                agent_res: AgentResult = await agent.run(search_query, summary)
                tool_calls.extend(agent_res.tool_calls)
                web_results = agent_res.web_results[: cfg.tools.web_results_count]
                fallbacks.extend(agent_res.fallbacks)
                decisions = agent_res.decisions
                timings["tools"] = (time.perf_counter() - t) * 1000

        # Context compression and token-budgeted packing (docs share the budget with web results).
        report: CompressionReport | None = None
        packed: list = []
        if chunks:
            t = time.perf_counter()
            web_tokens = sum(count_tokens(f"{w.title} {w.snippet} {w.url}") + 16 for w in web_results)
            budget = max(256, cfg.retrieval.context_token_budget - web_tokens)
            compressed, report = self.compressor.compress(
                search_query, chunks,
                remove_redundant=cfg.retrieval.compress_remove_redundant,
                merge_adjacent=cfg.retrieval.compress_merge_adjacent,
                extract_sentences=cfg.retrieval.compress_extract_sentences,
                redundancy_threshold=cfg.retrieval.redundancy_threshold,
            )
            packed, used = self.token_optimizer.optimize_context(compressed, budget)
            report.output_chunks, report.output_tokens = len(packed), used
            timings["compression"] = (time.perf_counter() - t) * 1000

        citations = self.citations.build(packed, web_results)
        prompt = ""
        cached = None
        key = ""
        no_evidence = not citations
        if not no_evidence:
            prompt = self.generator.build_prompt(
                question, citations, history=memory.history, memory=memory.memory_text
            )
            if cfg.cache.answer_enabled and not web_results:  # web answers go stale quickly
                key = AnswerCache.make_key(
                    query=question, chunks=packed, store_version=self.store.version,
                    llm_model=self.llm.model_name, memory_fingerprint=memory.fingerprint,
                )
                cached = self.answer_cache.get(key)

        return PreparedQuery(
            question=question, user_id=request.user_id, session_id=session_id, memory=memory,
            search_query=search_query, trace=trace, web_results=web_results, citations=citations,
            chunks=packed, tool_calls=tool_calls, prompt=prompt, compression=report,
            fallbacks=fallbacks, decisions=decisions, cached_answer=cached, cache_key=key,
            no_evidence=no_evidence, timings=timings, start=start,
        )

    async def _finish(self, p: PreparedQuery, answer: str, from_cache: bool = False) -> QueryResponse:
        invalid: list[int] = []
        if not p.no_evidence:
            answer, invalid = self.citations.strip_invalid(answer, p.citations)
        if invalid:
            p.fallbacks.append(f"Removed citation markers that match no retrieved source: {invalid}")
            metrics.incr("citations.invalid_removed", len(invalid))

        if p.cache_key and not from_cache and not invalid and not p.no_evidence:
            self.answer_cache.put(p.cache_key, {"answer": answer})

        if p.session_id and self.config.memory.enabled:
            self.conversations.record_turn(
                p.user_id, p.session_id, p.question, answer,
                sources=[c.model_dump(exclude={"text"}) for c in p.citations],
                tool_calls=[t.model_dump() for t in p.tool_calls],
            )
            await self.conversations.maybe_summarize(p.user_id, p.session_id)

        latency = (time.perf_counter() - p.start) * 1000
        metrics.record_latency("total", latency)
        metrics.incr("queries")
        prompt_tokens = count_tokens(p.prompt) if p.prompt else 0
        sources = list(dict.fromkeys(c.label for c in p.citations))
        trace: dict[str, Any] = {
            "search_query": p.search_query,
            "retrieval": p.trace.model_dump(mode="json") if p.trace else None,
            "compression": p.compression.model_dump() if p.compression else None,
            "agent_decisions": p.decisions,
            "fallbacks": p.fallbacks,
            "timings_ms": {**p.timings, "total": latency},
            "invalid_citations_removed": invalid,
            "hyde_note": "Hypothetical HyDE text is never used as evidence." if p.trace and p.trace.hyde_text else "",
        }
        return QueryResponse(
            answer=answer, chunks=p.chunks, web_results=p.web_results, citations=p.citations,
            tool_calls=p.tool_calls, total_tokens_used=prompt_tokens, sources=sources,
            latency_ms=latency, session_id=p.session_id,
            memory_context=p.memory.memory_text, trace=trace, cached=from_cache,
        )

    # -------------------------------------------------------------------- query
    async def aquery(self, request: QueryRequest | str) -> QueryResponse:
        req = QueryRequest(query=request) if isinstance(request, str) else request
        p = await self._prepare(req)
        if p.no_evidence:
            web = " or on the web" if self.config.tools.web_search_enabled else ""
            return await self._finish(p, NO_EVIDENCE.format(web=web))
        if p.cached_answer is not None:
            metrics.incr("answer_cache.served")
            return await self._finish(p, p.cached_answer["answer"], from_cache=True)
        t = time.perf_counter()
        answer = await self.generator.generate(p.prompt)
        p.timings["generation"] = (time.perf_counter() - t) * 1000
        return await self._finish(p, answer)

    async def astream(self, request: QueryRequest | str) -> AsyncIterator[dict[str, Any]]:
        """Yields {"type": "token", "text"} events as Gemini streams them, then a
        {"type": "final", "response": QueryResponse} event."""
        req = QueryRequest(query=request) if isinstance(request, str) else request
        p = await self._prepare(req)
        if p.no_evidence or p.cached_answer is not None:
            # Nothing is generated live: emit the stored/fixed text once and say so.
            if p.no_evidence:
                web = " or on the web" if self.config.tools.web_search_enabled else ""
                text, cached = NO_EVIDENCE.format(web=web), False
            else:
                text, cached = p.cached_answer["answer"], True  # type: ignore[index]
            yield {"type": "token", "text": text, "streamed": False}
            yield {"type": "final", "response": await self._finish(p, text, from_cache=cached)}
            return
        parts: list[str] = []
        t = time.perf_counter()
        async for piece in self.generator.generate_stream(p.prompt):
            parts.append(piece)
            yield {"type": "token", "text": piece, "streamed": True}
        p.timings["generation"] = (time.perf_counter() - t) * 1000
        yield {"type": "final", "response": await self._finish(p, "".join(parts).strip())}

    def query(self, question: str, **kwargs: Any) -> dict[str, Any]:
        from src.core.async_utils import run_sync

        resp = run_sync(self.aquery(QueryRequest(query=question, **kwargs)))
        return self._response_to_dict(resp)

    @staticmethod
    def _response_to_dict(resp: QueryResponse) -> dict[str, Any]:
        return {
            "answer": resp.answer,
            "context_chunks": len(resp.chunks),
            "total_tokens_used": resp.total_tokens_used,
            "sources": resp.sources,
            "latency_ms": f"{resp.latency_ms:.0f}",
            "retrieved_chunks": [
                {"source": c.chunk.source, "page": c.chunk.page_label,
                 "relevance": f"{(c.rerank_score if c.rerank_score is not None else c.score):.2f}",
                 "text_preview": c.chunk.text_preview}
                for c in resp.chunks[:5]
            ],
        }

    # --------------------------------------------------------------- evaluation
    async def evaluate_answer(
        self, response: QueryResponse, question: str, reference_answer: str | None = None
    ) -> AnswerEvaluation:
        if response.tool_calls and not response.citations:
            pass  # nothing special: evaluator reports N/A where evidence is missing
        return await self.answer_evaluator.evaluate(
            question, response.answer, response.citations, reference_answer
        )

    # -------------------------------------------------------------------- stats
    def get_stats(self) -> dict[str, Any]:
        backend = self.config.vector_store.backend
        recs = self.registry.list(backend)
        info = self.store.info()
        return {
            "backend": backend,
            "documents_processed": len(recs),
            "chunks_stored": info.count,
            "files": [r.filename for r in recs],
            "cached_embeddings": self.embedding_cache.size,
            "store": info.model_dump(),
            "tokenizer": get_tokenizer().name,
            "documents": [
                DocumentSummary(
                    document_id=r.id, filename=r.filename, chunk_count=r.chunks,
                    total_tokens=r.tokens, page_count=r.pages, image_count=r.images,
                    created_at=r.created_at, status=r.status, chunk_strategy=r.chunk_strategy,
                    backend=r.backend,
                )
                for r in recs
            ],
        }

    def cache_stats(self) -> dict[str, Any]:
        return {
            "embedding": self.embedding_cache.stats().model_dump(),
            "retrieval": self.retrieval_cache.stats().model_dump(),
            "answer": self.answer_cache.stats().model_dump(),
            "kv_cache": (
                "Transformer KV-cache controls are not exposed by the Gemini API used here, so none "
                "are used. The caches above are application-level (embeddings, retrieval, answers)."
            ),
        }

    def clear_caches(self, which: str = "all") -> None:
        if which in ("all", "embedding"):
            self.embedding_cache.clear("manual clear")
        if which in ("all", "retrieval"):
            self.retrieval_cache.invalidate("manual clear")
        if which in ("all", "answer"):
            self.answer_cache.invalidate("manual clear")
        metrics.record_event("cache_invalidation", f"manual clear: {which}")
