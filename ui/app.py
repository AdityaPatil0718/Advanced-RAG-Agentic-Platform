"""Streamlit dashboard: configuration, documents, chat, evaluation and monitoring.

Run with:  streamlit run ui/app.py
The dashboard talks to the same RAGPipeline object the API uses (no HTTP hop), so it works
fully locally. Authentication is therefore not needed here; the API has its own.
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402
from pydantic import ValidationError  # noqa: E402

from src.app_state import get_pipeline, reset_pipeline  # noqa: E402
from src.config.app_config import (  # noqa: E402
    AppConfig,
    CacheConfig,
    ChunkingConfig,
    MemoryConfig,
    RetrievalConfig,
    ToolsConfig,
    VectorStoreConfig,
)
from src.config.settings import settings  # noqa: E402
from src.core.async_utils import run_sync  # noqa: E402
from src.core.errors import ConfigurationError, RAGError  # noqa: E402
from src.core.models import QueryRequest, SourceType  # noqa: E402
from src.evaluation.retrieval_evaluator import (  # noqa: E402
    EvalDataset,
    EvalQuery,
    LabelSource,
    preset_strategies,
)
from src.monitoring.metrics_collector import metrics  # noqa: E402
from ui.helpers import (  # noqa: E402
    StreamHandle,
    cache_row,
    chunks_frame,
    flatten_latency,
    retrieved_frame,
    score_text,
)

st.set_page_config(page_title="Advanced RAG Platform", page_icon="📚", layout="wide")

BADGES = {SourceType.PDF: "📄 PDF", SourceType.WEB: "🌐 Web"}
CHUNK_STRATEGIES = ["fixed_size", "structure_aware", "semantic", "recursive", "hierarchical", "paragraph"]


# --------------------------------------------------------------------------- setup
def _ensure_pipeline():
    """Return the pipeline, or show the API-key prompt and stop the script."""
    try:
        return get_pipeline()
    except ConfigurationError as exc:
        st.title("Advanced RAG Platform")
        st.warning(f"{exc}")
        key = st.text_input("Gemini API key (kept in this process only; put it in .env to persist)",
                            type="password")
        if st.button("Connect", type="primary") and key:
            os.environ["GEMINI_API_KEY"] = key
            settings.GEMINI_API_KEY = key
            reset_pipeline()
            st.rerun()
        st.stop()


pipeline = _ensure_pipeline()
USER_ID = "local"
if "session_id" not in st.session_state:
    st.session_state.session_id = f"s-{uuid.uuid4().hex[:12]}"
if "messages" not in st.session_state:
    st.session_state.messages = []
if "previews" not in st.session_state:
    st.session_state.previews = {}
if "answer_eval" not in st.session_state:
    st.session_state.answer_eval = None


def sync(coro):
    return run_sync(coro)


# --------------------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("Session")
    st.caption(f"Backend: **{pipeline.config.vector_store.backend.upper()}** · "
               f"{pipeline.store.count()} chunks")
    st.text_input("Session id", key="session_id", help="Memory is isolated per user and session.")
    if st.button("New session", width="stretch"):
        st.session_state.session_id = f"s-{uuid.uuid4().hex[:12]}"
        st.session_state.messages = []
        st.rerun()
    if st.button("Clear this session's memory", width="stretch"):
        try:
            pipeline.conversations.start_session(USER_ID, st.session_state.session_id)
            pipeline.conversations.clear(USER_ID, st.session_state.session_id)
            st.session_state.messages = []
            st.success("Session memory cleared")
        except RAGError as exc:
            st.error(str(exc))
    st.divider()
    st.caption(f"Tokenizer: {pipeline.get_stats()['tokenizer']}")
    if "regex" in pipeline.get_stats()["tokenizer"].lower():
        st.warning("tiktoken data unavailable: token counts are approximate.")

tab_cfg, tab_docs, tab_chat, tab_reval, tab_aeval, tab_mon = st.tabs(
    ["⚙️ Configuration", "📁 Documents", "💬 Chat", "📊 Retrieval evaluation",
     "🧪 Answer evaluation", "📈 Monitoring & caches"]
)


# --------------------------------------------------------------------------- controls
def chunking_controls(cfg: ChunkingConfig, key: str) -> ChunkingConfig:
    """Only the controls relevant to the selected strategy are shown."""
    data = cfg.model_dump()
    data["strategy"] = st.selectbox("Chunking strategy", CHUNK_STRATEGIES,
                                    index=CHUNK_STRATEGIES.index(cfg.strategy), key=f"{key}_strategy")
    s = data["strategy"]
    if s == "fixed_size":
        c1, c2 = st.columns(2)
        data["chunk_size"] = c1.number_input("Chunk size (tokens)", 16, 8192, cfg.chunk_size, key=f"{key}_size")
        data["overlap"] = c2.number_input("Overlap (tokens)", 0, 4096, cfg.overlap, key=f"{key}_ov")
    elif s == "structure_aware":
        c1, c2, c3 = st.columns(3)
        data["max_chunk_tokens"] = c1.number_input("Max chunk tokens", 32, 8192, cfg.max_chunk_tokens, key=f"{key}_max")
        data["min_chunk_tokens"] = c2.number_input("Min chunk tokens (merge smaller)", 0, 4096, cfg.min_chunk_tokens, key=f"{key}_min")
        data["heading_font_ratio"] = c3.slider("Heading font ratio", 1.0, 3.0, cfg.heading_font_ratio, 0.05, key=f"{key}_hfr",
                                               help="A line this many times larger than body text counts as a heading.")
    elif s == "semantic":
        c1, c2, c3 = st.columns(3)
        data["similarity_threshold"] = c1.slider("Similarity threshold", 0.0, 1.0, cfg.similarity_threshold, 0.01, key=f"{key}_thr",
                                                 help="A new chunk starts when neighbouring-sentence similarity drops below this.")
        data["semantic_min_tokens"] = c2.number_input("Min tokens", 0, 4096, cfg.semantic_min_tokens, key=f"{key}_smin")
        data["semantic_max_tokens"] = c3.number_input("Max tokens", 32, 8192, cfg.semantic_max_tokens, key=f"{key}_smax")
    else:  # recursive / hierarchical / paragraph use size + overlap
        c1, c2 = st.columns(2)
        data["chunk_size"] = c1.number_input("Chunk size (tokens)", 16, 8192, cfg.chunk_size, key=f"{key}_size2")
        data["overlap"] = c2.number_input("Overlap (tokens)", 0, 4096, cfg.overlap, key=f"{key}_ov2")
    return ChunkingConfig.model_validate(data)


def vector_controls(cfg: VectorStoreConfig) -> VectorStoreConfig:
    data = cfg.model_dump()
    data["backend"] = st.radio("Vector database", ["faiss", "chroma"], horizontal=True,
                               index=["faiss", "chroma"].index(cfg.backend), key="vs_backend")
    if data["backend"] == "faiss":
        data["faiss_index_type"] = st.selectbox(
            "FAISS index type", ["flat", "ivf", "hnsw"], index=["flat", "ivf", "hnsw"].index(cfg.faiss_index_type),
            key="vs_faiss_type",
            help="Flat = exact search (most accurate, slowest at scale). IVF = clustered approximate search. "
                 "HNSW = graph-based approximate search.")
        t = data["faiss_index_type"]
        if t == "ivf":
            c1, c2 = st.columns(2)
            data["ivf_nlist"] = c1.number_input("nlist (clusters)", 1, 65536, cfg.ivf_nlist, key="vs_nlist",
                                                help="Needs roughly 39+ vectors per cluster to train; reduced automatically if too large.")
            data["ivf_nprobe"] = c2.number_input("nprobe (clusters searched)", 1, 65536, cfg.ivf_nprobe, key="vs_nprobe",
                                                 help="Higher = better recall, slower queries.")
        elif t == "hnsw":
            c1, c2, c3 = st.columns(3)
            data["hnsw_m"] = c1.number_input("M (neighbours per node)", 2, 256, cfg.hnsw_m, key="vs_m")
            data["hnsw_ef_construction"] = c2.number_input("efConstruction", 4, 2000, cfg.hnsw_ef_construction, key="vs_efc")
            data["hnsw_ef_search"] = c3.number_input("efSearch", 1, 2000, cfg.hnsw_ef_search, key="vs_efs",
                                                     help="Higher = better recall, slower queries.")
    else:
        st.caption("ChromaDB uses its own HNSW index; the FAISS index types do not apply to it.")
        c1, c2, c3 = st.columns(3)
        data["chroma_max_neighbors"] = c1.number_input("max_neighbors (M)", 2, 256, cfg.chroma_max_neighbors, key="vs_cm",
                                                       help="Fixed at collection creation: changing it rebuilds the collection from stored vectors.")
        data["chroma_ef_construction"] = c2.number_input("ef_construction", 4, 2000, cfg.chroma_ef_construction, key="vs_cefc",
                                                         help="Fixed at collection creation: changing it rebuilds the collection.")
        data["chroma_ef_search"] = c3.number_input("ef_search", 1, 2000, cfg.chroma_ef_search, key="vs_cefs")
    return VectorStoreConfig.model_validate(data)


def retrieval_controls(cfg: RetrievalConfig) -> RetrievalConfig:
    d = cfg.model_dump()
    c1, c2, c3 = st.columns(3)
    d["dense_enabled"] = c1.checkbox("Dense (vector) retrieval", cfg.dense_enabled, key="r_dense")
    d["bm25_enabled"] = c2.checkbox("BM25 (keyword) retrieval", cfg.bm25_enabled, key="r_bm25")
    d["rerank_enabled"] = c3.checkbox("LLM reranking", cfg.rerank_enabled, key="r_rerank")
    c1, c2 = st.columns(2)
    d["hyde_enabled"] = c1.checkbox("HyDE query expansion", cfg.hyde_enabled, key="r_hyde",
                                    help="Embeds a hypothetical answer to find real passages. The hypothetical text is never used as evidence.")
    d["multi_query_enabled"] = c2.checkbox("Multi-query", cfg.multi_query_enabled, key="r_mq")
    if d["multi_query_enabled"]:
        d["num_query_variants"] = st.slider("Query variants", 1, 8, cfg.num_query_variants, key="r_nv")
    if d["dense_enabled"] and d["bm25_enabled"]:
        d["fusion"] = st.radio("Fusion", ["rrf", "weighted"], horizontal=True,
                               index=["rrf", "weighted"].index(cfg.fusion), key="r_fusion")
        if d["fusion"] == "rrf":
            d["rrf_k"] = st.number_input("RRF k", 1, 1000, cfg.rrf_k, key="r_rrfk")
        else:
            d["dense_weight"] = st.slider("Dense weight (BM25 gets the rest)", 0.0, 1.0, cfg.dense_weight, 0.05, key="r_dw")
    c1, c2, c3 = st.columns(3)
    if d["dense_enabled"]:
        d["dense_k"] = c1.number_input("Dense candidates", 1, 200, cfg.dense_k, key="r_dk")
        d["min_dense_score"] = c3.slider("Min dense similarity", -1.0, 1.0, cfg.min_dense_score, 0.05, key="r_mds")
    if d["bm25_enabled"]:
        d["bm25_k"] = c2.number_input("BM25 candidates", 1, 200, cfg.bm25_k, key="r_bk")
    c1, c2, c3 = st.columns(3)
    d["candidate_k"] = c1.number_input("Candidates for reranking/compression", 1, 100, cfg.candidate_k, key="r_ck")
    d["top_k"] = c2.number_input("Final top-k", 1, 50, cfg.top_k, key="r_tk")
    d["context_token_budget"] = c3.number_input("Context token budget", 256, 64000, cfg.context_token_budget, key="r_budget")
    with st.expander("Context compression"):
        d["compress_remove_redundant"] = st.checkbox("Remove near-duplicate chunks", cfg.compress_remove_redundant, key="r_dedupe")
        if d["compress_remove_redundant"]:
            d["redundancy_threshold"] = st.slider("Duplicate similarity threshold", 0.5, 1.0, cfg.redundancy_threshold, 0.01, key="r_red")
        d["compress_merge_adjacent"] = st.checkbox("Merge adjacent chunks", cfg.compress_merge_adjacent, key="r_merge")
        d["compress_extract_sentences"] = st.checkbox("Keep only query-relevant sentences", cfg.compress_extract_sentences, key="r_sent")
    return RetrievalConfig.model_validate(d)


# --------------------------------------------------------------------------- configuration tab
with tab_cfg:
    st.subheader("Configuration")
    st.caption("Changes are validated, saved to disk and applied when you press Save. "
               "Chunking changes affect documents ingested afterwards.")
    cfg = pipeline.config
    try:
        with st.expander("Chunking", expanded=True):
            new_chunking = chunking_controls(cfg.chunking, "cfg")
        with st.expander("Vector database & index", expanded=True):
            new_vs = vector_controls(cfg.vector_store)
        with st.expander("Retrieval", expanded=True):
            new_retrieval = retrieval_controls(cfg.retrieval)
        with st.expander("Memory"):
            m = cfg.memory.model_dump()
            m["enabled"] = st.checkbox("Enable conversation memory", cfg.memory.enabled, key="m_en")
            if m["enabled"]:
                c1, c2, c3 = st.columns(3)
                m["summarize_threshold_tokens"] = c1.number_input("Summarise after (tokens)", 200, 100000, cfg.memory.summarize_threshold_tokens, key="m_thr")
                m["keep_recent_turns"] = c2.number_input("Keep recent turns verbatim", 1, 50, cfg.memory.keep_recent_turns, key="m_keep")
                m["prompt_recent_turns"] = c3.number_input("Turns put in the prompt", 0, 50, cfg.memory.prompt_recent_turns, key="m_prompt")
                c1, c2, c3 = st.columns(3)
                m["memory_top_k"] = c1.number_input("Related past sessions", 0, 10, cfg.memory.memory_top_k, key="m_topk")
                m["memory_min_similarity"] = c2.slider("Min similarity for past sessions", 0.0, 1.0, cfg.memory.memory_min_similarity, 0.01, key="m_sim")
                m["rewrite_followups"] = c3.checkbox("Rewrite follow-up questions", cfg.memory.rewrite_followups, key="m_rw")
            new_memory = MemoryConfig.model_validate(m)
        with st.expander("Caches"):
            ca = cfg.cache.model_dump()
            c1, c2, c3 = st.columns(3)
            ca["embedding_enabled"] = c1.checkbox("Embedding cache", cfg.cache.embedding_enabled, key="c_e")
            ca["retrieval_enabled"] = c2.checkbox("Retrieval cache", cfg.cache.retrieval_enabled, key="c_r")
            ca["answer_enabled"] = c3.checkbox("Answer cache", cfg.cache.answer_enabled, key="c_a")
            ca["ttl_seconds"] = st.number_input("TTL (seconds)", 1, 31_536_000, cfg.cache.ttl_seconds, key="c_ttl")
            new_cache = CacheConfig.model_validate(ca)
            st.caption("Gemini does not expose transformer KV-cache controls, so only these application-level caches exist.")
        with st.expander("Tools"):
            t = cfg.tools.model_dump()
            has_key = bool(settings.SERPER_API_KEY)
            t["web_search_enabled"] = st.checkbox("Allow web search (Serper)", cfg.tools.web_search_enabled and has_key,
                                                  disabled=not has_key, key="t_web",
                                                  help="Requires SERPER_API_KEY in .env")
            if not has_key:
                st.caption("Set SERPER_API_KEY in .env to enable web search.")
            c1, c2, c3 = st.columns(3)
            t["max_tool_iterations"] = c1.number_input("Max tool iterations", 1, 8, cfg.tools.max_tool_iterations, key="t_it")
            t["tool_timeout_seconds"] = c2.number_input("Tool timeout (s)", 1.0, 120.0, float(cfg.tools.tool_timeout_seconds), key="t_to")
            t["web_results_count"] = c3.number_input("Web results", 1, 10, cfg.tools.web_results_count, key="t_n")
            new_tools = ToolsConfig.model_validate(t)
        build_error = None
        candidate = None
        try:
            candidate = AppConfig(chunking=new_chunking, vector_store=new_vs, retrieval=new_retrieval,
                                  memory=new_memory, cache=new_cache, tools=new_tools)
        except ValidationError as exc:
            build_error = "; ".join(e["msg"] for e in exc.errors())
    except ValidationError as exc:
        candidate, build_error = None, "; ".join(e["msg"] for e in exc.errors())

    if build_error:
        st.error(build_error)
    if candidate is not None and candidate != cfg:
        st.info("You have unsaved changes.")
    c1, c2 = st.columns([1, 5])
    if c1.button("Save configuration", type="primary", disabled=candidate is None or candidate == cfg):
        try:
            for note in pipeline.update_config(candidate) or ["Configuration saved."]:
                st.success(note)
            st.rerun()
        except (RAGError, ValidationError) as exc:
            st.error(f"Could not apply configuration: {exc}")
    info = pipeline.store.info()
    st.markdown("**Active index**")
    st.json({k: v for k, v in info.model_dump().items() if k not in ("version",)}, expanded=False)
    for note in info.notes:
        st.warning(note)


# --------------------------------------------------------------------------- documents tab
with tab_docs:
    st.subheader("Documents")
    st.caption(f"Limits: {settings.MAX_UPLOAD_MB} MB per file · PDF, TXT or MD.")
    uploads = st.file_uploader("Add documents", type=["pdf", "txt", "md"], accept_multiple_files=True)
    with st.expander("Chunking for this preview/ingest (does not change the saved configuration)"):
        draft = chunking_controls(pipeline.config.chunking, "draft")
    replace = st.checkbox("Replace documents that are already ingested", value=False)

    if uploads and st.button("Preview chunks"):
        st.session_state.previews = {}
        tmp = Path(tempfile.mkdtemp())
        for up in uploads:
            if up.size > settings.MAX_UPLOAD_MB * 1024 * 1024:
                st.error(f"{up.name}: larger than {settings.MAX_UPLOAD_MB} MB")
                continue
            path = tmp / Path(up.name).name
            path.write_bytes(up.getbuffer())
            try:
                with st.spinner(f"Reading and chunking {up.name}…"):
                    doc = sync(pipeline.prepare_document(str(path)))
                    chunks, stats = sync(pipeline.chunk_document(doc, draft))
                st.session_state.previews[up.name] = (doc, chunks, stats, draft)
            except RAGError as exc:
                st.error(f"{up.name}: {exc}")

    for name, (doc, chunks, stats, used_cfg) in list(st.session_state.previews.items()):
        with st.container(border=True):
            st.markdown(f"**{name}** · {doc.page_count} pages · {doc.image_count} images · strategy `{used_cfg.strategy}`")
            fallback = {c.metadata.get("structure_fallback") for c in chunks if c.metadata.get("structure_fallback")}
            for fb in fallback:
                st.warning(f"Structure-aware chunking fell back: {fb}")
            c = st.columns(5)
            c[0].metric("Chunks", stats.total_chunks)
            c[1].metric("Avg tokens", f"{stats.avg_tokens:.0f}")
            c[2].metric("Min tokens", stats.min_tokens)
            c[3].metric("Max tokens", stats.max_tokens)
            c[4].metric("Overlap (measured)", f"{stats.measured_overlap_tokens:.0f}",
                        help=f"Configured overlap: {stats.configured_overlap} tokens")
            if chunks:
                st.dataframe(chunks_frame(chunks), width="stretch", hide_index=True)
                with st.expander("Page → chunk mapping"):
                    st.dataframe(pd.DataFrame(
                        [{"page": p, "chunks": ", ".join(map(str, idx))} for p, idx in sorted(stats.page_mapping.items())]
                    ), hide_index=True)
                labels = [f"#{x.chunk_index}  {x.text_preview[:60]}" for x in chunks]
                pick = labels.index(st.selectbox("Inspect chunk", labels, key=f"insp_{name}"))
                ch = chunks[pick]
                st.code(ch.text, language=None, wrap_lines=True)
                st.json({"id": ch.id, "source": ch.source, "pages": [ch.page_num, ch.page_end or ch.page_num],
                         "tokens": ch.tokens, "section": ch.section_path, "metadata": ch.metadata}, expanded=False)
            if st.button(f"Ingest {name}", key=f"ing_{name}", type="primary"):
                with st.spinner("Embedding and indexing…"):
                    if not replace and pipeline.registry.get(doc.id, pipeline.config.vector_store.backend):
                        st.info(f"{name} is already ingested. Tick 'Replace' to re-ingest with these settings.")
                    else:
                        res = sync(pipeline.ingest_prepared(doc, chunks, used_cfg))
                        (st.success if res.status == "success" else st.error)(
                            f"{res.filename}: {res.status} · {res.chunks} chunks {res.message}")
                        st.session_state.previews.pop(name, None)
                        st.rerun()

    st.divider()
    stats_all = pipeline.get_stats()
    st.markdown("**Vector database**")
    si = stats_all["store"]
    c = st.columns(5)
    c[0].metric("Backend", stats_all["backend"].upper())
    c[1].metric("Chunks", si["count"])
    c[2].metric("Documents", si["documents"])
    c[3].metric("Dimension", si["dimension"])
    c[4].metric("Index", si["effective_index_type"] or si["index_type"] or "hnsw")
    st.caption(f"Embedding model: `{si['embedding_model']}` · params: {si['index_params']} · stored at `{si['persist_path']}`")
    for note in si["notes"]:
        st.warning(note)
    docs = stats_all["documents"]
    if docs:
        st.dataframe(pd.DataFrame([d.model_dump() for d in docs]), hide_index=True, width="stretch")
        victim = st.selectbox("Remove document", [""] + [d.document_id for d in docs],
                              format_func=lambda i: next((d.filename for d in docs if d.document_id == i), "—"))
        c1, c2 = st.columns(2)
        if c1.button("Delete selected", disabled=not victim):
            removed = sync(pipeline.delete_document(victim))
            st.success(f"Removed {removed} chunks (caches invalidated)")
            st.rerun()
        if c2.button("Delete ALL documents and data", type="secondary"):
            pipeline.clear()
            st.session_state.previews = {}
            st.rerun()
    else:
        st.info("No documents ingested into this backend yet.")


# --------------------------------------------------------------------------- chat tab
def render_response_details(resp) -> None:
    if resp.citations:
        with st.expander(f"Citations ({len(resp.citations)})"):
            for c in resp.citations:
                badge = BADGES.get(c.source_type, str(c.source_type))
                link = f" — {c.url}" if c.url else ""
                st.markdown(f"**[{c.id}]** {badge} · {c.label}{link}")
                st.caption(c.text[:400] + ("…" if len(c.text) > 400 else ""))
    if resp.chunks:
        with st.expander(f"Retrieved context ({len(resp.chunks)} chunks)"):
            st.dataframe(retrieved_frame(resp.chunks), hide_index=True, width="stretch")
            for r in resp.chunks:
                st.caption(f"{r.chunk.source} p.{r.chunk.page_num} · {r.chunk.section_path or 'no section'}")
                st.text(r.chunk.text[:600])
    if resp.web_results:
        with st.expander(f"Web results ({len(resp.web_results)})"):
            for w in resp.web_results:
                st.markdown(f"**{w.title}** — {w.url}\n\n{w.snippet}")
    if resp.tool_calls:
        with st.expander(f"Tool calls ({len(resp.tool_calls)})"):
            st.dataframe(pd.DataFrame([t.model_dump() for t in resp.tool_calls])[
                ["iteration", "tool", "status", "duration_ms", "output_summary", "error"]], hide_index=True)
    if resp.memory_context:
        with st.expander("Memory used in this answer"):
            st.text(resp.memory_context)
    with st.expander("Retrieval trace & timings"):
        tr = resp.trace or {}
        if tr.get("fallbacks"):
            for fb in tr["fallbacks"]:
                st.warning(fb)
        if tr.get("hyde_note"):
            st.caption(tr["hyde_note"])
        st.json({k: tr.get(k) for k in ("search_query", "timings_ms", "agent_decisions", "compression",
                                        "invalid_citations_removed")}, expanded=False)
        retr = tr.get("retrieval") or {}
        if retr.get("hyde_text"):
            st.caption("HyDE hypothetical passage (used only to search, never as evidence):")
            st.text(retr["hyde_text"])


with tab_chat:
    st.subheader("Chat")
    streaming = st.toggle("Stream the answer", value=True)
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg.get("response"):
                render_response_details(msg["response"])
    if prompt := st.chat_input("Ask about your documents"):
        if len(prompt) > settings.MAX_QUERY_CHARS:
            st.error(f"Questions are limited to {settings.MAX_QUERY_CHARS} characters.")
        else:
            st.session_state.messages.append({"role": "user", "content": prompt})
            with st.chat_message("user"):
                st.markdown(prompt)
            request = QueryRequest(query=prompt, session_id=st.session_state.session_id, user_id=USER_ID)
            with st.chat_message("assistant"):
                try:
                    if streaming:
                        handle = StreamHandle(pipeline, request)
                        text = st.write_stream(handle.tokens())
                        if handle.error:
                            raise handle.error
                        response = handle.response
                        if response and not handle.streamed_live:
                            st.caption("Served from cache or fixed message — not generated live.")
                    else:
                        with st.spinner("Thinking…"):
                            response = sync(pipeline.aquery(request))
                        text = response.answer
                        st.markdown(text)
                    answer = response.answer if response else str(text)
                    if response and answer != text:
                        st.markdown(answer)  # citations validated after streaming
                    st.session_state.messages.append({"role": "assistant", "content": answer, "response": response})
                    st.session_state.last_exchange = (prompt, response)
                    if response:
                        render_response_details(response)
                        st.caption(f"{response.latency_ms:.0f} ms · {response.total_tokens_used} prompt tokens"
                                   + (" · cached" if response.cached else ""))
                except RAGError as exc:
                    st.error(str(exc))
                    metrics.record_error("ui.chat", str(exc))


# --------------------------------------------------------------------------- retrieval evaluation tab
with tab_reval:
    st.subheader("Retrieval evaluation (Precision@K, Recall@K)")
    st.caption("Labels say which chunks are relevant. MMS is shown as N/A: it has no confirmed definition, so "
               "nothing is computed for it until one is registered with `register_metric('MMS', fn)`.")
    if pipeline.store.count() == 0:
        st.info("Ingest documents first.")
    else:
        ds_file = st.file_uploader("Dataset (JSON)", type=["json"], key="ds_up")
        if "ds_queries" not in st.session_state:
            st.session_state.ds_queries = []
        if ds_file is not None and st.button("Load dataset file"):
            try:
                loaded = EvalDataset.model_validate(json.loads(ds_file.getvalue()))
                st.session_state.ds_queries = loaded.queries
                st.session_state.ds_name = loaded.name
            except (ValueError, ValidationError) as exc:
                st.error(f"Invalid dataset: {exc}")
        with st.expander("Add a query manually"):
            q_text = st.text_input("Question", key="mq_q")
            subs = st.text_input("Relevant if chunk contains any of (comma-separated phrases)", key="mq_s")
            files = st.multiselect("…or every chunk of these documents", [d.filename for d in pipeline.get_stats()["documents"]], key="mq_d")
            if st.button("Add query") and q_text:
                st.session_state.ds_queries.append(EvalQuery(
                    question=q_text, relevant_substrings=[s.strip() for s in subs.split(",") if s.strip()],
                    relevant_documents=files))
        queries = st.session_state.ds_queries
        if queries:
            st.dataframe(pd.DataFrame([{"id": q.id, "question": q.question, "labelled": q.has_labels()} for q in queries]),
                         hide_index=True, width="stretch")
            if st.button("Clear dataset"):
                st.session_state.ds_queries = []
                st.rerun()
        specs = preset_strategies(pipeline.config.retrieval, pipeline.config.vector_store)
        chosen = st.multiselect("Strategies", [s.name for s in specs], default=[s.name for s in specs if s.faiss_index is None][:3])
        ks = st.multiselect("K values", [1, 3, 5, 10, 20], default=[1, 3, 5])
        judge = st.checkbox("Use an LLM judge to label relevance (ESTIMATES, not ground truth)", False)
        if judge:
            st.warning("LLM-judged labels are estimates. Results will be flagged as such.")
        if st.button("Run evaluation", type="primary", disabled=not (queries and chosen and ks)):
            dataset = EvalDataset(name=st.session_state.get("ds_name", "ui-dataset"), queries=queries,
                                  label_source=LabelSource.GROUND_TRUTH)
            try:
                with st.spinner("Evaluating…"):
                    run = sync(pipeline.retrieval_evaluator().evaluate(
                        dataset, [s for s in specs if s.name in chosen], tuple(ks), use_llm_judge=judge))
                st.session_state.last_run = run
            except RAGError as exc:
                st.error(str(exc))

    def show_run(run, key: str) -> None:
        tag = "ESTIMATED (LLM-judged labels)" if run.estimated else "ground-truth labels"
        st.markdown(f"**{run.dataset}** · {run.timestamp:%Y-%m-%d %H:%M} · {tag} · store `{run.store_version}`")
        for w in run.warnings:
            st.warning(w)
        rows = []
        for r in run.results:
            row = {"strategy": r.name}
            row.update({f"P@{k}": r.precision.get(k) for k in run.ks})
            row.update({f"R@{k}": r.recall.get(k) for k in run.ks})
            row["MMS"] = score_text(r.mms)
            row["latency ms"] = round(r.mean_latency_ms, 1)
            row["index note"] = r.index_note
            rows.append(row)
        df = pd.DataFrame(rows)
        st.dataframe(df, hide_index=True, width="stretch")
        metric_cols = [c for c in df.columns if c[:2] in ("P@", "R@")]
        if metric_cols:
            st.bar_chart(df.set_index("strategy")[metric_cols])
            st.bar_chart(df.set_index("strategy")[["latency ms"]])
        if run.results:
            st.caption(f"MMS: {run.results[0].mms.explanation}")
        with st.expander("Per-query detail"):
            for r in run.results:
                st.markdown(f"**{r.name}**")
                st.dataframe(pd.DataFrame([
                    {"query": q.question, "relevant": q.relevant_count, "retrieved": len(q.retrieved_ids),
                     **{f"P@{k}": v for k, v in q.precision.items()}, **{f"R@{k}": v for k, v in q.recall.items()},
                     "skipped": q.skipped_reason} for q in r.queries]), hide_index=True)

    if st.session_state.get("last_run"):
        show_run(st.session_state.last_run, "cur")
    history = pipeline.eval_history.load()
    if history:
        with st.expander(f"History ({len(history)} runs)"):
            for run in reversed(history[-20:]):
                show_run(run, run.run_id)
                st.divider()
            if st.button("Clear history"):
                pipeline.eval_history.clear()
                st.rerun()


# --------------------------------------------------------------------------- answer evaluation tab
with tab_aeval:
    st.subheader("Answer evaluation")
    st.caption("Scores are LLM-assisted estimates: claims are extracted, verified against the retrieved evidence, "
               "and each 'supported' verdict must include a quote that is checked verbatim against that evidence.")
    last = st.session_state.get("last_exchange")
    q_in = st.text_input("Question", value=last[0] if last else "", key="ae_q")
    ref = st.text_area("Reference answer (optional — enables reference-based correctness)", key="ae_ref")
    if st.button("Answer this question and evaluate", type="primary", disabled=not q_in):
        try:
            with st.spinner("Answering and evaluating…"):
                resp = sync(pipeline.aquery(QueryRequest(query=q_in, user_id=USER_ID)))
                ev = sync(pipeline.evaluate_answer(resp, q_in, ref or None))
            st.session_state.answer_eval = (resp, ev)
        except RAGError as exc:
            st.error(str(exc))
    if st.session_state.answer_eval:
        resp, ev = st.session_state.answer_eval
        st.markdown(f"**Answer**\n\n{resp.answer}")
        cols = st.columns(5)
        for col, m in zip(cols, ev.metrics()):
            col.metric(m.metric.replace("_", " "), score_text(m), help=m.explanation)
            col.caption(m.status.value)
        for m in ev.metrics():
            with st.expander(f"{m.metric.replace('_', ' ')} — {score_text(m)} [{m.status.value}]"):
                st.write(m.explanation)
                if m.supporting_evidence:
                    st.markdown("**Supporting evidence**")
                    for e in m.supporting_evidence:
                        st.markdown(f"- {e}")
                if m.unsupported_claims:
                    st.markdown("**Unsupported / contradicted claims**")
                    for c in m.unsupported_claims:
                        st.markdown(f"- {c}")
                if m.details:
                    st.json(m.details, expanded=False)


# --------------------------------------------------------------------------- monitoring tab
with tab_mon:
    st.subheader("Monitoring")
    if st.button("Refresh"):
        st.rerun()
    snap = metrics.snapshot()
    lat = flatten_latency(snap)
    if len(lat):
        st.markdown("**Latency (ms)**")
        st.dataframe(lat, hide_index=True, width="stretch")
    else:
        st.info("No latency data yet — run a query or ingest a document.")
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Tokens**")
        st.json(snap["tokens"] or {"none": 0}, expanded=False)
    with c2:
        st.markdown("**Counters**")
        st.json(snap["counts"] or {"none": 0}, expanded=False)
    if snap["tools"]:
        st.markdown("**Tool usage**")
        st.dataframe(pd.DataFrame([{"tool": k, **v} for k, v in snap["tools"].items()]), hide_index=True)
    st.markdown("**Recent errors**")
    if snap["errors"]:
        st.dataframe(pd.DataFrame(snap["errors"]), hide_index=True, width="stretch")
    else:
        st.caption("None recorded.")

    st.divider()
    st.subheader("Caches")
    cs = pipeline.cache_stats()
    st.dataframe(pd.DataFrame([cache_row(n, cs[n]) for n in ("embedding", "retrieval", "answer")]),
                 hide_index=True, width="stretch")
    st.caption(cs["kv_cache"])
    clear_cols = st.columns(4)
    for col, which in zip(clear_cols, ["embedding", "retrieval", "answer", "all"]):
        if col.button(f"Clear {which}", key=f"clr_{which}"):
            pipeline.clear_caches(which)
            st.rerun()
    inv = [e for n in ("embedding", "retrieval", "answer") for e in cs[n].get("invalidations", [])]
    if inv:
        with st.expander("Invalidation history"):
            st.dataframe(pd.DataFrame(inv), hide_index=True, width="stretch")
    if snap["events"]:
        with st.expander("Events"):
            st.dataframe(pd.DataFrame(snap["events"]), hide_index=True, width="stretch")
    if st.button("Reset metrics"):
        metrics.reset()
        st.rerun()
