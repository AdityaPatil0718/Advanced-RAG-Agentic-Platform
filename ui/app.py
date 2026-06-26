from __future__ import annotations

import os
import shutil
import tempfile

import google.generativeai as genai
import streamlit as st

from src.app_state import get_pipeline, set_pipeline
from src.config.settings import settings

st.set_page_config(page_title="RAG PDF System", page_icon="📚", layout="wide")

if "messages" not in st.session_state:
    st.session_state.messages = []

st.title("📚 RAG PDF System")
st.caption(
    "Industry-grade RAG pipeline · Gemini · ChromaDB · Semantic chunking · "
    "Hybrid retrieval · Re-ranking · Token-optimised context"
)

# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
with st.sidebar:
    st.header("Configuration")

    api_key = st.text_input(
        "Gemini API Key",
        type="password",
        value=os.getenv("GEMINI_API_KEY", ""),
        help="Google Gemini API key (set in .env or paste here)",
    )

    with st.expander("⚙️ Advanced settings", expanded=False):
        chunk_strategy = st.selectbox(
            "Chunking strategy",
            ["semantic", "recursive", "hierarchical"],
            index=0,
        )
        retrieval_strategy = st.selectbox(
            "Retrieval strategy",
            ["hybrid", "vector", "multi_query"],
            index=0,
        )
        use_reranking = st.checkbox("Enable re-ranking", value=True)
        chunk_size = st.slider("Chunk size (tokens)", 128, 1024, 512, 64)
        top_k = st.slider("Initial retrieval count", 3, 20, 10)
        rerank_k = st.slider("Post re-rank count", 1, 10, 5)
        max_context = st.slider("Max context tokens", 1024, 16000, 8000, 1024)

    col1, col2 = st.columns(2)
    with col1:
        init_btn = st.button("Initialize", use_container_width=True, type="primary")
    with col2:
        reset_btn = st.button("Reset", use_container_width=True)

    if init_btn:
        if not api_key:
            st.error("API key required")
        else:
            os.environ["GEMINI_API_KEY"] = api_key
            settings.GEMINI_API_KEY = api_key
            genai.configure(api_key=api_key)

            settings.CHUNK_STRATEGY = chunk_strategy
            settings.RETRIEVAL_STRATEGY = retrieval_strategy
            settings.USE_RERANKING = use_reranking
            settings.CHUNK_SIZE = chunk_size
            settings.TOP_K_RETRIEVAL = top_k
            settings.TOP_K_RERANK = rerank_k
            settings.MAX_CONTEXT_TOKENS = max_context

            from src.rag_pipeline import RAGPipeline
            pipeline = RAGPipeline(api_key=api_key)
            set_pipeline(pipeline)
            st.success("System initialised")
            st.rerun()

    if reset_btn:
        from src.app_state import reset_pipeline
        reset_pipeline()
        st.session_state.messages = []
        st.success("Reset complete")
        st.rerun()

    st.divider()
    st.header("Upload PDFs")

    pipeline = get_pipeline()

    uploaded_files = st.file_uploader(
        "Choose PDF files", type="pdf", accept_multiple_files=True,
        disabled=pipeline is None,
    )

    if uploaded_files and st.button("Process PDFs", use_container_width=True):
        if pipeline is None:
            st.error("Initialize the system first")
        else:
            progress = st.progress(0.0)
            status = st.empty()

            tmpdir = tempfile.mkdtemp()
            results = []

            for i, f in enumerate(uploaded_files):
                status.text(f"Processing {f.name} …")
                path = os.path.join(tmpdir, f.name)
                with open(path, "wb") as buf:
                    buf.write(f.getbuffer())

                import asyncio
                loop = asyncio.new_event_loop()
                asyncio.set_event_loop(loop)
                try:
                    result = loop.run_until_complete(pipeline.ingest_pdf(path))
                finally:
                    loop.close()

                results.append(result)
                progress.progress((i + 1) / len(uploaded_files))

            shutil.rmtree(tmpdir, ignore_errors=True)
            status.text("")
            progress.empty()

            for r in results:
                if r.status == "success":
                    st.success(
                        f"✅ {r.filename}: {r.pages} pages, {r.images} images "
                        f"→ {r.chunks} chunks ({r.total_tokens} tokens, "
                        f"{r.latency_ms:.0f}ms)"
                    )
                elif r.status == "warning":
                    st.warning(f"⚠️ {r.filename}: {r.message}")
                else:
                    st.error(f"❌ {r.filename}: {r.message}")

    if pipeline:
        st.divider()
        stats = pipeline.get_stats()
        st.metric("Documents processed", stats["documents_processed"])
        st.metric("Chunks in vector store", stats["chunks_stored"])

        if stats.get("documents"):
            with st.expander("📄 Document details"):
                for doc in stats["documents"]:
                    st.text(
                        f"{doc.filename} — {doc.page_count}p, "
                        f"{doc.image_count}img, {doc.total_tokens}tok"
                    )

# ---------------------------------------------------------------------------
# Main chat area
# ---------------------------------------------------------------------------
st.header("Ask Questions")

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("sources"):
            with st.expander("Sources"):
                for s in msg["sources"]:
                    st.text(f"📄 {s}")

pipeline = get_pipeline()

if prompt := st.chat_input(
    "Ask about your documents …", disabled=pipeline is None
):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Searching documents …"):
            result = pipeline.query(prompt)

        st.markdown(result["answer"])

        if result["context_chunks"] > 0:
            st.caption(
                f"📊 {result['context_chunks']} chunks "
                f"({result['total_tokens_used']} tokens) "
                f"from {len(result['sources'])} document(s) "
                f"· {result['latency_ms']}ms"
            )

        if result.get("retrieved_chunks"):
            with st.expander("View retrieved chunks"):
                for c in result["retrieved_chunks"]:
                    st.text(f"📄 {c['source']} (Page {c['page']})")
                    st.caption(c["text_preview"])
                    st.divider()

    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": result["answer"],
            "sources": result.get("sources", []),
        }
    )
