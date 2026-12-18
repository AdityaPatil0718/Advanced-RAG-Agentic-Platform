"""Live-service tests. They are skipped unless the credentials are present:

    GEMINI_API_KEY=... pytest tests/integration -m integration
    SERPER_API_KEY=... (also enables the web-search test)
"""

from __future__ import annotations

import os

import pytest
from conftest import make_pdf

from src.core.models import QueryRequest

pytestmark = pytest.mark.integration
needs_gemini = pytest.mark.skipif(not os.getenv("GEMINI_API_KEY"), reason="GEMINI_API_KEY not set")
needs_serper = pytest.mark.skipif(not os.getenv("SERPER_API_KEY"), reason="SERPER_API_KEY not set")


@needs_gemini
async def test_real_gemini_end_to_end(tmp_path):
    from src.rag_pipeline import RAGPipeline
    pipeline = RAGPipeline(data_dir=tmp_path / "data")
    pdf = make_pdf(tmp_path / "doc.pdf", ["The Zorblax engine produces 450 kilowatts of power. " * 8])
    assert (await pipeline.ingest_pdf(pdf)).status == "success"
    resp = await pipeline.aquery(QueryRequest(query="How much power does the Zorblax engine produce?"))
    assert resp.citations and "450" in resp.answer


@needs_gemini
async def test_real_embeddings_are_stable_and_dimensioned():
    from src.embedding.gemini_embedder import GeminiEmbedder
    emb = GeminiEmbedder()
    a, b = await emb.embed("hello world"), await emb.embed_query("hello world")
    assert len(a) == len(b) > 100


@needs_serper
async def test_real_web_search():
    from src.agents.web_search import WebSearchInput, WebSearchTool
    out = await WebSearchTool().run(WebSearchInput(query="python programming language", num_results=3))
    assert out.results and all(r.url.startswith("http") for r in out.results)
