"""Headless Streamlit tests (AppTest) against a pipeline backed by fakes."""

from __future__ import annotations

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from src.app_state import set_pipeline
from src.core.models import QueryRequest
from ui.helpers import StreamHandle, cache_row, chunks_frame, retrieved_frame

APP = str(Path(__file__).resolve().parents[2] / "ui" / "app.py")


@pytest.fixture
async def seeded(make_pipeline, sample_pdf):
    p = make_pipeline("faiss")
    await p.ingest_pdf(sample_pdf)
    set_pipeline(p)
    yield p
    set_pipeline(None)


def _run(timeout=60) -> AppTest:
    at = AppTest.from_file(APP, default_timeout=timeout)
    at.run()
    return at


async def test_dashboard_renders_without_exceptions(seeded):
    at = _run()
    assert not at.exception, [e.value for e in at.exception]
    assert len(at.tabs) == 6
    assert any("Backend" in m.label for m in at.metric)


async def test_chroma_backend_hides_faiss_controls(make_pipeline, sample_pdf):
    p = make_pipeline("chroma")
    set_pipeline(p)
    try:
        at = _run()
        assert not at.exception, [e.value for e in at.exception]
        labels = [w.label for w in at.number_input]
        assert "max_neighbors (M)" in labels and "nprobe (clusters searched)" not in labels
        assert all(sb.label != "FAISS index type" for sb in at.selectbox)
    finally:
        set_pipeline(None)


async def test_faiss_hnsw_shows_only_hnsw_controls(make_pipeline):
    p = make_pipeline("faiss", vector_store__faiss_index_type="hnsw")
    set_pipeline(p)
    try:
        at = _run()
        labels = [w.label for w in at.number_input]
        assert "efSearch" in labels and "nlist (clusters)" not in labels and "max_neighbors (M)" not in labels
    finally:
        set_pipeline(None)


async def test_chat_round_trip(seeded):
    at = _run()
    at.chat_input[0].set_value("What is machine learning?").run(timeout=60)
    assert not at.exception, [e.value for e in at.exception]
    assert len(at.chat_message) >= 2
    assert any("[1]" in str(m.markdown[0].value) for m in at.chat_message if m.markdown)


async def test_monitoring_and_cache_tab_after_query(seeded):
    at = _run()
    at.chat_input[0].set_value("What is machine learning?").run(timeout=60)
    assert not at.exception
    assert any(b.label == "Clear all" for b in at.button)


async def test_save_invalid_state_disabled_until_change(seeded):
    at = _run()
    save = next(b for b in at.button if b.label == "Save configuration")
    assert save.disabled


async def test_missing_api_key_shows_connect_prompt(monkeypatch):
    from src.config.settings import settings
    set_pipeline(None)
    monkeypatch.setattr(settings, "GEMINI_API_KEY", "")
    at = _run()
    assert not at.exception and any(b.label == "Connect" for b in at.button)


async def test_stream_handle_bridges_tokens_and_final(seeded):
    handle = StreamHandle(seeded, QueryRequest(query="What is machine learning?"))
    text = "".join(handle.tokens())
    assert handle.error is None and handle.response is not None
    assert text.strip().startswith("Machine learning") and handle.streamed_live


async def test_stream_handle_reports_errors(seeded, llm):
    def boom(_p):
        raise RuntimeError("down")
    seeded.config.retrieval  # noqa: B018
    llm.handlers["rewrite"] = boom
    llm.handlers["answer"] = boom
    handle = StreamHandle(seeded, QueryRequest(query="What is machine learning?"))
    list(handle.tokens())
    assert handle.error is not None


async def test_frames(seeded):
    chunks = seeded.store.get_all()
    assert list(chunks_frame(chunks).columns)[:3] == ["#", "pages", "tokens"]
    r = await seeded.aquery("What is machine learning?")
    assert len(retrieved_frame(r.chunks)) == len(r.chunks)
    assert cache_row("x", {"hits": 1, "misses": 3})["hit rate"] == "25%"
