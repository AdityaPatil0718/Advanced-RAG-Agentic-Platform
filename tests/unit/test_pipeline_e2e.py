from __future__ import annotations

import pytest
from conftest import make_pdf

from src.core.models import QueryRequest

BACKENDS = ["faiss", "chroma"]


@pytest.fixture(params=BACKENDS)
async def ready(request, make_pipeline, sample_pdf):
    p = make_pipeline(request.param)
    res = await p.ingest_pdf(sample_pdf)
    assert res.status == "success" and res.chunks > 0
    return p


class TestIngestion:
    async def test_reingest_identical_file_is_skipped(self, ready, sample_pdf):
        before = ready.store.count()
        again = await ready.ingest_pdf(sample_pdf)
        assert again.status == "skipped" and ready.store.count() == before

    async def test_chunks_keep_source_and_page(self, ready):
        chunks = ready.store.get_all()
        covered = {p for c in chunks for p in range(c.page_num, (c.page_end or c.page_num) + 1)}
        assert covered == {1, 2} and min(c.page_num for c in chunks) == 1 and {c.source for c in ready.store.get_all()} == {"ml_notes.pdf"}

    async def test_delete_document_removes_chunks(self, ready):
        doc_id = ready.store.get_all()[0].document_id
        assert await ready.delete_document(doc_id) > 0
        assert ready.store.count() == 0

    async def test_ingest_failure_reports_status_not_crash(self, make_pipeline, tmp_path):
        bad = tmp_path / "broken.pdf"
        bad.write_bytes(b"not a pdf")
        res = await make_pipeline("faiss").ingest_pdf(str(bad))
        assert res.status != "success" and res.message


class TestQuery:
    async def test_cited_answer_with_metadata(self, ready):
        r = await ready.aquery(QueryRequest(query="What is machine learning?", user_id="u"))
        assert "[1]" in r.answer and r.citations and r.citations[0].source == "ml_notes.pdf"
        assert r.chunks and r.trace and r.sources

    async def test_invalid_citation_is_stripped_and_recorded(self, make_pipeline, sample_pdf, llm):
        llm.handlers["answer"] = "ML learns from data [1] and magic [9]."
        p = make_pipeline("faiss")
        await p.ingest_pdf(sample_pdf)
        r = await p.aquery("What is machine learning?")
        assert "[9]" not in r.answer and "[1]" in r.answer
        assert r.trace["invalid_citations_removed"] == [9]

    async def test_hyde_text_is_never_evidence(self, ready, llm):
        marker = "HYDE-HALLUCINATION-MARKER"
        llm.handlers["hyde"] = f"{marker} machine learning learns patterns from data"
        ready.update_config(ready.config.model_copy(update={"retrieval": ready.config.retrieval.model_copy(
            update={"hyde_enabled": True})}))
        r = await ready.aquery("What is machine learning?")
        assert "hyde" in llm.purposes()  # HyDE really ran
        assert marker in r.trace["retrieval"]["hyde_text"]  # kept for inspection only
        assert all(marker not in c.chunk.text for c in r.chunks)
        assert all(marker not in c.text for c in r.citations)
        answer_prompts = [p for purpose, p in llm.calls if purpose == "answer"]
        assert answer_prompts and all(marker not in p for p in answer_prompts)

    async def test_no_evidence_skips_llm(self, make_pipeline, llm):
        p = make_pipeline("faiss")
        r = await p.aquery("anything at all")
        assert "answer" not in llm.purposes() and r.citations == [] and "no" in r.answer.lower()

    async def test_per_request_top_k(self, ready):
        r = await ready.aquery(QueryRequest(query="machine learning", top_k=1))
        assert len(r.chunks) <= 1

    async def test_reranker_failure_is_flagged_not_silent(self, ready, llm):
        def boom(_p):
            raise RuntimeError("rerank down")
        llm.handlers["rerank"] = boom
        r = await ready.aquery("What is machine learning?")
        assert r.answer and r.chunks and not any(c.reranked for c in r.chunks)
        assert r.trace["retrieval"]["reranked"] is False
        assert any("Reranking failed" in f for f in r.trace["retrieval"]["fallbacks"] + r.trace["fallbacks"])


class TestCachesAndInvalidation:
    async def test_retrieval_cache_hit_on_repeat(self, ready):
        await ready.aquery(QueryRequest(query="What is machine learning?", user_id="u1"))
        before = ready.cache_stats()["retrieval"]["hits"]
        await ready.aquery(QueryRequest(query="What is machine learning?", user_id="u2"))
        assert ready.cache_stats()["retrieval"]["hits"] == before + 1

    async def test_answer_cache_hit_skips_generation(self, ready, llm):
        req = QueryRequest(query="What is machine learning?", user_id="u")
        first = await ready.aquery(req)
        n = llm.purposes().count("answer")
        second = await ready.aquery(req)
        assert second.cached and second.answer == first.answer and llm.purposes().count("answer") == n

    async def test_new_document_invalidates_caches(self, ready, tmp_path):
        req = QueryRequest(query="What is machine learning?", user_id="u")
        await ready.aquery(req)
        await ready.ingest_pdf(make_pdf(tmp_path / "other.pdf", ["Totally different text about volcanoes. " * 10]))
        r = await ready.aquery(req)
        assert r.cached is False

    async def test_delete_invalidates_caches(self, ready):
        req = QueryRequest(query="What is machine learning?", user_id="u")
        await ready.aquery(req)
        await ready.delete_document(ready.store.get_all()[0].document_id)
        r = await ready.aquery(req)
        assert r.cached is False and r.chunks == []

    async def test_clear_caches(self, ready):
        await ready.aquery("What is machine learning?")
        ready.clear_caches()
        assert all(s["entries"] == 0 for s in ready.cache_stats().values() if isinstance(s, dict) and "entries" in s)


class TestSessions:
    async def test_turns_are_stored_per_user_session(self, ready):
        sid = ready.conversations.start_session("alice")
        await ready.aquery(QueryRequest(query="What is machine learning?", user_id="alice", session_id=sid))
        msgs = ready.memory_store.messages("alice", sid)
        assert [m.role for m in msgs] == ["user", "assistant"]

    async def test_other_user_cannot_use_session(self, ready):
        from src.core.errors import SessionAccessError
        sid = ready.conversations.start_session("alice")
        with pytest.raises(SessionAccessError):
            await ready.aquery(QueryRequest(query="hello there", user_id="mallory", session_id=sid))


class TestStreaming:
    async def test_stream_tokens_then_final(self, ready):
        events = [e async for e in ready.astream(QueryRequest(query="What is machine learning?"))]
        assert events[-1]["type"] == "final" and any(e["type"] == "token" for e in events)
        text = "".join(e["text"] for e in events if e["type"] == "token")
        assert text.strip() == events[-1]["response"].answer.strip()


class TestConfigChanges:
    async def test_backend_switch_uses_separate_store(self, make_pipeline, sample_pdf):
        p = make_pipeline("faiss")
        await p.ingest_pdf(sample_pdf)
        cfg = p.config.model_copy(deep=True)
        cfg.vector_store.backend = "chroma"
        notes = p.update_config(cfg)
        assert notes and p.store.count() == 0
        cfg.vector_store.backend = "faiss"
        p.update_config(cfg)
        assert p.store.count() > 0

    async def test_index_type_change_keeps_data(self, make_pipeline, sample_pdf):
        p = make_pipeline("faiss")
        await p.ingest_pdf(sample_pdf)
        n = p.store.count()
        cfg = p.config.model_copy(deep=True)
        cfg.vector_store.faiss_index_type = "hnsw"
        p.update_config(cfg)
        assert p.store.count() == n and p.store.info().effective_index_type == "hnsw"
