from __future__ import annotations

import os

import pytest


def _check_api_key():
    """Check if GEMINI_API_KEY is set and valid by trying a simple API call."""
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        return False
    try:
        import google.generativeai as genai
        genai.configure(api_key=api_key)
        # Try a quick model list call to validate the key
        models = list(genai.list_models())
        return len(models) > 0
    except Exception:
        return False


@pytest.mark.skipif(
    not _check_api_key(),
    reason="Valid GEMINI_API_KEY with model access required for integration tests",
)
class TestRAGPipelineIntegration:
    """Integration tests requiring a real Gemini API key with model access."""

    @pytest.fixture(autouse=True)
    def setup_pipeline(self):
        import google.generativeai as genai

        from src.config.settings import settings
        from src.rag_pipeline import RAGPipeline

        genai.configure(api_key=settings.GEMINI_API_KEY)
        self.pipeline = RAGPipeline()
        yield
        self.pipeline.clear()

    @pytest.mark.asyncio
    async def test_ingest_and_query(self, sample_pdf_path):
        result = await self.pipeline.ingest_pdf(sample_pdf_path)
        assert result.status in ("success", "warning")

        resp = await self.pipeline.aquery("What is this document about?")
        assert resp.answer
        assert len(resp.answer) > 0

    @pytest.mark.asyncio
    async def test_ingest_multiple_pdfs(self, sample_pdf_path, tmp_path):
        paths = [sample_pdf_path]
        for i in range(2):
            p = tmp_path / f"test_{i}.pdf"
            p.write_bytes(open(sample_pdf_path, "rb").read())
            paths.append(str(p))

        results = await self.pipeline.ingest_pdfs(paths)
        assert len(results) == 3

    @pytest.mark.asyncio
    async def test_query_no_documents(self):
        resp = await self.pipeline.aquery("Anything?")
        assert "No relevant information" in resp.answer

    @pytest.mark.asyncio
    async def test_get_stats(self, sample_pdf_path):
        await self.pipeline.ingest_pdf(sample_pdf_path)
        stats = self.pipeline.get_stats()
        assert stats["documents_processed"] >= 1
