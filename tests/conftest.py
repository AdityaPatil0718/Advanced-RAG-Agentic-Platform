from __future__ import annotations

import json
import sys
from pathlib import Path

import fitz
import pytest

sys.path.insert(0, str(Path(__file__).parent))

from fakes import FakeEmbedder, FakeLLM  # noqa: E402

from src.config.app_config import AppConfig  # noqa: E402
from src.core.models import Chunk, Document  # noqa: E402
from src.core.tokenizer import RegexTokenizer, set_tokenizer  # noqa: E402


@pytest.fixture(autouse=True)
def _offline_tokenizer():
    """Deterministic tokenizer for every test (no tiktoken download)."""
    set_tokenizer(RegexTokenizer())
    yield
    set_tokenizer(None)


@pytest.fixture
def embedder() -> FakeEmbedder:
    return FakeEmbedder()


def rerank_by_order(_prompt: str) -> str:
    return json.dumps({"scores": [{"id": i, "score": round(1 - 0.05 * i, 2)} for i in range(1, 11)]})


@pytest.fixture
def llm() -> FakeLLM:
    return FakeLLM({
        "answer": "Machine learning learns patterns from data [1].",
        "rerank": rerank_by_order,
        "hyde": "Machine learning is a method where systems learn patterns from data.",
        "multi_query": json.dumps(["define machine learning", "what does ML mean"]),
        "rewrite": "what is machine learning",
        "memory_summary": "User asked about machine learning; assistant explained it.",
    })


def make_pdf(path: Path, pages: list[str]) -> str:
    doc = fitz.open()
    for text in pages:
        page = doc.new_page()
        page.insert_textbox(fitz.Rect(50, 50, 550, 780), text, fontsize=11)
    doc.save(path)
    return str(path)


@pytest.fixture
def sample_pdf(tmp_path: Path) -> str:
    return make_pdf(tmp_path / "ml_notes.pdf", [
        "Machine learning is a subset of artificial intelligence. It learns patterns from data. " * 8,
        "Photosynthesis converts sunlight into chemical energy inside plant chloroplasts. " * 8,
    ])


@pytest.fixture
def sample_document() -> Document:
    text = " ".join(f"Sentence number {i} talks about topic alpha." for i in range(60))
    return Document(id="doc-1", filename="test.pdf",
                    pages=[{"page_num": 1, "text": text}, {"page_num": 2, "text": text}])


def make_chunks(n: int = 6, doc: str = "d1", source: str = "a.pdf") -> list[Chunk]:
    topics = ["cats purr softly", "dogs bark loudly", "stars shine bright", "rain falls often",
              "bread bakes slowly", "trains run late"]
    return [
        Chunk(id=f"{doc}:{i}", document_id=doc, text=f"{topics[i % len(topics)]} item {i}",
              source=source, page_num=i + 1, chunk_index=i, tokens=5)
        for i in range(n)
    ]


@pytest.fixture
def app_config() -> AppConfig:
    cfg = AppConfig.from_settings()
    cfg.cache.persist = False
    return cfg


@pytest.fixture
def make_pipeline(tmp_path, embedder, llm, app_config):
    from src.rag_pipeline import RAGPipeline

    def _make(backend: str = "faiss", **overrides) -> RAGPipeline:
        cfg = app_config.model_copy(deep=True)
        cfg.vector_store.backend = backend
        for k, v in overrides.items():
            section, field = k.split("__")
            setattr(getattr(cfg, section), field, v)
        return RAGPipeline(llm=llm, embedder=embedder, data_dir=tmp_path / f"data-{backend}", config=cfg)

    return _make
