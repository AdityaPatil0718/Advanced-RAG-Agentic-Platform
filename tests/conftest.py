from __future__ import annotations

from pathlib import Path

import pytest

from src.core.models import Chunk, Document, DocumentType


@pytest.fixture
def sample_text() -> str:
    return (
        "Machine learning is a subset of artificial intelligence.\n\n"
        "It enables systems to learn and improve from experience.\n\n"
        "Deep learning uses neural networks with multiple layers.\n\n"
        "Natural language processing helps computers understand text.\n\n"
        "Computer vision allows machines to interpret visual data.\n\n"
        "Reinforcement learning involves agents learning from rewards.\n\n"
        "Transfer learning applies knowledge from one task to another.\n\n"
        "Supervised learning uses labeled training data.\n\n"
        "Unsupervised learning finds patterns in unlabeled data.\n\n"
        "Semi-supervised learning combines both approaches."
    )


@pytest.fixture
def sample_document(sample_text: str) -> Document:
    return Document(
        id="test-doc-001",
        filename="test.pdf",
        doc_type=DocumentType.PDF,
        content=sample_text,
        pages=[
            {"page_num": 1, "text": sample_text, "source": "test.pdf"},
        ],
        total_tokens=150,
    )


@pytest.fixture
def sample_chunks(sample_document: Document) -> list[Chunk]:
    return [
        Chunk(
            document_id=sample_document.id,
            text=sample_document.content[:200],
            tokens=50,
            page_num=1,
            source="test.pdf",
            chunk_index=0,
        ),
        Chunk(
            document_id=sample_document.id,
            text=sample_document.content[200:400],
            tokens=50,
            page_num=1,
            source="test.pdf",
            chunk_index=1,
        ),
        Chunk(
            document_id=sample_document.id,
            text=sample_document.content[400:600],
            tokens=50,
            page_num=1,
            source="test.pdf",
            chunk_index=2,
        ),
    ]


@pytest.fixture
def sample_pdf_path(tmp_path: Path) -> str:
    """Create a minimal valid PDF for testing."""
    pdf_content = (
        b"%PDF-1.4\n"
        b"1 0 obj<</Type/Catalog/Pages 2 0 R>>endobj\n"
        b"2 0 obj<</Type/Pages/Kids[3 0 R]/Count 1>>endobj\n"
        b"3 0 obj<</Type/Page/MediaBox[0 0 612 792]/Parent 2 0 R"
        b"/Resources<<>>>>endobj\n"
        b"xref\n"
        b"0 4\n"
        b"0000000000 65535 f \n"
        b"0000000009 00000 n \n"
        b"0000000058 00000 n \n"
        b"0000000115 00000 n \n"
        b"trailer<</Size 4/Root 1 0 R>>\n"
        b"startxref\n"
        b"190\n"
        b"%%EOF"
    )
    path = tmp_path / "test.pdf"
    path.write_bytes(pdf_content)
    return str(path)
