from __future__ import annotations

from src.chunking.hierarchical import HierarchicalChunker
from src.chunking.recursive import RecursiveChunker
from src.chunking.semantic import SemanticChunker
from src.core.models import Document, DocumentType


class TestSemanticChunker:
    def setup_method(self):
        self.chunker = SemanticChunker(chunk_size=100, chunk_overlap=20)

    def test_chunk_small_text(self, sample_document):
        doc = Document(
            id="test",
            filename="t.pdf",
            doc_type=DocumentType.PDF,
            content="Short text.",
            pages=[{"page_num": 1, "text": "Short text.", "source": "t.pdf"}],
        )
        chunks = self.chunker.chunk(doc)
        assert len(chunks) == 1
        assert chunks[0].text == "Short text."

    def test_chunk_large_text(self, sample_document):
        chunks = self.chunker.chunk(sample_document)
        assert len(chunks) > 0
        assert all(c.tokens > 0 for c in chunks)
        assert all(c.document_id == sample_document.id for c in chunks)

    def test_chunk_returns_chunks_with_metadata(self, sample_document):
        chunks = self.chunker.chunk(sample_document)
        for c in chunks:
            assert c.source == "test.pdf"
            assert c.page_num == 1

    def test_empty_document(self):
        doc = Document(
            id="empty", filename="e.pdf", doc_type=DocumentType.PDF,
            content="", pages=[],
        )
        chunks = self.chunker.chunk(doc)
        assert len(chunks) == 0


class TestRecursiveChunker:
    def setup_method(self):
        self.chunker = RecursiveChunker(chunk_size=100, chunk_overlap=20)

    def test_recursive_chunking(self, sample_document):
        chunks = self.chunker.chunk(sample_document)
        assert len(chunks) > 0
        assert all(c.tokens <= 100 for c in chunks)

    def test_recursive_with_empty(self):
        doc = Document(
            id="empty", filename="e.pdf", doc_type=DocumentType.PDF,
            content="", pages=[],
        )
        chunks = self.chunker.chunk(doc)
        assert len(chunks) == 0


class TestHierarchicalChunker:
    def setup_method(self):
        self.chunker = HierarchicalChunker(parent_size=200, child_size=80, overlap=20)

    def test_hierarchical_structure(self, sample_document):
        chunks = self.chunker.chunk(sample_document)
        assert len(chunks) > 0

        parents = [c for c in chunks if c.metadata.get("hierarchy_level") == "parent"]
        children = [c for c in chunks if c.metadata.get("hierarchy_level") == "child"]

        assert len(parents) > 0
        assert len(children) > 0

    def test_build_hierarchical_context(self, sample_chunks):
        parent_map = {c.id: c for c in sample_chunks}
        context = HierarchicalChunker.build_hierarchical_context(
            sample_chunks[:2], parent_map
        )
        assert len(context) > 0
        assert "Section Context" in context or "Detail" in context
