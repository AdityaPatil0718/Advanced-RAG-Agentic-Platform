from __future__ import annotations

import asyncio

import fitz
import pytest

from src.chunking.base import split_sentences, summarize_chunks
from src.chunking.factory import build_chunker
from src.chunking.fixed_size import FixedSizeChunker
from src.chunking.semantic import SemanticChunker
from src.chunking.structure_aware import StructureAwareChunker
from src.config.app_config import ChunkingConfig
from src.core.errors import ChunkingError, ConfigurationError
from src.core.models import Document
from src.ingestion.pdf_processor import PDFProcessor


class TestFixedSize:
    def test_sizes_overlap_and_metadata(self, sample_document):
        chunks = FixedSizeChunker(100, 20).chunk(sample_document)
        assert chunks and all(c.tokens <= 100 for c in chunks)
        assert all(c.document_id == "doc-1" and c.source == "test.pdf" for c in chunks)
        assert chunks[0].page_num == 1 and chunks[-1].page_num == 2
        # consecutive windows overlap by 20 tokens: stride is size - overlap
        assert chunks[1].metadata["overlap_tokens"] == 20
        words0, words1 = chunks[0].text.split(), chunks[1].text.split()
        assert words0[-10:] == words1[:10] or set(words0[-15:]) & set(words1[:15])

    def test_no_empty_chunks_and_blank_pages(self):
        doc = Document(id="d", filename="f.pdf", pages=[
            {"page_num": 1, "text": "   \n "}, {"page_num": 2, "text": "real content here"}])
        chunks = FixedSizeChunker(50, 5).chunk(doc)
        assert len(chunks) == 1 and chunks[0].page_num == 2 and chunks[0].text

    def test_very_long_paragraph_is_split(self):
        doc = Document(id="d", filename="f.pdf", pages=[{"page_num": 1, "text": "word " * 2000}])
        chunks = FixedSizeChunker(128, 16).chunk(doc)
        assert len(chunks) > 10 and max(c.tokens for c in chunks) <= 128

    def test_no_overlap_only_tail_chunk(self):
        doc = Document(id="d", filename="f.pdf", pages=[{"page_num": 1, "text": "w " * 105}])
        chunks = FixedSizeChunker(100, 50).chunk(doc)
        assert len(chunks) == 2  # tail fully inside overlap would add a redundant third chunk

    def test_deterministic_ids(self, sample_document):
        a = [c.id for c in FixedSizeChunker(100, 10).chunk(sample_document)]
        b = [c.id for c in FixedSizeChunker(100, 10).chunk(sample_document)]
        assert a == b and len(set(a)) == len(a)

    @pytest.mark.parametrize("size,overlap", [(0, 0), (10, 10), (10, -1)])
    def test_invalid_parameters(self, size, overlap):
        with pytest.raises(ChunkingError):
            FixedSizeChunker(size, overlap)

    def test_stats(self, sample_document):
        chunks = FixedSizeChunker(100, 20).chunk(sample_document)
        st = summarize_chunks(chunks, 20)
        assert st.total_chunks == len(chunks) and st.min_tokens <= st.avg_tokens <= st.max_tokens
        assert set(st.page_mapping) == {1, 2} and st.configured_overlap == 20


def _structured_pdf(tmp_path):
    d = fitz.open()
    p = d.new_page()
    y = [72]

    def put(text, size, bold=False):
        p.insert_text((72, y[0]), text, fontsize=size, fontname="hebo" if bold else "helv")
        y[0] += size + 10

    put("Annual Report", 24, True)
    put("1. Introduction", 16, True)
    for i in range(3):
        put(f"Body sentence {i} about the company and its work.", 10)
    put("2. Results", 16, True)
    put("2.1 Revenue", 13, True)
    put("Revenue grew by ten percent.", 10)
    put("- first bullet", 10)
    put("- second bullet", 10)
    path = str(tmp_path / "report.pdf")
    d.save(path)
    return path


class TestStructureAware:
    def test_pdf_headings_hierarchy(self, tmp_path):
        pages = asyncio.run(PDFProcessor().extract_pages(_structured_pdf(tmp_path)))
        chunks = StructureAwareChunker(100, 5).chunk(Document(id="r", filename="report.pdf", pages=pages))
        titles = [(c.section_title, c.subsection_title) for c in chunks]
        assert ("1. Introduction", "") in titles
        assert ("2. Results", "2.1 Revenue") in titles
        sub = next(c for c in chunks if c.subsection_title == "2.1 Revenue")
        assert sub.parent_section_id and "list" in sub.metadata["block_types"]
        assert all(c.metadata["doc_title"] == "Annual Report" for c in chunks)
        assert not any("structure_fallback" in c.metadata for c in chunks)

    def test_fallback_when_no_headings(self, tmp_path):
        d = fitz.open()
        p = d.new_page()
        for i in range(6):
            p.insert_text((72, 72 + i * 20), f"Plain paragraph {i} with some ordinary words in it.", fontsize=10)
        path = str(tmp_path / "plain.pdf")
        d.save(path)
        pages = asyncio.run(PDFProcessor().extract_pages(path))
        chunks = StructureAwareChunker(40, 5).chunk(Document(id="p", filename="plain.pdf", pages=pages))
        assert chunks and all(c.metadata["structure_fallback"] == "no_headings_detected" for c in chunks)

    def test_markdown_structure_table_and_list_stay_whole(self):
        md = ("# Guide\n\nIntro text.\n\n## Setup\n\nInstall it now.\n\n- one\n- two\n\n"
              "## Data\n\n| a | b |\n| - | - |\n| 1 | 2 |\n")
        chunks = StructureAwareChunker(200, 0).chunk(Document(id="m", filename="g.md", content=md))
        assert [c.subsection_title for c in chunks] == ["", "Setup", "Data"]
        table = chunks[-1]
        assert table.metadata["block_types"] == ["table"] and "| 1 | 2 |" in table.text

    def test_large_table_is_split_with_header_repeated(self):
        rows = "\n".join(f"| {i} | value{i} |" for i in range(80))
        md = f"# T\n\n| id | v |\n| - | - |\n{rows}\n"
        chunks = StructureAwareChunker(60, 0).chunk(Document(id="t", filename="t.md", content=md))
        assert len(chunks) > 1 and all("| id | v |" in c.text for c in chunks)

    def test_small_sections_merge(self):
        md = "# A\n\n## x\n\nshort one.\n\n## y\n\nshort two.\n"
        chunks = StructureAwareChunker(200, 50).chunk(Document(id="s", filename="s.md", content=md))
        assert len(chunks) == 1 and "short one." in chunks[0].text and "short two." in chunks[0].text


class TestSemantic:
    @staticmethod
    def _embed(topic_of):
        async def embed(texts):
            out = []
            for t in texts:
                v = [0.0] * 4
                v[topic_of(t)] = 1.0
                v[3] += 0.01
                out.append(v)
            return out
        return embed

    def _doc(self):
        text = ("Cats purr. Cats sleep. Cats hunt mice. " * 2) + ("Stars shine. Stars burn. Stars are far. " * 2)
        return Document(id="s", filename="s.pdf", pages=[{"page_num": 1, "text": text}])

    def test_breaks_at_topic_change(self):
        embed = self._embed(lambda t: 0 if "Cat" in t or "cat" in t else 1)
        chunks = asyncio.run(SemanticChunker(embed, 0.5, 0, 200).achunk(self._doc()))
        assert len(chunks) == 2
        assert "Cats" in chunks[0].text and "Stars" not in chunks[0].text
        assert chunks[0].metadata["boundary_similarity"] < 0.5

    def test_min_size_prevents_tiny_chunks(self):
        embed = self._embed(lambda t: hash(t) % 3)  # noisy: many low-similarity boundaries
        chunks = asyncio.run(SemanticChunker(embed, 0.9, 12, 200).achunk(self._doc()))
        assert all(c.tokens >= 12 for c in chunks[:-1])

    def test_max_size_enforced(self):
        embed = self._embed(lambda t: 0)  # everything identical: only max size can split
        chunks = asyncio.run(SemanticChunker(embed, 0.5, 0, 20).achunk(self._doc()))
        assert len(chunks) > 1 and all(c.tokens <= 20 for c in chunks)

    def test_sync_chunk_inside_running_loop(self):
        embed = self._embed(lambda t: 0)

        async def go():
            return SemanticChunker(embed, 0.5, 0, 200).chunk(self._doc())

        assert asyncio.run(go())

    def test_embedding_mismatch_raises(self):
        async def bad(texts):
            return [[1.0]]
        with pytest.raises(ChunkingError):
            asyncio.run(SemanticChunker(bad, 0.5, 0, 50).achunk(self._doc()))

    def test_factory(self, embedder):
        assert build_chunker(ChunkingConfig(strategy="fixed_size")).name == "fixed_size"
        assert build_chunker(ChunkingConfig(strategy="structure_aware")).name == "structure_aware"
        assert build_chunker(ChunkingConfig(strategy="semantic"), embedder).name == "semantic"
        with pytest.raises(ConfigurationError):
            build_chunker(ChunkingConfig(strategy="semantic"))


def test_sentence_splitter_handles_abbreviations():
    s = split_sentences("Dr. Smith saw 3.5 apples. J. R. Tolkien wrote it! Next?")
    assert s == ["Dr. Smith saw 3.5 apples.", "J. R. Tolkien wrote it!", "Next?"]


def test_config_validation():
    with pytest.raises(ValueError):
        ChunkingConfig(chunk_size=100, overlap=100)
