from __future__ import annotations

from src.chunking.base import document_pages, finalize_chunks
from src.core.errors import ChunkingError
from src.core.interfaces import Chunker
from src.core.models import Chunk, Document
from src.core.tokenizer import get_tokenizer


class FixedSizeChunker(Chunker):
    """Token-window chunking with overlap.

    Windows run over the whole document token stream, so very long paragraphs
    are handled naturally. Each token remembers its page: a chunk's
    ``page_num`` is the page of its first token and ``page_end`` that of its last.
    """

    name = "fixed_size"

    def __init__(self, chunk_size: int = 512, overlap: int = 50) -> None:
        if chunk_size <= 0:
            raise ChunkingError("chunk_size must be positive")
        if not 0 <= overlap < chunk_size:
            raise ChunkingError("overlap must satisfy 0 <= overlap < chunk_size")
        self.chunk_size = chunk_size
        self.overlap = overlap
        self.tokenizer = get_tokenizer()

    def chunk(self, document: Document) -> list[Chunk]:
        tokens: list = []
        page_of: list[int] = []
        image_pages: set[int] = set()
        for page in document_pages(document):
            text = (page.get("text") or "").strip()
            if not text:
                continue
            encoded = self.tokenizer.encode(text + "\n")
            tokens.extend(encoded)
            page_of.extend([int(page["page_num"])] * len(encoded))
            if page.get("has_images"):
                image_pages.add(int(page["page_num"]))

        chunks: list[Chunk] = []
        step = self.chunk_size - self.overlap
        start, n = 0, len(tokens)
        while start < n:
            end = min(start + self.chunk_size, n)
            text = self.tokenizer.decode(tokens[start:end]).strip()
            if text:
                pages = sorted(set(page_of[start:end]))
                chunks.append(Chunk(
                    document_id=document.id,
                    text=text,
                    tokens=end - start,
                    page_num=page_of[start],
                    page_end=page_of[end - 1],
                    source=document.filename,
                    has_images=bool(image_pages & set(pages)),
                    metadata={"pages": pages, "overlap_tokens": self.overlap if start else 0},
                ))
            if end == n:  # the tail is never emitted as an overlap-only chunk
                break
            start += step
        return finalize_chunks(chunks, document, self.name)
