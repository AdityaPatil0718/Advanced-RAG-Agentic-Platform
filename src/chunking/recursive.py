from __future__ import annotations

import tiktoken

from src.core.interfaces import Chunker
from src.core.models import Chunk, Document


class RecursiveChunker(Chunker):
    """Recursively splits text on natural boundaries: paragraphs → sentences → clauses."""

    SEPARATORS = ["\n\n", "\n", ". ", "? ", "! ", ", ", " ", ""]

    def __init__(self, chunk_size: int = 512, chunk_overlap: int = 50):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.encoder = tiktoken.get_encoding("cl100k_base")

    def count_tokens(self, text: str) -> int:
        return len(self.encoder.encode(text))

    def chunk(self, document: Document) -> list[Chunk]:
        all_chunks: list[Chunk] = []
        for page in document.pages:
            page_chunks = self._recursive_split(
                page["text"], document.id, page["page_num"], document.filename
            )
            all_chunks.extend(page_chunks)

        if not all_chunks and document.content:
            all_chunks = self._recursive_split(
                document.content, document.id, 0, document.filename
            )

        for i, c in enumerate(all_chunks):
            c.chunk_index = i
        return all_chunks

    def chunk_batch(self, documents: list[Document]) -> list[list[Chunk]]:
        return [self.chunk(doc) for doc in documents]

    def _recursive_split(
        self, text: str, doc_id: str, page_num: int, source: str
    ) -> list[Chunk]:
        return self._split(text, self.SEPARATORS, doc_id, page_num, source)

    def _split(
        self, text: str, separators: list[str], doc_id: str, page_num: int, source: str
    ) -> list[Chunk]:
        chunks: list[Chunk] = []
        tokens = self.count_tokens(text)

        if tokens <= self.chunk_size:
            return [Chunk(
                document_id=doc_id,
                text=text.strip(),
                tokens=tokens,
                page_num=page_num,
                source=source,
            )]

        if not separators:
            return self._split_by_tokens(text, doc_id, page_num, source)

        separator = separators[0]
        segments = text.split(separator)

        current: list[str] = []
        current_tokens = 0

        for seg in segments:
            seg = seg.strip()
            if not seg:
                continue

            seg_tokens = self.count_tokens(seg)

            if current_tokens + seg_tokens > self.chunk_size and current:
                merged = separator.join(current)
                if self.count_tokens(merged) <= self.chunk_size:
                    chunks.append(Chunk(
                        document_id=doc_id,
                        text=merged,
                        tokens=current_tokens,
                        page_num=page_num,
                        source=source,
                    ))
                else:
                    sub = self._split(merged, separators[1:], doc_id, page_num, source)
                    chunks.extend(sub)

                if self.chunk_overlap > 0 and current:
                    overlap_tokens = 0
                    overlap_segs: list[str] = []
                    for cs in reversed(current):
                        ct = self.count_tokens(cs)
                        if overlap_tokens + ct > self.chunk_overlap:
                            break
                        overlap_segs.insert(0, cs)
                        overlap_tokens += ct
                    current = overlap_segs
                    current_tokens = overlap_tokens
                else:
                    current = []
                    current_tokens = 0

            current.append(seg)
            current_tokens += seg_tokens

        if current:
            merged = separator.join(current)
            sub = self._split(merged, separators[1:], doc_id, page_num, source)
            chunks.extend(sub)

        return chunks

    def _split_by_tokens(
        self, text: str, doc_id: str, page_num: int, source: str
    ) -> list[Chunk]:
        tokens = self.encoder.encode(text)
        chunks = []
        for i in range(0, len(tokens), self.chunk_size - self.chunk_overlap):
            segment = tokens[i : i + self.chunk_size]
            chunks.append(Chunk(
                document_id=doc_id,
                text=self.encoder.decode(segment),
                tokens=len(segment),
                page_num=page_num,
                source=source,
            ))
        return chunks
