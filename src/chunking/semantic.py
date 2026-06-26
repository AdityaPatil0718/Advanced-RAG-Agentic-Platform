from __future__ import annotations

import re

import tiktoken

from src.core.interfaces import Chunker
from src.core.models import Chunk, Document


class SemanticChunker(Chunker):
    def __init__(self, chunk_size: int = 512, chunk_overlap: int = 50):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.encoder = tiktoken.get_encoding("cl100k_base")

    def count_tokens(self, text: str) -> int:
        return len(self.encoder.encode(text))

    def chunk(self, document: Document) -> list[Chunk]:
        chunks: list[Chunk] = []
        for page in document.pages:
            page_chunks = self._chunk_page_text(
                page["text"],
                document.id,
                page["page_num"],
                document.filename,
            )
            chunks.extend(page_chunks)

        if not chunks and document.content:
            chunks = self._chunk_page_text(
                document.content, document.id, 0, document.filename
            )

        for i, c in enumerate(chunks):
            c.chunk_index = i

        return chunks

    def chunk_batch(self, documents: list[Document]) -> list[list[Chunk]]:
        return [self.chunk(doc) for doc in documents]

    def _chunk_page_text(
        self, text: str, doc_id: str, page_num: int, source: str
    ) -> list[Chunk]:
        chunks: list[Chunk] = []
        paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]

        current_paras: list[str] = []
        current_tokens = 0

        for para in paragraphs:
            para_tokens = self.count_tokens(para)

            if para_tokens > self.chunk_size:
                if current_paras:
                    chunks.append(self._build_chunk(
                        "\n\n".join(current_paras), current_tokens,
                        doc_id, page_num, source,
                    ))
                    current_paras = [current_paras[-1]] if current_paras else []
                    current_tokens = self.count_tokens(current_paras[0]) if current_paras else 0

                sub = self._split_large_paragraph(para, para_tokens, doc_id, page_num, source)
                chunks.extend(sub)
                continue

            if current_tokens + para_tokens > self.chunk_size and current_paras:
                chunks.append(self._build_chunk(
                    "\n\n".join(current_paras), current_tokens,
                    doc_id, page_num, source,
                ))
                overlap = [current_paras[-1]] if current_paras else []
                current_paras = overlap
                current_tokens = self.count_tokens(overlap[0]) if overlap else 0

            current_paras.append(para)
            current_tokens += para_tokens

        if current_paras:
            chunks.append(self._build_chunk(
                "\n\n".join(current_paras), current_tokens,
                doc_id, page_num, source,
            ))

        return chunks

    def _build_chunk(
        self, text: str, tokens: int, doc_id: str, page_num: int, source: str
    ) -> Chunk:
        return Chunk(
            document_id=doc_id,
            text=text,
            tokens=tokens,
            page_num=page_num,
            source=source,
        )

    def _split_large_paragraph(
        self, para: str, para_tokens: int, doc_id: str, page_num: int, source: str
    ) -> list[Chunk]:
        sentences = re.split(r"(?<=[.?!])\s+", para)
        chunks: list[Chunk] = []
        current: list[str] = []
        current_tokens = 0

        for sent in sentences:
            st = self.count_tokens(sent)
            if current_tokens + st > self.chunk_size and current:
                chunks.append(self._build_chunk(
                    " ".join(current), current_tokens, doc_id, page_num, source,
                ))
                current = [current[-1]] if current else []
                current_tokens = self.count_tokens(current[0]) if current else 0
            current.append(sent)
            current_tokens += st

        if current:
            chunks.append(self._build_chunk(
                " ".join(current), current_tokens, doc_id, page_num, source,
            ))

        return chunks
