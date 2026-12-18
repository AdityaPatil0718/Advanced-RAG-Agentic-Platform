"""Shared chunking helpers: sentence splitting, ID assignment, preview stats."""

from __future__ import annotations

import re

from pydantic import BaseModel, Field

from src.core.models import Chunk, Document

_ABBREVIATIONS = {
    "mr", "mrs", "ms", "dr", "prof", "sr", "jr", "vs", "etc", "fig", "eq", "no", "st",
    "inc", "ltd", "al", "cf", "approx", "dept", "e.g", "i.e", "vol", "pp", "ed", "eds",
}
_SENT_END = re.compile(r"([.!?]+[\"')\]]*)\s+(?=[\"'(\[]?[A-Z0-9])")


def split_sentences(text: str) -> list[str]:
    """Rule-based sentence segmentation (abbreviation/initial aware).

    Soft line wraps inside a paragraph are treated as spaces.
    """
    flat = re.sub(r"-\n(?=[a-z])", "", text)  # de-hyphenate wrapped words
    flat = re.sub(r"\s*\n\s*", " ", flat).strip()
    if not flat:
        return []
    sentences: list[str] = []
    start = 0
    for m in _SENT_END.finditer(flat):
        end = m.end(1)
        words = flat[start : m.start(1)].split()
        prev = words[-1].lower().rstrip(".") if words else ""
        if m.group(1) == "." and (prev in _ABBREVIATIONS or (len(prev) == 1 and prev.isalpha())):
            continue
        sentence = flat[start:end].strip()
        if sentence:
            sentences.append(sentence)
        start = m.end()
    tail = flat[start:].strip()
    if tail:
        sentences.append(tail)
    return sentences


def document_pages(document: Document) -> list[dict]:
    """Pages of the document, or a single synthetic page from ``content``."""
    if document.pages:
        return document.pages
    if document.content.strip():
        return [{"page_num": 1, "text": document.content, "source": document.filename}]
    return []


def finalize_chunks(chunks: list[Chunk], document: Document, strategy: str) -> list[Chunk]:
    """Drop empty chunks, then assign indices and deterministic ids.

    The id depends on (document id, strategy, index) so re-ingesting the same
    file with the same settings yields identical ids (stable evaluation labels).
    """
    kept = [c for c in chunks if c.text.strip()]
    for i, c in enumerate(kept):
        c.text = c.text.strip()
        c.chunk_index = i
        c.id = f"{document.id}:{strategy}:{i:05d}"
        c.strategy = strategy
        c.source = c.source or document.filename
        if not c.page_end:
            c.page_end = c.page_num
    return kept


class ChunkStats(BaseModel):
    total_chunks: int = 0
    avg_tokens: float = 0.0
    min_tokens: int = 0
    max_tokens: int = 0
    configured_overlap: int = 0
    measured_overlap_tokens: float = 0.0
    page_mapping: dict[int, list[int]] = Field(default_factory=dict)  # page -> chunk indices
    documents: dict[str, int] = Field(default_factory=dict)  # filename -> chunk count


def summarize_chunks(chunks: list[Chunk], configured_overlap: int = 0) -> ChunkStats:
    if not chunks:
        return ChunkStats(configured_overlap=configured_overlap)
    sizes = [c.tokens for c in chunks]
    page_map: dict[int, list[int]] = {}
    docs: dict[str, int] = {}
    for c in chunks:
        pages = c.metadata.get("pages") or list(range(c.page_num, (c.page_end or c.page_num) + 1))
        for p in pages:
            page_map.setdefault(int(p), []).append(c.chunk_index)
        docs[c.source] = docs.get(c.source, 0) + 1
    overlaps = [
        _shared_prefix_suffix_tokens(a.text, b.text) for a, b in zip(chunks, chunks[1:], strict=False)
    ]
    return ChunkStats(
        total_chunks=len(chunks),
        avg_tokens=sum(sizes) / len(sizes),
        min_tokens=min(sizes),
        max_tokens=max(sizes),
        configured_overlap=configured_overlap,
        measured_overlap_tokens=sum(overlaps) / len(overlaps) if overlaps else 0.0,
        page_mapping=dict(sorted(page_map.items())),
        documents=docs,
    )


def _shared_prefix_suffix_tokens(a: str, b: str) -> int:
    """Approximate overlap (in whitespace words) between end of ``a`` and start of ``b``."""
    aw, bw = a.split(), b.split()
    for n in range(min(len(aw), len(bw)), 0, -1):
        if aw[-n:] == bw[:n]:
            return n
    return 0
