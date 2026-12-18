"""Embedding-based semantic chunking.

Sentences are embedded; a boundary is placed where the cosine similarity
between adjacent sentences (optionally averaged over a small window) drops
below ``similarity_threshold``. Hard limits keep chunks inside
[min_tokens, max_tokens]: a boundary is never placed while the current chunk
is still below ``min_tokens``, a chunk is always closed before it would exceed
``max_tokens``, and an undersized tail is merged into its predecessor.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from dataclasses import dataclass

import numpy as np

from src.chunking.base import document_pages, finalize_chunks, split_sentences
from src.core.async_utils import run_sync
from src.core.errors import ChunkingError
from src.core.interfaces import Chunker
from src.core.models import Chunk, Document
from src.core.tokenizer import get_tokenizer

EmbedFn = Callable[[list[str]], Awaitable[list[list[float]]]]


@dataclass
class _Sentence:
    text: str
    page: int
    tokens: int
    has_images: bool = False


class SemanticChunker(Chunker):
    name = "semantic"

    def __init__(
        self,
        embed_fn: EmbedFn,
        similarity_threshold: float = 0.75,
        min_tokens: int = 100,
        max_tokens: int = 512,
        window: int = 1,
    ) -> None:
        if not 0.0 <= similarity_threshold <= 1.0:
            raise ChunkingError("similarity_threshold must be within [0, 1]")
        if max_tokens <= 0 or min_tokens < 0 or min_tokens > max_tokens:
            raise ChunkingError("Require 0 <= min_tokens <= max_tokens and max_tokens > 0")
        if window < 1:
            raise ChunkingError("window must be >= 1")
        self.embed_fn = embed_fn
        self.threshold = similarity_threshold
        self.min_tokens = min_tokens
        self.max_tokens = max_tokens
        self.window = window
        self.tok = get_tokenizer()

    def chunk(self, document: Document) -> list[Chunk]:
        return run_sync(self.achunk(document))

    async def achunk(self, document: Document) -> list[Chunk]:
        sentences = self._sentences(document)
        if not sentences:
            return []
        embeddings = await self.embed_fn([s.text for s in sentences])
        if len(embeddings) != len(sentences):
            raise ChunkingError(
                "Embedding count does not match sentence count",
                details={"sentences": len(sentences), "embeddings": len(embeddings)},
            )
        raw = np.asarray(embeddings, dtype=np.float32)
        norms = np.linalg.norm(raw, axis=1, keepdims=True)
        vecs = raw / np.where(norms == 0, 1, norms)
        sims = self._adjacent_similarities(vecs)
        groups = self._group(sentences, sims)
        chunks = [self._to_chunk(g, sentences, sims, document) for g in groups]
        return finalize_chunks(chunks, document, self.name)

    # ------------------------------------------------------------------ steps
    def _sentences(self, document: Document) -> list[_Sentence]:
        out: list[_Sentence] = []
        for page in document_pages(document):
            pno = int(page["page_num"])
            images = bool(page.get("has_images"))
            for para in (page.get("text") or "").split("\n\n"):
                for sent in split_sentences(para):
                    n = self.tok.count(sent)
                    if n > self.max_tokens:  # a single oversized "sentence": split by tokens
                        toks = self.tok.encode(sent)
                        for i in range(0, len(toks), self.max_tokens):
                            piece = self.tok.decode(toks[i : i + self.max_tokens]).strip()
                            if piece:
                                out.append(_Sentence(piece, pno, self.tok.count(piece), images))
                    else:
                        out.append(_Sentence(sent, pno, n, images))
        return out

    def _adjacent_similarities(self, vecs: np.ndarray) -> list[float]:
        """sims[i] = similarity between the windows ending at i and starting at i+1."""
        n, w = len(vecs), self.window
        sims: list[float] = []
        for i in range(n - 1):
            left = vecs[max(0, i - w + 1) : i + 1].mean(axis=0)
            right = vecs[i + 1 : min(n, i + 1 + w)].mean(axis=0)
            denom = float(np.linalg.norm(left) * np.linalg.norm(right))
            sims.append(float(np.dot(left, right) / denom) if denom else 0.0)
        return sims

    def _group(self, sents: list[_Sentence], sims: list[float]) -> list[list[int]]:
        groups: list[list[int]] = []
        cur: list[int] = [0]
        cur_tokens = sents[0].tokens
        for i in range(1, len(sents)):
            nxt = sents[i]
            would_overflow = cur_tokens + nxt.tokens > self.max_tokens
            semantic_break = sims[i - 1] < self.threshold and cur_tokens >= self.min_tokens
            if would_overflow or semantic_break:
                groups.append(cur)
                cur, cur_tokens = [], 0
            cur.append(i)
            cur_tokens += nxt.tokens
        groups.append(cur)

        # Merge an undersized tail into its predecessor when it fits.
        if len(groups) > 1:
            tail_tokens = sum(sents[i].tokens for i in groups[-1])
            prev_tokens = sum(sents[i].tokens for i in groups[-2])
            if tail_tokens < self.min_tokens and prev_tokens + tail_tokens <= self.max_tokens:
                groups[-2].extend(groups.pop())
        return groups

    def _to_chunk(
        self, idxs: list[int], sents: list[_Sentence], sims: list[float], document: Document
    ) -> Chunk:
        # Text is rebuilt from the group's sentences (paragraph breaks are not kept).
        text = " ".join(sents[i].text for i in idxs)
        pages = sorted({sents[i].page for i in idxs})
        inner = [sims[i] for i in idxs[:-1]]
        break_sim = sims[idxs[-1]] if idxs[-1] < len(sims) else None
        return Chunk(
            document_id=document.id,
            text=text,
            tokens=self.tok.count(text),
            page_num=pages[0],
            page_end=pages[-1],
            source=document.filename,
            has_images=any(sents[i].has_images for i in idxs),
            metadata={
                "pages": pages,
                "sentence_count": len(idxs),
                "mean_internal_similarity": round(float(np.mean(inner)), 4) if inner else None,
                "boundary_similarity": round(break_sim, 4) if break_sim is not None else None,
                "similarity_threshold": self.threshold,
            },
        )
