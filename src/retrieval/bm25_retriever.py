"""Okapi BM25 sparse retrieval over chunk text *and* metadata."""

from __future__ import annotations

import math
import re
import threading
from collections import Counter, defaultdict

from src.core.errors import RetrievalError
from src.core.models import Chunk, ChunkResult
from src.vector_store.base import Filters, VectorStore, flatten_chunk, matches_filters

_WORD = re.compile(r"[a-z0-9]+")
_STOPWORDS = frozenset(
    "a an and are as at be but by for from has have he her his i if in into is it its of on or "
    "she that the their them they this to was were will with you your we our not no do does did "
    "than then there these those what which who whom how when where why can could should would".split()
)


def _stem(word: str) -> str:
    """Conservative plural stemming (keeps tokens identical between index and query)."""
    if len(word) > 4 and word.endswith("ies"):
        return word[:-3] + "y"
    if len(word) > 4 and word.endswith("es") and word[-3] in "sxz":
        return word[:-2]
    if len(word) > 3 and word.endswith("s") and not word.endswith("ss"):
        return word[:-1]
    return word


def tokenize(text: str) -> list[str]:
    return [_stem(w) for w in _WORD.findall(text.lower()) if w not in _STOPWORDS]


def bm25_text(chunk: Chunk) -> str:
    """Indexed text: content plus searchable metadata (source, section titles)."""
    meta = " ".join(filter(None, (chunk.source, chunk.section_title, chunk.subsection_title)))
    return f"{meta}\n{chunk.text}"


class BM25Index:
    """Inverted-index Okapi BM25.

    score(q, d) = sum_t IDF(t) * tf(t,d) * (k1 + 1) / (tf(t,d) + k1 * (1 - b + b * |d| / avgdl))
    IDF(t) = ln(1 + (N - n_t + 0.5) / (n_t + 0.5))
    """

    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        if k1 < 0 or not 0 <= b <= 1:
            raise RetrievalError("BM25 requires k1 >= 0 and 0 <= b <= 1")
        self.k1, self.b = k1, b
        self.n_docs = 0
        self.avgdl = 0.0
        self.doc_len: list[int] = []
        self.postings: dict[str, list[tuple[int, int]]] = defaultdict(list)

    def build(self, texts: list[str]) -> None:
        self.n_docs = len(texts)
        self.doc_len = []
        self.postings = defaultdict(list)
        for idx, text in enumerate(texts):
            tokens = tokenize(text)
            self.doc_len.append(len(tokens))
            for term, tf in Counter(tokens).items():
                self.postings[term].append((idx, tf))
        self.avgdl = sum(self.doc_len) / self.n_docs if self.n_docs else 0.0

    def idf(self, term: str) -> float:
        n_t = len(self.postings.get(term, ()))
        return math.log(1.0 + (self.n_docs - n_t + 0.5) / (n_t + 0.5))

    def score(self, query: str) -> dict[int, float]:
        scores: dict[int, float] = defaultdict(float)
        if not self.n_docs:
            return scores
        for term in set(tokenize(query)):
            idf = self.idf(term)
            for doc_idx, tf in self.postings.get(term, ()):
                norm = 1 - self.b + self.b * self.doc_len[doc_idx] / (self.avgdl or 1.0)
                scores[doc_idx] += idf * tf * (self.k1 + 1) / (tf + self.k1 * norm)
        return scores


class BM25Retriever:
    """BM25 over a vector store's chunks; the index rebuilds when the store version changes."""

    def __init__(self, store: VectorStore, k1: float = 1.5, b: float = 0.75) -> None:
        self.store = store
        self.k1, self.b = k1, b
        self._lock = threading.Lock()
        self._built_for: str | None = None
        self._index = BM25Index(k1, b)
        self._chunks: list[Chunk] = []
        self._flat: list[dict] = []

    def _ensure_index(self) -> None:
        version = self.store.version
        if version == self._built_for:
            return
        with self._lock:
            if version == self._built_for:
                return
            chunks = self.store.get_all()
            index = BM25Index(self.k1, self.b)
            index.build([bm25_text(c) for c in chunks])
            self._chunks, self._index = chunks, index
            self._flat = [flatten_chunk(c) for c in chunks]
            self._built_for = version

    def retrieve(
        self, query: str, top_k: int = 10, filters: Filters | None = None
    ) -> list[ChunkResult]:
        self._ensure_index()
        scored = self._index.score(query)
        ranked = sorted(scored.items(), key=lambda kv: (-kv[1], kv[0]))
        out: list[ChunkResult] = []
        for idx, score in ranked:
            if not matches_filters(self._flat[idx], filters):
                continue
            out.append(ChunkResult(
                chunk=self._chunks[idx],
                score=float(score),
                distance=0.0,
                sparse_score=float(score),
                retrieval_methods=["bm25"],
            ))
            if len(out) == top_k:
                break
        return out

    @property
    def size(self) -> int:
        self._ensure_index()
        return self._index.n_docs
