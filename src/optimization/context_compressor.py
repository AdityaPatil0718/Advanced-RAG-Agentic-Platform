"""Context compression: redundancy removal, adjacent-chunk merging, relevant-sentence
extraction. Citation data (source, pages, chunk ids) is always carried forward."""

from __future__ import annotations

import re

from pydantic import BaseModel

from src.chunking.base import split_sentences
from src.core.models import ChunkResult
from src.core.tokenizer import get_tokenizer
from src.retrieval.bm25_retriever import tokenize


class CompressionReport(BaseModel):
    input_chunks: int = 0
    redundant_removed: int = 0
    merged: int = 0
    sentences_dropped: int = 0
    output_chunks: int = 0
    output_tokens: int = 0


def _shingles(text: str, n: int = 3) -> set[tuple[str, ...]]:
    words = re.findall(r"\w+", text.lower())
    return {tuple(words[i : i + n]) for i in range(max(0, len(words) - n + 1))} or {tuple(words)}


def _jaccard(a: set, b: set) -> float:
    return len(a & b) / len(a | b) if a and b else 0.0


def _ids(cr: ChunkResult) -> list[str]:
    return cr.source_chunk_ids or [cr.chunk.id]


def _pages(cr: ChunkResult) -> list[int]:
    if cr.pages:
        return cr.pages
    c = cr.chunk
    return list(c.metadata.get("pages") or range(c.page_num, (c.page_end or c.page_num) + 1))


class ContextCompressor:
    def __init__(self) -> None:
        self.tok = get_tokenizer()

    def compress(
        self,
        query: str,
        chunks: list[ChunkResult],
        *,
        remove_redundant: bool = True,
        merge_adjacent: bool = True,
        extract_sentences: bool = False,
        redundancy_threshold: float = 0.9,
    ) -> tuple[list[ChunkResult], CompressionReport]:
        report = CompressionReport(input_chunks=len(chunks))
        work = [c.model_copy(deep=True) for c in chunks]
        for c in work:
            c.source_chunk_ids = _ids(c)
            c.pages = _pages(c)
        if remove_redundant:
            work, report.redundant_removed = self._dedupe(work, redundancy_threshold)
        if merge_adjacent:
            work, report.merged = self._merge(work)
        if extract_sentences:
            work, report.sentences_dropped = self._extract(query, work)
        report.output_chunks = len(work)
        report.output_tokens = sum(self.tok.count(c.chunk.text) for c in work)
        return work, report

    # -- redundancy ---------------------------------------------------------
    def _dedupe(self, chunks: list[ChunkResult], threshold: float) -> tuple[list[ChunkResult], int]:
        kept: list[ChunkResult] = []
        sigs: list[set] = []
        removed = 0
        for c in chunks:  # rank order: the better-ranked duplicate wins
            sig = _shingles(c.chunk.text)
            dup = next((i for i, s in enumerate(sigs) if _jaccard(sig, s) >= threshold), None)
            if dup is None:
                kept.append(c)
                sigs.append(sig)
                continue
            removed += 1
            winner = kept[dup]  # keep the dropped chunk's provenance
            winner.source_chunk_ids = list(dict.fromkeys(winner.source_chunk_ids + c.source_chunk_ids))
            if c.chunk.source == winner.chunk.source:
                winner.pages = sorted(set(winner.pages) | set(c.pages))
            else:
                winner.chunk.metadata.setdefault("also_found_in", []).append(
                    {"source": c.chunk.source, "pages": c.pages, "chunk_id": c.chunk.id}
                )
        return kept, removed

    # -- adjacency ----------------------------------------------------------
    def _merge(self, chunks: list[ChunkResult]) -> tuple[list[ChunkResult], int]:
        by_doc: dict[str, list[int]] = {}
        for i, c in enumerate(chunks):
            by_doc.setdefault(c.chunk.document_id, []).append(i)
        absorbed: set[int] = set()
        groups: list[list[int]] = []
        for idxs in by_doc.values():
            idxs = sorted(idxs, key=lambda i: chunks[i].chunk.chunk_index)
            run = [idxs[0]]
            for i in idxs[1:]:
                prev = chunks[run[-1]].chunk
                same = prev.strategy == chunks[i].chunk.strategy
                if same and chunks[i].chunk.chunk_index == prev.chunk_index + 1:
                    run.append(i)
                else:
                    groups.append(run)
                    run = [i]
            groups.append(run)
        merged_count = 0
        result: dict[int, ChunkResult] = {}
        for g in groups:
            lead = min(g)  # position of the best-ranked member
            if len(g) == 1:
                result[lead] = chunks[g[0]]
                continue
            parts = [chunks[i] for i in g]  # already in document order
            base = parts[0].model_copy(deep=True)
            text = parts[0].chunk.text
            for p in parts[1:]:
                text = self._join_overlap(text, p.chunk.text)
            base.chunk.text = text
            base.chunk.tokens = self.tok.count(text)
            base.chunk.page_num = min(p.chunk.page_num for p in parts)
            base.chunk.page_end = max(p.chunk.page_end or p.chunk.page_num for p in parts)
            base.score = max(p.score for p in parts)
            rr = [p.rerank_score for p in parts if p.rerank_score is not None]
            base.rerank_score = max(rr) if rr else None
            base.relevance_score = base.rerank_score or 0.0
            base.reranked = bool(rr)
            base.source_chunk_ids = list(dict.fromkeys(i for p in parts for i in p.source_chunk_ids))
            base.pages = sorted({pg for p in parts for pg in p.pages})
            base.chunk.metadata["pages"] = base.pages
            base.chunk.metadata["merged_from"] = base.source_chunk_ids
            result[lead] = base
            absorbed.update(g)
            merged_count += len(g) - 1
        return [result[k] for k in sorted(result)], merged_count

    @staticmethod
    def _join_overlap(a: str, b: str) -> str:
        """Join two consecutive chunks, dropping text duplicated by chunk overlap."""
        aw, bw = a.split(), b.split()
        for n in range(min(len(aw), len(bw), 200), 4, -1):
            if aw[-n:] == bw[:n]:
                return " ".join(aw + bw[n:]) if "\n" not in a + b else a + "\n" + " ".join(bw[n:])
        return f"{a}\n\n{b}"

    # -- sentence extraction ------------------------------------------------
    def _extract(self, query: str, chunks: list[ChunkResult]) -> tuple[list[ChunkResult], int]:
        q_terms = set(tokenize(query))
        dropped = 0
        out = []
        for c in chunks:
            sents = split_sentences(c.chunk.text)
            if len(sents) <= 3 or not q_terms:
                out.append(c)
                continue
            hit = [bool(q_terms & set(tokenize(s))) for s in sents]
            if not any(hit):
                out.append(c)  # no lexical signal: keep everything rather than lose evidence
                continue
            keep = set()
            for i, h in enumerate(hit):
                if h:
                    keep.update({max(0, i - 1), i, min(len(sents) - 1, i + 1)})
            if len(keep) == len(sents):
                out.append(c)
                continue
            c.chunk.text = " ".join(s for i, s in enumerate(sents) if i in keep)
            c.chunk.tokens = self.tok.count(c.chunk.text)
            c.chunk.metadata["sentences_kept"] = f"{len(keep)}/{len(sents)}"
            dropped += len(sents) - len(keep)
            out.append(c)
        return out, dropped
