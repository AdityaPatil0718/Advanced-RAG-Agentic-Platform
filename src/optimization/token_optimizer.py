from __future__ import annotations

from src.chunking.base import split_sentences
from src.core.interfaces import TokenOptimizer as TokenOptimizerBase
from src.core.models import ChunkResult
from src.core.tokenizer import get_tokenizer

HEADER_OVERHEAD = 16  # tokens reserved per chunk for "[n] source, Page x" framing
MIN_USEFUL_TOKENS = 60


class TokenOptimizer(TokenOptimizerBase):
    """Token-budgeted context packing.

    Chunks are taken in rank order. A chunk that does not fit is truncated at a
    sentence boundary when enough budget remains, otherwise skipped (smaller
    later chunks may still fit). Inputs are never mutated and every packed
    chunk keeps its source/page/citation fields.
    """

    def __init__(self, max_tokens: int = 8000, safety_margin: float = 0.15) -> None:
        self.max_tokens = max_tokens
        self.safety_margin = safety_margin
        self.tok = get_tokenizer()

    def count_tokens(self, text: str) -> int:
        return self.tok.count(text)

    def optimize_context(
        self, chunks: list[ChunkResult], max_tokens: int | None = None
    ) -> tuple[list[ChunkResult], int]:
        budget = int((max_tokens or self.max_tokens) * (1 - self.safety_margin))
        selected: list[ChunkResult] = []
        used = 0
        for cr in chunks:
            tokens = self.count_tokens(cr.chunk.text) + HEADER_OVERHEAD
            if used + tokens <= budget:
                selected.append(cr)
                used += tokens
                continue
            remaining = budget - used - HEADER_OVERHEAD
            if remaining >= MIN_USEFUL_TOKENS:
                trimmed = self._truncate(cr, remaining)
                if trimmed is not None:
                    selected.append(trimmed)
                    used += trimmed.chunk.tokens + HEADER_OVERHEAD
        return selected, used

    def _truncate(self, cr: ChunkResult, limit: int) -> ChunkResult | None:
        kept: list[str] = []
        for sent in split_sentences(cr.chunk.text):
            if self.count_tokens(" ".join(kept + [sent])) > limit:
                break
            kept.append(sent)
        text = " ".join(kept)
        if not text:  # a single huge sentence: cut by tokens
            toks = self.tok.encode(cr.chunk.text)[:limit]
            text = self.tok.decode(toks).strip()
        if not text:
            return None
        out = cr.model_copy(deep=True)
        out.chunk.text = text
        out.chunk.tokens = self.count_tokens(text)
        out.chunk.metadata["truncated"] = True
        return out

    def estimate_cost(self, tokens: int, model: str = "gemini-1.5-flash") -> float:
        rates = {
            "gemini-1.5-flash": {"input": 0.075 / 1_000_000},
            "gemini-1.5-pro": {"input": 1.25 / 1_000_000},
        }
        return tokens * rates.get(model, rates["gemini-1.5-flash"])["input"]
