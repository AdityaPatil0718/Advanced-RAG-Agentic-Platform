from __future__ import annotations

import tiktoken

from src.core.interfaces import TokenOptimizer
from src.core.models import ChunkResult


class TokenOptimizer(TokenOptimizer):
    """Manages token budget: packs most relevant chunks while respecting max_tokens."""

    def __init__(self, max_tokens: int = 8000, safety_margin: float = 0.15):
        self.max_tokens = max_tokens
        self.safety_margin = safety_margin
        self.encoder = tiktoken.get_encoding("cl100k_base")

    def count_tokens(self, text: str) -> int:
        return len(self.encoder.encode(text))

    def optimize_context(
        self, chunks: list[ChunkResult], max_tokens: int | None = None
    ) -> tuple[list[ChunkResult], int]:
        budget = max_tokens or self.max_tokens
        budget = int(budget * (1 - self.safety_margin))

        selected: list[ChunkResult] = []
        total_tokens = 0

        for cr in chunks:
            tokens = self.count_tokens(cr.chunk.text)
            if total_tokens + tokens <= budget:
                selected.append(cr)
                total_tokens += tokens
            else:
                remaining = budget - total_tokens
                if remaining > 50:
                    truncated = self.encoder.decode(
                        self.encoder.encode(cr.chunk.text)[:remaining]
                    )
                    cr.chunk.text = truncated
                    cr.chunk.tokens = remaining
                    selected.append(cr)
                    total_tokens += remaining
                break

        return selected, total_tokens

    def estimate_cost(self, tokens: int, model: str = "gemini-1.5-flash") -> float:
        rates = {
            "gemini-1.5-flash": {"input": 0.075 / 1_000_000, "output": 0.30 / 1_000_000},
            "gemini-1.5-pro": {"input": 1.25 / 1_000_000, "output": 5.00 / 1_000_000},
        }
        rate = rates.get(model, rates["gemini-1.5-flash"])
        return tokens * rate["input"]
