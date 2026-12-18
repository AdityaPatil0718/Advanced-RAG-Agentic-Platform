"""HyDE - Hypothetical Document Embeddings.

The LLM writes a *hypothetical* answer passage; only its embedding is used to
find real documents. The passage itself is never evidence: it is returned for
inspection only and is never placed in the generation context or citations.
"""

from __future__ import annotations

from src.core.errors import GenerationError
from src.core.interfaces import LLMClient

HYDE_PROMPT = (
    "Write a short passage (3-5 sentences) in the style of a technical document that would "
    "directly answer the question below. The passage may contain inaccuracies: it is only used "
    "to find similar real documents and will never be shown as fact.\n\n"
    "Question: {question}\n\nPassage:"
)


class HyDEGenerator:
    def __init__(self, llm: LLMClient) -> None:
        self.llm = llm

    async def generate(self, question: str) -> str:
        text = await self.llm.generate(
            HYDE_PROMPT.format(question=question), temperature=0.3, purpose="hyde"
        )
        text = text.strip()
        if not text:
            raise GenerationError("HyDE produced an empty passage")
        return text
