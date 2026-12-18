"""Query preprocessing and conversation-aware rewriting."""

from __future__ import annotations

import re

from src.core.errors import RetrievalError
from src.core.interfaces import LLMClient

_CTRL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")

REWRITE_PROMPT = (
    "Given the conversation so far and a follow-up question, rewrite the follow-up as a single "
    "standalone search query that needs no conversation context. Resolve pronouns and references. "
    "Do not answer it. If it is already standalone, return it unchanged. Return only the query.\n\n"
    "Conversation:\n{history}\n\nFollow-up: {question}\n\nStandalone query:"
)


def preprocess_query(query: str, max_chars: int = 4000) -> str:
    cleaned = " ".join(_CTRL.sub(" ", query).split())
    if not cleaned:
        raise RetrievalError("Query is empty")
    if len(cleaned) > max_chars:
        raise RetrievalError(f"Query exceeds {max_chars} characters")
    return cleaned


class ConversationQueryRewriter:
    def __init__(self, llm: LLMClient) -> None:
        self.llm = llm

    async def rewrite(self, question: str, history: str) -> str:
        if not history.strip():
            return question
        out = await self.llm.generate(
            REWRITE_PROMPT.format(history=history, question=question),
            temperature=0.0, purpose="rewrite",
        )
        out = out.strip().strip('"')
        return out or question
