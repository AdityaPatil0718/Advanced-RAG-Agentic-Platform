from __future__ import annotations

from src.core.errors import GenerationError
from src.core.interfaces import LLMClient

PROMPT = """Update the running summary of a conversation between a user and a document assistant.
Merge the PREVIOUS SUMMARY with the NEW TURNS into one summary (max ~250 words) that preserves:
- the user's goals and intent
- important entities (people, documents, products, numbers, dates)
- decisions made and conclusions reached
- technical terminology exactly as used
- open questions. Do not add information that is not in the text.

PREVIOUS SUMMARY:
{previous}

NEW TURNS:
{turns}

UPDATED SUMMARY:"""


class MemorySummarizer:
    def __init__(self, llm: LLMClient) -> None:
        self.llm = llm

    async def summarize(self, previous_summary: str, turns_text: str) -> str:
        out = await self.llm.generate(
            PROMPT.format(previous=previous_summary or "(none)", turns=turns_text),
            temperature=0.1, purpose="memory_summary",
        )
        if not out.strip():
            raise GenerationError("Summarizer returned an empty summary")
        return out.strip()
