from __future__ import annotations

import json
import re

from src.core.errors import GenerationError
from src.core.interfaces import LLMClient

EXPAND_PROMPT = (
    "Generate {n} alternative phrasings of the question below to improve document retrieval "
    "(synonyms, different angle, more specific wording). Keep the original meaning.\n"
    'Return ONLY a JSON array of {n} strings.\n\nQuestion: {question}'
)


def _parse_list(raw: str) -> list[str]:
    raw = raw.strip()
    raw = re.sub(r"^```(?:json)?|```$", "", raw, flags=re.M).strip()
    try:
        data = json.loads(raw)
        if isinstance(data, dict):
            data = next((v for v in data.values() if isinstance(v, list)), [])
        return [str(x).strip() for x in data if str(x).strip()]
    except json.JSONDecodeError:
        lines = [re.sub(r"^\s*(?:\d+[.)]|[-*])\s*", "", ln).strip() for ln in raw.splitlines()]
        return [ln for ln in lines if ln]


class MultiQueryExpansion:
    """Generates alternative query formulations. The original query is always kept
    (and always first) so answer generation can use it unchanged."""

    def __init__(self, llm: LLMClient) -> None:
        self.llm = llm

    async def expand(self, query: str, num_queries: int = 3) -> list[str]:
        raw = await self.llm.generate(
            EXPAND_PROMPT.format(n=num_queries, question=query),
            temperature=0.5, json_mode=True, purpose="multi_query",
        )
        variants = _parse_list(raw)
        if not variants:
            raise GenerationError("Multi-query expansion returned no usable variants")
        out = [query]
        seen = {query.casefold()}
        for v in variants:
            if v.casefold() not in seen:
                seen.add(v.casefold())
                out.append(v)
            if len(out) == num_queries + 1:
                break
        return out
