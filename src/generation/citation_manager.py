"""Citation numbering, validation and reference lists.

Citation ids are assigned once, after retrieval/compression, from the final
evidence list; each id maps to the chunk ids (or URL) it came from, so every
citation in an answer can be traced back to a real retrieved source.
"""

from __future__ import annotations

import re

from pydantic import BaseModel, Field

from src.core.models import ChunkResult, Citation, SourceType, WebResult

_CITE = re.compile(r"\[(\d+(?:\s*[,;]\s*\d+)*)\]")


class CitationValidation(BaseModel):
    cited_ids: list[int] = Field(default_factory=list)
    invalid_ids: list[int] = Field(default_factory=list)  # cited but not a real source
    uncited_ids: list[int] = Field(default_factory=list)  # provided but never cited


class CitationManager:
    def build(self, chunks: list[ChunkResult], web: list[WebResult] | None = None) -> list[Citation]:
        citations: list[Citation] = []
        n = 0
        for cr in chunks:
            n += 1
            c = cr.chunk
            pages = sorted(set(cr.pages)) or [c.page_num]
            page = f"{pages[0]}-{pages[-1]}" if len(pages) > 1 else str(pages[0])
            label = f"{c.source}, Page {page}" if page != "0" else c.source
            citations.append(Citation(
                id=n, source_type=SourceType.PDF, label=label, source=c.source, page=page,
                chunk_ids=cr.source_chunk_ids or [c.id], text=c.text,
            ))
        for w in web or []:
            n += 1
            citations.append(Citation(
                id=n, source_type=SourceType.WEB, label=w.url, source=w.title, url=w.url,
                text=f"{w.title}\n{w.snippet}",
            ))
        return citations

    @staticmethod
    def sources_block(citations: list[Citation]) -> str:
        parts = []
        for c in citations:
            if c.source_type == SourceType.PDF:
                parts.append(f"[{c.id}] (PDF) {c.label}\n{c.text}")
            else:
                parts.append(f"[{c.id}] (WEB) {c.source} - {c.url}\n{c.text}")
        return "\n\n---\n\n".join(parts)

    @staticmethod
    def parse_ids(answer: str) -> list[int]:
        ids: list[int] = []
        for m in _CITE.finditer(answer):
            ids.extend(int(x) for x in re.split(r"[,;]", m.group(1)))
        return list(dict.fromkeys(ids))

    def validate(self, answer: str, citations: list[Citation]) -> CitationValidation:
        valid = {c.id for c in citations}
        cited = self.parse_ids(answer)
        return CitationValidation(
            cited_ids=[i for i in cited if i in valid],
            invalid_ids=[i for i in cited if i not in valid],
            uncited_ids=sorted(valid - set(cited)),
        )

    def strip_invalid(self, answer: str, citations: list[Citation]) -> tuple[str, list[int]]:
        """Remove citation markers that do not map to a real source."""
        valid = {c.id for c in citations}
        removed: list[int] = []

        def fix(m: re.Match) -> str:
            ids = [int(x) for x in re.split(r"[,;]", m.group(1))]
            good = [i for i in ids if i in valid]
            removed.extend(i for i in ids if i not in valid)
            return "".join(f"[{i}]" for i in good)

        cleaned = _CITE.sub(fix, answer)
        if removed:
            cleaned = re.sub(r"[ \t]+([.,;:!?])", r"\1", cleaned)
        return cleaned, list(dict.fromkeys(removed))

    @staticmethod
    def reference_list(citations: list[Citation], only: list[int] | None = None) -> str:
        rows = [c for c in citations if only is None or c.id in only]
        return "\n".join(f"[{c.id}] {c.label}" for c in rows)
