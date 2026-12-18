"""Document-structure-aware chunking.

Pipeline: pages -> typed blocks (title / heading / paragraph / list / table)
-> section tree -> chunks that never cross a section boundary unless small
sibling sections are merged. PDFs use PyMuPDF layout (font size, weight, table
regions). When no heading hierarchy can be found the chunker degrades to
paragraph/list/table-aware packing and records ``structure_fallback`` in the
chunk metadata.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from src.chunking.base import document_pages, finalize_chunks, split_sentences
from src.core.errors import ChunkingError
from src.core.interfaces import Chunker
from src.core.models import Chunk, Document
from src.core.tokenizer import get_tokenizer

_BULLET = re.compile(r"^\s*(?:[-*•◦▪‣·●○–—]|\(?\d{1,3}[.)]|\(?[a-zA-Z][.)]|\(?[ivxIVX]{1,5}[.)])\s+\S")
_MD_HEADING = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")
_NUMBERED_HEADING = re.compile(r"^(\d{1,2}(?:\.\d{1,2}){0,4})[.)]?\s+([A-Z][^\n]{1,100})$")
_KEYWORD_HEADING = re.compile(r"^(chapter|section|part|appendix|abstract|introduction|conclusion|references)\b", re.I)


@dataclass
class Block:
    kind: str  # title | heading | paragraph | list | table
    text: str
    page: int
    level: int = 0  # heading level (1 = top)
    font_size: float = 0.0
    items: list[str] = field(default_factory=list)  # list items / table rows
    bold: bool = False


@dataclass
class Section:
    id: str
    title: str
    level: int
    parent_id: str
    path: list[str]
    blocks: list[Block] = field(default_factory=list)


@dataclass
class Unit:
    """An atomic piece of chunk content with its provenance."""

    text: str
    tokens: int
    page: int
    kind: str


def _table_to_markdown(rows: list[list[str]]) -> list[str]:
    cleaned = [[(c or "").replace("\n", " ").strip() for c in r] for r in rows if any(c for c in r)]
    if not cleaned:
        return []
    width = max(len(r) for r in cleaned)
    out = []
    for i, r in enumerate(cleaned):
        padded = r + [""] * (width - len(r))
        out.append("| " + " | ".join(padded) + " |")
        if i == 0:
            out.append("|" + "|".join([" --- "] * width) + "|")
    return out


class StructureAwareChunker(Chunker):
    name = "structure_aware"

    def __init__(
        self,
        max_chunk_tokens: int = 512,
        min_chunk_tokens: int = 64,
        heading_font_ratio: float = 1.15,
    ) -> None:
        if max_chunk_tokens <= 0 or min_chunk_tokens < 0 or min_chunk_tokens > max_chunk_tokens:
            raise ChunkingError("Require 0 <= min_chunk_tokens <= max_chunk_tokens and max > 0")
        self.max_tokens = max_chunk_tokens
        self.min_tokens = min_chunk_tokens
        self.ratio = heading_font_ratio
        self.tok = get_tokenizer()

    # ------------------------------------------------------------------ public
    def chunk(self, document: Document) -> list[Chunk]:
        pages = document_pages(document)
        blocks = self._build_blocks(pages)
        blocks, fallback = self._detect_headings(blocks)
        doc_title = next((b.text for b in blocks if b.kind == "title"), Path(document.filename).stem)
        sections = self._build_sections(blocks, document, doc_title)

        raw: list[Chunk] = []
        image_pages = {int(p["page_num"]) for p in pages if p.get("has_images")}
        for sec in sections:
            raw.extend(self._section_chunks(sec, document, doc_title, fallback, image_pages))
        merged = self._merge_small(raw)
        return finalize_chunks(merged, document, self.name)

    # ---------------------------------------------------------- block building
    def _build_blocks(self, pages: list[dict[str, Any]]) -> list[Block]:
        out: list[Block] = []
        for page in pages:
            pno = int(page["page_num"])
            if page.get("blocks"):
                out.extend(self._blocks_from_layout(page, pno))
            else:
                out.extend(self._blocks_from_text(page.get("text") or "", pno))
        return out

    def _blocks_from_layout(self, page: dict[str, Any], pno: int) -> list[Block]:
        tables = list(page.get("tables") or [])
        emitted: set[int] = set()
        blocks: list[Block] = []

        def table_for(bbox: tuple) -> int | None:
            for idx, t in enumerate(tables):
                tb = t.get("bbox")
                if tb and self._inside(bbox, tb):
                    return idx
            return None

        for b in page["blocks"]:
            if b.get("in_table"):
                idx = table_for(tuple(b["bbox"]))
                if idx is not None and idx not in emitted:
                    emitted.add(idx)
                    blocks.append(self._table_block(tables[idx], pno))
                continue  # table text is represented by the table block
            lines = b.get("lines") or b["text"].split("\n")
            if self._is_list(lines):
                blocks.append(Block("list", b["text"], pno, items=self._list_items(lines), font_size=b["font_size"]))
            else:
                blocks.append(Block(
                    "paragraph", self._join_lines(lines), pno,
                    font_size=float(b["font_size"]), bold=bool(b.get("bold")),
                ))
        for idx, t in enumerate(tables):
            if idx not in emitted:
                blocks.append(self._table_block(t, pno))
        return [b for b in blocks if b.text.strip()]

    @staticmethod
    def _inside(bbox: tuple, region: tuple, ratio: float = 0.5) -> bool:
        x0, y0, x1, y1 = bbox
        rx0, ry0, rx1, ry1 = region
        ix = max(0.0, min(x1, rx1) - max(x0, rx0))
        iy = max(0.0, min(y1, ry1) - max(y0, ry0))
        return (ix * iy) / max((x1 - x0) * (y1 - y0), 1e-6) >= ratio

    def _table_block(self, table: dict[str, Any], pno: int) -> Block:
        rows = _table_to_markdown(table.get("data") or [])
        return Block("table", "\n".join(rows), pno, items=rows)

    def _blocks_from_text(self, text: str, pno: int) -> list[Block]:
        blocks: list[Block] = []
        for para in re.split(r"\n\s*\n", text):
            para = para.strip()
            if not para:
                continue
            lines = [ln for ln in para.split("\n") if ln.strip()]
            md = _MD_HEADING.match(lines[0]) if len(lines) == 1 else None
            if md:
                blocks.append(Block("heading", md.group(2).strip(), pno, level=len(md.group(1))))
            elif lines and all(ln.lstrip().startswith("|") for ln in lines):
                blocks.append(Block("table", "\n".join(lines), pno, items=lines))
            elif self._is_list(lines):
                blocks.append(Block("list", para, pno, items=self._list_items(lines)))
            else:
                blocks.append(Block("paragraph", self._join_lines(lines), pno))
        return blocks

    @staticmethod
    def _is_list(lines: list[str]) -> bool:
        """>=2 item lines, or a single line starting with a real bullet glyph.

        A lone "1. Introduction" line is left as a paragraph so the heading
        pass can claim it.
        """
        matches = sum(1 for ln in lines if _BULLET.match(ln))
        if len(lines) == 1:
            return bool(re.match(r"^\s*[-*•◦▪‣·●○–—]\s+\S", lines[0]))
        return matches >= max(2, len(lines) / 2)

    @staticmethod
    def _join_lines(lines: list[str]) -> str:
        text = ""
        for ln in lines:
            ln = ln.strip()
            if text.endswith("-") and ln[:1].islower():
                text = text[:-1] + ln
            else:
                text = f"{text} {ln}".strip()
        return text

    @staticmethod
    def _list_items(lines: list[str]) -> list[str]:
        items: list[str] = []
        for ln in lines:
            if _BULLET.match(ln) or not items:
                items.append(ln.strip())
            else:  # wrapped continuation of the previous item
                items[-1] += " " + ln.strip()
        return items

    # --------------------------------------------------------- heading detection
    def _detect_headings(self, blocks: list[Block]) -> tuple[list[Block], str]:
        sized = [b for b in blocks if b.kind == "paragraph" and b.font_size > 0]
        if sized:
            weights: Counter[float] = Counter()
            for b in sized:
                weights[round(b.font_size * 2) / 2] += len(b.text)
            body = weights.most_common(1)[0][0]
            self._font_headings(blocks, body)
        found = any(b.kind in ("heading", "title") for b in blocks)
        fallback = ""
        if not found:
            self._pattern_headings(blocks)
            found = any(b.kind == "heading" for b in blocks)
            if found:
                fallback = "pattern_headings"
        if not found:
            fallback = "no_headings_detected"
        return blocks, fallback

    def _font_headings(self, blocks: list[Block], body: float) -> None:
        cand: list[Block] = []
        for b in blocks:
            if b.kind != "paragraph" or b.font_size <= 0:
                continue
            words = len(b.text.split())
            bold = b.bold
            larger = b.font_size >= body * self.ratio
            short = words <= 14 and b.text.count("\n") <= 2 and not b.text.rstrip().endswith((".", ",", ";"))
            if (larger and words <= 25) or (bold and short and b.font_size >= body * 0.98):
                cand.append(b)
        if not cand:
            return
        sizes = sorted({round(b.font_size * 2) / 2 for b in cand if b.font_size >= body * self.ratio}, reverse=True)
        for b in cand:
            size = round(b.font_size * 2) / 2
            b.kind = "heading"
            b.level = sizes.index(size) + 1 if size in sizes else len(sizes) + 1
        # Title: the unique largest heading on the first page that precedes other headings.
        if sizes:
            top = [b for b in cand if round(b.font_size * 2) / 2 == sizes[0]]
            first_page = min(b.page for b in blocks)
            if len(top) == 1 and top[0].page == first_page and len(sizes) > 1:
                top[0].kind, top[0].level = "title", 0
                for b in cand:
                    if b.kind == "heading":
                        b.level = max(1, b.level - 1)

    @staticmethod
    def _pattern_headings(blocks: list[Block]) -> None:
        for b in blocks:
            if b.kind != "paragraph" or len(b.text.split()) > 12 or b.text.rstrip().endswith((".", ",")):
                continue
            m = _NUMBERED_HEADING.match(b.text)
            if m:
                b.kind, b.level = "heading", m.group(1).count(".") + 1
            elif b.text.isupper() and len(b.text) > 3 or _KEYWORD_HEADING.match(b.text):
                b.kind, b.level = "heading", 1

    # ------------------------------------------------------------ section tree
    def _build_sections(self, blocks: list[Block], document: Document, doc_title: str) -> list[Section]:
        sections: list[Section] = []
        stack: list[Section] = []
        counter = 0

        def new_section(title: str, level: int, parent: Section | None) -> Section:
            nonlocal counter
            counter += 1
            path = (parent.path if parent else []) + [title]
            sec = Section(f"{document.id}-s{counter}", title, level, parent.id if parent else "", path)
            sections.append(sec)
            return sec

        root = new_section(doc_title, 0, None)
        stack.append(root)
        for b in blocks:
            if b.kind == "title":
                continue
            if b.kind == "heading":
                while len(stack) > 1 and stack[-1].level >= b.level:
                    stack.pop()
                parent = stack[-1] if stack[-1] is not root else None
                sec = new_section(b.text, b.level, parent)
                stack.append(sec)
            else:
                stack[-1].blocks.append(b)
        return [s for s in sections if s.blocks]

    # ---------------------------------------------------------- chunk building
    def _units(self, block: Block) -> list[Unit]:
        count = self.tok.count
        if count(block.text) <= self.max_tokens:
            return [Unit(block.text, count(block.text), block.page, block.kind)]
        if block.kind == "table":
            return self._split_table(block)
        if block.kind == "list":
            return self._split_items(block.items or block.text.split("\n"), block.page, "list", "\n")
        return self._split_paragraph(block.text, block.page)

    def _split_table(self, block: Block) -> list[Unit]:
        rows = block.items
        header = rows[:2] if len(rows) > 2 and set(rows[1].replace("|", "").strip()) <= {"-", " "} else rows[:1]
        body = rows[len(header):]
        units: list[Unit] = []
        cur: list[str] = []
        for row in body:
            candidate = "\n".join(header + cur + [row])
            if cur and self.tok.count(candidate) > self.max_tokens:
                units.append(self._mk("\n".join(header + cur), block.page, "table"))
                cur = []
            cur.append(row)
        if cur:
            units.append(self._mk("\n".join(header + cur), block.page, "table"))
        return units or [self._mk(block.text, block.page, "table")]

    def _split_items(self, items: list[str], page: int, kind: str, sep: str) -> list[Unit]:
        units: list[Unit] = []
        cur: list[str] = []
        for item in items:
            if self.tok.count(item) > self.max_tokens:
                if cur:
                    units.append(self._mk(sep.join(cur), page, kind))
                    cur = []
                units.extend(self._split_paragraph(item, page))
                continue
            if cur and self.tok.count(sep.join(cur + [item])) > self.max_tokens:
                units.append(self._mk(sep.join(cur), page, kind))
                cur = []
            cur.append(item)
        if cur:
            units.append(self._mk(sep.join(cur), page, kind))
        return units

    def _split_paragraph(self, text: str, page: int) -> list[Unit]:
        units: list[Unit] = []
        cur: list[str] = []
        for sent in split_sentences(text) or [text]:
            if self.tok.count(sent) > self.max_tokens:  # sentence longer than a chunk
                if cur:
                    units.append(self._mk(" ".join(cur), page, "paragraph"))
                    cur = []
                toks = self.tok.encode(sent)
                for i in range(0, len(toks), self.max_tokens):
                    units.append(self._mk(self.tok.decode(toks[i : i + self.max_tokens]), page, "paragraph"))
                continue
            if cur and self.tok.count(" ".join(cur + [sent])) > self.max_tokens:
                units.append(self._mk(" ".join(cur), page, "paragraph"))
                cur = []
            cur.append(sent)
        if cur:
            units.append(self._mk(" ".join(cur), page, "paragraph"))
        return units

    def _mk(self, text: str, page: int, kind: str) -> Unit:
        return Unit(text, self.tok.count(text), page, kind)

    def _section_chunks(
        self, sec: Section, document: Document, doc_title: str, fallback: str, image_pages: set[int]
    ) -> list[Chunk]:
        units: list[Unit] = []
        for b in sec.blocks:
            units.extend(self._units(b))

        groups: list[list[Unit]] = []
        cur: list[Unit] = []
        cur_tokens = 0
        for u in units:
            if cur and cur_tokens + u.tokens > self.max_tokens:
                groups.append(cur)
                cur, cur_tokens = [], 0
            cur.append(u)
            cur_tokens += u.tokens
        if cur:
            groups.append(cur)

        top = sec.path[0] if sec.level > 0 else ""
        sub = sec.path[-1] if sec.level > 0 and len(sec.path) > 1 else ""
        if sec.level == 0:  # content before the first heading
            top = sec.title
        chunks = []
        for g in groups:
            text = "\n\n".join(u.text for u in g)
            pages = sorted({u.page for u in g})
            chunks.append(Chunk(
                document_id=document.id,
                text=text,
                tokens=self.tok.count(text),
                page_num=pages[0],
                page_end=pages[-1],
                source=document.filename,
                has_images=bool(image_pages & set(pages)),
                section_title=top,
                subsection_title=sub,
                parent_section_id=sec.parent_id,
                metadata={
                    "pages": pages,
                    "section_id": sec.id,
                    "section_path": sec.path,
                    "doc_title": doc_title,
                    "block_types": sorted({u.kind for u in g}),
                    **({"structure_fallback": fallback} if fallback else {}),
                },
            ))
        return chunks

    def _merge_small(self, chunks: list[Chunk]) -> list[Chunk]:
        """Merge undersized chunks into a neighbour of the same parent section."""
        out: list[Chunk] = []
        for c in chunks:
            if out:
                prev = out[-1]
                same_family = (
                    prev.metadata["section_id"] == c.metadata["section_id"]
                    or (prev.parent_section_id and prev.parent_section_id == c.parent_section_id)
                    or prev.metadata["section_id"] == c.parent_section_id
                )
                small = prev.tokens < self.min_tokens or c.tokens < self.min_tokens
                if same_family and small and prev.tokens + c.tokens <= self.max_tokens:
                    prev.text = f"{prev.text}\n\n{c.text}"
                    prev.tokens = self.tok.count(prev.text)
                    prev.page_end = max(prev.page_end, c.page_end)
                    prev.has_images = prev.has_images or c.has_images
                    prev.metadata["pages"] = sorted(set(prev.metadata["pages"]) | set(c.metadata["pages"]))
                    prev.metadata["block_types"] = sorted(set(prev.metadata["block_types"]) | set(c.metadata["block_types"]))
                    prev.metadata.setdefault("merged_sections", []).append(c.metadata["section_id"])
                    continue
            out.append(c)
        return out
