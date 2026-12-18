from __future__ import annotations

import asyncio
import io
from pathlib import Path
from typing import Any

import pymupdf
from PIL import Image

from src.core.errors import IngestionError
from src.monitoring.logger import logger


def _overlaps(bbox: tuple, region: tuple, min_ratio: float = 0.5) -> bool:
    """True if ``bbox`` lies mostly (>= min_ratio of its area) inside ``region``."""
    x0, y0, x1, y1 = bbox
    rx0, ry0, rx1, ry1 = region
    ix = max(0.0, min(x1, rx1) - max(x0, rx0))
    iy = max(0.0, min(y1, ry1) - max(y0, ry0))
    area = max((x1 - x0) * (y1 - y0), 1e-6)
    return (ix * iy) / area >= min_ratio


class PDFProcessor:
    SUPPORTED_EXTENSIONS = {".pdf"}

    async def extract_pages(self, path: str) -> list[dict[str, Any]]:
        return await asyncio.to_thread(self._extract_pages_sync, path)

    def _extract_pages_sync(self, path: str) -> list[dict[str, Any]]:
        try:
            doc = pymupdf.open(path)
        except Exception as e:
            raise IngestionError(f"Failed to open PDF: {path}", details={"error": str(e)}) from e

        pages: list[dict[str, Any]] = []
        try:
            for page_num in range(1, doc.page_count + 1):
                page = doc[page_num - 1]
                tables = self._extract_tables_from_page(page)
                pages.append({
                    "page_num": page_num,
                    "text": page.get_text(),
                    "blocks": self._extract_blocks(page, [t["bbox"] for t in tables if t.get("bbox")]),
                    "tables": tables,
                    "source": Path(path).name,
                })
        finally:
            doc.close()
        return pages

    def _extract_blocks(self, page: Any, table_bboxes: list[tuple]) -> list[dict[str, Any]]:
        """Layout-aware text blocks with font size / weight for structure detection."""
        blocks: list[dict[str, Any]] = []
        try:
            raw = page.get_text("dict")["blocks"]
        except Exception as exc:
            logger.warning("Layout extraction failed", page=page.number + 1, error=str(exc)[:100])
            return blocks

        for b in raw:
            if b.get("type") != 0:
                continue
            # Split a PyMuPDF block into runs of uniform style so a heading that
            # shares a block with its paragraph is still detected as a heading.
            run: list[dict[str, Any]] = []
            for line in b.get("lines", []):
                info = self._line_info(line)
                if info is None:
                    continue
                if run and (abs(info["size"] - run[-1]["size"]) > 0.5 or info["bold"] != run[-1]["bold"]):
                    blocks.append(self._run_to_block(run, table_bboxes))
                    run = []
                run.append(info)
            if run:
                blocks.append(self._run_to_block(run, table_bboxes))
        return blocks

    @staticmethod
    def _line_info(line: dict[str, Any]) -> dict[str, Any] | None:
        parts: list[str] = []
        sized: list[tuple[float, int]] = []
        bold_chars = total = 0
        for span in line.get("spans", []):
            text = span.get("text", "")
            n = len(text.strip())
            parts.append(text)
            if not n:
                continue
            total += n
            sized.append((float(span.get("size", 0.0)), n))
            if span.get("flags", 0) & 16 or "bold" in str(span.get("font", "")).lower():
                bold_chars += n
        text = "".join(parts).strip()
        if not text or total == 0:
            return None
        return {
            "text": text,
            "size": sum(sz * n for sz, n in sized) / total,
            "bold": bold_chars / total >= 0.6,
            "bbox": tuple(line["bbox"]),
        }

    @staticmethod
    def _run_to_block(run: list[dict[str, Any]], table_bboxes: list[tuple]) -> dict[str, Any]:
        bbox = (
            min(r["bbox"][0] for r in run), min(r["bbox"][1] for r in run),
            max(r["bbox"][2] for r in run), max(r["bbox"][3] for r in run),
        )
        lines = [r["text"] for r in run]
        return {
            "type": "text",
            "text": "\n".join(lines),
            "lines": lines,
            "bbox": bbox,
            "font_size": round(sum(r["size"] for r in run) / len(run), 2),
            "bold": all(r["bold"] for r in run),
            "in_table": any(_overlaps(bbox, tb) for tb in table_bboxes),
        }

    async def extract_images(self, path: str) -> list[dict[str, Any]]:
        return await asyncio.to_thread(self._extract_images_sync, path)

    def _extract_images_sync(self, path: str) -> list[dict[str, Any]]:
        try:
            doc = pymupdf.open(path)
        except Exception as e:
            raise IngestionError(f"Failed to open PDF: {path}", details={"error": str(e)}) from e

        images: list[dict[str, Any]] = []
        try:
            for page_num in range(1, doc.page_count + 1):
                page = doc[page_num - 1]
                for img in page.get_images(full=True):
                    base = doc.extract_image(img[0])
                    if base is None:
                        continue
                    images.append({
                        "page_num": page_num,
                        "image": Image.open(io.BytesIO(base["image"])),
                        "ext": base["ext"],
                        "source": Path(path).name,
                    })
        finally:
            doc.close()
        return images

    async def extract_tables(self, path: str) -> list[dict[str, Any]]:
        pages = await self.extract_pages(path)
        tables: list[dict[str, Any]] = []
        for page in pages:
            tables.extend(page.get("tables", []))
        return tables

    def _extract_tables_from_page(self, page: Any) -> list[dict[str, Any]]:
        tables: list[dict[str, Any]] = []
        try:
            for t in page.find_tables():
                data = [[(c or "").strip() for c in row] for row in t.extract()]
                if any(any(cell for cell in row) for row in data):
                    tables.append({
                        "page_num": page.number + 1,
                        "bbox": tuple(t.bbox),
                        "data": data,
                    })
        except Exception as exc:  # table detection is best-effort; never fatal
            logger.warning("Table detection failed", page=page.number + 1, error=str(exc)[:100])
        return tables
