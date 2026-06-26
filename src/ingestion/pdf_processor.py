from __future__ import annotations

import io
from pathlib import Path
from typing import Any

import fitz
from PIL import Image

from src.core.errors import IngestionError


class PDFProcessor:
    SUPPORTED_EXTENSIONS = {".pdf"}

    async def extract_pages(self, path: str) -> list[dict[str, Any]]:
        try:
            doc = fitz.open(path)
        except Exception as e:
            raise IngestionError(f"Failed to open PDF: {path}", details={"error": str(e)})

        pages = []
        for page_num, page in enumerate(doc, 1):
            text = page.get_text()
            tables = self._extract_tables_from_page(page)
            pages.append({
                "page_num": page_num,
                "text": text,
                "tables": tables,
                "source": Path(path).name,
            })
        doc.close()
        return pages

    async def extract_images(self, path: str) -> list[dict[str, Any]]:
        try:
            doc = fitz.open(path)
        except Exception as e:
            raise IngestionError(f"Failed to open PDF: {path}", details={"error": str(e)})

        images = []
        for page_num, page in enumerate(doc, 1):
            for img in page.get_images(full=True):
                xref = img[0]
                base = doc.extract_image(xref)
                if base is None:
                    continue
                pil = Image.open(io.BytesIO(base["image"]))
                images.append({
                    "page_num": page_num,
                    "image": pil,
                    "ext": base["ext"],
                    "source": Path(path).name,
                })
        doc.close()
        return images

    async def extract_tables(self, path: str) -> list[dict[str, Any]]:
        pages = await self.extract_pages(path)
        tables = []
        for page in pages:
            tables.extend(page.get("tables", []))
        return tables

    def _extract_tables_from_page(self, page) -> list[dict[str, Any]]:
        tables = []
        try:
            tabs = page.find_tables()
            for t in tabs:
                tables.append({
                    "page_num": page.number + 1,
                    "data": t.extract(),
                })
        except Exception:
            pass
        return tables
