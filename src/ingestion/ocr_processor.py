from __future__ import annotations

import io
from pathlib import Path
from typing import Any

import pymupdf
from PIL import Image

from src.config.settings import settings
from src.core.errors import IngestionError


class OCRProcessor:
    def __init__(self):
        self._model = None

    @property
    def model(self):
        if self._model is None:
            import google.generativeai as genai
            self._model = genai.GenerativeModel(settings.VISION_MODEL)
        return self._model

    async def is_scanned_pdf(self, path: str) -> bool:
        """Check if PDF is scanned (image-only) by sampling pages."""
        try:
            doc = pymupdf.open(path)
        except Exception as e:
            raise IngestionError(f"Failed to open PDF: {path}", details={"error": str(e)})

        text_pages = 0
        total_pages = min(len(doc), 5)
        for i in range(total_pages):
            text = doc[i].get_text().strip()
            if len(text) > 50:
                text_pages += 1
        doc.close()
        return text_pages == 0

    async def ocr_page(self, page, page_num: int) -> str:
        pix = page.get_pixmap(dpi=300)
        img = Image.open(io.BytesIO(pix.tobytes("png")))

        prompt = (
            "Extract ALL text from this scanned document page. "
            "Preserve the original structure, paragraphs, and formatting as much as possible."
        )
        resp = await self.model.generate_content_async([prompt, img])
        return resp.text.strip()

    async def ocr_pdf(self, path: str) -> list[dict[str, Any]]:
        try:
            doc = pymupdf.open(path)
        except Exception as e:
            raise IngestionError(f"Failed to open PDF: {path}", details={"error": str(e)})

        pages = []
        for page_num in range(1, doc.page_count + 1):
            page = doc[page_num - 1]
            text = await self.ocr_page(page, page_num)
            pages.append({
                "page_num": page_num,
                "text": text,
                "source": Path(path).name,
            })
        doc.close()
        return pages
