from __future__ import annotations

import asyncio
import hashlib
from pathlib import Path

from src.core.errors import IngestionError
from src.core.models import Document, DocumentType
from src.core.tokenizer import count_tokens
from src.ingestion.image_processor import ImageProcessor
from src.ingestion.ocr_processor import OCRProcessor
from src.ingestion.pdf_processor import PDFProcessor


def file_content_hash(path: str, length: int = 16) -> str:
    """Deterministic document id: SHA-256 of the file bytes (stable across re-ingestion)."""
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()[:length]


class DocumentLoader:
    def __init__(
        self,
        max_concurrent: int = 4,
    ):
        self.pdf_processor = PDFProcessor()
        self.image_processor = ImageProcessor()
        self.ocr_processor = OCRProcessor()
        self.max_concurrent = max_concurrent
        self._semaphore: asyncio.Semaphore | None = None

    @property
    def semaphore(self) -> asyncio.Semaphore:
        if self._semaphore is None:
            self._semaphore = asyncio.Semaphore(self.max_concurrent)
        return self._semaphore

    async def load(self, path: str) -> Document:
        ext = Path(path).suffix.lower()
        if ext == ".pdf":
            return await self._load_pdf(path)
        elif ext in (".txt", ".md"):
            return self._load_text(path)
        elif ext in (".png", ".jpg", ".jpeg", ".webp"):
            return await self._load_image(path)
        else:
            raise IngestionError(f"Unsupported file type: {ext}")

    async def load_batch(self, paths: list[str]) -> list[Document]:
        async def _load_one(p: str) -> Document:
            async with self.semaphore:
                return await self.load(p)

        return list(await asyncio.gather(*[_load_one(p) for p in paths]))

    async def _load_pdf(self, path: str) -> Document:
        is_scanned = await self.ocr_processor.is_scanned_pdf(path)

        if is_scanned:
            pages = await self.ocr_processor.ocr_pdf(path)
            images = await self.pdf_processor.extract_images(path)
        else:
            pages = await self.pdf_processor.extract_pages(path)
            images = await self.pdf_processor.extract_images(path)

        image_descriptions = await self.image_processor.process_batch(images)

        content_parts = []
        for page in pages:
            page_images = [
                d["description"]
                for d in image_descriptions
                if d["page_num"] == page["page_num"]
            ]
            if page_images:
                # Make image descriptions retrievable: they become page text/blocks.
                addition = "\n\n".join(f"[Image description] {d}" for d in page_images)
                page["text"] = f"{page['text']}\n\n{addition}"
                page.setdefault("blocks", []).append({
                    "type": "text", "text": addition, "lines": addition.split("\n"),
                    "bbox": (0, 0, 0, 0), "font_size": 0.0, "bold": False,
                    "in_table": False, "image_description": True,
                })
                page["has_images"] = True
            content_parts.append(page["text"])

        content = "\n".join(content_parts)
        total_tokens = count_tokens(content)

        return Document(
            id=file_content_hash(path),
            filename=Path(path).name,
            doc_type=DocumentType.PDF,
            content=content,
            pages=pages,
            images=image_descriptions,
            metadata={"path": path, "scanned": is_scanned},
            total_tokens=total_tokens,
        )

    def _load_text(self, path: str) -> Document:
        with open(path, encoding="utf-8") as f:
            content = f.read()

        total_tokens = count_tokens(content)

        ext = Path(path).suffix.lower()
        doc_type = DocumentType.MD if ext == ".md" else DocumentType.TXT
        name = Path(path).name

        return Document(
            id=file_content_hash(path),
            filename=name,
            doc_type=doc_type,
            content=content,
            pages=[{"page_num": 1, "text": content, "source": name}],
            total_tokens=total_tokens,
            metadata={"path": path},
        )

    async def _load_image(self, path: str) -> Document:
        from PIL import Image
        img = Image.open(path)
        desc = await self.image_processor.describe(img, Path(path).name)

        total_tokens = count_tokens(desc)

        return Document(
            id=file_content_hash(path),
            filename=Path(path).name,
            doc_type=DocumentType.IMAGE,
            content=desc,
            total_tokens=total_tokens,
            metadata={"path": path, "image_desc": desc},
        )
