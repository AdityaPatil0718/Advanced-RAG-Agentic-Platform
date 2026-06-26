from __future__ import annotations

import asyncio
from pathlib import Path

from src.core.errors import IngestionError
from src.core.models import Document, DocumentType
from src.ingestion.image_processor import ImageProcessor
from src.ingestion.ocr_processor import OCRProcessor
from src.ingestion.pdf_processor import PDFProcessor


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

        tasks = [_load_one(p) for p in paths]
        return await asyncio.gather(*tasks, return_exceptions=False)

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
            content_parts.append(page["text"])
            page_images = [
                d["description"]
                for d in image_descriptions
                if d["page_num"] == page["page_num"]
            ]
            if page_images:
                content_parts.append("[Images on this page]:")
                content_parts.extend(f"- {d}" for d in page_images)

        content = "\n".join(content_parts)

        import tiktoken
        encoder = tiktoken.get_encoding("cl100k_base")
        total_tokens = len(encoder.encode(content))

        return Document(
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

        import tiktoken
        encoder = tiktoken.get_encoding("cl100k_base")
        total_tokens = len(encoder.encode(content))

        ext = Path(path).suffix.lower()
        doc_type = DocumentType.MD if ext == ".md" else DocumentType.TXT

        return Document(
            filename=Path(path).name,
            doc_type=doc_type,
            content=content,
            total_tokens=total_tokens,
            metadata={"path": path},
        )

    async def _load_image(self, path: str) -> Document:
        from PIL import Image
        img = Image.open(path)
        desc = await self.image_processor.describe(img, Path(path).name)

        import tiktoken
        encoder = tiktoken.get_encoding("cl100k_base")
        total_tokens = len(encoder.encode(desc))

        return Document(
            filename=Path(path).name,
            doc_type=DocumentType.IMAGE,
            content=desc,
            total_tokens=total_tokens,
            metadata={"path": path, "image_desc": desc},
        )
