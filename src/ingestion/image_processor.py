from __future__ import annotations

from typing import Any

import google.generativeai as genai
from PIL import Image as PILImage

from src.config.settings import settings


class ImageProcessor:
    def __init__(self):
        self._model: genai.GenerativeModel | None = None

    @property
    def model(self) -> genai.GenerativeModel:
        if self._model is None:
            self._model = genai.GenerativeModel(settings.VISION_MODEL)
        return self._model

    async def describe(self, image: PILImage.Image, context: str = "") -> str:
        img = image.copy()
        img.thumbnail((1024, 1024), PILImage.LANCZOS)

        prompt = (
            f"Describe this image from '{context}' concisely in 1-2 sentences, "
            "focusing on textual and information content."
            if context
            else "Describe this image concisely in 1-2 sentences, "
                 "focusing on textual and information content."
        )
        resp = await self.model.generate_content_async([prompt, img])
        return resp.text.strip()

    async def process_batch(self, images: list[dict[str, Any]]) -> list[dict[str, Any]]:
        results = []
        for img_info in images:
            desc = await self.describe(
                img_info["image"],
                f"{img_info['source']} (page {img_info['page_num']})",
            )
            results.append({
                "page_num": img_info["page_num"],
                "source": img_info["source"],
                "description": desc,
            })
        return results

    async def describe_table(
        self, table_data: list[list[str | None]], context: str = ""
    ) -> str:
        rows = []
        for row in table_data:
            rows.append(" | ".join(str(c) if c else "" for c in row))
        table_str = "\n".join(rows)

        prompt = (
            f"Summarise the following table from '{context}' concisely:\n{table_str}"
            if context
            else f"Summarise the following table concisely:\n{table_str}"
        )
        resp = await self.model.generate_content_async(prompt)
        return resp.text.strip()
