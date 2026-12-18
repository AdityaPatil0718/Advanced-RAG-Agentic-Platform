"""Gemini implementation of the LLMClient interface."""

from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Any

import google.generativeai as genai

from src.config.settings import settings
from src.core.async_utils import async_retry, is_transient_api_error
from src.core.errors import GenerationError, RateLimitError
from src.core.interfaces import LLMClient
from src.monitoring.logger import logger
from src.monitoring.metrics_collector import metrics


def _record_usage(resp: Any, purpose: str) -> None:
    usage = getattr(resp, "usage_metadata", None)
    if usage is None:
        return
    metrics.record_tokens("prompt", getattr(usage, "prompt_token_count", 0) or 0)
    metrics.record_tokens("completion", getattr(usage, "candidates_token_count", 0) or 0)
    metrics.record_tokens(f"purpose.{purpose}", getattr(usage, "total_token_count", 0) or 0)


class GeminiLLMClient(LLMClient):
    def __init__(self, model_name: str | None = None) -> None:
        self.model_name = model_name or settings.LLM_MODEL
        self._models: dict[bool, genai.GenerativeModel] = {}

    def _model(self, json_mode: bool, temperature: float | None) -> genai.GenerativeModel:
        cfg: dict[str, Any] = {
            "temperature": settings.LLM_TEMPERATURE if temperature is None else temperature,
            "max_output_tokens": settings.MAX_OUTPUT_TOKENS,
        }
        if json_mode:
            cfg["response_mime_type"] = "application/json"
        return genai.GenerativeModel(self.model_name, generation_config=cfg)  # type: ignore[arg-type]  # the SDK accepts a plain dict at runtime

    async def generate(
        self,
        prompt: str,
        *,
        temperature: float | None = None,
        json_mode: bool = False,
        purpose: str = "generate",
    ) -> str:
        model = self._model(json_mode, temperature)

        async def _call() -> str:
            resp = await model.generate_content_async(prompt)
            _record_usage(resp, purpose)
            return resp.text.strip()

        try:
            with metrics.timer(f"llm.{purpose}"):
                return await async_retry(
                    _call, retries=settings.MAX_RETRIES, retry_on=is_transient_api_error
                )
        except Exception as exc:
            metrics.record_error(f"llm.{purpose}", str(exc))
            logger.error("LLM call failed", purpose=purpose, error=str(exc)[:200])
            if is_transient_api_error(exc) and ("rate" in str(exc).lower() or "quota" in str(exc).lower()):
                raise RateLimitError("Gemini rate limit exceeded", details={"error": str(exc)}) from exc
            raise GenerationError(f"LLM call failed ({purpose})", details={"error": str(exc)}) from exc

    async def stream(self, prompt: str, *, purpose: str = "stream") -> AsyncIterator[str]:
        model = self._model(False, None)
        try:
            resp = await model.generate_content_async(prompt, stream=True)
            async for part in resp:
                text = getattr(part, "text", "")
                if text:
                    yield text
            _record_usage(resp, purpose)
        except Exception as exc:
            metrics.record_error(f"llm.{purpose}", str(exc))
            raise GenerationError("Streaming generation failed", details={"error": str(exc)}) from exc
