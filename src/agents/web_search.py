"""Web search tool backed by the Google Serper API (https://serper.dev)."""

from __future__ import annotations

from typing import Any

import httpx
from pydantic import BaseModel, Field

from src.agents.tool_registry import Tool
from src.config.settings import settings
from src.core.errors import ConfigurationError, ToolError
from src.core.models import WebResult

SERPER_URL = "https://google.serper.dev/search"


class WebSearchInput(BaseModel):
    query: str = Field(..., min_length=2, max_length=300)
    num_results: int = Field(5, ge=1, le=10)


class WebSearchOutput(BaseModel):
    query: str
    results: list[WebResult]


class WebSearchTool(Tool):
    name = "web_search"
    description = (
        "Search the public web (Google via Serper) for recent or external information that is "
        "unlikely to be in the uploaded documents. Returns titles, snippets and URLs."
    )
    input_model = WebSearchInput
    output_model = WebSearchOutput

    def __init__(self, api_key: str | None = None, client: httpx.AsyncClient | None = None) -> None:
        self.api_key = api_key if api_key is not None else settings.SERPER_API_KEY
        self._client = client

    async def run(self, data: WebSearchInput) -> WebSearchOutput:
        if not self.api_key:
            raise ConfigurationError("SERPER_API_KEY is not set; web search is unavailable")
        payload: dict[str, Any] = {"q": data.query, "num": data.num_results}
        headers = {"X-API-KEY": self.api_key, "Content-Type": "application/json"}
        try:
            if self._client is not None:
                resp = await self._client.post(SERPER_URL, json=payload, headers=headers)
            else:
                async with httpx.AsyncClient(timeout=15.0) as client:
                    resp = await client.post(SERPER_URL, json=payload, headers=headers)
            resp.raise_for_status()
            body = resp.json()
        except httpx.HTTPError as exc:
            raise ToolError(f"Serper request failed: {exc}") from exc
        results = []
        for i, item in enumerate(body.get("organic", [])[: data.num_results], start=1):
            url = item.get("link")
            if not url:
                continue
            results.append(WebResult(
                title=item.get("title", url), snippet=item.get("snippet", ""),
                url=url, position=item.get("position", i), query=data.query,
            ))
        return WebSearchOutput(query=data.query, results=results)

    def summarize(self, output: BaseModel) -> str:
        assert isinstance(output, WebSearchOutput)
        return f"{len(output.results)} web results for '{output.query}'"
