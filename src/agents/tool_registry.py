"""Structured tool definitions, registry and a bounded, logged executor."""

from __future__ import annotations

import asyncio
import time
from abc import ABC, abstractmethod
from typing import Any

from pydantic import BaseModel, ValidationError

from src.core.errors import ToolError, ToolTimeoutError
from src.core.models import ToolCallRecord
from src.monitoring.logger import logger
from src.monitoring.metrics_collector import metrics


class Tool(ABC):
    name: str
    description: str
    input_model: type[BaseModel]
    output_model: type[BaseModel]

    @abstractmethod
    async def run(self, data: Any) -> BaseModel: ...

    def spec(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "input_schema": self.input_model.model_json_schema(),
            "output_schema": self.output_model.model_json_schema(),
        }

    def summarize(self, output: BaseModel) -> str:
        return output.__class__.__name__


class ToolRegistry:
    """Only registered tools can run; there is no arbitrary code execution path."""

    def __init__(self) -> None:
        self._tools: dict[str, Tool] = {}

    def register(self, tool: Tool) -> None:
        if tool.name in self._tools:
            raise ToolError(f"Tool '{tool.name}' is already registered")
        self._tools[tool.name] = tool

    def get(self, name: str) -> Tool | None:
        return self._tools.get(name)

    def names(self) -> list[str]:
        return list(self._tools)

    def specs(self, exclude: set[str] | None = None) -> list[dict[str, Any]]:
        return [t.spec() for n, t in self._tools.items() if n not in (exclude or set())]

    async def execute(
        self, name: str, raw_input: dict[str, Any], *, timeout: float, iteration: int = 0
    ) -> tuple[ToolCallRecord, BaseModel | None]:
        record = ToolCallRecord(tool=name, input=raw_input, iteration=iteration)
        tool = self._tools.get(name)
        start = time.perf_counter()
        output: BaseModel | None = None
        try:
            if tool is None:
                raise ToolError(f"Unknown tool '{name}'")
            try:
                data = tool.input_model.model_validate(raw_input)
            except ValidationError as exc:
                raise ToolError(f"Invalid input for '{name}': {exc.errors()[0]['msg']}") from exc
            try:
                output = await asyncio.wait_for(tool.run(data), timeout=timeout)
            except asyncio.TimeoutError as exc:
                raise ToolTimeoutError(f"Tool '{name}' timed out after {timeout:.0f}s") from exc
            record.output_summary = tool.summarize(output)
        except ToolTimeoutError as exc:
            record.status, record.error = "timeout", str(exc)
        except Exception as exc:  # tool failures are recorded, never crash the pipeline
            record.status, record.error = "error", f"{type(exc).__name__}: {exc}"[:300]
        record.duration_ms = (time.perf_counter() - start) * 1000
        metrics.record_tool_call(name, record.status, record.duration_ms)
        logger.info(
            "Tool call", tool=name, status=record.status,
            duration_ms=f"{record.duration_ms:.0f}", error=record.error[:80],
        )
        return record, output
