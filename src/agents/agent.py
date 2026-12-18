"""Tool-using agent: decides whether external tools are needed, within hard limits."""

from __future__ import annotations

import json
import re
from typing import Any

from pydantic import BaseModel, Field

from src.agents.tool_registry import ToolRegistry
from src.agents.web_search import WebSearchOutput
from src.core.interfaces import LLMClient
from src.core.models import ToolCallRecord, WebResult
from src.monitoring.logger import logger

DECISION_PROMPT = """You decide whether an external tool is needed to answer a question.

Question: {question}

Document retrieval already ran: {doc_summary}

Available tools:
{tools}

Observations so far:
{observations}

Rules:
- Use web_search ONLY for recent events, current facts, or information the uploaded documents
  clearly do not cover. Do NOT search if the document retrieval already answers the question.
- If the question needs both the documents and current information, searching is appropriate.
- Never call the same tool with the same input twice.

Reply with ONLY JSON: {{"action": "finish"}} or
{{"action": "call", "tool": "<name>", "input": {{...}}, "reason": "<short>"}}"""


class AgentResult(BaseModel):
    tool_calls: list[ToolCallRecord] = Field(default_factory=list)
    web_results: list[WebResult] = Field(default_factory=list)
    decisions: list[str] = Field(default_factory=list)
    fallbacks: list[str] = Field(default_factory=list)


def _parse_decision(raw: str) -> dict[str, Any]:
    raw = re.sub(r"^```(?:json)?|```$", "", raw.strip(), flags=re.M).strip()
    data = json.loads(raw)
    if not isinstance(data, dict) or data.get("action") not in ("call", "finish"):
        raise ValueError("decision must be an object with action call|finish")
    return data


class ToolAgent:
    def __init__(
        self,
        llm: LLMClient,
        registry: ToolRegistry,
        *,
        max_iterations: int = 3,
        timeout: float = 20.0,
        enabled_tools: set[str] | None = None,
    ) -> None:
        self.llm = llm
        self.registry = registry
        self.max_iterations = max_iterations
        self.timeout = timeout
        self.enabled = enabled_tools

    async def run(self, question: str, doc_summary: str) -> AgentResult:
        result = AgentResult()
        specs = [
            s for s in self.registry.specs()
            if self.enabled is None or s["name"] in self.enabled
        ]
        if not specs:
            return result
        seen: set[str] = set()
        observations: list[str] = []
        for it in range(1, self.max_iterations + 1):
            prompt = DECISION_PROMPT.format(
                question=question, doc_summary=doc_summary,
                tools=json.dumps([{k: s[k] for k in ("name", "description", "input_schema")} for s in specs]),
                observations="\n".join(observations) or "(none)",
            )
            try:
                decision = _parse_decision(
                    await self.llm.generate(prompt, temperature=0.0, json_mode=True, purpose="tool_decision")
                )
            except Exception as exc:
                msg = f"Tool decision failed ({type(exc).__name__}); continuing without tools"
                result.fallbacks.append(msg)
                logger.warning(msg, error=str(exc)[:120])
                break
            if decision["action"] == "finish":
                result.decisions.append(f"iteration {it}: finish")
                break
            name = str(decision.get("tool", ""))
            raw_input = decision.get("input")
            tool_input: dict[str, Any] = raw_input if isinstance(raw_input, dict) else {}
            result.decisions.append(f"iteration {it}: call {name} ({decision.get('reason', '')[:100]})")
            sig = f"{name}:{json.dumps(tool_input, sort_keys=True)}"
            if name not in {s["name"] for s in specs} or sig in seen:
                result.tool_calls.append(ToolCallRecord(
                    tool=name or "?", input=tool_input, status="skipped", iteration=it,
                    error="unknown/disabled tool or repeated call",
                ))
                break
            seen.add(sig)
            record, output = await self.registry.execute(
                name, tool_input, timeout=self.timeout, iteration=it
            )
            result.tool_calls.append(record)
            if isinstance(output, WebSearchOutput):
                result.web_results.extend(output.results)
                observations.append(f"{name}: {record.output_summary}")
            else:
                observations.append(f"{name}: {record.status} {record.error}")
            if record.status != "ok":
                break
        else:
            result.fallbacks.append(f"Reached the maximum of {self.max_iterations} tool iterations")
        # de-duplicate web results by URL
        uniq: dict[str, WebResult] = {}
        for w in result.web_results:
            uniq.setdefault(w.url, w)
        result.web_results = list(uniq.values())
        return result
