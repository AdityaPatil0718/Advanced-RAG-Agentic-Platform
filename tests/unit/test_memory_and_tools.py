from __future__ import annotations

import asyncio
import json

import httpx
import pytest
from fakes import FakeEmbedder, FakeLLM
from pydantic import BaseModel

from src.agents.agent import ToolAgent
from src.agents.tool_registry import Tool, ToolRegistry
from src.agents.web_search import WebSearchInput, WebSearchTool
from src.config.app_config import MemoryConfig
from src.core.errors import ConfigurationError, SessionAccessError, SessionError, ToolError
from src.memory.conversation_manager import ConversationManager
from src.memory.memory_store import MemoryStore
from src.memory.memory_summarizer import MemorySummarizer


def _manager(llm=None, **cfg):
    llm = llm or FakeLLM({"memory_summary": "User discussed machine learning basics."})
    config = MemoryConfig(**{"summarize_threshold_tokens": 200, "keep_recent_turns": 1, **cfg})
    store = MemoryStore()
    return ConversationManager(store, MemorySummarizer(llm), FakeEmbedder(), config), store, llm


class TestMemory:
    def test_sessions_are_isolated_between_users(self):
        _, store, _ = _manager()
        sid = store.create_session("alice")
        store.add_message("alice", sid, "user", "secret")
        with pytest.raises(SessionAccessError):
            store.messages("bob", sid)
        with pytest.raises(SessionAccessError):
            store.add_message("bob", sid, "user", "x")
        with pytest.raises(SessionAccessError):
            store.create_session("bob", sid)
        with pytest.raises(SessionAccessError):
            store.clear_session("bob", sid)
        assert store.list_sessions("bob") == []

    def test_unknown_session(self):
        _, store, _ = _manager()
        with pytest.raises(SessionError):
            store.get_session("a", "missing")

    async def test_no_summary_below_threshold(self):
        mgr, store, llm = _manager(summarize_threshold_tokens=5000)
        sid = mgr.start_session("u")
        mgr.record_turn("u", sid, "hi", "hello")
        assert await mgr.maybe_summarize("u", sid) is False and llm.calls == []

    async def test_summarises_and_archives_old_turns(self):
        mgr, store, llm = _manager()
        sid = mgr.start_session("u")
        for i in range(6):
            mgr.record_turn("u", sid, f"question {i} " + "word " * 40, f"answer {i} " + "word " * 40)
        assert await mgr.maybe_summarize("u", sid) is True
        live = store.messages("u", sid, archived=False)
        assert len(live) == 2 and "question 5" in live[0].content  # keep_recent_turns=1
        info = store.get_session("u", sid)
        assert info.summary and info.archived_turns == 5
        ctx = await mgr.build_context("u", sid, "anything")
        assert ctx.session_summary == info.summary

    async def test_failed_summary_archives_nothing(self):
        def boom(_p):
            raise RuntimeError("llm down")
        mgr, store, _ = _manager(FakeLLM({"memory_summary": boom}))
        sid = mgr.start_session("u")
        for i in range(4):
            mgr.record_turn("u", sid, "q " + "word " * 40, "a " + "word " * 40)
        assert await mgr.maybe_summarize("u", sid) is False
        assert len(store.messages("u", sid, archived=False)) == 8

    async def test_related_summaries_come_only_from_same_user(self):
        mgr, store, _ = _manager(memory_min_similarity=0.1)
        emb = FakeEmbedder()
        a1, a2, b1 = (mgr.start_session("alice"), mgr.start_session("alice"), mgr.start_session("bob"))
        text = "machine learning learns patterns from data"
        store.save_summary("alice", a1, text, await emb.embed(text), 3)
        store.save_summary("bob", b1, text, await emb.embed(text), 3)
        ctx = await mgr.build_context("alice", a2, "what is machine learning")
        assert ctx.related_sessions == [a1] and ctx.related == [text]

    async def test_clear_session(self):
        mgr, store, _ = _manager()
        sid = mgr.start_session("u")
        mgr.record_turn("u", sid, "q", "a")
        mgr.clear("u", sid)
        assert store.messages("u", sid) == []

    async def test_disabled_memory_returns_empty_context(self):
        mgr, _, _ = _manager(enabled=False)
        sid = mgr.start_session("u")
        ctx = await mgr.build_context("u", sid, "q")
        assert ctx.history == "" and ctx.related == []


class EchoIn(BaseModel):
    text: str


class EchoOut(BaseModel):
    text: str


class EchoTool(Tool):
    name = "echo"
    description = "echo"
    input_model = EchoIn
    output_model = EchoOut

    async def run(self, data):
        return EchoOut(text=data.text)


class SlowTool(EchoTool):
    name = "slow"

    async def run(self, data):
        await asyncio.sleep(5)
        return EchoOut(text="late")


class FailingTool(EchoTool):
    name = "fail"

    async def run(self, data):
        raise RuntimeError("kaput")


class TestToolRegistry:
    async def test_executes_and_validates(self):
        reg = ToolRegistry()
        reg.register(EchoTool())
        rec, out = await reg.execute("echo", {"text": "hi"}, timeout=2)
        assert rec.status == "ok" and out.text == "hi" and rec.duration_ms >= 0
        rec, out = await reg.execute("echo", {"wrong": 1}, timeout=2)
        assert rec.status == "error" and out is None and "Invalid input" in rec.error

    async def test_unknown_tool_is_an_error_record(self):
        rec, out = await ToolRegistry().execute("rm_rf", {}, timeout=1)
        assert rec.status == "error" and "Unknown tool" in rec.error and out is None

    async def test_timeout(self):
        reg = ToolRegistry()
        reg.register(SlowTool())
        rec, _ = await reg.execute("slow", {"text": "x"}, timeout=0.05)
        assert rec.status == "timeout"

    async def test_tool_exception_is_recorded_not_raised(self):
        reg = ToolRegistry()
        reg.register(FailingTool())
        rec, _ = await reg.execute("fail", {"text": "x"}, timeout=1)
        assert rec.status == "error" and "kaput" in rec.error

    def test_duplicate_registration_rejected(self):
        reg = ToolRegistry()
        reg.register(EchoTool())
        with pytest.raises(ToolError):
            reg.register(EchoTool())


def _serper_client(handler):
    return httpx.AsyncClient(transport=httpx.MockTransport(handler))


class TestWebSearchTool:
    async def test_parses_serper_response(self):
        seen = {}

        def handler(req: httpx.Request):
            seen["key"] = req.headers["X-API-KEY"]
            seen["body"] = json.loads(req.content)
            return httpx.Response(200, json={"organic": [
                {"title": "A", "link": "https://a.test", "snippet": "sa", "position": 1},
                {"title": "no link", "snippet": "x"},
                {"title": "B", "link": "https://b.test", "snippet": "sb", "position": 2},
            ]})

        tool = WebSearchTool("k123", _serper_client(handler))
        out = await tool.run(WebSearchInput(query="latest news", num_results=3))
        assert [r.url for r in out.results] == ["https://a.test", "https://b.test"]
        assert seen["key"] == "k123" and seen["body"] == {"q": "latest news", "num": 3}

    async def test_http_error_becomes_tool_error(self):
        tool = WebSearchTool("k", _serper_client(lambda r: httpx.Response(500)))
        with pytest.raises(ToolError):
            await tool.run(WebSearchInput(query="anything"))

    async def test_missing_key(self):
        with pytest.raises(ConfigurationError):
            await WebSearchTool("").run(WebSearchInput(query="anything"))


def _decisions(*items):
    it = iter(items)
    return lambda _p: json.dumps(next(it))


def _web_registry(results=1):
    body = {"organic": [{"title": f"T{i}", "link": f"https://x{i}.test", "snippet": "s"} for i in range(results)]}
    reg = ToolRegistry()
    reg.register(WebSearchTool("k", _serper_client(lambda r: httpx.Response(200, json=body))))
    return reg


class TestToolAgent:
    async def test_calls_web_then_finishes(self):
        llm = FakeLLM({"tool_decision": _decisions(
            {"action": "call", "tool": "web_search", "input": {"query": "today news"}, "reason": "r"},
            {"action": "finish"})})
        res = await ToolAgent(llm, _web_registry(2), max_iterations=3).run("q", "docs")
        assert [c.status for c in res.tool_calls] == ["ok"] and len(res.web_results) == 2
        assert res.decisions[-1].endswith("finish")

    async def test_stops_at_max_iterations(self):
        llm = FakeLLM({"tool_decision": lambda p: json.dumps(
            {"action": "call", "tool": "web_search", "input": {"query": f"q{p.count('web_search:')}"}})})
        res = await ToolAgent(llm, _web_registry(), max_iterations=2).run("q", "d")
        assert len(res.tool_calls) == 2 and any("maximum" in f for f in res.fallbacks)

    async def test_repeated_call_is_skipped(self):
        call = {"action": "call", "tool": "web_search", "input": {"query": "same query"}}
        llm = FakeLLM({"tool_decision": _decisions(call, call, {"action": "finish"})})
        res = await ToolAgent(llm, _web_registry(), max_iterations=4).run("q", "d")
        assert [c.status for c in res.tool_calls] == ["ok", "skipped"]

    async def test_unknown_tool_is_skipped(self):
        llm = FakeLLM({"tool_decision": _decisions({"action": "call", "tool": "shell", "input": {}})})
        res = await ToolAgent(llm, _web_registry()).run("q", "d")
        assert res.tool_calls[0].status == "skipped" and not res.web_results

    async def test_bad_decision_json_falls_back_without_tools(self):
        res = await ToolAgent(FakeLLM({"tool_decision": "not json"}), _web_registry()).run("q", "d")
        assert res.tool_calls == [] and res.fallbacks

    async def test_disabled_tool_is_not_offered(self):
        llm = FakeLLM({"tool_decision": _decisions({"action": "finish"})})
        res = await ToolAgent(llm, _web_registry(), enabled_tools=set()).run("q", "d")
        assert llm.calls == [] and res.tool_calls == []
