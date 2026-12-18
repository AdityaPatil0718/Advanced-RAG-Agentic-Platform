"""Regression: Google's async gRPC clients bind to the first event loop they are used on.

Creating a new loop per call (asyncio.run) made every later call fail with "Event loop is closed".
"""

from __future__ import annotations

import asyncio

import pytest

from src.core.async_utils import run_sync
from src.ingestion.image_processor import MAX_CONSECUTIVE_FAILURES, ImageProcessor
from ui.helpers import StreamHandle


class LoopBoundClient:
    """Mimics grpc.aio: usable only on the loop where it was first used."""

    def __init__(self) -> None:
        self.loop: asyncio.AbstractEventLoop | None = None

    async def call(self) -> str:
        running = asyncio.get_running_loop()
        self.loop = self.loop or running
        if running is not self.loop:
            raise RuntimeError("Event loop is closed")
        await asyncio.sleep(0)
        return "ok"


def test_repeated_run_sync_calls_share_one_loop():
    client = LoopBoundClient()
    assert [run_sync(client.call()) for _ in range(5)] == ["ok"] * 5


def test_run_sync_propagates_exceptions():
    async def boom():
        raise ValueError("nope")

    with pytest.raises(ValueError, match="nope"):
        run_sync(boom())


def test_run_sync_from_inside_the_shared_loop_does_not_deadlock():
    async def inner():
        return 7

    async def outer():
        return run_sync(inner())

    assert run_sync(outer()) == 7


async def test_streaming_and_sync_calls_use_the_same_loop(make_pipeline, sample_pdf, llm):
    p = make_pipeline("faiss")
    client = LoopBoundClient()
    run_sync(client.call())  # first use pins the client to the shared loop
    h = StreamHandle(p, __import__("src.core.models", fromlist=["QueryRequest"]).QueryRequest(query="hello"))
    list(h.tokens())
    assert h.error is None
    assert run_sync(client.call()) == "ok"


async def test_image_circuit_breaker_stops_after_repeated_failures():
    from PIL import Image

    calls = 0

    class Broken(ImageProcessor):
        async def describe(self, image, context=""):
            nonlocal calls
            calls += 1
            raise RuntimeError("404 model not found")

    imgs = [{"image": Image.new("RGB", (200, 200)), "page_num": i, "source": "a.pdf"} for i in range(20)]
    assert await Broken().process_batch(imgs) == []
    assert calls == MAX_CONSECUTIVE_FAILURES
