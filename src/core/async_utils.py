"""Async helpers: bounded-backoff retries and sync bridging."""

from __future__ import annotations

import asyncio
import concurrent.futures
import random
import threading
from collections.abc import Awaitable, Callable, Coroutine
from typing import Any, TypeVar

T = TypeVar("T")


async def async_retry(
    fn: Callable[[], Awaitable[T]],
    *,
    retries: int = 3,
    base_delay: float = 1.0,
    max_delay: float = 8.0,
    retry_on: Callable[[Exception], bool] | None = None,
) -> T:
    """Run ``fn`` with exponential backoff capped at ``max_delay``.

    ``retry_on`` decides whether an exception is transient. Non-transient
    errors are re-raised immediately; the last error is re-raised once the
    retries are exhausted (never swallowed).
    """
    attempt = 0
    while True:
        try:
            return await fn()
        except Exception as exc:  # noqa: BLE001 - re-raised below
            attempt += 1
            transient = retry_on(exc) if retry_on else True
            if not transient or attempt >= max(1, retries):
                raise
            delay = min(max_delay, base_delay * (2 ** (attempt - 1)))
            await asyncio.sleep(delay + random.uniform(0, delay * 0.1))


def is_transient_api_error(exc: Exception) -> bool:
    msg = str(exc).lower()
    return any(k in msg for k in ("rate", "quota", "429", "503", "unavailable", "timeout", "deadline"))


_loop: asyncio.AbstractEventLoop | None = None
_loop_lock = threading.Lock()


def background_loop() -> asyncio.AbstractEventLoop:
    """One long-lived event loop on a daemon thread, shared by all sync callers.

    Google's async gRPC clients bind to the loop they are first used on, so creating a new loop
    per call (``asyncio.run``) breaks every call after the first with "Event loop is closed".
    Sync entry points (Streamlit, scripts) therefore all run their coroutines on this one loop.
    """
    global _loop
    with _loop_lock:
        if _loop is None or _loop.is_closed():
            loop = asyncio.new_event_loop()
            ready = threading.Event()

            def _serve() -> None:
                asyncio.set_event_loop(loop)
                loop.call_soon(ready.set)
                loop.run_forever()

            threading.Thread(target=_serve, name="rag-event-loop", daemon=True).start()
            ready.wait()
            _loop = loop
        return _loop


def submit(coro: Coroutine[Any, Any, T]) -> concurrent.futures.Future[T]:
    """Schedule a coroutine on the shared loop and return a thread-safe future."""
    return asyncio.run_coroutine_threadsafe(coro, background_loop())


def run_sync(coro: Coroutine[Any, Any, T]) -> T:
    """Run a coroutine from sync code on the shared loop and wait for its result."""
    try:
        running = asyncio.get_running_loop()
    except RuntimeError:
        running = None
    if running is not None and running is _loop:
        # Blocking the shared loop on itself would deadlock; use a private loop in a thread.
        out: dict[str, Any] = {}

        def _runner() -> None:
            try:
                out["value"] = asyncio.run(coro)
            except BaseException as exc:  # noqa: BLE001 - re-raised in the caller
                out["error"] = exc

        t = threading.Thread(target=_runner, daemon=True)
        t.start()
        t.join()
        if "error" in out:
            raise out["error"]
        return out["value"]
    return submit(coro).result()
