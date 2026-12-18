"""Deterministic test doubles for Gemini and Serper (no network)."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import AsyncIterator, Callable

import numpy as np

from src.core.interfaces import Embedder, LLMClient

DIM = 128


def _vec(text: str) -> list[float]:
    v = np.zeros(DIM, dtype=np.float32)
    for w in re.findall(r"[a-z0-9]+", text.lower()):
        h = int(hashlib.md5(w.encode()).hexdigest(), 16)
        v[h % DIM] += 1.0
    n = np.linalg.norm(v)
    return (v / n if n else v).tolist()


class FakeEmbedder(Embedder):
    """Bag-of-words hashing embedder: lexically similar texts get similar vectors."""

    model_name = "fake-embed"

    def __init__(self) -> None:
        self.calls = 0

    async def embed(self, text: str) -> list[float]:
        self.calls += 1
        return _vec(text)

    async def embed_batch(self, texts: list[str]) -> list[list[float]]:
        self.calls += 1
        return [_vec(t) for t in texts]

    async def embed_query(self, query: str) -> list[float]:
        self.calls += 1
        return _vec(query)


Handler = Callable[[str], str]


class FakeLLM(LLMClient):
    """Responds per ``purpose``; records every call for assertions."""

    model_name = "fake-llm"

    def __init__(self, handlers: dict[str, Handler | str] | None = None) -> None:
        self.handlers: dict[str, Handler | str] = handlers or {}
        self.calls: list[tuple[str, str]] = []  # (purpose, prompt)

    def purposes(self) -> list[str]:
        return [p for p, _ in self.calls]

    async def generate(self, prompt, *, temperature=None, json_mode=False, purpose="generate") -> str:
        self.calls.append((purpose, prompt))
        h = self.handlers.get(purpose)
        if h is None:
            raise RuntimeError(f"FakeLLM has no handler for purpose '{purpose}'")
        return h(prompt) if callable(h) else h

    async def stream(self, prompt, *, purpose="stream") -> AsyncIterator[str]:
        self.calls.append((purpose, prompt))
        h = self.handlers.get("answer")
        text = h(prompt) if callable(h) else (h or "")
        for tok in re.findall(r"\S+\s*", text):
            yield tok


def json_handler(obj) -> Handler:
    return lambda _p: json.dumps(obj)
