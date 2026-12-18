"""Token counting with an offline-safe fallback.

``tiktoken`` downloads its BPE file on first use. When that is impossible
(offline machine, blocked network) we fall back to a deterministic regex
tokenizer so chunking and budgeting keep working. The fallback is an
approximation; the active implementation is exposed via ``Tokenizer.name``.
"""

from __future__ import annotations

import re
import threading
from typing import Protocol

from src.monitoring.logger import logger


class Tokenizer(Protocol):
    name: str

    def encode(self, text: str) -> list: ...
    def decode(self, tokens: list) -> str: ...
    def count(self, text: str) -> int: ...


class _TiktokenTokenizer:
    def __init__(self, encoding_name: str = "cl100k_base") -> None:
        import tiktoken

        self._enc = tiktoken.get_encoding(encoding_name)
        self.name = f"tiktoken:{encoding_name}"

    def encode(self, text: str) -> list:
        return self._enc.encode(text, disallowed_special=())

    def decode(self, tokens: list) -> str:
        return self._enc.decode(tokens)

    def count(self, text: str) -> int:
        return len(self._enc.encode(text, disallowed_special=()))


_TOKEN_RE = re.compile(r"\s*\w+|\s*[^\w\s]|\s+", re.UNICODE)


class RegexTokenizer:
    """Reversible approximate tokenizer (word / punctuation level)."""

    name = "regex-approx"

    def encode(self, text: str) -> list:
        return _TOKEN_RE.findall(text)

    def decode(self, tokens: list) -> str:
        return "".join(tokens)

    def count(self, text: str) -> int:
        return len(_TOKEN_RE.findall(text))


_lock = threading.Lock()
_instance: Tokenizer | None = None


def get_tokenizer() -> Tokenizer:
    global _instance
    if _instance is not None:
        return _instance
    with _lock:
        if _instance is None:
            try:
                _instance = _TiktokenTokenizer()
            except Exception as exc:  # network/offline/import failure
                logger.warning(
                    "tiktoken unavailable, using approximate regex tokenizer",
                    error=str(exc)[:120],
                )
                _instance = RegexTokenizer()
    return _instance


def set_tokenizer(tokenizer: Tokenizer | None) -> None:
    """Override (tests) or reset (None) the process-wide tokenizer."""
    global _instance
    with _lock:
        _instance = tokenizer


def count_tokens(text: str) -> int:
    return get_tokenizer().count(text)
