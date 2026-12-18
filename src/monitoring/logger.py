from __future__ import annotations

import logging
import sys
from typing import Any


class StructuredLogger:
    """Structured logging with JSON output and context injection."""

    def __init__(self, name: str = "rag_system", level: str = "INFO"):
        self.logger = logging.getLogger(name)
        self.logger.setLevel(getattr(logging, level.upper(), logging.INFO))

        if not self.logger.handlers:
            handler = logging.StreamHandler(sys.stdout)
            handler.setFormatter(logging.Formatter(
                fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
                datefmt="%Y-%m-%d %H:%M:%S",
            ))
            self.logger.addHandler(handler)

    def _log(self, level: int, msg: str, **extra: Any):
        extra_str = " | ".join(f"{k}={v}" for k, v in extra.items()) if extra else ""
        full_msg = f"{msg} | {extra_str}" if extra_str else msg
        self.logger.log(level, full_msg)

    def info(self, msg: str, **extra: Any):
        self._log(logging.INFO, msg, **extra)

    def warning(self, msg: str, **extra: Any):
        self._log(logging.WARNING, msg, **extra)

    def error(self, msg: str, **extra: Any):
        self._log(logging.ERROR, msg, **extra)

    def debug(self, msg: str, **extra: Any):
        self._log(logging.DEBUG, msg, **extra)

    def exception(self, msg: str, **extra: Any):
        self._log(logging.ERROR, msg, **extra)


def _configured_level() -> str:
    try:
        from src.config.settings import settings

        return settings.LOG_LEVEL
    except Exception:  # settings import must never break logging
        return "INFO"


logger = StructuredLogger(level=_configured_level())


class Timer:
    """Context manager for timing operations."""

    def __init__(self, name: str, logger_instance: StructuredLogger | None = None):
        self.name = name
        self.log = logger_instance or logger
        self.start: float = 0.0

    def __enter__(self):
        import time
        self.start = time.perf_counter()
        return self

    def __exit__(self, *args):
        import time
        elapsed = (time.perf_counter() - self.start) * 1000
        self.log.info(f"{self.name} completed", duration_ms=f"{elapsed:.1f}")
