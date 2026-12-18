"""In-process metrics: latencies per stage, token usage, errors, tool stats."""

from __future__ import annotations

import threading
import time
from collections import defaultdict, deque
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime
from typing import Any


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, round(pct / 100 * (len(ordered) - 1))))
    return ordered[idx]


class MetricsCollector:
    MAX_SAMPLES = 500
    MAX_ERRORS = 100

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._latencies: dict[str, deque[float]] = defaultdict(
            lambda: deque(maxlen=self.MAX_SAMPLES)
        )
        self._counts: dict[str, int] = defaultdict(int)
        self._tokens: dict[str, int] = defaultdict(int)
        self._errors: deque[dict[str, Any]] = deque(maxlen=self.MAX_ERRORS)
        self._tools: dict[str, dict[str, Any]] = {}
        self._events: deque[dict[str, Any]] = deque(maxlen=200)

    def record_latency(self, stage: str, ms: float) -> None:
        with self._lock:
            self._latencies[stage].append(ms)
            self._counts[f"{stage}.calls"] += 1

    @contextmanager
    def timer(self, stage: str) -> Iterator[None]:
        start = time.perf_counter()
        try:
            yield
        finally:
            self.record_latency(stage, (time.perf_counter() - start) * 1000)

    def incr(self, name: str, n: int = 1) -> None:
        with self._lock:
            self._counts[name] += n

    def record_tokens(self, kind: str, n: int) -> None:
        if n:
            with self._lock:
                self._tokens[kind] += int(n)

    def record_error(self, component: str, message: str) -> None:
        with self._lock:
            self._errors.append(
                {"time": datetime.now().isoformat(timespec="seconds"),
                 "component": component, "message": message[:500]}
            )
            self._counts["errors.total"] += 1

    def record_tool_call(self, tool: str, status: str, ms: float) -> None:
        with self._lock:
            stats = self._tools.setdefault(
                tool, {"calls": 0, "ok": 0, "error": 0, "timeout": 0, "total_ms": 0.0}
            )
            stats["calls"] += 1
            stats[status if status in stats else "error"] += 1
            stats["total_ms"] += ms

    def record_event(self, kind: str, detail: str) -> None:
        with self._lock:
            self._events.append(
                {"time": datetime.now().isoformat(timespec="seconds"),
                 "kind": kind, "detail": detail}
            )

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            latency = {}
            for stage, vals in self._latencies.items():
                data = list(vals)
                latency[stage] = {
                    "count": len(data),
                    "avg_ms": sum(data) / len(data),
                    "p50_ms": _percentile(data, 50),
                    "p95_ms": _percentile(data, 95),
                    "max_ms": max(data),
                    "last_ms": data[-1],
                }
            tools = {
                name: {**s, "avg_ms": s["total_ms"] / s["calls"] if s["calls"] else 0.0}
                for name, s in self._tools.items()
            }
            return {
                "latency": latency,
                "tokens": dict(self._tokens),
                "counts": dict(self._counts),
                "errors": list(self._errors),
                "tools": tools,
                "events": list(self._events),
            }

    def reset(self) -> None:
        with self._lock:
            self._latencies.clear()
            self._counts.clear()
            self._tokens.clear()
            self._errors.clear()
            self._tools.clear()
            self._events.clear()


metrics = MetricsCollector()
