"""API-key authentication and per-user rate limiting."""

from __future__ import annotations

import hmac
import threading
import time
from collections import defaultdict, deque

from fastapi import Depends, HTTPException, Request

from src.config.settings import settings

LOCAL_USER = "local"


def _extract_key(request: Request) -> str:
    auth = request.headers.get("authorization", "")
    if auth.lower().startswith("bearer "):
        return auth[7:].strip()
    return request.headers.get("x-api-key", "").strip()


def authenticate(request: Request) -> str:
    """Returns the user id. With auth disabled everything is the single local user."""
    if not settings.ENABLE_AUTH:
        return LOCAL_USER
    users = settings.auth_users()
    if not users:
        raise HTTPException(status_code=500, detail="Authentication is enabled but no API keys are configured")
    key = _extract_key(request)
    matched = None
    for known, user in users.items():  # compare against all keys: no early exit timing signal
        if hmac.compare_digest(key.encode(), known.encode()):
            matched = user
    if matched is None:
        raise HTTPException(status_code=401, detail="Invalid or missing API key",
                            headers={"WWW-Authenticate": "Bearer"})
    return matched


class _RateLimiter:
    def __init__(self) -> None:
        self._hits: dict[str, deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    def check(self, user: str, limit: int, window: float = 60.0) -> None:
        if limit <= 0:
            return
        now = time.monotonic()
        with self._lock:
            q = self._hits[user]
            while q and now - q[0] > window:
                q.popleft()
            if len(q) >= limit:
                raise HTTPException(status_code=429, detail="Rate limit exceeded",
                                    headers={"Retry-After": str(int(window))})
            q.append(now)

    def reset(self) -> None:
        with self._lock:
            self._hits.clear()


rate_limiter = _RateLimiter()


def current_user(user: str = Depends(authenticate)) -> str:
    rate_limiter.check(user, settings.API_RATE_LIMIT)
    return user
