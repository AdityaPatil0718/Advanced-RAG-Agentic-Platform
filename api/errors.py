from __future__ import annotations

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from src.core.errors import (
    AuthenticationError,
    ConfigurationError,
    EvaluationError,
    IngestionError,
    RAGError,
    RateLimitError,
    SessionAccessError,
    SessionError,
)
from src.monitoring.logger import logger
from src.monitoring.metrics_collector import metrics

_STATUS: list[tuple[type[Exception], int]] = [
    (SessionAccessError, 403),
    (SessionError, 404),
    (AuthenticationError, 401),
    (RateLimitError, 429),
    (ConfigurationError, 400),
    (EvaluationError, 400),
    (IngestionError, 422),
]


def install_error_handlers(app: FastAPI) -> None:
    @app.exception_handler(RAGError)
    async def _rag_error(_: Request, exc: RAGError) -> JSONResponse:
        status = next((code for cls, code in _STATUS if isinstance(exc, cls)), 502)
        if status >= 500:
            metrics.record_error("api", str(exc))
            logger.error("Request failed", error=str(exc)[:200])
        return JSONResponse(status_code=status, content={"detail": str(exc), "type": type(exc).__name__})
