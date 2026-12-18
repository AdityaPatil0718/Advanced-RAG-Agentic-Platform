"""Shared application state for FastAPI and Streamlit (one pipeline per process)."""

from __future__ import annotations

import threading

from src.rag_pipeline import RAGPipeline

_pipeline: RAGPipeline | None = None
_lock = threading.Lock()


def get_pipeline() -> RAGPipeline:
    global _pipeline
    if _pipeline is None:
        with _lock:
            if _pipeline is None:
                _pipeline = RAGPipeline()
    return _pipeline


def peek_pipeline() -> RAGPipeline | None:
    """The pipeline if already created (never constructs one)."""
    return _pipeline


def set_pipeline(pipeline: RAGPipeline | None) -> None:
    global _pipeline
    _pipeline = pipeline


def reset_pipeline() -> None:
    set_pipeline(None)
