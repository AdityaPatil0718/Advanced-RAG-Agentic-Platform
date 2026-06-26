"""Shared application state for FastAPI and Streamlit."""

from __future__ import annotations

from src.rag_pipeline import RAGPipeline

_pipeline: RAGPipeline | None = None


def get_pipeline() -> RAGPipeline:
    global _pipeline
    if _pipeline is None:
        _pipeline = RAGPipeline()
    return _pipeline


def set_pipeline(pipeline: RAGPipeline):
    global _pipeline
    _pipeline = pipeline


def reset_pipeline():
    global _pipeline
    _pipeline = None
