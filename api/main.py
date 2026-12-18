"""FastAPI application for the RAG PDF System."""

from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from api.errors import install_error_handlers
from api.routes import admin, config, documents, evaluation, ingest, query, sessions
from src.app_state import get_pipeline
from src.config.settings import settings


@asynccontextmanager
async def lifespan(app: FastAPI):
    get_pipeline()
    yield


app = FastAPI(
    title="RAG PDF System API",
    description="Advanced RAG + agentic tools: Gemini, FAISS/ChromaDB, hybrid retrieval, memory.",
    version="3.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["GET", "POST", "PUT", "DELETE"],
    allow_headers=["Authorization", "X-API-Key", "Content-Type"],
)
install_error_handlers(app)

for r in (ingest.router, documents.router, query.router, sessions.router,
          config.router, evaluation.router, admin.router):
    app.include_router(r, prefix="/api/v1")


@app.get("/")
async def root():
    return {"service": "RAG PDF System", "version": "3.0.0", "docs": "/docs"}
