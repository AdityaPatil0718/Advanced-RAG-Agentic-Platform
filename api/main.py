"""FastAPI application for the RAG PDF System."""

from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from api.routes import admin, ingest, query
from src.app_state import get_pipeline
from src.config.settings import settings


@asynccontextmanager
async def lifespan(app: FastAPI):
    get_pipeline()
    yield


app = FastAPI(
    title="RAG PDF System API",
    description=(
        "Production-grade RAG pipeline with Gemini, ChromaDB, "
        "and advanced token optimisation"
    ),
    version="2.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(ingest.router, prefix="/api/v1")
app.include_router(query.router, prefix="/api/v1")
app.include_router(admin.router, prefix="/api/v1")


@app.get("/")
async def root():
    return {
        "service": "RAG PDF System",
        "version": "2.0.0",
        "docs": "/docs",
    }
