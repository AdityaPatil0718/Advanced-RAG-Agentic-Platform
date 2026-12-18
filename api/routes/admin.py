from __future__ import annotations

from fastapi import APIRouter, Depends

from api.schemas.ingest import DeleteResponse
from api.security import current_user
from src.app_state import get_pipeline, reset_pipeline
from src.monitoring.metrics_collector import metrics

router = APIRouter(prefix="/admin", tags=["admin"])


@router.get("/health")
async def health_check():
    """Unauthenticated liveness probe; exposes no document data."""
    stats = get_pipeline().get_stats()
    return {
        "status": "healthy",
        "backend": stats["backend"],
        "documents_processed": stats["documents_processed"],
        "chunks_stored": stats["chunks_stored"],
    }


@router.get("/metrics", dependencies=[Depends(current_user)])
async def get_metrics():
    return metrics.snapshot()


@router.get("/cache", dependencies=[Depends(current_user)])
async def cache_stats():
    return get_pipeline().cache_stats()


@router.delete("/cache", dependencies=[Depends(current_user)])
async def clear_cache(which: str = "all"):
    get_pipeline().clear_caches(which)
    return {"status": "ok", "cleared": which}


@router.post("/reset", response_model=DeleteResponse, dependencies=[Depends(current_user)])
async def reset_system():
    reset_pipeline()
    return DeleteResponse(status="ok", message="Pipeline re-initialised")
