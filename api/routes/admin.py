from __future__ import annotations

from fastapi import APIRouter

from api.schemas.ingest import DeleteResponse
from src.app_state import get_pipeline

router = APIRouter(prefix="/admin", tags=["admin"])


@router.get("/health")
async def health_check():
    pipeline = get_pipeline()
    stats = pipeline.get_stats()
    return {
        "status": "healthy",
        "documents_processed": stats["documents_processed"],
        "chunks_stored": stats["chunks_stored"],
    }


@router.post("/reset", response_model=DeleteResponse)
async def reset_system():
    from src.app_state import reset_pipeline
    reset_pipeline()
    return DeleteResponse(status="ok", message="System reset")
