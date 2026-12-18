from __future__ import annotations

from fastapi import APIRouter, Depends

from api.security import current_user
from src.app_state import get_pipeline

router = APIRouter(prefix="/documents", tags=["documents"], dependencies=[Depends(current_user)])


@router.get("")
async def list_documents():
    return get_pipeline().get_stats()


@router.delete("/{document_id}")
async def delete_document(document_id: str):
    removed = await get_pipeline().delete_document(document_id)
    return {"status": "ok", "chunks_removed": removed}
