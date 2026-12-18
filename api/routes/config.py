from __future__ import annotations

from fastapi import APIRouter, Depends

from api.security import current_user
from src.app_state import get_pipeline
from src.config.app_config import AppConfig

router = APIRouter(prefix="/config", tags=["config"], dependencies=[Depends(current_user)])


@router.get("", response_model=AppConfig)
async def get_config():
    return get_pipeline().config


@router.put("")
async def update_config(config: AppConfig):
    """Validate, apply and persist the pipeline configuration (shared with the UI)."""
    notes = get_pipeline().update_config(config)
    return {"status": "ok", "notes": notes}
