from __future__ import annotations

from fastapi import APIRouter, Depends

from api.schemas.session import MessageOut, SessionCreate
from api.security import current_user
from src.app_state import get_pipeline
from src.memory.memory_store import SessionInfo

router = APIRouter(prefix="/sessions", tags=["sessions"])


@router.post("", response_model=SessionInfo, status_code=201)
async def create_session(body: SessionCreate | None = None, user: str = Depends(current_user)):
    p = get_pipeline()
    sid = p.conversations.start_session(user, body.session_id if body else None)
    return p.memory_store.get_session(user, sid)


@router.get("", response_model=list[SessionInfo])
async def list_sessions(user: str = Depends(current_user)):
    return get_pipeline().memory_store.list_sessions(user)


@router.get("/{session_id}", response_model=SessionInfo)
async def get_session(session_id: str, user: str = Depends(current_user)):
    return get_pipeline().memory_store.get_session(user, session_id)


@router.get("/{session_id}/messages", response_model=list[MessageOut])
async def get_messages(session_id: str, limit: int = 50, user: str = Depends(current_user)):
    msgs = get_pipeline().memory_store.messages(user, session_id, limit=max(1, min(limit, 500)))
    return [MessageOut(role=m.role, content=m.content, timestamp=m.timestamp, archived=m.archived) for m in msgs]


@router.delete("/{session_id}/memory")
async def clear_memory(session_id: str, user: str = Depends(current_user)):
    get_pipeline().conversations.clear(user, session_id)
    return {"status": "ok"}


@router.delete("/{session_id}")
async def delete_session(session_id: str, user: str = Depends(current_user)):
    get_pipeline().memory_store.delete_session(user, session_id)
    return {"status": "ok"}
