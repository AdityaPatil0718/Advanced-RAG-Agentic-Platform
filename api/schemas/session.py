from __future__ import annotations

from pydantic import BaseModel, Field


class SessionCreate(BaseModel):
    session_id: str | None = Field(default=None, min_length=8, max_length=64, pattern=r"^[A-Za-z0-9_-]+$")


class MessageOut(BaseModel):
    role: str
    content: str
    timestamp: str
    archived: bool = False
