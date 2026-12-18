"""SQLite persistence for sessions, messages and embedded session summaries.

Every read/write takes a ``user_id`` and verifies ownership, so one user can
never read or modify another user's sessions (session isolation).
"""

from __future__ import annotations

import json
import sqlite3
import threading
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
from pydantic import BaseModel, Field

from src.core.errors import SessionAccessError, SessionError


class StoredMessage(BaseModel):
    id: int
    session_id: str
    role: str
    content: str
    sources: list[Any] = Field(default_factory=list)
    tool_calls: list[Any] = Field(default_factory=list)
    tokens: int = 0
    archived: bool = False
    timestamp: str = ""


class SessionInfo(BaseModel):
    session_id: str
    user_id: str
    created_at: str
    updated_at: str
    summary: str = ""
    archived_turns: int = 0
    message_count: int = 0


class SummaryHit(BaseModel):
    session_id: str
    text: str
    similarity: float
    timestamp: str


def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")


class MemoryStore:
    def __init__(self, path: Path | None = None) -> None:
        self._lock = threading.RLock()
        if path is not None:
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(str(path) if path else ":memory:", check_same_thread=False)
        self._db.executescript(
            """
            CREATE TABLE IF NOT EXISTS sessions (
                session_id TEXT PRIMARY KEY, user_id TEXT NOT NULL,
                created_at TEXT NOT NULL, updated_at TEXT NOT NULL,
                summary TEXT NOT NULL DEFAULT '', archived_turns INTEGER NOT NULL DEFAULT 0);
            CREATE TABLE IF NOT EXISTS messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT, session_id TEXT NOT NULL,
                user_id TEXT NOT NULL, role TEXT NOT NULL, content TEXT NOT NULL,
                sources_json TEXT NOT NULL DEFAULT '[]', tool_calls_json TEXT NOT NULL DEFAULT '[]',
                tokens INTEGER NOT NULL DEFAULT 0, archived INTEGER NOT NULL DEFAULT 0,
                ts TEXT NOT NULL);
            CREATE INDEX IF NOT EXISTS idx_msg_session ON messages(session_id, id);
            CREATE TABLE IF NOT EXISTS summaries (
                session_id TEXT PRIMARY KEY, user_id TEXT NOT NULL, text TEXT NOT NULL,
                embedding BLOB NOT NULL, turns_covered INTEGER NOT NULL, ts TEXT NOT NULL);
            """
        )
        self._db.commit()

    # ---------------------------------------------------------------- sessions
    def create_session(self, user_id: str, session_id: str | None = None) -> str:
        sid = session_id or str(uuid.uuid4())
        with self._lock:
            row = self._db.execute("SELECT user_id FROM sessions WHERE session_id=?", (sid,)).fetchone()
            if row:
                if row[0] != user_id:
                    raise SessionAccessError("Session belongs to another user")
                return sid
            now = _now()
            self._db.execute(
                "INSERT INTO sessions (session_id,user_id,created_at,updated_at) VALUES (?,?,?,?)",
                (sid, user_id, now, now),
            )
            self._db.commit()
        return sid

    def _assert_owner(self, user_id: str, session_id: str) -> None:
        row = self._db.execute("SELECT user_id FROM sessions WHERE session_id=?", (session_id,)).fetchone()
        if row is None:
            raise SessionError(f"Session {session_id} not found")
        if row[0] != user_id:
            # Same message as "not found" would leak existence; be explicit but data-free.
            raise SessionAccessError("Access to this session is not allowed")

    def get_session(self, user_id: str, session_id: str) -> SessionInfo:
        with self._lock:
            self._assert_owner(user_id, session_id)
            r = self._db.execute(
                "SELECT session_id,user_id,created_at,updated_at,summary,archived_turns "
                "FROM sessions WHERE session_id=?", (session_id,)).fetchone()
            n = self._db.execute("SELECT COUNT(*) FROM messages WHERE session_id=?", (session_id,)).fetchone()[0]
            return SessionInfo(session_id=r[0], user_id=r[1], created_at=r[2], updated_at=r[3],
                               summary=r[4], archived_turns=r[5], message_count=n)

    def list_sessions(self, user_id: str) -> list[SessionInfo]:
        with self._lock:
            ids = [r[0] for r in self._db.execute(
                "SELECT session_id FROM sessions WHERE user_id=? ORDER BY updated_at DESC", (user_id,))]
            return [self.get_session(user_id, i) for i in ids]

    def clear_session(self, user_id: str, session_id: str) -> None:
        with self._lock:
            self._assert_owner(user_id, session_id)
            self._db.execute("DELETE FROM messages WHERE session_id=?", (session_id,))
            self._db.execute("DELETE FROM summaries WHERE session_id=?", (session_id,))
            self._db.execute(
                "UPDATE sessions SET summary='', archived_turns=0, updated_at=? WHERE session_id=?",
                (_now(), session_id))
            self._db.commit()

    def delete_session(self, user_id: str, session_id: str) -> None:
        with self._lock:
            self.clear_session(user_id, session_id)
            self._db.execute("DELETE FROM sessions WHERE session_id=?", (session_id,))
            self._db.commit()

    # ---------------------------------------------------------------- messages
    def add_message(
        self, user_id: str, session_id: str, role: str, content: str, *,
        tokens: int = 0, sources: list | None = None, tool_calls: list | None = None,
    ) -> int:
        with self._lock:
            self._assert_owner(user_id, session_id)
            cur = self._db.execute(
                "INSERT INTO messages (session_id,user_id,role,content,sources_json,tool_calls_json,tokens,ts) "
                "VALUES (?,?,?,?,?,?,?,?)",
                (session_id, user_id, role, content, json.dumps(sources or [], default=str),
                 json.dumps(tool_calls or [], default=str), tokens, _now()))
            self._db.execute("UPDATE sessions SET updated_at=? WHERE session_id=?", (_now(), session_id))
            self._db.commit()
            if cur.lastrowid is None:  # cannot happen for an INSERT; keeps the type honest
                raise SessionError("Message was not stored")
            return int(cur.lastrowid)

    def messages(
        self, user_id: str, session_id: str, *, archived: bool | None = None, limit: int | None = None
    ) -> list[StoredMessage]:
        with self._lock:
            self._assert_owner(user_id, session_id)
            q = "SELECT id,session_id,role,content,sources_json,tool_calls_json,tokens,archived,ts " \
                "FROM messages WHERE session_id=?"
            args: list[Any] = [session_id]
            if archived is not None:
                q += " AND archived=?"
                args.append(int(archived))
            q += " ORDER BY id DESC" if limit else " ORDER BY id ASC"
            if limit:
                q += " LIMIT ?"
                args.append(limit)
            rows = self._db.execute(q, args).fetchall()
        if limit:
            rows = rows[::-1]
        return [StoredMessage(id=r[0], session_id=r[1], role=r[2], content=r[3],
                              sources=json.loads(r[4]), tool_calls=json.loads(r[5]),
                              tokens=r[6], archived=bool(r[7]), timestamp=r[8]) for r in rows]

    def archive_messages(self, user_id: str, session_id: str, ids: list[int], turns: int) -> None:
        with self._lock:
            self._assert_owner(user_id, session_id)
            self._db.executemany("UPDATE messages SET archived=1 WHERE id=? AND session_id=?",
                                 [(i, session_id) for i in ids])
            self._db.execute("UPDATE sessions SET archived_turns=archived_turns+? WHERE session_id=?",
                             (turns, session_id))
            self._db.commit()

    # --------------------------------------------------------------- summaries
    def save_summary(
        self, user_id: str, session_id: str, text: str, embedding: list[float], turns_covered: int
    ) -> None:
        with self._lock:
            self._assert_owner(user_id, session_id)
            vec = np.asarray(embedding, dtype=np.float32).tobytes()
            self._db.execute(
                "INSERT OR REPLACE INTO summaries (session_id,user_id,text,embedding,turns_covered,ts) "
                "VALUES (?,?,?,?,?,?)", (session_id, user_id, text, vec, turns_covered, _now()))
            self._db.execute("UPDATE sessions SET summary=? WHERE session_id=?", (text, session_id))
            self._db.commit()

    def search_summaries(
        self, user_id: str, query_vec: list[float], *, top_k: int, min_similarity: float,
        exclude_session: str | None = None,
    ) -> list[SummaryHit]:
        """Cosine search over *this user's* summaries only."""
        with self._lock:
            rows = self._db.execute(
                "SELECT session_id,text,embedding,ts FROM summaries WHERE user_id=?", (user_id,)
            ).fetchall()
        if not rows:
            return []
        q = np.asarray(query_vec, dtype=np.float32)
        qn = float(np.linalg.norm(q)) or 1.0
        hits = []
        for sid, text, blob, ts in rows:
            if sid == exclude_session:
                continue
            v = np.frombuffer(blob, dtype=np.float32)
            if v.shape != q.shape:
                continue
            sim = float(np.dot(q, v) / (qn * (float(np.linalg.norm(v)) or 1.0)))
            if sim >= min_similarity:
                hits.append(SummaryHit(session_id=sid, text=text, similarity=sim, timestamp=ts))
        return sorted(hits, key=lambda h: -h.similarity)[:top_k]
