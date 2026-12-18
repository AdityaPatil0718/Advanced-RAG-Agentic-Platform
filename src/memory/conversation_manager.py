"""Short-term + long-term conversational memory."""

from __future__ import annotations

from pydantic import BaseModel, Field

from src.config.app_config import MemoryConfig
from src.core.interfaces import Embedder
from src.core.tokenizer import count_tokens
from src.memory.memory_retriever import MemoryRetriever
from src.memory.memory_store import MemoryStore, StoredMessage
from src.memory.memory_summarizer import MemorySummarizer
from src.monitoring.logger import logger
from src.monitoring.metrics_collector import metrics


class MemoryContext(BaseModel):
    history: str = ""  # recent turns (short-term)
    session_summary: str = ""  # rolling summary of archived turns of this session
    related: list[str] = Field(default_factory=list)  # summaries from other sessions
    related_sessions: list[str] = Field(default_factory=list)

    @property
    def memory_text(self) -> str:
        parts = []
        if self.session_summary:
            parts.append(f"Earlier in this conversation: {self.session_summary}")
        for sid, text in zip(self.related_sessions, self.related, strict=False):
            parts.append(f"From a previous conversation ({sid[:8]}): {text}")
        return "\n".join(parts)

    @property
    def fingerprint(self) -> str:
        return f"{self.history}||{self.memory_text}"


def format_messages(msgs: list[StoredMessage]) -> str:
    return "\n".join(f"{m.role.capitalize()}: {m.content}" for m in msgs)


class ConversationManager:
    def __init__(
        self,
        store: MemoryStore,
        summarizer: MemorySummarizer,
        embedder: Embedder,
        config: MemoryConfig,
    ) -> None:
        self.store = store
        self.summarizer = summarizer
        self.embedder = embedder
        self.retriever = MemoryRetriever(store, embedder)
        self.config = config

    def start_session(self, user_id: str, session_id: str | None = None) -> str:
        return self.store.create_session(user_id, session_id)

    def record_turn(
        self, user_id: str, session_id: str, question: str, answer: str,
        sources: list | None = None, tool_calls: list | None = None,
    ) -> None:
        self.store.add_message(user_id, session_id, "user", question, tokens=count_tokens(question))
        self.store.add_message(
            user_id, session_id, "assistant", answer, tokens=count_tokens(answer),
            sources=sources, tool_calls=tool_calls,
        )

    async def build_context(self, user_id: str, session_id: str, query: str) -> MemoryContext:
        if not self.config.enabled:
            return MemoryContext()
        info = self.store.get_session(user_id, session_id)
        recent = self.store.messages(
            user_id, session_id, archived=False, limit=self.config.prompt_recent_turns * 2
        ) if self.config.prompt_recent_turns else []
        ctx = MemoryContext(history=format_messages(recent), session_summary=info.summary)
        try:
            hits = await self.retriever.retrieve(
                user_id, session_id, query, self.config.memory_top_k, self.config.memory_min_similarity
            )
            ctx.related = [h.text for h in hits]
            ctx.related_sessions = [h.session_id for h in hits]
        except Exception as exc:  # memory retrieval is optional context; never block answering
            metrics.record_error("memory.retrieve", str(exc))
            logger.warning("Memory retrieval failed", error=str(exc)[:120])
        return ctx

    async def maybe_summarize(self, user_id: str, session_id: str) -> bool:
        """Archive older turns into the rolling summary once the threshold is exceeded."""
        if not self.config.enabled:
            return False
        live = self.store.messages(user_id, session_id, archived=False)
        if sum(m.tokens or count_tokens(m.content) for m in live) <= self.config.summarize_threshold_tokens:
            return False
        keep = self.config.keep_recent_turns * 2
        old = live[:-keep] if keep < len(live) else []
        if not old:
            return False
        info = self.store.get_session(user_id, session_id)
        try:
            summary = await self.summarizer.summarize(info.summary, format_messages(old))
            vec = await self.embedder.embed(summary)
        except Exception as exc:  # nothing is archived on failure, so no history is lost
            metrics.record_error("memory.summarize", str(exc))
            logger.warning("Summarization failed; history kept unarchived", error=str(exc)[:120])
            return False
        turns = sum(1 for m in old if m.role == "user")
        self.store.save_summary(user_id, session_id, summary, vec, info.archived_turns + turns)
        self.store.archive_messages(user_id, session_id, [m.id for m in old], turns)
        metrics.incr("memory.summaries")
        return True

    def clear(self, user_id: str, session_id: str) -> None:
        self.store.clear_session(user_id, session_id)
