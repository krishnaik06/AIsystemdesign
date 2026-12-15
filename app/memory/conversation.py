"""
ConversationMemory: everything the chat needs from memory, in four calls.

    session = memory.load(session_id)        the stored conversation (or SessionNotFound)
    history = memory.history(session)        what goes into the prompt (context.py)
    memory.remember(session_id, q, answer)   store the new turn
    memory.compact(session_id)               long conversation? summarize the oldest part

The API and the CLI both use it, so they remember in exactly the same way.
"""

import logging
import threading

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import BaseMessage

from app.config import Settings
from app.generation.generator import summarize_conversation
from app.memory.context import context_window, to_messages
from app.memory.store import Session, SessionStore, StoredMessage, get_session_store

log = logging.getLogger("documind.memory")


class SessionNotFound(LookupError):
    """No session with this id: never created, deleted, or expired (Redis TTL)."""


class ConversationMemory:
    def __init__(self, store: SessionStore, llm: BaseChatModel | None = None, *,
                 max_tokens: int = 1500, summarize_after: int = 10, keep_recent: int = 4):
        self.store, self.llm = store, llm  # no llm: never summarize, only trim
        self.max_tokens = max_tokens
        self.summarize_after, self.keep_recent = summarize_after, keep_recent
        self._compacting = threading.Lock()

    @classmethod
    def from_settings(cls, settings: Settings, llm: BaseChatModel | None) -> "ConversationMemory":
        return cls(get_session_store(settings), llm, max_tokens=settings.history_max_tokens,
                   summarize_after=settings.summarize_after, keep_recent=settings.keep_recent)

    def start(self, title: str = "", owner: str = "") -> Session:
        return self.store.create(title, owner)

    def load(self, session_id: str) -> Session:
        session = self.store.get(session_id)
        if session is None:
            raise SessionNotFound(session_id)
        return session

    def history(self, session: Session) -> list[BaseMessage]:
        return context_window(session, self.max_tokens)

    def remember(self, session_id: str, question: str, answer: str) -> None:
        self.store.append(session_id, [StoredMessage("user", question),
                                       StoredMessage("assistant", answer)])

    def unsummarized(self, session: Session) -> int:
        return len(session.messages) - session.summarized

    def compact(self, session_id: str) -> bool:
        """Fold the oldest unsummarized messages into the summary, if there are too many.

        Called AFTER the answer is sent (the user doesn't wait for it). Returns True if it
        summarized. If two run at once, the second just skips: the next turn catches up.
        """
        if self.llm is None or not self._compacting.acquire(blocking=False):
            return False
        try:
            session = self.store.get(session_id)
            if session is None or self.unsummarized(session) <= self.summarize_after:
                return False
            upto = len(session.messages) - self.keep_recent  # keep the latest word for word
            older = to_messages(session.messages[session.summarized:upto])
            summary = summarize_conversation(self.llm, session.summary, older)
            self.store.set_summary(session_id, summary, upto)
            log.info("session %s: summarized %d messages", session_id[:8], len(older))
            return True
        finally:
            self._compacting.release()
