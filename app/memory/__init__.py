"""
Section 8: conversational memory.

    store.py          where conversations are kept: memory · sqlite · redis · postgres
    context.py        which part of a conversation goes into the prompt (and in what order)
    conversation.py   ConversationMemory: load, history, remember, compact

Short-term memory is THIS conversation: its latest messages word for word, plus a
summary of the older ones. (Long-term memory, facts about the user kept across
conversations, is a different store with its own risks: see the section README.)
"""

from app.memory.conversation import ConversationMemory, SessionNotFound
from app.memory.store import Session, SessionStore, get_session_store

__all__ = ["ConversationMemory", "Session", "SessionNotFound", "SessionStore",
           "get_session_store"]
