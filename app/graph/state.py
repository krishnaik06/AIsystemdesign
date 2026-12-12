from typing import Literal, TypedDict

from langchain_core.documents import Document
from langchain_core.messages import BaseMessage

from app.retrieval.filters import Filters


class ChatState(TypedDict, total=False):
    """The shared "notebook" every node reads from and writes to.

    A node returns only the keys it changes, and LangGraph merges them in.
    """

    question: str  # filled by the caller: the user's latest message
    history: list[BaseMessage]  # filled by the caller: earlier turns of the conversation
    filters: Filters  # optional, from the caller: search only matching chunks
    route: Literal["documents", "chat"]  # filled by the "route" node
    documents: list[Document]  # filled by the "retrieve" node (empty for chat)
    answer: str  # filled by the "chat" or "generate" node
