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
    # (Section 8: from the session: a summary of older turns + the latest ones, in budget)
    filters: Filters  # optional, from the caller: search only matching chunks
    route: Literal["documents", "chat"]  # filled by the "route" node
    search_question: str  # filled by "transform": the question, made standalone
    queries: list[str]  # filled by "transform": what to search for (1 or more)
    documents: list[Document]  # "retrieve": candidates; "rerank": the best top_k (chat: [])
    answer: str  # filled by the "chat" or "generate" node
    answerable: bool  # "generate": False when the documents don't contain the answer
    citations: list[dict]  # "generate": passage, source, quote, verified (Section 5)
