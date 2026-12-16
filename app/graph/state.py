import operator
from typing import Annotated, Literal, TypedDict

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
    # (Section 11: the API adds the user's scope, {"tenant": ..., "group": [...]})
    routes: list[str]  # Section 11, optional: the routes this user may take (None = all)
    # filled by "route" (Section 9: four routes), or "agent" when the agent decided
    route: Literal["documents", "database", "web", "chat", "agent", "blocked"]
    search_question: str  # filled by "transform": the question, made standalone
    queries: list[str]  # filled by "transform" (or "retry"): what to search for
    documents: list[Document]  # the passages: from the documents, the web or the database
    answer: str  # filled by the "chat" or "generate" node
    answerable: bool  # "generate": False when the passages don't contain the answer
    citations: list[dict]  # "generate": passage, source, quote, verified (Section 5)

    # ---- Section 9: agentic RAG ----
    attempts: int  # "retrieve": how many times the documents were searched
    grade: dict  # "grade": {"relevant": 1, "total": 4, "reason": "..."}
    sql: str  # "database": the query that was run
    # Annotated[..., operator.add] is a REDUCER: a node returns only its NEW items and
    # LangGraph appends them to the list, instead of replacing it.
    actions: Annotated[list[str], operator.add]  # what happened, step by step (UI, CLI)
    scratchpad: Annotated[list[BaseMessage], operator.add]  # the agent's calls + results

    # ---- Section 14: guardrails ----
    guard: dict  # "guard_input": {"blocked": None or "injection"..., "reason", "by"}
    warnings: list[str]  # "guard_output": what it took out, and grounding problems

    # ---- Section 15: performance ----
    cache: dict  # "cache_lookup": {"hit": None, "exact" or "semantic", "question", "similarity"}
    model: str  # "generate": the model that wrote the answer (model routing)
