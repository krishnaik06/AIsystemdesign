from typing import TypedDict

from langchain_core.documents import Document


class RAGState(TypedDict, total=False):
    """The shared "notebook" every node reads from and writes to.

    A node returns only the keys it changes, and LangGraph merges them in.
    """

    question: str  # filled by the caller
    documents: list[Document]  # filled by the "retrieve" node
    answer: str  # filled by the "generate" node
