"""Every LLM call in DocuMind: one small function each, built as prompt | llm | parser."""

from typing import Literal

from langchain_core.documents import Document
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import BaseMessage
from langchain_core.output_parsers import StrOutputParser

from app.generation.prompts import CHAT_PROMPT, RAG_PROMPT, ROUTER_PROMPT, format_context

HISTORY_LIMIT = 10  # only the last 10 messages go into the prompt (keeps prompts small)

Route = Literal["documents", "chat"]


def recent(history: list[BaseMessage] | None) -> list[BaseMessage]:
    return (history or [])[-HISTORY_LIMIT:]


def classify_question(
    llm: BaseChatModel, question: str, history: list[BaseMessage] | None = None
) -> Route:
    """Ask the LLM: does this message need the documents, or can it be answered directly?"""
    chain = ROUTER_PROMPT | llm | StrOutputParser()
    reply = chain.invoke({"question": question, "history": recent(history)})
    # When unsure, search the documents: an extra search is safer than a made-up answer.
    return "chat" if reply.strip().lower().startswith("chat") else "documents"


def chat_reply(llm: BaseChatModel, question: str, history: list[BaseMessage] | None = None) -> str:
    """A direct reply without documents: small talk and general-knowledge questions."""
    chain = CHAT_PROMPT | llm | StrOutputParser()
    return chain.invoke({"question": question, "history": recent(history)})


def generate_answer(
    llm: BaseChatModel,
    question: str,
    documents: list[Document],
    history: list[BaseMessage] | None = None,
) -> str:
    """Answer from the numbered context chunks, citing them."""
    chain = RAG_PROMPT | llm | StrOutputParser()  # prompt → model → plain string
    return chain.invoke(
        {"context": format_context(documents), "question": question, "history": recent(history)}
    )
