"""
Query transformations: the user's question is not always the best SEARCH query.

| QUERY_TRANSFORM | Fixes                                | Search queries                         |
|-----------------|--------------------------------------|----------------------------------------|
| none            | nothing                              | the question as typed                  |
| rewrite         | follow-ups: "and in Berlin?"         | "Is there car parking in Berlin?"      |
| multi-query     | vocabulary mismatch: "PTO"           | the question + 3 rephrasings           |
| hyde            | short questions vs long documents    | the question + a made-up answer        |
| decompose       | multi-part questions                 | one sub-question per part              |

Every mode except "none" first rewrites follow-ups into standalone questions (only when
there IS a conversation, so a first question costs no extra LLM call). The retrieve node
then searches with every query and merges the results with Reciprocal Rank Fusion.
"""

import re
from collections.abc import Callable

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import BaseMessage
from langchain_core.output_parsers import StrOutputParser

from app.generation.generator import recent
from app.generation.prompts import (
    DECOMPOSE_PROMPT,
    HYDE_PROMPT,
    MULTI_QUERY_PROMPT,
    REWRITE_PROMPT,
)

MAX_QUERIES = 4  # each query is one more search: keep it bounded


def lines(text: str) -> list[str]:
    """One query per line, without list markers like "1." or "-"."""
    cleaned = (re.sub(r"^\s*(?:\d+[.)]|[-*•])\s*", "", line).strip() for line in text.splitlines())
    return [line for line in cleaned if line]


def unique(queries: list[str]) -> list[str]:
    seen, result = set(), []
    for q in queries:
        if q.lower() not in seen:
            seen.add(q.lower())
            result.append(q)
    return result[:MAX_QUERIES]


def standalone_question(
    llm: BaseChatModel, question: str, history: list[BaseMessage] | None
) -> str:
    """'Can I carry them forward?' + history → 'Can I carry unused paid leave days forward?'"""
    if not history:
        return question  # nothing to resolve: save an LLM call
    chain = REWRITE_PROMPT | llm | StrOutputParser()
    return chain.invoke({"question": question, "history": recent(history)}).strip() or question


def multi_query(llm: BaseChatModel, question: str) -> list[str]:
    chain = MULTI_QUERY_PROMPT | llm | StrOutputParser()
    return unique([question, *lines(chain.invoke({"question": question, "n": 3}))])


def hyde(llm: BaseChatModel, question: str) -> list[str]:
    """HyDE: an answer-shaped passage is closer (as a vector) to real answers than a question."""
    chain = HYDE_PROMPT | llm | StrOutputParser()
    return [question, chain.invoke({"question": question}).strip()]


def decompose(llm: BaseChatModel, question: str) -> list[str]:
    chain = DECOMPOSE_PROMPT | llm | StrOutputParser()
    return unique(lines(chain.invoke({"question": question, "n": 3}))) or [question]


EXPANSIONS: dict[str, Callable[[BaseChatModel, str], list[str]]] = {
    "rewrite": lambda llm, question: [question],
    "multi-query": multi_query,
    "hyde": hyde,
    "decompose": decompose,
}


def transform_query(
    llm: BaseChatModel, question: str, history: list[BaseMessage] | None, mode: str
) -> tuple[str, list[str]]:
    """Return (the standalone question, the search queries to run)."""
    if mode == "none":
        return question, [question]
    if mode not in EXPANSIONS:
        raise ValueError(f"Unknown query transform {mode!r} (choose from none, {list(EXPANSIONS)})")
    standalone = standalone_question(llm, question, history)
    return standalone, EXPANSIONS[mode](llm, standalone)
