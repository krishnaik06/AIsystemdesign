"""Every LLM call in DocuMind: one small function each, built as prompt | llm | parser."""

import re
from typing import Literal

from langchain_core.documents import Document
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import BaseMessage, SystemMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import Runnable, RunnableLambda
from langchain_core.utils.json import parse_json_markdown
from pydantic import BaseModel, Field, ValidationError

from app.generation.prompts import (
    CHAT_PROMPT,
    ROUTER_PROMPT,
    SUMMARY_PROMPT,
    format_context,
    get_prompt,
)

HISTORY_LIMIT = 10  # only the last 10 messages go into the prompt (keeps prompts small)
NO_ANSWER = "I don't know based on the documents."

Route = Literal["documents", "chat"]


def recent(history: list[BaseMessage] | None) -> list[BaseMessage]:
    """The last HISTORY_LIMIT messages. A leading summary (Section 8) is always kept."""
    history = history or []
    if history and isinstance(history[0], SystemMessage):
        return [history[0], *history[1:][-HISTORY_LIMIT:]]
    return history[-HISTORY_LIMIT:]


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


# ---------------------------------------------------------------
# The cited answer (Section 5): a structured object, not free text
# ---------------------------------------------------------------
class Citation(BaseModel):
    passage: int = Field(description="The number of the context passage, e.g. 2 for [2]")
    quote: str = Field(description="A short quote copied exactly from that passage")


class RagAnswer(BaseModel):
    """An answer to a question about the company documents."""

    # Field order matters: the model writes them in this order. Deciding "answerable"
    # first makes it commit to whether the context has the answer before writing one.
    answerable: bool = Field(
        description="True if the context answers the question fully or partly")
    answer: str = Field(
        description=f"The answer in Markdown, citing passages like [1]. If not answerable: "
                    f"{NO_ANSWER!r}")
    citations: list[Citation] = Field(description="One entry for each passage used")


def answer_chain(llm: BaseChatModel, prompt) -> Runnable:
    """prompt → model → RagAnswer.

    OpenAI models support structured output: the API itself guarantees JSON that fits
    RagAnswer's schema. Models without it (and the fake models in the tests) get a
    lenient parser instead: JSON if the reply is JSON, otherwise the reply as plain text.
    """
    try:
        return prompt | llm.with_structured_output(RagAnswer, method="json_schema")
    except NotImplementedError:
        return prompt | llm | StrOutputParser() | RunnableLambda(parse_answer)


def parse_answer(text: str) -> RagAnswer:
    """Read a reply that should be RagAnswer JSON; plain text still becomes a RagAnswer."""
    try:
        return RagAnswer.model_validate(parse_json_markdown(text))
    except (ValueError, ValidationError):  # not JSON: keep the text, find the [n] markers
        numbers = dict.fromkeys(int(n) for n in re.findall(r"\[(\d+)\]", text))
        return RagAnswer(
            answerable=not text.strip().startswith(NO_ANSWER[:12]),  # "I don't know"
            answer=text,
            citations=[Citation(passage=n, quote="") for n in numbers],
        )


def summarize_conversation(llm: BaseChatModel, summary: str, messages: list[BaseMessage]) -> str:
    """Section 8: the running summary so far + older messages → one updated summary."""
    text = "\n".join(f"{'User' if m.type == 'human' else 'Assistant'}: {m.content}"
                     for m in messages)
    chain = SUMMARY_PROMPT | llm | StrOutputParser()
    return chain.invoke({"summary": summary or "(none yet)", "messages": text}).strip()


def generate_answer(
    llm: BaseChatModel,
    question: str,
    documents: list[Document],
    history: list[BaseMessage] | None = None,
    prompt_version: str = "latest",
) -> RagAnswer:
    """Answer from the numbered context chunks, with citations (prompts/rag_answer.*.yaml)."""
    chain = answer_chain(llm, get_prompt("rag_answer", prompt_version))
    return chain.invoke(
        {"context": format_context(documents), "question": question, "history": recent(history)}
    )
