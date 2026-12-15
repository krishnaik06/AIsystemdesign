"""Every LLM call in DocuMind: one small function each, built as prompt | llm | parser."""

import base64
import re
from typing import Literal

from langchain_core.documents import Document
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import Runnable, RunnableLambda
from langchain_core.utils.json import parse_json_markdown
from pydantic import BaseModel, Field, ValidationError

from app.generation.prompts import (
    CHAT_PROMPT,
    DESCRIBE_IMAGE,
    GRADE_PROMPT,
    RETRY_PROMPT,
    ROUTER_PROMPT,
    SQL_PROMPT,
    SUMMARY_PROMPT,
    format_context,
    get_prompt,
)

HISTORY_LIMIT = 10  # only the last 10 messages go into the prompt (keeps prompts small)
NO_ANSWER = "I don't know based on the documents."

# Section 9: two more places to look. ("agent": the agent decided, not the router.)
Route = Literal["documents", "database", "web", "chat"]
ROUTES: tuple[Route, ...] = ("documents", "database", "web", "chat")


def recent(history: list[BaseMessage] | None) -> list[BaseMessage]:
    """The last HISTORY_LIMIT messages. A leading summary (Section 8) is always kept."""
    history = history or []
    if history and isinstance(history[0], SystemMessage):
        return [history[0], *history[1:][-HISTORY_LIMIT:]]
    return history[-HISTORY_LIMIT:]


def classify_question(
    llm: BaseChatModel, question: str, history: list[BaseMessage] | None = None
) -> Route:
    """Ask the LLM where to look: documents, database, web, or nowhere (chat)."""
    chain = ROUTER_PROMPT | llm | StrOutputParser()
    reply = chain.invoke({"question": question, "history": recent(history)}).strip().lower()
    # When unsure, search the documents: an extra search is safer than a made-up answer.
    return next((route for route in ROUTES if reply.startswith(route)), "documents")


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


# ---------------------------------------------------------------
# Section 9: corrective RAG and text-to-SQL
# ---------------------------------------------------------------
class Grades(BaseModel):
    """Which passages help answer the question (corrective RAG)."""

    reason: str = Field(description="One short sentence: why these passages, or why none")
    relevant: list[int] = Field(description="Numbers of the passages that help; [] if none")


def parse_grades(text: str) -> Grades:
    """JSON if the reply is JSON; otherwise every number in it is a relevant passage."""
    try:
        return Grades.model_validate(parse_json_markdown(text))
    except (ValueError, ValidationError):
        return Grades(reason=text.strip()[:200],
                      relevant=[int(n) for n in re.findall(r"\d+", text)])


def grade_documents(llm: BaseChatModel, question: str, documents: list[Document]) -> Grades:
    """ONE call grades every passage (not one call each): cheaper, and just as good for
    the 4-8 passages that reach this step."""
    try:
        chain = GRADE_PROMPT | llm.with_structured_output(Grades, method="json_schema")
    except NotImplementedError:  # fake models in the tests
        chain = GRADE_PROMPT | llm | StrOutputParser() | RunnableLambda(parse_grades)
    grades = chain.invoke({"question": question, "context": format_context(documents)})
    grades.relevant = sorted({n for n in grades.relevant if 1 <= n <= len(documents)})
    return grades


def retry_query(llm: BaseChatModel, question: str, tried: list[str]) -> str:
    """A different search query, after the last one found nothing relevant."""
    chain = RETRY_PROMPT | llm | StrOutputParser()
    reply = chain.invoke({"question": question, "tried": "\n".join(f"- {q}" for q in tried)})
    return reply.strip().strip('"').splitlines()[0].strip() if reply.strip() else question


def write_sql(llm: BaseChatModel, question: str, schema: str, feedback: str = "") -> str:
    """Text-to-SQL: the question + the schema → one SELECT ("NONE" if it can't be done).
    feedback: the previous query and its error, so the model can fix it."""
    chain = SQL_PROMPT | llm | StrOutputParser()
    reply = chain.invoke({"question": question, "schema": schema, "feedback": feedback})
    fenced = re.search(r"```(?:sql)?\s*(.*?)```", reply, re.DOTALL | re.IGNORECASE)
    return (fenced.group(1) if fenced else reply).strip()


# ---------------------------------------------------------------
# Section 10: multi-modal ingestion
# ---------------------------------------------------------------
def describe_image(llm: BaseChatModel, image: bytes, mime: str, context: str) -> str:
    """A vision model reads the image and writes what it shows. "" = nothing worth keeping.

    The image travels inside the message as a data URL ("data:image/png;base64,...").
    It is the same chat model API: a message's content can be a LIST of parts,
    text and images."""
    url = f"data:{mime};base64,{base64.b64encode(image).decode('ascii')}"
    message = HumanMessage(content=[
        {"type": "text", "text": DESCRIBE_IMAGE.human.format(context=context)},
        {"type": "image_url", "image_url": {"url": url}},
    ])
    reply = llm.invoke([SystemMessage(DESCRIBE_IMAGE.system), message])
    text = reply.content if isinstance(reply.content, str) else str(reply.content)
    return "" if text.strip().upper().startswith("SKIP") else text.strip()
