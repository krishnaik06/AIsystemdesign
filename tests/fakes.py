"""Section 13: every fake the tests use, in ONE place.

This is the payoff of coding against LangChain's base classes. The app never asks for
"ChatOpenAI" or "OpenAIEmbeddings": it asks for a BaseChatModel, an Embeddings, a
VectorStore, a BaseRetriever. Anything that fits the base class drops in, so a test can
swap the paid, slow, random parts for free, fast, repeatable ones:

    real                      fake here               what the fake keeps
    ChatOpenAI                ScriptedLLM             the replies, in order; what it was asked
                              RuleLLM                 a reply chosen by what the prompt says
    OpenAIEmbeddings          KeywordEmbeddings       similar words → similar vectors
    the hybrid retriever      FixedRetriever          the passages; the queries it got
    Tavily / DuckDuckGo       FakeWeb                 one result page, or an error

A fake is only useful if it behaves like the real thing on what your code relies on.
tests/test_contracts.py runs the SAME checks on a fake and on the real provider.
"""

import hashlib
import json
import math
import re
from typing import Any

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.retrievers import BaseRetriever
from pydantic import Field

from app.tools.web import WebSearchError, web_document


# ---------------------------------------------------------------
# What an LLM replies, written the way the app expects it
# ---------------------------------------------------------------
def answer_json(answer: str, *citations: tuple[int, str], answerable: bool = True) -> str:
    """A RagAnswer as JSON: answer_json("24 days [1].", (1, "24 days"))."""
    return json.dumps({"answerable": answerable, "answer": answer,
                       "citations": [{"passage": n, "quote": q} for n, q in citations]})


def grades_json(*relevant: int, reason: str = "checked") -> str:
    """The grader's reply (Section 9): which passages help."""
    return json.dumps({"reason": reason, "relevant": list(relevant)})


def tool_call(name: str, call_id: str = "c1", **args) -> AIMessage:
    """An AI message that asks for one tool call (the agent, Section 9)."""
    return AIMessage("", tool_calls=[{"name": name, "args": args, "id": call_id}])


# ---------------------------------------------------------------
# Chat models
# ---------------------------------------------------------------
class NetworkBlocked(RuntimeError):
    """A unit test tried to reach another machine (tests/conftest.py blocks it)."""


class OutOfReplies(AssertionError):
    """The code asked the model more often than the test expected."""


def message_text(messages: list[BaseMessage]) -> str:
    return "\n".join(f"{m.type}: {m.content}" for m in messages)


class ScriptedLLM(BaseChatModel):
    """Replies with `replies`, one per call, in order, and records every call.

        llm = ScriptedLLM(replies=["documents", answer_json("24 days [1].")])

    A reply may be text, an AIMessage (tool calls) or an exception, which is RAISED:
    a timeout on the first call, an answer on the second.

    Why not LangChain's FakeListChatModel? When it runs out of replies it starts over at
    the first one, silently. A graph that calls the model one time too many then gets a
    wrong reply instead of a failed test. This one fails, and says what it was asked.

    Like the other fakes, it has no structured output (NotImplementedError), so the app
    falls back to its lenient text parsers: the JSON replies above.
    """

    replies: list[Any]
    calls: list[list[BaseMessage]] = Field(default_factory=list)
    tools: list = Field(default_factory=list)  # what bind_tools was given (the agent)

    def _generate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
        if len(self.calls) >= len(self.replies):
            raise OutOfReplies(
                f"call {len(self.calls) + 1}, but the script has {len(self.replies)} "
                f"replies. It was asked:\n{message_text(messages)[-600:]}")
        self.calls.append(messages)
        reply = self.replies[len(self.calls) - 1]
        if isinstance(reply, BaseException):
            raise reply
        message = reply if isinstance(reply, AIMessage) else AIMessage(str(reply))
        return ChatResult(generations=[ChatGeneration(message=message)])

    def bind_tools(self, tools, **kwargs):
        self.tools = list(tools)
        return self  # the tool calls themselves are in the script

    def with_structured_output(self, schema, **kwargs):
        raise NotImplementedError

    @property
    def prompts(self) -> list[str]:
        """What the model was shown, one string per call."""
        return [message_text(m) for m in self.calls]

    @property
    def unused(self) -> int:
        """Replies the code never asked for: often a sign a step was skipped."""
        return len(self.replies) - len(self.calls)

    @property
    def _llm_type(self) -> str:
        return "scripted"


class RuleLLM(BaseChatModel):
    """Picks its reply by what the prompt CONTAINS: rules = [(text, reply), ...].

    For tests where the order of the calls is not the point (a whole API request, many
    requests in threads). The first rule whose text is in the prompt wins.
    """

    rules: list[tuple[str, str]]
    default: str = answer_json("Here is what I found.")
    calls: int = 0

    def _generate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
        self.calls += 1
        prompt = message_text(messages)
        reply = next((r for text, r in self.rules if text in prompt), self.default)
        return ChatResult(generations=[ChatGeneration(message=AIMessage(reply))])

    def with_structured_output(self, schema, **kwargs):
        raise NotImplementedError

    @property
    def _llm_type(self) -> str:
        return "rules"


# ---------------------------------------------------------------
# Embeddings
# ---------------------------------------------------------------
STOPWORDS = frozenset({
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "do", "does", "for", "from", "has",
    "have", "how", "i", "in", "is", "it", "its", "many", "may", "much", "my", "of", "on", "or",
    "our", "per", "the", "their", "there", "this", "to", "was", "we", "what", "when", "where",
    "which", "who", "will", "with", "you", "your",
})


def words(text: str) -> list[str]:
    """Lowercase words, without stopwords, with a plural 's' removed: 'Offices' → 'office'."""
    found = re.findall(r"[a-z0-9]+", text.lower())
    return [w[:-1] if len(w) > 3 and w.endswith("s") and not w.endswith("ss") else w
            for w in found if w not in STOPWORDS]


class KeywordEmbeddings(Embeddings):
    """Bag-of-words vectors: texts that share words point the same way.

    LangChain's DeterministicFakeEmbedding gives every text a RANDOM vector (seeded by the
    text). It is repeatable, but "parking" is no closer to "Is there parking?" than to
    "dress code", so a test can't check which chunk is found FIRST.
    Here each word adds 1 to one of `size` slots (picked by a hash), and the vector is
    scaled to length 1. Cosine similarity then measures shared words, so ranking tests mean
    something, with no network and no cost.

    What it does NOT know: meaning. "PTO" and "paid leave" share no word, so they are
    far apart here and close with a real model. Tests that need synonyms are live tests.
    """

    def __init__(self, size: int = 256):
        self.size = size

    def slot(self, word: str) -> int:
        return int.from_bytes(hashlib.blake2b(word.encode(), digest_size=4).digest()) % self.size

    def embed_query(self, text: str) -> list[float]:
        vector = [0.0] * self.size
        for word in words(text):
            vector[self.slot(word)] += 1.0
        norm = math.sqrt(sum(v * v for v in vector))
        if norm == 0:  # no words at all: any fixed direction (a zero vector breaks cosine)
            vector[0], norm = 1.0, 1.0
        return [v / norm for v in vector]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self.embed_query(t) for t in texts]


def cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    return dot / (math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b)))


# ---------------------------------------------------------------
# Retrieval and tools
# ---------------------------------------------------------------
class FixedRetriever(BaseRetriever):
    """Finds the same passages for every query, and remembers the queries.

    For tests about generation, routing or the API, where search is not the point."""

    documents: list[Document] = Field(default_factory=list)
    queries: list[str] = Field(default_factory=list)

    def _get_relevant_documents(self, query, *, run_manager):
        self.queries.append(query)
        return self.documents


def passages(*texts: str, source: str = "handbook.md", section: str = "Leave") -> list[Document]:
    return [Document(t, metadata={"source": source, "section": section}) for t in texts]


class FakeWeb:
    """A web search with no network: one page per query, or an error."""

    name = "fake-web"

    def __init__(self, fail: bool = False):
        self.fail, self.queries = fail, []

    def search(self, query: str, k: int) -> list[Document]:
        self.queries.append(query)
        if self.fail:
            raise WebSearchError("rate limited")
        return [web_document("Berlin weather", "https://example.com/weather",
                             "Berlin: 4°C and cloudy today.")]
