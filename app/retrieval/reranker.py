"""
Reranking: fetch many candidates cheaply, then score each one CAREFULLY and keep the best.

    retrieve (fast, approximate)            rerank (slower, precise)
    20 candidates ────────────────────────► best 4 ──► the LLM

Why is the reranker more precise? A vector search compares two vectors made SEPARATELY
(the question's and the chunk's). A reranker reads the question and the chunk TOGETHER,
so it can tell "mentions parking" from "answers the parking question".

Two rerankers, one factory (pick with RERANKER in .env):

| RERANKER      | How it scores                         | Cost                         |
|---------------|---------------------------------------|------------------------------|
| llm           | OpenAI rates every candidate 0–10     | one LLM call per question    |
| cross-encoder | a small local model (sentence-        | free per question, but a     |
|               | transformers), made for this job      | ~100 MB download + CPU time  |
| none          | keep the first top_k candidates       | free                         |
"""

import importlib.util
import re
from functools import lru_cache
from typing import Protocol

from langchain_core.documents import Document
from langchain_core.language_models import BaseChatModel
from langchain_core.output_parsers import StrOutputParser

from app.config import Settings
from app.generation.prompts import RERANK_PROMPT

PASSAGE_CHARS = 700  # each candidate is cut to this length in the prompt (keeps it small)


class Reranker(Protocol):
    def rerank(self, question: str, documents: list[Document], top_n: int) -> list[Document]:
        """Return the `top_n` most relevant documents, best first."""
        ...


def with_score(doc: Document, score: float) -> Document:
    return Document(page_content=doc.page_content, id=doc.id,
                    metadata={**doc.metadata, "rerank_score": round(float(score), 3)})


def best_first(documents: list[Document], scores: list[float], top_n: int) -> list[Document]:
    ranked = sorted(zip(scores, range(len(documents)), strict=True), reverse=True)
    return [with_score(documents[i], score) for score, i in ranked[:top_n]]


# ---------------------------------------------------------------
# 1. LLM reranker: OpenAI only (the course default)
# ---------------------------------------------------------------
class LLMReranker:
    """Ask the LLM to rate ALL candidates in one call ("listwise"): one call, not twenty."""

    def __init__(self, llm: BaseChatModel):
        self.chain = RERANK_PROMPT | llm | StrOutputParser()

    def rerank(self, question: str, documents: list[Document], top_n: int) -> list[Document]:
        if len(documents) <= 1:
            return documents[:top_n]
        passages = "\n\n".join(
            f"[{i}] {doc.page_content[:PASSAGE_CHARS]}" for i, doc in enumerate(documents, 1)
        )
        reply = self.chain.invoke({"question": question, "passages": passages})
        scores = parse_scores(reply, len(documents))
        if scores is None:  # the reply could not be read: keep the search order
            return documents[:top_n]
        return best_first(documents, scores, top_n)


def parse_scores(reply: str, count: int) -> list[float] | None:
    """Read lines like "3: 8" into a score per passage. Passages the LLM skipped get -1."""
    scores = [-1.0] * count
    found = False
    for number, score in re.findall(r"\[?(\d+)\]?\s*[:=\-]\s*(\d+(?:\.\d+)?)", reply):
        if 1 <= int(number) <= count:
            scores[int(number) - 1] = float(score)
            found = True
    return scores if found else None


# ---------------------------------------------------------------
# 2. Cross-encoder: a local model trained for exactly this (optional extra)
# ---------------------------------------------------------------
class CrossEncoderReranker:
    """Scores each (question, chunk) pair with a model such as ms-marco-MiniLM-L-6-v2."""

    def __init__(self, model):
        self.model = model  # anything with .predict([(question, text), ...]) → scores

    def rerank(self, question: str, documents: list[Document], top_n: int) -> list[Document]:
        if not documents:
            return []
        scores = self.model.predict([(question, doc.page_content) for doc in documents])
        return best_first(documents, [float(s) for s in scores], top_n)


@lru_cache
def load_cross_encoder(model_name: str):
    """Load the model once (the first call downloads it, about 100 MB)."""
    try:
        from sentence_transformers import CrossEncoder
    except ImportError as error:  # the optional extra isn't installed
        raise RuntimeError(
            "RERANKER=cross-encoder needs sentence-transformers: run `uv sync --extra rerank`"
            " (or set RERANKER=llm)"
        ) from error
    return CrossEncoder(model_name)


# ---------------------------------------------------------------
# The factory
# ---------------------------------------------------------------
RERANKERS = {
    "none": lambda settings, llm: None,
    "llm": lambda settings, llm: LLMReranker(llm),
    "cross-encoder": lambda settings, llm: CrossEncoderReranker(
        load_cross_encoder(settings.cross_encoder_model)
    ),
}


def available_rerankers() -> list[str]:
    """The rerankers this installation can run: cross-encoder only with its extra.

    find_spec() checks that the package is installed without importing it (importing
    torch takes seconds). GET /info uses this, so the UI never offers what would fail.
    """
    installed = importlib.util.find_spec("sentence_transformers") is not None
    return [name for name in RERANKERS if name != "cross-encoder" or installed]


def get_reranker(settings: Settings, llm: BaseChatModel) -> Reranker | None:
    """The reranker chosen by RERANKER in .env (None = no reranking)."""
    return RERANKERS[settings.reranker](settings, llm)
