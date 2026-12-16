"""
Section 15: spend the money where it changes the answer.

MODEL ROUTING. Most questions are easy ("how many days of leave?": one passage, one
number) and gpt-4o-mini answers them nearly as well as gpt-4o, at 1/16 of the price. A few are
hard: compare two policies, add numbers up, explain why. Those go to STRONG_MODEL.

    MODEL_ROUTING=off     every answer: LLM_MODEL
    MODEL_ROUTING=rules   free rules on the question and the passages pick the model,
                          for the answer only (the router, the grader... stay cheap)

The rules cost nothing and take microseconds. A classifier (a small model, or the cheap
LLM asked "easy or hard?") is more accurate and costs a call: an exercise. Whatever
decides, measure it: evals/perf.py --compare-routing answers the same questions all
cheap, routed and all strong, and shows what the quality costs.

TOKEN BUDGET. Input tokens are most of the bill: four passages of 800 characters are
~800 tokens, the history up to 1,500, the prompt ~400. CONTEXT_TOKEN_BUDGET caps the
passages: the best-ranked first, until the budget is used. MAX_ANSWER_TOKENS caps the
answer (output tokens cost 4× input ones).
"""

import math
import re

from langchain_core.documents import Document

HARD_WORDS = re.compile(
    r"\b(compare|comparison|differen\w*|versus|vs\.?|trade-?offs?|pros and cons|"
    r"why|explain|calculate|in total|sum of|how much (?:more|less)|step by step|"
    r"which is (?:better|cheaper|faster)|both)\b", re.IGNORECASE)
LONG_QUESTION = 30  # words
MANY_SOURCES = 3  # passages from this many different documents


def estimate_tokens(text: str) -> int:
    """~4 characters per token: the same estimate as the conversation memory (Section 8)."""
    return math.ceil(len(text) / 4)


def why_hard(question: str, documents: list[Document]) -> str | None:
    """The reason this answer deserves the strong model, or None: the cheap one will do."""
    if match := HARD_WORDS.search(question):
        return f'"{match.group(0).lower()}"'
    if question.count("?") > 1:
        return "several questions"
    if len(question.split()) > LONG_QUESTION:
        return "long question"
    # Our own documents only: web pages always come from several sites, and a web
    # fallback (the documents didn't have it) is no harder to answer
    sources = {d.metadata.get("source") for d in documents
               if d.metadata.get("origin", "documents") == "documents"}
    if len(sources) >= MANY_SOURCES:
        return f"{len(sources)} documents to combine"
    if any(d.metadata.get("content_type") == "table" for d in documents):
        return "a table to read"
    return None


def within_budget(documents: list[Document], budget: int) -> list[Document]:
    """The best-ranked passages that fit in `budget` tokens (0 = no budget). The first
    always stays: an answer from a cut passage beats no answer."""
    if budget <= 0:
        return documents
    kept, used = [], 0
    for doc in documents:
        tokens = estimate_tokens(doc.page_content)
        if kept and used + tokens > budget:
            break
        kept.append(doc)
        used += tokens
    return kept
