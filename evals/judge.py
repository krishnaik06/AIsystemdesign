"""
LLM-as-judge: a second LLM call grades the answer, for what string matching can't see.

    faithfulness      share of the answer's claims supported by the retrieved passages
                      (low = the model made things up: a hallucination)
    answer relevance  does the answer address THIS question? (1-5 → 0-1)
    correctness       does it agree with the reference answer in the dataset? (1-5 → 0-1)

Faithfulness needs no reference: it compares the answer with the passages. That's
why it's the metric to watch in production, where nobody wrote a reference answer.

How to trust a judge (lecture 12.5):
  - one narrow question per prompt (prompts/judge_*.yaml), with a written rubric
  - structured output: a score + a reason you can read when a score looks wrong
  - claims, not vibes: faithfulness counts supported claims, it doesn't ask "how faithful?"
  - temperature 0, and ideally a stronger model than the one answering (JUDGE_MODEL)
  - spot-check it: read 10 reasons by hand before trusting the averages
"""

import re

from langchain_core.documents import Document
from langchain_core.language_models import BaseChatModel
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableLambda
from langchain_core.utils.json import parse_json_markdown
from pydantic import BaseModel, Field, ValidationError

from app.generation.prompts import format_context, get_prompt
from evals.dataset import Example


class Claim(BaseModel):
    claim: str
    supported: bool


class Claims(BaseModel):
    """The faithfulness judge's reply."""

    claims: list[Claim] = Field(description="Every factual claim in the answer")


class Rating(BaseModel):
    """The relevance and correctness judges' reply."""

    reason: str = Field(description="One short sentence")
    score: int = Field(ge=1, le=5)


def ask_judge(llm: BaseChatModel, prompt_name: str, schema: type[BaseModel], **inputs):
    """prompt → judge model → schema. JSON-schema output on OpenAI; a JSON parser for
    models without it (the fakes in the tests)."""
    prompt = get_prompt(prompt_name)
    try:
        chain = prompt | llm.with_structured_output(schema, method="json_schema")
    except NotImplementedError:
        chain = prompt | llm | StrOutputParser() | RunnableLambda(
            lambda text: schema.model_validate(parse_json_markdown(text)))
    return chain.invoke(inputs)


def faithfulness(llm: BaseChatModel, question: str, documents: list[Document],
                 answer: str) -> dict:
    claims = ask_judge(llm, "judge_faithfulness", Claims, question=question,
                       context=format_context(documents), answer=answer).claims
    supported = sum(c.supported for c in claims)
    return {
        "faithfulness": supported / len(claims) if claims else 1.0,  # no claims: nothing made up
        "unsupported": [c.claim for c in claims if not c.supported],
    }


def rating(llm: BaseChatModel, prompt_name: str, **inputs) -> tuple[float, str]:
    """A 1-5 rating, as 0-1: (score - 1) / 4, so 5 → 1.0 and 1 → 0.0."""
    result = ask_judge(llm, prompt_name, Rating, **inputs)
    return (result.score - 1) / 4, result.reason


def judge_answer(llm: BaseChatModel, example: Example, result: dict,
                 documents: list[Document]) -> dict:
    """Every judge that applies to this question (`documents`: the passages it was given).

    Errors become a note, not a crash: one bad reply shouldn't throw away a whole run."""
    answer = result.get("answer", "")
    if result.get("error") or not answer:
        return {}
    scores: dict = {}
    try:
        refused = result.get("answerable") is False
        # Faithfulness: only answers that claim something from passages.
        if not refused and documents and example.route != "chat":
            scores |= faithfulness(llm, example.question, documents, answer)
        # Relevance: a refusal is the RIGHT answer to an unanswerable question, so
        # rating its relevance would punish good behaviour. Skip those.
        if example.answerable:
            scores["answer_relevance"], scores["relevance_reason"] = rating(
                llm, "judge_relevance", question=example.question, answer=answer)
        if example.answerable and example.reference and example.route != "chat":
            scores["correctness"], scores["correctness_reason"] = rating(
                llm, "judge_correctness", question=example.question,
                reference=example.reference, answer=answer)
    except (ValidationError, ValueError) as error:
        scores["judge_error"] = re.sub(r"\s+", " ", str(error))[:200]
    return scores
