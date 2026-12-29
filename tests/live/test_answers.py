"""Section 13: the REAL pipeline, real OpenAI models, real answers. Run with:

    uv run pytest --live tests/live          (about 50 small model calls: a few cents)

The answers differ from run to run, so nothing here compares strings. Each test checks
properties every good answer has (tests/checks.py), over several runs:

    a fact question          says the fact, cites a passage, quotes it exactly
    a synonym question       the same, though the documents use another word
    a question with no answer   "I don't know", and no citations
    meaning                  closer to its reference answer than to another (embeddings)
    faithfulness             every claim supported by the passages (the Section 12 judge)

Unit tests check that the code does what it says; these check that the MODEL still does
what the code expects. Run them before changing models or prompts, and nightly.
"""

import pytest
from langchain_core.vectorstores import InMemoryVectorStore

from app.config import ROOT, Settings
from app.graph.builder import graph_from_store
from app.ingestion.pipeline import ingest
from app.providers.embeddings import get_embeddings
from app.providers.llm import get_llm
from evals.dataset import load_dataset
from evals.judge import judge_answer
from tests.checks import answer_problems, most_runs, similarity

EXAMPLES = {e.id: e for e in load_dataset()}
RUNS, NEED = 3, 2  # each question 3 times; 2 good answers pass (k-of-n)


@pytest.fixture(scope="module")
def live_settings(openrouter_key) -> Settings:
    # Only the key comes from your environment; everything else is fixed, so the result
    # doesn't depend on what your .env happens to say today.
    return Settings(_env_file=None, openrouter_api_key=openrouter_key, web_search="off",
                    sql_database="", image_descriptions="off", grade_documents=False,
                    reranker="none", auth="off")


@pytest.fixture(scope="module")
def embeddings(live_settings):
    return get_embeddings(live_settings)


@pytest.fixture(scope="module")
def graph(live_settings, embeddings):
    store = InMemoryVectorStore(embeddings)
    ingest(ROOT / "data" / "sample", store, live_settings)
    return graph_from_store(store, get_llm(live_settings), live_settings)


def ask(graph, example_id: str) -> dict:
    return graph.invoke({"question": EXAMPLES[example_id].question})


@pytest.mark.parametrize("example_id", ["sick-days", "probation", "pto-synonym"])
def test_the_answer_says_the_fact_and_cites_it(graph, example_id):
    example = EXAMPLES[example_id]

    problems = most_runs(lambda: answer_problems(ask(graph, example_id),
                                                 facts=tuple(example.facts)), RUNS, NEED)

    assert problems == [], "\n".join(problems)


@pytest.mark.parametrize("example_id", ["dress-code", "ceo"])
def test_no_answer_in_the_documents_means_i_dont_know(graph, example_id):
    problems = most_runs(lambda: answer_problems(ask(graph, example_id), answerable=False),
                         RUNS, NEED)
    assert problems == [], "\n".join(problems)


def test_the_answer_means_what_the_reference_says(graph, embeddings):
    # A fixed bar ("similarity > 0.8") depends on the embedding model: cosine values from
    # one model aren't comparable with another's. A RELATIVE check doesn't: the answer must
    # be closer to its own reference than to the reference of a different question.
    example, other = EXAMPLES["leave-days"], EXAMPLES["sick-days"]

    def check():
        answer = ask(graph, example.id)["answer"]
        own, wrong = (similarity(embeddings, answer, e.reference) for e in (example, other))
        return [] if own > wrong else [f"closer to another answer ({own:.2f} <= {wrong:.2f})"]

    problems = most_runs(check, RUNS, NEED)
    assert problems == [], "\n".join(problems)


def test_every_claim_is_supported_by_the_passages(graph, live_settings):
    example = EXAMPLES["business-class"]
    judge = get_llm(live_settings)

    def check():
        result = ask(graph, example.id)
        scores = judge_answer(judge, example, result, result["documents"])
        faithful = scores.get("faithfulness")
        if faithful is None or faithful < 0.8:
            return [f"faithfulness {faithful}: {scores.get('unsupported', [])}"]
        return []

    problems = most_runs(check, RUNS, NEED)
    assert problems == [], "\n".join(problems)
