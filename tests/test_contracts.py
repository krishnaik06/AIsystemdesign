"""Section 13: contract tests. The SAME checks run on the fake and on the real provider.

Hundreds of unit tests trust KeywordEmbeddings and ScriptedLLM to behave like OpenAI on
the things DocuMind relies on. These tests write those things down, and check them on
both sides:

    pytest                  the fake side (free, every run)
    pytest --live           the OpenAI side too (a fraction of a cent)

If OpenAI changes behaviour, or someone "improves" a fake, a contract test fails and
names the assumption that no longer holds. Where the fake is KNOWN to differ (synonyms),
the test says so with xfail, instead of pretending.
"""

import pytest
from langchain_core.documents import Document

from app.config import Settings
from app.generation.generator import RagAnswer, generate_answer
from app.providers.embeddings import get_embeddings
from app.providers.llm import get_llm
from tests.checks import similarity
from tests.fakes import KeywordEmbeddings, ScriptedLLM, answer_json

LEAVE = "Every full-time employee receives 24 days of paid leave per calendar year."
DRESS = "Smart casual is fine in every office."
LIVE = pytest.mark.live


def live_settings(key: str) -> Settings:
    return Settings(_env_file=None, openrouter_api_key=key)


@pytest.fixture(params=["fake", pytest.param("openrouter", marks=LIVE)])
def embeddings(request):
    if request.param == "fake":
        return KeywordEmbeddings()
    return get_embeddings(live_settings(request.getfixturevalue("openrouter_key")))


@pytest.fixture(params=["fake", pytest.param("openrouter", marks=LIVE)])
def llm(request):
    if request.param == "fake":
        return ScriptedLLM(replies=[answer_json(
            "Full-time employees get 24 days of paid leave a year [1].", (1, "24 days"))])
    return get_llm(live_settings(request.getfixturevalue("openrouter_key")))


# ---------------------------------------------------------------
# Embeddings: what retrieval relies on
# ---------------------------------------------------------------
def test_every_vector_has_the_same_size(embeddings):
    vectors = embeddings.embed_documents([LEAVE, DRESS, "x"])
    assert len({len(v) for v in vectors}) == 1
    assert len(embeddings.embed_query("annual leave")) == len(vectors[0])


def test_the_same_text_gives_nearly_the_same_vector(embeddings):
    # Not "exactly": OpenAI's vectors can differ in the last digits from call to call.
    assert similarity(embeddings, LEAVE, LEAVE) > 0.99


def test_a_related_text_is_closer_than_an_unrelated_one(embeddings):
    question = "How many days of paid leave do employees get?"
    assert similarity(embeddings, question, LEAVE) > similarity(embeddings, question, DRESS)


def test_synonyms_are_close(embeddings, request):
    if "fake" in request.node.name:
        pytest.xfail("KeywordEmbeddings matches words, not meaning: synonym tests are live")
    assert (similarity(embeddings, "How much PTO do I get?", LEAVE)
            > similarity(embeddings, "How much PTO do I get?", DRESS))


# ---------------------------------------------------------------
# Chat model: what generation relies on
# ---------------------------------------------------------------
def test_an_answer_comes_back_as_a_rag_answer_citing_a_real_passage(llm):
    passages = [Document(LEAVE, metadata={"source": "handbook.md"}),
                Document(DRESS, metadata={"source": "handbook.md"})]

    answer = generate_answer(llm, "How many days of paid leave do I get?", passages)

    assert isinstance(answer, RagAnswer) and answer.answerable
    assert "24" in answer.answer
    assert [c.passage for c in answer.citations] == [1]
