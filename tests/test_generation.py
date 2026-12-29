"""Section 5: prompt files, structured answers, checked citations, "I don't know", streaming.

Every test runs OFFLINE with fake models.
"""

import json

import pytest
from langchain_core.documents import Document
from langchain_core.embeddings import DeterministicFakeEmbedding
from langchain_core.language_models import FakeListChatModel
from langchain_core.retrievers import BaseRetriever
from langchain_core.vectorstores import InMemoryVectorStore

from app.cli import cmd_ask, cmd_prompts
from app.generation.citations import check_citations, quote_in
from app.generation.generator import NO_ANSWER, Citation, RagAnswer, parse_answer
from app.generation.prompts import PROMPT_DIR, get_prompt, load_prompt, versions
from app.generation.streaming import partial_answer, stream_graph
from app.graph.builder import build_graph, graph_from_store
from app.graph.nodes import context_is_weak, make_generate_node

LEAVE = "Every full-time employee receives 24 days of paid leave per calendar year."
SICK = "Employees receive 12 days of paid sick leave per year."


def doc(text: str, source: str = "handbook.md", **metadata) -> Document:
    return Document(text, metadata={"source": source, **metadata})


def as_json(answerable: bool, answer: str, *citations: tuple[int, str]) -> str:
    """What the model replies in structured mode: RagAnswer as JSON."""
    return json.dumps({"answerable": answerable, "answer": answer,
                       "citations": [{"passage": n, "quote": q} for n, q in citations]})


class FixedRetriever(BaseRetriever):
    """Always finds the same two passages: the tests are about generation, not search."""

    def _get_relevant_documents(self, query, *, run_manager):
        return [doc(LEAVE), doc(SICK, source="sick.md")]


@pytest.fixture
def retriever():
    return FixedRetriever()


# ---------------------------------------------------------------
# Prompt files
# ---------------------------------------------------------------
@pytest.mark.parametrize("path", sorted(PROMPT_DIR.glob("*.yaml")), ids=lambda p: p.name)
def test_every_prompt_file_loads_and_matches_its_name(path):
    name, version, _ = path.name.split(".")
    prompt = load_prompt(name, version)
    assert (prompt.name, prompt.version) == (name, version)
    assert prompt.description and prompt.system and prompt.human
    assert "question" in prompt.template().input_variables or name in (
        "context", "summary", "describe_image", "synthetic_qa", "guard_input")


def test_every_answer_prompt_takes_the_same_inputs():
    for version in versions("rag_answer"):
        prompt = get_prompt("rag_answer", version)
        assert set(prompt.input_variables) == {"context", "question", "history"}
        assert prompt.metadata == {"prompt": "rag_answer", "prompt_version": version}


def test_latest_is_the_highest_version():
    assert versions("rag_answer")[:2] == ["v1", "v2"]
    assert load_prompt("rag_answer").version == versions("rag_answer")[-1]


def test_unknown_version_lists_the_available_ones():
    with pytest.raises(ValueError, match="Available: latest, v1, v2"):
        load_prompt("rag_answer", "v99")


def test_v2_has_the_four_parts_of_a_rag_prompt():
    prompt = load_prompt("rag_answer", "v2")
    assert all(part in prompt.system for part in ("# Role", "# Rules", "# Output format"))
    assert "<context>" in prompt.human
    # The question comes AFTER the context: the last thing the model reads.
    assert prompt.human.index("{context}") < prompt.human.index("{question}")


def test_cli_lists_and_prints_prompts(capsys):
    cmd_prompts(None, "latest")
    listing = capsys.readouterr().out
    assert "rag_answer   v1, v2" in listing and "router" in listing
    cmd_prompts("rag_answer", "v1")
    assert "[system]" in capsys.readouterr().out


# ---------------------------------------------------------------
# Structured answers
# ---------------------------------------------------------------
def test_json_reply_becomes_a_rag_answer():
    result = parse_answer(as_json(True, "24 days [1].", (1, "24 days of paid leave")))
    assert result == RagAnswer(answerable=True, answer="24 days [1].",
                               citations=[Citation(passage=1, quote="24 days of paid leave")])


def test_fenced_json_is_read_too():
    assert parse_answer(f"```json\n{as_json(False, NO_ANSWER)}\n```").answerable is False


def test_plain_text_reply_still_works():
    result = parse_answer("You get 24 days [1], or 12 sick days [2][1].")
    assert result.answerable is True
    assert [c.passage for c in result.citations] == [1, 2]  # in order, no repeats
    assert parse_answer(NO_ANSWER).answerable is False


# ---------------------------------------------------------------
# Checked citations
# ---------------------------------------------------------------
def test_quotes_are_checked_against_their_passage():
    docs = [doc(LEAVE), doc(SICK, source="sick.md")]
    result = RagAnswer(answerable=True, answer="...", citations=[
        Citation(passage=1, quote="24 days of **paid leave**"),  # formatting doesn't count
        Citation(passage=2, quote="24 days of paid leave"),  # wrong passage
        Citation(passage=7, quote="anything"),  # no passage 7: dropped
        Citation(passage=1, quote="24 days of **paid leave**"),  # a repeat: dropped
        Citation(passage=2, quote=""),  # nothing to check
    ])
    checked = check_citations(result, docs)
    assert [(c["passage"], c["verified"]) for c in checked] == [(1, True), (2, False), (2, None)]
    assert checked[1]["source"] == "sick.md"


def test_quote_with_words_left_out():
    assert quote_in("Every full-time employee … 24 days of paid leave", LEAVE)
    assert not quote_in("Every employee … 30 days", LEAVE)
    assert not quote_in("…", LEAVE)


# ---------------------------------------------------------------
# "I don't know"
# ---------------------------------------------------------------
class NoCallsLLM(FakeListChatModel):
    """Fails the test if anything asks it to answer."""

    def _call(self, *args, **kwargs):
        raise AssertionError("the LLM should not have been called")


def test_weak_context_rules():
    scored = [doc("a", rerank_score=2), doc("b", rerank_score=1)]
    assert context_is_weak([], 3)  # nothing found
    assert context_is_weak(scored, 3)  # best score 2 < 3
    assert not context_is_weak(scored, 2)
    assert not context_is_weak(scored, None)  # no bar set
    assert not context_is_weak([doc("no score")], 3)  # no scores to judge by


def test_weak_context_answers_without_calling_the_llm():
    generate = make_generate_node(NoCallsLLM(responses=["x"]), min_relevance=3)
    update = generate({"question": "Dress code?", "documents": [doc("x", rerank_score=1)]})
    assert update == {"answer": NO_ANSWER, "answerable": False, "citations": []}


def test_the_bar_is_only_used_with_the_llm_reranker(settings):
    store = InMemoryVectorStore(DeterministicFakeEmbedding(size=8))
    store.add_documents([doc(LEAVE), doc(SICK, source="sick.md")])
    question = {"question": "What is the dress code?", "history": []}

    # LLM reranker: both passages score below MIN_RELEVANCE → "I don't know", no answer call.
    chosen = settings.model_copy(update={"reranker": "llm", "min_relevance": 3, "top_k": 2})
    llm = FakeListChatModel(responses=["documents", "1: 1\n2: 0", "SHOULD NOT BE USED"])
    assert graph_from_store(store, llm, chosen).invoke(question)["answer"] == NO_ANSWER

    # No reranker, so no scores: the LLM sees the passages and decides.
    chosen = settings.model_copy(update={"reranker": "none", "min_relevance": 3})
    llm = FakeListChatModel(responses=["documents", "The documents don't say [1]."])
    assert graph_from_store(store, llm, chosen).invoke(question)["answer"] != NO_ANSWER


def test_model_can_say_it_cannot_answer(retriever):
    llm = FakeListChatModel(responses=["documents", as_json(False, NO_ANSWER)])
    result = build_graph(llm, retriever).invoke({"question": "What is the dress code?"})
    assert result["answerable"] is False
    assert result["answer"] == NO_ANSWER
    assert result["documents"]  # what was searched is still there to show


# ---------------------------------------------------------------
# The full graph and streaming
# ---------------------------------------------------------------
def test_graph_returns_a_checked_structured_answer(retriever):
    reply = as_json(True, "You get 24 days of paid leave [1].", (1, "24 days of paid leave"))
    graph = build_graph(FakeListChatModel(responses=["documents", reply]), retriever,
                        prompt_version="v1")
    result = graph.invoke({"question": "paid leave days"})
    assert result["answer"] == "You get 24 days of paid leave [1]."
    assert result["citations"][0]["verified"] is True


def test_partial_answer_reads_json_while_it_arrives():
    assert partial_answer('{"answerable": true, "answer": "You get 2') == "You get 2"
    assert partial_answer('{"answerable": tr') == ""  # no answer yet
    assert partial_answer('```json\n{"answer": "Hi') == "Hi"
    assert partial_answer("Plain text so far") == "Plain text so far"


def test_stream_shows_steps_then_a_growing_answer(retriever):
    reply = as_json(True, "You get 24 days of paid leave [1].", (1, "24 days of paid leave"))
    graph = build_graph(FakeListChatModel(responses=["documents", reply]), retriever)

    events = list(stream_graph(graph, {"question": "paid leave days"}))
    steps = [e.node for e in events if e.kind == "step"]
    texts = [e.data for e in events if e.kind == "text"]

    assert steps == ["route", "transform", "retrieve", "rerank", "generate"]
    assert len(texts) > 5  # many small updates, not one big one
    assert all(b.startswith(a) for a, b in zip(texts, texts[1:], strict=False))  # only grows
    assert texts[-1] == "You get 24 days of paid leave [1]."
    assert events[-1].kind == "done" and events[-1].data["citations"][0]["verified"]


def test_chat_replies_stream_as_plain_text(retriever):
    graph = build_graph(FakeListChatModel(responses=["chat", "Hello there!"]), retriever)
    texts = [e.data for e in stream_graph(graph, {"question": "Hi"}) if e.kind == "text"]
    assert texts[-1] == "Hello there!"


def test_cli_streams_the_answer_and_shows_the_checks(retriever, capsys):
    reply = as_json(True, "You get 24 days [1].", (1, "24 days of paid leave"), (1, "30 days"))
    graph = build_graph(FakeListChatModel(responses=["documents", reply]), retriever)

    answer = cmd_ask("paid leave days", graph, trace=True)
    out = capsys.readouterr().out
    assert answer == "You get 24 days [1]."
    assert "🤖 You get 24 days [1]." in out
    assert "generate   → answerable: True, 2 citations (1 quotes verified)" in out
    assert "✓ “24 days of paid leave”" in out
    assert "⚠ quote not found in the passage: “30 days”" in out
