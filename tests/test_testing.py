"""Section 13: tests for the test toolkit itself (tests/fakes.py, tests/checks.py, the
network guard in tests/conftest.py).

A fake that is wrong makes every test that uses it wrong, quietly. So the fakes get
tests of their own, like any other code the project depends on.
"""

import socket

import httpx
import pytest
from langchain_core.language_models import FakeListChatModel
from langchain_core.messages import AIMessage

from app.generation.generator import NO_ANSWER
from app.graph.builder import build_graph
from tests.checks import answer_problems, most_runs, similar_problems, similarity
from tests.fakes import (
    FixedRetriever,
    KeywordEmbeddings,
    NetworkBlocked,
    OutOfReplies,
    RuleLLM,
    ScriptedLLM,
    answer_json,
    passages,
    tool_call,
    words,
)

LEAVE = "Every full-time employee receives 24 days of paid leave per calendar year."


# ---------------------------------------------------------------
# ScriptedLLM: replies in order, and fails loudly
# ---------------------------------------------------------------
def test_the_scripted_llm_replies_in_order_and_records_the_prompts():
    llm = ScriptedLLM(replies=["first", "second"])
    assert [llm.invoke("a").content, llm.invoke("b").content] == ["first", "second"]
    assert llm.prompts == ["human: a", "human: b"] and llm.unused == 0


def test_running_out_of_replies_fails_and_says_what_was_asked():
    llm = ScriptedLLM(replies=["only one"])
    llm.invoke("hello")
    with pytest.raises(OutOfReplies, match="(?s)call 2.*one more question"):
        llm.invoke("one more question")


def test_langchains_fake_starts_over_silently_which_hides_extra_calls():
    # Why ScriptedLLM exists: a graph that calls the model once too often still "works".
    llm = FakeListChatModel(responses=["documents", "answer"])
    replies = [llm.invoke("q").content for _ in range(3)]
    assert replies == ["documents", "answer", "documents"]  # the 3rd call: no error


def test_a_scripted_exception_is_raised_then_the_script_goes_on():
    llm = ScriptedLLM(replies=[TimeoutError("the API is slow"), "fine now"])
    with pytest.raises(TimeoutError):
        llm.invoke("q")
    assert llm.invoke("q").content == "fine now"


def test_scripted_tool_calls_and_bound_tools():
    llm = ScriptedLLM(replies=[tool_call("search_documents", query="leave")])
    bound = llm.bind_tools(["a tool"])
    message = bound.invoke("q")
    assert isinstance(message, AIMessage) and message.tool_calls[0]["args"] == {"query": "leave"}
    assert llm.tools == ["a tool"]


def test_a_whole_graph_runs_on_a_script_and_uses_every_reply():
    llm = ScriptedLLM(replies=["documents", answer_json("24 days [1].", (1, "24 days"))])
    retriever = FixedRetriever(documents=passages(LEAVE))
    result = build_graph(llm, retriever).invoke({"question": "How much leave?"})
    assert result["answer"] == "24 days [1]." and result["citations"][0]["verified"] is True
    assert retriever.queries == ["How much leave?"] and llm.unused == 0
    assert "24 days of paid leave" in llm.prompts[1]  # the passage reached the prompt


def test_the_rule_llm_answers_by_what_the_prompt_says():
    llm = RuleLLM(rules=[("weather", "web"), ("leave", "documents")], default="chat")
    assert [llm.invoke(q).content for q in ("leave?", "weather?", "hi")] == [
        "documents", "web", "chat"]
    assert llm.calls == 3


# ---------------------------------------------------------------
# KeywordEmbeddings: shared words = close
# ---------------------------------------------------------------
def test_keyword_embeddings_are_repeatable_and_unit_length():
    embeddings = KeywordEmbeddings()
    a, b = embeddings.embed_query("Paid leave"), embeddings.embed_query("Paid leave")
    assert a == b and sum(x * x for x in a) == pytest.approx(1.0)
    assert len(embeddings.embed_query("")) == 256  # no words: still a usable vector


def test_words_drop_stopwords_and_plurals():
    assert words("How many Offices have parking?") == ["office", "parking"]


def test_shared_words_mean_close_vectors():
    embeddings = KeywordEmbeddings()
    question = "How many days of paid leave?"
    assert (similarity(embeddings, question, LEAVE)
            > similarity(embeddings, question, "Smart casual is fine in every office."))


def test_what_the_fake_does_not_know_synonyms():
    # The limit of this fake, written down: "PTO" shares no word with "paid leave".
    # A real model puts them close (tests/test_contracts.py). Synonym tests are live.
    assert similarity(KeywordEmbeddings(), "PTO", "paid leave") < 0.1


# ---------------------------------------------------------------
# The network guard
# ---------------------------------------------------------------
def test_unit_tests_cannot_reach_another_machine():
    with pytest.raises(NetworkBlocked, match="tests/fakes.py"):
        socket.create_connection(("203.0.113.7", 443), timeout=1)  # a documentation address
    with pytest.raises(NetworkBlocked):
        httpx.get("http://203.0.113.7/", timeout=1)


def test_this_machine_is_still_reachable():
    server = socket.socket()
    server.bind(("127.0.0.1", 0))
    server.listen()
    client = socket.create_connection(server.getsockname(), timeout=1)
    client.close()
    server.close()


# ---------------------------------------------------------------
# Checks for answers that change from run to run
# ---------------------------------------------------------------
def good_answer(**changes) -> dict:
    return {"answer": "Full-time staff get 24 days of paid leave a year [1].",
            "answerable": True,
            "citations": [{"passage": 1, "quote": "24 days", "verified": True}]} | changes


def test_any_wording_with_the_fact_and_a_true_quote_passes():
    assert answer_problems(good_answer(), facts=("24 days",)) == []
    assert answer_problems(good_answer(answer="You receive 24 days [1]."),
                           facts=("24 days",)) == []


def test_every_problem_of_a_bad_answer_is_listed():
    bad = good_answer(answer="You get 124 days.",
                      citations=[{"passage": 2, "quote": "124 days", "verified": False}])
    problems = answer_problems(bad, facts=("24 days",))
    assert problems == ["missing the fact '24 days'", "quote not in passage [2]: '124 days'"]


def test_an_unanswerable_question_needs_i_dont_know_and_no_citations():
    refusal = {"answer": NO_ANSWER, "answerable": False, "citations": []}
    assert answer_problems(refusal, answerable=False) == []
    assert answer_problems(good_answer(), answerable=False) == [
        "should have said it doesn't know, said: "
        "'Full-time staff get 24 days of paid leave a year [1].'",
        "cited 1 passages for an unanswerable question"]


def test_similar_meaning_passes_and_a_different_topic_fails():
    embeddings = KeywordEmbeddings()
    assert similar_problems(embeddings, "Employees get 24 days of paid leave.", LEAVE, 0.5) == []
    assert similar_problems(embeddings, "Smart casual is fine.", LEAVE, 0.5)


def runs_of(results: list[bool]):
    """A check that passes or fails in this order, and counts how often it ran."""
    calls = []

    def check():
        calls.append(1)
        return [] if results[len(calls) - 1] else ["wrong"]

    return check, calls


def test_k_of_n_tolerates_the_odd_bad_run():
    check, calls = runs_of([True, False, True, True, True])
    assert most_runs(check, runs=5, need=4) == [] and len(calls) == 5


def test_k_of_n_reports_every_failed_run_and_stops_early():
    check, calls = runs_of([False, True, False, True, True])
    assert most_runs(check, runs=5, need=4) == [
        "fewer than 4 of 5 runs passed", "run 1: wrong", "run 3: wrong"]
    assert len(calls) == 3  # after 2 failures, 4 of 5 is out of reach: no more calls
