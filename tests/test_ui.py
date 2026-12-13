"""Drive the Streamlit UI headlessly. No API calls are made."""

import json

import pytest
import streamlit as st
from langchain_core.embeddings import DeterministicFakeEmbedding
from langchain_core.language_models import FakeListChatModel
from langchain_core.vectorstores import InMemoryVectorStore
from streamlit.testing.v1 import AppTest

import app.graph.builder as builder
from app.config import ROOT, get_settings
from app.retrieval.retriever import get_retriever

APP = str(ROOT / "ui" / "streamlit_app.py")


@pytest.fixture(autouse=True)
def fresh_state():
    get_settings.cache_clear()  # each test sees its own environment variables
    st.cache_resource.clear()  # and builds its own graph
    yield
    get_settings.cache_clear()
    st.cache_resource.clear()


@pytest.fixture
def offline_app(monkeypatch, tmp_path):
    """The app with a dummy key, an empty temporary store and a scripted fake LLM."""
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-not-a-real-key")
    monkeypatch.setenv("CHROMA_PATH", str(tmp_path / "chroma"))

    def fake_build_graph(llm, retriever, **options):
        fake_llm = FakeListChatModel(responses=["chat", "Hello! How can I help you today?"])
        empty = InMemoryVectorStore(DeterministicFakeEmbedding(size=8))
        return real_build_graph(fake_llm, get_retriever(empty, top_k=1))

    real_build_graph = builder.build_graph
    monkeypatch.setattr(builder, "build_graph", fake_build_graph)
    return AppTest.from_file(APP, default_timeout=60)


def test_missing_key_shows_setup_instructions(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "")  # environment beats .env
    app = AppTest.from_file(APP, default_timeout=60).run()

    assert not app.exception
    assert "OPENAI_API_KEY is not set" in app.error[0].value


def test_empty_knowledge_base(offline_app):
    app = offline_app.run()

    assert not app.exception
    assert app.sidebar.metric[0].value == "0"
    assert "Process Documents" in app.info[0].value


def test_small_talk_round_trip(offline_app):
    app = offline_app.run()
    app.chat_input[0].set_value("Hi there!").run()

    assert not app.exception
    page = " ".join(m.value for m in app.markdown)
    assert "Hi there!" in page  # the user's message
    assert "Hello! How can I help you today?" in page  # the bot's reply
    assert "Response time:" in page
    assert "Cited Sources" not in page  # small talk has no sources


def test_document_answer_shows_checked_citations(monkeypatch, tmp_path):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-not-a-real-key")
    monkeypatch.setenv("CHROMA_PATH", str(tmp_path / "chroma"))
    leave = "Every full-time employee receives 24 days of paid leave per calendar year."
    reply = json.dumps({"answerable": True, "answer": "You get 24 days of paid leave [1].",
                        "citations": [{"passage": 1, "quote": "24 days of paid leave"},
                                      {"passage": 1, "quote": "30 days of leave"}]})

    def fake_build_graph(llm, retriever, **options):
        store = InMemoryVectorStore(DeterministicFakeEmbedding(size=8))
        store.add_texts([leave], metadatas=[{"source": "handbook.md"}])
        return real_build_graph(FakeListChatModel(responses=["documents", reply]),
                                get_retriever(store, top_k=1))

    real_build_graph = builder.build_graph
    monkeypatch.setattr(builder, "build_graph", fake_build_graph)
    app = AppTest.from_file(APP, default_timeout=60).run()
    app.chat_input[0].set_value("How much paid leave do I get?").run()

    assert not app.exception
    page = " ".join(m.value for m in app.markdown)
    assert "You get 24 days of paid leave [1]." in page
    assert "Cited Sources" in page
    assert "✓ quote found in the passage" in page  # "24 days of paid leave" is in it
    assert "⚠️ quote NOT found in the passage" in page  # "30 days of leave" is not


def test_architecture_view_shows_the_design_and_whats_new(offline_app):
    at = offline_app.run()
    at.radio[0].set_value("🏗️ Architecture").run()

    assert not at.exception
    page = " ".join(m.value for m in at.markdown)
    assert "What's different from the previous branch" in page
    charts = at.get("graphviz_chart")
    assert len(charts) == 4  # ingestion, question, API layers, the live LangGraph graph
    assert not at.chat_input  # the chat is hidden in this view
