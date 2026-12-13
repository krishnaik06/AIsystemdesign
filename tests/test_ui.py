"""
Drive the Streamlit UI headlessly. No OpenAI calls are made.

Section 7: the UI talks to the API over HTTP. Each test starts the real FastAPI app
in-process (with a fake LLM and an in-memory store) and points the UI's client at it:
the whole path UI → HTTP → API → graph runs, offline.
"""

import ast
import json

import pytest
import streamlit as st
from fastapi.testclient import TestClient
from langchain_core.embeddings import DeterministicFakeEmbedding
from langchain_core.language_models import FakeListChatModel
from langchain_core.vectorstores import InMemoryVectorStore
from pydantic import SecretStr
from streamlit.testing.v1 import AppTest

from app.api.main import create_app
from app.api.services import ChatService, DocumentService, Services, default_options
from app.config import ROOT
from app.graph.builder import build_graph
from app.retrieval.retriever import get_retriever
from ui import client as api

APP = str(ROOT / "ui" / "streamlit_app.py")
LEAVE = "Every full-time employee receives 24 days of paid leave per calendar year."


@pytest.fixture(autouse=True)
def fresh_state():
    st.cache_resource.clear()  # each test gets its own API client
    yield
    st.cache_resource.clear()


@pytest.fixture
def ui_settings(settings, tmp_path):
    return settings.model_copy(update={"upload_dir": str(tmp_path / "uploads")})


def services_for(settings, replies, *, store=None, make_graph=None, graph=None) -> Services:
    """The API's services, on a fake LLM that answers with `replies`, in order."""
    llm = FakeListChatModel(responses=replies)
    store = store or InMemoryVectorStore(DeterministicFakeEmbedding(size=8))
    graph = graph or build_graph(llm, get_retriever(store, top_k=1))
    chat = ChatService(graph, make_graph, default_options(settings))
    return Services(settings, chat, DocumentService(store, settings, llm))


@pytest.fixture
def ui_for(monkeypatch):
    """ui_for(services) → the Streamlit app, connected to an in-process API."""
    servers = []

    def make(services: Services) -> AppTest:
        server = TestClient(create_app(services))  # an httpx.Client: what the UI expects
        server.__enter__()  # run the API's startup
        servers.append(server)
        monkeypatch.setattr(api, "connect", lambda settings=None: api.DocuMindClient(server))
        return AppTest.from_file(APP, default_timeout=60)

    yield make
    for server in servers:
        server.__exit__(None, None, None)


def page_text(app: AppTest) -> str:
    return " ".join(m.value for m in app.markdown)


# ---------------------------------------------------------------
# Thin: the UI only talks HTTP
# ---------------------------------------------------------------
def test_the_ui_imports_nothing_from_app():
    """The rule of Section 7: no server code in the UI, only HTTP calls (ui/client.py)."""
    for path in (ROOT / "ui").glob("*.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            names = ([a.name for a in node.names] if isinstance(node, ast.Import)
                     else [node.module or ""] if isinstance(node, ast.ImportFrom) else [])
            for name in names:
                assert name != "app" and not name.startswith("app."), f"{path.name}: {name}"


def test_api_down_explains_how_to_start_it(monkeypatch):
    monkeypatch.setenv("DOCUMIND_API_URL", "http://127.0.0.1:9")  # nothing listens here
    app = AppTest.from_file(APP, default_timeout=60).run()

    assert not app.exception
    message = app.error[0].value
    assert "Can't reach the DocuMind API at `http://127.0.0.1:9`" in message
    assert "uv run python -m app.cli serve" in message
    assert not app.chat_input  # nothing else is shown


def test_api_key_mismatch_says_what_to_set(ui_for, ui_settings):
    locked = ui_settings.model_copy(update={"api_key": SecretStr("s3cret")})
    app = ui_for(services_for(locked, ["x"])).run()  # the UI's client sends no key

    assert "The API wants an API key" in app.error[0].value


# ---------------------------------------------------------------
# Chat over the API
# ---------------------------------------------------------------
def test_empty_knowledge_base(ui_for, ui_settings):
    app = ui_for(services_for(ui_settings, ["x"])).run()

    assert not app.exception
    assert app.sidebar.metric[0].value == "0"
    assert "Process Documents" in app.info[0].value


def test_small_talk_streams_from_the_api(ui_for, ui_settings):
    app = ui_for(services_for(ui_settings, ["chat", "Hello! How can I help you today?"])).run()
    app.chat_input[0].set_value("Hi there!").run()

    assert not app.exception
    page = page_text(app)
    assert "Hi there!" in page  # the user's message
    assert "Hello! How can I help you today?" in page  # the bot's reply, streamed
    assert "Response time:" in page
    assert "Cited Sources" not in page  # small talk has no sources


def test_document_answer_shows_checked_citations_and_passages(ui_for, ui_settings):
    store = InMemoryVectorStore(DeterministicFakeEmbedding(size=8))
    store.add_texts([LEAVE], metadatas=[{"source": "handbook.md"}])
    reply = json.dumps({"answerable": True, "answer": "You get 24 days of paid leave [1].",
                        "citations": [{"passage": 1, "quote": "24 days of paid leave"},
                                      {"passage": 1, "quote": "30 days of leave"}]})
    app = ui_for(services_for(ui_settings, ["documents", reply], store=store)).run()
    app.chat_input[0].set_value("How much paid leave do I get?").run()

    assert not app.exception
    page = page_text(app)
    assert "You get 24 days of paid leave [1]." in page
    assert "Cited Sources" in page
    assert "✓ quote found in the passage" in page  # "24 days of paid leave" is in it
    assert "⚠️ quote NOT found in the passage" in page  # "30 days of leave" is not
    passages = " ".join(c.value for c in app.caption)
    assert "[1] handbook.md" in passages and LEAVE in passages  # the text came over HTTP


def test_sidebar_options_travel_with_the_question(ui_for, ui_settings):
    built = []

    def make_graph(overrides):
        built.append(overrides)
        return build_graph(FakeListChatModel(responses=["chat", "HyDE graph here."]),
                           get_retriever(InMemoryVectorStore(DeterministicFakeEmbedding(size=8)),
                                         top_k=1))

    app = ui_for(services_for(ui_settings, ["chat", "Default."], make_graph=make_graph)).run()
    transform = next(s for s in app.selectbox if s.label == "Query transform")
    assert transform.options == ["none", "rewrite", "multi-query", "hyde", "decompose"]  # /info
    transform.set_value("hyde").run()
    app.chat_input[0].set_value("hi").run()

    assert "HyDE graph here." in page_text(app)
    assert built == [{"query_transform": "hyde"}]  # only what differs from the server


class BrokenGraph:
    """A real graph's shape (for GET /info), but answering always fails."""

    def __init__(self, graph):
        self.get_graph = graph.get_graph

    def stream(self, *args, **kwargs):
        raise ValueError("boom")


def test_a_failed_answer_is_shown_not_crashed_on(ui_for, ui_settings):
    store = InMemoryVectorStore(DeterministicFakeEmbedding(size=8))
    real = build_graph(FakeListChatModel(responses=["x"]), get_retriever(store, top_k=1))
    app = ui_for(services_for(ui_settings, ["x"], graph=BrokenGraph(real))).run()
    app.chat_input[0].set_value("hi").run()

    assert not app.exception
    assert "Something went wrong" in app.error[0].value  # the API's own message


# ---------------------------------------------------------------
# The knowledge base over the API
# ---------------------------------------------------------------
def test_process_documents_uploads_the_samples_and_waits_for_the_job(ui_for, ui_settings):
    app = ui_for(services_for(ui_settings, ["x"])).run()
    next(b for b in app.sidebar.button if b.label == "Process Documents").click().run()

    assert not app.exception
    assert app.sidebar.success[0].value.startswith("✓ ")
    assert int(app.sidebar.metric[0].value) > 0
    files = " ".join(m.value for m in app.sidebar.markdown)
    assert "northwind_employee_handbook.md" in files


def test_clear_knowledge_base_empties_it_through_the_api(ui_for, ui_settings):
    store = InMemoryVectorStore(DeterministicFakeEmbedding(size=8))
    store.add_texts([LEAVE], metadatas=[{"source": "handbook.md"}])
    app = ui_for(services_for(ui_settings, ["x"], store=store)).run()
    assert app.sidebar.metric[0].value == "1"

    next(b for b in app.sidebar.button if "Clear knowledge base" in b.label).click().run()
    assert app.sidebar.metric[0].value == "0"


def test_architecture_view_is_drawn_from_the_api(ui_for, ui_settings):
    at = ui_for(services_for(ui_settings, ["x"])).run()
    at.radio[0].set_value("🏗️ Architecture").run()

    assert not at.exception
    assert "What's different from the previous branch" in page_text(at)
    charts = at.get("graphviz_chart")
    assert len(charts) == 4  # ingestion, question, UI ↔ API layers, the server's graph
    assert not at.chat_input  # the chat is hidden in this view
