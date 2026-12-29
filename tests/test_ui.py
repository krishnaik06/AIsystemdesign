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


def test_thumbs_down_reaches_the_api(ui_for, ui_settings):
    """Section 16: 👎 under an answer → POST /feedback, kept with the answer."""
    from app.observability import FeedbackStore, Observability

    services = services_for(ui_settings, ["chat", "Hello! How can I help you today?"])
    services.observer = services.chat.observer = Observability(ui_settings,
                                                               feedback=FeedbackStore())
    app = ui_for(services).run()
    app.chat_input[0].set_value("Hi there!").run()
    (thumbs,) = app.feedback
    thumbs.set_value(0).run()  # 👎

    assert not app.exception
    (graded,) = services.observer.feedback.graded(score=0)
    assert graded.question == "Hi there!" and thumbs.key == f"feedback-{graded.request_id}"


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
    assert "[1] 📄 handbook.md" in passages and LEAVE in passages  # the text came over HTTP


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
    assert len(charts) == 15  # ingestion, question, workers, observability, performance,
    #                          guardrails,
    #                          testing,
    #                          evaluation, tenancy, multi-modal, CSV → SQL, corrective,
    #                          agent, UI ↔ API, the graph
    assert not at.chat_input  # the chat is hidden in this view


# ---------------------------------------------------------------
# Section 8: conversations kept by the API
# ---------------------------------------------------------------
def sidebar_button(app: AppTest, text: str):
    return next(b for b in app.sidebar.button if text in b.label)


def test_the_server_keeps_the_conversation(ui_for, ui_settings):
    services = services_for(ui_settings, ["chat", "Hello!", "chat", "Still here."])
    app = ui_for(services).run()
    app.chat_input[0].set_value("Hi there!").run()
    app.chat_input[0].set_value("Are you still there?").run()

    assert not app.exception
    sid = app.session_state.session_id
    assert app.query_params["session"] == sid  # in the URL: a refresh reopens it
    stored = services.chat.memory.load(sid)
    assert [m.content for m in stored.messages] == [
        "Hi there!", "Hello!", "Are you still there?", "Still here."]
    assert sidebar_button(app, "Hi there!").proto.type == "primary"  # listed, and highlighted


def test_new_and_reopened_conversations(ui_for, ui_settings):
    services = services_for(ui_settings, ["chat", "Hello!"])
    old = services.chat.memory.start("Leave questions")
    services.chat.memory.remember(old.id, "How much PTO?", "24 days.")
    app = ui_for(services).run()
    app.chat_input[0].set_value("Hi there!").run()

    sidebar_button(app, "Leave questions").click().run()  # reopen: messages from the server
    assert app.session_state.session_id == old.id
    page = page_text(app)
    assert "How much PTO?" in page and "24 days." in page and "Hi there!" not in page

    sidebar_button(app, "New conversation").click().run()
    assert app.session_state.session_id is None and app.session_state.messages == []


def test_delete_this_conversation(ui_for, ui_settings):
    services = services_for(ui_settings, ["chat", "Hello!"])
    app = ui_for(services).run()
    app.chat_input[0].set_value("Hi there!").run()
    sid = app.session_state.session_id

    sidebar_button(app, "Delete this conversation").click().run()
    assert services.chat.memory.store.get(sid) is None
    assert app.session_state.session_id is None
    assert not [b for b in app.sidebar.button if "Hi there!" in b.label]


def test_a_refreshed_page_reopens_the_conversation_in_the_url(ui_for, ui_settings):
    services = services_for(ui_settings, ["x"])
    session = services.chat.memory.start()
    services.chat.memory.remember(session.id, "How much PTO?", "24 days.")
    app = ui_for(services)
    app.query_params["session"] = session.id
    app.run()
    assert "24 days." in page_text(app)

    gone = ui_for(services_for(ui_settings, ["x"]))  # another server: no such session
    gone.query_params["session"] = "expired"
    gone.run()
    assert not gone.exception
    assert "no longer exists" in gone.sidebar.warning[0].value


def test_memory_view_shows_what_the_model_will_see(ui_for, ui_settings):
    services = services_for(ui_settings, ["x"])
    session = services.chat.memory.start()
    for i in range(3):
        services.chat.memory.remember(session.id, f"Question {i}", f"Answer {i}")
    services.chat.memory.store.set_summary(session.id, "They asked about leave.", 4)
    app = ui_for(services)
    app.query_params["session"] = session.id
    app.run()
    app.radio[0].set_value("🧠 Memory").run()

    assert not app.exception
    assert [m.value for m in app.main.metric] == ["6", "4", "2"]  # stored, summarized, sent
    page = page_text(app)
    assert "They asked about leave." in page
    assert "Question 2" in page and "Question 0" not in page  # only the window is listed
    assert not app.chat_input


def test_memory_view_before_the_first_question(ui_for, ui_settings):
    app = ui_for(services_for(ui_settings, ["x"])).run()
    app.radio[0].set_value("🧠 Memory").run()
    assert "Ask a question first" in app.info[0].value


# ---------------------------------------------------------------
# Section 9: where each answer came from, and what happened on the way
# ---------------------------------------------------------------
def test_a_database_answer_shows_its_route_steps_and_sql(ui_for, ui_settings, tmp_path):
    from app.tools.database import SqlDatabase

    sql = "SELECT COUNT(*) AS n FROM offices"
    reply = json.dumps({"answerable": True, "answer": "Northwind has 5 offices [1].",
                        "citations": [{"passage": 1, "quote": "| 5 |"}]})
    llm = FakeListChatModel(responses=["database", sql, reply])
    store = InMemoryVectorStore(DeterministicFakeEmbedding(size=8))
    graph = build_graph(llm, get_retriever(store, top_k=1),
                        database=SqlDatabase(tmp_path / "n.db"))
    app = ui_for(services_for(ui_settings, [], store=store, graph=graph)).run()
    app.chat_input[0].set_value("How many offices?").run()

    assert not app.exception
    captions = " ".join(c.value for c in app.caption)
    assert "Answered from: 🗄️ the company database" in captions
    steps = next(e for e in app.expander if e.label.startswith("🧭"))
    assert steps.label == "🧭 How this answer was found · 2 steps"
    assert "1. route → database" in page_text(app)
    assert app.code[0].value == sql and app.code[0].language == "sql"
    assert "[1] 🗄️ n.db — SQL query" in captions


def test_a_web_fallback_says_so(ui_for, ui_settings):
    from tests.test_agentic import FakeWeb, grades

    store = InMemoryVectorStore(DeterministicFakeEmbedding(size=8))
    store.add_texts(["Smart casual is fine."], metadatas=[{"source": "handbook.md"}])
    reply = json.dumps({"answerable": True, "answer": "It is 4°C [1].", "citations": []})
    llm = FakeListChatModel(responses=["documents", grades(), "weather Berlin", grades(), reply])
    graph = build_graph(llm, get_retriever(store, top_k=1), grade=True, web=FakeWeb())
    app = ui_for(services_for(ui_settings, [], store=store, graph=graph)).run()
    app.chat_input[0].set_value("Weather in Berlin?").run()

    captions = " ".join(c.value for c in app.caption)
    assert "📄 the documents → nothing relevant, so 🌐 the web" in captions
    assert "[1] 🌐 https://example.com/weather — Berlin weather" in captions


def test_the_sidebar_switches_to_the_agent(ui_for, ui_settings):
    built = []

    def make_graph(overrides):
        built.append(overrides)
        return build_graph(FakeListChatModel(responses=["chat", "From the agent graph."]),
                           get_retriever(InMemoryVectorStore(DeterministicFakeEmbedding(size=8)),
                                         top_k=1))

    app = ui_for(services_for(ui_settings, ["chat", "Default."], make_graph=make_graph)).run()
    orchestration = next(s for s in app.selectbox if s.label == "Orchestration")
    assert orchestration.options == ["workflow", "agent"]  # from GET /info
    orchestration.set_value("agent").run()
    grading = next(t for t in app.toggle if t.label.startswith("Grade passages"))
    assert grading.disabled  # grading is a workflow step: the agent judges for itself
    app.chat_input[0].set_value("hi").run()

    assert "From the agent graph." in page_text(app)
    assert built == [{"orchestration": "agent"}]


# ---------------------------------------------------------------
# Section 10: tables shown as tables, figures as pictures, and a filter by kind
# ---------------------------------------------------------------
def report_store(image_dir) -> InMemoryVectorStore:
    from PIL import Image

    image_dir.mkdir(parents=True)
    Image.new("RGB", (200, 120), "steelblue").save(image_dir / "r-p2-1.png")
    store = InMemoryVectorStore(DeterministicFakeEmbedding(size=8))
    store.add_texts(
        ["Table 1: Revenue\n\n| Region | Total |\n| --- | --- |\n| Europe | 4,990 |",
         "Figure 1 (page 2): a pie chart. Enterprise 52%."],
        metadatas=[{"source": "r.pdf", "page": 0, "table": 1, "content_type": "table"},
                   {"source": "r.pdf", "page": 1, "figure": 1, "content_type": "image",
                    "image": "r-p2-1.png"}])
    return store


def test_tables_and_figures_are_shown_as_what_they_are(ui_for, ui_settings, tmp_path):
    settings = ui_settings.model_copy(update={"image_dir": str(tmp_path / "images")})
    store = report_store(tmp_path / "images" / "northwind")
    reply = json.dumps({"answerable": True, "answer": "Europe: 4,990 [1].", "citations": []})
    graph = build_graph(FakeListChatModel(responses=["documents", reply]),
                        get_retriever(store, top_k=2))
    app = ui_for(services_for(settings, [], store=store, graph=graph)).run()
    app.chat_input[0].set_value("Revenue in Europe?").run()

    assert not app.exception
    captions = " ".join(c.value for c in app.caption)
    assert "📊 r.pdf — Page 1 — Table 1" in captions
    assert "🖼️ r.pdf — Page 2 — Figure 1" in captions
    assert "| Europe | 4,990 |" in page_text(app)  # rendered as a Markdown table
    assert len(app.get("image")) == 1  # the chart itself, fetched from GET /images


def test_only_tables_sends_a_content_type_filter(ui_for, ui_settings, tmp_path):
    store = report_store(tmp_path / "images" / "northwind")
    seen = []

    class Recording:
        def invoke(self, state, *args, **kwargs):
            seen.append(state.get("filters"))
            return {"answer": "ok", "route": "documents", "documents": []}

        def stream(self, state, *args, **kwargs):
            seen.append(state.get("filters"))
            yield "values", {"answer": "ok", "route": "documents", "documents": []}

        def get_graph(self):
            return build_graph(FakeListChatModel(responses=["x"]),
                               get_retriever(store, top_k=1)).get_graph()

    app = ui_for(services_for(ui_settings, [], store=store, graph=Recording())).run()
    kinds = next(m for m in app.sidebar.multiselect if m.label == "Only these passages")
    kinds.set_value(["table"]).run()
    app.chat_input[0].set_value("Revenue?").run()
    assert seen and seen[-1] == {"content_type": ["table"]}


# ---------------------------------------------------------------
# Section 11: signing in (AUTH=on)
# ---------------------------------------------------------------
def test_with_users_the_app_asks_for_a_key_and_shows_who_is_signed_in(ui_for, ui_settings):
    from app.auth import UserStore

    on = ui_settings.model_copy(update={"auth": "on",
                                        "jwt_secret": SecretStr("s" * 40)})
    users = UserStore.in_memory()
    bob = users.new_key(users.add("northwind", "bob", "member").id)
    services = services_for(on, ["x"])
    services.users = users
    app = ui_for(services).run()

    assert not app.exception
    assert "Sign in" in page_text(app) and not app.chat_input  # nothing before signing in
    app.text_input[0].input("dm_wrong")  # in a form: sent with the submit click
    app.button[0].click().run()
    assert "auth" not in app.session_state and app.error

    app.text_input[0].input(bob)
    app.button[0].click().run()
    assert not app.exception
    assert app.session_state.auth["user"]["id"] == "northwind:bob"
    assert "bob" in " ".join(m.value for m in app.sidebar.markdown)
    assert not app.sidebar.get("file_uploader")  # a member: no uploads
    assert not any("Clear knowledge base" in b.label for b in app.sidebar.button)
    # the token is this browser session's, never set on the shared, cached client
    assert "Authorization" not in api.connect().headers


# ---------------------------------------------------------------
# Section 14: a passage's Markdown is shown, never loaded
# ---------------------------------------------------------------
def test_passages_cannot_load_images_or_offer_links():
    from ui.safe_markdown import inert

    text = "| a | ![x](https://evil.example/p.png?q=1) |\nSee [the form](https://evil.example/f)."
    assert inert(text) == ("| a | [image: x] |\nSee the form (https://evil.example/f).")
    assert inert("24 days [1] of leave") == "24 days [1] of leave"
