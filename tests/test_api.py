"""Section 6: the FastAPI app, end to end over HTTP.

Every test runs OFFLINE: create_app() is handed services built from a fake LLM and an
in-memory vector store. That is dependency injection paying off.
"""

import json

import httpx
import openai
import pytest
from fastapi.testclient import TestClient
from langchain_core.documents import Document
from langchain_core.embeddings import DeterministicFakeEmbedding
from langchain_core.language_models import FakeListChatModel
from langchain_core.vectorstores import InMemoryVectorStore
from pydantic import SecretStr

from app.api.errors import to_api_error
from app.api.main import app as module_app
from app.api.main import create_app
from app.api.schemas import ChatOptions, ChatRequest
from app.api.services import ChatService, DocumentService, Services, build_services
from app.generation.prompts import versions
from app.graph.builder import build_graph
from app.retrieval import reranker
from tests.fakes import FixedRetriever, passages
from tests.fakes import answer_json as as_json

LEAVE = "Every full-time employee receives 24 days of paid leave per calendar year."
HANDBOOK = "# Leave\n\n## Annual leave\n\n" + LEAVE + "\n"


def leave_retriever() -> FixedRetriever:
    return FixedRetriever(documents=passages(LEAVE))


@pytest.fixture
def api_settings(settings, tmp_path):
    return settings.model_copy(update={"upload_dir": str(tmp_path / "uploads"),
                                       "reranker": "none", "max_upload_mb": 1})


def make_client(settings, replies, *, graph=None, store=None, memory=None) -> TestClient:
    """An app whose LLM answers with `replies`, in order."""
    llm = FakeListChatModel(responses=replies)
    store = store or InMemoryVectorStore(DeterministicFakeEmbedding(size=32))
    graph = graph or build_graph(llm, leave_retriever())
    services = Services(settings, ChatService(graph, memory=memory),
                        DocumentService(store, settings, llm))
    # raise_server_exceptions=False: see the 500 response a client would get, not the crash
    return TestClient(create_app(services), raise_server_exceptions=False)


def read_sse(text: str) -> list[tuple[str, dict]]:
    """Parse a Server-Sent Events body into (event, data) pairs."""
    events = []
    for block in text.strip().split("\n\n"):
        lines = dict(line.split(": ", 1) for line in block.split("\n"))
        events.append((lines["event"], json.loads(lines["data"])))
    return events


# ---------------------------------------------------------------
# Health
# ---------------------------------------------------------------
def test_health_is_always_ok(api_settings):
    with make_client(api_settings, ["x"]) as client:
        response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok" and response.json()["version"]


def test_ready_checks_the_vector_store(api_settings):
    with make_client(api_settings, ["x"]) as client:
        assert client.get("/health/ready").json() == {
            "status": "ready", "checks": {"vector_store": "ok", "session_store": "ok"}}
    # Not a vector store we know: counting it fails, as a database that is down would
    with make_client(api_settings, ["x"], store=object()) as client:
        response = client.get("/health/ready")
    assert response.status_code == 503
    assert response.json() == {"status": "not ready",
                               "checks": {"vector_store": "error: TypeError",
                                          "session_store": "ok"}}


def test_no_openrouter_key_stops_the_server_at_startup(api_settings):
    no_key = api_settings.model_copy(update={"openrouter_api_key": None})
    with pytest.raises(RuntimeError, match="OPENROUTER_API_KEY is not set"):
        build_services(no_key)


# ---------------------------------------------------------------
# POST /chat
# ---------------------------------------------------------------
def test_chat_returns_the_answer_with_checked_citations_and_sources(api_settings):
    reply = as_json("You get 24 days of paid leave [1].", (1, "24 days of paid leave"))
    with make_client(api_settings, ["documents", reply]) as client:
        response = client.post("/chat", json={"message": "How much leave do I get?"})
    assert response.status_code == 200
    body = response.json()
    assert body["answer"] == "You get 24 days of paid leave [1]."
    assert body["route"] == "documents" and body["answerable"] is True
    assert body["citations"] == [{"passage": 1, "source": "handbook.md — Leave",
                                  "quote": "24 days of paid leave", "verified": True}]
    assert body["sources"] == [{"number": 1, "source": "handbook.md", "section": "Leave",
                                "label": "handbook.md — Leave", "page": None,
                                "text": LEAVE, "relevance": None, "origin": "documents",
                                "url": None, "content_type": "text", "image": None,
                                "suspicious": None}]


def test_small_talk_has_no_sources(api_settings):
    with make_client(api_settings, ["chat", "Hello! How can I help?"]) as client:
        body = client.post("/chat", json={"message": "hi"}).json()
    usage = body.pop("usage")  # Section 15: measured (tests/test_performance.py checks it)
    assert usage["model_calls"] == 2 and usage["latency_ms"] > 0
    # Section 16: the request's id, the same as the header (tests/test_observability.py)
    assert len(body.pop("request_id")) == 12
    assert body == {"answer": "Hello! How can I help?", "route": "chat", "answerable": True,
                    "citations": [], "sources": [], "queries": [], "session_id": None,
                    "actions": ["route → chat"], "sql": None,  # Section 9: what happened
                    "warnings": [], "blocked": None,  # Section 14: nothing for the guards
                    "cached": None, "model": None}  # Section 15: no cache, no routing


def test_history_and_filters_reach_the_graph():
    request = ChatRequest(message="And sick leave?",
                          history=[{"role": "user", "content": "PTO?"},
                                   {"role": "assistant", "content": "24 days."}],
                          filters={"source": ["handbook.md"]})
    service = ChatService(graph=None)
    state = service.initial_state(request)
    assert [m.type for m in state["history"]] == ["human", "ai"]
    assert state["filters"] == {"source": ["handbook.md"]}
    assert "filters" not in service.initial_state(ChatRequest(message="x", filters={}))


@pytest.mark.parametrize("body", [{}, {"message": ""}, {"message": "x" * 4001},
                                  {"message": "hi", "history": [{"role": "boss", "content": ""}]}])
def test_bad_requests_get_422_in_the_error_shape(api_settings, body):
    with make_client(api_settings, ["x"]) as client:
        response = client.post("/chat", json=body)
    assert response.status_code == 422
    error = response.json()["error"]
    assert error["code"] == "invalid_request" and error["details"]
    assert error["request_id"] == response.headers["X-Request-ID"]


def test_the_callers_request_id_is_kept(api_settings):
    with make_client(api_settings, ["x"]) as client:
        response = client.get("/health", headers={"X-Request-ID": "trace-123"})
    assert response.headers["X-Request-ID"] == "trace-123"


class BrokenGraph:
    """A graph that fails like a bug would, with a secret in the message."""

    def invoke(self, state):
        raise RuntimeError("password=hunter2")

    def stream(self, state, stream_mode):
        raise RuntimeError("password=hunter2")
        yield  # makes this a generator


def test_a_bug_becomes_a_500_without_leaking_details(api_settings):
    with make_client(api_settings, ["x"], graph=BrokenGraph()) as client:
        response = client.post("/chat", json={"message": "hi"})
    assert response.status_code == 500
    assert response.json()["error"]["code"] == "internal_error"
    assert "hunter2" not in response.text


def test_openai_errors_get_a_precise_status():
    request = httpx.Request("POST", "https://api.openai.com/v1/chat/completions")
    rate_limited = openai.RateLimitError(
        "slow down", response=httpx.Response(429, request=request), body=None)
    assert (to_api_error(rate_limited).status, to_api_error(rate_limited).code) == (
        429, "llm_rate_limited")
    assert to_api_error(openai.APIConnectionError(request=request)).status == 503
    assert to_api_error(KeyError("x")).code == "internal_error"


def test_unknown_url_uses_the_error_shape(api_settings):
    with make_client(api_settings, ["x"]) as client:
        response = client.get("/nope")
    assert response.status_code == 404
    assert response.json()["error"]["code"] == "not_found"


# ---------------------------------------------------------------
# POST /chat/stream
# ---------------------------------------------------------------
def test_stream_sends_steps_then_tokens_then_done(api_settings):
    reply = as_json("You get 24 days of paid leave [1].", (1, "24 days of paid leave"))
    with make_client(api_settings, ["documents", reply]) as client:
        response = client.post("/chat/stream", json={"message": "How much leave?"})
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    events = read_sse(response.text)
    kinds = [kind for kind, _ in events]
    assert kinds[0] == "step" and kinds[-1] == "done" and "token" in kinds
    assert kinds.index("token") > kinds.index("step")
    steps = [data["node"] for kind, data in events if kind == "step"]
    assert steps == ["route", "transform", "retrieve", "rerank", "generate"]
    assert events[0][1] == {"node": "route", "route": "documents",  # which way it went
                            "actions": ["route → documents"]}  # Section 9
    tokens = "".join(data["text"] for kind, data in events if kind == "token")
    done = events[-1][1]
    assert tokens == done["answer"] == "You get 24 days of paid leave [1]."
    assert done["citations"][0]["verified"] is True


def test_a_failure_mid_stream_arrives_as_an_error_event(api_settings):
    with make_client(api_settings, ["x"], graph=BrokenGraph()) as client:
        response = client.post("/chat/stream", json={"message": "hi"})
    assert response.status_code == 200  # already sent when the failure happened
    (kind, data), = read_sse(response.text)
    assert kind == "error" and data["code"] == "internal_error"
    assert "hunter2" not in response.text


# ---------------------------------------------------------------
# Documents: upload → background job → poll → chat
# ---------------------------------------------------------------
def test_upload_ingests_in_the_background_then_chat_finds_it(api_settings, tmp_path):
    store = InMemoryVectorStore(DeterministicFakeEmbedding(size=32))
    reply = as_json("24 days [1].", (1, "24 days of paid leave"))
    llm = FakeListChatModel(responses=["documents", reply])
    services = build_services(api_settings, llm=llm, vector_store=store)
    with TestClient(create_app(services)) as client:
        response = client.post("/documents",
                               files=[("files", ("leave.md", HANDBOOK, "text/markdown"))])
        assert response.status_code == 202
        job = response.json()
        assert job["status"] == "queued" and job["files"] == [
            {"name": "leave.md", "chunks": None, "error": None, "status": "queued",
             "action": None, "added": None, "removed": None, "seconds": None}]

        # TestClient runs background tasks before returning, so the job is finished
        job = client.get(f"/jobs/{job['id']}").json()
        assert job["status"] == "done" and job["chunks"] > 0
        [done] = job["files"]
        assert done["status"] == "done" and done["action"] == "added"
        assert done["added"] == job["chunks"] and done["removed"] == 0
        assert client.get("/documents").json()["documents"] == [
            {"source": "leave.md", "chunks": job["chunks"], "group": "everyone"}]

        body = client.post("/chat", json={"message": "How much leave?"}).json()
    assert body["sources"][0]["source"] == "leave.md"
    assert body["citations"][0]["verified"] is True
    assert (tmp_path / "uploads" / "northwind" / "leave.md").exists()  # the original is kept


def test_unsupported_type_is_refused_and_nothing_is_saved(api_settings, tmp_path):
    with make_client(api_settings, ["x"]) as client:
        response = client.post("/documents", files=[
            ("files", ("ok.md", HANDBOOK, "text/markdown")),
            ("files", ("tool.exe", b"MZ", "application/octet-stream"))])
    assert response.status_code == 415
    assert response.json()["error"]["code"] == "unsupported_file_type"
    assert not (tmp_path / "uploads").exists()  # the good file wasn't saved either


@pytest.mark.parametrize(("name", "content", "status", "code"), [
    ("big.md", b"x" * (1024 * 1024 + 1), 413, "file_too_large"),
    ("empty.md", b"", 400, "empty_file"),
])
def test_size_limits(api_settings, name, content, status, code):
    with make_client(api_settings, ["x"]) as client:
        response = client.post("/documents", files=[("files", (name, content, "text/plain"))])
    assert (response.status_code, response.json()["error"]["code"]) == (status, code)


def test_a_file_name_cannot_escape_the_upload_folder(api_settings, tmp_path):
    with make_client(api_settings, ["x"]) as client:
        response = client.post("/documents",
                               files=[("files", ("../../evil.md", HANDBOOK, "text/markdown"))])
    assert response.status_code == 202
    assert response.json()["files"][0]["name"] == "evil.md"
    assert (tmp_path / "uploads" / "northwind" / "evil.md").exists()  # the tenant's folder
    assert not (tmp_path / "evil.md").exists()


def test_a_file_that_cannot_be_read_fails_its_job(api_settings):
    with make_client(api_settings, ["x"]) as client:
        job = client.post("/documents",
                          files=[("files", ("broken.pdf", b"not a pdf", "application/pdf"))])
        job = client.get(f"/jobs/{job.json()['id']}").json()
    assert job["status"] == "failed"
    assert job["files"][0]["error"] == "Could not read or store this file."


def test_unknown_job_is_404(api_settings):
    with make_client(api_settings, ["x"]) as client:
        response = client.get("/jobs/does-not-exist")
    assert (response.status_code, response.json()["error"]["code"]) == (404, "job_not_found")


# ---------------------------------------------------------------
# API key
# ---------------------------------------------------------------
def test_api_key_protects_everything_but_health(api_settings):
    locked = api_settings.model_copy(update={"api_key": SecretStr("s3cret")})
    with make_client(locked, ["chat", "hi", "chat", "hi"]) as client:
        assert client.get("/health").status_code == 200
        response = client.post("/chat", json={"message": "hi"})
        assert response.status_code == 401
        assert response.json()["error"]["code"] == "invalid_api_key"
        assert client.post("/chat", json={"message": "hi"},
                           headers={"X-API-Key": "wrong"}).status_code == 401
        assert client.post("/chat", json={"message": "hi"},
                           headers={"X-API-Key": "s3cret"}).status_code == 200
        assert client.get("/documents").status_code == 401


def test_the_module_app_has_every_endpoint():
    # importing app.api.main builds the app but not the services: no API key needed
    assert set(module_app.openapi()["paths"]) == {
        "/health", "/health/ready", "/chat", "/chat/stream", "/documents", "/jobs/{job_id}",
        "/info", "/sessions", "/sessions/{session_id}", "/images/{name}",
        "/auth/token", "/me", "/usage", "/feedback",
        "/documents/reindex", "/documents/{source}"}  # /metrics: not in the docs


def test_docs_example_body_has_no_filters(api_settings):
    """
    "Try it out" on /docs sends the schema's example body. It must be just a message:
    example filters (a made-up file name) would filter out every chunk, and the answer
    would always be "I don't know".
    """
    client = make_client(api_settings, ["unused"])
    schema = client.get("/openapi.json").json()["components"]["schemas"]["ChatRequest"]
    assert schema["examples"] == [{"message": "How many days of PTO?"}]


# ---------------------------------------------------------------
# Section 7: what the UI needs from the API
# ---------------------------------------------------------------
def test_info_gives_the_ui_its_menus_and_no_secrets(api_settings):
    with make_client(api_settings, ["x"]) as client:
        response = client.get("/info")
    assert response.status_code == 200
    info = response.json()
    assert info["choices"]["reranker"][:2] == ["none", "llm"]
    assert info["choices"]["rag_prompt_version"] == ["latest", *versions("rag_answer")]
    assert [p["version"] for p in info["prompts"]] == versions("rag_answer")
    assert info["defaults"]["reranker"] is None  # make_client: no defaults given
    assert {"route", "chat", "generate"} <= set(info["graph"]["nodes"])
    routed = {e["target"] for e in info["graph"]["edges"] if e["conditional"]}
    assert routed == {"chat", "transform"}  # the router picks one of these
    assert info["api_key_required"] is False and ".md" in info["supported_types"]
    assert "sk-test" not in response.text  # the OpenAI key never leaves the server


@pytest.mark.parametrize(("installed", "rerankers"), [
    (False, ["none", "llm"]),  # the menu doesn't offer what would fail
    (True, ["none", "llm", "cross-encoder"]),
])
def test_info_offers_the_cross_encoder_only_when_installed(api_settings, monkeypatch,
                                                           installed, rerankers):
    monkeypatch.setattr(reranker.importlib.util, "find_spec",
                        lambda name: object() if installed else None)
    with make_client(api_settings, ["x"]) as client:
        assert client.get("/info").json()["choices"]["reranker"] == rerankers


def test_sources_carry_their_text_relevance_and_the_queries():
    doc = Document(LEAVE, metadata={"source": "handbook.md", "rerank_score": 8})
    response = ChatService.to_response({"answer": "24 days [1].", "documents": [doc],
                                        "queries": ["paid leave days", "PTO allowance"]})
    assert response.sources[0].text == LEAVE and response.sources[0].relevance == 8.0
    assert response.queries == ["paid leave days", "PTO allowance"]


def test_delete_documents_empties_the_knowledge_base(api_settings):
    store = InMemoryVectorStore(DeterministicFakeEmbedding(size=32))
    store.add_texts([LEAVE], metadatas=[{"source": "handbook.md"}])
    with make_client(api_settings, ["x"], store=store) as client:
        assert client.get("/documents").json()["total_chunks"] == 1
        assert client.delete("/documents").status_code == 204
        assert client.get("/documents").json() == {"documents": [], "total_chunks": 0}


def options_client(settings, built: list, *, fails: bool = False) -> TestClient:
    """An app whose ChatService records every graph it builds for a request's options."""
    def make_graph(overrides):
        if fails:
            raise RuntimeError("The cross-encoder needs: uv sync --extra rerank")
        built.append(overrides)
        return build_graph(FakeListChatModel(responses=["chat", "Built for you."]),
                           leave_retriever())

    llm = FakeListChatModel(responses=["chat", "Default graph."])
    defaults = ChatOptions(reranker="none", query_transform="rewrite")
    chat = ChatService(build_graph(llm, leave_retriever()), make_graph, defaults)
    store = InMemoryVectorStore(DeterministicFakeEmbedding(size=32))
    services = Services(settings, chat, DocumentService(store, settings, llm))
    return TestClient(create_app(services), raise_server_exceptions=False)


def test_options_pick_a_graph_built_once_and_reused(api_settings):
    built = []
    with options_client(api_settings, built) as client:
        same = client.post("/chat", json={"message": "hi", "options": {"reranker": "none"}})
        assert same.json()["answer"] == "Default graph."  # same as the server: no new graph
        assert built == []
        for _ in range(2):
            other = client.post("/chat", json={"message": "hi",
                                               "options": {"query_transform": "hyde"}})
            assert other.json()["answer"] == "Built for you."
    assert built == [{"query_transform": "hyde"}]  # built once, then reused


@pytest.mark.parametrize(("options", "status", "code"), [
    ({"reranker": "magic"}, 422, "invalid_request"),  # not one of the allowed values
    ({"rag_prompt_version": "v99"}, 422, "unknown_prompt_version"),  # not on disk
])
def test_bad_options_are_refused(api_settings, options, status, code):
    with options_client(api_settings, []) as client:
        for path in ("/chat", "/chat/stream"):  # the stream too, with a real status
            response = client.post(path, json={"message": "hi", "options": options})
            assert response.status_code == status
            assert response.json()["error"]["code"] == code


def test_an_option_the_server_cannot_run_says_why(api_settings):
    with options_client(api_settings, [], fails=True) as client:
        response = client.post("/chat", json={"message": "hi",
                                              "options": {"reranker": "cross-encoder"}})
    assert response.status_code == 400
    assert response.json()["error"] == {
        "code": "option_unavailable", "request_id": response.headers["X-Request-ID"],
        "message": "The cross-encoder needs: uv sync --extra rerank"}


# ---------------------------------------------------------------
# Section 8: conversations kept on the server
# ---------------------------------------------------------------
class SpyGraph:
    """Records the state each turn starts with; answers "Answer n"."""

    def __init__(self):
        self.states = []
        self.get_graph = build_graph(FakeListChatModel(responses=["x"]),
                                     leave_retriever()).get_graph

    def invoke(self, state, config=None):  # config: Section 15's usage tracker
        self.states.append(state)
        return {"answer": f"Answer {len(self.states)}", "route": "chat", "documents": []}

    def stream(self, state, config=None, **kwargs):  # what stream_graph calls: (mode, data)
        yield "updates", {"chat": self.invoke(state)}


def test_a_session_remembers_the_conversation(api_settings):
    graph = SpyGraph()
    with make_client(api_settings, [], graph=graph) as client:
        created = client.post("/sessions")
        assert created.status_code == 201
        sid = created.json()["id"]
        first = client.post("/chat", json={"message": "How much PTO?", "session_id": sid})
        client.post("/chat", json={"message": "And sick leave?", "session_id": sid})
        detail = client.get(f"/sessions/{sid}").json()

    assert first.json()["session_id"] == sid
    assert graph.states[0]["history"] == []  # a new conversation
    # The second turn got the first one from the server: the client sent only the message
    assert [(m.type, m.content) for m in graph.states[1]["history"]] == [
        ("human", "How much PTO?"), ("ai", "Answer 1")]
    assert detail["title"] == "How much PTO?"
    assert [m["content"] for m in detail["messages"]] == [
        "How much PTO?", "Answer 1", "And sick leave?", "Answer 2"]
    assert detail["memory"]["summary"] == ""
    assert len(detail["memory"]["window"]) == 4 and detail["memory"]["window_tokens"] > 0


def test_a_streamed_turn_is_saved_too(api_settings):
    graph = SpyGraph()
    with make_client(api_settings, [], graph=graph) as client:
        sid = client.post("/sessions", json={"title": "Leave"}).json()["id"]
        events = read_sse(client.post("/chat/stream",
                                      json={"message": "PTO?", "session_id": sid}).text)
        detail = client.get(f"/sessions/{sid}").json()
    assert events[-1][0] == "done" and events[-1][1]["session_id"] == sid
    assert detail["title"] == "Leave"
    assert [m["role"] for m in detail["messages"]] == ["user", "assistant"]


def test_a_failed_turn_is_not_remembered(api_settings):
    from app.memory import ConversationMemory
    from app.memory.store import InMemorySessionStore

    memory = ConversationMemory(InMemorySessionStore())

    class Failing(SpyGraph):
        def stream(self, state, **kwargs):
            raise ValueError("boom")

    with make_client(api_settings, [], graph=Failing(), memory=memory) as client:
        sid = client.post("/sessions").json()["id"]
        events = read_sse(client.post("/chat/stream",
                                      json={"message": "PTO?", "session_id": sid}).text)
    assert events[-1][0] == "error"
    assert memory.load(sid).messages == []


def test_long_conversations_are_summarized_after_the_answer(api_settings):
    from app.memory import ConversationMemory
    from app.memory.store import InMemorySessionStore

    summarizer = FakeListChatModel(responses=["They asked about leave."])
    memory = ConversationMemory(InMemorySessionStore(), summarizer,
                                summarize_after=4, keep_recent=2)
    graph = SpyGraph()
    with make_client(api_settings, [], graph=graph, memory=memory) as client:
        sid = client.post("/sessions").json()["id"]
        for i in range(4):
            client.post("/chat", json={"message": f"Question {i}", "session_id": sid})
        detail = client.get(f"/sessions/{sid}").json()

    # After turn 3 (6 messages > 4) the oldest 4 were folded into the summary, in the
    # background. Turn 4 then got: summary + the 2 messages kept word for word.
    history = graph.states[3]["history"]
    assert history[0].type == "system" and "They asked about leave." in history[0].content
    assert [m.content for m in history[1:]] == ["Question 2", "Answer 3"]
    assert detail["memory"]["summary"] == "They asked about leave."
    assert detail["memory"]["summarized"] == 4
    assert len(detail["messages"]) == 8  # the transcript itself is complete


@pytest.mark.parametrize(("body", "status", "code"), [
    ({"message": "hi", "session_id": "nope"}, 404, "session_not_found"),
    ({"message": "hi", "session_id": "SID",
      "history": [{"role": "user", "content": "x"}]}, 422, "history_and_session"),
])
def test_bad_session_requests_fail_before_answering(api_settings, body, status, code):
    graph = SpyGraph()
    with make_client(api_settings, [], graph=graph) as client:
        if body["session_id"] == "SID":
            body["session_id"] = client.post("/sessions").json()["id"]
        for path in ("/chat", "/chat/stream"):  # the stream too: a real status, not an event
            response = client.post(path, json=body)
            assert (response.status_code, response.json()["error"]["code"]) == (status, code)
    assert graph.states == []


def test_sessions_are_listed_newest_first_and_can_be_deleted(api_settings):
    with make_client(api_settings, [], graph=SpyGraph()) as client:
        old = client.post("/sessions", json={"title": "old"}).json()["id"]
        new = client.post("/sessions", json={"title": "new"}).json()["id"]
        listed = client.get("/sessions").json()["sessions"]
        assert [s["title"] for s in listed] == ["new", "old"]
        assert client.get("/sessions?limit=0").status_code == 422

        assert client.delete(f"/sessions/{old}").status_code == 204
        assert client.get(f"/sessions/{old}").status_code == 404
        assert client.delete(f"/sessions/{old}").json()["error"]["code"] == "session_not_found"
        assert [s["id"] for s in client.get("/sessions").json()["sessions"]] == [new]
