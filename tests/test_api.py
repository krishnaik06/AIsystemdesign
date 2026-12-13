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
from langchain_core.retrievers import BaseRetriever
from langchain_core.vectorstores import InMemoryVectorStore
from pydantic import SecretStr

from app.api.errors import to_api_error
from app.api.main import app as module_app
from app.api.main import create_app
from app.api.schemas import ChatRequest
from app.api.services import ChatService, DocumentService, Services, build_services
from app.graph.builder import build_graph

LEAVE = "Every full-time employee receives 24 days of paid leave per calendar year."
HANDBOOK = "# Leave\n\n## Annual leave\n\n" + LEAVE + "\n"


def as_json(answer: str, *citations: tuple[int, str], answerable: bool = True) -> str:
    return json.dumps({"answerable": answerable, "answer": answer,
                       "citations": [{"passage": n, "quote": q} for n, q in citations]})


class FixedRetriever(BaseRetriever):
    def _get_relevant_documents(self, query, *, run_manager):
        return [Document(LEAVE, metadata={"source": "handbook.md", "section": "Leave"})]


@pytest.fixture
def api_settings(settings, tmp_path):
    return settings.model_copy(update={"upload_dir": str(tmp_path / "uploads"),
                                       "reranker": "none", "max_upload_mb": 1})


def make_client(settings, replies, *, graph=None, store=None) -> TestClient:
    """An app whose LLM answers with `replies`, in order."""
    llm = FakeListChatModel(responses=replies)
    store = store or InMemoryVectorStore(DeterministicFakeEmbedding(size=32))
    graph = graph or build_graph(llm, FixedRetriever())
    services = Services(settings, ChatService(graph), DocumentService(store, settings, llm))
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
            "status": "ready", "checks": {"vector_store": "ok"}}
    # Not a vector store we know: counting it fails, as a database that is down would
    with make_client(api_settings, ["x"], store=object()) as client:
        response = client.get("/health/ready")
    assert response.status_code == 503
    assert response.json() == {"status": "not ready",
                               "checks": {"vector_store": "error: TypeError"}}


def test_no_openai_key_stops_the_server_at_startup(api_settings):
    no_key = api_settings.model_copy(update={"openai_api_key": None})
    with pytest.raises(RuntimeError, match="OPENAI_API_KEY is not set"):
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
                                "label": "handbook.md — Leave", "page": None}]


def test_small_talk_has_no_sources(api_settings):
    with make_client(api_settings, ["chat", "Hello! How can I help?"]) as client:
        body = client.post("/chat", json={"message": "hi"}).json()
    assert body == {"answer": "Hello! How can I help?", "route": "chat", "answerable": True,
                    "citations": [], "sources": []}


def test_history_and_filters_reach_the_graph():
    request = ChatRequest(message="And sick leave?",
                          history=[{"role": "user", "content": "PTO?"},
                                   {"role": "assistant", "content": "24 days."}],
                          filters={"source": ["handbook.md"]})
    state = ChatService.initial_state(request)
    assert [m.type for m in state["history"]] == ["human", "ai"]
    assert state["filters"] == {"source": ["handbook.md"]}
    assert "filters" not in ChatService.initial_state(ChatRequest(message="x", filters={}))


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
            {"name": "leave.md", "chunks": None, "error": None}]

        # TestClient runs background tasks before returning, so the job is finished
        job = client.get(f"/jobs/{job['id']}").json()
        assert job["status"] == "done" and job["chunks"] > 0
        assert client.get("/documents").json()["documents"] == [
            {"source": "leave.md", "chunks": job["chunks"]}]

        body = client.post("/chat", json={"message": "How much leave?"}).json()
    assert body["sources"][0]["source"] == "leave.md"
    assert body["citations"][0]["verified"] is True
    assert (tmp_path / "uploads" / "leave.md").exists()  # the original is kept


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
    assert (tmp_path / "uploads" / "evil.md").exists()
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
        "/health", "/health/ready", "/chat", "/chat/stream", "/documents", "/jobs/{job_id}"}


def test_docs_example_body_has_no_filters(api_settings):
    """
    "Try it out" on /docs sends the schema's example body. It must be just a message:
    example filters (a made-up file name) would filter out every chunk, and the answer
    would always be "I don't know".
    """
    client = make_client(api_settings, ["unused"])
    schema = client.get("/openapi.json").json()["components"]["schemas"]["ChatRequest"]
    assert schema["examples"] == [{"message": "How many days of PTO?"}]
