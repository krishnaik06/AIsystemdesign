"""Section 16: logs, metrics, traces and feedback. Offline: spans go to an in-memory
exporter, LangSmith is a fake that records what it was sent."""

import json
import logging
from datetime import UTC, datetime, timedelta

import pytest
from fastapi.testclient import TestClient
from langchain_core.embeddings import DeterministicFakeEmbedding
from langchain_core.language_models import FakeListChatModel
from langchain_core.vectorstores import InMemoryVectorStore
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from app.api.main import create_app
from app.api.services import ChatService, DocumentService, Services
from app.config import Settings
from app.graph.builder import build_graph
from app.observability import FeedbackStore, Metrics, Observability, logs
from app.observability.logs import JsonFormatter, TextFormatter
from app.usage.tracker import Step, Usage
from tests.fakes import FixedRetriever, passages

LEAVE = "Every full-time employee receives 24 days of paid leave per calendar year."


class FakeLangSmith:
    def __init__(self):
        self.sent = []

    def create_feedback(self, run_id, **kwargs):
        self.sent.append((run_id, kwargs))


def make_client(settings, replies, observer: Observability) -> TestClient:
    llm = FakeListChatModel(responses=replies)
    graph = build_graph(llm, FixedRetriever(documents=passages(LEAVE)))
    store = InMemoryVectorStore(DeterministicFakeEmbedding(size=32))
    services = Services(settings, ChatService(graph, observer=observer),
                        DocumentService(store, settings, llm), observer=observer)
    return TestClient(create_app(services), raise_server_exceptions=False)


@pytest.fixture
def obs_settings(settings):
    return settings.model_copy(update={"reranker": "none"})


@pytest.fixture
def observer(obs_settings):
    return Observability(obs_settings, metrics=Metrics(), feedback=FeedbackStore())


def record(message="hello", **extra) -> logging.LogRecord:
    rec = logging.LogRecord("documind.test", logging.INFO, __file__, 1, message, (), None)
    for key, value in extra.items():
        setattr(rec, key, value)
    return rec


# ---------------------------------------------------------------
# Logs
# ---------------------------------------------------------------
def test_json_logs_carry_the_request_id_and_extras():
    token = logs.request_id.set("abc123def456")
    try:
        line = json.loads(JsonFormatter().format(record("answer", route="documents", ms=812)))
    finally:
        logs.request_id.reset(token)
    assert line["severity"] == "INFO" and line["message"] == "answer"
    assert line["request_id"] == "abc123def456" and line["user"] == "-"
    assert (line["route"], line["ms"]) == ("documents", 812)
    assert "trace_id" not in line  # no span: no trace


def test_json_logs_link_to_cloud_trace_inside_a_span(obs_settings):
    exporter = InMemorySpanExporter()
    otel = Observability.from_settings(obs_settings.model_copy(update={"tracing": "otel"}),
                                       exporter=exporter)
    with otel.tracer.start_as_current_span("request") as span:
        line = json.loads(JsonFormatter(gcp_project="my-proj").format(record()))
        trace_id = f"{span.get_span_context().trace_id:032x}"
    assert line["trace_id"] == trace_id
    assert line["logging.googleapis.com/trace"] == f"projects/my-proj/traces/{trace_id}"


def test_text_logs_stay_readable():
    token = logs.request_id.set("abc123def456")
    try:
        text = TextFormatter().format(record("POST /chat 200", ms=812))
    finally:
        logs.request_id.reset(token)
    assert text == "INFO   documind.test  [abc123def456] POST /chat 200  ms=812"


def test_questions_are_not_logged_unless_asked(obs_settings):
    assert logs.content("What is my salary?", obs_settings) == {"chars": 18}
    on = obs_settings.model_copy(update={"log_content": True})
    assert logs.content("What is my salary?", on)["text"] == "What is my salary?"


# ---------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------
def test_an_answer_becomes_metrics():
    from app.api.schemas import ChatResponse

    metrics = Metrics()
    usage = Usage(latency_ms=1500, steps=[Step("generate", 900.0)],
                  models={"gpt-4o-mini": 0.0004},
                  tokens={"gpt-4o-mini": {"input": 1800, "output": 60, "cached": 0}})
    metrics.observe_answer(ChatResponse(answer="24 days", route="documents", answerable=True,
                                        model="gpt-4o-mini"), usage)
    text = metrics.export()[0].decode()
    assert ('documind_answers_total{cache="miss",model="gpt-4o-mini",route="documents"} 1.0'
            in text)
    assert 'documind_llm_tokens_total{kind="input",model="gpt-4o-mini"} 1800.0' in text
    assert 'documind_llm_cost_usd_total{model="gpt-4o-mini"} 0.0004' in text
    assert 'documind_node_seconds_count{node="generate"} 1.0' in text
    assert 'kind="cached"' not in text  # zero: not even a series


def test_the_api_counts_requests_by_route_template(obs_settings, observer):
    with make_client(obs_settings, ["chat", "Hello!"], observer) as client:
        assert client.post("/chat", json={"message": "hi"}).status_code == 200
        assert client.get("/sessions/not-a-session").status_code == 404
        assert client.post("/chat", json={}).status_code == 422
        text = client.get("/metrics").text
    assert 'documind_requests_total{method="POST",route="/chat",status="200"} 1.0' in text
    # the TEMPLATE, never the id: one series for every session
    assert 'route="/sessions/{session_id}",status="404"' in text
    assert "not-a-session" not in text
    assert 'documind_errors_total{code="session_not_found"} 1.0' in text
    assert 'documind_errors_total{code="invalid_request"} 1.0' in text
    assert 'documind_answers_total{cache="miss",model="-",route="chat"} 1.0' in text
    assert 'route="/metrics"' not in text  # Prometheus' own scrapes aren't counted


def test_metrics_off_is_a_404(obs_settings):
    with make_client(obs_settings, ["x"], Observability.off()) as client:
        assert client.get("/metrics").status_code == 404


# ---------------------------------------------------------------
# One id, everywhere
# ---------------------------------------------------------------
def test_the_request_id_is_in_the_header_the_body_and_the_answer_log(obs_settings, observer,
                                                                       caplog):
    caplog.set_level(logging.INFO, logger="documind")
    with make_client(obs_settings, ["chat", "Hello!"], observer) as client:
        response = client.post("/chat", json={"message": "hi there"},
                               headers={"X-Request-ID": "from-the-ui-1"})
    assert response.headers["X-Request-ID"] == "from-the-ui-1"
    assert response.json()["request_id"] == "from-the-ui-1"
    answer = next(r for r in caplog.records if r.getMessage() == "answer")
    assert (answer.route, answer.cache, answer.question) == ("chat", "miss", {"chars": 8})
    request = next(r for r in caplog.records if r.getMessage().startswith("POST /chat 200"))
    assert (request.route, request.status) == ("/chat", 200)
    assert observer.feedback.answer("from-the-ui-1").question == "hi there"


def test_a_stream_gets_a_request_id_too(obs_settings, observer):
    with make_client(obs_settings, ["chat", "Hello!"], observer) as client:
        response = client.post("/chat/stream", json={"message": "hi"})
    done = json.loads(response.text.strip().split("\n\n")[-1].split("data: ", 1)[1])
    assert done["request_id"] == response.headers["X-Request-ID"]


# ---------------------------------------------------------------
# Traces
# ---------------------------------------------------------------
def test_one_request_is_one_trace(obs_settings):
    exporter = InMemorySpanExporter()
    otel = Observability.from_settings(obs_settings.model_copy(update={"tracing": "otel"}),
                                       exporter=exporter)
    with make_client(obs_settings, ["chat", "Hello!"], otel) as client:
        rid = client.post("/chat", json={"message": "hi"}).headers["X-Request-ID"]
    spans = {s.name: s for s in exporter.get_finished_spans()}
    assert {"POST /chat", "documind.graph", "node route", "node chat"} <= set(spans)
    assert len({s.context.trace_id for s in spans.values()}) == 1  # one tree
    root, graph = spans["POST /chat"], spans["documind.graph"]
    assert root.parent is None and root.attributes["http.route"] == "/chat"
    assert graph.parent.span_id == root.context.span_id
    assert graph.attributes["documind.request_id"] == rid
    assert spans["node route"].parent.span_id == graph.context.span_id
    assert spans["node route"].attributes["documind.route"] == "chat"
    model_calls = [s for s in spans.values() if s.attributes.get("gen_ai.operation.name")]
    assert model_calls and all(s.parent.span_id != root.context.span_id for s in model_calls)


def test_a_caller_s_trace_is_continued(obs_settings):
    exporter = InMemorySpanExporter()
    otel = Observability.from_settings(obs_settings.model_copy(update={"tracing": "otel"}),
                                       exporter=exporter)
    parent = "00-0af7651916cd43dd8448eb211c80319c-b7ad6b7169203331-01"
    with make_client(obs_settings, ["x"], otel) as client:
        client.get("/health", headers={"traceparent": parent})
    (span,) = exporter.get_finished_spans()
    assert f"{span.context.trace_id:032x}" == "0af7651916cd43dd8448eb211c80319c"


def test_the_graph_run_is_labelled_for_langsmith(observer):
    config = observer.run(object(), request_id="r1", user_id="northwind:alice",
                          session_id="s1")
    assert config["metadata"] == {"request_id": "r1", "user_id": "northwind:alice",
                                  "session_id": "s1"}
    assert config["run_name"] == "DocuMind chat" and config["run_id"]


def test_tracing_settings_are_checked():
    with pytest.raises(ValueError, match="LANGSMITH_API_KEY"):
        Settings(_env_file=None, tracing="langsmith")
    with pytest.raises(ValueError, match="GOOGLE_CLOUD_PROJECT"):
        Settings(_env_file=None, tracing="otel", otel_exporter="gcp")


# ---------------------------------------------------------------
# Feedback
# ---------------------------------------------------------------
def test_feedback_on_your_answer(obs_settings, observer):
    observer.langsmith = FakeLangSmith()
    with make_client(obs_settings, ["chat", "Hello!"], observer) as client:
        rid = client.post("/chat", json={"message": "hi"}).json()["request_id"]
        response = client.post("/feedback", json={"request_id": rid, "score": "down",
                                                  "comment": "too short"})
        assert response.json() == {"request_id": rid, "score": "down", "langsmith": True}
        # changed my mind: the second grade replaces the first
        client.post("/feedback", json={"request_id": rid, "score": "up"})
        text = client.get("/metrics").text
    assert observer.feedback.counts() == {"answers": 1, "up": 1, "down": 0}
    (run_id, sent), _ = observer.langsmith.sent
    assert run_id == observer.feedback.answer(rid).run_id
    assert sent == {"key": "user_score", "score": 0, "comment": "too short"}
    assert 'documind_feedback_total{score="down"} 1.0' in text


def test_feedback_only_on_your_own_answers(obs_settings, observer):
    observer.feedback.remember(request_id="alices", run_id="r", user_id="northwind:alice",
                               tenant="northwind", question="q", answer="a", route="chat",
                               model="", sources="")
    with make_client(obs_settings, ["x"], observer) as client:
        for rid in ("alices", "no-such-id"):  # AUTH=off is user "": neither is ours
            response = client.post("/feedback", json={"request_id": rid, "score": "up"})
            assert (response.status_code, response.json()["error"]["code"]) == (
                404, "answer_not_found")
        bad = client.post("/feedback", json={"request_id": "alices", "score": "meh"})
        assert bad.status_code == 422
    assert observer.feedback.counts()["up"] == 0


def test_old_ungraded_answers_are_deleted_graded_ones_kept():
    store = FeedbackStore(keep_days=30)
    for rid in ("old", "old-graded", "new"):
        store.remember(request_id=rid, run_id="r", user_id="", tenant="", question=rid,
                       answer="a", route="documents", model="m", sources="handbook.md")
    store.add("old-graded", 0, "wrong")
    old = (datetime.now(UTC) - timedelta(days=31)).isoformat(timespec="seconds")
    store.db.execute("UPDATE answers SET at = ? WHERE request_id LIKE 'old%'", (old,))
    assert store.prune() == 1
    assert store.answer("old") is None and store.answer("new") is not None
    (bad,) = store.graded(score=0)
    assert (bad.question, bad.comment, bad.sources) == ("old-graded", "wrong", "handbook.md")
