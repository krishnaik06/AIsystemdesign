"""
Section 16: traces. One request = one tree of timed steps, with what each step was given.

A log line says "POST /chat took 9 s". A trace says WHY:

    POST /chat                                  9.1 s
    └─ documind.graph                           9.0 s
       ├─ route         ── ChatOpenAI  0.7 s    in 412 · out 2 tokens
       ├─ retrieve      ── retriever   0.4 s    20 documents
       ├─ rerank        ── ChatOpenAI  5.1 s    ← this one
       └─ generate      ── ChatOpenAI  1.3 s    in 1,850 · out 61 tokens

Two ways, pick one or both (TRACING):

  langsmith   LangChain's own tracer: every LangChain and LangGraph run is sent, with
              the full prompts and replies. Hosted: the prompts leave your servers
              (check your data rules).
  otel        OpenTelemetry, the open standard. Our callback below turns the same runs
              into spans; an exporter sends them to Jaeger (local), Grafana Tempo, or
              Google Cloud Trace. The HTTP request is the root span, so one trace covers
              the API and the graph. Content stays out unless LOG_CONTENT=true.

Either way, the request's id goes with it: run metadata in LangSmith, span attributes in
OpenTelemetry, and the same id is in every log line (logs.py). From a 👎 to the trace:
one id.
"""

import time
import uuid
from uuid import UUID

from langchain_core.callbacks import BaseCallbackHandler

TRACER_NAME = "documind"


# ---------------------------------------------------------------
# LangSmith
# ---------------------------------------------------------------
def langsmith_client(settings):
    """TRACING=langsmith|both → a LangSmith client (None otherwise).

    We hand LangChain a tracer per request (langsmith_tracer), instead of the usual
    LANGSMITH_TRACING=true environment variable: the settings stay the one source of truth
    (Section 1), and tests never send anything by accident."""
    if settings.tracing not in ("langsmith", "both"):
        return None
    from langsmith import Client

    return Client(api_key=settings.langsmith_api_key.get_secret_value(),
                  api_url=settings.langsmith_endpoint or None)


def langsmith_tracer(client, settings):
    """A callback that sends one run (and every run inside it) to LangSmith."""
    from langchain_core.tracers import LangChainTracer

    return LangChainTracer(project_name=settings.langsmith_project, client=client)


def run_config(callbacks: list, *, request_id: str = "", user_id: str = "",
               session_id: str = "", run_id: UUID | None = None) -> dict:
    """The `config` for one graph run: our callbacks, and what a trace is labelled with.

    run_id: the id LangSmith gives the root run. We choose it, so feedback on this answer
    can be attached to its trace later (feedback.py)."""
    metadata = {k: v for k, v in (("request_id", request_id), ("user_id", user_id),
                                  ("session_id", session_id)) if v}
    return {"callbacks": callbacks, "run_id": run_id or uuid.uuid4(),
            "run_name": "DocuMind chat", "metadata": metadata, "tags": ["documind"]}


# ---------------------------------------------------------------
# OpenTelemetry
# ---------------------------------------------------------------
def make_tracer_provider(settings, exporter=None):
    """TRACING=otel|both → a TracerProvider that exports spans (OTEL_EXPORTER). `exporter`:
    tests pass an in-memory one."""
    from opentelemetry.sdk.resources import Resource
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import BatchSpanProcessor, SimpleSpanProcessor

    provider = TracerProvider(resource=Resource.create({"service.name": settings.service_name}))
    if exporter is not None:
        provider.add_span_processor(SimpleSpanProcessor(exporter))
        return provider
    if settings.otel_exporter == "console":
        from opentelemetry.sdk.trace.export import ConsoleSpanExporter

        exporter = ConsoleSpanExporter()
    elif settings.otel_exporter == "gcp":
        try:
            from opentelemetry.exporter.cloud_trace import CloudTraceSpanExporter
        except ImportError as error:
            raise RuntimeError("OTEL_EXPORTER=gcp needs: uv sync --extra gcp") from error
        exporter = CloudTraceSpanExporter(project_id=settings.google_cloud_project)
    else:
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter

        exporter = OTLPSpanExporter(endpoint=settings.otel_endpoint)
    # Batch: spans are sent in the background, a few times a second, never in the request
    provider.add_span_processor(BatchSpanProcessor(exporter))
    return provider


class OtelCallback(BaseCallbackHandler):
    """LangChain runs → OpenTelemetry spans: the graph, each node, each retrieval, each
    model call (with the GenAI semantic conventions: gen_ai.usage.input_tokens...).

    One per request. The spans' parent is the span that was current when it was made:
    the HTTP request's span (the API middleware)."""

    raise_error = False  # tracing must never break an answer

    def __init__(self, tracer, *, request_id: str = "", log_content: bool = False):
        from opentelemetry import context

        self.tracer, self.request_id, self.log_content = tracer, request_id, log_content
        self.parent_context = context.get_current()
        self.spans: dict[UUID, object] = {}  # run id → its span
        self.parents: dict[UUID, UUID | None] = {}  # run id → parent run id

    def _parent(self, parent_run_id):
        """The nearest ancestor run that has a span (most runs inside a node don't)."""
        from opentelemetry import trace

        while parent_run_id is not None:
            if parent_run_id in self.spans:
                return trace.set_span_in_context(self.spans[parent_run_id])
            parent_run_id = self.parents.get(parent_run_id)
        return self.parent_context

    def _start(self, run_id, parent_run_id, name: str, attributes: dict):
        span = self.tracer.start_span(name, context=self._parent(parent_run_id),
                                      attributes={k: v for k, v in attributes.items()
                                                  if v not in (None, "")})
        self.spans[run_id] = span
        return span

    def _end(self, run_id, attributes: dict | None = None, error: BaseException | None = None):
        span = self.spans.pop(run_id, None)
        if span is None:
            return
        for key, value in (attributes or {}).items():
            span.set_attribute(key, value)
        if error is not None:
            from opentelemetry.trace import Status, StatusCode

            span.record_exception(error)
            span.set_status(Status(StatusCode.ERROR, str(error)[:200]))
        span.end()

    # ---- the graph and its nodes ----
    def on_chain_start(self, serialized, inputs, *, run_id, parent_run_id=None, metadata=None,
                       **kwargs):
        self.parents[run_id] = parent_run_id
        node = (metadata or {}).get("langgraph_node")
        if parent_run_id is None:  # the whole graph
            self._start(run_id, None, "documind.graph", {"documind.request_id": self.request_id})
        elif node and kwargs.get("name") == node:  # a node's own run
            self._start(run_id, parent_run_id, f"node {node}", {"documind.node": node})

    def on_chain_end(self, outputs, *, run_id, **kwargs):
        attributes = {}
        if isinstance(outputs, dict):  # what the node decided: small, useful, never content
            for key in ("route", "answerable", "model"):
                if isinstance(outputs.get(key), str | bool):
                    attributes[f"documind.{key}"] = outputs[key]
            if (outputs.get("cache") or {}).get("hit"):
                attributes["documind.cache"] = outputs["cache"]["hit"]
        self._end(run_id, attributes)

    def on_chain_error(self, error, *, run_id, **kwargs):
        self._end(run_id, error=error)

    # ---- retrieval ----
    def on_retriever_start(self, serialized, query, *, run_id, parent_run_id=None, **kwargs):
        self.parents[run_id] = parent_run_id
        self._start(run_id, parent_run_id, "retrieve", {
            "documind.query_chars": len(query),
            **({"documind.query": query} if self.log_content else {})})

    def on_retriever_end(self, documents, *, run_id, **kwargs):
        self._end(run_id, {"documind.documents": len(documents)})

    def on_retriever_error(self, error, *, run_id, **kwargs):
        self._end(run_id, error=error)

    # ---- model calls ----
    def on_chat_model_start(self, serialized, messages, *, run_id, parent_run_id=None,
                            invocation_params=None, metadata=None, **kwargs):
        self.parents[run_id] = parent_run_id
        params = invocation_params or {}
        self._start(run_id, parent_run_id, f"chat {params.get('model', '')}".strip(), {
            "gen_ai.system": "openai", "gen_ai.operation.name": "chat",
            "gen_ai.request.model": params.get("model") or params.get("model_name"),
            "documind.node": (metadata or {}).get("langgraph_node"),
            "documind.started": time.time()})

    def on_llm_start(self, serialized, prompts, *, run_id, parent_run_id=None, **kwargs):
        self.on_chat_model_start(serialized, prompts, run_id=run_id, parent_run_id=parent_run_id,
                                 **kwargs)

    def on_llm_end(self, response, *, run_id, **kwargs):
        attributes = {}
        generation = response.generations[0][0] if response.generations else None
        message = getattr(generation, "message", None)
        usage = getattr(message, "usage_metadata", None) or {}
        if usage:
            attributes["gen_ai.usage.input_tokens"] = usage.get("input_tokens", 0)
            attributes["gen_ai.usage.output_tokens"] = usage.get("output_tokens", 0)
        model = (getattr(message, "response_metadata", None) or {}).get("model_name")
        if model:
            attributes["gen_ai.response.model"] = model
        if self.log_content and generation is not None:
            attributes["documind.reply"] = generation.text[:2000]
        self._end(run_id, attributes)

    def on_llm_error(self, error, *, run_id, **kwargs):
        self._end(run_id, error=error)
