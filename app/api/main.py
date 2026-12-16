"""
The FastAPI app: DocuMind as an HTTP service.

    uv run python -m app.cli serve          then open http://localhost:8000/docs

create_app() puts the pieces together:

    lifespan      build the services ONCE at startup (graph, vector store, OpenAI client)
    middleware    give every request an id (X-Request-ID), a span (TRACING=otel), a
                  log line and its metrics (Section 16)
    errors        every failure → one JSON shape (errors.py)
    routes        /health (open) · /chat, /sessions, /documents, /jobs, /info, /me
                  (signed in: Section 11) · /auth/token (your API key → a token)
                  · /usage (Section 15: tokens and cost, per user)
                  · /feedback (Section 16: 👍/👎) · /metrics (open: for Prometheus)
"""

import logging
import time
import uuid
from contextlib import asynccontextmanager, nullcontext

from fastapi import Depends, FastAPI, Request, Response

from app import __version__
from app.api.deps import current_user
from app.api.errors import add_error_handlers
from app.api.routes import auth, chat, documents, feedback, health, info, sessions, usage
from app.api.services import Services, build_services
from app.config import get_settings
from app.observability import logs, setup_logging

log = logging.getLogger("documind.api")


def create_app(services: Services | None = None) -> FastAPI:
    """Build the app. Tests pass ready-made services (fake LLM); the server builds real ones."""

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        # Runs once, before the first request: everything expensive is built here.
        if services is None:  # the real server (tests hand in their own services)
            settings = get_settings()
            setup_logging(settings)  # Section 16: LOG_FORMAT, also under plain `uvicorn`
            app.state.services = build_services(settings)
        else:
            app.state.services = services
        yield
        # Code after yield runs at shutdown: send the spans still waiting in the buffer
        if app.state.services.observer is not None:
            app.state.services.observer.shutdown()

    app = FastAPI(
        title="DocuMind API",
        version=__version__,
        description="Chat with your documents. Answers stream as Server-Sent Events.",
        lifespan=lifespan,
    )

    @app.middleware("http")
    async def observe(request: Request, call_next):
        # Keep the caller's id if it sent one, so one id follows a request across services.
        rid = request.headers.get("X-Request-ID") or uuid.uuid4().hex[:12]
        request.state.request_id = rid
        # Section 16: in a contextvar, every log line of this request carries the id
        token = logs.request_id.set(rid)
        # (no lifespan yet: a test client used without `with`)
        services = getattr(request.app.state, "services", None)
        observer = getattr(services, "observer", None)
        tracer = observer.tracer if observer is not None else None
        span = (tracer.start_as_current_span(f"{request.method} {request.url.path}",
                                             context=incoming_trace(request),
                                             attributes={"http.request.method": request.method,
                                                         "documind.request_id": rid})
                if tracer is not None else nullcontext())
        start = time.perf_counter()
        try:
            with span as current:
                response = await call_next(request)
                ms = (time.perf_counter() - start) * 1000  # streams: until the first byte
                # The route TEMPLATE, set by the router: "/sessions/{session_id}", not the id
                route = getattr(request.scope.get("route"), "path", "unmatched")
                if current is not None:
                    current.update_name(f"{request.method} {route}")
                    current.set_attribute("http.route", route)
                    current.set_attribute("http.response.status_code", response.status_code)
                if route != "/metrics":  # Prometheus asks every 15 s: not worth a line
                    measure(observer, request, route, response.status_code, ms)
        finally:
            logs.request_id.reset(token)
        response.headers["X-Request-ID"] = rid
        return response

    @app.get("/metrics", include_in_schema=False)
    def metrics(request: Request) -> Response:
        """Section 16: Prometheus' text format. Open, like /health: keep it off the
        internet (an internal port, or METRICS=off)."""
        observer = request.app.state.services.observer
        if observer is None or observer.metrics is None:
            return Response("metrics are off (METRICS=false)\n", status_code=404)
        body, content_type = observer.metrics.export()
        return Response(body, media_type=content_type)

    add_error_handlers(app)
    app.include_router(health.router)
    app.include_router(auth.router)  # checks the API key itself, to hand out tokens
    protected = [Depends(current_user)]  # Section 11: signed in (AUTH=off: API_KEY)
    app.include_router(chat.router, dependencies=protected)
    app.include_router(sessions.router, dependencies=protected)
    app.include_router(documents.router, dependencies=protected)
    app.include_router(info.router, dependencies=protected)
    app.include_router(usage.router, dependencies=protected)  # Section 15
    app.include_router(feedback.router, dependencies=protected)  # Section 16
    return app


def measure(observer, request: Request, route: str, status: int, ms: float) -> None:
    """One request done: its metrics, and its log line (still inside its id and span)."""
    if observer is not None and observer.metrics is not None:
        observer.metrics.requests.labels(request.method, route, str(status)).inc()
        observer.metrics.request_seconds.labels(route).observe(ms / 1000)
    user = getattr(request.state, "user", None) or "-"  # Section 11: who asked
    log.info("%s %s %d %.0fms", request.method, request.url.path, status, ms,
             extra={"user": user, "route": route, "status": status, "ms": round(ms)})


def incoming_trace(request: Request):
    """A caller that is traced itself sends a `traceparent` header (W3C): continue its
    trace, so its span and ours are one tree. None: start a new trace."""
    if "traceparent" not in request.headers:
        return None
    from opentelemetry.propagate import extract

    return extract(dict(request.headers))


app = create_app()  # what `uvicorn app.api.main:app` and `fastapi dev` look for
