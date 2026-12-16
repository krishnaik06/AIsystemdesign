"""
The FastAPI app: DocuMind as an HTTP service.

    uv run python -m app.cli serve          then open http://localhost:8000/docs

create_app() puts the pieces together:

    lifespan      build the services ONCE at startup (graph, vector store, OpenAI client)
    middleware    give every request an id (X-Request-ID) and log how long it took
    errors        every failure → one JSON shape (errors.py)
    routes        /health (open) · /chat, /sessions, /documents, /jobs, /info, /me
                  (signed in: Section 11) · /auth/token (your API key → a token)
                  · /usage (Section 15: tokens and cost, per user)
"""

import logging
import time
import uuid
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, Request

from app import __version__
from app.api.deps import current_user
from app.api.errors import add_error_handlers
from app.api.routes import auth, chat, documents, health, info, sessions, usage
from app.api.services import Services, build_services
from app.config import get_settings

log = logging.getLogger("documind.api")


def create_app(services: Services | None = None) -> FastAPI:
    """Build the app. Tests pass ready-made services (fake LLM); the server builds real ones."""

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        # Runs once, before the first request: everything expensive is built here.
        app.state.services = services or build_services(get_settings())
        yield
        # (code after yield runs at shutdown: close connections, flush logs...)

    app = FastAPI(
        title="DocuMind API",
        version=__version__,
        description="Chat with your documents. Answers stream as Server-Sent Events.",
        lifespan=lifespan,
    )

    @app.middleware("http")
    async def request_id_and_timing(request: Request, call_next):
        # Keep the caller's id if it sent one, so one id follows a request across services.
        request.state.request_id = request.headers.get("X-Request-ID") or uuid.uuid4().hex[:12]
        start = time.perf_counter()
        response = await call_next(request)
        ms = (time.perf_counter() - start) * 1000  # streams: time until the first byte
        response.headers["X-Request-ID"] = request.state.request_id
        log.info("%s %s %s %d %.0fms %s", request.state.request_id, request.method,
                 request.url.path, response.status_code, ms,
                 getattr(request.state, "user", "-"))  # Section 11: who asked
        return response

    add_error_handlers(app)
    app.include_router(health.router)
    app.include_router(auth.router)  # checks the API key itself, to hand out tokens
    protected = [Depends(current_user)]  # Section 11: signed in (AUTH=off: API_KEY)
    app.include_router(chat.router, dependencies=protected)
    app.include_router(sessions.router, dependencies=protected)
    app.include_router(documents.router, dependencies=protected)
    app.include_router(info.router, dependencies=protected)
    app.include_router(usage.router, dependencies=protected)  # Section 15
    return app


app = create_app()  # what `uvicorn app.api.main:app` and `fastapi dev` look for
