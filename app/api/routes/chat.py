"""
POST /chat          wait, then get the whole answer as JSON
POST /chat/stream   get the answer as it is written: Server-Sent Events (SSE)

SSE is plain text over a normal HTTP response that stays open. Each event is:

    event: token
    data: {"text": "You get 24"}
    <empty line>

The events, in order:

    step    {"node": "retrieve"}               a step of the graph finished
            {"node": "route", "route": "chat"}   (route also says which way it went)
    token   {"text": " days"}                  new characters of the answer
    done    {ChatResponse}                     the final answer, citations and sources
                                               (with a session_id: already saved to it)
    error   {"code": ..., "message": ...}      something failed (instead of done)

Why SSE and not WebSockets? The answer flows one way, server → client, and SSE is just
HTTP: it passes proxies and load balancers, and browsers reconnect on their own.
"""

import json
import logging
from collections.abc import Iterator

from fastapi import APIRouter, BackgroundTasks, Request
from fastapi.responses import StreamingResponse
from starlette.background import BackgroundTask

from app.api.deps import ChatServiceDep, UserDep
from app.api.errors import count_error, error_body, to_api_error
from app.api.schemas import ChatRequest, ChatResponse

router = APIRouter(tags=["chat"])
log = logging.getLogger("documind.api")


def sse(event: str, data: dict) -> str:
    """One Server-Sent Event, as text."""
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


# `def`, not `async def`: the graph makes blocking calls (OpenAI, the vector store).
# FastAPI runs a plain `def` route in a worker thread, so one slow answer doesn't
# freeze the server for everyone else. (An `async def` route doing blocking work would.)
@router.post("/chat", response_model=ChatResponse)
def chat(body: ChatRequest, service: ChatServiceDep, user: UserDep,
         background: BackgroundTasks) -> ChatResponse:
    """Answer one message. The client waits until the whole answer is ready."""
    response = service.answer(body, user)  # Section 11: searches only what `user` may read
    background.add_task(service.compact, body)  # Section 8: after the response is sent
    return response


@router.post("/chat/stream", response_class=StreamingResponse,
             responses={200: {"content": {"text/event-stream": {}},
                              "description": "Server-Sent Events: step, token, done or error"}})
def chat_stream(body: ChatRequest, service: ChatServiceDep, user: UserDep, request: Request):
    """Answer one message, streaming each step and each new piece of text as it happens."""

    pieces = service.stream(body, user)  # a bad option fails here: a normal 4xx response

    def events() -> Iterator[str]:
        try:
            for event, data in pieces:
                yield sse(event, data)
        except Exception as exc:
            # The 200 status and headers are already sent: too late for an error status.
            # So the error travels as an event, and the client must handle it.
            error = to_api_error(exc)
            count_error(request, error.code)  # Section 16: a 200 that failed still counts
            if error.status >= 500:
                log.error("stream %s failed", request.state.request_id, exc_info=exc)
            yield sse("error", error_body(error, request)["error"])

    # A sync generator: Starlette pulls it in a worker thread, like a `def` route.
    # background: once the stream has ended, summarize a long conversation (Section 8)
    return StreamingResponse(events(), media_type="text/event-stream",
                             background=BackgroundTask(service.compact, body),
                             headers={"Cache-Control": "no-cache",
                                      "X-Accel-Buffering": "no"})  # nginx: don't buffer
